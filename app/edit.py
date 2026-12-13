"""Монтаж: линейка (что оставить, что куда вставить), рендер кусков, звук, субтитры."""
from __future__ import annotations

import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .analysis import Phrase, Word
from .media import FPS, H, SR, W, even, load_wav, run, save_wav
from .sound import SfxBank, music_bed

SPF = SR // FPS                      # сэмплов звука на кадр (1600)
SPLIT_TOP = 960                      # высота экрана в сплите
ZOOMS = (1.0, 1.2)                   # чередование крупности на склейках
MAX_SHOT = 6.0                       # дольше этого голова без смены крупности не висит


# ── Линейка ────────────────────────────────────────────────────────────

@dataclass
class Seg:
    f0: int          # кадр исходника «я» (30 к/с)
    f1: int
    out0: int = 0    # кадр в итоговом ролике

    @property
    def n(self) -> int:
        return self.f1 - self.f0


@dataclass
class Insert:
    kind: str        # screen | broll
    o0: int          # кадры итогового ролика
    o1: int
    src: str = ""    # для broll — файл
    focus: tuple[float, float, float] = (0.5, 0.5, 1.0)


@dataclass
class Piece:
    o0: int
    o1: int
    mode: str        # face | screen | broll
    face_t: float    # секунда исходника «я» на начале куска
    zoom: float = 1.0
    ins: Insert | None = None


@dataclass
class Timeline:
    segs: list[Seg]
    words: list[tuple[Word, float, float]] = field(default_factory=list)  # слово, out_start, out_end
    inserts: list[Insert] = field(default_factory=list)
    pieces: list[Piece] = field(default_factory=list)

    @property
    def frames(self) -> int:
        return self.segs[-1].out0 + self.segs[-1].n if self.segs else 0

    def f2o(self, t: float) -> int:
        """Секунда исходника → кадр итогового ролика (в паузе — начало следующего куска)."""
        f = t * FPS
        for s in self.segs:
            if f < s.f0:
                return s.out0
            if f < s.f1:
                return s.out0 + int(round(f - s.f0))
        return self.frames


def kept_words(words: list[Word], drop: set[int], phrase_of: dict[int, int]) -> list[Word]:
    """Слова, которые остаются в ролике: без «э-э» и без выкинутых фраз."""
    return [w for w in words if not w.filler and phrase_of.get(w.i) not in drop]


def cut_pauses(words: list[Word], drop: set[int], phrase_of: dict[int, int], duration: float,
               *, keep_gap: float = 0.30, pad_in: float = 0.06, pad_out: float = 0.09,
               enabled: bool = True) -> Timeline:
    kept = kept_words(words, drop, phrase_of)
    if not enabled:
        # паузы не режем, только выкидываем дубли целыми фразами
        kept_ph = sorted({phrase_of[w.i] for w in kept})
        spans = []
        for pi in kept_ph:
            ws = [w for w in kept if phrase_of[w.i] == pi]
            spans.append([ws[0].start - 0.3, ws[-1].end + 0.3])
    else:
        spans = []
        for w in kept:
            s, e = w.start - pad_in, w.end + pad_out
            if spans and s - spans[-1][1] < keep_gap - pad_in - pad_out:
                spans[-1][1] = max(spans[-1][1], e)
            else:
                spans.append([s, e])
    segs: list[Seg] = []
    for s, e in spans:
        f0 = max(0, int(round(max(0.0, s) * FPS)))
        f1 = int(round(min(duration, e) * FPS))
        if segs and f0 <= segs[-1].f1:
            segs[-1].f1 = max(segs[-1].f1, f1)
        elif f1 - f0 >= 3:
            segs.append(Seg(f0, f1))
    out = 0
    for s in segs:
        s.out0 = out
        out += s.n
    tl = Timeline(segs)
    for w in kept:
        a = tl.f2o(w.start) / FPS
        b = max(a + 0.05, tl.f2o(w.end) / FPS)
        tl.words.append((w, a, b))
    return tl


def add_inserts(tl: Timeline, inserts: list[Insert]) -> None:
    total = tl.frames
    clean: list[Insert] = []
    for ins in sorted(inserts, key=lambda x: x.o0):
        ins.o0, ins.o1 = max(0, ins.o0), min(total, ins.o1)
        if clean and ins.o0 < clean[-1].o1:
            if ins.kind == "broll":
                continue                       # сток не лезет поверх экрана
            ins.o0 = clean[-1].o1
        if ins.o1 - ins.o0 >= int(0.8 * FPS):
            clean.append(ins)
    tl.inserts = clean


def build_pieces(tl: Timeline) -> None:
    cuts = {0, tl.frames}
    for s in tl.segs:
        cuts.add(s.out0)
    for i in tl.inserts:
        cuts.update((i.o0, i.o1))
    marks = sorted(c for c in cuts if 0 <= c <= tl.frames)
    pieces: list[Piece] = []
    zi = 0
    for a, b in zip(marks, marks[1:]):
        if b <= a:
            continue
        seg = next(s for s in tl.segs if s.out0 <= a < s.out0 + s.n)
        ins = next((i for i in tl.inserts if i.o0 <= a < i.o1), None)
        face_t = (seg.f0 + (a - seg.out0)) / FPS
        mode = ins.kind if ins else "face"
        if mode == "face":
            zi += 1
            # длинный план — делим пополам со сменой крупности
            n = b - a
            parts = max(1, int(n / (MAX_SHOT * FPS)) + (1 if n > MAX_SHOT * FPS else 0))
            step = n // parts
            for k in range(parts):
                pa = a + k * step
                pb = b if k == parts - 1 else pa + step
                pieces.append(Piece(pa, pb, "face", face_t + (pa - a) / FPS, ZOOMS[(zi + k) % 2]))
            zi += parts - 1
        else:
            pieces.append(Piece(a, b, mode, face_t, 1.0, ins))
    tl.pieces = pieces


# ── Рендер кусков ──────────────────────────────────────────────────────

@dataclass
class Sources:
    face: str
    face_w: int
    face_h: int
    face_center: tuple[float, float]
    screen: str | None = None
    screen_w: int = 0
    screen_h: int = 0
    offset: float = 0.0


def cover(sw: int, sh: int, tw: int, th: int, z: float, cx: float, cy: float, anchor: float) -> str:
    """Заполнить кадр tw×th с зумом z, держа точку (cx,cy) на высоте anchor."""
    s = max(tw / sw, th / sh) * z
    nw, nh = max(tw, even(sw * s)), max(th, even(sh * s))
    x = min(max(0, cx * nw - tw / 2), nw - tw)
    y = min(max(0, cy * nh - th * anchor), nh - th)
    return f"scale={nw}:{nh}:flags=lanczos,crop={tw}:{th}:{int(x)}:{int(y)},setsar=1"


def screen_crop(sw: int, sh: int, tw: int, th: int, cx: float, cy: float, z: float) -> str:
    aspect = tw / th
    ch = sh / z
    cw = ch * aspect
    if cw > sw:
        cw = sw
        ch = cw / aspect
    cw, ch = even(cw), even(ch)
    x = min(max(0, cx * sw - cw / 2), sw - cw)
    y = min(max(0, cy * sh - ch / 2), sh - ch)
    return f"crop={cw}:{ch}:{int(x)}:{int(y)},scale={tw}:{th}:flags=lanczos,setsar=1"


ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
       "-g", "30", "-r", str(FPS), "-an"]


def render_piece(p: Piece, src: Sources, out: Path) -> Path:
    n = p.o1 - p.o0
    fcx, fcy = src.face_center
    if p.mode == "face":
        vf = f"fps={FPS}," + cover(src.face_w, src.face_h, W, H, p.zoom, fcx, fcy, 0.40)
        cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{p.face_t:.4f}", "-i", src.face,
               "-frames:v", str(n), "-vf", vf + ",format=yuv420p", *ENC, str(out)]
    elif p.mode == "screen":
        cx, cy, z = p.ins.focus
        top = screen_crop(src.screen_w, src.screen_h, W, SPLIT_TOP, cx, cy, z)
        bot = cover(src.face_w, src.face_h, W, H - SPLIT_TOP, 1.0, fcx, fcy, 0.45)
        fc = (f"[1:v]fps={FPS},{top}[t];[0:v]fps={FPS},{bot}[b];"
              f"[t][b]vstack=inputs=2,drawbox=x=0:y={SPLIT_TOP - 3}:w={W}:h=6:color=black@0.9:t=fill,"
              f"format=yuv420p[v]")
        st = max(0.0, p.face_t + src.offset)
        cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{p.face_t:.4f}", "-i", src.face,
               "-ss", f"{st:.4f}", "-i", src.screen, "-filter_complex", fc, "-map", "[v]",
               "-frames:v", str(n), *ENC, str(out)]
    else:  # broll
        bt = 0.3 + (p.o0 - p.ins.o0) / FPS
        vf = (f"fps={FPS},scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,"
              f"crop={W}:{H},setsar=1,format=yuv420p")
        cmd = ["ffmpeg", "-y", "-v", "error", "-stream_loop", "-1", "-ss", f"{bt:.3f}",
               "-i", p.ins.src, "-frames:v", str(n), "-vf", vf, *ENC, str(out)]
    run(cmd)
    return out


def render_video(tl: Timeline, src: Sources, work: Path, progress=None) -> Path:
    pdir = work / "pieces"
    pdir.mkdir(exist_ok=True)
    outs = [pdir / f"p{i:04d}.mp4" for i in range(len(tl.pieces))]
    done = 0

    def job(i: int):
        return render_piece(tl.pieces[i], src, outs[i])

    workers = max(2, min(4, (os.cpu_count() or 4) // 2))
    with ThreadPoolExecutor(workers) as ex:
        for _ in ex.map(job, range(len(tl.pieces))):
            done += 1
            if progress:
                progress(done, len(tl.pieces))
    lst = work / "pieces.txt"
    lst.write_text("".join(f"file 'pieces/{o.name}'\n" for o in outs), encoding="utf-8")
    joined = work / "video.mp4"
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
         "-c", "copy", str(joined)])
    return joined


# ── Звук ───────────────────────────────────────────────────────────────

def _whoosh(dur: float = 0.38, seed: int = 1) -> np.ndarray:
    from scipy.signal import butter, sosfilt
    rng = np.random.default_rng(seed)
    n = int(SR * dur)
    noise = rng.standard_normal(n).astype(np.float32)
    out = np.zeros(n, np.float32)
    # «шух»: полоса шума, которая едет вверх
    for k, fc in enumerate(np.linspace(600, 3500, 8)):
        sos = butter(2, [fc * 0.7, fc * 1.3], btype="band", fs=SR, output="sos")
        part = sosfilt(sos, noise)
        a, b = k * n // 8, (k + 1) * n // 8
        out[a:b] = part[a:b]
    t = np.linspace(0, 1, n)
    env = np.sin(np.pi * t) ** 2 * (0.4 + 0.6 * t)
    out *= env
    return out / (np.abs(out).max() + 1e-9)


def _pop(dur: float = 0.07) -> np.ndarray:
    n = int(SR * dur)
    t = np.arange(n) / SR
    f = np.linspace(1400, 700, n)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 55)
    return (s / np.abs(s).max()).astype(np.float32)


def build_audio(tl: Timeline, voice_src: Path, voice_offset: float, work: Path,
                sfx: bool = True, music: str | None = None) -> tuple[Path, dict]:
    """Голос по кускам + звуки вставок + музыка. Возвращает (файл, что использовано)."""
    data, sr = load_wav(voice_src)
    assert sr == SR
    fade = int(0.006 * SR)
    ramp = np.linspace(0, 1, fade, dtype=np.float32)
    chunks = []
    for s in tl.segs:
        a = s.f0 * SPF + int(round(voice_offset * SR))
        b = a + s.n * SPF
        part = np.zeros(b - a, np.float32)
        lo, hi = max(0, a), min(len(data), b)
        if hi > lo:
            part[lo - a: hi - a] = data[lo:hi]
        part[:fade] *= ramp
        part[-fade:] *= ramp[::-1]
        chunks.append(part)
    raw = np.concatenate(chunks) if chunks else np.zeros(SPF, np.float32)
    save_wav(work / "voice_raw.wav", raw, SR)
    run(["ffmpeg", "-y", "-v", "error", "-i", str(work / "voice_raw.wav"), "-af",
         "highpass=f=80,acompressor=threshold=-21dB:ratio=3:attack=5:release=90:makeup=2,"
         "loudnorm=I=-14:TP=-1.5:LRA=7", "-ar", str(SR), "-ac", "1", str(work / "voice.wav")])
    voice, _ = load_wav(work / "voice.wav")
    voice = voice[: len(raw)]
    if len(voice) < len(raw):
        voice = np.pad(voice, (0, len(raw) - len(voice)))
    mix = voice.copy()

    info: dict = {"sfx": []}

    def place(snd: np.ndarray, anchor: int, at_frame: int, gain: float) -> None:
        pos = at_frame * SPF - anchor
        a = max(0, pos)
        seg = snd[a - pos:]
        seg = seg[: len(mix) - a] * gain
        mix[a: a + len(seg)] += seg

    if sfx and tl.inserts:
        bank = SfxBank()
        rng = bank.rng
        for k, ins in enumerate(tl.inserts):
            # вход: на экран — щелчок/интерфейс (иногда вжух), на сток — вжух или поп
            if ins.kind == "screen":
                cats = ("click",) if rng.random() < 0.7 else ("whoosh",)
            else:
                cats = ("whoosh",) if rng.random() < 0.6 else ("pop",)
            got = bank.pick(*cats) if bank else None
            if got:
                snd, anchor, name = got
                place(snd, anchor, ins.o0, {"click": 0.30, "pop": 0.20}.get(cats[0], 0.18))
                info["sfx"].append(name)
            else:
                wh = _whoosh(seed=k)
                place(wh, len(wh) // 2, ins.o0, 0.16)
            # выход к лицу: тихо и не каждый раз, и не если следующая вставка сразу же
            nxt = tl.inserts[k + 1].o0 if k + 1 < len(tl.inserts) else None
            if ins.o1 < tl.frames and (nxt is None or nxt - ins.o1 > FPS // 2) and rng.random() < 0.6:
                got = bank.pick("out") if bank else None
                if got:
                    snd, anchor, name = got
                    place(snd, anchor, ins.o1, 0.08)

    if music:
        bed, start = music_bed(music, len(mix), voice)
        mix += bed
        info["music"], info["music_start"] = Path(music).name, round(start, 1)
    peak = np.abs(mix).max()
    if peak > 0.97:
        mix *= 0.97 / peak
    return save_wav(work / "audio.wav", mix, SR), info


# ── Субтитры ──────────────────────────────────────────────────────────

FONT = "Inter Black"
YELLOW = "&H0000D7FF&"
WHITE = "&H00FFFFFF&"


def _ass_t(t: float) -> str:
    t = max(0.0, t)
    h, m = int(t // 3600), int(t % 3600 // 60)
    s = t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def _mode_at(tl: Timeline, t: float) -> str:
    f = int(t * FPS)
    for i in tl.inserts:
        if i.o0 <= f < i.o1:
            return i.kind
    return "face"


def build_subs(tl: Timeline, highlight: set[int], out: Path, sub_y: float = 0.82) -> Path:
    groups: list[list[tuple[Word, float, float]]] = []
    for item in tl.words:
        w, a, b = item
        if groups:
            g = groups[-1]
            chars = sum(len(x[0].clean) + 1 for x in g) + len(w.clean)
            prev = g[-1]
            brk = (len(g) >= 3 or chars > 17 or a - prev[2] > 0.35
                   or prev[0].text.rstrip()[-1:] in ".,!?…:;"
                   or _mode_at(tl, a) != _mode_at(tl, g[0][1]))
            if not brk:
                g.append(item)
                continue
        groups.append([item])

    lines = []
    for k, g in enumerate(groups):
        start = g[0][1]
        nxt = groups[k + 1][0][1] if k + 1 < len(groups) else None
        end = g[-1][2] + 0.25
        if nxt is not None and nxt - g[-1][2] < 0.5:
            end = nxt
        end = min(end, tl.frames / FPS)
        if end - start < 0.12:
            continue
        mode = _mode_at(tl, start)
        y = SPLIT_TOP if mode == "screen" else int(H * min(0.92, max(0.08, sub_y)))
        parts = []
        for w, _, _ in g:
            txt = w.text.strip().strip(".,;:…«»\"()—").upper().replace("{", "").replace("}", "")
            if not txt:
                continue
            parts.append(f"{{\\c{YELLOW}}}{txt}{{\\c{WHITE}}}" if w.i in highlight else txt)
        if not parts:
            continue
        anim = (f"{{\\an5\\pos(540,{y})\\fscx72\\fscy72"
                f"\\t(0,90,\\fscx108\\fscy108)\\t(90,160,\\fscx100\\fscy100)}}")
        lines.append(f"Dialogue: 0,{_ass_t(start)},{_ass_t(end)},Main,,0,0,0,,{anim}{' '.join(parts)}")

    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Main,{FONT},82,{WHITE},{WHITE},&H00000000&,&H78000000&,-1,0,0,0,100,100,0,0,1,7,3,5,70,70,0,204

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    out.write_text(head + "\n".join(lines) + "\n", encoding="utf-8")
    return out


def finalize(video: Path, audio: Path, subs: Path | None, fonts_dir: Path, out: Path) -> Path:
    work = video.parent
    link = work / "fonts"
    if not link.exists():
        if os.name == "nt":   # на Windows ссылки на папки требуют прав — просто копия (≈300 КБ)
            shutil.copytree(fonts_dir, link)
        else:
            link.symlink_to(fonts_dir)
    vf = ["-vf", f"subtitles=filename={subs.name}:fontsdir=fonts"] if subs else []
    if sys.platform == "darwin":
        venc = ["-c:v", "h264_videotoolbox", "-b:v", "12M"]
    else:
        venc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-maxrate", "12M", "-bufsize", "24M"]
    run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-i", str(audio), *vf,
         "-map", "0:v", "-map", "1:a", *venc,
         "-profile:v", "high", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
         "-movflags", "+faststart", "-shortest", str(out)], cwd=work)
    return out
