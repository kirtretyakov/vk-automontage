"""Анализ исходников: речь, совмещение двух записей по звуку, активность экрана, лицо."""
from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .media import extract_wav, grab_frame, load_wav

WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"   # мак (Apple Silicon)
FW_MODEL = "large-v3-turbo"                               # Windows/Linux: faster-whisper, та же модель
_fw = None
import re
FILLER_RE = re.compile(r"(э+|э+-э+|а+-а+|м+|эм+|хм+|ммм+)")
FILLERS = {"э", "ээ", "эээ", "эм", "эмм", "мм", "ммм", "м", "а-а", "э-э", "хм", "ам"}


# ── Речь ────────────────────────────────────────────────────────────────

@dataclass
class Word:
    i: int
    text: str
    start: float
    end: float

    @property
    def clean(self) -> str:
        return self.text.strip().strip(".,!?…:;\"«»()—-").lower()

    @property
    def filler(self) -> bool:
        return self.clean in FILLERS or bool(FILLER_RE.fullmatch(self.clean))


HINT = ("Короткое видео-инструкция. Вайб-кодинг, нейросеть, ChatGPT, "
        "ВКонтакте, сайт, бот, промпт.")


def _segments_mlx(wav16k: Path, hint: str) -> list:
    import mlx_whisper
    res = mlx_whisper.transcribe(
        str(wav16k), path_or_hf_repo=WHISPER_MODEL, language="ru",
        word_timestamps=True, condition_on_previous_text=False, initial_prompt=hint,
    )
    return [[(w.get("word", ""), w["start"], w["end"]) for w in (seg.get("words") or [])]
            for seg in res.get("segments", [])]


def _segments_fw(wav16k: Path, hint: str) -> list:
    """faster-whisper на процессоре (int8). Модель качается один раз (~1,6 ГБ) и держится в памяти."""
    global _fw
    from faster_whisper import WhisperModel
    if _fw is None:
        _fw = WhisperModel(FW_MODEL, device="cpu", compute_type="int8",
                           cpu_threads=max(1, (os.cpu_count() or 4)))
    audio, sr = load_wav(wav16k)          # уже 16 кГц моно от ffmpeg — PyAV не нужен
    if sr != 16000:
        raise RuntimeError(f"ожидал 16 кГц, а в файле {sr}")
    segs, _ = _fw.transcribe(audio.astype(np.float32), language="ru", word_timestamps=True,
                             condition_on_previous_text=False, initial_prompt=hint, vad_filter=False)
    return [[(w.word, w.start, w.end) for w in (seg.words or [])] for seg in segs]


def transcribe(wav16k: Path, hint: str = "") -> list[Word]:
    get = _segments_mlx if sys.platform == "darwin" else _segments_fw
    words: list[Word] = []
    for seg in get(wav16k, hint or HINT):
        for raw, s, e in seg:
            txt = (raw or "").strip()
            if not txt:
                continue
            s, e = float(s), float(e)
            if e <= s:
                e = s + 0.08
            words.append(Word(len(words), txt, s, e))
    return words


def plain_text(words: list[Word], para_gap: float = 1.2, para_words: int = 40) -> str:
    """Текст ролика: слова через пробел. Новый абзац — после конца предложения,
    если там была долгая пауза или абзац уже длинный."""
    paras: list[list[str]] = [[]]
    prev: Word | None = None
    for w in words:
        t = w.text.strip()
        if not t:
            continue
        cur = paras[-1]
        if (prev is not None and cur and prev.text.rstrip()[-1:] in ".!?…"
                and (w.start - prev.end >= para_gap or len(cur) >= para_words)):
            paras.append(cur := [])
        cur.append(t)
        prev = w
    text = "\n\n".join(" ".join(p) for p in paras if p)
    return text[:1].upper() + text[1:]


@dataclass
class Phrase:
    i: int
    words: list[Word]

    @property
    def start(self) -> float:
        return self.words[0].start

    @property
    def end(self) -> float:
        return self.words[-1].end

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


def split_phrases(words: list[Word], max_gap: float = 0.55, max_words: int = 14) -> list[Phrase]:
    phrases: list[Phrase] = []
    cur: list[Word] = []
    for w in words:
        if cur and (w.start - cur[-1].end > max_gap or len(cur) >= max_words
                    or cur[-1].text.rstrip()[-1:] in ".!?…"):
            phrases.append(Phrase(len(phrases), cur))
            cur = []
        cur.append(w)
    if cur:
        phrases.append(Phrase(len(phrases), cur))
    return phrases


# ── Совмещение «я» и «экран» по звуку ──────────────────────────────────

@dataclass
class SyncResult:
    offset: float        # время_экрана = время_лица + offset
    confidence: float    # >8 — надёжно, <5 — скорее мимо

    @property
    def ok(self) -> bool:
        return self.confidence >= 6.0


def _envelope(x: np.ndarray, sr: int, out_sr: int = 1000) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, [250, 3500], btype="band", fs=sr, output="sos")
    y = np.abs(sosfiltfilt(sos, x))
    hop = sr // out_sr
    n = len(y) // hop
    env = y[: n * hop].reshape(n, hop).mean(axis=1)
    env = np.log1p(env * 1000)
    env -= np.convolve(env, np.ones(300) / 300, mode="same")   # убираем медленный фон
    return env


def sync_audio(face_wav: Path, screen_wav: Path) -> SyncResult:
    """Ищем сдвиг двумя проходами: грубо по огибающей (1 мс), точно по форме волны."""
    from scipy.signal import correlate
    a, sr = load_wav(face_wav)
    b, sr2 = load_wav(screen_wav)
    assert sr == sr2
    ea, eb = _envelope(a, sr), _envelope(b, sr)
    c = correlate(eb, ea, mode="full", method="fft")
    k = int(np.argmax(c))
    lag_env = k - (len(ea) - 1)
    rest = np.delete(c, slice(max(0, k - 50), k + 50))
    conf = float((c[k] - rest.mean()) / (rest.std() + 1e-9))
    coarse = lag_env / 1000.0

    # уточнение: ±40 мс по самой волне на фрагменте до 60 с
    fine = coarse
    try:
        s0 = max(0, int(-coarse * sr))
        seg_a = a[s0 : s0 + sr * 60]
        margin = int(0.04 * sr)
        start_b = s0 + int(round(coarse * sr))
        if start_b - margin >= 0:
            seg_b = b[start_b - margin: start_b + len(seg_a) + margin]
            if len(seg_b) == len(seg_a) + 2 * margin:
                cc = correlate(seg_b, seg_a, mode="valid", method="fft")
                fine = (start_b - margin + int(np.argmax(np.abs(cc))) - s0) / sr
    except Exception:
        pass
    return SyncResult(offset=float(fine), confidence=conf)


# ── Активность экрана ──────────────────────────────────────────────────

class ScreenActivity:
    """Где и когда на записи экрана что-то меняется (по 4 кадрам в секунду)."""

    RATE = 4
    GW, GH = 192, 120

    def __init__(self, path: str, src_w: int, src_h: int):
        self.src_w, self.src_h = src_w, src_h
        gh = int(round(self.GW * src_h / src_w / 2) * 2)
        self.GH = gh
        cmd = ["ffmpeg", "-v", "error", "-i", path, "-vf",
               f"fps={self.RATE},scale={self.GW}:{gh},format=gray", "-f", "rawvideo", "-"]
        raw = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
        frames = np.frombuffer(raw, np.uint8)
        n = len(frames) // (self.GW * gh)
        frames = frames[: n * self.GW * gh].reshape(n, gh, self.GW).astype(np.int16)
        if n < 2:
            self.diff = np.zeros((1, gh, self.GW), np.float32)
        else:
            d = np.abs(np.diff(frames, axis=0)) > 14
            self.diff = np.concatenate([d[:1], d]).astype(np.float32)
        self.score = self.diff.mean(axis=(1, 2))

    def _slice(self, t0: float, t1: float) -> slice:
        a = max(0, int(t0 * self.RATE))
        b = max(a + 1, int(np.ceil(t1 * self.RATE)))
        return slice(a, min(b, len(self.score)))

    def activity(self, t0: float, t1: float) -> float:
        s = self.score[self._slice(t0, t1)]
        return float(s.mean()) if len(s) else 0.0

    def focus(self, t0: float, t1: float) -> tuple[float, float, float]:
        """Центр изменений (0..1, 0..1) и рекомендуемый зум 1.0–1.5."""
        m = self.diff[self._slice(t0 - 0.5, t1 + 0.5)].sum(axis=0)
        total = m.sum()
        if total < 20:
            return 0.5, 0.5, 1.0
        ys, xs = np.nonzero(m)
        wts = m[ys, xs]
        cx = float((xs * wts).sum() / wts.sum()) / self.GW
        cy = float((ys * wts).sum() / wts.sum()) / self.GH
        # насколько кучно: 10–90 перцентили по осям
        x10, x90 = np.percentile(xs, [10, 90]) / self.GW
        y10, y90 = np.percentile(ys, [10, 90]) / self.GH
        spread_x, spread_y = x90 - x10, y90 - y10
        # окно сплита 1080:960; при зуме z видна доля высоты 1/z
        win_h = 1.0
        win_w = (1080 / 960) * self.src_h / self.src_w
        zoom = 1.0
        for z in (1.5, 1.3, 1.15):
            if spread_x <= win_w / z * 0.9 and spread_y <= win_h / z * 0.9:
                zoom = z
                break
        return cx, cy, zoom


# ── Лицо ────────────────────────────────────────────────────────────────

def face_center(video: str, duration: float, tmp: Path) -> tuple[float, float]:
    """Средний центр лица по 8 кадрам (0..1). Если лица нет — центр чуть выше середины."""
    try:
        import cv2
    except ImportError:          # opencv не обязателен: селфи почти всегда по центру
        return 0.5, 0.42
    casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    pts = []
    for k in range(8):
        t = duration * (k + 0.5) / 8
        f = tmp / f"face_{k}.jpg"
        try:
            grab_frame(video, t, f)
        except Exception:
            continue
        img = cv2.imread(str(f))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = casc.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
        if len(faces):
            x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
            pts.append(((x + w / 2) / img.shape[1], (y + h / 2) / img.shape[0]))
    if not pts:
        return 0.5, 0.42
    arr = np.array(pts)
    return float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))


def prepare_audio(video: str, out_dir: Path, name: str) -> Path:
    return extract_wav(video, out_dir / f"{name}_16k.wav", 16000)
