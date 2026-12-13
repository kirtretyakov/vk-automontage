"""Полный прогон: исходники → готовый ролик. Каждый шаг пишет прогресс в job."""
from __future__ import annotations

import json
import shutil
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import analysis, broll, edit, planner, sound
from .media import FPS, SR, extract_wav, probe

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work"
DONE = ROOT / "готово"
CACHE = ROOT / "cache"
FONTS = ROOT / "assets" / "fonts"
CONFIG = ROOT / "config.json"
TEXT_FILE = "text.txt"            # текст ролика в work/<id>/ (копия — рядом с роликом в «готово»)

STEPS = ["Подготовка", "Распознаю речь", "Совмещаю с экраном", "План вставок",
         "Стоковые вставки", "Монтирую", "Звук и субтитры", "Готово"]


@dataclass
class Options:
    subtitles: bool = True
    cut_pauses: bool = True
    zoom: bool = True
    screen: bool = True
    broll: bool = True
    sfx: bool = True
    usb_audio: bool = True
    music: str | None = None     # свой трек; пусто — случайный из библиотеки
    music_auto: bool = True      # фоновая музыка из assets/music
    sub_y: float = 0.82          # высота субтитров, доля кадра (0 — верх, 1 — низ)


@dataclass
class Job:
    id: str
    face: str
    screen: str | None
    opts: Options
    status: str = "queued"          # queued | running | done | error
    step: int = 0
    step_progress: float = 0.0
    log: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    result: str | None = None
    error: str | None = None
    created: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M"))
    stats: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {"id": self.id, "face": Path(self.face).name,
                "screen": Path(self.screen).name if self.screen else None,
                "status": self.status, "step": self.step, "steps": STEPS,
                "step_progress": self.step_progress, "log": self.log[-40:],
                "warnings": self.warnings, "result": self.result,
                "error": self.error, "created": self.created, "stats": self.stats}

    def say(self, msg: str) -> None:
        self.log.append(f"{datetime.now():%H:%M:%S}  {msg}")

    def go(self, step: int) -> None:
        self.step, self.step_progress = step, 0.0
        self.say(STEPS[step] + "…")


def run_job(job: Job, settings: dict) -> None:
    t_start = time.time()
    job.status = "running"
    work = WORK / job.id
    work.mkdir(parents=True, exist_ok=True)
    try:
        _run(job, settings, work)
        job.status = "done"
        job.stats["render_sec"] = round(time.time() - t_start)
        job.say(f"Готово за {job.stats['render_sec']} с")
    except Exception as e:  # noqa: BLE001
        job.status = "error"
        job.error = str(e)
        job.say("Ошибка: " + str(e).splitlines()[0])
        (work / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        (work / "job.json").write_text(json.dumps(job.to_json(), ensure_ascii=False, indent=1), encoding="utf-8")


def _run(job: Job, settings: dict, work: Path) -> None:
    o = job.opts
    # 0. Подготовка
    job.go(0)
    face = probe(job.face)
    if not face.has_audio:
        raise RuntimeError("В видео со мной нет звука — нечего распознавать")
    if face.hdr:
        job.warnings.append("Видео снято в HDR — цвета могут слегка поблёкнуть. "
                            "В настройках камеры айфона лучше выключить «HDR-видео».")
    scr = probe(job.screen) if (job.screen and o.screen) else None
    if scr and not scr.has_audio:
        job.warnings.append("В записи экрана нет звука — не могу совместить по голосу, экран не вставляю.")
        scr = None
    job.stats.update(face_sec=round(face.duration, 1))
    face16 = extract_wav(job.face, work / "face_16k.wav")
    job.step_progress = 1

    # 1. Речь
    job.go(1)
    words = analysis.transcribe(face16)
    if not words:
        raise RuntimeError("Не нашёл речи в видео")
    phrases = analysis.split_phrases(words)
    (work / "transcript.json").write_text(json.dumps(
        [{"i": w.i, "w": w.text, "s": round(w.start, 3), "e": round(w.end, 3)} for w in words],
        ensure_ascii=False), encoding="utf-8")
    job.say(f"Распознал {len(words)} слов, {len(phrases)} фраз")

    # 2. Совмещение с экраном
    job.go(2)
    act, offset = None, 0.0
    if scr:
        scr16 = extract_wav(job.screen, work / "screen_16k.wav")
        sync = analysis.sync_audio(face16, scr16)
        job.stats.update(sync_offset=round(sync.offset, 3), sync_conf=round(sync.confidence, 1))
        if not sync.ok:
            job.warnings.append(
                f"Не уверен, что записи совпадают по звуку (надёжность {sync.confidence:.1f}). "
                "Экран не вставляю. Проверь, что они писались одновременно и на обеих есть голос.")
            scr = None
        else:
            offset = sync.offset
            job.say(f"Экран сдвинут на {offset:+.2f} с относительно меня (надёжность {sync.confidence:.0f})")
            job.step_progress = 0.5
            act = analysis.ScreenActivity(job.screen, scr.width, scr.height)
    else:
        job.say("Записи экрана нет — ролик «говорящая голова»")
    job.step_progress = 1

    def has_screen_at(p: analysis.Phrase) -> bool:
        return scr is not None and p.start + offset >= 0 and p.end + offset <= scr.duration

    # 3. План
    job.go(3)
    want_broll = o.broll and bool(settings.get("pexels_key"))
    if o.broll and not want_broll:
        job.warnings.append("Нет ключа Pexels — стоковые вставки пропущены (Настройки).")
    plan = planner.plan_by_rules(phrases, act, offset, scr.duration if scr else 0, want_broll)
    plan = planner.validate(plan, phrases, words, has_screen_at)
    if not o.screen:
        plan.screen = []
    (work / "plan.json").write_text(json.dumps(plan.to_json(), ensure_ascii=False, indent=1), encoding="utf-8")
    job.say(f"Экран: {len(plan.screen)} показов, сток: {len(plan.broll)}"
            + (" (" + ", ".join(q for _, q in plan.broll) + ")" if plan.broll else ""))

    # 4. Сток
    job.go(4)
    broll_files: list[tuple[int, Path]] = []
    for k, (wi, q) in enumerate(plan.broll):
        try:
            f = broll.fetch(q, settings["pexels_key"], CACHE / "pexels")
            if f:
                broll_files.append((wi, f))
                job.say(f"Сток «{q}» ✓")
            else:
                job.say(f"Сток «{q}» — ничего не нашлось")
        except Exception as e:  # noqa: BLE001
            job.warnings.append(f"Pexels: {str(e)[:120]}")
            break
        job.step_progress = (k + 1) / max(1, len(plan.broll))

    # 5. Монтаж
    job.go(5)
    phrase_of = {w.i: p.i for p in phrases for w in p.words}
    tl = edit.cut_pauses(words, plan.drop_phrases, phrase_of, face.duration, enabled=o.cut_pauses)
    if not tl.segs:
        raise RuntimeError("После резки ничего не осталось")
    inserts: list[edit.Insert] = []
    for a, b in plan.screen:
        t0, t1 = phrases[a].start - 0.05, phrases[b].end + 0.09
        ins = edit.Insert("screen", tl.f2o(t0), tl.f2o(t1))
        ins.focus = act.focus(t0 + offset, t1 + offset) if act else (0.5, 0.5, 1.0)
        inserts.append(ins)
    for wi, f in broll_files:
        o0 = tl.f2o(words[wi].start)
        inserts.append(edit.Insert("broll", o0, o0 + int(1.9 * FPS), src=str(f)))
    edit.add_inserts(tl, inserts)
    edit.build_pieces(tl)
    if not o.zoom:
        for p in tl.pieces:
            p.zoom = 1.0
    job.stats.update(out_sec=round(tl.frames / FPS, 1), pieces=len(tl.pieces),
                     screen_inserts=sum(i.kind == "screen" for i in tl.inserts),
                     broll_inserts=sum(i.kind == "broll" for i in tl.inserts))
    job.say(f"Ролик {tl.frames / FPS:.1f} с из {face.duration:.1f} с, кусков: {len(tl.pieces)}")
    text = analysis.plain_text([w for w, _, _ in tl.words])
    _write_text(work / TEXT_FILE, text)
    face_c = analysis.face_center(job.face, face.duration, work)
    src = edit.Sources(face=job.face, face_w=face.width, face_h=face.height, face_center=face_c)
    if scr:
        src.screen, src.screen_w, src.screen_h, src.offset = job.screen, scr.width, scr.height, offset

    def prog(d, n):
        job.step_progress = d / n
    video = edit.render_video(tl, src, work, prog)

    # 6. Звук и субтитры
    job.go(6)
    # USB-голос берём, только если запись экрана покрывает все оставленные куски
    use_usb = (scr is not None and o.usb_audio
               and tl.segs[0].f0 / FPS + offset >= 0
               and tl.segs[-1].f1 / FPS + offset <= scr.duration)
    if use_usb:
        voice_src = extract_wav(job.screen, work / "voice_src.wav", SR)
        voice_off = offset
        job.say("Голос беру с USB-микрофона (запись экрана)")
    else:
        voice_src = extract_wav(job.face, work / "voice_src.wav", SR)
        voice_off = 0.0
    music = o.music
    if not music and o.music_auto:
        picked = sound.pick_music(sound.load_recent(CONFIG))
        music = str(picked) if picked else None
    audio, ainfo = edit.build_audio(tl, voice_src, voice_off, work, sfx=o.sfx, music=music)
    if ainfo.get("music"):
        job.stats["music"] = Path(ainfo["music"]).stem.split("_", 1)[-1].replace("_", " ")
        job.say(f"Музыка: {job.stats['music']} (с {ainfo['music_start']:.0f} с)")
        if not o.music:
            sound.save_recent(CONFIG, ainfo["music"])
    if ainfo.get("sfx"):
        job.say("Звуки вставок: " + ", ".join(n.split("_", 1)[-1] for n in ainfo["sfx"]))
    job.step_progress = 0.4
    subs = edit.build_subs(tl, plan.highlight_words, work / "subs.ass", o.sub_y) if o.subtitles else None
    DONE.mkdir(exist_ok=True)
    stem = datetime.now().strftime("%Y-%m-%d_%H-%M") + "_" + Path(job.face).stem[:40]
    out = DONE / f"{stem}.mp4"
    edit.finalize(video, audio, subs, FONTS, out)
    job.result = str(out)
    _write_text(out.with_suffix(".txt"), text)
    job.say(f"Текст ролика: {out.with_suffix('.txt').name}")
    job.go(7)
    job.step_progress = 1
    shutil.rmtree(work / "pieces", ignore_errors=True)


def _write_text(path: Path, text: str) -> None:
    # с BOM: Блокнот и Word на Windows сразу открывают русский текст без «кракозябр»
    path.write_text(text + "\n", encoding="utf-8-sig")


def load_text(job: Job) -> tuple[str, str | None] | None:
    """Текст ролика и имя .txt рядом с ним. Для роликов, смонтированных до появления
    текста, собирается из сохранённой расшифровки (transcript.json)."""
    work = WORK / job.id
    f = work / TEXT_FILE
    if f.exists():
        text = f.read_text(encoding="utf-8-sig").strip()
    else:
        tj = work / "transcript.json"
        if not tj.exists():
            return None
        words = [analysis.Word(d["i"], d["w"], d["s"], d["e"])
                 for d in json.loads(tj.read_text(encoding="utf-8"))]
        drop: set[int] = set()
        if (work / "plan.json").exists():
            drop = set(json.loads((work / "plan.json").read_text(encoding="utf-8")).get("drop_phrases", []))
        phrase_of = {w.i: p.i for p in analysis.split_phrases(words) for w in p.words}
        text = analysis.plain_text(edit.kept_words(words, drop, phrase_of))
        _write_text(f, text)
    beside = Path(job.result).with_suffix(".txt") if job.result and Path(job.result).exists() else None
    if beside and not beside.exists():
        _write_text(beside, text)
    return text, beside.name if beside else None
