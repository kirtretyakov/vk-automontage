"""Локальная панель: http://127.0.0.1:8765"""
from __future__ import annotations

import base64
import json
import os
import queue
import subprocess
import sys
import threading
import uuid
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from .media import probe
from .pipeline import DONE, ROOT, WORK, Job, Options, load_text, run_job

CONFIG = ROOT / "config.json"
UPLOADS = ROOT / "uploads"
STATIC = Path(__file__).parent / "static"
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}

app = FastAPI(title="Автомонтаж")
jobs: dict[str, Job] = {}
q: "queue.Queue[str]" = queue.Queue()


def load_settings() -> dict:
    if CONFIG.exists():
        return json.loads(CONFIG.read_text(encoding="utf-8"))
    return {}


def worker():
    while True:
        jid = q.get()
        job = jobs.get(jid)
        if job:
            run_job(job, load_settings())


threading.Thread(target=worker, daemon=True).start()


def load_history():
    if not WORK.exists():
        return
    for jf in sorted(WORK.glob("*/job.json")):
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if d["id"] in jobs:
            continue
        j = Job(d["id"], d["face"], d.get("screen"), Options())
        for k in ("status", "step", "log", "warnings", "result", "error", "created", "stats"):
            setattr(j, k, d.get(k, getattr(j, k)))
        if j.status in ("queued", "running"):
            j.status, j.error = "error", "Прервано: панель была закрыта во время монтажа"
        jobs[j.id] = j


load_history()


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC / "index.html").read_text(encoding="utf-8")


def _file_info(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        raise HTTPException(404, "Файл не найден")
    try:
        info = probe(p)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"Не похоже на видео: {e}") from e
    return {"path": str(p), "name": p.name, "duration": round(info.duration, 1),
            "width": info.width, "height": info.height, "has_audio": info.has_audio, "hdr": info.hdr}


def _pick_windows(prompt: str, music: bool) -> str:
    """Окно «Открыть» Windows через PowerShell. Пустая строка — отмена."""
    exts = "*.mp3;*.wav;*.m4a;*.aac;*.flac;*.ogg" if music else ";".join(f"*{e}" for e in sorted(VIDEO_EXT))
    label = "Аудио" if music else "Видео"
    ps = ("Add-Type -AssemblyName System.Windows.Forms\n"
          "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8\n"
          "$d = New-Object System.Windows.Forms.OpenFileDialog\n"
          f"$d.Title = '{prompt}'\n"
          f"$d.Filter = '{label}|{exts}|Все файлы|*.*'\n"
          "$d.InitialDirectory = [Environment]::GetFolderPath('Desktop')\n"
          "$o = New-Object System.Windows.Forms.Form -Property @{TopMost = $true}\n"
          "if ($d.ShowDialog($o) -eq 'OK') { [Console]::Out.Write($d.FileName) }\n")
    enc = base64.b64encode(ps.encode("utf-16-le")).decode()
    r = subprocess.run(["powershell", "-NoProfile", "-STA", "-ExecutionPolicy", "Bypass",
                        "-EncodedCommand", enc], capture_output=True)
    return r.stdout.decode("utf-8", "replace").strip().lstrip("\ufeff")


def _pick_mac(prompt: str, music: bool) -> str:
    types = '{"public.audio"}' if music else '{"public.movie"}'
    script = (f'POSIX path of (choose file with prompt "{prompt}" of type {types} '
              f'default location (path to desktop folder))')
    r = subprocess.run(["osascript", "-e", "activate", "-e", script],
                       capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


@app.post("/api/pick")
def pick(kind: str = "video"):
    """Родное окно выбора файла (macOS / Windows) — файл не копируется, берём путь."""
    prompt = {"face": "Видео со мной", "screen": "Запись экрана", "music": "Музыка"}.get(kind, "Файл")
    path = (_pick_windows if os.name == "nt" else _pick_mac)(prompt, kind == "music")
    if not path:
        return {"cancelled": True}
    if kind == "music":
        return {"path": path, "name": Path(path).name}
    return _file_info(path)


@app.post("/api/upload")
async def upload(file: UploadFile):
    UPLOADS.mkdir(exist_ok=True)
    ext = Path(file.filename or "video.mp4").suffix.lower()
    if ext not in VIDEO_EXT | {".mp3", ".wav", ".m4a"}:
        raise HTTPException(400, "Нужен видеофайл")
    dst = UPLOADS / f"{uuid.uuid4().hex[:6]}_{Path(file.filename).name}"
    with open(dst, "wb") as fh:
        while chunk := await file.read(1 << 22):
            fh.write(chunk)
    if ext in {".mp3", ".wav", ".m4a"}:
        return {"path": str(dst), "name": file.filename}
    return _file_info(str(dst))


@app.get("/api/frame")
def frame(path: str):
    """Кадр из середины видео, обрезанный под 9:16 как в ролике — для предпросмотра субтитров."""
    from fastapi.responses import Response

    from .edit import cover
    info = probe(path)
    cx, cy = 0.5, 0.42
    vf = cover(info.width, info.height, 540, 960, 1.0, cx, cy, 0.40)
    out = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{info.duration * 0.4:.2f}", "-i", path,
                          "-frames:v", "1", "-vf", vf, "-f", "mjpeg", "-q:v", "4", "-"],
                         capture_output=True).stdout
    if not out:
        raise HTTPException(400, "Не смог взять кадр")
    return Response(out, media_type="image/jpeg")


@app.get("/api/settings")
def get_settings():
    s = load_settings()

    def mask(v: str) -> str:
        return (v[:6] + "…" + v[-4:]) if v and len(v) > 12 else ("задан" if v else "")
    return {"pexels_key": mask(s.get("pexels_key", "")), "has_pexels": bool(s.get("pexels_key"))}


@app.post("/api/settings")
async def set_settings(req: Request):
    body = await req.json()
    s = load_settings()
    v = (body.get("pexels_key") or "").strip()
    if v == "-":
        s.pop("pexels_key", None)
    elif v and "…" not in v:
        s["pexels_key"] = v
    CONFIG.write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8")
    CONFIG.chmod(0o600)
    return get_settings()


@app.post("/api/jobs")
async def create_job(req: Request):
    b = await req.json()
    face = b.get("face")
    if not face or not Path(face).exists():
        raise HTTPException(400, "Выбери видео со мной")
    screen = b.get("screen") or None
    if screen and not Path(screen).exists():
        raise HTTPException(400, "Запись экрана не найдена")
    opts = Options(**{k: v for k, v in (b.get("options") or {}).items() if k in asdict(Options())})
    jid = uuid.uuid4().hex[:8]
    jobs[jid] = Job(jid, face, screen, opts)
    q.put(jid)
    return jobs[jid].to_json()


@app.get("/api/jobs")
def list_jobs():
    return sorted((j.to_json() for j in jobs.values()), key=lambda x: x["created"], reverse=True)[:30]


@app.get("/api/jobs/{jid}")
def get_job(jid: str):
    if jid not in jobs:
        raise HTTPException(404)
    return jobs[jid].to_json()


@app.get("/api/jobs/{jid}/video")
def job_video(jid: str):
    j = jobs.get(jid)
    if not j or not j.result or not Path(j.result).exists():
        raise HTTPException(404)
    return FileResponse(j.result, media_type="video/mp4")


@app.get("/api/jobs/{jid}/text")
def job_text(jid: str):
    j = jobs.get(jid)
    got = load_text(j) if j else None
    if not got:
        raise HTTPException(404, "Расшифровки нет: ролик не дошёл до распознавания речи")
    text, file = got
    return {"text": text, "file": file}


def _show(path: Path, select: bool) -> None:
    """Показать файл (выделив его) или открыть папку: Finder на маке, Проводник на Windows."""
    if os.name == "nt":
        if select:
            subprocess.run(f'explorer /select,"{path}"')
        else:
            os.startfile(str(path))  # noqa: S606
    elif sys.platform == "darwin":
        subprocess.run(["open", "-R", str(path)] if select else ["open", str(path)])
    else:
        subprocess.run(["xdg-open", str(path.parent if select else path)])


@app.post("/api/jobs/{jid}/reveal")
def reveal(jid: str):
    j = jobs.get(jid)
    if j and j.result and Path(j.result).exists():
        _show(Path(j.result), True)
    else:
        DONE.mkdir(exist_ok=True)
        _show(DONE, False)
    return {"ok": True}


def main():
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")


if __name__ == "__main__":
    main()
