"""Обёртки над ffmpeg/ffprobe: свойства файла, извлечение звука, кадры."""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FPS = 30
W, H = 1080, 1920          # итоговый кадр 9:16
SR = 48000                 # частота звука итогового ролика


class MediaError(RuntimeError):
    pass


def run(cmd: list[str], *, capture: bool = False, cwd=None) -> str:
    p = subprocess.run(cmd, stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
                       stderr=subprocess.PIPE, text=True, cwd=cwd)
    if p.returncode != 0:
        tail = "\n".join(p.stderr.strip().splitlines()[-12:])
        raise MediaError(f"ffmpeg упал: {' '.join(cmd[:6])}…\n{tail}")
    return p.stdout if capture else ""


@dataclass
class VideoInfo:
    path: str
    duration: float
    width: int             # уже с учётом поворота (как видит зритель)
    height: int
    fps: float
    has_audio: bool
    hdr: bool

    @property
    def vertical(self) -> bool:
        return self.height > self.width


def probe(path: str | Path) -> VideoInfo:
    out = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams",
               "-show_format", str(path)], capture=True)
    data = json.loads(out)
    v = next((s for s in data["streams"] if s.get("codec_type") == "video"), None)
    if v is None:
        raise MediaError(f"В файле нет видео: {path}")
    has_audio = any(s.get("codec_type") == "audio" for s in data["streams"])
    w, h = int(v["width"]), int(v["height"])
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(float(sd["rotation"]))
    if not rot and "rotate" in v.get("tags", {}):
        rot = int(v["tags"]["rotate"])
    if abs(rot) % 180 == 90:
        w, h = h, w
    num, _, den = (v.get("avg_frame_rate") or "30/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 30.0
    dur = float(data["format"].get("duration") or v.get("duration") or 0)
    hdr = v.get("color_transfer") in ("arib-std-b67", "smpte2084")
    return VideoInfo(str(path), dur, w, h, fps or 30.0, has_audio, hdr)


def extract_wav(src: str | Path, dst: str | Path, sr: int = 16000) -> Path:
    run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1",
         "-ar", str(sr), "-c:a", "pcm_s16le", str(dst)])
    return Path(dst)


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    from scipy.io import wavfile
    sr, data = wavfile.read(str(path))
    data = data.astype(np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if np.abs(data).max() > 2:          # int16 → [-1..1]
        data /= 32768.0
    return data, sr


def save_wav(path: str | Path, data: np.ndarray, sr: int) -> Path:
    from scipy.io import wavfile
    clipped = np.clip(data, -1, 1)
    wavfile.write(str(path), sr, (clipped * 32767).astype(np.int16))
    return Path(path)


def grab_frame(src: str | Path, t: float, dst: str | Path, width: int = 480) -> Path:
    run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", str(src), "-frames:v", "1",
         "-vf", f"scale={width}:-2", str(dst)])
    return Path(dst)


def even(x: float) -> int:
    v = int(round(x))
    return v - (v % 2)
