"""Библиотеки звуков: фоновая музыка и звуки вставок (assets/music, assets/sfx)."""
from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path

import numpy as np

from .media import SR

ASSETS = Path(__file__).resolve().parent.parent / "assets"
MUSIC_DIR = ASSETS / "music"
SFX_DIR = ASSETS / "sfx"
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}


def decode(path: str | Path, seconds: float | None = None, start: float = 0.0) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error"]
    if start > 0:
        cmd += ["-ss", f"{start:.2f}"]
    cmd += ["-i", str(path)]
    if seconds:
        cmd += ["-t", f"{seconds:.2f}"]
    cmd += ["-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def duration(path: str | Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                          str(path)], capture_output=True, text=True).stdout
    try:
        return float(out.strip())
    except ValueError:
        return 0.0


# ── Музыка ─────────────────────────────────────────────────────────────

def music_tracks() -> list[Path]:
    return sorted(p for p in MUSIC_DIR.glob("*") if p.suffix.lower() in AUDIO_EXT)


def pick_music(recent: list[str], avoid_last: int = 5) -> Path | None:
    """Случайный трек, которого не было в последних N роликах."""
    tracks = music_tracks()
    if not tracks:
        return None
    fresh = [t for t in tracks if t.name not in recent[-avoid_last:]]
    return random.choice(fresh or tracks)


def music_bed(path: str | Path, length: int, voice: np.ndarray) -> tuple[np.ndarray, float]:
    """Подложка нужной длины: случайный старт, тихо, приглушается под голосом.
    Возвращает (звук, секунда старта в треке)."""
    need = length / SR
    total = duration(path)
    start = 0.0
    if total > need + 8:
        start = random.uniform(min(5.0, total - need), total - need - 2)   # не с самого начала — живее
    m = decode(path, need + 0.5, start)
    if len(m) < length:                                    # короткий трек — по кругу
        reps = int(np.ceil(length / max(1, len(m))))
        m = np.tile(m, reps)
    m = m[:length]
    rms = float(np.sqrt(np.mean(m ** 2))) + 1e-9
    m = m / rms * 0.028                                     # ≈ −31 dBFS: на ~17–22 дБ тише голоса
    # приглушение под речью: огибающая голоса (сглаженная, 0.3 с)
    hop = SR // 50
    n = len(voice) // hop
    env = np.sqrt(np.mean(voice[: n * hop].reshape(n, hop) ** 2, axis=1))
    speaking = (env > 0.02).astype(np.float32)
    k = np.ones(15) / 15
    speaking = np.convolve(speaking, k, mode="same")
    gain = 1.0 - 0.45 * np.clip(speaking, 0, 1)            # под голосом ещё ≈ −5 дБ
    gain = np.repeat(gain, hop)
    gain = np.pad(gain, (0, max(0, length - len(gain))), mode="edge")[:length]
    m *= gain
    fade_in, fade_out = int(1.0 * SR), int(1.8 * SR)
    m[:fade_in] *= np.linspace(0, 1, fade_in)
    m[-fade_out:] *= np.linspace(1, 0, fade_out)
    return m.astype(np.float32), start


# ── Звуки вставок ──────────────────────────────────────────────────────

class SfxBank:
    """Звуки по категориям; один и тот же не повторяется подряд (без повтора из последних 4)."""

    def __init__(self, root: Path = SFX_DIR, seed: int | None = None):
        self.rng = random.Random(seed)
        self.files: dict[str, list[Path]] = {}
        for d in root.glob("*"):
            if d.is_dir():
                fs = sorted(p for p in d.glob("*") if p.suffix.lower() in AUDIO_EXT)
                if fs:
                    self.files[d.name] = fs
        self.cache: dict[Path, tuple[np.ndarray, int]] = {}
        self.recent: list[Path] = []

    def __bool__(self) -> bool:
        return bool(self.files)

    def _load(self, p: Path) -> tuple[np.ndarray, int]:
        if p not in self.cache:
            x = decode(p, 2.0)
            if len(x) == 0:
                x = np.zeros(10, np.float32)
            x = x / (np.abs(x).max() + 1e-9)
            # точка привязки: у щелчков и попов — начало звука, у вжухов — пик громкости
            env = np.abs(x)
            onset = int(np.argmax(env > 0.08))
            hop = SR // 100
            n = max(1, len(x) // hop)
            peak = int(np.argmax(np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1)))) * hop
            self.cache[p] = (x, onset if p.parent.name in ("click", "pop") else peak)
        return self.cache[p]

    def pick(self, *cats: str) -> tuple[np.ndarray, int, str] | None:
        pool = [p for c in cats for p in self.files.get(c, [])]
        if not pool:
            return None
        fresh = [p for p in pool if p not in self.recent[-4:]] or pool
        p = self.rng.choice(fresh)
        self.recent.append(p)
        x, anchor = self._load(p)
        return x, anchor, p.stem


def load_recent(config: Path) -> list[str]:
    try:
        return json.loads(config.read_text(encoding="utf-8")).get("music_recent", [])
    except Exception:  # noqa: BLE001
        return []


def save_recent(config: Path, name: str) -> None:
    try:
        d = json.loads(config.read_text(encoding="utf-8")) if config.exists() else {}
    except Exception:  # noqa: BLE001
        d = {}
    d["music_recent"] = (d.get("music_recent", []) + [name])[-20:]
    config.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
