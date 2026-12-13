"""Стоковые вставки с Pexels (бесплатный ключ: pexels.com/api)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import requests

API = "https://api.pexels.com/videos/search"


def fetch(query: str, key: str, cache_dir: Path, min_dur: float = 3.0) -> Path | None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    slug = hashlib.md5(query.lower().encode()).hexdigest()[:12]
    cached = cache_dir / f"{slug}.mp4"
    if cached.exists() and cached.stat().st_size > 10_000:
        return cached
    for orientation in ("portrait", None):
        params = {"query": query, "per_page": 15, "size": "medium"}
        if orientation:
            params["orientation"] = orientation
        r = requests.get(API, params=params, headers={"Authorization": key}, timeout=20)
        if r.status_code == 401:
            raise RuntimeError("Pexels не принял ключ — проверь его в настройках")
        r.raise_for_status()
        for v in r.json().get("videos", []):
            if v.get("duration", 0) < min_dur:
                continue
            files = [f for f in v.get("video_files", [])
                     if f.get("file_type") == "video/mp4" and f.get("width") and f.get("height")]
            # берём самый маленький файл, который ещё даёт ≥1080 по короткой стороне
            good = [f for f in files if min(f["width"], f["height"]) >= 1080]
            pick = min(good, key=lambda f: f["width"] * f["height"]) if good else \
                max(files, key=lambda f: f["width"] * f["height"], default=None)
            if not pick:
                continue
            with requests.get(pick["link"], stream=True, timeout=60) as d:
                d.raise_for_status()
                tmp = cached.with_suffix(".part")
                with open(tmp, "wb") as fh:
                    for chunk in d.iter_content(1 << 20):
                        fh.write(chunk)
                tmp.replace(cached)
            return cached
    return None
