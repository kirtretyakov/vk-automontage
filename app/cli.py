"""Запуск без панели: python -m app.cli я.mp4 [экран.mp4] [--no-broll]"""
import argparse
import json
import threading
import time
import uuid

from .pipeline import Job, Options, run_job
from .server import load_settings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("face")
    ap.add_argument("screen", nargs="?")
    ap.add_argument("--no-broll", action="store_true")
    a = ap.parse_args()
    settings = load_settings()
    job = Job(uuid.uuid4().hex[:8], a.face, a.screen, Options(broll=not a.no_broll))
    th = threading.Thread(target=run_job, args=(job, settings))
    th.start()
    seen = 0
    while th.is_alive() or seen < len(job.log):
        for line in job.log[seen:]:
            print(line, flush=True)
        seen = len(job.log)
        time.sleep(0.3)
    for w in job.warnings:
        print("⚠", w)
    print(json.dumps({"status": job.status, "result": job.result, "error": job.error,
                      "stats": job.stats}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
