"""Append-only JSONL trace of the labeling requests (--trace)."""
import json
import os
import threading
import time


class Tracer:
    _lock = threading.Lock()

    def __init__(self, path, run_id=""):
        self.path = path
        self.run_id = run_id or time.strftime("%Y%m%d_%H%M%S")
        d = os.path.dirname(os.path.abspath(path))
        if d:
            os.makedirs(d, exist_ok=True)

    def log(self, sample, stage, **fields):
        rec = {
            "run_id": self.run_id,
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "sample": str(sample),
            "stage": stage,
        }
        rec.update(fields)
        line = json.dumps(rec, ensure_ascii=False, default=str) + "\n"
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line)
