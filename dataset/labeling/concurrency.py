"""Thread pool, per-thread API clients and periodic saving for the labeling scripts."""
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from dataset.model.api_model import APIModel


class ThreadLocalAPI:
    """One APIModel per worker thread, since each keeps the details of its last call."""

    def __init__(self, model_name, provider):
        self.model_name = model_name
        self.provider = provider
        self.local = threading.local()

    def get(self):
        if not hasattr(self.local, "api"):
            self.local.api = APIModel(self.model_name, provider=self.provider)
        return self.local.api


class PeriodicSaver:
    """Atomically write `obj` to `path` every `every` results or `interval` seconds."""

    def __init__(self, path, obj, order=None, every=100, interval=60.0, indent=4):
        self.path, self.obj, self.order = path, obj, order
        self.every, self.interval, self.indent = every, interval, indent
        self.pending = 0
        self.last = time.time()

    def add(self):
        self.pending += 1
        if self.pending >= self.every or time.time() - self.last >= self.interval:
            self.flush()

    def flush(self):
        out = self.obj
        if self.order:
            out = {}
            for split, recs in self.obj.items():
                ids = [i for i in self.order.get(split, []) if i in recs]
                seen = set(ids)
                ids += [i for i in recs if i not in seen]
                out[split] = {i: recs[i] for i in ids}
        with open(self.path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(out, f, indent=self.indent, ensure_ascii=False)
        os.replace(self.path + ".tmp", self.path)
        self.pending = 0
        self.last = time.time()


def run_parallel(tasks, worker, on_result, workers, desc=""):
    """Run worker(*task) for every task with `workers` threads."""
    if not tasks:
        return True
    pool = ThreadPoolExecutor(max_workers=workers)
    futures = {pool.submit(worker, *t): t for t in tasks}
    handled = set()

    def handle(fut):
        handled.add(fut)
        try:
            res = fut.result()
        except Exception as e:
            print("\n[error] %s: %s: %s" % (futures[fut], type(e).__name__, e))
            return
        on_result(futures[fut], res)

    try:
        for fut in tqdm(as_completed(futures), total=len(futures), desc=desc):
            handle(fut)
    except KeyboardInterrupt:
        print("\ninterrupted: waiting for the running requests to finish, then saving "
              "(press Ctrl-C again to save right away)")
        try:
            pool.shutdown(wait=True, cancel_futures=True)
        except KeyboardInterrupt:
            print("\nnot waiting for the running requests; saving what has finished")
            pool.shutdown(wait=False, cancel_futures=True)
        for fut in futures:
            if fut not in handled and fut.done() and not fut.cancelled():
                handle(fut)
        return False
    pool.shutdown(wait=True)
    return True
