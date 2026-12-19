"""Unsupervised point detectors (robust z-score, Isolation Forest, matrix-profile discord) on the locate task.

python experiments/baselines/detectors.py --method zscore --kind uni
"""
import argparse
import json
import multiprocessing
import os
import re
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from experiments.evaluation import data, metrics

_CHANNEL = re.compile(r'"[^"]+"\s*:\s*\[([^\]]*)\]')


def window(rec, kind):
    """(time, channels) array, each channel z-scored; nan becomes the channel's mean (0 after scaling)."""
    if kind == "uni":
        x = np.asarray(rec["Observation"], dtype=float)[:, None]
    else:
        x = np.stack([np.array([float(v) for v in m.split(",")]) for m in _CHANNEL.findall(rec["Observation"])], 1)
    with np.errstate(all="ignore"):
        x = (x - np.nanmean(x, 0)) / np.nanstd(x, 0)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def zscore(x):
    med = np.median(x, 0)
    mad = np.median(np.abs(x - med), 0) * 1.4826
    return (np.abs(x - med) / np.where(mad > 0, mad, 1.0)).max(1)


def iforest(x):
    from sklearn.ensemble import IsolationForest
    feats = np.hstack([x, np.vstack([np.zeros((1, x.shape[1])), np.diff(x, axis=0)])])
    return -IsolationForest(n_estimators=100, random_state=0).fit(feats).score_samples(feats)


def discord(x):
    n = len(x)
    m = max(4, n // 8)
    best = np.zeros(n)
    for c in range(x.shape[1]):
        sub = np.lib.stride_tricks.sliding_window_view(x[:, c], m)
        sub = (sub - sub.mean(1, keepdims=True)) / np.where(sub.std(1, keepdims=True) > 0, sub.std(1, keepdims=True), 1)
        d = np.sqrt(np.maximum(((sub[:, None, :] - sub[None, :, :]) ** 2).sum(-1), 0))
        i = np.arange(len(sub))
        d[np.abs(i[:, None] - i[None, :]) < m] = np.inf
        profile = d.min(1)
        profile[~np.isfinite(profile)] = 0
        cover = np.zeros(n)
        for s, v in enumerate(profile):
            cover[s:s + m] = np.maximum(cover[s:s + m], v)
        best = np.maximum(best, cover)
    return best


METHODS = {"zscore": zscore, "iforest": iforest, "discord": discord}


def _score(job):
    method, kind, obs = job
    return METHODS[method](window({"Observation": obs}, kind))


def scores(pool, method, kind, records):
    return pool.map(_score, [(method, kind, r["Observation"]) for r in records], chunksize=64)


def best_threshold(records, score_list):
    """The threshold with the best point F1 over these windows (candidates: quantiles of their scores)."""
    truth = [np.asarray(r["MaskLabel"], bool) for r in records]
    flat = np.concatenate(score_list)
    best, best_f1 = np.inf, -1.0
    for t in np.unique(np.quantile(flat, np.linspace(0.5, 1.0, 101))):
        tp = fp = fn = 0
        for s, y in zip(score_list, truth):
            p = s > t
            tp, fp, fn = tp + int((p & y).sum()), fp + int((p & ~y).sum()), fn + int((~p & y).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 > best_f1:
            best, best_f1 = t, f1
    return float(best), best_f1


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--method", required=True, choices=sorted(METHODS))
    ap.add_argument("--kind", required=True, choices=["uni", "multi"])
    ap.add_argument("--data", default="day3/TSAR-1M", help="TSAR-1M folder (with data/) or Hugging Face dataset id")
    ap.add_argument("--tune", type=int, default=2000, help="train windows per dataset for the threshold")
    ap.add_argument("--max_test", type=int, default=0, help="test records, drawn per (dataset, category); 0 = all")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="", help="default results/locate/baseline/<kind>/<method>")
    args = ap.parse_args()
    out = args.out or os.path.join(data.ROOT, "results", "locate", "baseline", args.kind, args.method)
    os.makedirs(out, exist_ok=True)

    test = data.stratified(data.load_records(args.data, args.kind, "test", ["MaskLabel"]), args.max_test, 42)
    names = sorted({r["Dataset"] for r in test})
    train = defaultdict(list)
    for r in data.load_records(args.data, args.kind, "train", ["MaskLabel"]):
        if r["Dataset"] in names:
            train[r["Dataset"]].append({"Observation": r["Observation"], "MaskLabel": r["MaskLabel"]})
    rng = np.random.default_rng(0)
    for name in names:
        if train.get(name):
            rows = train[name]
            train[name] = [rows[i] for i in sorted(rng.choice(len(rows), min(args.tune, len(rows)), replace=False))]
    pool = multiprocessing.get_context("spawn").Pool(args.workers, maxtasksperchild=5000)
    thresholds = {}
    for name in names:
        rows = train.get(name) or []
        thresholds[name] = best_threshold(rows, scores(pool, args.method, args.kind, rows)) if rows else (np.inf, 0.0)
        print("%s: threshold %.4g, train point F1 %.4f (%d windows)" % (name, *thresholds[name], len(rows)), flush=True)
    del train

    test_scores = scores(pool, args.method, args.kind, test)
    pool.close()
    preds = {}
    for rec, s in zip(test, test_scores):
        preds[rec["key"]] = {"key": rec["key"], "Location": [int(i) for i in np.flatnonzero(s > thresholds[rec["Dataset"]][0])],
                             "raw": ""}
    with open(os.path.join(out, "predictions.jsonl"), "w", encoding="utf-8") as f:
        for rec in test:
            f.write(json.dumps(preds[rec["key"]]) + "\n")
    with open(os.path.join(out, "infer_config.json"), "w", encoding="utf-8") as f:
        json.dump(dict(vars(args), task="locate", model=args.method, seed=42,
                       thresholds={k: v[0] for k, v in thresholds.items()}), f, indent=2)
    report = metrics.score(args.kind, test, preds, task="locate")
    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(metrics.summary(report), flush=True)


if __name__ == "__main__":
    main()
