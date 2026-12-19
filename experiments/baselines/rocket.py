"""ROCKET (random convolution kernels + ridge classifier) on the reason task: Label and Action, no Thought.

python experiments/baselines/rocket.py --kind uni --max_train 100000
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from experiments.baselines.detectors import window
from experiments.evaluation import data, metrics


def make_kernels(n, seed):
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for _ in range(n):
        length, dilation = int(rng.choice([7, 9, 11])), int(rng.choice([1, 2, 4, 8]))
        w = rng.normal(size=length)
        groups[(length, dilation)].append((w - w.mean(), rng.uniform(-1, 1)))
    return [(length, dilation, np.stack([w for w, _ in ks]), np.array([b for _, b in ks]))
            for (length, dilation), ks in sorted(groups.items())]


def batches(idx, xs, max_series):
    """idx split into runs of windows with at most max_series channels in all (at least one window each)."""
    part, n = [], 0
    for i in idx:
        if part and n + xs[i].shape[1] > max_series:
            yield part
            part, n = [], 0
        part.append(i)
        n += xs[i].shape[1]
    if part:
        yield part


def features(records, kind, kernels, max_series=8192):
    """(records, features): per kernel the share of positive outputs and the max, pooled over channels."""
    import torch
    torch.set_grad_enabled(False)
    conv = [(torch.tensor(w, dtype=torch.float32)[:, None, :], torch.tensor(b, dtype=torch.float32), l, d)
            for l, d, w, b in kernels]
    by_shape = defaultdict(list)
    xs = [window(r, kind) for r in records]
    for i, x in enumerate(xs):
        by_shape[len(x)].append(i)
    width = sum(len(b) for _, b, _, _ in conv) * 2
    out = np.zeros((len(records), width * (2 if kind == "multi" else 1)), dtype=np.float32)
    for length, idx in by_shape.items():
        for part in batches(idx, xs, max_series):
            series = np.concatenate([xs[i].T for i in part])
            owner = np.repeat(np.arange(len(part)), [xs[i].shape[1] for i in part])
            t = torch.tensor(series, dtype=torch.float32)[:, None, :]
            feats = []
            for w, b, l, d in conv:
                y = torch.nn.functional.conv1d(t, w, b, padding=(l - 1) * d // 2, dilation=d)
                feats += [(y > 0).float().mean(-1), y.amax(-1)]
            f = torch.cat(feats, 1).numpy()
            if kind == "uni":
                out[part] = f
            else:
                mean = np.zeros((len(part), width), dtype=np.float32)
                np.add.at(mean, owner, f)
                mean /= np.bincount(owner, minlength=len(part))[:, None]
                big = np.full((len(part), width), -np.inf, dtype=np.float32)
                np.maximum.at(big, owner, f)
                out[part] = np.hstack([mean, big])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kind", required=True, choices=["uni", "multi"])
    ap.add_argument("--data", default="day3/TSAR-1M", help="TSAR-1M folder (with data/) or Hugging Face dataset id")
    ap.add_argument("--max_train", type=int, default=100000, help="training records, drawn per (dataset, category)")
    ap.add_argument("--max_test", type=int, default=0, help="test records, drawn per (dataset, category); 0 = all")
    ap.add_argument("--kernels", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="", help="default results/baseline/<kind>/ROCKET")
    args = ap.parse_args()
    from sklearn.linear_model import RidgeClassifierCV
    from sklearn.preprocessing import StandardScaler

    out = args.out or os.path.join(data.ROOT, "results", "baseline", args.kind, "ROCKET")
    os.makedirs(out, exist_ok=True)
    kernels = make_kernels(args.kernels, args.seed)
    train = data.stratified(data.load_records(args.data, args.kind, "train"), args.max_train, args.seed)
    test = data.stratified(data.load_records(args.data, args.kind, "test"), args.max_test, args.seed)
    xtr = features(train, args.kind, kernels)
    print("train features %s" % (xtr.shape,), flush=True)
    scaler = StandardScaler().fit(xtr)
    clf = RidgeClassifierCV(alphas=np.logspace(-1, 4, 11)).fit(scaler.transform(xtr), [int(r["ActionID"]) for r in train])
    del xtr
    names = {v[0]: k for k, v in data.PROMPTS[args.kind].ANOMALY_DICT.items()}
    preds = {}
    for s in range(0, len(test), 20000):
        part = test[s:s + 20000]
        for rec, pid in zip(part, clf.predict(scaler.transform(features(part, args.kind, kernels)))):
            preds[rec["key"]] = {"key": rec["key"], "Thought": "", "Action": names[int(pid)], "ActionID": int(pid),
                                 "Channels": None, "Pattern": None, "raw": ""}
    with open(os.path.join(out, "predictions.jsonl"), "w", encoding="utf-8") as f:
        for rec in test:
            f.write(json.dumps(preds[rec["key"]]) + "\n")
    with open(os.path.join(out, "infer_config.json"), "w", encoding="utf-8") as f:
        json.dump(dict(vars(args), task="reason", model="ROCKET", alpha=float(clf.alpha_),
                       train_records=len(train)), f, indent=2)
    report = metrics.score(args.kind, test, preds, text=False)
    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(metrics.summary(report), flush=True)


if __name__ == "__main__":
    main()
