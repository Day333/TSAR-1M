"""Analyses of finished runs (folders with infer_config.json and predictions.jsonl).

python experiments/evaluation/analysis.py thought_location <run> [<run> ...] --out thought_location.json
python experiments/evaluation/analysis.py difficulty <run> [<run> ...] --out difficulty.json
python experiments/evaluation/analysis.py truncate <run> --tokens 512 --out <new run>
python experiments/evaluation/analysis.py unfinished <run> --tokens 1024 --out <new run>
python experiments/evaluation/analysis.py subset <run> --sample 2000 --out <new run>
python experiments/evaluation/analysis.py metric_check <run> [<run> ...] --sample 3000 --out metric_check.json
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from experiments.evaluation import data, metrics
from dataset.labeling.multi_fields import channel_names

_NUM = r"\d+(?!\.\d)"
_MENTION = re.compile(r"\b(?:indices|index|points?|positions?|time ?steps?|steps?)\s+(%s(?:\s*(?:-|–|—|to|through|,|"
                      r"and|or)\s*%s)*)" % (_NUM, _NUM), re.I)
_SPAN = re.compile(r"(%s)\s*(?:-|–|—|to|through)\s*(%s)|(%s)" % (_NUM, _NUM, _NUM))
_records = {}


def load_run(run):
    """(folder, infer_config, {key: prediction}, test records with MaskLabel, as the run sampled them)."""
    with open(os.path.join(run, "infer_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    key = (cfg["data"], cfg["kind"])
    if key not in _records:
        _records[key] = data.load_records(cfg["data"], cfg["kind"], "test", ["MaskLabel"])
    records = data.stratified(_records[key], cfg.get("max_test", 0), cfg.get("seed", 42))
    return cfg, data.read_predictions(os.path.join(run, "predictions.jsonl")), records


def truth(rec):
    return [i for i, v in enumerate(rec["MaskLabel"]) if v]


def mentioned(text, length):
    """Indices that a Thought names after words such as index, indices, point or time step."""
    found = set()
    for group in _MENTION.findall(text or ""):
        for a, b, single in _SPAN.findall(group):
            lo, hi = (int(single), int(single)) if single else sorted((int(a), int(b)))
            found.update(range(max(lo, 0), min(hi, length - 1) + 1))
    return found


def location_of_thoughts(rows, thoughts):
    """On anomalous records: share of Thoughts naming any index, share naming a true one, mean share of true ones."""
    named = hit = 0
    share = []
    for rec, text in zip(rows, thoughts):
        idx = mentioned(text, len(rec["MaskLabel"]))
        if idx:
            both = len(idx & set(truth(rec)))
            named, hit = named + 1, hit + (both > 0)
            share.append(both / len(idx))
    n = len(rows) or 1
    return {"n": len(rows), "mention": metrics._round(named / n), "hit": metrics._round(hit / n),
            "precision": metrics._round(np.mean(share) if share else 0.0)}


def thought_location(args):
    out = {}
    for run in args.runs:
        cfg, preds, records = load_run(run)
        rows = [r for r in records if r["Label"] != "Normal"]
        out[run] = {"kind": cfg["kind"],
                    "pred": location_of_thoughts(rows, [(preds.get(r["key"]) or {}).get("Thought") for r in rows]),
                    "gold": location_of_thoughts(rows, [r["Thought"] for r in rows])}
        print(run, out[run], flush=True)
    return out


def buckets(rec, kind):
    """Group of a record for each feature; Normal records only get the group normal."""
    idx = truth(rec)
    if not idx:
        return {"label": "normal"}
    ratio, n = len(idx) / len(rec["MaskLabel"]), len(rec["MaskLabel"])
    runs = 1 + sum(b != a + 1 for a, b in zip(idx, idx[1:]))
    out = {"label": "anomaly",
           "ratio": "<=5%" if ratio <= 0.05 else "5-20%" if ratio <= 0.2 else "20-50%" if ratio <= 0.5 else ">50%",
           "runs": "1" if runs == 1 else "2-3" if runs <= 3 else ">=4",
           "edge": "yes" if idx[0] == 0 or idx[-1] == n - 1 else "no"}
    if kind == "multi":
        c = len(channel_names(rec["Observation"]))
        out["channels"] = "2" if c <= 2 else "3-9" if c < 10 else "10-29" if c < 30 else ">=30"
    return out


def difficulty(args):
    out = {}
    for run in args.runs:
        cfg, preds, records = load_run(run)
        groups = defaultdict(lambda: defaultdict(list))
        for rec in records:
            p = preds.get(rec["key"]) or {}
            pid = p.get("ActionID")
            right = pid is not None and int(pid) == int(rec["ActionID"])
            label_right = pid is not None and (int(pid) != 0) == (rec["Label"] != "Normal")
            for feature, group in buckets(rec, cfg["kind"]).items():
                groups[feature][group].append((right, label_right))
        out[run] = {"kind": cfg["kind"], "groups": {
            feature: {g: {"n": len(v), "action_accuracy": metrics._round(np.mean([a for a, _ in v])),
                          "label_accuracy": metrics._round(np.mean([b for _, b in v]))} for g, v in sorted(gs.items())}
            for feature, gs in groups.items()}}
        print(run, "done", flush=True)
    return out


def move_indices(text, length):
    """The Thought with every index it names moved by half the window: the same words, the wrong place."""
    def move(m):
        head = m.group(0)[:m.start(1) - m.start(0)]
        return head + re.sub(_NUM, lambda n: str((int(n.group(0)) + length // 2) % length), m.group(1))
    return _MENTION.sub(move, text)


def _pick(pool, ok, rng, tries=200):
    for _ in range(tries):
        r = pool[int(rng.integers(len(pool)))]
        if ok(r):
            return r
    return None


def reference_check(records, n, device):
    """ThoughtSim of each gold Thought (anchor) against other gold Thoughts that share less and less with it."""
    rng = np.random.default_rng(0)
    anchors = [r for r in data.stratified(records, n, 0) if r["Thought"]]
    by_both, by_dataset = defaultdict(list), defaultdict(list)
    for r in records:
        if r["Thought"]:
            by_both[(r["Dataset"], r["ActionID"])].append(r)
            by_dataset[r["Dataset"]].append(r)
    pool = [r for r in records if r["Thought"]]
    conditions = {
        "same dataset, same category": lambda a: _pick(by_both[(a["Dataset"], a["ActionID"])],
                                                        lambda r: r["key"] != a["key"], rng),
        "same dataset, other category": lambda a: _pick(by_dataset[a["Dataset"]],
                                                         lambda r: r["ActionID"] != a["ActionID"], rng),
        "other dataset, same category": lambda a: _pick(pool, lambda r: r["Dataset"] != a["Dataset"]
                                                         and r["ActionID"] == a["ActionID"], rng, 2000),
        "other dataset, other category": lambda a: _pick(pool, lambda r: r["Dataset"] != a["Dataset"]
                                                          and r["ActionID"] != a["ActionID"], rng),
    }
    pairs = {}
    for name, pick in conditions.items():
        pairs[name] = [(i, c["Thought"]) for i, a in enumerate(anchors) for c in [pick(a)] if c is not None]
    moved = [(i, move_indices(a["Thought"], len(a["MaskLabel"]))) for i, a in enumerate(anchors)]
    pairs["indices moved"] = [(i, t) for i, t in moved if t != anchors[i]["Thought"]]

    g = metrics._embed([a["Thought"] for a in anchors], device)
    centre = g.mean(0, keepdims=True)
    sims = {}
    for name, rows in pairs.items():
        idx = np.array([i for i, _ in rows])
        sims[name] = dict(zip(idx.tolist(), metrics.centred_cosine(g[idx], metrics._embed([t for _, t in rows], device),
                                                                    centre).tolist()))
        print(name, len(rows), np.mean(list(sims[name].values())), flush=True)

    def wins(a, b):
        both = sorted(set(sims[a]) & set(sims[b]))
        return metrics._round(np.mean([sims[a][i] > sims[b][i] for i in both])) if both else None

    top = "same dataset, same category"
    return {"anchors": len(anchors),
            "conditions": {k: {"n": len(v), "thoughtsim": metrics._round(np.mean(list(v.values())))}
                           for k, v in sims.items()},
            "paired_wins": {"%s > %s" % (a, b): wins(a, b) for a, b in [
                (top, "same dataset, other category"), (top, "other dataset, same category"),
                ("same dataset, other category", "other dataset, other category"),
                ("other dataset, same category", "other dataset, other category")]}}


def metric_check(args):
    """Checks of ThoughtSim without human ratings (see reference_check and the per-run part below)."""
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    device = "cpu"
    out = {"reference": {}, "runs": {}, "run_level": {}}
    for run in args.runs:
        cfg, preds, records = load_run(run)
        rows = data.stratified(records, args.sample, 0)
        sim = metrics.thought_similarities([r["Thought"] or "" for r in rows],
                                           [(preds.get(r["key"]) or {}).get("Thought") or "" for r in rows], device)
        right = np.array([(preds.get(r["key"]) or {}).get("ActionID") is not None
                          and int(preds[r["key"]]["ActionID"]) == int(r["ActionID"]) for r in rows])
        anomalous = np.array([r["Label"] != "Normal" for r in rows])
        located = np.array([bool(mentioned((preds.get(r["key"]) or {}).get("Thought"), len(r["MaskLabel"]))
                                 & set(truth(r))) for r in rows])

        def auc(y, s):
            return metrics._round(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None

        with open(os.path.join(run, "metrics.json"), encoding="utf-8") as f:
            report = json.load(f)
        out["runs"][run] = {
            "kind": cfg["kind"], "n": len(rows), "thoughtsim": metrics._round(sim.mean()),
            "thoughtsim_action_right": metrics._round(sim[right].mean()) if right.any() else None,
            "thoughtsim_action_wrong": metrics._round(sim[~right].mean()) if (~right).any() else None,
            "auc_action_right": auc(right, sim),
            "auc_located": auc(located[anomalous], sim[anomalous]),
            "full_thoughtsim": report["thought"]["thoughtsim"], "full_action_accuracy": report["action"]["accuracy"],
            "full_label_accuracy": report["label"]["accuracy"]}
        print(run, out["runs"][run], flush=True)
    for kind in sorted({v["kind"] for v in out["runs"].values()}):
        rs = [v for v in out["runs"].values() if v["kind"] == kind]
        if len(rs) > 2:
            out["run_level"][kind] = {
                "runs": len(rs),
                "spearman_action_accuracy": metrics._round(spearmanr([v["full_thoughtsim"] for v in rs],
                                                                     [v["full_action_accuracy"] for v in rs])[0]),
                "spearman_label_accuracy": metrics._round(spearmanr([v["full_thoughtsim"] for v in rs],
                                                                    [v["full_label_accuracy"] for v in rs])[0])}
    for (path, kind), records in _records.items():
        out["reference"][kind] = reference_check(records, args.sample, device)
    return out


def tokenizer(cfg, path=""):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path or cfg["model"], trust_remote_code=True)


def write_run(folder, cfg, preds, records, **changes):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "infer_config.json"), "w", encoding="utf-8") as f:
        json.dump(dict(cfg, **changes), f, indent=2)
    with open(os.path.join(folder, "predictions.jsonl"), "w", encoding="utf-8") as f:
        for rec in records:
            if rec["key"] in preds:
                f.write(json.dumps(preds[rec["key"]], ensure_ascii=False) + "\n")


def write_scored_run(folder, cfg, preds, records, **changes):
    """write_run plus its metrics.json; returns the metrics."""
    write_run(folder, cfg, preds, records, **changes)
    report = metrics.score(cfg["kind"], records, preds, text=not cfg.get("no_text_metrics"),
                           task=cfg.get("task", "reason"))
    with open(os.path.join(folder, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def truncate(args):
    run = args.runs[0]
    cfg, preds, records = load_run(run)
    tok, task = tokenizer(cfg, args.tokenizer), cfg.get("task", "reason")
    new, cut = {}, 0
    for rec in records:
        raw = (preds.get(rec["key"]) or {}).get("raw") or ""
        ids = tok(raw, add_special_tokens=False)["input_ids"]
        if len(ids) > args.tokens:
            raw, cut = tok.decode(ids[:args.tokens]), cut + 1
        new[rec["key"]] = data.parse_prediction(cfg["kind"], rec, raw, task)
    report = write_scored_run(args.out, cfg, new, records, max_new_tokens=args.tokens,
                              truncated_from=os.path.abspath(run))
    print("%s: %d answers cut to %d tokens -> %s\n%s" % (run, cut, args.tokens, args.out, metrics.summary(report)))


def subset(args):
    run = args.runs[0]
    cfg, preds, records = load_run(run)
    records = data.stratified(records, args.sample, cfg.get("seed", 42))
    keep = {r["key"]: preds[r["key"]] for r in records if r["key"] in preds}
    report = write_scored_run(args.out, cfg, keep, records, max_test=args.sample, subset_of=os.path.abspath(run))
    print("%s: %d records -> %s\n%s" % (run, len(records), args.out, metrics.summary(report)))


def unfinished(args):
    run = args.runs[0]
    cfg, preds, records = load_run(run)
    tok = tokenizer(cfg, args.tokenizer)
    keep = {}
    for rec in records:
        p = preds.get(rec["key"])
        if p and (not p["raw"] or len(tok(p["raw"], add_special_tokens=False)["input_ids"]) < args.tokens - 4):
            keep[rec["key"]] = p
    write_run(args.out, cfg, keep, records, rerun_from=os.path.abspath(run))
    print("%s: kept %d of %d answers, %d to regenerate -> %s" % (run, len(keep), len(records),
                                                                  len(records) - len(keep), args.out))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["thought_location", "difficulty", "truncate", "unfinished", "subset",
                                        "metric_check"])
    ap.add_argument("runs", nargs="+", help="result folders")
    ap.add_argument("--tokens", type=int, default=0, help="truncate / unfinished: the generation limit")
    ap.add_argument("--tokenizer", default="", help="truncate / unfinished: tokenizer path (default: the run's model)")
    ap.add_argument("--sample", type=int, default=3000,
                    help="metric_check: records per run and anchors per kind; subset: records to keep")
    ap.add_argument("--out", required=True, help="JSON file (thought_location, difficulty) or new run folder")
    args = ap.parse_args()
    if args.command in ("truncate", "unfinished") and (len(args.runs) != 1 or args.tokens <= 0):
        raise SystemExit("%s takes one run and --tokens" % args.command)
    result = globals()[args.command](args)
    if result is not None:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print("written -> %s" % args.out)


if __name__ == "__main__":
    main()
