"""Score predictions on the TSAR-1M test split.

python experiments/evaluation/metrics.py results/llm/uni/<run>/predictions.jsonl --kind uni
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from experiments.evaluation import data

SENTENCE_MODEL = "sentence-transformers/all-mpnet-base-v2"


def _round(x):
    return round(float(x), 4)


def label_scores(gold, pred):
    """gold / pred: 1 = Anomaly, 0 = Normal, -1 = no answer (wrong either way)."""
    gold, pred = np.asarray(gold), np.asarray(pred)
    tp = int(((gold == 1) & (pred == 1)).sum())
    fp = int(((gold == 0) & (pred == 1)).sum())
    fn = int(((gold == 1) & (pred != 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"accuracy": _round((gold == pred).mean()), "precision": _round(p), "recall": _round(r),
            "f1": _round(2 * p * r / (p + r) if p + r else 0.0)}


def action_scores(gold, pred):
    """gold / pred: ActionID, -1 = no answer."""
    labels = sorted(set(gold) | {p for p in pred if p >= 0})
    out = {"accuracy": _round(np.mean(np.asarray(gold) == np.asarray(pred)))}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(gold, pred, labels=labels, average=avg, zero_division=0)
        out.update({"precision_" + avg: _round(p), "recall_" + avg: _round(r), "f1_" + avg: _round(f)})
    return out


def set_scores(gold_sets, pred_sets):
    """Mean per-sample precision / recall / F1 and exact match of predicted vs gold sets."""
    if not gold_sets:
        return {"n": 0, "exact": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    ps, rs, fs, exact = [], [], [], []
    for g, p in zip(gold_sets, pred_sets):
        hit = len(g & p)
        prec = hit / len(p) if p else 0.0
        rec = hit / len(g) if g else 0.0
        ps.append(prec)
        rs.append(rec)
        fs.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
        exact.append(g == p)
    return {"n": len(gold_sets), "exact": _round(np.mean(exact)), "precision": _round(np.mean(ps)),
            "recall": _round(np.mean(rs)), "f1": _round(np.mean(fs))}


def _embed(texts, device, batch_size=64):
    """L2-normalised mean-pooled sentence embeddings."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SENTENCE_MODEL)
    model = AutoModel.from_pretrained(SENTENCE_MODEL).to(device).eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            enc = tok([t or "" for t in texts[i:i + batch_size]], padding=True, truncation=True, max_length=512,
                      return_tensors="pt").to(device)
            hidden = model(**enc).last_hidden_state.float()
            mask = enc["attention_mask"].unsqueeze(-1).float()
            vec = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            out.append(torch.nn.functional.normalize(vec, dim=-1).cpu().numpy())
    del model
    return np.concatenate(out)


def centred_cosine(g, p, centre=None):
    """Cosine of each pair of rows of g and p after subtracting centre (default: the mean row of g)."""
    centre = g.mean(0, keepdims=True) if centre is None else centre
    g, p = g - centre, p - centre
    g /= np.clip(np.linalg.norm(g, axis=1, keepdims=True), 1e-9, None)
    p /= np.clip(np.linalg.norm(p, axis=1, keepdims=True), 1e-9, None)
    return (g * p).sum(1)


def thought_similarities(gold, pred, device=None):
    """ThoughtSim of each record (thought_scores averages them)."""
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return centred_cosine(_embed(gold, device), _embed(pred, device))


def thought_scores(gold, pred, device=None):
    """ThoughtSim: mean cosine of predicted and gold Thought embeddings after removing the mean gold direction."""
    if not gold:
        return {"thoughtsim": 0.0}
    return {"thoughtsim": _round(thought_similarities(gold, pred, device).mean())}


def location_scores(records, preds):
    """Anomalous indices against MaskLabel."""
    gold_label, pred_label, ious, hits = [], [], [], []
    tp = fp = fn = 0
    for r in records:
        truth = {i for i, v in enumerate(r["MaskLabel"]) if v}
        loc = (preds.get(r["key"]) or {}).get("Location")
        given = set(loc or [])
        gold_label.append(0 if r["Label"] == "Normal" else 1)
        pred_label.append(-1 if loc is None else int(bool(given)))
        both = len(truth & given)
        tp, fp, fn = tp + both, fp + len(given) - both, fn + len(truth) - both
        if truth:
            ious.append(both / len(truth | given))
            hits.append(both > 0)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"label": label_scores(gold_label, pred_label),
            "point": {"precision": _round(p), "recall": _round(r), "f1": _round(2 * p * r / (p + r) if p + r else 0.0)},
            "anomalous": {"n": len(ious), "iou": _round(np.mean(ious) if ious else 0.0),
                          "hit": _round(np.mean(hits) if hits else 0.0)}}


def score_locate(kind, records, preds):
    """Metrics of Location answers, overall and per dataset."""
    answered = [(preds.get(r["key"]) or {}).get("Location") is not None for r in records]
    report = {"kind": kind, "task": "locate", "n": len(records), "answered": int(sum(answered)),
              "coverage": _round(np.mean(answered) if records else 0.0)}
    report.update(location_scores(records, preds))
    by_dataset = defaultdict(list)
    for rec in records:
        by_dataset[rec["Dataset"]].append(rec)
    report["per_dataset"] = {}
    for name in sorted(by_dataset):
        s = location_scores(by_dataset[name], preds)
        report["per_dataset"][name] = {"n": len(by_dataset[name]), "label_accuracy": s["label"]["accuracy"],
                                       "point_f1": s["point"]["f1"], "iou": s["anomalous"]["iou"]}
    return report


def score(kind, records, preds, text=True, device=None, task="reason"):
    """Metrics of preds ({key: prediction}) on records (the gold test records)."""
    if task == "locate":
        return score_locate(kind, records, preds)
    names = data.PROMPTS[kind].ANOMALY_DICT
    id_to_name = {v[0]: k for k, v in names.items()}
    gold_ids = [int(r["ActionID"]) for r in records]
    pred_ids = []
    for r in records:
        p = preds.get(r["key"]) or {}
        pred_ids.append(int(p["ActionID"]) if p.get("ActionID") is not None else -1)
    gold_label = [0 if r["Label"] == "Normal" else 1 for r in records]
    pred_label = [-1 if p < 0 else int(p != 0) for p in pred_ids]

    report = {"kind": kind, "n": len(records), "answered": sum(p >= 0 for p in pred_ids),
              "coverage": _round(np.mean([p >= 0 for p in pred_ids]) if records else 0.0),
              "label": label_scores(gold_label, pred_label), "action": action_scores(gold_ids, pred_ids)}

    labels = sorted(set(gold_ids))
    p, r, f, s = precision_recall_fscore_support(gold_ids, pred_ids, labels=labels, average=None, zero_division=0)
    report["per_class"] = {id_to_name[c]: {"n": int(s[i]), "precision": _round(p[i]), "recall": _round(r[i]),
                                           "f1": _round(f[i])} for i, c in enumerate(labels)}

    if kind == "multi":
        def sets(field, rows):
            return ([set(records[i][field] or []) for i in rows],
                    [set((preds.get(records[i]["key"]) or {}).get(field) or []) for i in rows])
        rows = [i for i, rec in enumerate(records) if rec["Channels"]]
        report["channels"] = set_scores(*sets("Channels", rows))
        rows = [i for i, rec in enumerate(records) if rec["Pattern"]]
        report["pattern"] = set_scores(*sets("Pattern", rows))
        report["pattern"]["first_match"] = _round(np.mean([
            ((preds.get(records[i]["key"]) or {}).get("Pattern") or [None])[0] == records[i]["Pattern"][0]
            for i in rows])) if rows else 0.0

    by_dataset = defaultdict(list)
    for i, rec in enumerate(records):
        by_dataset[rec["Dataset"]].append(i)
    report["per_dataset"] = {}
    for name in sorted(by_dataset):
        idx = by_dataset[name]
        g, q = [gold_ids[i] for i in idx], [pred_ids[i] for i in idx]
        report["per_dataset"][name] = {
            "n": len(idx), "coverage": _round(np.mean([x >= 0 for x in q])),
            "label_accuracy": label_scores([gold_label[i] for i in idx], [pred_label[i] for i in idx])["accuracy"],
            "action_accuracy": _round(np.mean(np.asarray(g) == np.asarray(q))),
            "action_f1_macro": action_scores(g, q)["f1_macro"]}

    if text:
        report["thought"] = thought_scores([r["Thought"] or "" for r in records],
                                           [(preds.get(r["key"]) or {}).get("Thought") or "" for r in records],
                                           device=device)
    return report


def summary(report):
    """One line with the main numbers."""
    if report.get("task") == "locate":
        return "  ".join(["n=%d" % report["n"], "coverage=%.4f" % report["coverage"],
                          "label acc/F1=%.4f/%.4f" % (report["label"]["accuracy"], report["label"]["f1"]),
                          "point P/R/F1=%.4f/%.4f/%.4f" % (report["point"]["precision"], report["point"]["recall"],
                                                           report["point"]["f1"]),
                          "IoU=%.4f hit=%.4f" % (report["anomalous"]["iou"], report["anomalous"]["hit"])])
    parts = ["n=%d" % report["n"], "coverage=%.4f" % report["coverage"],
             "label acc/F1=%.4f/%.4f" % (report["label"]["accuracy"], report["label"]["f1"]),
             "action acc/macroF1/weightedF1=%.4f/%.4f/%.4f" % (report["action"]["accuracy"],
                                                               report["action"]["f1_macro"],
                                                               report["action"]["f1_weighted"])]
    if "channels" in report:
        parts.append("channels F1=%.4f pattern first=%.4f" % (report["channels"]["f1"], report["pattern"]["first_match"]))
    if "thought" in report:
        parts.append("ThoughtSim=%.4f" % report["thought"]["thoughtsim"])
    return "  ".join(parts)


def main():
    ap = argparse.ArgumentParser(description="Score predictions on the TSAR-1M test split")
    ap.add_argument("predictions", help="predictions.jsonl written by experiments/llm/ or experiments/mllm/ scripts")
    ap.add_argument("--kind", required=True, choices=["uni", "multi"])
    ap.add_argument("--data", default="day3/TSAR-1M", help="TSAR-1M folder (with data/) or Hugging Face dataset id")
    ap.add_argument("--out", default="", help="default: metrics.json next to the predictions")
    ap.add_argument("--all", action="store_true",
                    help="score every test record (default: only the records in the predictions file)")
    ap.add_argument("--no_text", action="store_true", help="skip ThoughtSim")
    ap.add_argument("--task", default="reason", choices=["reason", "locate"])
    args = ap.parse_args()

    from experiments.evaluation.runner import pick_gpus
    pick_gpus(1)
    preds = data.read_predictions(args.predictions)
    records = data.load_records(args.data, args.kind, "test", extra=["MaskLabel"] if args.task == "locate" else [])
    if not args.all:
        records = [r for r in records if r["key"] in preds]
    report = score(args.kind, records, preds, text=not args.no_text, task=args.task)
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.predictions)), "metrics.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(summary(report))
    print("written -> %s" % out)


if __name__ == "__main__":
    main()
