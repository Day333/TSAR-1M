"""TSAR-1M records (local folder or Hugging Face), prompts, training targets and answer parsing."""
import base64
import glob
import io
import json
import os
import random
import re
import sys
from collections import defaultdict

import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from dataset.labeling.multi_fields import channel_names, parse_channels, parse_pattern
from dataset.labeling.parsing import parse_action, parse_thought
from prompts import prompt_multi, prompt_uni

PROMPTS = {"uni": prompt_uni, "multi": prompt_multi}
IMAGES = {"uni": ("line_plot", "period_fold", "fusion"), "multi": ("line_plot", "matrix")}
_TEXT = ["Dataset", "Index", "Source", "Observation", "Label", "Thought", "Action", "ActionID"]
TEXT_COLUMNS = {"uni": _TEXT, "multi": _TEXT + ["Channels", "Pattern"]}

_IMAGE_NOTES = {
    ("uni", "line_plot"): "a line plot of the series",
    ("multi", "line_plot"): "a line plot of all channels, each z-scored, with the channel names in the legend",
    ("uni", "period_fold"): "the series folded by its estimated period into a grayscale image, one column per period",
    ("uni", "fusion"): ("a 2x2 grid of image transforms of the series: recurrence plot (top left), Gramian angular "
                        "summation field (top right), Markov transition field (bottom left) and Gramian angular "
                        "difference field (bottom right)"),
    ("multi", "matrix"): ("the signature matrix of the channels: the inner product of every pair of channels over the "
                          "window, with rows and columns in the order of the channels in the Observation"),
}


def parquet_files(data, kind, split):
    """Parquet files of one split: data is a local folder (with data/<kind>/) or a Hugging Face dataset id."""
    root = data
    if not os.path.isdir(data):
        from huggingface_hub import snapshot_download
        root = snapshot_download(data, repo_type="dataset", allow_patterns="data/%s/%s-*.parquet" % (kind, split))
    files = sorted(glob.glob(os.path.join(root, "data", kind, "%s-*.parquet" % split)))
    if not files:
        raise SystemExit("no %s %s files in %s" % (kind, split, root))
    return files


def load_records(data, kind, split, extra=()):
    records = []
    for f in parquet_files(data, kind, split):
        for row, rec in enumerate(pq.read_table(f, columns=TEXT_COLUMNS[kind] + list(extra)).to_pylist()):
            rec["key"] = "%s/%s" % (rec["Dataset"], rec["Index"])
            rec["_file"], rec["_row"] = f, row
            records.append(rec)
    return records


def stratified(records, n, seed=42):
    """n records drawn in proportion from every (Dataset, Action) group, at least one per group."""
    if not n or n >= len(records):
        return records
    groups = defaultdict(list)
    for i, r in enumerate(records):
        groups[(r["Dataset"], r["Action"])].append(i)
    share = {g: n * len(v) / len(records) for g, v in groups.items()}
    quota = {g: max(1, int(s)) for g, s in share.items()}
    for g in sorted(share, key=lambda g: share[g] - int(share[g]), reverse=True)[:max(0, n - sum(quota.values()))]:
        quota[g] += 1
    while sum(quota.values()) > n:
        g = max(quota, key=quota.get)
        quota[g] -= 1
    rng = random.Random(seed)
    keep = sorted(i for g, idx in groups.items() for i in rng.sample(idx, min(quota[g], len(idx))))
    return [records[i] for i in keep]


def prompt_template(kind, examples=True, task="reason"):
    """The evaluation prompt (points numbered as index: value); examples=False drops the worked examples."""
    if task == "locate":
        return PROMPTS[kind].USER_LOCATION_PROMPT
    template = PROMPTS[kind].USER_DETECTION_INDEXED_PROMPT
    if not examples:
        start = template.index("Here are some examples")
        template = template[:start] + template[template.index("Here is a ", start):]
    return template


def build_prompt(kind, rec, template, images=(), series=True):
    """The user prompt of one record; images names the attached images, series=False leaves the values out."""
    if series:
        obs = PROMPTS[kind].indexed_observation(rec["Observation"])
    elif kind == "uni":
        obs = "not given as numbers; see the images"
    else:
        obs = "channels %s; the values are not given as numbers, see the images" % ", ".join(
            '"%s"' % c for c in channel_names(rec["Observation"]))
    if images:
        notes = "; ".join("image %d is %s" % (i + 1, _IMAGE_NOTES[(kind, m)]) for i, m in enumerate(images))
        template = template.replace("Observation: {our_observation}",
                                    "The attached images show this window: %s.\nObservation: {our_observation}" % notes)
    return template.format(our_source=rec["Source"], our_observation=obs)


def target_text(kind, rec, task="reason"):
    """The answer the model is trained to give, in the format the prompt asks for."""
    if task == "locate":
        return "Location: \\boxed3{%s}" % (prompt_uni.anomaly_indices(rec["MaskLabel"]) if any(rec["MaskLabel"])
                                           else "None")
    lines = ["Thought: \\boxed1{%s}" % rec["Thought"], "Action: \\boxed2{%s}" % rec["Action"]]
    if kind == "multi":
        lines.append("Channels: %s" % (", ".join(rec["Channels"] or []) or "None"))
        lines.append("Pattern: %s" % (", ".join(rec["Pattern"] or []) or "None"))
    return "\n".join(lines)


_SPAN = re.compile(r"(\d+)\s*(?:-|–|—|to)\s*(\d+)|(\d+)")


def parse_location(text, length):
    """Sorted indices of a Location answer; [] for None (no anomaly); None when there is no readable answer."""
    boxed = re.findall(r"\\boxed3\{([^{}]*)\}", text)
    if boxed:
        content = boxed[-1]
    else:
        lines = [ln for ln in text.splitlines() if ln.strip().lower().startswith("location")]
        if not lines:
            return None
        content = lines[-1].split(":", 1)[-1]
    if re.fullmatch(r"\s*(none|no anomaly|n/?a)?\s*\.?\s*", content, re.I):
        return []
    spans = _SPAN.findall(content)
    if not spans:
        return None
    found = set()
    for a, b, single in spans:
        lo, hi = (int(single), int(single)) if single else sorted((int(a), int(b)))
        found.update(range(max(lo, 0), min(hi, length - 1) + 1))
    return sorted(found)


def parse_prediction(kind, rec, text, task="reason"):
    """One prediction record; Action / ActionID are None when the answer has no valid category."""
    names = PROMPTS[kind].ANOMALY_DICT
    text = text or ""
    answer = text.split("</think>")[-1]
    if task == "locate":
        return {"key": rec["key"], "Location": parse_location(answer, len(rec["MaskLabel"])), "raw": text}
    action = parse_action(answer, list(names))
    valid = action in names
    out = {"key": rec["key"], "Thought": parse_thought(answer),
           "Action": action if valid else None, "ActionID": names[action][0] if valid else None}
    if kind == "multi":
        out["Channels"] = parse_channels(answer, channel_names(rec["Observation"]))
        out["Pattern"] = parse_pattern(answer)
    out["raw"] = text
    return out


def read_predictions(path):
    """{key: prediction} from a predictions.jsonl, {} when it does not exist."""
    preds = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    p = json.loads(line)
                    preds[p["key"]] = p
    return preds


class ImageStore:
    """Image bytes of records, read one Parquet file at a time and kept in memory."""

    def __init__(self, columns):
        self.columns = list(columns)
        self.files = {}

    def get(self, rec):
        """JPEG bytes of the record's images, in the order of columns."""
        arrays = self.files.get(rec["_file"])
        if arrays is None:
            table = pq.read_table(rec["_file"], columns=self.columns)
            arrays = self.files[rec["_file"]] = [table[c].combine_chunks().field("bytes") for c in self.columns]
        return [a[rec["_row"]].as_py() for a in arrays]

    def pil(self, rec):
        from PIL import Image
        return [Image.open(io.BytesIO(b)).convert("RGB") for b in self.get(rec)]

    def data_urls(self, rec):
        return ["data:image/jpeg;base64," + base64.b64encode(b).decode("ascii") for b in self.get(rec)]
