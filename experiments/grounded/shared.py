"""Inputs shared by training and testing of the grounded model: prompt text, series and image geometry."""
import os

import pyarrow.parquet as pq
import torch

from experiments.evaluation import data
from experiments.grounded import geometry, targets


class LineBoxes:
    """Line plot axes boxes written by line_geometry.py: {key: (x0, x1, top, bottom)} per (kind, split)."""

    def __init__(self, folder, kind):
        self.folder, self.kind, self.tables = folder, kind, {}

    def get(self, split, key):
        if split not in self.tables:
            path = os.path.join(self.folder, "%s-%s.parquet" % (self.kind, split))
            if not os.path.exists(path):
                raise SystemExit("no line plot geometry %s (run experiments/grounded/line_geometry.py)" % path)
            t = pq.read_table(path).to_pydict()
            self.tables[split] = {k: b for k, *b in zip(t["key"], t["x0"], t["x1"], t["top"], t["bottom"])}
        return self.tables[split].get(key)


def split_of(rec):
    return os.path.basename(rec["_file"]).split("-")[0]


def shares(names, grid_thw, pil_images, series, box, device=None):
    """{image: (time share tensor or None, channel share tensor or None)} for one record."""
    out = {}
    for name, (_, h, w), img in zip(names, grid_thw.tolist(), pil_images):
        a, b = geometry.assign(name, (h, w), img.size, series, box if name == "line_plot" else None)
        out[name] = tuple(None if s is None else torch.from_numpy(s).to(device) for s in (a, b))
    return out


def prompt_text(processor, kind, rec, template, images, thinking=False):
    """The chat prompt, as experiments/evaluation/runner.py SFTData builds it."""
    text = data.build_prompt(kind, rec, template, images, True)
    msgs = [{"role": "user", "content": [{"type": "image"}] * len(images) + [{"type": "text", "text": text}]}]
    chat = processor.chat_template if isinstance(processor.chat_template, str) else str(processor.chat_template or "")
    kw = {"enable_thinking": thinking} if "enable_thinking" in chat else {}
    return processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **kw)


def add_tokens(tok):
    tok.add_tokens(targets.NEW_TOKENS, special_tokens=True)
    return tok.convert_tokens_to_ids(targets.NEW_TOKENS)


def records(args, split, n):
    """Records of a split with MaskLabel, drawn per (dataset, category)."""
    recs = data.load_records(args.data, args.kind, split, ["MaskLabel"])
    return data.stratified(recs, n, args.seed)


def visual_of(model):
    return next(m for name, m in model.named_modules() if name.endswith("visual"))
