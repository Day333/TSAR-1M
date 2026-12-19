"""Answers with [LOC] tokens and the true segments behind each [LOC]."""
import re

import numpy as np

from dataset.labeling.multi_fields import channel_names, channel_values
from prompts import prompt_uni

LOC, P_OPEN, P_CLOSE = "[LOC]", "<p>", "</p>"
NEW_TOKENS = [LOC, P_OPEN, P_CLOSE]

_NUM = r"\d+(?!\.\d)"
MENTION = re.compile(r"\b(?:indices|index|points?|positions?|time ?steps?|steps?)\s+(%s(?:\s*(?:-|–|—|to|through|,|"
                     r"and|or)\s*%s)*)" % (_NUM, _NUM), re.I)
SPAN = re.compile(r"(%s)\s*(?:-|–|—|to|through)\s*(%s)|(%s)" % (_NUM, _NUM, _NUM))


def segments(points, length):
    """Sorted indices -> [(lo, hi), ...] runs, inclusive."""
    mask = np.zeros(length, dtype=bool)
    mask[[p for p in points if 0 <= p < length]] = True
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        if not v and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, length - 1))
    return out


def named(group, length):
    found = set()
    for a, b, single in SPAN.findall(group):
        lo, hi = (int(single), int(single)) if single else sorted((int(a), int(b)))
        found.update(range(max(lo, 0), min(hi, length - 1) + 1))
    return found


def answer(kind, rec, thought_loc=True, text_location=False, locate_only=False):
    mask = rec["MaskLabel"]
    length = len(mask)
    truth = {i for i, v in enumerate(mask) if v}
    targets = []
    if text_location:
        lines = data_lines(kind, rec, rec["Thought"])
        lines.append("Location: \\boxed3{%s}" % (prompt_uni.anomaly_indices(mask) if truth else "None"))
        return "\n".join(lines), [], []
    if locate_only:
        return ("Location: %s" % LOC, [segments(sorted(truth), length)], [True]) if truth else ("Location: None", [], [])

    def ground(m):
        hit = named(m.group(1), length) & truth
        if not hit:
            return m.group(0)
        targets.append(segments(sorted(hit), length))
        return "%s%s%s%s" % (P_OPEN, m.group(0), P_CLOSE, LOC)

    thought = MENTION.sub(ground, rec["Thought"]) if thought_loc and truth else rec["Thought"]
    lines = data_lines(kind, rec, thought)
    final = [False] * len(targets)
    if truth:
        lines.append("Location: %s" % LOC)
        targets.append(segments(sorted(truth), length))
        final.append(True)
    else:
        lines.append("Location: None")
    return "\n".join(lines), targets, final


def data_lines(kind, rec, thought):
    """The usual answer lines (experiments/evaluation/data.py target_text) with the given Thought."""
    lines = ["Thought: \\boxed1{%s}" % thought, "Action: \\boxed2{%s}" % rec["Action"]]
    if kind == "multi":
        lines.append("Channels: %s" % (", ".join(rec["Channels"] or []) or "None"))
        lines.append("Pattern: %s" % (", ".join(rec["Pattern"] or []) or "None"))
    return lines


def series(kind, rec):
    """(C, T) float32 values; nan stays nan."""
    if kind == "uni":
        return np.asarray([rec["Observation"]], dtype=np.float32)
    return np.asarray(channel_values(rec["Observation"]), dtype=np.float32)


def channel_target(rec):
    """(C,) 1 for the anomalous channels of a multivariate record."""
    names = channel_names(rec["Observation"])
    gold = set(rec.get("Channels") or [])
    return np.asarray([n in gold for n in names], dtype=np.float32)


def strip(text):
    """The answer without the new tokens, for the usual parsing and ThoughtSim."""
    return (text or "").replace(P_OPEN, "").replace(P_CLOSE, "").replace(LOC, "")


def location_claimed(text):
    """True: the Location line holds [LOC]; False: it says None; None: no Location line."""
    lines = [ln for ln in (text or "").splitlines() if ln.strip().lower().startswith("location")]
    if not lines:
        return None
    return LOC in lines[-1]
