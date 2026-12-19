"""Check a label file and let the model rewrite the records that fail; the file is backed up first.

python dataset/labeling/fix_with_llm.py TSAR-1M-claude-haiku-5-5/uni/GAIA_all_label_by_claude-haiku-5-5.json --dry_run
python dataset/labeling/fix_with_llm.py TSAR-1M-claude-haiku-5-5/uni/GAIA_all_label_by_claude-haiku-5-5.json
"""
import argparse
import collections
import json
import math
import os
import re
import shutil
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from dataset.labeling import feedback, window_facts
from dataset.labeling.concurrency import ThreadLocalAPI, PeriodicSaver, run_parallel
from dataset.labeling.feedback import HEDGE, LABEL_LEAK, SELF_CORRECTION
from dataset.labeling.multi_fields import (PARTIAL_WORDING, channel_names, channel_values, check_fields, normalize_answer,
                                   parse_channels, parse_pattern)
from dataset.labeling.parsing import parse_action, parse_thought
from dataset.labeling.trace import Tracer
from prompts import prompt_multi, prompt_uni

NUM = (r"(?<![\w.\-–+,^])(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?![\d.,]\d)(?![\d.])(?![eE][+-]?\d)"
       r"(?!\s*(?:[kKmMbBgG]\b|thousand\b|million\b|billion\b|trillion\b|%))"
       r"(?!\s*(?:below|above|higher|lower|more|less|times)\b)")
IDX = r"(\d+)(?![\d.])(?!\s*(?:-|–|to\b|and\b|,)\s*\d)"
PATTERNS = [
    (re.compile(r"\bindex " + IDX + r" (?:is|has|holds|reads|sits at)"
                r"(?: the value| a value of| a value)?(?: of)? " + NUM, re.I), 1, 2),
    (re.compile(r"\bindex " + IDX + r" \(" + NUM + r"\)", re.I), 1, 2),
    (re.compile(r"\bvalue at index " + IDX + r" (?:is|of) " + NUM, re.I), 1, 2),
    (re.compile(NUM + r" at index " + IDX, re.I), 2, 1),
    (re.compile(r"(?<![\w.])(?<![\w.] )(\d+): " + NUM), 1, 2),
]
SKIP_BEFORE = re.compile(r"(about|around|roughly|approximately|approx\.?|near|nearly|close to|up to|~|≈|\bby)\s*$", re.I)
RANGE_BEFORE = re.compile(r"(-|–|\bto|\bfrom|\bbetween)\s*$", re.I)
LAST_INDEX = re.compile(r"\bindex (?:\d+\s*[-–]\s*)?(\d+)\b(?![.,]\d)|\bindices (?:\d+\s*(?:[-–]|to|and)\s*)?(\d+)\b(?![.,]\d)", re.I)
FORMAT_MARKER = re.compile(r"\\boxed|\bThought\s*:|\bAction\s*:")
SOFT_PROBLEMS = {"wrong_values", "self_correction", "not_dropout", "partial_wording"}
SOURCE_PLACEHOLDERS = {"Energy-Building_Electricity": {1.0}, "Server-IOPS": {0.0}, "Server-Web_Service_KPI": {0.0}}
EDGE_POINT_SOURCES = {"Energy-Building_Electricity"}
SPLIT_TAGS = {"_all": ["TSAD_train", "TSAD_val", "TSAD_test"], "_train": ["TSAD_train"], "_val": ["TSAD_val"],
              None: ["TSAD_test"]}


def matches(value, stated):
    """True if `stated` (a number as written) equals `value`, rounded or cut to its written precision."""
    if not math.isfinite(value):
        return False
    stated = stated.replace(",", "")
    decimals = len(stated.split(".")[1]) if "." in stated else 0
    if abs(value - float(stated)) <= 0.5 * 10 ** -decimals + 1e-9:
        return True
    scale = 10 ** decimals
    return int(value * scale) == int(round(float(stated) * scale))


def find_errors(thought, obs):
    """Point statements in `thought` that contradict `obs`."""
    multi = bool(obs) and isinstance(obs[0], list)
    channels = obs if multi else [obs]
    length = min(len(c) for c in channels)
    holds = lambda i, stated: any(matches(c[i], stated) for c in channels)
    errors, seen = [], []
    for pat, gi, gv in PATTERNS:
        for m in pat.finditer(thought):
            if any(s < m.end() and m.start() < e for s, e in seen):
                continue
            seen.append((m.start(), m.end()))
            idx, stated = int(m.group(gi)), m.group(gv)
            if idx >= length or holds(idx, stated):
                continue
            if SKIP_BEFORE.search(thought[max(0, m.start(gv) - 20):m.start(gv)]):
                continue
            if not m.group(0).endswith(")") and RANGE_BEFORE.search(thought[max(0, m.start() - 12):m.start()]):
                continue
            near = [j for j in range(idx - 3, idx + 4) if 0 <= j < length and j != idx and holds(j, stated)]
            errors.append(dict(text=m.group(0), index=idx, stated=stated, actual=None if multi else obs[idx],
                               near=near[0] if len(near) == 1 else None, start=m.start()))
    return errors


def beyond_window(thought, length):
    """Indices in `thought` past the end of a window of `length` points, in the format of find_errors()."""
    return [dict(text=m.group(0), index=int(m.group(m.lastindex)), stated=None, actual=None, near=None, start=m.start(), length=length)
            for m in LAST_INDEX.finditer(thought) if int(m.group(m.lastindex)) >= length]


_TAIL = ("Read the values again, correct these problems, and make sure the rest of the Thought and the Action "
         "agree with the actual values; change the Action if the corrected values call for another category. "
         "Answer again in exactly the same format. Do not mention this correction, do not refer to the rules or "
         "instructions, and do not use words such as labelled, label, known or given.")


def parse_args():
    p = argparse.ArgumentParser(description="Fill the gaps in a label file and let the model fix the records that fail a check")
    p.add_argument("file", help="label file written by dataset/labeling/label_uni.py or dataset/labeling/label_multi.py")
    p.add_argument("--provider", default="CLAUDE", help="API config in .env: <PROVIDER>_API_KEY / _API_BASE")
    p.add_argument("--model_name", default="claude-haiku-5-5")
    p.add_argument("--data_dir", default="",
                   help="directory with the source {data_name}.json (default data/TSAR-1M/<uni or multi>, "
                        "after the directory of the label file)")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--max_tokens", type=int, default=1024)
    p.add_argument("--rounds", type=int, default=2, help="attempts per record (default 2)")
    p.add_argument("--limit", type=int, default=0, help="send at most N records to the model (0 = all)")
    p.add_argument("--trace", default="", help="optional JSONL trace of the fix requests")
    p.add_argument("--ids", default="", help="records to label again, one split[idx] per line")
    p.add_argument("--answers", default="", help="JSON of records to label again with a given answer")
    p.add_argument("--dry_run", action="store_true", help="only list the problems, no API calls, nothing written")
    p.add_argument("--show", type=int, default=10, help="print this many records per problem")
    a = p.parse_args()
    a.provider = a.provider.upper()
    return a


def load_source(args):
    """(source dataset, splits the label file should hold), from the label file's name."""
    path = os.path.abspath(args.file)
    m = re.match(r"(.+?)(_all|_train|_val)?_label_by_", os.path.basename(path))
    if not m:
        sys.exit("Cannot read the dataset name from %s (expected <name>_all_label_by_<model>.json)" % path)
    data_dir = args.data_dir or os.path.join(REPO_ROOT, "data", "TSAR-1M", os.path.basename(os.path.dirname(path)))
    source_path = os.path.join(data_dir, m.group(1) + ".json")
    if not os.path.exists(source_path):
        sys.exit("Source dataset not found: %s (set it with --data_dir)" % source_path)
    return json.load(open(source_path, encoding="utf-8")), SPLIT_TAGS[m.group(2)]


def base_record(src):
    return {"Observation": src["Observation"], "Source": src["Source"],
            "FigurePath": src["FigurePath"].replace(".pdf", ".jpg"), "MaskLabel": src.get("MaskLabel", [])}


def keep_figures(rec, old):
    """A replaced record keeps the image paths written by dataset/drawing/link_figures.py."""
    for key in ("FigurePath", "Figures"):
        if old and key in old and (key == "Figures" or old.get("Figures")):
            rec[key] = old[key]
    return rec


def fill_multi_fields(rec, channels, pattern):
    rec["Channels"], rec["Pattern"] = channels, pattern
    rec["PatternID"] = [prompt_multi.PATTERN_DICT[p][0] for p in pattern or [] if p in prompt_multi.PATTERN_DICT]


def normal_record(src, P):
    rec = dict(base_record(src), Thought=P.NORMAL_THOUGHT, Action="Normal Sequence",
               ActionID=P.ANOMALY_DICT["Normal Sequence"][0])
    if P is prompt_multi:
        fill_multi_fields(rec, [], [])
    rec["Label"] = src["Label"]
    return rec


def answer_record(res, src, P):
    """The record an answer would become; invalid fields are kept, problems() reports them."""
    action, thought = parse_action(res, P.ANOMALY_DICT), parse_thought(res)
    if P is prompt_multi:
        names = channel_names(src["Observation"])
        parsed = parse_channels(res, names)
        action, thought = normalize_answer(action, thought, parsed, names)
    rec = dict(base_record(src), Thought=thought, Action=action,
               ActionID=P.ANOMALY_DICT[action][0] if action in P.ANOMALY_DICT else None)
    if P is prompt_multi:
        channels, pattern, _ = check_fields(action, parsed, parse_pattern(res), names)
        fill_multi_fields(rec, channels, pattern)
    rec["Label"] = src["Label"]
    if P is prompt_uni and edge_point(rec):
        rec["EdgePoint"] = True
    return rec


def answer_text(rec, P):
    """A stored record written back in the answer format, as the model's earlier turn."""
    lines = ["Thought: \\boxed1{%s}" % rec.get("Thought", "")]
    if P is prompt_multi:
        lines += ["Channels: %s" % (", ".join(rec.get("Channels") or []) or "None"),
                  "Pattern: %s" % (", ".join(rec.get("Pattern") or []) or "None")]
    return "\n".join(lines + ["Action: \\boxed2{%s}" % rec.get("Action", "")])


def correction(errors):
    lines = ["Some values in your Thought do not match the observation (each point is written as index: value):"]
    for e in errors:
        if e["stated"] is None:
            lines.append('- "%s": the window has only %d points, indices 0-%d.' % (e["text"], e["length"], e["length"] - 1))
            continue
        if e["actual"] is None:
            line = '- "%s": no channel holds %s at index %d.' % (e["text"], e["stated"], e["index"])
        else:
            line = '- "%s": index %d is %r.' % (e["text"], e["index"], e["actual"])
        if e["near"] is not None:
            line = line[:-1] + "; %s is at index %d." % (e["stated"], e["near"])
        lines.append(line)
    return "\n".join(lines)


def edge_point(rec):
    """The only anomalous point is the first or last of the window (sources in EDGE_POINT_SOURCES)."""
    mask = rec.get("MaskLabel") or []
    return rec.get("Source") in EDGE_POINT_SOURCES and sum(mask) == 1 and (mask[0] == 1 or mask[-1] == 1)


def not_dropout(rec):
    """The placeholder value when every anomalous point holds one but the answer is another category, else None."""
    if rec.get("Action") in ("Dropout Anomaly", "Normal Sequence"):
        return None
    points = [v for v, m in zip(rec["Observation"], rec["MaskLabel"]) if m]
    placeholders = SOURCE_PLACEHOLDERS.get(rec["Source"], ())
    return points[0] if points and all(v in placeholders for v in points) else None


def problems(rec, P):
    """What is wrong with an anomaly record, as a list of (name, correction message)."""
    found = []
    thought, action = rec.get("Thought") or "", rec.get("Action") or ""
    if action not in P.ANOMALY_DICT:
        found.append(("unknown_action", feedback.unknown_action(action, list(P.ANOMALY_DICT),
                                                                getattr(P, "PATTERN_DICT", ()))))
    elif action == "Normal Sequence":
        found.append(("label_conflict", feedback.label_conflict(action, rec["Label"])))
    if not thought:
        found.append(("missing_thought", feedback.missing_thought()))
    if LABEL_LEAK.search(thought):
        found.append(("label_leak", feedback.label_leak()))
    if FORMAT_MARKER.search(thought):
        found.append(("format", feedback.format_markers()))
    if SELF_CORRECTION.search(thought):
        found.append(("self_correction", feedback.self_correction()))
    if P is prompt_uni:
        errors = find_errors(thought, rec["Observation"])
        if errors:
            found.append(("wrong_values", correction(errors)))
        placeholder = not_dropout(rec) if action in P.ANOMALY_DICT else None
        if placeholder is not None:
            found.append(("not_dropout", feedback.not_dropout(placeholder)))
        if edge_point(rec) and (not rec.get("EdgePoint") or action == "Normal Sequence"):
            found.append(("edge_point", feedback.edge_point(rec["MaskLabel"][-1] == 1)))
    else:
        channels = channel_values(rec["Observation"])
        errors = find_errors(thought, channels) + beyond_window(thought, min(len(c) for c in channels))
        if errors:
            found.append(("wrong_values", correction(errors)))
        if action in P.ANOMALY_DICT:
            names = channel_names(rec["Observation"])
            reason = check_fields(action, rec.get("Channels"), rec.get("Pattern"), names)[2]
            if reason:
                found.append(("fields", feedback.multi_fields(reason, action, len(names))))
        if action == "System-wide Anomaly" and PARTIAL_WORDING.search(thought):
            found.append(("partial_wording", feedback.system_wide_wording()))
    return found


def expected_problems(rec, exp):
    """--ids (multivariate) and --answers: the answer is not the one given with the facts, or the Thought hedges."""
    found = []
    got = (rec.get("Action"), rec.get("Channels") or [], rec.get("Pattern") or [])
    if got[0] != exp["action"] or set(got[1]) != set(exp["channels"]) or got[2] != exp["pattern"]:
        found.append(("not_expected", feedback.expected_answer(exp["action"], exp["channels"], exp["pattern"], got)))
    if HEDGE.search(rec.get("Thought") or ""):
        found.append(("hedged", feedback.hedged()))
    return found


def compose(found):
    """One correction message for several problems."""
    return "\n".join(msg.replace(feedback._TAIL, "") for _, msg in found) + "\n" + _TAIL


def repair_locally(rec, P):
    """Fix what needs no model, in place; returns the names of the fixes."""
    fixes = []
    thought = rec.get("Thought") or ""
    if FORMAT_MARKER.search(thought):
        cleaned = parse_thought("Thought: " + thought)
        if cleaned and not FORMAT_MARKER.search(cleaned):
            rec["Thought"] = cleaned
            fixes.append("format")
    if P is prompt_multi:
        old_action, old_thought = rec.get("Action"), rec.get("Thought") or ""
        rec["Action"], new_thought = normalize_answer(old_action, old_thought, rec.get("Channels"),
                                                      channel_names(rec["Observation"]))
        if rec["Action"] != old_action:
            fixes.append("system_wide")
        if new_thought != old_thought:
            rec["Thought"] = new_thought
            fixes.append("system_wide_wording")
    action = rec.get("Action")
    if action in P.ANOMALY_DICT and rec.get("ActionID") != P.ANOMALY_DICT[action][0]:
        rec["ActionID"] = P.ANOMALY_DICT[action][0]
        fixes.append("action_id")
    if P is prompt_multi and isinstance(rec.get("Pattern"), list):
        ids = [P.PATTERN_DICT[p][0] for p in rec["Pattern"] if p in P.PATTERN_DICT]
        if rec.get("PatternID") != ids:
            rec["PatternID"] = ids
            fixes.append("action_id")
    return fixes


def main():
    args = parse_args()
    if not args.dry_run:
        for var in (args.provider + "_API_KEY", args.provider + "_API_BASE"):
            if not os.environ.get(var):
                sys.exit("Missing %s in .env" % var)

    data = json.load(open(args.file, encoding="utf-8"))
    source, splits = load_source(args)
    splits = [s for s in splits if s in source]
    first = next((v for s in splits for v in source[s].values() if v), None)
    if first is None:
        sys.exit("The source dataset has no records for %s" % splits)
    P = prompt_multi if isinstance(first["Observation"], str) else prompt_uni
    relabel = set()
    if args.ids:
        for line in open(args.ids, encoding="utf-8"):
            m = re.match(r"\s*(TSAD_\w+)\[(\w+)\]", line)
            if m:
                relabel.add((m.group(1), m.group(2)))
    answers = {}
    if args.answers:
        for key, spec in json.load(open(args.answers, encoding="utf-8")).items():
            m = re.match(r"(TSAD_\w+)\[(\w+)\]$", key)
            if not m:
                sys.exit("Bad key in %s: %s (expected split[idx])" % (args.answers, key))
            answers[(m.group(1), m.group(2))] = spec

    local, tasks, found_count, examples = collections.Counter(), [], collections.Counter(), collections.defaultdict(list)

    def note(name, split, idx, counter):
        counter[name] += 1
        if len(examples[name]) < args.show:
            examples[name].append("%s[%s]" % (split, idx))

    for split in splits:
        recs = data.setdefault(split, {})
        for idx, src in source[split].items():
            if src is None:
                continue
            rec = recs.get(idx)
            if src["Label"] == "Normal":
                if (not rec or rec.get("Thought") != P.NORMAL_THOUGHT or rec.get("Action") != "Normal Sequence"
                        or rec.get("ActionID") != P.ANOMALY_DICT["Normal Sequence"][0]):
                    recs[idx] = keep_figures(normal_record(src, P), rec)
                    note("normal", split, idx, local)
                continue
            if not rec or not (rec.get("Thought") or rec.get("Action")):
                tasks.append((split, idx, None))
                note("missing", split, idx, found_count)
                continue
            for name in repair_locally(rec, P):
                note(name, split, idx, local)
            found = problems(rec, P)
            if (split, idx) in answers:
                tasks.append((split, idx, None))
                note("answer", split, idx, found_count)
            elif (split, idx) in relabel:
                tasks.append((split, idx, None))
                note("relabel", split, idx, found_count)
            elif found:
                tasks.append((split, idx, found))
                for name, _ in found:
                    note(name, split, idx, found_count)

    print("fixed without the API: %s" % (dict(local) or "none"))
    print("to send to the model: %d records | %s" % (len(tasks), dict(found_count) or "none"))
    for name, ids in examples.items():
        print("  %-16s %s" % (name, ", ".join(ids)))
    if args.limit:
        tasks = tasks[:args.limit]
    if args.dry_run:
        print("dry run, no API calls, nothing written")
        return 0
    if not local and not tasks:
        print("nothing to fix")
        return 0

    backup = "%s.bak-%s" % (args.file, time.strftime("%Y%m%d-%H%M%S"))
    shutil.copy2(args.file, backup)
    print("backup: %s" % backup)
    saver = PeriodicSaver(args.file, data, order={s: list(source[s]) for s in splits})
    saver.flush()
    if not tasks:
        return 0

    apis = ThreadLocalAPI(args.model_name, args.provider)
    tracer = Tracer(args.trace, "fix") if args.trace else None

    def fix_one(split, idx, found):
        src, old = source[split][idx], data[split].get(idx)
        missing = not old or not (old.get("Thought") or old.get("Action"))
        prompt = P.USER_DETECTION_LABELED_PROMPT.format(
            our_label=src["Label"], our_source=src["Source"], our_observation=P.indexed_observation(src["Observation"]),
            our_anomaly_indices=P.anomaly_indices(src.get("MaskLabel", [])),
            our_channel_note=prompt_multi.channel_note(src["Observation"]) if P is prompt_multi else "")
        spec = answers.get((split, idx))
        if spec:
            exp = window_facts.describe(src, spec["Action"], spec.get("Channels") or [], spec.get("Pattern") or [],
                                        spec.get("Notes") or [], spec.get("Rates", True))
        else:
            exp = window_facts.expected(src) if (split, idx) in relabel and P is prompt_multi else None
        if exp:
            prompt += exp["text"]
        prev, msg = (answer_text(old, P), compose(found)) if found else (None, None)
        api, reason, fallback = apis.get(), None, None
        for attempt in range(args.rounds):
            res, _ = api(msg, [(prompt, prev)], max_new_tokens=args.max_tokens, cache_prefix=P.CACHE_PREFIX) if prev \
                else api(prompt, [], max_new_tokens=args.max_tokens, cache_prefix=P.CACHE_PREFIX)
            failed_request = not isinstance(res, str) or not res.strip() or res == api.API_ERROR_OUTPUT
            rec = answer_record(res, src, P) if not failed_request else None
            bad = problems(rec, P) if rec else []
            if rec and exp:
                bad += expected_problems(rec, exp)
            reason = "api_error" if failed_request else "+".join(n for n, _ in bad) or None
            if tracer:
                tracer.log(idx, "fix", split=split, attempt=attempt, correction=msg, raw=res,
                           usage=api.last_usage, error=api.last_error, reason=reason)
            if failed_request:
                continue
            if not bad:
                return rec, None, None
            if all(n in SOFT_PROBLEMS for n, _ in bad):
                fallback = rec
            prev, msg = res, compose(bad)
        if missing and fallback:
            return fallback, reason, None
        return None, None, reason

    stats, changed, failed = collections.Counter(), collections.Counter(), collections.Counter()
    unresolved = []

    def on_result(task, result):
        split, idx, _ = task
        rec, soft, reason = result
        if rec is None:
            failed[reason] += 1
            unresolved.append("%s[%s]" % (split, idx))
            return
        old = data[split].get(idx)
        if old and old.get("Action") and rec["Action"] != old["Action"]:
            changed["%s -> %s" % (old.get("Action"), rec["Action"])] += 1
        data[split][idx] = keep_figures(rec, old)
        stats["fixed" if task[2] else "relabeled" if old and (old.get("Thought") or old.get("Action")) else "filled"] += 1
        if soft:
            stats["kept with " + soft] += 1
        saver.add()

    try:
        finished = run_parallel(tasks, fix_one, on_result, max(1, args.workers), desc="fix")
    finally:
        saver.flush()
    print("done: %s of %d | not fixed (left as before): %s" % (dict(stats) or 0, len(tasks), dict(failed) or 0))
    if unresolved:
        print("  not fixed: %s" % ", ".join(unresolved[:args.show]))
    print("Action changed: %s" % (dict(changed) or "none"))
    if not finished:
        sys.exit("interrupted: what finished is saved to %s; run the same command again for the rest" % args.file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
