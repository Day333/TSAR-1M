"""Label the anomalous windows of multivariate sources with an LLM.

python dataset/labeling/label_multi.py --data_name TAO
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from dataset.labeling import feedback
from dataset.labeling.concurrency import PeriodicSaver, ThreadLocalAPI, run_parallel
from dataset.labeling.multi_fields import (channel_names, check_fields, normalize_answer, parse_channels,
                                           parse_pattern, pattern_ids)
from dataset.labeling.parsing import parse_action, parse_thought
from dataset.labeling.paths import label_dir_name
from dataset.labeling.trace import Tracer
from prompts.prompt_multi import (ANOMALY_DICT, BASE_SYSTEM_PROMPT, CACHE_PREFIX, NORMAL_THOUGHT, PATTERN_DICT,
                                 USER_DETECTION_LABELED_PROMPT, anomaly_indices, channel_note,
                                 indexed_observation)


def parse_args():
    parser = argparse.ArgumentParser(description="Label the anomalous windows of a multivariate source with an LLM")
    parser.add_argument("--data_name", required=True, help="source to label: reads <data_dir>/<data_name>.json")
    parser.add_argument("--data_dir", default=os.path.join(REPO_ROOT, "data", "TSAR-1M", "multi"))
    parser.add_argument("--saving_path", default="",
                        help="output directory (default TSAR-1M-<model>/multi under the repo root)")
    parser.add_argument("--model_name", default="claude-haiku-5-5")
    parser.add_argument("--provider", default="CLAUDE",
                        help="API config in .env: <PROVIDER>_API_KEY and <PROVIDER>_API_BASE")
    parser.add_argument("--api_key", default="", help="overrides <PROVIDER>_API_KEY")
    parser.add_argument("--base_url", default="", help="overrides <PROVIDER>_API_BASE")
    parser.add_argument("--split", default="all", choices=["TSAD_train", "TSAD_val", "TSAD_test", "all"],
                        help="split to label; 'all' labels train, val and test into one file")
    parser.add_argument("--max_tokens", type=int, default=1024,
                        help="max new tokens per request; raise it when thinking is on")
    parser.add_argument("--fix_retries", type=int, default=1,
                        help="when an answer fails a check (label conflict, invalid Action, missing Thought, Channels/Pattern), send it back with a correction "
                             "this many times (0 = skip at once)")
    parser.add_argument("--workers", type=int, default=5, help="concurrent API requests")
    parser.add_argument("--trace", default="", help="append a JSONL trace of every request to this file")
    parser.add_argument("--run_id", default="", help="id shared by several runs in one trace (default: a timestamp)")
    args = parser.parse_args()

    args.provider = args.provider.upper()
    if args.api_key:
        os.environ[args.provider + "_API_KEY"] = args.api_key
    if args.base_url:
        os.environ[args.provider + "_API_BASE"] = args.base_url
    for var in (args.provider + "_API_KEY", args.provider + "_API_BASE"):
        if not os.environ.get(var):
            sys.exit("Missing %s: set it in .env or pass --api_key / --base_url" % var)
    if not args.saving_path:
        args.saving_path = os.path.join(REPO_ROOT, label_dir_name(args.model_name), "multi")
    os.makedirs(args.saving_path, exist_ok=True)
    print({k: v for k, v in vars(args).items() if k != "api_key"})
    return args


if __name__ == '__main__':

    args = parse_args()

    if args.trace:
        _root, _ext = os.path.splitext(args.trace)
        if not re.search(r"_(uni|multi)$", _root):
            args.trace = "%s_multi%s" % (_root, _ext)

    apis = ThreadLocalAPI(args.model_name, args.provider)
    workers = max(1, args.workers)
    data_name = args.data_name

    base_path = args.data_dir
    file_path = os.path.join(base_path, f"{data_name}.json")
    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)

    _first = next((v for k in data for v in data[k].values() if v), None)
    if _first is not None and isinstance(_first.get("Observation"), list):
        sys.exit(
            "ERROR: this looks like a UNIVARIATE dataset "
            "(Observation is a list).\n"
            "       Please use: dataset/labeling/label_uni.py\n"
            "       Data file : %s" % file_path)
    model_tag = args.model_name.replace("/", "-").replace("\\", "-")
    if args.split == "TSAD_test":
        split_tag = ""
    elif args.split == "all":
        split_tag = "_all"
    else:
        split_tag = "_" + args.split.replace("TSAD_", "")
    saving_path = os.path.join(args.saving_path, f"{data_name}{split_tag}_label_by_{model_tag}.json")

    tracer = Tracer(args.trace, args.run_id) if args.trace else None

    print(saving_path)
    loaded_data = None
    if os.path.exists(saving_path):
        with open(saving_path, 'r', encoding='utf-8') as file:
            loaded_data = json.load(file)

    merge_json = {}
    target_splits = ["TSAD_train", "TSAD_val", "TSAD_test"] if args.split == "all" else [args.split]
    for key in target_splits:
        if key not in data:
            continue

        print("Deal with the dataset:", key)
        if loaded_data is not None and key in loaded_data.keys():
            merge_json[key] = loaded_data[key]
            print(key, len(merge_json[key].keys()), len(data[key].keys()))
        else:
            merge_json[key] = {}

    def label_one(key, idx, attempt=0, prev=None):
        """Label one sample; returns the output record, or None when it is skipped."""
        api_model = apis.get()

        if data[key][idx] is None:
            print(f"\nSkipping - record '{idx}' is null in the source file")
            if tracer:
                tracer.log(idx, "result", split=key, model=args.model_name,
                           status="skipped", reason="null_record")
            return None

        observation = data[key][idx]['Observation']
        label = data[key][idx]['Label']
        source = data[key][idx]['Source']
        figurepath = data[key][idx]['FigurePath'].replace(".pdf", ".jpg")
        mask_label = data[key][idx].get('MaskLabel', [])

        if label == "Normal":
            record = {
                "Observation": observation,
                "Source": source,
                "FigurePath": figurepath,
                "MaskLabel": mask_label,
                "Thought": NORMAL_THOUGHT,
                "Action": "Normal Sequence",
                "ActionID": ANOMALY_DICT["Normal Sequence"][0],
                "Channels": [],
                "Pattern": [],
                "PatternID": [],
                "Label": label,
            }
            if tracer:
                tracer.log(idx, "result", split=key, model=args.model_name,
                           status="kept", reason="normal_template", Action="Normal Sequence", Label=label)
            return record

        user_prompt = USER_DETECTION_LABELED_PROMPT.format(
            our_label=label, our_source=source, our_observation=indexed_observation(observation),
            our_anomaly_indices=anomaly_indices(mask_label), our_channel_note=channel_note(observation))

        if tracer and not prev:
            tracer.log(idx, "prompt", split=key, model=args.model_name,
                       label=label, source=source,
                       template="USER_DETECTION_LABELED_PROMPT",
                       system=BASE_SYSTEM_PROMPT, user=user_prompt,
                       sha1=hashlib.sha1(user_prompt.encode("utf-8")).hexdigest())

        conv, history = (prev[1], [(user_prompt, prev[0])]) if prev else (user_prompt, [])
        if prev and tracer:
            tracer.log(idx, "retry_prompt", split=key, model=args.model_name,
                       attempt=attempt, user=conv)
        t0 = time.time()
        res, _ = api_model(conv, history, max_new_tokens=args.max_tokens, cache_prefix=CACHE_PREFIX)
        elapsed_ms = int((time.time() - t0) * 1000)

        if tracer:
            tracer.log(idx, "api", split=key, model=args.model_name,
                       elapsed_ms=elapsed_ms, raw=res,
                       reasoning=api_model.last_reasoning,
                       finish_reason=api_model.last_finish_reason,
                       usage=api_model.last_usage,
                       error=api_model.last_error)

        if not isinstance(res, str) or not res.strip() or res == api_model.API_ERROR_OUTPUT:
            print(f"\nSkipping - empty or error response for record {idx}")
            if tracer:
                tracer.log(idx, "result", split=key, model=args.model_name,
                           status="skipped", reason="empty_api_response")
            return None

        action_raw = parse_action(res, ANOMALY_DICT)
        thought = parse_thought(res)

        action = action_raw

        action = re.sub(r'(?:\\boxed\d+{)?\d*\.?\s*(.*?)}?$', r'\1', action).strip()
        after_re1 = action
        action = re.sub(r'\\boxed\{(.+)$', r"\1", action).strip()
        after_re2 = action
        action = action.strip(" `*.\t\r\n")
        action = action.replace("anomaly", "Anomaly")
        _ci = {k.lower(): k for k in ANOMALY_DICT}
        action = _ci.get(action.lower(), action)
        after_case = action

        if tracer:
            clean_fields = dict(action_raw=action_raw, after_re1=after_re1,
                                after_re2=after_re2, after_case=after_case,
                                thought_clean=thought)
            tracer.log(idx, "clean", split=key, model=args.model_name,
                       **clean_fields)

        def retry_or_skip(reason, message, correction, **fields):
            if correction and attempt < args.fix_retries:
                if tracer:
                    tracer.log(idx, "result", split=key, model=args.model_name,
                               status="retry", reason=reason, attempt=attempt, **fields)
                return label_one(key, idx, attempt + 1, (res, correction))
            print(f"\nSkipping - {message}" + (f" (after {attempt} retries)" if attempt else ""))
            if tracer:
                tracer.log(idx, "result", split=key, model=args.model_name,
                           status="skipped", reason=reason, **fields)
            return None

        if action in ANOMALY_DICT:
            anomaly_lable = ANOMALY_DICT[action][0]
        else:
            return retry_or_skip("unknown_action", f"Action '{action}' not found in ANOMALY_DICT",
                                 feedback.unknown_action(action, list(ANOMALY_DICT), PATTERN_DICT),
                                 action=action)
        if (label == "Normal") != (action == "Normal Sequence"):
            return retry_or_skip("label_conflict", f"Action '{action}' conflicts with Label '{label}'",
                                 feedback.label_conflict(action, label), action=action, label=label)

        if not thought:
            return retry_or_skip("missing_thought", "no Thought in the answer", feedback.missing_thought())
        if feedback.LABEL_LEAK.search(thought):
            return retry_or_skip("label_leak", "Thought mentions the given label or positions",
                                 feedback.label_leak())
        if not observation:
            return retry_or_skip("missing_field", "empty Observation", None)

        names = channel_names(observation)
        parsed_channels = parse_channels(res, names)
        action, thought = normalize_answer(action, thought, parsed_channels, names)
        anomaly_lable = ANOMALY_DICT[action][0]
        channels, pattern, field_reason = check_fields(action, parsed_channels, parse_pattern(res), names)
        if field_reason:
            return retry_or_skip(
                field_reason, f"{field_reason}: Action '{action}', Channels {channels}, Pattern {pattern!r}",
                feedback.multi_fields(field_reason, action, len(channel_names(observation))),
                action=action, channels=channels, pattern=pattern)

        record = {
            "Observation": observation,
            "Source": source,
            "FigurePath": figurepath,
            "MaskLabel": mask_label,
            "Thought": thought,
        }
        record["Action"] = action
        record["ActionID"] = anomaly_lable
        record["Channels"] = channels
        record["Pattern"] = pattern
        record["PatternID"] = pattern_ids(pattern)
        record["Label"] = label

        if tracer:
            result_fields = dict(status="kept", Action=action, ActionID=anomaly_lable,
                                 Channels=channels, Pattern=pattern,
                                 Label=label, MaskLabel=mask_label,
                                 thought_len=len(thought))
            tracer.log(idx, "result", split=key, model=args.model_name, **result_fields)
        return record

    tasks = [(key, idx) for key in target_splits if key in data
             for idx in data[key] if idx not in merge_json[key]]
    saver = PeriodicSaver(saving_path, merge_json,
                          order={k: list(data[k]) for k in target_splits if k in data})

    def on_result(task, record):
        if record is not None:
            merge_json[task[0]][task[1]] = record
            saver.add()

    n_normal = sum(1 for k, i in tasks if data[k][i] and data[k][i]["Label"] == "Normal")
    print("to label: %d samples (%d Normal, filled in without calling the model), %d workers"
          % (len(tasks), n_normal, workers))
    try:
        finished = run_parallel(tasks, label_one, on_result, workers, desc=data_name)
    finally:
        saver.flush()
    if not finished:
        sys.exit("interrupted: %d records saved to %s; run the same command again to resume"
                 % (sum(len(v) for v in merge_json.values()), saving_path))
    print("records written: %d" % sum(len(v) for v in merge_json.values()))

    _m = {}
    for _key in merge_json:
        for _rec in merge_json[_key].values():
            if not _rec:
                continue
            _m.setdefault(_rec["ActionID"], set()).add(_rec["Action"])
    _bad = {k: sorted(v) for k, v in _m.items() if len(v) > 1}
    if _bad:
        print("\n[ERROR] ActionID maps to more than one Action:")
        for _k in sorted(_bad):
            print("   ID %s -> %s" % (_k, _bad[_k]))
        sys.exit(1)
    print("[OK] every ActionID maps to exactly one Action")
