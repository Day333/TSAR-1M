"""Test a grounded model trained by experiments/grounded/train.py.

python experiments/grounded/infer.py --model <Qwen3.5 folder> --run <training folder> --kind uni --data day3/TSAR-1M --geometry <geometry folder>
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from experiments.evaluation import data, metrics, runner
from experiments.grounded import heads, shared, targets


def merge(args, work):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    if os.path.exists(os.path.join(work, ".complete")):
        return
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, trust_remote_code=True)
    model = PeftModel.from_pretrained(model, os.path.join(args.run, "adapter")).merge_and_unload()
    saved = torch.load(os.path.join(args.run, "new_tokens.pt"))
    with torch.no_grad():
        for layer in {id(m): m for m in (model.get_input_embeddings(), model.get_output_embeddings())}.values():
            layer.weight[saved["ids"]] = saved["rows"].to(layer.weight.dtype)
    model.save_pretrained(work)
    AutoProcessor.from_pretrained(os.path.join(args.run, "processor"), trust_remote_code=True).save_pretrained(work)
    open(os.path.join(work, ".complete"), "w").close()
    print("merged checkpoint -> %s" % work, flush=True)


def generate(args, records):
    """Answers of records not yet in generations.jsonl, from the merged checkpoint."""
    from vllm import LLM, SamplingParams
    path = os.path.join(args.run, "generations.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            done = {json.loads(line)["key"] for line in f if line.strip()}
    todo = [r for r in records if r["key"] not in done]
    print("generation: %d records, %d to run" % (len(records), len(todo)), flush=True)
    if not todo:
        return
    images = list(data.IMAGES[args.kind])
    work = args.work or (os.path.join("/scratch", os.environ.get("USER", "user"), "merged_%d" % os.getpid())
                         if os.path.isdir("/scratch") else os.path.join(args.run, "merged"))
    merge(args, work)
    try:
        from vllm.exceptions import VLLMValidationError
        rejected = (ValueError, VLLMValidationError)
    except ImportError:
        rejected = (ValueError,)
    llm = LLM(model=work, dtype="bfloat16", max_model_len=32768, gpu_memory_utilization=0.85, seed=args.seed,
              limit_mm_per_prompt={"image": len(images)}, trust_remote_code=True)
    params = SamplingParams(max_tokens=args.max_new_tokens, temperature=0.0, skip_special_tokens=False)

    def outputs(convs):
        """Outputs of convs; None for a conversation vLLM rejects (longer than max_model_len), as in runner.py."""
        try:
            return [o.outputs[0] for o in llm.chat(convs, params, use_tqdm=False,
                                                   chat_template_kwargs={"enable_thinking": False})]
        except rejected as e:
            if len(convs) == 1:
                print("  rejected: %s" % str(e)[:200], flush=True)
                return [None]
            half = len(convs) // 2
            return outputs(convs[:half]) + outputs(convs[half:])

    template = data.prompt_template(args.kind, examples=False)
    store = data.ImageStore(images)
    timing = runner.read_timing(args.run)
    base, start = timing.get("infer_seconds") or 0.0, time.time()
    with open(path, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), 512):
            chunk = todo[i:i + 512]
            convs = [[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}} for u in
                                                   store.data_urls(r)] + [{"type": "text", "text": data.build_prompt(
                                                       args.kind, r, template, images, True)}]}] for r in chunk]
            for rec, o in zip(chunk, outputs(convs)):
                f.write(json.dumps({"key": rec["key"], "text": None if o is None else o.text,
                                    "token_ids": [] if o is None else list(o.token_ids)}, ensure_ascii=False) + "\n")
            f.flush()
            runner.update_timing(args.run, infer_seconds=base + time.time() - start,
                                 infer_records=len(done) + i + len(chunk))
            print("  %d/%d  %.1f records/s" % (i + len(chunk), len(todo), (i + len(chunk)) / (time.time() - start)),
                  flush=True)
    del llm
    shutil.rmtree(work, ignore_errors=True)


def ground(args, records):
    """Prediction per record: the parsed answer plus Location / LocThought from the [LOC] hidden states."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    with open(os.path.join(args.run, "generations.jsonl"), encoding="utf-8") as f:
        gens = {g["key"]: g for g in map(json.loads, f) if g}
    pred_path = os.path.join(args.run, "predictions.jsonl")
    done = data.read_predictions(pred_path)
    todo = [r for r in records if r["key"] not in done and r["key"] in gens]
    print("grounding: %d records, %d to run" % (len(records), len(todo)), flush=True)
    if not todo:
        return done
    images = list(data.IMAGES[args.kind])
    processor = AutoProcessor.from_pretrained(os.path.join(args.run, "processor"), trust_remote_code=True)
    tok = processor.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, trust_remote_code=True)
    saved = torch.load(os.path.join(args.run, "new_tokens.pt"))
    tokens = heads.NewTokens(model, saved["ids"])
    tokens.rows.data.copy_(saved["rows"])
    tap = heads.VisionTap(model)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = PeftModel.from_pretrained(model, os.path.join(args.run, "adapter")).to(dev).eval()
    tokens.to(dev)
    train_cfg = json.load(open(os.path.join(args.run, "train_config.json"), encoding="utf-8"))
    pool = [] if train_cfg.get("no_image_pool") else images
    grounding = heads.Grounding(pool, tap.dim, hidden=model.get_input_embeddings().weight.shape[1])
    grounding.load_state_dict(torch.load(os.path.join(args.run, "grounding.pt"), map_location="cpu"))
    grounding.to(dev).eval()
    loc_id = saved["ids"][0]
    stop = {tok.eos_token_id, tok.pad_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    template = data.prompt_template(args.kind, examples=False)
    store = data.ImageStore(images)
    boxes = shared.LineBoxes(args.geometry, args.kind)
    with open(pred_path, "a", encoding="utf-8") as f, torch.no_grad():
        for n, rec in enumerate(todo, 1):
            g = gens[rec["key"]]
            text = g["text"] or ""
            pred = data.parse_prediction(args.kind, rec, targets.strip(text))
            pred["raw"] = text
            gen_ids = [t for t in g["token_ids"] if t not in stop]
            claimed = targets.location_claimed(text)
            pred["Location"], pred["LocThought"] = (None if claimed is None else []), []
            if train_cfg.get("text_location"):
                pred["Location"] = data.parse_location(text, len(rec["MaskLabel"]))
            elif loc_id in gen_ids:
                pil = store.pil(rec)
                prompt = shared.prompt_text(processor, args.kind, rec, template, images)
                enc = processor(text=[prompt], images=[pil], return_tensors="pt")
                ids = torch.cat([enc["input_ids"][0], torch.tensor(gen_ids)])[None]
                inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
                n_prompt = enc["input_ids"].shape[1]
                for k, v in enc.items():
                    if k in inputs or not torch.is_tensor(v):
                        continue
                    inputs[k] = (torch.cat([v[0], v.new_zeros(len(gen_ids))])[None]
                                 if v.dim() >= 2 and v.shape[:2] == (1, n_prompt) else v)
                inputs = {k: v.to(dev) for k, v in inputs.items()}
                model(**inputs, logits_to_keep=len(gen_ids) + 1)
                tail = ids[0, -(len(gen_ids) + 1):].to(dev)
                pos = (tail == loc_id).nonzero().flatten()
                hidden = tokens.hidden[0]
                x = targets.series(args.kind, rec)
                box = boxes.get(shared.split_of(rec), rec["key"])
                feats = dict(zip(images, tap.split(enc["image_grid_thw"]))) if pool else None
                h = grounding.features(torch.from_numpy(x).to(dev), feats,
                                       shared.shares(images, enc["image_grid_thw"], pil, x, box, dev))
                masks = []
                for p in pos:
                    o = grounding.decoder(grounding.queries(hidden[p]), h)
                    masks.append(heads.predict(o, at_least_one=True)[0])
                if claimed and masks:
                    pred["Location"], masks = masks[-1], masks[:-1]
                pred["LocThought"] = masks
            done[rec["key"]] = pred
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")
            if n % 500 == 0:
                f.flush()
                print("  grounded %d/%d" % (n, len(todo)), flush=True)
    return done


def grounded_thought(records, preds):
    prec, ious = [], []
    for r in records:
        truth = {i for i, v in enumerate(r["MaskLabel"]) if v}
        segs = targets.segments(sorted(truth), len(r["MaskLabel"]))
        for m in (preds.get(r["key"]) or {}).get("LocThought") or []:
            m = set(m)
            if not m:
                continue
            prec.append(len(m & truth) / len(m))
            ious.append(max([len(m & set(range(lo, hi + 1))) / len(m | set(range(lo, hi + 1))) for lo, hi in segs]
                            or [0.0]))
    mean = (lambda v: round(sum(v) / len(v), 4) if v else 0.0)
    return {"n": len(prec), "precision": mean(prec), "iou": mean(ious)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--kind", required=True, choices=["uni", "multi"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--work", default="",
                    help="folder for the merged checkpoint, removed after generation (default: on /scratch)")
    ap.add_argument("--max_test", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_text_metrics", action="store_true")
    ap.add_argument("--phase", default="all", choices=["all", "generate"])
    args = ap.parse_args()
    runner.pick_gpus(1)
    records = shared.records(args, "test", args.max_test)
    if args.phase == "generate":
        generate(args, records)
        return
    code = subprocess.call([sys.executable, __file__] + sys.argv[1:] + ["--phase", "generate"])
    if code:
        sys.exit(code)
    preds = ground(args, records)
    report = metrics.score(args.kind, records, preds, text=not args.no_text_metrics)
    report["locate"] = metrics.score_locate(args.kind, records, preds)
    report["grounded_thought"] = grounded_thought(records, preds)
    with open(os.path.join(args.run, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(metrics.summary(report), flush=True)
    print("locate: " + metrics.summary(report["locate"]), flush=True)
    print("grounded thought: %s" % report["grounded_thought"], flush=True)


if __name__ == "__main__":
    main()
