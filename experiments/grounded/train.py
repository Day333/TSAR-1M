"""Train the grounded model on TSAR-1M, then test it with experiments/grounded/infer.py.

python experiments/grounded/train.py --model <Qwen3.5 folder> --kind uni --geometry <geometry folder> --out <folder>

Running the same command again resumes from the last checkpoint.
"""
import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from experiments.evaluation import data, metrics, runner
from experiments.grounded import heads, shared, targets


def add_args(ap):
    runner.add_infer_args(ap, mllm=True)
    runner.add_train_args(ap)
    ap.add_argument("--geometry", required=True, help="folder written by experiments/grounded/line_geometry.py")
    ap.add_argument("--s1_epochs", type=float, default=1.0)
    ap.add_argument("--s1_lr", type=float, default=3e-4)
    ap.add_argument("--s1_batch", type=int, default=16)
    ap.add_argument("--loc_weight", type=float, default=1.0, help="weight of the [LOC] mask loss in stage 2")
    ap.add_argument("--no_thought_loc", action="store_true", help="no [LOC] in the Thought (Location only)")
    ap.add_argument("--no_image_pool", action="store_true", help="images go to the LLM only, not to the decoder")
    ap.add_argument("--text_location", action="store_true",
                    help="no [LOC]: the Location is written as indices (no decoder, no stage 1)")
    ap.add_argument("--locate_only", action="store_true", help="the answer is the Location line only")
    ap.add_argument("--work", default="", help="folder for the merged checkpoint of the test (default: on /scratch)")


def image_batch(processor, store, recs):
    """Pixel values and grids of all images of recs, in order."""
    pils = [store.pil(r) for r in recs]
    enc = processor.image_processor(images=[im for p in pils for im in p], return_tensors="pt")
    return pils, enc["pixel_values"], enc["image_grid_thw"]


def s1_inputs(args, images, recs, pils, tap, grid, boxes, device):
    """Per record: (series, image features, shares)."""
    feats = tap.split(grid)
    out, j = [], 0
    for rec, pil in zip(recs, pils):
        x = targets.series(args.kind, rec)
        g = grid[j:j + len(images)]
        f = dict(zip(images, feats[j:j + len(images)]))
        box = boxes.get(shared.split_of(rec), rec["key"])
        out.append((torch_tensor(x, device), f, shared.shares(images, g, pil, x, box, device)))
        j += len(images)
    return out


def torch_tensor(x, device):
    import torch
    return torch.from_numpy(x).to(device)


def stage1(args, out, processor, visual, tap, images, boxes, train, test):
    import torch
    folder = os.path.join(out, "s1")
    os.makedirs(folder, exist_ok=True)
    final = os.path.join(folder, "grounding.pt")
    device = next(visual.parameters()).device
    pool = [] if args.no_image_pool else images
    model = heads.Grounding(pool, tap.dim).to(device)
    if os.path.exists(final):
        model.load_state_dict(torch.load(final, map_location=device))
        print("stage 1 already trained: %s" % final, flush=True)
    else:
        store = data.ImageStore(images)
        steps = math.ceil(len(train) / args.s1_batch * args.s1_epochs)
        opt = torch.optim.AdamW(model.parameters(), lr=args.s1_lr, weight_decay=0.01)
        warm = max(1, steps // 30)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (
            1 + math.cos(math.pi * min(1.0, s / steps))))
        state_path, step, seconds = os.path.join(folder, "state.pt"), 0, 0.0
        if os.path.exists(state_path):
            st = torch.load(state_path, map_location=device)
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            step, seconds = st["step"], st["seconds"]
            print("stage 1: resuming at step %d of %d" % (step, steps), flush=True)
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(args.seed)).tolist()
        start, running = time.time(), []
        while step < steps:
            idx = [order[(step * args.s1_batch + i) % len(train)] for i in range(args.s1_batch)]
            recs = [train[i] for i in idx]
            pils, pixels, grid = image_batch(processor, store, recs)
            with torch.no_grad():
                visual(pixels.to(device, visual.dtype), grid_thw=grid.to(device))
            losses = []
            for rec, (x, f, s) in zip(recs, s1_inputs(args, images, recs, pils, tap, grid, boxes, device)):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    o = model.decoder(model.queries(), model.features(x, f if pool else None, s))
                truth = [i for i, v in enumerate(rec["MaskLabel"]) if v]
                chans = torch_tensor(targets.channel_target(rec), device) if args.kind == "multi" else None
                losses.append(heads.loss(o, targets.segments(truth, len(rec["MaskLabel"])), chans))
            loss = torch.stack(losses).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            running.append(loss.item())
            if step % 50 == 0 or step == steps:
                print("stage 1 step %d/%d loss %.4f" % (step, steps, sum(running) / len(running)), flush=True)
                running = []
            if step % 500 == 0 or step == steps:
                st = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                      "step": step, "seconds": seconds + time.time() - start}
                torch.save(st, state_path + ".tmp")
                os.replace(state_path + ".tmp", state_path)
        torch.save(model.state_dict(), final)
        runner.update_timing(folder, train_seconds=seconds + time.time() - start, train_steps=steps)
    if not os.path.exists(os.path.join(folder, "metrics.json")):
        s1_test(args, folder, model, processor, visual, tap, images, boxes, test, pool)
    return model


def s1_test(args, folder, model, processor, visual, tap, images, boxes, test, pool):
    import torch
    device = next(visual.parameters()).device
    store, preds, start = data.ImageStore(images), {}, time.time()
    model.eval()
    with torch.no_grad():
        for i in range(0, len(test), args.s1_batch):
            recs = test[i:i + args.s1_batch]
            pils, pixels, grid = image_batch(processor, store, recs)
            visual(pixels.to(device, visual.dtype), grid_thw=grid.to(device))
            for rec, (x, f, s) in zip(recs, s1_inputs(args, images, recs, pils, tap, grid, boxes, device)):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    o = model.decoder(model.queries(), model.features(x, f if pool else None, s))
                loc, ch = heads.predict(o, at_least_one=False)
                preds[rec["key"]] = {"key": rec["key"], "Location": loc}
    runner.update_timing(folder, infer_seconds=time.time() - start, infer_records=len(test))
    with open(os.path.join(folder, "predictions.jsonl"), "w", encoding="utf-8") as f:
        for p in preds.values():
            f.write(json.dumps(p) + "\n")
    report = metrics.score_locate(args.kind, test, preds)
    with open(os.path.join(folder, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("stage 1 test: " + metrics.summary(report), flush=True)
    model.train()


class GroundedData(runner.SFTData):
    """SFTData with the [LOC] answer and, per sample, what the mask loss needs (in item["extra"])."""

    def __init__(self, args, records, tok, processor, images, boxes, cache):
        self.boxes = boxes
        super().__init__(args, records, True, tok, processor, images, cache=cache)

    def _answer(self, rec):
        return targets.answer(self.args.kind, rec, thought_loc=not self.args.no_thought_loc,
                              text_location=self.args.text_location, locate_only=self.args.locate_only)

    def _fit(self):
        rec = self.records[0]
        text = self._prompt_text(rec)
        enc = self.processor(text=[text], images=[self.store.pil(rec)], return_tensors="pt")
        extra = enc["input_ids"].shape[1] - len(self.tok(text, add_special_tokens=False)["input_ids"])
        keep, step = [], 2048
        for i in range(0, len(self.records), step):
            batch = self.records[i:i + step]
            texts = [self._prompt_text(r) + self._answer(r)[0] + self.eos for r in batch]
            lengths = [len(x) for x in self.tok(texts, add_special_tokens=False)["input_ids"]]
            keep += [i + j for j, n in enumerate(lengths) if n + extra <= self.args.max_len]
        print("training samples: %d of %d within %d tokens" % (len(keep), len(self.records), self.args.max_len),
              flush=True)
        return keep

    def __getitem__(self, i):
        import torch
        rec = self.records[self.keep[i]]
        text = self._prompt_text(rec)
        answer, segs, final = self._answer(rec)
        target = self.tok(answer + self.eos, add_special_tokens=False)["input_ids"]
        pil = self.store.pil(rec)
        enc = self.processor(text=[text], images=[pil], return_tensors="pt")
        n = enc["input_ids"].shape[1]
        item = {"input_ids": torch.cat([enc["input_ids"][0], torch.tensor(target)]),
                "labels": torch.tensor([-100] * n + target), "target_len": len(target)}
        for key, value in enc.items():
            if key in ("input_ids", "attention_mask") or not torch.is_tensor(value):
                continue
            if value.dim() >= 2 and value.shape[0] == 1 and value.shape[1] == n:
                item[key] = torch.cat([value[0], value.new_zeros(len(target))])
            else:
                item[key] = value
        x = targets.series(self.args.kind, rec)
        box = self.boxes.get(shared.split_of(rec), rec["key"])
        item["extra"] = {"series": torch.from_numpy(x), "segs": segs, "final": final,
                         "chans": torch.from_numpy(targets.channel_target(rec)) if self.args.kind == "multi" else None,
                         "grid": enc["image_grid_thw"], "shares": shared.shares(self.images, enc["image_grid_thw"],
                                                                                pil, x, box)}
        return item


def collator(pad_id, keep_logits):
    base = runner.make_collator(pad_id, keep_logits)

    def collate(batch):
        if len(batch) != 1:
            raise SystemExit("the grounded model trains with --batch_size 1")
        out = base([{k: v for k, v in b.items() if k != "extra"} for b in batch])
        out["extra"] = batch[0]["extra"]
        return out

    return collate


def build(args, images):
    """The torch module of stage 2 around a PEFT model: forward(**batch) -> {"loss": ...}."""
    import torch

    class Grounded(torch.nn.Module):
        accepts_loss_kwargs = False

        def __init__(self, llm, tokens, tap, grounding, loc_id):
            super().__init__()
            self.llm, self.tokens, self.grounding = llm, tokens, grounding
            self.tap, self.loc_id = tap, loc_id
            self.config = llm.config

        def forward(self, extra=None, **inputs):
            out = self.llm(**inputs)
            if extra is None:
                return out
            dev = inputs["input_ids"].device
            keep = inputs.get("logits_to_keep") or inputs["input_ids"].shape[1]
            tail = inputs["input_ids"][0, -keep:]
            pos = (tail == self.loc_id).nonzero().flatten()
            hidden = self.tokens.hidden[0, -keep:]
            x = extra["series"].to(dev)
            pool = self.grounding.pool is not None
            feats = dict(zip(images, self.tap.split(extra["grid"]))) if pool else None
            sh = {k: tuple(None if s is None else s.to(dev) for s in v) for k, v in extra["shares"].items()}
            h = self.grounding.features(x, feats, sh)
            losses = []
            for i in range(min(len(pos), len(extra["segs"]))):
                o = self.grounding.decoder(self.grounding.queries(hidden[pos[i]]), h)
                chans = extra["chans"].to(dev) if extra["final"][i] and extra["chans"] is not None else None
                losses.append(heads.loss(o, extra["segs"][i], chans))
            loc = torch.stack(losses).mean() if losses else h.sum() * 0
            return {"loss": out.loss + args.loc_weight * loc, "logits": None}

    return Grounded


def stage2(args, out, s1):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, Trainer, TrainingArguments

    images = runner.image_columns(args, True)
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    tok = processor.tokenizer
    ids = shared.add_tokens(tok)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    boxes = shared.LineBoxes(args.geometry, args.kind)
    train = shared.records(args, "train", args.max_train)
    dataset = GroundedData(args, train, tok, processor, images, boxes, cache=os.path.join(out, "train_samples.json"))

    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16,
                                                        attn_implementation=args.attn, trust_remote_code=True)
    tokens = heads.NewTokens(model, ids)
    tap = heads.VisionTap(model)
    model.config.use_cache = False
    model.enable_input_require_grads()
    llm = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, bias="none",
        task_type="CAUSAL_LM", target_modules=runner.LORA_TARGETS, exclude_modules=runner.LORA_EXCLUDE))
    llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    hidden = model.get_input_embeddings().weight.shape[1]
    grounding = heads.Grounding([] if args.no_image_pool else images, tap.dim, hidden=hidden)
    grounding.load_state_dict(s1.state_dict(), strict=False)
    wrapper = build(args, images)(llm, tokens, tap, grounding.to(model.device), ids[0])
    trainable = sum(p.numel() for p in wrapper.parameters() if p.requires_grad)
    print("trainable parameters: %d (LoRA, new token rows, grounding)" % trainable, flush=True)

    class GroundedTrainer(Trainer):
        """Saves and loads only the trainable parameters (LoRA, token rows, grounding) in checkpoints."""

        def _save(self, output_dir=None, state_dict=None):
            os.makedirs(output_dir, exist_ok=True)
            torch.save({n: p.detach().cpu() for n, p in self.model.named_parameters() if p.requires_grad},
                       os.path.join(output_dir, "trainable.pt"))

        def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
            state = torch.load(os.path.join(resume_from_checkpoint, "trainable.pt"), map_location="cpu")
            missing = set(state) - {n for n, _ in (model or self.model).named_parameters()}
            if missing:
                raise SystemExit("checkpoint has unknown parameters: %s" % sorted(missing)[:5])
            (model or self.model).load_state_dict(state, strict=False)

    steps = math.ceil(len(dataset) / (args.batch_size * args.grad_accum) * args.epochs)
    ckpt = os.path.join(out, "checkpoints")
    keep_logits = True
    trainer = GroundedTrainer(
        model=wrapper, train_dataset=dataset, data_collator=collator(pad_id, keep_logits),
        args=TrainingArguments(
            output_dir=ckpt, per_device_train_batch_size=1, gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr, num_train_epochs=args.epochs, lr_scheduler_type="cosine",
            warmup_steps=max(1, int(0.03 * steps)), bf16=True, logging_steps=10, save_strategy="steps",
            save_steps=args.save_steps, save_total_limit=2, gradient_checkpointing=False,
            dataloader_num_workers=args.workers, remove_unused_columns=False, report_to="none",
            seed=args.seed, data_seed=args.seed))
    last = runner.last_checkpoint(ckpt)
    if last:
        print("resuming from %s" % last, flush=True)
    clock = runner.train_clock(last)
    trainer.add_callback(clock)
    result = trainer.train(resume_from_checkpoint=last)
    runner.update_timing(out, train_seconds=clock.seconds(), train_steps=trainer.state.global_step)
    llm.save_pretrained(os.path.join(out, "adapter"))
    torch.save({"rows": tokens.rows.detach().cpu(), "ids": ids}, os.path.join(out, "new_tokens.pt"))
    torch.save(grounding.state_dict(), os.path.join(out, "grounding.pt"))
    processor.save_pretrained(os.path.join(out, "processor"))
    with open(os.path.join(out, "train_config.json"), "w", encoding="utf-8") as f:
        json.dump(dict(vars(args), images=images, samples=len(dataset), records=len(train), optimizer_steps=steps,
                       train_loss=result.training_loss), f, indent=2)


def main():
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_args(ap)
    args = ap.parse_args()
    if not args.out:
        raise SystemExit("--out is required")
    runner.pick_gpus(1)
    out = args.out
    os.makedirs(out, exist_ok=True)
    images = runner.image_columns(args, True)
    done = os.path.exists(os.path.join(out, "grounding.pt"))
    if not done and args.text_location:
        stage2(args, out, heads.Grounding([], 1))
    elif not done:
        processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
        base = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, trust_remote_code=True)
        visual = shared.visual_of(base).to("cuda" if torch.cuda.is_available() else "cpu").eval()
        tap = heads.VisionTap(base)
        boxes = shared.LineBoxes(args.geometry, args.kind)
        train = shared.records(args, "train", args.max_train)
        test = shared.records(args, "test", args.max_test)
        s1 = stage1(args, out, processor, visual, tap, images, boxes, train, test)
        s1 = s1.cpu()
        del base, visual
        torch.cuda.empty_cache()
        stage2(args, out, s1)
    gc.collect()
    torch.cuda.empty_cache()
    script = os.path.join(data.ROOT, "experiments", "grounded", "infer.py")
    argv = [sys.executable, script, "--model", args.model, "--kind", args.kind, "--data", args.data, "--run", out,
            "--geometry", args.geometry, "--max_test", str(args.max_test), "--seed", str(args.seed)]
    if args.no_text_metrics:
        argv.append("--no_text_metrics")
    if args.work:
        argv += ["--work", args.work]
    print(" ".join(argv), flush=True)
    sys.exit(subprocess.call(argv))


if __name__ == "__main__":
    main()
