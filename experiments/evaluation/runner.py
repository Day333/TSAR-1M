"""vLLM inference and LoRA fine-tuning shared by experiments/llm/ and experiments/mllm/."""
import argparse
import gc
import inspect
import json
import math
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from experiments.evaluation import data, metrics


def add_infer_args(ap, mllm):
    ap.add_argument("--model", required=True, help="base model: local path or Hugging Face id")
    ap.add_argument("--kind", required=True, choices=["uni", "multi"])
    ap.add_argument("--task", default="reason", choices=["reason", "locate"],
                    help="reason: Thought and Action (multi: also Channels, Pattern); "
                         "locate: the indices of the anomalous points, scored against MaskLabel")
    ap.add_argument("--data", default="day3/TSAR-1M", help="TSAR-1M folder (with data/) or Hugging Face dataset id")
    ap.add_argument("--out", default="",
                    help="output folder (default results/<llm|mllm>/<kind>/<model name>; locate: results/locate/...)")
    ap.add_argument("--name", default="", help="run name used in the default output folder")
    ap.add_argument("--adapter", default="", help="LoRA adapter folder to apply")
    ap.add_argument("--max_test", type=int, default=0,
                    help="test records to use, drawn per (dataset, category); 0 = all")
    ap.add_argument("--prompt", default="full", choices=["full", "short"],
                    help="full: category definitions, rules and worked examples; short: without the examples")
    ap.add_argument("--thinking", action="store_true", help="turn on the thinking mode of models that have one")
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy decoding")
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=0, help="0 = all tokens")
    ap.add_argument("--max_model_len", type=int, default=32768, help="longer prompts are counted as no answer")
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--max_num_seqs", type=int, default=0,
                    help="sequences decoded at once (0 = vLLM default); Qwen3.5-27B on a 96 GB GPU needs at most ~480")
    ap.add_argument("--tensor_parallel_size", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=1024, help="records per vLLM call; results are saved after each")
    ap.add_argument("--no_text_metrics", action="store_true", help="skip ThoughtSim")
    ap.add_argument("--seed", type=int, default=42)
    if mllm:
        ap.add_argument("--images", nargs="+", default=None,
                        help="images to attach (default: all of the kind; uni: line_plot period_fold fusion, "
                             "multi: line_plot matrix)")
        ap.add_argument("--no_series", action="store_true", help="leave the values out of the prompt (images only)")


def add_train_args(ap):
    ap.add_argument("--max_train", type=int, default=0,
                    help="training records, drawn per (dataset, category); 0 = all")
    ap.add_argument("--max_len", type=int, default=32768, help="longer training samples are skipped")
    ap.add_argument("--holdout", nargs="+", default=[],
                    help="datasets left out of training (still in the test split), to test unseen sources")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=16)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--save_steps", type=int, default=200, help="checkpoint every this many optimizer steps")
    ap.add_argument("--workers", type=int, default=0, help="dataloader workers")
    ap.add_argument("--attn", default="sdpa", help="attn_implementation passed to from_pretrained")
    ap.set_defaults(prompt="short")


def model_name(path):
    path = path.rstrip("/")
    if "models--" in path:
        return path.split("models--")[1].split("/")[0].split("--")[-1]
    return os.path.basename(path)


def out_dir(args, mllm, suffix=""):
    if args.out:
        return args.out
    name = args.name or model_name(args.model) + suffix
    task = ["locate"] if args.task == "locate" else []
    return os.path.join(data.ROOT, "results", *task, "mllm" if mllm else "llm", args.kind, name)


def task_records(args, split):
    """The records of a split, sampled as --max_test / --max_train say; locate also reads MaskLabel."""
    if args.task == "locate" and getattr(args, "no_series", False):
        raise SystemExit("--task locate needs the values (drop --no_series): the answer is their indices")
    extra = ["MaskLabel"] if args.task == "locate" else []
    records = data.load_records(args.data, args.kind, split, extra)
    if split == "test":
        return data.stratified(records, args.max_test, args.seed)
    unknown = set(args.holdout) - {r["Dataset"] for r in records}
    if unknown:
        raise SystemExit("--holdout: no dataset %s in the %s train split" % (sorted(unknown), args.kind))
    records = [r for r in records if r["Dataset"] not in set(args.holdout)]
    return data.stratified(records, args.max_train, args.seed)


def image_columns(args, mllm):
    if not mllm:
        return []
    images = args.images or list(data.IMAGES[args.kind])
    bad = [m for m in images if m not in data.IMAGES[args.kind]]
    if bad:
        raise SystemExit("%s has no image %s (choose from %s)" % (args.kind, bad, list(data.IMAGES[args.kind])))
    return images


def chat_kwargs(args):
    return {"enable_thinking": bool(args.thinking)}


def pick_gpus(n=1):
    """Use the n GPUs with the most free memory, unless CUDA_VISIBLE_DEVICES is already set."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") is not None or os.environ.get("WORLD_SIZE"):
        return
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
        import fcntl
    except (OSError, subprocess.CalledProcessError, ImportError):
        return
    import getpass
    free = {int(i): int(f) for i, f in (line.split(",") for line in out.strip().splitlines())}
    claims_file = "/tmp/tame_gpus_%s.json" % getpass.getuser()
    with open(claims_file + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            with open(claims_file) as f:
                claims = {pid: gpus for pid, gpus in json.load(f).items() if os.path.exists("/proc/" + pid)}
        except (OSError, ValueError):
            claims = {}
        taken = {g for gpus in claims.values() for g in gpus}
        chosen = sorted(sorted(free, key=lambda i: (i in taken, -free[i]))[:n])
        claims[str(os.getpid())] = chosen
        with open(claims_file, "w") as f:
            json.dump(claims, f)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, chosen))
    print("using GPU %s (most free memory)" % os.environ["CUDA_VISIBLE_DEVICES"], flush=True)


def read_timing(out):
    try:
        with open(os.path.join(out, "timing.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def update_timing(out, **values):
    timing = read_timing(out)
    timing.update(values)
    path = os.path.join(out, "timing.json")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(timing, f, indent=2)
    os.replace(path + ".tmp", path)


def run_inference(args, mllm):
    pick_gpus(args.tensor_parallel_size)
    from transformers import AutoConfig
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    try:
        from vllm.exceptions import VLLMValidationError
        rejected = (ValueError, VLLMValidationError)
    except ImportError:
        rejected = (ValueError,)

    out = out_dir(args, mllm, "-lora" if args.adapter else "")
    os.makedirs(out, exist_ok=True)
    images = image_columns(args, mllm)
    series = not getattr(args, "no_series", False)
    template = data.prompt_template(args.kind, examples=args.prompt == "full", task=args.task)
    with open(os.path.join(out, "infer_config.json"), "w", encoding="utf-8") as f:
        json.dump(dict(vars(args), images=images), f, indent=2)

    records = task_records(args, "test")
    pred_path = os.path.join(out, "predictions.jsonl")
    done = data.read_predictions(pred_path)
    todo = [r for r in records if r["key"] not in done]
    print("%s %s: %d test records, %d already done, %d to run -> %s" % (
        model_name(args.model), args.kind, len(records), len(records) - len(todo), len(todo), out), flush=True)

    if todo:
        config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
        kwargs = dict(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len,
                      gpu_memory_utilization=args.gpu_memory_utilization,
                      tensor_parallel_size=args.tensor_parallel_size, seed=args.seed, trust_remote_code=True)
        if args.max_num_seqs > 0:
            kwargs["max_num_seqs"] = args.max_num_seqs
        if hasattr(config, "vision_config"):
            kwargs["limit_mm_per_prompt"] = {"image": len(images)}
        elif images:
            raise SystemExit("%s is not a multimodal model" % args.model)
        lora = None
        if args.adapter:
            with open(os.path.join(args.adapter, "adapter_config.json")) as f:
                rank = json.load(f)["r"]
            kwargs.update(enable_lora=True, max_lora_rank=max(8, 2 ** math.ceil(math.log2(rank))))
            lora = LoRARequest("adapter", 1, os.path.abspath(args.adapter))
        llm = LLM(**kwargs)
        sampling = dict(temperature=args.temperature, top_p=args.top_p)
        if args.top_k > 0:
            sampling["top_k"] = args.top_k
        params = SamplingParams(max_tokens=args.max_new_tokens, **sampling)
        store = data.ImageStore(images) if images else None

        def conversation(rec):
            text = data.build_prompt(args.kind, rec, template, images, series)
            if not images:
                return [{"role": "user", "content": text}]
            parts = [{"type": "image_url", "image_url": {"url": u}} for u in store.data_urls(rec)]
            return [{"role": "user", "content": parts + [{"type": "text", "text": text}]}]

        def generate(convs):
            """Answers of convs; None for a conversation vLLM rejects (e.g."""
            try:
                outs = llm.chat(convs, params, use_tqdm=False, lora_request=lora,
                                chat_template_kwargs=chat_kwargs(args))
                return [o.outputs[0].text for o in outs]
            except rejected as e:
                if len(convs) == 1:
                    print("  rejected: %s" % str(e)[:200], flush=True)
                    return [None]
                half = len(convs) // 2
                return generate(convs[:half]) + generate(convs[half:])

        resumed = len(records) - len(todo)
        timing = read_timing(out)
        if not resumed:
            base = 0.0
        elif timing.get("infer_seconds") is not None and timing.get("infer_records"):
            base = timing["infer_seconds"] * resumed / timing["infer_records"]
        else:
            base = None
        start = time.time()
        with open(pred_path, "a", encoding="utf-8") as f:
            for i in range(0, len(todo), args.chunk):
                chunk = todo[i:i + args.chunk]
                for rec, text in zip(chunk, generate([conversation(r) for r in chunk])):
                    pred = data.parse_prediction(args.kind, rec, text, args.task)
                    done[rec["key"]] = pred
                    f.write(json.dumps(pred, ensure_ascii=False) + "\n")
                f.flush()
                n = i + len(chunk)
                elapsed = time.time() - start
                update_timing(out, infer_seconds=None if base is None else base + elapsed, infer_records=resumed + n)
                print("  %d/%d  %.1f records/s" % (n, len(todo), n / elapsed), flush=True)
        del llm
        gc.collect()

    report = metrics.score(args.kind, records, done, text=not args.no_text_metrics, task=args.task)
    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(metrics.summary(report), flush=True)
    print("metrics -> %s" % os.path.join(out, "metrics.json"), flush=True)
    return out


LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA_EXCLUDE = r".*(visual|vision).*"


class SFTData:
    """Tokenized training samples; the loss is on the answer only."""

    def __init__(self, args, records, mllm, tok, processor, images, cache=None):
        self.args, self.records, self.mllm = args, records, mllm
        self.tok, self.processor, self.images = tok, processor, images
        self.template = data.prompt_template(args.kind, examples=args.prompt == "full", task=args.task)
        self.series = not getattr(args, "no_series", False)
        self.store = data.ImageStore(images) if images else None
        self.eos = tok.eos_token or ""
        template = (processor.chat_template if mllm else tok.chat_template) or ""
        template = " ".join(template.values()) if isinstance(template, dict) else template
        self.template_kwargs = chat_kwargs(args) if "enable_thinking" in template else {}
        self.keep = self._cached_fit(cache)

    def _cached_fit(self, cache):
        """_fit, saved to cache: a resumed run skips tokenizing the whole train split again."""
        key = {"model": self.args.model, "kind": self.args.kind, "task": self.args.task,
               "holdout": sorted(self.args.holdout), "records": len(self.records),
               "max_train": self.args.max_train, "seed": self.args.seed, "max_len": self.args.max_len,
               "prompt": self.args.prompt, "images": list(self.images or []), "series": self.series,
               "thinking": bool(self.template_kwargs.get("enable_thinking"))}
        if cache and os.path.exists(cache):
            with open(cache, encoding="utf-8") as f:
                saved = json.load(f)
            if saved.get("key") == key:
                print("training samples: %d of %d within %d tokens (from %s)"
                      % (len(saved["keep"]), len(self.records), self.args.max_len, cache), flush=True)
                return saved["keep"]
        keep = self._fit()
        if cache:
            with open(cache + ".tmp", "w", encoding="utf-8") as f:
                json.dump({"key": key, "keep": keep}, f)
            os.replace(cache + ".tmp", cache)
        return keep

    def _prompt_text(self, rec):
        text = data.build_prompt(self.args.kind, rec, self.template, self.images, self.series)
        if self.mllm:
            msgs = [{"role": "user", "content": [{"type": "image"}] * len(self.images) + [{"type": "text", "text": text}]}]
            return self.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                                      **self.template_kwargs)
        return self.tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                            tokenize=False, **self.template_kwargs)

    def _fit(self):
        """Indices of the records within --max_len tokens (images counted)."""
        extra = 0
        if self.mllm:
            rec = self.records[0]
            text = self._prompt_text(rec)
            enc = self.processor(text=[text], images=[self.store.pil(rec)], return_tensors="pt")
            extra = enc["input_ids"].shape[1] - len(self.tok(text, add_special_tokens=False)["input_ids"])
        keep, step = [], 2048
        for i in range(0, len(self.records), step):
            batch = self.records[i:i + step]
            texts = [self._prompt_text(r) + data.target_text(self.args.kind, r, self.args.task) + self.eos for r in batch]
            lengths = [len(x) for x in self.tok(texts, add_special_tokens=False)["input_ids"]]
            keep += [i + j for j, n in enumerate(lengths) if n + extra <= self.args.max_len]
        print("training samples: %d of %d within %d tokens" % (len(keep), len(self.records), self.args.max_len),
              flush=True)
        return keep

    def __len__(self):
        return len(self.keep)

    def __getitem__(self, i):
        import torch
        rec = self.records[self.keep[i]]
        text = self._prompt_text(rec)
        target = self.tok(data.target_text(self.args.kind, rec, self.args.task) + self.eos, add_special_tokens=False)["input_ids"]
        if self.mllm:
            enc = self.processor(text=[text], images=[self.store.pil(rec)], return_tensors="pt")
        else:
            enc = {"input_ids": torch.tensor([self.tok(text, add_special_tokens=False)["input_ids"]])}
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
        return item


def last_checkpoint(folder):
    """The newest checkpoint with all its files; one cut off by the job time limit is skipped."""
    if not os.path.isdir(folder):
        return None
    names = [d for d in os.listdir(folder) if d.startswith("checkpoint-") and d.split("-")[-1].isdigit()]
    for d in sorted(names, key=lambda d: int(d.split("-")[-1]), reverse=True):
        path = os.path.join(folder, d)
        if all(os.path.exists(os.path.join(path, f)) for f in ("optimizer.pt", "scheduler.pt", "trainer_state.json")):
            return path
        print("skipping incomplete %s" % path, flush=True)
    return None


def make_collator(pad_id, keep_logits):
    import torch

    def collate(batch):
        """Left padding, so every answer ends at the last position; then the logits of the prompt can be skipped."""
        length = max(len(b["input_ids"]) for b in batch)
        out = {"input_ids": [], "attention_mask": [], "labels": []}
        token_keys = [k for k, v in batch[0].items() if torch.is_tensor(v) and k not in out
                      and v.dim() == 1 and len(v) == len(batch[0]["input_ids"])]
        other_keys = [k for k, v in batch[0].items() if torch.is_tensor(v) and k not in out and k not in token_keys]
        for k in token_keys:
            out[k] = []
        for b in batch:
            pad = length - len(b["input_ids"])
            out["input_ids"].append(torch.cat([torch.full((pad,), pad_id), b["input_ids"]]))
            out["attention_mask"].append(torch.cat([torch.zeros(pad, dtype=torch.long),
                                                    torch.ones(len(b["input_ids"]), dtype=torch.long)]))
            out["labels"].append(torch.cat([torch.full((pad,), -100), b["labels"]]))
            for k in token_keys:
                out[k].append(torch.cat([b[k].new_zeros(pad), b[k]]))
        out = {k: torch.stack(v) for k, v in out.items()}
        for k in other_keys:
            out[k] = torch.cat([b[k] for b in batch])
        if keep_logits:
            keep = max(b["target_len"] for b in batch) + 1
            out["labels"] = out["labels"][:, -keep:]
            out["logits_to_keep"] = keep
        return out

    return collate


def train_clock(resume_from):
    from transformers import TrainerCallback

    class TrainClock(TrainerCallback):
        FILE = "train_seconds.json"

        def __init__(self):
            self.base, self.start = 0.0, None
            if resume_from:
                try:
                    with open(os.path.join(resume_from, self.FILE)) as f:
                        self.base = json.load(f)["seconds"]
                except (OSError, ValueError, KeyError):
                    self.base = None

        def seconds(self):
            return None if self.base is None or self.start is None else self.base + time.time() - self.start

        def on_train_begin(self, args, state, control, **kwargs):
            self.start = time.time()

        def on_save(self, args, state, control, **kwargs):
            folder = os.path.join(args.output_dir, "checkpoint-%d" % state.global_step)
            if state.is_world_process_zero and os.path.isdir(folder):
                with open(os.path.join(folder, self.FILE), "w") as f:
                    json.dump({"seconds": self.seconds()}, f)

    return TrainClock()


def run_training(args, mllm):
    pick_gpus(1)
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor,
                              AutoTokenizer, Trainer, TrainingArguments)

    out = out_dir(args, mllm, "-lora")
    adapter = os.path.join(out, "adapter")
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(adapter, "adapter_config.json")):
        print("adapter already trained: %s" % adapter, flush=True)
    else:
        images = image_columns(args, mllm)
        config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
        multimodal = mllm or hasattr(config, "vision_config")
        processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True) if mllm else None
        tok = processor.tokenizer if mllm else AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

        records = task_records(args, "train")
        dataset = SFTData(args, records, mllm, tok, processor, images, cache=os.path.join(out, "train_samples.json"))

        cls = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
        model = cls.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation=args.attn,
                                    trust_remote_code=True)
        keep_logits = "logits_to_keep" in inspect.signature(model.forward).parameters
        model.config.use_cache = False
        model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, bias="none",
            task_type="CAUSAL_LM", target_modules=LORA_TARGETS, exclude_modules=LORA_EXCLUDE))
        model.print_trainable_parameters()

        steps = math.ceil(len(dataset) / (args.batch_size * args.grad_accum) * args.epochs)
        ckpt = os.path.join(out, "checkpoints")
        trainer = Trainer(
            model=model, train_dataset=dataset, data_collator=make_collator(pad_id, keep_logits),
            args=TrainingArguments(
                output_dir=ckpt, per_device_train_batch_size=args.batch_size,
                gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, num_train_epochs=args.epochs,
                lr_scheduler_type="cosine", warmup_steps=max(1, int(0.03 * steps)), bf16=True,
                logging_steps=10, save_strategy="steps", save_steps=args.save_steps, save_total_limit=2,
                gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                dataloader_num_workers=args.workers, remove_unused_columns=False, report_to="none",
                seed=args.seed, data_seed=args.seed))
        last = last_checkpoint(ckpt)
        if last:
            print("resuming from %s" % last, flush=True)
        clock = train_clock(last)
        trainer.add_callback(clock)
        result = trainer.train(resume_from_checkpoint=last)
        update_timing(out, train_seconds=clock.seconds(), train_steps=trainer.state.global_step)
        model.save_pretrained(adapter)
        with open(os.path.join(out, "train_config.json"), "w", encoding="utf-8") as f:
            json.dump(dict(vars(args), images=images, samples=len(dataset), records=len(records),
                           optimizer_steps=steps, train_loss=result.training_loss), f, indent=2)
        print("adapter -> %s" % adapter, flush=True)
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()

    script = os.path.join(data.ROOT, "experiments", "mllm" if mllm else "llm", "infer.py")
    parser = argparse.ArgumentParser()
    add_infer_args(parser, mllm)
    argv = [sys.executable, script]
    for action in parser._actions:
        if not action.option_strings or action.dest in ("help", "adapter", "out", "name"):
            continue
        value = getattr(args, action.dest)
        if isinstance(action, argparse._StoreTrueAction):
            argv += [action.option_strings[0]] if value else []
        elif value is not None:
            argv += [action.option_strings[0]] + ([str(v) for v in value] if isinstance(value, list) else [str(value)])
    argv += ["--adapter", adapter, "--out", out]
    print(" ".join(argv), flush=True)
    sys.exit(subprocess.call(argv))
