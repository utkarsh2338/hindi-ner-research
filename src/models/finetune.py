"""LoRA fine-tuning of a causal LM to emit the NER JSON.

Design (kept deliberately simple so every choice can be explained):

* Each training example is the chat prompt used at inference time
  (``src.utils.prompts``, zero-shot, no demonstrations) followed by the target
  JSON built from the BIO tags and the end-of-turn token.
* Loss is computed on the answer tokens only (prompt tokens are masked with
  -100), so the model learns to produce the JSON, not to reproduce the prompt.
  The vocabulary has 248,320 entries, so full-sequence logits for a batch of
  8 x 480 tokens need ~3.8 GB in fp32 (this OOM-ed a T4). ``AnswerOnlyTrainer``
  therefore applies the LM head only at answer positions (~30 per example).
* Plain HF ``Trainer`` + PEFT LoRA on all linear layers (lm_head excluded).
  Optional 4-bit QLoRA (bitsandbytes NF4) for smaller GPUs.
* Mixed precision: fp16 autocast on GPUs without bf16 (T4, P100), bf16 where
  supported. LoRA weights stay in fp32.
* Checkpoints (adapter + optimizer state) every ``save_steps`` so a Colab
  disconnect can resume with ``resume_from_checkpoint``.
* Checkpoint selection happens afterwards, on validation generation F1 only
  (``select_checkpoint``); the test split is never touched here.
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch

from ..evaluation.scorer import aggregate, sentence_counts
from ..utils.json_parser import parse_output
from ..utils.reproducibility import environment, set_seed
from .inference import device_info, generate_file, render

log = logging.getLogger(__name__)


def read_jsonl(path) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def build_features(tok, rows: List[Dict], max_len: int) -> List[Dict]:
    """Tokenise prompt+answer and mask the prompt. Rows longer than max_len are dropped."""
    eot = tok.eos_token  # e.g. <|im_end|> for Qwen chat models
    feats, dropped = [], 0
    for r in rows:
        prompt = render(tok, r["sentence"])
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(r["target"] + eot, add_special_tokens=False)["input_ids"]
        ids = p_ids + a_ids
        if len(ids) > max_len:
            dropped += 1
            continue
        feats.append({"input_ids": ids, "attention_mask": [1] * len(ids),
                      "labels": [-100] * len(p_ids) + a_ids})
    log.info("built %d features (%d dropped as > %d tokens)", len(feats), dropped, max_len)
    return feats


@dataclass
class Collator:
    pad_id: int

    def __call__(self, batch):
        L = max(len(b["input_ids"]) for b in batch)
        out = {"input_ids": [], "attention_mask": [], "labels": []}
        for b in batch:
            pad = L - len(b["input_ids"])  # right padding for training
            out["input_ids"].append(b["input_ids"] + [self.pad_id] * pad)
            out["attention_mask"].append(b["attention_mask"] + [0] * pad)
            out["labels"].append(b["labels"] + [-100] * pad)
        return {k: torch.tensor(v) for k, v in out.items()}


def answer_only_loss(model, inputs, num_items_in_batch=None):
    """Causal-LM cross-entropy over answer tokens, without materialising full logits.

    Equivalent to the standard shifted loss with ignore_index=-100, but lm_head is
    applied only to the hidden states that predict a labelled token.
    """
    import torch.nn.functional as F
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                        use_cache=False).last_hidden_state
    tgt = inputs["labels"][:, 1:]
    mask = tgt.ne(-100)
    logits = base.lm_head(hidden[:, :-1][mask]).float()
    loss_sum = F.cross_entropy(logits, tgt[mask], reduction="sum")
    denom = num_items_in_batch if num_items_in_batch is not None else mask.sum().clamp(min=1)
    return loss_sum / denom


def make_trainer_class():
    from transformers import Trainer

    class AnswerOnlyTrainer(Trainer):
        """Trainer whose loss is ``answer_only_loss``.

        ``num_items_in_batch`` (answer tokens over all accumulated micro-batches) is
        always computed, and the loss is normalised by it, so gradient accumulation
        gives the same loss as one large batch; hence ``loss_is_scaled_for_ga``.
        """

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.model_accepts_loss_kwargs = True
            self.loss_is_scaled_for_ga = True

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if model.training and num_items_in_batch is None:  # defensive; should not happen
                loss = answer_only_loss(model, inputs) / self.args.gradient_accumulation_steps
            else:
                loss = answer_only_loss(model, inputs, num_items_in_batch)
            return (loss, {}) if return_outputs else loss

    return AnswerOnlyTrainer


def _run_signature(cfg: Dict, train_file: str, seed: int) -> Dict:
    keys = ["model", "quantization", "lora", "max_seq_len", "epochs", "learning_rate", "lr_scheduler",
            "warmup_ratio", "weight_decay", "per_device_batch_size", "gradient_accumulation_steps", "eval_steps"]
    return {"train_file": Path(train_file).name, "seed": seed, **{k: cfg.get(k) for k in keys}}


def prepare_run_dir(out_dir: Path, signature: Dict) -> bool:
    """Create the run dir. If it holds checkpoints from a different configuration, move it
    aside (``<run>_stale_<time>``) so a resume never mixes configurations. Returns True if
    a compatible checkpoint exists (resume)."""
    sig_file = out_dir / "run_signature.json"
    if out_dir.exists() and any(out_dir.iterdir()):
        old = json.loads(sig_file.read_text()) if sig_file.exists() else None
        if old != signature:
            stale = out_dir.with_name(f"{out_dir.name}_stale_{time.strftime('%Y%m%d-%H%M%S')}")
            out_dir.rename(stale)
            log.warning("existing %s has a different configuration; moved to %s", out_dir, stale)
    out_dir.mkdir(parents=True, exist_ok=True)
    sig_file.write_text(json.dumps(signature, indent=2))
    return any(p.name.startswith("checkpoint-") for p in out_dir.iterdir())


def load_for_training(cfg: Dict):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    tok = AutoTokenizer.from_pretrained(cfg["model"], token=os.environ.get("HF_TOKEN"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16 else torch.float16
    kwargs = {"token": os.environ.get("HF_TOKEN")}
    if cfg.get("quantization") == "4bit":
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype)
    kwargs["dtype"] = compute_dtype if torch.cuda.is_available() else torch.float32
    if torch.cuda.is_available():
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], **kwargs)
    model.config.use_cache = False
    if cfg.get("quantization") == "4bit":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg["gradient_checkpointing"])
    elif cfg["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})  # noqa
        model.enable_input_require_grads()
    lcfg = cfg["lora"]
    model = get_peft_model(model, LoraConfig(
        r=lcfg["r"], lora_alpha=lcfg["alpha"], lora_dropout=lcfg["dropout"],
        target_modules=lcfg["target_modules"], bias="none", task_type="CAUSAL_LM"))
    # trainable LoRA params in fp32 for stable fp16 mixed precision
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log.info("trainable %d / %d (%.2f%%)", trainable, total, 100 * trainable / total)
    return model, tok, {"trainable_params": trainable, "total_params": total, "bf16": bf16}


def train(cfg: Dict, run_name: str, train_file: str, seed: int, out_root: Path) -> Dict:
    from transformers import TrainerCallback, TrainingArguments

    set_seed(seed)
    out_dir = Path(out_root) / run_name
    resume = prepare_run_dir(out_dir, _run_signature(cfg, train_file, seed))
    model, tok, pinfo = load_for_training(cfg)
    tr_rows = read_jsonl(train_file)
    va_rows = read_jsonl(cfg["val_loss_file"])[: cfg["val_loss_rows"]]
    tr = build_features(tok, tr_rows, cfg["max_seq_len"])
    va = build_features(tok, va_rows, cfg["max_seq_len"])
    eff_bs = cfg["per_device_batch_size"] * cfg["gradient_accumulation_steps"]
    steps = math.ceil(len(tr) / eff_bs) * cfg["epochs"]
    bf16 = pinfo["bf16"]
    args = TrainingArguments(
        output_dir=str(out_dir), run_name=run_name, seed=seed, data_seed=seed,
        num_train_epochs=cfg["epochs"], learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg["lr_scheduler"], warmup_steps=max(1, math.ceil(cfg["warmup_ratio"] * steps)),
        weight_decay=cfg["weight_decay"], max_grad_norm=cfg["max_grad_norm"],
        per_device_train_batch_size=cfg["per_device_batch_size"],
        per_device_eval_batch_size=cfg["per_device_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        fp16=torch.cuda.is_available() and not bf16, bf16=bf16,
        eval_strategy="steps", eval_steps=cfg["eval_steps"],
        save_strategy="steps", save_steps=cfg["eval_steps"], save_total_limit=None,
        logging_steps=cfg["logging_steps"], report_to=[],
        dataloader_num_workers=2,
        optim=cfg.get("optim", "adamw_torch"), remove_unused_columns=False,
        prediction_loss_only=True, eval_accumulation_steps=1,
    )

    class GPUStats(TrainerCallback):
        def on_log(self, a, state, control, logs=None, **kw):
            if torch.cuda.is_available() and logs is not None:
                logs["gpu_max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    trainer = make_trainer_class()(model=model, args=args, train_dataset=tr, eval_dataset=va,
                                   data_collator=Collator(tok.pad_token_id), callbacks=[GPUStats()])
    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume or None)
    wall = time.time() - t0
    meta = {"run_name": run_name, "seed": seed, "train_file": train_file, "n_train_features": len(tr),
            "n_val_loss_features": len(va), "total_optimizer_steps": steps, "effective_batch_size": eff_bs,
            "train_wall_seconds_this_session": round(wall, 1), "resumed": resume,
            "device": device_info(), "params": pinfo, "config": cfg, "environment": environment(),
            "log_history": trainer.state.log_history}
    if torch.cuda.is_available():
        meta["gpu_peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    (out_dir / "training_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    return meta


def select_checkpoint(cfg: Dict, run_dir: Path, val_file: str, batch_size: int = 32) -> Dict:
    """Generate on the validation selection set for every checkpoint; pick best strict micro-F1."""
    from peft import PeftModel
    from .inference import load_model

    rows = read_jsonl(val_file)
    base, tok = load_model(cfg["model"])
    results = []
    ckpts = sorted((p for p in Path(run_dir).iterdir() if p.name.startswith("checkpoint-")),
                   key=lambda p: int(p.name.split("-")[1]))
    for ck in ckpts:
        model = PeftModel.from_pretrained(base, str(ck))
        model.eval()
        gens = generate_file(model, tok, rows, ck / "val_select_generations.jsonl", batch_size=batch_size,
                             max_new_tokens=cfg["max_new_tokens"])
        parsed = [parse_output(g["raw"]) for g in gens]
        m = aggregate([sentence_counts(r["entities"], p.entities) for r, p in zip(rows, parsed)])
        res = {"checkpoint": ck.name, "step": int(ck.name.split("-")[1]),
               "val_micro_f1": m["overall_micro"]["f1"],
               "val_invalid_rate": sum(not p.strict_valid for p in parsed) / len(parsed)}
        log.info("%s", res)
        results.append(res)
        base = model.unload()  # remove adapter, keep base weights in memory
    best = max(results, key=lambda r: (r["val_micro_f1"], r["step"]))
    out = {"criterion": "strict micro-F1 on validation_select (validation only, never test)",
           "val_file": val_file, "checkpoints": results, "best": best}
    (Path(run_dir) / "checkpoint_selection.json").write_text(json.dumps(out, indent=2))
    return out
