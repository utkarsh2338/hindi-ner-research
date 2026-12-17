"""Batched greedy generation with resume support (shared by baseline and fine-tuned eval).

Raw generations are appended to a JSONL file after each batch, so an
interrupted run (Colab disconnect, CPU time limit) resumes where it stopped.
Output rows: {"idx", "id", "raw", "n_prompt_tokens", "n_gen_tokens", "seconds"}.
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

from ..utils.prompts import build_messages

log = logging.getLogger(__name__)


def device_info() -> Dict:
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        return {"device": "cuda", "name": p.name, "total_memory_gb": round(p.total_memory / 1e9, 2),
                "bf16_supported": torch.cuda.is_bf16_supported(),
                "compute_capability": f"{p.major}.{p.minor}"}
    return {"device": "cpu", "name": "CPU", "threads": torch.get_num_threads()}


def tokenizer_source(repo: str, adapter: Optional[str] = None) -> str:
    """Trainer checkpoints hold only the LoRA adapter, not the tokenizer: use the adapter
    directory only when it actually contains tokenizer files, else the base repo."""
    if adapter and Path(adapter).is_dir() and any(
            (Path(adapter) / f).exists() for f in ("tokenizer.json", "tokenizer_config.json")):
        return adapter
    return repo


def load_model(repo: str, adapter: Optional[str] = None, dtype: Optional[str] = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_source(repo, adapter), token=os.environ.get("HF_TOKEN"))
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if dtype is None:
        dtype = "float16" if torch.cuda.is_available() else "float32"
    model = AutoModelForCausalLM.from_pretrained(
        repo, dtype=getattr(torch, dtype), device_map="auto" if torch.cuda.is_available() else None,
        token=os.environ.get("HF_TOKEN"))
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


def render(tok, sentence: str, shots=None) -> str:
    kwargs = {}
    if "enable_thinking" in (tok.chat_template or ""):
        kwargs["enable_thinking"] = False  # Qwen3.x: answer directly, no <think> block
    return tok.apply_chat_template(build_messages(sentence, shots), tokenize=False,
                                   add_generation_prompt=True, **kwargs)


def generate_file(model, tok, rows: Sequence[Dict], out_path: Path, shots=None,
                  batch_size: int = 8, max_new_tokens: int = 192) -> List[Dict]:
    out_path = Path(out_path)
    done = {}
    if out_path.exists():
        for line in out_path.open(encoding="utf-8"):
            r = json.loads(line)
            done[r["idx"]] = r
        log.info("resuming: %d/%d already generated", len(done), len(rows))
    todo = [i for i in range(len(rows)) if i not in done]
    # sort by length so padding is minimal; order is restored at the end
    todo.sort(key=lambda i: len(rows[i]["sentence"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev = next(model.parameters()).device
    with out_path.open("a", encoding="utf-8") as f:
        for b in range(0, len(todo), batch_size):
            idx = todo[b:b + batch_size]
            prompts = [render(tok, rows[i]["sentence"], shots) for i in idx]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            t0 = time.time()
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t0
            new = gen[:, enc["input_ids"].shape[1]:]
            for j, i in enumerate(idx):
                ids = new[j]
                ids = ids[ids != tok.pad_token_id]
                text = tok.decode(ids, skip_special_tokens=True)
                rec = {"idx": i, "id": rows[i]["id"], "raw": text,
                       "n_prompt_tokens": int(enc["attention_mask"][j].sum()),
                       "n_gen_tokens": int(len(ids)), "seconds": dt / len(idx),
                       "batch_seconds": dt, "batch_size": len(idx)}
                done[i] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            log.info("generated %d/%d (batch %.1fs)", len(done), len(rows), dt)
    return [done[i] for i in range(len(rows))]
