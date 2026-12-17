#!/usr/bin/env python
"""Model-selection check: are hidden-state magnitudes safe for fp16 (max 65,504)?

Free GPUs (T4, P100) have no bf16, so training runs in fp16. This runs a forward
pass over 4 training prompts (prompt + target) in fp32 on CPU and records the
largest absolute hidden-state value per model. Writes results/fp16_activation_check.json.
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.prompts import build_messages  # noqa: E402

MODELS = ["Qwen/Qwen3.5-0.8B", "unsloth/gemma-3-1b-it", "unsloth/Llama-3.2-1B-Instruct"]


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rows = [json.loads(l) for l in open(ROOT / "data/processed/train_clean_5000.jsonl", encoding="utf-8")][:4]
    out = {"fp16_max": 65504.0, "n_examples": len(rows), "models": {}}
    for repo in MODELS:
        tok = AutoTokenizer.from_pretrained(repo)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        kw = {"enable_thinking": False} if "enable_thinking" in (tok.chat_template or "") else {}
        texts = [tok.apply_chat_template(build_messages(r["sentence"]) + [{"role": "assistant", "content": r["target"]}],
                                         tokenize=False, **kw) for r in rows]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        m = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()
        with torch.no_grad():
            hs = m(**enc, output_hidden_states=True).hidden_states
        mask = enc["attention_mask"].bool()
        per_layer = [h[mask].abs().max().item() for h in hs]
        out["models"][repo] = {"max_abs_hidden": max(per_layer), "argmax_layer": per_layer.index(max(per_layer)),
                               "ratio_to_fp16_max": max(per_layer) / 65504.0}
        print(repo, out["models"][repo])
        del m
    (ROOT / "results" / "fp16_activation_check.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
