"""Compare candidate base models: size, license, context, tokenizer efficiency on Hindi.

Facts that come from the Hub (parameter count from safetensors metadata, license
tag, gating, architecture, context length from config.json) are fetched live,
so the table is reproducible. Tokenizer statistics are computed on the Hindi
test sentences with each model's own tokenizer.

Gated repos (Gemma, Llama) need an accepted licence + HF_TOKEN. Without a token,
tokenizer statistics are computed from the byte-identical tokenizer files in
the ungated ``unsloth/`` mirrors and that substitution is recorded.
"""
from __future__ import annotations

import json
import logging
import os
import statistics
import urllib.request
from typing import Dict, List, Optional

log = logging.getLogger(__name__)

CANDIDATES = [
    # (repo, tokenizer fallback repo if gated)
    ("Qwen/Qwen2.5-1.5B-Instruct", None),
    ("Qwen/Qwen3.5-0.8B", None),
    ("google/gemma-3-1b-it", "unsloth/gemma-3-1b-it"),
    ("meta-llama/Llama-3.2-1B-Instruct", "unsloth/Llama-3.2-1B-Instruct"),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", None),
    ("Qwen/Qwen3-1.7B", None),  # included to document that it exceeds 2B
]


def _get_json(url: str) -> Dict:
    req = urllib.request.Request(url)
    tok = os.environ.get("HF_TOKEN")
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def hub_facts(repo: str, config_repo: Optional[str] = None) -> Dict:
    info = _get_json(f"https://huggingface.co/api/models/{repo}")
    st = info.get("safetensors") or {}
    facts = {"repo": repo, "params_total": st.get("total"),
             "license": (info.get("cardData") or {}).get("license"),
             "gated": info.get("gated"), "architectures": (info.get("config") or {}).get("architectures"),
             "languages_on_card": (info.get("cardData") or {}).get("language")}
    try:
        cfg = _get_json(f"https://huggingface.co/{config_repo or repo}/resolve/main/config.json")
        text_cfg = cfg.get("text_config", cfg)
        facts.update({"max_position_embeddings": text_cfg.get("max_position_embeddings"),
                      "vocab_size": text_cfg.get("vocab_size"),
                      "hidden_size": text_cfg.get("hidden_size"),
                      "num_layers": text_cfg.get("num_hidden_layers"),
                      "config_source": config_repo or repo})
    except Exception as e:  # noqa: BLE001
        facts["config_error"] = str(e)
    if facts["params_total"]:
        p = facts["params_total"]
        facts["under_2B"] = p < 2_000_000_000
        # weights-only memory estimates (activations/optimizer excluded)
        facts["weights_gb_bf16"] = round(p * 2 / 1e9, 2)
        facts["weights_gb_4bit"] = round(p * 0.5 / 1e9 + 0.1, 2)  # + quantisation constants (approx.)
    return facts


def tokenizer_stats(tok_repo: str, sentences: List[str]) -> Dict:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_repo, token=os.environ.get("HF_TOKEN"))
    counts = [len(tok(s, add_special_tokens=False)["input_ids"]) for s in sentences]
    words = [len(s.split()) for s in sentences]
    nonempty = [c for c, s in zip(counts, sentences) if s]
    ids = [i for s in sentences[:200] for i in tok(s, add_special_tokens=False)["input_ids"]]
    unk = getattr(tok, "unk_token_id", None)
    return {"tokenizer_repo": tok_repo,
            "avg_tokens_per_sentence_all_rows": round(statistics.mean(counts), 2),
            "avg_tokens_per_nonempty_sentence": round(statistics.mean(nonempty), 2),
            "median_tokens_per_nonempty_sentence": statistics.median(nonempty),
            "max_tokens": max(counts),
            "tokens_per_word": round(sum(counts) / max(1, sum(words)), 3),
            "unk_rate_first200": round(sum(1 for i in ids if unk is not None and i == unk) / max(1, len(ids)), 4),
            "roundtrip_exact": all(tok.decode(tok(s, add_special_tokens=False)["input_ids"]) == s
                                   for s in sentences[:200]),
            "n_rows": len(sentences), "n_nonempty": len(nonempty)}


def compare(sentences: List[str]) -> List[Dict]:
    rows = []
    for repo, fallback in CANDIDATES:
        log.info("candidate %s", repo)
        facts = hub_facts(repo, config_repo=fallback if not os.environ.get("HF_TOKEN") else None)
        try:
            tok_repo = repo if (not facts.get("gated") or os.environ.get("HF_TOKEN")) else fallback
            facts["tokenizer"] = tokenizer_stats(tok_repo, sentences)
        except Exception as e:  # noqa: BLE001
            facts["tokenizer_error"] = str(e)
        rows.append(facts)
    return rows
