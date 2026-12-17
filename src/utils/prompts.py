"""Prompt construction shared by baseline, training and evaluation.

The same instruction is used everywhere so that the baseline and the
fine-tuned model are evaluated on identical inputs. Few-shot demonstrations
are drawn from the cleaned TRAIN split with a fixed seed (never from test).
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence

SYSTEM_PROMPT = (
    "You are a Hindi named entity recognition system. Extract every person (PER), "
    "organisation (ORG) and location (LOC) name from the Hindi sentence. Copy each entity "
    "text exactly as it appears in the sentence. Do not include titles such as श्री or डॉ. "
    "Answer with JSON only, in the form "
    '{"entities":[{"text":"...","type":"PER|ORG|LOC"}]}. '
    'If there are no entities, answer {"entities":[]}.'
)


def user_prompt(sentence: str) -> str:
    return f'Extract named entities from this Hindi sentence:\n"{sentence}"'


def build_messages(sentence: str, shots: Optional[Sequence[Dict]] = None) -> List[Dict[str, str]]:
    """Chat messages; ``shots`` are dicts with keys sentence and target (JSON string)."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for s in shots or []:
        msgs.append({"role": "user", "content": user_prompt(s["sentence"])})
        msgs.append({"role": "assistant", "content": s["target"]})
    msgs.append({"role": "user", "content": user_prompt(sentence)})
    return msgs


def select_shots(train_rows: Sequence[Dict], k: int = 3, seed: int = 0) -> List[Dict]:
    """Pick k short train demonstrations covering PER, ORG and LOC plus, if k>3, one empty."""
    rng = random.Random(seed)
    # short, well-formed sentences: start with a Devanagari letter, end with a danda
    pool = [r for r in train_rows if 6 <= len(r["tokens"]) <= 18
            and "\u0900" <= r["sentence"][0] <= "\u097f" and r["tokens"][-1] == "।"]
    rng.shuffle(pool)
    chosen, covered = [], set()
    for r in pool:
        types = {e["type"] for e in r["entities"]}
        if types and not types <= covered:
            chosen.append(r); covered |= types
        if covered >= {"PER", "ORG", "LOC"} or len(chosen) >= k:
            break
    if k > len(chosen):
        empties = [r for r in pool if not r["entities"]]
        chosen += empties[: k - len(chosen)]
    return [{"sentence": r["sentence"], "target": r["target"]} for r in chosen[:k]]
