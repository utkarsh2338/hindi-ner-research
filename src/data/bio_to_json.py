"""BIO tags -> entity spans -> required JSON.

Conventions (documented in the README and covered by tests):

* The sentence string is ``" ".join(tokens)``. Naamapadam is distributed
  pre-tokenised, so this is the only faithful surface form we have, and every
  entity text built here is guaranteed to be a substring of it.
* Entity text is ``" ".join(tokens[start:end])``; tokens are never altered.
* Invalid ``I-X`` tags (after ``O``, at sentence start, or after a different
  type) open a new entity of type X. This is the conlleval / seqeval
  "non-strict" convention, so a stray I- tag is not silently thrown away.
* ``B-X`` always starts a new entity, so ``B-PER B-PER`` gives two entities.
* Unknown tags raise ``ValueError``; callers decide whether to drop the row.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple, Union

ENTITY_TYPES = ("PER", "ORG", "LOC")
LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
VALID_TAGS = frozenset(LABELS)
ID2LABEL = dict(enumerate(LABELS))


@dataclass(frozen=True)
class Span:
    start: int  # inclusive token index
    end: int  # exclusive token index
    type: str


def normalise_tags(tags: Sequence[Union[str, int]]) -> List[str]:
    """Accept string tags or integer ClassLabel ids (HF loader order)."""
    out = []
    for t in tags:
        if isinstance(t, int):
            if t not in ID2LABEL:
                raise ValueError(f"unknown tag id {t!r}")
            out.append(ID2LABEL[t])
        else:
            if t not in VALID_TAGS:
                raise ValueError(f"unknown tag {t!r}")
            out.append(t)
    return out


def bio_to_spans(tags: Sequence[Union[str, int]]) -> List[Span]:
    tags = normalise_tags(tags)
    spans: List[Span] = []
    cur_type, cur_start = None, None
    for i, tag in enumerate(tags):
        if tag == "O":
            if cur_type is not None:
                spans.append(Span(cur_start, i, cur_type))
            cur_type, cur_start = None, None
            continue
        prefix, etype = tag.split("-", 1)
        if prefix == "B" or cur_type != etype:  # B-, or invalid I- => new entity
            if cur_type is not None:
                spans.append(Span(cur_start, i, cur_type))
            cur_type, cur_start = etype, i
        # else: valid continuation (I-X after B-X/I-X)
    if cur_type is not None:
        spans.append(Span(cur_start, len(tags), cur_type))
    return spans


def count_invalid_transitions(tags: Sequence[Union[str, int]]) -> int:
    """Number of I-X tags not preceded by B-X or I-X."""
    tags = normalise_tags(tags)
    bad, prev = 0, "O"
    for tag in tags:
        if tag.startswith("I-") and prev[2:] != tag[2:]:
            bad += 1
        prev = tag
    return bad


def repair_bio(tags: Sequence[Union[str, int]]) -> List[str]:
    """Rewrite invalid I-X as B-X. Spans are identical to bio_to_spans output."""
    tags = normalise_tags(tags)
    out, prev = [], "O"
    for tag in tags:
        if tag.startswith("I-") and prev[2:] != tag[2:]:
            tag = "B-" + tag[2:]
        out.append(tag)
        prev = tag
    return out


def spans_to_entities(tokens: Sequence[str], spans: Sequence[Span]) -> List[Dict[str, str]]:
    return [{"text": " ".join(tokens[s.start:s.end]), "type": s.type} for s in spans]


def bio_to_entities(tokens: Sequence[str], tags: Sequence[Union[str, int]]) -> List[Dict[str, str]]:
    if len(tokens) != len(tags):
        raise ValueError(f"length mismatch: {len(tokens)} tokens vs {len(tags)} tags")
    return spans_to_entities(tokens, bio_to_spans(tags))


def bio_to_json(tokens: Sequence[str], tags: Sequence[Union[str, int]]) -> str:
    """Compact JSON string in the exact required output format."""
    return entities_to_json(bio_to_entities(tokens, tags))


def entities_to_json(entities: Sequence[Dict[str, str]]) -> str:
    payload = {"entities": [{"text": e["text"], "type": e["type"]} for e in entities]}
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def sentence_of(tokens: Sequence[str]) -> str:
    return " ".join(tokens)


def entity_tuples(tokens: Sequence[str], tags: Sequence[Union[str, int]]) -> List[Tuple[str, str]]:
    return [(e["text"], e["type"]) for e in bio_to_entities(tokens, tags)]
