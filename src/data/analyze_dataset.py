"""Dataset statistics and label-noise diagnostics.

``split_stats`` describes one split; ``noise_report`` counts candidate
annotation errors in the (raw) train split by category and samples real
examples with a fixed seed for manual inspection. Candidates are *heuristic*
flags; the README reports a manual verdict for the sampled examples.
"""
from __future__ import annotations

import random
import statistics
from collections import Counter, defaultdict
from typing import Dict, List

from .bio_to_json import VALID_TAGS, bio_to_spans, count_invalid_transitions
from .clean_dataset import (EDGE_STRIP, HONORIFICS, INTERNAL_FORBIDDEN, MAX_SPAN_TOKENS, PRONOUNS,
                            devanagari_ratio, fmt, is_punct)


def _pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0


def split_stats(rows: List[Dict], top_k: int = 20) -> Dict:
    lens, ent_per_sent, ent_len = [], [], defaultdict(Counter)
    types, tags, top = Counter(), Counter(), defaultdict(Counter)
    empty = mismatch = unknown = invalid_bio_rows = invalid_bio_tags = no_ent = ws_tokens = 0
    for r in rows:
        t, g = r.get("tokens") or [], r.get("tags") or []
        if not t:
            empty += 1
            continue
        if len(t) != len(g):
            mismatch += 1
            continue
        if any(x not in VALID_TAGS for x in g):
            unknown += 1
            continue
        ws_tokens += sum(1 for w in t if w != w.strip())
        lens.append(len(t))
        tags.update(g)
        k = count_invalid_transitions(g)
        invalid_bio_tags += k
        invalid_bio_rows += k > 0
        spans = bio_to_spans(g)
        ent_per_sent.append(len(spans))
        no_ent += not spans
        for s in spans:
            types[s.type] += 1
            ent_len[s.type][min(s.end - s.start, 6)] += 1
            top[s.type][" ".join(t[s.start:s.end])] += 1
    n_ok = len(lens)
    total_ent = sum(types.values())
    return {
        "rows": len(rows), "empty_rows": empty, "length_mismatch_rows": mismatch,
        "unknown_tag_rows": unknown, "tokens_with_surrounding_whitespace": ws_tokens,
        "valid_rows": n_ok,
        "sentence_length_tokens": {"mean": round(statistics.mean(lens), 2) if lens else 0,
                                   "median": statistics.median(lens) if lens else 0,
                                   "p95": _pct(lens, 0.95), "min": min(lens) if lens else 0,
                                   "max": max(lens) if lens else 0},
        "entities_total": total_ent,
        "entities_by_type": dict(types),
        "entity_type_share": {k: round(v / total_ent, 4) for k, v in types.items()} if total_ent else {},
        "entities_per_sentence_mean": round(total_ent / n_ok, 3) if n_ok else 0,
        "rows_without_entities": no_ent,
        "rows_without_entities_share": round(no_ent / n_ok, 4) if n_ok else 0,
        "invalid_bio_rows": invalid_bio_rows, "invalid_bio_tags": invalid_bio_tags,
        "tag_counts": dict(tags),
        "entity_length_tokens_by_type": {k: {("6+" if L == 6 else str(L)): c for L, c in sorted(v.items())}
                                         for k, v in ent_len.items()},
        "top_entities": {k: v.most_common(top_k) for k, v in top.items()},
    }


def noise_report(train: List[Dict], n_examples: int = 8, seed: int = 13) -> Dict:
    """Count heuristic noise categories on the raw train split and sample examples."""
    rng = random.Random(seed)
    cats = defaultdict(list)  # category -> list of row indices
    span_counts = Counter()
    types = defaultdict(Counter)
    for r in train:
        for s in bio_to_spans(r["tags"]):
            types[" ".join(r["tokens"][s.start:s.end])][s.type] += 1

    # frequent two-token entities for partial / inconsistent segmentation checks
    two_tok = {e for e, c in types.items() if e.count(" ") == 1 and sum(c.values()) >= 100}

    for i, r in enumerate(train):
        t, g = r["tokens"], r["tags"]
        if count_invalid_transitions(g):
            cats["invalid_bio_transition"].append(i)
        spans = bio_to_spans(g)
        for s in spans:
            inner = t[s.start:s.end]
            text = " ".join(inner)
            if all(w in PRONOUNS for w in inner):
                cats["false_positive_pronoun"].append(i); span_counts["false_positive_pronoun"] += 1
            elif all(is_punct(w) or w in EDGE_STRIP or w in HONORIFICS for w in inner):
                cats["false_positive_function_word_or_title"].append(i)
                span_counts["false_positive_function_word_or_title"] += 1
            elif (is_punct(inner[0]) or inner[0] in EDGE_STRIP or is_punct(inner[-1]) or inner[-1] in EDGE_STRIP):
                cats["boundary_function_word_or_punct"].append(i); span_counts["boundary_function_word_or_punct"] += 1
            elif inner[0] in HONORIFICS:
                cats["boundary_title_included"].append(i); span_counts["boundary_title_included"] += 1
            if len(inner) > MAX_SPAN_TOKENS or any(w in INTERNAL_FORBIDDEN for w in inner[1:-1]):
                cats["runaway_span"].append(i); span_counts["runaway_span"] += 1
            c = types[text]
            n = sum(c.values())
            if n >= 50 and c[s.type] / n < 0.05:
                cats["type_outlier"].append(i); span_counts["type_outlier"] += 1
            elif n >= 200 and c.most_common(1)[0][1] / n < 0.8:
                cats["ambiguous_type"].append(i); span_counts["ambiguous_type"] += 1
        # partial / inconsistent multi-token: frequent "X Y" entity where the pair appears
        # adjacent but is labelled as X-only, Y-only, or two separate entities
        for j in range(len(t) - 1):
            pair = t[j] + " " + t[j + 1]
            if pair in two_tok:
                a, b = g[j], g[j + 1]
                if a.startswith("B-") and b.startswith("B-"):
                    cats["inconsistent_multitoken_split"].append(i)
                elif (a.startswith("B-") and b == "O" and (j == 0 or g[j - 1] == "O")) or \
                        (a == "O" and b.startswith("B-") and (j + 2 >= len(g) or not g[j + 2].startswith("I-"))):
                    cats["partial_entity"].append(i)
        if devanagari_ratio(t) < 0.5:
            cats["non_hindi_sentence"].append(i)

    out = {"definitions": {
        "invalid_bio_transition": "I-X not preceded by B-X/I-X",
        "false_positive_pronoun": "entity consisting only of pronouns (e.g. उन्होंने)",
        "false_positive_function_word_or_title": "entity consisting only of punctuation, case markers or titles",
        "boundary_function_word_or_punct": "entity starting/ending with punctuation or a case marker/function word",
        "boundary_title_included": "entity starting with an honorific (श्री, डॉ ...), excluded by CoNLL guidelines",
        "runaway_span": f"span > {MAX_SPAN_TOKENS} tokens or containing a clause-level word/comma inside",
        "type_outlier": "string seen >= 50 times whose type in this row covers < 5% of its occurrences",
        "ambiguous_type": "string seen >= 200 times whose majority type covers < 80% (kept, reported)",
        "partial_entity": "frequent 2-token entity 'X Y' where only X or only Y is labelled",
        "inconsistent_multitoken_split": "frequent 2-token entity 'X Y' labelled as two separate B- entities",
        "non_hindi_sentence": "fewer than 50% of letters are Devanagari",
    }, "rows_flagged": {}, "spans_flagged": dict(span_counts), "examples": {}}
    for k, idx in cats.items():
        uniq = sorted(set(idx))
        out["rows_flagged"][k] = len(uniq)
        pick = rng.sample(uniq, min(n_examples, len(uniq)))
        out["examples"][k] = [{"id": train[i]["id"], "labelled": fmt(train[i]["tokens"], train[i]["tags"])}
                              for i in pick]
    out["total_rows"] = len(train)
    return out
