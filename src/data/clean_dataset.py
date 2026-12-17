"""Cleaning rules for the machine-labelled naamapadam-hi train/validation splits.

Every rule is applied in a fixed order and logs: description, reason, rows
affected, rows remaining, and up to N before/after examples. All corpus
statistics used by the rules (type shares, tag rates) are computed on the
TRAIN split only. The test split is never read here except to remove
train/validation sentences that also occur in test (leakage), which compares
sentence keys only and does not look at test labels.

Rules (train):
  R0 malformed       drop rows with no tokens, token/tag length mismatch or unknown tags
  R1 leakage         drop rows whose exact or normalised sentence occurs in test or validation
  R2 duplicates      drop repeated sentences (normalised key), keep the first occurrence
  R3 bio_repair      rewrite invalid I-X as B-X (rows kept; spans unchanged)
  R4 span_trim       strip punctuation, case markers/function words and pronouns from entity
                     edges and leading honorifics; spans that become empty are set to O
  R5 runaway_span    drop rows with an entity span that contains a clause-level word (ने, को, से,
                     में, पर, है, था, कि ...) or a comma/bracket inside it, or is longer than 10 tokens
  R6 non_hindi       drop rows where < 50% of letters are Devanagari
  R7 type_outlier    drop rows containing an entity string (>= 50 train occurrences) labelled
                     with a type that accounts for < 5% of its occurrences
  R8 missed_entity   drop rows where a single-token string that is labelled as an entity in
                     >= 90% of its >= 100 train occurrences appears untagged

Validation: R0, R1 (test overlap only), R2, R3. Validation is NOT otherwise cleaned so that
both arms of the cleaned-vs-unfiltered ablation are selected on the same validation set.
"""
from __future__ import annotations

import logging
import unicodedata
from collections import Counter, defaultdict
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .bio_to_json import VALID_TAGS, bio_to_spans, count_invalid_transitions, repair_bio
from .leakage_check import exact_key, norm_key

log = logging.getLogger(__name__)

# Closed word lists. These are grammatical words that cannot begin or end a named
# entity under CoNLL-2003 guidelines (which the dataset card says were followed).
CASE_MARKERS_FUNCTION_WORDS = {
    "के", "की", "का", "में", "से", "को", "ने", "पर", "और", "तथा", "एवं", "व", "या", "ही", "भी",
    "तो", "है", "हैं", "था", "थे", "थी", "हो", "कि", "लिए", "द्वारा", "तक", "साथ", "वाले",
    "वाली", "वाला", "एक", "इसी", "यानी",
}
# "आप" is deliberately absent: it is also the abbreviation of Aam Aadmi Party (ORG).
PRONOUNS = {
    "उन्होंने", "उन्हें", "उनके", "उनकी", "उनका", "उन", "वह", "वे", "वो", "यह", "ये", "इस", "इन",
    "इसके", "इसकी", "इसका", "उसके", "उसकी", "उसका", "उसने", "उसे", "इसे", "मैं", "हम", "हमें",
    "हमारे", "हमारी", "मुझे", "मेरा", "मेरी", "मेरे", "आपके", "आपकी", "तुम", "उन्हीं", "इन्होंने",
    "जिन्होंने", "जो", "जिसने", "जिनके", "जिसके", "अपने", "अपनी", "अपना",
}
HONORIFICS = {"श्री", "श्रीमती", "सुश्री", "श्रीमान", "डॉ", "डॉ.", "डा", "डा.", "डॉक्टर", "स्व.",
              "स्वर्गीय", "मिस्टर", "मिसेज", "कुमारी", "जनाब"}
EDGE_STRIP = CASE_MARKERS_FUNCTION_WORDS | PRONOUNS
# Words/punctuation that should never occur *inside* a PER/ORG/LOC name. Genitive
# markers (का/के/की) and conjunctions (और/एवं/तथा) are excluded because they do occur
# inside official names ("वाणिज्य और उद्योग मंत्रालय").
INTERNAL_FORBIDDEN = {"ने", "को", "से", "में", "पर", "है", "हैं", "था", "थे", "थी", "हो", "कि",
                      "लिए", "द्वारा", ",", "(", ")", "।", "\"", "'"} | PRONOUNS
MAX_SPAN_TOKENS = 10


def is_punct(tok: str) -> bool:
    return bool(tok) and all(unicodedata.category(c)[0] in "PS" for c in tok)


def devanagari_ratio(tokens: Sequence[str]) -> float:
    letters = [c for t in tokens for c in t if unicodedata.category(c)[0] in "LM"]
    if not letters:
        return 0.0
    return sum(1 for c in letters if "ऀ" <= c <= "ॿ") / len(letters)


def trim_spans(tokens: Sequence[str], tags: Sequence[str]) -> List[str]:
    """Apply R4 to one (already BIO-valid) tag sequence and return new tags."""
    new = ["O"] * len(tags)
    for sp in bio_to_spans(tags):
        s, e = sp.start, sp.end
        changed = True
        while s < e and changed:
            changed = False
            if is_punct(tokens[s]) or tokens[s] in EDGE_STRIP or tokens[s] in HONORIFICS:
                s += 1; changed = True
            elif is_punct(tokens[e - 1]) or tokens[e - 1] in EDGE_STRIP:
                e -= 1; changed = True
        if s < e:
            new[s] = "B-" + sp.type
            for i in range(s + 1, e):
                new[i] = "I-" + sp.type
    return new


def fmt(tokens, tags) -> str:
    return " ".join(f"{w}/{t}" if t != "O" else w for w, t in zip(tokens, tags))


class RuleLog:
    def __init__(self, n_examples: int = 3):
        self.rules: List[Dict] = []
        self.n_examples = n_examples

    def add(self, name, description, reason, before_rows, after_rows, affected, examples):
        entry = {"rule": name, "description": description, "reason": reason,
                 "rows_before": before_rows, "rows_affected": affected,
                 "rows_remaining": after_rows, "examples": examples[: self.n_examples]}
        self.rules.append(entry)
        log.info("%s: affected=%d remaining=%d", name, affected, after_rows)


def _drop(rows, pred: Callable[[Dict], bool], rl: RuleLog, name, desc, reason, ex_fn=None):
    keep, ex, n = [], [], 0
    for r in rows:
        if pred(r):
            n += 1
            if len(ex) < rl.n_examples:
                ex.append({"id": r["id"], "before": ex_fn(r) if ex_fn else fmt(r["tokens"], r["tags"]),
                           "after": "<row removed>"})
        else:
            keep.append(r)
    rl.add(name, desc, reason, len(rows), len(keep), n, ex)
    return keep


def _malformed(r) -> bool:
    t, g = r.get("tokens"), r.get("tags")
    return (not t or not g or len(t) != len(g) or any(x not in VALID_TAGS for x in g)
            or any(not isinstance(w, str) or not w.strip() for w in t))


def entity_stats(rows) -> Tuple[Dict[str, Counter], Counter]:
    """Train-only: per-string type counts and per-token occurrence counts."""
    types: Dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        for sp in bio_to_spans(r["tags"]):
            types[" ".join(r["tokens"][sp.start:sp.end])][sp.type] += 1
    return types, Counter()


def clean_train(train: List[Dict], test: List[Dict], validation: List[Dict],
                n_examples: int = 3,
                type_min_count: int = 50, type_min_share: float = 0.05,
                miss_min_count: int = 100, miss_min_rate: float = 0.90,
                min_devanagari: float = 0.5) -> Tuple[List[Dict], RuleLog]:
    rl = RuleLog(n_examples)
    rows = [dict(r) for r in train]

    rows = _drop(rows, _malformed, rl, "R0_malformed",
                 "Drop rows with empty tokens, token/tag length mismatch, blank tokens or unknown tags.",
                 "Cannot be converted to a faithful sentence/label pair.")

    held = [r for r in test + validation if r.get("tokens")]
    ek = {exact_key(r["tokens"]) for r in held}
    nk = {norm_key(r["tokens"]) for r in held}
    rows = _drop(rows, lambda r: exact_key(r["tokens"]) in ek or norm_key(r["tokens"]) in nk, rl,
                 "R1_leakage", "Drop train rows whose exact or normalised sentence occurs in test or validation.",
                 "Prevents test leakage and keeps validation a true held-out set for checkpoint selection.")

    seen = set()

    def dup(r):
        k = norm_key(r["tokens"])
        if k in seen:
            return True
        seen.add(k)
        return False
    rows = _drop(rows, dup, rl, "R2_duplicates",
                 "Drop repeated sentences (normalised key), keeping the first occurrence.",
                 "Duplicates waste the fixed training budget and over-weight a few sentences.")

    n, ex = 0, []
    for r in rows:
        if count_invalid_transitions(r["tags"]):
            new = repair_bio(r["tags"])
            n += 1
            if len(ex) < n_examples:
                ex.append({"id": r["id"], "before": fmt(r["tokens"], r["tags"]), "after": fmt(r["tokens"], new)})
            r["tags"] = new
    rl.add("R3_bio_repair", "Rewrite I-X that does not follow B-X/I-X as B-X (row kept).",
           "Makes training targets BIO-valid; entity spans are identical to the conlleval reading "
           "used by the scorer, so no information is lost.", len(rows), len(rows), n, ex)

    n, removed_spans, trimmed_spans, ex = 0, 0, 0, []
    for r in rows:
        new = trim_spans(r["tokens"], r["tags"])
        if new != r["tags"]:
            n += 1
            old_sp, new_sp = bio_to_spans(r["tags"]), bio_to_spans(new)
            removed_spans += len(old_sp) - len(new_sp)
            trimmed_spans += sum(1 for s in new_sp if (s.start, s.end, s.type) not in
                                 {(o.start, o.end, o.type) for o in old_sp})
            if len(ex) < n_examples * 2:
                ex.append({"id": r["id"], "before": fmt(r["tokens"], r["tags"]), "after": fmt(r["tokens"], new)})
            r["tags"] = new
    rl.add("R4_span_trim",
           "Strip punctuation, case markers/function words and pronouns from entity edges and leading "
           "honorifics (श्री, श्रीमती, डॉ ...); spans that become empty are relabelled O (row kept).",
           "Projection from English aligns names onto adjacent postpositions and onto pronouns "
           "(e.g. 'उन्होंने' tagged PER 1,605 times). CoNLL-2003 guidelines exclude titles and function words.",
           len(rows), len(rows), n, ex)
    rl.rules[-1]["spans_removed"] = removed_spans
    rl.rules[-1]["spans_trimmed"] = trimmed_spans

    def runaway(r):
        for sp in bio_to_spans(r["tags"]):
            inner = r["tokens"][sp.start:sp.end]
            if len(inner) > MAX_SPAN_TOKENS or any(w in INTERNAL_FORBIDDEN for w in inner):
                return True
        return False
    rows = _drop(rows, runaway, rl, "R5_runaway_span",
                 f"Drop rows containing an entity span longer than {MAX_SPAN_TOKENS} tokens or containing a "
                 "clause-level word (ने, को, से, में, पर, है, था, कि, pronouns) or a comma/bracket/danda inside it.",
                 "Alignment failures make a label run across the rest of the clause; the true span is unknown, "
                 "so the row is removed rather than guessed.")

    rows = _drop(rows, lambda r: devanagari_ratio(r["tokens"]) < min_devanagari, rl, "R6_non_hindi",
                 f"Drop rows where fewer than {min_devanagari:.0%} of letters are Devanagari.",
                 "Mis-aligned or untranslated (English/Urdu) sentences are off-task for Hindi NER.")

    types, _ = entity_stats(rows)
    outlier = set()
    for s, c in types.items():
        tot = sum(c.values())
        if tot >= type_min_count:
            for t, k in c.items():
                if k / tot < type_min_share:
                    outlier.add((s, t))

    def has_outlier(r):
        return any((" ".join(r["tokens"][sp.start:sp.end]), sp.type) in outlier
                   for sp in bio_to_spans(r["tags"]))
    rows = _drop(rows, has_outlier, rl, "R7_type_outlier",
                 f"Drop rows containing an entity string seen >= {type_min_count} times in train whose "
                 f"label in this row is a type used for < {type_min_share:.0%} of its occurrences.",
                 "Frequent strings with a near-unanimous type (e.g. 'मोदी' PER 98.8%) labelled otherwise "
                 "are almost always projection errors. Rare strings are never touched, so rare entities "
                 "are not removed; genuinely ambiguous strings (majority share < 95%) are kept.")
    rl.rules[-1]["outlier_string_type_pairs"] = len(outlier)

    # R7: missed entities
    ent_count: Counter = Counter()
    for r in rows:
        for sp in bio_to_spans(r["tags"]):
            if sp.end - sp.start == 1:
                ent_count[r["tokens"][sp.start]] += 1
    cand = {w for w, c in ent_count.items() if c >= miss_min_count}
    tok_count: Counter = Counter(w for r in rows for w in r["tokens"] if w in cand)
    reliable = {w for w in cand if ent_count[w] / tok_count[w] >= miss_min_rate}

    def missed(r):
        return any(w in reliable and t == "O" for w, t in zip(r["tokens"], r["tags"]))
    rows = _drop(rows, missed, rl, "R8_missed_entity",
                 f"Drop rows where a single-token string labelled as an entity in >= {miss_min_rate:.0%} of "
                 f"its >= {miss_min_count} train occurrences appears with tag O.",
                 "Incomplete annotation teaches the model to skip entities (false negatives in the labels).")
    rl.rules[-1]["reliable_strings"] = len(reliable)
    return rows, rl


def clean_validation(validation: List[Dict], test: List[Dict], n_examples: int = 3):
    rl = RuleLog(n_examples)
    rows = [dict(r) for r in validation]
    rows = _drop(rows, _malformed, rl, "V0_malformed", "As R0.", "As R0.")
    t = [r for r in test if r.get("tokens")]
    ek, nk = {exact_key(r["tokens"]) for r in t}, {norm_key(r["tokens"]) for r in t}
    rows = _drop(rows, lambda r: exact_key(r["tokens"]) in ek or norm_key(r["tokens"]) in nk, rl,
                 "V1_test_overlap", "Drop validation rows whose exact or normalised sentence occurs in test.",
                 "Checkpoint selection on test sentences would leak test information.")
    seen = set()

    def dup(r):
        k = norm_key(r["tokens"])
        if k in seen:
            return True
        seen.add(k)
        return False
    rows = _drop(rows, dup, rl, "V2_duplicates", "As R2.", "As R2.")
    n = 0
    for r in rows:
        if count_invalid_transitions(r["tags"]):
            r["tags"] = repair_bio(r["tags"]); n += 1
    rl.add("V3_bio_repair", "As R3.", "As R3.", len(rows), len(rows), n, [])
    return rows, rl
