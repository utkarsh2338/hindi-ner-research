"""Parse and validate model outputs against the required JSON schema.

Required: {"entities": [{"text": <non-empty str>, "type": "PER"|"ORG"|"LOC"}, ...]}

``parse_output`` returns a ``ParseResult`` with

* ``strict_valid``: the output is *exactly* one JSON object in the schema
  (surrounding whitespace allowed; no markdown fences, no extra prose, no extra
  keys, no missing fields, no invalid types).
* ``entities``: predictions used for scoring. If the output is not strictly
  valid, ``entities`` is ``[]`` under the default (strict) policy, so an invalid
  output can still be scored but only contributes false negatives. A lenient
  salvage (``salvaged``) is kept separately for diagnostics only.
* ``errors``: list of machine-readable error codes (several may apply).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

VALID_TYPES = {"PER", "ORG", "LOC"}
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)

ERROR_CODES = [
    "empty_output",
    "no_json_object",
    "json_syntax",
    "extra_text",
    "markdown_fence",
    "top_level_not_object",
    "missing_entities_key",
    "extra_top_level_keys",
    "entities_not_list",
    "entity_not_object",
    "missing_text",
    "missing_type",
    "extra_entity_fields",
    "invalid_type",
    "text_not_string_or_empty",
]


@dataclass
class ParseResult:
    raw: str
    strict_valid: bool
    entities: List[Dict[str, str]]
    salvaged: List[Dict[str, str]]
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"strict_valid": self.strict_valid, "entities": self.entities,
                "salvaged": self.salvaged, "errors": self.errors}


def _first_json_object(text: str) -> Optional[tuple]:
    """Return (start, end) of the balanced {...} block opened by the first "{".

    Returns (start, -1) if that brace is never closed (truncated output), and
    None if the text has no "{" at all. Inner objects are deliberately not
    searched: an unclosed outer object is a syntax error, not a valid entity.
    """
    start = text.find("{")
    if start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return start, i + 1
        return start, -1
    return None


def _validate(obj: Any, errors: List[str]) -> List[Dict[str, str]]:
    """Validate the schema; return the well-formed entities found (lenient)."""
    good: List[Dict[str, str]] = []
    if not isinstance(obj, dict):
        errors.append("top_level_not_object")
        return good
    if "entities" not in obj:
        errors.append("missing_entities_key")
        return good
    if set(obj) - {"entities"}:
        errors.append("extra_top_level_keys")
    ents = obj["entities"]
    if not isinstance(ents, list):
        errors.append("entities_not_list")
        return good
    for e in ents:
        if not isinstance(e, dict):
            errors.append("entity_not_object")
            continue
        ok = True
        if "text" not in e:
            errors.append("missing_text"); ok = False
        elif not isinstance(e["text"], str) or not e["text"].strip():
            errors.append("text_not_string_or_empty"); ok = False
        if "type" not in e:
            errors.append("missing_type"); ok = False
        elif e["type"] not in VALID_TYPES:
            errors.append("invalid_type"); ok = False
        if set(e) - {"text", "type"}:
            errors.append("extra_entity_fields")
        if ok:
            good.append({"text": e["text"], "type": e["type"]})
    return good


def parse_output(raw: Optional[str]) -> ParseResult:
    errors: List[str] = []
    if raw is None or not raw.strip():
        return ParseResult(raw or "", False, [], [], ["empty_output"])
    text = raw.strip()
    fence = _FENCE_RE.match(text)
    if fence:
        errors.append("markdown_fence")
        text = fence.group(1).strip()
    try:  # whole text is JSON (covers non-object top levels such as lists)
        obj = json.loads(text)
        salvaged = _validate(obj, errors)
        errors = list(dict.fromkeys(errors))
        return ParseResult(raw, not errors, salvaged if not errors else [], salvaged, errors)
    except json.JSONDecodeError:
        pass
    span = _first_json_object(text)
    if span is None:
        errors.append("no_json_object")
        return ParseResult(raw, False, [], [], errors)
    s, e = span
    if e == -1:
        errors.append("json_syntax")  # unclosed object, e.g. truncated generation
        return ParseResult(raw, False, [], [], errors)
    if text[:s].strip() or text[e:].strip():
        errors.append("extra_text")
    try:
        obj = json.loads(text[s:e])
    except json.JSONDecodeError:
        errors.append("json_syntax")
        return ParseResult(raw, False, [], [], errors)
    salvaged = _validate(obj, errors)
    # de-duplicate error codes but keep order
    errors = list(dict.fromkeys(errors))
    strict = not errors
    return ParseResult(raw, strict, salvaged if strict else [], salvaged, errors)
