import json

import pytest

from src.data.bio_to_json import (bio_to_entities, bio_to_json, count_invalid_transitions,
                                  repair_bio, bio_to_spans)
from src.evaluation.scorer import score
from src.utils.json_parser import parse_output

CARD_TOKENS = ['उन्हेनें', 'शिकांगों', 'में', 'बोरोडिन', 'की', 'पत्नी', 'को', 'तथा', 'वाशिंगटन',
               'में', 'रूसी', 'व्यापार', 'संघ', 'को', 'पैसे', 'भेजे', '।']


# ---------------- BIO -> JSON ----------------
def test_multi_token_and_types():
    tags = ["O", "B-LOC", "O", "B-PER", "O", "O", "O", "O", "B-LOC", "O", "B-ORG", "I-ORG",
            "I-ORG", "O", "O", "O", "O"]
    ents = bio_to_entities(CARD_TOKENS, tags)
    assert ents == [{"text": "शिकांगों", "type": "LOC"}, {"text": "बोरोडिन", "type": "PER"},
                    {"text": "वाशिंगटन", "type": "LOC"}, {"text": "रूसी व्यापार संघ", "type": "ORG"}]
    sent = " ".join(CARD_TOKENS)
    assert all(e["text"] in sent for e in ents)


def test_empty_entities():
    assert bio_to_json(["एक", "दो"], ["O", "O"]) == '{"entities":[]}'
    assert bio_to_json([], []) == '{"entities":[]}'


def test_invalid_I_starts_entity():
    assert bio_to_entities(["क", "ख"], ["I-PER", "I-PER"]) == [{"text": "क ख", "type": "PER"}]
    assert bio_to_entities(["क", "ख", "ग"], ["O", "I-LOC", "O"]) == [{"text": "ख", "type": "LOC"}]
    # type switch inside an entity opens a new entity
    assert bio_to_entities(["क", "ख"], ["B-PER", "I-ORG"]) == [
        {"text": "क", "type": "PER"}, {"text": "ख", "type": "ORG"}]


def test_consecutive_B_are_separate():
    assert bio_to_entities(["क", "ख"], ["B-PER", "B-PER"]) == [
        {"text": "क", "type": "PER"}, {"text": "ख", "type": "PER"}]


def test_entity_at_sentence_end_and_start():
    assert bio_to_entities(["क", "ख", "ग"], ["B-ORG", "O", "B-LOC"]) == [
        {"text": "क", "type": "ORG"}, {"text": "ग", "type": "LOC"}]


def test_int_tags_and_errors():
    assert bio_to_entities(["क", "ख"], [1, 2]) == [{"text": "क ख", "type": "PER"}]
    with pytest.raises(ValueError):
        bio_to_entities(["क"], ["B-MISC"])
    with pytest.raises(ValueError):
        bio_to_entities(["क", "ख"], ["O"])


def test_repair_and_count():
    tags = ["I-PER", "O", "B-LOC", "I-ORG", "I-ORG"]
    assert count_invalid_transitions(tags) == 2
    rep = repair_bio(tags)
    assert rep == ["B-PER", "O", "B-LOC", "B-ORG", "I-ORG"]
    assert count_invalid_transitions(rep) == 0
    assert bio_to_spans(tags) == bio_to_spans(rep)


def test_json_output_is_compact_and_unicode():
    s = bio_to_json(["नई", "दिल्ली"], ["B-LOC", "I-LOC"])
    assert s == '{"entities":[{"text":"नई दिल्ली","type":"LOC"}]}'
    assert json.loads(s)["entities"][0]["text"] == "नई दिल्ली"


# ---------------- JSON parser ----------------
def test_parser_valid():
    r = parse_output('{"entities":[{"text":"मोदी","type":"PER"}]}')
    assert r.strict_valid and r.entities == [{"text": "मोदी", "type": "PER"}]
    r = parse_output('  {"entities": []}\n')
    assert r.strict_valid and r.entities == []


@pytest.mark.parametrize("raw,code", [
    ("", "empty_output"),
    ("no json here", "no_json_object"),
    ('{"entities":[{"text":"a","type":"PER"}', "json_syntax"),
    ('{"entities": [ {"text": "a" "type": "PER"} ]}', "json_syntax"),
    ('Here you go: {"entities":[]}', "extra_text"),
    ('```json\n{"entities":[]}\n```', "markdown_fence"),
    ('[{"text":"a","type":"PER"}]', "top_level_not_object"),
    ('{"ents":[]}', "missing_entities_key"),
    ('{"entities":[],"note":"x"}', "extra_top_level_keys"),
    ('{"entities":"none"}', "entities_not_list"),
    ('{"entities":["a"]}', "entity_not_object"),
    ('{"entities":[{"type":"PER"}]}', "missing_text"),
    ('{"entities":[{"text":"a"}]}', "missing_type"),
    ('{"entities":[{"text":"a","type":"PER","score":1}]}', "extra_entity_fields"),
    ('{"entities":[{"text":"a","type":"MISC"}]}', "invalid_type"),
    ('{"entities":[{"text":"","type":"PER"}]}', "text_not_string_or_empty"),
])
def test_parser_invalid(raw, code):
    r = parse_output(raw)
    assert not r.strict_valid
    assert code in r.errors
    assert r.entities == []  # strict policy: invalid output => no predictions


def test_parser_salvage_kept_separately():
    r = parse_output('```json\n{"entities":[{"text":"दिल्ली","type":"LOC"}]}\n```')
    assert r.salvaged == [{"text": "दिल्ली", "type": "LOC"}] and r.entities == []


def test_parser_braces_inside_strings():
    r = parse_output('{"entities":[{"text":"a}b","type":"ORG"}]}')
    assert r.strict_valid and r.entities[0]["text"] == "a}b"


# ---------------- scorer ----------------
def test_scorer_exact_and_duplicates():
    gold = [[("भारत", "LOC"), ("भारत", "LOC"), ("मोदी", "PER")]]
    pred = [[("भारत", "LOC"), ("मोदी", "ORG"), ("दिल्ली", "LOC")]]
    m = score(gold, pred)
    assert m["LOC"]["tp"] == 1 and m["LOC"]["fp"] == 1 and m["LOC"]["fn"] == 1
    assert m["PER"]["fn"] == 1 and m["ORG"]["fp"] == 1
    o = m["overall_micro"]
    assert (o["tp"], o["fp"], o["fn"]) == (1, 2, 2)
    assert o["precision"] == pytest.approx(1 / 3) and o["recall"] == pytest.approx(1 / 3)


def test_scorer_repeated_prediction_does_not_inflate():
    m = score([[("क", "PER")]], [[("क", "PER")] * 3])
    assert m["PER"]["tp"] == 1 and m["PER"]["fp"] == 2


def test_scorer_partial_span_is_wrong():
    m = score([[("नरेंद्र मोदी", "PER")]], [[("मोदी", "PER")]])
    assert m["overall_micro"]["tp"] == 0 and m["overall_micro"]["fp"] == 1


def test_scorer_perfect_and_empty():
    assert score([[("क", "LOC")], []], [[("क", "LOC")], []])["overall_micro"]["f1"] == 1.0
    assert score([[]], [[]])["overall_micro"]["f1"] == 0.0
    with pytest.raises(ValueError):
        score([[]], [])


def test_tokenizer_source_falls_back_to_base_repo(tmp_path):
    # Trainer checkpoints contain only the adapter; the tokenizer must come from the base repo
    from src.models.inference import tokenizer_source
    (tmp_path / "adapter_config.json").write_text("{}")
    assert tokenizer_source("Qwen/Qwen3.5-0.8B", str(tmp_path)) == "Qwen/Qwen3.5-0.8B"
    assert tokenizer_source("Qwen/Qwen3.5-0.8B", None) == "Qwen/Qwen3.5-0.8B"
    (tmp_path / "tokenizer_config.json").write_text("{}")
    assert tokenizer_source("Qwen/Qwen3.5-0.8B", str(tmp_path)) == str(tmp_path)
