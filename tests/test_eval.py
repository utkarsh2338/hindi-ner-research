import json

from src.evaluation.bootstrap import bootstrap_ci, paired_bootstrap
from src.evaluation.error_analysis import categorise, summarise
from src.evaluation.evaluate import evaluate_generations, validate_predictions_file, write_predictions
from src.evaluation.scorer import sentence_counts

ROWS = [
    {"id": "t0", "sentence": "नरेंद्र मोदी ने नई दिल्ली में बैठक की ।",
     "entities": [{"text": "नरेंद्र मोदी", "type": "PER"}, {"text": "नई दिल्ली", "type": "LOC"}]},
    {"id": "t1", "sentence": "भाजपा ने बयान दिया ।", "entities": [{"text": "भाजपा", "type": "ORG"}]},
    {"id": "t2", "sentence": "", "entities": []},
]
GENS = [
    {"raw": '{"entities":[{"text":"मोदी","type":"PER"},{"text":"नई दिल्ली","type":"LOC"}]}', "seconds": 1.0},
    {"raw": '```json\n{"entities":[{"text":"भाजपा","type":"ORG"}]}\n```', "seconds": 1.0},
    {"raw": '{"entities":[]}', "seconds": 1.0},
]


def test_evaluate_generations_counts_invalid_and_scores():
    m = evaluate_generations(ROWS, GENS, n_boot=50)
    assert m["json_validity"]["n_invalid"] == 1
    assert m["json_validity"]["error_code_counts"]["markdown_fence"] == 1
    o = m["strict"]["overall_micro"]
    assert (o["tp"], o["fp"], o["fn"]) == (1, 1, 2)  # fenced ORG not credited under strict policy
    ol = m["lenient_salvaged"]["overall_micro"]
    assert ol["tp"] == 2


def test_predictions_file_roundtrip(tmp_path):
    p = tmp_path / "predictions.jsonl"
    write_predictions(ROWS, GENS, p, tmp_path / "raw.jsonl")
    lines = p.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and lines[1] == '{"entities":[]}'
    assert validate_predictions_file(p, 3)["ok"]
    assert not validate_predictions_file(p, 4)["ok"]


def test_error_categories():
    errs = categorise(ROWS, GENS)
    cats = sorted(e["category"] for e in errs)
    assert cats == ["boundary", "json_error"]
    assert summarise(errs)["by_category"]["boundary"] == 1


def test_bootstrap_deterministic_and_bounds():
    counts = [sentence_counts(r["entities"], json.loads(g["raw"].strip("`json\n"))["entities"])
              for r, g in zip(ROWS, GENS)]
    a = bootstrap_ci(counts, n_boot=200, seed=1)
    b = bootstrap_ci(counts, n_boot=200, seed=1)
    assert a == b
    assert a["micro_f1"]["lo"] <= a["micro_f1"]["point"] <= a["micro_f1"]["hi"]
    pb = paired_bootstrap(counts, counts, n_boot=100)
    assert pb["delta_point"] == 0 and pb["p_b_not_better"] == 1.0
