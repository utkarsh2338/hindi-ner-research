from src.data.clean_dataset import clean_train, devanagari_ratio, trim_spans
from src.data.leakage_check import norm_key, normalise_text


def test_trim_strips_titles_postpositions_pronouns():
    toks = ["श्री", "पीयूष", "गोयल", "ने", "कहा"]
    assert trim_spans(toks, ["B-PER", "I-PER", "I-PER", "I-PER", "O"]) == ["O", "B-PER", "I-PER", "O", "O"]
    assert trim_spans(["उन्होंने", "कहा"], ["B-PER", "O"]) == ["O", "O"]
    assert trim_spans(["(", "इसरो", ")"], ["B-ORG", "I-ORG", "I-ORG"]) == ["O", "B-ORG", "O"]
    # internal genitive / conjunction are kept
    t = ["वाणिज्य", "और", "उद्योग", "मंत्रालय"]
    assert trim_spans(t, ["B-ORG", "I-ORG", "I-ORG", "I-ORG"]) == ["B-ORG", "I-ORG", "I-ORG", "I-ORG"]
    # AAP (आप) is not treated as a pronoun
    assert trim_spans(["आप"], ["B-ORG"]) == ["B-ORG"]


def test_normalisation():
    assert normalise_text("क़िला ,  दिल्ली।") == normalise_text("किला दिल्ली")
    assert norm_key(["5", "लोग"]) != norm_key(["6", "लोग"])
    assert devanagari_ratio(["Redmi", "Note"]) == 0.0 and devanagari_ratio(["भारत"]) == 1.0


def test_clean_train_removes_leakage_and_duplicates():
    test = [{"id": "test-0", "tokens": ["भारत", "जीता", "।"], "tags": ["B-LOC", "O", "O"]}]
    val = [{"id": "validation-0", "tokens": ["चीन", "हारा"], "tags": ["B-LOC", "O"]}]
    train = [
        {"id": "train-0", "tokens": ["भारत", "जीता", "."], "tags": ["B-LOC", "O", "O"]},  # normalised leak
        {"id": "train-1", "tokens": ["मोदी", "आए"], "tags": ["B-PER", "O"]},
        {"id": "train-2", "tokens": ["मोदी", "आए"], "tags": ["B-PER", "O"]},  # duplicate
        {"id": "train-3", "tokens": ["राम", "आए"], "tags": ["I-PER", "O"]},  # repaired, kept
        {"id": "train-4", "tokens": ["राम"], "tags": ["B-PER", "O"]},  # malformed
    ]
    rows, rl = clean_train(train, test, val)
    assert [r["id"] for r in rows] == ["train-1", "train-3"]
    assert rows[1]["tags"] == ["B-PER", "O"]
    by = {r["rule"]: r for r in rl.rules}
    assert by["R0_malformed"]["rows_affected"] == 1 and by["R1_leakage"]["rows_affected"] == 1
    assert by["R2_duplicates"]["rows_affected"] == 1 and by["R3_bio_repair"]["rows_affected"] == 1
