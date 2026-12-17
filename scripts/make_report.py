#!/usr/bin/env python
"""Fill the auto-generated tables in README.md from the result files.

Every number in a table between ``<!-- AUTO:name -->`` and ``<!-- /AUTO:name -->``
comes from a JSON file in results/. A missing file renders as an explicit
"Pending" line instead of a number.

    python scripts/make_report.py            # rewrites README.md in place
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def load(name):
    p = R / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pending(what, how):
    return f"_Pending: `{what}` does not exist yet ({how}). No number is reported until it does._"


def f(x, d=2):
    return f"{100 * x:.{d}f}"


def t_splits():
    s = load("dataset_stats.json")
    card = {"train": "985,787", "validation": "13,460", "test": "437 (card table) / 867 (task brief)"}
    rows = ["| split | rows (expected) | rows (actual) | empty rows | mean / median / max tokens | entities | PER / ORG / LOC share | rows without entities | invalid-BIO rows |",
            "|---|---|---|---|---|---|---|---|---|"]
    for k in ["train", "validation", "test"]:
        d = s[k]; L = d["sentence_length_tokens"]; sh = d["entity_type_share"]
        rows.append(f"| {k} | {card[k]} | {d['rows']:,} | {d['empty_rows']} | {L['mean']} / {L['median']} / {L['max']} | "
                    f"{d['entities_total']:,} | {f(sh['PER'],1)} / {f(sh['ORG'],1)} / {f(sh['LOC'],1)} % | "
                    f"{d['rows_without_entities']:,} ({f(d['rows_without_entities_share'],1)}%) | {d['invalid_bio_rows']:,} |")
    for k in ["train_clean", "validation_clean"]:
        d = s[k]; L = d["sentence_length_tokens"]; sh = d["entity_type_share"]
        rows.append(f"| {k} (after cleaning) | - | {d['rows']:,} | {d['empty_rows']} | {L['mean']} / {L['median']} / {L['max']} | "
                    f"{d['entities_total']:,} | {f(sh['PER'],1)} / {f(sh['ORG'],1)} / {f(sh['LOC'],1)} % | "
                    f"{d['rows_without_entities']:,} ({f(d['rows_without_entities_share'],1)}%) | {d['invalid_bio_rows']:,} |")
    return "\n".join(rows)


def t_entity_len():
    s = load("dataset_stats.json")
    rows = ["| split | type | 1 | 2 | 3 | 4 | 5 | 6+ |", "|---|---|---|---|---|---|---|---|"]
    for k in ["train", "test"]:
        for t in ["PER", "ORG", "LOC"]:
            d = s[k]["entity_length_tokens_by_type"][t]; tot = sum(d.values())
            rows.append(f"| {k} | {t} | " + " | ".join(f"{f(d.get(x, 0) / tot, 1)}%" for x in ["1", "2", "3", "4", "5", "6+"]) + " |")
    return "\n".join(rows)


def t_models():
    m = load("model_selection.json")
    rows = ["| model | params (Hub safetensors) | < 2B | license | gated | context | vocab | avg tokens / test sentence | tokens / word |",
            "|---|---|---|---|---|---|---|---|---|"]
    for r in m:
        t = r.get("tokenizer", {})
        rows.append(f"| {r['repo']} | {r['params_total']:,} | {'yes' if r.get('under_2B') else '**no**'} | {r['license']} | "
                    f"{r['gated'] or 'no'} | {r.get('max_position_embeddings', 'n/a'):,} | {r.get('vocab_size', 'n/a'):,} | "
                    f"{t.get('avg_tokens_per_nonempty_sentence', 'n/a')} | {t.get('tokens_per_word', 'n/a')} |")
    return "\n".join(rows)


def t_leakage():
    lk = load("leakage_report.json")
    rows = ["| check | exact | normalised |", "|---|---|---|"]
    for s, d in lk["within_split"].items():
        rows.append(f"| duplicates within {s} (redundant rows) | {d['exact']['redundant_rows']:,} | {d['normalised']['redundant_rows']:,} |")
    for k, d in lk["cross_split"].items():
        a, b = k.split("__")
        rows.append(f"| {a} rows whose sentence occurs in {b} | {d['exact']['rows_in_first_split']:,} | {d['normalised']['rows_in_first_split']:,} |")
    vt = lk["cross_split"]["validation__test"]["test_side_rows_affected"]["rows_in_first_split"]
    tt = lk["cross_split"]["train__test"]["test_side_rows_affected"]["rows_in_first_split"]
    rows.append(f"| test rows that also occur in validation / in train (normalised) | {vt} | {tt} |")
    return "\n".join(rows)


def t_cleaning():
    c = load("cleaning_log.json")
    rows = ["| rule | rows affected | rows remaining | extra |", "|---|---|---|---|"]
    for r in c["train"] + c["validation"]:
        extra = ", ".join(f"{k}={v:,}" for k, v in r.items() if k in ("spans_removed", "spans_trimmed", "outlier_string_type_pairs", "reliable_strings"))
        rows.append(f"| {r['rule']} | {r['rows_affected']:,} | {r['rows_remaining']:,} | {extra} |")
    return "\n".join(rows)


def t_noise():
    n = load("label_noise_report.json")
    rows = ["| category | definition | rows flagged | % of train |", "|---|---|---|---|"]
    for k, v in sorted(n["rows_flagged"].items(), key=lambda x: -x[1]):
        rows.append(f"| {k} | {n['definitions'][k]} | {v:,} | {f(v / n['total_rows'])} |")
    return "\n".join(rows)


def _metric_rows(items):
    rows = ["| system | P | R | micro-F1 | macro-F1 | PER F1 | ORG F1 | LOC F1 | invalid JSON | 95% CI micro-F1 |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for name, m in items:
        s = m["strict"]; o = s["overall_micro"]; ci = m["bootstrap_strict"]["micro_f1"]
        rows.append(f"| {name} | {f(o['precision'])} | {f(o['recall'])} | **{f(o['f1'])}** | {f(s['overall_macro']['f1'])} | "
                    f"{f(s['PER']['f1'])} | {f(s['ORG']['f1'])} | {f(s['LOC']['f1'])} | "
                    f"{m['json_validity']['n_invalid']}/{m['json_validity']['n_outputs']} ({f(m['json_validity']['invalid_rate'],1)}%) | "
                    f"{f(ci['lo'])} - {f(ci['hi'])} |")
    return rows


def _systems():
    items = []
    for name, p in [("Qwen3.5-0.8B zero-shot (CPU run)", "baseline/zero_shot_metrics.json"),
                    ("Qwen3.5-0.8B 3-shot (CPU run)", "baseline/few_shot_metrics.json"),
                    ("Qwen3.5-0.8B zero-shot (GPU run)", "baseline_gpu/zero_shot_metrics.json"),
                    ("Qwen3.5-0.8B 3-shot (GPU run)", "baseline_gpu/few_shot_metrics.json")]:
        m = load(p)
        if m:
            items.append((name, m))
    for run in ["clean20k_seed42", "clean20k_seed1234", "unfiltered20k_seed42"]:
        m = load(f"runs/{run}/test_metrics.json")
        if m:
            items.append((f"LoRA fine-tuned: {run}", m))
    return items


def t_baseline():
    items = [x for x in _systems() if "LoRA" not in x[0]]
    if not items:
        return pending("results/baseline/*_metrics.json", "run scripts/run_baseline.py")
    return "\n".join(_metric_rows(items))


def t_compare():
    items = _systems()
    if not any("LoRA" in n for n, _ in items):
        return "\n".join(_metric_rows(items)) + "\n\n" + pending("results/runs/*/test_metrics.json", "run the Colab notebook")
    return "\n".join(_metric_rows(items))


def t_per_entity():
    items = _systems()
    if not items:
        return pending("metrics", "run baseline / evaluation")
    rows = ["| system | type | support | TP | FP | FN | P | R | F1 |", "|---|---|---|---|---|---|---|---|---|"]
    for name, m in items:
        for t in ["PER", "ORG", "LOC", "overall_micro"]:
            d = m["strict"][t]
            rows.append(f"| {name} | {t} | {d['support']} | {d['tp']} | {d['fp']} | {d['fn']} | {f(d['precision'])} | {f(d['recall'])} | {f(d['f1'])} |")
    return "\n".join(rows)


def t_validity():
    items = _systems()
    if not items:
        return pending("metrics", "run baseline / evaluation")
    codes = sorted({c for _, m in items for c in m["json_validity"]["error_code_counts"]})
    rows = ["| system | outputs | strictly valid | invalid % | valid but empty | predicted entities not in sentence | " + " | ".join(codes) + " |",
            "|---|---|---|---|---|---|" + "---|" * len(codes)]
    for name, m in items:
        v = m["json_validity"]
        rows.append(f"| {name} | {v['n_outputs']} | {v['n_strict_valid']} | {f(v['invalid_rate'],1)} | {v['valid_outputs_with_empty_entities']} | "
                    f"{v['predicted_entities_not_substring_of_sentence']} | " + " | ".join(str(v['error_code_counts'].get(c, 0)) for c in codes) + " |")
    return "\n".join(rows)


def t_lenient():
    items = _systems()
    if not items:
        return pending("metrics", "run baseline / evaluation")
    rows = ["| system | strict micro-F1 | lenient (salvaged) micro-F1 |", "|---|---|---|"]
    for name, m in items:
        rows.append(f"| {name} | {f(m['strict']['overall_micro']['f1'])} | {f(m['lenient_salvaged']['overall_micro']['f1'])} |")
    return "\n".join(rows)


def t_ablation():
    a = load("ablation_results.json")
    if not a:
        return pending("results/ablation_results.json", "train unfiltered20k_seed42 and run scripts/evaluate.py")
    pb = a["paired_bootstrap_unfiltered_to_cleaned"]
    rows = ["| training data (20k rows, identical hyper-parameters) | micro-F1 | PER | ORG | LOC | invalid JSON |", "|---|---|---|---|---|---|"]
    for k in ["cleaned", "unfiltered"]:
        s = a[k]["strict"]
        rows.append(f"| {k} ({a[k]['run']}) | {f(s['overall_micro']['f1'])} | {f(s['PER']['f1'])} | {f(s['ORG']['f1'])} | {f(s['LOC']['f1'])} | {f(a[k]['json_validity']['invalid_rate'],1)}% |")
    rows.append(f"\nPaired bootstrap (cleaned minus unfiltered, {pb['n_boot']} resamples): delta = {f(pb['delta_point'])} points, "
                f"95% CI [{f(pb['delta_lo'])}, {f(pb['delta_hi'])}], share of resamples where cleaned is not better = {pb['p_b_not_better']:.3f}.")
    return "\n".join(rows)


def t_ci():
    c = load("confidence_intervals.json")
    if not c:
        return pending("results/confidence_intervals.json", "run scripts/evaluate.py")
    pb = c["baseline_vs_finetuned"]
    out = [f"Paired bootstrap, fine-tuned minus baseline ({c['baseline_file']}), {pb['n_boot']} resamples of the 867 test sentences: "
           f"delta micro-F1 = {f(pb['delta_point'])} points, 95% CI [{f(pb['delta_lo'])}, {f(pb['delta_hi'])}], "
           f"share of resamples where fine-tuned is not better = {pb['p_b_not_better']:.3f}.", "",
           "| run | test micro-F1 |", "|---|---|"]
    out += [f"| {k} | {f(v)} |" for k, v in c["per_run_test_micro_f1"].items()]
    return "\n".join(out)


def t_training():
    h = load("training_history.json")
    if not h:
        return pending("results/training_history.json", "run the Colab notebook, then scripts/plot_training.py")
    rows = ["| run | seed | device | train time (s) | peak GPU memory (GB) | final train loss | best val micro-F1 | selected checkpoint |",
            "|---|---|---|---|---|---|---|---|"]
    for k, v in h.items():
        tl = v["train_loss"][-1][1] if v["train_loss"] else "n/a"
        sel = v["selected"] or {}
        rows.append(f"| {k} | {v['seed']} | {(v.get('device') or {}).get('name')} | {v['train_wall_seconds']} | {v['gpu_peak_memory_gb']} | "
                    f"{tl if isinstance(tl, str) else round(tl, 4)} | {f(sel.get('val_micro_f1', 0))} | {sel.get('checkpoint')} |")
    return "\n".join(rows)


def t_cost():
    items = _systems()
    if not items:
        return pending("metrics", "run baseline / evaluation")
    rows = ["| system | device | avg tokenizer tokens / test sentence | avg prompt tokens | avg generated tokens | total generation time (s) | s / sentence |",
            "|---|---|---|---|---|---|---|"]
    for name, m in items:
        c = m["inference_cost"]; dev = (m.get("run", {}).get("device") or {}).get("name", "n/a")
        rows.append(f"| {name} | {dev} | {c.get('avg_tokenizer_tokens_per_nonempty_test_sentence', 'n/a')} | {c['avg_prompt_tokens']} | "
                    f"{c['avg_generated_tokens']} | {c['total_generation_seconds']} | {c['avg_seconds_per_sentence']} |")
    return "\n".join(rows)


def t_errors():
    e = load("error_analysis_summary.json")
    if not e:
        return pending("results/error_analysis_summary.json", "run scripts/evaluate.py")
    rows = ["| category | errors | of which multi-word |", "|---|---|---|"]
    for k, v in sorted(e["by_category"].items(), key=lambda x: -x[1]):
        rows.append(f"| {k} | {v} | {e['multiword_by_category'].get(k, 0)} |")
    rows.append(f"| **total** | {e['total_error_rows']} | {e['multiword_total']} |")
    return "\n".join(rows)


def t_predcheck():
    p = load("predictions_validation.json")
    if not p:
        return pending("results/predictions_validation.json", "run scripts/evaluate.py")
    return f"`{p['path'].split('/')[-1]}`: {p['lines']} lines, expected {p['expected']}, all checks passed: **{p['ok']}**."


TABLES = {k[2:]: v for k, v in globals().items() if k.startswith("t_")}


def main():
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    for name, fn in TABLES.items():
        pat = re.compile(rf"(<!-- AUTO:{name} -->)(.*?)(<!-- /AUTO:{name} -->)", re.S)
        if pat.search(text):
            text = pat.sub(lambda m: f"{m.group(1)}\n{fn()}\n{m.group(3)}", text)
    readme.write_text(text, encoding="utf-8")
    print("README tables refreshed")


if __name__ == "__main__":
    main()
