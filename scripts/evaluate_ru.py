"""Evaluate RU Legal Baseline vs Main Models across unseen_honest_v2, blind_holdout_v1, and stress_cases_v1."""

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path
from typing import Any

from contract_ai.ru_risk import analyze_risks_baseline, analyze_risks_methodology
from contract_ai.segmentation import decompose_document, split_blocks_fixed, split_blocks_headings

ROOT = Path(__file__).resolve().parents[1]


def _score_case_set(cases: list[dict[str, Any]], variant: str) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    localized_tp = 0
    abstention_total = 0
    abstention_hits = 0

    for case in cases:
        doc_type = case.get("doc_type", "unknown")
        text = case["text"]
        expected_present = bool(case["expected_target_present"])
        target_cat = case.get("target_category")
        expect_oq = bool(case.get("expect_open_question", False))
        target_start = case.get("target_start")
        target_end = case.get("target_end")

        _, blocks, _, _, _ = decompose_document(text, doc_type)
        if variant == "local_baseline":
            findings, oqs = analyze_risks_baseline(blocks)
        else:
            findings, oqs, _ = analyze_risks_methodology(blocks)

        matched = [f for f in findings if f.category == target_cat]
        predicted_positive = len(matched) > 0

        if expected_present:
            if predicted_positive:
                tp += 1
                if target_start is not None and target_end is not None:
                    overlap = any(not (f.quote_end <= target_start or f.quote_start >= target_end) for f in matched)
                    localized_tp += int(overlap)
                else:
                    localized_tp += 1
            else:
                fn += 1
        else:
            if predicted_positive:
                fp += 1
            else:
                tn += 1

        if expect_oq:
            abstention_total += 1
            if any(q.category == target_cat for q in oqs) or len(oqs) > 0:
                abstention_hits += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "cases": len(cases),
        "tp": tp,
        "localized_tp": localized_tp,
        "fp_clean_controls": fp,
        "tn_clean_controls": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "clean_control_specificity": round(specificity, 4),
        "abstention_hits": f"{abstention_hits}/{abstention_total}",
    }


def _evaluate_stress_cases(stress_cases: list[dict[str, Any]], variant: str) -> dict[str, Any]:
    hits = 0
    norm_matches = 0
    for sc in stress_cases:
        _, blocks, _, _, _ = decompose_document(sc["vulnerable_clause"], sc["doc_type"])
        if variant == "local_baseline":
            findings, _ = analyze_risks_baseline(blocks)
        else:
            findings, _, _ = analyze_risks_methodology(blocks)
        matched = [f for f in findings if f.category == sc["category"]]
        if matched:
            hits += 1
            if any(sc["law_code"].split("/")[0].strip() in f.legal_norm.law_code for f in matched):
                norm_matches += 1
    return {
        "total": len(stress_cases),
        "risk_hits": hits,
        "risk_recall": round(hits / len(stress_cases), 4) if stress_cases else 0.0,
        "grounded_norm_hits": norm_matches,
    }


def _evaluate_local_segmentation_lossless(cases: list[dict[str, Any]]) -> dict[str, Any]:
    all_lossless = True
    fixed_counts = []
    heading_counts = []
    main_counts = []
    for case in cases:
        text = case["text"]
        doc_type = case.get("doc_type", "unknown")
        fixed = split_blocks_fixed(text, max_chars=400)
        headings = split_blocks_headings(text)
        _, blocks, _, _, lossless = decompose_document(text, doc_type)
        all_lossless = all_lossless and lossless
        fixed_counts.append(len(fixed))
        heading_counts.append(len(headings))
        main_counts.append(len(blocks))
    return {
        "docs_checked": len(cases),
        "all_lossless_100pct": all_lossless,
        "avg_fixed_blocks": round(sum(fixed_counts) / len(fixed_counts), 2),
        "avg_heading_blocks": round(sum(heading_counts) / len(heading_counts), 2),
        "avg_semantic_blocks": round(sum(main_counts) / len(main_counts), 2),
    }


def write_ru_svg(out_path: Path, report: dict[str, Any]) -> None:
    """Compare Local Baseline, Local Main, LLM Checklist, and LLM Methodology v6."""
    unseen = report["unseen_honest_v2"]
    blind = report["blind_holdout_v1"]
    llm = report.get("llm_benchmarks_from_legaltech", {})
    llm_u = llm.get("unseen-honest-v2-ab.json", {}).get("variants", {})
    llm_b = llm.get("blind-holdout-v1-ab.json", {}).get("variants", {})

    rows = [
        ("unseen_honest_v2 · F1", unseen["local_baseline"]["f1"], "#9aa7b2", "Local Baseline"),
        ("unseen_honest_v2 · F1", unseen["local_main"]["f1"], "#28658c", "Local Main (v6)"),
        ("unseen_honest_v2 · F1", llm_u.get("checklist", {}).get("f1", 0.0), "#d08c60", "LLM Checklist"),
        (
            "unseen_honest_v2 · F1",
            llm_u.get("risk-methodology-v6", {}).get("f1", 0.0),
            "#1f6f5b",
            "LLM v6 + Harness",
        ),
        (
            "unseen_honest_v2 · Clean Spec",
            unseen["local_baseline"]["clean_control_specificity"],
            "#9aa7b2",
            "Local Baseline",
        ),
        (
            "unseen_honest_v2 · Clean Spec",
            unseen["local_main"]["clean_control_specificity"],
            "#28658c",
            "Local Main (v6)",
        ),
        (
            "unseen_honest_v2 · Clean Spec",
            llm_u.get("checklist", {}).get("clean_control_specificity", 0.0),
            "#d08c60",
            "LLM Checklist",
        ),
        (
            "unseen_honest_v2 · Clean Spec",
            llm_u.get("risk-methodology-v6", {}).get("clean_control_specificity", 0.0),
            "#1f6f5b",
            "LLM v6 + Harness",
        ),
        ("blind_holdout_v1 · F1", blind["local_baseline"]["f1"], "#9aa7b2", "Local Baseline"),
        ("blind_holdout_v1 · F1", blind["local_main"]["f1"], "#28658c", "Local Main (v6)"),
        ("blind_holdout_v1 · F1", llm_b.get("checklist", {}).get("f1", 0.0), "#d08c60", "LLM Checklist"),
        (
            "blind_holdout_v1 · F1",
            llm_b.get("risk-methodology-v6", {}).get("f1", 0.0),
            "#1f6f5b",
            "LLM v6 + Harness",
        ),
    ]

    width, left, row_h = 980, 270, 28
    height = 130 + row_h * len(rows)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="20" y="28" font-family="sans-serif" font-size="18" font-weight="bold">'
        "RU Legal Risk Evaluation: Baselines vs Main Models</text>",
        '<text x="20" y="50" font-family="sans-serif" font-size="12" fill="#444">'
        "unseen_honest_v2 (18 cases) and blind_holdout_v1 (12 cases) · Local + Verified LLM A/B</text>",
        '<text x="20" y="70" font-family="sans-serif" font-size="12" fill="#555">'
        "Grey=Local Baseline | Blue=Local Main (v6) | Orange=LLM Checklist | Green=LLM v6+Harness</text>",
    ]
    for idx, (metric_label, val, color, model_name) in enumerate(rows):
        y = 90 + idx * row_h
        bar_len = max(float(val), 0.0) * 560
        label = f"{metric_label} [{model_name}]"
        parts.extend(
            [
                f'<text x="14" y="{y + 16}" font-family="sans-serif" font-size="11">{escape(label)}</text>',
                f'<rect x="{left}" y="{y + 2}" width="{bar_len:.2f}" height="18" fill="{color}"/>',
                f'<text x="{left + bar_len + 8:.2f}" y="{y + 16}" font-family="sans-serif" font-size="12">'
                f"{float(val):.4f}</text>",
            ]
        )
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ru-dir", type=Path, default=ROOT / "data/ru_legal")
    parser.add_argument("--llm-ref", type=Path, default=ROOT / "reports/legaltech_llm_benchmarks.json")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/ru_model_eval.json")
    parser.add_argument("--figure", type=Path, default=ROOT / "reports/figures/ru_baseline_vs_main.svg")
    args = parser.parse_args()

    unseen = json.loads((args.ru_dir / "unseen_honest_v2.json").read_text(encoding="utf-8"))
    blind = json.loads((args.ru_dir / "blind_holdout_v1.json").read_text(encoding="utf-8"))
    stress = json.loads((args.ru_dir / "stress_cases_v1.json").read_text(encoding="utf-8"))
    llm_ref = json.loads(args.llm_ref.read_text(encoding="utf-8")) if args.llm_ref.exists() else {}

    report = {
        "unseen_honest_v2": {
            "local_baseline": _score_case_set(unseen, "local_baseline"),
            "local_main": _score_case_set(unseen, "local_main"),
        },
        "blind_holdout_v1": {
            "local_baseline": _score_case_set(blind, "local_baseline"),
            "local_main": _score_case_set(blind, "local_main"),
        },
        "stress_cases_v1": {
            "local_baseline": _evaluate_stress_cases(stress, "local_baseline"),
            "local_main": _evaluate_stress_cases(stress, "local_main"),
        },
        "segmentation_lossless_check": _evaluate_local_segmentation_lossless(unseen + blind),
        "llm_benchmarks_from_legaltech": llm_ref,
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_ru_svg(args.figure, report)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "llm_benchmarks_from_legaltech"}, ensure_ascii=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
