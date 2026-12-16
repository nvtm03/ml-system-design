"""Evaluate RU Legal Baseline vs Main Models with strict classification/IoU localization & segmentation."""

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path
from typing import Any

from contract_ai.ru_risk import analyze_risks_baseline, analyze_risks_methodology, norm_matches_strict, span_iou
from contract_ai.segmentation import decompose_document, split_blocks_fixed, split_blocks_headings

ROOT = Path(__file__).resolve().parents[1]


def _score_case_set(
    cases: list[dict[str, Any]],
    variant: str,
    iou_threshold: float = 0.30,
) -> dict[str, Any]:
    """Compute separate classification and IoU-based localization metrics."""
    cls_tp = cls_fp = cls_fn = cls_tn = 0
    loc_tp = loc_fp = loc_fn = 0
    exact_boundary_hits = 0
    extra_target_findings = 0
    extra_other_findings = 0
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
        other_findings = [f for f in findings if f.category != target_cat]
        extra_other_findings += len(other_findings)
        predicted_positive = len(matched) > 0

        if expected_present:
            if predicted_positive:
                cls_tp += 1
                if len(matched) > 1:
                    extra_target_findings += len(matched) - 1
                if target_start is not None and target_end is not None:
                    best_iou = max(span_iou(f.quote_start, f.quote_end, target_start, target_end) for f in matched)
                    if best_iou >= iou_threshold:
                        loc_tp += 1
                    else:
                        loc_fn += 1
                        loc_fp += 1
                    if best_iou >= 0.99:
                        exact_boundary_hits += 1
                else:
                    loc_tp += 1
            else:
                cls_fn += 1
                loc_fn += 1
        else:
            if predicted_positive:
                cls_fp += 1
                loc_fp += 1
                if len(matched) > 1:
                    extra_target_findings += len(matched) - 1
            else:
                cls_tn += 1

        if expect_oq:
            abstention_total += 1
            if any(q.category == target_cat for q in oqs):
                abstention_hits += 1

    cls_prec = cls_tp / (cls_tp + cls_fp) if (cls_tp + cls_fp) else 0.0
    cls_rec = cls_tp / (cls_tp + cls_fn) if (cls_tp + cls_fn) else 0.0
    cls_f1 = (2 * cls_prec * cls_rec / (cls_prec + cls_rec)) if (cls_prec + cls_rec) else 0.0
    specificity = cls_tn / (cls_tn + cls_fp) if (cls_tn + cls_fp) else 0.0

    loc_prec = loc_tp / (loc_tp + loc_fp) if (loc_tp + loc_fp) else 0.0
    loc_rec = loc_tp / (loc_tp + loc_fn) if (loc_tp + loc_fn) else 0.0
    loc_f1 = (2 * loc_prec * loc_rec / (loc_prec + loc_rec)) if (loc_prec + loc_rec) else 0.0

    return {
        "cases": len(cases),
        "iou_threshold": iou_threshold,
        "classification": {
            "tp": cls_tp,
            "fp_clean_controls": cls_fp,
            "tn_clean_controls": cls_tn,
            "fn": cls_fn,
            "precision": round(cls_prec, 4),
            "recall": round(cls_rec, 4),
            "f1": round(cls_f1, 4),
            "clean_control_specificity": round(specificity, 4),
        },
        "localization": {
            "evaluation_mode": "target_level_localized_f1",
            "localized_tp": loc_tp,
            "localized_fp": loc_fp,
            "localized_fn": loc_fn,
            "exact_boundary_matches": exact_boundary_hits,
            "extra_target_category_findings": extra_target_findings,
            "extra_other_category_findings": extra_other_findings,
            "precision": round(loc_prec, 4),
            "recall": round(loc_rec, 4),
            "f1": round(loc_f1, 4),
        },
        "abstention_hits": f"{abstention_hits}/{abstention_total}",
    }


def _evaluate_stress_cases(stress_cases: list[dict[str, Any]], variant: str) -> dict[str, Any]:
    hits = 0
    strict_norm_hits = 0
    for sc in stress_cases:
        _, blocks, _, _, _ = decompose_document(sc["vulnerable_clause"], sc["doc_type"])
        if variant == "local_baseline":
            findings, _ = analyze_risks_baseline(blocks)
        else:
            findings, _, _ = analyze_risks_methodology(blocks)
        matched = [f for f in findings if f.category == sc["category"]]
        if matched:
            hits += 1
            if any(
                norm_matches_strict(
                    f.legal_norm.law_code,
                    f.legal_norm.article,
                    f.legal_norm.part,
                    sc["law_code"],
                    sc["article"],
                    sc["part"],
                )
                for f in matched
            ):
                strict_norm_hits += 1
    return {
        "total": len(stress_cases),
        "risk_hits": hits,
        "risk_recall": round(hits / len(stress_cases), 4) if stress_cases else 0.0,
        "strict_article_and_part_hits": strict_norm_hits,
    }


def _boundary_f1(pred_starts: list[int], ref_starts: list[int], tolerance: int = 50) -> float:
    """Compute boundary F1 over internal split starts (>0) within character tolerance."""
    p_int = [s for s in pred_starts if s > 0]
    r_int = [s for s in ref_starts if s > 0]
    if not p_int and not r_int:
        return 1.0
    if not p_int or not r_int:
        return 0.0
    used_ref: set[int] = set()
    tp = 0
    for ps in p_int:
        for idx, rs in enumerate(r_int):
            if idx not in used_ref and abs(ps - rs) <= tolerance:
                tp += 1
                used_ref.add(idx)
                break
    prec = tp / len(p_int)
    rec = tp / len(r_int)
    return (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0


def _evaluate_local_segmentation(seg_path: Path) -> dict[str, Any]:
    """Evaluate local segmenters against local_segmentation_eval_v1.json."""
    payload = json.loads(seg_path.read_text(encoding="utf-8"))
    docs = payload["docs"]

    fixed_f1s, head_f1s, sem_f1s = [], [], []
    char_accs = []
    all_lossless = True

    for doc in docs:
        text = doc["text"]
        doc_type = doc["doc_type"]
        ref_blocks = doc["reference_blocks"]
        ref_starts = [b["start"] for b in ref_blocks]

        fixed = split_blocks_fixed(text, max_chars=2500)
        headings = split_blocks_headings(text)
        _, blocks, _, _, lossless = decompose_document(text, doc_type)
        all_lossless = all_lossless and lossless

        fixed_f1s.append(_boundary_f1([int(b["start"]) for b in fixed], ref_starts))
        head_f1s.append(_boundary_f1([int(b["start"]) for b in headings], ref_starts))
        sem_f1s.append(_boundary_f1([b.start for b in blocks], ref_starts))

        # Character-level block_type accuracy by interval overlap
        correct_chars = 0
        for rb in ref_blocks:
            r_s, r_e, r_type = rb["start"], rb["end"], rb["block_type"]
            for pb in blocks:
                if pb.block_type == r_type:
                    correct_chars += max(0, min(pb.end, r_e) - max(pb.start, r_s))
        char_accs.append(correct_chars / max(len(text), 1))

    return {
        "dataset": payload.get("version", seg_path.name),
        "docs_checked": len(docs),
        "fixed_splitter_max_chars": 2500,
        "all_lossless_100pct": all_lossless,
        "fixed_splitter_boundary_f1": round(sum(fixed_f1s) / len(fixed_f1s), 4),
        "headings_baseline_boundary_f1": round(sum(head_f1s) / len(head_f1s), 4),
        "local_semantic_boundary_f1": round(sum(sem_f1s) / len(sem_f1s), 4),
        "local_block_type_char_accuracy": round(sum(char_accs) / len(char_accs), 4),
    }


def write_ru_svg(out_path: Path, report: dict[str, Any]) -> None:
    """Plot Localized F1 across known_pattern, blind, independent_eval_v1, and LLM benchmarks."""
    u = report["unseen_honest_v2"]
    b = report["blind_holdout_v1"]
    ind = report["independent_eval_v1"]
    llm = report.get("llm_benchmarks_from_legaltech", {})
    llm_u = llm.get("unseen-honest-v2-ab.json", {}).get("variants", {})
    llm_b = llm.get("blind-holdout-v1-ab.json", {}).get("variants", {})

    rows = [
        ("unseen_honest_v2 (dev) · Loc F1", u["local_baseline"]["localization"]["f1"], "#9aa7b2", "Local Baseline"),
        ("unseen_honest_v2 (dev) · Loc F1", u["local_main"]["localization"]["f1"], "#28658c", "Local Main (v6)"),
        ("unseen_honest_v2 · Case F1", llm_u.get("checklist", {}).get("f1", 0.0), "#d08c60", "LLM Checklist"),
        (
            "unseen_honest_v2 · Case F1",
            llm_u.get("risk-methodology-v6", {}).get("f1", 0.0),
            "#1f6f5b",
            "LLM v6+Harness",
        ),
        ("blind_holdout_v1 · Loc F1", b["local_baseline"]["localization"]["f1"], "#9aa7b2", "Local Baseline"),
        ("blind_holdout_v1 · Loc F1", b["local_main"]["localization"]["f1"], "#28658c", "Local Main (v6)"),
        ("blind_holdout_v1 · Case F1", llm_b.get("checklist", {}).get("f1", 0.0), "#d08c60", "LLM Checklist"),
        (
            "blind_holdout_v1 · Case F1",
            llm_b.get("risk-methodology-v6", {}).get("f1", 0.0),
            "#1f6f5b",
            "LLM v6+Harness",
        ),
        (
            "independent_eval_v1 (synthetic) · Loc F1",
            ind["local_baseline"]["localization"]["f1"],
            "#9aa7b2",
            "Local Baseline",
        ),
        (
            "independent_eval_v1 (synthetic) · Loc F1",
            ind["local_main"]["localization"]["f1"],
            "#28658c",
            "Local Main (v6)",
        ),
        (
            "independent_eval_v1 · Clean Spec",
            ind["local_baseline"]["classification"]["clean_control_specificity"],
            "#9aa7b2",
            "Local Baseline",
        ),
        (
            "independent_eval_v1 · Clean Spec",
            ind["local_main"]["classification"]["clean_control_specificity"],
            "#28658c",
            "Local Main (v6)",
        ),
    ]

    width, left, row_h = 1000, 320, 28
    height = 130 + row_h * len(rows)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="20" y="28" font-family="sans-serif" font-size="18" font-weight="bold">'
        "RU Legal Evaluation: Strict IoU Localization &amp; Independent Set</text>",
        '<text x="20" y="50" font-family="sans-serif" font-size="12" fill="#444">'
        "IoU >= 0.30 localization | Grey=Local Base | Blue=Local Main | Orange=LLM Checklist | Green=LLM v6</text>",
    ]
    for idx, (metric_label, val, color, model_name) in enumerate(rows):
        y = 82 + idx * row_h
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
    indep = json.loads((args.ru_dir / "independent_eval_v1.json").read_text(encoding="utf-8"))
    stress = json.loads((args.ru_dir / "stress_cases_v1.json").read_text(encoding="utf-8"))
    llm_ref = json.loads(args.llm_ref.read_text(encoding="utf-8")) if args.llm_ref.exists() else {}

    report = {
        "unseen_honest_v2": {
            "role": "known_pattern_dev_check_for_local_rules",
            "local_baseline": _score_case_set(unseen, "local_baseline"),
            "local_main": _score_case_set(unseen, "local_main"),
        },
        "blind_holdout_v1": {
            "role": "known_pattern_holdout_check_for_local_rules",
            "local_baseline": _score_case_set(blind, "local_baseline"),
            "local_main": _score_case_set(blind, "local_main"),
        },
        "independent_eval_v1": {
            "role": "synthetic_author_regression_set",
            "note": (
                "Author-constructed 20-case synthetic regression suite (10 positive pairs); "
                "not proof of broad generalization."
            ),
            "local_baseline": _score_case_set(indep, "local_baseline"),
            "local_main": _score_case_set(indep, "local_main"),
        },
        "stress_cases_v1": {
            "local_baseline": _evaluate_stress_cases(stress, "local_baseline"),
            "local_main": _evaluate_stress_cases(stress, "local_main"),
        },
        "local_segmentation_eval": _evaluate_local_segmentation(args.ru_dir / "local_segmentation_eval_v1.json"),
        "llm_benchmarks_from_legaltech": llm_ref,
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_ru_svg(args.figure, report)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "llm_benchmarks_from_legaltech"},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
