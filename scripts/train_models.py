"""Train and evaluate CUAD v1 Baseline vs Main Model (HW3)."""

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path

from contract_ai.cuad_models import train_and_evaluate_cuad

ROOT = Path(__file__).resolve().parents[1]


def write_grouped_svg(out_path: Path, report: dict) -> None:
    """Render grouped horizontal bars comparing CUAD Baseline vs Main Model."""
    base = report["baseline"]
    main = report["main"]
    metrics = [
        ("Macro-F1", base["macro_f1"], main["macro_f1"]),
        ("Micro-F1", base["micro_f1"], main["micro_f1"]),
        ("Weighted-F1", base["weighted_f1"], main["weighted_f1"]),
        ("Macro PR-AUC", base["macro_pr_auc"], main["macro_pr_auc"]),
        ("Priority Risk Recall", base["priority_risk_recall"], main["priority_risk_recall"]),
    ]
    width, left, row_h = 960, 220, 52
    height = 120 + row_h * len(metrics)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="20" y="28" font-family="sans-serif" font-size="18" font-weight="bold">'
        "CUAD v1 Test Evaluation (Grouped Split): Baseline vs Main Model</text>",
        '<text x="20" y="50" font-family="sans-serif" font-size="12" fill="#444">'
        f"Deduped={report['data_stats']['deduped_documents']} | "
        f"Test={report['data_stats']['test_docs']} | "
        f"Single-doc infer={main.get('single_doc_infer_ms', 0)} ms</text>",
        '<rect x="640" y="18" width="14" height="14" fill="#8fa3b0"/>',
        '<text x="660" y="30" font-family="sans-serif" font-size="12">Baseline (TF-IDF + LogReg)</text>',
        '<rect x="640" y="38" width="14" height="14" fill="#1f6f5b"/>',
        '<text x="660" y="50" font-family="sans-serif" font-size="12">'
        "Main (Word+Char TF-IDF + LinearSVC + Tuned)</text>",
    ]
    for i, (label, v_base, v_main) in enumerate(metrics):
        y = 82 + i * row_h
        w_base = max(v_base, 0.0) * 620
        w_main = max(v_main, 0.0) * 620
        parts.extend(
            [
                f'<text x="20" y="{y + 22}" font-family="sans-serif" font-size="13" font-weight="bold">'
                f"{escape(label)}</text>",
                f'<rect x="{left}" y="{y}" width="{w_base:.2f}" height="16" fill="#8fa3b0"/>',
                f'<text x="{left + w_base + 8:.2f}" y="{y + 13}" font-family="sans-serif" font-size="12">'
                f"{v_base:.4f}</text>",
                f'<rect x="{left}" y="{y + 20}" width="{w_main:.2f}" height="16" fill="#1f6f5b"/>',
                f'<text x="{left + w_main + 8:.2f}" y="{y + 33}" font-family="sans-serif" font-size="12">'
                f"{v_main:.4f} (+{v_main - v_base:.4f})</text>",
            ]
        )
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT / "data/raw/CUADv1.json")
    parser.add_argument("--artifact", type=Path, default=ROOT / "artifacts/cuad_main_model.joblib")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/cuad_model_eval.json")
    parser.add_argument("--figure", type=Path, default=ROOT / "reports/figures/cuad_baseline_vs_main.svg")
    args = parser.parse_args()

    report = train_and_evaluate_cuad(args.source, args.artifact)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_grouped_svg(args.figure, report)

    summary = {k: v for k, v in report.items() if k != "per_category_comparison"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
