"""Reproduce HW2 EDA (CUAD v1 + RU legal corpus/evaluation sets) using Python stdlib."""

import argparse
import hashlib
import json
import re
from collections import Counter
from html import escape
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def bars(filename: str, title: str, subtitle: str, pairs: list[tuple[str, int]], unit: str, color: str = "#28658c"):
    """Write a labeled static SVG horizontal bar chart; every bar includes its exact value."""
    width, left, row = 1000, 350, 26
    height = 110 + row * len(pairs)
    maximum = max((v for _, v in pairs), default=1) or 1
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="20" y="25" font-family="sans-serif" font-size="18" font-weight="bold">{escape(title)}</text>',
        f'<text x="20" y="48" font-family="sans-serif" font-size="12" fill="#444">{escape(subtitle)}</text>',
    ]
    for i, (label, value) in enumerate(pairs):
        y = 70 + i * row
        length = value / maximum * 520
        parts.extend(
            [
                f'<text x="12" y="{y + 15}" font-family="sans-serif" font-size="12">{escape(label)}</text>',
                f'<rect x="{left}" y="{y}" width="{length:.2f}" height="19" fill="{color}"/>',
                f'<text x="{left + length + 6:.2f}" y="{y + 15}" font-family="sans-serif" font-size="12">'
                f"{value}</text>",
            ]
        )
    parts.extend(
        [
            f'<text x="{left}" y="{height - 10}" font-family="sans-serif" font-size="12" fill="#555">'
            f"Count ({escape(unit)}); zero at bar origin</text>",
            "</svg>",
        ]
    )
    out_dir = ROOT / "reports/figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / filename).write_text("\n".join(parts) + "\n", encoding="utf-8")


def _quantile(ordered: list[int], p: float) -> int:
    if not ordered:
        return 0
    return ordered[round((len(ordered) - 1) * p)]


def run_cuad_eda(source: Path) -> dict:
    """Analyze CUAD v1 JSON corpus and write reports/eda_summary.json + 3 SVGs."""
    raw = source.read_bytes()
    docs = json.loads(raw)["data"]
    lengths, contexts, ids, titles = [], [], [], []
    positive, total = Counter(), Counter()
    spans_per_doc = []
    spans = bad_spans = missing_context = inconsistencies = 0

    for doc in docs:
        titles.append(doc["title"])
        text = "\n".join(p["context"] for p in doc["paragraphs"])
        lengths.append(len(text.split()))
        contexts.append(hashlib.sha256(re.sub(r"\s+", " ", text).strip().encode()).hexdigest())
        doc_spans = 0
        for paragraph in doc["paragraphs"]:
            context = paragraph["context"]
            missing_context += int(not bool(context.strip()))
            for qa in paragraph["qas"]:
                ids.append(qa["id"])
                category = qa["id"].rsplit("__", 1)[-1]
                total[category] += 1
                positive[category] += int(bool(qa["answers"]))
                inconsistencies += int(bool(qa["answers"]) == qa["is_impossible"])
                for answer in qa["answers"]:
                    spans += 1
                    doc_spans += 1
                    start, value = answer["answer_start"], answer["text"]
                    bad_spans += int(start < 0 or context[start : start + len(value)] != value)
        spans_per_doc.append(doc_spans)

    ordered = sorted(lengths)
    ordered_spans = sorted(spans_per_doc)
    summary = {
        "source_url": "https://github.com/The-Atticus-Project/cuad",
        "source_file": source.name,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "documents": len(docs),
        "paragraphs": sum(len(d["paragraphs"]) for d in docs),
        "qa_pairs": len(ids),
        "categories": len(total),
        "answer_spans": spans,
        "positive_qa": sum(positive.values()),
        "negative_qa": len(ids) - sum(positive.values()),
        "positive_qa_fraction": sum(positive.values()) / len(ids),
        "duplicate_titles": len(titles) - len(set(titles)),
        "duplicate_normalized_documents": len(contexts) - len(set(contexts)),
        "duplicate_qa_ids": len(ids) - len(set(ids)),
        "empty_contexts": missing_context,
        "answer_span_mismatches": bad_spans,
        "impossible_flag_inconsistencies": inconsistencies,
        "document_words": {
            "min": min(lengths),
            "median": median(lengths),
            "p90": _quantile(ordered, 0.9),
            "p95": _quantile(ordered, 0.95),
            "max": max(lengths),
        },
        "spans_per_document": {
            "min": min(spans_per_doc),
            "median": median(spans_per_doc),
            "p90": _quantile(ordered_spans, 0.9),
            "max": max(spans_per_doc),
        },
        "qa_by_category": {k: {"total": total[k], "positive": positive[k]} for k in sorted(total)},
    }
    (ROOT / "reports/eda_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    bars(
        "category_coverage.svg",
        "Positive annotations by category",
        "CUAD v1 · positive QA pairs (41 categories)",
        sorted(positive.items(), key=lambda p: (-p[1], p[0])),
        "positive QA pairs",
    )
    limits = [0, 2000, 5000, 10000, 20000, 50000, float("inf")]
    histogram = [
        (f"{int(a):,}–{int(b):,}" if b != float("inf") else "50,000+", sum(a <= n < b for n in lengths))
        for a, b in zip(limits[:-1], limits[1:], strict=True)
    ]
    bars(
        "document_lengths.svg",
        "Contract length distribution (whitespace words)",
        "CUAD v1 · 510 contracts",
        histogram,
        "documents",
    )
    bars(
        "answer_balance.svg",
        "Answerable vs unanswerable category questions",
        "CUAD v1 · 20,910 QA pairs (32.05% positive)",
        [("Answerable", summary["positive_qa"]), ("Unanswerable", summary["negative_qa"])],
        "QA pairs",
    )
    return summary


def run_ru_eda(ru_dir: Path) -> dict:
    """Analyze RU legal clean manifest, evaluation suites, gold segmentation, and stress cases."""
    manifest = json.loads((ru_dir / "clean_manifest.json").read_text(encoding="utf-8"))
    records = manifest["records"]
    doc_types = Counter(r["doc_type"] for r in records)
    formats = Counter(r["format"] for r in records)
    methods = Counter(r["method"] for r in records)
    companies = sorted({r["company"] for r in records})
    chars = sorted(r["characters"] for r in records)
    lines = sorted(r["lines"] for r in records)
    over_120k = [r["id"] for r in records if r["characters"] > 120_000]
    noise_docs = sum(1 for r in records if r.get("removed_noise"))
    text_hashes = [r["text_sha256"] for r in records]

    unseen = json.loads((ru_dir / "unseen_honest_v2.json").read_text(encoding="utf-8"))
    blind = json.loads((ru_dir / "blind_holdout_v1.json").read_text(encoding="utf-8"))
    gold_seg = json.loads((ru_dir / "gold_segmentation_v1.json").read_text(encoding="utf-8"))
    stress = json.loads((ru_dir / "stress_cases_v1.json").read_text(encoding="utf-8"))

    eval_cases = unseen + blind
    eval_cats = Counter(c["target_category"] for c in eval_cases)
    for sc in stress:
        eval_cats[sc["category"]] += 1

    eval_families = {c["family_id"] for c in eval_cases}
    unseen_families = {c["family_id"] for c in unseen}
    blind_families = {c["family_id"] for c in blind}
    gold_families = {d["family_id"] for d in gold_seg["docs"]}

    seg_blocks = [len(d["reference_blocks"]) for d in gold_seg["docs"]]
    seg_lens = [d["text_len"] for d in gold_seg["docs"]]

    ru_summary = {
        "corpus": {
            "documents": len(records),
            "unique_companies": len(companies),
            "unique_text_sha256": len(set(text_hashes)),
            "duplicate_texts": len(text_hashes) - len(set(text_hashes)),
            "by_doc_type": dict(sorted(doc_types.items())),
            "by_format": dict(sorted(formats.items())),
            "by_extraction_method": dict(sorted(methods.items())),
            "docs_with_removed_dom_noise": noise_docs,
            "docs_over_120k_chars_limit": over_120k,
            "characters": {
                "min": min(chars),
                "median": median(chars),
                "p90": _quantile(chars, 0.9),
                "max": max(chars),
            },
            "lines": {
                "min": min(lines),
                "median": median(lines),
                "max": max(lines),
            },
        },
        "evaluation_sets": {
            "unseen_honest_v2_cases": len(unseen),
            "unseen_honest_v2_positive": sum(1 for c in unseen if c["expected_target_present"]),
            "unseen_honest_v2_abstention": sum(1 for c in unseen if c.get("expect_open_question")),
            "blind_holdout_v1_cases": len(blind),
            "blind_holdout_v1_positive": sum(1 for c in blind if c["expected_target_present"]),
            "blind_holdout_v1_abstention": sum(1 for c in blind if c.get("expect_open_question")),
            "stress_cases_v1": len(stress),
            "unique_eval_families": len(eval_families),
            "family_overlap_unseen_blind": sorted(unseen_families & blind_families),
            "family_overlap_gold_seg_blind": sorted(gold_families & blind_families),
            "cases_by_category_total": dict(sorted(eval_cats.items(), key=lambda p: (-p[1], p[0]))),
        },
        "gold_segmentation": {
            "docs": len(gold_seg["docs"]),
            "total_reference_blocks": sum(seg_blocks),
            "blocks_per_doc_min": min(seg_blocks),
            "blocks_per_doc_max": max(seg_blocks),
            "text_len_min": min(seg_lens),
            "text_len_max": max(seg_lens),
        },
    }
    (ROOT / "reports/ru_corpus_eda.json").write_text(
        json.dumps(ru_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    type_format_pairs = [
        ("privacy (all)", doc_types.get("privacy", 0)),
        ("terms (all)", doc_types.get("terms", 0)),
        ("consent (all)", doc_types.get("consent", 0)),
        ("format: HTML", formats.get("html", 0)),
        ("format: PDF", formats.get("pdf", 0)),
        ("DOM noise cleaned", noise_docs),
        ("Over 120k chars (hh_terms)", len(over_120k)),
    ]
    bars(
        "ru_corpus_by_type.svg",
        "RU Legal Corpus Composition (42 documents, 22 companies)",
        "clean_manifest.json · document types, formats and quality flags",
        type_format_pairs,
        "documents",
        color="#1f6f5b",
    )

    char_limits = [0, 5000, 15000, 35000, 60000, 120000, float("inf")]
    ru_hist = [
        (
            f"{int(a):,}–{int(b):,}" if b != float("inf") else "120,000+ (exceeds limit)",
            sum(a <= n < b for n in chars),
        )
        for a, b in zip(char_limits[:-1], char_limits[1:], strict=True)
    ]
    bars(
        "ru_doc_lengths.svg",
        "RU Legal Document Length Distribution (characters)",
        "42 cleaned documents · API limit 120,000 chars",
        ru_hist,
        "documents",
        color="#1f6f5b",
    )

    bars(
        "ru_eval_categories.svg",
        "RU Evaluation & Stress Cases by Risk Category",
        "unseen_honest_v2 (18) + blind_holdout_v1 (12) + stress_cases_v1 (5) = 35 cases",
        sorted(eval_cats.items(), key=lambda p: (-p[1], p[0])),
        "cases",
        color="#7a4e2d",
    )
    return ru_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="Path to data/raw/CUADv1.json")
    parser.add_argument("--ru-dir", type=Path, default=ROOT / "data/ru_legal", help="Path to RU legal datasets")
    args = parser.parse_args()

    cuad_summary = run_cuad_eda(args.source)
    ru_summary = run_ru_eda(args.ru_dir) if args.ru_dir.exists() else {}
    print(
        json.dumps(
            {
                "cuad": {k: v for k, v in cuad_summary.items() if k != "qa_by_category"},
                "ru_legal": ru_summary,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
