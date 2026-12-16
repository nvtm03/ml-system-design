"""Reproduce HW2 EDA (CUAD v1 + near-duplicates + RU legal integrity checks) using Python stdlib."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def bars(
    filename: str,
    title: str,
    subtitle: str,
    pairs: list[tuple[str, int]],
    unit: str,
    color: str = "#28658c",
) -> None:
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


def _analyze_cuad_near_duplicates(
    unique_docs: list[tuple[str, str]],
    threshold: float = 0.70,
    high_threshold: float = 0.85,
) -> dict:
    """Find near-duplicate CUAD contracts by word 5-gram Jaccard similarity."""
    shingles: list[set[int]] = []
    titles: list[str] = []
    inv_index: dict[int, list[int]] = defaultdict(list)

    for doc_idx, (title, text) in enumerate(unique_docs):
        titles.append(title)
        words = re.findall(r"[a-z0-9]+", text.lower())
        if len(words) < 5:
            doc_shingles = {hash(" ".join(words))} if words else set()
        else:
            doc_shingles = {hash(" ".join(words[i : i + 5])) for i in range(len(words) - 4)}
        shingles.append(doc_shingles)
        for sh in doc_shingles:
            inv_index[sh].append(doc_idx)

    # Count shared 5-grams only for document pairs appearing in common buckets
    pair_shared: Counter[tuple[int, int]] = Counter()
    for postings in inv_index.values():
        if len(postings) < 2 or len(postings) > 60:
            # Skip ultra-common boilerplate 5-grams (>60 docs) to keep counting fast and accurate
            continue
        for a_pos in range(len(postings)):
            i = postings[a_pos]
            for b_pos in range(a_pos + 1, len(postings)):
                j = postings[b_pos]
                pair_shared[(i, j)] += 1

    # For candidate pairs with high enough shared counts, compute exact 5-gram Jaccard
    near_pairs: list[dict] = []
    adj: dict[int, set[int]] = defaultdict(set)
    for (i, j), approx_shared in pair_shared.items():
        len_i, len_j = len(shingles[i]), len(shingles[j])
        if not len_i or not len_j:
            continue
        if min(len_i, len_j) / max(len_i, len_j) < threshold:
            continue
        if approx_shared / max(len_i, len_j) < threshold * 0.5:
            continue
        inter = len(shingles[i] & shingles[j])
        union = len_i + len_j - inter
        jaccard = inter / union if union else 0.0
        if jaccard >= threshold:
            adj[i].add(j)
            adj[j].add(i)
            near_pairs.append(
                {
                    "doc_idx_1": i,
                    "doc_idx_2": j,
                    "title_1": titles[i],
                    "title_2": titles[j],
                    "jaccard_5gram": round(jaccard, 4),
                }
            )

    near_pairs.sort(key=lambda item: -item["jaccard_5gram"])

    # Connected components for near-duplicate clusters
    visited: set[int] = set()
    clusters_count = 0
    for node in adj:
        if node in visited:
            continue
        clusters_count += 1
        stack = [node]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            stack.extend(adj[cur] - visited)

    return {
        "threshold": threshold,
        "high_threshold": high_threshold,
        "near_duplicate_pairs_ge_threshold": len(near_pairs),
        "near_duplicate_pairs_ge_high": sum(1 for p in near_pairs if p["jaccard_5gram"] >= high_threshold),
        "near_duplicate_clusters": clusters_count,
        "docs_in_near_duplicate_clusters": len(visited),
        "top_near_duplicate_pairs": near_pairs[:10],
    }


def run_cuad_eda(source: Path) -> dict:
    """Analyze CUAD v1 JSON corpus and write reports/eda_summary.json + 3 SVGs."""
    raw = source.read_bytes()
    docs = json.loads(raw)["data"]
    lengths, contexts, ids, titles = [], [], [], []
    positive, total = Counter(), Counter()
    spans_per_doc = []
    unique_docs: list[tuple[str, str]] = []
    seen_hashes: set[str] = set()
    spans = bad_spans = missing_context = inconsistencies = 0

    for doc in docs:
        titles.append(doc["title"])
        text = "\n".join(p["context"] for p in doc["paragraphs"])
        lengths.append(len(text.split()))
        ctx_hash = hashlib.sha256(re.sub(r"\s+", " ", text).strip().encode()).hexdigest()
        contexts.append(ctx_hash)
        if ctx_hash not in seen_hashes:
            seen_hashes.add(ctx_hash)
            unique_docs.append((doc["title"], text))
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
    near_dups = _analyze_cuad_near_duplicates(unique_docs)

    summary = {
        "source_url": "https://github.com/The-Atticus-Project/cuad",
        "source_file": source.name,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "documents": len(docs),
        "deduped_documents": len(unique_docs),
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
        "near_duplicates": near_dups,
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


def _validate_eval_suite(cases: list[dict], manifest_hashes: dict[str, str]) -> dict:
    """Validate target spans, pair completeness, and manifest SHA-256 links."""
    invalid_target_spans = 0
    empty_target_slices = 0
    sha_mismatches = 0
    missing_source_in_manifest = 0
    by_pair: dict[str, list[dict]] = defaultdict(list)

    for case in cases:
        by_pair[case["pair_id"]].append(case)
        src_id = case.get("source_id")
        src_sha = case.get("source_text_sha256")
        if src_id in manifest_hashes:
            if manifest_hashes[src_id] != src_sha:
                sha_mismatches += 1
        elif src_id:
            missing_source_in_manifest += 1

        if case.get("expected_target_present"):
            t_start = case.get("target_start")
            t_end = case.get("target_end")
            text = case.get("text", "")
            if not isinstance(t_start, int) or not isinstance(t_end, int) or not (0 <= t_start < t_end <= len(text)):
                invalid_target_spans += 1
            elif not text[t_start:t_end].strip():
                empty_target_slices += 1

    incomplete_pairs = [pid for pid, items in by_pair.items() if len(items) != 2]
    unbalanced_pairs = [
        pid for pid, items in by_pair.items() if sum(1 for x in items if x.get("expected_target_present")) != 1
    ]
    return {
        "cases": len(cases),
        "pairs": len(by_pair),
        "invalid_target_spans": invalid_target_spans,
        "empty_target_slices": empty_target_slices,
        "incomplete_pairs": incomplete_pairs,
        "unbalanced_pairs": unbalanced_pairs,
        "manifest_sha_mismatches": sha_mismatches,
        "sources_outside_manifest": missing_source_in_manifest,
    }


def _validate_gold_segmentation(gold_seg: dict, manifest_hashes: dict[str, str]) -> dict:
    """Verify boundary continuity, non-empty spans, and SHA-256 against clean_manifest.json."""
    docs = gold_seg["docs"]
    non_contiguous_docs = 0
    sha_mismatches = 0
    invalid_bounds = 0
    total_blocks = 0

    for doc in docs:
        doc_id = doc["id"]
        if doc_id in manifest_hashes and manifest_hashes[doc_id] != doc["text_sha256"]:
            sha_mismatches += 1
        blocks = doc["reference_blocks"]
        total_blocks += len(blocks)
        if not blocks or blocks[0]["start"] != 0 or blocks[-1]["end"] != doc["text_len"]:
            non_contiguous_docs += 1
        for idx, blk in enumerate(blocks):
            if blk["start"] >= blk["end"]:
                invalid_bounds += 1
            if idx > 0 and blk["start"] != blocks[idx - 1]["end"]:
                non_contiguous_docs += 1

    return {
        "docs": len(docs),
        "total_reference_blocks": total_blocks,
        "blocks_per_doc_min": min(len(d["reference_blocks"]) for d in docs),
        "blocks_per_doc_max": max(len(d["reference_blocks"]) for d in docs),
        "text_len_min": min(d["text_len"] for d in docs),
        "text_len_max": max(d["text_len"] for d in docs),
        "non_contiguous_boundary_issues": non_contiguous_docs,
        "invalid_block_bounds": invalid_bounds,
        "manifest_sha_mismatches": sha_mismatches,
    }


def run_ru_eda(ru_dir: Path) -> dict:
    """Analyze RU legal clean manifest, evaluation suites, gold segmentation, and stress cases."""
    manifest = json.loads((ru_dir / "clean_manifest.json").read_text(encoding="utf-8"))
    records = manifest["records"]
    manifest_hashes = {r["id"]: r["text_sha256"] for r in records}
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

    unseen_val = _validate_eval_suite(unseen, manifest_hashes)
    blind_val = _validate_eval_suite(blind, manifest_hashes)
    seg_val = _validate_gold_segmentation(gold_seg, manifest_hashes)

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
            "unseen_honest_v2_cases": unseen_val["cases"],
            "unseen_honest_v2_pairs": unseen_val["pairs"],
            "unseen_honest_v2_positive": sum(1 for c in unseen if c["expected_target_present"]),
            "unseen_honest_v2_abstention": sum(1 for c in unseen if c.get("expect_open_question")),
            "blind_holdout_v1_cases": blind_val["cases"],
            "blind_holdout_v1_pairs": blind_val["pairs"],
            "blind_holdout_v1_positive": sum(1 for c in blind if c["expected_target_present"]),
            "blind_holdout_v1_abstention": sum(1 for c in blind if c.get("expect_open_question")),
            "total_eval_cases": unseen_val["cases"] + blind_val["cases"],
            "total_eval_pairs": unseen_val["pairs"] + blind_val["pairs"],
            "stress_cases_v1": len(stress),
            "unique_risk_categories": len(eval_cats),
            "unique_eval_families": len(eval_families),
            "family_overlap_unseen_blind": sorted(unseen_families & blind_families),
            "family_overlap_gold_seg_blind": sorted(gold_families & blind_families),
            "family_overlap_gold_seg_unseen": sorted(gold_families & unseen_families),
            "cases_by_category_total": dict(sorted(eval_cats.items(), key=lambda p: (-p[1], p[0]))),
            "integrity_checks": {
                "unseen_honest_v2": unseen_val,
                "blind_holdout_v1": blind_val,
            },
        },
        "gold_segmentation": seg_val,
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
        "RU Evaluation & Stress Cases by Risk Category (7 categories)",
        "unseen_honest_v2 (18) + blind_holdout_v1 (12) + stress_cases_v1 (5) = 35 cases",
        sorted(eval_cats.items(), key=lambda p: (-p[1], p[0])),
        "cases",
        color="#7a4e2d",
    )
    return ru_summary


def main() -> None:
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
