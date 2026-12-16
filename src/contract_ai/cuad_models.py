"""CUAD v1 multi-label classification pipeline: grouped split, Baseline vs Main, and parity inference."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

PRIORITY_CATEGORIES = (
    "Cap On Liability",
    "Uncapped Liability",
    "Termination For Convenience",
    "Anti-Assignment",
    "Governing Law",
    "Audit Rights",
    "Non-Compete",
)


def load_deduped_cuad(source_path: Path) -> tuple[list[str], np.ndarray, list[str], dict[str, int]]:
    """Load CUAD v1, deduplicate by normalized text SHA-256, and build multi-label targets."""
    raw = json.loads(source_path.read_text(encoding="utf-8"))
    docs = raw["data"]

    first_qas = docs[0]["paragraphs"][0]["qas"]
    categories = sorted({qa["id"].rsplit("__", 1)[-1] for qa in first_qas})
    cat_to_idx = {cat: i for i, cat in enumerate(categories)}

    seen_hashes: set[str] = set()
    texts: list[str] = []
    targets: list[list[int]] = []
    duplicates_removed = 0

    for doc in docs:
        text = "\n".join(p["context"] for p in doc["paragraphs"])
        norm_hash = hashlib.sha256(re.sub(r"\s+", " ", text).strip().encode("utf-8")).hexdigest()
        if norm_hash in seen_hashes:
            duplicates_removed += 1
            continue
        seen_hashes.add(norm_hash)
        y_vec = [0] * len(categories)
        for para in doc["paragraphs"]:
            for qa in para["qas"]:
                cat = qa["id"].rsplit("__", 1)[-1]
                if qa["answers"]:
                    y_vec[cat_to_idx[cat]] = 1
        texts.append(text)
        targets.append(y_vec)

    stats = {
        "raw_documents": len(docs),
        "deduped_documents": len(texts),
        "duplicates_removed": duplicates_removed,
        "categories": len(categories),
    }
    return texts, np.array(targets, dtype=np.int32), categories, stats


def build_near_duplicate_groups(texts: list[str], threshold: float = 0.70) -> tuple[np.ndarray, dict[str, Any]]:
    """Cluster near-duplicate contracts by word 5-gram Jaccard similarity so templates stay in one split."""
    shingles: list[set[int]] = []
    inv_index: dict[int, list[int]] = defaultdict(list)

    for idx, text in enumerate(texts):
        words = re.findall(r"[a-z0-9]+", text.lower())
        if len(words) < 5:
            doc_shingles = {hash(" ".join(words))} if words else set()
        else:
            doc_shingles = {hash(" ".join(words[i : i + 5])) for i in range(len(words) - 4)}
        shingles.append(doc_shingles)
        for sh in doc_shingles:
            inv_index[sh].append(idx)

    pair_shared: Counter[tuple[int, int]] = Counter()
    for postings in inv_index.values():
        if len(postings) < 2 or len(postings) > 60:
            continue
        for a_pos in range(len(postings)):
            i = postings[a_pos]
            for b_pos in range(a_pos + 1, len(postings)):
                j = postings[b_pos]
                pair_shared[(i, j)] += 1

    adj: dict[int, set[int]] = defaultdict(set)
    near_pairs = 0
    max_jaccard = 0.0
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
            near_pairs += 1
            max_jaccard = max(max_jaccard, jaccard)
            adj[i].add(j)
            adj[j].add(i)

    groups = np.arange(len(texts), dtype=np.int32)
    visited: set[int] = set()
    clusters = 0
    for node in adj:
        if node in visited:
            continue
        clusters += 1
        stack = [node]
        component: list[int] = []
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            component.append(cur)
            stack.extend(adj[cur] - visited)
        rep = min(component)
        for member in component:
            groups[member] = rep

    info = {
        "threshold": threshold,
        "near_duplicate_pairs": near_pairs,
        "near_duplicate_clusters": clusters,
        "docs_grouped": len(visited),
        "max_pair_jaccard": round(max_jaccard, 4),
    }
    return groups, info


def split_cuad_grouped(
    n_docs: int,
    groups: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic 70/15/15 split grouped by template near-duplicate clusters."""
    indices = np.arange(n_docs)
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(gss1.split(indices, groups=groups))

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    rel_val, rel_test = next(gss2.split(temp_idx, groups=groups[temp_idx]))
    return train_idx, temp_idx[rel_val], temp_idx[rel_test]


def split_cuad_indices(n_docs: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic 70/15/15 document-level random split (for leakage comparison only)."""
    indices = np.arange(n_docs)
    train_idx, temp_idx = train_test_split(indices, test_size=0.30, random_state=seed, shuffle=True)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.50, random_state=seed, shuffle=True)
    return train_idx, val_idx, test_idx


def _tune_thresholds(y_val: np.ndarray, scores_val: np.ndarray) -> np.ndarray:
    """Tune per-category decision thresholds on validation split to maximize F1."""
    n_classes = y_val.shape[1]
    thresholds = np.zeros(n_classes, dtype=np.float64)
    grid = np.linspace(-1.2, 1.0, 45)
    for col in range(n_classes):
        y_true = y_val[:, col]
        if y_true.sum() == 0:
            thresholds[col] = 0.0
            continue
        best_thr = 0.0
        best_f1 = -1.0
        col_scores = scores_val[:, col]
        for thr in grid:
            preds = (col_scores >= thr).astype(np.int32)
            score = f1_score(y_true, preds, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_thr = float(thr)
        thresholds[col] = best_thr
    return thresholds


def _evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_scores: np.ndarray,
    categories: list[str],
) -> dict[str, Any]:
    """Compute Macro-F1, Micro-F1, Macro PR-AUC, and priority risk category recall."""
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    pr_aucs = []
    per_category: dict[str, dict[str, float | int]] = {}
    for idx, cat in enumerate(categories):
        yt = y_true[:, idx]
        yp = y_pred[:, idx]
        ys = y_scores[:, idx]
        ap = float(average_precision_score(yt, ys)) if yt.sum() > 0 else 0.0
        pr_aucs.append(ap)
        tp = int(((yt == 1) & (yp == 1)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1_val = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_category[cat] = {
            "support": int(yt.sum()),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1_val, 4),
            "pr_auc": round(ap, 4),
        }

    priority_recalls = [
        float(per_category[c]["recall"])
        for c in PRIORITY_CATEGORIES
        if c in per_category and y_true[:, categories.index(c)].sum() > 0
    ]
    return {
        "macro_f1": round(macro_f1, 4),
        "micro_f1": round(micro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_pr_auc": round(float(np.mean(pr_aucs)), 4),
        "priority_risk_recall": round(float(np.mean(priority_recalls)) if priority_recalls else 0.0, 4),
        "per_category": per_category,
    }


def _train_eval_on_split(
    texts: list[str],
    y_all: np.ndarray,
    categories: list[str],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    x_train = [texts[i] for i in train_idx]
    x_val = [texts[i] for i in val_idx]
    x_test = [texts[i] for i in test_idx]
    y_train, y_val, y_test = y_all[train_idx], y_all[val_idx], y_all[test_idx]

    # 1. Baseline: Word unigram TF-IDF + LogisticRegression (threshold 0.5)
    t0 = time.perf_counter()
    vec_base = TfidfVectorizer(ngram_range=(1, 1), max_features=10_000, lowercase=True)
    x_tr_base = vec_base.fit_transform(x_train)
    clf_base = OneVsRestClassifier(LogisticRegression(max_iter=1000, solver="liblinear"))
    clf_base.fit(x_tr_base, y_train)
    base_train_s = time.perf_counter() - t0

    t_v0 = time.perf_counter()
    x_te_base = vec_base.transform(x_test)
    base_vec_ms = (time.perf_counter() - t_v0) * 1000.0 / len(x_test)

    t_c0 = time.perf_counter()
    probs_base = clf_base.predict_proba(x_te_base)
    preds_base = (probs_base >= 0.5).astype(np.int32)
    base_clf_ms = (time.perf_counter() - t_c0) * 1000.0 / len(x_test)

    base_metrics = _evaluate_predictions(y_test, preds_base, probs_base, categories)
    base_metrics["train_time_s"] = round(base_train_s, 3)
    base_metrics["vectorize_ms_per_doc"] = round(base_vec_ms, 2)
    base_metrics["classify_ms_per_doc"] = round(base_clf_ms, 2)
    base_metrics["batch_infer_ms_per_doc"] = round(base_vec_ms + base_clf_ms, 2)

    # 2. Main Model: Word (1,2) + Char_wb (3,5) TF-IDF + LinearSVC(squared_hinge, balanced) + val-tuned thresholds
    t0 = time.perf_counter()
    vec_main = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=20_000, sublinear_tf=True, min_df=2)),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), max_features=20_000, sublinear_tf=True, min_df=3
                ),
            ),
        ]
    )
    x_tr_main = vec_main.fit_transform(x_train)
    x_va_main = vec_main.transform(x_val)

    clf_main = OneVsRestClassifier(
        LinearSVC(loss="squared_hinge", class_weight="balanced", C=1.0, max_iter=3000, random_state=seed)
    )
    clf_main.fit(x_tr_main, y_train)
    val_scores = clf_main.decision_function(x_va_main)
    thresholds = _tune_thresholds(y_val, val_scores)
    main_train_s = time.perf_counter() - t0

    t_v1 = time.perf_counter()
    x_te_main = vec_main.transform(x_test)
    main_vec_ms = (time.perf_counter() - t_v1) * 1000.0 / len(x_test)

    t_c1 = time.perf_counter()
    test_scores = clf_main.decision_function(x_te_main)
    preds_main = (test_scores >= thresholds).astype(np.int32)
    main_clf_ms = (time.perf_counter() - t_c1) * 1000.0 / len(x_test)

    bundle = {
        "vectorizer": vec_main,
        "classifier": clf_main,
        "thresholds": thresholds,
        "categories": categories,
        "seed": seed,
    }

    # Measure true single-document inference latency & verify 100% eval/inference parity
    cat_to_idx = {cat: idx for idx, cat in enumerate(categories)}
    infer_preds_mat = np.zeros_like(y_test)
    t_single0 = time.perf_counter()
    for row_idx, doc_text in enumerate(x_test):
        active = predict_cuad_categories(doc_text, bundle, top_k=None)
        for item in active:
            infer_preds_mat[row_idx, cat_to_idx[item["category"]]] = 1
    single_doc_infer_ms = (time.perf_counter() - t_single0) * 1000.0 / len(x_test)
    parity_macro_f1 = round(float(f1_score(y_test, infer_preds_mat, average="macro", zero_division=0)), 4)

    main_metrics = _evaluate_predictions(y_test, preds_main, test_scores, categories)
    main_metrics["train_time_s"] = round(main_train_s, 3)
    main_metrics["vectorize_ms_per_doc"] = round(main_vec_ms, 2)
    main_metrics["classify_ms_per_doc"] = round(main_clf_ms, 2)
    main_metrics["batch_infer_ms_per_doc"] = round(main_vec_ms + main_clf_ms, 2)
    main_metrics["single_doc_infer_ms"] = round(single_doc_infer_ms, 2)
    main_metrics["inference_eval_parity_macro_f1"] = parity_macro_f1

    return base_metrics, main_metrics, bundle


def train_and_evaluate_cuad(source_path: Path, artifact_path: Path, seed: int = 42) -> dict[str, Any]:
    """Train Baseline and Main CUAD models on template-grouped split, compare with random split, save main."""
    texts, y_all, categories, data_stats = load_deduped_cuad(source_path)
    groups, group_info = build_near_duplicate_groups(texts, threshold=0.70)

    # Primary leak-free grouped split
    g_train, g_val, g_test = split_cuad_grouped(len(texts), groups, seed=seed)
    assert len(set(groups[g_train]) & set(groups[g_test])) == 0
    assert len(set(groups[g_val]) & set(groups[g_test])) == 0
    base_metrics, main_metrics, bundle = _train_eval_on_split(texts, y_all, categories, g_train, g_val, g_test, seed)

    # Comparison run on ungrouped random split (diagnostic for near-duplicate leakage)
    r_train, r_val, r_test = split_cuad_indices(len(texts), seed=seed)
    r_cross_overlap = len(set(groups[r_train]) & set(groups[r_test]))
    r_base, r_main, _ = _train_eval_on_split(texts, y_all, categories, r_train, r_val, r_test, seed)

    deltas = []
    for cat in categories:
        f_base = float(base_metrics["per_category"][cat]["f1"])
        f_main = float(main_metrics["per_category"][cat]["f1"])
        deltas.append(
            {"category": cat, "baseline_f1": f_base, "main_f1": f_main, "delta_f1": round(f_main - f_base, 4)}
        )
    deltas.sort(key=lambda item: -item["delta_f1"])

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, artifact_path, compress=3)

    return {
        "data_stats": {
            **data_stats,
            "split_scheme": "GroupShuffleSplit(70/15/15 by near-duplicate 5-gram clusters, thr=0.70)",
            "train_docs": len(g_train),
            "val_docs": len(g_val),
            "test_docs": len(g_test),
            "near_duplicate_groups": group_info,
            "cross_split_cluster_leakage": 0,
        },
        "baseline": {
            "name": "Tfidf(word 1,1) + OneVsRest(LogisticRegression, thr=0.5)",
            **{k: v for k, v in base_metrics.items() if k != "per_category"},
        },
        "main": {
            "name": "FeatureUnion(word 1-2 + char_wb 3-5) + LinearSVC(squared_hinge, balanced) + val-tuned thresholds",
            **{k: v for k, v in main_metrics.items() if k != "per_category"},
        },
        "random_split_comparison": {
            "cross_split_cluster_leakage": r_cross_overlap,
            "baseline_macro_f1": r_base["macro_f1"],
            "main_macro_f1": r_main["macro_f1"],
            "main_priority_risk_recall": r_main["priority_risk_recall"],
        },
        "top_improvements": deltas[:8],
        "hardest_categories": sorted(deltas, key=lambda item: item["main_f1"])[:5],
        "per_category_comparison": deltas,
    }


def predict_cuad_categories(
    text: str,
    bundle: dict[str, Any],
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Predict all active CUAD categories passing calibrated thresholds (or top_k when explicitly requested)."""
    vec = bundle["vectorizer"]
    clf = bundle["classifier"]
    thresholds = bundle["thresholds"]
    categories = bundle["categories"]

    features = vec.transform([text])
    scores = clf.decision_function(features)[0]
    predictions: list[dict[str, Any]] = []
    for idx, cat in enumerate(categories):
        score = float(scores[idx])
        thr = float(thresholds[idx])
        if score >= thr:
            predictions.append({"category": cat, "score": round(score, 4), "threshold": round(thr, 4)})
    predictions.sort(key=lambda item: -(item["score"] - item["threshold"]))
    return predictions[:top_k] if top_k is not None else predictions
