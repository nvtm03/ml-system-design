"""CUAD v1 multi-label classification pipeline: Baseline vs Main Model with threshold tuning."""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import train_test_split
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


def split_cuad_indices(n_docs: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic 70/15/15 document-level split."""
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


def train_and_evaluate_cuad(source_path: Path, artifact_path: Path, seed: int = 42) -> dict[str, Any]:
    """Train both Baseline and Main CUAD models, evaluate on held-out test, and save main artifact."""
    texts, y_all, categories, data_stats = load_deduped_cuad(source_path)
    train_idx, val_idx, test_idx = split_cuad_indices(len(texts), seed=seed)

    x_train = [texts[i] for i in train_idx]
    x_val = [texts[i] for i in val_idx]
    x_test = [texts[i] for i in test_idx]
    y_train, y_val, y_test = y_all[train_idx], y_all[val_idx], y_all[test_idx]

    # 1. Baseline: Word unigram TF-IDF + LogisticRegression (default threshold 0.5)
    t0 = time.perf_counter()
    vec_base = TfidfVectorizer(ngram_range=(1, 1), max_features=10_000, lowercase=True)
    x_tr_base = vec_base.fit_transform(x_train)
    x_te_base = vec_base.transform(x_test)
    clf_base = OneVsRestClassifier(LogisticRegression(max_iter=1000, solver="liblinear"))
    clf_base.fit(x_tr_base, y_train)
    base_train_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    probs_base = clf_base.predict_proba(x_te_base)
    preds_base = (probs_base >= 0.5).astype(np.int32)
    base_infer_ms = (time.perf_counter() - t1) * 1000.0 / len(x_test)
    base_metrics = _evaluate_predictions(y_test, preds_base, probs_base, categories)
    base_metrics["train_time_s"] = round(base_train_s, 3)
    base_metrics["infer_ms_per_doc"] = round(base_infer_ms, 2)

    # 2. Main Model: Word (1,2) + Char_wb (3,5) TF-IDF + class-balanced LinearSVC + val threshold tuning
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
    x_te_main = vec_main.transform(x_test)

    clf_main = OneVsRestClassifier(LinearSVC(class_weight="balanced", C=1.0, max_iter=3000, random_state=seed))
    clf_main.fit(x_tr_main, y_train)
    val_scores = clf_main.decision_function(x_va_main)
    thresholds = _tune_thresholds(y_val, val_scores)
    main_train_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    test_scores = clf_main.decision_function(x_te_main)
    preds_main = (test_scores >= thresholds).astype(np.int32)
    main_infer_ms = (time.perf_counter() - t1) * 1000.0 / len(x_test)
    main_metrics = _evaluate_predictions(y_test, preds_main, test_scores, categories)
    main_metrics["train_time_s"] = round(main_train_s, 3)
    main_metrics["infer_ms_per_doc"] = round(main_infer_ms, 2)

    # Top-5 gains and drops for error analysis
    deltas = []
    for cat in categories:
        f_base = float(base_metrics["per_category"][cat]["f1"])
        f_main = float(main_metrics["per_category"][cat]["f1"])
        deltas.append(
            {"category": cat, "baseline_f1": f_base, "main_f1": f_main, "delta_f1": round(f_main - f_base, 4)}
        )
    deltas.sort(key=lambda item: -item["delta_f1"])

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "vectorizer": vec_main,
            "classifier": clf_main,
            "thresholds": thresholds,
            "categories": categories,
            "seed": seed,
        },
        artifact_path,
        compress=3,
    )

    return {
        "data_stats": {
            **data_stats,
            "train_docs": len(x_train),
            "val_docs": len(x_val),
            "test_docs": len(x_test),
        },
        "baseline": {
            "name": "Tfidf(word 1,1) + OneVsRest(LogisticRegression, thr=0.5)",
            **{k: v for k, v in base_metrics.items() if k != "per_category"},
        },
        "main": {
            "name": "FeatureUnion(word 1-2 + char_wb 3-5) + LinearSVC(balanced) + val-tuned thresholds",
            **{k: v for k, v in main_metrics.items() if k != "per_category"},
        },
        "top_improvements": deltas[:8],
        "hardest_categories": sorted(deltas, key=lambda item: item["main_f1"])[:5],
        "per_category_comparison": deltas,
    }


def predict_cuad_categories(text: str, bundle: dict[str, Any], top_k: int = 8) -> list[dict[str, Any]]:
    """Predict active CUAD categories for a contract text using a loaded joblib bundle."""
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
    return predictions[:top_k]
