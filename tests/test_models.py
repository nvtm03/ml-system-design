"""Unit and evaluation smoke tests for HW3 ML/NLP components."""

from __future__ import annotations

import json
from pathlib import Path

import joblib

from contract_ai.cuad_models import predict_cuad_categories
from contract_ai.pii import mask_pii, unmask_pii
from contract_ai.ru_risk import analyze_risks_baseline, analyze_risks_methodology
from contract_ai.segmentation import decompose_document

ROOT = Path(__file__).resolve().parents[1]


def test_pii_mask_and_unmask_roundtrip():
    text = (
        "Иванов Иван Иванович, паспорт 45 10 № 123456, ИНН 7701234567, "
        "email: user@example.ru, телефон +7 (999) 123-45-67."
    )
    masked, mapping = mask_pii(text)
    assert "user@example.ru" not in masked
    assert "7701234567" not in masked
    assert "123456" not in masked
    assert len(mapping) >= 4
    assert unmask_pii(masked, mapping) == text


def test_lossless_segmentation_preserves_full_text():
    sample = (
        "1. Общие положения.\nНастоящее согласие регулирует обработку персональных данных.\n\n"
        "2. Срок действия.\nСогласие действует в течение 3 лет и может быть отозвано по email."
    )
    doc_type, blocks, missing, edges, lossless = decompose_document(sample, "consent")
    assert doc_type == "consent"
    assert lossless is True
    assert "".join(b.text for b in blocks) == sample
    assert isinstance(missing, list)
    assert isinstance(edges, list)


def test_ru_main_reduces_false_positives_vs_baseline():
    clean_clause = (
        "Согласие даётся для целей оказания образовательных услуг. "
        "Передача третьим лицам осуществляется исключительно по поручению Оператора при соблюдении "
        "конфиденциальности по ч. 3 ст. 6 152-ФЗ. Согласие действует до момента отзыва, "
        "данные хранятся до достижения цели обработки."
    )
    _, blocks, _, _, _ = decompose_document(clean_clause, "consent")
    base_risks, _ = analyze_risks_baseline(blocks)
    main_risks, _, _ = analyze_risks_methodology(blocks)
    assert len(base_risks) >= 2
    assert len(main_risks) == 0


def test_ru_main_catches_stress_cases_with_grounded_quotes():
    stress = json.loads((ROOT / "data/ru_legal/stress_cases_v1.json").read_text(encoding="utf-8"))
    for case in stress:
        _, blocks, _, _, _ = decompose_document(case["vulnerable_clause"], case["doc_type"])
        findings, _, _ = analyze_risks_methodology(blocks)
        matched = [f for f in findings if f.category == case["category"]]
        assert matched, f"Expected risk for {case['id']}"
        for f in matched:
            assert case["vulnerable_clause"][f.quote_start : f.quote_end] == f.quote


def test_cuad_artifact_inference_smoke():
    artifact = ROOT / "artifacts/cuad_main_model.joblib"
    if not artifact.exists():
        return
    bundle = joblib.load(artifact)
    sample = (
        "THIS AGREEMENT is entered into as of January 1, 2025 between Alpha Corp and Beta LLC. "
        "Governing Law: This Agreement shall be governed by the laws of the State of Delaware. "
        "Cap on Liability: Neither party shall be liable for amounts exceeding fees paid."
    )
    preds = predict_cuad_categories(sample, bundle, top_k=5)
    assert len(preds) > 0
    assert any(p["category"] in ("Governing Law", "Parties", "Cap On Liability") for p in preds)
