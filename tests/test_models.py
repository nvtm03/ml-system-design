"""Unit and regression tests for HW3 ML/NLP components."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pytest

from contract_ai.cuad_models import predict_cuad_categories
from contract_ai.llm_adapter import (
    LLM_RESPONSE_SCHEMA,
    LLM_SYSTEM_INSTRUCTION,
    LLMUnavailableError,
    _batch_blocks,
    analyze_blocks_with_llm,
)
from contract_ai.pii import mask_pii, unmask_pii
from contract_ai.ru_risk import analyze_risks_baseline, analyze_risks_methodology, norm_matches_strict, span_iou
from contract_ai.schemas import Block
from contract_ai.segmentation import decompose_document

ROOT = Path(__file__).resolve().parents[1]


def test_pii_mask_and_unmask_roundtrip():
    text = (
        "Договор заключён с Ивановым Иваном Ивановичем (представитель Петрова А. С.), "
        "паспорт 45 10 № 123456, ИНН 7701234567, email: user@example.ru, телефон +7 (999) 123-45-67."
    )
    masked, mapping = mask_pii(text)
    assert "user@example.ru" not in masked
    assert "7701234567" not in masked
    assert "123456" not in masked
    assert "Ивановым Иваном Ивановичем" not in masked
    assert "Петрова А. С." not in masked
    assert len(mapping) >= 5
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


def test_ru_neutral_60_days_service_no_false_positive():
    """Regression 3.7: 60-day service delivery clause must not trigger PDn withdrawal risk."""
    neutral = "Услуги оказываются в течение 60 календарных дней с момента получения аванса."
    _, blocks, _, _, _ = decompose_document(neutral, "terms")
    findings, oqs, _ = analyze_risks_methodology(blocks)
    assert findings == []
    assert oqs == []


def test_non_conflicting_risky_blocks_not_marked_contradiction():
    """Regression 3.7: two risky blocks not in CANONICAL_CONFLICT_PAIRS must not emit contradiction."""
    b1 = Block(
        id="b001",
        block_type="registration_and_account",
        title="Регистрация",
        summary="Регистрация",
        start=0,
        end=110,
        text="Оператор вправе обрабатывать персональные данные бессрочно для любых маркетинговых целей.",
    )
    b2 = Block(
        id="b002",
        block_type="ip_and_content",
        title="Контент",
        summary="Контент",
        start=110,
        end=210,
        text="Исполнитель освобождается от ответственности за любые убытки, включая умысел.",
    )
    findings, _, contradictions = analyze_risks_methodology([b1, b2])
    assert len(findings) >= 2
    assert contradictions == []


def test_ru_main_catches_stress_cases_with_grounded_quotes():
    stress = json.loads((ROOT / "data/ru_legal/stress_cases_v1.json").read_text(encoding="utf-8"))
    for case in stress:
        _, blocks, _, _, _ = decompose_document(case["vulnerable_clause"], case["doc_type"])
        findings, _, _ = analyze_risks_methodology(blocks)
        matched = [f for f in findings if f.category == case["category"]]
        assert matched, f"Expected risk for {case['id']}"
        for f in matched:
            assert case["vulnerable_clause"][f.quote_start : f.quote_end] == f.quote


def test_cuad_artifact_inference_and_parity():
    """Regression 3.3 & 4.8: explicit skip if artifact missing, otherwise check full vs top_k parity."""
    artifact = ROOT / "artifacts/cuad_main_model.joblib"
    if not artifact.exists():
        pytest.skip("CUAD artifact not trained yet (run scripts/train_models.py)")
    bundle = joblib.load(artifact)
    sample = (
        "THIS AGREEMENT is entered into as of January 1, 2025 between Alpha Corp and Beta LLC. "
        "Governing Law: This Agreement shall be governed by the laws of the State of Delaware. "
        "Cap on Liability: Neither party shall be liable for amounts exceeding fees paid. "
        "Anti-Assignment: Neither party may assign this Agreement without prior written consent. "
        "Audit Rights: Licensor shall have the right to audit Licensee records annually. "
        "Insurance: Vendor shall maintain commercial general liability insurance. "
        "Warranty Duration: Vendor warrants the software for ninety days. "
        "Termination For Convenience: Either party may terminate upon 30 days notice. "
        "Non-Compete: Vendor shall not compete with Buyer for 2 years."
    )
    full_preds = predict_cuad_categories(sample, bundle, top_k=None)
    top3_preds = predict_cuad_categories(sample, bundle, top_k=3)
    assert len(full_preds) >= len(top3_preds)
    assert len(top3_preds) <= 3
    assert any(p["category"] in ("Governing Law", "Parties", "Cap On Liability") for p in full_preds)


def test_localization_iou_rejects_non_overlapping_quote():
    """Regression 3.2: category hit outside target span must fail IoU >= 0.30 localization check."""
    assert span_iou(318, 510, 511, 765) == 0.0
    assert span_iou(511, 765, 511, 765) == 1.0
    assert span_iou(511, 600, 511, 765) >= 0.30


def test_norm_matches_strict_rejects_wrong_base_law_or_article():
    """Regression 3.2: KoAP part overlap must not mask wrong primary law/article."""
    assert (
        norm_matches_strict(
            "152-ФЗ / КоАП РФ",
            "ст. 5 (ч. 7), ст. 6 (ч. 3) 152-ФЗ",
            "ч. 2 ст. 13.11 КоАП РФ",
            "152-ФЗ / КоАП РФ",
            "ст. 5 (ч. 7), ст. 6 (ч. 3), ст. 9 (ч. 1); ст. 13.11 КоАП РФ",
            "ч. 2 ст. 13.11 КоАП РФ",
        )
        is True
    )
    assert (
        norm_matches_strict(
            "ГК РФ / КоАП РФ",
            "ст. 999 ГК РФ",
            "ч. 2 ст. 13.11 КоАП РФ",
            "152-ФЗ / КоАП РФ",
            "ст. 5 (ч. 7), ст. 6 (ч. 3), ст. 9 (ч. 1); ст. 13.11 КоАП РФ",
            "ч. 2 ст. 13.11 КоАП РФ",
        )
        is False
    )
    assert (
        norm_matches_strict(
            "152-ФЗ / КоАП РФ",
            "ст. 999 152-ФЗ",
            "ч. 2 ст. 13.11 КоАП РФ",
            "152-ФЗ / КоАП РФ",
            "ст. 5 (ч. 7), ст. 6 (ч. 3) 152-ФЗ",
            "ч. 2 ст. 13.11 КоАП РФ",
        )
        is False
    )
    assert (
        norm_matches_strict(
            "152-ФЗ / КоАП РФ",
            "ст. 5 (ч. 7) 152-ФЗ",
            "ч. 8 ст. 13.11 КоАП РФ",
            "152-ФЗ / КоАП РФ",
            "ст. 5 (ч. 7) 152-ФЗ",
            "ч. 2 ст. 13.11 КоАП РФ",
        )
        is False
    )
    # Review 3.1 structured part/paragraph and law-article binding checks
    assert (
        norm_matches_strict(
            "152-ФЗ / КоАП РФ",
            "ст. 5 (ч. 1) 152-ФЗ",
            "ч. 2 ст. 13.11 КоАП РФ",
            "152-ФЗ / КоАП РФ",
            "ст. 5 (ч. 7) 152-ФЗ",
            "ч. 2 ст. 13.11 КоАП РФ",
        )
        is False
    )
    assert (
        norm_matches_strict(
            "ГК РФ",
            "ст. 328 ГК РФ",
            "п. 1 ст. 328 ГК РФ",
            "ГК РФ",
            "ст. 328 ГК РФ",
            "п. 2 ст. 328 ГК РФ",
        )
        is False
    )
    assert (
        norm_matches_strict(
            "152-ФЗ / 38-ФЗ",
            "ст. 18 152-ФЗ; ст. 5 38-ФЗ",
            "",
            "152-ФЗ / 38-ФЗ",
            "ст. 5 152-ФЗ и ст. 18 38-ФЗ",
            "",
        )
        is False
    )


def test_ru_prohibition_vs_permission_paired_negation_checks():
    """Regression 3.2: explicit prohibitions of risky actions must NOT trigger false positives."""
    paired_cases = [
        (
            "Оператор вправе передавать персональные данные любым третьим лицам.",
            "Оператор не вправе передавать персональные данные любым третьим лицам.",
            "third_parties",
        ),
        (
            "Оператор вправе хранить персональные данные бессрочно.",
            "Оператор не вправе хранить персональные данные бессрочно.",
            "retention",
        ),
        (
            "Допускается бессрочное хранение персональных данных.",
            "Бессрочное хранение персональных данных запрещено.",
            "retention",
        ),
        (
            "Исполнитель вправе изменять тарифы без уведомления заказчика.",
            "Исполнитель не вправе изменять тарифы без уведомления заказчика.",
            "unilateral_changes",
        ),
    ]
    for permitted_text, prohibited_text, expected_category in paired_cases:
        _, blocks_pos, _, _, _ = decompose_document(permitted_text, "terms")
        pos_findings, _, _ = analyze_risks_methodology(blocks_pos)
        assert any(f.category == expected_category for f in pos_findings), f"Missed risk: {permitted_text}"

        _, blocks_neg, _, _, _ = decompose_document(prohibited_text, "terms")
        neg_findings, _, _ = analyze_risks_methodology(blocks_neg)
        assert neg_findings == [], f"False positive on prohibition: {prohibited_text} -> {neg_findings}"


def test_ru_neutral_intentional_liability_and_substring_es_no_false_positive():
    """Regression 3.4: full liability for intent and 'ес' inside 'осуществляет' must not trigger risks."""
    s1 = "За умышленное нарушение стороны отвечают в полном объеме."
    s2 = "Заказчик осуществляет оплату без оценки результата."
    for text in (s1, s2):
        _, blocks, _, _, _ = decompose_document(text, "terms")
        findings, oqs, edges = analyze_risks_methodology(blocks)
        assert findings == []
        assert oqs == []
        assert edges == []


def test_canonical_risky_pair_emits_potential_conflict_not_contradiction():
    """Regression 3.5: heuristic conflict over canonical pair emits potential_conflict for HITL review."""
    b1 = Block(
        id="b001",
        block_type="term_and_retention",
        title="Срок хранения",
        summary="Срок хранения",
        start=0,
        end=45,
        text="Персональные данные хранятся бессрочно.",
    )
    b2 = Block(
        id="b002",
        block_type="withdrawal_procedure",
        title="Отзыв согласия",
        summary="Отзыв согласия",
        start=45,
        end=110,
        text="Отзыв согласия принимается исключительно в нотариальной форме.",
    )
    findings, _, conflict_edges = analyze_risks_methodology([b1, b2])
    assert len(findings) >= 2
    assert len(conflict_edges) == 1
    assert conflict_edges[0].relation == "potential_conflict"


def test_pii_masks_feminine_oblique_cases_and_prefix_initials():
    """Regression 4.2: feminine oblique FIO forms and 'И. И. Иванов' must be masked & restored cleanly."""
    cases = [
        "Договор с Ивановой Анной Ивановной, адрес: a@example.ru.",
        "Выплатить Иванову Анну Ивановну компенсацию.",
        "Заявление Петровой Елены Сергеевны принято.",
        "Подписант со стороны заказчика — И. И. Иванов.",
    ]
    for sample in cases:
        masked, mapping = mask_pii(sample)
        assert "[FIO_1]" in masked, f"Failed to mask FIO in: {sample}"
        assert unmask_pii(masked, mapping) == sample


def test_llm_batch_blocks_splits_oversized_single_block():
    """Regression 4.4: continuous 25k-char single block must be split into batches <= 12,000 chars each."""
    huge_text = ("Условие оказания информационных услуг без заголовков. " * 500)[:25_000]
    blk = Block(
        id="b001",
        block_type="subject_and_acceptance",
        title="Сплошной договор",
        summary="Сплошной договор",
        start=0,
        end=len(huge_text),
        text=huge_text,
    )
    batches = _batch_blocks([blk], max_batch_chars=12_000)
    assert len(batches) >= 3
    reconstructed = "".join(chunk.text for batch in batches for chunk in batch)
    assert reconstructed == huge_text
    for batch in batches:
        assert sum(len(chunk.text) for chunk in batch) <= 12_000
        assert all(chunk.id == "b001" for chunk in batch)


def test_pii_masks_all_caps_fio_and_preserves_newline_after_phone():
    """Regression 4.2 & 4.3: ALL-CAPS FIO must be masked and phone regex must keep trailing newline."""
    sample_caps = "Реквизиты представителя: ИВАНОВ ИВАН ИВАНОВИЧ и ИВАНОВОЙ АННОЙ ИВАНОВНОЙ."
    masked_caps, mapping_caps = mask_pii(sample_caps)
    assert "ИВАНОВ ИВАН ИВАНОВИЧ" not in masked_caps
    assert "ИВАНОВОЙ АННОЙ ИВАНОВНОЙ" not in masked_caps
    assert "[FIO_1]" in masked_caps
    assert "[FIO_2]" in masked_caps
    assert unmask_pii(masked_caps, mapping_caps) == sample_caps

    sample_phone = "Телефон +7 999 123-45-67\nДанные хранятся бессрочно."
    masked_phone, mapping_phone = mask_pii(sample_phone)
    assert masked_phone == "Телефон [PHONE_1]\nДанные хранятся бессрочно."
    assert unmask_pii(masked_phone, mapping_phone) == sample_phone


def test_llm_chunk_local_quote_grounding_and_schema_contract(monkeypatch):
    """Regression 4.1 & 4.4: repeating quotes resolve to the exact sent chunk offset and pass schema."""
    repeated_quote = "Оператор вправе хранить данные бессрочно без цели."
    filler = "Стороны соблюдают правила документооборота и деловой этики. "
    first_half = repeated_quote + " " + (filler * 210)
    assert len(first_half) >= 11_900
    full_text = first_half + "\n" + repeated_quote + " Дополнительное условие."
    second_offset = full_text.rfind(repeated_quote)
    assert second_offset >= 11_900

    blk = Block(
        id="b001",
        block_type="term_and_retention",
        title="Условия хранения",
        summary="Условия хранения",
        start=0,
        end=len(full_text),
        text=full_text,
    )

    # Check schema and prompt instructions cover required keys
    for field in ("block_id", "criterion_id", "severity", "quote", "reason", "safe_alternative"):
        assert field in LLM_SYSTEM_INSTRUCTION
        assert field in LLM_RESPONSE_SCHEMA["properties"]["risks"]["items"]["required"]
    for field in ("missing_fact", "question_for_lawyer"):
        assert field in LLM_SYSTEM_INSTRUCTION
        assert field in LLM_RESPONSE_SCHEMA["properties"]["open_questions"]["items"]["required"]

    seen_schemas: list[dict | None] = []
    call_idx = 0

    def _fake_batch_2_only(prompt: str, response_schema=None, **kwargs):
        nonlocal call_idx
        call_idx += 1
        seen_schemas.append(response_schema)
        if call_idx == 1:
            return {"risks": [], "open_questions": []}
        return {
            "risks": [
                {
                    "block_id": "b001",
                    "criterion_id": "retention_indefinite",
                    "severity": "critical",
                    "quote": repeated_quote,
                    "reason": "Бессрочное хранение в 2-м чанке.",
                    "safe_alternative": "Ограничить срок хранения.",
                }
            ],
            "open_questions": [],
        }

    monkeypatch.setattr("contract_ai.llm_adapter.call_gemini_json", _fake_batch_2_only)
    findings, _ = analyze_blocks_with_llm([blk], "consent")
    assert len(findings) == 1
    assert findings[0].quote_start == second_offset
    assert seen_schemas and seen_schemas[0] == LLM_RESPONSE_SCHEMA

    # Both batches finding the same repeating quote must preserve both distinct offsets
    def _fake_both_batches(prompt: str, **kwargs):
        return {
            "risks": [
                {
                    "block_id": "b001",
                    "criterion_id": "retention_indefinite",
                    "severity": "critical",
                    "quote": repeated_quote,
                    "reason": "Повторяющийся риск.",
                    "safe_alternative": "Ограничить срок.",
                }
            ],
            "open_questions": [],
        }

    monkeypatch.setattr("contract_ai.llm_adapter.call_gemini_json", _fake_both_batches)
    both_findings, _ = analyze_blocks_with_llm([blk], "consent")
    assert len(both_findings) == 2
    assert both_findings[0].quote_start == 0
    assert both_findings[1].quote_start == second_offset

    # Quote existing ONLY in chunk 1 returned while analyzing chunk 2 must be rejected
    chunk1_only_quote = "Уникальная фраза только первого фрагмента."
    full_text_2 = chunk1_only_quote + " " + (filler * 220) + "\nНейтральный второй фрагмент."
    blk2 = Block(
        id="b001",
        block_type="term_and_retention",
        title="Условия",
        summary="Условия",
        start=0,
        end=len(full_text_2),
        text=full_text_2,
    )
    batch_num = 0

    def _fake_cross_chunk_leak(prompt: str, **kwargs):
        nonlocal batch_num
        batch_num += 1
        if batch_num == 1:
            return {"risks": [], "open_questions": []}
        return {
            "risks": [
                {
                    "block_id": "b001",
                    "criterion_id": "retention_indefinite",
                    "severity": "critical",
                    "quote": chunk1_only_quote,
                    "reason": "Чужая цитата.",
                    "safe_alternative": "Редакция.",
                }
            ],
            "open_questions": [],
        }

    monkeypatch.setattr("contract_ai.llm_adapter.call_gemini_json", _fake_cross_chunk_leak)
    with pytest.raises(LLMUnavailableError):
        analyze_blocks_with_llm([blk2], "consent")
