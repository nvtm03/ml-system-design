"""API integration and regression tests for FastAPI inference endpoints (HW4)."""

from __future__ import annotations

import base64
import io
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from contract_ai.api.app import create_app


def _make_sample_docx(text: str) -> bytes:
    buf = io.BytesIO()
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body>"
        "</w:document>"
    )
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", xml.encode("utf-8"))
    return buf.getvalue()


def test_health_and_models_endpoints(tmp_path: Path):
    app = create_app(db_path=tmp_path / "test.sqlite3")
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "ok"
        assert body["methodology_version"] == "risk-methodology-v6"

        r_models = client.get("/api/v1/models")
        assert r_models.status_code == 200
        assert "local" in r_models.json()["modes"]


def test_decompose_and_job_schema_identical_on_hit_and_miss(tmp_path: Path):
    """Regression 4.7: /jobs/{job_id} must return identical schema on cache miss and cache hit."""
    app = create_app(db_path=tmp_path / "test.sqlite3")
    sample = (
        "1. Оператор и субъект ПДн.\nИванов Иван Иванович (email: test@example.ru, ИНН 7701234567) "
        "даёт согласие на обработку персональных данных.\n\n"
        "2. Срок действия.\nСогласие действует до достижения целей обработки."
    )
    with TestClient(app) as client:
        r1 = client.post("/api/v1/decompose", json={"text": sample, "doc_type": "consent", "mask_pii_data": True})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["cached"] is False
        assert d1["lossless_coverage"] is True
        assert d1["pii_masked_count"] >= 2

        r2 = client.post("/api/v1/decompose", json={"text": sample, "doc_type": "consent", "mask_pii_data": True})
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["cached"] is True

        j1 = client.get(f"/api/v1/jobs/{d1['job_id']}").json()["result"]
        j2 = client.get(f"/api/v1/jobs/{d2['job_id']}").json()["result"]
        assert set(j1.keys()) == set(j2.keys())
        assert j1["cached"] is False
        assert j2["cached"] is True


def test_analyze_fallback_not_cached_for_strict_llm_request(tmp_path: Path, monkeypatch):
    """Regression 4.2: fallback=True degraded result must NOT poison cache for subsequent fallback=False."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app = create_app(db_path=tmp_path / "test.sqlite3")
    risky_text = (
        "1. Хранение и передача.\n"
        "Оператор вправе обрабатывать персональные данные Субъекта без ограничения срока "
        "и передавать их любым третьим лицам по своему усмотрению."
    )
    with TestClient(app) as client:
        # Step 1: strict LLM without key -> 503
        r_strict_1 = client.post(
            "/api/v1/analyze",
            json={"text": risky_text, "doc_type": "consent", "mode": "llm", "fallback": False},
        )
        assert r_strict_1.status_code == 503

        # Step 2: fallback=True -> 200 local_fallback
        r_fb = client.post(
            "/api/v1/analyze",
            json={"text": risky_text, "doc_type": "consent", "mode": "llm", "fallback": True},
        )
        assert r_fb.status_code == 200
        assert r_fb.json()["mode_used"] == "local_fallback"

        # Step 3: repeat strict LLM -> MUST still return 503 (never cached local_fallback!)
        r_strict_2 = client.post(
            "/api/v1/analyze",
            json={"text": risky_text, "doc_type": "consent", "mode": "llm", "fallback": False},
        )
        assert r_strict_2.status_code == 503


def test_llm_mode_uses_structured_llm_output_and_masks_oblique_fio(tmp_path: Path, monkeypatch):
    """Regression 4.1 & 4.3: LLM structured response actually drives output and receives masked oblique FIO."""
    captured_prompts: list[str] = []

    def _fake_call_gemini(prompt: str, **kwargs):
        captured_prompts.append(prompt)
        return {
            "risks": [
                {
                    "block_id": "b001",
                    "criterion_id": "purpose_open_ended",
                    "severity": "critical",
                    "quote": "Договор заключён с [FIO_1] на обработку данных без цели.",
                    "reason": "Уникальная причина от LLM-судьи.",
                    "safe_alternative": "Редакция от LLM.",
                }
            ],
            "open_questions": [
                {
                    "block_id": "b001",
                    "criterion_id": "third_parties_unrestricted",
                    "quote": "без цели",
                    "missing_fact": "Не указан перечень обработчиков.",
                    "question_for_lawyer": "Уточнить список партнёров.",
                }
            ],
        }

    monkeypatch.setattr("contract_ai.llm_adapter.call_gemini_json", _fake_call_gemini)
    app = create_app(db_path=tmp_path / "test.sqlite3")
    text = "Договор заключён с Ивановым Иваном Ивановичем на обработку данных без цели."

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/analyze",
            json={"text": text, "doc_type": "consent", "mode": "llm", "fallback": False, "mask_pii_data": True},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["mode_used"] == "llm"
        assert len(data["risks"]) == 1
        assert data["risks"][0]["reason"] == "Уникальная причина от LLM-судьи."
        assert len(data["open_questions"]) == 1
        assert data["open_questions"][0]["missing_fact"] == "Не указан перечень обработчиков."
        assert captured_prompts
        assert "Ивановым Иваном Ивановичем" not in captured_prompts[0]
        assert "[FIO_1]" in captured_prompts[0]

        # Also verify /analyze cache hit & miss job schemas match identically
        resp2 = client.post(
            "/api/v1/analyze",
            json={"text": text, "doc_type": "consent", "mode": "llm", "fallback": False, "mask_pii_data": True},
        )
        assert resp2.json()["cached"] is True
        j1 = client.get(f"/api/v1/jobs/{data['job_id']}").json()["result"]
        j2 = client.get(f"/api/v1/jobs/{resp2.json()['job_id']}").json()["result"]
        assert set(j1.keys()) == set(j2.keys())


def test_llm_mode_forbids_unmasked_pii(tmp_path: Path):
    """Regression 4.3: mode='llm' with mask_pii_data=False must return HTTP 422."""
    app = create_app(db_path=tmp_path / "test.sqlite3")
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/analyze",
            json={
                "text": "Согласие даёт Иванов Иван Иванович на обработку персональных данных.",
                "doc_type": "consent",
                "mode": "llm",
                "mask_pii_data": False,
            },
        )
        assert resp.status_code == 422


def test_cuad_tags_included_when_requested(tmp_path: Path):
    """Regression 4.8: verify include_cuad_tags=True returns non-empty tags when artifact is present."""
    artifact = Path(__file__).resolve().parents[1] / "artifacts/cuad_main_model.joblib"
    if not artifact.exists():
        pytest.skip("CUAD artifact not trained yet")
    app = create_app(db_path=tmp_path / "test.sqlite3", model_path=artifact)
    sample = (
        "THIS AGREEMENT is entered into as of January 1, 2025 between Alpha Corp and Beta LLC. "
        "This Agreement shall be governed by the laws of the State of Delaware."
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/analyze",
            json={"text": sample, "doc_type": "terms", "mode": "local", "include_cuad_tags": True},
        )
        assert resp.status_code == 200
        tags = resp.json()["cuad_tags"]
        assert len(tags) > 0


def test_extract_file_txt_and_docx_and_validation(tmp_path: Path):
    app = create_app(db_path=tmp_path / "test.sqlite3")
    content = "Согласие на обработку персональных данных на территории Российской Федерации."
    txt_b64 = base64.b64encode(content.encode("utf-8")).decode("ascii")
    docx_b64 = base64.b64encode(_make_sample_docx(content)).decode("ascii")

    with TestClient(app) as client:
        r_txt = client.post("/api/v1/extract-file", json={"filename": "sample.txt", "content_base64": txt_b64})
        assert r_txt.status_code == 200
        assert r_txt.json()["format"] == "txt"
        assert "Согласие" in r_txt.json()["text"]

        r_docx = client.post("/api/v1/extract-file", json={"filename": "sample.docx", "content_base64": docx_b64})
        assert r_docx.status_code == 200
        assert r_docx.json()["format"] == "docx"
        assert "Российской Федерации" in r_docx.json()["text"]

        r_bad = client.post("/api/v1/decompose", json={"text": "слишком коротко", "doc_type": "consent"})
        assert r_bad.status_code == 422
