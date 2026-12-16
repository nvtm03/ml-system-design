"""API integration tests for FastAPI inference endpoints (HW4)."""

from __future__ import annotations

import base64
import io
import zipfile
from pathlib import Path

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


def test_decompose_and_cache_hit(tmp_path: Path):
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
        assert len(d1["blocks"]) >= 2

        r2 = client.post("/api/v1/decompose", json={"text": sample, "doc_type": "consent", "mask_pii_data": True})
        assert r2.status_code == 200
        assert r2.json()["cached"] is True

        r_job = client.get(f"/api/v1/jobs/{d1['job_id']}")
        assert r_job.status_code == 200
        assert r_job.json()["job_id"] == d1["job_id"]


def test_analyze_risky_vs_clean_and_llm_fallback(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app = create_app(db_path=tmp_path / "test.sqlite3")
    risky_text = (
        "1. Хранение и передача.\n"
        "Оператор вправе обрабатывать персональные данные Субъекта без ограничения срока "
        "и передавать их любым третьим лицам по своему усмотрению.\n\n"
        "2. Отзыв согласия.\n"
        "В случае отзыва Субъектом согласия Оператор прекращает обработку в течение 90 календарных дней "
        "с момента получения нотариально заверенного заявления."
    )
    with TestClient(app) as client:
        r_risk = client.post("/api/v1/analyze", json={"text": risky_text, "doc_type": "consent", "mode": "local"})
        assert r_risk.status_code == 200
        res = r_risk.json()
        categories = {r["category"] for r in res["risks"]}
        assert {"retention", "third_parties", "withdrawal"}.issubset(categories)
        assert "итоговое решение" in res["disclaimer"].lower()

        # Request LLM mode without API key with fallback=True -> graceful fallback to local
        r_fb = client.post(
            "/api/v1/analyze",
            json={"text": risky_text, "doc_type": "consent", "mode": "llm", "fallback": True},
        )
        assert r_fb.status_code == 200
        assert r_fb.json()["mode_used"] in ("local_fallback", "llm+local_grounded")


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
