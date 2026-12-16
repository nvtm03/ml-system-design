"""FastAPI inference service for contract decomposition, risk analysis, and file extraction."""

from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

import joblib
from fastapi import FastAPI, HTTPException

from contract_ai import __version__
from contract_ai.api.extract import ExtractFileRequest, ExtractFileResponse, extract_file_text
from contract_ai.api.store import AnalysisStore
from contract_ai.cuad_models import predict_cuad_categories
from contract_ai.llm_adapter import LLMUnavailableError, call_gemini_json, is_llm_configured
from contract_ai.methodology import METHODOLOGY_VERSION
from contract_ai.pii import mask_pii
from contract_ai.ru_risk import analyze_risks_methodology
from contract_ai.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    CuadPrediction,
    DecomposeRequest,
    DecomposeResponse,
)
from contract_ai.segmentation import decompose_document

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = ROOT / "data/runtime/contract_ai.sqlite3"
DEFAULT_MODEL_PATH = ROOT / "artifacts/cuad_main_model.joblib"
HITL_DISCLAIMER = (
    "Автоматический предварительный анализ формулировок; итоговое решение по договору принимает специалист."
)


def _run_decompose_sync(
    *,
    text: str,
    doc_type: str,
    mask_pii_data: bool,
    include_cuad_tags: bool,
    cuad_bundle: dict[str, Any] | None,
) -> dict[str, Any]:
    working_text = text
    pii_count = 0
    if mask_pii_data:
        working_text, mapping = mask_pii(text)
        pii_count = len(mapping)

    resolved_type, blocks, missing_blocks, edges, lossless = decompose_document(working_text, doc_type)
    cuad_tags: list[dict[str, Any]] = []
    if include_cuad_tags and cuad_bundle is not None:
        cuad_tags = predict_cuad_categories(working_text, cuad_bundle)

    return {
        "doc_type": resolved_type,
        "pii_masked_count": pii_count,
        "lossless_coverage": lossless,
        "blocks": [b.model_dump() for b in blocks],
        "missing_blocks": missing_blocks,
        "edges": [e.model_dump() for e in edges],
        "cuad_tags": cuad_tags,
    }


def _run_analyze_sync(
    *,
    text: str,
    doc_type: str,
    mode: str,
    fallback: bool,
    mask_pii_data: bool,
    include_cuad_tags: bool,
    cuad_bundle: dict[str, Any] | None,
) -> dict[str, Any]:
    working_text = text
    pii_count = 0
    if mask_pii_data:
        working_text, mapping = mask_pii(text)
        pii_count = len(mapping)

    resolved_type, blocks, missing_blocks, dep_edges, _ = decompose_document(working_text, doc_type)
    mode_used = "local"

    if mode == "llm":
        try:
            prompt = (
                "Проанализируй фрагмент договора РФ по 152-ФЗ и ГК РФ и верни JSON с полем notes.\n"
                f"Тип: {resolved_type}\nТекст:\n{working_text[:8000]}"
            )
            llm_out = call_gemini_json(prompt, timeout_s=20.0, max_retries=1)
            if isinstance(llm_out, dict):
                mode_used = "llm+local_grounded"
        except LLMUnavailableError as exc:
            if not fallback:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            mode_used = "local_fallback"

    risks, open_questions, contradiction_edges = analyze_risks_methodology(blocks)
    all_edges = [*dep_edges, *contradiction_edges]

    cuad_tags: list[dict[str, Any]] = []
    if include_cuad_tags and cuad_bundle is not None:
        cuad_tags = predict_cuad_categories(working_text, cuad_bundle)

    return {
        "doc_type": resolved_type,
        "mode_used": mode_used,
        "pii_masked_count": pii_count,
        "blocks": [b.model_dump() for b in blocks],
        "missing_blocks": missing_blocks,
        "edges": [e.model_dump() for e in all_edges],
        "risks": [r.model_dump() for r in risks],
        "open_questions": [q.model_dump() for q in open_questions],
        "cuad_tags": cuad_tags,
        "disclaimer": HITL_DISCLAIMER,
    }


def create_app(db_path: Path | None = None, model_path: Path | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_db = Path(os.getenv("CONTRACT_AI_DB", str(db_path or DEFAULT_DB_PATH)))
    resolved_model = Path(os.getenv("CONTRACT_AI_MODEL", str(model_path or DEFAULT_MODEL_PATH)))

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.store = AnalysisStore(resolved_db)
        application.state.cuad_bundle = joblib.load(resolved_model) if resolved_model.exists() else None
        try:
            yield
        finally:
            application.state.store.close()

    application = FastAPI(
        title="Contract AI Inference API",
        version=__version__,
        description="Модульный конструктор договоров РФ: декомпозиция, анализ рисков, PII-маскирование и CUAD-теги.",
        lifespan=lifespan,
    )

    @application.get("/health")
    async def health() -> dict[str, Any]:
        store: AnalysisStore = application.state.store
        cuad_loaded = application.state.cuad_bundle is not None
        return {
            "status": "ok",
            "version": __version__,
            "methodology_version": METHODOLOGY_VERSION,
            "cuad_model_loaded": cuad_loaded,
            "llm_configured": is_llm_configured(),
            "metrics": store.get_metrics(),
        }

    @application.get("/api/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "methodology_version": METHODOLOGY_VERSION,
            "modes": ["local", "llm"],
            "default_mode": "local",
            "cuad_model_loaded": application.state.cuad_bundle is not None,
            "llm_models": ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.1-flash-lite"],
        }

    @application.post("/api/v1/extract-file", response_model=ExtractFileResponse)
    async def extract_file(req: ExtractFileRequest) -> ExtractFileResponse:
        return await asyncio.to_thread(extract_file_text, req.filename, req.content_base64)

    @application.post("/api/v1/decompose", response_model=DecomposeResponse)
    async def decompose(req: DecomposeRequest) -> DecomposeResponse:
        t0 = time.perf_counter()
        store: AnalysisStore = application.state.store
        cache_key = store.build_cache_key(
            "decompose",
            req.text,
            req.doc_type,
            "local",
            METHODOLOGY_VERSION,
            req.mask_pii_data,
            req.include_cuad_tags,
        )
        cached_payload = await asyncio.to_thread(store.get_cached, cache_key)
        job_id = str(uuid4())

        if cached_payload is not None:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            resp = DecomposeResponse(
                job_id=job_id,
                methodology_version=METHODOLOGY_VERSION,
                cached=True,
                latency_ms=latency_ms,
                **cached_payload,
            )
            await asyncio.to_thread(
                store.save_result,
                job_id=job_id,
                cache_key=cache_key,
                endpoint="decompose",
                doc_type=resp.doc_type,
                mode_used="local",
                cached=True,
                latency_ms=latency_ms,
                payload=json.loads(resp.model_dump_json()),
            )
            return resp

        core = await asyncio.to_thread(
            _run_decompose_sync,
            text=req.text,
            doc_type=req.doc_type,
            mask_pii_data=req.mask_pii_data,
            include_cuad_tags=req.include_cuad_tags,
            cuad_bundle=application.state.cuad_bundle,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        resp = DecomposeResponse(
            job_id=job_id,
            methodology_version=METHODOLOGY_VERSION,
            cached=False,
            latency_ms=latency_ms,
            doc_type=core["doc_type"],
            pii_masked_count=core["pii_masked_count"],
            lossless_coverage=core["lossless_coverage"],
            blocks=core["blocks"],
            missing_blocks=core["missing_blocks"],
            edges=core["edges"],
            cuad_tags=[CuadPrediction(**tag) for tag in core["cuad_tags"]],
        )
        await asyncio.to_thread(
            store.save_result,
            job_id=job_id,
            cache_key=cache_key,
            endpoint="decompose",
            doc_type=resp.doc_type,
            mode_used="local",
            cached=False,
            latency_ms=latency_ms,
            payload=core,
        )
        return resp

    @application.post("/api/v1/analyze", response_model=AnalyzeResponse)
    async def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
        t0 = time.perf_counter()
        store: AnalysisStore = application.state.store
        cache_key = store.build_cache_key(
            "analyze",
            req.text,
            req.doc_type,
            req.mode,
            METHODOLOGY_VERSION,
            req.mask_pii_data,
            req.include_cuad_tags,
        )
        cached_payload = await asyncio.to_thread(store.get_cached, cache_key)
        job_id = str(uuid4())

        if cached_payload is not None:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            resp = AnalyzeResponse(
                job_id=job_id,
                mode_requested=req.mode,
                methodology_version=METHODOLOGY_VERSION,
                cached=True,
                latency_ms=latency_ms,
                **cached_payload,
            )
            await asyncio.to_thread(
                store.save_result,
                job_id=job_id,
                cache_key=cache_key,
                endpoint="analyze",
                doc_type=resp.doc_type,
                mode_used=resp.mode_used,
                cached=True,
                latency_ms=latency_ms,
                payload=json.loads(resp.model_dump_json()),
            )
            return resp

        core = await asyncio.to_thread(
            _run_analyze_sync,
            text=req.text,
            doc_type=req.doc_type,
            mode=req.mode,
            fallback=req.fallback,
            mask_pii_data=req.mask_pii_data,
            include_cuad_tags=req.include_cuad_tags,
            cuad_bundle=application.state.cuad_bundle,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        resp = AnalyzeResponse(
            job_id=job_id,
            mode_requested=req.mode,
            methodology_version=METHODOLOGY_VERSION,
            cached=False,
            latency_ms=latency_ms,
            doc_type=core["doc_type"],
            mode_used=core["mode_used"],
            pii_masked_count=core["pii_masked_count"],
            blocks=core["blocks"],
            missing_blocks=core["missing_blocks"],
            edges=core["edges"],
            risks=core["risks"],
            open_questions=core["open_questions"],
            cuad_tags=[CuadPrediction(**tag) for tag in core["cuad_tags"]],
            disclaimer=core["disclaimer"],
        )
        await asyncio.to_thread(
            store.save_result,
            job_id=job_id,
            cache_key=cache_key,
            endpoint="analyze",
            doc_type=resp.doc_type,
            mode_used=resp.mode_used,
            cached=False,
            latency_ms=latency_ms,
            payload=core,
        )
        return resp

    @application.get("/api/v1/jobs/{job_id}")
    async def get_job(job_id: str) -> dict[str, Any]:
        store: AnalysisStore = application.state.store
        job = await asyncio.to_thread(store.get_job, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Задача с указанным job_id не найдена.")
        return job

    @application.get("/api/v1/metrics")
    async def metrics() -> dict[str, Any]:
        store: AnalysisStore = application.state.store
        return await asyncio.to_thread(store.get_metrics)

    return application


app = create_app()
