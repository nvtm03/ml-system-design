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
from contract_ai.llm_adapter import LLMUnavailableError, analyze_blocks_with_llm, is_llm_configured
from contract_ai.methodology import CANONICAL_CONFLICT_PAIRS, METHODOLOGY_VERSION
from contract_ai.pii import mask_pii
from contract_ai.ru_risk import analyze_risks_methodology
from contract_ai.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    CuadPrediction,
    DecomposeRequest,
    DecomposeResponse,
    Edge,
)
from contract_ai.segmentation import decompose_document

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = ROOT / "data/runtime/contract_ai.sqlite3"
DEFAULT_MODEL_PATH = ROOT / "artifacts/cuad_main_model.joblib"
HITL_DISCLAIMER = (
    "Автоматический предварительный анализ формулировок; итоговое решение по договору принимает специалист."
)
_CONFLICT_TYPE_PAIRS = {frozenset((src, dst)) for src, dst, _ in CANONICAL_CONFLICT_PAIRS}


def _model_fingerprint(model_path: Path, include_cuad_tags: bool) -> str:
    if not include_cuad_tags:
        return "no_cuad"
    if not model_path.exists():
        return "cuad_missing"
    stat = model_path.stat()
    return f"cuad:{stat.st_size}:{int(stat.st_mtime)}"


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
        cuad_tags = predict_cuad_categories(working_text, cuad_bundle, top_k=None)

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

    if mode == "llm":
        try:
            risks, open_questions = analyze_blocks_with_llm(blocks, resolved_type)
            mode_used = "llm"
            by_id = {b.id: b for b in blocks}
            risky_blocks = {r.block_id for r in risks}
            contradiction_edges: list[Edge] = []
            for idx, b1 in enumerate(blocks):
                for b2 in blocks[idx + 1 :]:
                    if (
                        b1.id in risky_blocks
                        and b2.id in risky_blocks
                        and frozenset((b1.block_type, b2.block_type)) in _CONFLICT_TYPE_PAIRS
                    ):
                        contradiction_edges.append(
                            Edge(
                                id=f"c{len(contradiction_edges) + 1:03d}",
                                source_id=b1.id,
                                target_id=b2.id,
                                relation="contradiction",
                                description=(
                                    f"Конфликтные риски в блоках «{by_id[b1.id].title}» и «{by_id[b2.id].title}»."
                                ),
                            )
                        )
        except LLMUnavailableError as exc:
            if not fallback:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            risks, open_questions, contradiction_edges = analyze_risks_methodology(blocks)
            mode_used = "local_fallback"
    else:
        risks, open_questions, contradiction_edges = analyze_risks_methodology(blocks)
        mode_used = "local"

    all_edges = [*dep_edges, *contradiction_edges]

    cuad_tags: list[dict[str, Any]] = []
    if include_cuad_tags and cuad_bundle is not None:
        cuad_tags = predict_cuad_categories(working_text, cuad_bundle, top_k=None)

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


def _sanitize_job_payload_for_storage(payload: dict[str, Any], mask_pii_data: bool) -> dict[str, Any]:
    """Ensure raw PII is not persisted into SQLite if caller disabled masking in local mode."""
    if mask_pii_data:
        return payload
    sanitized = json.loads(json.dumps(payload))
    for blk in sanitized.get("blocks", []):
        if "text" in blk:
            blk["text"], _ = mask_pii(blk["text"])
    return sanitized


def create_app(db_path: Path | None = None, model_path: Path | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_db = Path(os.getenv("CONTRACT_AI_DB", str(db_path or DEFAULT_DB_PATH)))
    resolved_model = Path(os.getenv("CONTRACT_AI_MODEL", str(model_path or DEFAULT_MODEL_PATH)))

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.store = AnalysisStore(resolved_db)
        application.state.cuad_bundle = joblib.load(resolved_model) if resolved_model.exists() else None
        application.state.model_path = resolved_model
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
        fp = _model_fingerprint(application.state.model_path, req.include_cuad_tags)
        cache_key = store.build_cache_key(
            "decompose",
            req.text,
            req.doc_type,
            "local",
            METHODOLOGY_VERSION,
            req.mask_pii_data,
            req.include_cuad_tags,
            fp,
        )
        cached_payload = await asyncio.to_thread(store.get_cached, cache_key) if req.mask_pii_data else None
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
            job_payload = json.loads(resp.model_dump_json())
            await asyncio.to_thread(
                store.save_result,
                job_id=job_id,
                cache_key=cache_key,
                endpoint="decompose",
                doc_type=resp.doc_type,
                mode_used="local",
                cached=True,
                latency_ms=latency_ms,
                cache_payload=None,
                job_payload=job_payload,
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
        job_payload = _sanitize_job_payload_for_storage(json.loads(resp.model_dump_json()), req.mask_pii_data)
        await asyncio.to_thread(
            store.save_result,
            job_id=job_id,
            cache_key=cache_key,
            endpoint="decompose",
            doc_type=resp.doc_type,
            mode_used="local",
            cached=False,
            latency_ms=latency_ms,
            cache_payload=core if req.mask_pii_data else None,
            job_payload=job_payload,
        )
        return resp

    @application.post("/api/v1/analyze", response_model=AnalyzeResponse)
    async def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
        if req.mode == "llm" and not req.mask_pii_data:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Передача текста во внешний LLM-режим с отключённым обезличиванием (mask_pii_data=false) запрещена."
                ),
            )

        t0 = time.perf_counter()
        store: AnalysisStore = application.state.store
        fp = _model_fingerprint(application.state.model_path, req.include_cuad_tags)
        cache_key = store.build_cache_key(
            "analyze",
            req.text,
            req.doc_type,
            req.mode,
            METHODOLOGY_VERSION,
            req.mask_pii_data,
            req.include_cuad_tags,
            fp,
        )
        cached_payload = await asyncio.to_thread(store.get_cached, cache_key) if req.mask_pii_data else None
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
            job_payload = json.loads(resp.model_dump_json())
            await asyncio.to_thread(
                store.save_result,
                job_id=job_id,
                cache_key=cache_key,
                endpoint="analyze",
                doc_type=resp.doc_type,
                mode_used=resp.mode_used,
                cached=True,
                latency_ms=latency_ms,
                cache_payload=None,
                job_payload=job_payload,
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
        # Never cache degraded fallback responses under the strict LLM key, and never cache unmasked local runs
        should_cache = req.mask_pii_data and (core["mode_used"] != "local_fallback")
        job_payload = _sanitize_job_payload_for_storage(json.loads(resp.model_dump_json()), req.mask_pii_data)
        await asyncio.to_thread(
            store.save_result,
            job_id=job_id,
            cache_key=cache_key,
            endpoint="analyze",
            doc_type=resp.doc_type,
            mode_used=resp.mode_used,
            cached=False,
            latency_ms=latency_ms,
            cache_payload=core if should_cache else None,
            job_payload=job_payload,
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
