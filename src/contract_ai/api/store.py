"""Thread-safe SQLite WAL cache and job storage for the inference service."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any


class AnalysisStore:
    """Persistent SQLite (WAL) store for SHA-256 request caching and uniform job history."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analysis_cache (
                    cache_key TEXT PRIMARY KEY,
                    endpoint TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    endpoint TEXT NOT NULL,
                    doc_type TEXT NOT NULL,
                    mode_used TEXT NOT NULL,
                    cached INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    @staticmethod
    def build_cache_key(
        endpoint: str,
        text: str,
        doc_type: str,
        mode: str,
        version: str,
        mask_pii_data: bool,
        include_cuad_tags: bool,
        model_fingerprint: str = "none",
        llm_model: str = "none",
        prompt_version: str = "none",
        schema_version: str = "api-v1",
    ) -> str:
        raw = json.dumps(
            {
                "endpoint": endpoint,
                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "doc_type": doc_type,
                "mode": mode,
                "version": version,
                "mask_pii": mask_pii_data,
                "include_cuad": include_cuad_tags,
                "model_fingerprint": model_fingerprint,
                "llm_model": llm_model,
                "prompt_version": prompt_version,
                "schema_version": schema_version,
            },
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get_cached(self, cache_key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM analysis_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if not row:
            return None
        return json.loads(row["payload_json"])

    def save_result(
        self,
        *,
        job_id: str,
        cache_key: str,
        endpoint: str,
        doc_type: str,
        mode_used: str,
        cached: bool,
        latency_ms: float,
        cache_payload: dict[str, Any] | None,
        job_payload: dict[str, Any],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        job_json = json.dumps(job_payload, ensure_ascii=False)
        with self._lock:
            if not cached and cache_payload is not None:
                cache_json = json.dumps(cache_payload, ensure_ascii=False)
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO analysis_cache (cache_key, endpoint, payload_json, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (cache_key, endpoint, cache_json, now),
                )
            self._conn.execute(
                """
                INSERT OR REPLACE INTO jobs (
                    job_id, endpoint, doc_type, mode_used, cached, latency_ms, payload_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (job_id, endpoint, doc_type, mode_used, int(cached), latency_ms, job_json, now),
            )
            self._conn.commit()

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT job_id, endpoint, doc_type, mode_used, cached, latency_ms, payload_json, created_at "
                "FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "job_id": row["job_id"],
            "endpoint": row["endpoint"],
            "doc_type": row["doc_type"],
            "mode_used": row["mode_used"],
            "cached": bool(row["cached"]),
            "latency_ms": row["latency_ms"],
            "created_at": row["created_at"],
            "result": json.loads(row["payload_json"]),
        }

    def get_metrics(self) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS requests_total,
                    SUM(cached) AS cache_hits,
                    AVG(latency_ms) AS avg_latency_ms
                FROM jobs
                """
            ).fetchone()
            cache_entries = self._conn.execute("SELECT COUNT(*) AS cnt FROM analysis_cache").fetchone()["cnt"]
        total = int(row["requests_total"] or 0)
        hits = int(row["cache_hits"] or 0)
        return {
            "requests_total": total,
            "cache_hits": hits,
            "cache_hit_rate": round(hits / total, 4) if total else 0.0,
            "avg_latency_ms": round(float(row["avg_latency_ms"] or 0.0), 3),
            "cache_entries": int(cache_entries),
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
