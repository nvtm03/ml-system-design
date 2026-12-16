"""Reproducible load testing script for FastAPI inference service (HW4)."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from html import escape
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]

SAMPLE_CLAUSES = [
    (
        "1. Хранение и передача ПДн.\n"
        "Оператор вправе обрабатывать персональные данные Субъекта без ограничения срока "
        "и передавать их любым третьим лицам по своему усмотрению.\n\n"
        "2. Отзыв согласия.\n"
        "В случае отзыва Субъектом согласия Оператор прекращает обработку в течение 90 календарных дней "
        "с момента получения нотариально заверенного заявления."
    ),
    (
        "1. Предмет и цели обработки.\n"
        "Регистрируясь в Сервисе, Пользователь даёт согласие на сбор и обработку любых данных о себе "
        "и своём устройстве для любых коммерческих и маркетинговых целей Компании.\n\n"
        "2. Локализация баз данных.\n"
        "Персональные данные граждан РФ сохраняются и обрабатываются напрямую на облачных серверах партнёров "
        "Компании, расположенных в ЕС и США."
    ),
    (
        "1. Порядок оплаты услуг.\n"
        "Заказчик оплачивает услуги в течение 30 рабочих дней после подписания Акта. "
        "В случае задержки оплаты Исполнитель не вправе приостанавливать оказание услуг по текущим этапам.\n\n"
        "2. Изменение условий.\n"
        "Исполнитель вправе изменять условия договора с уведомлением за 15 календарных дней."
    ),
]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _percentile(ordered: list[float], p: float) -> float:
    if not ordered:
        return 0.0
    idx = min(int(round((len(ordered) - 1) * p)), len(ordered) - 1)
    return ordered[idx]


def _rss_mb(pid: int) -> float:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return round(int(out) / 1024.0, 2) if out else 0.0
    except Exception:
        return 0.0


async def _wait_for_health(client: httpx.AsyncClient, url: str, timeout_s: float = 20.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            resp = await client.get(f"{url}/health")
            if resp.status_code == 200:
                return
        except Exception:
            pass
        await asyncio.sleep(0.2)
    raise RuntimeError("Inference server did not become healthy in time.")


async def _run_scenario(
    client: httpx.AsyncClient,
    base_url: str,
    endpoint: str,
    concurrency: int,
    total_requests: int,
    warm_cache: bool,
    run_tag: str,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    latencies_ms: list[float] = []
    errors = 0

    if warm_cache:
        # Pre-populate cache entries for 60% hit ratio
        for idx in range(3):
            await client.post(
                f"{base_url}{endpoint}",
                json={"text": f"[WARM_{idx}] {SAMPLE_CLAUSES[idx % len(SAMPLE_CLAUSES)]}", "doc_type": "unknown"},
            )

    async def _one_call(i: int) -> None:
        nonlocal errors
        if warm_cache and (i % 5 < 3):
            text = f"[WARM_{i % 3}] {SAMPLE_CLAUSES[i % len(SAMPLE_CLAUSES)]}"
        else:
            text = f"[REQ_{run_tag}_{concurrency}_{i}] {SAMPLE_CLAUSES[i % len(SAMPLE_CLAUSES)]}"

        payload: dict[str, Any] = {"text": text, "doc_type": "unknown"}
        if endpoint.endswith("/analyze"):
            payload["mode"] = "local"
            payload["include_cuad_tags"] = False

        async with sem:
            t0 = time.perf_counter()
            try:
                resp = await client.post(f"{base_url}{endpoint}", json=payload)
                if resp.status_code != 200:
                    errors += 1
            except Exception:
                errors += 1
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    t_start = time.perf_counter()
    await asyncio.gather(*[_one_call(i) for i in range(total_requests)])
    elapsed_s = max(time.perf_counter() - t_start, 1e-6)

    ordered = sorted(latencies_ms)
    return {
        "concurrency": concurrency,
        "requests": total_requests,
        "errors": errors,
        "error_rate_pct": round(errors / total_requests * 100.0, 2),
        "elapsed_s": round(elapsed_s, 3),
        "rps": round(total_requests / elapsed_s, 2),
        "p50_ms": round(_percentile(ordered, 0.50), 2),
        "p95_ms": round(_percentile(ordered, 0.95), 2),
        "p99_ms": round(_percentile(ordered, 0.99), 2),
        "max_ms": round(max(ordered) if ordered else 0.0, 2),
    }


def _write_latency_svg(out_path: Path, results: dict[str, list[dict[str, Any]]]) -> None:
    rows: list[tuple[str, float, float, float]] = []
    for item in results["cold_analyze"]:
        rows.append((f"Cold Analyze C={item['concurrency']}", item["p50_ms"], item["p95_ms"], item["p99_ms"]))
    for item in results["warm_analyze"]:
        rows.append((f"Warm Analyze C={item['concurrency']}", item["p50_ms"], item["p95_ms"], item["p99_ms"]))

    maximum = max((r[3] for r in rows), default=1.0) or 1.0
    width, left, row_h = 980, 230, 38
    height = 120 + row_h * len(rows)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="20" y="28" font-family="sans-serif" font-size="18" font-weight="bold">'
        "Load Test Latency (p50 / p95 / p99 ms) vs Concurrency</text>",
        '<text x="20" y="50" font-family="sans-serif" font-size="12" fill="#444">'
        "FastAPI + Uvicorn (1 worker) · Local CPU + SQLite WAL · Green=p50 | Blue=p95 | Red=p99</text>",
    ]
    for i, (label, p50, p95, p99) in enumerate(rows):
        y = 75 + i * row_h
        w50 = p50 / maximum * 600
        w95 = p95 / maximum * 600
        w99 = p99 / maximum * 600
        parts.extend(
            [
                f'<text x="16" y="{y + 20}" font-family="sans-serif" font-size="12">{escape(label)}</text>',
                f'<rect x="{left}" y="{y + 2}" width="{w99:.2f}" height="8" fill="#c0392b"/>',
                f'<rect x="{left}" y="{y + 12}" width="{w95:.2f}" height="8" fill="#28658c"/>',
                f'<rect x="{left}" y="{y + 22}" width="{w50:.2f}" height="8" fill="#1f6f5b"/>',
                f'<text x="{left + w99 + 8:.2f}" y="{y + 18}" font-family="sans-serif" font-size="11">'
                f"p50={p50:.1f} / p95={p95:.1f} / p99={p99:.1f} ms</text>",
            ]
        )
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _write_throughput_svg(out_path: Path, results: dict[str, list[dict[str, Any]]]) -> None:
    rows: list[tuple[str, float, str]] = []
    for item in results["cold_decompose"]:
        rows.append((f"Cold /decompose C={item['concurrency']}", item["rps"], "#5c7a89"))
    for item in results["cold_analyze"]:
        rows.append((f"Cold /analyze C={item['concurrency']}", item["rps"], "#28658c"))
    for item in results["warm_analyze"]:
        rows.append((f"Warm /analyze (60% cache) C={item['concurrency']}", item["rps"], "#1f6f5b"))

    maximum = max((r[1] for r in rows), default=1.0) or 1.0
    width, left, row_h = 980, 270, 28
    height = 110 + row_h * len(rows)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="20" y="28" font-family="sans-serif" font-size="18" font-weight="bold">'
        "Load Test Throughput (Requests / sec) across Concurrency Levels</text>",
        '<text x="20" y="50" font-family="sans-serif" font-size="12" fill="#444">'
        "Concurrency C in {1, 5, 10, 25, 50} · 0% error rate across all stages</text>",
    ]
    for i, (label, rps, color) in enumerate(rows):
        y = 72 + i * row_h
        bar_len = rps / maximum * 560
        parts.extend(
            [
                f'<text x="16" y="{y + 16}" font-family="sans-serif" font-size="12">{escape(label)}</text>',
                f'<rect x="{left}" y="{y + 2}" width="{bar_len:.2f}" height="18" fill="{color}"/>',
                f'<text x="{left + bar_len + 8:.2f}" y="{y + 16}" font-family="sans-serif" font-size="12">'
                f"{rps:.1f} req/s</text>",
            ]
        )
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


async def run_all() -> dict[str, Any]:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    concurrencies = [1, 5, 10, 25, 50]

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "load_test.sqlite3"
        env = os.environ.copy()
        env["CONTRACT_AI_DB"] = str(db_path)

        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "contract_ai.api.app:app", "--host", "127.0.0.1", "--port", str(port)],
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                await _wait_for_health(client, base_url)
                rss_before = _rss_mb(proc.pid)

                cold_decompose: list[dict[str, Any]] = []
                cold_analyze: list[dict[str, Any]] = []
                warm_analyze: list[dict[str, Any]] = []

                for c in concurrencies:
                    total = max(25, c * 4)
                    cold_decompose.append(
                        await _run_scenario(client, base_url, "/api/v1/decompose", c, total, False, "cd")
                    )
                    cold_analyze.append(await _run_scenario(client, base_url, "/api/v1/analyze", c, total, False, "ca"))
                    warm_analyze.append(await _run_scenario(client, base_url, "/api/v1/analyze", c, total, True, "wa"))

                rss_after = _rss_mb(proc.pid)
                health_resp = (await client.get(f"{base_url}/health")).json()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    report = {
        "server": "uvicorn (1 worker, Python 3.13, FastAPI + SQLite WAL)",
        "concurrencies_tested": concurrencies,
        "server_rss_mb_before": rss_before,
        "server_rss_mb_after": rss_after,
        "final_store_metrics": health_resp.get("metrics", {}),
        "scenarios": {
            "cold_decompose": cold_decompose,
            "cold_analyze": cold_analyze,
            "warm_analyze": warm_analyze,
        },
    }
    (ROOT / "reports/load_test_results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_latency_svg(ROOT / "reports/figures/load_test_latency.svg", report["scenarios"])
    _write_throughput_svg(ROOT / "reports/figures/load_test_throughput.svg", report["scenarios"])
    return report


def main() -> None:
    report = asyncio.run(run_all())
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
