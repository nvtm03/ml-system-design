"""Realistic load testing script across short, median (18k), CUAD-enabled, and long (60k) documents."""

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

_BASE_CLAUSES = [
    (
        "1. Хранение и передача ПДн.\n"
        "Оператор вправе обрабатывать персональные данные Субъекта без ограничения срока "
        "и передавать их любым третьим лицам по своему усмотрению.\n\n"
    ),
    (
        "2. Отзыв согласия.\n"
        "В случае отзыва Субъектом согласия Оператор прекращает обработку в течение 90 календарных дней "
        "с момента получения нотариально заверенного заявления.\n\n"
    ),
    (
        "3. Предмет и цели обработки.\n"
        "Регистрируясь в Сервисе, Пользователь даёт согласие на сбор и обработку любых данных о себе "
        "и своём устройстве для любых коммерческих и маркетинговых целей Компании.\n\n"
    ),
    (
        "4. Порядок оплаты услуг.\n"
        "Заказчик оплачивает услуги в течение 30 рабочих дней после подписания Акта. "
        "В случае задержки оплаты Исполнитель не вправе приостанавливать оказание услуг по текущим этапам.\n\n"
    ),
]

_FILLER_SECTIONS = [
    (
        "Конфиденциальность и неразглашение.\n"
        "Стороны обязуются соблюдать конфиденциальность технической и коммерческой информации, "
        "полученной при исполнении договора, и не раскрывать её без письменного согласия.\n\n"
    ),
    (
        "Локализация и хранение баз данных.\n"
        "Первичная запись, систематизация и хранение персональных данных граждан РФ осуществляются в базах данных "
        "на территории Российской Федерации согласно ч. 5 ст. 18 Федерального закона № 152-ФЗ.\n\n"
    ),
    (
        "Интеллектуальная собственность и лицензия.\n"
        "Исключительные права на программные модули, исходный код и методические материалы сохраняются за "
        "Правообладателем; Заказчику предоставляется простая неисключительная лицензия на срок оплаты.\n\n"
    ),
    (
        "Порядок приемки услуг и актирование.\n"
        "По окончании отчетного периода Исполнитель направляет электронный акт оказанных услуг через ЭДО; "
        "Заказчик рассматривает акт в течение 5 рабочих дней с даты получения.\n\n"
    ),
    (
        "Право на приостановку исполнения.\n"
        "При просрочке оплаты более чем на 5 рабочих дней Исполнитель вправе приостановить оказание услуг "
        "в порядке ст. 328 ГК РФ до полного погашения задолженности.\n\n"
    ),
    (
        "Форс-мажорные обстоятельства.\n"
        "Стороны освобождаются от ответственности за неисполнение обязательств вследствие обстоятельств "
        "непреодолимой силы при условии уведомления контрагента в срок до 3 рабочих дней.\n\n"
    ),
    (
        "Порядок разрешения споров и претензий.\n"
        "Обязательный досудебный претензионный порядок предусматривает направление мотивированной претензии "
        "и срок рассмотрения не более 15 календарных дней с даты доставки.\n\n"
    ),
    (
        "Изменение тарифов и отказ от договора.\n"
        "Оператор уведомляет Пользователя об обновлении тарифов за 14 календарных дней; при несогласии "
        "Пользователь вправе отказаться от договора с возвратом неиспользованного остатка аванса.\n\n"
    ),
]


def _build_document(target_chars: int) -> str:
    core = "".join(_BASE_CLAUSES)
    if len(core) >= target_chars:
        return core[:target_chars]
    parts = [core]
    cur_len = len(core)
    idx = 5
    while cur_len < target_chars:
        template = _FILLER_SECTIONS[(idx - 5) % len(_FILLER_SECTIONS)]
        chunk = f"{idx}. {template}"
        parts.append(chunk)
        cur_len += len(chunk)
        idx += 1
    return "".join(parts)[:target_chars]


DOCS_BY_PROFILE = {
    "short_350": _build_document(350),
    "median_18k": _build_document(18_000),
    "long_60k": _build_document(60_000),
}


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


async def _wait_for_health(client: httpx.AsyncClient, url: str, timeout_s: float = 8.0) -> None:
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
    *,
    endpoint_path: str,
    doc_text: str,
    concurrency: int,
    min_duration_s: float,
    min_requests: int,
    warm_cache: bool,
    include_cuad_tags: bool,
    run_tag: str,
) -> dict[str, Any]:
    latencies_ms: list[float] = []
    errors = 0
    cache_hits = 0
    total_requests = 0
    warmup_requests = 0

    if warm_cache:
        for idx in range(3):
            payload = {
                "text": f"[WARM_{run_tag}_{idx}]\n{doc_text}",
                "doc_type": "unknown",
                "include_cuad_tags": include_cuad_tags,
            }
            if endpoint_path.endswith("/analyze"):
                payload["mode"] = "local"
            await client.post(f"{base_url}{endpoint_path}", json=payload)
            warmup_requests += 1

    req_counter = 0
    counter_lock = asyncio.Lock()
    t_start = time.perf_counter()

    async def _worker() -> None:
        nonlocal errors, cache_hits, total_requests, req_counter
        while True:
            async with counter_lock:
                elapsed = time.perf_counter() - t_start
                if req_counter >= min_requests and elapsed >= min_duration_s:
                    return
                i = req_counter
                req_counter += 1

            if warm_cache and (i % 5 < 3):
                text = f"[WARM_{run_tag}_{i % 3}]\n{doc_text}"
            else:
                text = f"[REQ_{run_tag}_{concurrency}_{i}]\n{doc_text}"

            payload: dict[str, Any] = {
                "text": text,
                "doc_type": "unknown",
                "include_cuad_tags": include_cuad_tags,
            }
            if endpoint_path.endswith("/analyze"):
                payload["mode"] = "local"
            t0 = time.perf_counter()
            try:
                resp = await client.post(f"{base_url}{endpoint_path}", json=payload)
                if resp.status_code != 200:
                    errors += 1
                else:
                    if resp.json().get("cached"):
                        cache_hits += 1
            except Exception:
                errors += 1
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            total_requests += 1

    await asyncio.gather(*[_worker() for _ in range(concurrency)])
    elapsed_s = max(time.perf_counter() - t_start, 1e-6)

    ordered = sorted(latencies_ms)
    return {
        "endpoint": endpoint_path,
        "concurrency": concurrency,
        "doc_chars": len(doc_text),
        "include_cuad_tags": include_cuad_tags,
        "warmup_requests": warmup_requests,
        "requests": total_requests,
        "errors": errors,
        "error_rate_pct": round(errors / max(total_requests, 1) * 100.0, 2),
        "measured_cache_hit_rate": round(cache_hits / max(total_requests, 1), 4),
        "elapsed_s": round(elapsed_s, 3),
        "rps": round(total_requests / elapsed_s, 2),
        "p50_ms": round(_percentile(ordered, 0.50), 2),
        "p95_ms": round(_percentile(ordered, 0.95), 2),
        "p99_ms": round(_percentile(ordered, 0.99), 2),
        "max_ms": round(max(ordered) if ordered else 0.0, 2),
    }


def _write_latency_svg(out_path: Path, scenarios: dict[str, list[dict[str, Any]]]) -> None:
    rows: list[tuple[str, float, float, float]] = []
    labels_map = {
        "decompose_short_350": "Decompose 350 chars",
        "decompose_median_18k": "Decompose 18k chars",
        "short_350_cold": "Analyze 350 chars (cold)",
        "median_18k_cold": "Analyze 18k chars (cold)",
        "median_18k_warm": "Analyze 18k chars (warm)",
        "median_18k_cuad": "Analyze 18k chars + CUAD",
        "long_60k_cold": "Analyze 60k chars (cold)",
    }
    for key, items in scenarios.items():
        title = labels_map.get(key, key)
        for item in items:
            rows.append((f"{title} C={item['concurrency']}", item["p50_ms"], item["p95_ms"], item["p99_ms"]))

    maximum = max((r[3] for r in rows), default=1.0) or 1.0
    width, left, row_h = 1040, 265, 32
    height = 120 + row_h * len(rows)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="20" y="28" font-family="sans-serif" font-size="18" font-weight="bold">'
        "Load Test Latency (p50 / p95 / p99 ms) — /decompose &amp; /analyze</text>",
        '<text x="20" y="50" font-family="sans-serif" font-size="12" fill="#444">'
        "350 chars, 18k chars, 18k+CUAD, 60k chars (&gt;=2.0s per point) · Green=p50 | Blue=p95 | Red=p99</text>",
    ]
    for i, (label, p50, p95, p99) in enumerate(rows):
        y = 75 + i * row_h
        w50 = p50 / maximum * 560
        w95 = p95 / maximum * 560
        w99 = p99 / maximum * 560
        parts.extend(
            [
                f'<text x="16" y="{y + 18}" font-family="sans-serif" font-size="11">{escape(label)}</text>',
                f'<rect x="{left}" y="{y + 2}" width="{w99:.2f}" height="7" fill="#c0392b"/>',
                f'<rect x="{left}" y="{y + 10}" width="{w95:.2f}" height="7" fill="#28658c"/>',
                f'<rect x="{left}" y="{y + 18}" width="{w50:.2f}" height="7" fill="#1f6f5b"/>',
                f'<text x="{left + w99 + 8:.2f}" y="{y + 16}" font-family="sans-serif" font-size="11">'
                f"p50={p50:.1f} / p95={p95:.1f} / p99={p99:.1f} ms</text>",
            ]
        )
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _write_throughput_svg(out_path: Path, scenarios: dict[str, list[dict[str, Any]]]) -> None:
    colors = {
        "decompose_short_350": "#4b7b8f",
        "decompose_median_18k": "#3b8ea5",
        "short_350_cold": "#5c7a89",
        "median_18k_cold": "#28658c",
        "median_18k_warm": "#1f6f5b",
        "median_18k_cuad": "#8e5ea2",
        "long_60k_cold": "#c07b38",
    }
    labels_map = {
        "decompose_short_350": "Decompose 350 chars",
        "decompose_median_18k": "Decompose 18k chars",
        "short_350_cold": "Analyze 350 chars cold",
        "median_18k_cold": "Analyze 18k chars cold",
        "median_18k_warm": "Analyze 18k chars warm",
        "median_18k_cuad": "Analyze 18k chars + CUAD",
        "long_60k_cold": "Analyze 60k chars cold",
    }
    rows: list[tuple[str, float, str]] = []
    for key, items in scenarios.items():
        for item in items:
            rows.append(
                (f"{labels_map.get(key, key)} C={item['concurrency']}", item["rps"], colors.get(key, "#28658c"))
            )

    maximum = max((r[1] for r in rows), default=1.0) or 1.0
    width, left, row_h = 1040, 275, 25
    height = 110 + row_h * len(rows)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="20" y="28" font-family="sans-serif" font-size="18" font-weight="bold">'
        "Load Test Throughput (Requests / sec) — /decompose &amp; /analyze</text>",
        '<text x="20" y="50" font-family="sans-serif" font-size="12" fill="#444">'
        "Local CPU + SQLite WAL + optional CUAD LinearSVC (&gt;= 2.0s sustained per point)</text>",
    ]
    for i, (label, rps, color) in enumerate(rows):
        y = 72 + i * row_h
        bar_len = rps / maximum * 560
        parts.extend(
            [
                f'<text x="16" y="{y + 15}" font-family="sans-serif" font-size="11">{escape(label)}</text>',
                f'<rect x="{left}" y="{y + 2}" width="{bar_len:.2f}" height="17" fill="{color}"/>',
                f'<text x="{left + bar_len + 8:.2f}" y="{y + 15}" font-family="sans-serif" font-size="11">'
                f"{rps:.1f} req/s</text>",
            ]
        )
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


async def run_all() -> dict[str, Any]:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"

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
            async with httpx.AsyncClient(timeout=60.0) as client:
                await _wait_for_health(client, base_url)
                health_init = (await client.get(f"{base_url}/health")).json()
                if not health_init.get("cuad_model_loaded"):
                    raise RuntimeError("CUAD artifact not loaded; run `uv run python scripts/train_models.py` first.")
                rss_before = _rss_mb(proc.pid)

                dec_short = [
                    await _run_scenario(
                        client,
                        base_url,
                        endpoint_path="/api/v1/decompose",
                        doc_text=DOCS_BY_PROFILE["short_350"],
                        concurrency=c,
                        min_duration_s=2.0,
                        min_requests=100,
                        warm_cache=False,
                        include_cuad_tags=False,
                        run_tag="d350",
                    )
                    for c in (1, 5, 10, 25, 50)
                ]
                dec_median = [
                    await _run_scenario(
                        client,
                        base_url,
                        endpoint_path="/api/v1/decompose",
                        doc_text=DOCS_BY_PROFILE["median_18k"],
                        concurrency=c,
                        min_duration_s=2.0,
                        min_requests=30,
                        warm_cache=False,
                        include_cuad_tags=False,
                        run_tag="d18k",
                    )
                    for c in (1, 5, 10, 25)
                ]
                short_cold = [
                    await _run_scenario(
                        client,
                        base_url,
                        endpoint_path="/api/v1/analyze",
                        doc_text=DOCS_BY_PROFILE["short_350"],
                        concurrency=c,
                        min_duration_s=2.0,
                        min_requests=100,
                        warm_cache=False,
                        include_cuad_tags=False,
                        run_tag="s350",
                    )
                    for c in (1, 5, 10, 25, 50)
                ]
                median_cold = [
                    await _run_scenario(
                        client,
                        base_url,
                        endpoint_path="/api/v1/analyze",
                        doc_text=DOCS_BY_PROFILE["median_18k"],
                        concurrency=c,
                        min_duration_s=2.0,
                        min_requests=30,
                        warm_cache=False,
                        include_cuad_tags=False,
                        run_tag="m18k_c",
                    )
                    for c in (1, 5, 10, 25)
                ]
                median_warm = [
                    await _run_scenario(
                        client,
                        base_url,
                        endpoint_path="/api/v1/analyze",
                        doc_text=DOCS_BY_PROFILE["median_18k"],
                        concurrency=c,
                        min_duration_s=2.0,
                        min_requests=30,
                        warm_cache=True,
                        include_cuad_tags=False,
                        run_tag="m18k_w",
                    )
                    for c in (1, 5, 10, 25)
                ]
                median_cuad = [
                    await _run_scenario(
                        client,
                        base_url,
                        endpoint_path="/api/v1/analyze",
                        doc_text=DOCS_BY_PROFILE["median_18k"],
                        concurrency=c,
                        min_duration_s=2.0,
                        min_requests=15,
                        warm_cache=False,
                        include_cuad_tags=True,
                        run_tag="m18k_cuad",
                    )
                    for c in (1, 2, 4, 5, 10)
                ]
                long_cold = [
                    await _run_scenario(
                        client,
                        base_url,
                        endpoint_path="/api/v1/analyze",
                        doc_text=DOCS_BY_PROFILE["long_60k"],
                        concurrency=c,
                        min_duration_s=2.0,
                        min_requests=15,
                        warm_cache=False,
                        include_cuad_tags=False,
                        run_tag="l60k",
                    )
                    for c in (1, 2, 5, 10)
                ]

                rss_after = _rss_mb(proc.pid)
                health_final = (await client.get(f"{base_url}/health")).json()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    scenarios = {
        "decompose_short_350": dec_short,
        "decompose_median_18k": dec_median,
        "short_350_cold": short_cold,
        "median_18k_cold": median_cold,
        "median_18k_warm": median_warm,
        "median_18k_cuad": median_cuad,
        "long_60k_cold": long_cold,
    }
    measured_requests = sum(item["requests"] for items in scenarios.values() for item in items)
    warmup_requests = sum(item["warmup_requests"] for items in scenarios.values() for item in items)
    report = {
        "server": "uvicorn (1 worker, Python 3.13, FastAPI + SQLite WAL)",
        "cuad_model_loaded": health_init.get("cuad_model_loaded", False),
        "profiles_chars": {k: len(v) for k, v in DOCS_BY_PROFILE.items()},
        "warmup_requests": warmup_requests,
        "measured_requests": measured_requests,
        "total_store_requests": warmup_requests + measured_requests,
        "server_rss_mb_before": rss_before,
        "server_rss_mb_after": rss_after,
        "final_store_metrics": health_final.get("metrics", {}),
        "scenarios": scenarios,
    }
    (ROOT / "reports/load_test_results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_latency_svg(ROOT / "reports/figures/load_test_latency.svg", scenarios)
    _write_throughput_svg(ROOT / "reports/figures/load_test_throughput.svg", scenarios)
    return report


def main() -> None:
    report = asyncio.run(run_all())
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
