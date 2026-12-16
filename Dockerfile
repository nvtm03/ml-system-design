FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1

COPY pyproject.toml uv.lock README.md ./
COPY src ./src

RUN uv sync --frozen --no-dev

RUN mkdir -p /app/data/runtime /app/artifacts

EXPOSE 8000

CMD ["uv", "run", "--no-sync", "uvicorn", "contract_ai.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
