# Base image pinned by digest (python:3.12-slim, 2026-12-08); dependencies installed only from uv.lock.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH=/opt/venv/bin:$PATH
RUN pip install --no-cache-dir uv==0.11.25

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project --no-cache
COPY atr ./atr
RUN uv sync --frozen --no-editable --no-cache
COPY config ./config

RUN useradd --uid 1000 --create-home atr
USER atr
EXPOSE 8000
CMD ["uvicorn", "atr.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
