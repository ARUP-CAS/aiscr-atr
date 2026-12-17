"""HTTP interface of the service: /convert, /info, /health.

Error model as in the other ATRIUM services: {"status", "reason", "detail"}.
"""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response

from atr import __version__, config, registry
from atr.adapters.assembler.docproc import CONTRACT_VERSION
from atr.paradata import canonical_json
from atr.pipeline import Pipeline, PipelineError
from atr.ports.errors import DependencyError, InputError
from atr.ports.types import DocumentInput


@asynccontextmanager
async def _lifespan(_: FastAPI):
    # Load the configuration and in-process models (language) at startup, not on the first request:
    # a broken configuration prevents the service from starting and the first /convert does not block /health.
    await run_in_threadpool(get_pipeline)
    yield


app = FastAPI(
    title="aiscr-atr",
    lifespan=_lifespan,
    version=__version__,
    description=(
        "Open ATR service: turns a document (PDF, scan, image) into `atr/docproc-json` "
        "(layout, blocks with type, position, reading order and text; routing of every page). "
        "Errors have the shape `{status, reason, detail}`: 400 invalid request (`invalid_forced_pages`, "
        "`invalid_pages`), 413 file too large, 422 unreadable input or permanent processing failure "
        "(`all_engines_failed`, `layout_rejected`, `forced_page_empty`; retrying will not help), "
        "503 model service temporarily unavailable (retry), 500 invalid output."
    ),
    license_info={"name": "MIT"},
)


MAX_UPLOAD_MB = int(os.environ.get("ATR_MAX_UPLOAD_MB", "1024"))
MAX_CONCURRENT = int(os.environ.get("ATR_MAX_CONCURRENT", "2"))
RETRY_AFTER_S = int(os.environ.get("ATR_RETRY_AFTER_S", "30"))
_running = 0  # conversions in progress; touched only from the event loop


@asynccontextmanager
async def _slot():
    """Take a conversion slot or raise _Busy (429 + Retry-After, aiscr-docs-pipeline#1 item 1)."""
    global _running
    if _running >= MAX_CONCURRENT:
        raise _Busy()
    _running += 1
    try:
        yield
    finally:
        _running -= 1


class _Busy(Exception):
    pass


def openapi_bytes() -> bytes:
    """The OpenAPI spec exactly as stored in docs/openapi.json (and attached to a release)."""
    return (json.dumps(app.openapi(), ensure_ascii=False, indent=1) + "\n").encode("utf-8")


async def _read_limited(file: UploadFile) -> bytes | None:
    """Reads the uploaded file in chunks; None when it exceeds ATR_MAX_UPLOAD_MB."""
    limit = MAX_UPLOAD_MB * 1024 * 1024
    chunks, size = [], 0
    while chunk := await file.read(1024 * 1024):
        size += len(chunk)
        if size > limit:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


@lru_cache(maxsize=1)
def get_pipeline() -> Pipeline:
    registry.load_builtin_adapters()
    cfg = config.load(os.environ.get("ATR_CONFIG", "config/pipeline.yaml"))
    return Pipeline(cfg, config.build(cfg))


def _pages(value: str | None) -> tuple[int, ...] | None:
    """The `pages` form field: a JSON list of page numbers (from 1), or None when left out."""
    if value is None or not value.strip():
        return None
    numbers = json.loads(value)
    if not isinstance(numbers, list) or not numbers:
        raise ValueError("`pages` is a non-empty JSON list of page numbers, e.g. [2, 5]")
    if not all(isinstance(n, int) and not isinstance(n, bool) and n >= 1 for n in numbers):
        raise ValueError(f"page numbers are whole numbers from 1: {numbers}")
    return tuple(sorted(set(numbers)))


def _error(status: int, reason: str, detail: str, pages: list[int] | None = None) -> JSONResponse:
    body: dict = {"status": status, "reason": reason, "detail": detail}
    if pages:
        body["pages"] = pages
    return JSONResponse(body, status_code=status)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/info")
def info() -> dict:
    pipeline = get_pipeline()
    return {
        "service": "aiscr-atr",
        "version": __version__,
        "contract": {"name": "atr/docproc-json", "version": CONTRACT_VERSION},
        "openapi_sha256": hashlib.sha256(openapi_bytes()).hexdigest(),
        "limits": {
            "max_upload_mb": MAX_UPLOAD_MB,
            "max_concurrent": MAX_CONCURRENT,
            "retry_after_s": RETRY_AFTER_S,
            "max_page_pixels": pipeline.config.max_page_pixels,
            "render_dpi": pipeline.config.render_dpi,
            "recognize_concurrency": pipeline.config.recognize_concurrency,
        },
        "components": [c.__dict__ for c in pipeline._components_info()],
    }


@app.post("/convert")
async def convert(
    file: UploadFile = File(...),
    forced_pages: str = Form("{}", description='JSON {"page number": "reason"}'),
    pages: str | None = Form(
        None,
        description=(
            "JSON list of the page numbers to read, e.g. [2, 5]; leave out to read every page. "
            "The other pages are neither read nor in the output, the pages read keep their numbers "
            "and `pageCount` stays the document's. Every forced page must be among them."
        ),
    ),
    sha512: str | None = Form(None),
    paradata: bool = Form(False, description="return {docproc, paradata} instead of the output alone"),
) -> Response:
    try:
        forced = {int(k): str(v) for k, v in json.loads(forced_pages).items()}
    except (ValueError, AttributeError) as exc:
        return _error(400, "invalid_forced_pages", str(exc))
    try:
        selected = _pages(pages)
    except ValueError as exc:
        return _error(400, "invalid_pages", str(exc))

    try:
        # The pipeline is synchronous (PDFium, blocking HTTP): it runs in a thread so the service
        # keeps answering /health and /info. Concurrent conversions are limited by the slot counter;
        # the file is read into memory only once a slot is free (until then it stays in a temporary file).
        async with _slot():
            data = await _read_limited(file)
            if data is None:
                return _error(413, "payload_too_large", f"file is larger than {MAX_UPLOAD_MB} MB")
            document = DocumentInput(
                data=data,
                filename=file.filename or "document",
                mime_type=file.content_type,
                sha512=sha512,
                forced_pages=forced,
                pages=selected,
            )
            del data
            output, para = await run_in_threadpool(get_pipeline().run_with_paradata, document)
        if paradata:
            # docproc as canonical bytes so the SHA-512 fingerprint in the paradata matches
            body = b'{"docproc":' + canonical_json(output) + b',"paradata":' + canonical_json(para) + b"}"
        else:
            body = canonical_json(output)
        return Response(body, media_type="application/json")
    except _Busy:
        response = _error(429, "busy", f"all {MAX_CONCURRENT} conversion slots are in use")
        response.headers["Retry-After"] = str(RETRY_AFTER_S)
        return response
    except InputError as exc:
        return _error(422, exc.reason, exc.detail)
    except DependencyError as exc:
        return _error(503, "service_unavailable", str(exc))
    except PipelineError as exc:
        status = {"invalid_forced_pages": 400, "invalid_pages": 400, "invalid_output": 500}.get(exc.reason, 422)
        return _error(status, exc.reason, exc.detail, exc.pages)
