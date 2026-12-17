# aiscr-atr

Open ATR service for the ATRIUM project: turns any document (born-digital PDF, scan,
mixed PDF, image) into `atr/docproc-json` as agreed in the contract
[aiscr-docs-pipeline#17](https://github.com/ARUP-CAS/aiscr-docs-pipeline/issues/17).
The assignment is [aiscr-atr#2](https://github.com/ARUP-CAS/aiscr-atr/issues/2); architecture
and status are in [`docs/PLAN.md`](docs/PLAN.md).

## How it fits together

The pipeline (`atr/pipeline/`) knows only **ports** (`atr/ports/`): fixed interfaces for reading
pages, the text layer, routing, layout, block recognition and more. Concrete tools are
**adapters** (`atr/adapters/<port>/`), selected in [`config/pipeline.yaml`](config/pipeline.yaml).
Each model runs in its own container (`models/`) behind the interface in
[`docs/model-services.md`](docs/model-services.md).

Swapping a model or library = a new adapter or container + a configuration change.
The pipeline flow does not change.

## Development

Dependencies are pinned exactly (including transitive ones, with hashes) in `uv.lock`;
`pyproject.toml` only declares compatible ranges. CI and the image install from the lock.

```bash
uv sync --frozen --extra dev          # creates .venv from uv.lock
uv run pytest -q
uv run ruff check atr samples scripts training models
uv run python scripts/export_openapi.py --check
uv lock --upgrade                     # deliberate dependency update, in its own PR
```

Tests use the `fake` adapters and need neither PDFs nor a GPU.

## Running

```bash
docker compose up atr-api layout           # service on http://localhost:8080 + layout on CPU
docker compose --profile gpu up            # + PaddleOCR-VL behind vLLM (NVIDIA; VLLM_IMAGE in .env)
# AMD/Intel through llama.cpp (Vulkan), native Docker engine only:
scripts/fetch-gguf.sh
OCR_TEXT_URL=http://ocr-text-vulkan:8000/v1 docker compose --profile vulkan up
```

Release images are built from tags `vX.Y.Z` by [`.github/workflows/images.yml`](.github/workflows/images.yml)
(`ghcr.io/arup-cas/aiscr-atr:<version>` and `ghcr.io/arup-cas/aiscr-atr-layout-ppdoclayoutv3:<version>-onnx`;
Docker Hub as well once configured); compose picks the version from `ATR_TAG`.

## Interface

[`docs/openapi.json`](docs/openapi.json):

- `POST /convert`: multipart `file`; optional `forced_pages` as JSON `{"page number": "reason"}`
  (pages digital-convert marked for ATR), `pages` as a JSON list of the page numbers to read
  (the others are neither read nor in the output; the pages read keep their numbers, `pageCount`
  stays the document's, and every forced page must be one of them), `sha512` of the original,
  `paradata=true` (returns `{docproc, paradata}`).
- `GET /info`: service version, contract (`atr/docproc-json`, version), `openapi_sha256`,
  `limits` and components with versions and licences.
- `GET /health`.

Errors are `{"status", "reason", "detail"}` (+ `pages` where relevant): 400 invalid request
(`invalid_forced_pages`, `invalid_pages`), 413 file too large, 422 unreadable input or permanent
processing failure (`all_engines_failed`, `layout_rejected`, `forced_page_empty`: a forced page on
which the layout found nothing; retrying does not help), 429 `busy` with `Retry-After` (all
conversion slots in use), 503 a model service is temporarily unavailable (retry), 500 invalid output.

Limits come from the environment (`ATR_MAX_UPLOAD_MB`, `ATR_MAX_CONCURRENT`, `ATR_RETRY_AFTER_S`)
and from `config/pipeline.yaml` (`max_page_pixels`, `render_dpi`, `recognize_concurrency`) and are
reported in `/info`. A limit that changed the result (e.g. a large page rendered at lower DPI)
is listed in the paradata as `limits_applied`.

## Output

`atr/docproc-json` version 1.1 is the docproc 1.1 draft of aiscr-docs-pipeline#21 (at `7ce06fc`,
vendored verbatim in [`atr/schema/docproc.schema.json`](atr/schema/docproc.schema.json)): the docproc
field names and block vocabulary (`id`, `type`, `bbox`, `readingOrder`, `content`, `cellGrid`,
`parentBlockId`/`captionBlockId`, `readingOrderRole`, …), `pageCount`, every page read in
`metadata.routing.pages[]`, `lines[]` with `bboxPrecision`, `pixelRatio` and `handwriting`.
The routing says whose page is stored: every page ATR read is `atr`, a page without content `empty`
(text layer verdict `blank`); `forced` and `forced_reason` say whether the caller asked for the page,
and `reason` keeps ATR's own route (`digital`, `ocr`, `empty`) and why. So the pipeline can store
the output as it is. No run data and no `imageRef` in the output: the page classifier's answer, the
page selection and the limits applied are in the paradata. Every box lies on the displayed page:
the writer clips it there (1.1 has no negative coordinate), and a box with nothing left on the page
declares `bboxPrecision: absent` and keeps its text. Every output is validated against the
schema before it is returned; the normative schema will live in aiscr-docs-pipeline (#17).
Paradata follow the RO-Crate Process Run Crate.

## Licence

The code is MIT licensed. Models have their own licences, see [`models/README.md`](models/README.md);
only openly licensed models (MIT, Apache-2.0, BSD) are used.
