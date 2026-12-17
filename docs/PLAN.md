# Open ATR service: architecture and status

Status as of 8 December 2026. Assignment: [aiscr-atr#2](https://github.com/ARUP-CAS/aiscr-atr/issues/2),
output contract: [aiscr-docs-pipeline#17](https://github.com/ARUP-CAS/aiscr-docs-pipeline/issues/17).

## 1. Goals and principles

- **One input, one output.** Any document (born-digital PDF, scan, mixed PDF, image) goes through the same interface and returns `atr/docproc-json`.
- **Replaceable components.** Every part has a fixed interface (port) and at least one implementation (adapter). Replacing an implementation is a configuration change, not a change of the pipeline code.
- **Every part on its own.** A component has its own tests; the pipeline only joins them.
- **Open tools only.** Code and weights under MIT, Apache-2.0 or BSD. Nothing is taken from proprietary solutions.
- **No document-specific rules.** What a model cannot do is solved by a better model, not by hand-written detection.

## 2. Pipeline

```mermaid
flowchart TD
    A[Input: document + forced pages] --> B[Pages: size, CropBox, rotation]
    B --> C[Text layer reader]
    C --> D[Text layer verdict]
    D --> G{Page routing}
    G -->|empty| M
    G -->|digital / ocr / forced| E[Page rendering]
    E --> H[Layout → overlap refinement → reading order]
    H -->|digital| I[Text from the text layer into blocks]
    I -->|layer covers too few blocks| J
    H -->|ocr / forced| J[Block recognition by type]
    I --> K[Block and document language]
    J --> K
    K --> M[Assembler: docproc JSON, routing of every page]
    M --> N[Schema validation, paradata]
```

Layout runs with the same model on text and scanned pages. Only the source of the block text
differs: the text layer, or recognition.

## 3. Ports and adapters

The pipeline (`atr/pipeline`) knows only the ports (`atr/ports`). An adapter registers under
a name and is selected in `config/pipeline.yaml`.

| Port                         | Request → response                                                                                                           | Adapters                   | Runs in         |
|------------------------------|------------------------------------------------------------------------------------------------------------------------------|----------------------------|-----------------|
| `page_source`                | file → pages with size (CropBox, `/Rotate`, `UserUnit`; images with EXIF orientation and DPI)                                | `pdfium`                   | process         |
| `renderer`                   | page, DPI → image                                                                                                            | `pdfium`                   | process         |
| `text_layer`                 | page → words and lines with position and text direction, invisible text, image coverage                                      | `pdfium`                   | process         |
| `text_layer_judge`           | text layer → `digital`, `garbled`, `ocr`, `none`, `blank`                                                                    | `rules`                    | process         |
| `router`                     | verdict, forced pages → route `digital`, `ocr`, `forced`, `empty` with a reason (the assembler writes it as docproc 1.1, §4) | `rules`                    | process         |
| `layout`                     | page image → blocks (type, position, confidence, order)                                                                      | `http`                     | model container |
| `layout_refiner` (optional)  | blocks → blocks without nested duplicates and overlaps                                                                       | `overlaps`                 | process         |
| `reading_order` (optional)   | blocks → reading order                                                                                                       | `model`, `xycut`           | process         |
| `text_assigner`              | text-layer words + blocks → block text and measured lines                                                                    | `overlap`                  | process         |
| recognizers (`recognizers`)  | block crop → text, table (HTML/OTSL), formula (LaTeX)                                                                        | `openai` (vLLM, llama.cpp) | model container |
| `language` (optional)        | text → language                                                                                                              | `lingua`                   | process         |
| `page_classifier` (optional) | page image → category                                                                                                        | none yet                   | –               |
| `assembler`                  | pages, blocks, routes → `atr/docproc-json`                                                                                   | `docproc`                  | process         |

Every port has a `fake` adapter for tests and development without PDFs or a GPU.

The recognizer is chosen by block type (the `recognize` table in the configuration). A type
without a recognizer appears in the output only with its type and position: figures (`figure`)
and handwriting (`handwriting`), which no model reads reliably yet.

Model container interface: [`model-services.md`](model-services.md). Service interface:
[`openapi.json`](openapi.json).

## 4. Output contract `atr/docproc-json` 1.1

The docproc 1.1 draft (aiscr-docs-pipeline#21 at `7ce06fc`, vendored verbatim, its SHA-256
pinned by `test_contract.py`), which ÚFAL's ocr-postprocess reads and the pipeline stores as it is.
Schema: [`atr/schema/docproc.schema.json`](../atr/schema/docproc.schema.json).

| Area               | What ATR emits                                                                                                                                                                                                                                                                                                                                                                                    |
|--------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| document           | `version` (`1.1`), `pageCount` (the original's, also when only some pages were read), `documentLanguage`, `metadata.routing.pages[]` with every page read: `route` `atr` or `empty` (whose page is stored), `text_layer_verdict` (`blank` exactly on an empty page), `forced`, `forced_reason` on a forced page, `reason` with ATR's own route (`digital: …`, `ocr: …`, `empty: …`) on the others |
| page               | `pageNumber`, `width`, `height` (points on the displayed page), `coordinateUnit` `pt`, `rotation`, `renderDpi`, `pixelRatio` (image input), `language`; every block and line box clipped to the page by the assembler, whatever adapter made it (a box with nothing on the page: `bboxPrecision: absent`)                                                                                         |
| block              | `id` (`p{page}-b{n}`), `type`, `bbox`, `readingOrder`, `confidence`, `sourceEngine`, `content`, `language`, `lines[]` with `bboxPrecision` (`measured` from the text layer, `derived` from recognition, `absent` without a box)                                                                                                                                                                   |
| tables             | `content` as HTML and `cellGrid` (from the recognizer's HTML or OTSL; on born-digital pages only text, no `cellGrid`)                                                                                                                                                                                                                                                                             |
| relations          | caption ↔ figure/table: `parentBlockId` + `readingOrderRole: caption` on the caption, `captionBlockId` on the target; footnotes `readingOrderRole: footnote`                                                                                                                                                                                                                                      |
| headings, formulas | `level` 1 with `level_source: default` (the layout model does not give depth); `format: latex`                                                                                                                                                                                                                                                                                                    |
| not emitted        | `continuedFrom`/`continuedTo` (the layout model does not mark continuation across pages), `parent`/`children`, `metadata.readingOrderExtensions`, `crossPageClusters`, `flags`, `imageRef`/`imageData`, run data (`pipeline`, `processedAt`, `sourceFile`, `sourceHash`, `warnings`, the page classifier's label and confidence, the page selection: paradata only)                               |

Block types: `text`, `title`, `heading`, `list_item`, `table`, `figure`, `caption`, `formula`,
`header`, `footer`, `footnote`, `handwriting` (only with ArchaeoDocLayout), `other`.

## 5. Repository layout

```
aiscr-atr/
├── docker-compose.yml          # atr-api + layout; OCR in profiles gpu, alt, vulkan, vulkan-alt
├── config/pipeline.yaml        # adapter on every port, block type → recognizer
├── uv.lock                     # exact dependency versions for CI and the image
├── atr/                        # service (CPU)
│   ├── api/                    # /convert, /info, /health
│   ├── pipeline/               # pipeline flow; knows only ports
│   ├── ports/                  # interfaces, data types, errors
│   ├── adapters/               # one folder per port (pdfium shares the document, hence one folder)
│   ├── schema/                 # atr/docproc-json schema (draft until #17 is normative)
│   ├── paradata.py, validation.py, tables.py, render_utils.py
│   └── tests/
├── models/layout-ppdoclayoutv3/  # layout service (ONNX Runtime on CPU, PyTorch for GPU)
├── training/layout/            # dataset and fine-tuning of the layout model (ArchaeoDocLayout)
├── scripts/                    # evaluation, OpenAPI export, GGUF download
├── samples/                    # generator of the synthetic test set
├── .github/workflows/          # ci.yml (tests), images.yml (release images)
└── docs/
```

## 6. Docker compose

| Service                             | Content                                        | When                            |
|-------------------------------------|------------------------------------------------|---------------------------------|
| `atr-api`                           | pipeline and in-process adapters               | always                          |
| `layout`                            | PP-DocLayoutV3, ONNX Runtime on CPU            | always                          |
| `ocr-text`                          | PaddleOCR-VL-1.6 behind vLLM (NVIDIA)          | profile `gpu`                   |
| `ocr-alt`                           | GLM-OCR behind vLLM (NVIDIA)                   | profile `alt`                   |
| `ocr-text-vulkan`, `ocr-alt-vulkan` | the same models through llama.cpp (AMD, Intel) | profiles `vulkan`, `vulkan-alt` |

Service addresses can be changed with environment variables (`LAYOUT_URL`, `OCR_TEXT_URL`, `OCR_ALT_URL`),
the image version with `ATR_TAG`.

## 7. Status

### Done and verified

- Reading PDFs and images, coordinates on the displayed page (tests on rotated and cropped pages, `UserUnit`).
- Word and line order on text-layer pages turned 90°, 180° and 270°: words along the line's direction, lines across it ([ufal/atrium-project#84](https://github.com/ufal/atrium-project/issues/84)).
- Text layer verdict including an older OCR layer and poor text; an incomplete layer goes to OCR.
- Layout with PP-DocLayoutV3 (ONNX, about 0.6 s per page on CPU), overlap refinement, reading order.
- Block recognition by type through llama.cpp on AMD (PaddleOCR-VL-1.6, GLM-OCR).
- Block and document language, paradata (RO-Crate Process Run Crate), output validation.
- Output contract 1.1 aligned with docproc v1 (review of PR #5): block ids, `cellGrid`, caption links, docproc names.
- The output validates against the docproc 1.1 draft at `7ce06fc` (aiscr-docs-pipeline#21, #22): routes `atr`/`empty`, `forced`, `bboxPrecision`, so it is stored as it is; `pages` reads only the pages asked for.
- Error model: 400, 413, 422 (permanent failure), 429 `busy` with `Retry-After`, 503 (temporary), 500 (invalid output); limits in `/info`, `limits_applied` in paradata, `openapi_sha256` in `/info`.
- Exact dependency versions (`uv.lock`, base images pinned by digest, hash-pinned layout runtime).
- Fine-tuned layout with a `handwriting` class: [`aiscr/ArchaeoDocLayout`](https://huggingface.co/aiscr/ArchaeoDocLayout)
  (private for now), method and results in [`training/layout/README.md`](../training/layout/README.md).

### Not verified

- OCR behind vLLM on NVIDIA (profiles `gpu`, `alt`) and the pinned vLLM image (`VLLM_IMAGE`).
- Table output of PaddleOCR-VL behind vLLM: the parser accepts both HTML and OTSL; which one the served model returns is to be checked on real tables.
- Text layer verdict thresholds on genuinely damaged PDFs from AMČR (set from synthetic samples and 498 pages of internal PDFs).
- The release image workflow (`images.yml`) – runs for the first time with the first tag.

### Waiting for data or decisions

| What                                                                                             | Waiting for                                                                                                                                                                                            |
|--------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| normative output schema                                                                          | [aiscr-docs-pipeline#17](https://github.com/ARUP-CAS/aiscr-docs-pipeline/issues/17); the repository holds the 1.1 draft of [#21](https://github.com/ARUP-CAS/aiscr-docs-pipeline/pull/21) at `7ce06fc` |
| choice of OCR model (PaddleOCR-VL, GLM-OCR)                                                      | pages with a verified transcription ([aiscr-management#157](https://github.com/ARUP-CAS/aiscr-management/issues/157)); the AMČR sample has region annotations only                                     |
| CER/WER and comparison with PCSS ([aiscr-atr#3](https://github.com/ARUP-CAS/aiscr-atr/issues/3)) | the same reference sample and the comparison set [aiscr-docs-pipeline#20](https://github.com/ARUP-CAS/aiscr-docs-pipeline/issues/20)                                                                   |
| reading order evaluation (`model` vs `xycut`)                                                    | annotations with truly ordered regions                                                                                                                                                                 |
| reading handwriting                                                                              | a model that reads it; for now it is only marked                                                                                                                                                       |
| ArchaeoDocLayout in the default compose                                                          | publishing the model repository                                                                                                                                                                        |
| page classification (`ufal/vit-historical-page` from ATRIUM)                                     | container and adapter; the port is ready                                                                                                                                                               |
| office formats (DOCX, ODT)                                                                       | decision whether ATR should take them (today digital-convert does, [aiscr-docs-pipeline#12](https://github.com/ARUP-CAS/aiscr-docs-pipeline/issues/12))                                                |
| agreement with digital-convert (ÚFAL)                                                            | both tools emit the same `atr/docproc-json`; comparison in [aiscr-docs-pipeline#20](https://github.com/ARUP-CAS/aiscr-docs-pipeline/issues/20)                                                         |

## 8. Measurements

- **Layout on 100 annotated AMČR pages** (`scripts/eval_layout_segmonto.py`): the original
  PP-DocLayoutV3 covers 90 % of regions; mainly handwritten additions (33 %) and headers/footers (34 %) are missing.
  ArchaeoDocLayout on 38 pages outside training: 99 %, handwritten additions 81 %, headers/footers 100 %.
- **Reading order** (`scripts/eval_reading_order.py`): the region order in the annotations matches position
  only at τ = 0.55; annotators did not order them, so the measurement says nothing.
- **OCR**: both models compared on individual pages only; PaddleOCR-VL keeps Czech diacritics
  in typescript better, neither reads short handwritten notes well.

## 9. Background for the chosen approach

- **xberg 1.3.9** (trial): page routing and positioned text work; it returns no layout regions,
  PP-DocLayout-V3 cannot be selected and coordinates are not uniform. Hence own components.
- **Survey of existing solutions** (11/2026): none meets everything. Closest are PaddleOCR-VL-1.6
  (Apache-2.0; layout and block-level recognition, no text layer) and Docling (MIT; text
  layer and layout, no block-level recognition through a VLM).
- **Language detection**: lingua-py (Apache-2.0) instead of fastText, whose current language
  identification model is licensed for non-commercial use only. For the same reason LayoutReader is not used for reading order.
- **Layout training**: the official PaddleX route does not run on AMD or ARM, hence own
  training in PyTorch on top of the transformers implementation.
