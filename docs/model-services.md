# Model container interface

Every model runs in its own container (`models/<name>/`). The main service talks
to it only through this interface, so a model can be replaced without changing the pipeline.

## Common minimum

| Endpoint | Response |
|---|---|
| `GET /health` | `{"status": "ok"}` once the model is loaded |
| `GET /info` | `{"model": "...", "version": "...", "licence": "...", "labels": [...]}` |
| `POST /predict` | depends on the service type, see below |

## Layout (`layout`)

Request:

```json
{"image_png_base64": "..."}
```

Response: blocks in image pixels, origin top left. The conversion to points is done by
the adapter `atr/adapters/layout/http.py`.

```json
{
  "blocks": [
    {"label": "text", "bbox_px": [120, 80, 900, 300], "confidence": 0.97, "order": 0, "polygon_px": null}
  ]
}
```

`order` is the reading order if the model provides it (PP-DocLayoutV3 does), otherwise `null`.
`polygon_px` is the block outline if the service returns it (the PyTorch variant does, ONNX does not); the pipeline does not use it.
A 4xx error means the service rejected the input (the pipeline reports it as a permanent failure, 422),
5xx and 429 mean temporary unavailability (503).
Model classes are mapped to block types in `config/pipeline.yaml` (`label_map`).

## Page classification (planned)

Neither the service nor the adapter exists yet; the `page_classifier` port is ready. Intended interface:
the request is the same as for layout, the response

```json
{"label": "text", "confidence": 0.93, "top": [{"label": "text", "confidence": 0.93}]}
```

## Block recognition (`ocr-*`)

Models behind vLLM or SGLang with an OpenAI-compatible interface
(`POST /v1/chat/completions`); llama.cpp speaks the same. They have no own `/predict`; the adapter
`atr/adapters/recognizer/openai.py` sends the block crop as an image together with the task
prompt (`OCR:`, `Table Recognition:`, …) from the configuration. Tables may come back as HTML
or as OTSL tokens (`<fcel>`, `<nl>`, …); `atr/tables.py` turns both into `cellGrid` and HTML.
