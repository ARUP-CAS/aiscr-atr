"""Block recognizer behind an OpenAI-compatible API (vLLM, SGLang)."""

from __future__ import annotations

import base64

import httpx

from atr.ports.errors import ProcessingError, classify_http_error
from atr.ports.types import ComponentInfo, LayoutBlock, PageImage, RecognizedContent
from atr.registry import register


@register("recognizer", "openai")
class OpenAIBlockRecognizer:
    """Sends the block crop with a prompt and returns the text.

    `prompt` is the model instruction for the given task type, e.g. "OCR:" or
    "Table Recognition:" (PaddleOCR-VL), "Text Recognition:" (GLM-OCR).
    One recognizer = one task; the block type → recognizer table is in the
    pipeline configuration.
    """

    def __init__(
        self,
        url: str,
        model: str,
        prompt: str,
        output_format: str = "text",
        max_tokens: int = 4096,
        timeout_s: float = 120.0,
        licence: str | None = None,
        api_key: str = "EMPTY",
    ) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.prompt = prompt
        self.output_format = output_format
        self.max_tokens = max_tokens
        self.licence = licence
        self.client = httpx.Client(timeout=timeout_s, headers={"Authorization": f"Bearer {api_key}"})

    def recognize(self, crop: PageImage, block: LayoutBlock) -> RecognizedContent:
        image_url = "data:image/png;base64," + base64.b64encode(crop.png).decode("ascii")
        # Output cut off by the token limit is not a complete result. Retry once with
        # double the limit (dense table); if that is still not enough, the block fails.
        finish = None
        for max_tokens in (self.max_tokens, self.max_tokens * 2):
            try:
                resp = self._post(image_url, max_tokens)
            except httpx.HTTPError as exc:
                raise classify_http_error("recognizer", f"{self.url} ({self.model})", exc) from exc
            choice = resp.json()["choices"][0]
            finish = choice.get("finish_reason")
            if finish in (None, "stop"):
                text = choice["message"]["content"] or ""
                return RecognizedContent(text=text.strip(), format=self.output_format)
            if finish != "length":
                break
        raise ProcessingError("recognition_incomplete",
                              f"model {self.model} finished with finish_reason={finish!r}")

    def _post(self, image_url: str, max_tokens: int) -> httpx.Response:
        resp = self.client.post(
            f"{self.url}/chat/completions",
            json={
                "model": self.model,
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": image_url}},
                            {"type": "text", "text": self.prompt},
                        ],
                    }
                ],
            },
        )
        resp.raise_for_status()
        return resp

    def info(self) -> ComponentInfo:
        return ComponentInfo(
            "recognizer",
            self.model,
            "served",
            {"url": self.url, "prompt": self.prompt, "output_format": self.output_format},
            self.licence,
        )
