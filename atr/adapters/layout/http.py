"""Client for the layout model container (protocol in docs/model-services.md)."""

from __future__ import annotations

import base64
import time

import httpx

from atr.ports.errors import classify_http_error
from atr.ports.types import (
    BBox,
    BlockType,
    ComponentInfo,
    LayoutBlock,
    PageGeometry,
    PageImage,
)
from atr.registry import register

INFO_TTL_S = 60.0


@register("layout", "http")
class HttpLayoutDetector:
    """Sends the page image to `POST {url}/predict`, receives blocks in image pixels
    and converts them to points of the displayed page. Maps model classes to
    `BlockType` using `label_map` (the default map is provided by the service in `/info`)."""

    def __init__(
        self,
        url: str,
        label_map: dict[str, str] | None = None,
        min_confidence: float = 0.3,
        timeout_s: float = 60.0,
    ) -> None:
        self.url = url.rstrip("/")
        self.label_map = {k: BlockType(v) for k, v in (label_map or {}).items()}
        self.min_confidence = min_confidence
        self.client = httpx.Client(timeout=timeout_s)
        self._info: dict | None = None
        self._info_at = 0.0

    def detect(self, image: PageImage, geometry: PageGeometry) -> list[LayoutBlock]:
        try:
            resp = self.client.post(
                f"{self.url}/predict",
                json={"image_png_base64": base64.b64encode(image.png).decode("ascii")},
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise classify_http_error("layout", self.url, exc) from exc
        k = image.px_to_pt
        blocks = []
        for item in resp.json()["blocks"]:
            if item["confidence"] < self.min_confidence:
                continue
            x0, y0, x1, y1 = item["bbox_px"]
            label = item["label"]
            # The image is rounded to whole pixels, so a block at the edge may exceed the page
            # by a fraction of a point: clip to the page, drop degenerate blocks.
            bx0, by0 = max(0.0, x0 * k), max(0.0, y0 * k)
            bx1, by1 = min(geometry.width, x1 * k), min(geometry.height, y1 * k)
            if bx1 <= bx0 or by1 <= by0:
                continue
            blocks.append(
                LayoutBlock(
                    type=self.label_map.get(label, BlockType.OTHER),
                    bbox=BBox(bx0, by0, bx1, by1),
                    confidence=float(item["confidence"]),
                    order=item.get("order"),
                    source_label=label,
                )
            )
        return blocks

    def info(self) -> ComponentInfo:
        # Refresh the model description: after the layout container is replaced, paradata must report the new model.
        if self._info is None or time.monotonic() - self._info_at > INFO_TTL_S:
            try:
                resp = self.client.get(f"{self.url}/info", timeout=5.0)
                resp.raise_for_status()
                self._info = resp.json()
                self._info_at = time.monotonic()
            except (httpx.HTTPError, ValueError):
                # An unavailable service must not break /info; it is retried next time.
                return ComponentInfo("layout", "unreachable", "unknown", {"url": self.url})
        return ComponentInfo(
            "layout",
            self._info.get("model", "unknown"),
            self._info.get("version", "unknown"),
            {"url": self.url, "min_confidence": self.min_confidence},
            self._info.get("licence"),
        )
