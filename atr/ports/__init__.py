"""Pipeline ports: fixed interfaces implemented by adapters.

The pipeline (`atr.pipeline`) calls only these protocols. A concrete tool or model
is an adapter in `atr.adapters`, selected by configuration. A new model = a new adapter
and a change to `config/pipeline.yaml`; the pipeline flow does not change.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from atr.ports.types import (
    Block,
    ComponentInfo,
    DocumentInput,
    DocumentResult,
    LayoutBlock,
    PageClass,
    PageGeometry,
    PageImage,
    RecognizedContent,
    RouteDecision,
    TextLayer,
    TextLayerJudgement,
)


@runtime_checkable
class Component(Protocol):
    """Every adapter can describe itself for the paradata."""

    def info(self) -> ComponentInfo: ...


class OpenedDocument(Protocol):
    """An open document returned by PageSource. Closed after the run."""

    @property
    def pages(self) -> list[PageGeometry]: ...

    def close(self) -> None: ...


class PageSource(Component, Protocol):
    """File → pages with geometry."""

    def open(self, document: DocumentInput) -> OpenedDocument: ...


class PageRenderer(Component, Protocol):
    """Page → image at the given DPI."""

    def render(self, doc: OpenedDocument, page: int, dpi: float) -> PageImage: ...


class TextLayerReader(Component, Protocol):
    """Page → text layer lines and words with positions (empty if there is no layer)."""

    def read(self, doc: OpenedDocument, page: int) -> TextLayer: ...


class TextLayerJudge(Component, Protocol):
    """Page text layer → verdict on whether it is usable."""

    def judge(self, layer: TextLayer, geometry: PageGeometry) -> TextLayerJudgement: ...


class PageClassifier(Component, Protocol):
    """Page image → category (optional hint, not routing)."""

    def classify(self, image: PageImage) -> PageClass: ...


class Router(Component, Protocol):
    """Decides the route of a page."""

    def decide(
        self,
        geometry: PageGeometry,
        judgement: TextLayerJudgement,
        forced_reason: str | None,
        page_class: PageClass | None,
    ) -> RouteDecision: ...


class LayoutDetector(Component, Protocol):
    """Page image → blocks in points of the displayed page."""

    def detect(self, image: PageImage, geometry: PageGeometry) -> list[LayoutBlock]: ...


class LayoutRefiner(Component, Protocol):
    """Generic refinement of block geometry (overlaps, nested duplicates). Optional."""

    def refine(self, blocks: list[LayoutBlock], geometry: PageGeometry) -> list[LayoutBlock]: ...


class ReadingOrder(Component, Protocol):
    """Sorts blocks into reading order and fills in `order`. Optional; without it the layout order applies."""

    def order(self, blocks: list[LayoutBlock], geometry: PageGeometry) -> list[LayoutBlock]: ...


class BlockRecognizer(Component, Protocol):
    """Block crop → recognized content."""

    def recognize(self, crop: PageImage, block: LayoutBlock) -> RecognizedContent: ...


class TextAssigner(Component, Protocol):
    """Text layer words + layout blocks → blocks with text and measured lines."""

    def assign(self, layer: TextLayer, blocks: list[LayoutBlock]) -> list[Block]: ...


class LanguageDetector(Component, Protocol):
    """Text → language (ISO 639-1) and confidence, or None."""

    def detect(self, text: str) -> tuple[str, float] | None: ...


class Assembler(Component, Protocol):
    """Document result → `atr/docproc-json` output (a dict ready for serialization)."""

    def assemble(self, result: DocumentResult) -> dict: ...


__all__ = [
    "Assembler",
    "BlockRecognizer",
    "Component",
    "LanguageDetector",
    "LayoutDetector",
    "LayoutRefiner",
    "OpenedDocument",
    "PageClassifier",
    "PageRenderer",
    "PageSource",
    "ReadingOrder",
    "Router",
    "TextAssigner",
    "TextLayerJudge",
    "TextLayerReader",
]
