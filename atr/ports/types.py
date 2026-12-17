"""Data types passed between the pipeline ports.

Coordinates: all positions are in points (1/72 inch × UserUnit) on the displayed
page, i.e. in the CropBox after applying /Rotate, with the origin at the top left
(definition from aiscr-docs-pipeline#17, item 10). Adapters that work in pixels
or in another frame convert to this frame themselves; the pipeline knows no other frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


@dataclass(frozen=True)
class BBox:
    """Rectangle in points on the displayed page, origin at the top left."""

    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError(f"invalid bbox: {self}")

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return self.width * self.height

    def intersection(self, other: BBox) -> float:
        w = min(self.x1, other.x1) - max(self.x0, other.x0)
        h = min(self.y1, other.y1) - max(self.y0, other.y0)
        return w * h if w > 0 and h > 0 else 0.0


# --- Input ----------------------------------------------------------------


@dataclass(frozen=True)
class DocumentInput:
    """The document as passed in by the orchestration."""

    data: bytes
    filename: str
    mime_type: str | None = None
    sha512: str | None = None
    # Page numbers (from 1) that digital-convert flagged for ATR, with the reason.
    forced_pages: dict[int, str] = field(default_factory=dict)
    # Page numbers (from 1) to read; None reads every page. The others are neither read nor in the
    # output, and the pages read keep their numbers in the original (aiscr-docs-pipeline#22, Q1).
    pages: tuple[int, ...] | None = None


# --- Pages ----------------------------------------------------------------


@dataclass(frozen=True)
class PageGeometry:
    """Geometry of the original page, the single source of coordinates for the whole pipeline."""

    number: int  # from 1
    width: float  # points, displayed page (after /Rotate)
    height: float
    rotation: int  # /Rotate in degrees clockwise: 0, 90, 180, 270
    user_unit: float = 1.0
    # Size of the original in pixels, if the input is an image.
    source_pixels: tuple[int, int] | None = None


@dataclass(frozen=True)
class PageImage:
    """A rendered page."""

    page: int
    dpi: float
    width_px: int
    height_px: int
    png: bytes

    @property
    def px_to_pt(self) -> float:
        return 72.0 / self.dpi


# --- Text layer -----------------------------------------------------------


@dataclass(frozen=True)
class Word:
    text: str
    bbox: BBox


@dataclass(frozen=True)
class Line:
    text: str
    bbox: BBox
    words: tuple[Word, ...] = ()


@dataclass(frozen=True)
class TextLayer:
    page: int
    lines: tuple[Line, ...]
    # Characters the reader could not convert to Unicode (broken font mapping).
    unmapped_chars: int = 0
    # Characters with invisible rendering (PDF mode 3): typically an OCR layer under a scan.
    invisible_chars: int = 0
    # Share of the page area covered by raster images (0–1).
    image_coverage: float = 0.0

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)

    @property
    def words(self) -> tuple[Word, ...]:
        return tuple(w for line in self.lines for w in line.words)


class TextLayerVerdict(StrEnum):
    """Text layer verdict (contract #17, item 13)."""

    DIGITAL = "digital"  # usable
    GARBLED = "garbled"  # broken (unreadable characters, wrong mapping)
    OCR = "ocr"  # older OCR layer, not trusted
    NONE = "none"  # none
    BLANK = "blank"  # page without content


@dataclass(frozen=True)
class TextLayerJudgement:
    verdict: TextLayerVerdict
    reason: str
    score: float | None = None


# --- Classification and routing -------------------------------------------


@dataclass(frozen=True)
class PageClass:
    label: str
    confidence: float


class Route(StrEnum):
    DIGITAL = "digital"  # text from the text layer
    OCR = "ocr"  # text from block recognition
    FORCED = "forced"  # recognition forced by the caller
    EMPTY = "empty"  # empty page


@dataclass(frozen=True)
class RouteDecision:
    page: int
    route: Route
    reason: str


# --- Layout and blocks ----------------------------------------------------


class BlockType(StrEnum):
    """Block types to which layout adapters map the classes of their models."""

    TEXT = "text"
    TITLE = "title"
    HEADING = "heading"
    LIST_ITEM = "list_item"
    TABLE = "table"
    FIGURE = "figure"
    CAPTION = "caption"
    FORMULA = "formula"
    HEADER = "header"
    FOOTER = "footer"
    FOOTNOTE = "footnote"
    HANDWRITING = "handwriting"
    OTHER = "other"


# Block types that carry no text from the text layer and do not share area with others:
# pictures and handwriting (for now handwriting is only marked, not read).
NON_TEXT_TYPES = frozenset({BlockType.FIGURE, BlockType.HANDWRITING})


class PositionAccuracy(StrEnum):
    """Line position accuracy (contract #17, item 13)."""

    MEASURED = "measured"
    DERIVED = "derived"
    ABSENT = "absent"


@dataclass(frozen=True)
class LayoutBlock:
    """A block from layout detection, still without text."""

    type: BlockType
    bbox: BBox
    confidence: float
    order: int | None = None  # reading order, if the model provides it
    source_label: str | None = None  # original model class


@dataclass(frozen=True)
class BlockLine:
    text: str
    bbox: BBox | None
    accuracy: PositionAccuracy


@dataclass(frozen=True)
class RecognizedContent:
    """Recognition result for a single block."""

    text: str
    format: str = "text"  # text | html | markdown | latex
    confidence: float | None = None


@dataclass
class Block:
    """Output block: layout + text from the text layer or from recognition."""

    type: BlockType
    bbox: BBox
    confidence: float
    order: int
    text: str = ""
    format: str = "text"
    lines: list[BlockLine] = field(default_factory=list)
    language: str | None = None
    text_source: Route | None = None
    source_engine: str | None = None  # opaque label of the stage that produced the content


@dataclass
class PageResult:
    geometry: PageGeometry
    decision: RouteDecision
    judgement: TextLayerJudgement | None = None
    page_class: PageClass | None = None
    blocks: list[Block] = field(default_factory=list)
    language: str | None = None
    render_dpi: float | None = None


@dataclass
class DocumentResult:
    document: DocumentInput
    pages: list[PageResult]
    components: list[ComponentInfo]
    started_at: str | None = None  # ISO 8601, UTC; for the paradata
    finished_at: str | None = None
    # Limits that changed the result, e.g. {"limit": "max_page_pixels", "pages": [3]} (aiscr-docs-pipeline#1, item 8).
    limits_applied: list[dict] = field(default_factory=list)
    # Pages of the original; `pages` holds only those read when the caller selected some.
    page_count: int | None = None


# --- Component description for the paradata -------------------------------


@dataclass(frozen=True)
class ComponentInfo:
    port: str
    name: str
    version: str
    params: dict[str, object] = field(default_factory=dict)
    licence: str | None = None
