"""Assembler of the `atr/docproc-json` output.

The output is a profile of docproc document schema v1 (field names and block
vocabulary of docproc) agreed in ARUP-CAS/aiscr-docs-pipeline#17: every page of
the original in `metadata.routing.pages[]`, blocks with `id`, type, position,
reading order and content, tables with `cellGrid`, captions linked to their
figure/table, optional `lines[]` with `bbox_precision`. Run data goes to
paradata only. The schema is `atr/schema/docproc.schema.json`.
"""

from __future__ import annotations

from atr import __version__
from atr.ports.types import (
    BBox,
    Block,
    BlockType,
    ComponentInfo,
    DocumentResult,
    PageResult,
    Route,
    TextLayerVerdict,
)
from atr.registry import register
from atr.tables import to_cell_grid, to_html

CONTRACT_VERSION = "1.1"

# Verdicts that mean the page has a text layer at all (docproc `text_layer`).
_HAS_TEXT_LAYER = {TextLayerVerdict.DIGITAL, TextLayerVerdict.GARBLED, TextLayerVerdict.OCR}

# Caption to figure/table link: largest vertical gap and smallest horizontal overlap
# (share of the narrower block) for a caption to belong to a figure or table.
CAPTION_MAX_GAP_PT = 24.0
CAPTION_MIN_OVERLAP = 0.3
_CAPTION_TARGETS = {BlockType.FIGURE, BlockType.TABLE}


def _bbox(b: BBox) -> list[float]:
    return [round(b.x0, 2), round(b.y0, 2), round(b.x1, 2), round(b.y1, 2)]


def block_id(page: int, index: int) -> str:
    return f"p{page}-b{index}"


@register("assembler", "docproc")
class DocprocAssembler:
    def assemble(self, result: DocumentResult) -> dict:
        routing, pages = [], []
        for page in result.pages:
            routing.append(_route(page))
            if page.decision.route is Route.EMPTY:
                continue  # an empty page is only in routing, not in pages[]
            pages.append(_page(page))

        out = {
            "version": CONTRACT_VERSION,
            "pageCount": len(result.pages),
            "metadata": {"routing": {"pages": routing}},
            "pages": pages,
        }
        language = _document_language(result)
        if language:
            out["documentLanguage"] = language
        return out

    def info(self) -> ComponentInfo:
        return ComponentInfo("assembler", "docproc", __version__, {"contract_version": CONTRACT_VERSION})


def _route(page: PageResult) -> dict:
    g, d = page.geometry, page.decision
    entry = {"page": g.number, "route": d.route.value, "reason": d.reason}
    if d.route is Route.FORCED:
        entry["forced_reason"] = d.reason
    if page.judgement is not None:
        entry["text_layer"] = page.judgement.verdict in _HAS_TEXT_LAYER
        entry["text_layer_verdict"] = page.judgement.verdict.value
    if page.page_class is not None:
        entry["classifier_label"] = page.page_class.label
        entry["classifier_confidence"] = round(page.page_class.confidence, 4)
    return entry


def _page(page: PageResult) -> dict:
    g = page.geometry
    out = {
        "pageNumber": g.number,
        "width": round(g.width, 2),
        "height": round(g.height, 2),
        "coordinateUnit": "pt",
        "rotation": g.rotation,
    }
    if page.render_dpi:
        out["renderDpi"] = round(page.render_dpi)
    if g.source_pixels is not None and g.width > 0:
        out["pixelRatio"] = round(g.source_pixels[0] / g.width, 6)
    if page.language:
        out["language"] = page.language

    blocks = sorted(page.blocks, key=lambda b: b.order)
    ids = [block_id(g.number, i) for i in range(len(blocks))]
    out["blocks"] = [_block(b, ids[i], i) for i, b in enumerate(blocks)]
    _link_captions(blocks, out["blocks"])
    return out


def _block(block: Block, bid: str, order: int) -> dict:
    b = {
        "id": bid,
        "type": block.type.value,
        "bbox": _bbox(block.bbox),
        "readingOrder": order,
        "confidence": round(block.confidence, 4),
        "content": block.text,
    }
    if block.source_engine:
        b["sourceEngine"] = block.source_engine
    if block.language:
        b["language"] = block.language
    if block.type is BlockType.HEADING:
        # The layout model does not tell heading depth; docproc marks such a level as `default`.
        b["level"], b["level_source"] = 1, "default"
    if block.type is BlockType.FOOTNOTE:
        b["readingOrderRole"] = "footnote"
    if block.type is BlockType.FORMULA and block.format == "latex":
        b["format"] = "latex"
    if block.type is BlockType.TABLE:
        grid = to_cell_grid(block.text)
        if grid is not None:
            b["cellGrid"] = grid
            if block.format != "html" or "<table" not in block.text.lower():
                b["content"] = to_html(grid)  # OTSL from the recognizer -> HTML in content
    if block.lines:
        b["lines"] = [
            {"text": line.text, "bbox": _bbox(line.bbox) if line.bbox else None,
             "bbox_precision": line.accuracy.value}
            for line in block.lines
        ]
    return b


def _link_captions(blocks: list[Block], out: list[dict]) -> None:
    """Link each caption to the nearest figure/table above or below it on the page."""
    taken: set[int] = set()
    for i, cap in enumerate(blocks):
        if cap.type is not BlockType.CAPTION:
            continue
        best, best_gap = None, CAPTION_MAX_GAP_PT
        for j, target in enumerate(blocks):
            if target.type not in _CAPTION_TARGETS or j in taken:
                continue
            gap = max(target.bbox.y0 - cap.bbox.y1, cap.bbox.y0 - target.bbox.y1, 0.0)
            overlap = min(cap.bbox.x1, target.bbox.x1) - max(cap.bbox.x0, target.bbox.x0)
            narrower = min(cap.bbox.width, target.bbox.width)
            if narrower <= 0 or overlap / narrower < CAPTION_MIN_OVERLAP:
                continue
            if gap <= best_gap:
                best, best_gap = j, gap
        if best is not None:
            taken.add(best)
            out[i]["parentBlockId"] = out[best]["id"]
            out[i]["readingOrderRole"] = "caption"
            out[best]["captionBlockId"] = out[i]["id"]


def _document_language(result: DocumentResult) -> str | None:
    """Language with the most text across blocks."""
    weight: dict[str, int] = {}
    for page in result.pages:
        for block in page.blocks:
            if block.language:
                weight[block.language] = weight.get(block.language, 0) + len(block.text)
    return max(weight, key=weight.get) if weight else None
