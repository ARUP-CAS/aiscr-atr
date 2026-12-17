"""Assembler of the `atr/docproc-json` output: docproc 1.1.

The output validates against the docproc 1.1 draft (ARUP-CAS/aiscr-docs-pipeline#21,
vendored verbatim in `atr/schema/docproc.schema.json`), so the pipeline can store it as
it is: every page read in `metadata.routing.pages[]`, blocks with `id`, type, position,
reading order and content, tables with `cellGrid`, captions linked to their
figure/table, optional `lines[]` with `bboxPrecision`. Run data goes to paradata only.

Every box lies on the displayed page: the writer clips it there, whatever adapter made it,
since docproc 1.1 has no negative coordinate and no box beyond the page (aiscr-docs-pipeline#17).
A box with nothing left on the page declares `bboxPrecision: absent` and keeps its text.

The pipeline's own routes (`digital`, `ocr`, `forced`, `empty`) say how ATR read a page;
docproc 1.1 says whose page is stored. Every page ATR read is therefore `atr`, a page
without content `empty`; `forced` says whether the caller asked for the page, and `reason`
keeps ATR's own route and its reason (aiscr-docs-pipeline#22).
"""

from __future__ import annotations

from atr import __version__
from atr.ports.types import (
    BBox,
    Block,
    BlockLine,
    BlockType,
    ComponentInfo,
    DocumentResult,
    PageResult,
    PositionAccuracy,
    Route,
    TextLayerVerdict,
)
from atr.registry import register
from atr.tables import to_cell_grid, to_html

CONTRACT_VERSION = "1.1"

# docproc 1.1 routes: whose page is stored.
ROUTE_ATR = "atr"
ROUTE_EMPTY = "empty"

# Caption to figure/table link: largest vertical gap and smallest horizontal overlap
# (share of the narrower block) for a caption to belong to a figure or table.
CAPTION_MAX_GAP_PT = 24.0
CAPTION_MIN_OVERLAP = 0.3
_CAPTION_TARGETS = {BlockType.FIGURE, BlockType.TABLE}


def _bbox(b: BBox, width: float, height: float) -> list[float] | None:
    """The box clipped to the displayed page (width × height points); None when nothing of it is on the page."""
    x0, x1 = min(max(b.x0, 0.0), width), min(max(b.x1, 0.0), width)
    y0, y1 = min(max(b.y0, 0.0), height), min(max(b.y1, 0.0), height)
    if x1 <= x0 or y1 <= y0:
        return None
    return [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]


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
            "pageCount": result.page_count or len(result.pages),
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
    """The page's docproc 1.1 routing entry. The page class, if any, goes to the paradata."""
    g, d = page.geometry, page.decision
    empty = d.route is Route.EMPTY
    entry = {
        "page": g.number,
        "route": ROUTE_EMPTY if empty else ROUTE_ATR,
        "text_layer_verdict": _verdict(page, empty),
        "forced": d.route is Route.FORCED,
    }
    if d.route is Route.FORCED:
        entry["forced_reason"] = d.reason
    else:
        entry["reason"] = f"{d.route.value}: {d.reason}"
    return entry


def _verdict(page: PageResult, empty: bool) -> str:
    """The text layer verdict as docproc 1.1 pairs it with the route: `blank` exactly on an empty page.

    ATR finds a page empty from its layout (nothing to read, `no_layout_blocks`), whatever the text
    layer said, which stays in `reason`. A page it read is never `blank`: a page whose text layer is
    blank but which was read (forced) has no text layer, `none`.
    """
    if empty:
        return TextLayerVerdict.BLANK.value
    verdict = page.judgement.verdict if page.judgement is not None else TextLayerVerdict.NONE
    return TextLayerVerdict.NONE.value if verdict is TextLayerVerdict.BLANK else verdict.value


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
    out["blocks"] = [_block(b, ids[i], i, g.width, g.height) for i, b in enumerate(blocks)]
    _link_captions(blocks, out["blocks"])
    return out


def _block(block: Block, bid: str, order: int, width: float, height: float) -> dict:
    b = {"id": bid, "type": block.type.value}
    box = _bbox(block.bbox, width, height)
    if box is None:
        b["bboxPrecision"] = PositionAccuracy.ABSENT.value
    else:
        b["bbox"] = box
    b.update(readingOrder=order, confidence=round(block.confidence, 4), content=block.text)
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
        b["lines"] = [_line(line, width, height) for line in block.lines]
    return b


def _line(line: BlockLine, width: float, height: float) -> dict:
    """A line with `bboxPrecision`; a line without a box on the page declares it `absent` (docproc 1.1)."""
    box = _bbox(line.bbox, width, height) if line.bbox is not None else None
    if box is None or line.accuracy is PositionAccuracy.ABSENT:
        return {"text": line.text, "bboxPrecision": PositionAccuracy.ABSENT.value}
    return {"text": line.text, "bbox": box, "bboxPrecision": line.accuracy.value}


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
