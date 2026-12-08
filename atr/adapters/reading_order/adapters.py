"""Reading order.

`model`  – keeps the order returned by the layout model (PP-DocLayoutV3 predicts it);
           blocks without an order are placed by position.
`xycut`  – recursive XY-cut: splits the page along gaps between blocks, alternating
           horizontally and vertically, then reads top to bottom and left to right.
           Headers go first, footnotes and footers last.

Both algorithms are generic and independent of the document type.
"""

from __future__ import annotations

from dataclasses import replace

from atr import __version__
from atr.ports.types import BlockType, ComponentInfo, LayoutBlock, PageGeometry
from atr.registry import register

_HEAD = {BlockType.HEADER}
_TAIL = {BlockType.FOOTNOTE, BlockType.FOOTER}


def _numbered(blocks: list[LayoutBlock]) -> list[LayoutBlock]:
    return [replace(b, order=i) for i, b in enumerate(blocks)]


@register("reading_order", "model")
class ModelReadingOrder:
    def order(self, blocks: list[LayoutBlock], geometry: PageGeometry) -> list[LayoutBlock]:
        ranked = sorted(enumerate(blocks), key=lambda ib: (
            (0, ib[1].order, ib[0]) if ib[1].order is not None else (1, ib[1].bbox.y0, ib[1].bbox.x0)))
        return _numbered([b for _, b in ranked])

    def info(self) -> ComponentInfo:
        return ComponentInfo("reading_order", "model", __version__)


@register("reading_order", "xycut")
class XYCutReadingOrder:
    def __init__(self, min_gap_pt: float = 3.0, sections: bool = True) -> None:
        self.min_gap_pt = min_gap_pt
        self.sections = sections  # headers first, footnotes and footers last

    def order(self, blocks: list[LayoutBlock], geometry: PageGeometry) -> list[LayoutBlock]:
        if self.sections:
            head = [b for b in blocks if b.type in _HEAD]
            tail = [b for b in blocks if b.type in _TAIL]
            body = [b for b in blocks if b.type not in _HEAD | _TAIL]
            ordered = self._cut(head) + self._cut(body) + self._cut(tail)
        else:
            ordered = self._cut(blocks)
        return _numbered(ordered)

    def _cut(self, blocks: list[LayoutBlock], horizontal_first: bool = True) -> list[LayoutBlock]:
        if len(blocks) <= 1:
            return list(blocks)
        for horizontal in (horizontal_first, not horizontal_first):
            groups = self._split(blocks, horizontal)
            if len(groups) > 1:
                return [b for g in groups for b in self._cut(g, not horizontal)]
        # Not splittable (blocks overlap on both axes): top to bottom, left to right.
        return sorted(blocks, key=lambda b: (b.bbox.y0, b.bbox.x0))

    def _split(self, blocks: list[LayoutBlock], horizontal: bool) -> list[list[LayoutBlock]]:
        """Splits blocks along gaps in their projection onto the y axis (horizontal) or the x axis."""
        lo = (lambda b: b.bbox.y0) if horizontal else (lambda b: b.bbox.x0)
        hi = (lambda b: b.bbox.y1) if horizontal else (lambda b: b.bbox.x1)
        groups: list[list[LayoutBlock]] = []
        end = None
        for block in sorted(blocks, key=lo):
            if end is None or lo(block) > end + self.min_gap_pt:
                groups.append([block])
                end = hi(block)
            else:
                groups[-1].append(block)
                end = max(end, hi(block))
        return groups

    def info(self) -> ComponentInfo:
        return ComponentInfo("reading_order", "xycut", __version__,
                             {"min_gap_pt": self.min_gap_pt, "sections": self.sections})
