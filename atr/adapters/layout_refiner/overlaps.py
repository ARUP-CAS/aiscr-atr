"""Generic resolution of overlaps between layout blocks.

Nothing specific to the document type, geometry only:

1. Nested duplicate: a readable block lying ≥ `contained` inside another
   readable block is dropped (its text is read with the larger block).
   Blocks inside a picture stay, the picture is not read. Pictures and handwriting
   are neither dropped nor merged, only marked.
2. Strong overlap of two blocks of the same type (overlap ≥ `merge` of the height,
   or width, of the smaller one): the blocks are merged into one. Typically two line
   blocks the model placed on top of each other; a cut would slice through letters.
3. Thin overlap of blocks adjoining at an edge: the shared strip is split in half.
   A deeper overlap of different types (a note across a paragraph) is kept.
"""

from __future__ import annotations

from dataclasses import replace

from atr import __version__
from atr.ports.types import NON_TEXT_TYPES, BBox, ComponentInfo, LayoutBlock, PageGeometry
from atr.registry import register

# Blocks that are not read and must not share area with others (they stay even when
# lying inside another block: we want to know where they are).
_NOT_READ = NON_TEXT_TYPES


def _inside(inner: BBox, outer: BBox) -> float:
    return inner.intersection(outer) / inner.area if inner.area > 0 else 0.0


@register("layout_refiner", "overlaps")
class OverlapRefiner:
    def __init__(self, contained: float = 0.85, merge: float = 0.25, min_size_pt: float = 1.0) -> None:
        self.contained = contained
        self.merge = merge
        self.min_size_pt = min_size_pt

    def refine(self, blocks: list[LayoutBlock], geometry: PageGeometry) -> list[LayoutBlock]:
        readable = [i for i, b in enumerate(blocks) if b.type not in _NOT_READ]

        # 1. nested duplicates: go from the largest, drop smaller ones inside
        kept: list[int] = []
        for i in sorted(readable, key=lambda i: -blocks[i].bbox.area):
            if any(_inside(blocks[i].bbox, blocks[k].bbox) >= self.contained for k in kept):
                continue
            kept.append(i)

        # 2. strong overlaps of blocks of the same type: merge (repeat while anything merges)
        boxes = {i: blocks[i].bbox for i in kept}
        merged = True
        while merged:
            merged = False
            for a in range(len(kept)):
                for b in range(a + 1, len(kept)):
                    i, j = kept[a], kept[b]
                    if blocks[i].type is blocks[j].type and self._strong(boxes[i], boxes[j]):
                        boxes[i] = _union(boxes[i], boxes[j])
                        kept.pop(b)
                        del boxes[j]
                        merged = True
                        break
                if merged:
                    break

        # 3. small overlaps: split in half
        for a in range(len(kept)):
            for b in range(a + 1, len(kept)):
                i, j = kept[a], kept[b]
                boxes[i], boxes[j] = _split(boxes[i], boxes[j], self.merge)

        # Result in the original order; reading order is handled by another component.
        out = []
        for i, block in enumerate(blocks):
            if block.type in _NOT_READ:
                out.append(block)
            elif i in boxes and boxes[i].width >= self.min_size_pt and boxes[i].height >= self.min_size_pt:
                out.append(replace(block, bbox=boxes[i]))
        return out

    def _strong(self, a: BBox, b: BBox) -> bool:
        ow = min(a.x1, b.x1) - max(a.x0, b.x0)
        oh = min(a.y1, b.y1) - max(a.y0, b.y0)
        if ow <= 0 or oh <= 0:
            return False
        # overlap along the smaller dimension (stacked → height, side by side → width)
        if oh <= ow:
            return oh >= self.merge * min(a.height, b.height)
        return ow >= self.merge * min(a.width, b.width)

    def info(self) -> ComponentInfo:
        return ComponentInfo("layout_refiner", "overlaps", __version__,
                             {"contained": self.contained, "merge": self.merge, "min_size_pt": self.min_size_pt})


def _union(a: BBox, b: BBox) -> BBox:
    return BBox(min(a.x0, b.x0), min(a.y0, b.y0), max(a.x1, b.x1), max(a.y1, b.y1))


def _split(a: BBox, b: BBox, max_ratio: float = 0.25) -> tuple[BBox, BBox]:
    """Splits in half a thin overlap of two blocks adjoining at an edge.

    A cut is made only along the axis on which the blocks are staggered (one starts and
    ends before the other) and where the overlap is thin relative to both blocks
    (< `max_ratio` of their size). When one block reaches deep into the other (e.g. a
    handwritten note across a paragraph), a cut would slice off part of the larger block,
    so such an overlap is kept; whiting out neighbours during recognition keeps the crop clean.
    """
    ow = min(a.x1, b.x1) - max(a.x0, b.x0)
    oh = min(a.y1, b.y1) - max(a.y0, b.y0)
    if ow <= 0 or oh <= 0:
        return a, b

    def staggered(lo1: float, hi1: float, lo2: float, hi2: float) -> bool:
        return (lo1 < lo2 and hi1 < hi2) or (lo2 < lo1 and hi2 < hi1)

    cut_y = staggered(a.y0, a.y1, b.y0, b.y1) and oh < max_ratio * min(a.height, b.height)
    cut_x = staggered(a.x0, a.x1, b.x0, b.x1) and ow < max_ratio * min(a.width, b.width)
    if cut_y and (not cut_x or oh <= ow):
        upper, lower = (a, b) if a.y0 < b.y0 else (b, a)
        cut = (lower.y0 + upper.y1) / 2
        new_upper = BBox(upper.x0, upper.y0, upper.x1, cut)
        new_lower = BBox(lower.x0, cut, lower.x1, lower.y1)
        return (new_upper, new_lower) if upper is a else (new_lower, new_upper)
    if cut_x:
        left, right = (a, b) if a.x0 < b.x0 else (b, a)
        cut = (right.x0 + left.x1) / 2
        new_left = BBox(left.x0, left.y0, cut, left.y1)
        new_right = BBox(cut, right.y0, right.x1, right.y1)
        return (new_left, new_right) if left is a else (new_right, new_left)
    return a, b
