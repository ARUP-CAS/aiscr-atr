"""Assigns text layer words to layout blocks by overlap."""

from __future__ import annotations

from atr import __version__
from atr.ports.types import (
    NON_TEXT_TYPES,
    BBox,
    Block,
    BlockLine,
    BlockType,
    ComponentInfo,
    LayoutBlock,
    Line,
    PositionAccuracy,
    TextLayer,
    Word,
)
from atr.registry import register

# Types that receive no text from the text layer (in the output they carry only their position).
_NO_TEXT = NON_TEXT_TYPES


@register("text_assigner", "overlap")
class OverlapTextAssigner:
    """A word belongs to the block it overlaps most, provided the overlap covers at least
    `min_overlap` of the word's area. Words outside blocks end up in supplementary
    per-line text blocks so that no text is lost.

    A line's words are read along the line's direction, so a page turned 180° or 270° keeps
    its word order (ufal/atrium-project#84). A block's lines keep PDFium's order where the text
    runs left to right; elsewhere they follow each other across the text direction.
    """

    def __init__(self, min_overlap: float = 0.5) -> None:
        self.min_overlap = min_overlap

    def assign(self, layer: TextLayer, blocks: list[LayoutBlock]) -> list[Block]:
        assigned: dict[int, list[tuple[int, Word]]] = {i: [] for i in range(len(blocks))}
        orphans: dict[int, list[Word]] = {}

        for line_idx, line in enumerate(layer.lines):
            for word in line.words:
                best, best_ratio = None, 0.0
                for i, block in enumerate(blocks):
                    if block.type in _NO_TEXT or word.bbox.area <= 0:
                        continue
                    ratio = word.bbox.intersection(block.bbox) / word.bbox.area
                    if ratio > best_ratio:
                        best, best_ratio = i, ratio
                if best is not None and best_ratio >= self.min_overlap:
                    assigned[best].append((line_idx, word))
                else:
                    orphans.setdefault(line_idx, []).append(word)

        out: list[Block] = []
        for i, block in enumerate(blocks):
            lines = _group_lines(assigned[i], layer.lines)
            out.append(
                Block(
                    type=block.type,
                    bbox=block.bbox,
                    confidence=block.confidence,
                    order=block.order if block.order is not None else i,
                    text="\n".join(l.text for l in lines),
                    lines=lines,
                )
            )
        for line_idx in sorted(orphans):
            words = orphans[line_idx]
            line = _line(words, layer.lines[line_idx].direction)
            out.append(
                Block(
                    type=BlockType.TEXT,
                    bbox=line.bbox,
                    confidence=0.0,
                    order=len(out),
                    text=line.text,
                    lines=[BlockLine(line.text, line.bbox, PositionAccuracy.MEASURED)],
                )
            )
        return out

    def info(self) -> ComponentInfo:
        return ComponentInfo("text_assigner", "overlap", __version__, {"min_overlap": self.min_overlap})


def _centre(box: BBox) -> tuple[float, float]:
    return (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2


def _line(words: list[Word], direction: tuple[float, float] | None = None) -> Line:
    """The words as a line, in order along its direction (left to right when it is not known)."""
    if direction is None:
        words = sorted(words, key=lambda w: w.bbox.x0)
    else:
        dx, dy = direction
        words = sorted(words, key=lambda w: _centre(w.bbox)[0] * dx + _centre(w.bbox)[1] * dy)
    box = BBox(
        min(w.bbox.x0 for w in words),
        min(w.bbox.y0 for w in words),
        max(w.bbox.x1 for w in words),
        max(w.bbox.y1 for w in words),
    )
    return Line(" ".join(w.text for w in words), box, tuple(words), direction)


def _in_reading_order(lines: list[Line]) -> list[Line]:
    """A block's lines in reading order.

    Where the text runs left to right, PDFium's order is the reading order and stays. Where it
    does not (a page turned 90°, 180° or 270°), PDFium may list the lines against it, so they
    follow each other across the text direction, the way lines follow down an upright page:
    (-dy, dx) from the direction (dx, dy), e.g. right to left at 90°, bottom to top at 180°.
    """
    direction = next((line.direction for line in lines if line.direction is not None), None)
    if direction is None or direction[0] > 0.9:
        return lines
    dx, dy = direction
    return sorted(lines, key=lambda line: -dy * _centre(line.bbox)[0] + dx * _centre(line.bbox)[1])


def _group_lines(items: list[tuple[int, Word]], layer_lines: tuple[Line, ...]) -> list[BlockLine]:
    by_line: dict[int, list[Word]] = {}
    for line_idx, word in items:
        by_line.setdefault(line_idx, []).append(word)
    lines = _in_reading_order([_line(ws, layer_lines[idx].direction) for idx, ws in sorted(by_line.items())])
    return [BlockLine(l.text, l.bbox, PositionAccuracy.MEASURED) for l in lines]
