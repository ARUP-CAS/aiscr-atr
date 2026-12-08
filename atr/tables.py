"""Table recognizer output -> docproc `cellGrid` (and normalized HTML).

Recognizers return tables either as HTML (`<table><tr><td>…`) or as OTSL tokens
(`<fcel>`, `<ecel>`, `<lcel>`, `<ucel>`, `<xcel>`, `<nl>`), which is what
PaddleOCR-VL emits for "Table Recognition:". Both are turned into the same grid:
rows of cells with `text` and, where they differ from 1, `rowSpan`/`colSpan`;
`isHeader` marks `<th>` cells. A spanned cell appears once, at its top-left slot.
"""

from __future__ import annotations

import html
import re
from html.parser import HTMLParser

_OTSL_TOKEN = re.compile(r"<(fcel|ecel|lcel|ucel|xcel|nl)>")


def to_cell_grid(content: str) -> dict | None:
    """Parse a recognized table; None when the content is not a table we can read."""
    if _OTSL_TOKEN.search(content):
        rows = _parse_otsl(content)
    elif "<table" in content.lower() or "<tr" in content.lower():
        rows = _parse_html(content)
    else:
        return None
    rows = [r for r in rows if r]
    return {"rows": [{"cells": r} for r in rows]} if rows else None


def to_html(grid: dict) -> str:
    """Normalized HTML of a cell grid (used when the recognizer returned OTSL)."""
    out = ["<table>"]
    for row in grid["rows"]:
        out.append("<tr>")
        for cell in row["cells"]:
            tag = "th" if cell.get("isHeader") else "td"
            attrs = "".join(f' {a.lower()}="{cell[k]}"' for k, a in (("rowSpan", "rowspan"), ("colSpan", "colspan"))
                            if k in cell)
            out.append(f"<{tag}{attrs}>{html.escape(cell['text'])}</{tag}>")
        out.append("</tr>")
    out.append("</table>")
    return "".join(out)


def _cell(text: str, rowspan: int = 1, colspan: int = 1, header: bool = False) -> dict:
    cell: dict = {"text": text}
    if rowspan > 1:
        cell["rowSpan"] = rowspan
    if colspan > 1:
        cell["colSpan"] = colspan
    if header:
        cell["isHeader"] = True
    return cell


def _parse_otsl(content: str) -> list[list[dict]]:
    """OTSL: one token per grid slot; text follows `fcel`; `nl` ends a row."""
    grid: list[list[tuple[str, str]]] = [[]]
    parts = _OTSL_TOKEN.split(content)
    # split() alternates text, token, text, token, ...; text after a token belongs to it
    for i in range(1, len(parts), 2):
        token, text = parts[i], parts[i + 1] if i + 1 < len(parts) else ""
        if token == "nl":
            grid.append([])
        else:
            grid[-1].append((token, _clean(text)))
    grid = [row for row in grid if row]
    rows: list[list[dict]] = []
    for r, row in enumerate(grid):
        cells = []
        for c, (token, text) in enumerate(row):
            if token not in ("fcel", "ecel"):
                continue  # lcel/ucel/xcel continue a cell that started elsewhere
            colspan = 1
            while c + colspan < len(row) and row[c + colspan][0] in ("lcel", "xcel"):
                colspan += 1
            rowspan = 1
            while (r + rowspan < len(grid) and c < len(grid[r + rowspan])
                   and grid[r + rowspan][c][0] in ("ucel", "xcel")):
                rowspan += 1
            cells.append(_cell(text if token == "fcel" else "", rowspan, colspan))
        rows.append(cells)
    return rows


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[dict]] = []
        self._cell: dict | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self._close_cell()
            self.rows.append([])
        elif tag in ("td", "th"):
            self._close_cell()
            if not self.rows:
                self.rows.append([])
            a = dict(attrs)
            self._cell = {"header": tag == "th", "rowspan": _int(a.get("rowspan")), "colspan": _int(a.get("colspan"))}
            self._text = []
        elif tag == "br" and self._cell is not None:
            self._text.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th", "tr", "table"):
            self._close_cell()

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._text.append(data)

    def _close_cell(self) -> None:
        if self._cell is not None:
            c = self._cell
            self.rows[-1].append(_cell(_clean("".join(self._text)), c["rowspan"], c["colspan"], c["header"]))
            self._cell = None
            self._text = []


def _parse_html(content: str) -> list[list[dict]]:
    parser = _TableParser()
    parser.feed(content)
    parser.close()
    parser._close_cell()
    return parser.rows


def _int(value: str | None) -> int:
    try:
        return max(1, int(value)) if value else 1
    except ValueError:
        return 1


def _clean(text: str) -> str:
    return "\n".join(" ".join(line.split()) for line in text.strip().splitlines()).strip()
