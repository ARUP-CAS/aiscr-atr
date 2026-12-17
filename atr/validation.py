"""Validation of the output against the `atr/docproc-json` schema plus completeness checks.

The schema is the docproc 1.1 draft of ARUP-CAS/aiscr-docs-pipeline#21 at `7ce06fc`, vendored
verbatim in `atr/schema/docproc.schema.json` (the normative version will live in
aiscr-docs-pipeline, see #17). On top of the schema this checks what JSON Schema cannot
express: every page of the original is in routing exactly once (every page read, when the
caller selected pages), `pages` match the non-empty pages, reading order is 0..n-1 on every
page, block ids are unique and block references point to existing blocks.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import jsonschema

SCHEMA_PATH = Path(__file__).resolve().parent / "schema" / "docproc.schema.json"

_REFERENCES = ("parentBlockId", "captionBlockId", "parent", "continuedFrom", "continuedTo")


@lru_cache(maxsize=1)
def _validator() -> jsonschema.protocols.Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    cls = jsonschema.validators.validator_for(schema)
    cls.check_schema(schema)
    return cls(schema)


def _on_page(box: list[float], page: dict) -> bool:
    """The box is a rectangle on the displayed page (half a point of rounding allowed)."""
    x0, y0, x1, y1 = box
    if "width" not in page:  # a page without size has no boxes (docproc 1.1); the schema says so
        return True
    return 0 <= x0 <= x1 <= page["width"] + 0.5 and 0 <= y0 <= y1 <= page["height"] + 0.5


def errors(output: dict, pages: Iterable[int] | None = None) -> list[str]:
    """Every problem of the output; `pages` are the pages the caller asked for (None: all)."""
    found = [f"{'/'.join(map(str, e.absolute_path)) or '(root)'}: {e.message}"
             for e in sorted(_validator().iter_errors(output), key=lambda e: list(e.absolute_path))]
    if found:
        return found
    routing = output["metadata"]["routing"]["pages"]
    numbers = [r["page"] for r in routing]
    if pages is None:
        if numbers != list(range(1, output["pageCount"] + 1)):
            found.append(f"routing does not list every page 1..{output['pageCount']} exactly once: {numbers}")
    elif numbers != sorted(set(pages)):
        found.append(f"routing does not list the pages read {sorted(set(pages))} exactly once: {numbers}")
    with_content = [r["page"] for r in routing if r["route"] != "empty"]
    pages = [p["pageNumber"] for p in output["pages"]]
    if pages != with_content:
        found.append(f"pages {pages} do not match the non-empty pages in routing {with_content}")

    ids: set[str] = set()
    for page in output["pages"]:
        order = sorted(b["readingOrder"] for b in page["blocks"])
        if order != list(range(len(order))):
            found.append(f"page {page['pageNumber']}: reading order is not 0..{len(order) - 1}")
        for b in page["blocks"]:
            if b["id"] in ids:
                found.append(f"duplicate block id {b['id']}")
            ids.add(b["id"])
        for b in page["blocks"]:
            boxes = [(f"block {b['id']}", b.get("bbox"))]
            boxes += [(f"block {b['id']} line {i}", line.get("bbox")) for i, line in enumerate(b.get("lines", []))]
            for where, box in boxes:
                if box is not None and not _on_page(box, page):
                    found.append(f"page {page['pageNumber']}: {where} outside the page {box}")
    for page in output["pages"]:
        for b in page["blocks"]:
            for key in _REFERENCES:
                if key in b and b[key] not in ids:
                    found.append(f"block {b['id']}: {key} points to unknown block {b[key]}")
    return found
