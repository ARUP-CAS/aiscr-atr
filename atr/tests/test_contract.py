"""Output contract `atr/docproc-json` 1.1: docproc field names and block relations (#17, PR #5 review)."""

from __future__ import annotations

import hashlib
import json

from atr import config, registry, validation
from atr.adapters.assembler.docproc import CONTRACT_VERSION
from atr.pipeline import Pipeline
from atr.ports.types import DocumentInput
from atr.tables import to_cell_grid, to_html

registry.load_builtin_adapters()

OTSL = "<fcel>Lokalita<fcel>Období<nl><fcel>Brno<lcel><nl><fcel>Praha<fcel>Halštat<nl>"


def _run(layout: dict, table_text: str = "<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>",
         pages: list | None = None) -> dict:
    raw = {
        "ports": {
            "page_source": {"adapter": "fake"}, "renderer": {"adapter": "fake"}, "text_layer": {"adapter": "fake"},
            "text_layer_judge": {"adapter": "rules"}, "router": {"adapter": "rules"},
            "layout": {"adapter": "fake", "params": {"blocks_by_page": layout}},
            "text_assigner": {"adapter": "overlap"}, "assembler": {"adapter": "docproc"},
        },
        "recognizers": {
            "text": {"adapter": "fake"},
            "table": {"adapter": "fake", "params": {"text": table_text, "format": "html"}},
            "formula": {"adapter": "fake", "params": {"text": "E = mc^2", "format": "latex"}},
        },
        "recognize": {"text": "text", "heading": "text", "caption": "text", "footer": "text",
                      "footnote": "text", "table": "table", "formula": "formula"},
        "pipeline": {"render_dpi": 72},
    }
    cfg = config.parse(raw)
    spec = {"pages": pages or [{}]}
    return Pipeline(cfg, config.build(cfg)).run(DocumentInput(json.dumps(spec).encode(), "t.json"))


# ARUP-CAS/aiscr-docs-pipeline#21 at 7ce06fc, schemas/docproc/1.1/docproc.schema.json, vendored verbatim:
# a new revision of the draft changes this digest on purpose, in the same commit as the copy.
SCHEMA_SHA256 = "70398f2727139b82c074116e753103c138ce511c9fc025db907110da73f49e47"


def test_version_matches_contract_and_schema():
    out = _run({1: [{"type": "text", "bbox": [70, 95, 525, 120], "order": 0}]})
    schema = json.loads(validation.SCHEMA_PATH.read_text(encoding="utf-8"))
    assert out["version"] == CONTRACT_VERSION
    assert schema["properties"]["version"]["const"] == CONTRACT_VERSION


def test_schema_is_the_draft_at_7ce06fc():
    assert hashlib.sha256(validation.SCHEMA_PATH.read_bytes()).hexdigest() == SCHEMA_SHA256


def test_blocks_have_ids_and_docproc_names():
    out = _run({1: [{"type": "heading", "bbox": [70, 60, 400, 80], "order": 0},
                    {"type": "text", "bbox": [70, 95, 525, 120], "order": 1},
                    {"type": "footer", "bbox": [250, 800, 350, 810], "order": 2},
                    {"type": "footnote", "bbox": [70, 760, 525, 780], "order": 3}]})
    page = out["pages"][0]
    blocks = page["blocks"]
    assert [b["id"] for b in blocks] == ["p1-b0", "p1-b1", "p1-b2", "p1-b3"]
    assert blocks[0]["level"] == 1 and blocks[0]["level_source"] == "default"
    assert blocks[1]["lines"][0]["bboxPrecision"] == "derived"
    assert blocks[2]["type"] == "footer"
    assert blocks[3]["readingOrderRole"] == "footnote"
    assert page["renderDpi"] == 72 and page["rotation"] == 0
    route = out["metadata"]["routing"]["pages"][0]
    assert route == {"page": 1, "route": "atr", "text_layer_verdict": "none", "forced": False,
                     "reason": route["reason"]}  # no `text_layer` in 1.1
    assert "contentFormat" not in blocks[1] and "position" not in blocks[1]["lines"][0]


def test_table_has_cell_grid_and_formula_has_latex_format():
    out = _run({1: [{"type": "table", "bbox": [70, 100, 520, 300], "order": 0},
                    {"type": "formula", "bbox": [70, 320, 300, 340], "order": 1}]})
    table, formula = out["pages"][0]["blocks"]
    assert table["cellGrid"]["rows"][0]["cells"] == [{"text": "A", "isHeader": True}, {"text": "B", "isHeader": True}]
    assert table["content"].startswith("<table>")
    assert formula["format"] == "latex"


def test_otsl_table_becomes_cell_grid_and_html():
    out = _run({1: [{"type": "table", "bbox": [70, 100, 520, 300], "order": 0}]}, table_text=OTSL)
    table = out["pages"][0]["blocks"][0]
    assert table["cellGrid"]["rows"][1]["cells"] == [{"text": "Brno", "colSpan": 2}]
    assert table["content"].startswith("<table><tr><td>Lokalita</td>")
    assert '<td colspan="2">Brno</td>' in table["content"]


def test_caption_is_linked_to_nearest_figure():
    out = _run({1: [{"type": "figure", "bbox": [70, 100, 520, 400], "order": 0},
                    {"type": "caption", "bbox": [70, 410, 520, 425], "order": 1},
                    {"type": "text", "bbox": [70, 500, 520, 520], "order": 2}]})
    fig, cap, _ = out["pages"][0]["blocks"]
    assert cap["parentBlockId"] == "p1-b0" and cap["readingOrderRole"] == "caption"
    assert fig["captionBlockId"] == "p1-b1"
    assert "imageRef" not in fig and fig["content"] == ""


def test_distant_caption_is_not_linked():
    out = _run({1: [{"type": "figure", "bbox": [70, 100, 520, 300], "order": 0},
                    {"type": "caption", "bbox": [70, 500, 520, 515], "order": 1}]})
    assert "parentBlockId" not in out["pages"][0]["blocks"][1]


def test_validation_rejects_unknown_reference():
    out = _run({1: [{"type": "text", "bbox": [70, 95, 525, 120], "order": 0}]})
    out["pages"][0]["blocks"][0]["parentBlockId"] = "p9-b9"
    assert any("unknown block" in e for e in validation.errors(out))


def test_cell_grid_parsers():
    grid = to_cell_grid('<table><tr><td rowspan="2">a</td><td>b</td></tr><tr><td>c<br>d</td></tr></table>')
    assert grid["rows"][0]["cells"][0] == {"text": "a", "rowSpan": 2}
    assert grid["rows"][1]["cells"][0]["text"] == "c\nd"
    otsl = to_cell_grid("<fcel>a<fcel>b<nl><ucel><ecel><nl>")
    assert otsl["rows"][0]["cells"][0] == {"text": "a", "rowSpan": 2}
    assert otsl["rows"][1]["cells"] == [{"text": ""}]
    assert to_cell_grid("plain text") is None
    assert to_html(otsl).count("<tr>") == 2
