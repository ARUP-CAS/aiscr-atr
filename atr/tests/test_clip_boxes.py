"""Every box lies on the displayed page (aiscr-docs-pipeline#17): docproc 1.1 has no negative coordinate and
no box beyond the page, so the writer clips what any adapter returns, and validation checks every box."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jsonschema
import pytest

from atr import config, registry, validation
from atr.adapters.pdfium.adapters import PdfiumPageSource, PdfiumTextLayerReader
from atr.pipeline import Pipeline
from atr.ports.types import DocumentInput

registry.load_builtin_adapters()

SCHEMA = json.loads(validation.SCHEMA_PATH.read_text(encoding="utf-8"))
W, H = 595, 842


def _run(layout: dict, spec_pages: list[dict]) -> dict:
    raw = {
        "ports": {
            "page_source": {"adapter": "fake"}, "renderer": {"adapter": "fake"}, "text_layer": {"adapter": "fake"},
            "text_layer_judge": {"adapter": "rules"}, "router": {"adapter": "rules"},
            "layout": {"adapter": "fake", "params": {"blocks_by_page": layout}},
            "text_assigner": {"adapter": "overlap"}, "assembler": {"adapter": "docproc"},
        },
        "recognizers": {"text": {"adapter": "fake", "params": {"text": "první řádek\ndruhý řádek"}}},
        "recognize": {"text": "text"},
        "pipeline": {"render_dpi": 72},
    }
    cfg = config.parse(raw)
    out = Pipeline(cfg, config.build(cfg)).run(DocumentInput(json.dumps({"pages": spec_pages}).encode(), "t.json"))
    jsonschema.Draft202012Validator(SCHEMA).validate(out)
    return out


def _boxes(out: dict):
    """(box or None, declared precision) of every block and line."""
    for page in out["pages"]:
        for block in page["blocks"]:
            yield block.get("bbox"), block.get("bboxPrecision")
            for line in block.get("lines", []):
                yield line.get("bbox"), line["bboxPrecision"]


def test_boxes_beyond_the_left_and_top_edges_are_clipped():
    # a scanned page: the layout's block starts beyond two edges, the recognized lines are derived from it
    out = _run({1: [{"type": "text", "bbox": [-20, -10, 300, 120], "order": 0}]}, [{}])
    block = out["pages"][0]["blocks"][0]
    assert block["bbox"] == [0, 0, 300, 120]
    assert [line["bbox"] for line in block["lines"]] == [[0, 0, 300, 55], [0, 55, 300, 120]]
    assert validation.errors(out) == []


def test_text_layer_lines_beyond_the_right_and_bottom_edges_are_clipped():
    spec = [{"text_lines": [{"text": "Text, který začíná na stránce a končí za jejím okrajem.",
                             "bbox": [400, 820, 700, 850]}]}]
    out = _run({1: [{"type": "text", "bbox": [390, 810, 640, 860], "order": 0}]}, spec)
    for box, precision in _boxes(out):
        if box is None:  # words wholly beyond the edge: a box with nothing on the page
            assert precision == "absent"
        else:
            assert 0 <= box[0] <= box[2] <= W and 0 <= box[1] <= box[3] <= H
    assert out["pages"][0]["blocks"][0]["bbox"] == [390, 810, W, H]
    assert validation.errors(out) == []


def test_a_box_with_nothing_on_the_page_declares_it_absent_and_keeps_its_text():
    """Whatever an adapter returns: here a block wholly beyond the right edge, with recognized lines."""
    from atr.adapters.assembler.docproc import _block
    from atr.ports.types import BBox, Block, BlockLine, BlockType, PositionAccuracy

    lines = [BlockLine("první řádek", BBox(600, 100, 700, 120), PositionAccuracy.DERIVED),
             BlockLine("druhý řádek", BBox(600, 120, 700, 140), PositionAccuracy.DERIVED)]
    block = Block(BlockType.TEXT, BBox(600, 100, 700, 140), 0.9, 0, text="první řádek\ndruhý řádek", lines=lines)
    out = _block(block, "p1-b0", 0, W, H)
    assert "bbox" not in out and out["bboxPrecision"] == "absent"
    assert out["content"] == "první řádek\ndruhý řádek"
    assert out["lines"] == [{"text": "první řádek", "bboxPrecision": "absent"},
                            {"text": "druhý řádek", "bboxPrecision": "absent"}]
    edge = _block(Block(BlockType.TEXT, BBox(590, 100, 700, 140), 0.9, 0, text="x"), "p1-b1", 1, W, H)
    assert edge["bbox"] == [590, 100, W, 140] and "bboxPrecision" not in edge


@pytest.mark.parametrize(("where", "box"), [("block", [0, 0, 9999, 10]), ("line", [0, 0, 10, 9999])])
def test_validation_reports_any_box_beyond_the_page(where, box):
    out = _run({1: [{"type": "text", "bbox": [100, 100, 300, 140], "order": 0}]}, [{}])
    block = out["pages"][0]["blocks"][0]
    if where == "block":
        block["bbox"] = box
    else:
        block["lines"][1]["bbox"] = box
    problems = validation.errors(out)
    assert any("outside the page" in p and ("line 1" in p) == (where == "line") for p in problems)


def test_pdfium_drops_text_beyond_the_crop_box(tmp_path):
    """The `cropped` sample's heading lies above its CropBox: none of it reaches the text layer, and every
    character box of the rest lies on the displayed page."""
    pytest.importorskip("reportlab")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "samples"))
    import generate

    generate.generate(tmp_path)
    for name in ("cropped", "cropped_rotated_90"):
        path = tmp_path / f"{name}.pdf"
        doc = PdfiumPageSource().open(DocumentInput(path.read_bytes(), path.name))
        try:
            g = doc.pages[0]
            layer = PdfiumTextLayerReader().read(doc, 1)
        finally:
            doc.close()
        assert layer.words  # the paragraph and the marker are on the page
        assert all(line.text.strip() not in ("Nálezová zpráva", "Nalezova zprava") for line in layer.lines)
        for word in layer.words:
            assert 0 <= word.bbox.x0 <= word.bbox.x1 <= g.width and 0 <= word.bbox.y0 <= word.bbox.y1 <= g.height
