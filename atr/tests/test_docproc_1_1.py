"""ATR writes docproc 1.1 as it stands (ARUP-CAS/aiscr-docs-pipeline#21 at 7ce06fc) and reads only the
pages asked for (aiscr-docs-pipeline#22): the routing ATR used to write (`forced`/`ocr`/`digital`,
`text_layer`, `bbox_precision`) no longer needs converting before the file is stored."""

from __future__ import annotations

import json

import jsonschema
import pytest
from fastapi.testclient import TestClient

from atr import validation
from atr.adapters.assembler import docproc
from atr.api import app as api
from atr.pipeline import PipelineError
from atr.ports.types import BBox, BlockLine, DocumentInput, PositionAccuracy
from atr.tests.test_pipeline import DOC, make_pipeline

SCHEMA = json.loads(validation.SCHEMA_PATH.read_text(encoding="utf-8"))


def _doc(forced: dict[int, str] | None = None, pages: tuple[int, ...] | None = None) -> DocumentInput:
    return DocumentInput(json.dumps(DOC).encode(), "test.json", forced_pages=forced or {}, pages=pages)


def _reads(pipeline) -> tuple[list[int], list[int]]:
    """Record the pages the pipeline renders and whose text layer it reads."""
    rendered, read = [], []
    renderer, layer = pipeline.c["renderer"], pipeline.c["text_layer"]
    render, read_layer = renderer.render, layer.read
    renderer.render = lambda doc, page, dpi: (rendered.append(page), render(doc, page, dpi))[1]
    layer.read = lambda doc, page: (read.append(page), read_layer(doc, page))[1]
    return rendered, read


@pytest.mark.parametrize("forced", [{}, {4: "needs_atr"}, {1: "broken_text_layer", 2: "needs_atr"}])
def test_every_output_validates_against_the_draft(forced):
    out = make_pipeline().run(_doc(forced))
    jsonschema.Draft202012Validator(SCHEMA).validate(out)
    assert validation.errors(out) == []


def test_routing_says_whose_page_is_stored_and_keeps_atr_s_own_route():
    out = make_pipeline().run(_doc({4: "needs_atr"}))
    rows = {r["page"]: r for r in out["metadata"]["routing"]["pages"]}
    assert rows[1] == {"page": 1, "route": "atr", "text_layer_verdict": "digital", "forced": False,
                       "reason": rows[1]["reason"]}
    assert rows[1]["reason"].startswith("digital: ")
    assert rows[2]["route"] == "atr" and rows[2]["reason"].startswith("ocr: text_layer_none")
    assert rows[4] == {"page": 4, "route": "atr", "text_layer_verdict": "garbled", "forced": True,
                       "forced_reason": "needs_atr"}
    for row in rows.values():
        assert not {"text_layer", "classifier_label", "classifier_confidence"} & set(row)


def test_an_empty_page_is_blank_and_says_why():
    rows = make_pipeline().run(_doc())["metadata"]["routing"]["pages"]
    empty = rows[2]
    assert (empty["route"], empty["text_layer_verdict"], empty["forced"]) == ("empty", "blank", False)
    # the text layer's own verdict stays readable in the reason
    assert empty["reason"] == "empty: no_layout_blocks; text_layer_none: no_text_layer"


def test_lines_declare_their_precision_and_a_line_without_a_box_says_absent():
    out = make_pipeline().run(_doc())
    for page in out["pages"]:
        for block in page["blocks"]:
            for line in block.get("lines", []):
                assert "bbox_precision" not in line and line["bboxPrecision"] in ("measured", "derived")
    assert docproc._line(BlockLine("bez polohy", None, PositionAccuracy.MEASURED), 595, 842) == {
        "text": "bez polohy", "bboxPrecision": "absent"}
    assert docproc._line(BlockLine("x", BBox(1, 2, 3, 4), PositionAccuracy.DERIVED), 595, 842) == {
        "text": "x", "bbox": [1, 2, 3, 4], "bboxPrecision": "derived"}


def test_a_forced_page_without_any_block_fails_the_job():
    with pytest.raises(PipelineError) as err:
        make_pipeline().run(_doc({3: "needs_atr"}))  # page 3 is blank: the layout finds nothing
    assert err.value.reason == "forced_page_empty"
    assert err.value.pages == [3]


def test_only_the_pages_asked_for_are_read_and_they_keep_their_numbers():
    pipeline = make_pipeline()
    rendered, read = _reads(pipeline)
    out, para = pipeline.run_with_paradata(_doc({4: "needs_atr"}, pages=(2, 4)))
    assert sorted(set(rendered)) == [2, 4] and sorted(set(read)) == [2, 4]
    assert out["pageCount"] == 4  # the document's, not the number read
    assert [r["page"] for r in out["metadata"]["routing"]["pages"]] == [2, 4]
    assert [p["pageNumber"] for p in out["pages"]] == [2, 4]
    jsonschema.Draft202012Validator(SCHEMA).validate(out)
    assert validation.errors(out, pages=[2, 4]) == []
    assert any("every page" in e for e in validation.errors(out))  # incomplete as a whole document
    summary = para["@graph"][0]["wfrun:summary"]
    assert summary["selected_pages"] == [2, 4] and summary["pages"] == 2


@pytest.mark.parametrize(("pages", "forced", "bad"), [
    ((9,), {}, [9]),
    ((2,), {4: "needs_atr"}, [4]),
    ((), {}, []),
])
def test_pages_must_exist_and_hold_every_forced_page(pages, forced, bad):
    with pytest.raises(PipelineError) as err:
        make_pipeline().run(_doc(forced, pages))
    assert err.value.reason == "invalid_pages"
    assert err.value.pages == bad


@pytest.fixture()
def fake_client(monkeypatch):
    monkeypatch.setattr(api, "get_pipeline", lambda: make_pipeline())
    return TestClient(api.app)


def _post(client, **data):
    return client.post("/convert", files={"file": ("d.json", json.dumps(DOC), "application/json")}, data=data)


def test_convert_reads_the_pages_field(fake_client):
    r = _post(fake_client, pages="[4, 2]", forced_pages=json.dumps({"4": "needs_atr"}))
    assert r.status_code == 200
    out = r.json()
    assert [row["page"] for row in out["metadata"]["routing"]["pages"]] == [2, 4]
    assert out["pageCount"] == 4


@pytest.mark.parametrize(("value", "forced", "pages"), [
    ("[]", "{}", None),
    ("[0]", "{}", None),
    ("2", "{}", None),
    ("[2.5]", "{}", None),
    ("nope", "{}", None),
    ("[9]", "{}", [9]),
    ("[2]", json.dumps({"4": "needs_atr"}), [4]),
])
def test_convert_refuses_a_bad_pages_field_with_400(fake_client, value, forced, pages):
    r = _post(fake_client, pages=value, forced_pages=forced)
    assert r.status_code == 400
    body = r.json()
    assert body["reason"] == "invalid_pages"
    assert body.get("pages") == pages


def test_the_command_line_passes_the_pages_on(tmp_path):
    from atr.__main__ import _document

    path = tmp_path / "d.json"
    path.write_text(json.dumps(DOC), encoding="utf-8")
    document = _document(str(path), ["4=needs_atr"], [4, 2, 4])
    assert document.pages == (2, 4) and document.forced_pages == {4: "needs_atr"}
    assert _document(str(path)).pages is None
