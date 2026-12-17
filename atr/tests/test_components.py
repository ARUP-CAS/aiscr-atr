"""Tests of individual adapters without the pipeline."""

from atr.adapters.router.rules import RulesRouter
from atr.adapters.text_assigner.overlap import OverlapTextAssigner
from atr.adapters.text_layer_judge.rules import RulesTextLayerJudge
from atr.ports.types import (
    BBox,
    BlockType,
    LayoutBlock,
    Line,
    PageGeometry,
    Route,
    TextLayer,
    TextLayerJudgement,
    TextLayerVerdict,
    Word,
)

G = PageGeometry(1, 595, 842, 0)


def layer(*lines: tuple[str, tuple[float, float, float, float]]) -> TextLayer:
    out = []
    for text, (x0, y0, x1, y1) in lines:
        tokens = text.split()
        step = (x1 - x0) / len(tokens)
        words = tuple(Word(t, BBox(x0 + i * step, y0, x0 + (i + 1) * step, y1)) for i, t in enumerate(tokens))
        out.append(Line(text, BBox(x0, y0, x1, y1), words))
    return TextLayer(1, tuple(out))


def test_judge_verdicts():
    judge = RulesTextLayerJudge()
    assert judge.judge(TextLayer(1, ()), G).verdict is TextLayerVerdict.NONE
    good = layer(("Nálezová zpráva o výzkumu sídliště z doby bronzové", (0, 0, 400, 12)))
    assert judge.judge(good, G).verdict is TextLayerVerdict.DIGITAL
    bad = layer(("   abc", (0, 0, 400, 12)))
    assert judge.judge(bad, G).verdict is TextLayerVerdict.GARBLED


def test_router_priority():
    router = RulesRouter()
    ok = TextLayerJudgement(TextLayerVerdict.DIGITAL, "ok")
    assert router.decide(G, ok, "needs_atr", None).route is Route.FORCED
    assert router.decide(G, ok, None, None).route is Route.DIGITAL
    none = TextLayerJudgement(TextLayerVerdict.NONE, "no_text_layer")
    assert router.decide(G, none, None, None).route is Route.OCR


def test_assigner_splits_words_into_blocks_and_keeps_orphans():
    text = layer(("Levý sloupec", (50, 100, 250, 112)), ("Pravý sloupec", (320, 100, 520, 112)),
                 ("Poznámka mimo", (50, 800, 200, 812)))
    blocks = [
        LayoutBlock(BlockType.TEXT, BBox(45, 95, 260, 120), 0.9, 0),
        LayoutBlock(BlockType.TEXT, BBox(315, 95, 525, 120), 0.9, 1),
        LayoutBlock(BlockType.FIGURE, BBox(40, 400, 500, 700), 0.9, 2),
    ]
    out = OverlapTextAssigner().assign(text, blocks)
    assert [b.text for b in out] == ["Levý sloupec", "Pravý sloupec", "", "Poznámka mimo"]
    assert out[3].type is BlockType.TEXT  # text outside blocks is not lost


def _lb(t: str, box, order=None) -> LayoutBlock:
    return LayoutBlock(BlockType(t), BBox(*box), 0.9, order)


def test_refiner_drops_nested_duplicates_and_splits_overlaps():
    from atr.adapters.layout_refiner.overlaps import OverlapRefiner

    blocks = [
        _lb("text", (100, 100, 300, 110)),   # line 1
        _lb("text", (100, 109, 300, 119)),   # line 2, overlaps line 1 by 1 pt → split
        _lb("text", (100, 140, 300, 150)),   # lines 3 and 4 overlap by half → merge
        _lb("text", (100, 145, 300, 155)),
        _lb("table", (50, 200, 500, 400)),
        _lb("text", (60, 210, 200, 230)),    # lies entirely inside the table → dropped
        _lb("figure", (50, 500, 300, 700)),
        _lb("text", (60, 510, 200, 530)),    # kept inside the figure (figures are not read)
    ]
    out = OverlapRefiner().refine(blocks, G)
    assert [b.type.value for b in out] == ["text", "text", "text", "table", "figure", "text"]
    assert out[0].bbox.y1 == out[1].bbox.y0 == 109.5  # small overlap split in half
    assert out[0].bbox.intersection(out[1].bbox) == 0
    assert (out[2].bbox.y0, out[2].bbox.y1) == (140, 155)  # large overlap merged


def test_xycut_reads_columns_and_sections():
    from atr.adapters.reading_order.adapters import XYCutReadingOrder

    blocks = [
        _lb("footer", (250, 800, 350, 810)),
        _lb("text", (320, 150, 520, 400)),   # right column
        _lb("title", (100, 80, 500, 110)),
        _lb("text", (80, 150, 280, 400)),    # left column
        _lb("header", (80, 20, 300, 30)),
        _lb("text", (80, 450, 520, 500)),    # full-width paragraph
    ]
    out = XYCutReadingOrder().order(blocks, G)
    assert [(b.type.value, b.bbox.x0) for b in out] == [
        ("header", 80), ("title", 100), ("text", 80), ("text", 320), ("text", 80), ("footer", 250)]
    assert [b.order for b in out] == list(range(6))


def test_model_reading_order_keeps_model_order():
    from atr.adapters.reading_order.adapters import ModelReadingOrder

    out = ModelReadingOrder().order([_lb("text", (0, 500, 10, 510), 1), _lb("text", (0, 0, 10, 10), 0),
                                     _lb("text", (0, 200, 10, 210))], G)
    assert [b.bbox.y0 for b in out] == [0, 500, 200]


def test_crop_masks_neighbouring_blocks():
    import io

    from PIL import Image

    from atr.ports.types import PageImage
    from atr.render_utils import crop

    img = Image.new("L", (200, 200), 0)  # whole page black
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    page = PageImage(1, 72, 200, 200, buf.getvalue())
    own, neighbour = BBox(10, 10, 100, 50), BBox(10, 45, 100, 90)
    out = Image.open(io.BytesIO(crop(page, own, padding_pt=10, mask=[neighbour]).png))
    # crop starts at (0, 0); own block stays black, the neighbour's strip below it is white
    assert out.getpixel((50, 30)) == 0
    assert out.getpixel((50, 55)) == 255
    assert out.getpixel((50, 47)) == 0  # overlap with own block is not whitened


def test_lingua_language_detector():
    from atr.adapters.language.lingua_detector import LinguaLanguageDetector

    d = LinguaLanguageDetector()
    assert d.detect("Archeologický výzkum pohřebiště nitranské skupiny pokračoval.")[0] == "cs"
    assert d.detect("Die Ausgrabung der Siedlung wurde fortgesetzt.")[0] == "de"
    assert d.detect("1987 / 12") is None  # no letters, no language


def test_judge_private_use_and_unmapped_glyphs_are_garbled():
    judge = RulesTextLayerJudge()
    pua = "".join(chr(0xE000 + i % 50) for i in range(60))
    assert judge.judge(layer((pua + " slovo slovo", (0, 0, 400, 12))), G).verdict is TextLayerVerdict.GARBLED
    sentence = ("Nálezová zpráva o výzkumu sídliště z doby bronzové a o nálezech keramiky v sondě S2 "
                "byla odevzdána do archivu.")
    ok = layer((sentence, (0, 0, 400, 12)))
    broken = TextLayer(1, ok.lines, unmapped_chars=20)
    assert judge.judge(ok, G).verdict is TextLayerVerdict.DIGITAL
    assert judge.judge(broken, G).verdict is TextLayerVerdict.GARBLED


def test_judge_old_ocr_layer():
    ok = layer(("Nálezová zpráva o výzkumu sídliště z doby bronzové a o nálezech keramiky.", (0, 0, 400, 12)))
    n = sum(not c.isspace() for c in ok.text)
    old = TextLayer(1, ok.lines, invisible_chars=n, image_coverage=0.95)
    assert RulesTextLayerJudge().judge(old, G).verdict is TextLayerVerdict.OCR
    # invisible text without an image (e.g. a hidden layer in a born-digital PDF) is not an OCR layer
    hidden = TextLayer(1, ok.lines, invisible_chars=n, image_coverage=0.0)
    assert RulesTextLayerJudge().judge(hidden, G).verdict is not TextLayerVerdict.OCR


def _words(line: Line) -> list[str]:
    return [w.text for w in line.words]


def test_a_line_s_words_are_read_along_its_direction():
    """ufal/atrium-project#84: on a page turned 180° the text runs right to left on the displayed page, at
    270° bottom to top; read by their left edge, the words came out reversed."""
    from atr.adapters.text_assigner.overlap import _line

    one, two, three = (Word("jedna", BBox(300, 100, 340, 112)), Word("dva", BBox(250, 100, 280, 112)),
                       Word("tři", BBox(200, 100, 230, 112)))
    assert _words(_line([three, one, two], (-1.0, 0.0))) == ["jedna", "dva", "tři"]  # 180°
    assert _words(_line([three, one, two])) == ["tři", "dva", "jedna"]  # unknown: left to right, as before
    up = [Word("jedna", BBox(100, 300, 112, 340)), Word("dva", BBox(100.4, 250, 112, 280)),
          Word("tři", BBox(99.8, 200, 112, 230))]  # 270°: left edges nearly equal, any order by them
    assert _words(_line(list(reversed(up)), (0.0, -1.0))) == ["jedna", "dva", "tři"]


def test_lines_follow_each_other_across_the_text_direction():
    """At 90° PDFium lists a block's lines left to right, but they are read right to left."""
    def rotated_90_line(text: str, x: float) -> Line:
        tokens = text.split()
        words = tuple(Word(t, BBox(x, 100 + 40 * i, x + 12, 130 + 40 * i)) for i, t in enumerate(tokens))
        return Line(text, BBox(x, 100, x + 12, 130 + 40 * (len(tokens) - 1)), words, (0.0, 1.0))

    page = TextLayer(1, (rotated_90_line("třetí řádek", 300), rotated_90_line("druhý řádek", 320),
                         rotated_90_line("první řádek", 340)))
    block = LayoutBlock(BlockType.TEXT, BBox(290, 90, 360, 200), 0.9, 0)
    (out,) = OverlapTextAssigner().assign(page, [block])
    assert out.text == "první řádek\ndruhý řádek\ntřetí řádek"
    upright = layer(("první řádek", (72, 100, 300, 112)), ("druhý řádek", (72, 116, 300, 128)))
    (out,) = OverlapTextAssigner().assign(upright, [LayoutBlock(BlockType.TEXT, BBox(70, 95, 310, 130), 0.9, 0)])
    assert out.text == "první řádek\ndruhý řádek"  # left to right: PDFium's order stays
