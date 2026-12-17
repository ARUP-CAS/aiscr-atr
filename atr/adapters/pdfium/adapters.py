"""`pdfium` adapters for the page_source, renderer and text_layer ports.

They share one open document (`document.py`), hence they live in one folder.
"""

from __future__ import annotations

import ctypes
import io
import math

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image

from atr.adapters.pdfium.document import PDFIUM_LOCK, ImageDocument, PdfDocument, open_document
from atr.ports.types import BBox, ComponentInfo, DocumentInput, Line, PageImage, TextLayer, Word
from atr.registry import register

_VERSION = f"pypdfium2 {pdfium.version.PYPDFIUM_INFO}, pdfium {pdfium.version.PDFIUM_INFO}"


@register("page_source", "pdfium")
class PdfiumPageSource:
    def __init__(self, default_image_dpi: float = 300.0, max_image_pixels: int = 600_000_000) -> None:
        self.default_image_dpi = default_image_dpi
        self.max_image_pixels = max_image_pixels
        # Pillow rejects images above twice this limit (decompression bomb protection).
        # Pillow's default limit (89 MP) is too low for large-format scans:
        # A1 at 600 DPI has 279 MP. The setting applies to the whole process.
        Image.MAX_IMAGE_PIXELS = max_image_pixels // 2

    def open(self, document: DocumentInput) -> PdfDocument | ImageDocument:
        return open_document(document, self.default_image_dpi)

    def info(self) -> ComponentInfo:
        return ComponentInfo("page_source", "pdfium", _VERSION,
                             {"default_image_dpi": self.default_image_dpi,
                              "max_image_pixels": self.max_image_pixels}, "BSD-3-Clause")


@register("renderer", "pdfium")
class PdfiumRenderer:
    def __init__(self, grayscale: bool = False) -> None:
        self.grayscale = grayscale

    def render(self, doc: PdfDocument | ImageDocument, page: int, dpi: float) -> PageImage:
        if isinstance(doc, ImageDocument):
            img = _render_image(doc, page, dpi)
        else:
            p = doc.page(page)
            with PDFIUM_LOCK:
                bitmap = p.handle.render(scale=dpi / 72.0 * p.user_unit, grayscale=self.grayscale)
                img = bitmap.to_pil()
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return PageImage(page, dpi, img.width, img.height, buf.getvalue())

    def info(self) -> ComponentInfo:
        return ComponentInfo("renderer", "pdfium", _VERSION, {"grayscale": self.grayscale}, "BSD-3-Clause")


def _render_image(doc: ImageDocument, page: int, dpi: float) -> Image.Image:
    img, dpi_x, dpi_y = doc.frame(page)  # already RGB or L, with EXIF orientation applied
    sx, sy = dpi / dpi_x, dpi / dpi_y  # this evens out different per-axis DPI into square pixels
    if abs(sx - 1.0) > 1e-3 or abs(sy - 1.0) > 1e-3:
        size = (max(1, round(img.width * sx)), max(1, round(img.height * sy)))
        img = img.resize(size, Image.Resampling.LANCZOS)
    return img


@register("text_layer", "pdfium")
class PdfiumTextLayerReader:
    """Text layer characters → words and lines with positions on the displayed page.

    Lines are separated by PDFium (generated line breaks), words by spaces. A word's
    position is the union of loose character boxes (font height, not glyph height),
    so adjacent lines have continuous height. A line's direction is the way its
    characters progress on the displayed page (PDFium returns them in reading order),
    so its words can be read in order on a rotated page too (ufal/atrium-project#84).
    """

    def read(self, doc: PdfDocument | ImageDocument, page: int) -> TextLayer:
        if isinstance(doc, ImageDocument):
            return TextLayer(page, ())
        p = doc.page(page)
        with PDFIUM_LOCK:
            textpage = p.handle.get_textpage()
            try:
                return self._read(textpage, p, page)
            finally:
                textpage.close()

    def _read(self, textpage, p, page: int) -> TextLayer:
        lines: list[Line] = []
        words: list[Word] = []
        chars: list[tuple[str, BBox]] = []
        unmapped = 0
        invisible = 0
        page_w, page_h = p.width_raw * p.user_unit, p.height_raw * p.user_unit
        render_mode: dict[int, int] = {}  # text object address → render mode
        ends: list[tuple[float, float]] = []  # centres of the line's first and latest character

        def flush_word() -> None:
            if chars:
                text = "".join(c for c, _ in chars)
                box = BBox(min(b.x0 for _, b in chars), min(b.y0 for _, b in chars),
                           max(b.x1 for _, b in chars), max(b.y1 for _, b in chars))
                words.append(Word(text, box))
                chars.clear()

        def flush_line() -> None:
            flush_word()
            if words:
                box = BBox(min(w.bbox.x0 for w in words), min(w.bbox.y0 for w in words),
                           max(w.bbox.x1 for w in words), max(w.bbox.y1 for w in words))
                lines.append(Line(" ".join(w.text for w in words), box, tuple(words), _direction(ends)))
                words.clear()
            ends.clear()

        for i in range(textpage.count_chars()):
            code = pdfium_c.FPDFText_GetUnicode(textpage, i)
            ch = chr(code) if code else ""
            if ch in ("\r", "\n"):
                flush_line()
                continue
            if not ch or ch.isspace() or pdfium_c.FPDFText_IsGenerated(textpage, i):
                flush_word()
                continue
            if pdfium_c.FPDFText_HasUnicodeMapError(textpage, i):
                unmapped += 1
            obj = pdfium_c.FPDFText_GetTextObject(textpage, i)
            if obj:
                key = ctypes.cast(obj, ctypes.c_void_p).value or 0
                if key not in render_mode:
                    render_mode[key] = pdfium_c.FPDFTextObj_GetTextRenderMode(obj)
                if render_mode[key] == pdfium_c.FPDF_TEXTRENDERMODE_INVISIBLE:
                    invisible += 1
            if pdfium_c.FPDFText_IsHyphen(textpage, i):
                ch = "-"
            left, bottom, right, top = textpage.get_charbox(i, loose=True)
            corners = [p.to_display(left, bottom), p.to_display(right, top)]
            xs, ys = [c[0] for c in corners], [c[1] for c in corners]
            # Text outside the displayed page (beyond the CropBox) does not belong in the output;
            # a character crossing the edge is clipped to the page.
            x0, x1 = max(0.0, min(xs)), min(page_w, max(xs))
            y0, y1 = max(0.0, min(ys)), min(page_h, max(ys))
            if x1 <= x0 or y1 <= y0:
                flush_word()
                continue
            chars.append((ch, BBox(x0, y0, x1, y1)))
            centre = ((x0 + x1) / 2, (y0 + y1) / 2)
            if ends:
                ends[1:] = [centre]  # the latest character
            else:
                ends.append(centre)  # the first character
        flush_line()
        return TextLayer(page, tuple(lines), unmapped, invisible, _image_coverage(p))

    def info(self) -> ComponentInfo:
        return ComponentInfo("text_layer", "pdfium", _VERSION, {}, "BSD-3-Clause")


def _direction(ends: list[tuple[float, float]]) -> tuple[float, float] | None:
    """Unit vector from the line's first character to its last one; None for a line too short to tell."""
    if len(ends) < 2:
        return None
    dx, dy = ends[1][0] - ends[0][0], ends[1][1] - ends[0][1]
    length = math.hypot(dx, dy)
    if length < 1.0:
        return None
    return (round(dx / length, 4), round(dy / length, 4))


def _image_coverage(p) -> float:
    """Share of the page area covered by raster images (sum, at most 1).

    Images wrapped in a Form XObject are counted too (common in scans from some
    scanners and after PDF edits): for such an object its whole outline on the page is used.
    """
    page = p.handle
    left, bottom, right, top = page.get_cropbox()
    if right <= left or top <= bottom:
        return 0.0
    covered = 0.0
    for i in range(pdfium_c.FPDFPage_CountObjects(page)):
        obj = pdfium_c.FPDFPage_GetObject(page, i)
        if not _has_image(obj):
            continue
        x0, y0, x1, y1 = (ctypes.c_float() for _ in range(4))
        if not pdfium_c.FPDFPageObj_GetBounds(obj, x0, y0, x1, y1):
            continue
        w = min(x1.value, right) - max(x0.value, left)
        h = min(y1.value, top) - max(y0.value, bottom)
        if w > 0 and h > 0:
            covered += w * h
    return min(1.0, covered / ((right - left) * (top - bottom)))


def _has_image(obj, depth: int = 0) -> bool:
    """The object is an image, or a Form XObject that contains an image (possibly nested)."""
    kind = pdfium_c.FPDFPageObj_GetType(obj)
    if kind == pdfium_c.FPDF_PAGEOBJ_IMAGE:
        return True
    if kind != pdfium_c.FPDF_PAGEOBJ_FORM or depth >= 8:
        return False
    count = pdfium_c.FPDFFormObj_CountObjects(obj)
    return any(_has_image(pdfium_c.FPDFFormObj_GetObject(obj, i), depth + 1) for i in range(max(count, 0)))
