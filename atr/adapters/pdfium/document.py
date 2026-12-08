"""Open document for the `pdfium` adapters: PDF via PDFium, images via Pillow.

Coordinates: PDFium converts PDF points to the displayed page (CropBox, /Rotate,
origin top left) with FPDF_PageToDevice. PDFium does not apply /UserUnit, so it is
read separately (pypdf) and multiplied in. An image is a page of size
pixels × 72 / DPI (DPI from the file metadata, otherwise `default_image_dpi`).

Memory: opening reads only the page geometry. A PDF page or an image frame is
loaded on demand and only one is held at a time (the pipeline goes page by page),
so a hundred-page TIFF does not take the memory of a hundred decoded pages.
"""

from __future__ import annotations

import ctypes
import io
import threading
from dataclasses import dataclass

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image, ImageOps, UnidentifiedImageError

from atr.ports.errors import InputError
from atr.ports.types import DocumentInput, PageGeometry

# PDFium is not thread-safe.
PDFIUM_LOCK = threading.RLock()

_PRECISION = 100  # FPDF_PageToDevice works with integers; 1/100 of a point is enough
_EXIF_ORIENTATION = 0x0112
_EXIF_SWAPS_AXES = {5, 6, 7, 8}


@dataclass
class _PdfPage:
    handle: pdfium.PdfPage
    width_raw: float  # PDF points without UserUnit, after CropBox and /Rotate
    height_raw: float
    user_unit: float

    def to_display(self, x: float, y: float) -> tuple[float, float]:
        """Point in PDF space → point on the displayed page (with UserUnit)."""
        dx, dy = ctypes.c_int(), ctypes.c_int()
        pdfium_c.FPDF_PageToDevice(
            self.handle,
            0,
            0,
            round(self.width_raw * _PRECISION),
            round(self.height_raw * _PRECISION),
            0,
            x,
            y,
            dx,
            dy,
        )
        return dx.value / _PRECISION * self.user_unit, dy.value / _PRECISION * self.user_unit


class PdfDocument:
    kind = "pdf"

    def __init__(self, data: bytes, password: str | None = None) -> None:
        with PDFIUM_LOCK:
            try:
                self._doc = pdfium.PdfDocument(data, password=password)
            except pdfium.PdfiumError as exc:
                raise InputError("unreadable_document", str(exc)) from exc
            count = len(self._doc)
        user_units = _user_units(data, count)
        self._sizes: list[tuple[float, float, float]] = []  # width, height, UserUnit
        self.pages: list[PageGeometry] = []
        self._current: tuple[int, _PdfPage] | None = None
        try:
            for i in range(count):
                # Lock per page so that opening a long PDF does not block another conversion.
                with PDFIUM_LOCK:
                    handle = self._doc[i]
                    try:
                        w, h = handle.get_size()
                        rotation = handle.get_rotation()
                    finally:
                        handle.close()
                uu = user_units[i]
                self._sizes.append((w, h, uu))
                self.pages.append(PageGeometry(i + 1, w * uu, h * uu, rotation, uu))
        except pdfium.PdfiumError as exc:
            self.close()
            raise InputError("unreadable_document", f"page {len(self.pages) + 1}: {exc}") from exc

    def page(self, number: int) -> _PdfPage:
        """Loads a page on demand; only the most recently used one is kept."""
        if self._current is not None and self._current[0] == number:
            return self._current[1]
        with PDFIUM_LOCK:
            if self._current is not None:
                self._current[1].handle.close()
                self._current = None
            try:
                handle = self._doc[number - 1]
            except pdfium.PdfiumError as exc:
                raise InputError("unreadable_document", f"page {number}: {exc}") from exc
            w, h, uu = self._sizes[number - 1]
            page = _PdfPage(handle, w, h, uu)
            self._current = (number, page)
            return page

    def close(self) -> None:
        with PDFIUM_LOCK:
            if self._current is not None:
                self._current[1].handle.close()
                self._current = None
            self._doc.close()


class ImageDocument:
    kind = "image"

    def __init__(self, data: bytes, default_dpi: float) -> None:
        self._lock = threading.Lock()
        try:
            self._img = Image.open(io.BytesIO(data))
            count = getattr(self._img, "n_frames", 1)
        except Image.DecompressionBombError as exc:
            raise InputError("image_too_large", str(exc)) from exc
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise InputError("unsupported_format", f"file is neither a PDF nor a readable image: {exc}") from exc
        # Only metadata for each frame (size, DPI, orientation); pixels are not decoded.
        self._frames: list[tuple[float, float, int]] = []  # DPI x, DPI y, EXIF orientation
        self.pages: list[PageGeometry] = []
        try:
            for i in range(count):
                self._img.seek(i)
                orientation = int(self._img.getexif().get(_EXIF_ORIENTATION, 1) or 1)
                w, h = self._img.size
                dpi_x, dpi_y = _image_dpi(self._img, default_dpi)
                if orientation in _EXIF_SWAPS_AXES:
                    # The page matches what viewers show (EXIF orientation applied).
                    w, h, dpi_x, dpi_y = h, w, dpi_y, dpi_x
                self._frames.append((dpi_x, dpi_y, orientation))
                self.pages.append(PageGeometry(i + 1, w * 72 / dpi_x, h * 72 / dpi_y, 0, 1.0, (w, h)))
        except Image.DecompressionBombError as exc:
            self.close()
            raise InputError("image_too_large", str(exc)) from exc
        except (OSError, ValueError, EOFError) as exc:
            self.close()
            raise InputError("unreadable_document", f"frame {len(self.pages) + 1}: {exc}") from exc

    def frame(self, number: int) -> tuple[Image.Image, float, float]:
        """Decodes a frame on demand: (RGB or L image with orientation applied, DPI x, DPI y)."""
        dpi_x, dpi_y, _ = self._frames[number - 1]
        with self._lock:
            try:
                self._img.seek(number - 1)
                image = ImageOps.exif_transpose(self._img.copy())
            except Image.DecompressionBombError as exc:
                raise InputError("image_too_large", str(exc)) from exc
            except (OSError, ValueError, EOFError) as exc:
                raise InputError("unreadable_document", f"frame {number}: {exc}") from exc
        return to_display_mode(image), dpi_x, dpi_y

    def close(self) -> None:
        self._img.close()


def to_display_mode(image: Image.Image) -> Image.Image:
    """Converts an image to RGB or L without losing content.

    A plain `convert("RGB")` clips 16-bit greyscale to white and renders transparent pixels black.
    """
    if image.mode in ("RGB", "L"):
        return image
    if image.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        lo, hi = image.getextrema()
        if hi <= 255 and lo >= 0:
            return image.convert("L")
        # Rescale higher bit depth to 0–255 by the format range (16 bits),
        # for other ranges by the actual values.
        top = 65535.0 if hi <= 65535 else float(hi)
        scale = 255.0 / top
        return image.point(lambda v: v * scale).convert("L")
    if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        background.alpha_composite(rgba)
        return background.convert("RGB")
    if image.mode == "1":
        return image.convert("L")
    return image.convert("RGB")


def open_document(document: DocumentInput, default_image_dpi: float) -> PdfDocument | ImageDocument:
    head = document.data[:1024]
    if b"%PDF-" in head:
        return PdfDocument(document.data)
    return ImageDocument(document.data, default_image_dpi)


def _image_dpi(frame: Image.Image, default: float) -> tuple[float, float]:
    """Horizontal and vertical DPI from metadata; without a plausible value, `default` for both axes."""
    dpi = frame.info.get("dpi")
    try:
        if isinstance(dpi, (tuple, list)):
            x, y = float(dpi[0]), float(dpi[1] if len(dpi) > 1 else dpi[0])
        else:
            x = y = float(dpi)
    except (TypeError, ValueError, IndexError):
        return default, default
    # Many files carry 72 or 1 meaning "unknown"; scans have at least 100 on the longer axis
    # (fax 204 × 98 is a valid value).
    if max(x, y) < 100 or min(x, y) <= 0:
        return default, default
    return x, y


def _user_units(data: bytes, count: int) -> list[float]:
    """/UserUnit of each page. PDFium does not read it, pypdf does.

    When the file contains the key neither in readable form nor has compressed object
    streams (`/ObjStm`) where it could hide, pypdf is not called.
    """
    if b"/UserUnit" not in data and b"/ObjStm" not in data:
        return [1.0] * count
    from pypdf import PdfReader

    out = []
    try:
        for page in PdfReader(io.BytesIO(data)).pages:
            try:
                out.append(float(page.get("/UserUnit", 1.0)))
            except (TypeError, ValueError):
                out.append(1.0)
    except Exception:  # noqa: BLE001 - a PDF that pypdf cannot read but PDFium can: no UserUnit
        return [1.0] * count
    return out if len(out) == count else [1.0] * count
