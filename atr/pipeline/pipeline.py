"""Pipeline flow.

For each page: geometry → text layer → verdict → (classification) →
routing → layout → text into blocks (from the text layer, or by recognition
according to block type) → language. Finally the assembler produces the output.

This module does not change when a model or library is replaced; the adapter
and `config/pipeline.yaml` change instead.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime

from atr.config import Components, PipelineConfig
from atr.ports.errors import DependencyError, ProcessingError
from atr.ports.types import (
    NON_TEXT_TYPES,
    BBox,
    Block,
    BlockLine,
    BlockType,
    ComponentInfo,
    DocumentInput,
    DocumentResult,
    LayoutBlock,
    PageImage,
    PageResult,
    PositionAccuracy,
    Route,
    RouteDecision,
)
from atr.render_utils import crop, decode


class PipelineError(RuntimeError):
    """Job failure. An incomplete result is never returned (contract #17, item 9)."""

    def __init__(self, reason: str, detail: str, pages: list[int] | None = None) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail
        self.pages = pages or []


class Pipeline:
    def __init__(self, config: PipelineConfig, components: Components) -> None:
        self.config = config
        self.c = components

    # --- public API --------------------------------------------------------

    def run(self, document: DocumentInput) -> dict:
        return self.run_with_paradata(document)[0]

    def run_with_paradata(self, document: DocumentInput) -> tuple[dict, dict]:
        """The `atr/docproc-json` output and its paradata (atr.paradata)."""
        from atr import paradata

        result = self.process(document)
        output = self.c["assembler"].assemble(result)
        if self.config.validate_output:
            from atr import validation

            problems = validation.errors(output, pages=document.pages)
            if problems:
                # Invalid output is never returned; it is a service error, not an input error.
                raise PipelineError("invalid_output", "; ".join(problems[:5]))
        return output, paradata.build(result, output)

    def process(self, document: DocumentInput) -> DocumentResult:
        started = _now()
        doc = self.c["page_source"].open(document)
        try:
            known = {g.number for g in doc.pages}
            unknown = sorted(set(document.forced_pages) - known)
            if unknown:
                raise PipelineError("invalid_forced_pages", f"pages outside the document: {unknown}", unknown)
            selected = _selected(document, known)

            pages = [self._page(doc, geometry, document.forced_pages.get(geometry.number))
                     for geometry in doc.pages if selected is None or geometry.number in selected]
            page_count = len(doc.pages)
        finally:
            doc.close()

        reduced = [p.geometry.number for p in pages
                   if p.render_dpi is not None and p.render_dpi < self.config.render_dpi - 1e-6]
        limits = ([{"limit": "max_page_pixels", "value": self.config.max_page_pixels, "pages": reduced}]
                  if reduced else [])
        return DocumentResult(document=document, pages=pages, components=self._components_info(),
                              started_at=started, finished_at=_now(), limits_applied=limits,
                              page_count=page_count)

    # --- single page -------------------------------------------------------

    def _page(self, doc, geometry, forced_reason: str | None) -> PageResult:
        number = geometry.number
        layer = self.c["text_layer"].read(doc, number)
        judgement = self.c["text_layer_judge"].judge(layer, geometry)

        image: PageImage | None = None
        page_class = None
        classifier = self.c.get("page_classifier")
        if classifier is not None:
            image = self._render(doc, geometry)
            page_class = classifier.classify(image)

        decision = self.c["router"].decide(geometry, judgement, forced_reason, page_class)
        page = PageResult(geometry=geometry, decision=decision, judgement=judgement, page_class=page_class)
        if decision.route is Route.EMPTY:
            return page

        if image is None:
            image = self._render(doc, geometry)
        page.render_dpi = image.dpi
        try:
            layout = self._layout(image, geometry)
        except ProcessingError as exc:
            # The layout service permanently rejected the page; retrying will not help.
            raise PipelineError(exc.reason, exc.detail, [number]) from exc

        if decision.route is Route.OCR and not layout:
            # A page without a text layer on which the layout found nothing is empty.
            page.decision = RouteDecision(number, Route.EMPTY, f"no_layout_blocks; {decision.reason}")
            return page
        if decision.route is Route.FORCED and not layout:
            # The caller needs this page's text from ATR, and a stored page holds at least one block
            # (docproc 1.1): nothing to return is a failure, as in the pipeline's assemble step.
            raise PipelineError("forced_page_empty",
                                f"page {number} was forced ({decision.reason}), but the layout found no block on it",
                                [number])

        if decision.route is Route.DIGITAL:
            page.blocks = self.c["text_assigner"].assign(layer, layout)
            for block in page.blocks:
                block.text_source = Route.DIGITAL
                block.source_engine = "layout" if block.type in NON_TEXT_TYPES else "text-layer"
            coverage = self._text_coverage(layout, page.blocks)
            if coverage is not None and coverage < self.config.min_text_coverage:
                # The text layer covers only part of the text blocks (e.g. an embedded scan,
                # an unrenderable font): the whole page goes to OCR.
                decision = RouteDecision(number, Route.OCR, f"text_layer_incomplete coverage={coverage:.2f}")
                page.decision = decision
                page.blocks = []

        if decision.route is not Route.DIGITAL:
            try:
                jobs = [(block, i) for i, block in enumerate(layout)]
                decoded = decode(image)  # decode the page once, not for every block

                def run(job: tuple[LayoutBlock, int]) -> Block:
                    return self._recognize(image, job[0], job[1], decision.route, layout, decoded)

                if self.config.recognize_concurrency > 1 and len(jobs) > 1:
                    with ThreadPoolExecutor(self.config.recognize_concurrency) as pool:
                        page.blocks = list(pool.map(run, jobs))
                else:
                    page.blocks = [run(job) for job in jobs]
            except DependencyError:
                raise  # unavailable service: the job can be retried, this is not a recognition failure
            except Exception as exc:
                # Any other recognition failure is a job failure (contract #17, item 9).
                raise PipelineError("all_engines_failed", f"{type(exc).__name__}: {exc}", [number]) from exc

        self._languages(page)
        return page

    def _render(self, doc, geometry) -> PageImage:
        """Renders the page; for large formats lowers the DPI so it does not exceed `max_page_pixels`."""
        dpi = self.config.render_dpi
        pixels = (geometry.width / 72.0 * dpi) * (geometry.height / 72.0 * dpi)
        if pixels > self.config.max_page_pixels:
            dpi *= (self.config.max_page_pixels / pixels) ** 0.5
        return self.c["renderer"].render(doc, geometry.number, dpi)

    def _text_coverage(self, layout: list[LayoutBlock], blocks: list[Block]) -> float | None:
        """Share of the area of readable layout blocks that received text from the text layer."""
        total = covered = 0.0
        for block, assigned in zip(layout, blocks):  # assign returns blocks in the same order
            if block.type not in self.config.recognize:
                continue  # pictures etc. need not have text from the layer
            total += block.bbox.area
            if assigned.text.strip():
                covered += block.bbox.area
        return covered / total if total > 0 else None

    def _layout(self, image: PageImage, geometry) -> list[LayoutBlock]:
        """Layout → (geometry refinement) → reading order."""
        blocks = self.c["layout"].detect(image, geometry)
        refiner = self.c.get("layout_refiner")
        if refiner is not None:
            blocks = refiner.refine(blocks, geometry)
        reading = self.c.get("reading_order")
        if reading is not None:
            return reading.order(blocks, geometry)
        # Without a reading order component: the layout order, renumbered to 0..n-1
        # (geometry refinement or the confidence threshold may have dropped blocks).
        return [replace(b, order=i) for i, b in enumerate(sorted(blocks, key=_reading_key))]

    def _recognize(self, image: PageImage, block: LayoutBlock, order: int, route: Route,
                   page_blocks: list[LayoutBlock], decoded=None) -> Block:
        out = Block(type=block.type, bbox=block.bbox, confidence=block.confidence,
                    order=block.order if block.order is not None else order)
        name = self.config.recognize.get(block.type)
        if name is None:
            # Type without a recognizer (picture, handwriting): only position and type in the output.
            out.text_source = route
            out.source_engine = "layout"
            return out
        content = self.c.recognizers[name].recognize(
            crop(image, block.bbox, self.config.crop_padding_pt,
                 mask=[b.bbox for b in page_blocks if b is not block and b.type is not BlockType.FIGURE]
                 if self.config.mask_neighbours else None, decoded=decoded),
            block)
        out.text, out.format, out.text_source = content.text, content.format, route
        out.source_engine = name
        out.lines = _derived_lines(content.text, block.bbox) if content.format == "text" else []
        return out

    def _languages(self, page: PageResult) -> None:
        detector = self.c.get("language")
        if detector is None:
            return
        for block in page.blocks:
            if block.text.strip():
                found = detector.detect(block.text)
                block.language = found[0] if found else None
        text = "\n".join(b.text for b in page.blocks if b.text.strip())
        found = detector.detect(text) if text else None
        page.language = found[0] if found else None

    def _components_info(self) -> list[ComponentInfo]:
        infos = [a.info() for a in self.c.adapters.values()]
        infos += [r.info() for r in self.c.recognizers.values()]
        return infos


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _selected(document: DocumentInput, known: set[int]) -> set[int] | None:
    """The pages to read (None: all). Every one must exist, and every forced page must be among them."""
    if document.pages is None:
        return None
    selected = set(document.pages)
    if not selected:
        raise PipelineError("invalid_pages", "no page to read: give at least one page number or leave `pages` out")
    unknown = sorted(selected - known)
    if unknown:
        raise PipelineError("invalid_pages", f"pages outside the document: {unknown}", unknown)
    unread = sorted(set(document.forced_pages) - selected)
    if unread:
        raise PipelineError("invalid_pages", f"forced pages {unread} are not among the pages to read", unread)
    return selected


def _reading_key(block: LayoutBlock) -> tuple:
    if block.order is not None:
        return (0, block.order)
    return (1, round(block.bbox.y0), block.bbox.x0)


def _derived_lines(text: str, bbox: BBox) -> list[BlockLine]:
    """Lines from `\\n` in the recognized text; the position is an estimate (block height split evenly)."""
    rows = [r for r in text.split("\n") if r.strip()]
    if not rows:
        return []
    step = bbox.height / len(rows)
    return [BlockLine(text=row, accuracy=PositionAccuracy.DERIVED,
                      bbox=BBox(bbox.x0, bbox.y0 + i * step, bbox.x1, bbox.y0 + (i + 1) * step))
            for i, row in enumerate(rows)]
