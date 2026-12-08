"""Rule-based page routing."""

from __future__ import annotations

from atr import __version__
from atr.ports.types import (
    ComponentInfo,
    PageClass,
    PageGeometry,
    Route,
    RouteDecision,
    TextLayerJudgement,
    TextLayerVerdict,
)
from atr.registry import register


@register("router", "rules")
class RulesRouter:
    """Rule order:

    1. forced page → `forced` with the reason given by the caller;
    2. usable text layer → `digital`;
    3. verdict `blank` → `empty`;
    4. anything else → `ocr` with the text layer verdict as the reason.
    """

    def decide(
        self,
        geometry: PageGeometry,
        judgement: TextLayerJudgement,
        forced_reason: str | None,
        page_class: PageClass | None,
    ) -> RouteDecision:
        n = geometry.number
        if forced_reason is not None:
            return RouteDecision(n, Route.FORCED, forced_reason)
        if judgement.verdict is TextLayerVerdict.DIGITAL:
            return RouteDecision(n, Route.DIGITAL, judgement.reason)
        if judgement.verdict is TextLayerVerdict.BLANK:
            # The built-in judge never returns `blank` (without text a scan cannot be told apart
            # from an empty page; the pipeline detects emptiness from the layout); another judge adapter may.
            return RouteDecision(n, Route.EMPTY, judgement.reason)
        return RouteDecision(n, Route.OCR, f"text_layer_{judgement.verdict.value}: {judgement.reason}")

    def info(self) -> ComponentInfo:
        return ComponentInfo("router", "rules", __version__)
