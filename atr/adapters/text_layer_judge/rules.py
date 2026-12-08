"""Text layer verdict: usable (digital), broken (garbled), older OCR (ocr), none (none).

The checks are generic, independent of the document type, and run in this order:

1. no text → `none`;
2. **older OCR layer**: most characters are invisible (PDF render mode 3) and the page
   is mostly an image. Such a layer is not trusted and the page goes to OCR again → `ocr`;
3. **bad characters**: Unicode private use area, replacement character, control characters,
   characters without a Unicode mapping and `(cid:N)` markers → `garbled`;
4. **wrong encoding** (mojibake, e.g. "Å¾" instead of "ž") → `garbled`;
5. **broken-up words**: text split into single letters ("N á l e z") → `garbled`;
6. **glued words**: missing spaces, words are unnaturally long → `garbled`;
7. **implausible words** (Latin script only): a large share of "words" without a vowel
   (r and l count, because of Czech "vlk", "prst") or with nonsense characters inside → `garbled`;
8. **too many symbols** relative to letters and digits → `garbled`;
9. otherwise `digital`.

Short text (fewer than `min_chars` characters) is judged only by checks 1–3; the others
would give random results on a few words. Thresholds are in the configuration.
"""

from __future__ import annotations

import re
import unicodedata

from atr import __version__
from atr.ports.types import (
    ComponentInfo,
    PageGeometry,
    TextLayer,
    TextLayerJudgement,
    TextLayerVerdict,
)
from atr.registry import register

_CID = re.compile(r"\(cid:\d+\)")
# Typical character pairs from UTF-8 read as Latin-1/CP1250 (ž → Å¾, á → Ã¡, ě → Ä›, ’ → â€™).
_MOJIBAKE = re.compile(r"[ÃÅÄÂâ][\u0080-¿Ā-ſ‘-›€™]")
_VOWELS = set("aeiouyáéěíóúůýäëïöüœæàèìòùâêîôûåørlŕĺ")
_TOKEN = re.compile(r"\S+")
_WORD_CHARS = re.compile(r"^[^\W\d_]+$")  # letters only
# Repeated characters (separator lines "____", dotted tables of contents ".....") and links are not judged.
_RUNS = re.compile(r"(\S)\1{3,}")
_LINKS = re.compile(r"\S*(?:https?://|www\.|@)\S*|\S+\.(?:cz|com|org|eu|net)\S*", re.IGNORECASE)


def _bad_char(ch: str) -> bool:
    if ch == "�":
        return True
    cat = unicodedata.category(ch)
    return cat in ("Co", "Cs", "Cn") or (cat == "Cc" and ch not in "\n\t")


@register("text_layer_judge", "rules")
class RulesTextLayerJudge:
    def __init__(
        self,
        min_chars: int = 80,
        max_bad_char_ratio: float = 0.05,
        ocr_invisible_ratio: float = 0.8,
        ocr_image_coverage: float = 0.5,
        max_mojibake_ratio: float = 0.02,
        max_single_letter_ratio: float = 0.35,
        max_long_word_ratio: float = 0.08,
        long_word_len: int = 25,
        max_implausible_ratio: float = 0.25,
        max_symbol_ratio: float = 0.2,
    ) -> None:
        self.params = {
            "min_chars": min_chars,
            "max_bad_char_ratio": max_bad_char_ratio,
            "ocr_invisible_ratio": ocr_invisible_ratio,
            "ocr_image_coverage": ocr_image_coverage,
            "max_mojibake_ratio": max_mojibake_ratio,
            "max_single_letter_ratio": max_single_letter_ratio,
            "max_long_word_ratio": max_long_word_ratio,
            "long_word_len": long_word_len,
            "max_implausible_ratio": max_implausible_ratio,
            "max_symbol_ratio": max_symbol_ratio,
        }

    def judge(self, layer: TextLayer, geometry: PageGeometry) -> TextLayerJudgement:
        p = self.params
        text = layer.text
        chars = [c for c in text if not c.isspace()]
        n = len(chars)
        if n == 0:
            # Without text a scan cannot be told apart from an empty page; the router and layout decide.
            return TextLayerJudgement(TextLayerVerdict.NONE, "no_text_layer", 0.0)

        invisible = layer.invisible_chars / n
        if invisible >= p["ocr_invisible_ratio"] and layer.image_coverage >= p["ocr_image_coverage"]:
            return TextLayerJudgement(
                TextLayerVerdict.OCR,
                f"invisible_text={invisible:.2f} image_coverage={layer.image_coverage:.2f}", 0.0)

        bad = (sum(_bad_char(c) for c in chars) + layer.unmapped_chars
               + len(_CID.findall(text)) * 5) / n
        if bad > p["max_bad_char_ratio"]:
            return TextLayerJudgement(TextLayerVerdict.GARBLED, f"bad_char_ratio={bad:.3f}", 1 - bad)

        if n < p["min_chars"]:
            return TextLayerJudgement(TextLayerVerdict.DIGITAL, f"short_text chars={n}", None)

        clean = _LINKS.sub(" ", _RUNS.sub(" ", text))
        tokens = _TOKEN.findall(clean.replace("/", " "))
        words = [t.strip(".,;:!?()[]{}\"'„“”‚‘’«»-–—/") for t in tokens]
        words = [w for w in words if w]
        letter_words = [w for w in words if _WORD_CHARS.match(w)]

        mojibake = len(_MOJIBAKE.findall(clean)) / max(len(words), 1)
        if mojibake > p["max_mojibake_ratio"]:
            return TextLayerJudgement(TextLayerVerdict.GARBLED, f"mojibake_ratio={mojibake:.3f}", 1 - mojibake)

        if letter_words:
            single = sum(len(w) == 1 for w in letter_words) / len(letter_words)
            # Single-letter prepositions and conjunctions (Czech v, s, k, z, a, i, o, u) are common;
            # broken-up text consists mostly of single-letter "words".
            if single > p["max_single_letter_ratio"]:
                return TextLayerJudgement(TextLayerVerdict.GARBLED, f"single_letter_ratio={single:.2f}", 1 - single)

        long_words = sum(len(w) >= p["long_word_len"] for w in words) / max(len(words), 1)
        if long_words > p["max_long_word_ratio"]:
            return TextLayerJudgement(TextLayerVerdict.GARBLED, f"long_word_ratio={long_words:.2f}", 1 - long_words)

        # Word plausibility can be judged only for Latin script; other scripts (Cyrillic, Greek)
        # are not judged so that clean text does not go to OCR needlessly.
        candidates = [w.lower() for w in words if len(w) >= 3 and any(ch.isalpha() for ch in w)
                      and not any(ch.isdigit() for ch in w) and _latin(w)]
        if candidates:
            implausible = sum(_implausible(w) for w in candidates) / len(candidates)
            if implausible > p["max_implausible_ratio"]:
                return TextLayerJudgement(
                    TextLayerVerdict.GARBLED, f"implausible_word_ratio={implausible:.2f}", 1 - implausible)

        kept = [c for c in clean if not c.isspace()]
        symbols = sum(not (c.isalnum() or c in ".,;:!?()-–—−\"'„“”/%§+=*&°•●·") for c in kept) / max(len(kept), 1)
        if symbols > p["max_symbol_ratio"]:
            return TextLayerJudgement(TextLayerVerdict.GARBLED, f"symbol_ratio={symbols:.2f}", 1 - symbols)

        return TextLayerJudgement(TextLayerVerdict.DIGITAL, "text_layer_ok", 1.0)

    def info(self) -> ComponentInfo:
        return ComponentInfo("text_layer_judge", "rules", __version__, dict(self.params))


def _latin(word: str) -> bool:
    """All letters of the word are Latin script."""
    return all("LATIN" in unicodedata.name(ch, "") for ch in word if ch.isalpha())


def _implausible(word: str) -> bool:
    """A word without a vowel (including syllabic r/l), or with a symbol inside."""
    letters = [ch for ch in word if ch.isalpha()]
    if not letters:
        return True
    if not any(ch in _VOWELS for ch in letters):
        return True
    inner = word[1:-1]
    return any(not (ch.isalpha() or ch in "-'’.") for ch in inner)
