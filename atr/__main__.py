"""Command line for trying out components on a single file.

    python -m atr inspect document.pdf [--render-dir out/] [--dpi 150]
        page geometry, text layer, verdict and route (no models)

    python -m atr convert document.pdf [--config config/pipeline.yaml] [--forced 3=needs_atr ...] [--pages 3 5]
        the full pipeline according to the configuration (needs running model containers);
        --pages reads only the pages listed, which keep their numbers
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from atr import config, registry
from atr.paradata import canonical_json
from atr.ports.errors import InputError
from atr.ports.types import DocumentInput


def _document(path: str, forced: list[str] | None = None, pages: list[int] | None = None) -> DocumentInput:
    forced_pages = {}
    for item in forced or []:
        number, _, reason = item.partition("=")
        forced_pages[int(number)] = reason or "forced"
    return DocumentInput(Path(path).read_bytes(), Path(path).name, forced_pages=forced_pages,
                         pages=tuple(sorted(set(pages))) if pages is not None else None)


def inspect(args: argparse.Namespace) -> int:
    source = registry.create("page_source", "pdfium")
    reader = registry.create("text_layer", "pdfium")
    judge = registry.create("text_layer_judge", "rules")
    router = registry.create("router", "rules")
    renderer = registry.create("renderer", "pdfium")
    document = _document(args.file, args.forced)
    doc = source.open(document)
    try:
        for g in doc.pages:
            layer = reader.read(doc, g.number)
            verdict = judge.judge(layer, g)
            decision = router.decide(g, verdict, document.forced_pages.get(g.number),
                                     None)
            print(f"page {g.number}: {g.width:.1f} × {g.height:.1f} pt, rotation {g.rotation}°, "
                  f"UserUnit {g.user_unit}" + (f", image {g.source_pixels} px" if g.source_pixels else ""))
            print(f"  text layer: {len(layer.lines)} lines, {len(layer.words)} words, "
                  f"unmapped chars {layer.unmapped_chars}")
            print(f"  verdict: {verdict.verdict.value} ({verdict.reason}); route: {decision.route.value}")
            for line in layer.lines[: args.lines]:
                b = line.bbox
                print(f"    [{b.x0:6.1f} {b.y0:6.1f} {b.x1:6.1f} {b.y1:6.1f}] {line.text[:90]}")
            if args.render_dir:
                out = Path(args.render_dir)
                out.mkdir(parents=True, exist_ok=True)
                image = renderer.render(doc, g.number, args.dpi)
                (out / f"strana-{g.number:04d}.png").write_bytes(image.png)
    finally:
        doc.close()
    return 0


def convert(args: argparse.Namespace) -> int:
    from atr.pipeline import Pipeline, PipelineError

    cfg = config.load(args.config)
    try:
        out, para = Pipeline(cfg, config.build(cfg)).run_with_paradata(
            _document(args.file, args.forced, args.pages))
    except PipelineError as exc:
        print(json.dumps({"reason": exc.reason, "detail": exc.detail, "pages": exc.pages}), file=sys.stderr)
        return 2
    if args.pretty:
        # Human-readable output; the fingerprint in the paradata applies to the canonical form, not to this output.
        json.dump(out, sys.stdout, ensure_ascii=False, indent=1)
        print()
    else:
        # Exactly the bytes that the SHA-512 and contentSize in the paradata refer to.
        sys.stdout.buffer.write(canonical_json(out))
        sys.stdout.buffer.flush()
    if args.paradata:
        Path(args.paradata).write_text(json.dumps(para, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    registry.load_builtin_adapters()
    parser = argparse.ArgumentParser(prog="python -m atr")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("inspect", help="page geometry, text layer and route without models")
    p.add_argument("file")
    p.add_argument("--forced", nargs="*", help="forced pages, e.g. 3=needs_atr")
    p.add_argument("--lines", type=int, default=5, help="how many text layer lines to print")
    p.add_argument("--render-dir", help="save rendered pages as PNG")
    p.add_argument("--dpi", type=float, default=150)
    p.set_defaults(func=inspect)

    p = sub.add_parser("convert", help="the full pipeline according to the configuration")
    p.add_argument("file")
    p.add_argument("--config", default="config/pipeline.yaml")
    p.add_argument("--forced", nargs="*")
    p.add_argument("--pages", nargs="+", type=int,
                   help="read only these pages (they keep their numbers); every forced page must be one of them")
    p.add_argument("--paradata", help="save paradata to a file (JSON-LD)")
    p.add_argument("--pretty", action="store_true",
                   help="indented output for reading (does not match the fingerprint in the paradata)")
    p.set_defaults(func=convert)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except InputError as exc:
        print(f"{exc.reason}: {exc.detail}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
