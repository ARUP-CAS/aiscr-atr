"""Evaluate reading order against the region order in an eScriptorium export.

For each page: blocks from the layout service → overlap refinement → each
reading-order adapter. Annotated regions are paired with blocks (the block that
best covers the region) and for the paired items Kendall's tau is computed between
the annotated and the predicted order (1 = same, 0 = random, −1 = reversed).
A naive "top to bottom, left to right" variant is included for comparison.

Note: region order in eScriptorium is reliable only where annotators actually
ordered the regions; the result is therefore indicative.

  python scripts/eval_reading_order.py EXPORT_DIR [...] --layout-url http://127.0.0.1:18002
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import statistics
from pathlib import Path

import httpx
import yaml
from PIL import Image

from atr import config, registry
from atr.ports.types import BBox, BlockType, LayoutBlock, PageGeometry

ROOT = Path(__file__).resolve().parent.parent


def kendall(seq: list[int]) -> float | None:
    n = len(seq)
    if n < 3:
        return None
    concordant = discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            if seq[i] < seq[j]:
                concordant += 1
            elif seq[i] > seq[j]:
                discordant += 1
    total = concordant + discordant
    return (concordant - discordant) / total if total else None


def overlap(a: BBox, b: BBox) -> float:
    return a.intersection(b) / min(a.area, b.area) if min(a.area, b.area) > 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("exports", nargs="+", type=Path)
    ap.add_argument("--layout-url", default="http://127.0.0.1:18002")
    ap.add_argument("--min-overlap", type=float, default=0.5)
    args = ap.parse_args()

    registry.load_builtin_adapters()
    # The model-class to block-type map lives only in the pipeline config so the two cannot diverge.
    raw = yaml.safe_load(config._expand((ROOT / "config" / "pipeline.yaml").read_text(encoding="utf-8")))
    labels = raw["ports"]["layout"]["params"]["label_map"]
    refiner = registry.create("layout_refiner", "overlaps")
    orders = {"model": registry.create("reading_order", "model"),
              "xycut": registry.create("reading_order", "xycut")}
    client = httpx.Client(timeout=120)
    scores: dict[str, list[float]] = {name: [] for name in [*orders, "top-down"]}
    gt_vs_topdown: list[float] = []

    for export in args.exports:
        for line in (export / "parts.jsonl").open(encoding="utf-8"):
            part = json.loads(line)
            path = export / part["image"]["filename"]
            if not path.is_file():
                continue
            img = Image.open(path)
            img.seek(0)
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="PNG")
            resp = client.post(f"{args.layout_url}/predict",
                               json={"image_png_base64": base64.b64encode(buf.getvalue()).decode()})
            resp.raise_for_status()
            geometry = PageGeometry(1, img.width, img.height, 0)  # pixels suffice, ratios do not change
            blocks = [LayoutBlock(BlockType(labels.get(b["label"], "other")), BBox(*b["bbox_px"]),
                                  b["confidence"], b["order"]) for b in resp.json()["blocks"]]
            blocks = refiner.refine(blocks, geometry)

            regions = sorted(part["regions"], key=lambda r: r["order"])
            gt = [(r["order"], BBox(*r["bbox"])) for r in regions if r["bbox"][2] > r["bbox"][0]]
            topdown = sorted(range(len(gt)), key=lambda i: (gt[i][1].y0, gt[i][1].x0))
            tau = kendall([gt[i][0] for i in topdown])
            if tau is not None:
                gt_vs_topdown.append(tau)

            variants = {name: o.order(blocks, geometry) for name, o in orders.items()}
            variants["top-down"] = sorted(blocks, key=lambda b: (b.bbox.y0, b.bbox.x0))
            for name, ordered in variants.items():
                seq, used = [], set()
                for block in ordered:
                    best = max(((overlap(block.bbox, box), o) for o, box in gt), default=(0, None))
                    if best[0] >= args.min_overlap and best[1] not in used:
                        used.add(best[1])
                        seq.append(best[1])
                tau = kendall(seq)
                if tau is not None:
                    scores[name].append(tau)

    print(f"Pages with at least 3 paired regions: {len(scores['model'])}")
    print(f"Annotated order vs. top-down (how closely annotation follows position): "
          f"{statistics.mean(gt_vs_topdown):.3f}")
    print(f"\n{'reading order':14s} {'mean τ':>9s} {'median τ':>9s} {'pages τ<0.9':>12s}")
    for name, values in scores.items():
        print(f"{name:14s} {statistics.mean(values):9.3f} {statistics.median(values):9.3f} "
              f"{sum(v < 0.9 for v in values):12d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
