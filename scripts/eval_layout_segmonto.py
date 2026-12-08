"""Evaluate the layout service against SegmOnto annotations from an eScriptorium export.

For each page of the export (parts.jsonl + images) it sends the original image to
`POST {layout_url}/predict` and compares the blocks with manually annotated regions.
Result for each annotated region:
  match   – some block covers it with IoU ≥ --iou;
  split   – blocks lying inside it cover it together (the model splits more finely);
  wider   – it lies inside a larger block (e.g. a form field in a table); its text is read with it;
  missing – none of the above; the region's text would be lost in OCR.

Usage:
  python scripts/eval_layout_segmonto.py EXPORT_DIR [EXPORT_DIR ...] --layout-url http://127.0.0.1:18002
"""

from __future__ import annotations

import argparse
import base64
import collections
import io
import json
import sys
import time
from pathlib import Path

import httpx
from PIL import Image

# SegmOnto zone → evaluation group (what we expect from layout)
GROUPS = {
    "MainZone-Head": "heading",
    "MainZone-HeadStructured": "heading",
    "RunningTitleZone": "header/footer",
    "NumberingZone": "header/footer",
    "MainZone-P": "paragraph",
    "MainZone-PStructured": "paragraph",
    "MainZone-PStyled": "paragraph",
    "MainZone-Ab": "paragraph",
    "MainZone-Item": "paragraph",
    "MainZone-Signed": "signature/date/address",
    "MainZone-Dateline": "signature/date/address",
    "MainZone-Address": "signature/date/address",
    "MarginTextZone-ManuscriptAddendum": "handwritten addendum",
    "MarginTextZone-PStructured": "margin",
    "MarginTextZone-Ab": "margin",
    "MarginTextZone-PStyled": "margin",
    "FormZone": "form",
    "FormZone-Head": "form",
    "FormZone-Part": "form",
    "FormZone-Field": "form field",
    "TableZone": "table",
    "TableZone-Head": "table",
    "GraphicZone": "figure/stamp",
    "GraphicZone-Decoration": "figure/stamp",
    "StampZone": "figure/stamp",
}


def iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def inside(inner, outer) -> float:
    """Fraction of the area of `inner` that lies in `outer`."""
    w = min(inner[2], outer[2]) - max(inner[0], outer[0])
    h = min(inner[3], outer[3]) - max(inner[1], outer[1])
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return (w * h / area) if w > 0 and h > 0 and area > 0 else 0.0


def covered(gt, preds, cover: float) -> float:
    """How much of the region's area is covered by blocks lying inside it (rough estimate, overlaps not subtracted)."""
    area = (gt[2] - gt[0]) * (gt[3] - gt[1])
    if area <= 0:
        return 0.0
    total = 0.0
    for p in preds:
        if inside(p, gt) >= cover:
            w = min(p[2], gt[2]) - max(p[0], gt[0])
            h = min(p[3], gt[3]) - max(p[1], gt[1])
            total += max(w, 0) * max(h, 0)
    return min(total / area, 1.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("exports", nargs="+", type=Path)
    ap.add_argument("--layout-url", default="http://127.0.0.1:18002")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--cover", type=float, default=0.8)
    ap.add_argument("--min-covered", type=float, default=0.6)
    ap.add_argument("--limit", type=int, default=0, help="at most this many pages from each export")
    ap.add_argument("--out", type=Path, help="save per-page details (JSON)")
    ap.add_argument("--only", type=Path,
                    help="file with image names (without extension, one per line); skip other pages, "
                         "e.g. pages the model did not see in training")
    args = ap.parse_args()

    client = httpx.Client(timeout=120)
    stats = collections.defaultdict(lambda: collections.Counter())
    pred_labels = collections.Counter()
    matched_labels = collections.defaultdict(collections.Counter)
    details, times = [], []

    only = ({line.strip() for line in args.only.read_text(encoding="utf-8").splitlines() if line.strip()}
            if args.only else None)
    for export in args.exports:
        parts = [json.loads(line) for line in (export / "parts.jsonl").open(encoding="utf-8")]
        if only is not None:
            parts = [p for p in parts if p["image"]["filename"].rsplit(".", 1)[0] in only]
        for part in parts[: args.limit or None]:
            path = export / part["image"]["filename"]
            if not path.is_file():
                print(f"missing image {path.name}", file=sys.stderr)
                continue
            img = Image.open(path)
            img.seek(0)
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="PNG")
            t = time.time()
            resp = client.post(f"{args.layout_url}/predict",
                               json={"image_png_base64": base64.b64encode(buf.getvalue()).decode()})
            resp.raise_for_status()
            times.append(time.time() - t)
            blocks = resp.json()["blocks"]
            preds = [b["bbox_px"] for b in blocks]
            pred_labels.update(b["label"] for b in blocks)

            page = {"file": path.name, "export": export.name, "regions": []}
            for region in part["regions"]:
                zone = (region.get("typology") or {}).get("name") or "Undefined"
                group = GROUPS.get(zone, "other")
                gt = region["bbox"]
                best, best_label = max(((iou(gt, b["bbox_px"]), b["label"]) for b in blocks), default=(0.0, None))
                cov = covered(gt, preds, args.cover)
                if best >= args.iou:
                    result = "match"
                elif cov >= args.min_covered:
                    result = "split"
                elif any(inside(gt, p) >= args.cover for p in preds):
                    result = "wider"  # text is read as part of a larger block (table, form)
                else:
                    result = "missing"
                stats[group][result] += 1
                if result == "match":
                    matched_labels[group][best_label] += 1
                page["regions"].append({"zone": zone, "bbox": gt, "best_iou": round(best, 3),
                                        "covered": round(cov, 3), "result": result})
            details.append(page)
            print(f"{export.name[:22]} {path.name}: {len(part['regions'])} regions, {len(preds)} blocks",
                  file=sys.stderr)

    print(f"\nPages: {len(details)}, mean layout time: {sum(times) / max(len(times), 1):.2f} s\n")
    print(f"{'group':24s} {'regions':>8s} {'match':>7s} {'split':>8s} {'wider':>9s} {'missing':>7s} {'covered':>8s}")
    total = collections.Counter()
    for group, c in sorted(stats.items(), key=lambda kv: -sum(kv[1].values())):
        n = sum(c.values())
        total.update(c)
        found = 1 - c["missing"] / n
        print(f"{group:24s} {n:8d} {c['match']:7d} {c['split']:8d} {c['wider']:9d} {c['missing']:7d} "
              f"{found:8.0%}")
    n = sum(total.values())
    print(f"{'total':24s} {n:8d} {total['match']:7d} {total['split']:8d} {total['wider']:9d} "
          f"{total['missing']:7d} {1 - total['missing'] / n:8.0%}")
    print("\nBlock class of matches (most common):")
    for group, c in sorted(matched_labels.items(), key=lambda kv: -sum(kv[1].values())):
        print(f"  {group:24s} " + ", ".join(f"{k} {v}" for k, v in c.most_common(4)))
    print("\nModel classes:", ", ".join(f"{k} {v}" for k, v in pred_labels.most_common()))
    if args.out:
        args.out.write_text(json.dumps(details, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
