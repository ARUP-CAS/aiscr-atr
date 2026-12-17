"""Paradata for the `atr/docproc-json` output: by what, from what and how the output was produced.

The shape follows RO-Crate Process Run Crate (https://w3id.org/ro/wfrun/process):
one `CreateAction` with instruments (`instrument`, each pipeline component separately
with version, licence and parameters), input (`object`) and result (`result`).
Run data that does not belong in the output (contract #17, item 3) lives here.

The result fingerprint is SHA-512 of the canonical serialization of the output (`canonical_json`):
UTF-8, no whitespace, key order preserved. Whoever stores the output stores exactly these bytes.
"""

from __future__ import annotations

import hashlib
import json

from atr import __version__
from atr.ports.types import DocumentResult, Route

CONTEXT = [
    "https://w3id.org/ro/crate/1.1/context",
    {"wfrun": "https://w3id.org/ro/terms/workflow-run#"},
]


def canonical_json(output: dict) -> bytes:
    return json.dumps(output, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def build(result: DocumentResult, output: dict) -> dict:
    doc = result.document
    data = canonical_json(output)
    routes: dict[str, int] = {}
    for page in result.pages:
        routes[page.decision.route.value] = routes.get(page.decision.route.value, 0) + 1

    instruments = []
    for n, c in enumerate(result.components):
        entry = {
            # the sequence number keeps @id unique even for several recognizers using the same model
            "@id": f"#component-{n:02d}-{c.port}",
            "@type": "SoftwareApplication",
            "name": c.name,
            "softwareVersion": c.version,
            "additionalType": c.port,
        }
        if c.licence:
            entry["license"] = c.licence
        if c.params:
            entry["wfrun:parameters"] = c.params
        instruments.append(entry)

    source = {"@id": "#source", "@type": "File", "name": doc.filename}
    if doc.sha512:
        source["sha512"] = doc.sha512
    if doc.mime_type:
        source["encodingFormat"] = doc.mime_type

    action = {
        "@id": "#atr-run",
        "@type": "CreateAction",
        "name": "ATR: document layout and text",
        "agent": {"@id": "#atr-service", "@type": "SoftwareApplication",
                  "name": "aiscr-atr", "softwareVersion": __version__},
        "instrument": instruments,
        "object": [source],
        "result": [{
            "@id": "#result",
            "@type": "File",
            "additionalType": "atr/docproc-json",
            "encodingFormat": "application/json",
            "contentSize": len(data),
            "sha512": hashlib.sha512(data).hexdigest(),
            "conformsTo": f"atr/docproc-json {output.get('version')}",
        }],
        "actionStatus": "CompletedActionStatus",
        "startTime": result.started_at,
        "endTime": result.finished_at,
        "wfrun:summary": {
            "pages": len(result.pages),
            "routes": routes,
            "forced_pages": {str(k): v for k, v in sorted(doc.forced_pages.items())},
            "recognized_blocks": sum(len(p.blocks) for p in result.pages
                                     if p.decision.route in (Route.OCR, Route.FORCED)),
        },
    }
    summary = action["wfrun:summary"]
    if doc.pages is not None:
        # The caller's selection: only these pages were read and are in the output.
        summary["selected_pages"] = sorted(set(doc.pages))
    classes = {
        str(p.geometry.number): {"label": p.page_class.label, "confidence": round(p.page_class.confidence, 4)}
        for p in result.pages
        if p.page_class is not None
    }
    if classes:
        # The optional page classifier's answer: run data, so here and not in the docproc 1.1 routing.
        summary["page_classes"] = classes
    if result.limits_applied:
        summary["limits_applied"] = result.limits_applied
    return {"@context": CONTEXT, "@graph": [action]}
