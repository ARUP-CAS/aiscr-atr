"""Write the service OpenAPI spec to docs/openapi.json (acceptance criterion of aiscr-atr#2).

  python scripts/export_openapi.py          # writes
  python scripts/export_openapi.py --check  # checks that the file matches the code (CI)
"""

from __future__ import annotations

import sys
from pathlib import Path

from atr.api.app import openapi_bytes

OUT = Path(__file__).resolve().parent.parent / "docs" / "openapi.json"


def main() -> int:
    spec = openapi_bytes().decode("utf-8")
    if "--check" in sys.argv:
        if not OUT.is_file() or OUT.read_text(encoding="utf-8") != spec:
            print("docs/openapi.json does not match the code; run python scripts/export_openapi.py", file=sys.stderr)
            return 1
        return 0
    OUT.write_text(spec, encoding="utf-8")
    print(f"written {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
