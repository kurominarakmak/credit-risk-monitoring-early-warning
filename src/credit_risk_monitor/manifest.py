"""Create a reproducible, non-sensitive manifest of local source files."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

from .ingest import discover_vintages
from .layout import RELEASE_LABEL


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_manifest(raw_dir: str | Path, output_path: str | Path) -> dict[str, object]:
    """Hash paired sample files without copying or recording private paths."""
    files = []
    for vintage in discover_vintages(raw_dir):
        for kind, path in [("origination", vintage.origination), ("performance", vintage.performance)]:
            files.append(
                {
                    "vintage": vintage.year,
                    "kind": kind,
                    "filename": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
    report: dict[str, object] = {
        "release": RELEASE_LABEL,
        "generated_at": date.today().isoformat(),
        "source": "Freddie Mac Single-Family Loan-Level Dataset sample",
        "vintages": sorted({int(item["vintage"]) for item in files}),
        "files": files,
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return {"manifest_path": str(output.resolve()), "files": len(files), "vintages": report["vintages"]}
