"""One-button demo: read the newest sheet photo and hand it to the EDI script.

Usage (the ``demo\\1_read_sheet.bat`` double-click runs this)::

    uv run python -m scripts.demo_read [--folder C:\\incoming\\demo] [--out-dir C:\\edi]

Reads the newest photo or PDF in ``--folder`` with the chosen pipeline
(A3G by default), prints the 4 EDI fields in large plain text with the time
taken, and writes a harness report (``demo-<time>.json``) that Fuke's
``harness ship`` reads. For live demos on the local PC only: it shows the
sheet's values on screen.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from ocrbench.cli import _build_pipeline_from
from ocrbench.handover import handover_record
from ocrbench.harness_report import harness_report, harness_slip
from ocrbench.preprocess import preprocess

_SUFFIXES = (".jpg", ".jpeg", ".png", ".pdf")
_ROWS = (
    ("Customer", "受注先", "customer"),
    ("Part no.", "部番", "part_no"),
    ("Order no.", "受注No", "order_no"),
    ("Quantity", "個数", "quantity"),
)


def newest_sheet(folder: Path) -> Path:
    files = [p for p in folder.iterdir() if p.suffix.lower() in _SUFFIXES]
    if not files:
        raise SystemExit(f"No sheet photo found in {folder}")
    return max(files, key=lambda p: p.stat().st_mtime)


def render(record: dict[str, Any], pipeline_id: str, seconds: float, out: Path) -> str:
    line = "=" * 60
    rows = [line, f"  {pipeline_id}: read on this PC, no cloud        {seconds:.1f} s", "-" * 60]
    for label, jp, key in _ROWS:
        value = record["fields"].get(key)
        rows.append(f"  {label:<10} {jp:<5}  {value if value is not None else '(not sure)'}")
    if record["edi"].get("order_no_without_year"):
        rows.append(f"  {'':<10} {'':<5}  EDI 手配番号: {record['edi']['order_no_without_year']}")
    rows.append("-" * 60)
    if record["ready"]:
        rows.append("  READY for the EDI: all checks passed")
    else:
        rows.append("  SENT TO A PERSON: not sure about")
        rows.extend(f"    - {reason}" for reason in record["review_reasons"])
    rows += [f"  File for the EDI script: {out}", line]
    return "\n".join(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", type=Path, default=Path(r"C:\incoming\demo"))
    parser.add_argument("--out-dir", type=Path, default=Path(r"C:\edi"))
    parser.add_argument("--pipeline", type=Path, default=Path("pipelines/A3G-glm-ocr-header.json"))
    arguments = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    sheet = newest_sheet(arguments.folder)
    print(f"Reading {sheet.name} ...", flush=True)
    built = _build_pipeline_from(arguments.pipeline, confirm_cloud=False)
    result = built.pipeline.extract(preprocess(sheet))
    record = handover_record(result, pipeline_id=built.pipeline.pipeline_id)

    arguments.out_dir.mkdir(parents=True, exist_ok=True)
    out = arguments.out_dir / f"demo-{datetime.now():%Y%m%d-%H%M%S}.json"
    report = harness_report(
        [harness_slip(record, source=sheet.name)], pipeline_id=built.pipeline.pipeline_id
    )
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (arguments.out_dir / "demo-latest.txt").write_text(str(out), encoding="utf-8")
    print(render(record, built.pipeline.pipeline_id, result.total_ms / 1000, out))
    return 0 if record["ready"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
