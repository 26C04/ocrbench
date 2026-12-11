"""Read sheet images with the chosen pipeline (A3G) for the automation-harness web UI.

Usage (the web UI runs this for its OCR step)::

    uv run python -m scripts.read_for_harness IMAGE [IMAGE ...] --out report.json

``--pipeline`` picks another config (default ``pipelines/A3G-glm-ocr-header.json``).
Every image is one sheet page. The pipeline is built once and the pages are read in
order; the result is one harness report (``slips`` in the same order as the images,
see ``docs/edi-handover-format.md``), so the web UI shows and ships A3G's reading
exactly like its own. A page that is not ``ready`` becomes ``needs_review`` with
empty keys, and so does a page that could not be read at all (one bad page does not
cost the others). Only counts are printed: the sheet values go to the report file.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from ocrbench.cli import _build_pipeline_from
from ocrbench.handover import handover_record
from ocrbench.harness_report import harness_report, harness_slip, unread_slip
from ocrbench.preprocess import preprocess

DEFAULT_PIPELINE = Path("pipelines/A3G-glm-ocr-header.json")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pipeline", type=Path, default=DEFAULT_PIPELINE)
    arguments = parser.parse_args(argv)

    built = _build_pipeline_from(arguments.pipeline, confirm_cloud=False)
    pipeline_id = built.pipeline.pipeline_id
    slips = []
    failed = 0
    for image in arguments.images:
        try:
            result = built.pipeline.extract(preprocess(image))
            record = handover_record(result, pipeline_id=pipeline_id)
        except Exception as error:  # on hold for a person, never a guess
            failed += 1
            slips.append(unread_slip(source=image.name, reason=type(error).__name__))
            continue
        slips.append(harness_slip(record, source=image.name))
    report = harness_report(slips, pipeline_id=pipeline_id)
    arguments.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    ok = sum(slip["status"] == "ok" for slip in slips)
    print(f"{pipeline_id}: {len(slips)} page(s), {ok} ready, {failed} not read", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
