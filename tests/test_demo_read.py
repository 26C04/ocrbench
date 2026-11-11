"""Tests for the one-button demo reader (synthetic sheets only)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from scripts import demo_read
from tests.helpers import make_text_pdf_bytes
from tests.test_label_rules import _sheet_lines


def test_demo_reads_the_newest_sheet_and_writes_the_edi_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "a0r.json"
    config.write_text(
        json.dumps({"kind": "ocr_rules", "pipeline_id": "A0R", "ocr": {"engine": "pdf_text"}}),
        encoding="utf-8",
    )
    folder = tmp_path / "demo"
    folder.mkdir()
    old = folder / "old.pdf"
    old.write_bytes(make_text_pdf_bytes([["受注先 Unknown Corp"]]))
    os.utime(old, (time.time() - 60, time.time() - 60))
    (folder / "new.pdf").write_bytes(
        make_text_pdf_bytes([_sheet_lines("HR900000001", "900001-2026", "4PC")])
    )
    out_dir = tmp_path / "edi"

    args = ["--folder", str(folder), "--out-dir", str(out_dir), "--pipeline", str(config)]
    assert demo_read.main(args) == 0
    printed = capsys.readouterr().out
    assert "Reading new.pdf" in printed and "READY for the EDI" in printed
    assert "HR900000001" in printed and "EDI 手配番号: 900001" in printed
    report_path = Path((out_dir / "demo-latest.txt").read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["slips"][0]["status"] == "ok"
    assert report["slips"][0]["edi"]["order_no"] == "900001"

    os.utime(old, (time.time() + 60, time.time() + 60))
    assert demo_read.main(args) == 3
    assert "SENT TO A PERSON" in capsys.readouterr().out


def test_demo_needs_a_photo(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="No sheet photo"):
        demo_read.newest_sheet(tmp_path)
