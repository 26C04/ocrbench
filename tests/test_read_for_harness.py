"""Tests for the web UI's A3G reader (synthetic sheets only)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import read_for_harness
from tests.helpers import make_text_pdf_bytes
from tests.test_label_rules import _sheet_lines


def test_reads_every_page_in_order_into_one_harness_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "a0r.json"
    config.write_text(
        json.dumps({"kind": "ocr_rules", "pipeline_id": "A0R", "ocr": {"engine": "pdf_text"}}),
        encoding="utf-8",
    )
    good = tmp_path / "good.pdf"
    good.write_bytes(make_text_pdf_bytes([_sheet_lines("HR900000001", "900001-2026", "4PC")]))
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(make_text_pdf_bytes([["受注先 Unknown Corp"]]))
    out = tmp_path / "report.json"

    args = [str(good), str(bad), "--out", str(out), "--pipeline", str(config)]
    assert read_for_harness.main(args) == 0
    captured = capsys.readouterr()
    assert "HR900000001" not in captured.out + captured.err  # values only in the file
    assert "2 page(s), 1 ready, 0 not read" in captured.err
    report = json.loads(out.read_text(encoding="utf-8"))
    assert [s["source"] for s in report["slips"]] == ["good.pdf", "bad.pdf"]
    assert [s["status"] for s in report["slips"]] == ["ok", "needs_review"]
    assert report["slips"][0]["edi"]["order_no"] == "900001"
    assert report["slips"][1]["edi"]["order_no"] is None


def test_a_page_that_cannot_be_read_is_on_hold_and_the_others_still_come_back(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "a0r.json"
    config.write_text(
        json.dumps({"kind": "ocr_rules", "pipeline_id": "A0R", "ocr": {"engine": "pdf_text"}}),
        encoding="utf-8",
    )
    good = tmp_path / "good.pdf"
    good.write_bytes(make_text_pdf_bytes([_sheet_lines("HR900000001", "900001-2026", "4PC")]))
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not a pdf")
    out = tmp_path / "report.json"

    assert (
        read_for_harness.main(
            [str(broken), str(good), "--out", str(out), "--pipeline", str(config)]
        )
        == 0
    )
    assert "2 page(s), 1 ready, 1 not read" in capsys.readouterr().err
    slips = json.loads(out.read_text(encoding="utf-8"))["slips"]
    assert [s["status"] for s in slips] == ["needs_review", "ok"]
    assert slips[0]["source"] == "broken.pdf" and slips[0]["review_reasons"][0].startswith(
        "not read: "
    )
    assert all(v is None for v in slips[0]["edi"].values())
