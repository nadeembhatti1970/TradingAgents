"""Execution audit: proposed orders vs broker fills."""

from __future__ import annotations

import json

import pytest

from tradingagents.execution_audit import scan_executions


def _report(tmp_path, name, payload):
    folder = tmp_path / "reports" / name / "6_execution"
    folder.mkdir(parents=True)
    (folder / "execution.md").write_text(
        "```json\n" + json.dumps(payload) + "\n```", encoding="utf-8"
    )


def _entries(*pairs):
    return [{"ticker": ticker, "date": date, "rating": rating} for ticker, date, rating in pairs]


@pytest.mark.unit
def test_reconciles_a_fill_and_its_slippage(tmp_path):
    _report(tmp_path, "AAPL_20260101_120000", {
        "status": "submitted", "side": "Buy", "limit_price": 100.0, "order_id": "1",
    })
    broker = {
        "orders": [{"order": {"id": 1, "status": "FILLED"}, "fill": {"price": 101.0, "quantity": 1}}],
        "pending": [],
    }
    summary = scan_executions(
        {"results_dir": str(tmp_path)}, _entries(("AAPL", "2026-01-01", "Buy")), broker
    )

    assert summary.proposals == 1
    assert summary.submitted == 1
    assert summary.filled == 1
    assert summary.fill_rate == 1.0
    assert summary.mean_slippage == pytest.approx(0.01)
    assert summary.rows[0].status == "filled"
    assert summary.rows[0].slippage == pytest.approx(0.01)
    assert "Execution audit" in "\n".join(summary.render())
    assert summary.as_dict()["filled"] == 1


@pytest.mark.unit
def test_classifies_rejected_missed_filtered_hold_and_no_position(tmp_path):
    _report(tmp_path, "AAPL_20260101_120000", {
        "status": "submitted", "side": "Buy", "limit_price": 100.0, "order_id": "1",
    })
    _report(tmp_path, "MSFT_20260101_120000", {
        "status": "submitted", "side": "Buy", "limit_price": 100.0, "order_id": "2",
    })
    _report(tmp_path, "NVDA_20260101_120000", {
        "status": "skipped", "reason": "Trend overlay: Buy -> Hold; no order was submitted.",
    })
    _report(tmp_path, "AMZN_20260101_120000", {
        "status": "skipped", "reason": "The final decision is Hold or has no trade action.",
    })
    _report(tmp_path, "GOOG_20260101_120000", {
        "status": "skipped", "reason": "There is no open long position to close.",
    })
    broker = {
        "orders": [
            {"order": {"id": 1, "status": "FILLED"}, "fill": {"price": 100.0, "quantity": 1}},
            {"order": {"id": 2, "status": "REJECTED"}, "fill": {}},
        ],
        "pending": [],
    }
    entries = _entries(
        ("AAPL", "2026-01-01", "Buy"),
        ("MSFT", "2026-01-01", "Buy"),
        ("NVDA", "2026-01-01", "Buy"),
        ("AMZN", "2026-01-01", "Hold"),
        ("GOOG", "2026-01-01", "Underweight"),
    )

    summary = scan_executions({"results_dir": str(tmp_path)}, entries, broker)

    assert summary.filled == 1
    assert summary.rejected == 1
    assert summary.missed == 1       # the rejected buy
    assert summary.filtered == 1     # trend overlay
    assert summary.hold == 1         # Hold rating
    assert summary.no_position == 1  # Underweight without a position


@pytest.mark.unit
def test_empty_reports_directory_is_empty_not_an_error(tmp_path):
    summary = scan_executions(
        {"results_dir": str(tmp_path)}, [], {"error": "T212 unavailable"}
    )
    assert summary.proposals == 0
    assert summary.broker_available is False
    assert summary.fill_rate is None
