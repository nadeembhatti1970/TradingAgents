"""Execution audit: proposed order, actual fill, slippage and missed signals.

The reports record what the desk proposed; the broker records what actually
filled. Reconciliation needs both: a proposal that never reached the market is
a missed signal, and a fill away from the limit is slippage. This module scans
the saved report trees and the Trading 212 order history to make both visible.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import fmean

from tradingagents.brokers.trading212 import action_for_rating


@dataclass
class ExecutionRow:
    ticker: str
    date: str
    side: str
    status: str  # filled / rejected / pending / skipped / error / submitted
    proposed_limit: float | None = None
    filled_price: float | None = None
    filled_quantity: float | None = None
    slippage: float | None = None
    reason: str | None = None
    order_id: str | None = None
    rating: str | None = None
    action: str | None = None
    trend: str | None = None


@dataclass
class ExecutionSummary:
    proposals: int
    submitted: int
    filled: int
    rejected: int
    pending: int
    skipped: int
    errors: int
    missed: int
    filtered: int
    no_position: int
    hold: int
    duplicates: int
    fill_rate: float | None
    mean_slippage: float | None
    rows: list[ExecutionRow] = field(default_factory=list)
    reasons: dict[str, int] = field(default_factory=dict)
    broker_available: bool = False

    def as_dict(self) -> dict:
        return {
            "proposals": self.proposals,
            "submitted": self.submitted,
            "filled": self.filled,
            "rejected": self.rejected,
            "pending": self.pending,
            "skipped": self.skipped,
            "errors": self.errors,
            "missed": self.missed,
            "filtered": self.filtered,
            "no_position": self.no_position,
            "hold": self.hold,
            "duplicates": self.duplicates,
            "fill_rate": self.fill_rate,
            "mean_slippage": self.mean_slippage,
            "broker_available": self.broker_available,
            "reasons": self.reasons,
            "rows": [asdict(row) for row in self.rows],
        }

    def render(self) -> list[str]:
        lines = [
            "## Execution audit",
            f"- Broker fills available: {'yes' if self.broker_available else 'no'}",
            (
                f"- Proposals: {self.proposals}; submitted: {self.submitted}; filled: {self.filled}; "
                f"rejected: {self.rejected}; pending: {self.pending}; skipped: {self.skipped}; "
                f"errors: {self.errors}."
            ),
        ]
        if self.fill_rate is not None:
            slip = (
                f"{self.mean_slippage * 10000:+.0f} bps"
                if self.mean_slippage is not None else "n/a"
            )
            lines.append(
                f"- Fill rate: {self.fill_rate:.0%} of submitted; mean fill slippage: {slip}."
            )
        lines.append(
            f"- Missed signals: {self.missed}; filtered by trend: {self.filtered}; "
            f"no position: {self.no_position}; Hold: {self.hold}; duplicates: {self.duplicates}."
        )
        if self.reasons:
            top = sorted(self.reasons.items(), key=lambda item: item[1], reverse=True)[:5]
            lines.append("- Top reasons: " + " · ".join(f"{count}× {text}" for text, count in top))
        lines.append("")
        lines.extend([
            "| Ticker | Date | Side | Proposed | Fill | Slip | Status | Reason |",
            "|---|---|---|---:|---:|---:|---|---|",
        ])
        for row in self.rows:
            proposed = "n/a" if row.proposed_limit is None else f"{row.proposed_limit:g}"
            filled = "n/a" if row.filled_price is None else f"{row.filled_price:g}"
            slip = "n/a" if row.slippage is None else f"{row.slippage * 10000:+.0f} bps"
            reason = (row.reason or "")[:80]
            lines.append(
                f"| {row.ticker} | {row.date} | {row.side or '—'} | {proposed} | {filled} | "
                f"{slip} | {row.status} | {reason} |"
            )
        if len(self.rows) > 40:
            lines.append(f"| … | | | | | | | {len(self.rows) - 40} more rows |")
        lines.append("")
        return lines


def _execution_json(text: str) -> dict | None:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start:end + 1])
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _report_key(name: str) -> tuple[str, str] | None:
    parts = name.rsplit("_", 2)
    if len(parts) != 3:
        return None
    ticker, stamp, _time = parts
    if len(stamp) != 8 or not stamp.isdigit():
        return None
    return ticker, f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}"


def _slippage(side: str, limit, fill) -> float | None:
    if limit is None or fill is None:
        return None
    try:
        limit_value, fill_value = float(limit), float(fill)
    except (TypeError, ValueError):
        return None
    if limit_value <= 0:
        return None
    if side.lower().startswith("buy"):
        return (fill_value - limit_value) / limit_value
    return (limit_value - fill_value) / limit_value


def scan_executions(config: dict, entries: list[dict], broker: dict | None) -> ExecutionSummary:
    """Reconcile report proposals with Trading 212 fills and classify the gaps."""
    reports = Path(config["results_dir"]) / "reports"
    rows: list[ExecutionRow] = []
    if not reports.is_dir():
        return ExecutionSummary(
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, None, None, [], {}, False
        )

    ratings = {
        (str(entry.get("ticker")), str(entry.get("date"))): str(entry.get("rating") or "")
        for entry in entries
    }
    broker_available = bool(broker and "error" not in broker)
    broker_orders: dict[str, tuple[dict, dict]] = {}
    pending: list[dict] = []
    if broker_available:
        for item in broker.get("orders") or []:
            order = item.get("order") or {}
            fill = item.get("fill") or {}
            order_id = str(order.get("id"))
            if order_id:
                broker_orders[order_id] = (order, fill)
        pending = broker.get("pending") or []

    counts: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    for path in sorted(item for item in reports.iterdir() if item.is_dir()):
        execution_file = path / "6_execution" / "execution.md"
        if not execution_file.is_file():
            continue
        payload = _execution_json(execution_file.read_text(encoding="utf-8"))
        key = _report_key(path.name)
        if payload is None or key is None:
            continue
        ticker, date = key
        rating = ratings.get((ticker, date))
        action = action_for_rating(rating or "")
        status = str(payload.get("status") or "?")
        side = str(payload.get("side") or "")
        limit = payload.get("limit_price")
        order_id = str(payload["order_id"]) if payload.get("order_id") is not None else None
        order, fill = broker_orders.get(order_id or "", ({}, {}))
        order_status = str(order.get("status") or "").upper()
        fill_price = fill.get("price")
        filled = order_status == "FILLED" or fill_price is not None
        rejected = order_status == "REJECTED"
        pending_order = order_status in ("NEW", "PENDING") or any(
            str(item.get("id")) == order_id for item in pending
        )
        reason = str(payload.get("reason") or "")
        lower = reason.lower()

        if status == "submitted":
            counts["submitted"] += 1
        elif status == "skipped":
            counts["skipped"] += 1
        elif status == "error":
            counts["errors"] += 1
        if filled:
            counts["filled"] += 1
        if rejected:
            counts["rejected"] += 1
        if pending_order:
            counts["pending"] += 1

        if filled:
            classification = "filled"
        elif pending_order:
            classification = "pending"
        elif rejected:
            classification = "rejected"
        elif status == "error":
            classification = "error"
        elif status == "skipped":
            classification = "skipped"
        else:
            classification = "submitted"

        if str(rating or "") == "Hold" and not filled:
            counts["hold"] += 1
        if action and not filled and not pending_order:
            if "trend overlay" in lower:
                counts["filtered"] += 1
            elif "final decision is hold" in lower:
                counts["hold"] += 1
            elif "no open long position" in lower:
                counts["no_position"] += 1
            elif "already submitted" in lower:
                counts["duplicates"] += 1
            else:
                counts["missed"] += 1

        rows.append(ExecutionRow(
            ticker=ticker,
            date=date,
            side=side,
            status=classification,
            proposed_limit=limit if isinstance(limit, (int, float)) else None,
            filled_price=fill_price if isinstance(fill_price, (int, float)) else None,
            filled_quantity=fill.get("quantity"),
            slippage=_slippage(side, limit, fill_price),
            reason=reason or None,
            order_id=order_id,
            rating=rating,
            action=action,
            trend=payload.get("trend") if isinstance(payload.get("trend"), str) else None,
        ))
        if reason:
            reasons[reason[:160]] += 1

    submitted = counts["submitted"]
    filled = counts["filled"]
    slips = [row.slippage for row in rows if row.slippage is not None]
    return ExecutionSummary(
        proposals=len(rows),
        submitted=submitted,
        filled=filled,
        rejected=counts["rejected"],
        pending=counts["pending"],
        skipped=counts["skipped"],
        errors=counts["errors"],
        missed=counts["missed"],
        filtered=counts["filtered"],
        no_position=counts["no_position"],
        hold=counts["hold"],
        duplicates=counts["duplicates"],
        fill_rate=(filled / submitted) if submitted else None,
        mean_slippage=fmean(slips) if slips else None,
        rows=rows,
        reasons=dict(reasons),
        broker_available=broker_available,
    )
