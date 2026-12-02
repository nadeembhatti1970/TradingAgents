"""Walk-forward portfolio simulation and instrument-aware costs."""

from __future__ import annotations

import pandas as pd
import pytest

from tradingagents.costs import CostModel
from tradingagents.portfolio_sim import SimulationPolicy, build_simulation


def _prices():
    index = pd.date_range("2026-01-01", periods=10, freq="D")
    a = pd.Series([100 + i for i in range(10)], index=index)
    b = pd.Series([100 - i for i in range(10)], index=index)
    benchmark = pd.Series([100 + i / 2 for i in range(10)], index=index)
    return {"A": a, "B": b}, benchmark


def _entry(date, ticker, rating):
    return {"date": date, "ticker": ticker, "rating": rating}


@pytest.mark.unit
def test_underweight_is_a_partial_reduction_for_an_existing_holding():
    prices, benchmark = _prices()
    entries = [
        _entry("2026-01-01", "A", "Buy"),
        _entry("2026-01-01", "B", "Hold"),
        _entry("2026-01-05", "A", "Underweight"),
        _entry("2026-01-05", "B", "Hold"),
    ]
    policy = SimulationPolicy(initial_cash=10_000, max_position=1.0)

    result = build_simulation(entries, prices, benchmark, policy)

    a_trades = [trade for trade in result.trades if trade.ticker == "A"]
    assert a_trades[0].side == "Buy"
    assert any(trade.side == "Sell" for trade in a_trades)
    assert result.trades  # partial trim, not a complete exit


@pytest.mark.unit
def test_underweight_without_a_position_does_not_open_a_long():
    prices, benchmark = _prices()
    result = build_simulation(
        [_entry("2026-01-01", "A", "Underweight")],
        prices, benchmark, SimulationPolicy(initial_cash=10_000),
    )
    assert result.trades == []
    assert result.final_equity == pytest.approx(10_000, abs=1.0)


@pytest.mark.unit
def test_costs_are_instrument_aware():
    costs = CostModel()
    assert costs.suffix("AZN.L") == ".L"
    assert costs.suffix("AAPL") == ""
    assert costs.one_way("AZN.L", "Buy") == pytest.approx(0.006)
    assert costs.one_way("AZN.L", "Sell") == pytest.approx(0.001)
    assert costs.round_trip("AZN.L") == pytest.approx(0.007)
    assert costs.round_trip("AAPL") == pytest.approx(0.005)
    assert costs.llm_cost() == pytest.approx(0.077 * 0.79)
    assert "stamp" in costs.describe()


@pytest.mark.unit
def test_simulation_reports_return_drawdown_turnover_and_holdout():
    prices, benchmark = _prices()
    entries = [
        _entry("2026-01-01", "A", "Buy"),
        _entry("2026-01-01", "B", "Underweight"),
    ]
    result = build_simulation(
        entries, prices, benchmark,
        SimulationPolicy(initial_cash=10_000, max_position=1.0, holdout_fraction=0.2),
    )

    assert result.final_equity > 0
    assert result.fees > 0
    assert result.turnover > 0
    assert 0 <= result.average_exposure <= 1
    assert set(result.holdout) == {"return", "benchmark", "equal", "alpha", "alpha_vs_equal"}
    assert "Walk-forward portfolio simulation" in result.render()
    assert result.as_dict()["policy"]["initial_cash"] == 10_000


@pytest.mark.unit
def test_no_trade_threshold_can_suppress_rebalancing():
    prices, benchmark = _prices()
    result = build_simulation(
        [_entry("2026-01-01", "A", "Buy")],
        prices, benchmark,
        SimulationPolicy(initial_cash=10_000, no_trade_bps=100_000),
    )
    assert result.trades == []
    assert result.turnover == 0
