"""Preflight: fail fast when prices or the broker are unavailable."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from cli import main as cli_main


class _FakeT212:
    @classmethod
    def from_env(cls, mode):
        return cls()

    def account_summary(self):
        return {"currency": "GBP", "cash": {"availableToTrade": 10.0}}

    def positions(self):
        return [{"instrument": {"ticker": "RRl_EQ"}}]

    def pending_orders(self):
        return [{"id": 1}]


@pytest.mark.unit
def test_preflight_passes_when_prices_and_broker_are_available(monkeypatch):
    import tradingagents.brokers.trading212 as broker
    import tradingagents.dataflows.vendors.yahoo.market as market

    monkeypatch.setattr(market, "get_closes", lambda *args, **kwargs: [1, 2, 3])
    monkeypatch.setattr(broker.Trading212Client, "from_env", _FakeT212.from_env)
    result = CliRunner().invoke(cli_main.app, ["preflight", "--ticker", "ISF.L"])

    assert result.exit_code == 0, result.output
    assert "Preflight: Yahoo prices OK" in result.output
    assert "Preflight: Trading 212 OK" in result.output


@pytest.mark.unit
def test_preflight_fails_when_prices_are_unavailable(monkeypatch):
    import tradingagents.dataflows.vendors.yahoo.market as market

    def fail(*args, **kwargs):
        raise RuntimeError("no prices")

    monkeypatch.setattr(market, "get_closes", fail)
    result = CliRunner().invoke(cli_main.app, ["preflight", "--skip-broker"])

    assert result.exit_code == 1
    assert "Preflight failed: Yahoo prices unavailable" in result.output


@pytest.mark.unit
def test_preflight_fails_when_broker_is_unavailable(monkeypatch):
    import tradingagents.brokers.trading212 as broker
    import tradingagents.dataflows.vendors.yahoo.market as market

    monkeypatch.setattr(market, "get_closes", lambda *args, **kwargs: [1, 2, 3])

    def fail(*args, **kwargs):
        raise RuntimeError("T212 down")

    monkeypatch.setattr(broker.Trading212Client, "from_env", fail)
    result = CliRunner().invoke(cli_main.app, ["preflight"])

    assert result.exit_code == 1
    assert "Trading 212 unavailable" in result.output
