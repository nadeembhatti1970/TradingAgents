"""Walk-forward portfolio simulator with cash, positions and real costs.

The decision backtest scores independent ticker/date cells. This carries one
cash balance and one set of positions through time, applies target weights,
partial Underweight reductions, fees, spread, slippage and the LLM spend, and
reports net return, drawdown, turnover, exposure and a holdout split.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pandas as pd

from tradingagents.costs import CostModel
from tradingagents.trend import apply_trend_overlay, rating_weight, trend_state


@dataclass(frozen=True)
class SimulationPolicy:
    initial_cash: float = 10_000.0
    max_invested: float = 1.0
    max_position: float = 0.15
    no_trade_bps: float = 25.0
    trend_overlay: bool = False
    holdout_fraction: float = 0.20
    cost_model: CostModel = field(default_factory=CostModel)


@dataclass
class Trade:
    date: str
    ticker: str
    side: str
    quantity: float
    price: float
    value: float
    fee: float
    reason: str = ""


@dataclass
class SimulationResult:
    dates: list[str]
    equity: list[float]
    benchmark: list[float]
    equal_weight: list[float]
    initial_cash: float
    final_equity: float
    total_return: float
    benchmark_return: float
    equal_weight_return: float
    alpha: float
    alpha_vs_equal: float
    max_drawdown: float
    average_exposure: float
    turnover: float
    fees: float
    llm_cost: float
    trades: list[Trade]
    holdout: dict
    policy: SimulationPolicy

    def as_dict(self) -> dict:
        policy = asdict(self.policy)
        policy["cost_model"] = asdict(self.policy.cost_model)
        return {
            **{key: getattr(self, key) for key in (
                "dates", "equity", "benchmark", "equal_weight", "initial_cash",
                "final_equity", "total_return", "benchmark_return",
                "equal_weight_return", "alpha", "alpha_vs_equal", "max_drawdown",
                "average_exposure", "turnover", "fees", "llm_cost", "holdout",
            )},
            "policy": policy,
            "trades": [asdict(trade) for trade in self.trades],
        }

    def render(self) -> str:
        lines = [
            "# Walk-forward portfolio simulation",
            "",
            f"- Period: {self.dates[0]} to {self.dates[-1]}",
            f"- Initial cash: {self.initial_cash:,.2f}",
            f"- Final equity: {self.final_equity:,.2f}",
            (
                f"- Total return: {self.total_return:+.2%}; benchmark "
                f"{self.benchmark_return:+.2%}; alpha {self.alpha:+.2%}"
            ),
            (
                f"- Equal-weight buy-and-hold: {self.equal_weight_return:+.2%}; "
                f"alpha vs equal {self.alpha_vs_equal:+.2%}"
            ),
            (
                f"- Max drawdown: {self.max_drawdown:.2%}; average exposure: "
                f"{self.average_exposure:.1%}; turnover: {self.turnover:.2f}x"
            ),
            f"- Fees: {self.fees:,.2f}; LLM: {self.llm_cost:,.2f}; trades: {len(self.trades)}",
            "",
            "## Holdout",
            f"- Return {self.holdout.get('return', 0):+.2%}; benchmark "
            f"{self.holdout.get('benchmark', 0):+.2%}; equal "
            f"{self.holdout.get('equal', 0):+.2%}.",
            f"- Alpha {self.holdout.get('alpha', 0):+.2%}; vs equal "
            f"{self.holdout.get('alpha_vs_equal', 0):+.2%}.",
            "",
        ]
        if self.trades:
            lines.extend([
                "## Recent trades",
                "| Date | Ticker | Side | Qty | Price | Value | Fee |",
                "|---|---|---|---:|---:|---:|---:|",
            ])
            for trade in self.trades[-25:]:
                lines.append(
                    f"| {trade.date} | {trade.ticker} | {trade.side} | "
                    f"{trade.quantity:.4g} | {trade.price:.4g} | "
                    f"{trade.value:,.2f} | {trade.fee:,.2f} |"
                )
        return "\n".join(lines)


def _prices_frame(prices: dict[str, pd.Series], start: str | None, end: str | None):
    frame = pd.concat(prices, axis=1).sort_index()
    frame.index = pd.to_datetime(frame.index).tz_localize(None)
    if start:
        frame = frame[frame.index >= pd.Timestamp(start)]
    if end:
        frame = frame[frame.index <= pd.Timestamp(end)]
    return frame.ffill()


def _target_weights(
    ratings: dict[str, str], positions: dict[str, float], equity: float,
    prices: dict[str, float], policy: SimulationPolicy, date: str, trend_config: dict,
) -> dict[str, float]:
    gross: dict[str, float] = {}
    for ticker, rating in ratings.items():
        if policy.trend_overlay:
            rating = apply_trend_overlay(rating, trend_state(ticker, date, trend_config))
        weight = rating_weight(rating)
        # Underweight is a partial reduction for an existing holding, not a new
        # long. A Sell, or an Underweight with no position, targets zero.
        if rating == "Underweight" and positions.get(ticker, 0.0) <= 0:
            weight = 0.0
        if weight > 0:
            gross[ticker] = weight
    total = sum(gross.values())
    if total <= 0:
        return {}
    return {
        ticker: min(weight / total * policy.max_invested, policy.max_position)
        for ticker, weight in gross.items()
    }


def build_simulation(
    entries: list[dict],
    prices: dict[str, pd.Series],
    benchmark: pd.Series,
    policy: SimulationPolicy | None = None,
    start: str | None = None,
    end: str | None = None,
    trend_config: dict | None = None,
) -> SimulationResult:
    """Simulate the memory-log decisions as one portfolio, not independent cells."""
    policy = policy or SimulationPolicy()
    trend_config = trend_config or {}
    frame = _prices_frame(prices, start, end)
    if frame.empty:
        raise ValueError("no prices in the simulation window")
    benchmark = benchmark.copy()
    benchmark.index = pd.to_datetime(benchmark.index).tz_localize(None)
    benchmark = benchmark.reindex(frame.index).ffill().bfill()

    decisions: dict[pd.Timestamp, list[dict]] = {}
    for entry in entries:
        date = pd.Timestamp(str(entry["date"]))
        decisions.setdefault(date, []).append(entry)
    decision_dates = sorted(decisions)
    # Enter at the first close after the decision date, like the settlement.
    rebalance: dict[pd.Timestamp, list[dict]] = {}
    for decision_date in decision_dates:
        later = [date for date in frame.index if date > decision_date]
        if later:
            rebalance.setdefault(later[0], []).extend(decisions[decision_date])

    tickers = list(frame.columns)
    first = frame.index[0]
    equal_qty = {
        ticker: policy.initial_cash / len(tickers) / float(frame.loc[first, ticker])
        for ticker in tickers
        if frame.loc[first, ticker] > 0
    }
    equal_cost = sum(
        qty * float(frame.loc[first, ticker]) * policy.cost_model.one_way(ticker, "Buy")
        for ticker, qty in equal_qty.items()
    )
    equal_cash = policy.initial_cash - sum(
        qty * float(frame.loc[first, ticker]) for ticker, qty in equal_qty.items()
    ) - equal_cost
    benchmark_base = float(benchmark.iloc[0])

    cash = policy.initial_cash
    positions: dict[str, float] = {}
    ratings: dict[str, str] = {}
    equity_curve: list[float] = []
    benchmark_curve: list[float] = []
    equal_curve: list[float] = []
    trades: list[Trade] = []
    fees = 0.0
    llm = 0.0
    traded = 0.0
    exposures: list[float] = []

    for date in frame.index:
        prices_today = {
            ticker: float(frame.loc[date, ticker]) for ticker in tickers
        }
        if date in rebalance:
            for entry in rebalance[date]:
                ticker = str(entry["ticker"])
                if ticker in frame.columns:
                    ratings[ticker] = str(entry["rating"])
            llm += len(rebalance[date]) * policy.cost_model.llm_cost()
            cash -= len(rebalance[date]) * policy.cost_model.llm_cost()
            equity = cash + sum(
                qty * prices_today.get(ticker, 0.0) for ticker, qty in positions.items()
            )
            targets = _target_weights(
                ratings, positions, equity, prices_today, policy,
                date.strftime("%Y-%m-%d"), trend_config,
            )
            for ticker in set(targets) | set(positions):
                price = prices_today.get(ticker, 0.0)
                if price <= 0:
                    continue
                target_value = targets.get(ticker, 0.0) * equity
                current_value = positions.get(ticker, 0.0) * price
                delta = target_value - current_value
                if abs(delta) < policy.no_trade_bps / 10_000 * equity:
                    continue
                if delta > 0:
                    quantity = delta / price
                    value = quantity * price
                    fee = value * policy.cost_model.one_way(ticker, "Buy")
                    cash -= value + fee
                    positions[ticker] = positions.get(ticker, 0.0) + quantity
                    side = "Buy"
                else:
                    quantity = min(positions.get(ticker, 0.0), -delta / price)
                    if quantity <= 0:
                        continue
                    value = quantity * price
                    fee = value * policy.cost_model.one_way(ticker, "Sell")
                    cash += value - fee
                    positions[ticker] = positions.get(ticker, 0.0) - quantity
                    side = "Sell"
                fees += fee
                traded += value
                trades.append(Trade(
                    date.strftime("%Y-%m-%d"), ticker, side, quantity, price, value, fee,
                ))
        equity = cash + sum(
            qty * prices_today.get(ticker, 0.0) for ticker, qty in positions.items()
        )
        equity_curve.append(equity)
        benchmark_curve.append(
            policy.initial_cash * float(benchmark.loc[date]) / benchmark_base
        )
        equal_curve.append(
            equal_cash + sum(
                qty * prices_today.get(ticker, 0.0) for ticker, qty in equal_qty.items()
            )
        )
        exposures.append((equity - cash) / equity if equity else 0.0)

    final = equity_curve[-1]
    initial = policy.initial_cash
    total_return = final / initial - 1
    benchmark_return = benchmark_curve[-1] / initial - 1
    equal_return = equal_curve[-1] / initial - 1
    peak = initial
    drawdown = 0.0
    for value in equity_curve:
        peak = max(peak, value)
        drawdown = max(drawdown, (peak - value) / peak)
    split = max(1, int(len(frame.index) * (1 - policy.holdout_fraction)))
    holdout_start = equity_curve[split - 1]
    holdout_bench = benchmark_curve[split - 1]
    holdout_equal = equal_curve[split - 1]
    holdout = {
        "return": final / holdout_start - 1 if holdout_start else 0.0,
        "benchmark": benchmark_curve[-1] / holdout_bench - 1 if holdout_bench else 0.0,
        "equal": equal_curve[-1] / holdout_equal - 1 if holdout_equal else 0.0,
        "alpha": (final / holdout_start - 1 if holdout_start else 0.0)
                 - (benchmark_curve[-1] / holdout_bench - 1 if holdout_bench else 0.0),
        "alpha_vs_equal": (final / holdout_start - 1 if holdout_start else 0.0)
                          - (equal_curve[-1] / holdout_equal - 1 if holdout_equal else 0.0),
    }
    return SimulationResult(
        dates=[date.strftime("%Y-%m-%d") for date in frame.index],
        equity=equity_curve,
        benchmark=benchmark_curve,
        equal_weight=equal_curve,
        initial_cash=initial,
        final_equity=final,
        total_return=total_return,
        benchmark_return=benchmark_return,
        equal_weight_return=equal_return,
        alpha=total_return - benchmark_return,
        alpha_vs_equal=total_return - equal_return,
        max_drawdown=drawdown,
        average_exposure=sum(exposures) / len(exposures) if exposures else 0.0,
        turnover=traded / initial if initial else 0.0,
        fees=fees,
        llm_cost=llm,
        trades=trades,
        holdout=holdout,
        policy=policy,
    )


__all__ = [
    "SimulationPolicy", "SimulationResult", "Trade", "build_simulation",
]
