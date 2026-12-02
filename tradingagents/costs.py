"""Instrument-aware trading and LLM costs for the scoreboard and simulator.

The old scoreboard used one fixed 0.7% round trip and divided a USD LLM cost by
a position value in an unknown currency. This model keeps the components
separate: UK stamp duty applies only to a buy and only on LSE lines, spread and
slippage apply to both sides, and the LLM cost is converted from USD into the
account currency before it is compared with a position.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CostModel:
    # Stamp duty reserve tax is ~0.5% on UK share purchases; most other markets
    # have none. Keys are the Yahoo suffix ("" means a US listing).
    stamp_duty_bps: dict[str, float] = field(default_factory=lambda: {".L": 50.0})
    spread_bps: float = 10.0
    slippage_bps: float = 5.0
    commission_bps: float = 0.0
    fx_bps: float = 15.0          # each way when the listing is not in the account currency
    llm_usd_per_decision: float = 0.077
    usd_to_account: float = 0.79  # USD -> GBP at the time of writing

    @staticmethod
    def suffix(ticker: str) -> str:
        cleaned = ticker.strip().upper()
        return next(
            (suffix for suffix in (".L", ".HK", ".T", ".TO", ".AX", ".SS", ".SZ")
             if cleaned.endswith(suffix)),
            "",
        )

    def stamp_duty(self, ticker: str, side: str) -> float:
        if not side.lower().startswith("buy"):
            return 0.0
        return self.stamp_duty_bps.get(self.suffix(ticker), 0.0)

    def one_way(self, ticker: str, side: str) -> float:
        """Fraction of traded value lost on one side, including all fees."""
        stamp = self.stamp_duty(ticker, side)
        fx = 0.0 if self.suffix(ticker) == ".L" else self.fx_bps
        total_bps = (
            stamp
            + self.spread_bps / 2
            + self.slippage_bps
            + self.commission_bps
            + fx
        )
        return total_bps / 10_000

    def round_trip(self, ticker: str) -> float:
        return self.one_way(ticker, "Buy") + self.one_way(ticker, "Sell")

    def llm_cost(self) -> float:
        """One decision's LLM cost in the account currency."""
        return self.llm_usd_per_decision * self.usd_to_account

    def describe(self) -> str:
        return (
            f"stamp {self.stamp_duty_bps.get('.L', 0):.0f}bp on UK buys; "
            f"spread {self.spread_bps:.0f}bp; slippage {self.slippage_bps:.0f}bp; "
            f"FX {self.fx_bps:.0f}bp on non-GBP lines; "
            f"LLM ${self.llm_usd_per_decision:.3f} at {self.usd_to_account:.2f} USD/account"
        )
