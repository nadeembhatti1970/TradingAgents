import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.markup import escape

from cli.display import console
from cli.models import AnalystType, AssetType
from cli.prompts import filter_analysts_for_asset_type, parse_analysts
from cli.run import run_analysis
from tradingagents.backtest import iter_grid, run_backtest, summarize
from tradingagents.costs import CostModel
from tradingagents.default_config import DEFAULT_CONFIG, normalize_trade_mode
from tradingagents.llm_clients.openai_client import SIGNED_IN_PROVIDERS
from tradingagents.performance import build_report
from tradingagents.portfolio import load_portfolio
from tradingagents.portfolio_sim import SimulationPolicy, build_simulation

# prompt_toolkit's win32 output module is importable only on Windows (it asserts
# the platform at import time), so gate on the platform rather than catching the
# failure — that way a genuinely broken prompt_toolkit on Windows still surfaces
# instead of silently disabling the handler below. Off Windows this stays an
# empty tuple, which `except` accepts and never matches (#1138).
if sys.platform == "win32":  # pragma: no cover - platform dependent
    from prompt_toolkit.output.win32 import NoConsoleScreenBufferError

    _NO_CONSOLE_ERRORS: tuple[type[BaseException], ...] = (NoConsoleScreenBufferError,)
else:
    _NO_CONSOLE_ERRORS = ()

app = typer.Typer(
    name="TradingAgents",
    help="TradingAgents CLI: Multi-Agents LLM Financial Trading Framework",
    add_completion=True,  # Enable shell completion
)


@app.callback(invoke_without_command=True)
def analyze(
    ctx: typer.Context,
    checkpoint: bool | None = typer.Option(
        None,
        "--checkpoint/--no-checkpoint",
        help="Enable/disable checkpoint-resume (save state after each node so a "
        "crashed run can resume). Omit to honor TRADINGAGENTS_CHECKPOINT_ENABLED.",
    ),
    clear_checkpoints: bool = typer.Option(
        False,
        "--clear-checkpoints",
        help="Delete all saved checkpoints before running (force fresh start).",
    ),
    portfolio: str = typer.Option(
        None,
        "--portfolio",
        help="JSON file with current holdings and cash, so the trader, risk and "
        "portfolio agents size against your actual position.",
    ),
    ticker: str = typer.Option(None, "--ticker", help="Ticker to analyze, e.g. NVDA or 0700.HK; skips the prompt"),
    date: str = typer.Option(None, "--date", help="Analysis date, YYYY-MM-DD; skips the prompt"),
    analysts: str = typer.Option(
        None, "--analysts", help="Comma-separated analysts, e.g. market,news; skips the prompt"
    ),
    trade_mode: str | None = typer.Option(
        None,
        "--trade-mode",
        help="Execution mode for any outbound trade actions: practice/practise/paper or real/live.",
    ),
    skip_completed: bool = typer.Option(
        False,
        "--skip-completed",
        help="Skip this ticker/date if a completed report already exists.",
    ),
    save: bool | None = typer.Option(
        None, "--save/--no-save", help="Save the report under results_dir without asking"
    ),
    show: bool | None = typer.Option(
        None, "--show/--no-show", help="Show the full report at the end without asking"
    ),
    html: bool | None = typer.Option(
        None, "--html/--no-html",
        help="Save the report as one HTML page too, complete_report.html, without asking (default: yes)",
    ),
):
    """Run an analysis. This is what a bare `tradingagents` does.

    Flags answer their questions; with provider, models, depth and language also
    set through TRADINGAGENTS_* variables, the run asks nothing.
    """
    if ctx.invoked_subcommand is not None:
        return
    if clear_checkpoints:
        from tradingagents.graph.checkpointer import clear_all_checkpoints
        n = clear_all_checkpoints(DEFAULT_CONFIG["data_cache_dir"])
        console.print(f"[yellow]Cleared {n} checkpoint(s).[/yellow]")
    portfolio_context = None
    if portfolio:
        try:
            portfolio_context = load_portfolio(portfolio)
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=1) from None

    try:
        flags = {
            "ticker": ticker,
            "date": date,
            "analysts": analysts,
            "trade_mode": normalize_trade_mode(trade_mode) if trade_mode is not None else None,
            "skip_completed": skip_completed,
            "save": save,
            "show": show,
            "html": html,
        }
        run_analysis(checkpoint=checkpoint, portfolio=portfolio_context, flags=flags)
    except _NO_CONSOLE_ERRORS:
        # A terminal with no console buffer cannot host the interactive prompts.
        # Emit one actionable line on stderr instead of a prompt_toolkit
        # traceback; plain text, since rich may not render here either (#1138).
        typer.echo(
            "Error: no Windows console available. The interactive CLI needs a real "
            "console buffer — run it from Windows Terminal, PowerShell, or cmd.exe "
            "rather than a piped or embedded terminal.",
            err=True,
        )
        raise typer.Exit(code=1) from None


@app.command()
def backtest(
    tickers: str = typer.Argument(..., help="Comma-separated tickers, e.g. NVDA,AAPL"),
    start: str = typer.Option(..., "--start", help="First analysis date, YYYY-MM-DD"),
    end: str = typer.Option(..., "--end", help="Last analysis date, YYYY-MM-DD"),
    every: int = typer.Option(7, "--every", help="Days between analysis dates"),
    analysts: str = typer.Option(
        None, "--analysts", help="Comma-separated analysts to run: market, sentiment, news, fundamentals; omit for all the asset type allows"
    ),
    asset_type: str = typer.Option("stock", "--asset-type", help="stock or crypto"),
    portfolio: str = typer.Option(
        None, "--portfolio", help="JSON file with holdings and cash, held constant across the grid"
    ),
    trade_mode: str | None = typer.Option(
        None,
        "--trade-mode",
        help="Execution mode for any trade actions: practice/practise/paper or real/live.",
    ),
    run_id: str = typer.Option(
        None, "--run-id", help="Continue an earlier sweep: its cells are skipped and its log reused"
    ),
):
    """Score past decisions over a grid of tickers and dates."""

    try:
        dates = iter_grid(start, end, every)
        book = load_portfolio(portfolio) if portfolio else None
        kind = AssetType(asset_type.strip().lower())
        # The analysts are named and checked as for an analysis; without a
        # choice, every analyst the asset type allows runs.
        chosen = (parse_analysts(analysts, kind) if analysts
                  else filter_analysts_for_asset_type(list(AnalystType), kind))
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None

    names = [t.strip() for t in tickers.split(",") if t.strip()]
    if not names:
        console.print("[red]No ticker to analyze; pass them comma-separated, e.g. NVDA,AAPL[/red]")
        raise typer.Exit(code=1)

    def show_progress(done, total, ticker, date):
        console.print(f"[dim][{done}/{total}] {ticker} {date}[/dim]")

    kwargs = {
        "asset_type": kind.value,
        "portfolio": book,
        "run_id": run_id,
        "progress": show_progress,
        "selected_analysts": [a.value for a in chosen],
    }
    run_config = DEFAULT_CONFIG.copy()
    if trade_mode is not None:
        run_config["trade_mode"] = normalize_trade_mode(trade_mode)

    try:
        result = run_backtest(names, dates, run_config, **kwargs)
    except Exception as exc:  # a missing key or an unknown analyst is a setup error
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None
    console.print(summarize(result).render())
    console.print(f"\nRan {result.cells_run} cells, skipped {result.skipped}. Log: {result.log_path}")
    console.print(f"Continue or settle this sweep: --run-id {result.run_id}")
    for ticker, date, reason in result.failures:
        console.print(f"[yellow]failed:[/yellow] {ticker} {date}: {reason}")
    for ticker, reason in result.settlement_failures:
        console.print(f"[yellow]unsettled:[/yellow] {ticker}: {reason}")


@app.command()
def performance(
    holding_days: str = typer.Option(
        "1,5,20", "--holding-days",
        help="Comma-separated forward windows in trading days, e.g. 1,5,20",
    ),
    position_value: float = typer.Option(
        0.0, "--position-value",
        help="Position size for the cost-per-position estimate; 0 uses T212_MAX_BUY_VALUE",
    ),
    broker: bool = typer.Option(
        False, "--broker/--no-broker",
        help="Include the Trading 212 account, positions and order history",
    ),
    trend_overlay: bool = typer.Option(
        False, "--trend-overlay/--no-trend-overlay",
        help="Apply the 200-day/relative-strength overlay to the logged ratings",
    ),
    memory_log: str = typer.Option(
        None, "--memory-log", help="Memory log to score; defaults to the configured path"
    ),
    results_dir: str = typer.Option(
        None, "--results-dir", help="Results directory holding costs.jsonl and reports/"
    ),
    save: bool = typer.Option(
        False, "--save/--no-save", help="Write performance.md under the results directory"
    ),
    json_output: bool = typer.Option(
        False, "--json", help="Print the scoreboard as JSON instead of markdown"
    ),
):
    """Score every logged decision forward at the requested holding windows."""
    try:
        windows = tuple(sorted({int(part) for part in holding_days.split(",") if part.strip()}))
    except ValueError:
        console.print("[red]--holding-days must be comma-separated integers, e.g. 1,5,20[/red]")
        raise typer.Exit(code=1) from None
    if not windows or any(day < 1 or day > 252 for day in windows):
        console.print("[red]--holding-days must be between 1 and 252 trading days[/red]")
        raise typer.Exit(code=1) from None

    config = DEFAULT_CONFIG.copy()
    if memory_log:
        config["memory_log_path"] = memory_log
    if results_dir:
        config["results_dir"] = results_dir
    report = build_report(
        config, windows, position_value=position_value, broker=broker,
        trend_overlay=trend_overlay,
    )

    if json_output:
        console.print_json(data=report.as_dict())
    else:
        console.print(report.render())
    if save:
        path = Path(config["results_dir"]) / "performance.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report.render() + "\n", encoding="utf-8")
        console.print(f"\n[green]Performance report saved to:[/green] {path.resolve()}")


@app.command()
def simulate(
    memory_log: str = typer.Option(
        None, "--memory-log", help="Memory log to simulate; defaults to the configured path"
    ),
    results_dir: str = typer.Option(
        None, "--results-dir", help="Results directory holding costs.jsonl and reports/"
    ),
    start: str = typer.Option(None, "--start", help="First price date, YYYY-MM-DD"),
    end: str = typer.Option(None, "--end", help="Last price date, YYYY-MM-DD"),
    cash: float = typer.Option(10_000.0, "--cash", help="Initial cash"),
    max_invested: float = typer.Option(1.0, "--max-invested", help="Maximum invested fraction"),
    max_position: float = typer.Option(0.15, "--max-position", help="Maximum single-position fraction"),
    no_trade_bps: float = typer.Option(25.0, "--no-trade-bps", help="Ignore smaller rebalances"),
    trend_overlay: bool = typer.Option(
        False, "--trend-overlay/--no-trend-overlay",
        help="Apply the 200-day/relative-strength overlay",
    ),
    holdout: float = typer.Option(0.20, "--holdout", help="Fraction of dates reserved for holdout"),
    save: bool = typer.Option(False, "--save/--no-save", help="Write simulation.md"),
    json_output: bool = typer.Option(False, "--json", help="Print JSON instead of markdown"),
):
    """Walk the decision log forward as one portfolio with cash and real costs."""
    from datetime import date, timedelta

    from tradingagents.dataflows.vendors.yahoo.market import get_closes
    from tradingagents.memory import TradingMemoryLog
    from tradingagents.memory.settlement import resolve_benchmark

    if not 0 < max_invested <= 1:
        console.print("[red]--max-invested must be in (0, 1].[/red]")
        raise typer.Exit(code=1) from None
    if not 0 < max_position <= 1 or not 0 <= holdout < 1:
        console.print("[red]--max-position and --holdout are out of range.[/red]")
        raise typer.Exit(code=1) from None

    config = DEFAULT_CONFIG.copy()
    if memory_log:
        config["memory_log_path"] = memory_log
    if results_dir:
        config["results_dir"] = results_dir
    entries = TradingMemoryLog(config).load_entries()
    if not entries:
        console.print("[red]No decisions in the memory log.[/red]")
        raise typer.Exit(code=1) from None

    tickers = sorted({str(entry["ticker"]) for entry in entries})
    start_date = start or (
        date.fromisoformat(min(str(entry["date"]) for entry in entries)) - timedelta(days=7)
    ).isoformat()
    end_date = end or date.today().isoformat()
    prices = {
        ticker: get_closes(ticker, start_date, end_date) for ticker in tickers
    }
    benchmark_ticker = resolve_benchmark(tickers[0], config)
    benchmark = get_closes(benchmark_ticker, start_date, end_date)
    policy = SimulationPolicy(
        initial_cash=cash,
        max_invested=max_invested,
        max_position=max_position,
        no_trade_bps=no_trade_bps,
        trend_overlay=trend_overlay,
        holdout_fraction=holdout,
        cost_model=CostModel(),
    )
    result = build_simulation(
        entries, prices, benchmark, policy,
        start=start_date, end=end_date, trend_config=config,
    )
    if json_output:
        console.print_json(data=result.as_dict())
    else:
        console.print(result.render())
    if save:
        path = Path(config["results_dir"]) / "simulation.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(result.render() + "\n", encoding="utf-8")
        console.print(f"\n[green]Simulation saved to:[/green] {path.resolve()}")


@app.command()
def preflight(
    ticker: str = typer.Option(
        "ISF.L", "--ticker", help="Benchmark or ETF price to check before the run"
    ),
    skip_broker: bool = typer.Option(
        False, "--skip-broker", help="Skip the Trading 212 account check"
    ),
):
    """Fail fast when Yahoo prices or the Trading 212 account are unavailable."""
    from datetime import date, timedelta

    from tradingagents.brokers.trading212 import Trading212Client
    from tradingagents.dataflows.vendors.yahoo.market import get_closes

    today = date.today()
    start = (today - timedelta(days=10)).isoformat()
    try:
        closes = get_closes(ticker, start, today.isoformat())
        if closes is None or len(closes) == 0:
            raise RuntimeError("no closes returned")
        console.print(
            f"[green]Preflight: Yahoo prices OK[/green] {ticker} ({len(closes)} closes)"
        )
    except Exception as exc:
        console.print(
            f"[red]Preflight failed: Yahoo prices unavailable for {ticker}: {exc}[/red]"
        )
        raise typer.Exit(code=1) from None

    if skip_broker:
        return
    try:
        client = Trading212Client.from_env(DEFAULT_CONFIG.get("trade_mode", "practice"))
        summary = client.account_summary()
        positions = client.positions()
        pending = client.pending_orders()
        cash = (summary.get("cash") or {}).get("availableToTrade")
        console.print(
            f"[green]Preflight: Trading 212 OK[/green] {summary.get('currency')} cash "
            f"{cash}; {len(positions)} positions; {len(pending)} pending"
        )
    except Exception as exc:
        console.print(f"[red]Preflight failed: Trading 212 unavailable: {exc}[/red]")
        raise typer.Exit(code=1) from None


# The plans `login` and `logout` take: the providers signed in to, not keyed.
Plan = StrEnum("Plan", {name: name for name in SIGNED_IN_PROVIDERS})


@app.command("etf-holdings")
def etf_holdings(
    etf: str = typer.Argument(..., help="ETF symbol, e.g. ISF.L or QQQ"),
    top: int = typer.Option(10, "--top", min=1, help="Number of largest holdings to list"),
):
    """Print the ETF's largest holdings, one ticker per line."""
    from tradingagents.etf import top_holdings

    try:
        symbols = top_holdings(etf, top)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from None
    for symbol in symbols:
        typer.echo(symbol)


@app.command()
def login(plan: Annotated[Plan, typer.Argument(help="The plan to sign in with")]):
    """Sign in with your ChatGPT Plus or Pro plan, for the chatgpt provider."""
    from tradingagents.llm_clients import chatgpt_auth

    try:
        # One unwrapped line, so the sign-in address can be copied whole.
        email = chatgpt_auth.sign_in(
            say=lambda line: console.print(line, soft_wrap=True, markup=False, highlight=False))
    except chatgpt_auth.ChatGPTAuthError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from None
    console.print(f"[green]Signed in to ChatGPT as {escape(email)}.[/green]")


@app.command()
def logout(plan: Annotated[Plan, typer.Argument(help="The plan to sign out of")]):
    """Sign out of your ChatGPT plan: revoke this machine's access and forget it."""
    from tradingagents.llm_clients import chatgpt_auth

    outcome = chatgpt_auth.sign_out()
    if outcome == "revoked":
        console.print("Signed out of ChatGPT.")
    elif outcome == "forgotten":
        console.print("[yellow]Signed out here, but OpenAI could not be reached to revoke the sign-in; "
                      "it stays valid at OpenAI until it expires.[/yellow]")
    else:
        console.print("Not signed in to ChatGPT.")


if __name__ == "__main__":
    app()
