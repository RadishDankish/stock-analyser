"""Portfolio simulation from point-in-time research ratings.

At each rebalance date (the benchmark analysis dates) a strategy chooses its holdings using
only the ratings produced *on that date*, buys them at that day's close (last trading day on
or before the date, as in ``evaluation.backtest``), lets the weights drift with prices until
the next rebalance date, and pays ``cost_bps`` per unit of turnover. When a strategy selects
nothing it holds cash (0% return).

Strategies:
- ``buy_rated``     equal weight in every Buy-rated stock
- ``universe_ew``   equal weight in every stock in the case set, ratings ignored. The
                    baseline that shows whether the ratings add anything.
- ``spy``           SPY buy and hold (market benchmark)
- ``hold_rated``    equal weight in every Hold-rated stock (diagnostic)
"""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import date, timedelta
from typing import Any, Callable

import pandas as pd

from core.config import get_settings
from core.utils import add_months, parse_date
from data import providers

Selector = Callable[[list[dict]], dict[str, float]]


def _equal(tickers: list[str]) -> dict[str, float]:
    return {t: 1.0 / len(tickers) for t in tickers} if tickers else {}


STRATEGIES: dict[str, Selector] = {
    "buy_rated": lambda rows: _equal(sorted(r["ticker"] for r in rows if r["rating"] == "Buy")),
    "universe_ew": lambda rows: _equal(sorted(r["ticker"] for r in rows)),
    "spy": lambda rows: {"SPY": 1.0},
    "hold_rated": lambda rows: _equal(sorted(r["ticker"] for r in rows if r["rating"] == "Hold")),
}


def default_end(dates: list[date]) -> date:
    """Hold the last selection for one more period as long as the previous one (6M if only one date)."""
    if len(dates) < 2:
        return add_months(dates[-1], 6)
    return dates[-1] + (dates[-1] - dates[-2])


def _closes(tickers: set[str], start: date, end: date) -> pd.DataFrame:
    """Wide frame of daily closes (index = trading dates), forward-filled within a ticker."""
    series = {}
    for ticker in sorted(tickers):
        frame = providers.price_frame(ticker, start - timedelta(days=10), end)
        if frame.empty:
            continue
        series[ticker] = pd.Series(frame["close"].astype(float).values, index=pd.to_datetime(frame["date"]))
    wide = pd.DataFrame(series).sort_index()
    return wide.ffill()


def _row_on_or_before(closes: pd.DataFrame, target: date) -> pd.Timestamp | None:
    index = closes.index[closes.index <= pd.Timestamp(target)]
    return index[-1] if len(index) else None


def simulate(
    cases: list[dict],
    strategy: str | Selector,
    cost_bps: float = 10.0,
    end: date | None = None,
    closes: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Simulate one strategy over the rebalance dates found in ``cases``."""
    selector = STRATEGIES[strategy] if isinstance(strategy, str) else strategy
    by_date: dict[date, list[dict]] = defaultdict(list)
    for row in cases:
        by_date[parse_date(row["as_of"])].append(row)
    dates = sorted(by_date)
    if not dates:
        raise ValueError("no cases")
    if end is None:
        end = default_end(dates)
    tickers = {r["ticker"] for r in cases} | {"SPY"}
    if closes is None:
        closes = _closes(tickers, dates[0], end)
    value = 1.0
    weights: dict[str, float] = {}
    curve: list[tuple[pd.Timestamp, float]] = []
    turnover_total = 0.0
    periods = []
    boundaries = dates + [end]
    for i, rebalance in enumerate(dates):
        start_ts = _row_on_or_before(closes, rebalance)
        stop_ts = _row_on_or_before(closes, boundaries[i + 1])
        if start_ts is None or stop_ts is None or stop_ts <= start_ts:
            continue
        target = selector(by_date[rebalance])
        # Drop names without a price on the rebalance day and renormalise.
        target = {t: w for t, w in target.items() if t in closes and not math.isnan(closes.at[start_ts, t])}
        total = sum(target.values())
        target = {t: w / total for t, w in target.items()} if total else {}
        turnover = sum(abs(target.get(t, 0.0) - weights.get(t, 0.0)) for t in set(target) | set(weights))
        turnover_total += turnover
        value *= 1 - turnover * cost_bps / 10_000
        window = closes.loc[start_ts:stop_ts]
        if target:
            relative = window[list(target)] / window[list(target)].iloc[0]
            path = (relative * pd.Series(target)).sum(axis=1) * value
        else:
            path = pd.Series(value, index=window.index)
        if not curve:
            curve.append((start_ts, value))
        curve.extend(path.iloc[1:].items())
        period_return = path.iloc[-1] / value - 1
        last = window.iloc[-1]
        drifted = {t: target[t] * last[t] / window[t].iloc[0] for t in target}
        norm = sum(drifted.values())
        weights = {t: w / norm for t, w in drifted.items()} if norm else {}
        periods.append(
            {
                "rebalance": rebalance.isoformat(),
                "holdings": sorted(target),
                "turnover": round(turnover, 4),
                "period_return": round(float(period_return), 6),
            }
        )
        value = float(path.iloc[-1])
    return {"strategy": strategy if isinstance(strategy, str) else "custom", **_metrics(curve), "turnover_total": round(turnover_total, 4), "cost_bps": cost_bps, "periods": periods}


def _metrics(curve: list[tuple[pd.Timestamp, float]]) -> dict[str, Any]:
    if len(curve) < 3:
        return {"n_days": len(curve)}
    series = pd.Series([v for _, v in curve], index=[d for d, _ in curve])
    returns = series.pct_change().dropna()
    years = (series.index[-1] - series.index[0]).days / 365.25
    total = series.iloc[-1] / series.iloc[0] - 1
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 else None
    vol = float(returns.std() * math.sqrt(252))
    rf = get_settings().research.get("default_risk_free_rate", 0.045)
    sharpe = (float(returns.mean() * 252) - rf) / vol if vol > 0 else None
    drawdown = float((series / series.cummax() - 1).min())
    return {
        "start": series.index[0].date().isoformat(),
        "end": series.index[-1].date().isoformat(),
        "years": round(years, 2),
        "total_return": round(float(total), 4),
        "cagr": None if cagr is None else round(float(cagr), 4),
        "volatility": round(vol, 4),
        "sharpe": None if sharpe is None else round(sharpe, 3),
        "max_drawdown": round(drawdown, 4),
        "risk_free_rate": rf,
        "daily_returns": returns,
    }


def compare(cases: list[dict], cost_bps: float = 10.0, strategies: list[str] | None = None) -> dict[str, Any]:
    """Run several strategies on the same price data; add excess return / tracking error vs SPY."""
    strategies = strategies or list(STRATEGIES)
    dates = sorted({parse_date(r["as_of"]) for r in cases})
    end = default_end(dates)
    closes = _closes({r["ticker"] for r in cases} | {"SPY"}, dates[0], end)
    results = {name: simulate(cases, name, cost_bps=cost_bps, end=end, closes=closes) for name in strategies}
    spy = results.get("spy") or simulate(cases, "spy", cost_bps=cost_bps, end=end, closes=closes)
    for name, result in results.items():
        if "daily_returns" not in result:
            continue
        active = (result["daily_returns"] - spy["daily_returns"]).dropna()
        te = float(active.std() * math.sqrt(252)) if len(active) > 2 else None
        result["excess_cagr_vs_spy"] = (
            None if result.get("cagr") is None or spy.get("cagr") is None else round(result["cagr"] - spy["cagr"], 4)
        )
        result["tracking_error"] = None if te is None else round(te, 4)
        result["information_ratio"] = (
            round(float(active.mean() * 252) / te, 3) if te and name != "spy" else None
        )
    for result in results.values():
        result.pop("daily_returns", None)
    return {"strategies": results, "rebalance_dates": [d.isoformat() for d in dates], "end": end.isoformat(), "cost_bps": cost_bps}


def portfolio_markdown(result: dict[str, Any]) -> str:
    def pct(v: Any) -> str:
        return "n/a" if v is None else f"{v * 100:+.1f}%"

    lines = [
        "| Strategy | Total return | CAGR | Excess CAGR vs SPY | Volatility | Sharpe | Max drawdown | Info ratio | Turnover |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in result["strategies"].items():
        lines.append(
            f"| {name} | {pct(r.get('total_return'))} | {pct(r.get('cagr'))} | {pct(r.get('excess_cagr_vs_spy'))} "
            f"| {pct(r.get('volatility'))} | {r.get('sharpe')} | {pct(r.get('max_drawdown'))} "
            f"| {r.get('information_ratio') if r.get('information_ratio') is not None else 'n/a'} | {r.get('turnover_total')} |"
        )
    return "\n".join(lines)


def period_difference(a: dict[str, Any], b: dict[str, Any], n_boot: int = 5000, seed: int = 7) -> dict[str, Any]:
    """Compare two simulated strategies period by period (same rebalance dates).

    Returns how often ``a`` beat ``b`` and the mean per-period return difference with a 95%
    bootstrap interval over periods.
    """
    import random

    pa = {p["rebalance"]: p["period_return"] for p in a.get("periods", [])}
    pb = {p["rebalance"]: p["period_return"] for p in b.get("periods", [])}
    diffs = [pa[k] - pb[k] for k in sorted(set(pa) & set(pb))]
    if not diffs:
        return {"n_periods": 0}
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n_boot))
    return {
        "n_periods": len(diffs),
        "periods_won": sum(1 for d in diffs if d > 0),
        "mean_period_difference": round(sum(diffs) / len(diffs), 4),
        "ci95": [round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot) - 1], 4)],
    }
