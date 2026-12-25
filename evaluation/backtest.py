"""Forward-return backtesting and risk statistics."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Iterable

import numpy as np
import pandas as pd

from core.config import get_settings
from core.schemas import BacktestMetrics
from core.utils import add_months, clamp
from data import providers


def _price_on_or_before(frame: pd.DataFrame, target: date) -> tuple[date | None, float | None]:
    subset = frame[frame["date"] <= target]
    if subset.empty:
        return None, None
    row = subset.iloc[-1]
    return row["date"], float(row["close"])


def forward_series(ticker: str, as_of: date, end: date) -> pd.DataFrame:
    frame = providers.price_frame(ticker, as_of - timedelta(days=10), end)
    return frame[(frame["date"] >= as_of) & (frame["date"] <= end)].reset_index(drop=True)


def compute_backtest(
    ticker: str,
    as_of: date,
    horizon_months: int,
    rating: str | None = None,
    benchmark: str = "SPY",
) -> BacktestMetrics:
    target = add_months(as_of, horizon_months)
    frame = providers.price_frame(ticker, as_of - timedelta(days=10), target)
    bench = providers.price_frame(benchmark, as_of - timedelta(days=10), target)
    start_date, start_price = _price_on_or_before(frame, as_of)
    end_date, end_price = _price_on_or_before(frame, target)
    b_start_date, b_start = _price_on_or_before(bench, as_of)
    b_end_date, b_end = _price_on_or_before(bench, target)
    forward = end_price / start_price - 1 if start_price and end_price else None
    benchmark_return = b_end / b_start - 1 if b_start and b_end else None
    excess = forward - benchmark_return if forward is not None and benchmark_return is not None else None
    period = frame[(frame["date"] >= as_of) & (frame["date"] <= target)]
    volatility = None
    drawdown = None
    sharpe = None
    if len(period) > 5:
        closes = period["close"].astype(float)
        returns = closes.pct_change().dropna()
        if len(returns) > 2:
            volatility = float(returns.std() * np.sqrt(252))
            rf_daily = get_settings().research.get("default_risk_free_rate", 0.045) / 252
            excess_daily = returns.mean() - rf_daily
            sharpe = float(excess_daily / returns.std() * np.sqrt(252)) if returns.std() > 0 else None
        running_max = closes.cummax()
        drawdown = float((closes / running_max - 1).min())
    directional = None
    if rating == "Buy" and forward is not None:
        directional = forward > 0
    elif rating == "Sell" and forward is not None:
        directional = forward < 0
    return BacktestMetrics(
        horizon_months=horizon_months,
        forward_return=round(forward, 6) if forward is not None else None,
        benchmark_return=round(benchmark_return, 6) if benchmark_return is not None else None,
        excess_return=round(excess, 6) if excess is not None else None,
        annualized_volatility=round(volatility, 6) if volatility is not None else None,
        max_drawdown=round(drawdown, 6) if drawdown is not None else None,
        sharpe=round(sharpe, 4) if sharpe is not None else None,
        directional_correct=directional,
        start_price=round(start_price, 4) if start_price else None,
        end_price=round(end_price, 4) if end_price else None,
        start_date=start_date,
        end_date=end_date,
    )


def compute_backtests(
    ticker: str, as_of: date, horizons: Iterable[int] | None = None, rating: str | None = None
) -> list[BacktestMetrics]:
    horizons = list(horizons or [3, 6, 12])
    return [compute_backtest(ticker, as_of, h, rating=rating) for h in horizons]


def aggregate_backtests(results: list[BacktestMetrics]) -> dict[str, float | None]:
    returns = [r.forward_return for r in results if r.forward_return is not None]
    excess = [r.excess_return for r in results if r.excess_return is not None]
    drawdowns = [r.max_drawdown for r in results if r.max_drawdown is not None]
    directional = [r.directional_correct for r in results if r.directional_correct is not None]
    return {
        "mean_forward_return": sum(returns) / len(returns) if returns else None,
        "mean_excess_return": sum(excess) / len(excess) if excess else None,
        "worst_drawdown": min(drawdowns) if drawdowns else None,
        "directional_accuracy": (
            sum(1 for d in directional if d) / len(directional) if directional else None
        ),
        "n_horizons": len(results),
    }


def ground_truth(ticker: str, as_of: date, horizons: list[int]) -> dict:
    return {
        "horizons": [compute_backtest(ticker, as_of, h).model_dump(mode="json") for h in horizons],
        "generated_at": as_of.isoformat(),
    }
