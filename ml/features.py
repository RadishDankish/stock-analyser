"""Leakage-safe feature engineering for the ML prediction baseline."""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from typing import Any, Iterable

import numpy as np
import pandas as pd

from core.utils import add_months, safe_div
from data import providers
from tools.financial_data import compute_fundamental_metrics
from tools.technical_indicators import compute_technical_snapshot

FEATURE_NAMES = [
    "momentum_1m",
    "momentum_3m",
    "momentum_6m",
    "momentum_12m",
    "rsi_14",
    "macd_hist",
    "volatility_1y",
    "drawdown_1y",
    "volume_ratio",
    "price_vs_sma200",
    "revenue_growth",
    "eps_growth",
    "gross_margin",
    "operating_margin",
    "fcf_margin",
    "roic",
    "pe",
    "ps",
    "ev_ebitda",
    "debt_equity",
    "market_momentum_6m",
]

DEFAULT_UNIVERSE = [
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "GOOGL",
    "META",
    "AMD",
    "AVGO",
    "TSLA",
    "WMT",
]


def _market_momentum(as_of: date) -> float | None:
    frame = providers.get_price_frame("SPY", as_of, lookback_days=260)
    if len(frame) < 130:
        return None
    close = frame["close"].astype(float)
    return float(close.iloc[-1] / close.iloc[-127] - 1)


def features_for(
    ticker: str,
    as_of: date,
    technical=None,
    metrics=None,
) -> dict[str, float | None]:
    technical = technical or compute_technical_snapshot(ticker, as_of)
    metrics = metrics or compute_fundamental_metrics(ticker, as_of)
    ind = technical.indicators
    m = {metric.name: metric.value for metric in metrics.metrics}
    price = ind.get("price")
    sma200 = ind.get("sma_200")
    features = {
        "momentum_1m": ind.get("return_1m"),
        "momentum_3m": ind.get("return_3m"),
        "momentum_6m": ind.get("return_6m"),
        "momentum_12m": ind.get("return_12m"),
        "rsi_14": ind.get("rsi_14"),
        "macd_hist": ind.get("macd_hist"),
        "volatility_1y": ind.get("volatility_1y"),
        "drawdown_1y": ind.get("max_drawdown_1y"),
        "volume_ratio": ind.get("volume_ratio"),
        "price_vs_sma200": safe_div(price - sma200, sma200) if price and sma200 else None,
        "revenue_growth": metrics.growth.get("revenue_yoy"),
        "eps_growth": metrics.growth.get("eps_yoy"),
        "gross_margin": m.get("Gross Margin"),
        "operating_margin": m.get("Operating Margin"),
        "fcf_margin": m.get("FCF Margin"),
        "roic": m.get("ROIC"),
        "pe": m.get("P/E"),
        "ps": m.get("P/S"),
        "ev_ebitda": m.get("EV/EBITDA"),
        "debt_equity": m.get("Debt / Equity"),
        "market_momentum_6m": _market_momentum(as_of),
    }
    return {name: (None if value is None or (isinstance(value, float) and not np.isfinite(value)) else float(value)) for name, value in features.items()}


def quarter_ends(start: date, end: date) -> list[date]:
    dates: list[date] = []
    for year in range(start.year, end.year + 1):
        for month, day in ((3, 31), (6, 30), (9, 30), (12, 31)):
            value = date(year, month, day)
            if start <= value <= end:
                dates.append(value)
    return dates


@lru_cache(maxsize=4096)
def _cached_features(ticker: str, as_of: date) -> tuple[tuple[str, float | None], ...]:
    return tuple(features_for(ticker, as_of).items())


def build_dataset(
    tickers: Iterable[str] | None = None,
    start: date | None = None,
    end: date | None = None,
    horizon_months: int = 3,
) -> pd.DataFrame:
    from evaluation.backtest import compute_backtest

    tickers = list(tickers or DEFAULT_UNIVERSE)
    today = date.today()
    end = end or add_months(today, -horizon_months)
    start = start or date(max(2018, end.year - 7), 3, 31)
    rows: list[dict[str, Any]] = []
    for as_of in quarter_ends(start, end):
        for ticker in tickers:
            try:
                features = dict(_cached_features(ticker.upper(), as_of))
                if sum(1 for v in features.values() if v is not None) < 12:
                    continue
                future = compute_backtest(ticker.upper(), as_of, horizon_months)
                if future.forward_return is None:
                    continue
                row = {
                    "ticker": ticker.upper(),
                    "as_of": as_of,
                    **features,
                    "forward_return": future.forward_return,
                    "excess_return": future.excess_return,
                    "label": int(future.forward_return > 0),
                    "excess_label": int((future.excess_return or 0) > 0),
                }
                rows.append(row)
            except Exception:
                continue
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["as_of"] = pd.to_datetime(frame["as_of"])
    return frame


def feature_row(ticker: str, as_of: date) -> pd.DataFrame:
    features = features_for(ticker, as_of)
    return pd.DataFrame([features])[FEATURE_NAMES]
