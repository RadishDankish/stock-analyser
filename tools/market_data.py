"""Market-data tool functions."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from core.utils import round_or_none
from data import providers
from tools.technical_indicators import calculate_indicators, compute_technical_snapshot


def get_price_history(ticker: str, start: str | None = None, end: str | None = None, as_of: str | None = None) -> list[dict[str, Any]]:
    cutoff = date.fromisoformat(as_of) if as_of else date.today()
    start_date = date.fromisoformat(start) if start else cutoff - timedelta(days=365)
    end_date = date.fromisoformat(end) if end else cutoff
    bars = providers.get_price_history(ticker, start_date, end_date, as_of=cutoff)
    return [bar.model_dump() for bar in bars]


def get_company_profile(ticker: str, as_of: str | None = None) -> dict[str, Any]:
    cutoff = date.fromisoformat(as_of) if as_of else date.today()
    return providers.get_company_profile(ticker, cutoff)


def get_market_data(ticker: str, as_of: str | None = None) -> dict[str, Any]:
    cutoff = date.fromisoformat(as_of) if as_of else date.today()
    frame = providers.get_price_frame(ticker, cutoff, lookback_days=400)
    profile = providers.get_company_profile(ticker, cutoff)
    out: dict[str, Any] = {"ticker": ticker.upper(), "as_of": cutoff.isoformat(), "profile": profile}
    if not frame.empty:
        close = frame["close"].astype(float)
        latest = float(close.iloc[-1])
        out.update(
            {
                "price": round(latest, 4),
                "return_1d": round_or_none(latest / float(close.iloc[-2]) - 1) if len(close) > 1 else None,
                "return_1m": round_or_none(latest / float(close.iloc[-22]) - 1) if len(close) > 22 else None,
                "return_3m": round_or_none(latest / float(close.iloc[-64]) - 1) if len(close) > 64 else None,
                "return_12m": round_or_none(latest / float(close.iloc[-253]) - 1) if len(close) > 253 else None,
                "high_52w": round(float(frame["high"].tail(252).max()), 4),
                "low_52w": round(float(frame["low"].tail(252).min()), 4),
                "avg_volume_30d": round(float(frame["volume"].tail(30).mean()), 0),
                "market_cap": profile.get("market_cap"),
            }
        )
    return out


def get_price_summary(ticker: str, as_of: date) -> dict[str, Any]:
    return get_market_data(ticker, as_of.isoformat())


__all__ = [
    "get_price_history",
    "get_company_profile",
    "get_market_data",
    "get_price_summary",
    "calculate_indicators",
    "compute_technical_snapshot",
]
