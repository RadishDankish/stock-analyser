"""Deterministic technical indicators.

All indicator math is implemented here with pandas/numpy.  LLM agents only
interpret these numbers; they never compute them.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from core.schemas import TechnicalSignals
from core.utils import clamp, round_or_none
from data.providers import get_price_frame


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).mean()


def ema(series: pd.Series, window: int) -> pd.Series:
    return series.ewm(span=window, adjust=False, min_periods=window).mean()


def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    values = 100 - (100 / (1 + rs))
    return values.fillna(50.0)


def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    line = ema(series, fast) - ema(series, slow)
    signal_line = line.ewm(span=signal, adjust=False).mean()
    hist = line - signal_line
    return pd.DataFrame({"macd": line, "signal": signal_line, "hist": hist})


def atr(frame: pd.DataFrame, window: int = 14) -> pd.Series:
    high = frame["high"]
    low = frame["low"]
    close = frame["close"]
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()


def bollinger(series: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    mid = sma(series, window)
    std = series.rolling(window=window, min_periods=window).std()
    return pd.DataFrame({"mid": mid, "upper": mid + num_std * std, "lower": mid - num_std * std})


def max_drawdown(series: pd.Series) -> float:
    if series.empty:
        return 0.0
    running_max = series.cummax()
    drawdown = series / running_max - 1
    return float(drawdown.min())


def annualized_volatility(series: pd.Series, periods: int = 252) -> float | None:
    if len(series) < 20:
        return None
    returns = series.pct_change().dropna()
    if returns.empty:
        return None
    return float(returns.std() * np.sqrt(periods))


def _last(series: pd.Series) -> float | None:
    if series is None or len(series) == 0:
        return None
    value = series.iloc[-1]
    if pd.isna(value):
        return None
    return float(value)


def _signal_from_threshold(value: float | None, bull: float, bear: float, invert: bool = False) -> str:
    if value is None:
        return "neutral"
    if invert:
        return "bullish" if value < bull else "bearish" if value > bear else "neutral"
    return "bullish" if value > bull else "bearish" if value < bear else "neutral"


def compute_technical_snapshot(
    ticker: str, as_of: date, frame: pd.DataFrame | None = None
) -> TechnicalSignals:
    frame = frame if frame is not None else get_price_frame(ticker, as_of)
    ticker = ticker.upper()
    if frame is None or len(frame) < 30:
        return TechnicalSignals(
            ticker=ticker,
            as_of=as_of,
            summary="Insufficient price history for technical analysis.",
            signals={"data": "insufficient"},
        )
    frame = frame.sort_values("date").reset_index(drop=True)
    close = frame["close"].astype(float)
    volume = frame["volume"].astype(float)
    price = float(close.iloc[-1])

    sma20 = sma(close, 20)
    sma50 = sma(close, 50)
    sma200 = sma(close, 200)
    ema20 = ema(close, 20)
    rsi14 = rsi(close, 14)
    macd_frame = macd(close)
    atr14 = atr(frame, 14)
    boll = bollinger(close, 20)
    ret_1m = price / float(close.iloc[-22]) - 1 if len(close) > 22 else None
    ret_3m = price / float(close.iloc[-64]) - 1 if len(close) > 64 else None
    ret_6m = price / float(close.iloc[-127]) - 1 if len(close) > 127 else None
    ret_12m = price / float(close.iloc[-253]) - 1 if len(close) > 253 else None
    vol_1y = annualized_volatility(close.tail(252))
    mdd_1y = max_drawdown(close.tail(252)) if len(close) > 20 else None
    volume_20 = float(volume.tail(20).mean())
    volume_60 = float(volume.tail(60).mean()) if len(volume) >= 60 else volume_20
    volume_ratio = volume_20 / volume_60 if volume_60 else 1.0

    values = {
        "price": price,
        "sma_20": _last(sma20),
        "sma_50": _last(sma50),
        "sma_200": _last(sma200),
        "ema_20": _last(ema20),
        "rsi_14": _last(rsi14),
        "macd": _last(macd_frame["macd"]),
        "macd_signal": _last(macd_frame["signal"]),
        "macd_hist": _last(macd_frame["hist"]),
        "atr_14": _last(atr14),
        "atr_pct": _last(atr14) / price if _last(atr14) and price else None,
        "bollinger_upper": _last(boll["upper"]),
        "bollinger_mid": _last(boll["mid"]),
        "bollinger_lower": _last(boll["lower"]),
        "return_1m": ret_1m,
        "return_3m": ret_3m,
        "return_6m": ret_6m,
        "return_12m": ret_12m,
        "volatility_1y": vol_1y,
        "max_drawdown_1y": mdd_1y,
        "volume_ratio": volume_ratio,
        "support_20d": float(frame["low"].tail(20).min()),
        "resistance_20d": float(frame["high"].tail(20).max()),
        "support_60d": float(frame["low"].tail(60).min()),
        "resistance_60d": float(frame["high"].tail(60).max()),
    }
    values = {k: round_or_none(v, 4) for k, v in values.items()}

    s200 = values["sma_200"]
    s50 = values["sma_50"]
    s20 = values["sma_20"]
    signals = {
        "price_vs_200dma": "above" if s200 and price > s200 else "below" if s200 else "unknown",
        "sma_20_vs_50": "bullish" if s20 and s50 and s20 > s50 else "bearish" if s20 and s50 else "unknown",
        "rsi": "overbought" if (values["rsi_14"] or 50) > 70 else "oversold" if (values["rsi_14"] or 50) < 30 else "neutral",
        "macd": "bullish" if (values["macd_hist"] or 0) > 0 else "bearish",
        "bollinger": "upper_band" if values["bollinger_upper"] and price > values["bollinger_upper"] else "lower_band" if values["bollinger_lower"] and price < values["bollinger_lower"] else "inside",
        "volume": "expanding" if volume_ratio > 1.15 else "contracting" if volume_ratio < 0.85 else "stable",
        "trend": "uptrend" if s50 and s200 and price > s50 > s200 else "downtrend" if s50 and s200 and price < s50 < s200 else "mixed",
        "momentum": "positive" if (ret_6m or 0) > 0 else "negative",
    }

    trend_score = 50.0
    trend_score += 15 if signals["price_vs_200dma"] == "above" else -15
    trend_score += 10 if signals["sma_20_vs_50"] == "bullish" else -10
    trend_score += 10 if signals["macd"] == "bullish" else -10
    momentum_score = 50.0
    momentum_score += clamp((ret_3m or 0) * 250, -25, 25)
    momentum_score += clamp((ret_6m or 0) * 120, -15, 15)
    if signals["rsi"] == "overbought":
        momentum_score -= 8
    elif signals["rsi"] == "oversold":
        momentum_score += 8
    volume_score = 50.0 + (10 if signals["volume"] == "expanding" else -5 if signals["volume"] == "contracting" else 0)
    total = clamp(trend_score * 0.55 + momentum_score * 0.30 + volume_score * 0.15, 0, 100)

    trend = "positive" if trend_score >= 62 else "negative" if trend_score <= 38 else "neutral"
    momentum = "positive" if momentum_score >= 62 else "negative" if momentum_score <= 38 else "neutral"
    volatility = (
        "high" if (vol_1y or 0) > 0.45 else "low" if (vol_1y or 0) < 0.22 else "normal"
    )
    summary = (
        f"Price ${price:.2f} is {signals['price_vs_200dma']} the 200-day SMA"
        + (f" (${s200:.2f})" if s200 else "")
        + f"; the 20-day SMA is {signals['sma_20_vs_50']} versus the 50-day; "
        f"RSI(14) is {values['rsi_14']:.1f} ({signals['rsi']}); MACD is {signals['macd']}; "
        f"6-month momentum is {(ret_6m or 0) * 100:+.1f}%; 1-year volatility is "
        f"{(vol_1y or 0) * 100:.1f}%; volume is {signals['volume']}."
    )
    return TechnicalSignals(
        ticker=ticker,
        as_of=as_of,
        price=round(price, 4),
        indicators=values,
        signals=signals,
        trend=trend,
        momentum=momentum,
        volatility=volatility,
        volume_trend=signals["volume"],
        support=values["support_20d"],
        resistance=values["resistance_20d"],
        score=round(total, 2),
        summary=summary,
    )


def calculate_indicators(ticker: str, as_of: date) -> TechnicalSignals:
    return compute_technical_snapshot(ticker, as_of)
