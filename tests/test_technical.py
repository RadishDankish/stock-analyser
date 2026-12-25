from datetime import date

import numpy as np
import pandas as pd

from data import providers
from tools.technical_indicators import (
    annualized_volatility,
    compute_technical_snapshot,
    macd,
    max_drawdown,
    rsi,
    sma,
)


def test_sma_and_rsi_bounds():
    series = pd.Series(np.linspace(100, 200, 100))
    assert sma(series, 20).iloc[-1] > 100
    values = rsi(series, 14).dropna()
    assert ((values >= 0) & (values <= 100)).all()


def test_indicators_are_deterministic():
    a = providers.get_price_frame("NVDA", date(2024, 6, 30))
    b = providers.get_price_frame("NVDA", date(2024, 6, 30))
    assert a.equals(b)
    snapshot = compute_technical_snapshot("NVDA", date(2024, 6, 30), a)
    assert snapshot.price is not None
    assert snapshot.indicators["sma_200"] is not None
    assert snapshot.signals["trend"] in ("uptrend", "downtrend", "mixed")
    assert 0 <= snapshot.score <= 100


def test_macd_and_drawdown():
    series = pd.Series(np.sin(np.linspace(0, 20, 200)) + 10)
    frame = macd(series)
    assert {"macd", "signal", "hist"}.issubset(frame.columns)
    assert max_drawdown(pd.Series([10, 12, 8, 9])) < 0
    assert annualized_volatility(pd.Series([10.0] * 40)) == 0.0
