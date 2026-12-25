from datetime import date

import pandas as pd
import pytest

from evaluation.portfolio import compare, default_end, simulate


def _closes():
    index = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-07-01", "2020-07-02", "2021-01-04"])
    return pd.DataFrame(
        {
            "AAA": [100, 110, 120, 120, 180],   # +20% first half, +50% second half
            "BBB": [100, 90, 80, 80, 80],       # -20%, then flat
            "SPY": [100, 101, 105, 105, 110],
        },
        index=index,
        dtype=float,
    )


CASES = [
    {"ticker": "AAA", "as_of": "2020-01-02", "rating": "Buy"},
    {"ticker": "BBB", "as_of": "2020-01-02", "rating": "Hold"},
    {"ticker": "AAA", "as_of": "2020-07-01", "rating": "Hold"},
    {"ticker": "BBB", "as_of": "2020-07-01", "rating": "Buy"},
]


def test_buy_rated_uses_only_ratings_from_each_date():
    result = simulate(CASES, "buy_rated", cost_bps=0, end=date(2021, 1, 4), closes=_closes())
    # Period 1 holds AAA (+20%), period 2 holds BBB (0%): total +20%.
    assert result["total_return"] == pytest.approx(0.20, abs=1e-6)
    assert [p["holdings"] for p in result["periods"]] == [["AAA"], ["BBB"]]
    assert result["turnover_total"] == pytest.approx(3.0)  # 1 in, then 1 out + 1 in


def test_costs_and_equal_weight_drift():
    no_cost = simulate(CASES, "universe_ew", cost_bps=0, end=date(2021, 1, 4), closes=_closes())
    # Half in each: period 1 = (1.2 + 0.8)/2 = 1.0; weights drift to 60/40; period 2 is rebalanced
    # to 50/50 -> (1.5 + 1.0)/2 = 1.25.
    assert no_cost["total_return"] == pytest.approx(0.25, abs=1e-6)
    with_cost = simulate(CASES, "universe_ew", cost_bps=100, end=date(2021, 1, 4), closes=_closes())
    assert with_cost["total_return"] < no_cost["total_return"]


def test_cash_when_nothing_selected():
    cases = [{"ticker": "AAA", "as_of": "2020-01-02", "rating": "Hold"}]
    result = simulate(cases, "buy_rated", cost_bps=0, end=date(2020, 7, 1), closes=_closes())
    assert result["total_return"] == 0
    assert result["periods"][0]["holdings"] == []


def test_compare_reports_excess_vs_spy(monkeypatch):
    from evaluation import portfolio

    monkeypatch.setattr(portfolio, "_closes", lambda tickers, start, end: _closes())
    out = compare(CASES, cost_bps=0)
    assert set(out["strategies"]) == {"buy_rated", "universe_ew", "spy", "hold_rated"}
    spy = out["strategies"]["spy"]
    assert spy["excess_cagr_vs_spy"] == 0 and spy["information_ratio"] is None
    assert out["end"] == default_end([date(2020, 1, 2), date(2020, 7, 1)]).isoformat()


def test_period_difference():
    from evaluation.portfolio import period_difference

    a = {"periods": [{"rebalance": "x", "period_return": 0.10}, {"rebalance": "y", "period_return": 0.0}]}
    b = {"periods": [{"rebalance": "x", "period_return": 0.05}, {"rebalance": "y", "period_return": 0.02}]}
    out = period_difference(a, b, n_boot=200)
    assert out["n_periods"] == 2 and out["periods_won"] == 1
    assert out["mean_period_difference"] == 0.015
    assert out["ci95"][0] <= 0.015 <= out["ci95"][1]
