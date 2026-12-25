from datetime import date

from evaluation.benchmark_analysis import _auc, analyse, cluster_bootstrap


def _row(ticker, as_of, rating, conf, r3, x3=0.0, ml=None):
    return {
        "ticker": ticker, "as_of": as_of, "rating": rating, "confidence": conf,
        "judge_overall": 90.0, "ret_3m": r3, "excess_3m": x3, "ret_6m": r3, "excess_6m": x3,
        "ret_12m": None, "excess_12m": None, "ml_probability": ml,
    }


def test_directional_accuracy_is_compared_with_always_buy():
    rows = [
        _row("A", "2020-06-28", "Buy", 0.7, 0.10, 0.02),
        _row("B", "2020-06-28", "Buy", 0.6, -0.05, -0.04),
        _row("C", "2020-12-31", "Sell", 0.6, -0.02, -0.03),
        _row("D", "2020-12-31", "Hold", 0.5, 0.04, 0.01),
        _row("E", "2021-06-28", "Buy", 0.8, 0.07, 0.03),
    ]
    out = analyse(rows, n_boot=50)
    h = out["horizons"]["3M"]
    assert h["n_calls"] == 4
    assert h["directional_accuracy"] == 0.75           # A, C, E correct; B wrong
    assert h["always_buy_accuracy_same_cases"] == 0.5  # A and E went up among the 4 calls
    assert h["edge_vs_always_buy"] == 0.25
    assert h["excess_by_rating"]["Hold"] == {"n": 1, "mean_excess": 0.01}
    assert out["horizons"]["12M"]["n_with_outcome"] == 0
    assert out["calibration_3m"]["n"] == 4


def test_cluster_bootstrap_resamples_dates():
    rows = [{"as_of": d, "v": v} for d, v in [("a", 1), ("b", 0), ("c", 1), ("d", 1)]]
    low, high = cluster_bootstrap(rows, lambda s: sum(r["v"] for r in s) / len(s), n_boot=200)
    assert 0 <= low <= 0.75 <= high <= 1
    assert cluster_bootstrap(rows[:2], lambda s: 1.0) == (None, None)


def test_auc_and_ml_block():
    assert _auc([0.9, 0.8, 0.2], [1, 1, 0]) == 1.0
    assert _auc([0.5, 0.5], [1, 0]) == 0.5
    rows = [_row("A", "2022-06-28", "Buy", 0.6, 0.1, ml=0.7), _row("B", "2022-06-28", "Hold", 0.5, -0.1, ml=0.4)]
    assert analyse(rows, n_boot=10)["ml_3m"]["auc"] == 1.0


def test_news_events_respect_lookback_window():
    from tools.news import extract_events

    as_of = date(2024, 6, 28)
    recent = extract_events("AAPL", as_of, lookback_days=180)
    everything = extract_events("AAPL", as_of, lookback_days=100000)
    assert len(everything) >= len(recent)
    assert all((as_of - e["date"]).days <= 180 for e in recent)
