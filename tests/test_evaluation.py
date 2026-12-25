from datetime import date

from evaluation.backtest import compute_backtest, compute_backtests
from evaluation.calibration import (
    brier_score,
    calibration_report,
    expected_calibration_error,
    reliability_table,
)
from evaluation.temporal import temporal_audit


def test_temporal_audit_no_leakage():
    audit = temporal_audit("NVDA", date(2023, 6, 30))
    assert audit["leakage_detected"] is False
    assert audit["temporal_robustness"] == 1.0
    assert audit["checks"]["prices"]["max_date"] <= "2023-06-30"
    assert audit["checks"]["financials"]["max_filed_at"] <= "2023-06-30"


def test_backtest_horizons():
    results = compute_backtests("AAPL", date(2022, 6, 30), [3, 6, 12], rating="Buy")
    assert len(results) == 3
    for result in results:
        assert result.forward_return is not None
        assert result.start_date <= date(2022, 6, 30)
        assert result.end_date is not None
    assert results[0].directional_correct in (True, False)


def test_calibration_metrics():
    confidences = [0.1, 0.1, 0.9, 0.9]
    outcomes = [0, 0, 1, 1]
    assert expected_calibration_error(confidences, outcomes) == 0.1
    assert brier_score(confidences, outcomes) == 0.01
    table = reliability_table(confidences, outcomes)
    assert len(table) == 10
    report = calibration_report(confidences, outcomes)
    assert report["n"] == 4
    assert report["bins"]
