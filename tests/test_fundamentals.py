from datetime import date

from data import providers
from tools.financial_data import compute_fundamental_metrics, get_peer_comparison


def test_financials_point_in_time():
    as_of = date(2024, 6, 30)
    financials = providers.get_financials("NVDA", as_of)
    assert financials.periods
    for period in financials.periods:
        assert (period.filed_at or period.period_end) <= as_of
    # The Q2 2024 filing was published after 2024-06-30 and must be excluded.
    assert max(p.period_end for p in financials.periods) < date(2024, 6, 30)


def test_fundamental_metrics():
    metrics = compute_fundamental_metrics("NVDA", date(2024, 6, 30))
    for name in ("Revenue (TTM)", "Gross Margin", "Operating Margin", "FCF Margin", "ROIC", "P/E", "P/S"):
        metric = metrics.get(name)
        assert metric is not None, name
        assert metric.value is not None, name
    assert metrics.growth["revenue_yoy"] is not None
    assert metrics.market_cap and metrics.market_cap > 0
    assert 0 < metrics.value("Gross Margin") < 1


def test_peer_comparison():
    comparison = get_peer_comparison("NVDA", date(2024, 6, 30))
    assert comparison.rows
    assert comparison.rows[0].is_primary
    assert len(comparison.rows) >= 3
    assert comparison.percentile_ranks["roic"]["NVDA"] is not None
