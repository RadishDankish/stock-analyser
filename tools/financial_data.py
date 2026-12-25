"""Deterministic fundamental calculations and peer comparison."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd

from core.schemas import (
    FinancialPeriod,
    Financials,
    FundamentalMetrics,
    Metric,
    PeerComparison,
    PeerRow,
)
from core.utils import cagr, fmt_pct, pct_change, round_or_none, safe_div
from data import providers, synthetic


def _sum(periods: list[FinancialPeriod], field: str) -> float | None:
    values = [getattr(p, field) for p in periods]
    if any(v is None for v in values) or not values:
        return None
    return float(sum(values))


def _avg(values: list[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    return sum(clean) / len(clean)


def _ttm(periods: list[FinancialPeriod], field: str) -> float | None:
    return _sum(periods[-4:], field) if len(periods) >= 4 else None


def _metric(name: str, value: float | None, unit: str, period: str | None, formula: str | None = None) -> Metric:
    return Metric(name=name, value=round_or_none(value, 4), unit=unit, period=period, formula=formula)


def compute_fundamental_metrics(
    ticker: str,
    as_of: date,
    financials: Financials | None = None,
    price: float | None = None,
) -> FundamentalMetrics:
    ticker = ticker.upper()
    financials = financials or providers.get_financials(ticker, as_of)
    periods = financials.as_of(as_of)
    if len(periods) < 5:
        return FundamentalMetrics(ticker=ticker, as_of=as_of, source=financials.source)

    latest = periods[-1]
    price = price if price is not None else providers.latest_close(ticker, as_of)
    shares = latest.shares_outstanding
    market_cap = price * shares if price and shares else None

    ttm = periods[-4:]
    prior_ttm = periods[-8:-4] if len(periods) >= 8 else []
    year_ago_quarter = periods[-5]

    revenue_ttm = _ttm(periods, "revenue")
    revenue_prior = _sum(prior_ttm, "revenue") if prior_ttm else None
    revenue_growth = pct_change(revenue_ttm, revenue_prior)
    # Quarter YoY for seasonality-aware growth.
    revenue_q_yoy = pct_change(latest.revenue, year_ago_quarter.revenue)
    net_income_ttm = _ttm(periods, "net_income")
    eps_ttm = _ttm(periods, "eps")
    fcf_ttm = _ttm(periods, "free_cash_flow")
    ebitda_ttm = _ttm(periods, "ebitda")
    operating_income_ttm = _ttm(periods, "operating_income")
    gross_profit_ttm = _ttm(periods, "gross_profit")

    eps_prior = _sum(prior_ttm, "eps") if prior_ttm else pct_change(latest.eps, year_ago_quarter.eps)
    eps_growth = pct_change(eps_ttm, eps_prior)

    gross_margin = safe_div(gross_profit_ttm, revenue_ttm)
    operating_margin = safe_div(operating_income_ttm, revenue_ttm)
    net_margin = safe_div(net_income_ttm, revenue_ttm)
    fcf_margin = safe_div(fcf_ttm, revenue_ttm)

    debt_equity = safe_div(latest.total_debt, latest.total_equity)
    current_ratio = safe_div(latest.current_assets, latest.current_liabilities)
    equity_avg = _avg([p.total_equity for p in ttm])
    roe = safe_div(net_income_ttm, equity_avg)
    tax_rate = 0.15
    nopat = operating_income_ttm * (1 - tax_rate) if operating_income_ttm is not None else None
    invested_capital = (
        (latest.total_equity or 0) + (latest.total_debt or 0) - (latest.cash or 0)
        if latest.total_equity is not None
        else None
    )
    roic = safe_div(nopat, invested_capital)

    pe = safe_div(price, eps_ttm) if eps_ttm and eps_ttm > 0 else None
    ps = safe_div(market_cap, revenue_ttm)
    enterprise_value = (
        (market_cap or 0) + (latest.total_debt or 0) - (latest.cash or 0)
        if market_cap is not None
        else None
    )
    ev_ebitda = safe_div(enterprise_value, ebitda_ttm) if ebitda_ttm and ebitda_ttm > 0 else None
    fcf_yield = safe_div(fcf_ttm, market_cap) if market_cap else None

    # 3-year revenue CAGR using TTM windows.
    revenue_3y_ago = None
    if len(periods) >= 16:
        revenue_3y_ago = _sum(periods[-16:-12], "revenue")
    rev_cagr_3y = cagr(revenue_3y_ago, revenue_ttm, 3.0)

    period_label = f"TTM {periods[-1].period_end.isoformat()}"
    metrics = [
        _metric("Revenue (TTM)", revenue_ttm, "usd", period_label),
        _metric("Revenue Growth YoY", revenue_growth, "pct", period_label, "TTM revenue / prior TTM revenue - 1"),
        _metric("Revenue Growth (QoQ YoY)", revenue_q_yoy, "pct", latest.period_end.isoformat()),
        _metric("Revenue CAGR 3Y", rev_cagr_3y, "pct", period_label),
        _metric("EPS (TTM)", eps_ttm, "usd", period_label),
        _metric("EPS Growth YoY", eps_growth, "pct", period_label),
        _metric("Gross Margin", gross_margin, "pct", period_label, "gross profit / revenue"),
        _metric("Operating Margin", operating_margin, "pct", period_label, "operating income / revenue"),
        _metric("Net Margin", net_margin, "pct", period_label, "net income / revenue"),
        _metric("FCF Margin", fcf_margin, "pct", period_label, "free cash flow / revenue"),
        _metric("Debt / Equity", debt_equity, "x", latest.period_end.isoformat()),
        _metric("Current Ratio", current_ratio, "x", latest.period_end.isoformat()),
        _metric("ROE", roe, "pct", period_label, "net income / average equity"),
        _metric("ROIC", roic, "pct", period_label, "NOPAT / invested capital"),
        _metric("P/E", pe, "x", "current price / TTM EPS"),
        _metric("P/S", ps, "x", "market cap / TTM revenue"),
        _metric("EV/EBITDA", ev_ebitda, "x", "enterprise value / TTM EBITDA"),
        _metric("FCF Yield", fcf_yield, "pct", "TTM FCF / market cap"),
        _metric("Market Cap", market_cap, "usd", latest.period_end.isoformat()),
        _metric("Enterprise Value", enterprise_value, "usd", latest.period_end.isoformat()),
    ]
    return FundamentalMetrics(
        ticker=ticker,
        as_of=as_of,
        metrics=metrics,
        growth={
            "revenue_yoy": round_or_none(revenue_growth, 4),
            "revenue_q_yoy": round_or_none(revenue_q_yoy, 4),
            "eps_yoy": round_or_none(eps_growth, 4),
            "revenue_cagr_3y": round_or_none(rev_cagr_3y, 4),
        },
        period_end=latest.period_end,
        price=round_or_none(price, 4),
        market_cap=round_or_none(market_cap, 2),
        shares_outstanding=shares,
        source=financials.source,
    )


def _peer_row(metrics: FundamentalMetrics, name: str, is_primary: bool = False) -> PeerRow:
    return PeerRow(
        ticker=metrics.ticker,
        name=name,
        market_cap=metrics.market_cap,
        revenue_growth=metrics.value("Revenue Growth YoY"),
        eps_growth=metrics.value("EPS Growth YoY"),
        gross_margin=metrics.value("Gross Margin"),
        operating_margin=metrics.value("Operating Margin"),
        fcf_margin=metrics.value("FCF Margin"),
        roic=metrics.value("ROIC"),
        pe=metrics.value("P/E"),
        ps=metrics.value("P/S"),
        ev_ebitda=metrics.value("EV/EBITDA"),
        debt_equity=metrics.value("Debt / Equity"),
        is_primary=is_primary,
    )


def _percentile(values: list[float | None], value: float | None, higher_better: bool = True) -> float | None:
    clean = [v for v in values if v is not None]
    if value is None or len(clean) < 2:
        return None
    if higher_better:
        rank = sum(1 for v in clean if v <= value)
    else:
        rank = sum(1 for v in clean if v >= value)
    return round(rank / len(clean), 4)


def get_peers(ticker: str) -> list[str]:
    return synthetic.peer_universe(ticker)


def get_peer_comparison(
    ticker: str, as_of: date, peers: list[str] | None = None
) -> PeerComparison:
    ticker = ticker.upper()
    peer_list = peers or get_peers(ticker)
    peer_list = [p.upper() for p in peer_list if p.upper() != ticker]
    primary_financials = providers.get_financials(ticker, as_of)
    primary = compute_fundamental_metrics(ticker, as_of, primary_financials)
    rows = [_peer_row(primary, providers.get_company_profile(ticker)["name"], is_primary=True)]
    for peer in peer_list:
        try:
            financials = providers.get_financials(peer, as_of)
            metrics = compute_fundamental_metrics(peer, as_of, financials)
            rows.append(_peer_row(metrics, providers.get_company_profile(peer)["name"]))
        except Exception:
            continue
    fields_higher = {
        "revenue_growth": True,
        "eps_growth": True,
        "gross_margin": True,
        "operating_margin": True,
        "fcf_margin": True,
        "roic": True,
        "pe": False,
        "ps": False,
        "ev_ebitda": False,
        "debt_equity": False,
    }
    ranks: dict[str, dict[str, float | None]] = {}
    for field, higher in fields_higher.items():
        values = [getattr(r, field) for r in rows]
        ranks[field] = {
            r.ticker: _percentile(values, getattr(r, field), higher_better=higher) for r in rows
        }
    primary_row = rows[0]
    peer_rows = rows[1:]
    peer_avg_growth = _avg([r.revenue_growth for r in peer_rows])
    peer_avg_pe = _avg([r.pe for r in peer_rows])
    narrative_bits = [
        f"{ticker} revenue growth is {fmt_pct(primary_row.revenue_growth)} versus a peer average of {fmt_pct(peer_avg_growth)}.",
        f"Gross margin is {fmt_pct(primary_row.gross_margin)} and FCF margin is {fmt_pct(primary_row.fcf_margin)}.",
    ]
    if primary_row.pe and peer_avg_pe:
        premium = primary_row.pe / peer_avg_pe - 1
        relation = (
            f"a {premium*100:.1f}% premium to"
            if premium >= 0
            else f"a {abs(premium)*100:.1f}% discount to"
        )
        narrative_bits.append(
            f"The stock trades at {primary_row.pe:.1f}x TTM earnings, {relation} the peer average of {peer_avg_pe:.1f}x."
        )
    if primary_row.roic is not None:
        narrative_bits.append(f"ROIC is {fmt_pct(primary_row.roic)}.")
    return PeerComparison(
        ticker=ticker,
        as_of=as_of,
        peers=[r.ticker for r in peer_rows],
        rows=rows,
        narrative=" ".join(narrative_bits),
        percentile_ranks=ranks,
        source=primary.source,
    )


def get_earnings(ticker: str, as_of: date) -> list[dict[str, Any]]:
    financials = providers.get_financials(ticker, as_of)
    periods = financials.as_of(as_of)[-8:]
    out = []
    for period in periods:
        out.append(
            {
                "ticker": ticker.upper(),
                "period_end": period.period_end.isoformat(),
                "filed_at": (period.filed_at or period.period_end).isoformat(),
                "revenue": period.revenue,
                "eps": period.eps,
                "net_income": period.net_income,
                "free_cash_flow": period.free_cash_flow,
                "gross_margin": safe_div(period.gross_profit, period.revenue),
                "operating_margin": safe_div(period.operating_income, period.revenue),
            }
        )
    return out


def financial_history_frame(ticker: str, as_of: date) -> pd.DataFrame:
    financials = providers.get_financials(ticker, as_of)
    rows = [p.model_dump() for p in financials.as_of(as_of)]
    return pd.DataFrame(rows)
