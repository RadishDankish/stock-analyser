"""Deterministic synthetic data fixtures.

These fixtures make the entire pipeline reproducible offline and provide
historical data for walk-forward benchmarks (free market APIs only expose a few
recent quarters).  They are clearly labelled ``synthetic`` in every report.

The generator is seeded per ticker, so repeated runs and tests produce exactly
the same prices, statements, filings and news.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from core.schemas import FinancialPeriod
from core.utils import add_months, stable_seed


@dataclass(frozen=True)
class CompanyFixture:
    ticker: str
    name: str
    sector: str
    industry: str
    description: str
    base_revenue: float  # annual revenue around the 2024 fiscal year
    growth: float
    gross_margin: float
    operating_margin: float
    fcf_margin: float
    shares: float
    employees: int
    beta: float = 1.1
    debt_ratio: float = 0.25
    cash_ratio: float = 0.15
    asset_intensity: float = 1.1
    capex_intensity: float = 0.05


PROFILES: dict[str, CompanyFixture] = {
    "AAPL": CompanyFixture("AAPL", "Apple Inc.", "Technology", "Consumer Electronics",
        "Designs and sells smartphones, personal computers, wearables and digital services.",
        391e9, 0.05, 0.46, 0.30, 0.27, 15.2e9, 164000, 1.15, 0.35, 0.18, 1.15, 0.03),
    "MSFT": CompanyFixture("MSFT", "Microsoft Corporation", "Technology", "Software - Infrastructure",
        "Develops productivity software, cloud infrastructure, operating systems and AI services.",
        245e9, 0.15, 0.70, 0.44, 0.30, 7.43e9, 228000, 1.05, 0.18, 0.22, 1.25, 0.07),
    "NVDA": CompanyFixture("NVDA", "NVIDIA Corporation", "Technology", "Semiconductors",
        "Designs accelerated computing platforms, GPUs and networking systems for AI and graphics.",
        96e9, 0.55, 0.75, 0.55, 0.45, 24.6e9, 29600, 1.65, 0.12, 0.28, 0.85, 0.04),
    "AMD": CompanyFixture("AMD", "Advanced Micro Devices, Inc.", "Technology", "Semiconductors",
        "Supplies CPUs, GPUs and adaptive computing products for data center, client and embedded markets.",
        25.8e9, 0.16, 0.52, 0.11, 0.12, 1.62e9, 26000, 1.55, 0.15, 0.18, 0.95, 0.05),
    "AVGO": CompanyFixture("AVGO", "Broadcom Inc.", "Technology", "Semiconductors",
        "Provides semiconductor and infrastructure software solutions for data center, networking and broadband.",
        51e9, 0.24, 0.74, 0.46, 0.41, 4.7e9, 37000, 1.25, 0.55, 0.10, 1.45, 0.04),
    "TSM": CompanyFixture("TSM", "Taiwan Semiconductor Manufacturing Company", "Technology", "Semiconductors",
        "Operates the world's largest dedicated semiconductor foundry serving fabless chip designers.",
        90e9, 0.25, 0.55, 0.42, 0.30, 5.19e9, 76000, 1.20, 0.20, 0.30, 1.60, 0.32),
    "INTC": CompanyFixture("INTC", "Intel Corporation", "Technology", "Semiconductors",
        "Designs and manufactures CPUs, foundry services and edge computing platforms.",
        54e9, -0.01, 0.40, 0.03, -0.04, 4.3e9, 124800, 0.95, 0.35, 0.12, 1.70, 0.18),
    "AMZN": CompanyFixture("AMZN", "Amazon.com, Inc.", "Consumer Cyclical", "Internet Retail",
        "Operates global e-commerce marketplaces, AWS cloud infrastructure and advertising businesses.",
        638e9, 0.12, 0.48, 0.11, 0.07, 10.5e9, 1525000, 1.20, 0.22, 0.18, 1.05, 0.07),
    "GOOGL": CompanyFixture("GOOGL", "Alphabet Inc.", "Communication Services", "Internet Content & Information",
        "Provides search, advertising, YouTube, cloud computing and AI products.",
        350e9, 0.14, 0.58, 0.31, 0.22, 12.3e9, 181000, 1.05, 0.08, 0.24, 1.20, 0.10),
    "META": CompanyFixture("META", "Meta Platforms, Inc.", "Communication Services", "Internet Content & Information",
        "Operates Facebook, Instagram, WhatsApp and invests heavily in AI and mixed reality.",
        165e9, 0.20, 0.81, 0.42, 0.30, 2.55e9, 74000, 1.20, 0.12, 0.25, 1.10, 0.12),
    "TSLA": CompanyFixture("TSLA", "Tesla, Inc.", "Consumer Cyclical", "Auto Manufacturers",
        "Designs, manufactures and sells electric vehicles, energy storage and solar products.",
        97e9, 0.08, 0.18, 0.08, 0.05, 3.2e9, 140000, 1.80, 0.10, 0.22, 1.15, 0.09),
    "JPM": CompanyFixture("JPM", "JPMorgan Chase & Co.", "Financial Services", "Banks - Diversified",
        "Provides consumer banking, investment banking, asset management and payments services.",
        180e9, 0.07, 0.60, 0.36, 0.24, 2.9e9, 310000, 1.10, 0.55, 0.20, 3.5, 0.03),
    "XOM": CompanyFixture("XOM", "Exxon Mobil Corporation", "Energy", "Oil & Gas Integrated",
        "Explores for and produces crude oil and natural gas, and manufactures fuels and chemicals.",
        340e9, 0.01, 0.30, 0.14, 0.10, 4.4e9, 62000, 0.90, 0.18, 0.10, 1.00, 0.07),
    "WMT": CompanyFixture("WMT", "Walmart Inc.", "Consumer Defensive", "Discount Stores",
        "Operates global supercenters, warehouse clubs and an expanding e-commerce marketplace.",
        665e9, 0.05, 0.24, 0.04, 0.03, 8.0e9, 2100000, 0.60, 0.28, 0.10, 1.00, 0.035),
    "COST": CompanyFixture("COST", "Costco Wholesale Corporation", "Consumer Defensive", "Discount Stores",
        "Operates membership warehouse clubs with a limited-assortment, high-turnover model.",
        254e9, 0.07, 0.12, 0.04, 0.03, 444e6, 333000, 0.75, 0.18, 0.14, 1.05, 0.04),
    "DELL": CompanyFixture("DELL", "Dell Technologies Inc.", "Technology", "Computer Hardware",
        "Sells enterprise infrastructure, servers, storage, PCs and hybrid cloud services.",
        95e9, 0.02, 0.22, 0.06, 0.05, 700e6, 120000, 1.10, 0.45, 0.12, 1.30, 0.02),
    "ORCL": CompanyFixture("ORCL", "Oracle Corporation", "Technology", "Software - Infrastructure",
        "Provides database software, cloud infrastructure and enterprise applications.",
        55e9, 0.08, 0.70, 0.28, 0.20, 2.75e9, 159000, 1.05, 0.65, 0.12, 1.35, 0.06),
    "CRM": CompanyFixture("CRM", "Salesforce, Inc.", "Technology", "Software - Application",
        "Provides customer relationship management and enterprise AI applications.",
        38e9, 0.09, 0.76, 0.20, 0.25, 970e6, 72600, 1.20, 0.12, 0.20, 1.25, 0.03),
    "QCOM": CompanyFixture("QCOM", "QUALCOMM Incorporated", "Technology", "Semiconductors",
        "Designs mobile processors, wireless modems and automotive connectivity chips.",
        38e9, 0.08, 0.56, 0.25, 0.22, 1.11e9, 49000, 1.20, 0.20, 0.22, 1.10, 0.04),
    "BABA": CompanyFixture("BABA", "Alibaba Group Holding Limited", "Consumer Cyclical", "Internet Retail",
        "Operates e-commerce platforms, cloud computing and logistics services in China.",
        130e9, 0.05, 0.38, 0.15, 0.12, 2.4e9, 200000, 1.05, 0.15, 0.30, 1.10, 0.06),
    "NFLX": CompanyFixture("NFLX", "Netflix, Inc.", "Communication Services", "Entertainment",
        "Operates a global subscription streaming service and advertising-supported tier.",
        39e9, 0.13, 0.45, 0.25, 0.18, 430e6, 13000, 1.25, 0.30, 0.14, 0.95, 0.02),
    "SNAP": CompanyFixture("SNAP", "Snap Inc.", "Communication Services", "Internet Content & Information",
        "Operates Snapchat and an advertising platform focused on augmented reality.",
        5.4e9, 0.10, 0.55, -0.05, 0.02, 1.65e9, 5300, 1.40, 0.35, 0.25, 1.10, 0.05),
    "PINS": CompanyFixture("PINS", "Pinterest, Inc.", "Communication Services", "Internet Content & Information",
        "Operates a visual discovery and shopping platform.",
        3.3e9, 0.15, 0.77, 0.08, 0.20, 680e6, 4000, 1.30, 0.08, 0.28, 1.00, 0.03),
    "GM": CompanyFixture("GM", "General Motors Company", "Consumer Cyclical", "Auto Manufacturers",
        "Designs and manufactures vehicles and develops autonomous and electric vehicle technology.",
        175e9, 0.03, 0.12, 0.07, 0.05, 1.1e9, 163000, 1.25, 0.65, 0.18, 1.40, 0.07),
    "F": CompanyFixture("F", "Ford Motor Company", "Consumer Cyclical", "Auto Manufacturers",
        "Manufactures trucks, SUVs and electric vehicles and provides financing services.",
        175e9, 0.02, 0.10, 0.03, 0.03, 3.9e9, 177000, 1.30, 0.70, 0.20, 1.45, 0.07),
    "RIVN": CompanyFixture("RIVN", "Rivian Automotive, Inc.", "Consumer Cyclical", "Auto Manufacturers",
        "Designs and manufactures electric adventure vehicles and commercial vans.",
        5e9, 0.10, 0.10, -1.0, -0.8, 1.0e9, 14000, 1.90, 0.45, 0.35, 1.30, 0.16),
    "NIO": CompanyFixture("NIO", "NIO Inc.", "Consumer Cyclical", "Auto Manufacturers",
        "Designs and manufactures premium electric vehicles and battery-swapping infrastructure.",
        9e9, 0.15, 0.10, -0.20, -0.15, 2.1e9, 32000, 1.70, 0.40, 0.30, 1.35, 0.12),
    "BAC": CompanyFixture("BAC", "Bank of America Corporation", "Financial Services", "Banks - Diversified",
        "Provides consumer, commercial and investment banking services.",
        100e9, 0.04, 0.60, 0.32, 0.20, 7.9e9, 213000, 1.15, 0.60, 0.20, 3.4, 0.02),
    "C": CompanyFixture("C", "Citigroup Inc.", "Financial Services", "Banks - Diversified",
        "Provides cross-border banking, markets and wealth management services.",
        80e9, 0.03, 0.58, 0.25, 0.15, 1.9e9, 239000, 1.25, 0.62, 0.22, 3.2, 0.02),
    "WFC": CompanyFixture("WFC", "Wells Fargo & Company", "Financial Services", "Banks - Diversified",
        "Provides retail and commercial banking, lending and wealth management.",
        80e9, 0.03, 0.58, 0.28, 0.18, 3.5e9, 226000, 1.10, 0.60, 0.20, 3.3, 0.02),
    "GS": CompanyFixture("GS", "The Goldman Sachs Group, Inc.", "Financial Services", "Capital Markets",
        "Provides investment banking, trading and asset management services.",
        50e9, 0.05, 0.65, 0.30, 0.20, 330e6, 45300, 1.30, 0.65, 0.25, 4.0, 0.02),
    "MS": CompanyFixture("MS", "Morgan Stanley", "Financial Services", "Capital Markets",
        "Provides wealth management, investment banking and trading services.",
        55e9, 0.05, 0.65, 0.28, 0.18, 1.6e9, 80000, 1.25, 0.62, 0.22, 3.8, 0.02),
    "CVX": CompanyFixture("CVX", "Chevron Corporation", "Energy", "Oil & Gas Integrated",
        "Explores, produces and refines oil and natural gas.",
        200e9, 0.01, 0.28, 0.12, 0.09, 1.8e9, 45000, 0.90, 0.18, 0.10, 1.05, 0.07),
    "COP": CompanyFixture("COP", "ConocoPhillips", "Energy", "Oil & Gas E&P",
        "Explores for and produces crude oil and natural gas globally.",
        60e9, 0.03, 0.32, 0.18, 0.12, 1.2e9, 9900, 1.00, 0.20, 0.12, 1.10, 0.08),
    "SHEL": CompanyFixture("SHEL", "Shell plc", "Energy", "Oil & Gas Integrated",
        "Provides integrated energy, refining, chemicals and low-carbon solutions.",
        300e9, 0.02, 0.25, 0.10, 0.08, 6.2e9, 103000, 0.95, 0.22, 0.12, 1.05, 0.06),
    "BP": CompanyFixture("BP", "BP p.l.c.", "Energy", "Oil & Gas Integrated",
        "Provides oil, natural gas, refined products and low-carbon energy.",
        210e9, 0.01, 0.22, 0.08, 0.06, 2.9e9, 87800, 1.00, 0.25, 0.12, 1.10, 0.06),
    "TTE": CompanyFixture("TTE", "TotalEnergies SE", "Energy", "Oil & Gas Integrated",
        "Produces and markets oil, natural gas and renewable electricity.",
        220e9, 0.03, 0.28, 0.12, 0.09, 2.3e9, 100000, 0.95, 0.22, 0.12, 1.05, 0.07),
    "TGT": CompanyFixture("TGT", "Target Corporation", "Consumer Defensive", "Discount Stores",
        "Operates general merchandise stores with owned brands and same-day fulfillment.",
        106e9, 0.03, 0.26, 0.05, 0.04, 460e6, 415000, 0.95, 0.30, 0.10, 1.10, 0.04),
    "KR": CompanyFixture("KR", "The Kroger Co.", "Consumer Defensive", "Grocery Stores",
        "Operates supermarkets, pharmacies and e-commerce fulfillment.",
        150e9, 0.03, 0.22, 0.03, 0.025, 680e6, 414000, 0.65, 0.35, 0.08, 1.00, 0.03),
    "HD": CompanyFixture("HD", "The Home Depot, Inc.", "Consumer Cyclical", "Home Improvement Retail",
        "Operates home improvement retail stores and professional contractor services.",
        160e9, 0.04, 0.34, 0.14, 0.11, 990e6, 465000, 1.00, 0.35, 0.08, 1.10, 0.03),
    "SPY": CompanyFixture("SPY", "SPDR S&P 500 ETF Trust", "Index", "Large Blend",
        "Exchange-traded fund tracking the S&P 500 index.",
        1000e9, 0.08, 0.45, 0.25, 0.22, 1.0e9, 0, 1.0, 0.0, 0.0, 1.0, 0.0),
}

SECTORS = ["Technology", "Healthcare", "Consumer Cyclical", "Industrials", "Financial Services", "Energy", "Communication Services"]


def _hash_unit(*parts: Any) -> float:
    return (stable_seed(*parts) % 10_000) / 10_000


def get_profile(ticker: str) -> dict[str, Any]:
    ticker = ticker.upper()
    fixture = PROFILES.get(ticker)
    if fixture is None:
        u = _hash_unit(ticker, "profile")
        fixture = CompanyFixture(
            ticker=ticker,
            name=f"{ticker} Holdings",
            sector=SECTORS[stable_seed(ticker, "sector") % len(SECTORS)],
            industry="Diversified",
            description=f"{ticker} is a company in the {SECTORS[stable_seed(ticker, 'sector') % len(SECTORS)]} sector.",
            base_revenue=5e9 * (0.4 + u * 4),
            growth=-0.05 + u * 0.35,
            gross_margin=0.25 + u * 0.4,
            operating_margin=0.02 + u * 0.25,
            fcf_margin=-0.02 + u * 0.2,
            shares=2e8 + u * 1.5e9,
            employees=int(1000 + u * 90000),
            beta=0.8 + u * 0.8,
        )
    if ticker == "SPY":
        price = 500.0
    else:
        price = 20 + _hash_unit(ticker, "price") * 280
        price *= (1 + fixture.growth * 1.2) ** 4
    return {
        "ticker": ticker,
        "name": fixture.name,
        "sector": fixture.sector,
        "industry": fixture.industry,
        "description": fixture.description,
        "employees": fixture.employees,
        "beta": fixture.beta,
        "shares_outstanding": fixture.shares,
        "price": round(price, 2),
        "market_cap": round(price * fixture.shares, 2),
        "currency": "USD",
        "country": "United States",
        "exchange": "SYNTH",
        "website": None,
        "source": "synthetic",
    }


def _market_returns(dates: pd.DatetimeIndex) -> np.ndarray:
    rng = np.random.default_rng(stable_seed("MARKET", "returns"))
    n = len(dates)
    mu = 0.085 / 252
    sigma = 0.16 / math.sqrt(252)
    returns = rng.normal(mu, sigma, n)
    # Deterministic crisis windows for realistic drawdowns.
    windows = [
        ("2018-10-01", "2018-12-24", -0.0022),
        ("2020-02-20", "2020-03-23", -0.0110),
        ("2020-03-24", "2020-08-31", 0.0055),
        ("2022-01-03", "2022-10-14", -0.0016),
        ("2022-10-17", "2023-07-31", 0.0021),
        ("2025-02-15", "2025-04-15", -0.0018),
        ("2025-04-16", "2025-12-31", 0.0016),
    ]
    for start, end, extra in windows:
        mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
        returns[mask] += extra
    return returns


_PRICE_CACHE: dict[str, pd.DataFrame] = {}


def price_history(ticker: str, start: date, end: date) -> pd.DataFrame:
    """Full deterministic daily OHLCV history, sliced to the requested range."""
    ticker = ticker.upper()
    full_start = date(2015, 1, 2)
    full_end = max(end, date.today())
    key = f"{ticker}:{full_end.isoformat()}"
    if key not in _PRICE_CACHE:
        dates = pd.bdate_range(full_start, full_end)
        market = _market_returns(dates)
        profile = get_profile(ticker)
        seed = stable_seed(ticker, "price-path")
        rng = np.random.default_rng(seed)
        beta = float(profile["beta"]) if ticker != "SPY" else 0.0
        drift = (0.06 + _hash_unit(ticker, "drift") * 0.10) / 252
        idio_vol = (0.16 + _hash_unit(ticker, "vol") * 0.24) / math.sqrt(252)
        if ticker == "SPY":
            rets = market.copy()
        else:
            rets = beta * market + rng.normal(drift, idio_vol, len(dates))
        # Earnings-gap style jumps, deterministic and sparse.
        jump_rng = np.random.default_rng(stable_seed(ticker, "jumps"))
        jumps = jump_rng.normal(0, 1, len(dates))
        jump_mask = np.abs(jumps) > 3.4
        rets[jump_mask] += jump_rng.choice([-1, 1], jump_mask.sum()) * 0.035
        rets = np.clip(rets, -0.18, 0.18)
        base_price = 25 + _hash_unit(ticker, "base") * 180
        if ticker == "SPY":
            base_price = 200
        prices = base_price * np.cumprod(1 + rets)
        prices = np.maximum(prices, 1.0)

        prev = np.concatenate([[prices[0] / (1 + rets[0])], prices[:-1]])
        gap = rng.normal(0, 0.003, len(dates))
        opens = prev * (1 + gap)
        intraday = np.abs(rng.normal(0.008, 0.006, len(dates)))
        highs = np.maximum(opens, prices) * (1 + intraday)
        lows = np.minimum(opens, prices) * (1 - intraday)
        base_volume = 3e6 + _hash_unit(ticker, "volume") * 40e6
        volume = base_volume * np.exp(rng.normal(0, 0.55, len(dates))) * (1 + np.abs(rets) * 12)
        frame = pd.DataFrame(
            {
                "date": [d.date() for d in dates],
                "open": np.round(opens, 4),
                "high": np.round(np.maximum(highs, np.maximum(opens, prices)), 4),
                "low": np.round(np.maximum(np.minimum(lows, np.minimum(opens, prices)), 0.5), 4),
                "close": np.round(prices, 4),
                "volume": np.round(volume, 0),
            }
        )
        _PRICE_CACHE[key] = frame
    frame = _PRICE_CACHE[key]
    return frame[(frame["date"] >= start) & (frame["date"] <= end)].reset_index(drop=True)


def _quarter_ends(start: date, end: date) -> list[date]:
    out: list[date] = []
    for year in range(start.year, end.year + 1):
        for month, day in ((3, 31), (6, 30), (9, 30), (12, 31)):
            value = date(year, month, day)
            if start <= value <= end:
                out.append(value)
    return out


@lru_cache(maxsize=256)
def financial_periods(ticker: str) -> list[FinancialPeriod]:
    """Quarterly statements from 2016 through the most recent completed quarter."""
    ticker = ticker.upper()
    fixture = PROFILES.get(ticker)
    if fixture is None:
        profile = get_profile(ticker)
        fixture = CompanyFixture(
            ticker,
            profile["name"],
            profile["sector"],
            profile["industry"],
            profile["description"],
            base_revenue=profile["market_cap"] / 4,
            growth=0.08,
            gross_margin=0.40,
            operating_margin=0.15,
            fcf_margin=0.10,
            shares=profile["shares_outstanding"],
            employees=profile["employees"],
        )
    today = date.today()
    last_q = _quarter_ends(date(2016, 1, 1), today)
    if not last_q:
        return []
    periods: list[FinancialPeriod] = []
    reference = date(2024, 12, 31)
    ref_index = next((i for i, q in enumerate(last_q) if q >= reference), len(last_q) - 1)
    ref_revenue = fixture.base_revenue / 4
    rng = np.random.default_rng(stable_seed(ticker, "fundamentals"))
    quarterly_growth = (1 + fixture.growth) ** 0.25
    for i, q in enumerate(last_q):
        step = i - ref_index
        revenue = ref_revenue * (quarterly_growth ** step)
        # seasonality + small noise
        seasonal = 1 + 0.035 * math.sin((q.month / 12) * 2 * math.pi + 0.6)
        revenue *= seasonal * (1 + rng.normal(0, 0.015))
        revenue = max(revenue, 1e6)

        # Margins trend gently from a lower base in 2016 to today's profile.
        maturity = min(1.0, max(0.0, (i / max(len(last_q) - 1, 1))))
        gross_margin = fixture.gross_margin - 0.05 * (1 - maturity) + rng.normal(0, 0.006)
        operating_margin = fixture.operating_margin - 0.05 * (1 - maturity) + rng.normal(0, 0.008)
        net_margin = operating_margin * 0.78 + rng.normal(0, 0.004)
        gross_profit = revenue * gross_margin
        operating_income = revenue * operating_margin
        net_income = revenue * net_margin
        shares = fixture.shares * (1 - 0.0015 * (i - ref_index))
        shares = max(shares, 1e6)
        eps = net_income / shares
        ebitda = operating_income * 1.16
        ocf = net_income * 1.28 + rng.normal(0, revenue * 0.01)
        capex = revenue * (fixture.capex_intensity + rng.normal(0, 0.006))
        fcf = ocf - capex
        assets = revenue * fixture.asset_intensity * 4 * (1 + rng.normal(0, 0.02))
        debt = assets * fixture.debt_ratio * (1 + rng.normal(0, 0.03))
        cash = assets * fixture.cash_ratio * (1 + rng.normal(0, 0.05))
        equity = max(assets - debt * 0.85 - cash * 0.15, assets * 0.25)
        period_end = q
        is_annual = q.month == 12
        filed_at = period_end + timedelta(days=60 if is_annual else 45)
        periods.append(
            FinancialPeriod(
                period_end=period_end,
                filed_at=filed_at,
                period_type="quarter",
                revenue=round(revenue, 2),
                cost_of_revenue=round(revenue - gross_profit, 2),
                gross_profit=round(gross_profit, 2),
                operating_income=round(operating_income, 2),
                net_income=round(net_income, 2),
                eps=round(eps, 4),
                ebitda=round(ebitda, 2),
                interest_expense=round(debt * 0.045 / 4, 2),
                operating_cash_flow=round(ocf, 2),
                capex=round(capex, 2),
                free_cash_flow=round(fcf, 2),
                total_assets=round(assets, 2),
                current_assets=round(assets * (0.42 + rng.normal(0, 0.02)), 2),
                current_liabilities=round(assets * (0.24 + rng.normal(0, 0.02)), 2),
                inventory=round(assets * 0.08, 2),
                receivables=round(assets * 0.11, 2),
                total_debt=round(debt, 2),
                cash=round(cash, 2),
                total_equity=round(equity, 2),
                shares_outstanding=round(shares, 0),
            )
        )
    return periods


NEWS_TEMPLATES = [
    (
        "investor day",
        "hosted an investor day",
        "Management outlined long-term targets for growth, margins and capital returns.",
        "neutral",
    ),
    (
        "product launch",
        "launched a new product line",
        "The company introduced new products aimed at expanding its addressable market and deepening customer relationships.",
        "positive",
    ),
    (
        "partnership",
        "announced a strategic partnership",
        "Management announced a multi-year partnership intended to broaden distribution and accelerate product adoption.",
        "positive",
    ),
    (
        "analyst action",
        "received an analyst rating change",
        "Sell-side analysts revised their views on the shares, citing demand trends and valuation.",
        "neutral",
    ),
    (
        "regulatory review",
        "faces a regulatory review",
        "Regulators opened a review of certain business practices, creating near-term uncertainty.",
        "negative",
    ),
    (
        "supply chain",
        "flagged supply-chain constraints",
        "Management cited component availability and logistics costs as factors affecting near-term shipments.",
        "negative",
    ),
    (
        "share repurchase",
        "expanded its share repurchase program",
        "The board authorized additional buybacks, supported by free cash flow generation.",
        "positive",
    ),
    (
        "executive change",
        "announced a senior executive transition",
        "The company announced a leadership transition affecting one of its operating segments.",
        "neutral",
    ),
    (
        "customer concentration",
        "disclosed customer concentration risk",
        "Filings indicate that a small number of customers account for a meaningful share of revenue.",
        "negative",
    ),
    (
        "margin pressure",
        "highlighted margin pressure",
        "Input costs and competitive pricing were cited as headwinds to near-term profitability.",
        "negative",
    ),
    (
        "capital investment",
        "announced significant capital investment",
        "The company plans to invest in capacity and infrastructure to support expected demand.",
        "positive",
    ),
    (
        "macro headwinds",
        "noted macroeconomic uncertainty",
        "Management described a cautious demand environment amid higher interest rates and currency volatility.",
        "negative",
    ),
]


def news_events(ticker: str, as_of: date) -> list[dict[str, Any]]:
    """Deterministic news items, each with a full article-style body."""
    ticker = ticker.upper()
    profile = get_profile(ticker)
    periods = [p for p in financial_periods(ticker) if (p.filed_at or p.period_end) <= as_of]
    out: list[dict[str, Any]] = []
    rng = np.random.default_rng(stable_seed(ticker, "news"))
    for period in periods[-12:]:
        # Earnings article.
        growth = None
        prior = next((p for p in periods if p.period_end < period.period_end), None)
        if prior and prior.revenue:
            growth = (period.revenue - prior.revenue) / prior.revenue
        sentiment = 0.15 if (growth or 0) > 0 else -0.15
        body = (
            f"{profile['name']} ({ticker}) reported quarterly revenue of ${period.revenue/1e9:.2f} billion "
            f"and diluted EPS of ${period.eps:.2f} for the quarter ended {period.period_end}. "
            f"Gross margin was {(period.gross_profit/period.revenue*100 if period.revenue else 0):.1f}% "
            f"and operating margin was {(period.operating_income/period.revenue*100 if period.revenue else 0):.1f}%. "
            f"Free cash flow was ${period.free_cash_flow/1e9:.2f} billion. "
            + ("Revenue increased versus the prior quarter." if sentiment > 0 else "Revenue declined versus the prior quarter.")
        )
        published = (period.filed_at or period.period_end) + timedelta(days=1)
        if published <= as_of:
            out.append(
                {
                    "ticker": ticker,
                    # Named by the period end (not "Q1 2024"): calendar quarters are not fiscal
                    # quarters, and the article text states the period end date.
                    "event": f"results for the quarter ended {period.period_end}",
                    "date": published,
                    "sentiment": round(max(-0.9, min(0.9, sentiment + rng.normal(0, 0.12))), 3),
                    "category": "quarterly results",
                    "title": f"{ticker} reports results for the quarter ended {period.period_end}",
                    "text": body,
                    "source": "Synthetic Newswire",
                    "doc_type": "news",
                    "url": None,
                }
            )
        # Additional event between quarters.
        template = NEWS_TEMPLATES[stable_seed(ticker, period.period_end, "template") % len(NEWS_TEMPLATES)]
        category, action, description, polarity = template
        event_date = (period.filed_at or period.period_end) + timedelta(days=20 + stable_seed(ticker, period.period_end) % 55)
        if event_date > as_of:
            continue
        extra_sentiment = {"positive": 0.55, "negative": -0.5, "neutral": 0.0}[polarity] + rng.normal(0, 0.12)
        text = (
            f"{profile['name']} ({ticker}) {action}. {description} "
            f"The development was reported on {event_date} and relates to the company's "
            f"{profile['industry'].lower()} business. Investors are assessing the potential impact on "
            f"revenue growth, margins and competitive positioning."
        )
        out.append(
            {
                "ticker": ticker,
                "event": action,
                "date": event_date,
                "sentiment": round(max(-0.9, min(0.9, extra_sentiment)), 3),
                "category": category,
                "title": f"{ticker}: {action}",
                "text": text,
                "source": "Synthetic Newswire",
                "doc_type": "news",
                "url": None,
            }
        )
    return out


def _filing_sections(ticker: str, period: FinancialPeriod, annual: bool) -> list[tuple[str, str]]:
    profile = get_profile(ticker)
    revenue = period.revenue or 0
    gm = (period.gross_profit / revenue * 100) if revenue else 0
    om = (period.operating_income / revenue * 100) if revenue else 0
    fcfm = (period.free_cash_flow / revenue * 100) if revenue else 0
    debt = period.total_debt or 0
    equity = period.total_equity or 1
    sections: list[tuple[str, str]] = []
    sections.append(
        (
            "Business",
            f"{profile['name']} operates in the {profile['industry']} segment of the {profile['sector']} sector. "
            f"{profile['description']} The company employed approximately {profile['employees']:,} people at the end "
            f"of the reporting period. Revenue for the period ended {period.period_end} was ${revenue/1e9:.2f} billion. "
            f"Management focuses on product development, customer expansion and operating efficiency. "
            f"Competition is intense and includes both established platforms and emerging specialists.",
        )
    )
    sections.append(
        (
            "Risk Factors",
            "The company faces risks related to competition, customer concentration, supply chain disruption, "
            "rapid technological change, cybersecurity, intellectual property, international operations and "
            "macroeconomic conditions. A limited number of customers may account for a significant portion of "
            "revenue. Regulatory scrutiny of large technology platforms and sector-specific rules could increase "
            "compliance costs. Input cost inflation and capacity constraints could pressure gross margins. "
            f"The company's debt-to-equity ratio was approximately {debt/equity:.2f}x at period end. "
            "These factors could materially affect results of operations.",
        )
    )
    sections.append(
        (
            "Management's Discussion and Analysis",
            f"Revenue was ${revenue/1e9:.2f} billion for the quarter ended {period.period_end}. "
            f"Gross margin was {gm:.1f}% and operating margin was {om:.1f}%. "
            f"Net income was ${(period.net_income or 0)/1e9:.2f} billion, or ${period.eps:.2f} per diluted share. "
            f"Free cash flow was ${(period.free_cash_flow or 0)/1e9:.2f} billion, a free cash flow margin of {fcfm:.1f}%. "
            "Management believes demand remains healthy but noted uncertainty in the macro environment and "
            "continued investment in research and development, capacity and go-to-market activities. "
            "Operating cash flow and available liquidity are expected to fund near-term capital requirements.",
        )
    )
    sections.append(
        (
            "Financial Statements",
            f"Consolidated Statements of Operations: revenue ${revenue:,.0f}; gross profit ${period.gross_profit or 0:,.0f}; "
            f"operating income ${period.operating_income or 0:,.0f}; net income ${period.net_income or 0:,.0f}; "
            f"diluted EPS ${period.eps or 0:.2f}. Consolidated Balance Sheet: total assets ${period.total_assets or 0:,.0f}; "
            f"cash ${period.cash or 0:,.0f}; total debt ${debt:,.0f}; total equity ${equity:,.0f}. "
            f"Cash Flow: operating cash flow ${period.operating_cash_flow or 0:,.0f}; capital expenditure "
            f"${abs(period.capex or 0):,.0f}; free cash flow ${period.free_cash_flow or 0:,.0f}.",
        )
    )
    if annual:
        sections.append(
            (
                "Competition and Strategy",
                f"The company competes on performance, price, ecosystem breadth and reliability. "
                f"Key strategic priorities include expanding its addressable market, improving {profile['industry'].lower()} "
                "unit economics and investing in next-generation products. Management expects competition to remain "
                "intense and does not guarantee that current market share will be maintained.",
            )
        )
    return sections


def sec_documents(ticker: str, as_of: date) -> list[dict[str, Any]]:
    """Synthetic 10-K / 10-Q / earnings transcript documents."""
    ticker = ticker.upper()
    profile = get_profile(ticker)
    periods = [p for p in financial_periods(ticker) if (p.filed_at or p.period_end) <= as_of]
    docs: list[dict[str, Any]] = []
    for period in periods[-16:]:
        annual = period.period_end.month == 12
        filed = period.filed_at or period.period_end
        if filed > as_of:
            continue
        sections = _filing_sections(ticker, period, annual)
        docs.append(
            {
                "id": f"sec:{ticker}:{period.period_end.isoformat()}:{'10-K' if annual else '10-Q'}",
                "ticker": ticker,
                "doc_type": "10-K" if annual else "10-Q",
                "title": f"{profile['name']} {ticker} {'10-K' if annual else '10-Q'} — period ended {period.period_end}",
                "source": "SEC EDGAR (synthetic fixture)",
                "url": None,
                "published_at": filed,
                "source_quality": 1.0,
                "sections": sections,
                "text": "\n\n".join(f"{name}\n{body}" for name, body in sections),
            }
        )
        # Earnings transcript for quarters.
        transcript = (
            f"Prepared remarks for {profile['name']} ({ticker}) quarter ended {period.period_end}. "
            f"Chief Executive Officer: Thank you for joining. Revenue was ${(period.revenue or 0)/1e9:.2f} billion. "
            f"Gross margin was {(period.gross_profit or 0)/(period.revenue or 1)*100:.1f}% and operating margin was "
            f"{(period.operating_income or 0)/(period.revenue or 1)*100:.1f}%. Demand for our products remained resilient, "
            "although we continue to monitor macroeconomic conditions and supply constraints. "
            f"Chief Financial Officer: Free cash flow was ${(period.free_cash_flow or 0)/1e9:.2f} billion. "
            f"We ended the quarter with ${(period.cash or 0)/1e9:.2f} billion of cash and ${(period.total_debt or 0)/1e9:.2f} billion of debt. "
            "We intend to continue investing in research and development, capacity and shareholder returns. "
            "Analyst Q&A: How should we think about customer concentration and competition? "
            "Management: We have a diversified customer base, but a small number of customers remain important. "
            "Competition is intense and we compete on performance, ecosystem and reliability."
        )
        docs.append(
            {
                "id": f"earnings:{ticker}:{period.period_end.isoformat()}",
                "ticker": ticker,
                "doc_type": "earnings",
                "title": f"{ticker} Q{((period.period_end.month-1)//3)+1} {period.period_end.year} earnings call transcript",
                "source": "Synthetic earnings transcript",
                "url": None,
                "published_at": filed + timedelta(days=1),
                "source_quality": 0.8,
                "sections": [
                    ("Prepared Remarks", transcript[: len(transcript) // 2]),
                    ("Analyst Q&A", transcript[len(transcript) // 2 :]),
                ],
                "text": transcript,
            }
        )
    return docs


def peer_universe(ticker: str) -> list[str]:
    from core.config import get_settings

    ticker = ticker.upper()
    configured = get_settings().peers.get(ticker, [])
    if configured:
        return configured[: get_settings().data.max_peers]
    profile = get_profile(ticker)
    candidates = [
        t for t, f in PROFILES.items() if t != ticker and f.sector == profile["sector"]
    ]
    if not candidates:
        candidates = [t for t in PROFILES if t != ticker]
    candidates.sort(key=lambda t: stable_seed(ticker, t))
    return candidates[: get_settings().data.max_peers]
