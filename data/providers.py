"""Normalized data providers with live (yfinance/EDGAR) and synthetic modes.

``EQUITY_DATA_SOURCE`` controls behavior:

* ``synthetic`` (default) — fully deterministic fixtures, ideal for evaluation
  and tests.
* ``live`` — yfinance market data and SEC EDGAR filings, with graceful fallback.
* ``auto`` — try live, fall back to synthetic.

Every provider returns the same normalized models so agents never need to know
where the data came from.
"""

from __future__ import annotations

import html
import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from core.config import ROOT_DIR, get_settings
from core.schemas import FinancialPeriod, Financials, PriceBar
from core.utils import parse_date, stable_seed
from data.cache import DiskCache
from data import synthetic

_profile_cache = DiskCache("profiles")
_price_cache = DiskCache("prices")
_financial_cache = DiskCache("financials")
_news_cache = DiskCache("news")
_docs_cache = DiskCache("documents")


def data_source() -> str:
    return get_settings().data.source


def using_live() -> bool:
    return data_source() in ("live", "auto")


def using_local() -> bool:
    return data_source() == "local"


def _live_enabled() -> bool:
    return using_live()


def _download_dir(ticker: str) -> Path:
    path = Path(get_settings().data.download_dir)
    if not path.is_absolute():
        path = ROOT_DIR / path
    return path / ticker.upper()


def _local_file(ticker: str, name: str) -> Path | None:
    path = _download_dir(ticker) / name
    return path if path.exists() else None


def _read_local_json(ticker: str, name: str) -> Any | None:
    path = _local_file(ticker, name)
    if not path:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _split_factor(period_end: date, splits: list[dict[str, Any]]) -> float:
    """Cumulative split ratio after ``period_end``, over the whole downloaded split history.

    Local ``prices.csv`` holds Yahoo's adjusted close, which is adjusted for *every* split up
    to the download date. SEC per-share facts and share counts are as reported, so they must be
    scaled by the same splits, including those after the analysis date, or P/E and market cap
    are off by the later split ratios (NVDA mid-2019 showed P/E 0.77 instead of ~35).
    This changes units only: price/EPS and price*shares are unchanged by a split, so no
    information about later performance enters the analysis.
    """
    factor = 1.0
    for split in splits:
        split_date = parse_date(split.get("date"))
        ratio = split.get("ratio")
        if split_date and ratio and period_end < split_date:
            factor *= float(ratio)
    return factor


# --------------------------------------------------------------------------- prices
def price_frame(ticker: str, start: date, end: date, as_of: date | None = None) -> pd.DataFrame:
    ticker = ticker.upper()
    cutoff = min(end, as_of) if as_of else end
    if using_local():
        path = _local_file(ticker, "prices.csv")
        if path is not None:
            try:
                frame = pd.read_csv(path)
                frame["date"] = pd.to_datetime(frame["date"]).dt.date
                frame = frame[(frame["date"] >= start) & (frame["date"] <= cutoff)]
                frame = frame.sort_values("date").reset_index(drop=True)
                return frame.reindex(columns=["date", "open", "high", "low", "close", "volume"])
            except Exception:
                return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
    if _live_enabled():
        cached = _price_cache.get(f"live:{ticker}:{cutoff.isoformat()}")
        if cached is not None:
            return cached
        try:
            import yfinance as yf

            hist = yf.Ticker(ticker).history(
                start=start.isoformat(),
                end=(cutoff + timedelta(days=1)).isoformat(),
                auto_adjust=True,
                timeout=12,
            )
            if hist is not None and len(hist) > 5:
                hist = hist.reset_index()
                date_col = "Date" if "Date" in hist.columns else hist.columns[0]
                frame = pd.DataFrame(
                    {
                        "date": [parse_date(v) for v in hist[date_col]],
                        "open": hist["Open"].astype(float).values,
                        "high": hist["High"].astype(float).values,
                        "low": hist["Low"].astype(float).values,
                        "close": hist["Close"].astype(float).values,
                        "volume": hist["Volume"].astype(float).values,
                    }
                )
                frame = frame.dropna(subset=["date"])
                _price_cache.set(f"live:{ticker}:{cutoff.isoformat()}", frame)
                return frame
        except Exception:
            pass
    frame = synthetic.price_history(ticker, start, cutoff)
    return frame


def get_price_history(
    ticker: str, start: date, end: date, as_of: date | None = None
) -> list[PriceBar]:
    frame = price_frame(ticker, start, end, as_of)
    return [PriceBar(**row) for row in frame.to_dict("records")]


def get_price_frame(ticker: str, as_of: date, lookback_days: int | None = None) -> pd.DataFrame:
    settings = get_settings()
    lookback = lookback_days or settings.data.default_lookback_days
    start = as_of - timedelta(days=lookback)
    return price_frame(ticker, start, as_of, as_of=as_of)


def get_company_profile(ticker: str, as_of: date | None = None) -> dict[str, Any]:
    ticker = ticker.upper()
    if using_local():
        profile = _read_local_json(ticker, "profile.json")
        if profile:
            profile["source"] = profile.get("source") or "local-download"
            return profile
        return {
            "ticker": ticker,
            "name": ticker,
            "sector": "Unknown",
            "industry": "Unknown",
            "description": "",
            "employees": 0,
            "beta": 1.0,
            "shares_outstanding": 0.0,
            "price": None,
            "market_cap": None,
            "currency": "USD",
            "country": "",
            "exchange": "",
            "website": None,
            "source": "local-missing",
        }
    cached = _profile_cache.get(f"live:{ticker}")
    if cached is not None and using_live():
        return cached
    if _live_enabled():
        try:
            import yfinance as yf

            info = yf.Ticker(ticker).info
            if info and info.get("longName"):
                profile = {
                    "ticker": ticker,
                    "name": info.get("longName") or info.get("shortName") or ticker,
                    "sector": info.get("sector") or "Unknown",
                    "industry": info.get("industry") or "Unknown",
                    "description": info.get("longBusinessSummary") or "",
                    "employees": int(info.get("fullTimeEmployees") or 0),
                    "beta": float(info.get("beta") or 1.0),
                    "shares_outstanding": float(
                        info.get("sharesOutstanding") or info.get("impliedSharesOutstanding") or 0
                    ),
                    "price": info.get("currentPrice") or info.get("regularMarketPrice"),
                    "market_cap": info.get("marketCap"),
                    "currency": info.get("currency") or "USD",
                    "country": info.get("country") or "",
                    "exchange": info.get("exchange") or "",
                    "website": info.get("website"),
                    "source": "yfinance",
                }
                _profile_cache.set(f"live:{ticker}", profile)
                return profile
        except Exception:
            pass
    return synthetic.get_profile(ticker)


# ----------------------------------------------------------------------- financials
def _safe_get(frame: pd.DataFrame, labels: list[str], column: Any) -> float | None:
    for label in labels:
        if label in frame.index:
            value = frame.loc[label, column]
            if pd.notna(value):
                try:
                    return float(value)
                except (TypeError, ValueError):
                    continue
    return None


def _live_financials(ticker: str, as_of: date) -> Financials | None:
    try:
        import yfinance as yf

        tk = yf.Ticker(ticker)
        income = tk.quarterly_income_stmt
        balance = tk.quarterly_balance_sheet
        cashflow = tk.quarterly_cashflow
        if income is None or income.empty:
            return None
        columns = [c for c in income.columns if isinstance(c, (pd.Timestamp, datetime))]
        periods: list[FinancialPeriod] = []
        for column in sorted(columns):
            period_end = column.date() if isinstance(column, datetime) else date.today()
            revenue = _safe_get(income, ["Total Revenue", "Operating Revenue"], column)
            if revenue is None:
                continue
            gross = _safe_get(income, ["Gross Profit"], column)
            operating = _safe_get(income, ["Operating Income", "EBIT"], column)
            net = _safe_get(income, ["Net Income", "Net Income Common Stockholders"], column)
            eps = _safe_get(income, ["Diluted EPS", "Basic EPS"], column)
            ebitda = _safe_get(income, ["EBITDA", "Normalized EBITDA"], column)
            interest = _safe_get(income, ["Interest Expense", "Interest Expense Non Operating"], column)
            ocf = _safe_get(cashflow, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"], column) if cashflow is not None else None
            capex = _safe_get(cashflow, ["Capital Expenditure"], column) if cashflow is not None else None
            fcf = _safe_get(cashflow, ["Free Cash Flow"], column) if cashflow is not None else None
            assets = _safe_get(balance, ["Total Assets"], column) if balance is not None else None
            current_assets = _safe_get(balance, ["Current Assets"], column) if balance is not None else None
            current_liab = _safe_get(balance, ["Current Liabilities"], column) if balance is not None else None
            debt = _safe_get(balance, ["Total Debt"], column) if balance is not None else None
            cash = _safe_get(balance, ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"], column) if balance is not None else None
            equity = _safe_get(balance, ["Stockholders Equity", "Total Equity Gross Minority Interest"], column) if balance is not None else None
            shares = _safe_get(income, ["Diluted Average Shares", "Basic Average Shares"], column)
            periods.append(
                FinancialPeriod(
                    period_end=period_end,
                    filed_at=period_end + timedelta(days=45),
                    revenue=revenue,
                    gross_profit=gross,
                    operating_income=operating,
                    net_income=net,
                    eps=eps,
                    ebitda=ebitda,
                    interest_expense=interest,
                    operating_cash_flow=ocf,
                    capex=capex,
                    free_cash_flow=fcf if fcf is not None else (ocf + capex if ocf and capex else None),
                    total_assets=assets,
                    current_assets=current_assets,
                    current_liabilities=current_liab,
                    total_debt=debt,
                    cash=cash,
                    total_equity=equity,
                    shares_outstanding=shares,
                )
            )
        periods = [p for p in periods if (p.filed_at or p.period_end) <= as_of]
        if len(periods) < 2:
            return None
        profile = get_company_profile(ticker)
        return Financials(
            ticker=ticker,
            company_name=profile["name"],
            source="yfinance",
            periods=periods,
        )
    except Exception:
        return None


def get_financials(ticker: str, as_of: date) -> Financials:
    ticker = ticker.upper()
    if using_local():
        rows = _read_local_json(ticker, "fundamentals.json")
        if rows is not None:
            try:
                periods = [FinancialPeriod.model_validate(row) for row in rows]
                periods = [p for p in periods if (p.filed_at or p.period_end) <= as_of]
                splits = _read_local_json(ticker, "splits.json") or []
                for period in periods:
                    factor = _split_factor(period.period_end, splits)
                    if factor != 1.0:
                        if period.shares_outstanding:
                            period.shares_outstanding *= factor
                        if period.eps is not None:
                            period.eps /= factor
                profile = get_company_profile(ticker)
                return Financials(
                    ticker=ticker,
                    company_name=profile.get("name", ticker),
                    source="local-download",
                    periods=periods,
                )
            except Exception:
                pass
        return Financials(
            ticker=ticker,
            company_name=get_company_profile(ticker).get("name", ticker),
            source="local-missing",
            periods=[],
        )
    cached = _financial_cache.get(f"live:{ticker}")
    if cached is not None and using_live():
        periods = [p for p in cached if (p.filed_at or p.period_end) <= as_of]
        if len(periods) >= 2:
            return Financials(
                ticker=ticker,
                company_name=get_company_profile(ticker)["name"],
                source="yfinance",
                periods=periods,
            )
    if _live_enabled():
        live = _live_financials(ticker, as_of)
        if live is not None:
            _financial_cache.set(f"live:{ticker}", live.periods)
            return live
    profile = get_company_profile(ticker)
    periods = [
        p for p in synthetic.financial_periods(ticker) if (p.filed_at or p.period_end) <= as_of
    ]
    return Financials(
        ticker=ticker,
        company_name=profile["name"],
        source="synthetic",
        periods=periods,
    )


# ----------------------------------------------------------------------------- news
def get_news_items(ticker: str, as_of: date) -> list[dict[str, Any]]:
    ticker = ticker.upper()
    if using_local():
        # Recent headlines (Google News / Yahoo) plus historical FNSPID headlines,
        # whichever were downloaded. Duplicate titles are kept once.
        rows = []
        seen: set[str] = set()
        merged: list[dict[str, Any]] = []
        for name in ("news.json", "news_fnspid.json"):
            merged.extend(_read_local_json(ticker, name) or [])
        for row in merged:
            key = (row.get("title") or row.get("event") or "").strip().lower()
            if key and key in seen:
                continue
            seen.add(key)
            rows.append(row)
        items = []
        for row in rows:
            published = parse_date(row.get("date"))
            if not published or published > as_of:
                continue
            item = dict(row)
            item["date"] = published
            item.setdefault("event", item.get("title", ""))
            item.setdefault("text", item.get("title", ""))
            item.setdefault("source", "Downloaded news")
            item.setdefault("doc_type", "news")
            items.append(item)
        items.sort(key=lambda item: item["date"], reverse=True)
        return items[:60]
    if _live_enabled():
        try:
            import yfinance as yf

            raw = yf.Ticker(ticker).news or []
            items: list[dict[str, Any]] = []
            for entry in raw:
                content = entry.get("content", entry)
                published = parse_date(content.get("pubDate") or content.get("displayTime"))
                if not published or published > as_of:
                    continue
                title = content.get("title") or ""
                summary = content.get("summary") or content.get("description") or ""
                provider = (content.get("provider") or {}).get("displayName", "Yahoo Finance")
                if not title:
                    continue
                text = f"{title}. {summary}".strip()
                items.append(
                    {
                        "ticker": ticker,
                        "event": title,
                        "date": published,
                        "sentiment": _headline_sentiment(text),
                        "category": "news",
                        "title": title,
                        "text": text,
                        "source": provider,
                        "doc_type": "news",
                        "url": (content.get("canonicalUrl") or {}).get("url")
                        if isinstance(content.get("canonicalUrl"), dict)
                        else content.get("link"),
                    }
                )
            if items:
                items.sort(key=lambda x: x["date"], reverse=True)
                return items[:40]
        except Exception:
            pass
    items = synthetic.news_events(ticker, as_of)
    items.sort(key=lambda x: x["date"], reverse=True)
    return items


def _headline_sentiment(text: str) -> float:
    from tools.sentiment import lexical_sentiment

    return lexical_sentiment(text)


# ------------------------------------------------------------------------ SEC docs
def _strip_html(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    raw = re.sub(r"(?is)<br\s*/?>", "\n", raw)
    raw = re.sub(r"(?is)</(p|div|tr|h[1-6]|li)>", "\n", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    raw = html.unescape(raw)
    raw = re.sub(r"[ \t]+", " ", raw)
    raw = re.sub(r"\n\s*\n+", "\n\n", raw)
    return raw.strip()


_CIK_CACHE: dict[str, str] | None = None


def _cik_for(ticker: str) -> str | None:
    global _CIK_CACHE
    if _CIK_CACHE is None:
        try:
            import httpx

            headers = {"User-Agent": "EquityResearchPrototype/1.0 contact@example.com"}
            resp = httpx.get(
                "https://www.sec.gov/files/company_tickers.json",
                headers=headers,
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()
            _CIK_CACHE = {
                str(row["ticker"]).upper(): str(row["cik_str"]).zfill(10) for row in data.values()
            }
        except Exception:
            _CIK_CACHE = {}
    return _CIK_CACHE.get(ticker.upper())


def _live_sec_documents(ticker: str, as_of: date) -> list[dict[str, Any]]:
    cik = _cik_for(ticker)
    if not cik:
        return []
    try:
        import httpx

        headers = {"User-Agent": "EquityResearchPrototype/1.0 contact@example.com"}
        with httpx.Client(timeout=20, headers=headers) as client:
            sub = client.get(f"https://data.sec.gov/submissions/CIK{cik}.json").json()
            recent = sub.get("filings", {}).get("recent", {})
            forms = recent.get("form", [])
            dates = recent.get("filingDate", [])
            accessions = recent.get("accessionNumber", [])
            primary_docs = recent.get("primaryDocument", [])
            docs: list[dict[str, Any]] = []
            for form, filed, accession, primary in zip(forms, dates, accessions, primary_docs):
                if form not in ("10-K", "10-Q"):
                    continue
                filed_date = parse_date(filed)
                if not filed_date or filed_date > as_of:
                    continue
                url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{primary}"
                raw = client.get(url).text
                text = _strip_html(raw)
                if len(text) < 2000:
                    continue
                docs.append(
                    {
                        "id": f"sec:{ticker}:{accession}",
                        "ticker": ticker,
                        "doc_type": form,
                        "title": f"{ticker} {form} filed {filed_date}",
                        "source": "SEC EDGAR",
                        "url": url,
                        "published_at": filed_date,
                        "source_quality": 1.0,
                        "text": text[:120_000],
                        "sections": [("Full filing", text[:120_000])],
                    }
                )
                if len(docs) >= 4:
                    break
            return docs
    except Exception:
        return []


def get_documents(ticker: str, as_of: date) -> list[dict[str, Any]]:
    ticker = ticker.upper()
    if using_local():
        rows = _read_local_json(ticker, "filings.json")
        if rows is None:
            return []
        directory = _download_dir(ticker)
        docs = []
        for row in rows:
            published = parse_date(row.get("published_at"))
            if not published or published > as_of:
                continue
            text = ""
            text_file = row.get("text_file")
            if text_file:
                path = directory / text_file
                if path.exists():
                    try:
                        text = path.read_text(encoding="utf-8")
                    except Exception:
                        text = ""
            if not text:
                continue
            docs.append(
                {
                    "id": row.get("id", ""),
                    "ticker": ticker,
                    "doc_type": row.get("doc_type", "10-K"),
                    "title": row.get("title", ""),
                    "source": row.get("source", "SEC EDGAR"),
                    "url": row.get("url"),
                    "published_at": published,
                    "source_quality": float(row.get("source_quality", 1.0)),
                    "sections": [("Full filing", text)],
                    "text": text,
                }
            )
        return docs
    if _live_enabled():
        docs = _live_sec_documents(ticker, as_of)
        if docs:
            return docs
    return synthetic.sec_documents(ticker, as_of)


# ------------------------------------------------------------------------- market
def get_market_context(as_of: date) -> dict[str, Any]:
    """Benchmark return and volatility used for excess-return evaluation."""
    frame = get_price_frame("SPY", as_of)
    context: dict[str, Any] = {"benchmark": "SPY", "as_of": as_of.isoformat()}
    if len(frame) > 25:
        closes = frame["close"].astype(float)
        context["return_1m"] = float(closes.iloc[-1] / closes.iloc[-22] - 1)
        context["return_12m"] = float(closes.iloc[-1] / closes.iloc[-min(253, len(closes))] - 1)
        context["volatility_1y"] = float(closes.pct_change().tail(252).std() * (252**0.5))
    return context


def latest_close(ticker: str, as_of: date) -> float | None:
    frame = get_price_frame(ticker, as_of, lookback_days=30)
    if frame.empty:
        return None
    return float(frame["close"].iloc[-1])


def data_fingerprint(ticker: str, as_of: date) -> str:
    return f"{ticker.upper()}:{as_of.isoformat()}:{data_source()}:{stable_seed(ticker, as_of) % 10000}"
