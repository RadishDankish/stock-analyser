"""Download real, free data into a local reproducible bundle.

Supported public sources (no paid keys required):

* Yahoo Finance chart endpoint (unofficial but public) — prices
* Stooq CSV endpoint — prices
* SEC EDGAR companyfacts + submissions — real historical fundamentals and filings
* Google News RSS — recent headlines
* FNSPID (Hugging Face, CC BY-NC 4.0) — historical S&P 500 headlines (2009 → mid-2020 as downloaded), see data/fnspid.py
* FRED CSV endpoint — macro series (10Y, 3M, VIX)

Optional API keys are not required.  Please respect each source's terms and rate
limits; this module uses a descriptive User-Agent, caching and small request
volumes.  Downloaded data is stored under ``data/downloads/<TICKER>/`` and can be
used by the app with ``EQUITY_DATA_SOURCE=local``.
"""

from __future__ import annotations

import html
import io
import json
import os
import re
import time
from datetime import date, datetime, time as dt_time, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote_plus
from xml.etree import ElementTree as ET

import httpx
import pandas as pd

from core.config import ROOT_DIR, get_settings
from core.schemas import FinancialPeriod
from core.utils import iso_now, parse_date

SEC_UA = os.environ.get(
    "EQUITY_SEC_USER_AGENT",
    "EquityResearchPrototype/1.0 (personal research project; contact@example.com)",
)
YAHOO_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EquityResearchPrototype/1.0"
HEADERS = {"User-Agent": SEC_UA}
YAHOO_HEADERS = {"User-Agent": YAHOO_UA, "Accept": "application/json,text/plain,*/*"}


# --------------------------------------------------------------------------- paths
def download_root() -> Path:
    settings = get_settings()
    path = Path(settings.data.download_dir)
    if not path.is_absolute():
        path = ROOT_DIR / path
    path.mkdir(parents=True, exist_ok=True)
    return path


def ticker_dir(ticker: str) -> Path:
    path = download_root() / ticker.upper()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _get(url: str, headers: dict[str, str] | None = None, timeout: int = 25) -> httpx.Response:
    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers or HEADERS) as client:
        response = client.get(url)
        response.raise_for_status()
        return response


# --------------------------------------------------------------------------- prices
def fetch_yahoo_prices(ticker: str, start: date, end: date) -> pd.DataFrame:
    """Public Yahoo chart endpoint. No API key; keep request volume low."""
    period1 = int(datetime.combine(start, dt_time.min, tzinfo=timezone.utc).timestamp())
    period2 = int(datetime.combine(end + timedelta(days=1), dt_time.min, tzinfo=timezone.utc).timestamp())
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{quote_plus(ticker)}"
        f"?period1={period1}&period2={period2}&interval=1d&events=div%2Csplit"
    )
    payload = _get(url, headers=YAHOO_HEADERS).json()
    result = payload["chart"]["result"][0]
    timestamps = result.get("timestamp") or []
    quote = (result.get("indicators", {}).get("quote") or [{}])[0]
    adj = (result.get("indicators", {}).get("adjclose") or [{}])[0].get("adjclose") or []
    rows = []
    for index, timestamp in enumerate(timestamps):
        close = None
        if index < len(adj) and adj[index] is not None:
            close = adj[index]
        elif index < len(quote.get("close", [])):
            close = quote["close"][index]
        if close is None:
            continue
        rows.append(
            {
                "date": datetime.fromtimestamp(timestamp, tz=timezone.utc).date(),
                "open": _safe_float(quote.get("open", [None] * len(timestamps))[index]),
                "high": _safe_float(quote.get("high", [None] * len(timestamps))[index]),
                "low": _safe_float(quote.get("low", [None] * len(timestamps))[index]),
                "close": float(close),
                "volume": _safe_float(quote.get("volume", [None] * len(timestamps))[index]) or 0.0,
            }
        )
    if not rows:
        raise ValueError(f"No Yahoo price rows for {ticker}")
    frame = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    frame["source"] = "yahoo-chart"
    return frame


def fetch_stooq_prices(ticker: str, start: date, end: date) -> pd.DataFrame:
    symbol = ticker.lower().replace(".", "-") + ".us"
    url = (
        f"https://stooq.com/q/d/l/?s={symbol}&i=d"
        f"&d1={start:%Y%m%d}&d2={end:%Y%m%d}"
    )
    response = _get(url, headers={"User-Agent": YAHOO_UA})
    text = response.text.strip()
    if not text.startswith("Date,"):
        raise ValueError(f"Stooq returned no data for {ticker}: {text[:120]}")
    frame = pd.read_csv(io.StringIO(text))
    frame.columns = [column.strip() for column in frame.columns]
    if "Close" not in frame.columns or frame.empty:
        raise ValueError(f"Stooq returned no usable rows for {ticker}")
    frame = frame.rename(
        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
    )
    frame["date"] = pd.to_datetime(frame["date"]).dt.date
    frame = frame[(frame["date"] >= start) & (frame["date"] <= end)]
    for column in ("open", "high", "low", "close", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["close"]).reset_index(drop=True)
    frame["source"] = "stooq"
    return frame


def fetch_yfinance_prices(ticker: str, start: date, end: date) -> pd.DataFrame:
    import yfinance as yf

    history = yf.Ticker(ticker).history(
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),
        auto_adjust=True,
    )
    if history is None or history.empty:
        raise ValueError(f"yfinance returned no data for {ticker}")
    history = history.reset_index()
    date_column = "Date" if "Date" in history.columns else history.columns[0]
    frame = pd.DataFrame(
        {
            "date": [parse_date(value) for value in history[date_column]],
            "open": history["Open"].astype(float).values,
            "high": history["High"].astype(float).values,
            "low": history["Low"].astype(float).values,
            "close": history["Close"].astype(float).values,
            "volume": history["Volume"].astype(float).values,
        }
    ).dropna(subset=["date"])
    frame["source"] = "yfinance"
    return frame.reset_index(drop=True)


def fetch_yfinance_splits(ticker: str) -> list[dict[str, Any]]:
    """Corporate split history, used to align SEC per-share facts with adjusted prices."""
    try:
        import yfinance as yf

        raw = yf.Ticker(ticker).splits
        if raw is None or len(raw) == 0:
            return []
        items = []
        for timestamp, ratio in raw.items():
            value = timestamp.date() if hasattr(timestamp, "date") else parse_date(timestamp)
            if value is None:
                continue
            items.append({"date": value.isoformat(), "ratio": float(ratio)})
        return sorted(items, key=lambda item: item["date"])
    except Exception:
        return []


def download_prices(
    ticker: str,
    start: date,
    end: date,
    price_source: str = "auto",
    out_dir: Path | None = None,
) -> dict[str, Any]:
    directory = out_dir or ticker_dir(ticker)
    attempts = [price_source] if price_source != "auto" else ["yahoo", "stooq", "yfinance"]
    errors = []
    for source in attempts:
        try:
            if source == "yahoo":
                frame = fetch_yahoo_prices(ticker, start, end)
            elif source == "stooq":
                frame = fetch_stooq_prices(ticker, start, end)
            elif source == "yfinance":
                frame = fetch_yfinance_prices(ticker, start, end)
            else:
                raise ValueError(f"Unknown price source {source}")
            path = directory / "prices.csv"
            _write_csv(path, frame)
            splits = fetch_yfinance_splits(ticker)
            if splits:
                _write_json(directory / "splits.json", splits)
            return {
                "status": "ok",
                "source": source,
                "rows": len(frame),
                "start": str(frame["date"].min()),
                "end": str(frame["date"].max()),
                "splits": len(splits),
                "file": path.relative_to(download_root()).as_posix(),
            }
        except Exception as exc:
            errors.append(f"{source}: {exc}")
            time.sleep(0.25)
    return {"status": "error", "error": "; ".join(errors)}


# --------------------------------------------------------------------- SEC helpers
def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


_CIK_CACHE_PATH = download_root() / "_meta" / "company_tickers.json"


def sec_cik(ticker: str) -> str | None:
    if _CIK_CACHE_PATH.exists():
        try:
            mapping = json.loads(_CIK_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            mapping = {}
    else:
        mapping = {}
    if not mapping:
        response = _get("https://www.sec.gov/files/company_tickers.json")
        raw = response.json()
        mapping = {str(row["ticker"]).upper(): str(row["cik_str"]).zfill(10) for row in raw.values()}
        _write_json(_CIK_CACHE_PATH, mapping)
    return mapping.get(ticker.upper())


def fetch_companyfacts(ticker: str) -> tuple[dict[str, Any], str]:
    cik = sec_cik(ticker)
    if not cik:
        raise ValueError(f"No SEC CIK found for {ticker}")
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    payload = _get(url).json()
    _write_json(ticker_dir(ticker) / "sec_companyfacts.json", payload)
    return payload, cik


def _entries(facts: dict[str, Any], concept: str, taxonomy: str = "us-gaap") -> list[dict[str, Any]]:
    node = (facts.get("facts", {}).get(taxonomy, {}) or {}).get(concept, {})
    entries: list[dict[str, Any]] = []
    for unit, rows in (node.get("units", {}) or {}).items():
        for row in rows:
            item = dict(row)
            item["_unit"] = unit
            entries.append(item)
    return entries


def _pick_periods(
    facts: dict[str, Any],
    concepts: Iterable[str],
    *,
    quarterly: bool = True,
    taxonomy: str = "us-gaap",
) -> dict[date, tuple[float, str | None, str | None]]:
    """Return end_date -> (value, filed_at, form), choosing the latest filing."""
    best: dict[date, tuple[float, str | None, str | None]] = {}
    for concept in concepts:
        for row in _entries(facts, concept, taxonomy):
            end = parse_date(row.get("end"))
            if end is None:
                continue
            start = parse_date(row.get("start"))
            if quarterly and start is not None:
                duration = (end - start).days
                if not (55 <= duration <= 120):
                    continue
            value = _safe_float(row.get("val"))
            if value is None:
                continue
            filed = row.get("filed")
            form = row.get("form")
            existing = best.get(end)
            if existing is None:
                best[end] = (value, filed, form)
            else:
                # Use the FIRST filing that reported the period: later filings
                # often repeat prior-year comparatives, which would incorrectly
                # push the point-in-time filing date forward.
                if filed and (not existing[1] or filed < existing[1]):
                    best[end] = (value, filed, form)
    return best


def _pick_quarterly_with_ytd(
    facts: dict[str, Any], concepts: Iterable[str], taxonomy: str = "us-gaap"
) -> dict[date, tuple[float, str | None, str | None]]:
    """Derive discrete quarters from SEC year-to-date cash-flow facts.

    Companies often report operating cash flow and capex only as 3M/6M/9M/FY
    year-to-date values.  Group by fiscal-year start, then subtract the previous
    YTD bucket (6M-3M, 9M-6M, FY-9M) to recover Q2/Q3/Q4.
    """
    groups: dict[date, list[dict[str, Any]]] = {}
    for concept in concepts:
        for row in _entries(facts, concept, taxonomy):
            start = parse_date(row.get("start"))
            end = parse_date(row.get("end"))
            value = _safe_float(row.get("val"))
            if start is None or end is None or value is None:
                continue
            groups.setdefault(start, []).append(
                {
                    "start": start,
                    "end": end,
                    "value": value,
                    "filed": row.get("filed"),
                    "form": row.get("form"),
                    "duration": (end - start).days,
                }
            )

    def bucket(duration: int) -> str | None:
        if 55 <= duration <= 120:
            return "q1"
        if 150 <= duration <= 200:
            return "h1"
        if 240 <= duration <= 300:
            return "q3"
        if 330 <= duration <= 400:
            return "fy"
        return None

    best: dict[date, tuple[float, str | None, str | None]] = {}

    def add(end: date, value: float, filed: str | None, form: str | None) -> None:
        existing = best.get(end)
        if existing is None or (filed and (not existing[1] or filed < existing[1])):
            best[end] = (value, filed, form)

    for rows in groups.values():
        buckets: dict[str, dict[str, Any]] = {}
        for row in rows:
            name = bucket(row["duration"])
            if not name:
                continue
            existing = buckets.get(name)
            if existing is None or (row["filed"] and (not existing["filed"] or row["filed"] < existing["filed"])):
                buckets[name] = row
        q1 = buckets.get("q1")
        h1 = buckets.get("h1")
        q3 = buckets.get("q3")
        fy = buckets.get("fy")
        if q1:
            add(q1["end"], q1["value"], q1["filed"], q1["form"])
        if h1 and q1:
            add(h1["end"], h1["value"] - q1["value"], h1["filed"], h1["form"])
        if q3 and h1:
            add(q3["end"], q3["value"] - h1["value"], q3["filed"], q3["form"])
        if fy and q3:
            add(fy["end"], fy["value"] - q3["value"], fy["filed"], fy["form"])
    return best


def parse_sec_fundamentals(companyfacts: dict[str, Any]) -> list[FinancialPeriod]:
    pickup = {
        "revenue": (["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet", "SalesRevenueGoodsNet"], True),
        "cost_of_revenue": (["CostOfRevenue", "CostOfGoodsAndServicesSold"], True),
        "gross_profit": (["GrossProfit"], True),
        "operating_income": (["OperatingIncomeLoss"], True),
        "net_income": (["NetIncomeLoss", "ProfitLoss"], True),
        "eps": (["EarningsPerShareDiluted", "EarningsPerShareBasic"], True),
        "ebitda": (["Ebitda"], True),
        "depreciation_amortization": (["DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet", "Depreciation"], True),
        "interest_expense": (["InterestExpense", "InterestExpenseDebt"], True),
        "operating_cash_flow": (["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"], True),
        "capex": (["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"], True),
        "total_assets": (["Assets"], False),
        "current_assets": (["AssetsCurrent"], False),
        "current_liabilities": (["LiabilitiesCurrent"], False),
        "inventory": (["InventoryNet"], False),
        "receivables": (["AccountsReceivableNetCurrent"], False),
        "total_debt": (["LongTermDebt", "LongTermDebtNoncurrent", "DebtCurrent"], False),
        "cash": (["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"], False),
        "total_equity": (["StockholdersEquity"], False),
        "shares_outstanding": (["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"], True),
    }
    field_periods: dict[str, dict[date, tuple[float, str | None, str | None]]] = {}
    flow_fields = {
        "revenue",
        "cost_of_revenue",
        "gross_profit",
        "operating_income",
        "net_income",
        "ebitda",
        "depreciation_amortization",
        "interest_expense",
        "operating_cash_flow",
        "capex",
    }
    for field, (concepts, quarterly) in pickup.items():
        if field in flow_fields:
            field_periods[field] = _pick_quarterly_with_ytd(companyfacts, concepts)
        else:
            field_periods[field] = _pick_periods(companyfacts, concepts, quarterly=quarterly)

    ends = sorted({end for field in ("revenue", "net_income") for end in field_periods[field]})
    periods: list[FinancialPeriod] = []
    for end in ends:
        def value(field: str) -> float | None:
            row = field_periods.get(field, {}).get(end)
            return row[0] if row else None

        revenue = value("revenue")
        if revenue is None:
            continue
        core_fields = ("revenue", "net_income", "gross_profit", "operating_income", "eps")
        filed_dates = [
            row[1]
            for field in core_fields
            if (row := field_periods.get(field, {}).get(end)) and row[1]
        ]
        if not filed_dates:
            filed_dates = [
                row[1]
                for field in field_periods.values()
                if (row := field.get(end)) and row[1]
            ]
        filed_at = parse_date(max(filed_dates)) if filed_dates else None
        gross = value("gross_profit")
        cost = value("cost_of_revenue")
        if gross is None and cost is not None:
            gross = revenue - cost
        ocf = value("operating_cash_flow")
        capex = value("capex")
        capex_signed = -abs(capex) if capex is not None else None
        fcf = ocf + capex_signed if ocf is not None and capex_signed is not None else None
        net_income = value("net_income")
        shares = value("shares_outstanding")
        eps = value("eps")
        if eps is None and net_income is not None and shares:
            eps = net_income / shares
        ebitda = value("ebitda")
        if ebitda is None and value("operating_income") is not None:
            da = value("depreciation_amortization")
            ebitda = value("operating_income") + (da or 0.0)
        periods.append(
            FinancialPeriod(
                period_end=end,
                filed_at=filed_at,
                period_type="quarter",
                currency="USD",
                revenue=revenue,
                cost_of_revenue=cost,
                gross_profit=gross,
                operating_income=value("operating_income"),
                net_income=net_income,
                eps=eps,
                ebitda=ebitda,
                interest_expense=value("interest_expense"),
                operating_cash_flow=ocf,
                capex=capex_signed,
                free_cash_flow=fcf,
                total_assets=value("total_assets"),
                current_assets=value("current_assets"),
                current_liabilities=value("current_liabilities"),
                inventory=value("inventory"),
                receivables=value("receivables"),
                total_debt=value("total_debt"),
                cash=value("cash"),
                total_equity=value("total_equity"),
                shares_outstanding=shares,
            )
        )
    periods.sort(key=lambda row: row.period_end)
    # Fill missing shares from the nearest available period, then derive EPS.
    known_shares = [p.shares_outstanding for p in periods]
    for index, period in enumerate(periods):
        if period.shares_outstanding is not None:
            continue
        for offset in range(1, len(periods)):
            for candidate in (index - offset, index + offset):
                if 0 <= candidate < len(periods) and known_shares[candidate]:
                    period.shares_outstanding = known_shares[candidate]
                    break
            if period.shares_outstanding is not None:
                break
    for period in periods:
        if period.eps is None and period.net_income is not None and period.shares_outstanding:
            period.eps = period.net_income / period.shares_outstanding
        if period.free_cash_flow is None and period.operating_cash_flow is not None and period.capex is not None:
            period.free_cash_flow = period.operating_cash_flow + period.capex
    return periods


def download_fundamentals(ticker: str, out_dir: Path | None = None) -> dict[str, Any]:
    directory = out_dir or ticker_dir(ticker)
    try:
        facts, cik = fetch_companyfacts(ticker)
        periods = parse_sec_fundamentals(facts)
        _write_json(directory / "fundamentals.json", [p.model_dump(mode="json") for p in periods])
        if periods:
            frame = pd.DataFrame([p.model_dump(mode="json") for p in periods])
            _write_csv(directory / "fundamentals.csv", frame)
        return {
            "status": "ok",
            "source": "SEC EDGAR companyfacts",
            "cik": cik,
            "periods": len(periods),
            "first": periods[0].period_end.isoformat() if periods else None,
            "last": periods[-1].period_end.isoformat() if periods else None,
            "file": (directory / "fundamentals.json").relative_to(download_root()).as_posix(),
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


# ---------------------------------------------------------------------- profile/news
def download_profile(ticker: str, out_dir: Path | None = None) -> dict[str, Any]:
    directory = out_dir or ticker_dir(ticker)
    profile: dict[str, Any]
    try:
        import yfinance as yf

        info = yf.Ticker(ticker).info
        profile = {
            "ticker": ticker.upper(),
            "name": info.get("longName") or info.get("shortName") or ticker.upper(),
            "sector": info.get("sector") or "Unknown",
            "industry": info.get("industry") or "Unknown",
            "description": info.get("longBusinessSummary") or "",
            "employees": int(info.get("fullTimeEmployees") or 0),
            "beta": float(info.get("beta") or 1.0),
            "shares_outstanding": float(info.get("sharesOutstanding") or info.get("impliedSharesOutstanding") or 0),
            "price": info.get("currentPrice") or info.get("regularMarketPrice"),
            "market_cap": info.get("marketCap"),
            "currency": info.get("currency") or "USD",
            "country": info.get("country") or "",
            "exchange": info.get("exchange") or "",
            "website": info.get("website"),
            "source": "yfinance",
        }
    except Exception:
        profile = {
            "ticker": ticker.upper(),
            "name": ticker.upper(),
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
            "source": "fallback",
        }
    _write_json(directory / "profile.json", profile)
    return {"status": "ok", "source": profile["source"], "name": profile["name"], "file": (directory / "profile.json").relative_to(download_root()).as_posix()}


def _sentiment(text: str) -> float:
    # Stored at download time; tools/news.py re-scores with FinBERT when it is available.
    from tools.sentiment import lexical_sentiment

    return lexical_sentiment(text)


def _strip_html(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    raw = re.sub(r"(?is)<br\s*/?>", "\n", raw)
    raw = re.sub(r"(?is)</(p|div|tr|h[1-6]|li)>", "\n", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    raw = html.unescape(raw)
    raw = re.sub(r"[ \t]+", " ", raw)
    raw = re.sub(r"\n\s*\n+", "\n\n", raw)
    return raw.strip()


def download_news(ticker: str, limit: int = 40, out_dir: Path | None = None) -> dict[str, Any]:
    directory = out_dir or ticker_dir(ticker)
    items: list[dict[str, Any]] = []
    errors: list[str] = []
    query = quote_plus(f"{ticker} stock")
    try:
        url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
        response = _get(url, headers=YAHOO_HEADERS)
        root = ET.fromstring(response.content)
        for item in root.iter("item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            description = _strip_html(item.findtext("description") or "")
            pub = item.findtext("pubDate")
            published = None
            if pub:
                try:
                    published = parsedate_to_datetime(pub).date()
                except Exception:
                    published = parse_date(pub)
            source_node = item.find("source")
            source = (source_node.text if source_node is not None else "Google News") or "Google News"
            if not title:
                continue
            text = f"{title}. {description}".strip()
            items.append(
                {
                    "ticker": ticker.upper(),
                    "event": title,
                    "date": (published or date.today()).isoformat(),
                    "sentiment": _sentiment(text),
                    "category": "news",
                    "title": title,
                    "text": text,
                    "source": source,
                    "doc_type": "news",
                    "url": link or None,
                }
            )
            if len(items) >= limit:
                break
    except Exception as exc:
        errors.append(f"google-news: {exc}")

    if not items:
        try:
            import yfinance as yf

            for entry in (yf.Ticker(ticker).news or [])[:limit]:
                content = entry.get("content", entry)
                title = content.get("title") or ""
                summary = content.get("summary") or content.get("description") or ""
                published = parse_date(content.get("pubDate") or content.get("displayTime"))
                provider = (content.get("provider") or {}).get("displayName", "Yahoo Finance")
                if not title:
                    continue
                text = f"{title}. {summary}".strip()
                items.append(
                    {
                        "ticker": ticker.upper(),
                        "event": title,
                        "date": (published or date.today()).isoformat(),
                        "sentiment": _sentiment(text),
                        "category": "news",
                        "title": title,
                        "text": text,
                        "source": provider,
                        "doc_type": "news",
                        "url": (content.get("canonicalUrl") or {}).get("url") if isinstance(content.get("canonicalUrl"), dict) else None,
                    }
                )
        except Exception as exc:
            errors.append(f"yahoo-news: {exc}")

    items = list({item["title"]: item for item in items}.values())
    items.sort(key=lambda item: item["date"], reverse=True)
    _write_json(directory / "news.json", items)
    return {
        "status": "ok" if items else "error",
        "items": len(items),
        "source": "Google News RSS / Yahoo Finance",
        "errors": errors,
        "file": (directory / "news.json").relative_to(download_root()).as_posix(),
    }


# ---------------------------------------------------------------- FNSPID history
FNSPID_FILE = "news_fnspid.json"


def import_fnspid_news(ticker: str, out_dir: Path | None = None, store: Path | None = None) -> dict[str, Any]:
    """Copy one ticker's FNSPID headlines from the local store into its bundle.

    The store is filled once by ``scripts/fetch_fnspid.py``; this step is local and fast.
    Items are dated by their **UTC** day. A UTC day is never earlier than the US/Eastern
    day of the same moment, so filtering ``date <= as_of`` cannot leak later news.
    """
    from data import fnspid

    directory = out_dir or ticker_dir(ticker)
    rows = fnspid.load_ticker_news(ticker, store)
    if not rows:
        return {
            "status": "skipped",
            "items": 0,
            "source": "FNSPID (Hugging Face)",
            "error": f"No FNSPID rows for {ticker.upper()}. Run `python scripts/fetch_fnspid.py` first "
            "(FNSPID covers S&P 500 names, 1999-2023).",
        }
    items: dict[str, dict[str, Any]] = {}
    for row in rows:
        stamp = row.get("date") or ""
        title = (row.get("title") or "").strip()
        if not stamp or not title:
            continue
        item = {
            "ticker": ticker.upper(),
            "event": title,
            "date": stamp[:10],
            "published_at": stamp,
            "sentiment": _sentiment(title),
            "category": "news",
            "title": title,
            "text": title,
            "source": row.get("publisher") or "FNSPID",
            "doc_type": "news",
            "url": row.get("url") or None,
            "provider": "fnspid",
        }
        key = item["url"] or f"{item['date']}|{title.lower()}"
        if key not in items or item["published_at"] < items[key]["published_at"]:
            items[key] = item
    ordered = sorted(items.values(), key=lambda row: row["published_at"], reverse=True)
    _write_json(directory / FNSPID_FILE, ordered)
    return {
        "status": "ok",
        "items": len(ordered),
        "first": ordered[-1]["date"],
        "last": ordered[0]["date"],
        "source": "FNSPID (Hugging Face), CC BY-NC 4.0",
        "file": (directory / FNSPID_FILE).relative_to(download_root()).as_posix()
        if (directory / FNSPID_FILE).is_relative_to(download_root())
        else str(directory / FNSPID_FILE),
    }


# ------------------------------------------------------------------------- filings
def download_filings(ticker: str, limit: int = 6, download_text: bool = True, out_dir: Path | None = None) -> dict[str, Any]:
    directory = out_dir or ticker_dir(ticker)
    cik = sec_cik(ticker)
    if not cik:
        return {"status": "error", "error": f"No SEC CIK for {ticker}"}
    try:
        submissions = _get(f"https://data.sec.gov/submissions/CIK{cik}.json").json()
        recent = submissions.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        accessions = recent.get("accessionNumber", [])
        primary_docs = recent.get("primaryDocument", [])
        documents = []
        for form, filed, accession, primary in zip(forms, dates, accessions, primary_docs):
            if form not in ("10-K", "10-Q"):
                continue
            filed_date = parse_date(filed)
            if not filed_date:
                continue
            url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{primary}"
            text_file = None
            text = ""
            if download_text:
                try:
                    raw = _get(url).text
                    text = _strip_html(raw)[:160_000]
                    if len(text) < 1000:
                        continue
                    text_file = f"filings/{accession}.txt"
                    path = directory / text_file
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(text, encoding="utf-8")
                except Exception:
                    continue
            documents.append(
                {
                    "id": f"sec:{ticker.upper()}:{accession}",
                    "ticker": ticker.upper(),
                    "doc_type": form,
                    "title": f"{ticker.upper()} {form} filed {filed_date}",
                    "source": "SEC EDGAR",
                    "url": url,
                    "published_at": filed_date.isoformat(),
                    "source_quality": 1.0,
                    "text_file": text_file,
                }
            )
            if len(documents) >= limit:
                break
        _write_json(directory / "filings.json", documents)
        return {
            "status": "ok" if documents else "error",
            "documents": len(documents),
            "file": (directory / "filings.json").relative_to(download_root()).as_posix(),
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


# --------------------------------------------------------------------------- macro
FRED_SERIES = {"DGS10": "10Y Treasury yield", "DGS3MO": "3M Treasury yield", "VIXCLS": "VIX"}


def download_macro(out_dir: Path | None = None) -> dict[str, Any]:
    directory = out_dir or (download_root() / "_macro")
    directory.mkdir(parents=True, exist_ok=True)
    saved = []
    for series, label in FRED_SERIES.items():
        try:
            response = _get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}", headers=YAHOO_HEADERS)
            text = response.text.strip()
            if not text:
                continue
            path = directory / f"fred_{series}.csv"
            path.write_text(text + "\n", encoding="utf-8")
            saved.append({"series": series, "label": label, "file": path.relative_to(download_root()).as_posix()})
        except Exception:
            continue
    return {"status": "ok" if saved else "error", "series": saved}


# ----------------------------------------------------------------------------- all
DEFAULT_SOURCES = ["prices", "profile", "fundamentals", "news", "news_fnspid", "filings", "macro"]


def download_all(
    ticker: str,
    start: date,
    end: date,
    sources: list[str] | None = None,
    price_source: str = "auto",
    news_limit: int = 40,
    filing_limit: int = 6,
    download_text: bool = True,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    ticker = ticker.upper()
    sources = sources or DEFAULT_SOURCES
    directory = out_dir or ticker_dir(ticker)
    directory.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for source in sources:
        if source == "prices":
            results[source] = download_prices(ticker, start, end, price_source, directory)
        elif source == "profile":
            results[source] = download_profile(ticker, directory)
        elif source == "fundamentals":
            results[source] = download_fundamentals(ticker, directory)
        elif source == "news":
            results[source] = download_news(ticker, news_limit, directory)
        elif source == "news_fnspid":
            results[source] = import_fnspid_news(ticker, directory)
        elif source == "filings":
            results[source] = download_filings(ticker, filing_limit, download_text, directory)
        elif source == "macro":
            results[source] = download_macro()
        else:
            results[source] = {"status": "skipped", "error": "unknown source"}
    files = sorted(
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file()
    )
    # Merge with an existing manifest so a partial run (e.g. only ``news_fnspid``) does not
    # erase the record of sources downloaded earlier. The bundle's start/end/price_source
    # only change when prices are (re)downloaded.
    previous: dict[str, Any] = {}
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            previous = {}
    prices_run = "prices" in results
    manifest = {
        "ticker": ticker,
        "generated_at": iso_now(),
        "start": start.isoformat() if prices_run or not previous else previous.get("start"),
        "end": end.isoformat() if prices_run or not previous else previous.get("end"),
        "price_source": price_source if prices_run or not previous else previous.get("price_source"),
        "sources": {**previous.get("sources", {}), **results},
        "files": files,
        "usage": "Set EQUITY_DATA_SOURCE=local to analyze this bundle.",
    }
    _write_json(manifest_path, manifest)
    return manifest


def list_downloads() -> list[dict[str, Any]]:
    root = download_root()
    out = []
    for path in sorted(root.glob("*/manifest.json")):
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        manifest["directory"] = path.parent.name
        out.append(manifest)
    return out
