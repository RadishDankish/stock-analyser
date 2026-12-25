from __future__ import annotations

import json
from datetime import date, timedelta

import pandas as pd
import pytest

from core.config import DataSettings, Settings
from core.schemas import FinancialPeriod
from data import providers
from data.downloader import _pick_quarterly_with_ytd, parse_sec_fundamentals


def _fact(start: str, end: str, value: float, filed: str, form: str = "10-Q") -> dict:
    return {"start": start, "end": end, "val": value, "filed": filed, "form": form}


def test_sec_ytd_to_quarter_conversion():
    facts = {
        "facts": {
            "us-gaap": {
                "NetCashProvidedByUsedInOperatingActivities": {
                    "units": {
                        "USD": [
                            _fact("2024-01-01", "2024-03-31", 100, "2024-05-01"),
                            _fact("2024-01-01", "2024-06-30", 220, "2024-08-01"),
                            _fact("2024-04-01", "2024-06-30", 120, "2024-08-01"),
                            _fact("2024-01-01", "2024-09-30", 360, "2024-11-01"),
                            _fact("2024-01-01", "2024-12-31", 520, "2025-02-15", "10-K"),
                        ]
                    }
                }
            }
        }
    }
    quarters = _pick_quarterly_with_ytd(facts, ["NetCashProvidedByUsedInOperatingActivities"])
    assert quarters[date(2024, 3, 31)][0] == 100
    assert quarters[date(2024, 6, 30)][0] == 120
    assert quarters[date(2024, 9, 30)][0] == 140
    assert quarters[date(2024, 12, 31)][0] == 160


def test_parse_sec_fundamentals_point_in_time():
    def entries(values):
        return {
            "units": {
                "USD": [
                    _fact(start, end, value, filed, form)
                    for start, end, value, filed, form in values
                ]
            }
        }

    companyfacts = {
        "facts": {
            "us-gaap": {
                "Revenues": entries(
                    [
                        ("2024-01-01", "2024-03-31", 100.0, "2024-05-01", "10-Q"),
                        ("2024-01-01", "2024-06-30", 220.0, "2024-08-01", "10-Q"),
                        ("2024-04-01", "2024-06-30", 120.0, "2024-08-01", "10-Q"),
                        ("2024-01-01", "2024-09-30", 360.0, "2024-11-01", "10-Q"),
                        ("2024-01-01", "2024-12-31", 520.0, "2025-02-15", "10-K"),
                    ]
                ),
                "NetIncomeLoss": entries(
                    [
                        ("2024-01-01", "2024-03-31", 10.0, "2024-05-01", "10-Q"),
                        ("2024-01-01", "2024-06-30", 22.0, "2024-08-01", "10-Q"),
                        ("2024-04-01", "2024-06-30", 12.0, "2024-08-01", "10-Q"),
                        ("2024-01-01", "2024-09-30", 36.0, "2024-11-01", "10-Q"),
                        ("2024-01-01", "2024-12-31", 52.0, "2025-02-15", "10-K"),
                    ]
                ),
                "Assets": {
                    "units": {
                        "USD": [
                            {"end": "2024-03-31", "val": 500.0, "filed": "2024-05-01", "form": "10-Q"},
                            {"end": "2024-06-30", "val": 520.0, "filed": "2024-08-01", "form": "10-Q"},
                            {"end": "2024-09-30", "val": 540.0, "filed": "2024-11-01", "form": "10-Q"},
                            {"end": "2024-12-31", "val": 560.0, "filed": "2025-02-15", "form": "10-K"},
                        ]
                    }
                },
                "WeightedAverageNumberOfDilutedSharesOutstanding": {
                    "units": {
                        "shares": [
                            _fact("2024-01-01", "2024-03-31", 10.0, "2024-05-01"),
                            _fact("2024-01-01", "2024-06-30", 20.0, "2024-08-01"),
                            _fact("2024-04-01", "2024-06-30", 10.0, "2024-08-01"),
                            _fact("2024-01-01", "2024-09-30", 30.0, "2024-11-01"),
                            _fact("2024-01-01", "2024-12-31", 40.0, "2025-02-15", "10-K"),
                        ]
                    }
                },
            }
        }
    }
    periods = parse_sec_fundamentals(companyfacts)
    assert [p.period_end for p in periods] == [
        date(2024, 3, 31),
        date(2024, 6, 30),
        date(2024, 9, 30),
        date(2024, 12, 31),
    ]
    assert periods[1].revenue == 120
    assert periods[1].filed_at == date(2024, 8, 1)
    assert periods[0].total_assets == 500
    # Q4 is derived from FY minus 9M.
    assert periods[3].revenue == 160
    # EPS is derived when missing.
    assert periods[0].eps is not None


def test_local_provider_reads_bundle(tmp_path, monkeypatch):
    settings = Settings(
        data=DataSettings(source="local", download_dir=str(tmp_path), default_lookback_days=3650)
    )
    monkeypatch.setattr(providers, "get_settings", lambda: settings)

    ticker_dir = tmp_path / "TEST"
    ticker_dir.mkdir()
    start = date(2024, 1, 1)
    frame = pd.DataFrame(
        {
            "date": [start + timedelta(days=i) for i in range(10)],
            "open": [100 + i for i in range(10)],
            "high": [101 + i for i in range(10)],
            "low": [99 + i for i in range(10)],
            "close": [100.5 + i for i in range(10)],
            "volume": [1_000_000] * 10,
        }
    )
    frame.to_csv(ticker_dir / "prices.csv", index=False)
    (ticker_dir / "profile.json").write_text(
        json.dumps({"ticker": "TEST", "name": "Test Corp", "sector": "Technology", "source": "local"}),
        encoding="utf-8",
    )
    periods = [
        FinancialPeriod(
            period_end=date(2024, 3, 31),
            filed_at=date(2024, 5, 1),
            revenue=100.0,
            net_income=10.0,
            eps=10.0,
            shares_outstanding=1.0,
        ).model_dump(mode="json")
    ]
    (ticker_dir / "fundamentals.json").write_text(json.dumps(periods), encoding="utf-8")
    (ticker_dir / "splits.json").write_text(
        json.dumps([{"date": "2024-06-01", "ratio": 10.0}]), encoding="utf-8"
    )
    (ticker_dir / "news.json").write_text(
        json.dumps(
            [
                {
                    "ticker": "TEST",
                    "event": "Test event",
                    "date": "2024-04-01",
                    "sentiment": 0.5,
                    "title": "Test event",
                    "text": "Test event body",
                    "source": "Test Wire",
                    "doc_type": "news",
                }
            ]
        ),
        encoding="utf-8",
    )
    (ticker_dir / "filings").mkdir()
    (ticker_dir / "filings" / "a.txt").write_text("Revenue was 100. " * 30, encoding="utf-8")
    (ticker_dir / "filings.json").write_text(
        json.dumps(
            [
                {
                    "id": "sec:TEST:a",
                    "ticker": "TEST",
                    "doc_type": "10-Q",
                    "title": "TEST 10-Q",
                    "source": "SEC EDGAR",
                    "published_at": "2024-05-01",
                    "source_quality": 1.0,
                    "text_file": "filings/a.txt",
                }
            ]
        ),
        encoding="utf-8",
    )

    prices = providers.price_frame("TEST", date(2024, 1, 1), date(2024, 1, 31))
    assert len(prices) == 10
    financials = providers.get_financials("TEST", date(2024, 6, 30))
    assert financials.source == "local-download"
    assert financials.periods[0].shares_outstanding == 10.0
    assert financials.periods[0].eps == 1.0
    assert providers.get_company_profile("TEST")["name"] == "Test Corp"
    news = providers.get_news_items("TEST", date(2024, 6, 30))
    assert news[0]["source"] == "Test Wire"
    docs = providers.get_documents("TEST", date(2024, 6, 30))
    assert docs[0]["doc_type"] == "10-Q"
    assert "Revenue was 100" in docs[0]["text"]


def test_split_factor_matches_fully_adjusted_prices():
    """Local prices are adjusted for every split up to the download date, so SEC per-share
    facts must be scaled by all later splits, including those after the analysis date."""
    from datetime import date

    from data.providers import _split_factor

    splits = [{"date": "2021-07-20", "ratio": 4.0}, {"date": "2024-06-10", "ratio": 10.0}]
    assert _split_factor(date(2019, 4, 28), splits) == 40.0
    assert _split_factor(date(2022, 1, 30), splits) == 10.0
    assert _split_factor(date(2024, 7, 28), splits) == 1.0
