"""FNSPID importer: streaming split, resume offsets and bundle import (offline)."""

from __future__ import annotations

import json
from datetime import date

from core.config import DataSettings, Settings
from data import fnspid, providers
from data.downloader import import_fnspid_news

HEADER = "Date,Article_title,Stock_symbol,Url,Publisher,Author,Article,Lsa_summary,Luhn_summary,Textrank_summary,Lexrank_summary\n"
ROW_A1 = '2020-06-05 06:30:54 UTC,Stocks That Hit 52-Week Highs,A,https://x/1,Benzinga,,,,,,\n'
# A quoted article body spanning lines must not break row parsing.
ROW_A2 = '2020-05-22 07:38:59 UTC,"UBS Raises Target, to $88",A,https://x/2,Benzinga,,"line one\nline two",,,,\n'
ROW_B1 = "2021-01-04 13:00:00 UTC,Big Corp record profit,BIG,https://x/3,Wire,,,,,,\n"
ROW_C1 = "2021-01-05 13:00:00 UTC,Skip me,ZZZ,https://x/4,Wire,,,,,,\n"
TEXT = HEADER + ROW_A1 + ROW_A2 + ROW_B1 + ROW_C1


def test_split_rows_writes_per_ticker_files_and_resume_offsets(tmp_path):
    starts = {}
    lines = fnspid.iter_csv_text(TEXT)
    counts = fnspid.split_rows(
        lines, tmp_path, tickers={"A", "BIG"}, on_ticker_start=lambda t, off: starts.setdefault(t, off)
    )
    assert counts == {"A": 2, "BIG": 1}
    raw = TEXT.encode("utf-8")
    # Checkpoint offsets point exactly at the first byte of each ticker's first row.
    assert starts["A"] == len(HEADER.encode())
    assert raw[starts["BIG"]:].startswith(ROW_B1.encode())
    assert raw[starts["ZZZ"]:].startswith(ROW_C1.encode())
    assert not fnspid.ticker_file("ZZZ", tmp_path).exists()

    rows = fnspid.load_ticker_news("A", tmp_path)
    assert rows[1]["title"] == "UBS Raises Target, to $88"
    assert rows[0]["date"] == "2020-06-05T06:30:54+00:00"


def test_resume_from_offset_continues_cleanly(tmp_path):
    raw = TEXT.encode("utf-8")
    offset = raw.index(ROW_B1.encode())
    header = HEADER.strip().split(",")
    lines = fnspid._LineReader([raw[offset:]], start_offset=offset)
    counts = fnspid.split_rows(lines, tmp_path, header=header)
    assert counts == {"BIG": 1, "ZZZ": 1}


def test_windows_reserved_names_are_safe():
    assert fnspid._safe_ticker("CON") == "_CON"
    assert fnspid._safe_ticker("brk.b") == "BRK.B"


def test_import_into_bundle_and_point_in_time_read(tmp_path, monkeypatch):
    store = tmp_path / "fnspid"
    store.mkdir()
    fnspid.split_rows(fnspid.iter_csv_text(TEXT), store, tickers={"BIG"})
    # An evening-UTC article is dated by its UTC day, which is never earlier than the US day.
    late = "2021-01-04 23:30:00 UTC,Big Corp after-hours news,BIG,https://x/5,Wire,,,,,,\n"
    fnspid.split_rows(fnspid.iter_csv_text(HEADER + late), store, tickers={"BIG"})

    bundle = tmp_path / "downloads" / "BIG"
    bundle.mkdir(parents=True)
    result = import_fnspid_news("BIG", out_dir=bundle, store=store)
    assert result["status"] == "ok" and result["items"] == 2
    saved = json.loads((bundle / "news_fnspid.json").read_text(encoding="utf-8"))
    assert {item["provider"] for item in saved} == {"fnspid"}
    assert saved[0]["published_at"].endswith("+00:00")

    settings = Settings(data=DataSettings(source="local", download_dir=str(tmp_path / "downloads")))
    monkeypatch.setattr(providers, "get_settings", lambda: settings)
    assert providers.get_news_items("BIG", date(2021, 1, 3)) == []
    items = providers.get_news_items("BIG", date(2021, 1, 4))
    assert {item["title"] for item in items} == {"Big Corp record profit", "Big Corp after-hours news"}


def test_import_reports_missing_store(tmp_path):
    result = import_fnspid_news("NOPE", out_dir=tmp_path, store=tmp_path / "empty")
    assert result["status"] == "skipped"
    assert "fetch_fnspid.py" in result["error"]


def test_rollback_keeps_earlier_section_of_same_ticker(tmp_path):
    # Section 1 writes BIG; section 2 starts BIG again and "crashes" after one row.
    fnspid.split_rows(fnspid.iter_csv_text(HEADER + ROW_B1), tmp_path)
    path = fnspid.ticker_file("BIG", tmp_path)
    state = {
        "ticker": "BIG",
        "ticker_file_size": path.stat().st_size,
        "ticker_count": 1,
        "counts": {"BIG": 2},
    }
    extra = "2021-02-01 10:00:00 UTC,Half written row,BIG,https://x/9,Wire,,,,,,\n"
    fnspid.split_rows(fnspid.iter_csv_text(HEADER + extra), tmp_path)
    assert len(fnspid.load_ticker_news("BIG", tmp_path)) == 2

    fnspid._rollback_ticker(state, tmp_path)
    rows = fnspid.load_ticker_news("BIG", tmp_path)
    assert [row["title"] for row in rows] == ["Big Corp record profit"]
    assert state["counts"] == {"BIG": 1}


def test_partial_download_keeps_earlier_manifest_sources(tmp_path, monkeypatch):
    from data import downloader

    bundle = tmp_path / "NVDA"
    bundle.mkdir()
    (bundle / "manifest.json").write_text(
        json.dumps({"start": "2020-01-01", "end": "2026-11-05", "price_source": "auto",
                    "sources": {"prices": {"status": "ok", "rows": 10}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(downloader, "import_fnspid_news", lambda t, d: {"status": "ok", "items": 3})
    manifest = downloader.download_all("NVDA", date(2021, 1, 1), date(2026, 11, 28), sources=["news_fnspid"], out_dir=bundle)
    assert set(manifest["sources"]) == {"prices", "news_fnspid"}
    assert manifest["start"] == "2020-01-01" and manifest["end"] == "2026-11-05"
