"""FNSPID historical financial news (Dong, Fan & Peng 2024, arXiv:2402.06698).

FNSPID is a free Hugging Face dataset of time-stamped, ticker-tagged financial news for
S&P 500 companies, 1999-2023. Licence: **CC BY-NC 4.0 (non-commercial use only)**.

``All_external.csv`` (~5.7 GB) is streamed once and only five columns are kept
(timestamp, title, ticker, url, publisher). Rows are written to one gzip CSV per
ticker under ``data/external/fnspid/`` so a later analysis of any S&P 500 name needs no
new download. The source file is sorted by ticker, so a checkpoint (byte offset of the
first row of the current ticker) lets an interrupted download resume with an HTTP
``Range`` request instead of starting over.

``load_ticker_news`` turns one ticker's file into the normalized news items the app
uses; ``data.downloader.import_fnspid_news`` writes them into a bundle as
``news_fnspid.json``.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import httpx

from core.config import ROOT_DIR

FNSPID_URL = (
    "https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/All_external.csv"
)
FNSPID_LICENSE = "CC BY-NC 4.0 (non-commercial)"
FNSPID_CITATION = "Dong, Fan & Peng (2024). FNSPID. arXiv:2402.06698"
KEEP = ["date", "title", "url", "publisher"]
CHECKPOINT = "_checkpoint.json"
META = "_meta.json"

csv.field_size_limit(2**31 - 1)  # article bodies can be huge; sys.maxsize overflows on Windows


def fnspid_dir() -> Path:
    path = Path(os.environ.get("EQUITY_FNSPID_DIR", "data/external/fnspid"))
    if not path.is_absolute():
        path = ROOT_DIR / path
    path.mkdir(parents=True, exist_ok=True)
    return path


def _safe_ticker(ticker: str) -> str:
    """File-system-safe ticker name (``BRK.B`` stays, ``CON`` etc. are prefixed on Windows)."""
    cleaned = "".join(ch for ch in ticker.upper() if ch.isalnum() or ch in ".-_")
    if cleaned in {"CON", "PRN", "AUX", "NUL"} or (cleaned[:3] in {"COM", "LPT"} and cleaned[3:].isdigit()):
        cleaned = "_" + cleaned
    return cleaned or "_EMPTY"


def ticker_file(ticker: str, directory: Path | None = None) -> Path:
    return (directory or fnspid_dir()) / f"{_safe_ticker(ticker)}.csv.gz"


class _LineReader:
    """Yield text lines (newline kept) from a byte stream and track the byte offset.

    ``offset`` is the absolute byte position just after the last line handed out. Because
    ``csv.reader`` never reads ahead, after it yields a row ``offset`` is that row's end,
    which is the next row's start: a safe place to resume from.
    """

    def __init__(self, chunks: Iterable[bytes], start_offset: int = 0) -> None:
        self._chunks = iter(chunks)
        self.offset = start_offset
        self._buffer = b""
        self._lines = self._generate()

    def __iter__(self) -> Iterator[str]:
        # One shared generator, so reading the header and then the rows continues in place.
        return self._lines

    def __next__(self) -> str:
        return next(self._lines)

    def _generate(self) -> Iterator[str]:
        for chunk in self._chunks:
            self._buffer += chunk
            while True:
                index = self._buffer.find(b"\n")
                if index < 0:
                    break
                line, self._buffer = self._buffer[: index + 1], self._buffer[index + 1 :]
                self.offset += len(line)
                yield line.decode("utf-8", errors="replace")
        if self._buffer:
            self.offset += len(self._buffer)
            line, self._buffer = self._buffer, b""
            yield line.decode("utf-8", errors="replace")


def _parse_timestamp(raw: str) -> str | None:
    raw = (raw or "").strip()
    if not raw:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S UTC", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc).isoformat()
        except ValueError:
            continue
    return None


def split_rows(
    lines: _LineReader,
    out_dir: Path,
    tickers: set[str] | None = None,
    header: list[str] | None = None,
    on_ticker_start: Callable[[str, int], None] | None = None,
    progress: Callable[[int, int, int], None] | None = None,
    counts: dict[str, int] | None = None,
) -> dict[str, int]:
    """Read FNSPID CSV rows and append the kept columns to per-ticker gzip files.

    ``on_ticker_start(ticker, offset)`` is called with the byte offset where a new
    ticker's first row starts (the checkpoint). Returns rows written per ticker.
    """
    counts = counts if counts is not None else {}
    reader = csv.reader(lines)
    if header is None:
        header = next(reader)
    col = {name: header.index(name) for name in ("Date", "Article_title", "Stock_symbol", "Url", "Publisher")}
    width = max(col.values()) + 1
    current: str | None = None
    handle = None
    writer = None
    row_start = lines.offset
    rows_seen = 0
    try:
        for row in reader:
            rows_seen += 1
            # Report progress on every row read, kept or not: the second half of the file
            # is untagged general news, which is skipped and would otherwise look like a stall.
            if progress and rows_seen % 200_000 == 0:
                progress(lines.offset, rows_seen, len(counts))
            if len(row) < width:
                row_start = lines.offset
                continue
            ticker = row[col["Stock_symbol"]].strip().upper()
            if ticker != current:
                if handle:
                    handle.close()
                    handle = writer = None
                current = ticker
                if on_ticker_start:
                    on_ticker_start(ticker, row_start)
                if ticker and (tickers is None or ticker in tickers):
                    path = ticker_file(ticker, out_dir)
                    is_new = not path.exists()
                    handle = gzip.open(path, "at", encoding="utf-8", newline="")
                    writer = csv.writer(handle)
                    if is_new:
                        writer.writerow(KEEP)
            row_start = lines.offset
            if writer is None:
                continue
            stamp = _parse_timestamp(row[col["Date"]])
            title = " ".join(row[col["Article_title"]].split())
            if not stamp or not title:
                continue
            writer.writerow([stamp, title, row[col["Url"]].strip(), row[col["Publisher"]].strip()])
            counts[current] = counts.get(current, 0) + 1
    finally:
        if handle:
            handle.close()
    return counts


def _rollback_ticker(state: dict[str, Any], directory: Path) -> None:
    """Undo rows written for the checkpoint ticker after its checkpoint (resume safety).

    Each open/close of a per-ticker file appends one complete gzip member, so truncating
    to the size recorded at the checkpoint leaves a valid gzip file.
    """
    ticker = state.get("ticker")
    if not ticker:
        return
    path = ticker_file(ticker, directory)
    size = state.get("ticker_file_size")
    if path.exists():
        if size:
            with open(path, "r+b") as handle:
                handle.truncate(size)
        else:
            path.unlink()
    if state.get("ticker_count"):
        state["counts"][ticker] = state["ticker_count"]
    else:
        state["counts"].pop(ticker, None)


def download_fnspid(
    url: str = FNSPID_URL,
    out_dir: Path | None = None,
    tickers: Iterable[str] | None = None,
    resume: bool = True,
    max_retries: int = 5,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Stream FNSPID ``All_external.csv`` into per-ticker gzip files, resumably."""
    directory = out_dir or fnspid_dir()
    directory.mkdir(parents=True, exist_ok=True)
    wanted = {t.upper() for t in tickers} if tickers else None
    checkpoint_path = directory / CHECKPOINT
    state: dict[str, Any] = {}
    if resume and checkpoint_path.exists():
        state = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if state.get("url") != url:
            state = {}
    if not state:
        # Fresh start: remove any partial per-ticker files from an earlier run.
        for path in directory.glob("*.csv.gz"):
            path.unlink()
        state = {"url": url, "offset": None, "ticker": None, "header": None, "counts": {}}
    else:
        _rollback_ticker(state, directory)
        log(f"Resuming at byte {state['offset']:,} (ticker {state['ticker']})")

    def save_checkpoint() -> None:
        checkpoint_path.write_text(json.dumps(state), encoding="utf-8")

    def on_ticker_start(ticker: str, offset: int) -> None:
        # A ticker can appear in several sections of the file, so remember how big its
        # file already is; a resume truncates back to exactly this point.
        path = ticker_file(ticker, directory)
        state["ticker"], state["offset"] = ticker, offset
        state["ticker_file_size"] = path.stat().st_size if path.exists() else 0
        state["ticker_count"] = state["counts"].get(ticker, 0)
        save_checkpoint()

    total_size = None
    started = time.time()

    def progress(offset: int, rows: int, n_tickers: int) -> None:
        pct = f"{100 * offset / total_size:5.1f}%" if total_size else "?"
        rate = (offset - (state.get("_session_start") or 0)) / max(1.0, time.time() - started) / 1e6
        log(f"{pct}  {offset / 1e9:6.2f} GB  rows~{rows:,}  tickers={n_tickers}  {rate:5.1f} MB/s  at {state['ticker']}")

    attempt = 0
    bytes_read = 0
    while True:
        headers = {"User-Agent": "EquityResearchPrototype/1.0"}
        start_offset = state["offset"] or 0
        if start_offset:
            headers["Range"] = f"bytes={start_offset}-"
        state["_session_start"] = start_offset
        try:
            with httpx.Client(timeout=httpx.Timeout(60.0, read=120.0), follow_redirects=True) as client:
                with client.stream("GET", url, headers=headers) as response:
                    response.raise_for_status()
                    if start_offset and response.status_code != 206:
                        raise RuntimeError("server ignored the Range request; cannot resume")
                    length = response.headers.get("content-length")
                    if length:
                        total_size = int(length) + start_offset
                    lines = _LineReader(response.iter_bytes(1 << 20), start_offset)
                    header = state.get("header")
                    if header is None:
                        header_line = next(lines)
                        header = next(csv.reader([header_line]))
                        state["header"] = header
                        save_checkpoint()
                    split_rows(
                        lines,
                        directory,
                        wanted,
                        header=header,
                        on_ticker_start=on_ticker_start,
                        progress=progress,
                        counts=state["counts"],
                    )
                    bytes_read = lines.offset
                    if total_size and bytes_read < total_size:
                        # A silently closed connection: treat like any other drop and resume.
                        raise RuntimeError(f"stream ended early at byte {bytes_read:,} of {total_size:,}")
            break
        except (httpx.HTTPError, RuntimeError) as exc:
            attempt += 1
            if attempt > max_retries:
                save_checkpoint()
                raise RuntimeError(f"FNSPID download failed after {max_retries} retries: {exc}") from exc
            log(f"Connection problem ({exc}); retry {attempt}/{max_retries} from byte {state['offset']:,}")
            _rollback_ticker(state, directory)
            time.sleep(min(60, 5 * attempt))

    counts = state["counts"]
    meta = {
        "source": url,
        "license": FNSPID_LICENSE,
        "citation": FNSPID_CITATION,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "bytes": total_size,
        "bytes_read": bytes_read,
        "complete": bool(total_size) and bytes_read >= total_size,
        "tickers": len(counts),
        "rows": sum(counts.values()),
        "filter": sorted(wanted) if wanted else "all",
        "counts": counts,
    }
    (directory / META).write_text(json.dumps(meta, indent=1), encoding="utf-8")
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    return meta


def load_ticker_news(ticker: str, directory: Path | None = None) -> list[dict[str, Any]]:
    """Read one ticker's FNSPID headlines as raw dicts (``date`` is an ISO UTC timestamp)."""
    path = ticker_file(ticker, directory)
    if not path.exists():
        return []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def iter_csv_text(text: str) -> _LineReader:
    """Test helper: wrap CSV text as a line reader."""
    return _LineReader([text.encode("utf-8")])
