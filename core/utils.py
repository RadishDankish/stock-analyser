"""Small deterministic helpers shared across the codebase."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso_now() -> str:
    return utc_now().isoformat()


def stable_seed(*parts: Any) -> int:
    """Deterministic integer seed from arbitrary parts (Python's hash is salted)."""
    raw = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") % (2**31 - 1)


def stable_id(*parts: Any, prefix: str = "") -> str:
    raw = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha1(raw).hexdigest()[:12]
    return f"{prefix}{digest}" if prefix else digest


def safe_div(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None:
        return None
    try:
        if abs(denominator) < 1e-12:
            return None
        return numerator / denominator
    except (TypeError, ZeroDivisionError):
        return None


def pct_change(current: float | None, previous: float | None) -> float | None:
    if current is None or previous in (None, 0):
        return None
    return (current - previous) / abs(previous)


def cagr(start: float | None, end: float | None, years: float) -> float | None:
    if start is None or end is None or start <= 0 or end <= 0 or years <= 0:
        return None
    return (end / start) ** (1.0 / years) - 1.0


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def round_or_none(value: float | None, digits: int = 4) -> float | None:
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return None
    return round(float(value), digits)


def parse_date(value: str | date | datetime | None) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y%m%d"):
        try:
            return datetime.strptime(text[: len(fmt) + 2], fmt).date()
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def as_of_date(value: str | date | datetime | None) -> date:
    return parse_date(value) or utc_now().date()


def daterange(start: date, end: date) -> Iterable[date]:
    cursor = start
    while cursor <= end:
        yield cursor
        cursor += timedelta(days=1)


def add_months(value: date, months: int) -> date:
    year = value.year + (value.month - 1 + months) // 12
    month = (value.month - 1 + months) % 12 + 1
    day = min(value.day, 28)
    return date(year, month, day)


def years_between(start: date, end: date) -> float:
    return max((end - start).days / 365.25, 1e-9)


def fmt_pct(value: float | None, digits: int = 1, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    if signed:
        return f"{value * 100:+.{digits}f}%"
    return f"{value * 100:.{digits}f}%"


def fmt_number(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    abs_value = abs(value)
    if abs_value >= 1e12:
        return f"${value / 1e12:.{digits}f}T"
    if abs_value >= 1e9:
        return f"${value / 1e9:.{digits}f}B"
    if abs_value >= 1e6:
        return f"${value / 1e6:.{digits}f}M"
    return f"{value:,.{digits}f}"


def sentence_split(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.replace("\n", " ")) if s.strip()]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9][a-z0-9%.\-]*", text.lower())


def lexical_overlap(query: str, text: str) -> float:
    """Jaccard-ish overlap used by the offline citation entailment checker."""
    q = set(tokenize(query))
    t = set(tokenize(text))
    if not q:
        return 0.0
    return len(q & t) / len(q)


def extract_numbers(text: str) -> list[float]:
    values: list[float] = []
    for match in re.finditer(r"-?\d[\d,]*\.?\d*", text):
        raw = match.group(0).replace(",", "")
        try:
            values.append(float(raw))
        except ValueError:
            continue
    return values


def json_safe(value: Any) -> Any:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "model_dump"):
        try:
            return value.model_dump(mode="json")
        except Exception:
            pass
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    return value


def dumps(value: Any) -> str:
    return json.dumps(json_safe(value), ensure_ascii=False, default=str)


def loads(text: str | bytes | None, default: Any = None) -> Any:
    if not text:
        return default
    try:
        return json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return default


def mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def stdev(values: Sequence[float]) -> float | None:
    if len(values) < 2:
        return None
    mu = mean(values) or 0.0
    return math.sqrt(sum((v - mu) ** 2 for v in values) / (len(values) - 1))
