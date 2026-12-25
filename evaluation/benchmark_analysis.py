"""Analysis of a many-case benchmark run (see scripts/run_benchmark.py).

All "accuracy" numbers come with the obvious baseline next to them:

- Directional accuracy of Buy/Sell calls vs. "always Buy" on the same cases (the share of
  those cases whose price went up). Large caps mostly went up in 2019-2025, so a Buy-heavy
  system looks accurate without any skill.
- Excess return (vs SPY) by rating: does a Buy outperform a Hold?
- Confidence calibration vs. a constant forecast at the observed hit rate.
- ML probability AUC/Brier vs. the base rate.

Confidence intervals use a cluster bootstrap over analysis dates: all stocks on one date share
the same market move, so resampling individual cases would overstate the sample size.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Any, Callable

from evaluation.calibration import calibration_report

HORIZONS = (3, 6, 12)


def _mean(values: list[float]) -> float | None:
    clean = [v for v in values if v is not None]
    return round(sum(clean) / len(clean), 4) if clean else None


def _correct(rating: str, ret: float | None) -> bool | None:
    if ret is None:
        return None
    if rating == "Buy":
        return ret > 0
    if rating == "Sell":
        return ret < 0
    return None


def cluster_bootstrap(
    rows: list[dict], stat: Callable[[list[dict]], float | None], n_boot: int = 2000, seed: int = 7
) -> tuple[float | None, float | None]:
    """95% interval of ``stat`` resampling whole dates with replacement."""
    by_date: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_date[row["as_of"]].append(row)
    dates = sorted(by_date)
    if len(dates) < 3:
        return None, None
    rng = random.Random(seed)
    values = []
    for _ in range(n_boot):
        sample = [r for d in (rng.choice(dates) for _ in dates) for r in by_date[d]]
        value = stat(sample)
        if value is not None:
            values.append(value)
    if not values:
        return None, None
    values.sort()
    return round(values[int(0.025 * len(values))], 4), round(values[int(0.975 * len(values)) - 1], 4)


def _directional(rows: list[dict], horizon: int) -> float | None:
    calls = [_correct(r["rating"], r.get(f"ret_{horizon}m")) for r in rows]
    calls = [c for c in calls if c is not None]
    return sum(calls) / len(calls) if calls else None


def _always_buy_on_calls(rows: list[dict], horizon: int) -> float | None:
    rets = [r.get(f"ret_{horizon}m") for r in rows if r["rating"] in ("Buy", "Sell")]
    rets = [x for x in rets if x is not None]
    return sum(1 for x in rets if x > 0) / len(rets) if rets else None


def _edge(rows: list[dict], horizon: int) -> float | None:
    a, b = _directional(rows, horizon), _always_buy_on_calls(rows, horizon)
    return None if a is None or b is None else a - b


def _excess_by_rating(rows: list[dict], horizon: int) -> dict[str, Any]:
    out = {}
    for rating in ("Buy", "Hold", "Sell"):
        values = [r.get(f"excess_{horizon}m") for r in rows if r["rating"] == rating]
        values = [v for v in values if v is not None]
        out[rating] = {"n": len(values), "mean_excess": _mean(values)}
    return out


def _buy_minus_hold(rows: list[dict], horizon: int) -> float | None:
    by = _excess_by_rating(rows, horizon)
    b, h = by["Buy"]["mean_excess"], by["Hold"]["mean_excess"]
    return None if b is None or h is None else b - h


def _auc(scores: list[float], labels: list[int]) -> float | None:
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 4)


def analyse(rows: list[dict], n_boot: int = 2000) -> dict[str, Any]:
    r4 = lambda v: None if v is None else round(v, 4)  # noqa: E731
    out: dict[str, Any] = {
        "n_completed": len(rows),
        "n_dates": len({r["as_of"] for r in rows}),
        "ratings": dict(Counter(r["rating"] for r in rows)),
        "judges": {
            key: _mean([r.get(key) for r in rows])
            for key in sorted({k for r in rows for k in r if k.startswith("judge_")})
        },
        "verification_methods": dict(Counter(r.get("verification_method") for r in rows)),
        "mean_claim_support_rate": _mean([r.get("claim_support_rate") for r in rows]),
        "cases_with_news": sum(1 for r in rows if r.get("news_events")),
        "mean_seconds_per_case": _mean([r.get("seconds") for r in rows]),
        "horizons": {},
    }
    for h in HORIZONS:
        usable = [r for r in rows if r.get(f"ret_{h}m") is not None]
        calls = [r for r in usable if r["rating"] in ("Buy", "Sell")]
        directional = _directional(usable, h)
        always_buy = _always_buy_on_calls(usable, h)
        out["horizons"][f"{h}M"] = {
            "n_with_outcome": len(usable),
            "n_calls": len(calls),
            "directional_accuracy": r4(directional),
            "directional_ci95": cluster_bootstrap(usable, lambda s: _directional(s, h), n_boot),
            "always_buy_accuracy_same_cases": r4(always_buy),
            "edge_vs_always_buy": r4(_edge(usable, h)),
            "edge_ci95": cluster_bootstrap(usable, lambda s: _edge(s, h), n_boot),
            "up_rate_all_cases": r4(sum(1 for r in usable if r[f"ret_{h}m"] > 0) / len(usable)) if usable else None,
            "excess_by_rating": _excess_by_rating(usable, h),
            "buy_minus_hold_excess": r4(_buy_minus_hold(usable, h)),
            "buy_minus_hold_ci95": cluster_bootstrap(usable, lambda s: _buy_minus_hold(s, h), n_boot),
        }
    # Confidence calibration on 3M directional calls.
    calls = [r for r in rows if r["rating"] in ("Buy", "Sell") and r.get("ret_3m") is not None]
    if calls:
        confidences = [float(r["confidence"]) for r in calls]
        outcomes = [bool(_correct(r["rating"], r["ret_3m"])) for r in calls]
        report = calibration_report(confidences, outcomes)
        hit = sum(outcomes) / len(outcomes)
        report["brier_constant_hit_rate"] = round(sum((hit - o) ** 2 for o in outcomes) / len(outcomes), 6)
        report["confidence_auc"] = _auc(confidences, [int(o) for o in outcomes])
        out["calibration_3m"] = report
    # ML probabilities (only cases where a leakage-safe checkpoint existed).
    ml = [r for r in rows if r.get("ml_probability") is not None and r.get("ret_3m") is not None]
    if ml:
        probs = [float(r["ml_probability"]) for r in ml]
        labels = [int(r["ret_3m"] > 0) for r in ml]
        base = sum(labels) / len(labels)
        out["ml_3m"] = {
            "n": len(ml),
            "auc": _auc(probs, labels),
            "brier": round(sum((p - y) ** 2 for p, y in zip(probs, labels)) / len(ml), 4),
            "brier_base_rate": round(sum((base - y) ** 2 for y in labels) / len(ml), 4),
            "up_rate": round(base, 4),
            "mean_probability": round(sum(probs) / len(probs), 4),
        }
    return out


def ablation_row(variant: str, summary: dict[str, Any]) -> dict[str, Any]:
    """Compact per-variant row for the ablation table (same cases for every variant)."""
    judges = summary.get("judges", {})
    h3 = summary["horizons"].get("3M", {})
    h12 = summary["horizons"].get("12M", {})
    calibration = summary.get("calibration_3m", {})
    return {
        "variant": variant,
        "n_completed": summary.get("n_completed"),
        "n_errors": summary.get("n_errors"),
        "ratings": summary.get("ratings"),
        "factuality": judges.get("judge_factuality"),
        "citation": judges.get("judge_citation"),
        "completeness": judges.get("judge_completeness"),
        "reasoning": judges.get("judge_reasoning"),
        "consistency": judges.get("judge_consistency"),
        "overall": judges.get("judge_overall"),
        "claim_support_rate": summary.get("mean_claim_support_rate"),
        "n_calls": h3.get("n_calls"),
        "directional_3m": h3.get("directional_accuracy"),
        "always_buy_3m": h3.get("always_buy_accuracy_same_cases"),
        "edge_3m": h3.get("edge_vs_always_buy"),
        "edge_3m_ci95": h3.get("edge_ci95"),
        "buy_minus_hold_12m": h12.get("buy_minus_hold_excess"),
        "buy_minus_hold_12m_ci95": h12.get("buy_minus_hold_ci95"),
        "mean_confidence": calibration.get("mean_confidence"),
        "hit_rate_3m": calibration.get("base_rate"),
        "ece_3m": calibration.get("ece"),
        "brier_3m": calibration.get("brier"),
        "brier_constant_3m": calibration.get("brier_constant_hit_rate"),
        "seconds_per_case": summary.get("mean_seconds_per_case"),
    }


def _fmt(value: Any, kind: str = "num") -> str:
    if value is None:
        return "n/a"
    if kind == "pct":
        return f"{value * 100:.1f}%"
    if kind == "num3":
        return f"{value:.3f}"
    return f"{value:.1f}"


def ablation_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Variant | Overall | Factuality | Citation | Completeness | Reasoning | Buy/Hold/Sell "
        "| 3M calls right | Always Buy | Buy-Hold 12M | Conf. / hit | ECE | s/case |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        ratings = r.get("ratings") or {}
        mix = f"{ratings.get('Buy', 0)}/{ratings.get('Hold', 0)}/{ratings.get('Sell', 0)}"
        lines.append(
            f"| {r['variant']} | {_fmt(r['overall'])} | {_fmt(r['factuality'])} | {_fmt(r['citation'])} "
            f"| {_fmt(r['completeness'])} | {_fmt(r['reasoning'])} | {mix} "
            f"| {_fmt(r['directional_3m'], 'pct')} | {_fmt(r['always_buy_3m'], 'pct')} "
            f"| {_fmt(r['buy_minus_hold_12m'], 'pct')} "
            f"| {_fmt(r['mean_confidence'], 'pct')} / {_fmt(r['hit_rate_3m'], 'pct')} "
            f"| {_fmt(r['ece_3m'], 'num3')} | {_fmt(r['seconds_per_case'])} |"
        )
    return "\n".join(lines)
