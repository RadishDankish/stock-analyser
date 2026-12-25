"""StockAgentBench: historical, leakage-resistant evaluation tasks."""

from __future__ import annotations

from datetime import date
from typing import Any, Iterable

from core.config import Settings, get_settings
from core.schemas import BenchmarkCaseResult, BenchmarkTask
from core.utils import iso_now, parse_date, stable_id
from database.db import ResearchRepository
from evaluation.backtest import aggregate_backtests, compute_backtest, ground_truth
from agents.workflow import ResearchEngine


def build_tasks(
    tickers: Iterable[str] | None = None,
    dates: Iterable[str] | None = None,
    max_cases: int | None = None,
    persist: bool = True,
    settings: Settings | None = None,
) -> list[BenchmarkTask]:
    settings = settings or get_settings()
    tickers = [t.upper() for t in (tickers or settings.benchmark.tickers)]
    raw_dates = list(dates or settings.benchmark.dates)
    limit = max_cases or settings.benchmark.max_cases
    tasks: list[BenchmarkTask] = []
    number = 0
    for raw_date in raw_dates:
        as_of = parse_date(raw_date)
        if as_of is None or as_of > date.today():
            continue
        for ticker in tickers:
            if len(tasks) >= limit:
                break
            number += 1
            tasks.append(
                BenchmarkTask(
                    id=stable_id(ticker, as_of.isoformat(), prefix="task_"),
                    ticker=ticker,
                    as_of=as_of,
                    horizons_months=settings.benchmark.horizons_months,
                    ground_truth=ground_truth(ticker, as_of, settings.benchmark.horizons_months),
                    case_number=number,
                )
            )
        if len(tasks) >= limit:
            break
    if persist:
        ResearchRepository().save_benchmark_tasks(tasks)
    return tasks


def ensure_tasks(limit: int | None = None) -> list[BenchmarkTask]:
    repo = ResearchRepository()
    tasks = repo.list_benchmark_tasks(limit=limit or 1000)
    if not tasks:
        tasks = build_tasks(max_cases=limit)
    return tasks[: limit] if limit else tasks


def _directional(backtests: list[dict[str, Any]], rating: str) -> bool | None:
    for item in backtests:
        if item.get("horizon_months") == 3 and item.get("forward_return") is not None:
            if rating == "Buy":
                return item["forward_return"] > 0
            if rating == "Sell":
                return item["forward_return"] < 0
            return None
    return None


def run_benchmark(
    variant: str = "full",
    limit: int | None = None,
    tickers: Iterable[str] | None = None,
    dates: Iterable[str] | None = None,
    persist: bool = True,
    include_evaluation: bool = True,
) -> dict[str, Any]:
    repo = ResearchRepository()
    if tickers or dates:
        tasks = build_tasks(tickers=tickers, dates=dates, max_cases=limit or 50, persist=persist)
    else:
        tasks = ensure_tasks(limit)
    engine = ResearchEngine()
    if include_evaluation and get_settings().ml.auto_train:
        # Optional: pre-train historical ML models with a cutoff at the start of
        # each task year. Explicitly opt-in; the default ML layer is a placeholder.
        from ml.train import ensure_model

        for year in sorted({task.as_of.year for task in tasks}):
            try:
                ensure_model("3M", as_of=date(year, 1, 1))
            except Exception:
                continue
    results: list[BenchmarkCaseResult] = []
    for task in tasks:
        try:
            report = engine.run(
                task.ticker,
                task.as_of,
                variant=variant,
                persist=persist,
                include_evaluation=include_evaluation,
            )
            backtests = [b.model_dump(mode="json") for b in (report.evaluation.backtests if report.evaluation else [])]
            result = BenchmarkCaseResult(
                task_id=task.id,
                ticker=task.ticker,
                as_of=task.as_of,
                variant=variant,
                report=report,
                backtests=report.evaluation.backtests if report.evaluation else [],
                overall_score=report.judges.overall,
                confidence=report.confidence,
                directional_correct=_directional(backtests, report.rating),
                latency_ms=report.cost.latency_ms,
                cost_usd=report.cost.estimated_cost_usd,
            )
        except Exception as exc:
            result = BenchmarkCaseResult(
                task_id=task.id,
                ticker=task.ticker,
                as_of=task.as_of,
                variant=variant,
                error=str(exc),
            )
        results.append(result)
        if persist:
            repo.save_benchmark_result(result)
    return summarize_results(results, variant=variant)


def summarize_results(results: list[BenchmarkCaseResult], variant: str = "full") -> dict[str, Any]:
    completed = [r for r in results if r.report is not None]
    judges = {
        "factuality": [],
        "citation": [],
        "reasoning": [],
        "completeness": [],
        "consistency": [],
    }
    for result in completed:
        for score in result.report.judges.scores:
            judges.setdefault(score.judge, []).append(score.score)
    directional = [r.directional_correct for r in completed if r.directional_correct is not None]
    backtests = [b for r in completed for b in (r.report.evaluation.backtests if r.report.evaluation else [])]
    return {
        "variant": variant,
        "n_cases": len(results),
        "n_completed": len(completed),
        "n_errors": len(results) - len(completed),
        "error_rate": round((len(results) - len(completed)) / max(len(results), 1), 4),
        "factuality": _mean(judges["factuality"]),
        "citation_accuracy": _mean(judges["citation"]),
        "reasoning": _mean(judges["reasoning"]),
        "completeness": _mean(judges["completeness"]),
        "consistency": _mean(judges["consistency"]),
        "overall": _mean([r.overall_score for r in completed]),
        "directional_accuracy": round(sum(1 for d in directional if d) / len(directional), 4) if directional else None,
        "n_directional": len(directional),
        "backtest_summary": aggregate_backtests(backtests),
        "avg_latency_ms": _mean([r.latency_ms for r in completed]),
        "avg_cost_usd": _mean([r.cost_usd for r in completed]),
        "generated_at": iso_now(),
    }


def _mean(values: list[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    return round(sum(clean) / len(clean), 4) if clean else None


def benchmark_history(variant: str | None = None) -> list[dict[str, Any]]:
    return ResearchRepository().list_benchmark_results(variant=variant)
