"""End-to-end research workflow: graph → verification → judges → evaluation."""

from __future__ import annotations

import re
import time
from datetime import date
from typing import Any

from core.config import Settings, get_settings
from core.llm import LLMClient
from core.schemas import (
    EvaluationSummary,
    JudgeReport,
    ResearchReport,
    ResearchRun,
)
from core.tracking import RunTracker, new_run_id, reset_tracker, set_tracker
from core.utils import iso_now, parse_date, utc_now
from database.db import ResearchRepository
from evaluation.backtest import compute_backtests
from evaluation.calibration import calibration_from_cases
from evaluation.temporal import temporal_audit
from judges.base import build_report, judge_section, run_judges
from ml.predict import predict as ml_predict
from rag.store import VectorStore
from agents import baselines, verification
from agents.base import ResearchContext
from agents.graph import run_graph, run_sequential

VARIANT_CONFIG: dict[str, dict[str, Any]] = {
    "llm": {"mode": "baseline", "rag": False, "verification": False, "debate": False, "label": "Single analyst + structured data"},
    "rag": {"mode": "baseline", "rag": True, "verification": False, "debate": False, "label": "Single analyst + RAG"},
    "multi_agent": {"mode": "graph", "verification": False, "debate": False, "label": "Multi-agent"},
    "multi_agent_verification": {"mode": "graph", "verification": True, "debate": True, "label": "Multi-agent + verification"},
    "full": {"mode": "graph", "verification": True, "debate": True, "label": "Full system"},
}

TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")


def _set_section(report: ResearchReport, key: str, title: str, body: str) -> None:
    for index, section in enumerate(report.sections):
        if section.key == key:
            report.sections[index] = section.model_copy(update={"title": title, "body": body})
            return
    from core.schemas import ReportSection

    report.sections.append(ReportSection(key=key, title=title, body=body))


def _evaluation_body(report: ResearchReport) -> str:
    evaluation = report.evaluation
    if evaluation is None:
        return "Evaluation is unavailable."
    lines = [judge_section(report.judges), "", "### Forward returns (post-analysis)"]
    if evaluation.backtests:
        lines.append("| Horizon | Return | Benchmark | Excess | Max DD | Volatility | Sharpe | Direction |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---|")

        def pct(value: float | None) -> str:
            return "n/a" if value is None else f"{value*100:+.1f}%"

        for item in evaluation.backtests:
            direction = "n/a" if item.directional_correct is None else ("correct" if item.directional_correct else "incorrect")
            lines.append(
                f"| {item.horizon_months}M | {pct(item.forward_return)} | {pct(item.benchmark_return)} | "
                f"{pct(item.excess_return)} | {pct(item.max_drawdown)} | {pct(item.annualized_volatility)} | "
                f"{item.sharpe if item.sharpe is not None else 'n/a'} | {direction} |"
            )
    else:
        lines.append("Forward returns are not yet available.")
    lines.extend(["", "### ML prediction (independent of the LLM agents)"])
    if evaluation.ml:
        lines.append(
            f"- Horizon: **{evaluation.ml.horizon}**\n"
            f"- Probability of a positive return: **{evaluation.ml.positive_return_probability*100:.1f}%**\n"
            f"- Model: `{evaluation.ml.model}`; trained through {evaluation.ml.trained_through}\n"
            f"- {evaluation.ml.notes}"
        )
    else:
        lines.append("ML prediction is unavailable.")
    lines.extend(["", "### Temporal leakage audit"])
    audit = evaluation.temporal_audit
    if audit:
        lines.append(
            f"- Leakage detected: **{'yes' if audit.get('leakage_detected') else 'no'}**\n"
            f"- Data fingerprint: `{audit.get('data_fingerprint', 'n/a')}`\n"
            f"- Price max date: {audit.get('checks', {}).get('prices', {}).get('max_date', 'n/a')}\n"
            f"- Financials max filed date: {audit.get('checks', {}).get('financials', {}).get('max_filed_at', 'n/a')}\n"
            f"- Filings max published date: {audit.get('checks', {}).get('filings', {}).get('max_published_at', 'n/a')}"
        )
    else:
        lines.append("Temporal audit is unavailable.")
    lines.extend(
        [
            "",
            "### Calibration",
            f"- {evaluation.calibration.get('status', 'n/a')}",
            "",
            "*Backtests are post-analysis measurements and never feed back into the report. "
            "Judge scores are heuristic and should not be read as ground truth.*",
        ]
    )
    return "\n".join(lines)


class ResearchEngine:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.repo = ResearchRepository()

    def run(
        self,
        ticker: str,
        as_of: str | date | None = None,
        variant: str = "full",
        persist: bool = True,
        include_evaluation: bool = True,
    ) -> ResearchReport:
        ticker = ticker.upper().strip()
        if not TICKER_RE.match(ticker):
            raise ValueError(f"Invalid ticker: {ticker!r}")
        analysis_date = parse_date(as_of) if as_of else date.today()
        if analysis_date is None:
            raise ValueError(f"Invalid analysis date: {as_of!r}")
        if analysis_date > date.today():
            raise ValueError("Analysis date cannot be in the future (look-ahead bias).")
        config = VARIANT_CONFIG.get(variant)
        if config is None:
            raise ValueError(f"Unknown variant {variant!r}. Choose from {sorted(VARIANT_CONFIG)}")

        run_id = new_run_id(ticker, analysis_date.isoformat(), variant)
        tracker = RunTracker(run_id=run_id, ticker=ticker, as_of=analysis_date.isoformat())
        token = set_tracker(tracker)
        started = time.perf_counter()
        ctx = ResearchContext(
            ticker=ticker,
            as_of=analysis_date,
            tracker=tracker,
            store=VectorStore(),
            llm=LLMClient(self.settings),
            settings=self.settings,
        )
        ctx.metadata["variant"] = variant
        ctx.metadata["variant_label"] = config["label"]
        run = ResearchRun(
            id=run_id,
            ticker=ticker,
            as_of=analysis_date,
            status="running",
            variant=variant,
            created_at=iso_now(),
        )
        if persist:
            self.repo.save_run(run)
        try:
            if config["mode"] == "baseline":
                baselines.run_baseline(ctx, use_rag=bool(config["rag"]))
            else:
                try:
                    run_graph(ctx, verify=bool(config["verification"]), include_debate=bool(config["debate"]))
                except ImportError:
                    run_sequential(ctx, verify=bool(config["verification"]), include_debate=bool(config["debate"]))

            if not config["verification"]:
                with tracker.trace("verification_audit", "Audit citations without modifying the report"):
                    verification.audit(ctx)

            report = build_report(ctx)
            report.run_id = run_id
            report.generated_at = iso_now()

            with tracker.trace("judges", "Run automated judge system") as trace:
                report.judges = run_judges(ctx, report)
                trace.output_summary = f"Overall judge score {report.judges.overall:.1f}."
                trace.metadata["scores"] = {s.judge: s.score for s in report.judges.scores}

            evaluation = EvaluationSummary(
                ticker=ticker,
                as_of=analysis_date,
                confidence=ctx.confidence,
                judges=report.judges,
                calibration={"status": "single_run", "note": "Calibration requires the benchmark dataset."},
            )
            if include_evaluation:
                with tracker.trace("evaluation", "Backtest, ML and temporal audit") as trace:
                    audit = temporal_audit(ticker, analysis_date)
                    backtests = compute_backtests(
                        ticker, analysis_date, horizons=[3, 6, 12], rating=report.rating
                    )
                    ml = ml_predict(ticker, analysis_date, horizon="3M")
                    evaluation.temporal_audit = audit
                    evaluation.backtests = backtests
                    evaluation.ml = ml
                    trace.output_summary = (
                        f"{len(backtests)} horizons, ML p={ml.positive_return_probability:.2f}, "
                        f"leakage={audit['leakage_detected']}."
                    )
            report.evaluation = evaluation
            _set_section(report, "evaluation", "Evaluation Scores", _evaluation_body(report))

            latency_ms = int((time.perf_counter() - started) * 1000)
            report.cost = tracker.summary(latency_ms=latency_ms)
            report.traces = list(tracker.traces)
            report.metadata["steps"] = [t.agent for t in tracker.traces]
            report.metadata["variant"] = variant
            report.metadata["variant_label"] = config["label"]
            report.metadata["run_id"] = run_id

            run.status = "complete"
            run.completed_at = iso_now()
            run.latency_ms = latency_ms
            run.cost_usd = report.cost.estimated_cost_usd
            run.overall_score = report.judges.overall
            run.report = report
            if persist:
                self.repo.save_run(run)
                self.repo.save_traces(run_id, report.traces)
            return report
        except Exception as exc:
            run.status = "failed"
            run.completed_at = iso_now()
            run.error = str(exc)
            run.latency_ms = int((time.perf_counter() - started) * 1000)
            if persist:
                self.repo.save_run(run)
                self.repo.save_traces(run_id, list(tracker.traces))
            raise
        finally:
            reset_tracker(token)


def run_research(
    ticker: str,
    as_of: str | date | None = None,
    variant: str = "full",
    persist: bool = True,
) -> ResearchReport:
    return ResearchEngine().run(ticker, as_of, variant=variant, persist=persist)
