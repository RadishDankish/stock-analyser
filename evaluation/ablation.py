"""Ablation study across system architectures."""

from __future__ import annotations

from typing import Any

from core.config import get_settings
from core.schemas import AblationRow
from evaluation.benchmark import build_tasks, ensure_tasks, run_benchmark
from evaluation.calibration import calibration_from_cases
from agents.workflow import VARIANT_CONFIG


DEFAULT_VARIANTS = ["llm", "rag", "multi_agent", "multi_agent_verification", "full"]


def run_ablation(
    variants: list[str] | None = None,
    limit: int | None = None,
    tickers: list[str] | None = None,
    dates: list[str] | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    variants = variants or DEFAULT_VARIANTS
    limit = limit or get_settings().benchmark.max_cases
    tasks = (
        build_tasks(tickers=tickers, dates=dates, max_cases=limit, persist=persist)
        if (tickers or dates)
        else ensure_tasks(limit)
    )
    rows: list[AblationRow] = []
    calibration_cases: list[dict[str, Any]] = []
    per_variant: dict[str, Any] = {}
    for variant in variants:
        summary = run_benchmark(variant=variant, limit=limit, tickers=tickers, dates=dates, persist=persist)
        per_variant[variant] = summary
        rows.append(
            AblationRow(
                variant=variant,
                n_cases=summary["n_cases"],
                factuality=summary["factuality"],
                citation_accuracy=summary["citation_accuracy"],
                completeness=summary["completeness"],
                reasoning=summary["reasoning"],
                consistency=summary["consistency"],
                overall=summary["overall"],
                directional_accuracy=summary["directional_accuracy"],
                temporal_robustness=1.0 if summary["error_rate"] == 0 else round(1 - summary["error_rate"], 4),
                avg_latency_ms=summary["avg_latency_ms"],
                avg_cost_usd=summary["avg_cost_usd"],
                error_rate=summary["error_rate"],
                notes=VARIANT_CONFIG.get(variant, {}).get("label", variant),
            )
        )
        # Re-read persisted results for the current task set to build calibration points.
        from database.db import ResearchRepository

        task_ids = {task.id for task in tasks}
        stored = [
            row
            for row in ResearchRepository().list_benchmark_results(variant=variant)
            if row.get("task_id") in task_ids
        ]
        for row in stored:
            directional = row.get("directional_correct")
            if directional is None:
                continue
            calibration_cases.append(
                {
                    "variant": variant,
                    "confidence": row.get("confidence") or 0.5,
                    "correct": bool(directional),
                }
            )
    calibration = {}
    for variant in variants:
        cases = [c for c in calibration_cases if c["variant"] == variant]
        calibration[variant] = calibration_from_cases(cases)
    return {
        "rows": [row.model_dump() for row in rows],
        "per_variant": per_variant,
        "calibration": calibration,
        "n_tasks": len(tasks),
        "variants": variants,
    }


def ablation_table(rows: list[dict[str, Any]]) -> str:
    header = (
        "| System | Factuality | Citation | Completeness | Reasoning | Overall | Directional | Latency | Cost |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for row in rows:
        def fmt(value: Any, pct: bool = False, digits: int = 1) -> str:
            if value is None:
                return "n/a"
            return f"{value*100:.{digits}f}%" if pct else f"{value:.{digits}f}"

        lines.append(
            f"| {row.get('notes') or row['variant']} | {fmt(row.get('factuality'))} | "
            f"{fmt(row.get('citation_accuracy'))} | {fmt(row.get('completeness'))} | "
            f"{fmt(row.get('reasoning'))} | {fmt(row.get('overall'))} | "
            f"{fmt(row.get('directional_accuracy'), pct=True)} | "
            f"{fmt(row.get('avg_latency_ms'), digits=0)} ms | "
            f"${fmt(row.get('avg_cost_usd'), digits=4)} |"
        )
    return "\n".join(lines)
