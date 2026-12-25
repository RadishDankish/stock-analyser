"""SQLite persistence layer (no external database required).

The schema mirrors the production PostgreSQL/pgvector design but uses SQLite so
the project is fully reproducible on a laptop.  The repository boundaries keep
it straightforward to swap in Postgres/pgvector later.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from core.config import get_settings
from core.schemas import (
    AgentTrace,
    BenchmarkCaseResult,
    BenchmarkTask,
    Claim,
    JudgeScore,
    MLPrediction,
    ResearchReport,
    ResearchRun,
)
from core.utils import dumps, iso_now, loads, stable_id

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


def _db_path() -> Path:
    return get_settings().db_file


def connect(path: Path | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path or _db_path()), check_same_thread=False, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def session(path: Path | None = None) -> Iterator[sqlite3.Connection]:
    conn = connect(path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(path: Path | None = None) -> None:
    with session(path) as conn:
        for migration in sorted(MIGRATIONS_DIR.glob("*.sql")):
            conn.executescript(migration.read_text(encoding="utf-8"))


class ResearchRepository:
    """Persistence for research runs, traces, claims and evaluation results."""

    def __init__(self, path: Path | None = None):
        self.path = path or _db_path()
        init_db(self.path)

    # ---------------------------------------------------------------- runs
    def save_run(self, run: ResearchRun) -> None:
        with session(self.path) as conn:
            conn.execute(
                """
                INSERT INTO runs (id, ticker, as_of, status, variant, created_at, completed_at,
                                  latency_ms, cost_usd, overall_score, error, report_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    status=excluded.status, completed_at=excluded.completed_at,
                    latency_ms=excluded.latency_ms, cost_usd=excluded.cost_usd,
                    overall_score=excluded.overall_score, error=excluded.error,
                    report_json=excluded.report_json
                """,
                (
                    run.id,
                    run.ticker,
                    run.as_of.isoformat(),
                    run.status,
                    run.variant,
                    run.created_at,
                    run.completed_at,
                    run.latency_ms,
                    run.cost_usd,
                    run.overall_score,
                    run.error,
                    dumps(run.report) if run.report else None,
                ),
            )
            if run.report:
                self._save_claims_conn(conn, run.id, run.report.claims)
                self._save_judges_conn(conn, run.id, run.report.judges.scores)

    def _save_claims_conn(self, conn: sqlite3.Connection, run_id: str, claims: list[Claim]) -> None:
        conn.execute("DELETE FROM claims WHERE run_id = ?", (run_id,))
        conn.execute("DELETE FROM citations WHERE run_id = ?", (run_id,))
        for claim in claims:
            conn.execute(
                """
                INSERT OR REPLACE INTO claims
                (id, run_id, text, claim_type, metric, value, unit, period, verified,
                 verification_note, confidence, citations_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    claim.id,
                    run_id,
                    claim.text,
                    claim.claim_type,
                    claim.metric,
                    claim.value,
                    claim.unit,
                    claim.period,
                    None if claim.verified is None else int(claim.verified),
                    claim.verification_note,
                    claim.confidence,
                    dumps(claim.citations),
                ),
            )
            for citation in claim.citations:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO citations
                    (id, run_id, claim_id, document_id, chunk_id, source, doc_type, page,
                     quote, entailment, entailment_score, source_quality, data_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"{claim.id}:{citation.id}",
                        run_id,
                        claim.id,
                        citation.document_id,
                        citation.chunk_id,
                        citation.source,
                        citation.doc_type,
                        citation.page,
                        citation.quote,
                        None if citation.entailment is None else int(citation.entailment),
                        citation.entailment_score,
                        citation.source_quality,
                        dumps(citation),
                    ),
                )

    def _save_judges_conn(self, conn: sqlite3.Connection, run_id: str, scores: list[JudgeScore]) -> None:
        conn.execute("DELETE FROM judge_scores WHERE run_id = ?", (run_id,))
        for score in scores:
            conn.execute(
                """
                INSERT OR REPLACE INTO judge_scores
                (id, run_id, judge, score, passed, rationale, details_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stable_id(run_id, score.judge, prefix="js_"),
                    run_id,
                    score.judge,
                    score.score,
                    int(score.passed),
                    score.rationale,
                    dumps(score.details),
                ),
            )

    def save_traces(self, run_id: str, traces: list[AgentTrace]) -> None:
        with session(self.path) as conn:
            conn.execute("DELETE FROM agent_traces WHERE run_id = ?", (run_id,))
            for trace in traces:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO agent_traces
                    (id, run_id, agent, status, latency_ms, input_tokens, output_tokens,
                     cost_usd, data_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        trace.id,
                        run_id,
                        trace.agent,
                        trace.status,
                        trace.latency_ms,
                        trace.input_tokens,
                        trace.output_tokens,
                        trace.cost_usd,
                        dumps(trace),
                    ),
                )

    def get_run(self, run_id: str) -> ResearchRun | None:
        with session(self.path) as conn:
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
            if not row:
                return None
            return self._row_to_run(conn, row)

    def _row_to_run(self, conn: sqlite3.Connection, row: sqlite3.Row) -> ResearchRun:
        report_data = loads(row["report_json"])
        try:
            report = ResearchReport.model_validate(report_data) if report_data else None
        except Exception:
            report = None
        trace_rows = conn.execute(
            "SELECT data_json FROM agent_traces WHERE run_id = ? ORDER BY rowid", (row["id"],)
        ).fetchall()
        if report and trace_rows:
            traces = []
            for r in trace_rows:
                try:
                    traces.append(AgentTrace.model_validate(loads(r["data_json"])))
                except Exception:
                    continue
            report.traces = traces
        return ResearchRun(
            id=row["id"],
            ticker=row["ticker"],
            as_of=row["as_of"],
            status=row["status"],
            variant=row["variant"],
            created_at=row["created_at"],
            completed_at=row["completed_at"],
            latency_ms=row["latency_ms"],
            cost_usd=row["cost_usd"],
            overall_score=row["overall_score"],
            error=row["error"],
            report=report,
        )

    def list_runs(self, limit: int = 50, ticker: str | None = None) -> list[dict[str, Any]]:
        with session(self.path) as conn:
            if ticker:
                rows = conn.execute(
                    "SELECT * FROM runs WHERE ticker = ? ORDER BY created_at DESC LIMIT ?",
                    (ticker.upper(), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
            return [
                {
                    "id": r["id"],
                    "ticker": r["ticker"],
                    "as_of": r["as_of"],
                    "status": r["status"],
                    "variant": r["variant"],
                    "created_at": r["created_at"],
                    "latency_ms": r["latency_ms"],
                    "cost_usd": r["cost_usd"],
                    "overall_score": r["overall_score"],
                    "error": r["error"],
                }
                for r in rows
            ]

    def get_traces(self, run_id: str) -> list[AgentTrace]:
        with session(self.path) as conn:
            rows = conn.execute(
                "SELECT data_json FROM agent_traces WHERE run_id = ? ORDER BY rowid", (run_id,)
            ).fetchall()
            return [AgentTrace.model_validate(loads(r["data_json"])) for r in rows]

    def get_claims(self, run_id: str) -> list[dict[str, Any]]:
        with session(self.path) as conn:
            rows = conn.execute("SELECT * FROM claims WHERE run_id = ?", (run_id,)).fetchall()
            return [dict(r) for r in rows]

    # ----------------------------------------------------------- benchmark
    def save_benchmark_tasks(self, tasks: list[BenchmarkTask]) -> None:
        with session(self.path) as conn:
            for task in tasks:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO benchmark_tasks
                    (id, ticker, as_of, case_number, ground_truth_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (task.id, task.ticker, task.as_of.isoformat(), task.case_number, dumps(task.ground_truth)),
                )

    def list_benchmark_tasks(self, limit: int = 1000) -> list[BenchmarkTask]:
        with session(self.path) as conn:
            rows = conn.execute(
                "SELECT * FROM benchmark_tasks ORDER BY case_number LIMIT ?", (limit,)
            ).fetchall()
            return [
                BenchmarkTask(
                    id=r["id"],
                    ticker=r["ticker"],
                    as_of=r["as_of"],
                    case_number=r["case_number"] or 0,
                    ground_truth=loads(r["ground_truth_json"], {}),
                )
                for r in rows
            ]

    def save_benchmark_result(self, result: BenchmarkCaseResult) -> None:
        with session(self.path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO benchmark_results
                (id, task_id, variant, overall_score, confidence, directional_correct,
                 latency_ms, cost_usd, error, report_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stable_id(result.task_id, result.variant, prefix="br_"),
                    result.task_id,
                    result.variant,
                    result.overall_score,
                    result.confidence,
                    None if result.directional_correct is None else int(result.directional_correct),
                    result.latency_ms,
                    result.cost_usd,
                    result.error,
                    dumps(result.report) if result.report else None,
                    iso_now(),
                ),
            )

    def list_benchmark_results(self, variant: str | None = None) -> list[dict[str, Any]]:
        with session(self.path) as conn:
            if variant:
                rows = conn.execute(
                    "SELECT * FROM benchmark_results WHERE variant = ?", (variant,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM benchmark_results").fetchall()
            results = []
            for row in rows:
                data = dict(row)
                data.pop("report_json", None)  # keep list payloads small
                results.append(data)
            return results

    # ------------------------------------------------------------------ ML
    def save_ml_prediction(self, prediction: MLPrediction) -> None:
        with session(self.path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO ml_predictions
                (id, ticker, as_of, horizon, probability, model, features_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stable_id(prediction.ticker, prediction.as_of, prediction.horizon, prefix="mlp_"),
                    prediction.ticker,
                    prediction.as_of.isoformat(),
                    prediction.horizon,
                    prediction.positive_return_probability,
                    prediction.model,
                    dumps(prediction.features),
                    iso_now(),
                ),
            )

    def latest_ml_prediction(self, ticker: str) -> dict[str, Any] | None:
        with session(self.path) as conn:
            row = conn.execute(
                "SELECT * FROM ml_predictions WHERE ticker = ? ORDER BY created_at DESC LIMIT 1",
                (ticker.upper(),),
            ).fetchone()
            return dict(row) if row else None

    def save_ml_model(
        self,
        name: str,
        trained_through: str | None,
        metrics: dict[str, Any],
        artifact_path: str,
    ) -> None:
        with session(self.path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO ml_models
                (name, trained_through, metrics_json, artifact_path, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (name, trained_through, dumps(metrics), artifact_path, iso_now()),
            )

    def get_ml_model(self, name: str) -> dict[str, Any] | None:
        with session(self.path) as conn:
            row = conn.execute("SELECT * FROM ml_models WHERE name = ?", (name,)).fetchone()
            if not row:
                return None
            data = dict(row)
            data["metrics"] = loads(data.pop("metrics_json"), {})
            return data


def reset_database(path: Path | None = None) -> None:
    target = path or _db_path()
    if target.exists():
        target.unlink()
    init_db(target)
