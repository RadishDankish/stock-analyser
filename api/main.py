"""FastAPI application and REST endpoints."""

from __future__ import annotations

import threading
import time
import uuid
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core.config import ROOT_DIR, get_settings
from core.utils import iso_now, parse_date
from data import downloader, providers
from database.db import ResearchRepository
from evaluation.ablation import DEFAULT_VARIANTS, run_ablation
from evaluation.benchmark import build_tasks, ensure_tasks, run_benchmark
from ml.predict import predict as ml_predict
from ml.train import load_bundle, train_model
from tools.financial_data import compute_fundamental_metrics, get_peer_comparison
from tools.news import extract_events, news_sentiment_summary
from tools.technical_indicators import compute_technical_snapshot
from agents.workflow import VARIANT_CONFIG, ResearchEngine


settings = get_settings()
app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    description="Autonomous multi-agent equity research with evidence-grounded evaluation.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

repo = ResearchRepository()

# --------------------------------------------------------------------- schemas


class ResearchRequest(BaseModel):
    ticker: str = Field(..., examples=["NVDA"])
    as_of: str | None = Field(default=None, examples=["2024-06-30"])
    variant: str = "full"
    include_evaluation: bool = True


class MLRequest(BaseModel):
    ticker: str = "NVDA"
    as_of: str | None = None
    horizon: str = "3M"


class TrainRequest(BaseModel):
    horizon: str = "3M"
    model_type: str = "logistic"
    tickers: list[str] | None = None


class BenchmarkRequest(BaseModel):
    variant: str = "full"
    limit: int = 5
    tickers: list[str] | None = None
    dates: list[str] | None = None
    background: bool = False


class AblationRequest(BaseModel):
    variants: list[str] | None = None
    limit: int = 3
    tickers: list[str] | None = None
    dates: list[str] | None = None
    background: bool = False


class DownloadRequest(BaseModel):
    ticker: str = "NVDA"
    start: str | None = None
    end: str | None = None
    years: int = 5
    sources: list[str] = Field(
        default_factory=lambda: ["prices", "profile", "fundamentals", "news", "filings"]
    )
    price_source: str = "auto"
    news_limit: int = 40
    filing_limit: int = 6
    download_text: bool = True
    background: bool = False


# ----------------------------------------------------------------- job manager
_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()


def _start_job(kind: str, func) -> str:
    job_id = f"job_{uuid.uuid4().hex[:12]}"

    def worker() -> None:
        with _jobs_lock:
            _jobs[job_id].update({"status": "running", "started_at": iso_now()})
        try:
            result = func()
            with _jobs_lock:
                _jobs[job_id].update({"status": "complete", "result": result, "completed_at": iso_now()})
        except Exception as exc:
            with _jobs_lock:
                _jobs[job_id].update({"status": "failed", "error": str(exc), "completed_at": iso_now()})

    with _jobs_lock:
        _jobs[job_id] = {"id": job_id, "kind": kind, "status": "queued", "created_at": iso_now()}
    threading.Thread(target=worker, daemon=True, name=job_id).start()
    return job_id


# --------------------------------------------------------------------- helpers
def _resolve_date(value: str | None) -> date:
    parsed = parse_date(value) if value else date.today()
    if parsed is None:
        raise HTTPException(status_code=400, detail=f"Invalid date: {value!r}")
    if parsed > date.today():
        raise HTTPException(status_code=400, detail="Analysis date cannot be in the future.")
    return parsed


@app.get("/api/health")
def health() -> dict[str, Any]:
    from pathlib import Path

    artifact = settings.ml.artifact_path
    artifact_exists = bool(artifact) and Path(artifact).exists()
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.version,
        "data_source": settings.data.source,
        "llm_mode": "live" if settings.llm_is_live else "offline-deterministic",
        "llm_model": settings.llm.model,
        "ml_mode": "trained" if artifact_exists else "placeholder",
        "database": str(settings.db_file),
        "variants": VARIANT_CONFIG,
        "timestamp": iso_now(),
    }


@app.get("/api/data/sources")
def data_sources() -> dict[str, Any]:
    return {
        "current_mode": settings.data.source,
        "download_dir": str(downloader.download_root()),
        "sources": [
            {
                "id": "yahoo",
                "name": "Yahoo Finance chart",
                "kind": "unofficial public endpoint",
                "requires_key": False,
                "data": "prices",
                "notes": "No API key. Public chart endpoint; keep request volume low.",
            },
            {
                "id": "stooq",
                "name": "Stooq CSV",
                "kind": "public endpoint",
                "requires_key": False,
                "data": "prices",
                "notes": "Free daily OHLCV CSV. Some US symbols may be unavailable.",
            },
            {
                "id": "sec",
                "name": "SEC EDGAR",
                "kind": "official public API",
                "requires_key": False,
                "data": "fundamentals, filings",
                "notes": "Companyfacts and submissions APIs. Requires a descriptive User-Agent; respect SEC fair-access limits.",
            },
            {
                "id": "google-news",
                "name": "Google News RSS",
                "kind": "public RSS",
                "requires_key": False,
                "data": "news",
                "notes": "Recent headlines only. Not a historical news archive.",
            },
            {
                "id": "fnspid",
                "name": "FNSPID dataset (Hugging Face)",
                "kind": "research dataset",
                "requires_key": False,
                "data": "news history",
                "notes": "S&P 500 headlines (2009 to mid-2020 in the downloaded file) with UTC timestamps. CC BY-NC 4.0 (non-commercial). "
                "Fetch once with scripts/fetch_fnspid.py, then import with source 'news_fnspid'.",
            },
            {
                "id": "yfinance",
                "name": "yfinance",
                "kind": "unofficial wrapper",
                "requires_key": False,
                "data": "prices, profile, splits",
                "notes": "Convenience wrapper around Yahoo endpoints.",
            },
            {
                "id": "fred",
                "name": "FRED CSV",
                "kind": "public endpoint",
                "requires_key": False,
                "data": "macro",
                "notes": "DGS10, DGS3MO and VIXCLS CSV downloads.",
            },
        ],
        "usage": "Download a bundle, then set EQUITY_DATA_SOURCE=local to analyze it.",
    }


@app.get("/api/data/downloads")
def data_downloads() -> dict[str, Any]:
    return {"downloads": downloader.list_downloads()}


@app.get("/api/data/downloads/{ticker}")
def data_download(ticker: str) -> dict[str, Any]:
    for manifest in downloader.list_downloads():
        if manifest.get("ticker", "").upper() == ticker.upper():
            return manifest
    raise HTTPException(status_code=404, detail=f"No local bundle for {ticker.upper()}")


@app.post("/api/data/download")
def download_data(request: DownloadRequest) -> dict[str, Any]:
    end = _resolve_date(request.end) if request.end else date.today()
    start = _resolve_date(request.start) if request.start else end - timedelta(days=365 * max(1, request.years))

    def execute():
        return downloader.download_all(
            request.ticker,
            start,
            end,
            sources=request.sources,
            price_source=request.price_source,
            news_limit=request.news_limit,
            filing_limit=request.filing_limit,
            download_text=request.download_text,
        )

    if request.background:
        return {"job_id": _start_job("data_download", execute), "status": "queued"}
    return execute()


@app.get("/api/config")
def config() -> dict[str, Any]:
    return {
        "variants": VARIANT_CONFIG,
        "peer_map": settings.peers,
        "benchmark": settings.benchmark.model_dump(),
        "judges": settings.judges.model_dump(),
        "data_source": settings.data.source,
        "llm": {
            "provider": settings.llm.provider,
            "model": settings.llm.model,
            "live": settings.llm_is_live,
        },
    }


@app.post("/api/research")
def research(request: ResearchRequest) -> dict[str, Any]:
    if request.variant not in VARIANT_CONFIG:
        raise HTTPException(status_code=400, detail=f"Unknown variant {request.variant!r}")
    as_of = _resolve_date(request.as_of)
    engine = ResearchEngine(settings)
    try:
        report = engine.run(
            request.ticker,
            as_of,
            variant=request.variant,
            persist=True,
            include_evaluation=request.include_evaluation,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=500, detail=f"Research run failed: {exc}") from exc
    return {
        "run_id": report.run_id,
        "ticker": report.ticker,
        "as_of": report.as_of.isoformat(),
        "rating": report.rating,
        "confidence": report.confidence,
        "judges": report.judges.model_dump(),
        "cost": report.cost.model_dump(),
        "report": report.model_dump(mode="json"),
    }


@app.get("/api/runs")
def list_runs(limit: int = Query(default=30, ge=1, le=200), ticker: str | None = None) -> dict[str, Any]:
    return {"runs": repo.list_runs(limit=limit, ticker=ticker)}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    run = repo.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return run.model_dump(mode="json")


@app.get("/api/runs/{run_id}/traces")
def get_traces(run_id: str) -> dict[str, Any]:
    traces = repo.get_traces(run_id)
    if not traces:
        run = repo.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
    return {"traces": [trace.model_dump() for trace in traces]}


@app.get("/api/runs/{run_id}/evidence")
def get_evidence(run_id: str) -> dict[str, Any]:
    run = repo.get_run(run_id)
    if run is None or run.report is None:
        raise HTTPException(status_code=404, detail="Run or report not found")
    graph = run.report.metadata.get("evidence_graph", {"nodes": [], "edges": []})
    return {
        "run_id": run_id,
        "verification": run.report.metadata.get("verification", {}),
        "claims": [claim.model_dump(mode="json") for claim in run.report.claims],
        "citations": [citation.model_dump(mode="json") for citation in run.report.citations],
        "graph": graph,
    }


@app.get("/api/tickers/{ticker}/prices")
def prices(ticker: str, as_of: str | None = None, days: int = 400) -> dict[str, Any]:
    analysis_date = _resolve_date(as_of)
    days = max(30, min(days, 2000))
    from datetime import timedelta

    start = analysis_date - timedelta(days=365 * 3)
    frame = providers.price_frame(ticker.upper(), start, analysis_date, as_of=analysis_date)
    frame = frame.tail(days)
    return {
        "ticker": ticker.upper(),
        "as_of": analysis_date.isoformat(),
        "prices": [
            {"date": str(row["date"]), "close": float(row["close"]), "volume": float(row["volume"])}
            for row in frame.to_dict("records")
        ],
    }


@app.get("/api/tickers/{ticker}/snapshot")
def snapshot(ticker: str, as_of: str | None = None) -> dict[str, Any]:
    analysis_date = _resolve_date(as_of)
    ticker = ticker.upper()
    try:
        profile = providers.get_company_profile(ticker, analysis_date)
        metrics = compute_fundamental_metrics(ticker, analysis_date)
        technical = compute_technical_snapshot(ticker, analysis_date)
        peers = get_peer_comparison(ticker, analysis_date)
        events = extract_events(ticker, analysis_date, limit=8)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Snapshot failed: {exc}") from exc
    return {
        "ticker": ticker,
        "as_of": analysis_date.isoformat(),
        "profile": profile,
        "metrics": metrics.model_dump(mode="json"),
        "technical": technical.model_dump(mode="json"),
        "peers": peers.model_dump(mode="json"),
        "events": [
            {**event, "date": event["date"].isoformat()} for event in events
        ],
        "news_summary": news_sentiment_summary(events),
    }


@app.post("/api/ml/predict")
def predict_endpoint(request: MLRequest) -> dict[str, Any]:
    as_of = _resolve_date(request.as_of)
    return ml_predict(request.ticker.upper(), as_of, request.horizon).model_dump(mode="json")


@app.post("/api/ml/train")
def train_endpoint(request: TrainRequest, background: bool = False) -> dict[str, Any]:
    if background:
        job_id = _start_job(
            "ml_train",
            lambda: train_model(
                horizon=request.horizon,
                model_type=request.model_type,
                tickers=request.tickers,
            ),
        )
        return {"job_id": job_id, "status": "queued"}
    return train_model(horizon=request.horizon, model_type=request.model_type, tickers=request.tickers)


@app.get("/api/ml/model")
def model_info(horizon: str = "3M", model_type: str = "logistic") -> dict[str, Any]:
    bundle = load_bundle(horizon, model_type)
    if bundle is None:
        return {"available": False, "horizon": horizon, "model_type": model_type}
    return {
        "available": True,
        "horizon": horizon,
        "model_type": model_type,
        "trained_through": bundle.get("trained_through"),
        "labels_through": bundle.get("labels_through"),
        "data_source": bundle.get("data_source"),
        "metrics": bundle.get("metrics"),
        "features": bundle.get("feature_names"),
    }


@app.get("/api/benchmark/tasks")
def benchmark_tasks(limit: int = 50) -> dict[str, Any]:
    tasks = ensure_tasks(limit)
    return {"tasks": [task.model_dump(mode="json") for task in tasks]}


@app.post("/api/benchmark/build")
def benchmark_build(limit: int = 20, background: bool = False) -> dict[str, Any]:
    if background:
        return {"job_id": _start_job("benchmark_build", lambda: [t.model_dump(mode="json") for t in build_tasks(max_cases=limit)]), "status": "queued"}
    tasks = build_tasks(max_cases=limit)
    return {"tasks": [task.model_dump(mode="json") for task in tasks]}


@app.post("/api/benchmark/run")
def benchmark_run(request: BenchmarkRequest) -> dict[str, Any]:
    def execute():
        return run_benchmark(
            variant=request.variant,
            limit=request.limit,
            tickers=request.tickers,
            dates=request.dates,
        )

    if request.background:
        return {"job_id": _start_job("benchmark", execute), "status": "queued"}
    return execute()


@app.get("/api/benchmark/results")
def benchmark_results(variant: str | None = None) -> dict[str, Any]:
    return {"results": repo.list_benchmark_results(variant=variant)}


def _saved_ablation() -> dict[str, Any] | None:
    """Saved synthetic ablation (``scripts/run_ablation.py --out reports/ablation_synthetic_<verifier>.json``)."""
    import json

    for name in ("ablation_synthetic_nli.json", "ablation_synthetic_lexical.json"):
        path = ROOT_DIR / "reports" / name
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            data["file"] = f"reports/{name}"
            return data
    return None


@app.get("/api/benchmark/latest")
def benchmark_latest() -> dict[str, Any]:
    saved = _saved_ablation()
    if not saved or "full" not in saved.get("per_variant", {}):
        raise HTTPException(status_code=404, detail="No saved benchmark result. Run one first.")
    return {**saved["per_variant"]["full"], "file": saved["file"]}


@app.post("/api/ablation/run")
def ablation_run(request: AblationRequest) -> dict[str, Any]:
    def execute():
        return run_ablation(
            variants=request.variants,
            limit=request.limit,
            tickers=request.tickers,
            dates=request.dates,
        )

    if request.background:
        return {"job_id": _start_job("ablation", execute), "status": "queued"}
    return execute()


@app.get("/api/ablation/variants")
def ablation_variants() -> dict[str, Any]:
    return {"variants": DEFAULT_VARIANTS, "config": VARIANT_CONFIG}


@app.get("/api/ablation/latest")
def ablation_latest() -> dict[str, Any]:
    saved = _saved_ablation()
    if not saved:
        raise HTTPException(status_code=404, detail="No saved ablation result. Run one first.")
    return saved


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> dict[str, Any]:
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/api/stats")
def stats() -> dict[str, Any]:
    runs = repo.list_runs(limit=200)
    completed = [r for r in runs if r["status"] == "complete"]
    scores = [r["overall_score"] for r in completed if r["overall_score"] is not None]
    latencies = [r["latency_ms"] for r in completed if r["latency_ms"]]
    costs = [r["cost_usd"] for r in completed]
    return {
        "runs": len(runs),
        "completed": len(completed),
        "avg_overall_score": round(sum(scores) / len(scores), 2) if scores else None,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else None,
        "total_cost_usd": round(sum(costs), 6),
        "tickers": sorted({r["ticker"] for r in runs}),
        "benchmark_results": len(repo.list_benchmark_results()),
    }


# --------------------------------------------------------------------- frontend
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(FRONTEND_DIST / "index.html")

    @app.get("/{full_path:path}")
    def spa(full_path: str) -> FileResponse:
        candidate = FRONTEND_DIST / full_path
        if candidate.exists() and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")


def main() -> None:
    import uvicorn

    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    main()
