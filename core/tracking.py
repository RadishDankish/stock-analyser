"""Per-run tracing, token/cost accounting and observability primitives."""

from __future__ import annotations

import contextvars
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

from core.llm import LLMResponse
from core.schemas import AgentTrace, CostSummary
from core.utils import iso_now, stable_id


@dataclass
class RunTracker:
    run_id: str
    ticker: str
    as_of: str
    traces: list[AgentTrace] = field(default_factory=list)
    started: float = field(default_factory=time.perf_counter)
    tool_calls: int = 0
    retrieval_calls: int = 0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    model: str = "offline"
    sources: set[str] = field(default_factory=set)
    errors: list[str] = field(default_factory=list)

    def record_llm(self, response: LLMResponse) -> None:
        self.llm_calls += 1
        self.input_tokens += response.input_tokens
        self.output_tokens += response.output_tokens
        self.cost_usd += response.cost_usd
        self.model = response.model
        if response.error:
            self.errors.append(response.error)
        if response.offline:
            self.errors.append("llm_offline_fallback")

    def record_tool(self, name: str, count: int = 1) -> None:
        self.tool_calls += count

    def record_retrieval(self, count: int = 1, sources: list[str] | None = None) -> None:
        self.retrieval_calls += count
        for source in sources or []:
            self.sources.add(source)

    @contextmanager
    def trace(self, agent: str, input_summary: str = "") -> Iterator[AgentTrace]:
        trace = AgentTrace(
            run_id=self.run_id,
            agent=agent,
            input_summary=input_summary[:2000],
            started_at=iso_now(),
            metadata={"ticker": self.ticker, "as_of": self.as_of},
        )
        start = time.perf_counter()
        try:
            yield trace
            trace.status = "complete"
        except Exception as exc:
            trace.status = "failed"
            trace.errors.append(str(exc))
            self.errors.append(f"{agent}: {exc}")
            raise
        finally:
            trace.latency_ms = int((time.perf_counter() - start) * 1000)
            self.traces.append(trace)

    def summary(self, latency_ms: int | None = None) -> CostSummary:
        total_latency = latency_ms if latency_ms is not None else int((time.perf_counter() - self.started) * 1000)
        return CostSummary(
            agents_executed=len(self.traces),
            llm_calls=self.llm_calls,
            tool_calls=self.tool_calls,
            retrieval_calls=self.retrieval_calls,
            sources_retrieved=len(self.sources),
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            latency_ms=total_latency,
            estimated_cost_usd=round(self.cost_usd, 6),
            model=self.model,
        )

    def trace_dicts(self) -> list[dict[str, Any]]:
        return [trace.model_dump() for trace in self.traces]


_current_tracker: contextvars.ContextVar[RunTracker | None] = contextvars.ContextVar(
    "equity_research_tracker", default=None
)


def set_tracker(tracker: RunTracker | None) -> contextvars.Token:
    return _current_tracker.set(tracker)


def reset_tracker(token: contextvars.Token) -> None:
    _current_tracker.reset(token)


def get_tracker() -> RunTracker | None:
    return _current_tracker.get()


@contextmanager
def tracked(agent: str, input_summary: str = "") -> Iterator[AgentTrace | None]:
    tracker = get_tracker()
    if tracker is None:
        yield None
        return
    with tracker.trace(agent, input_summary) as trace:
        yield trace


def new_run_id(ticker: str, as_of: str, variant: str = "full") -> str:
    return stable_id(ticker.upper(), as_of, variant, time.time_ns(), prefix="run_")
