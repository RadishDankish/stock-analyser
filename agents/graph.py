"""LangGraph orchestration of the research agents.

The graph is intentionally a DAG with an explicit, deterministic order.  Each
specialist writes into the shared ``ResearchContext``; the synthesis and
verification stages then consume the accumulated evidence.
"""

from __future__ import annotations

from typing import Any, TypedDict

from core.utils import dumps
from rag.ingestion import ingest_ticker
from agents.base import ResearchContext
from agents import bear, bull, debate, fundamental, news, peer, planner, risk, synthesis, technical, verification


class GraphState(TypedDict, total=False):
    ctx: ResearchContext
    steps: list[str]


def _ingestion_node(state: GraphState) -> dict[str, Any]:
    ctx = state["ctx"]
    with ctx.tracker.trace("ingestion", f"Ingest documents for {ctx.ticker} @ {ctx.as_of}") as trace:
        stats = ingest_ticker(ctx.ticker, ctx.as_of, store=ctx.store)
        ctx.metadata["ingestion"] = stats
        ctx.tracker.record_tool("document_ingestion", stats.get("documents", 0))
        ctx.tracker.record_retrieval(stats.get("chunks", 0))
        trace.output_summary = dumps(stats)[:2000]
    return {"steps": state.get("steps", []) + ["ingestion"]}


def _node(name: str, func) -> Any:
    def run(state: GraphState) -> dict[str, Any]:
        ctx = state["ctx"]
        func(ctx)
        return {"steps": state.get("steps", []) + [name]}

    return run


def build_graph(verify: bool = True, include_debate: bool = True):
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(GraphState)
    graph.add_node("planner", _node("planner", lambda ctx: planner.run(ctx)))
    graph.add_node("ingestion", _ingestion_node)
    graph.add_node("fundamental", _node("fundamental", fundamental.run))
    graph.add_node("technical", _node("technical", technical.run))
    graph.add_node("news", _node("news", news.run))
    graph.add_node("peer", _node("peer", peer.run))
    graph.add_node("risk", _node("risk", risk.run))
    graph.add_node("bull", _node("bull", bull.run))
    graph.add_node("bear", _node("bear", bear.run))
    graph.add_node("synthesis", _node("synthesis", synthesis.run))
    graph.add_node("verification", _node("verification", verification.run))
    if include_debate:
        graph.add_node("debate", _node("debate", debate.run))

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "ingestion")
    graph.add_edge("ingestion", "fundamental")
    graph.add_edge("fundamental", "technical")
    graph.add_edge("technical", "news")
    graph.add_edge("news", "peer")
    graph.add_edge("peer", "risk")
    graph.add_edge("risk", "bull")
    graph.add_edge("bull", "bear")
    if include_debate:
        graph.add_edge("bear", "debate")
        graph.add_edge("debate", "synthesis")
    else:
        graph.add_edge("bear", "synthesis")
    if verify:
        graph.add_edge("synthesis", "verification")
        graph.add_edge("verification", END)
    else:
        graph.add_edge("synthesis", END)
    return graph.compile()


def run_graph(ctx: ResearchContext, verify: bool = True, include_debate: bool = True) -> list[str]:
    graph = build_graph(verify=verify, include_debate=include_debate)
    result = graph.invoke({"ctx": ctx, "steps": []})
    return result.get("steps", [])


def run_sequential(ctx: ResearchContext, verify: bool = True, include_debate: bool = True) -> list[str]:
    """Fallback used only if LangGraph is unavailable."""
    steps: list[str] = []

    def call(name: str, func) -> None:
        func(ctx)
        steps.append(name)

    call("planner", planner.run)
    _ingestion_node({"ctx": ctx, "steps": steps})
    call("fundamental", fundamental.run)
    call("technical", technical.run)
    call("news", news.run)
    call("peer", peer.run)
    call("risk", risk.run)
    call("bull", bull.run)
    call("bear", bear.run)
    if include_debate:
        call("debate", debate.run)
    call("synthesis", synthesis.run)
    if verify:
        call("verification", verification.run)
    return steps
