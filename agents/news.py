"""News and material-event agent."""

from __future__ import annotations

from core.schemas import Citation, Claim, NewsEvent
from core.utils import clamp, fmt_pct, parse_date
from rag.retrieval import retrieve
from tools.news import extract_events, news_sentiment_summary
from agents.base import ResearchContext, stance_from_score, trace_output


def _event_citation(ctx: ResearchContext, title: str, event_date=None) -> Citation | None:
    chunks = retrieve(title, ctx.ticker, ctx.as_of, k=5, doc_types=["news"], store=ctx.store)
    if not chunks:
        return None
    # Recurring headlines ("reported quarterly results") match several articles; cite the one
    # published on the event's own date (the NLI verifier flagged the wrong-date citations).
    chunk = chunks[0]
    if event_date is not None:
        wanted = str(event_date)[:10]
        same_day = [c for c in chunks if str(c.get("published_at") or "")[:10] == wanted]
        if same_day:
            chunk = same_day[0]
    return Citation(
        chunk_id=chunk["chunk_id"],
        document_id=chunk["document_id"],
        source=chunk.get("source", ""),
        title=title,
        doc_type="news",
        page=chunk.get("page"),
        published_at=parse_date(chunk.get("published_at")),
        quote=chunk["text"][:360],
        source_quality=float(chunk.get("source_quality", 0.5)),
        relevance=float(chunk.get("score", 0)),
    )


def run(ctx: ResearchContext) -> list[NewsEvent]:
    with ctx.tracker.trace("news", f"Extract news and events for {ctx.ticker}") as trace:
        raw_events = extract_events(ctx.ticker, ctx.as_of, limit=10)
        events: list[NewsEvent] = []
        for raw in raw_events:
            citation = _event_citation(ctx, raw["title"], raw.get("date"))
            citations = [citation] if citation else []
            event = NewsEvent(
                event=raw["event"],
                date=raw["date"],
                sentiment=raw["sentiment"],
                potential_impact=raw["potential_impact"],
                summary=raw["summary"],
                source=raw["source"],
                url=raw.get("url"),
                doc_type=raw.get("doc_type", "news"),
                citations=citations,
            )
            events.append(event)
            ctx.add_claim(
                Claim(
                    text=f"{event.event} was reported on {event.date}.",
                    claim_type="factual",
                    citations=citations,
                    confidence=0.65,
                )
            )
        ctx.events = events
        summary = news_sentiment_summary(raw_events)
        ctx.news_summary = summary
        score = 50 + summary["mean_sentiment"] * 45 + (summary["positive"] - summary["negative"]) * 3
        score = clamp(score, 0, 100)
        stance = stance_from_score(score)
        confidence = clamp(0.3 + min(len(events), 10) / 10 * 0.5)
        ctx.assess(
            "News",
            stance,
            score,
            confidence,
            f"{len(events)} recent events with mean sentiment {summary['mean_sentiment']:+.2f} and a {summary['trend']} trend.",
        )

        rows = "\n".join(
            f"- **{event.date} — {event.event}** ({event.potential_impact}, sentiment {event.sentiment:+.2f}). "
            f"{event.summary[:220]}"
            for event in events[:8]
        ) or "- No material news events were available at the analysis date."
        body = (
            f"News sentiment is **{summary['trend']}**, with a mean score of {summary['mean_sentiment']:+.2f} "
            f"across {len(events)} events ({summary['positive']} positive, {summary['negative']} negative, "
            f"{summary['neutral']} neutral).\n\n### Recent events\n{rows}\n\n"
            "*Event categories are extracted deterministically from headlines and article text; "
            f"headline sentiment method: {summary.get('method', 'unknown')}. Not investment advice.*"
        )
        ctx.add_section("news", "Recent News & Events", body, [c for event in events for c in event.citations][:10])
        ctx.tracker.record_tool("search_news", max(len(events), 1))
        ctx.tracker.record_retrieval(len(events), sources=sorted({e.source for e in events}))
        trace_output(trace, f"{len(events)} events; sentiment {summary['mean_sentiment']:+.2f}.", events=len(events))
        return events
