"""Research planner agent."""

from __future__ import annotations

from datetime import date

from core.schemas import ResearchPlan, ResearchTask
from data import providers
from agents.base import ResearchContext, trace_output


TASKS = [
    ("company_overview", "Company overview and profile", "fundamental"),
    ("fundamental", "Financial statements and fundamental metrics", "fundamental"),
    ("technical", "Technical indicators and price signals", "technical"),
    ("valuation", "Valuation multiples and peer comparison", "peer"),
    ("news", "News, earnings and material events", "news"),
    ("risks", "Risk identification with evidence", "risk"),
    ("bull", "Construct bull thesis", "bull"),
    ("bear", "Construct bear thesis", "bear"),
    ("debate", "Debate and critique both theses", "debate"),
    ("synthesis", "Synthesize the research report", "synthesis"),
    ("verification", "Verify citations and numeric claims", "verification"),
    ("judges", "Run automated judges", "judges"),
    ("evaluation", "Temporal and quantitative evaluation", "evaluation"),
]


def plan_research(ticker: str, as_of: date) -> ResearchPlan:
    ticker = ticker.upper().strip()
    profile = providers.get_company_profile(ticker, as_of)
    tasks = [
        ResearchTask(id=task_id, name=name, agent=agent)
        for task_id, name, agent in TASKS
    ]
    return ResearchPlan(
        ticker=ticker,
        company_name=profile["name"],
        as_of=as_of,
        objective=f"Produce an evidence-grounded equity research report for {profile['name']} ({ticker}) as of {as_of}.",
        tasks=tasks,
        data_needs=[
            "prices",
            "financial_statements",
            "sec_filings",
            "earnings_transcripts",
            "news",
            "peer_fundamentals",
        ],
    )


def run(ctx: ResearchContext) -> ResearchPlan:
    with ctx.tracker.trace("planner", f"{ctx.ticker} @ {ctx.as_of}") as trace:
        plan = plan_research(ctx.ticker, ctx.as_of)
        ctx.plan = plan
        ctx.profile = providers.get_company_profile(ctx.ticker, ctx.as_of)
        ctx.tracker.record_tool("get_company_profile")
        trace_output(
            trace,
            f"Planned {len(plan.tasks)} tasks for {plan.company_name}.",
            tasks=len(plan.tasks),
        )
        return plan
