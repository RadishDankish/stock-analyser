"""Typed domain models shared by agents, judges, evaluation and the API."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.utils import iso_now, stable_id


class Citation(BaseModel):
    id: str = ""
    chunk_id: str = ""
    document_id: str = ""
    source: str = "computed"
    title: str = ""
    doc_type: str = "computed"  # 10-K, 10-Q, earnings, news, market, computed
    page: int | None = None
    section: str | None = None
    url: str | None = None
    published_at: date | None = None
    quote: str = ""
    source_quality: float = 0.5  # 1.0 primary filing, 0.7 earnings, 0.5 news, 1.0 computed
    relevance: float = 0.0
    entailment: bool | None = None
    entailment_score: float | None = None
    verdict: str | None = None  # NLI label: entailment / neutral / contradiction
    second_opinion: str | None = None  # LLM label when the optional second opinion ran

    def model_post_init(self, __context: Any) -> None:
        if not self.id:
            self.id = stable_id(
                self.document_id or self.source, self.chunk_id, self.quote[:80], prefix="cit_"
            )

    @property
    def label(self) -> str:
        bits = [self.doc_type or self.source]
        if self.published_at:
            bits.append(str(self.published_at))
        if self.page:
            bits.append(f"p.{self.page}")
        return " · ".join(bits)


class Claim(BaseModel):
    id: str = ""
    text: str
    claim_type: Literal["numeric", "factual", "inference", "risk", "thesis"] = "factual"
    metric: str | None = None
    value: float | None = None
    unit: str | None = None
    period: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    verified: bool | None = None
    verification_note: str | None = None
    confidence: float = 0.5

    def model_post_init(self, __context: Any) -> None:
        if not self.id:
            self.id = stable_id(self.text[:120], prefix="claim_")


class Metric(BaseModel):
    name: str
    value: float | None = None
    unit: str = "ratio"  # pct, x, usd, ratio, days
    period: str | None = None
    formula: str | None = None
    source: str = "computed"


class FinancialPeriod(BaseModel):
    period_end: date
    filed_at: date | None = None
    period_type: Literal["annual", "quarter", "ttm"] = "quarter"
    currency: str = "USD"
    revenue: float | None = None
    cost_of_revenue: float | None = None
    gross_profit: float | None = None
    operating_income: float | None = None
    net_income: float | None = None
    eps: float | None = None
    ebitda: float | None = None
    interest_expense: float | None = None
    operating_cash_flow: float | None = None
    capex: float | None = None
    free_cash_flow: float | None = None
    total_assets: float | None = None
    current_assets: float | None = None
    current_liabilities: float | None = None
    inventory: float | None = None
    receivables: float | None = None
    total_debt: float | None = None
    cash: float | None = None
    total_equity: float | None = None
    shares_outstanding: float | None = None


class Financials(BaseModel):
    ticker: str
    company_name: str = ""
    source: str = "synthetic"
    periods: list[FinancialPeriod] = Field(default_factory=list)
    retrieved_at: str = Field(default_factory=iso_now)

    def latest(self) -> FinancialPeriod | None:
        return self.periods[-1] if self.periods else None

    def prior(self) -> FinancialPeriod | None:
        return self.periods[-2] if len(self.periods) > 1 else None

    def as_of(self, cutoff: date) -> list[FinancialPeriod]:
        """Point-in-time filter based on filing date, not period end."""
        return [
            p
            for p in self.periods
            if (p.filed_at or p.period_end) <= cutoff
        ]


class FundamentalMetrics(BaseModel):
    ticker: str
    as_of: date
    metrics: list[Metric] = Field(default_factory=list)
    growth: dict[str, float | None] = Field(default_factory=dict)
    period_end: date | None = None
    price: float | None = None
    market_cap: float | None = None
    shares_outstanding: float | None = None
    source: str = "computed"

    def get(self, name: str) -> Metric | None:
        for metric in self.metrics:
            if metric.name == name:
                return metric
        return None

    def value(self, name: str) -> float | None:
        metric = self.get(name)
        return metric.value if metric else None

    def as_table(self) -> list[dict[str, Any]]:
        return [m.model_dump() for m in self.metrics]


class PriceBar(BaseModel):
    date: date
    open: float
    high: float
    low: float
    close: float
    volume: float


class TechnicalSnapshot(BaseModel):
    ticker: str
    as_of: date
    price: float | None = None
    indicators: dict[str, float | None] = Field(default_factory=dict)
    signals: dict[str, str] = Field(default_factory=dict)
    trend: str = "neutral"
    momentum: str = "neutral"
    volatility: str = "normal"
    volume_trend: str = "neutral"
    support: float | None = None
    resistance: float | None = None
    score: float = 50.0
    summary: str = ""


class TechnicalSignals(TechnicalSnapshot):
    pass


class NewsEvent(BaseModel):
    id: str = ""
    event: str
    date: date
    sentiment: float = 0.0  # -1 .. 1
    potential_impact: Literal["positive", "negative", "neutral"] = "neutral"
    summary: str = ""
    source: str = ""
    url: str | None = None
    doc_type: str = "news"
    citations: list[Citation] = Field(default_factory=list)

    def model_post_init(self, __context: Any) -> None:
        if not self.id:
            self.id = stable_id(self.event, self.date, prefix="evt_")


class PeerRow(BaseModel):
    ticker: str
    name: str = ""
    market_cap: float | None = None
    revenue_growth: float | None = None
    eps_growth: float | None = None
    gross_margin: float | None = None
    operating_margin: float | None = None
    fcf_margin: float | None = None
    roic: float | None = None
    pe: float | None = None
    ps: float | None = None
    ev_ebitda: float | None = None
    debt_equity: float | None = None
    is_primary: bool = False


class PeerComparison(BaseModel):
    ticker: str
    as_of: date
    peers: list[str] = Field(default_factory=list)
    rows: list[PeerRow] = Field(default_factory=list)
    narrative: str = ""
    percentile_ranks: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    source: str = "computed"


class RiskItem(BaseModel):
    id: str = ""
    category: str
    risk: str
    severity: float = 0.5
    confidence: float = 0.5
    rationale: str = ""
    evidence: list[Citation] = Field(default_factory=list)
    direction: Literal["negative", "neutral", "positive"] = "negative"

    def model_post_init(self, __context: Any) -> None:
        if not self.id:
            self.id = stable_id(self.category, self.risk, prefix="risk_")


class ThesisPoint(BaseModel):
    claim: str
    evidence: list[Citation] = Field(default_factory=list)
    strength: float = 0.5


class Thesis(BaseModel):
    stance: Literal["bull", "bear"]
    headline: str = ""
    summary: str = ""
    points: list[ThesisPoint] = Field(default_factory=list)
    catalysts: list[str] = Field(default_factory=list)
    risks_to_thesis: list[str] = Field(default_factory=list)
    confidence: float = 0.5


class DebateCritique(BaseModel):
    strong_arguments: list[str] = Field(default_factory=list)
    weak_arguments: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    key_assumptions: list[str] = Field(default_factory=list)
    resolution: str = ""


class ConfidenceEstimate(BaseModel):
    area: str
    stance: str
    confidence: float
    rationale: str = ""


class JudgeScore(BaseModel):
    judge: str
    score: float = 0.0
    passed: bool = False
    weight: float = 0.0
    rationale: str = ""
    details: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        self.score = round(max(0.0, min(100.0, self.score)), 2)
        self.passed = self.score >= 70.0

    @property
    def normalized(self) -> float:
        return self.score / 100.0


class JudgeReport(BaseModel):
    scores: list[JudgeScore] = Field(default_factory=list)
    overall: float = 0.0
    passed: bool = False
    generated_at: str = Field(default_factory=iso_now)

    def get(self, name: str) -> JudgeScore | None:
        for score in self.scores:
            if score.judge == name:
                return score
        return None


class BacktestMetrics(BaseModel):
    horizon_months: int
    forward_return: float | None = None
    benchmark_return: float | None = None
    excess_return: float | None = None
    annualized_volatility: float | None = None
    max_drawdown: float | None = None
    sharpe: float | None = None
    directional_correct: bool | None = None
    start_price: float | None = None
    end_price: float | None = None
    start_date: date | None = None
    end_date: date | None = None


class MLPrediction(BaseModel):
    ticker: str
    as_of: date
    horizon: str = "3M"
    positive_return_probability: float = 0.5
    model: str = "logistic_regression"
    features: dict[str, float | None] = Field(default_factory=dict)
    trained_through: date | None = None
    is_placeholder: bool = False
    notes: str = ""


class EvaluationSummary(BaseModel):
    ticker: str
    as_of: date
    confidence: list[ConfidenceEstimate] = Field(default_factory=list)
    judges: JudgeReport = Field(default_factory=JudgeReport)
    backtests: list[BacktestMetrics] = Field(default_factory=list)
    calibration: dict[str, Any] = Field(default_factory=dict)
    temporal_audit: dict[str, Any] = Field(default_factory=dict)
    ml: MLPrediction | None = None


class ResearchTask(BaseModel):
    id: str
    name: str
    agent: str
    status: Literal["pending", "running", "complete", "failed", "skipped"] = "pending"
    started_at: str | None = None
    completed_at: str | None = None
    error: str | None = None


class ResearchPlan(BaseModel):
    ticker: str
    company_name: str = ""
    as_of: date
    objective: str = ""
    tasks: list[ResearchTask] = Field(default_factory=list)
    data_needs: list[str] = Field(default_factory=list)


class ReportSection(BaseModel):
    key: str
    title: str
    body: str
    citations: list[Citation] = Field(default_factory=list)


class AgentTrace(BaseModel):
    id: str = ""
    run_id: str = ""
    agent: str
    status: str = "complete"
    input_summary: str = ""
    output_summary: str = ""
    tool_calls: int = 0
    retrieval_calls: int = 0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    cost_usd: float = 0.0
    errors: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    started_at: str = Field(default_factory=iso_now)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        if not self.id:
            self.id = stable_id(self.run_id, self.agent, self.started_at, prefix="trc_")


class CostSummary(BaseModel):
    agents_executed: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    retrieval_calls: int = 0
    sources_retrieved: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    estimated_cost_usd: float = 0.0
    model: str = "offline"


class ResearchReport(BaseModel):
    run_id: str = ""
    ticker: str
    company_name: str = ""
    as_of: date
    generated_at: str = Field(default_factory=iso_now)
    rating: Literal["Buy", "Hold", "Sell"] = "Hold"
    stance: str = "neutral"
    confidence: float = 0.5
    executive_summary: str = ""
    sections: list[ReportSection] = Field(default_factory=list)
    fundamentals: FundamentalMetrics | None = None
    technical: TechnicalSignals | None = None
    peers: PeerComparison | None = None
    events: list[NewsEvent] = Field(default_factory=list)
    risks: list[RiskItem] = Field(default_factory=list)
    bull: Thesis | None = None
    bear: Thesis | None = None
    debate: DebateCritique | None = None
    claims: list[Claim] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    confidence_estimates: list[ConfidenceEstimate] = Field(default_factory=list)
    judges: JudgeReport = Field(default_factory=JudgeReport)
    evaluation: EvaluationSummary | None = None
    cost: CostSummary = Field(default_factory=CostSummary)
    plan: ResearchPlan | None = None
    traces: list[AgentTrace] = Field(default_factory=list)
    disclaimer: str = (
        "Research prototype for evaluation purposes only. Not investment advice."
    )
    metadata: dict[str, Any] = Field(default_factory=dict)


class ResearchRun(BaseModel):
    id: str
    ticker: str
    as_of: date
    status: Literal["queued", "running", "complete", "failed"] = "queued"
    variant: str = "full"
    created_at: str = Field(default_factory=iso_now)
    completed_at: str | None = None
    latency_ms: int = 0
    cost_usd: float = 0.0
    overall_score: float | None = None
    error: str | None = None
    report: ResearchReport | None = None


class BenchmarkTask(BaseModel):
    id: str
    ticker: str
    as_of: date
    horizons_months: list[int] = Field(default_factory=lambda: [3, 6, 12])
    ground_truth: dict[str, Any] = Field(default_factory=dict)
    case_number: int = 0


class BenchmarkCaseResult(BaseModel):
    task_id: str
    ticker: str
    as_of: date
    variant: str
    report: ResearchReport | None = None
    backtests: list[BacktestMetrics] = Field(default_factory=list)
    overall_score: float = 0.0
    confidence: float = 0.5
    directional_correct: bool | None = None
    latency_ms: int = 0
    cost_usd: float = 0.0
    error: str | None = None


class AblationRow(BaseModel):
    variant: str
    n_cases: int = 0
    factuality: float | None = None
    citation_accuracy: float | None = None
    completeness: float | None = None
    reasoning: float | None = None
    consistency: float | None = None
    overall: float | None = None
    directional_accuracy: float | None = None
    temporal_robustness: float | None = None
    avg_latency_ms: float | None = None
    avg_cost_usd: float | None = None
    error_rate: float | None = None
    notes: str = ""
