export interface Metric {
  name: string;
  value: number | null;
  unit: string;
  period?: string | null;
  formula?: string | null;
}

export interface Citation {
  id: string;
  chunk_id?: string;
  document_id?: string;
  source: string;
  title: string;
  doc_type: string;
  page?: number | null;
  section?: string | null;
  url?: string | null;
  published_at?: string | null;
  quote: string;
  source_quality: number;
  relevance: number;
  entailment?: boolean | null;
  entailment_score?: number | null;
  label?: string;
}

export interface Claim {
  id: string;
  text: string;
  claim_type: string;
  metric?: string | null;
  value?: number | null;
  unit?: string | null;
  verified?: boolean | null;
  verification_note?: string | null;
  confidence: number;
  citations: Citation[];
}

export interface FundamentalMetrics {
  ticker: string;
  as_of: string;
  metrics: Metric[];
  growth: Record<string, number | null>;
  period_end?: string | null;
  price?: number | null;
  market_cap?: number | null;
  shares_outstanding?: number | null;
  source: string;
}

export interface Technical {
  ticker: string;
  as_of: string;
  price: number | null;
  indicators: Record<string, number | null>;
  signals: Record<string, string>;
  trend: string;
  momentum: string;
  volatility: string;
  volume_trend: string;
  support?: number | null;
  resistance?: number | null;
  score: number;
  summary: string;
}

export interface PeerRow {
  ticker: string;
  name: string;
  market_cap?: number | null;
  revenue_growth?: number | null;
  eps_growth?: number | null;
  gross_margin?: number | null;
  operating_margin?: number | null;
  fcf_margin?: number | null;
  roic?: number | null;
  pe?: number | null;
  ps?: number | null;
  ev_ebitda?: number | null;
  debt_equity?: number | null;
  is_primary: boolean;
}

export interface PeerComparison {
  ticker: string;
  as_of: string;
  peers: string[];
  rows: PeerRow[];
  narrative: string;
  percentile_ranks: Record<string, Record<string, number | null>>;
}

export interface NewsEvent {
  id: string;
  event: string;
  date: string;
  sentiment: number;
  potential_impact: "positive" | "negative" | "neutral";
  summary: string;
  source: string;
  url?: string | null;
  citations: Citation[];
}

export interface RiskItem {
  id: string;
  category: string;
  risk: string;
  severity: number;
  confidence: number;
  rationale: string;
  direction: string;
  evidence: Citation[];
}

export interface ThesisPoint {
  claim: string;
  evidence: Citation[];
  strength: number;
}

export interface Thesis {
  stance: "bull" | "bear";
  headline: string;
  summary: string;
  points: ThesisPoint[];
  catalysts: string[];
  risks_to_thesis: string[];
  confidence: number;
}

export interface Debate {
  strong_arguments: string[];
  weak_arguments: string[];
  unsupported_claims: string[];
  contradictions: string[];
  missing_information: string[];
  key_assumptions: string[];
  resolution: string;
}

export interface JudgeScore {
  judge: string;
  score: number;
  passed: boolean;
  weight: number;
  rationale: string;
  details: Record<string, unknown>;
  metrics: Record<string, number>;
}

export interface JudgeReport {
  scores: JudgeScore[];
  overall: number;
  passed: boolean;
}

export interface Backtest {
  horizon_months: number;
  forward_return?: number | null;
  benchmark_return?: number | null;
  excess_return?: number | null;
  annualized_volatility?: number | null;
  max_drawdown?: number | null;
  sharpe?: number | null;
  directional_correct?: boolean | null;
  start_price?: number | null;
  end_price?: number | null;
}

export interface MLPrediction {
  ticker: string;
  as_of: string;
  horizon: string;
  positive_return_probability: number;
  model: string;
  features: Record<string, number | null>;
  trained_through?: string | null;
  is_placeholder?: boolean;
  notes: string;
}

export interface Evaluation {
  ticker: string;
  as_of: string;
  confidence: ConfidenceEstimate[];
  judges: JudgeReport;
  backtests: Backtest[];
  calibration: Record<string, unknown>;
  temporal_audit: Record<string, any>;
  ml?: MLPrediction | null;
}

export interface ConfidenceEstimate {
  area: string;
  stance: string;
  confidence: number;
  rationale: string;
}

export interface Section {
  key: string;
  title: string;
  body: string;
  citations: Citation[];
}

export interface Trace {
  id: string;
  agent: string;
  status: string;
  latency_ms: number;
  input_tokens: number;
  output_tokens: number;
  cost_usd: number;
  tool_calls: number;
  retrieval_calls: number;
  llm_calls: number;
  input_summary: string;
  output_summary: string;
  errors: string[];
  sources: string[];
  metadata: Record<string, any>;
  started_at: string;
}

export interface CostSummary {
  agents_executed: number;
  llm_calls: number;
  tool_calls: number;
  retrieval_calls: number;
  sources_retrieved: number;
  input_tokens: number;
  output_tokens: number;
  latency_ms: number;
  estimated_cost_usd: number;
  model: string;
}

export interface Report {
  run_id: string;
  ticker: string;
  company_name: string;
  as_of: string;
  generated_at: string;
  rating: "Buy" | "Hold" | "Sell";
  stance: string;
  confidence: number;
  executive_summary: string;
  sections: Section[];
  fundamentals?: FundamentalMetrics | null;
  technical?: Technical | null;
  peers?: PeerComparison | null;
  events: NewsEvent[];
  risks: RiskItem[];
  bull?: Thesis | null;
  bear?: Thesis | null;
  debate?: Debate | null;
  claims: Claim[];
  citations: Citation[];
  confidence_estimates: ConfidenceEstimate[];
  judges: JudgeReport;
  evaluation?: Evaluation | null;
  cost: CostSummary;
  traces: Trace[];
  metadata: Record<string, any>;
  disclaimer: string;
}

export interface RunSummary {
  id: string;
  ticker: string;
  as_of: string;
  status: string;
  variant: string;
  created_at: string;
  latency_ms: number;
  cost_usd: number;
  overall_score?: number | null;
  error?: string | null;
}

export interface Health {
  status: string;
  app: string;
  version: string;
  data_source: string;
  llm_mode: string;
  llm_model: string;
  ml_mode?: string;
  variants: Record<string, { label: string; mode: string }>;
}

export interface AblationRow {
  variant: string;
  n_cases: number;
  factuality?: number | null;
  citation_accuracy?: number | null;
  completeness?: number | null;
  reasoning?: number | null;
  consistency?: number | null;
  overall?: number | null;
  directional_accuracy?: number | null;
  temporal_robustness?: number | null;
  avg_latency_ms?: number | null;
  avg_cost_usd?: number | null;
  error_rate?: number | null;
  notes: string;
}

export interface PricePoint {
  date: string;
  close: number;
  volume: number;
}
