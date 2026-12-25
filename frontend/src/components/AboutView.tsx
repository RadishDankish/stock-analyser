import { Card } from "./ui";

const FLOW = [
  "Planner",
  "Ingestion / RAG",
  "Fundamental",
  "Technical",
  "News",
  "Peer",
  "Risk",
  "Bull",
  "Bear",
  "Debate",
  "Synthesis",
  "Verification",
  "Judges",
  "Temporal + Backtest + ML",
];

export function AboutView() {
  return (
    <div className="space-y-4">
      <Card title="Autonomous Multi-Agent Equity Research & Evaluation" eyebrow="What this system does">
        <p className="text-sm leading-relaxed text-slate-300">
          Given a ticker and an analysis date, the system builds a structured equity research report from
          point-in-time data, computes every financial and technical metric deterministically, links claims to
          evidence, runs competing bull/bear theses, verifies citations, and scores the output with independent judges.
          It then measures what happened afterward without ever feeding future information back into the analysis.
        </p>
        <div className="mt-4 flex flex-wrap items-center gap-2">
          {FLOW.map((item, index) => (
            <div key={item} className="flex items-center gap-2">
              <span className="rounded-md border border-slate-700 bg-terminal-850 px-2.5 py-1 text-[11px] text-slate-300">{item}</span>
              {index < FLOW.length - 1 && <span className="text-slate-700">→</span>}
            </div>
          ))}
        </div>
      </Card>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Design Principles" eyebrow="Separation of concerns">
          <ul className="space-y-2 text-xs leading-relaxed text-slate-400">
            <li><span className="text-slate-200">Deterministic numbers first.</span> Python computes metrics and indicators; the LLM only interprets and writes prose. Every numeric claim carries a computed citation.</li>
            <li><span className="text-slate-200">Evidence, not vibes.</span> Textual claims retrieve point-in-time chunks from filings, transcripts and news. An NLI model (lexical fallback) checks each claim against its cited chunk and flags unsupported or contradicted claims.</li>
            <li><span className="text-slate-200">Preserve disagreement.</span> Fundamental, technical, valuation and risk agents can disagree. The debate agent records contradictions instead of forcing consensus.</li>
            <li><span className="text-slate-200">No look-ahead.</span> Financials are filtered by filing date, news and filings by publication date, and prices by the analysis date. A temporal audit verifies this on every run.</li>
            <li><span className="text-slate-200">Evaluate the evaluator.</span> Judges score factuality, citation quality, reasoning, completeness and consistency. Scores are automated, not ground truth; the verifier's own accuracy is measured on a labeled sample.</li>
          </ul>
        </Card>

        <Card title="Evaluation Layers" eyebrow="What is measured">
          <ul className="space-y-2 text-xs leading-relaxed text-slate-400">
            <li><span className="text-slate-200">Citation accuracy:</span> coverage, precision, recall, entailment and primary-source usage.</li>
            <li><span className="text-slate-200">Factuality:</span> numeric claims checked against computed metrics and cited evidence; future-dated data rejected.</li>
            <li><span className="text-slate-200">Reasoning:</span> does the stated conclusion follow from the metrics and agent stances?</li>
            <li><span className="text-slate-200">Completeness:</span> a fixed checklist of required sections and structured artefacts.</li>
            <li><span className="text-slate-200">Consistency:</span> rating coherence and explicit handling of disagreements.</li>
            <li><span className="text-slate-200">Temporal &amp; backtest:</span> 3M/6M/12M returns, excess return, drawdown, volatility, Sharpe and directional accuracy.</li>
            <li><span className="text-slate-200">Calibration:</span> ECE and Brier score across benchmark cases.</li>
            <li><span className="text-slate-200">ML:</span> a placeholder by default; the feature and walk-forward training pipeline is ready for a larger model trained on a GPU server.</li>
          </ul>
        </Card>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Data Sources" eyebrow="Synthetic by default">
          <p className="text-xs leading-relaxed text-slate-400">
            The default <span className="font-mono text-slate-200">synthetic</span> provider generates deterministic
            prices, quarterly statements, 10-K/10-Q filings, earnings transcripts and news. This makes benchmarks and
            tests reproducible and supplies multi-year history that free APIs do not expose. Set
            <span className="mx-1 rounded bg-slate-800 px-1 font-mono text-[11px] text-slate-200">EQUITY_DATA_SOURCE=live</span>
            to use yfinance market data and SEC EDGAR filings, with automatic fallback. Live reports are labelled
            <span className="mx-1 font-mono text-slate-200">yfinance</span>; synthetic reports are labelled
            <span className="mx-1 font-mono text-slate-200">synthetic</span>.
          </p>
          <p className="mt-2 text-[11px] leading-relaxed text-slate-400">
            The <span className="text-slate-200">Data</span> tab downloads free public data
            (Yahoo/Stooq prices, SEC fundamentals and filings, Google News RSS, FRED macro) into
            <span className="mx-1 font-mono text-slate-200">data/downloads/&lt;TICKER&gt;/</span>. Set
            <span className="mx-1 rounded bg-slate-800 px-1 font-mono text-[11px] text-slate-200">EQUITY_DATA_SOURCE=local</span>
            to analyze the bundle offline. Local mode is strict and never mixes synthetic fixtures.
          </p>
          <p className="mt-2 text-[11px] leading-relaxed text-slate-500">
            Do not present synthetic benchmark results as real-market performance. The evaluation harness is real; the
            fixture data is not.
          </p>
        </Card>
        <Card title="Honest Limitations" eyebrow="Read before citing results">
          <ul className="space-y-2 text-xs leading-relaxed text-slate-400">
            <li>Citation checks use an NLI model whose accuracy is measured against labels drafted by Claude, not yet human-reviewed; the judges themselves are rule-based.</li>
            <li>News sentiment is FinBERT on headlines only (lexical without the model); it can miss context and second-order effects.</li>
            <li>ML prediction is a <span className="text-slate-200">placeholder</span> until a model is trained explicitly. The feature pipeline, walk-forward splitter and evaluation harness are implemented; no model is trained automatically. A larger model can be trained on a GPU server and loaded from a checkpoint.</li>
            <li>Backtests are single-name, fixed-horizon measurements, not a tradable portfolio simulation.</li>
            <li>LLM call counts and cost are tracked, but live hosted-model results depend on the configured provider.</li>
          </ul>
        </Card>
      </div>

      <Card title="Run Locally" eyebrow="Reproduce">
        <pre className="overflow-x-auto rounded-lg border border-slate-800 bg-terminal-950 p-3 font-mono text-[11px] leading-relaxed text-slate-300">{`# backend
pip install -r requirements.txt
python -m api.main                     # http://127.0.0.1:8000/docs

# frontend
cd frontend
npm install
npm run dev                            # http://127.0.0.1:5173

# CLI research
python scripts/run_research.py NVDA --as-of 2024-06-30 --variant full

# benchmark + ablation
python scripts/build_benchmark.py --limit 10
python scripts/run_ablation.py --limit 3

# MCP server
python -m mcp_server.stock_server`}</pre>
      </Card>
    </div>
  );
}
