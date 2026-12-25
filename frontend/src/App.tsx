import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import type { Health, PricePoint, Report, RunSummary } from "./types";
import { ResearchView } from "./components/ResearchView";
import { BenchmarkView } from "./components/BenchmarkView";
import { AblationView } from "./components/AblationView";
import { AboutView } from "./components/AboutView";
import { DataView } from "./components/DataView";
import { RunsTable } from "./components/RunsTable";
import { Card, Spinner, cx, verdictClasses } from "./components/ui";

type View = "research" | "benchmark" | "ablation" | "data" | "about";

const EXAMPLES = ["NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "AMD", "META", "TSLA"];

function today(): string {
  return new Date().toISOString().slice(0, 10);
}

export default function App() {
  const [view, setView] = useState<View>("research");
  const [health, setHealth] = useState<Health | null>(null);
  const [ticker, setTicker] = useState(() => localStorage.getItem("eq.ticker") ?? "NVDA");
  const [asOf, setAsOf] = useState(() => localStorage.getItem("eq.asOf") ?? today());
  const [variant, setVariant] = useState(() => localStorage.getItem("eq.variant") ?? "full");
  const [report, setReport] = useState<Report | null>(null);
  const [prices, setPrices] = useState<PricePoint[]>([]);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadingStage, setLoadingStage] = useState("");
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const refreshRuns = useCallback(async () => {
    try {
      const response = await api.runs(20);
      setRuns(response.runs ?? []);
    } catch {
      /* non-fatal */
    }
  }, []);

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null));
    refreshRuns();
  }, [refreshRuns]);

  useEffect(() => {
    localStorage.setItem("eq.ticker", ticker);
    localStorage.setItem("eq.asOf", asOf);
    localStorage.setItem("eq.variant", variant);
  }, [ticker, asOf, variant]);

  useEffect(() => {
    if (!loading) {
      setElapsed(0);
      return;
    }
    const start = Date.now();
    const interval = setInterval(() => setElapsed(Math.floor((Date.now() - start) / 1000)), 1000);
    return () => clearInterval(interval);
  }, [loading]);

  const loadPrices = async (nextReport: Report) => {
    try {
      const response = await api.prices(nextReport.ticker, nextReport.as_of, 500);
      setPrices(response.prices ?? []);
    } catch {
      setPrices([]);
    }
  };

  const runResearch = async (overrideTicker?: string) => {
    const nextTicker = (overrideTicker ?? ticker).toUpperCase().trim();
    if (!nextTicker) return;
    setTicker(nextTicker);
    setView("research");
    setLoading(true);
    setError(null);
    setReport(null);
    setPrices([]);
    setLoadingStage("Planner and data ingestion");
    const stages = [
      [2500, "Fundamental and technical analysis"],
      [5000, "News, peers and risk"],
      [8000, "Bull / bear debate"],
      [11000, "Synthesis and verification"],
      [14000, "Judges and evaluation"],
    ] as const;
    const timers = stages.map(([ms, label]) => window.setTimeout(() => setLoadingStage(label), ms));
    try {
      const response = await api.research({
        ticker: nextTicker,
        as_of: asOf || null,
        variant,
        include_evaluation: true,
      });
      const nextReport = response.report as Report;
      setReport(nextReport);
      setActiveRunId(nextReport.run_id);
      await loadPrices(nextReport);
      await refreshRuns();
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      timers.forEach((timer) => clearTimeout(timer));
      setLoading(false);
      setLoadingStage("");
    }
  };

  const loadRun = async (id: string) => {
    setActiveRunId(id);
    setLoading(true);
    setError(null);
    try {
      const run = await api.run(id);
      if (run.report) {
        setReport(run.report as Report);
        setTicker(run.ticker);
        setAsOf(run.as_of);
        await loadPrices(run.report as Report);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-terminal-950 text-slate-200">
      <div className="pointer-events-none fixed inset-0 bg-[radial-gradient(circle_at_20%_0%,rgba(16,185,129,0.06),transparent_35%),radial-gradient(circle_at_80%_10%,rgba(56,189,248,0.04),transparent_30%)]" />
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-terminal-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center gap-4 px-4 py-3">
          <button onClick={() => setView("research")} className="flex items-center gap-2 text-left">
            <span className="grid h-8 w-8 place-items-center rounded-md border border-emerald-500/40 bg-emerald-500/10 font-mono text-xs font-bold text-emerald-300">
              EQ
            </span>
            <span>
              <span className="block text-sm font-semibold tracking-tight text-slate-100">Equity Research Terminal</span>
              <span className="block text-[10px] uppercase tracking-[0.18em] text-slate-500">
                Multi-agent · Evidence · Evaluation
              </span>
            </span>
          </button>

          <nav className="ml-auto flex items-center gap-1 rounded-lg border border-slate-800 bg-terminal-900/70 p-1">
            {(
              [
                ["research", "Research"],
                ["benchmark", "Benchmark"],
                ["ablation", "Ablation"],
                ["data", "Data"],
                ["about", "About"],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                onClick={() => setView(key)}
                className={cx(
                  "rounded-md px-3 py-1.5 text-xs font-medium transition",
                  view === key ? "bg-slate-800 text-slate-100" : "text-slate-500 hover:text-slate-300",
                )}
              >
                {label}
              </button>
            ))}
          </nav>

          <div className="flex items-center gap-2 text-[10px] uppercase tracking-wider">
            <span className="rounded-full border border-slate-700 bg-slate-800/50 px-2 py-1 text-slate-400">
              {health?.data_source ?? "…"} data
            </span>
            <span
              className={cx(
                "rounded-full border px-2 py-1",
                health?.llm_mode === "live"
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                  : "border-amber-500/30 bg-amber-500/10 text-amber-300",
              )}
            >
              {health?.llm_mode === "live" ? health.llm_model : "offline"}
            </span>
            <span className="rounded-full border border-slate-700 bg-slate-800/50 px-2 py-1 text-slate-500">
              ML {health?.ml_mode ?? "placeholder"}
            </span>
          </div>
        </div>

        {view === "research" && (
          <div className="border-t border-slate-800/60 bg-terminal-900/50">
            <div className="mx-auto flex max-w-[1600px] flex-wrap items-end gap-3 px-4 py-2.5">
              <label className="text-[10px] uppercase tracking-wider text-slate-500">
                Ticker
                <input
                  value={ticker}
                  onChange={(event) => setTicker(event.target.value.toUpperCase())}
                  onKeyDown={(event) => event.key === "Enter" && runResearch()}
                  placeholder="NVDA"
                  className="mt-1 block w-28 rounded-md border border-slate-700 bg-terminal-950 px-2 py-1.5 font-mono text-sm font-semibold tracking-wider text-slate-100 outline-none focus:border-emerald-500"
                />
              </label>
              <label className="text-[10px] uppercase tracking-wider text-slate-500">
                Analysis date
                <input
                  type="date"
                  value={asOf}
                  max={today()}
                  onChange={(event) => setAsOf(event.target.value)}
                  className="mt-1 block rounded-md border border-slate-700 bg-terminal-950 px-2 py-1.5 font-mono text-sm text-slate-200 outline-none focus:border-emerald-500"
                />
              </label>
              <label className="text-[10px] uppercase tracking-wider text-slate-500">
                Architecture
                <select
                  value={variant}
                  onChange={(event) => setVariant(event.target.value)}
                  className="mt-1 block rounded-md border border-slate-700 bg-terminal-950 px-2 py-1.5 text-sm text-slate-200 outline-none focus:border-emerald-500"
                >
                  {Object.entries(health?.variants ?? { full: { label: "Full system" } }).map(([key, value]) => (
                    <option key={key} value={key}>
                      {value.label ?? key}
                    </option>
                  ))}
                </select>
              </label>
              <button
                onClick={() => runResearch()}
                disabled={loading}
                className="rounded-md bg-emerald-500/15 px-5 py-2 text-xs font-semibold text-emerald-300 ring-1 ring-emerald-500/40 transition hover:bg-emerald-500/25 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {loading ? "Running…" : "Run research"}
              </button>
              {loading && (
                <div className="flex items-center gap-3 pb-0.5">
                  <Spinner label={`${loadingStage} · ${elapsed}s`} />
                  <span className="text-[10px] text-slate-600">
                    {variant === "full" ? "13 agents · judges · backtest · ML" : variant}
                  </span>
                </div>
              )}
              {error && <span className="pb-1 text-[11px] text-rose-400">{error}</span>}
            </div>
          </div>
        )}
      </header>

      <main className="relative mx-auto max-w-[1600px] px-4 py-5">
        {view === "research" && (
          <>
            {report ? (
              <ResearchView report={report} prices={prices} />
            ) : (
              <Landing ticker={ticker} onExample={(example) => runResearch(example)} />
            )}

            <div className="mt-6">
              <Card title="Research History" eyebrow={`${runs.length} runs`}>
                <RunsTable runs={runs} activeId={activeRunId} onSelect={loadRun} />
              </Card>
            </div>
          </>
        )}
        {view === "benchmark" && <BenchmarkView health={health} />}
        {view === "ablation" && <AblationView />}
        {view === "data" && <DataView />}
        {view === "about" && <AboutView />}
      </main>

      <footer className="relative border-t border-slate-800/70 px-4 py-5">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-2 text-[10px] text-slate-600">
          <span>Research prototype for evaluation purposes only. Not investment advice.</span>
          <span className="font-mono">{health?.version ? `v${health.version}` : ""} · point-in-time data · reproducible by default</span>
        </div>
      </footer>
    </div>
  );
}

function Landing({ ticker, onExample }: { ticker: string; onExample: (value: string) => void }) {
  return (
    <div className="grid gap-4 xl:grid-cols-[1.35fr_1fr]">
      <div className="rounded-xl border border-slate-800/80 bg-gradient-to-br from-terminal-850 via-terminal-900 to-terminal-950 p-8 shadow-glow">
        <div className="text-[10px] uppercase tracking-[0.3em] text-emerald-400">Autonomous Equity Research</div>
        <h1 className="mt-3 max-w-2xl text-3xl font-semibold leading-tight tracking-tight text-slate-50 sm:text-4xl">
          Evidence-grounded analysis, with the evaluation to prove it.
        </h1>
        <p className="mt-4 max-w-2xl text-sm leading-relaxed text-slate-400">
          Specialized agents compute fundamentals, technicals, peer valuation, news and risk; bull and bear analysts
          argue from the same evidence; a debate agent preserves disagreements; and independent judges measure
          factuality, citations, reasoning and completeness.
        </p>
        <div className="mt-6 flex flex-wrap gap-2">
          {EXAMPLES.map((example) => (
            <button
              key={example}
              onClick={() => onExample(example)}
              className={cx(
                "rounded-md border px-3 py-1.5 font-mono text-xs transition",
                example === ticker
                  ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                  : "border-slate-700 bg-terminal-900/60 text-slate-400 hover:border-slate-500 hover:text-slate-200",
              )}
            >
              {example}
            </button>
          ))}
        </div>
        <div className="mt-8 grid gap-3 sm:grid-cols-3">
          {[
            ["13", "specialist agents", "Planner → synthesis → verification"],
            ["5", "automated judges", "Factuality, citation, reasoning, completeness, consistency"],
            ["0", "future information", "Point-in-time filters audited on every run"],
          ].map(([value, label, sub]) => (
            <div key={label} className="rounded-lg border border-slate-800 bg-terminal-950/50 p-3">
              <div className="font-mono text-2xl font-semibold text-slate-100">{value}</div>
              <div className="text-xs font-medium text-slate-300">{label}</div>
              <div className="mt-1 text-[10px] leading-relaxed text-slate-600">{sub}</div>
            </div>
          ))}
        </div>
      </div>
      <div className="space-y-4">
        <Card title="What you get" eyebrow="Report structure">
          <ul className="grid grid-cols-1 gap-2 text-xs text-slate-400 sm:grid-cols-2">
            {[
              "Executive summary + rating",
              "Company overview",
              "Fundamental analysis",
              "Valuation + peer table",
              "Technical signals",
              "News & material events",
              "Bull case with evidence",
              "Bear case with evidence",
              "Risk register",
              "Debate & critique",
              "Citation verification",
              "Judge scores",
              "Temporal audit",
              "3M / 6M / 12M backtests",
              "ML probability",
              "Cost & latency trace",
            ].map((item) => (
              <li key={item} className="flex items-center gap-2 rounded border border-slate-800/70 bg-terminal-850/40 px-2 py-1.5">
                <span className="h-1 w-1 rounded-full bg-emerald-400" />
                {item}
              </li>
            ))}
          </ul>
        </Card>
        <Card title="Evidence pipeline" eyebrow="Claim → source">
          <div className="space-y-2 text-[11px]">
            {[
              ["Claim", "Revenue grew 42% YoY", "text-slate-200"],
              ["Metric", "Revenue Growth YoY = 0.42", "text-emerald-300"],
              ["Document", "10-K / 10-Q", "text-sky-300"],
              ["Chunk", "Consolidated Statements of Operations", "text-slate-400"],
              ["Verification", "entailment 0.94 · verified", "text-emerald-300"],
            ].map(([label, value, color], index) => (
              <div key={label} className="flex items-center gap-2">
                <span className="w-20 shrink-0 text-[9px] uppercase tracking-wider text-slate-600">{label}</span>
                <span className={cx("flex-1 rounded border border-slate-800 bg-terminal-950/70 px-2 py-1.5", color)}>{value}</span>
              </div>
            ))}
          </div>
          <p className="mt-3 text-[10px] leading-relaxed text-slate-600">
            Every important factual statement is linked to a computed metric or a retrieved source chunk. Unsupported
            claims are flagged rather than silently trusted.
          </p>
        </Card>
      </div>
    </div>
  );
}
