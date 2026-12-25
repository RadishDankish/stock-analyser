import { useEffect, useState } from "react";
import { api } from "../api";
import type { Health } from "../types";
import { Card, Spinner, Stat, cx, pct, num } from "./ui";

export function BenchmarkView({ health }: { health: Health | null }) {
  const [tasks, setTasks] = useState<any[]>([]);
  const [results, setResults] = useState<any[]>([]);
  const [summary, setSummary] = useState<any | null>(null);
  const [limit, setLimit] = useState(5);
  const [variant, setVariant] = useState("full");
  const [loading, setLoading] = useState(false);
  const [jobId, setJobId] = useState<string | null>(null);
  const [job, setJob] = useState<any | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = async () => {
    try {
      const [taskResponse, resultResponse] = await Promise.all([
        api.benchmarkTasks(30),
        api.benchmarkResults(),
      ]);
      setTasks(taskResponse.tasks ?? []);
      setResults(resultResponse.results ?? []);
    } catch (err) {
      setError(String(err));
    }
  };

  useEffect(() => {
    refresh();
    api
      .benchmarkLatest()
      .then((data) => setSummary(data))
      .catch(() => {
        /* no saved result yet */
      });
  }, []);

  useEffect(() => {
    if (!jobId) return;
    let cancelled = false;
    const tick = async () => {
      try {
        const response = await api.job(jobId);
        if (cancelled) return;
        setJob(response);
        if (response.status === "complete") {
          setSummary(response.result);
          setLoading(false);
          setJobId(null);
          refresh();
        } else if (response.status === "failed") {
          setError(response.error ?? "Benchmark failed");
          setLoading(false);
          setJobId(null);
        }
      } catch (err) {
        if (!cancelled) setError(String(err));
      }
    };
    const interval = setInterval(tick, 2000);
    tick();
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, [jobId]);

  const build = async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await api.buildTasks(limit);
      setTasks(response.tasks ?? []);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  };

  const run = async () => {
    setLoading(true);
    setError(null);
    setSummary(null);
    try {
      const response = await api.runBenchmark({ variant, limit, background: true });
      setJobId(response.job_id);
    } catch (err) {
      setError(String(err));
      setLoading(false);
    }
  };

  return (
    <div className="space-y-4">
      <Card title="StockAgentBench" eyebrow="Historical, point-in-time evaluation">
        <div className="flex flex-wrap items-end gap-3">
          <label className="text-[10px] uppercase tracking-wider text-slate-500">
            Cases
            <input
              type="number"
              min={1}
              max={50}
              value={limit}
              onChange={(event) => setLimit(Number(event.target.value))}
              className="mt-1 block w-24 rounded-md border border-slate-700 bg-terminal-950 px-2 py-1.5 font-mono text-sm text-slate-200 outline-none focus:border-emerald-500"
            />
          </label>
          <label className="text-[10px] uppercase tracking-wider text-slate-500">
            Variant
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
            onClick={build}
            disabled={loading}
            className="rounded-md border border-slate-700 px-3 py-1.5 text-xs text-slate-300 hover:border-slate-500 hover:text-slate-100 disabled:opacity-50"
          >
            Build tasks
          </button>
          <button
            onClick={run}
            disabled={loading}
            className="rounded-md bg-emerald-500/15 px-4 py-1.5 text-xs font-medium text-emerald-300 ring-1 ring-emerald-500/40 hover:bg-emerald-500/25 disabled:opacity-50"
          >
            Run benchmark
          </button>
          {loading && <Spinner label={job?.status === "running" ? "Running cases…" : "Starting…"} />}
        </div>
        {error && <div className="mt-3 rounded border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">{error}</div>}
        <p className="mt-3 text-[11px] leading-relaxed text-slate-500">
          Each case runs the full research pipeline at a historical date and measures forward returns, judge scores,
          latency and cost. Ground truth is computed only after the analysis date and never enters the prompt.
        </p>
      </Card>

      {summary && (
        <>
          <div className="grid grid-cols-2 gap-2 md:grid-cols-4 xl:grid-cols-8">
            <Stat label="Cases" value={summary.n_cases} sub={`${summary.n_completed} completed`} />
            <Stat label="Factuality" value={num(summary.factuality, 1)} />
            <Stat label="Citation" value={num(summary.citation_accuracy, 1)} />
            <Stat label="Completeness" value={num(summary.completeness, 1)} />
            <Stat label="Reasoning" value={num(summary.reasoning, 1)} />
            <Stat label="Overall" value={num(summary.overall, 1)} />
            <Stat label="Directional" value={pct(summary.directional_accuracy, 1)} sub={`${summary.n_directional ?? 0} calls`} />
            <Stat label="Avg latency" value={`${((summary.avg_latency_ms ?? 0) / 1000).toFixed(1)}s`} />
          </div>
          <Card title="Backtest Summary" eyebrow="Aggregate across cases">
            <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
              <Stat label="Mean forward return" value={pct(summary.backtest_summary?.mean_forward_return, 1, true)} />
              <Stat label="Mean excess return" value={pct(summary.backtest_summary?.mean_excess_return, 1, true)} />
              <Stat label="Worst drawdown" value={pct(summary.backtest_summary?.worst_drawdown, 1)} />
              <Stat label="Directional accuracy" value={pct(summary.backtest_summary?.directional_accuracy, 1)} />
            </div>
          </Card>
        </>
      )}

      <div className="grid gap-4 xl:grid-cols-2">
        <Card title="Benchmark Tasks" eyebrow={`${tasks.length} tasks`}>
          <div className="max-h-[420px] overflow-auto rounded-lg border border-slate-800">
            <table className="w-full text-xs">
              <thead className="sticky top-0 bg-terminal-950/90 text-[10px] uppercase tracking-wider text-slate-500">
                <tr>
                  <th className="px-2 py-2 text-left font-medium">#</th>
                  <th className="px-2 py-2 text-left font-medium">Ticker</th>
                  <th className="px-2 py-2 text-left font-medium">Date</th>
                  <th className="px-2 py-2 text-right font-medium">3M</th>
                  <th className="px-2 py-2 text-right font-medium">6M</th>
                  <th className="px-2 py-2 text-right font-medium">12M</th>
                </tr>
              </thead>
              <tbody>
                {tasks.map((task) => {
                  const horizons = task.ground_truth?.horizons ?? [];
                  const byMonth = (month: number) => horizons.find((item: any) => item.horizon_months === month)?.forward_return;
                  return (
                    <tr key={task.id} className="border-t border-slate-800/60">
                      <td className="px-2 py-1.5 font-mono text-slate-600">{task.case_number}</td>
                      <td className="px-2 py-1.5 font-mono text-slate-300">{task.ticker}</td>
                      <td className="px-2 py-1.5 font-mono text-slate-500">{task.as_of}</td>
                      <td className="px-2 py-1.5 text-right font-mono text-slate-400">{pct(byMonth(3), 1, true)}</td>
                      <td className="px-2 py-1.5 text-right font-mono text-slate-400">{pct(byMonth(6), 1, true)}</td>
                      <td className="px-2 py-1.5 text-right font-mono text-slate-400">{pct(byMonth(12), 1, true)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Card>

        <Card title="Stored Results" eyebrow={`${results.length} cases`}>
          <div className="max-h-[420px] overflow-auto rounded-lg border border-slate-800">
            <table className="w-full text-xs">
              <thead className="sticky top-0 bg-terminal-950/90 text-[10px] uppercase tracking-wider text-slate-500">
                <tr>
                  <th className="px-2 py-2 text-left font-medium">Variant</th>
                  <th className="px-2 py-2 text-left font-medium">Task</th>
                  <th className="px-2 py-2 text-right font-medium">Score</th>
                  <th className="px-2 py-2 text-right font-medium">Conf.</th>
                  <th className="px-2 py-2 text-right font-medium">Direction</th>
                </tr>
              </thead>
              <tbody>
                {results.slice(0, 80).map((row) => (
                  <tr key={row.id} className="border-t border-slate-800/60">
                    <td className="px-2 py-1.5 text-slate-400">{row.variant}</td>
                    <td className="px-2 py-1.5 font-mono text-[10px] text-slate-500">{row.task_id}</td>
                    <td className="px-2 py-1.5 text-right font-mono text-slate-300">{num(row.overall_score, 1)}</td>
                    <td className="px-2 py-1.5 text-right font-mono text-slate-500">{pct(row.confidence, 0)}</td>
                    <td className={cx("px-2 py-1.5 text-right font-mono text-[10px]", row.directional_correct === 1 ? "text-emerald-400" : row.directional_correct === 0 ? "text-rose-400" : "text-slate-600")}>
                      {row.directional_correct === 1 ? "correct" : row.directional_correct === 0 ? "miss" : "n/a"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </div>
    </div>
  );
}
