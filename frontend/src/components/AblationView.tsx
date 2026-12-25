import { useEffect, useState } from "react";
import { api } from "../api";
import { Card, Spinner, cx, num, pct } from "./ui";

export function AblationView() {
  const [limit, setLimit] = useState(3);
  const [result, setResult] = useState<any | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [job, setJob] = useState<any | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [calVariant, setCalVariant] = useState("full");

  useEffect(() => {
    api
      .ablationLatest()
      .then((data) => {
        setResult(data);
        const variants = Object.keys(data?.calibration ?? {});
        if (variants.length && !variants.includes("full")) setCalVariant(variants[0]);
      })
      .catch(() => {
        /* no saved run yet */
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
          setResult(response.result);
          setLoading(false);
          setJobId(null);
        } else if (response.status === "failed") {
          setError(response.error ?? "Ablation failed");
          setLoading(false);
          setJobId(null);
        }
      } catch (err) {
        if (!cancelled) setError(String(err));
      }
    };
    const interval = setInterval(tick, 2500);
    tick();
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, [jobId]);

  const run = async () => {
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const response = await api.runAblation({ limit, background: true });
      setJobId(response.job_id);
    } catch (err) {
      setError(String(err));
      setLoading(false);
    }
  };

  const rows = result?.rows ?? [];
  const maxScore = Math.max(...rows.map((row: any) => row.overall ?? 0), 1);

  return (
    <div className="space-y-4">
      <Card title="Ablation Study" eyebrow="Architecture comparison">
        <div className="flex flex-wrap items-end gap-3">
          <label className="text-[10px] uppercase tracking-wider text-slate-500">
            Cases per variant
            <input
              type="number"
              min={1}
              max={20}
              value={limit}
              onChange={(event) => setLimit(Number(event.target.value))}
              className="mt-1 block w-24 rounded-md border border-slate-700 bg-terminal-950 px-2 py-1.5 font-mono text-sm text-slate-200 outline-none focus:border-emerald-500"
            />
          </label>
          <button
            onClick={run}
            disabled={loading}
            className="rounded-md bg-emerald-500/15 px-4 py-1.5 text-xs font-medium text-emerald-300 ring-1 ring-emerald-500/40 hover:bg-emerald-500/25 disabled:opacity-50"
          >
            Run ablation
          </button>
          {loading && <Spinner label={job?.status === "running" ? "Running variants…" : "Starting…"} />}
        </div>
        <p className="mt-3 text-[11px] leading-relaxed text-slate-500">
          Compares single-analyst, RAG, multi-agent, verification-enhanced and full configurations on the same
          point-in-time cases. Each variant is scored by the same judges and evaluated on the same forward returns.
          Runtime scales with cases × variants; start with 2–3 cases.
        </p>
        {error && <div className="mt-3 rounded border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">{error}</div>}
      </Card>

      {result && (
        <>
          <Card title="Overall Score by Architecture" eyebrow={`${result.n_tasks} benchmark tasks`}>
            <div className="space-y-3">
              {rows.map((row: any) => (
                <div key={row.variant}>
                  <div className="mb-1 flex items-center justify-between text-[11px]">
                    <span className="text-slate-300">{row.notes || row.variant}</span>
                    <span className="font-mono text-slate-400">{num(row.overall, 1)}</span>
                  </div>
                  <div className="h-2 overflow-hidden rounded bg-slate-800">
                    <div
                      className={cx(
                        "h-full rounded",
                        row.variant === "full" ? "bg-emerald-400" : row.variant === "llm" ? "bg-slate-500" : "bg-sky-400",
                      )}
                      style={{ width: `${((row.overall ?? 0) / maxScore) * 100}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </Card>

          <Card title="Ablation Results" eyebrow="Judge scores, cost and latency">
            <div className="overflow-x-auto rounded-lg border border-slate-800">
              <table className="w-full min-w-[880px] text-xs">
                <thead className="bg-terminal-950/80 text-[10px] uppercase tracking-wider text-slate-500">
                  <tr>
                    <th className="px-2 py-2 text-left font-medium">System</th>
                    <th className="px-2 py-2 text-right font-medium">Factuality</th>
                    <th className="px-2 py-2 text-right font-medium">Citation</th>
                    <th className="px-2 py-2 text-right font-medium">Complete</th>
                    <th className="px-2 py-2 text-right font-medium">Reasoning</th>
                    <th className="px-2 py-2 text-right font-medium">Overall</th>
                    <th className="px-2 py-2 text-right font-medium">Directional</th>
                    <th className="px-2 py-2 text-right font-medium">Latency</th>
                    <th className="px-2 py-2 text-right font-medium">Cost</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((row: any) => (
                    <tr key={row.variant} className={cx("border-t border-slate-800/60", row.variant === "full" && "bg-emerald-500/5")}>
                      <td className="px-2 py-2 text-slate-300">
                        <div className="font-medium">{row.notes || row.variant}</div>
                        <div className="font-mono text-[9px] text-slate-600">{row.variant} · {row.n_cases} cases</div>
                      </td>
                      <td className="px-2 py-2 text-right font-mono text-slate-300">{num(row.factuality, 1)}</td>
                      <td className="px-2 py-2 text-right font-mono text-slate-300">{num(row.citation_accuracy, 1)}</td>
                      <td className="px-2 py-2 text-right font-mono text-slate-300">{num(row.completeness, 1)}</td>
                      <td className="px-2 py-2 text-right font-mono text-slate-300">{num(row.reasoning, 1)}</td>
                      <td className="px-2 py-2 text-right font-mono font-semibold text-slate-100">{num(row.overall, 1)}</td>
                      <td className="px-2 py-2 text-right font-mono text-slate-400">{pct(row.directional_accuracy, 1)}</td>
                      <td className="px-2 py-2 text-right font-mono text-slate-500">{num((row.avg_latency_ms ?? 0) / 1000, 1)}s</td>
                      <td className="px-2 py-2 text-right font-mono text-slate-500">${num(row.avg_cost_usd, 4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          <Card
            title="Calibration & Reliability"
            eyebrow="Confidence vs directional accuracy"
            action={
              <select
                value={calVariant}
                onChange={(event) => setCalVariant(event.target.value)}
                className="rounded border border-slate-700 bg-terminal-950 px-2 py-1 text-[10px] text-slate-300 outline-none"
              >
                {Object.keys(result.calibration ?? {}).map((variant) => (
                  <option key={variant} value={variant}>
                    {variant}
                  </option>
                ))}
              </select>
            }
          >
            <div className="grid gap-4 xl:grid-cols-[1fr_1.4fr]">
              <div className="space-y-2">
                {Object.entries(result.calibration ?? {}).map(([variant, calibration]: [string, any]) => (
                  <button
                    key={variant}
                    onClick={() => setCalVariant(variant)}
                    className={cx(
                      "w-full rounded-lg border p-3 text-left transition",
                      calVariant === variant
                        ? "border-emerald-500/40 bg-emerald-500/5"
                        : "border-slate-800 bg-terminal-850/40 hover:border-slate-700",
                    )}
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-[11px] font-medium text-slate-300">{variant}</span>
                      <span className="font-mono text-[10px] text-slate-500">n={calibration.n ?? 0}</span>
                    </div>
                    <div className="mt-1 flex items-baseline gap-3">
                      <span className="font-mono text-lg font-semibold text-slate-100">
                        {calibration.ece == null ? "n/a" : calibration.ece.toFixed(3)}
                      </span>
                      <span className="text-[9px] uppercase tracking-wider text-slate-600">ECE</span>
                      <span className="ml-auto font-mono text-[10px] text-slate-500">
                        Brier {calibration.brier == null ? "n/a" : calibration.brier.toFixed(3)}
                      </span>
                    </div>
                  </button>
                ))}
              </div>
              <div>
                {(() => {
                  const calibration = result.calibration?.[calVariant];
                  const bins = (calibration?.reliability ?? []).filter((row: any) => row.count > 0);
                  if (!bins.length) {
                    return (
                      <div className="flex h-full min-h-[180px] items-center justify-center rounded-lg border border-dashed border-slate-800 p-6 text-center text-[11px] text-slate-600">
                        No calibrated directional calls for this variant yet. Calibration requires Buy/Sell
                        ratings with realized outcomes; Hold ratings are excluded.
                      </div>
                    );
                  }
                  return (
                    <div className="space-y-2">
                      {bins.map((row: any) => (
                        <div key={row.bin} className="grid grid-cols-[64px_1fr_92px] items-center gap-2">
                          <div className="font-mono text-[10px] text-slate-500">{row.bin}</div>
                          <div className="space-y-1">
                            <div className="relative h-2 overflow-hidden rounded bg-slate-800">
                              <div
                                className="absolute inset-y-0 left-0 rounded bg-sky-400/70"
                                style={{ width: `${(row.avg_confidence ?? 0) * 100}%` }}
                              />
                              <div
                                className="absolute inset-y-0 w-0.5 bg-emerald-300"
                                style={{ left: `${(row.accuracy ?? 0) * 100}%` }}
                              />
                            </div>
                            <div className="flex justify-between text-[9px] text-slate-600">
                              <span>confidence {(row.avg_confidence * 100).toFixed(0)}%</span>
                              <span>accuracy {(row.accuracy * 100).toFixed(0)}%</span>
                            </div>
                          </div>
                          <div className="text-right font-mono text-[10px] text-slate-500">
                            n={row.count} · gap {row.gap.toFixed(2)}
                          </div>
                        </div>
                      ))}
                      <div className="mt-2 flex items-center gap-3 text-[9px] uppercase tracking-wider text-slate-600">
                        <span className="flex items-center gap-1"><span className="h-2 w-4 rounded bg-sky-400/70" /> mean confidence</span>
                        <span className="flex items-center gap-1"><span className="h-3 w-0.5 bg-emerald-300" /> observed accuracy</span>
                      </div>
                    </div>
                  );
                })()}
              </div>
            </div>
            <p className="mt-3 text-[10px] leading-relaxed text-slate-600">
              Calibration requires directional (Buy/Sell) calls with realized outcomes. Hold ratings are excluded. With
              few cases the estimate is noisy; do not over-interpret small samples.
            </p>
          </Card>
        </>
      )}
    </div>
  );
}
