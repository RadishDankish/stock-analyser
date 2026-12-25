import type { RunSummary } from "../types";
import { cx, pct } from "./ui";

export function RunsTable({
  runs,
  activeId,
  onSelect,
}: {
  runs: RunSummary[];
  activeId?: string | null;
  onSelect: (id: string) => void;
}) {
  if (!runs.length) {
    return <div className="rounded-lg border border-dashed border-slate-800 p-6 text-center text-xs text-slate-600">No research runs yet.</div>;
  }
  return (
    <div className="overflow-hidden rounded-lg border border-slate-800">
      <table className="w-full text-xs">
        <thead className="bg-terminal-950/80 text-[10px] uppercase tracking-wider text-slate-500">
          <tr>
            <th className="px-3 py-2 text-left font-medium">Ticker</th>
            <th className="px-3 py-2 text-left font-medium">As of</th>
            <th className="px-3 py-2 text-left font-medium">Variant</th>
            <th className="px-3 py-2 text-right font-medium">Score</th>
            <th className="px-3 py-2 text-right font-medium">Latency</th>
            <th className="px-3 py-2 text-right font-medium">Cost</th>
            <th className="px-3 py-2 text-right font-medium">Status</th>
          </tr>
        </thead>
        <tbody>
          {runs.map((run) => (
            <tr
              key={run.id}
              onClick={() => onSelect(run.id)}
              className={cx(
                "cursor-pointer border-t border-slate-800/60 transition hover:bg-slate-800/30",
                activeId === run.id && "bg-emerald-500/5",
              )}
            >
              <td className="px-3 py-2 font-mono font-medium text-slate-200">{run.ticker}</td>
              <td className="px-3 py-2 font-mono text-slate-400">{run.as_of}</td>
              <td className="px-3 py-2 text-slate-500">{run.variant}</td>
              <td className="px-3 py-2 text-right font-mono text-slate-300">
                {run.overall_score != null ? run.overall_score.toFixed(1) : "—"}
              </td>
              <td className="px-3 py-2 text-right font-mono text-slate-500">
                {run.latency_ms ? `${(run.latency_ms / 1000).toFixed(1)}s` : "—"}
              </td>
              <td className="px-3 py-2 text-right font-mono text-slate-500">${run.cost_usd?.toFixed(4) ?? "0.0000"}</td>
              <td className="px-3 py-2 text-right">
                <span
                  className={cx(
                    "rounded border px-1.5 py-0.5 text-[9px] uppercase",
                    run.status === "complete"
                      ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                      : run.status === "failed"
                        ? "border-rose-500/30 bg-rose-500/10 text-rose-300"
                        : "border-slate-600 bg-slate-700/30 text-slate-400",
                  )}
                >
                  {run.status}
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
