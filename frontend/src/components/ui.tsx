import React from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

export function cx(...values: Array<string | false | null | undefined>): string {
  return values.filter(Boolean).join(" ");
}

export function pct(value?: number | null, digits = 1, signed = false): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
  return `${signed ? (value >= 0 ? "+" : "") : ""}${(value * 100).toFixed(digits)}%`;
}

export function money(value?: number | null): string {
  if (value === null || value === undefined) return "n/a";
  const abs = Math.abs(value);
  if (abs >= 1e12) return `$${(value / 1e12).toFixed(2)}T`;
  if (abs >= 1e9) return `$${(value / 1e9).toFixed(2)}B`;
  if (abs >= 1e6) return `$${(value / 1e6).toFixed(2)}M`;
  return `$${value.toLocaleString(undefined, { maximumFractionDigits: 2 })}`;
}

export function num(value?: number | null, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
  return value.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits });
}

export function metricValue(value?: number | null, unit?: string): string {
  if (value === null || value === undefined) return "n/a";
  if (unit === "pct") return pct(value);
  if (unit === "x") return `${value.toFixed(1)}x`;
  if (unit === "usd") return money(value);
  if (unit === "score") return value.toFixed(1);
  return value.toFixed(2);
}

export function verdictClasses(verdict?: string | null): string {
  switch ((verdict ?? "").toLowerCase()) {
    case "buy":
    case "positive":
    case "contained":
    case "bullish":
      return "text-emerald-300 bg-emerald-500/10 border-emerald-500/30";
    case "sell":
    case "negative":
    case "elevated":
    case "bearish":
      return "text-rose-300 bg-rose-500/10 border-rose-500/30";
    case "expensive":
      return "text-amber-300 bg-amber-500/10 border-amber-500/30";
    default:
      return "text-slate-300 bg-slate-500/10 border-slate-500/30";
  }
}

export function Card({
  children,
  className,
  title,
  eyebrow,
  action,
}: {
  children: React.ReactNode;
  className?: string;
  title?: string;
  eyebrow?: string;
  action?: React.ReactNode;
}) {
  return (
    <section
      className={cx(
        "rounded-xl border border-slate-800/80 bg-terminal-900/70 backdrop-blur-sm shadow-glow",
        className,
      )}
    >
      {(title || eyebrow || action) && (
        <header className="flex items-start justify-between gap-3 border-b border-slate-800/70 px-4 py-3">
          <div>
            {eyebrow && <div className="text-[10px] uppercase tracking-[0.22em] text-slate-500">{eyebrow}</div>}
            {title && <h2 className="mt-0.5 text-sm font-semibold text-slate-100">{title}</h2>}
          </div>
          {action}
        </header>
      )}
      <div className="p-4">{children}</div>
    </section>
  );
}

export function Stat({
  label,
  value,
  sub,
  tone,
  mono = true,
}: {
  label: string;
  value: React.ReactNode;
  sub?: React.ReactNode;
  tone?: string;
  mono?: boolean;
}) {
  return (
    <div className="rounded-lg border border-slate-800/70 bg-terminal-850/60 px-3 py-2.5">
      <div className="text-[10px] uppercase tracking-[0.18em] text-slate-500">{label}</div>
      <div className={cx("mt-1 text-lg font-semibold text-slate-100", mono && "font-mono", tone)}>{value}</div>
      {sub && <div className="mt-0.5 text-[11px] text-slate-500">{sub}</div>}
    </div>
  );
}

export function Badge({
  children,
  className,
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <span
      className={cx(
        "inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[10px] font-medium uppercase tracking-wider",
        verdictClasses(typeof children === "string" ? children : undefined),
        className,
      )}
    >
      {children}
    </span>
  );
}

export function ScoreBar({
  value,
  label,
  max = 100,
  color,
}: {
  value: number;
  label?: string;
  max?: number;
  color?: string;
}) {
  const width = Math.max(0, Math.min(100, (value / max) * 100));
  return (
    <div>
      {label && (
        <div className="mb-1 flex items-center justify-between text-[10px] uppercase tracking-wider text-slate-500">
          <span>{label}</span>
          <span className="font-mono text-slate-300">{value.toFixed(1)}</span>
        </div>
      )}
      <div className="h-1.5 overflow-hidden rounded-full bg-slate-800">
        <div
          className={cx("h-full rounded-full", color ?? "bg-emerald-400")}
          style={{ width: `${width}%` }}
        />
      </div>
    </div>
  );
}

export function Markdown({ children }: { children: string }) {
  return (
    <div className="prose prose-invert prose-sm max-w-none prose-headings:text-slate-200 prose-headings:font-semibold prose-p:text-slate-300 prose-li:text-slate-300 prose-strong:text-slate-100 prose-table:text-xs prose-th:text-slate-400 prose-td:text-slate-300 prose-a:text-emerald-300">
      <ReactMarkdown remarkPlugins={[remarkGfm]}>{children}</ReactMarkdown>
    </div>
  );
}

export function Spinner({ label }: { label?: string }) {
  return (
    <span className="inline-flex items-center gap-2 text-xs text-slate-400">
      <span className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-slate-600 border-t-emerald-400" />
      {label ?? "Working…"}
    </span>
  );
}
