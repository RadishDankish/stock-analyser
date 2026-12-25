import { useMemo, useState } from "react";
import type { Claim, Report, PricePoint } from "../types";
import {
  Badge,
  Card,
  Markdown,
  ScoreBar,
  Stat,
  cx,
  metricValue,
  money,
  num,
  pct,
  verdictClasses,
} from "./ui";
import { PriceChart } from "./PriceChart";

const TABS = ["Overview", "Fundamentals", "Technical", "Bull / Bear", "Evidence", "Evaluation", "Trace"] as const;
type Tab = (typeof TABS)[number];

export function ResearchView({ report, prices }: { report: Report; prices: PricePoint[] }) {
  const [tab, setTab] = useState<Tab>("Overview");
  const assessments = useMemo(() => {
    const fromMeta = (report.metadata?.assessments ?? {}) as Record<string, any>;
    if (Object.keys(fromMeta).length) return Object.values(fromMeta);
    return report.confidence_estimates;
  }, [report]);

  return (
    <div className="space-y-4">
      <SummaryStrip report={report} />
      <div className="flex flex-wrap gap-1 rounded-lg border border-slate-800/70 bg-terminal-900/60 p-1">
        {TABS.map((item) => (
          <button
            key={item}
            onClick={() => setTab(item)}
            className={cx(
              "rounded-md px-3 py-1.5 text-xs font-medium transition",
              tab === item
                ? "bg-emerald-500/15 text-emerald-300"
                : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200",
            )}
          >
            {item}
          </button>
        ))}
      </div>

      {tab === "Overview" && (
        <OverviewTab report={report} prices={prices} assessments={assessments} />
      )}
      {tab === "Fundamentals" && <FundamentalsTab report={report} />}
      {tab === "Technical" && <TechnicalTab report={report} />}
      {tab === "Bull / Bear" && <ThesisTab report={report} />}
      {tab === "Evidence" && <EvidenceTab report={report} />}
      {tab === "Evaluation" && <EvaluationTab report={report} />}
      {tab === "Trace" && <TraceTab report={report} />}
    </div>
  );
}

function SummaryStrip({ report }: { report: Report }) {
  const badge = verdictClasses(report.rating);
  const overall = report.judges?.overall ?? 0;
  return (
    <div className="rounded-xl border border-slate-800/80 bg-gradient-to-br from-terminal-850 via-terminal-900 to-terminal-950 p-5 shadow-glow">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 text-[10px] uppercase tracking-[0.22em] text-slate-500">
            <span>Equity Research</span>
            <span className="text-slate-700">/</span>
            <span>{report.metadata?.variant_label ?? "Full system"}</span>
            <span className="text-slate-700">/</span>
            <span>{report.metadata?.data_source ?? "data"}</span>
          </div>
          <div className="mt-1 flex flex-wrap items-baseline gap-3">
            <h1 className="font-mono text-3xl font-bold tracking-tight text-slate-50">{report.ticker}</h1>
            <span className="text-lg text-slate-300">{report.company_name}</span>
            <span className="rounded-md border border-slate-700 bg-slate-800/60 px-2 py-0.5 font-mono text-[11px] text-slate-400">
              as of {report.as_of}
            </span>
          </div>
          <div className="mt-2 flex flex-wrap items-center gap-2 text-xs text-slate-400">
            <span className={cx("rounded-md border px-2.5 py-1 text-sm font-semibold", badge)}>{report.rating}</span>
            <span>
              Confidence <span className="font-mono text-slate-200">{pct(report.confidence, 0)}</span>
            </span>
            <span className="text-slate-600">·</span>
            <span>
              Judge score <span className="font-mono text-slate-200">{overall.toFixed(1)}</span> / 100
            </span>
            <span className={cx("rounded border px-1.5 py-0.5 text-[10px] uppercase", report.judges?.passed ? verdictClasses("buy") : verdictClasses("sell"))}>
              {report.judges?.passed ? "Judge pass" : "Judge review"}
            </span>
          </div>
        </div>
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          {report.judges?.scores?.slice(0, 4).map((score) => (
            <div key={score.judge} className="min-w-[92px] rounded-lg border border-slate-800 bg-terminal-950/60 px-2.5 py-2">
              <div className="text-[9px] uppercase tracking-wider text-slate-500">{score.judge}</div>
              <div className="font-mono text-base font-semibold text-slate-100">{score.score.toFixed(1)}</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function OverviewTab({ report, prices, assessments }: { report: Report; prices: PricePoint[]; assessments: any[] }) {
  const metrics = report.fundamentals?.metrics ?? [];
  const get = (name: string) => metrics.find((m) => m.name === name)?.value ?? null;
  const contradictions = report.debate?.contradictions ?? [];
  return (
    <div className="grid gap-4 xl:grid-cols-[1.55fr_1fr]">
      <div className="space-y-4">
        <Card title="Executive Summary" eyebrow="Synthesis agent">
          <Markdown>{report.executive_summary || "No summary available."}</Markdown>
        </Card>
        <Card title="Price Action" eyebrow={`${prices.length} sessions`}>
          <PriceChart data={prices} />
        </Card>
        <Card title="Assessment Matrix" eyebrow="Independent agents">
          <div className="grid gap-2 sm:grid-cols-2">
            {assessments.map((item: any) => (
              <div key={item.area} className="rounded-lg border border-slate-800/80 bg-terminal-850/50 p-3">
                <div className="flex items-center justify-between">
                  <div className="text-[10px] uppercase tracking-[0.18em] text-slate-500">{item.area}</div>
                  <span className={cx("rounded border px-1.5 py-0.5 text-[10px] uppercase", verdictClasses(item.stance))}>
                    {item.stance}
                  </span>
                </div>
                <div className="mt-2 flex items-end justify-between gap-2">
                  <div className="font-mono text-lg font-semibold text-slate-100">
                    {item.score?.toFixed?.(0) ?? "—"}
                    <span className="text-[10px] text-slate-600">/100</span>
                  </div>
                  <div className="font-mono text-[11px] text-slate-400">{pct(item.confidence, 0)} conf.</div>
                </div>
                <div className="mt-2">
                  <ScoreBar value={item.score ?? 0} />
                </div>
                <p className="mt-2 text-[11px] leading-relaxed text-slate-500">{item.rationale}</p>
              </div>
            ))}
          </div>
        </Card>
        <Card title="Debate & Disagreement" eyebrow="Preserved, not hidden">
          {contradictions.length ? (
            <ul className="space-y-2 text-sm text-slate-300">
              {contradictions.map((item) => (
                <li key={item} className="flex gap-2">
                  <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-amber-400" />
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-sm text-slate-400">
              No direct contradictions detected. The debate section still reviews weak arguments and missing information.
            </p>
          )}
          {report.debate?.resolution && (
            <div className="mt-3 rounded-lg border border-slate-800 bg-terminal-950/60 p-3 text-sm text-slate-300">
              {report.debate.resolution}
            </div>
          )}
        </Card>
      </div>
      <div className="space-y-4">
        <Card title="Key Metrics" eyebrow="Deterministic">
          <div className="grid grid-cols-2 gap-2">
            <Stat label="Market cap" value={money(report.fundamentals?.market_cap)} />
            <Stat label="Revenue (TTM)" value={metricValue(get("Revenue (TTM)"), "usd")} />
            <Stat label="Revenue growth" value={pct(report.fundamentals?.growth?.revenue_yoy, 1, true)} tone="text-emerald-300" />
            <Stat label="Gross margin" value={pct(get("Gross Margin"))} />
            <Stat label="Operating margin" value={pct(get("Operating Margin"))} />
            <Stat label="FCF margin" value={pct(get("FCF Margin"))} />
            <Stat label="P/E" value={get("P/E") ? `${get("P/E")!.toFixed(1)}x` : "n/a"} />
            <Stat label="ROIC" value={pct(get("ROIC"))} />
          </div>
        </Card>
        <Card title="Technical Posture" eyebrow={`Score ${report.technical?.score?.toFixed?.(0) ?? "—"}/100`}>
          <div className="grid grid-cols-2 gap-2">
            <Stat label="Trend" value={report.technical?.trend ?? "n/a"} />
            <Stat label="Momentum" value={report.technical?.momentum ?? "n/a"} />
            <Stat label="Volatility" value={report.technical?.volatility ?? "n/a"} />
            <Stat label="Volume" value={report.technical?.volume_trend ?? "n/a"} />
          </div>
          <div className="mt-3">
            <ScoreBar value={report.technical?.score ?? 0} label="Technical composite" />
          </div>
          <p className="mt-3 text-[11px] leading-relaxed text-slate-500">{report.technical?.summary}</p>
        </Card>
        <Card title="Top Risks" eyebrow="Severity ranked">
          <div className="space-y-2">
            {(report.risks ?? [])
              .slice()
              .sort((a, b) => b.severity - a.severity)
              .slice(0, 5)
              .map((risk) => (
                <div key={risk.id ?? risk.risk} className="rounded-lg border border-slate-800/70 bg-terminal-850/40 p-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[10px] uppercase tracking-wider text-slate-500">{risk.category}</span>
                    <span className="font-mono text-[10px] text-slate-400">sev {risk.severity.toFixed(2)}</span>
                  </div>
                  <div className="mt-0.5 text-xs text-slate-300">{risk.risk}</div>
                  <div className="mt-1.5">
                    <ScoreBar value={risk.severity * 100} color="bg-rose-400" />
                  </div>
                </div>
              ))}
          </div>
        </Card>
      </div>
    </div>
  );
}

function FundamentalsTab({ report }: { report: Report }) {
  const metrics = report.fundamentals?.metrics ?? [];
  const peers = report.peers;
  return (
    <div className="space-y-4">
      <div className="grid gap-4 xl:grid-cols-[1fr_1.1fr]">
        <Card title="Financial Metrics" eyebrow={`Source: ${report.fundamentals?.source ?? "n/a"}`}>
          <div className="overflow-hidden rounded-lg border border-slate-800">
            <table className="w-full text-xs">
              <thead className="bg-terminal-950/80 text-[10px] uppercase tracking-wider text-slate-500">
                <tr>
                  <th className="px-3 py-2 text-left font-medium">Metric</th>
                  <th className="px-3 py-2 text-right font-medium">Value</th>
                  <th className="px-3 py-2 text-left font-medium">Period</th>
                </tr>
              </thead>
              <tbody>
                {metrics.map((metric) => (
                  <tr key={metric.name} className="border-t border-slate-800/60 hover:bg-slate-800/20">
                    <td className="px-3 py-2 text-slate-300">{metric.name}</td>
                    <td className="px-3 py-2 text-right font-mono text-slate-100">{metricValue(metric.value, metric.unit)}</td>
                    <td className="px-3 py-2 text-[10px] text-slate-500">{metric.period ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
        <div className="space-y-4">
          <Card title="Growth & Returns" eyebrow="TTM and 3-year">
            <div className="grid grid-cols-2 gap-2">
              <Stat label="Revenue growth YoY" value={pct(report.fundamentals?.growth?.revenue_yoy, 1, true)} />
              <Stat label="Revenue CAGR 3Y" value={pct(report.fundamentals?.growth?.revenue_cagr_3y, 1, true)} />
              <Stat label="EPS growth YoY" value={pct(report.fundamentals?.growth?.eps_yoy, 1, true)} />
              <Stat label="ROE" value={pct(report.fundamentals?.metrics?.find((m) => m.name === "ROE")?.value)} />
              <Stat label="ROIC" value={pct(report.fundamentals?.metrics?.find((m) => m.name === "ROIC")?.value)} />
              <Stat label="FCF yield" value={pct(report.fundamentals?.metrics?.find((m) => m.name === "FCF Yield")?.value)} />
            </div>
          </Card>
          <Card title="Peer Table" eyebrow={`${peers?.rows?.length ?? 0} companies`}>
            {peers ? (
              <div className="overflow-x-auto">
                <table className="w-full min-w-[560px] text-xs">
                  <thead className="text-[10px] uppercase tracking-wider text-slate-500">
                    <tr>
                      <th className="px-2 py-1.5 text-left font-medium">Ticker</th>
                      <th className="px-2 py-1.5 text-right font-medium">Rev growth</th>
                      <th className="px-2 py-1.5 text-right font-medium">Gross</th>
                      <th className="px-2 py-1.5 text-right font-medium">ROIC</th>
                      <th className="px-2 py-1.5 text-right font-medium">P/E</th>
                      <th className="px-2 py-1.5 text-right font-medium">EV/EBITDA</th>
                    </tr>
                  </thead>
                  <tbody>
                    {peers.rows.map((row) => (
                      <tr
                        key={row.ticker}
                        className={cx(
                          "border-t border-slate-800/60",
                          row.is_primary && "bg-emerald-500/5 text-emerald-100",
                        )}
                      >
                        <td className="px-2 py-2 font-mono font-medium">{row.ticker}</td>
                        <td className="px-2 py-2 text-right font-mono">{pct(row.revenue_growth, 1, true)}</td>
                        <td className="px-2 py-2 text-right font-mono">{pct(row.gross_margin)}</td>
                        <td className="px-2 py-2 text-right font-mono">{pct(row.roic)}</td>
                        <td className="px-2 py-2 text-right font-mono">{row.pe ? `${row.pe.toFixed(1)}x` : "n/a"}</td>
                        <td className="px-2 py-2 text-right font-mono">{row.ev_ebitda ? `${row.ev_ebitda.toFixed(1)}x` : "n/a"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="text-xs text-slate-500">Peer data unavailable.</p>
            )}
            <p className="mt-3 text-[11px] leading-relaxed text-slate-500">{peers?.narrative}</p>
          </Card>
        </div>
      </div>
      <Card title="Recent News & Events" eyebrow={`${report.events?.length ?? 0} events`}>
        <div className="space-y-2">
          {(report.events ?? []).map((event) => (
            <div key={event.id ?? event.event} className="rounded-lg border border-slate-800/70 bg-terminal-850/40 p-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className={cx("rounded border px-1.5 py-0.5 text-[10px] uppercase", verdictClasses(event.potential_impact))}>
                    {event.potential_impact}
                  </span>
                  <span className="font-mono text-[10px] text-slate-500">{event.date}</span>
                  <span className="text-xs font-medium text-slate-200">{event.event}</span>
                </div>
                <span className="font-mono text-[10px] text-slate-400">sentiment {event.sentiment >= 0 ? "+" : ""}{event.sentiment.toFixed(2)}</span>
              </div>
              <p className="mt-1.5 text-[11px] leading-relaxed text-slate-400">{event.summary}</p>
              <div className="mt-1 text-[10px] text-slate-600">{event.source}</div>
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}

function TechnicalTab({ report }: { report: Report }) {
  const technical = report.technical;
  if (!technical) return <Card>Technical analysis unavailable.</Card>;
  const keyIndicators = ["price", "sma_20", "sma_50", "sma_200", "rsi_14", "macd", "macd_signal", "atr_14", "bollinger_upper", "bollinger_lower", "support_20d", "resistance_20d"];
  return (
    <div className="grid gap-4 xl:grid-cols-[1.2fr_1fr]">
      <Card title="Technical Read" eyebrow={`Composite ${technical.score.toFixed(1)}/100`}>
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          <Stat label="Price" value={`$${num(technical.price)}`} />
          <Stat label="Trend" value={technical.trend} />
          <Stat label="Momentum" value={technical.momentum} />
          <Stat label="Volatility" value={technical.volatility} />
        </div>
        <div className="mt-4">
          <ScoreBar value={technical.score} label="Trend / momentum / volume composite" />
        </div>
        <p className="mt-4 text-sm leading-relaxed text-slate-300">{technical.summary}</p>
        <div className="mt-4 grid grid-cols-2 gap-2">
          <Stat label="Support (20d)" value={technical.support ? `$${technical.support.toFixed(2)}` : "n/a"} />
          <Stat label="Resistance (20d)" value={technical.resistance ? `$${technical.resistance.toFixed(2)}` : "n/a"} />
        </div>
        <div className="mt-4 flex flex-wrap gap-1.5">
          {Object.entries(technical.signals ?? {}).map(([key, value]) => (
            <span key={key} className="rounded border border-slate-700 bg-slate-800/40 px-2 py-1 text-[10px] text-slate-400">
              {key.replaceAll("_", " ")}: <span className="text-slate-200">{value}</span>
            </span>
          ))}
        </div>
      </Card>
      <Card title="Indicator Snapshot" eyebrow="Deterministic calculations">
        <div className="grid grid-cols-2 gap-2">
          {keyIndicators.map((key) => {
            const value = technical.indicators?.[key];
            const isPct = key.startsWith("return") || key.includes("volatility") || key.includes("drawdown") ? false : false;
            return (
              <Stat
                key={key}
                label={key.replaceAll("_", " ").toUpperCase()}
                value={value === null || value === undefined ? "n/a" : value.toFixed(value > 100 ? 2 : 4)}
              />
            );
          })}
        </div>
        <div className="mt-4 overflow-hidden rounded-lg border border-slate-800">
          <table className="w-full text-xs">
            <thead className="bg-terminal-950/80 text-[10px] uppercase tracking-wider text-slate-500">
              <tr>
                <th className="px-2 py-1.5 text-left font-medium">Indicator</th>
                <th className="px-2 py-1.5 text-right font-medium">Value</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(technical.indicators ?? {})
                .filter(([key]) => key.startsWith("return") || key.includes("volatility") || key.includes("drawdown") || key === "volume_ratio" || key === "atr_pct")
                .map(([key, value]) => (
                  <tr key={key} className="border-t border-slate-800/60">
                    <td className="px-2 py-1.5 text-slate-400">{key.replaceAll("_", " ")}</td>
                    <td className="px-2 py-1.5 text-right font-mono text-slate-200">
                      {value === null || value === undefined ? "n/a" : key === "volume_ratio" ? value.toFixed(2) : pct(value, 2, true)}
                    </td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}

function ThesisTab({ report }: { report: Report }) {
  return (
    <div className="space-y-4">
      <div className="grid gap-4 lg:grid-cols-2">
        <ThesisCard thesis={report.bull} tone="bull" />
        <ThesisCard thesis={report.bear} tone="bear" />
      </div>
      <Card title="Debate & Critique" eyebrow="Meta-review">
        {report.debate ? (
          <div className="grid gap-4 md:grid-cols-2">
            <CritiqueList title="Strong arguments" items={report.debate.strong_arguments} tone="emerald" />
            <CritiqueList title="Weak / low-confidence arguments" items={report.debate.weak_arguments} tone="amber" />
            <CritiqueList title="Unsupported claims" items={report.debate.unsupported_claims} tone="rose" />
            <CritiqueList title="Contradictions" items={report.debate.contradictions} tone="amber" />
            <CritiqueList title="Missing information" items={report.debate.missing_information} tone="slate" />
            <CritiqueList title="Key assumptions" items={report.debate.key_assumptions} tone="slate" />
          </div>
        ) : (
          <p className="text-xs text-slate-500">Debate unavailable.</p>
        )}
      </Card>
    </div>
  );
}

function ThesisCard({ thesis, tone }: { thesis: Report["bull"]; tone: "bull" | "bear" }) {
  if (!thesis) return <Card>No {tone} case available.</Card>;
  const accent = tone === "bull" ? "text-emerald-300" : "text-rose-300";
  return (
    <Card
      title={tone === "bull" ? "Bull Case" : "Bear Case"}
      eyebrow={`${thesis.points.length} points · ${pct(thesis.confidence, 0)} confidence`}
      className={tone === "bull" ? "border-emerald-900/50" : "border-rose-900/50"}
    >
      <h3 className={cx("text-base font-semibold", accent)}>{thesis.headline}</h3>
      <p className="mt-2 text-sm leading-relaxed text-slate-300">{thesis.summary}</p>
      <div className="mt-3 space-y-2">
        {thesis.points.map((point, index) => (
          <div key={index} className="rounded-lg border border-slate-800/70 bg-terminal-850/40 p-2.5">
            <div className="flex items-start gap-2">
              <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-slate-500" />
              <div className="flex-1">
                <p className="text-xs leading-relaxed text-slate-300">{point.claim}</p>
                <div className="mt-1 flex items-center gap-2 text-[10px] text-slate-600">
                  <span>{point.evidence.length} citation{point.evidence.length === 1 ? "" : "s"}</span>
                  <span>·</span>
                  <span>strength {point.strength.toFixed(2)}</span>
                </div>
              </div>
            </div>
          </div>
        ))}
      </div>
      {!!thesis.catalysts.length && (
        <div className="mt-3">
          <div className="text-[10px] uppercase tracking-wider text-slate-500">Catalysts</div>
          <ul className="mt-1 space-y-1 text-[11px] text-slate-400">
            {thesis.catalysts.map((item) => (
              <li key={item}>• {item}</li>
            ))}
          </ul>
        </div>
      )}
      {!!thesis.risks_to_thesis?.length && (
        <div className="mt-3">
          <div className="text-[10px] uppercase tracking-wider text-slate-500">Risks to thesis</div>
          <ul className="mt-1 space-y-1 text-[11px] text-slate-400">
            {thesis.risks_to_thesis.map((item) => (
              <li key={item}>• {item}</li>
            ))}
          </ul>
        </div>
      )}
    </Card>
  );
}

function CritiqueList({ title, items, tone }: { title: string; items: string[]; tone: string }) {
  const dot = {
    emerald: "bg-emerald-400",
    amber: "bg-amber-400",
    rose: "bg-rose-400",
    slate: "bg-slate-500",
  }[tone] ?? "bg-slate-500";
  return (
    <div>
      <div className="text-[10px] uppercase tracking-wider text-slate-500">{title}</div>
      {items.length ? (
        <ul className="mt-1.5 space-y-1.5">
          {items.map((item) => (
            <li key={item} className="flex gap-2 text-xs leading-relaxed text-slate-400">
              <span className={cx("mt-1.5 h-1 w-1 shrink-0 rounded-full", dot)} />
              <span>{item}</span>
            </li>
          ))}
        </ul>
      ) : (
        <p className="mt-1 text-xs text-slate-600">None.</p>
      )}
    </div>
  );
}

function EvidenceTab({ report }: { report: Report }) {
  const verification = (report.metadata?.verification ?? {}) as Record<string, any>;
  const [filter, setFilter] = useState<"all" | "verified" | "unsupported">("all");
  const claims = (report.claims ?? []).filter((claim) =>
    filter === "all" ? true : filter === "verified" ? claim.verified : !claim.verified,
  );
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-2 md:grid-cols-6">
        <Stat label="Claims" value={verification.claims ?? report.claims.length} />
        <Stat label="Coverage" value={pct(verification.citation_coverage)} />
        <Stat label="Precision" value={pct(verification.citation_precision)} />
        <Stat label="Entailment" value={pct(verification.entailment_rate)} />
        <Stat label="Primary sources" value={pct(verification.primary_source_usage)} />
        <Stat label="Numeric accuracy" value={pct(verification.numeric_accuracy)} />
      </div>
      <div className="grid gap-4 xl:grid-cols-[1.5fr_1fr]">
        <Card
          title="Claim Verification"
          eyebrow={`${report.claims.length} claims`}
          action={
            <div className="flex gap-1">
              {(["all", "verified", "unsupported"] as const).map((item) => (
                <button
                  key={item}
                  onClick={() => setFilter(item)}
                  className={cx(
                    "rounded px-2 py-1 text-[10px] uppercase tracking-wider",
                    filter === item ? "bg-slate-700 text-slate-100" : "text-slate-500 hover:text-slate-300",
                  )}
                >
                  {item}
                </button>
              ))}
            </div>
          }
        >
          <div className="max-h-[680px] space-y-2 overflow-y-auto pr-1">
            {claims.map((claim) => (
              <ClaimRow key={claim.id} claim={claim} />
            ))}
          </div>
        </Card>
        <div className="space-y-4">
          <Card title="Sources" eyebrow={`${report.citations.length} citations`}>
            <div className="space-y-2">
              {Object.entries(
                (report.citations ?? []).reduce<Record<string, number>>((acc, citation) => {
                  acc[citation.doc_type] = (acc[citation.doc_type] ?? 0) + 1;
                  return acc;
                }, {}),
              ).map(([type, count]) => (
                <div key={type} className="flex items-center justify-between rounded border border-slate-800 bg-terminal-850/40 px-2.5 py-1.5 text-xs">
                  <span className="text-slate-400">{type}</span>
                  <span className="font-mono text-slate-200">{count}</span>
                </div>
              ))}
            </div>
          </Card>
          <Card title="Retrieved Documents" eyebrow="Point-in-time">
            <div className="max-h-[420px] space-y-2 overflow-y-auto pr-1">
              {Array.from(new Map((report.citations ?? []).filter((c) => c.doc_type !== "computed").map((c) => [c.document_id || c.title, c])).values()).map((citation) => (
                <div key={citation.id} className="rounded border border-slate-800 bg-terminal-850/40 p-2.5">
                  <div className="text-[11px] font-medium text-slate-300">{citation.title || citation.source}</div>
                  <div className="mt-0.5 text-[10px] text-slate-500">
                    {citation.doc_type} · {citation.published_at ?? "n/a"} {citation.page ? `· p.${citation.page}` : ""}
                  </div>
                </div>
              ))}
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
}

function ClaimRow({ claim }: { claim: Claim }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="rounded-lg border border-slate-800/70 bg-terminal-850/40 p-2.5">
      <div className="flex items-start gap-2">
        <span
          className={cx(
            "mt-1 h-2 w-2 shrink-0 rounded-full",
            claim.verified === true ? "bg-emerald-400" : claim.verified === false ? "bg-rose-400" : "bg-slate-500",
          )}
        />
        <div className="min-w-0 flex-1">
          <p className="text-xs leading-relaxed text-slate-300">{claim.text}</p>
          <div className="mt-1 flex flex-wrap items-center gap-2 text-[10px] text-slate-500">
            <span className="uppercase tracking-wider">{claim.claim_type}</span>
            <span>·</span>
            <span>{claim.citations.length} citation{claim.citations.length === 1 ? "" : "s"}</span>
            {claim.verified !== null && (
              <span className={claim.verified ? "text-emerald-400" : "text-rose-400"}>
                {claim.verified ? "verified" : "unsupported"}
              </span>
            )}
            {claim.citations.length > 0 && (
              <button onClick={() => setOpen((value) => !value)} className="text-emerald-400 hover:text-emerald-300">
                {open ? "hide evidence" : "show evidence"}
              </button>
            )}
          </div>
          {open && (
            <div className="mt-2 space-y-1.5">
              {claim.citations.map((citation) => (
                <div key={citation.id} className="rounded border border-slate-800 bg-terminal-950/70 p-2">
                  <div className="flex items-center justify-between gap-2 text-[10px] text-slate-500">
                    <span>{citation.title || citation.source || citation.doc_type}</span>
                    <span className="font-mono">
                      {citation.page ? `p.${citation.page} ` : ""}
                      {citation.entailment_score != null ? `entail ${(citation.entailment_score * 100).toFixed(0)}%` : ""}
                    </span>
                  </div>
                  <p className="mt-1 text-[11px] leading-relaxed text-slate-400">“{citation.quote}”</p>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function EvaluationTab({ report }: { report: Report }) {
  const evaluation = report.evaluation;
  return (
    <div className="space-y-4">
      <Card title="Judge Scores" eyebrow={`Overall ${report.judges?.overall?.toFixed(1) ?? "—"}/100`}>
        <div className="space-y-3">
          {(report.judges?.scores ?? []).map((score) => (
            <JudgeCard key={score.judge} score={score} />
          ))}
        </div>
      </Card>

      <div className="grid gap-4 xl:grid-cols-2">
        <Card title="Forward Returns" eyebrow="Post-analysis measurement">
          <div className="overflow-hidden rounded-lg border border-slate-800">
            <table className="w-full text-xs">
              <thead className="bg-terminal-950/80 text-[10px] uppercase tracking-wider text-slate-500">
                <tr>
                  <th className="px-2 py-2 text-left font-medium">Horizon</th>
                  <th className="px-2 py-2 text-right font-medium">Return</th>
                  <th className="px-2 py-2 text-right font-medium">Excess</th>
                  <th className="px-2 py-2 text-right font-medium">Max DD</th>
                  <th className="px-2 py-2 text-right font-medium">Sharpe</th>
                  <th className="px-2 py-2 text-right font-medium">Direction</th>
                </tr>
              </thead>
              <tbody>
                {(evaluation?.backtests ?? []).map((item) => (
                  <tr key={item.horizon_months} className="border-t border-slate-800/60">
                    <td className="px-2 py-2 font-mono text-slate-300">{item.horizon_months}M</td>
                    <td className={cx("px-2 py-2 text-right font-mono", (item.forward_return ?? 0) >= 0 ? "text-emerald-300" : "text-rose-300")}>
                      {pct(item.forward_return, 1, true)}
                    </td>
                    <td className={cx("px-2 py-2 text-right font-mono", (item.excess_return ?? 0) >= 0 ? "text-emerald-300" : "text-rose-300")}>
                      {pct(item.excess_return, 1, true)}
                    </td>
                    <td className="px-2 py-2 text-right font-mono text-rose-300">{pct(item.max_drawdown)}</td>
                    <td className="px-2 py-2 text-right font-mono text-slate-300">{item.sharpe?.toFixed(2) ?? "n/a"}</td>
                    <td className="px-2 py-2 text-right font-mono text-[10px] text-slate-400">
                      {item.directional_correct === null || item.directional_correct === undefined
                        ? "n/a"
                        : item.directional_correct
                          ? "correct"
                          : "miss"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
        <Card title="ML Prediction" eyebrow="Independent quantitative model">
          {evaluation?.ml ? (
            <div>
              {evaluation.ml.is_placeholder || evaluation.ml.model.includes("placeholder") ? (
                <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-3">
                  <div className="flex items-center gap-2">
                    <span className="rounded border border-amber-500/40 bg-amber-500/10 px-1.5 py-0.5 text-[9px] uppercase tracking-wider text-amber-300">
                      placeholder
                    </span>
                    <span className="text-xs font-medium text-amber-200">No model trained yet</span>
                  </div>
                  <p className="mt-2 text-[11px] leading-relaxed text-amber-100/70">{evaluation.ml.notes}</p>
                  <div className="mt-3 font-mono text-2xl font-semibold text-slate-300">50.0% <span className="text-[10px] font-normal text-slate-500">uninformative prior</span></div>
                  <p className="mt-1 text-[10px] text-slate-500">
                    The feature pipeline, walk-forward splitter and evaluation harness are ready. Train explicitly
                    on the GPU server and set <span className="font-mono">EQUITY_ML_ARTIFACT</span> to the checkpoint.
                  </p>
                </div>
              ) : (
                <>
                  <div className="flex items-end justify-between">
                    <div>
                      <div className="text-[10px] uppercase tracking-wider text-slate-500">Probability of positive {evaluation.ml.horizon} return</div>
                      <div className="font-mono text-3xl font-bold text-slate-100">{(evaluation.ml.positive_return_probability * 100).toFixed(1)}%</div>
                    </div>
                    <div className="text-right text-[10px] text-slate-500">
                      <div>{evaluation.ml.model}</div>
                      <div>trained through {evaluation.ml.trained_through ?? "n/a"}</div>
                    </div>
                  </div>
                  <div className="mt-3">
                    <ScoreBar value={evaluation.ml.positive_return_probability * 100} color="bg-sky-400" />
                  </div>
                  <p className="mt-3 text-[11px] leading-relaxed text-slate-500">{evaluation.ml.notes}</p>
                </>
              )}
              <div className="mt-3 grid grid-cols-2 gap-1.5">
                {Object.entries(evaluation.ml.features ?? {})
                  .slice(0, 8)
                  .map(([key, value]) => (
                    <div key={key} className="flex items-center justify-between rounded border border-slate-800 bg-terminal-950/50 px-2 py-1 text-[10px]">
                      <span className="text-slate-500">{key.replaceAll("_", " ")}</span>
                      <span className="font-mono text-slate-300">{value === null ? "n/a" : Number(value).toFixed(3)}</span>
                    </div>
                  ))}
              </div>
            </div>
          ) : (
            <p className="text-xs text-slate-500">ML prediction unavailable.</p>
          )}
        </Card>
      </div>

      <div className="grid gap-4 xl:grid-cols-2">
        <Card title="Temporal Leakage Audit" eyebrow="No future information">
          {evaluation?.temporal_audit ? (
            <div className="space-y-2">
              <div className={cx("rounded border px-2.5 py-1.5 text-xs", evaluation.temporal_audit.leakage_detected ? verdictClasses("sell") : verdictClasses("buy"))}>
                {evaluation.temporal_audit.leakage_detected ? "Leakage detected" : "No leakage detected"}
              </div>
              {Object.entries(evaluation.temporal_audit.checks ?? {}).map(([name, check]: [string, any]) => (
                <div key={name} className="flex items-center justify-between rounded border border-slate-800 bg-terminal-850/40 px-2.5 py-1.5 text-[11px]">
                  <span className="text-slate-400">{name}</span>
                  <span className={cx("font-mono", check.ok ? "text-emerald-400" : "text-rose-400")}>
                    {check.ok ? "ok" : "fail"} · {check.max_date ?? check.max_filed_at ?? check.max_published_at ?? ""}
                  </span>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-xs text-slate-500">Audit unavailable.</p>
          )}
        </Card>
        <Card title="Confidence Estimates" eyebrow="Calibration targets">
          <div className="space-y-2">
            {(report.confidence_estimates ?? []).map((estimate) => (
              <div key={estimate.area} className="rounded border border-slate-800 bg-terminal-850/40 p-2.5">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-slate-300">{estimate.area}</span>
                  <span className="font-mono text-slate-400">{pct(estimate.confidence, 0)}</span>
                </div>
                <div className="mt-1.5">
                  <ScoreBar value={estimate.confidence * 100} color="bg-sky-400" />
                </div>
                <p className="mt-1 text-[10px] text-slate-500">{estimate.rationale}</p>
              </div>
            ))}
          </div>
        </Card>
      </div>

      <Card title="Methodology Note">
        <p className="text-xs leading-relaxed text-slate-400">
          Judge scores are automated evaluations of the generated report, not ground truth. Backtests are measured after the
          analysis date and never feed back into the report. Directional accuracy only counts Buy and Sell calls. The ML
          model is trained with walk-forward splits on historical features and is evaluated independently of the LLM agents.
        </p>
        <p className="mt-2 text-[10px] text-slate-600">{report.disclaimer}</p>
      </Card>
    </div>
  );
}

function useStateSafe(): { value: boolean; toggle: () => void } {
  const [value, setValue] = useState(false);
  return { value, toggle: () => setValue((v) => !v) };
}

function JudgeCard({ score }: { score: Report["judges"]["scores"][number] }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="rounded-lg border border-slate-800/70 bg-terminal-850/40 p-3">
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <span className="text-xs font-medium uppercase tracking-wider text-slate-300">{score.judge}</span>
          <span className={cx("rounded border px-1.5 py-0.5 text-[9px] uppercase", score.passed ? verdictClasses("buy") : verdictClasses("sell"))}>
            {score.passed ? "pass" : "review"}
          </span>
        </div>
        <div className="flex items-center gap-3">
          <span className="font-mono text-sm text-slate-100">{score.score.toFixed(1)}</span>
          <button onClick={() => setOpen((value) => !value)} className="text-[10px] text-slate-500 hover:text-slate-300">
            {open ? "less" : "details"}
          </button>
        </div>
      </div>
      <div className="mt-2">
        <ScoreBar value={score.score} color={score.score >= 80 ? "bg-emerald-400" : score.score >= 60 ? "bg-amber-400" : "bg-rose-400"} />
      </div>
      <p className="mt-1.5 text-[11px] text-slate-500">{score.rationale}</p>
      {open && (
        <pre className="mt-2 max-h-48 overflow-auto rounded border border-slate-800 bg-terminal-950/70 p-2 font-mono text-[10px] text-slate-400">
          {JSON.stringify(score.details, null, 2)}
        </pre>
      )}
    </div>
  );
}

function TraceTab({ report }: { report: Report }) {
  const maxLatency = Math.max(...(report.traces ?? []).map((trace) => trace.latency_ms), 1);
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-2 md:grid-cols-4 xl:grid-cols-8">
        <Stat label="Agents" value={report.cost.agents_executed} />
        <Stat label="LLM calls" value={report.cost.llm_calls} />
        <Stat label="Tool calls" value={report.cost.tool_calls} />
        <Stat label="Retrievals" value={report.cost.retrieval_calls} />
        <Stat label="Sources" value={report.cost.sources_retrieved} />
        <Stat label="Tokens" value={(report.cost.input_tokens + report.cost.output_tokens).toLocaleString()} />
        <Stat label="Latency" value={`${(report.cost.latency_ms / 1000).toFixed(1)}s`} />
        <Stat label="Est. cost" value={`$${report.cost.estimated_cost_usd.toFixed(4)}`} />
      </div>
      <Card title="Agent Waterfall" eyebrow={`${report.traces?.length ?? 0} traced stages`}>
        <div className="space-y-2">
          {(report.traces ?? []).map((trace) => (
            <div key={trace.id} className="grid grid-cols-[140px_1fr_80px] items-center gap-3">
              <div className="truncate text-[11px] text-slate-300">{trace.agent}</div>
              <div className="h-4 overflow-hidden rounded bg-slate-800/60">
                <div
                  className={cx(
                    "h-full rounded",
                    trace.status === "failed" ? "bg-rose-500" : "bg-gradient-to-r from-emerald-600 to-emerald-400",
                  )}
                  style={{ width: `${Math.max((trace.latency_ms / maxLatency) * 100, 1)}%` }}
                />
              </div>
              <div className="text-right font-mono text-[10px] text-slate-500">{trace.latency_ms} ms</div>
            </div>
          ))}
        </div>
      </Card>
      <Card title="Trace Details" eyebrow="Observability">
        <div className="max-h-[600px] overflow-auto">
          <table className="w-full min-w-[800px] text-[11px]">
            <thead className="sticky top-0 bg-terminal-950/90 text-[10px] uppercase tracking-wider text-slate-500">
              <tr>
                <th className="px-2 py-2 text-left font-medium">Agent</th>
                <th className="px-2 py-2 text-right font-medium">Latency</th>
                <th className="px-2 py-2 text-right font-medium">Tools</th>
                <th className="px-2 py-2 text-right font-medium">Retrieval</th>
                <th className="px-2 py-2 text-right font-medium">Tokens</th>
                <th className="px-2 py-2 text-left font-medium">Output</th>
              </tr>
            </thead>
            <tbody>
              {(report.traces ?? []).map((trace) => (
                <tr key={trace.id} className="border-t border-slate-800/60 align-top">
                  <td className="px-2 py-2 text-slate-300">{trace.agent}</td>
                  <td className="px-2 py-2 text-right font-mono text-slate-400">{trace.latency_ms} ms</td>
                  <td className="px-2 py-2 text-right font-mono text-slate-400">{trace.tool_calls}</td>
                  <td className="px-2 py-2 text-right font-mono text-slate-400">{trace.retrieval_calls}</td>
                  <td className="px-2 py-2 text-right font-mono text-slate-400">{trace.input_tokens + trace.output_tokens}</td>
                  <td className="max-w-[380px] px-2 py-2 text-slate-500">{trace.output_summary}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
