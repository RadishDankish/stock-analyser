import { useEffect, useState } from "react";
import { api } from "../api";
import { Card, Spinner, cx, num } from "./ui";

const SOURCE_OPTIONS = ["prices", "profile", "fundamentals", "news", "filings", "macro"];

export function DataView() {
  const [ticker, setTicker] = useState("NVDA");
  const [start, setStart] = useState("2020-01-01");
  const [end, setEnd] = useState(new Date().toISOString().slice(0, 10));
  const [priceSource, setPriceSource] = useState("auto");
  const [sources, setSources] = useState<string[]>(["prices", "profile", "fundamentals", "news", "filings"]);
  const [newsLimit, setNewsLimit] = useState(40);
  const [filingLimit, setFilingLimit] = useState(14);
  const [downloadText, setDownloadText] = useState(true);
  const [catalog, setCatalog] = useState<any | null>(null);
  const [downloads, setDownloads] = useState<any[]>([]);
  const [manifest, setManifest] = useState<any | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [job, setJob] = useState<any | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refresh = async () => {
    try {
      const [sourceResponse, downloadResponse] = await Promise.all([api.dataSources(), api.downloads()]);
      setCatalog(sourceResponse);
      setDownloads(downloadResponse.downloads ?? []);
    } catch (err) {
      setError(String(err));
    }
  };

  useEffect(() => {
    refresh();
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
          setManifest(response.result);
          setLoading(false);
          setJobId(null);
          refresh();
        } else if (response.status === "failed") {
          setError(response.error ?? "Download failed");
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

  const toggleSource = (source: string) => {
    setSources((current) =>
      current.includes(source) ? current.filter((item) => item !== source) : [...current, source],
    );
  };

  const run = async () => {
    setLoading(true);
    setError(null);
    setManifest(null);
    try {
      const response = await api.downloadData({
        ticker: ticker.toUpperCase(),
        start,
        end,
        sources,
        price_source: priceSource,
        news_limit: newsLimit,
        filing_limit: filingLimit,
        download_text: downloadText,
        background: true,
      });
      if (response.job_id) setJobId(response.job_id);
      else setManifest(response);
    } catch (err) {
      setError(String(err));
      setLoading(false);
    }
  };

  return (
    <div className="space-y-4">
      <Card title="Real Data Downloader" eyebrow="Free public sources">
        <div className="grid gap-4 xl:grid-cols-[1.35fr_1fr]">
          <div>
            <div className="flex flex-wrap items-end gap-3">
              <label className="text-[10px] uppercase tracking-wider text-slate-500">
                Ticker
                <input
                  value={ticker}
                  onChange={(event) => setTicker(event.target.value.toUpperCase())}
                  className="mt-1 block w-28 rounded-md border border-slate-700 bg-terminal-950 px-2 py-1.5 font-mono text-sm font-semibold tracking-wider text-slate-100 outline-none focus:border-emerald-500"
                />
              </label>
              <label className="text-[10px] uppercase tracking-wider text-slate-500">
                Start
                <input
                  type="date"
                  value={start}
                  onChange={(event) => setStart(event.target.value)}
                  className="mt-1 block rounded-md border border-slate-700 bg-terminal-950 px-2 py-1.5 font-mono text-xs text-slate-200 outline-none focus:border-emerald-500"
                />
              </label>
              <label className="text-[10px] uppercase tracking-wider text-slate-500">
                End
                <input
                  type="date"
                  value={end}
                  onChange={(event) => setEnd(event.target.value)}
                  className="mt-1 block rounded-md border border-slate-700 bg-terminal-950 px-2 py-1.5 font-mono text-xs text-slate-200 outline-none focus:border-emerald-500"
                />
              </label>
              <label className="text-[10px] uppercase tracking-wider text-slate-500">
                Prices
                <select
                  value={priceSource}
                  onChange={(event) => setPriceSource(event.target.value)}
                  className="mt-1 block rounded-md border border-slate-700 bg-terminal-950 px-2 py-1.5 text-sm text-slate-200 outline-none focus:border-emerald-500"
                >
                  {["auto", "yahoo", "stooq", "yfinance"].map((item) => (
                    <option key={item} value={item}>
                      {item}
                    </option>
                  ))}
                </select>
              </label>
              <button
                onClick={run}
                disabled={loading || sources.length === 0}
                className="rounded-md bg-emerald-500/15 px-5 py-2 text-xs font-semibold text-emerald-300 ring-1 ring-emerald-500/40 hover:bg-emerald-500/25 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {loading ? "Downloading…" : "Download bundle"}
              </button>
              {loading && <Spinner label={job?.status === "running" ? "Fetching public sources…" : "Starting…"} />}
            </div>

            <div className="mt-4">
              <div className="text-[10px] uppercase tracking-wider text-slate-500">Sources</div>
              <div className="mt-2 flex flex-wrap gap-2">
                {SOURCE_OPTIONS.map((source) => (
                  <button
                    key={source}
                    onClick={() => toggleSource(source)}
                    className={cx(
                      "rounded-md border px-2.5 py-1 text-[11px] transition",
                      sources.includes(source)
                        ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                        : "border-slate-700 bg-terminal-900/50 text-slate-500 hover:text-slate-300",
                    )}
                  >
                    {source}
                  </button>
                ))}
              </div>
            </div>

            <div className="mt-4 flex flex-wrap items-end gap-4">
              <label className="text-[10px] uppercase tracking-wider text-slate-500">
                News limit
                <input
                  type="number"
                  min={5}
                  max={100}
                  value={newsLimit}
                  onChange={(event) => setNewsLimit(Number(event.target.value))}
                  className="mt-1 block w-20 rounded-md border border-slate-700 bg-terminal-950 px-2 py-1.5 font-mono text-xs text-slate-200 outline-none focus:border-emerald-500"
                />
              </label>
              <label className="text-[10px] uppercase tracking-wider text-slate-500">
                Filings limit
                <input
                  type="number"
                  min={1}
                  max={40}
                  value={filingLimit}
                  onChange={(event) => setFilingLimit(Number(event.target.value))}
                  className="mt-1 block w-20 rounded-md border border-slate-700 bg-terminal-950 px-2 py-1.5 font-mono text-xs text-slate-200 outline-none focus:border-emerald-500"
                />
              </label>
              <label className="flex items-center gap-2 pb-1 text-[11px] text-slate-400">
                <input
                  type="checkbox"
                  checked={downloadText}
                  onChange={(event) => setDownloadText(event.target.checked)}
                  className="accent-emerald-500"
                />
                Download filing text
              </label>
            </div>
            {error && <div className="mt-3 rounded border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">{error}</div>}
          </div>

          <div className="rounded-lg border border-slate-800 bg-terminal-850/40 p-3">
            <div className="text-[10px] uppercase tracking-wider text-slate-500">How to use the bundle</div>
            <p className="mt-2 text-[11px] leading-relaxed text-slate-400">
              Downloads go to <span className="font-mono text-slate-300">data/downloads/&lt;TICKER&gt;/</span>.
              Then switch the app to local mode and restart the API:
            </p>
            <pre className="mt-2 overflow-x-auto rounded border border-slate-800 bg-terminal-950 p-2 font-mono text-[10px] leading-relaxed text-emerald-300">{`$env:EQUITY_DATA_SOURCE="local"
python -m uvicorn api.main:app --port 8000`}</pre>
            <p className="mt-2 text-[10px] leading-relaxed text-slate-500">
              Local mode is strict: missing files produce empty data rather than mixing synthetic
              fixtures. Download SPY too if you want real benchmark excess returns. Historical
              analysis is limited by what you downloaded.
            </p>
            <div className="mt-3 rounded border border-amber-500/20 bg-amber-500/5 p-2 text-[10px] leading-relaxed text-amber-200/70">
              Public endpoints are unofficial unless stated. Keep request volume small, respect each
              source's terms, and do not redistribute downloaded filings/news.
            </div>
          </div>
        </div>
      </Card>

      {manifest && (
        <Card title={`${manifest.ticker} bundle`} eyebrow={`${manifest.files?.length ?? 0} files`}>
          <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
            {Object.entries(manifest.sources ?? {}).map(([source, result]: [string, any]) => (
              <div key={source} className="rounded-lg border border-slate-800 bg-terminal-850/40 p-2.5">
                <div className="flex items-center justify-between">
                  <span className="text-[10px] uppercase tracking-wider text-slate-500">{source}</span>
                  <span className={cx("rounded border px-1.5 py-0.5 text-[9px] uppercase", result.status === "ok" ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300" : "border-rose-500/30 bg-rose-500/10 text-rose-300")}>
                    {result.status}
                  </span>
                </div>
                <div className="mt-1 font-mono text-xs text-slate-300">
                  {result.rows ?? result.periods ?? result.items ?? result.documents ?? result.series?.length ?? "—"}
                  <span className="ml-1 text-[9px] text-slate-600">
                    {result.rows ? "rows" : result.periods ? "periods" : result.items ? "items" : result.documents ? "documents" : ""}
                  </span>
                </div>
                {result.error && <div className="mt-1 text-[9px] text-rose-400">{String(result.error).slice(0, 120)}</div>}
              </div>
            ))}
          </div>
          <div className="mt-3 max-h-48 overflow-auto rounded border border-slate-800 bg-terminal-950/60 p-2 font-mono text-[10px] text-slate-500">
            {(manifest.files ?? []).map((file: string) => (
              <div key={file}>{file}</div>
            ))}
          </div>
        </Card>
      )}

      <div className="grid gap-4 xl:grid-cols-[1.2fr_1fr]">
        <Card title="Saved Bundles" eyebrow={`${downloads.length} tickers`}>
          {downloads.length ? (
            <div className="space-y-2">
              {downloads.map((item) => (
                <button
                  key={item.ticker}
                  onClick={() => setManifest(item)}
                  className="w-full rounded-lg border border-slate-800 bg-terminal-850/40 p-3 text-left transition hover:border-slate-700"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-sm font-semibold text-slate-100">{item.ticker}</span>
                    <span className="text-[10px] text-slate-500">{item.files?.length ?? 0} files</span>
                  </div>
                  <div className="mt-1 text-[10px] text-slate-500">
                    {item.start} → {item.end} · prices {item.price_source} · {new Date(item.generated_at).toLocaleString()}
                  </div>
                  <div className="mt-1 flex flex-wrap gap-1">
                    {Object.entries(item.sources ?? {}).map(([source, result]: [string, any]) => (
                      <span
                        key={source}
                        className={cx(
                          "rounded border px-1.5 py-0.5 text-[9px]",
                          result.status === "ok" ? "border-emerald-500/20 text-emerald-400/80" : "border-rose-500/20 text-rose-400/80",
                        )}
                      >
                        {source}
                      </span>
                    ))}
                  </div>
                </button>
              ))}
            </div>
          ) : (
            <div className="rounded-lg border border-dashed border-slate-800 p-6 text-center text-xs text-slate-600">
              No local bundles yet. Download one above.
            </div>
          )}
        </Card>

        <Card title="Free Sources" eyebrow="Keys and caveats">
          <div className="space-y-2">
            {(catalog?.sources ?? []).map((source: any) => (
              <div key={source.id} className="rounded-lg border border-slate-800 bg-terminal-850/40 p-2.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-medium text-slate-300">{source.name}</span>
                  <span className={cx("rounded border px-1.5 py-0.5 text-[9px] uppercase", source.requires_key ? "border-amber-500/30 text-amber-300" : "border-emerald-500/30 text-emerald-300")}>
                    {source.requires_key ? "key" : "no key"}
                  </span>
                </div>
                <div className="mt-0.5 text-[10px] text-slate-500">{source.data} · {source.kind}</div>
                <p className="mt-1 text-[10px] leading-relaxed text-slate-500">{source.notes}</p>
              </div>
            ))}
          </div>
        </Card>
      </div>
    </div>
  );
}
