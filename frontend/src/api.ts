const BASE = (import.meta as any).env?.VITE_API_URL ?? "";

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail = body.detail ?? detail;
    } catch {
      /* ignore */
    }
    throw new Error(`${response.status}: ${detail}`);
  }
  return response.json() as Promise<T>;
}

export const api = {
  health: () => request<any>("/api/health"),
  config: () => request<any>("/api/config"),
  research: (payload: { ticker: string; as_of?: string | null; variant: string; include_evaluation?: boolean }) =>
    request<{ run_id: string; report: any }>("/api/research", {
      method: "POST",
      body: JSON.stringify({ include_evaluation: true, ...payload }),
    }),
  runs: (limit = 20, ticker?: string) =>
    request<{ runs: any[] }>(`/api/runs?limit=${limit}${ticker ? `&ticker=${ticker}` : ""}`),
  run: (id: string) => request<any>(`/api/runs/${id}`),
  evidence: (id: string) => request<any>(`/api/runs/${id}/evidence`),
  snapshot: (ticker: string, asOf: string) =>
    request<any>(`/api/tickers/${ticker}/snapshot?as_of=${asOf}`),
  prices: (ticker: string, asOf: string, days = 400) =>
    request<{ prices: any[] }>(`/api/tickers/${ticker}/prices?as_of=${asOf}&days=${days}`),
  predict: (ticker: string, asOf: string, horizon = "3M") =>
    request<any>("/api/ml/predict", { method: "POST", body: JSON.stringify({ ticker, as_of: asOf, horizon }) }),
  benchmarkTasks: (limit = 20) => request<any>(`/api/benchmark/tasks?limit=${limit}`),
  buildTasks: (limit = 20) =>
    request<any>(`/api/benchmark/build?limit=${limit}`, { method: "POST" }),
  runBenchmark: (payload: any) =>
    request<any>("/api/benchmark/run", { method: "POST", body: JSON.stringify(payload) }),
  benchmarkResults: (variant?: string) =>
    request<any>(`/api/benchmark/results${variant ? `?variant=${variant}` : ""}`),
  benchmarkLatest: () => request<any>("/api/benchmark/latest"),
  runAblation: (payload: any) =>
    request<any>("/api/ablation/run", { method: "POST", body: JSON.stringify(payload) }),
  ablationLatest: () => request<any>("/api/ablation/latest"),
  dataSources: () => request<any>("/api/data/sources"),
  downloads: () => request<any>("/api/data/downloads"),
  downloadData: (payload: any) =>
    request<any>("/api/data/download", { method: "POST", body: JSON.stringify(payload) }),
  job: (id: string) => request<any>(`/api/jobs/${id}`),
  stats: () => request<any>("/api/stats"),
};
