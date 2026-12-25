# Generated reports

Every file here was produced by a script in `scripts/` on 2026-11-28. Regenerate them with
the commands below to compare against your own data or configuration.

| File | Produced by | Contents |
|---|---|---|
| `benchmark_real_2026-11-28_<variant>.json` / `.csv` | `python scripts/run_benchmark.py --variants llm rag multi_agent multi_agent_verification full` | **Real data** (local bundles): 120 cases (10 tickers × 12 half-year dates, 2019-06-28 … 2024-12-31) per architecture. Summary with baselines and per-case rows. |
| `ablation_real_2026-11-28.json` | same command | One comparison row per architecture on the same 120 cases |
| `portfolio_real_2026-11-28.json` | `python scripts/run_portfolio.py reports/benchmark_real_2026-11-28_full.json reports/benchmark_real_2026-11-28_llm.json` | Portfolio simulation: Buy-rated portfolios, equal-weight universe, SPY and Hold-rated, with per-period holdings |
| `ablation_synthetic_nli.json` / `ablation_synthetic_lexical.json` | `EQUITY_DATA_SOURCE=synthetic EQUITY_VERIFIER=nli python scripts/run_ablation.py --limit 4 --out reports/ablation_synthetic_nli.json` (and `lexical`) | Synthetic-fixture ablation. It checks the evaluation code, not market performance. The API's `/api/benchmark/latest` and `/api/ablation/latest` serve these. |
| `NVDA_2019-06-28_real.md` | `EQUITY_DATA_SOURCE=local python scripts/export_report.py NVDA --as-of 2019-06-28 --out reports/NVDA_2019-06-28_real.md` | One complete research report on real data (offline LLM) |

**What the real-data results say:** the system has no measurable predictive skill.
- Its Buy/Sell calls are right as often as "always Buy".
- Buy-rated stocks did worse than Hold-rated ones.
- A portfolio of the Buy-rated stocks lost to equal-weighting the same 10 stocks.

See the main README, Part 9.

The run-history database (`data/equity_research.db`) is created by the app and is not part
of these reports.
