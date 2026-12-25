# Remaining Work: closed out 2026-11-28

Status of every item from the original list. **No unfinished functionality remains.** Each item
is in one of three states:
- **done**, with a measured result;
- **removed**, by owner decision;
- **a stated limitation**: something the project honestly does not do, with no half-built code
  behind it.

The details and the reasons are in `DECISIONS.md`.

Legend: `[x]` done · `[-]` removed / not planned (owner decision)

## 2.1 ML model
- [x] Train the walk-forward model (`scripts/train_ml.py --source local --yearly 2021`).
  - Real data: 10 tickers, 300 rows.
  - After the split-adjustment fix: walk-forward AUC 0.505, Brier 0.304 vs 0.231 for the base
    rate. **No skill**, and stated as such in every prediction.
- [x] Register checkpoints. `data/models/` holds one checkpoint per year plus the latest.
  `ml/predict.py` picks the newest one whose labels end before the analysis date (look-ahead
  bug fixed).
- [x] Switch `ml/predict.py` from the placeholder to the trained model; tests updated.
- [-] Larger GPU/H100 model. Removed 2026-11-28 by owner decision; the CPU model is enough for
  this data size.

## 2.2 Real data
- [x] Historical fundamentals and news: SEC EDGAR fundamentals (point-in-time) and FNSPID
  headlines (2009 → mid-2020).
  - The GDELT fetcher was removed (HTTP 429s, never produced data).
  - The mid-2020 → 2024 news gap is a stated limitation.
- [x] 100+ case benchmark: 120 real-data cases, 0 errors. **No skill:**
  - directional accuracy equals "always Buy";
  - Holds beat Buys;
  - overconfident.
- [x] Replace synthetic README results with measured real-data results.
- [x] Record real cost and latency with an LLM: measured 2026-11-28 with the Antigravity CLI
  (4 calls; 81.9 s vs 30.2 s offline; $0).
  - That provider was removed 2026-11-30 and replaced by **OpenRouter**.
  - **Not yet re-measured with OpenRouter:** no key is configured on this machine. The code
    records cost, tokens and latency per call automatically once `OPENROUTER_API_KEY` is set.
- [x] Split-adjustment bug fixed (P/E and market cap were off by the size of every later
  split); all real-data results were re-run.

## 2.3 Judges and verification
- [x] NLI claim verifier (DeBERTa-v3 MNLI/FEVER/ANLI, CPU) on 278 labeled pairs: accuracy 0.950
  vs 0.547 lexical.
- [x] LLM second opinion: pinned model, cached, JSON-schema output, off by default.
  - Measured with the Antigravity CLI on the same 278 pairs: accuracy 0.957, with 138 calls taking
    about 23 minutes.
  - It now runs through OpenRouter (default `google/gemma-4-31b-it:free`) and has not been
    re-measured on that provider.
- [x] FinBERT headline sentiment: macro-F1 0.664 vs 0.372 lexical on 90 headlines.
- [x] Judge-accuracy sample, guideline and script (`evaluation/labels/`,
  `scripts/eval_judges.py`). Stated limitation: the labels were drafted by Claude, not
  reviewed by a person.
- [x] Quarter-name mismatch: synthetic events are now named by period end.
- [x] Unfilled synthetic template text: fixed.

## 2.4 Evaluation scope
- [x] Portfolio simulation (`evaluation/portfolio.py`). The Buy-rated portfolio made +36.1%
  CAGR vs +42.0% for equal-weighting the same 10 stocks.
- [x] Real-data ablation: 5 architectures × the same 120 cases. None beats "always Buy".

## 2.5 Production readiness
- [-] Auth, job queue, Postgres/pgvector, OpenTelemetry, E2E/CI, Docker: removed or not planned.
  This is a personal laptop project (owner decision 2026-11-28).

## 2.6 Verification of current state
- [x] Test suite: 72 passed. The frontend build succeeds.

## Stated limitations (for any write-up or interview)

- **No predictive skill.** The ratings, the ML model and the Buy portfolio do not beat simple
  baselines on 2019–2025 real data.
- **The rating logic is Buy-heavy:** 81 of 82 Buy/Sell calls are Buy. Its Holds (TSLA, AMD,
  NVDA) were among the biggest winners.
- **Judges grade how a report is built, not whether its calls were right.** Scores stay at
  93–98 even when a case has no news or filing text.
- **Thin real evidence:**
  - news covers 2009 → mid-2020 only (16 of 120 benchmark cases have recent headlines);
  - SEC filing text exists only for NVDA;
  - free data sources are unofficial.
- **Small, biased universe:** 10 mega-caps chosen with hindsight, so excess return vs SPY is
  survivorship bias.
- **Unreviewed labels:** the judge-accuracy labels were drafted by Claude and are not
  human-reviewed.
- **By design:** single-user laptop app with SQLite, in-memory jobs, no auth and no CI.

## Disclaimer

Research prototype for learning and evaluation only. Not investment advice.
