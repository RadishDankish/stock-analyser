# Decisions Log

Every decision made while working through `REMAINING_WORK.md` is recorded here: what was
decided, why, and whether it is a standing rule. Newest entries at the bottom.

## Standing rules (set by the project owner, 2026-11-28)

1. Keep `README.md` updated with every change.
2. Any rule Claude decides on is stated clearly to the owner.
3. No restrictions or rules are made up without telling the owner.
4. All decisions are recorded in this file.

## Conventions Claude adopted (announced to the owner)

| # | Convention | Reason |
|---|---|---|
| C1 | Work through `REMAINING_WORK.md` in its own "Suggested order" (section 4), one item at a time. | The file already prioritises: verify state first, then data, ML, NLI, benchmark, production. |
| C2 | When an item is finished, tick it in `REMAINING_WORK.md` with the date and the measured result. | Keeps the checklist the single source of progress. |
| C3 | README gets a "Verified state" subsection in Part VII that records the latest measured checks. | Rule 1; results belong next to the existing results/limitations section. |

## Log

### 2026-11-28 — Item 2.6: verify current state

- **Decision:** Run tests with the system Python 3.13.2 (`python -m pytest`) rather than creating a
  new virtualenv. **Reason:** dependencies were already installed there and the tests passed; no
  isolation problem was observed. Revisit if a dependency conflict appears.
- **Decision:** Run the frontend check as `npm run build` (the project's own script, `tsc -b && vite build`)
  using the existing `node_modules`; did not run `npm install`/`npm ci`. **Reason:** avoid changing the
  lockfile or downloading packages when the existing install already builds.
- **Result:** 31 tests passed (~13 s). Frontend build succeeded (JS ~399 kB, ~117 kB gzip).
- **Not done:** no lint (`ruff`) run, no `npm audit`; neither was in the item's scope.

### 2026-11-28 — Item 2.2 (part 1): historical news provider = GDELT

Owner chose **GDELT DOC 2.0 API** (free, no key) over Finnhub.

- **Decision:** Fundamentals provider is *not* replaced. **Reason:** SEC EDGAR companyfacts was
  already implemented and is point-in-time (first-filed date per period); the real gap was
  historical news.
- **Decision:** Store GDELT headlines in a separate file `news_gdelt.json`, not inside `news.json`.
  **Reason:** re-running the recent-news download overwrites `news.json`; a separate file keeps the
  slow historical download from being lost. `local` mode merges both files.
- **Decision:** New download source name `news_history`; added to `DEFAULT_SOURCES` (so
  `--sources all` includes it) but **not** to the API's default download list.
  **Reason:** it is slow (≈6 s per window); the UI's default download should stay quick.
- **Decision:** Window size 30 days (`--news-window-days`, API field `news_window_days`), max 250
  per window, sort `hybridrel`. **Reason:** GDELT caps a call at 250 articles; the live probe showed
  250 NVIDIA articles fill ~1 day when sorted by date, so date sorting would only cover the last
  day of each window. Relevance ranking spreads coverage across the window. Smaller windows give
  more headlines but cost more requests.
- **Decision:** Search term = company name from `profile.json` with corporate suffixes stripped
  (`NVIDIA Corporation` → `NVIDIA`), plus `sourcelang:english`; ticker only as fallback.
  **Reason:** GDELT matches article text, where tickers are rare, and it rejects very short terms
  ("The specified phrase is too short"). **Known weakness:** generic names (e.g. "Apple", "Meta")
  will pull unrelated articles; not solved yet.
- **Decision:** Rate limit = at least 5.5 s between calls, back-off 15 s → 30 s → 60 s → 120 s on
  HTTP 429, 4 attempts, then the window is recorded as failed and the download continues.
  **Reason:** GDELT's stated limit is one request per 5 s, and the probe hit repeated 429s even
  with 15 s waits.
- **Decision:** Drop any article whose date is after its window's end. **Reason:** the live probe
  returned an article seen 2024-07-01 for a window ending 2024-06-30, which would be look-ahead.
- **Decision:** Deduplicate by URL, then by lower-cased title keeping the earliest date.
  **Reason:** GDELT lists the same syndicated headline on many domains; the earliest date is the
  point-in-time correct one.
- **Decision:** Headline sentiment stays lexical (same `_sentiment` as Google News); GDELT's tone
  timeline is not used. **Reason:** replacing sentiment is a separate item (2.3).
- **Limitations accepted:** titles only (no article body); GDELT's own docs and the probe set the
  practical depth (see the live-run result below).

**GDELT live-run result (NVDA, 2026-11-28):** June 2016 window rejected by GDELT ("Invalid query
start date"); March 2017 and March 2019 windows failed with HTTP 429 after 4 attempts each
(~4.5 min per window); June 2024 window succeeded with 238 articles → 196 after dedup, on 23
distinct days.

- **Decision:** Clamp GDELT start dates to 2017-01-01 (`GDELT_EARLIEST`) and record the skipped range
  as an error message. **Reason:** earlier windows are always rejected; requesting them wastes
  rate-limited calls.
- **Decision:** Clean GDELT's tokenized titles (`$10 , 000` → `$10,000`, `IPO ?` → `IPO?`,
  `10 - for - 1` → `10-for-1`). **Reason:** observed in live data; affects readability and title dedup.
- **Conclusion:** GDELT is too unreliable from this connection to be the main history source. Kept
  as a top-up for 2024 onward.

### 2026-11-28 — Item 2.2 (part 2): FNSPID as the main historical news source

Owner asked about higher-limit alternatives, then said "get fnspid". Options compared: Finnhub free
(~60/min but ~1 year of history), Massive/Polygon free (5/min, ~2 years), Alpha Vantage (low daily
cap), FNSPID (bulk dataset, no rate limit, 1999-2023).

- **Decision:** Download only `Stock_news/All_external.csv` (5.73 GB), not `nasdaq_exteral_data.csv`
  (23.23 GB, full article text) or `Stock_price/full_history.zip` (0.59 GB).
  **Reason:** headlines + UTC timestamps are what the news agent and backtests use; prices already
  come from Yahoo/Stooq. Full text can be added later (e.g. for NLI work in item 2.3).
- **Decision:** Stream the file and store only five columns (timestamp, title, ticker, url,
  publisher), one gzip CSV per ticker, for **all** tickers, under `data/external/fnspid/`
  (git-ignored; override with `EQUITY_FNSPID_DIR`). **Reason:** no 5.7 GB copy on disk, and any
  S&P 500 ticker can be imported later without a second download.
- **Decision:** Resumable download: checkpoint = byte offset of the current ticker's first row plus
  that ticker's file size; on failure, truncate the ticker's file to the checkpoint size and resume
  with an HTTP `Range` request (5 retries, back-off up to 60 s).
  **Reason:** a 5.7 GB stream at ~2.6 MB/s takes ~35-40 min; restarting from zero after a dropped
  connection is wasteful. The live stream showed tickers recur in later sections of the file
  (A→HCA within the first 2.5%), so a ticker's earlier rows must survive a resume (truncate, not delete).
- **Decision:** Date items by their **UTC** day. **Reason:** a UTC day is never earlier than the
  US/Eastern day of the same moment, so `date <= as_of` cannot leak later news. Kept the full
  timestamp as `published_at` for a stricter "before market close" filter later.
  **Not done:** no intraday cut-off at the 16:00 ET close (same convention as the existing news code).
- **Decision:** Import into a bundle with a new source `news_fnspid` (in `DEFAULT_SOURCES`; local,
  fast) writing `news_fnspid.json`; `local` mode merges `news.json`, `news_gdelt.json` and
  `news_fnspid.json`, dropping duplicate titles. Same lexical sentiment as other news (item 2.3 will replace it).
- **Licence (stated, not a rule I invented):** FNSPID is **CC BY-NC 4.0 — non-commercial only**.
  Fine for this research prototype; must be removed or licensed if the project is used commercially.
  Recorded in README, the API source list, `data/fnspid.py` and `data/external/fnspid/_meta.json`.

**FNSPID download result (2026-11-28):** full 5,731,397,037-byte stream read (finished 11:49 UTC, 2.6-7.9 MB/s); stored
180 MB in 6,620 files (6,619 tickers + `_meta.json`); 3,252,887 headlines. Measured coverage
**2009 → June 2020** (plus one bad 1969 row); no ticker has rows after 2020. About half of the file
(from ~49%) is untagged Reuters/Bloomberg news with an empty ticker, which is skipped by design.
NVDA 3,146 rows (2011-03 → 2020-06); MSFT 0, META 0, WMT 11. The paper's "1999-2023" range
evidently includes the 23 GB `nasdaq_exteral_data.csv`, which was not downloaded.
NVDA was imported into its bundle (`news_fnspid.json`); local-mode temporal audit at 2019-06-28
shows no leakage (newest news 2019-06-27).

- **Fix:** progress lines are now printed for every 200k rows *read*, not only rows *kept*.
  **Reason:** the skipped untagged half looked like a stall in the log.
- **Fix:** the downloader now checks bytes read against Content-Length and treats a short stream as
  a dropped connection (resume). **Note:** this check did not exist during the 2026-11-28 run; that
  run ended normally, and httpx raises an error on a body shorter than Content-Length, so it is
  believed complete, but `_meta.json` from that run has no `bytes_read` field.
- **Fix (pre-existing bug):** `download_all` overwrote `manifest.json` with only the sources of the
  current run, so `--sources news_fnspid` erased NVDA's record of prices/profile/fundamentals/news/
  filings. It now merges with the existing manifest; start/end/price_source change only when prices
  are re-downloaded. NVDA's manifest was restored (prices, profile, fundamentals, news copied from the
  original manifest shown earlier in this session; filings rebuilt from `filings.json`) and carries a
  `restored_note`. Data files were never affected.
- **Open (owner's call):** whether to stream `nasdaq_exteral_data.csv` (23 GB) to cover mid-2020 → 2023
  and the missing tickers.

### 2026-11-28 — Item 2.1: ML model

Owner: "let 2.2 be as is for now, go with next remaining work". Next in the suggested order is 2.1.

- **Decision:** Train on **real local data**, not synthetic. **Reason:** a model fitted to synthetic
  fixtures says nothing about real stocks. Downloaded prices + profile + SEC fundamentals from
  2016-01-01 for the existing 10-ticker `DEFAULT_UNIVERSE` and SPY (prices from 2016 so 12-month and
  200-day features exist before the first 2018/2019 sample). NVDA's other files and manifest entries
  were kept (manifest merge fix from item 2.2).
- **Decision:** Keep the existing universe (10 tickers), 3M horizon, label "forward return > 0",
  default rolling 7-year window. **Reason:** stay within the item's scope; changes would be tuning.
- **Bug fixed (look-ahead):** `predict.py` used a registered checkpoint for *any* analysis date,
  and the safety check in `train.py` compared `trained_through` (last *feature* date) with the
  analysis date, ignoring that the last label looks 3 months further ahead. Now each bundle stores
  `labels_through` (= last row + horizon) and a checkpoint is only used when
  `labels_through <= analysis date`. Old bundles without the field get trained_through + horizon.
- **Decision:** `predict.py` scans `data/models/` and picks the **newest safe** checkpoint
  automatically; `EQUITY_ML_ARTIFACT` is an extra candidate, not required. `scripts/train_ml.py
  --yearly FIRST_YEAR` writes one checkpoint per year (labels end by 1 Jan of that year).
  **Reason:** backtests over several years need a model that existed at each date.
- **Decision:** Bundles store `data_source`; a checkpoint is skipped when it differs from the current
  `EQUITY_DATA_SOURCE`. **Reason:** found while testing: synthetic-mode runs would have applied the
  real-data model to synthetic features.
- **Decision:** Model folder configurable (`ml.model_dir` / `EQUITY_ML_MODEL_DIR`); tests point it at
  a temp folder. **Reason:** otherwise test results depend on what is in `data/models/`.
- **Result (measured, not tuned):** 300 rows, 68% positive labels; walk-forward over test years
  2021-2026 (220 rows): logistic balanced AUC 0.50 / Brier 0.306 / acc 53%; logistic unbalanced C=0.1
  AUC 0.48 / 0.254 / 64%; HGB AUC 0.47 / 0.312 / 55%; base rate Brier **0.231** / acc **66%**.
  **No model beats the base rate.**
- **Decision:** Keep the existing default (`logistic`, balanced) as registered and do **not** switch
  to the better-calibrated unbalanced variant. **Reason:** choosing a variant by its score on the
  walk-forward test years would be tuning on the test set, and none of them has skill anyway. Owner
  can decide otherwise.
- **Decision:** Every non-placeholder prediction's notes state the checkpoint's walk-forward AUC and
  Brier score and say "no ranking skill" when AUC is within 0.05 of 0.5. **Reason:** a report should
  not present a no-skill probability (e.g. 0.26) as a signal.
- **Decision:** The H100 checkbox stays open but is marked "not needed for the logistic baseline".
  Added a new open item: widen the universe before any bigger model. **Reason:** the bottleneck is
  data (300 rows), not compute.
- **Behaviour change to note:** in `local` mode, research runs now show the trained model's
  probability instead of the 0.5 placeholder (for dates from 2021 on). Synthetic mode (tests, default)
  is unchanged.
- **Not committed to git:** `data/models/` is git-ignored, so checkpoints exist only on this machine.

### 2026-11-28 — Item 2.3: NLI verifier, FinBERT sentiment, LLM second opinion, labeled sample

- **Owner approval:** downloads of `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (369 MB, MIT) and
  `ProsusAI/finbert` (438 MB, CC BY-NC-SA 4.0) into the Hugging Face cache. Owner then asked me to finish
  2.3 end to end without waiting.
- **Decision: NLI model = DeBERTa-v3-base MNLI+FEVER+ANLI.** **Reason:** trained on FEVER (fact
  verification), MIT licence, 369 MB safetensors, works on CPU. Chosen by published training data and
  size, **not** by score on our labels. The smaller `cross-encoder/nli-deberta-v3-xsmall` (MNLI/SNLI only)
  was offered as an alternative.
- **Decision: sentiment model = FinBERT.** **Reason:** the standard financial-sentiment model. Its licence
  is non-commercial, matching FNSPID's.
- **Rule: models are never downloaded at analysis time.** They load with `local_files_only=True`.
  `verification.method` and `verification.sentiment_method` default to `"auto"`: use the model if it is in
  the local cache, else the old lexical heuristic. An explicit `"nli"` / `"finbert"` without the model
  raises an error instead of silently falling back. `scripts/fetch_models.py` downloads them. Env:
  `EQUITY_VERIFIER`, `EQUITY_NLI_MODEL`, `EQUITY_SENTIMENT`, `EQUITY_SENTIMENT_MODEL`.
- **Behaviour change:** on a machine with the models cached (this one), research runs now use NLI and
  FinBERT. Citation and factuality scores drop where citations are wrong. **Runs are slower:** about
  +15-30 s per report on this CPU the first time; results are cached on disk, so a rerun of the same
  claims is faster.
- **Rule: tests pin the lexical path** (`tests/conftest.py` sets `EQUITY_VERIFIER=lexical`,
  `EQUITY_SENTIMENT=lexical`). This keeps the other 49 tests fast and model-independent.
  `tests/test_nli.py` covers the NLI path with a fake scorer, plus one real-model test that is skipped
  when the model isn't cached.
- **Decision: how a chunk citation is checked with NLI.** premise = chunk text + "Published on <date>."
  (the citation's own metadata); hypothesis = the claim's text without system annotations ("Catalyst:",
  "Negative event:", "<Name> Risk:" prefixes, "with sentiment +0.20" suffixes); long chunks are split into
  ~1,400-character sentence windows and the best-entailed window decides. Supported if P(entailment) is at
  least 0.5 (default, not tuned). **Reason:** without the date, "X was reported on D" can never be
  entailed. Annotations are the system's own computed values, which a news chunk cannot contain.
- **Decision: numbers stay a hard gate.** Under NLI, every non-date number in the claim must appear in the
  chunk; otherwise the score is capped at 0.3. **Reason:** NLI models are unreliable with numbers.
  Computed-metric citations keep the deterministic check unchanged.
- **Decision: the lexical heuristic is kept unchanged** as the fallback and as the baseline. It has a known
  bug: dates count as unmatched numbers, so verbatim headlines like "Nvidia To Partner With Volvo On
  Self-Driving Trucks" score 0.53 and fail. I did not fix it, so the comparison is against the real old
  behaviour.
- **Fix: news events cited the wrong article.** `agents/news.py` took the top-1 retrieval hit for the
  event title. Recurring titles ("reported quarterly results") then cited another quarter's article.
  It now takes the top 5 and prefers the one published on the event's date. NLI found this bug (the
  lexical check scored these 0.66-0.85 and accepted them). The labeled sample was built **before** the
  fix, so it contains these natural wrong-citation cases.
- **LLM second opinion:** implemented (`rag/second_opinion.py`) but **off by default and never run for
  real**, because no API key is configured. It applies to chunk citations with P(entailment) in
  [0.2, 0.8] or with numbers. The model is pinned to `gpt-4o-mini-2024-07-18`, the snapshot the API
  reports is recorded, and answers are cached on disk by (model, claim, evidence). Its verdict replaces the
  NLI decision for those citations. `LLMClient.chat` gained an optional `model` argument.
- **Labeled sample (important caveat): the labels are drafted by me (Claude), not by a human.**
  - `evaluation/labels/claims.jsonl`: 278 pairs. 150 are drafted by me, from 9 pipeline runs (6 on real
    FNSPID-era data, 3 synthetic). 128 are constructed negatives (swapped evidence, changed number,
    shifted date).
  - `headline_sentiment.jsonl`: 90 random FNSPID headlines, drafted labels.
  - The guideline is in `evaluation/labels/README.md`. Every row has `label_source`, and results are
    reported per source.
  - The checkbox "validate against a human-labeled sample" is marked partly done ([~]) until a person
    reviews the labels.
- **Corrections after the first evaluation:** relabeled c0269 as supported (the swap landed on an
  identical risk paragraph), and removed c0179 and c0229 (the perturbation only changed an ignored
  sentiment annotation). The builder is fixed so neither can happen again. Before the correction NLI
  scored 0.939, after it 0.950.
- **Design was not blind:** I designed the premise and annotation rules while looking at pipeline output
  for NVDA 2019 and synthetic AAPL 2024, which are in the sample. No thresholds were tuned on the labels.
- **Result (measured):**

  | Claims (278) | Accuracy | Catch rate (not supported) | Supported kept |
  |---|---:|---:|---:|
  | Lexical | 0.547 | 0.376 | 0.796 |
  | NLI | **0.950** | **0.994** | 0.885 |

  NLI's 13 false alarms, all synthetic:
  - 7: it can't map "Q1 2023" to "quarter ended 2023-03-31";
  - 6: risk statements that paraphrase the filing loosely (supply chain, customer concentration)
    score below 0.5.

  It missed 1 negative (c0183, a competition claim cited to a quarterly-results article). On the 138 real-data pairs it scored 138/138.

  | Headlines (90) | Accuracy | Macro F1 |
  |---|---:|---:|
  | Lexical | 0.533 | 0.372 |
  | FinBERT | **0.678** | **0.664** |
- **New open items:**
  - rephrase event claims so quarter names match period-end dates;
  - fix the unfilled `${revenue}` template text in the synthetic news fixtures;
  - get the labels human-reviewed.
- **Pre-existing, not fixed:** `tests/test_rag_evidence.py` fails when run alone (the DB isn't
  initialised: "no such table: store_meta"). It passes in the full suite.
- **Local data change:** to build the sample I imported FNSPID headlines into the local bundles
  (`news_fnspid.json`, git-ignored) for AAPL, AMD, TSLA, AMZN, GOOGL, AVGO and WMT, alongside NVDA.
  Local-mode research runs for these tickers now include those headlines for dates up to mid-2020.
- **Docs/UI:** README (evidence model, measured accuracy, NLI ablation table, model setup, env vars,
  limitations, roadmap), `.env.example`, `requirements.txt` (optional torch/transformers) and the
  frontend About text are updated. The frontend build still succeeds.

### 2026-11-28 — Item 2.2: 100+ case benchmark (real data)

- **Decision: run on real data (`local` bundles), not synthetic.** **Reason:** the item exists because the
  README's results are synthetic. Universe: the 10 tickers already downloaded for the ML work (AAPL MSFT NVDA
  AMZN GOOGL META AMD AVGO TSLA WMT). Dates: 12 half-year ends, 2019-06-28 … 2024-12-31, which gives
  **120 cases**. 2024-12-31 is the last date with a complete 12-month outcome. System variant `full`; NLI
  verifier and FinBERT (the configured default here); offline LLM (no key).
- **Fix found while preparing it, new rule: news events must be at most 180 days old**
  (`research.news_lookback_days`, default 180). Before, the news agent took the latest 10 headlines before
  the date however old they were, so a 2022 AAPL report presented June 2020 FNSPID headlines as "Recent
  News & Events". **Side effect:** synthetic runs now get 4-5 events instead of 10, so the README's
  synthetic ablation tables were re-run.
- **Decision: always report a baseline next to accuracy.**
  - Directional accuracy of Buy/Sell calls is compared with "always Buy" on the same cases.
  - Excess return vs SPY is broken down by rating (Buy minus Hold).
  - Confidence calibration is compared with a constant forecast at the hit rate.
  - ML AUC/Brier is compared with the base rate.
  - **Reason:** large caps mostly rose in 2019-2025, so a Buy-heavy system looks accurate without skill.
- **Decision: cluster bootstrap over dates for 95% intervals.** **Reason:** the 10 stocks on one date share
  the market move, so 120 cases are far from 120 independent observations. Resampling dates (12 clusters)
  gives honest, wide intervals. Overlapping 6M/12M windows add further dependence that this does not remove.
- **Known coverage limits (stated, not fixed):**
  - news exists only for 2019 to mid-2020 (FNSPID) and not at all for MSFT/META;
  - SEC filing text exists only for NVDA;
  - peers outside the 10 downloaded tickers (e.g. DELL, TSM, INTC) have no local data;
  - ML probabilities exist only for 2021+ dates, because earlier dates have no leakage-safe checkpoint.
- **Fix (pre-existing bug):** `run_ablation(tickers=..., dates=...)` ignored those arguments when calling
  `run_benchmark`. They are now passed through.
- New: `scripts/run_benchmark.py`, `evaluation/benchmark_analysis.py`, `tests/test_benchmark_analysis.py`.
- **Result (measured 2026-11-28, `reports/benchmark_real_2026-11-28.json`):**
  - **Run:** 120/120 cases, 0 errors, 3.5 min. Only 16 cases had news within 180 days, so NLI
    rarely had text to check.
  - **Ratings:** 81 Buy, 38 Hold, 1 Sell.
  - **Directional accuracy of Buy/Sell calls vs "always Buy" on the same 82 cases:**

    | Horizon | Calls | Always Buy |
    |---|---:|---:|
    | 3M | 50.0% (CI 31–68%) | 51.2% |
    | 6M | 72.0% | 73.2% |
    | 12M | 78.0% | 79.3% |

    The −1.2-point edge is the single Sell (AMZN 2022-12-31, which rose).
  - **Buy minus Hold excess return vs SPY:** 3M −5.1 pts, 6M −11.6 pts, 12M −36.7 pts
    (CI −73 to −4.5). This is driven by TSLA (8 Holds) and NVDA (3 Holds); without them Buy and
    Hold are about equal.
  - **Calibration:** confidence 0.60 vs hit rate 0.50; ECE 0.10; Brier 0.256 vs 0.250 constant.
  - **ML:** 90 cases, AUC 0.50, Brier 0.310 vs 0.250 base rate.
  - **Judges:** mean 96.6, range 93–98.
  - **Conclusion: no measurable skill.** Reported as is; I changed nothing in the rating logic,
    because tuning on these 120 cases and then quoting them would be in-sample.
- **New open items:** investigate the rating logic (Buy-heavy; Holds were the winners); make the judges
  penalise thin evidence; news coverage.
- **Synthetic ablation re-run** after the news window. Lexical: multi-agent citation 96.7, overall 98.1
  (was 95.9 / 98.0). NLI: 88.8 / 95.4 (was 84.7 / 94.1). README tables updated.
- `reports/benchmark_real_2026-11-28.json/.csv` are checked into `reports/` (README there updated).
  Tests: 69 passed.

### 2026-11-28 — Item 2.4: real-data ablation and portfolio simulation

- **Scope:** the owner said "Move to 2.4 ablation". Item 2.4 has two boxes, the real-data ablation and a
  portfolio simulation, and I did both.
- **Decision: the ablation reuses the benchmark cases.** `scripts/run_benchmark.py --variants llm rag
  multi_agent multi_agent_verification full` runs all 5 architectures on the same 120 real-data cases and
  writes `reports/benchmark_real_<date>_<variant>.*` plus `reports/ablation_real_<date>.json`. Each variant
  gets the same baselines as the benchmark (always Buy, Buy-minus-Hold, calibration).
- **Portfolio simulation design (`evaluation/portfolio.py`, `scripts/run_portfolio.py`):**
  - Rebalance at each benchmark date using only the ratings issued on that date.
  - Buy at that day's close (last trading day on or before the date, same as the backtests).
  - Weights drift until the next rebalance; 10 bps cost per unit of turnover.
  - Cash when nothing is selected.
  - The last holding period runs one more half-year (2024-12-31 → 2025-06-30).
  - Strategies:
    - `buy_rated`: equal-weight the Buy-rated stocks;
    - `universe_ew`: equal-weight all 10 stocks, ignoring ratings (**the fair baseline**);
    - `spy`: SPY buy-and-hold;
    - `hold_rated`: diagnostic.
  - Sharpe uses the configured risk-free rate (4.5%) for the whole period, a simplification.
  - Prices are Yahoo split-adjusted closes. Checked: no jump at NVDA's 2024 or TSLA's 2020 split.
- **Caveat, stated wherever results appear: the universe is chosen with hindsight.** The 10 tickers
  are today's mega-caps, so every strategy on them beats SPY by a lot. Excess vs SPY measures survivorship
  bias, not skill. Only comparisons inside the universe (Buy-rated vs equal-weight) say anything about the
  ratings.
- **Ablation result (measured, 600 runs, 0 errors):**
  - `llm` and `rag` rate 54 Buy / 66 Hold, with 3M directional accuracy 42.6% = "always Buy" 42.6%.
  - The multi-agent variants rate 81/38/1, with 50.0% vs 51.2%.
  - Verification and debate change only completeness (80.5 → 95.9) and not a single rating.
  - Higher judge scores went with a worse Buy-minus-Hold spread (−23.2 pts for `llm` vs −36.7 for
    `full` at 12M; both intervals are wide).
- **Portfolio result (2019-06-28 → 2025-07-03, 10 bps):**

  | Strategy | CAGR |
  |---|---:|
  | Buy-rated, full | +37.1% |
  | Buy-rated, llm/rag | +34.9% |
  | Equal-weight all 10 | **+42.0%** |
  | Hold-rated | +55.5% |
  | SPY | +15.2% |

  The full system's Buy portfolio won 3 of 12 half-years against equal-weight, mean −2.1% per period
  (bootstrap CI −7.4% to +3.9%). **Conclusion: following the ratings did not help; it probably hurt,
  though the interval includes zero.**
- **Not changed:** rating logic and judges. The findings are recorded as open items (rating logic,
  thin-evidence judges, point-in-time universe). Tuning against these same cases would make the numbers
  meaningless.
- `REMAINING_WORK` 2.2 "replace synthetic README results" is now ticked: Part VII leads with real-data
  results, and the synthetic tables remain below, labelled as machinery checks.
- Tests: 74 passed. New: `evaluation/portfolio.py`, `scripts/run_portfolio.py`, `tests/test_portfolio.py`;
  `--variants` in `scripts/run_benchmark.py`; `ablation_row` / `ablation_markdown` in
  `evaluation/benchmark_analysis.py`.

### 2026-11-28 — Item 2.5: production readiness dropped (owner decision)

- **Owner decision (verbatim):** "dont make this production this can simply work on laptop as personal project
  so if u are thinking like that roll back", and "no need for auth".
- **Result:**
  - All of 2.5 (auth, Redis queue, Postgres/pgvector, OpenTelemetry, E2E tests and CI) is marked dropped in
    `REMAINING_WORK.md`.
  - The README roadmap no longer lists them, and the limitations now say "by design" instead of "not yet".
- **Nothing to roll back:** no code was written and no packages were installed for 2.5. I had only surveyed
  the code and asked about installing redis/fakeredis/psycopg/opentelemetry-sdk, which was not approved and
  not done.
- **Left as is:** the existing `Dockerfile` and `docker-compose.yml` (pre-existing, not production work from
  this session), and the README interview-prep answers about production design, which are explanations,
  not plans.
- **Rule from now on:** treat this as a single-user laptop project. Don't propose production hardening
  unless the owner asks.

### 2026-11-28 — Cleanup: remove unfinished functionality, LLM via the Antigravity CLI

- **Owner request:** "is this good enough project if something is remaining remove that functionality". Owner's
  choices:
  - remove the GDELT news fetcher, the GPU/H100 model hook, and the Dockerfile and compose file;
  - keep the LLM second opinion;
  - for the LLM: "use antigravity cli installed on laptop its free".
- **Backup:** every file deleted or changed in this step was first saved to
  `backups/before_cleanup_2026-11-28.zip` (git-ignored). The project has no git history, so this is the
  only way back.
- **Removed:**
  - **GDELT:** fetcher code, `news_history` source, `--news-window-days`, the API source entry, the
    `news_gdelt.json` merge and `tests/test_gdelt.py`. No GDELT data had ever been saved here.
  - **GPU hook:** `ml.device` and the H100 integration plan in `ml/README.md`. The checkpoint contract and
    leakage rules stay, because they describe the current CPU model.
  - **Docker:** `Dockerfile`, `docker-compose.yml`, `.dockerignore`.
- **Decision: the OpenAI HTTP provider is replaced by the Antigravity CLI** (`llm.provider = "antigravity"`,
  `agy -p … --output-format json --sandbox --disable-slash-commands --model <m>`). **Reason:** the
  OpenAI path was never run (no key), which is exactly the unfinished functionality the owner asked to
  remove, while `agy` is installed and free.
  - Calls run from an empty folder under `.cache/agy_workdir` with `--sandbox`, so the agent has no project
    files to read or change.
  - Answers are cached on disk by (model, prompt).
  - Cost is recorded as $0 (free plan). Token counts come from the CLI's JSON and include about 10k tokens
    of agent overhead per call.
  - Default model: `gemini-3.8-flash-low`, the fastest listed (about 10 s per call in testing).
- **Rule: the default provider stays `offline`.** Tests and the 120-case benchmark would take hours with
  about 10 s per LLM call. Turn it on with `EQUITY_LLM_PROVIDER=antigravity`.
- **Second opinion:** now uses `agy` with a JSON schema (structured output). Pinned model:
  `gemini-3.8-flash-low`. `agy` model ids carry no dated snapshot, so "pinned" means this exact model id.
- **Honesty fix:** the `llm` and `rag` ablation variants were labelled "Single LLM …", but the baseline
  agents never call an LLM. They are relabelled "Single analyst + structured data / + RAG"; the variant
  keys are unchanged.
- **Bug fixes:**
  - the synthetic between-quarter "reported quarterly results" item (unfilled `${revenue}` / `{period}`
    text) is replaced by an investor-day item;
  - synthetic earnings events are named "results for the quarter ended <date>" instead of "Q1 2024", which
    NLI could not match and which mislabels fiscal quarters.
- **Live LLM measurement (Antigravity, `gemini-3.8-flash-low`, NVDA local 2019-06-28):**
  - 4 LLM calls; 81.9 s vs 30.2 s offline.
  - 43,374 input and 1,794 output tokens; $0.
  - Rating and judge scores unchanged, because the LLM only writes prose.
- **Second-opinion measurement:** 138 of the 278 labeled pairs trigger it. NLI alone scores 0.950; NLI
  plus second opinion scores 0.957. It fixed 2 of NLI's 14 errors, at about 23 min of calls. **Decision:**
  keep it off by default. The gain is small and the cost in time is large.

### 2026-11-28 — Split-adjustment bug (found by reading the LLM's prose) and full re-run

- **Bug:** the LLM summary said NVDA traded at "a P/E of 0.77" in June 2019. Local prices are Yahoo's
  adjusted close, adjusted for **every** split up to the download date, but SEC EPS and share counts were
  adjusted only for splits **before the analysis date**. So P/E and market cap were off by the product of all
  later splits: 40× for NVDA in 2019, and wrong for AAPL, AMZN, GOOGL, TSLA, AVGO and WMT too.
- **Fix:** `data/providers._split_factor` now scales per-share facts by all splits after the period end. This
  changes units only (price/EPS and price × shares are invariant to splits), so no future information enters.
  New test: `test_split_factor_matches_fully_adjusted_prices`. Sanity checks:

  | Case | P/E | Market cap |
  |---|---:|---:|
  | NVDA 2019-06 | 30.8 | $100B |
  | AAPL 2019-06 | 15.9 | $889B |
  | MSFT 2022-06 | 25.8 | |
  | NVDA 2023-06 | 214 | |
- **Re-run (all real-data numbers in the README are post-fix):**
  - **ML:** walk-forward AUC 0.505, Brier 0.304 (base rate 0.231).
  - **Benchmark and ablation:**
    - multi-agent ratings 81 Buy / 38 Hold / 1 Sell (unchanged mix);
    - 3M directional accuracy 48.8% vs "always Buy" 50.0%;
    - Buy − Hold 12M excess −40.5 pts (CI −75 to −6), driven by TSLA and NVDA. Without them, Buy +18.5%
      vs Hold +15.1%.
    - Confidence 0.60 vs hit rate 0.49, ECE 0.11.
    - ML in the benchmark: AUC 0.47 (90 cases).
    - `llm` / `rag` baselines: 47 Buy / 73 Hold, 42.5% = "always Buy".
  - **Portfolio:** Buy-rated (full) +36.1% CAGR vs equal-weight +42.0%, won 3/12 half-years (mean −2.5% per
    period, CI −8.1% to +3.7%).
  - **Conclusion unchanged:** no skill. The split bug was not what made the ratings Buy-heavy.

### 2026-11-28 — Folder cleanup

- **Removed** (all saved first to `backups/cleanup_removed_2026-11-28.zip`):
  - `reports/benchmark_real_2026-11-28.json/.csv`: duplicate of the `_full` run, and pre-fix;
  - `reports/ablation.json` and `reports/benchmark_full.json`: stale synthetic outputs from 2026-11-04;
  - `reports/NVDA_2024-06-30.md`: stale example report;
  - `notebooks/evaluation_walkthrough.ipynb`: a 3-cell stub repeating the scripts;
  - `frontend/tsconfig.tsbuildinfo`;
  - all `__pycache__` folders and `.pytest_cache`;
  - old live-mode cache folders under `.cache/` (documents, financials, news, prices, profiles).
- **Added:** `reports/ablation_synthetic_{nli,lexical}.json` and `reports/NVDA_2019-06-28_real.md`
  (real data, fixed valuations).
- **API:** `/api/benchmark/latest` and `/api/ablation/latest` now read
  `reports/ablation_synthetic_nli.json` (falling back to lexical) instead of the deleted files.
- **Kept on purpose:**
  - `autonomous_multi_agent_equity_research.md` (the owner's original project spec);
  - `data/equity_research.db` (the app's run history, git-ignored);
  - the NLI/LLM/second-opinion caches (they make reruns fast);
  - `backups/`.
- **Dependencies:** removed `xgboost` and `python-multipart` from `requirements.txt`; nothing imports them.
- **README rewritten** as a beginner-to-interview teaching guide (owner request), in 13 parts:
  - the big picture;
  - running the project;
  - a finance crash course;
  - the Python/backend technologies;
  - the AI technologies;
  - ML and statistics;
  - the pipeline with its formulas;
  - the API, frontend, MCP and tests;
  - the measured results;
  - the bug stories;
  - the tradeoffs;
  - interview Q&A;
  - limitations, a glossary and a cheat sheet.

  All numbers are post-split-fix. The old README is saved at `backups/README_before_rewrite_2026-11-28.md`.

### 2026-11-30 — LLM provider: Antigravity CLI removed, OpenRouter added (owner decision)

- **Owner request (verbatim):** "remove antigravity cli instead use openrouter for llm."
- **Backup:** `backups/before_openrouter_2026-11-30.zip` holds the files changed in this step.
- **Removed:** the `agy` subprocess provider, its `llm.cli` setting and `EQUITY_LLM_CLI`, the
  `.cache/agy_workdir` folder, and the old LLM and second-opinion caches (their keys include the old
  model, so they could never be reused). `tests/test_llm_antigravity.py` is replaced by
  `tests/test_llm_openrouter.py`.
- **Added:** OpenRouter (`llm.provider = "openrouter"`), the OpenAI-compatible
  `POST {base_url}/chat/completions`.
  - The key comes from `OPENROUTER_API_KEY` (env or `.env`).
  - Requests ask for `"usage": {"include": true}`, so the cost in USD is recorded per call.
  - The model that actually answered (`body.model`) is recorded in the trace.
  - JSON-schema output goes through `response_format`.
  - Answers are cached by (model, prompt, schema).
  - Errors fall back to the deterministic text.
  - `LLMClient` accepts an `httpx` transport so tests use a fake server.
  - The only header added besides auth is a generic `X-Title: equity-research-local`; no personal
    details are sent.
- **Decision: default model `google/gemma-4-31b-it:free`.** **Reason:** free, supports JSON-schema
  output, from a major lab. Checked against OpenRouter's public model list on 2026-11-30. Free models are
  rate-limited; `anthropic/claude-haiku-5.5` ($0.10 / $0.50 per million tokens) is noted as a cheap paid
  option. The second-opinion model is the same default.
- **Rule unchanged:** the default provider stays `offline`.
- **Not verified live:** no OpenRouter key is configured on this machine, so no real call has been made.
  The earlier LLM measurements (latency, tokens, second-opinion accuracy 0.957) were made with the
  Antigravity CLI and are labelled as such in the README and REMAINING_WORK until re-measured.
- Tests: 73 passed.

### 2026-12-25 — Put on GitHub (owner request: "commit this to github")

- Git repo initialised on `main`; one initial commit (152 files, about 2 MB), pushed to
  https://github.com/RadishDankish/stock-analyser.
- **Decision: the repo is private.** **Reason:** it is the least exposing default and easy to change. Also,
  `evaluation/labels/` contains FNSPID headlines (CC BY-NC 4.0), which is fine to keep in a private repo but
  worth a thought before making it public. The owner can switch it with `gh repo edit --visibility public`.
- **Not committed (by `.gitignore`):** downloaded data (`data/downloads/`, `data/external/`), ML checkpoints
  (`data/models/`), the SQLite database, `.cache/`, `backups/`, `node_modules/`, `frontend/dist/`, `.env`.
  A scan for API-key patterns found nothing in the committed files.
- **2026-12-25, later:** the owner first said "Keep it private", then "ok make it public". The repo is now
  **public**. It still includes the short FNSPID headlines in `evaluation/labels/` (CC BY-NC 4.0, non-commercial).
