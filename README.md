# Autonomous Multi-Agent Equity Research & Evaluation System

A personal research project that runs on one laptop. You give it a stock ticker and a date in
the past. A team of software "agents" researches that company using only information
available on that date. It writes a full research report with a Buy/Hold/Sell rating, checks
every claim against its sources, and then grades itself. Because the date is in the past, the
system can also check what actually happened afterwards.

> **The honest one-line result:** the engineering works, and every claim it makes is checked.
> On 120 real cases from 2019 to 2024 its stock calls had **no predictive skill**: they were
> no better than always saying "Buy". That measured, documented negative result is a large
> part of what makes the project interview-worthy.

This README is written as a **course**. It assumes you are a beginner. Each section explains
**what** a thing is, **why** this project uses it, **how** it is used (with file names), and
**what an interviewer might ask**. Read it top to bottom once, then use Part 12 (interview
prep) and Part 13 (cheat sheet) for revision.

---

## Table of contents

- [How to study this guide](#how-to-study-this-guide)
- [Part 1: The big picture](#part-1-the-big-picture)
- [Part 2: Run it yourself](#part-2-run-it-yourself)
- [Part 3: Finance crash course](#part-3-finance-crash-course)
- [Part 4: Python and backend technologies](#part-4-python-and-backend-technologies)
- [Part 5: AI technologies (LLMs, agents, RAG, NLI, FinBERT)](#part-5-ai-technologies)
- [Part 6: Machine learning and statistics](#part-6-machine-learning-and-statistics)
- [Part 7: The pipeline, stage by stage](#part-7-the-pipeline-stage-by-stage)
- [Part 8: API, frontend, MCP and tests](#part-8-api-frontend-mcp-and-tests)
- [Part 9: Results (measured, not claimed)](#part-9-results)
- [Part 10: Bugs found and what they taught](#part-10-bugs-found-and-what-they-taught)
- [Part 11: Design decisions and tradeoffs](#part-11-design-decisions-and-tradeoffs)
- [Part 12: Interview preparation](#part-12-interview-preparation)
- [Part 13: Limitations, glossary and cheat sheet](#part-13-limitations-glossary-and-cheat-sheet)

---

## How to study this guide

| If you have… | Read |
|---|---|
| 30 minutes | Part 1, the pitches in Part 12.1, the results in Part 9 |
| One evening | Parts 1, 3, 7, 9, 10 and 12 |
| A weekend | Everything, running the commands in Part 2 as you go |

Three habits help:

1. **Run things.** Part 2 has copy-paste commands. Seeing a report appear makes the rest
   concrete.
2. **Open the files mentioned.** Every concept points to a file (for example
   `rag/evidence.py`). Skim it after reading the explanation.
3. **Say the answers out loud.** Interviews test whether you can *explain*, not whether you can
   recognise.

Two companion files are worth knowing:
- **`DECISIONS.md`:** every decision made while building, with dates and reasons. It is great
  material for "why did you…?" questions.
- **`REMAINING_WORK.md`:** the status of every planned item.

---

# Part 1: The big picture

## 1.1 The problem

**Equity research** means studying a company to decide whether its stock is worth buying.
Analysts at banks read financial statements, news and filings, compute ratios, compare the
company with its competitors (peers), weigh risks, and write a report with a rating.

Many "AI stock pickers" just ask a chatbot "is NVIDIA a good buy?". That has three problems:

1. **Hallucination:** a language model can confidently invent numbers.
2. **No sources:** you cannot check where a claim came from.
3. **No evaluation:** nobody measures whether the advice was right.

This project is built around the opposite idea: **evaluation first**. It asks:

- Are the numbers correct?
- Does each claim have a source, and does that source really support it?
- Is the reasoning consistent with the evidence?
- Did the system use only information that existed on the analysis date?
- In hindsight, were the calls any good, and better than a simple baseline?

## 1.2 The single most important idea: point-in-time (no look-ahead)

Imagine you test a strategy on 30 June 2019. If your program accidentally reads a news story
from August 2019, or a financial report that was published in September 2019, it "knows the
future". Its results will look brilliant and mean nothing. This mistake is called
**look-ahead bias**, and it is the most common way backtests lie.

This project enforces "point-in-time" everywhere:

- Financial statements are filtered by their **filing date**, the day the public could read
  them, not the end of the period they describe.
- News is filtered by publication date (`date <= as_of`). FNSPID headlines are dated by their
  UTC day, which is never earlier than the US date, so a late-evening story cannot sneak in a
  day early.
- Document search (RAG) only returns chunks published on or before the analysis date.
- An ML checkpoint is used only if every label it was trained on ended before the analysis
  date (Part 10 tells the story of a bug here).
- An audit (`evaluation/temporal.py`) asks every data source (prices, financials, news,
  filings) for data as of the date and flags anything dated later. The factuality judge also
  penalises future-dated events in a report.

If you remember one thing for the interview, remember this section.

## 1.3 What happens in one run (a story)

You ask: *"Research NVDA as of 2019-06-28."*

1. **Planner** writes a research plan and loads the company profile.
2. **Ingestion** gathers documents (filings, news) available on 2019-06-28, splits them into
   chunks and indexes them for search.
3. **Fundamental agent** computes about 20 ratios from SEC financial data (growth, margins,
   ROIC, debt) and scores the business 0–100.
4. **Technical agent** computes price indicators (moving averages, RSI, MACD, momentum) and
   scores the chart.
5. **News agent** pulls headlines from the previous 180 days, scores their sentiment with
   FinBERT, and turns them into "events".
6. **Peer agent** compares NVDA with competitors (AMD, AVGO, …) and scores relative valuation.
7. **Risk agent** lists risks (valuation, leverage, growth, margins, execution, geopolitics)
   with severities.
8. **Bull and Bear agents** each build the strongest case for and against.
9. **Debate agent** looks for contradictions between the specialists.
10. **Synthesis agent** combines the scores into one weighted score, gives a rating (Buy ≥ 65,
    Sell ≤ 40, otherwise Hold) and a confidence, and writes the executive summary.
11. **Verification agent** checks every claim against its cited evidence:
    - numbers are recomputed;
    - text claims are checked with an NLI model.
12. **Judges** grade the report on five dimensions: factuality, citation quality, reasoning,
    completeness and consistency.
13. **Evaluation** looks at what happened next. It measures the 3, 6 and 12-month returns vs
    the S&P 500 (SPY), checks whether the call was right, and reads the ML model's
    probability that the stock goes up.

Every number in the report comes from code, not from a language model. An optional LLM
(through OpenRouter) can rewrite the summaries in nicer prose, but it never changes a number
or the rating.

## 1.4 Architecture

```text
                         ┌───────────────── React UI (frontend/) ─────────────────┐
                         │  Research · Runs · Data · Benchmark · Ablation · About  │
                         └───────────────────────────┬────────────────────────────┘
                                                     │ HTTP (JSON)
                                   ┌─────────────────▼─────────────────┐
                                   │      FastAPI backend (api/)       │
                                   └─────────────────┬─────────────────┘
                                                     │
   ┌─────────────────────────────── Research engine (agents/workflow.py) ───────────────────────────────┐
   │  LangGraph DAG: planner → ingestion → fundamental → technical → news → peer → risk                  │
   │                 → bull → bear → debate → synthesis → verification                                   │
   └───────┬──────────────────────────┬──────────────────────────────┬──────────────────────────────────┘
           │                          │                              │
   ┌───────▼────────┐        ┌────────▼─────────┐           ┌────────▼──────────┐
   │ Data layer      │        │ RAG (rag/)       │           │ Judges (judges/)  │
   │ data/providers  │        │ chunk + embed +  │           │ + evaluation/     │
   │ synthetic/local │        │ hybrid search +  │           │ backtest, bench,  │
   │ /live, SEC, news│        │ NLI verification │           │ ablation, portf.  │
   └───────┬────────┘        └────────┬─────────┘           └────────┬──────────┘
           │                          │                              │
           └──────────────► SQLite (database/) + caches (.cache/) ◄──┘
                                    ML (ml/): features → walk-forward logistic model
```

## 1.5 Folder map

| Folder / file | What lives there |
|---|---|
| `agents/` | One file per agent, plus `graph.py` (LangGraph wiring), `workflow.py` (the engine that runs everything) and `baselines.py` (simpler single-analyst variants) |
| `tools/` | Pure calculations: financial ratios, technical indicators, news events, sentiment, SEC helpers, a tool registry |
| `rag/` | Retrieval-augmented generation: chunking/storage (`store.py`), embeddings, retrieval, claim verification (`evidence.py`, `nli.py`) and the LLM second opinion |
| `judges/` | The five judges and the report assembly (`base.py`) |
| `evaluation/` | Backtests, benchmark, ablation, portfolio simulation, calibration, temporal audit, judge accuracy and labeled samples (`labels/`) |
| `ml/` | Feature building, walk-forward training, prediction |
| `data/` | Data providers (synthetic / local / live), the downloader, FNSPID news importer, cache helper. Downloaded bundles live in `data/downloads/` (git-ignored). |
| `core/` | Settings (`config.py`), data models (`schemas.py`), LLM client (`llm.py`), local Hugging Face model loader (`hf.py`), tracing, utilities |
| `database/` | SQLite schema (`migrations/`) and the repository class that saves runs |
| `api/main.py` | FastAPI app: all HTTP endpoints, background jobs, serves the built frontend |
| `frontend/` | React + TypeScript + Tailwind single-page app built with Vite |
| `mcp_server/` | An MCP server exposing the data tools to other AI assistants |
| `scripts/` | Command-line entry points (download data, run research, benchmark, train, evaluate) |
| `tests/` | 72 pytest tests |
| `configs/default.json` | Default settings (weights, thresholds, models) |
| `reports/` | Generated results (benchmarks, ablations, portfolio, an example report) |
| `DECISIONS.md` / `REMAINING_WORK.md` | Decision log and project status |
| `autonomous_multi_agent_equity_research.md` | The original project specification |

---

# Part 2: Run it yourself

## 2.1 Install

You need Python 3.10+ and Node.js 18+ (this machine uses Python 3.13 and Node 22).

```powershell
pip install -r requirements.txt
cd frontend; npm install; cd ..
```

Optional extras:
- **Local AI models** (Part 5.4): `pip install torch transformers`, then
  `python scripts/fetch_models.py`. This is about 0.8 GB, downloaded once.
- **Optional LLM prose:** an OpenRouter account and API key (free models exist).

## 2.2 Run the tests (always a good first step)

```powershell
python -m pytest -q
```

Expected: **72 passed** in about 30–40 s. Tests force synthetic data and a temporary database,
so they never touch your real files.

## 2.3 Run one research report from the command line

```powershell
python scripts/run_research.py NVDA --as-of 2024-06-30
```

By default this uses **synthetic data**: realistic but made-up numbers generated
deterministically, so it works offline and always gives the same answer. To use real
downloaded data:

```powershell
$env:EQUITY_DATA_SOURCE="local"
python scripts/run_research.py NVDA --as-of 2019-06-28
```

To save the report as Markdown: `python scripts/export_report.py NVDA --as-of 2019-06-28 --out my_report.md`.
A real example is in `reports/NVDA_2019-06-28_real.md`.

## 2.4 Run the web app

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000> for the app or <http://127.0.0.1:8000/docs> for the
auto-generated API documentation. For frontend development with hot reload, also run
`npm run dev` inside `frontend/` and open <http://127.0.0.1:5173>. Vite forwards `/api` calls
to port 8000. `npm run build` produces `frontend/dist/`, which FastAPI then serves on port 8000.

## 2.5 Download real data

```powershell
python scripts/download_data.py SPY --start 2016-01-01 --sources prices
python scripts/download_data.py AAPL MSFT NVDA AMZN GOOGL META AMD AVGO TSLA WMT --start 2016-01-01 --sources prices,profile,fundamentals
python scripts/fetch_fnspid.py                     # historical headlines, one 5.7 GB stream → 180 MB kept
python scripts/download_data.py NVDA --sources news_fnspid
```

Data goes to `data/downloads/<TICKER>/` (prices, profile, SEC fundamentals, splits, news).
Use it with `EQUITY_DATA_SOURCE=local`.

## 2.6 Train the ML model and run the big evaluations

```powershell
python scripts/train_ml.py --source local --yearly 2021
python scripts/eval_judges.py                       # verifier and sentiment accuracy on labeled samples
python scripts/run_benchmark.py                     # 120 real cases (local data)
python scripts/run_benchmark.py --variants llm rag multi_agent multi_agent_verification full
python scripts/run_portfolio.py reports/benchmark_real_2026-11-28_full.json
```

## 2.7 Optional: LLM prose via OpenRouter

Put your key in a `.env` file in the project folder (git-ignored; loaded at start-up) or set it in
your shell, then switch the provider on:

```powershell
$env:OPENROUTER_API_KEY="<your key>"
$env:EQUITY_LLM_PROVIDER="openrouter"
python scripts/run_research.py NVDA --as-of 2019-06-28
```

The agents then ask the model (default `google/gemma-4-31b-it:free`; change it with
`EQUITY_LLM_MODEL`) to rewrite four summaries. The default provider is `offline`.

---

# Part 3: Finance crash course

You cannot explain this project without these terms. Each one is used somewhere in the code.

## 3.1 Stocks, prices and returns

- **Stock / share:** a small piece of ownership in a company. **Ticker:** its short code
  (NVDA = NVIDIA).
- **Price:** what one share costs on the market. **Close price:** the last price of the day.
- **Return:** how much the price changed, as a percentage:
  `return = end_price / start_price − 1`. From $100 to $110 is +10%.
- **Forward return:** the return *after* the analysis date. The system never sees it while
  researching; the evaluation uses it afterwards as the "answer key".
- **Benchmark (SPY):** an exchange-traded fund tracking the S&P 500, the 500 largest US
  companies. It represents "the market".
- **Excess return:** `stock return − SPY return`. Beating the market means positive excess
  return.

## 3.2 Stock splits and adjusted prices

A **split** gives shareholders more shares at a lower price, with value unchanged. In a 10-for-1
split a $1,200 share becomes ten $120 shares. Price charts are usually **split-adjusted**, which
means past prices are divided by later splits so the chart has no fake cliff.

**Why this matters here:** if prices are adjusted but earnings-per-share are not, ratios such as
P/E become nonsense. This project had exactly that bug (Part 10.1).

## 3.3 Financial statements (from SEC filings)

US public companies file reports with the **SEC** (Securities and Exchange Commission):

- **10-K:** the annual report. **10-Q:** the quarterly report.
- **Filing date vs period end:** a quarter might end on 31 March but be filed on 1 May. Before
  1 May nobody knew those numbers, so point-in-time code uses the **filing date**.
- **SEC EDGAR companyfacts:** a free JSON API with every reported number (XBRL facts). The
  downloader uses it in `data/downloader.py`.

Key quantities:

| Term | Meaning | Simple example |
|---|---|---|
| Revenue | Money from selling products | $10B of chips sold |
| Gross profit / margin | Revenue − cost of making the product; margin = ÷ revenue | 60% margin = 60 cents per $1 left after production |
| Operating income / margin | Gross profit − running costs (R&D, salaries) | |
| Net income | Final profit after everything, including tax | |
| EPS | Earnings per share = net income ÷ shares | |
| Free cash flow (FCF) | Cash from operations − capital spending | Real cash the business generates |
| TTM | Trailing twelve months: sum of the last 4 quarters | Smooths out seasonality |
| YoY growth | Year-over-year change | Q2 2019 vs Q2 2018 |

## 3.4 Valuation and quality ratios

| Ratio | Formula | Intuition |
|---|---|---|
| Market cap | price × shares outstanding | Total value of the company on the market |
| P/E | price ÷ EPS (TTM) | How many dollars you pay for $1 of yearly profit. High = expensive or high expected growth. |
| P/S | market cap ÷ revenue (TTM) | Useful when profits are small |
| EV/EBITDA | (market cap + debt − cash) ÷ EBITDA | Valuation that includes debt; EBITDA ≈ operating profit before depreciation |
| ROIC | operating profit after tax ÷ invested capital | How well the company turns invested money into profit |
| Debt/equity | debt ÷ shareholders' equity | Leverage, i.e. financial risk |
| Current ratio | current assets ÷ current liabilities | Can it pay short-term bills? |

All of these are computed in `tools/financial_data.py`. Each metric object stores its formula
string, so a report can cite exactly how a number was calculated.

## 3.5 Technical indicators (price-pattern signals)

Computed in `tools/technical_indicators.py` from daily prices:

- **SMA (simple moving average):** the average price over the last N days. "Price above its
  200-day SMA" is a classic uptrend signal.
- **EMA:** a moving average that weights recent days more.
- **MACD:** EMA(12) − EMA(26), compared with its own 9-day EMA ("signal line"). Above the signal
  line counts as bullish momentum.
- **RSI(14):** a 0–100 oscillator; above 70 is "overbought", below 30 is "oversold".
- **Momentum:** the return over the last 3 or 6 months.
- **Volatility:** the standard deviation of daily returns × √252 (252 trading days per year);
  how bumpy the ride is.
- **Max drawdown:** the worst peak-to-trough fall, e.g. −45%.

## 3.6 Portfolio and risk measures

- **Portfolio:** a collection of stocks with weights. **Equal-weight:** each stock gets the
  same share of the money.
- **Rebalancing:** resetting weights on schedule; here every 6 months.
- **Turnover:** how much of the portfolio is traded at a rebalance. Trading costs money; the
  simulation charges 10 basis points (0.10%) per unit of turnover.
- **CAGR:** compound annual growth rate, the average yearly return including compounding.
- **Sharpe ratio:** (annual return − risk-free rate) ÷ annual volatility. Return per unit of risk.
- **Tracking error / information ratio:** volatility of the return *difference* vs the
  benchmark, and excess return per unit of tracking error.
- **Survivorship bias:** testing only on companies that are successful *today*. This project's
  10 stocks are today's giants, so any strategy on them "beats the market". Part 9 explains why
  only within-universe comparisons are fair.

## 3.7 Ratings

- **Buy:** expect it to do well.
- **Hold:** neutral.
- **Sell:** expect it to do badly.

A rating is **directionally correct** if a Buy went up, or a Sell went down, over the horizon.
Holds are not scored for direction.

---

# Part 4: Python and backend technologies

## 4.1 Python itself

**What:** a general-purpose language and the standard for data and AI work.

**Features this codebase uses (worth recognising):**
- **Type hints** (`def score(x: float) -> str:`) document intent and let tools catch mistakes.
  `from __future__ import annotations` makes hints cheap to evaluate.
- **dataclasses** (`@dataclass`), e.g. `LLMResponse` in `core/llm.py`: lightweight classes that
  only hold data.
- **Context managers** (`with session() as conn:`) guarantee cleanup, such as closing a database
  connection even after an error. `database/db.py` builds one with `@contextmanager`.
- **`functools.lru_cache`:** memoises a function, e.g. `get_settings()` so settings load once.
- **`httpx`:** an HTTP client, used to call the OpenRouter API and the free data sources.
- **`threading`:** the API runs long jobs in background threads.
- **`pathlib.Path`:** safe, cross-platform file paths.

**Interview Qs:**
- *Why type hints in Python?* They are readable contracts, help editors and linters, and
  Pydantic uses them for validation.
- *What is a context manager?* An object with `__enter__`/`__exit__` that sets something up and
  always tears it down.

## 4.2 Pydantic (data models)

**What:** a library that turns type-hinted classes into validated data models.

**Why here:** reports, claims, citations, metrics and settings all cross boundaries: agents,
the database, JSON for the API, and the frontend. Pydantic guarantees their shape and converts
to and from JSON for free.

**How:** `core/schemas.py` defines `Claim`, `Citation`, `ResearchReport`, `JudgeScore`,
`MLPrediction` and more. `core/config.py` defines `Settings`, loaded from
`configs/default.json` and overridden by environment variables (`EQUITY_*`).

**Interview Q:** *Why not plain dicts?* Dicts allow typos and missing fields that fail
silently. Models fail loudly and early, and they document the data.

## 4.3 pandas and numpy

**What:**
- **numpy:** fast arrays and math.
- **pandas:** tables (DataFrames) with labelled columns and time-series tools.

**How:** price history is a DataFrame. Indicators use `rolling().mean()` for SMAs and
`ewm()` for EMA, RSI and MACD. Backtests slice by date. The portfolio simulation builds a wide
table of closes (one column per ticker) and multiplies by weights.

**Formula example (volatility):** `returns.std() * sqrt(252)`.

**Interview Q:** *What is a rolling window?* A calculation over the last N rows, recomputed for
each row. The first N−1 rows have no value (`min_periods`), so early data cannot fake a signal.

## 4.4 HTTP, REST and FastAPI

**HTTP basics:** a client sends a request (a method such as GET or POST, a URL and an optional
JSON body) and the server returns a status code (200 OK, 404 Not Found, 422 invalid input,
500 error) and a body.

**REST:** a style where URLs name resources (`/api/runs/{run_id}`) and methods say what to do
(GET reads, POST creates or starts something).

**FastAPI:** a Python web framework. You write normal functions with type hints, and FastAPI:
- validates input with Pydantic (bad input gets an automatic 422);
- serialises output to JSON;
- generates interactive docs at `/docs` (OpenAPI).

**How here (`api/main.py`):**
- `POST /api/research` runs a report. It can run in the background and return a `job_id`.
- `GET /api/jobs/{job_id}` polls a background job.
- `GET /api/runs` and `/api/runs/{id}` (plus `/traces` and `/evidence`) serve history and
  details.
- `/api/tickers/{t}/prices` and `/snapshot` serve chart data.
- `/api/data/*` downloads bundles and lists sources.
- `/api/ml/*` handles prediction, training and model info.
- `/api/benchmark/*` and `/api/ablation/*` run evaluations and show saved results.
- `/api/health`, `/api/config` and `/api/stats` report status.

Long jobs run in a **thread** with an in-memory job dictionary protected by a lock. That is
simple and fine for one user on one laptop; jobs vanish if the server restarts (by design).

**Interview Qs:**
- *Why FastAPI over Flask?* Built-in validation, async support, automatic docs and type-driven
  code.
- *What would change for many users?* A real job queue, a server database and auth. These are
  deliberately not done (Part 11).

## 4.5 SQLite and full-text search (FTS5)

**What:** SQLite is a complete SQL database stored in a single file, with no server to install.
**FTS5** is its built-in full-text search engine; it ranks text matches with **BM25**.

**Why here:** zero setup, one file, fast enough for one user, and easy to delete and
recreate. It is perfect for a laptop project.

**How:**
- `database/migrations/*.sql` define tables: `runs`, `agent_traces`, `judge_scores`,
  `documents`, `chunks`, `chunks_fts` (FTS5), `claims`, `citations`, `benchmark_*`,
  `ml_predictions`.
- `database/db.py` saves and loads runs. It turns on **WAL** mode (write-ahead logging), so
  reads don't block writes, and foreign keys.
- `rag/store.py` stores document chunks with their embeddings (as binary blobs) and their
  publication dates for point-in-time filtering.

**BM25 in one sentence:** it scores a document higher when it contains the query's rare words,
with diminishing returns for repeats and a penalty for very long documents.

**Interview Q:** *When would you move off SQLite?* Many concurrent writers, several servers, or
very large vector search. Not needed here.

## 4.6 Configuration and environment variables

`configs/default.json` holds the defaults. Environment variables override them (see the table
in Part 13.4), for example `EQUITY_DATA_SOURCE=local`. `.env.example` lists them all.
**Why:** the same code runs in tests (synthetic, offline), for real analysis (local data), or
with an LLM, without editing code.

## 4.7 Caching

`data/cache.py` is a tiny disk cache: one pickle file per key, named by a SHA-256 hash, with an
optional expiry. Caches live in `.cache/` (git-ignored):
- `nli/`: NLI results, keyed by (model, premise, hypothesis);
- `llm/`: LLM answers, keyed by (model, prompt);
- `second_opinion/`: second-opinion verdicts, keyed by (model, claim, evidence).

**Why:** reruns become fast and **reproducible**, because the same inputs give the same stored
answers.

## 4.8 The data layer and data modes

`data/providers.py` gives every agent the same functions (`price_frame`, `get_financials`,
`get_news_items`, `get_company_profile`, `get_sec_documents`), whatever the source:

| Mode (`EQUITY_DATA_SOURCE`) | Source | When to use |
|---|---|---|
| `synthetic` (default) | `data/synthetic.py`: deterministic fake companies, prices, filings and news | Tests, demos, offline work |
| `local` | Downloaded bundles in `data/downloads/<TICKER>/` | Real-data analysis and benchmarks |
| `live` | yfinance + SEC directly | Quick look at today's data (best effort) |
| `auto` | Try live, fall back to synthetic | |

**Why an abstraction layer?** Agents never know where data comes from, which makes them
testable. Local mode never silently falls back to fake data: missing data comes back empty and
is labelled `local-missing`.

**Real sources used** (all free, no key):
- Yahoo chart endpoint and Stooq: prices.
- SEC EDGAR companyfacts and submissions: fundamentals and filings.
- Google News RSS: recent headlines.
- FNSPID (a research dataset on Hugging Face, CC BY-NC 4.0): historical headlines.
- FRED: macro series.

**FNSPID details** (`data/fnspid.py`): the file is 5.7 GB. It is streamed over HTTP, never fully
saved, and split into one small gzip file per ticker. If the download breaks, it resumes from a
saved byte offset using an HTTP **Range request**. Measured coverage: 3.25 million headlines,
2009 → June 2020, uneven across tickers (NVDA 3,146; MSFT and META 0).

---

# Part 5: AI technologies

## 5.1 Large language models (LLMs)

**What:** a model trained on huge amounts of text to predict the next word. It can write fluent
text, summarise and follow instructions.

**Weaknesses that shaped this design:**
- It can **hallucinate**: invent facts and numbers.
- It is not deterministic.
- It is slow and sometimes costly.

**This project's rule: "compute first, narrate second."** Every number, score and rating is
computed by Python. An LLM is optional and only rewrites summaries from facts it is given
("use ONLY the supplied facts"). If the LLM is off or fails, a deterministic template text is
used. So the system works with no LLM at all, and that is the default.

**How (`core/llm.py`):**
- `LLMClient.chat()` calls **OpenRouter**, one API in front of hundreds of models (OpenAI,
  Anthropic, Google, open models). It uses the OpenAI-compatible format:
  `POST https://openrouter.ai/api/v1/chat/completions` with
  `{"model": ..., "messages": [{"role": "system"}, {"role": "user"}]}` and the key as a
  `Bearer` token from `OPENROUTER_API_KEY`.
- The response gives:
  - the answer;
  - token counts;
  - the exact model that answered (recorded in the trace);
  - the cost in USD, because the request asks for `"usage": {"include": true}`.
- For **structured output** the request adds `response_format` with a JSON schema, so the model
  must answer with JSON that matches it.
- **Default model:** `google/gemma-4-31b-it:free`. It is free and supports JSON schemas, but free
  models are rate-limited. Any OpenRouter model id works through `EQUITY_LLM_MODEL`; a cheap
  paid option is `anthropic/claude-haiku-5.5`.
- Answers are cached by (model, prompt, schema). Network or provider errors fall back to the
  deterministic text, and the trace records the error.

**Interview Qs:**
- *How do you stop an LLM inventing numbers?* Don't let it produce them. Compute in code, give it
  only the facts, verify the claims afterwards, and keep a deterministic fallback.
- *What is structured output?* Forcing the model to answer in JSON matching a schema, so code
  can parse it reliably.

## 5.2 Agents and orchestration (LangGraph)

**What is an "agent" here?** A unit of work with one responsibility. It reads a shared context
(`ResearchContext` in `agents/base.py`), computes something, and writes results back: scores,
claims with citations, report sections and traces. Here agents are mostly **deterministic
analysts**, not free-roaming LLM agents. That is a deliberate choice for reliability and
reproducible benchmarks.

**LangGraph** is a library for describing workflows as a **graph**: nodes are steps and edges
define order. `agents/graph.py` builds a DAG (directed acyclic graph):

```text
planner → ingestion → fundamental → technical → news → peer → risk → bull → bear → debate → synthesis → verification
```

Turning verification or debate off gives the ablation variants (Part 7.9). A sequential
fallback runs the same steps without LangGraph.

**Tracing:** each agent runs inside `ctx.tracker.trace(...)`, which records latency, tokens,
inputs and outputs. The UI shows these traces.

**Interview Qs:**
- *Why multi-agent instead of one big prompt?* Separation of concerns. Each agent is small and
  testable, specialists can disagree, and that disagreement is preserved and measured.
- *Why a fixed order instead of letting an LLM decide?* Reproducibility and debuggability for
  evaluation. Dynamic planning is a possible extension.

## 5.3 RAG: retrieval-augmented generation

**What:** instead of trusting what a model "remembers", you **retrieve** relevant documents and
base claims on them, with citations.

**The steps in this project (`rag/`):**

1. **Chunking** (`store.py`): split documents into overlapping pieces (900 characters with a
   120-character overlap), so a fact near a boundary is not cut in half.
2. **Embedding** (`embeddings.py`): turn text into a vector, a list of numbers, so similar text
   gives similar vectors. This project uses a dependency-free **hashing embedder**:
   - each word (weight 1.0), word pair (0.6) and 3-letter piece (0.25) is hashed into one of
     512 positions, with a random +/− sign from the hash;
   - the vector is normalised.

   It is deterministic and offline. It is weaker than a neural embedder, and that is accepted.
3. **Indexing:** chunks, embeddings and publication dates go into SQLite; the text also goes
   into FTS5.
4. **Hybrid retrieval** (`store.search`):
   `score = 0.55 × cosine(query, chunk) + 0.45 × BM25 score + 0.06 × source quality`, keeping
   only chunks with `published_at <= analysis date`.
   - Cosine similarity catches paraphrases.
   - BM25 catches exact terms like tickers.
   - Source quality prefers SEC filings (1.0) over news (0.5).
5. **Citations:** each claim stores the chunk it came from (`Citation` in `core/schemas.py`).

**Interview Qs:**
- *Why hybrid search?* Keyword search misses paraphrases; vector search misses exact names and
  numbers. Together they are more robust.
- *What is cosine similarity?* The angle between two vectors. 1 means the same direction (very
  similar), 0 means unrelated.

## 5.4 NLI: checking claims against evidence

**What:** **Natural Language Inference** asks, given a *premise* (evidence) and a *hypothesis*
(claim), whether the premise **entails**, **contradicts**, or is **neutral** towards the
claim. It is a classifier with three outputs that sum to 1.

Example:
- Premise: "Nvidia To Partner With Volvo On Self-Driving Trucks. Published on 2019-06-18."
- Claim: "Nvidia To Partner With Volvo On Self-Driving Trucks was reported on 2019-06-18."
- Result: entailment 0.98.
- Change the claim's date to 2024-05-16 and the result becomes contradiction 0.99.

**The model:** `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (369 MB, MIT licence). It is a
DeBERTa-v3 transformer fine-tuned on three NLI datasets:
- **MNLI:** general NLI;
- **FEVER:** fact verification against Wikipedia, which is close to our task;
- **ANLI:** adversarial examples, which make it robust.

It runs on CPU through Hugging Face `transformers` and `torch` (`core/hf.py`). Files load only
from the local cache, so nothing is downloaded during an analysis.

**How a citation is checked** (`rag/evidence.py`, `rag/nli.py`):

1. **Premise** = the cited chunk + "Published on <date>." The date comes from the citation's own
   metadata, which lets claims such as "X was reported on D" be checked at all.
2. **Hypothesis** = the claim with system annotations removed ("Catalyst:", "Competition Risk:",
   "with sentiment +0.20"). Those are the system's own computed labels, which no news article
   could contain.
3. **Long chunks** are split into ~1,400-character sentence windows. The window with the highest
   entailment decides.
4. **Number gate:** NLI models are bad at arithmetic, so every non-date number in the claim must
   also appear in the evidence. Otherwise the score is capped at 0.3.
5. **Decision:** supported if P(entailment) ≥ 0.5. A claim whose citations only contradict it is
   marked "Contradicted by cited evidence".
6. **Computed citations** (numbers derived from statements) skip NLI. The value is recomputed
   and must match within 2%.

If the model is not installed, a **lexical fallback** runs:
`0.45 × word overlap + 0.35 if numbers match + 0.20 if the quote is present`, supported if
≥ 0.55. That was the original method; Part 9.1 shows how much worse it is.

**Batching and caching:** all (window, claim) pairs of a report are scored in one batch, sorted
by length to reduce padding, and cached on disk.

**Interview Qs:**
- *Why not just ask an LLM to fact-check?* NLI is local, fast, free, deterministic and measurable.
  The LLM is used only as an optional second opinion for uncertain cases.
- *What is a transformer?* A neural network that uses "attention" to relate every word to every
  other word. DeBERTa is a BERT-family encoder good at understanding (not generating) text.
- *What is fine-tuning?* Taking a pretrained model and training it further on a specific labeled
  task.

## 5.5 The LLM second opinion

For citations where NLI is unsure (entailment between 0.2 and 0.8) or the claim contains
numbers, `rag/second_opinion.py` can ask the LLM. It uses a pinned model, a JSON schema, and
answers "supported", "not_supported" or "contradicted". Answers are cached. It is **off by
default**: it improved accuracy only from 0.950 to 0.957 on the labeled sample, while costing
about 23 minutes for 138 calls.

## 5.6 FinBERT: headline sentiment

**What:** `ProsusAI/finbert` is a BERT model fine-tuned on financial news sentences (Financial
PhraseBank). It labels each headline positive, negative or neutral.

**How (`tools/sentiment.py`):** score = P(positive) − P(negative), in [−1, 1]. Above +0.15 the
event is "positive impact"; below −0.15 it is "negative". Synthetic fixtures keep their designed
sentiment. Without the model, a 20-word keyword list is used.

**Why a model?** On 90 labeled headlines the word list scored macro-F1 0.37 (it called most
headlines neutral); FinBERT scored 0.66. The licence (CC BY-NC-SA) is non-commercial, which is
fine for a personal project.

## 5.7 Judges: grading the report

`judges/` has five automated graders (0–100):

| Judge | Formula (simplified) |
|---|---|
| Factuality | 100 × (0.55 × numeric accuracy + 0.25 × claim support + 0.10 × no future dates + 0.10 × correct company identity) |
| Citation | 100 × (0.30 × precision + 0.20 × recall + 0.30 × entailment rate + 0.10 × primary-source share + 0.10 × coverage) |
| Reasoning | starts at 100, with penalties when conclusions contradict scores, theses lack evidence, or the rating doesn't follow the weighted score |
| Completeness | share of required sections and artefacts present |
| Consistency | 100 minus penalties for hidden disagreements, rating/evidence conflicts and numeric mismatches |

Overall = weighted average (0.30 / 0.25 / 0.20 / 0.15 / 0.10); "pass" if ≥ 70.

**Important honest point:** judges grade *how the report was built*, not *whether the call was
right*. On real data they score 93–98 even when the calls were no better than chance (Part 9).

---

# Part 6: Machine learning and statistics

## 6.1 The ML task

**Question:** given what is known on date *t*, will this stock's return over the next 3 months
be positive? This is **binary classification** (label 1 = up, 0 = down).

- **Features** (`ml/features.py`): momentum (1/3/6/12 months), RSI, MACD, volatility, drawdown,
  volume ratio, price vs 200-day SMA, revenue and EPS growth, margins, ROIC, P/E, P/S,
  EV/EBITDA, debt/equity, and market momentum. All are computed only from data available on *t*.
- **Samples:** quarter-ends 2019–2026 × 10 tickers = 300 rows; 68% have label 1.

## 6.2 Data leakage and walk-forward validation

**Leakage** means information from the future (or from the test set) gets into training. Two
traps here:

1. **Features** must use only data published by *t* (handled by the providers).
2. **Labels look forward.** The label for 2024-09-30 uses prices up to 2024-12-28. A model
   trained with that row "knows" prices up to 2024-12-28, so it must not be used for an analysis
   on 2024-11-01. Each checkpoint therefore stores `labels_through` and is used only when
   `labels_through <= analysis date`.

**Walk-forward validation** (`ml/train.py`): train on years before Y, test on year Y, then move
forward one year. It never shuffles randomly, because random splits leak the future into
training for time series.

`scripts/train_ml.py --yearly 2021` saves one checkpoint per year, so a 2023 analysis uses a
model that existed in 2023.

## 6.3 The models

- **Logistic regression** (the default): a weighted sum of features passed through a sigmoid
  function to give a probability. It is simple, fast, hard to overfit, and readable.
  `class_weight="balanced"` stops it predicting only the majority class.
- **HistGradientBoosting:** many small decision trees added up. It is more flexible, and so more
  prone to overfitting small data.

## 6.4 Metrics (know these cold)

- **Accuracy:** share of correct predictions. Misleading when classes are unbalanced: 68% "up"
  means always saying "up" gives 68%.
- **AUC (ROC area under curve):** the probability that a random positive example gets a higher
  score than a random negative one. **0.5 = no skill (coin flip)**, 1.0 = perfect. It measures
  ranking, independent of the threshold.
- **Brier score:** the mean of (predicted probability − outcome)². Lower is better. Always
  compare it with the **base-rate Brier**, which you get by predicting the historical up-rate
  every time.
- **Calibration / ECE (expected calibration error):** when the model says 70%, does it happen
  about 70% of the time? ECE is the average gap across confidence bins. **Reliability table:**
  confidence bins vs actual hit rate.

## 6.5 Baselines (the honest yardstick)

A number alone means nothing; compare it with the obvious simple strategy:

| Claim | Baseline used here |
|---|---|
| "My calls are 78% right" | "Always Buy" on the same cases (also 79%) |
| "Buy-rated stocks returned X%" | Hold-rated stocks; equal-weighting all stocks |
| "My model's Brier is 0.30" | Base-rate Brier (0.23) |
| "Confidence 60% is calibrated" | Constant forecast at the actual hit rate |

## 6.6 Confidence intervals and the bootstrap

- **Bootstrap:** to estimate uncertainty, resample your data with replacement thousands of times,
  recompute the statistic each time, and take the 2.5th and 97.5th percentiles as a 95% interval.
- **Cluster bootstrap:** the 10 stocks on one date share the same market move, so they are not
  10 independent observations. `evaluation/benchmark_analysis.py` resamples **whole dates**,
  which gives honest, wider intervals.
- **Overlapping windows:** consecutive 12-month outcomes overlap, which adds more dependence.
  This is noted as a caveat.

## 6.7 Never tune on the test set

If you try ten model variants and report the best test score, the result is optimistic: you
selected on noise. This project kept the pre-registered default model and **did not change the
rating logic after seeing benchmark results**. Changing it and re-quoting the same 120 cases
would be in-sample.

---

# Part 7: The pipeline, stage by stage

## 7.1 Planner (`agents/planner.py`)
Writes a task list for the run and loads the company profile.

## 7.2 Ingestion (`rag/ingestion.py`)
Collects SEC documents and news available on the date, then chunks, embeds and stores them.
Switching data modes clears a ticker's documents, so synthetic and real text never mix (tracked
in `store_meta`).

## 7.3 Fundamental agent (`agents/fundamental.py`)
It computes the metrics in `tools/financial_data.py` and scores them:

```text
score = 50
      + clamp(revenue_growth × 180, −18, +22)
      + clamp(eps_growth × 70, −10, +14)
      + clamp((gross_margin − 0.35) × 60, −10, +10)
      + clamp((operating_margin − 0.15) × 100, −10, +14)
      + clamp((fcf_margin − 0.08) × 120, −10, +12)
      + clamp((roic − 0.10) × 120, −8, +14)
      − leverage penalty if debt/equity > 0.6
```

"Clamp" limits each term so no single metric dominates. Stance: ≥ 62 positive, ≤ 38 negative,
otherwise neutral. Every metric becomes a **numeric claim with a computed citation**: the value,
the period and the formula.

## 7.4 Technical agent (`agents/technical.py`)
```text
trend    = 50 ± 15 (price vs 200-day SMA) ± 10 (SMA20 vs SMA50) ± 10 (MACD vs signal)
momentum = 50 + clamp(3M return × 250, ±25) + clamp(6M return × 120, ±15) ± 8 (RSI extremes)
volume   = 50 + 10 if volume expanding, −5 if contracting
score    = 0.55 × trend + 0.30 × momentum + 0.15 × volume
```

## 7.5 News agent (`agents/news.py`, `tools/news.py`)
- Takes headlines from the **last 180 days** (`research.news_lookback_days`) and keeps the 10
  newest.
- Scores sentiment with FinBERT and makes events.
- Each event cites **its own article**: retrieval returns the top 5 hits and prefers the one
  published on the event's date (Part 10.3).
- News score = 50 + 45 × mean sentiment + 3 × (positive events − negative events).

## 7.6 Peer agent (`agents/peer.py`)
Compares growth, margins, ROIC, P/E, P/S and EV/EBITDA with peers from `configs/default.json`,
using percentile ranks, and produces the **Valuation** score. Peers without downloaded data are
skipped.

## 7.7 Risk agent (`agents/risk.py`)
Builds a risk register (valuation, financial/leverage, business/growth, margin, execution,
geopolitical, competition, regulatory, …). Each risk has a severity from 0.1 to 0.9 driven by
metrics; for example, valuation risk rises when P/E is far above peers. Text risks cite
retrieved filing passages.

## 7.8 Bull, Bear, Debate and Synthesis
- **Bull and Bear** build the best case for and against from the computed facts and events.
- **Debate** flags contradictions, e.g. "fundamentals positive but valuation negative", and
  lists key assumptions and missing information.
- **Synthesis** (`agents/synthesis.py`) combines the five area scores:

  ```text
  overall = 0.35 Fundamental + 0.20 Valuation + 0.15 Technical + 0.18 Risk + 0.12 News
  rating  = Buy if overall ≥ 65 · Sell if ≤ 40 · otherwise Hold
  confidence = mean(agent confidences) − 0.18 × disagreement, clamped to [0.15, 0.92]
  ```

  Disagreement is the spread of the agents' stances. More disagreement means lower confidence.

## 7.9 Verification and judges
The verification agent runs `CitationVerifier` over all claims (Part 5.4) and writes the
"Evidence & Verification" section:
- claims checked and citation coverage;
- precision, recall and entailment rate;
- numeric accuracy;
- contradicted claims and the verifier method used.

The judges then score the report (Part 5.7).

**Ablation variants** (`agents/workflow.py`):

| Variant | What runs |
|---|---|
| `llm` (label "Single analyst + structured data") | One analyst function with no retrieval; no LLM call despite the historical key name |
| `rag` ("Single analyst + RAG") | Same, plus retrieved citations |
| `multi_agent` | The graph without debate or verification |
| `multi_agent_verification` | Plus debate and verification |
| `full` | The full system (currently identical to the one above) |

## 7.10 Evaluation layer (`evaluation/`)
- **`backtest.py`:** forward 3/6/12-month return, SPY return, excess return, volatility,
  drawdown, Sharpe and directional correctness for each report.
- **`temporal.py`:** audits every data source for look-ahead (nothing dated after the analysis
  date).
- **`calibration.py`:** reliability tables, ECE and Brier score.
- **`benchmark.py` and `benchmark_analysis.py`:** run many cases and analyse them with baselines
  and cluster-bootstrap intervals.
- **`ablation.py`:** compares the variants on the same tasks.
- **`portfolio.py`:** the portfolio simulation from point-in-time ratings (Part 9.4).
- **`judge_accuracy.py` and `labels/`:** measure the verifier and the sentiment model against
  labeled samples.

## 7.11 ML prediction (`ml/predict.py`)
Picks the newest checkpoint that is safe for the date and trained on the same data source. It
returns the probability plus a note with the checkpoint's walk-forward AUC and Brier, including
"no ranking skill" when AUC ≈ 0.5. If no checkpoint is safe, it shows an explicit placeholder
(0.5) with the reason.

---

# Part 8: API, frontend, MCP and tests

## 8.1 Frontend (React + TypeScript + Tailwind + Vite)

- **React:** builds the UI from components, functions that return markup from state. When state
  changes, React re-renders what changed.
- **TypeScript:** JavaScript with types (`frontend/src/types.ts` mirrors the Pydantic models), so
  mistakes are caught at build time.
- **Tailwind CSS:** styling with small utility classes in the markup (`className="text-sm"`)
  instead of separate CSS files.
- **Vite:** dev server with hot reload, and the production bundler (`npm run build`).

**Views** (`frontend/src/components/`):
- **Research:** run a report and read sections, claims, citations, traces and the price chart.
- **Runs:** history.
- **Data:** download bundles and see sources.
- **Benchmark** and **Ablation:** saved results.
- **About.**

`api.ts` wraps the HTTP calls.

## 8.2 MCP server (`mcp_server/stock_server.py`)

**MCP (Model Context Protocol)** is an open standard that lets AI assistants call external tools.
This server exposes the project's point-in-time data tools (price history, profile, financials,
metrics, peers, earnings, news search, SEC filings) so another assistant can use them safely.
Every tool takes an `as_of` date.

## 8.3 Tests (pytest)

72 tests in `tests/`. `conftest.py` forces synthetic data, a temporary database, a temporary
model folder and the lexical verifier *before* the app is imported, so tests are fast,
deterministic and never touch real files.

Coverage includes:
- indicators and fundamentals;
- the SEC parser and split handling;
- RAG and evidence checks;
- the NLI verifier (with a fake scorer, plus a real-model test when cached);
- sentiment;
- the OpenRouter provider (with a fake HTTP server, `httpx.MockTransport`);
- the second opinion;
- the temporal audit, backtests and calibration;
- ML checkpoint safety;
- the benchmark analysis and portfolio maths;
- the API, MCP, downloader and FNSPID streaming/resume.

**Testing ideas worth explaining:** fakes instead of the network (`monkeypatch`), deterministic
fixtures, and testing behaviour (e.g. "the Buy portfolio uses only that date's ratings") rather
than implementation details.

---

# Part 9: Results

All numbers below were measured on 2026-11-28 and can be regenerated with the commands in
Part 2. Files are in `reports/` and `evaluation/labels/results.json`.

## 9.1 Does the claim checker work?

`python scripts/eval_judges.py` on **278 labeled claim/evidence pairs**:
- 150 come from 9 pipeline runs (6 on real data, 3 synthetic);
- 128 are constructed negatives: swapped evidence, a changed number, or a shifted date.

| Method | Accuracy | Catches unsupported citations | Keeps supported ones |
|---|---:|---:|---:|
| Lexical heuristic (old) | 0.547 | 37.6% | 79.6% |
| **NLI** (default) | **0.950** | **99.4%** | 88.5% |
| NLI + LLM second opinion* | 0.957 | 100% | 89.4% |

Headline sentiment on 90 labeled FNSPID headlines:

| Method | Accuracy | Macro F1 |
|---|---:|---:|
| Keyword list | 0.533 | 0.372 |
| **FinBERT** | **0.678** | **0.664** |

\* Measured with the earlier LLM provider (Antigravity CLI, `gemini-3.8-flash-low`), removed on
2026-11-30. It has not yet been re-measured with an OpenRouter model:
`python scripts/eval_judges.py --second-opinion`, with a key set.

**Caveat to state:** the labels were drafted by the assistant (Claude) following a written
guideline (`evaluation/labels/README.md`). They have not yet been reviewed by a person.

## 9.2 The 120-case real-data benchmark

Setup:
- the full system on 10 large US stocks (AAPL MSFT NVDA AMZN GOOGL META AMD AVGO TSLA WMT);
- 12 half-year dates, 2019-06-28 … 2024-12-31;
- real SEC data, prices and FNSPID news;
- 0 errors.

| Horizon | Buy/Sell calls | Calls right (95% CI) | "Always Buy" on same cases | Buy − Hold excess return (95% CI) |
|---|---:|---:|---:|---:|
| 3 months | 82 | 48.8% (30–67%) | 50.0% | −5.8 pts (−13.9 to +2.5) |
| 6 months | 82 | 70.7% (49–89%) | 72.0% | −13.8 pts (−29.7 to +2.2) |
| 12 months | 82 | 78.0% (57–96%) | 79.3% | −40.5 pts (−75.2 to −6.0) |

How to read it:
- **Ratings:** 81 Buy, 38 Hold, 1 Sell. Accuracy is basically "the share of stocks that went
  up". The only difference from "always Buy" is the single Sell (AMZN, end of 2022), which rose.
- **Holds beat Buys.** Two stocks drive this: TSLA (rated Hold 8×) and NVDA (4×), both huge
  winners. Without them, Buys returned +18.5% vs +15.1% for Holds, about equal. The right
  conclusion is "ratings carry no information", not "Hold is better".
- **Calibration:** mean confidence 0.60 vs a 0.49 hit rate (overconfident); ECE 0.11; Brier
  0.261 vs 0.250 for a constant forecast.
- **ML probability** (90 cases from 2021 on): AUC 0.47, Brier 0.314 vs 0.250 base rate.
- **Judges:** mean 96.8 (factuality 96.4, citation 95.1, completeness 96.2, reasoning 98.4,
  consistency 99.8), even though only **16 of 120 cases had any recent news**.

## 9.3 Real-data ablation (same 120 cases)

| Variant | Overall judge | Citation | Completeness | Reasoning | Buy/Hold/Sell | 3M calls right | "Always Buy" | Buy − Hold 12M |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| Single analyst + structured data | 92.7 | 100.0 | 84.0 | 75.5 | 47/73/0 | 42.5% | 42.5% | −20.1 pts |
| Single analyst + RAG | 86.3 | 74.4 | 84.0 | 75.5 | 47/73/0 | 42.5% | 42.5% | −20.1 pts |
| Multi-agent | 94.4 | 95.0 | 80.8 | 98.3 | 81/38/1 | 48.8% | 50.0% | −40.5 pts |
| Multi-agent + verification | 96.8 | 95.1 | 96.2 | 98.3 | 81/38/1 | 48.8% | 50.0% | −40.5 pts |
| Full system | 96.8 | 95.1 | 96.2 | 98.3 | 81/38/1 | 48.8% | 50.0% | −40.5 pts |

Lessons:
1. No architecture has directional skill.
2. The multi-agent design produces better-*graded* reports, especially on reasoning, not better
   calls.
3. Verification and debate change completeness only, never a rating.
4. Higher judge scores went with *worse* Buy-vs-Hold results. The judges are blind to outcomes.

## 9.4 Portfolio simulation (2019-06-28 → 2025-07-03)

- Rebalance every 6 months using only that date's ratings.
- 10 bps cost per unit of turnover.

| Strategy | Total return | CAGR | Volatility | Sharpe | Max drawdown |
|---|---:|---:|---:|---:|---:|
| Buy-rated stocks (full system) | +538.7% | +36.1% | 31.6% | 0.99 | −47.2% |
| Buy-rated stocks (single analyst) | +511.6% | +35.1% | 33.9% | 0.93 | −52.3% |
| **Equal-weight all 10 (ratings ignored)** | **+726.0%** | **+42.0%** | 31.2% | 1.14 | −43.6% |
| Hold-rated stocks (diagnostic) | +1414.6% | +57.1% | 36.9% | 1.29 | −39.1% |
| SPY (market) | +133.8% | +15.2% | 20.8% | 0.57 | −33.7% |

- **Following the Buy ratings lost to ignoring them.** The Buy portfolio beat equal-weight in only
  3 of 12 half-years, by −2.5% per half-year on average (95% CI −8.1% to +3.7%).
- **Every strategy beats SPY only because of survivorship bias:** the 10 stocks were chosen
  *today* as winners. Only comparisons inside the 10 stocks are fair.

## 9.5 ML model (walk-forward, 220 out-of-sample rows)

AUC 0.505, Brier 0.304 vs 0.231 for always predicting the up-rate, accuracy 54%. **No skill**:
300 rows from 10 correlated stocks are too few to learn from. Every prediction states this in its
notes.

## 9.6 LLM cost and latency

**Not yet measured with OpenRouter**, because no key is configured on this machine. Once
`OPENROUTER_API_KEY` is set, the trace of any run records calls, tokens, latency and cost (USD,
from OpenRouter).

For reference, the earlier provider (the Antigravity CLI, removed on 2026-11-30) was measured on
NVDA 2019-06-28:
- 4 LLM calls;
- 81.9 s vs 30.2 s offline;
- 43,374 input tokens (mostly that CLI's agent overhead) and 1,794 output tokens;
- $0.

The rating and judge scores were identical, because the LLM only writes prose.

## 9.7 Synthetic results (checks the machinery, not markets)

Synthetic fixtures, 4 cases, NLI verifier (`reports/ablation_synthetic_nli.json`):

| Variant | Factuality | Citation | Completeness | Reasoning | Overall |
|---|---:|---:|---:|---:|---:|
| Single analyst + structured data | 100.0 | 100.0 | 87.5 | 73.0 | 92.7 |
| Single analyst + RAG | 100.0 | 71.2 | 87.5 | 73.0 | 85.5 |
| Multi-agent | 97.9 | 91.5 | 84.6 | 95.5 | 94.0 |
| Multi-agent + verification | 97.9 | 91.5 | 100.0 | 95.5 | 96.3 |
| Full system | 97.9 | 91.5 | 100.0 | 95.5 | 96.3 |

With the lexical verifier, citation scores are higher (96.7 for multi-agent) because the lexical
check accepts wrong citations that NLI rejects.

## 9.8 How to talk about "no skill" in an interview

Don't apologise. Say:

> "I built the system so it could prove itself wrong, and it did. Point-in-time data, honest
> baselines, cluster-bootstrap intervals and a portfolio test all show the ratings carry no
> signal on this universe. That result is trustworthy *because* of the evaluation design. It
> also exposed real problems: Buy-heavy rating logic, judges that ignore outcomes, thin news
> coverage. The next step would be improving those and testing on new dates, not tuning on the
> same 120 cases."

---

# Part 10: Bugs found and what they taught

Real debugging stories are the best interview material. Use STAR: situation, task, action,
result.

## 10.1 The split-adjustment bug (found by reading the LLM's prose)
- **Symptom:** the LLM-written summary said NVDA traded at "a P/E of 0.77" in June 2019. The real
  figure was about 30–35.
- **Cause:** prices came from Yahoo's *adjusted* close, adjusted for every split up to the
  download date (NVDA: 4:1 in 2021 and 10:1 in 2024, 40× in total). SEC earnings per share were
  adjusted only for splits *before the analysis date*. So the price was 40× too small relative to
  EPS.
- **Fix:** scale per-share facts by all later splits (`data/providers._split_factor`). This is a
  units change, not a leak: P/E and market cap don't change with splits. A test was added.
- **Then:** re-ran the ML training, benchmark, ablation and portfolio. The conclusions held.
- **Lesson:** sanity-check numbers against known reality, and make every component speak the same
  units.

## 10.2 ML checkpoint look-ahead
- **Symptom:** one model checkpoint could serve any analysis date, even dates before its training
  data ended.
- **Subtlety:** a label at *t* uses prices up to *t* + 3 months.
- **Fix:** store `labels_through` in each checkpoint and use it only when
  `labels_through <= analysis date`; train one checkpoint per year. A data-source guard also stops
  a real-data model scoring synthetic features.

## 10.3 Citations to the wrong article (found by NLI)
- **Symptom:** NLI marked "Q1 2024 results was reported on 2024-05-16" as *contradicted*.
- **Cause:** the news agent cited the top-1 search hit for the headline. Recurring headlines
  ("reported quarterly results") matched another quarter's article. The old lexical checker had
  accepted these, scoring 0.66–0.85.
- **Fix:** retrieve the top 5 and prefer the article published on the event's date.
- **Lesson:** a better evaluator finds bugs in the system it evaluates.

## 10.4 Stale "recent" news
A 2022 report listed June 2020 headlines as "recent news", because the agent took the latest 10
items however old they were. **Fix:** a 180-day window (configurable).

## 10.5 The lexical checker rejected exact quotes
The date in "was reported on 2019-06-18" counted as an unmatched number, so verbatim headlines
scored 0.53 (< 0.55) and failed. This was kept unchanged as the baseline so the NLI comparison is
fair, and documented.

## 10.6 Smaller ones
- A download manifest was overwritten on partial downloads; now it merges.
- FNSPID's progress log seemed to "stop" at 49%: the second half of the file is untagged news.
  Progress is now logged on rows read, and a byte-count check detects truncated streams.
- Synthetic news had unfilled template text (`${revenue}`) and calendar-quarter names that
  confused NLI. Both are fixed.

---

# Part 11: Design decisions and tradeoffs

| Decision | Why | Cost |
|---|---|---|
| Compute numbers in code; LLM optional, prose only | No hallucinated numbers; reproducible; works offline | Prose is template-like by default |
| Point-in-time everywhere | Results mean something | More code; less data per date |
| Synthetic default mode | Tests and demos run offline and identically | Synthetic results are not market results |
| SQLite + FTS5 | Zero setup on a laptop | One writer at a time; not for many users |
| Hashing embeddings | No model or API needed; deterministic | Weaker semantic search than neural embeddings |
| Local NLI + FinBERT on CPU | 0.95 vs 0.55 accuracy; free; private | ~0.8 GB of models; slower on first run |
| OpenRouter for the LLM | One API key for hundreds of models; free models available; cost reported per call | Needs a key and network; free models are rate-limited |
| Fixed agent order (DAG) | Deterministic and debuggable | Less "autonomous" than dynamic planning |
| Baselines and cluster bootstrap in every result | Honest claims | Results look less impressive (they are true) |
| No auth, queue, Postgres, Docker, CI | Personal laptop project (owner decision) | Not deployable for many users as is |

Things deliberately **removed**:
- because they were never verified: the GDELT news fetcher (rate limits), a GPU/H100 model hook,
  an untested OpenAI HTTP client, and the Docker files;
- by owner decision: the Antigravity CLI LLM provider, replaced by OpenRouter (2026-11-30). See
`DECISIONS.md`.

---

# Part 12: Interview preparation

## 12.1 Pitches

**30 seconds:**
> "I built a multi-agent equity research system that researches a stock as of any past date,
> writes a cited report and grades itself. The focus is evaluation: strict point-in-time data, an
> NLI model that checks every citation (95% accurate vs 55% for the old heuristic), and a
> 120-case real-data benchmark with baselines and a portfolio test. The honest result is that the
> ratings have no predictive skill, and the evaluation is what proves that."

**2 minutes:** add the pipeline (Part 1.3), one bug story (Part 10.1 or 10.3), and the three
biggest lessons:
1. Evaluation is harder than generation.
2. Always compare with a baseline.
3. Better checkers find bugs in the system.

## 12.2 Project questions (with model answers)

1. **What does it do?** It researches a company as of a past date with specialised agents,
   produces a Buy/Hold/Sell report where every claim has a source, verifies the claims, scores
   the report, and then backtests the call.
2. **What is look-ahead bias and how do you prevent it?** Using information not available at the
   time. I filter by filing and publication dates, filter retrieval by date, store
   `labels_through` on ML checkpoints, and audit reports for future dates.
3. **Why multiple agents?** Separation of concerns and testability. Disagreement between
   specialists is preserved and lowers confidence. I measured whether it helps: better report
   quality, no better calls.
4. **How do you verify claims?**
   - Numeric claims are recomputed and must match within 2%.
   - Text claims are checked by NLI against the cited chunk plus its publication date, with a
     number gate.
   - An optional LLM second opinion handles uncertain cases.
5. **How do you know the verifier works?** I measured it on 278 labeled pairs: 0.95 accuracy vs
   0.55 for the lexical method, with per-source results. The caveat is that the labels aren't
   human-reviewed yet.
6. **Why NLI instead of an LLM judge?** It is local, free, deterministic and fast, and I could
   measure it. The LLM adds only 0.7 points, at 10 s per call.
7. **What is RAG here?** Chunk, embed (hashing), store in SQLite with FTS5, hybrid search
   (0.55 vector + 0.45 BM25 + source quality), filtered by date; each claim cites its chunk.
8. **What were the results?** No skill. Calls are as accurate as "always Buy", Buy-rated stocks
   underperformed Holds, the Buy portfolio lost to equal weight, and ML AUC is about 0.5.
9. **Isn't that a failure?** The software works; the strategy has no edge, and I can prove it with
   honest statistics. Most projects can't tell the difference.
10. **What would you improve?**
    - Rating logic: it is Buy-heavy.
    - Judges that see thin evidence.
    - Point-in-time universe selection.
    - The 2020–2024 news gap.
    - Human-reviewed labels.

    Then evaluate on new dates.
11. **Hardest bug?** The split-adjustment P/E bug (Part 10.1). It was found by reading the LLM's
    prose, fixed as a units change, and every result was re-run.
12. **Why SQLite and no auth?** It's a single-user laptop project. I'd change that only for real
    multi-user use.

## 12.3 Technical questions

- **Explain AUC to a non-technical person.** "If I pick one stock that went up and one that went
  down, how often does the model score the up-stock higher? 50% is guessing."
- **Brier score vs accuracy?** Brier judges the probabilities themselves, so it punishes
  confident mistakes; accuracy only looks at the final yes/no.
- **What is calibration?** Predicted probabilities matching observed frequencies.
- **Why walk-forward?** Time order matters; random splits leak the future into training.
- **What is a bootstrap? Why cluster it?** Resampling to estimate uncertainty. Stocks on the same
  date are correlated, so I resample dates.
- **What is survivorship bias?** Testing only on firms that survived or succeeded. My 10 stocks
  are today's winners, so beating SPY means nothing.
- **What is entailment?** The premise logically supports the hypothesis.
- **What is BM25?** Keyword relevance scoring with term rarity and length normalisation.
- **What is cosine similarity?** The angle between embedding vectors.
- **Why does FastAPI return 422?** The request failed Pydantic validation.
- **How do background jobs work here?** A thread plus an in-memory job dictionary with a lock;
  the client polls `/api/jobs/{id}`.
- **How are tests isolated?** `conftest.py` sets environment variables before import (synthetic
  data, a temp DB, a temp model folder, the lexical verifier), and monkeypatch replaces network
  calls and the CLI.
- **What is a split, and why does it matter for P/E?** Units must match: adjusted prices need
  adjusted EPS.
- **How do you stop LLM hallucinated numbers?** Code computes the numbers, the LLM only narrates
  given facts, verification runs afterwards, and there is a deterministic fallback.

## 12.4 Behavioural (STAR) examples

- **A time you found your own mistake:** the split bug. It hit every real-data result; I fixed it,
  added a test, re-ran everything and documented it.
- **A time you pushed back on a misleading result:** I reported "Hold beat Buy" with its drivers
  (TSLA and NVDA) instead of claiming Hold is a better strategy.
- **A time you simplified:** removed unverified features (GDELT, the GPU hook, the OpenAI client,
  Docker) to keep the project honest and maintainable.
- **A time you measured instead of assuming:** the LLM second opinion looked useful, but measuring
  it showed +0.7 points for 23 minutes of calls, so it stays off by default.

## 12.5 Tricky questions to prepare

- *"Your judges give 97/100 but the calls are random. What are judges for?"* They measure report
  integrity: sourced, consistent, complete. That is a different axis from prediction, and the
  project shows the two are uncorrelated. That is a finding.
- *"Couldn't you just tune the rating thresholds to beat the benchmark?"* Yes, on these 120 cases,
  and the result would be meaningless (in-sample). It would need new dates or a held-out period.
- *"Why do all strategies beat SPY by 20+ points a year?"* Survivorship bias from picking
  today's mega-caps.
- *"Are your labels trustworthy?"* They were drafted by an AI assistant against a written
  guideline and checked for construction errors (two were corrected), but not human-reviewed. I
  state that wherever the numbers appear.

---

# Part 13: Limitations, glossary and cheat sheet

## 13.1 Limitations (state them before you're asked)

- **No predictive skill** on 2019–2025 real data: ratings, ML and the Buy portfolio all fail to
  beat simple baselines.
- **Rating logic is Buy-heavy** (81 of 82 calls).
- **Judges grade construction, not correctness,** and barely react to missing evidence.
- **Thin evidence:**
  - news covers 2009 → mid-2020 only, and not MSFT or META;
  - SEC filing text exists only for NVDA;
  - 16 of 120 benchmark cases have recent news.
- **Small, biased universe:** 10 hindsight-chosen mega-caps and 12 dates; intervals are wide.
- **Unreviewed labels:** the judge-accuracy labels were drafted by Claude, not human-reviewed.
- **Free data sources** are unofficial and best effort; FNSPID and FinBERT are non-commercial
  licences.
- **By design:** single-user laptop app (SQLite, in-memory jobs, no auth, no CI).

## 13.2 Glossary

| Term | Meaning |
|---|---|
| Ablation | Removing parts of a system to see what each part contributes |
| Agent | A component with one job that reads and writes the shared research context |
| AUC | Ranking quality; 0.5 = random, 1 = perfect |
| Base rate | How often the outcome happens overall (e.g. 68% of quarters were up) |
| Baseline | The simple strategy you must beat |
| BM25 | Keyword-relevance ranking used by full-text search |
| Bootstrap | Resampling to estimate uncertainty |
| Brier score | Mean squared error of probabilities |
| Calibration / ECE | Whether stated confidence matches reality / the average gap |
| Chunk | A piece of a document stored for retrieval |
| Citation | A link from a claim to its evidence (a chunk or a computed metric) |
| DAG | A directed acyclic graph: steps with a fixed order and no loops |
| Embedding | A vector representing text |
| Entailment | The evidence supports the claim |
| Excess return | Stock return minus benchmark return |
| FinBERT | BERT model for financial sentiment |
| Leakage / look-ahead | Using information not available at the time |
| NLI | Natural language inference: entail / neutral / contradict |
| Point-in-time | Using only data published by the analysis date |
| RAG | Retrieval-augmented generation |
| Survivorship bias | Testing only on survivors or winners |
| TTM | Trailing twelve months |
| Walk-forward | Train on the past, test on the next period, roll forward |

## 13.3 Commands

```powershell
python -m pytest -q                                              # 72 tests
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000       # app + API (+ /docs)
cd frontend; npm run dev                                          # UI dev server on :5173
python scripts/run_research.py NVDA --as-of 2024-06-30            # one report
python scripts/export_report.py NVDA --as-of 2019-06-28 --out r.md
python scripts/download_data.py NVDA --start 2016-01-01 --sources prices,profile,fundamentals
python scripts/fetch_fnspid.py                                    # historical headlines (once)
python scripts/download_data.py NVDA --sources news_fnspid
python scripts/fetch_models.py                                    # NLI + FinBERT (once)
python scripts/train_ml.py --source local --yearly 2021
python scripts/eval_judges.py [--second-opinion]
python scripts/build_claim_sample.py                              # rebuild the claim sample (unlabeled)
python scripts/run_benchmark.py [--variants llm rag multi_agent multi_agent_verification full]
python scripts/run_portfolio.py reports/benchmark_real_<date>_full.json
python scripts/run_ablation.py --limit 4 --out reports/ablation_synthetic_nli.json
python scripts/ingest_docs.py NVDA --as-of 2024-06-30
python -m mcp_server.stock_server                                 # MCP tool server
```

## 13.4 Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `EQUITY_DATA_SOURCE` | `synthetic` | `synthetic`, `local`, `live`, `auto` |
| `EQUITY_DOWNLOAD_DIR` | `data/downloads` | Local bundle folder |
| `EQUITY_DB_PATH` | `data/equity_research.db` | SQLite file |
| `EQUITY_LLM_PROVIDER` | `offline` | `offline` or `openrouter` |
| `OPENROUTER_API_KEY` | — | Your OpenRouter key (put it in `.env`; never commit it) |
| `EQUITY_LLM_MODEL` | `google/gemma-4-31b-it:free` | Any OpenRouter model id |
| `EQUITY_LLM_BASE_URL` | `https://openrouter.ai/api/v1` | API base URL |
| `EQUITY_VERIFIER` | `auto` | `auto` (NLI if cached), `nli`, `lexical` |
| `EQUITY_SENTIMENT` | `auto` | `auto` (FinBERT if cached), `finbert`, `lexical` |
| `EQUITY_NLI_MODEL` / `EQUITY_SENTIMENT_MODEL` | DeBERTa NLI / FinBERT | Hugging Face model ids |
| `EQUITY_LLM_SECOND_OPINION` | `false` | LLM re-check of uncertain or numeric citations |
| `EQUITY_ML_MODEL_DIR` | `data/models` | ML checkpoint folder |
| `EQUITY_ML_ARTIFACT` | — | Extra checkpoint path |
| `EQUITY_ML_AUTO_TRAIN` | `false` | Allow on-demand training |
| `EQUITY_SEC_USER_AGENT` | prototype UA | Contact header the SEC requires |

Other settings live in `configs/default.json`:
- agent and judge weights;
- `research.news_lookback_days` (180);
- the NLI threshold (0.5);
- the second-opinion band (0.2–0.8);
- the peer lists.

## 13.5 Data and model licences

| Item | Licence / terms |
|---|---|
| SEC EDGAR | Public; send a descriptive User-Agent; respect fair-access limits |
| Yahoo, Stooq, Google News, FRED | Unofficial or public endpoints; personal use; don't redistribute |
| FNSPID | CC BY-NC 4.0 (non-commercial) |
| DeBERTa-v3 NLI model | MIT |
| FinBERT | CC BY-NC-SA 4.0 (non-commercial) |

## Disclaimer

Research and learning project. **Not investment advice.** Results describe one configuration on
one set of dates. Re-measure before quoting any number.
