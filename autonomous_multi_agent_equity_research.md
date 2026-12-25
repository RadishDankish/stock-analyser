# Autonomous Multi-Agent Equity Research & Evaluation System

## 1. Project Overview

Build an end-to-end **agentic stock/equity analysis platform** that can autonomously research a company, collect evidence from financial and market data, perform quantitative analysis, generate competing investment theses, verify its own claims, and evaluate the quality of its analysis.

The key differentiator is **evaluation**.

Instead of building a simple LLM application that says whether a stock looks good or bad, the system should answer:

- Are the claims factually correct?
- Are numerical claims supported by primary sources?
- Are citations actually relevant to the claims?
- Is the reasoning consistent with the evidence?
- Did the agent use information that was actually available at the analysis date?
- How does the multi-agent architecture compare with simpler baselines?
- What are the latency and inference costs?
- How well calibrated are the system's confidence estimates?

The project should therefore combine:

> **LLM Agents + RAG + Tool Calling + Financial Data + ML + Backtesting + Automated Judges + Evaluation**

---

# 2. Main Objective

Given a stock ticker such as:

```text
NVDA
```

and optionally an analysis date:

```text
2024-06-30
```

the system should produce a structured equity research report containing:

1. Company overview
2. Fundamental analysis
3. Technical analysis
4. Valuation analysis
5. Peer comparison
6. News/event analysis
7. Risk analysis
8. Bull case
9. Bear case
10. Evidence-backed conclusions
11. Confidence estimates
12. Judge scores
13. Historical performance/evaluation where applicable

The system must maintain a clear separation between:

- **Data retrieval**
- **Deterministic quantitative calculations**
- **LLM reasoning**
- **Evidence verification**
- **Evaluation**

---

# 3. High-Level Architecture

```text
                         USER
                           |
                           v
                  +-------------------+
                  | Research Planner  |
                  |      Agent        |
                  +---------+---------+
                            |
             +--------------+--------------+
             |              |              |
             v              v              v
      +-------------+ +-------------+ +-------------+
      | Fundamental | |  Technical  | | News/Event  |
      |    Agent    | |    Agent    | |    Agent    |
      +------+------+ +------+------+ +------+------+
             |                |               |
             +----------------+---------------+
                              |
                              v
                    +-------------------+
                    |   Evidence/RAG    |
                    |      Layer        |
                    +---------+---------+
                              |
               +--------------+--------------+
               |                             |
               v                             v
       +---------------+              +---------------+
       | Peer Analysis |              |   Risk Agent  |
       |     Agent     |              |               |
       +-------+-------+              +-------+-------+
               |                              |
               +--------------+---------------+
                              |
                  +-----------+-----------+
                  |                       |
                  v                       v
           +-------------+         +-------------+
           | Bull Agent  |         | Bear Agent  |
           +------+------+         +------+------+
                  |                       |
                  +-----------+-----------+
                              |
                              v
                    +-------------------+
                    |  Debate/Critique  |
                    |      Agent        |
                    +---------+---------+
                              |
                              v
                    +-------------------+
                    |  Synthesis Agent  |
                    +---------+---------+
                              |
                              v
                    +-------------------+
                    | Citation Checker  |
                    +---------+---------+
                              |
                              v
                    +-------------------+
                    |  Fact Checker     |
                    +---------+---------+
                              |
                              v
                    +-------------------+
                    |   Judge System    |
                    +---------+---------+
                              |
               +--------------+--------------+
               |              |              |
               v              v              v
          Factuality       Reasoning     Completeness
             Judge            Judge          Judge
               |              |              |
               +--------------+--------------+
                              |
                              v
                    +-------------------+
                    |  Final Research   |
                    |      Report       |
                    +---------+---------+
                              |
                              v
                    +-------------------+
                    | Temporal/Backtest |
                    |    Evaluation     |
                    +-------------------+
```

---

# 4. Agent Design

## 4.1 Research Planner Agent

### Purpose

Convert a broad user request into a structured research plan.

### Input

```text
Analyze NVIDIA
```

### Output

```json
{
  "ticker": "NVDA",
  "research_tasks": [
    "Latest financial statements",
    "Revenue growth",
    "EPS growth",
    "Free cash flow",
    "Margins",
    "Valuation",
    "Competitors",
    "Recent news",
    "Technical indicators",
    "Business risks",
    "Bull thesis",
    "Bear thesis"
  ]
}
```

### Responsibilities

- Determine required information
- Identify relevant data sources
- Delegate tasks to specialized agents
- Track which tasks are complete
- Avoid unnecessary tool calls

---

# 5. Fundamental Analysis Agent

This agent analyzes the company's financial health.

## Data

Retrieve:

- Income statement
- Balance sheet
- Cash-flow statement
- Financial ratios
- SEC filings
- Earnings reports

## Metrics

Calculate deterministically:

```text
Revenue Growth
Revenue CAGR
EPS Growth
Gross Margin
Operating Margin
Net Margin
FCF Margin
Debt/Equity
Current Ratio
ROE
ROIC
P/E
P/S
EV/EBITDA
```

## Important Design Principle

Do **not** ask the LLM to calculate financial metrics when raw data is available.

Use Python:

```text
Financial Data
      |
      v
Python Calculations
      |
      v
Structured Metrics
      |
      v
LLM Interpretation
```

The LLM should primarily explain and reason over verified numbers.

---

# 6. Technical Analysis Agent

Use historical OHLCV data.

## Indicators

```text
SMA 20
SMA 50
SMA 200
EMA
RSI
MACD
ATR
Bollinger Bands
Volume
Volatility
Momentum
Maximum Drawdown
```

## Example

```text
Price > 200 DMA
20 DMA > 50 DMA
RSI = 61
Volume increasing
```

The deterministic analysis layer produces the signals.

The LLM interprets the signals and explains their significance.

---

# 7. News/Event Agent

Collect:

- Recent news
- Earnings announcements
- Earnings transcripts
- Company announcements
- SEC filings
- Material events

Extract:

```json
{
  "event": "New product launch",
  "date": "2025-01-15",
  "sentiment": 0.82,
  "potential_impact": "positive",
  "evidence": "...",
  "source": "..."
}
```

The system should distinguish between:

- Company-reported facts
- News reporting
- Analyst interpretation
- Agent-generated interpretation

---

# 8. Peer Analysis Agent

Automatically identify relevant competitors/peers.

Example:

```text
NVDA
 |
 +-- AMD
 +-- AVGO
 +-- TSM
 +-- INTC
```

Compare:

```text
Revenue Growth
EPS Growth
Gross Margin
FCF Margin
ROIC
P/E
P/S
EV/EBITDA
Debt
Market Cap
```

The final report should present both absolute values and relative comparisons.

---

# 9. Risk Agent

Identify and categorize risks.

## Risk categories

```text
Business Risk
Financial Risk
Valuation Risk
Regulatory Risk
Geopolitical Risk
Competition Risk
Supply Chain Risk
Customer Concentration
Execution Risk
Macroeconomic Risk
```

Example output:

```json
{
  "risk": "Customer concentration",
  "severity": 0.72,
  "confidence": 0.81,
  "evidence": [
    {
      "source": "10-K",
      "page": 48
    }
  ]
}
```

The risk agent must provide evidence for important claims.

---

# 10. Bull vs Bear Debate

Create two independent agents.

## Bull Agent

Build the strongest evidence-based positive thesis.

It should answer:

- What could drive growth?
- What could improve margins?
- What competitive advantages exist?
- What catalysts could matter?
- Which risks may be overstated?

## Bear Agent

Build the strongest evidence-based negative thesis.

It should answer:

- What could cause growth to slow?
- What valuation risks exist?
- What competitive threats exist?
- What could cause margin compression?
- What external risks exist?

---

# 11. Debate/Critique Agent

The debate agent receives both sides.

```text
Bull Case
   +
Bear Case
   +
Evidence
   |
   v
Debate/Critique Agent
```

It should identify:

```text
Strong arguments
Weak arguments
Unsupported claims
Contradictory evidence
Important missing information
Key assumptions
```

The purpose is not to force a single conclusion.

The purpose is to make the final analysis more robust.

---

# 12. Synthesis Agent

Combine all verified information into a structured research report.

Suggested structure:

```text
1. Executive Summary

2. Company Overview

3. Fundamental Analysis

4. Valuation

5. Technical Analysis

6. Peer Comparison

7. Recent News & Events

8. Bull Case

9. Bear Case

10. Key Risks

11. Important Assumptions

12. Areas of Uncertainty

13. Evidence/Citations

14. Confidence Estimates

15. Evaluation Scores
```

Avoid unsupported claims and require citations for important factual statements.

---

# 13. Evidence & RAG System

Every important claim should be linked to evidence.

Example:

```text
Claim:
Revenue increased 42% YoY.

        |
        v

Document:
2026 10-K

        |
        v

Page:
48

        |
        v

Table:
Consolidated Statements of Operations
```

## Evidence Graph

Model relationships as:

```text
Claim
  |
  +----> Document
             |
             +----> Chunk
                    |
                    +----> Source
```

Potential storage:

```text
PostgreSQL
+
pgvector
```

or:

```text
Qdrant
```

---

# 14. Citation Verification

Build a dedicated citation verifier.

For each important claim:

```text
Claim
  |
  v
Retrieve cited evidence
  |
  v
Does evidence support claim?
  |
  +---- YES
  |
  +---- NO
```

Store:

```json
{
  "claim": "Revenue grew 42%",
  "source": "2026 10-K",
  "entailment": true,
  "source_quality": 1.0,
  "citation_correct": true
}
```

This allows calculation of:

```text
Citation Accuracy
Citation Coverage
Evidence Entailment
Primary Source Usage
```

---

# 15. Judge System

The judge system is a core component of the project.

Use multiple independent judges instead of one general LLM judge.

---

## 15.1 Factuality Judge

Check:

- Are numerical claims correct?
- Are dates correct?
- Are company facts correct?
- Are claims supported by sources?

Output:

```text
Factuality Score: 0-100
```

---

## 15.2 Citation Judge

Evaluate:

```text
Claim
Source
Entailment
Source quality
Citation relevance
```

Metrics:

```text
Citation Precision
Citation Recall
Evidence Entailment
```

---

## 15.3 Reasoning Judge

Check whether conclusions logically follow from evidence.

Example:

```text
Revenue ↑
Margins ↑
FCF ↑
Debt ↓

Conclusion:
Financial performance improved.
```

The judge evaluates whether the conclusion follows from the evidence.

---

## 15.4 Completeness Judge

Use a predefined checklist:

```text
[ ] Fundamentals
[ ] Valuation
[ ] Technical Analysis
[ ] News
[ ] Competitors
[ ] Risks
[ ] Bull Case
[ ] Bear Case
[ ] Evidence
[ ] Uncertainty
```

Calculate:

```text
Completeness = completed requirements / total requirements
```

---

## 15.5 Consistency Judge

Check whether different agents contradict each other.

Example:

```text
Fundamental Agent → Positive
Technical Agent → Neutral
Valuation Agent → Expensive
Risk Agent → Elevated
```

The final report should preserve these disagreements instead of hiding them.

---

# 16. Temporal Evaluation

This is one of the most important research components.

The system must not use future information when evaluating historical decisions.

Example:

```text
Analysis Date:
2023-06-30

Available:
- 10-K before 2023-06-30
- 10-Q before 2023-06-30
- News before 2023-06-30
- Price data before 2023-06-30

NOT AVAILABLE:
- Future earnings
- Future news
- Future price movement
```

Then evaluate what happened afterward.

```text
Analysis Date
      |
      v
Agent Research
      |
      v
Generated Thesis
      |
      v
Future Period
      |
      v
Actual Outcome
```

This prevents look-ahead bias.

---

# 17. Backtesting Framework

Evaluate historical predictions using:

```text
3-month return
6-month return
12-month return
Maximum Drawdown
Volatility
Sharpe Ratio
Directional Accuracy
```

Important:

Do not use random train/test splits for time-series prediction.

Use walk-forward evaluation.

Example:

```text
Train: 2018-2021
Test: 2022

Train: 2018-2022
Test: 2023

Train: 2018-2023
Test: 2024
```

---

# 18. ML Prediction Component

Add a separate ML model for quantitative prediction.

Possible models:

```text
Logistic Regression
Random Forest
XGBoost
LightGBM
Neural Network
```

Possible features:

```text
Momentum
RSI
MACD
Volatility
Volume
Revenue Growth
EPS Growth
FCF Growth
P/E
P/S
ROIC
Market Return
Sector Return
```

Output:

```text
Probability of positive future return
```

Example:

```json
{
  "horizon": "3M",
  "positive_return_probability": 0.67
}
```

The model should be evaluated independently from the LLM agents.

---

# 19. Confidence Calibration

Agents should provide confidence estimates.

Example:

```text
Fundamental Outlook:
Positive
Confidence: 0.76

Technical Outlook:
Neutral
Confidence: 0.58

Valuation:
Expensive
Confidence: 0.81
```

Evaluate calibration using:

```text
Expected Calibration Error (ECE)
Brier Score
Reliability Diagrams
```

The goal is to determine whether:

```text
80% confidence
```

actually corresponds approximately to an 80% success frequency over the evaluation dataset.

---

# 20. StockAgentBench

Create a historical benchmark for evaluating the system.

Example:

```text
Task #001

Ticker:
AAPL

Analysis Date:
2022-06-30

Available Information:
- 10-K
- 10-Q
- Earnings transcript
- News
- Price data

Task:
"Analyze AAPL."
```

Ground truth can include:

```text
Actual 3M return
Actual 6M return
Actual 12M return
Volatility
Maximum Drawdown
```

Build hundreds or thousands of historical tasks.

Potential benchmark:

```text
100 stocks
x
20 historical dates
=
2,000 evaluation cases
```

---

# 21. Ablation Study

Compare different architectures.

## Baseline 1

```text
Single LLM
```

## Baseline 2

```text
LLM + RAG
```

## Baseline 3

```text
Multi-Agent
```

## Baseline 4

```text
Multi-Agent + Verification
```

## Baseline 5

```text
Multi-Agent + Judges + Debate
```

Compare:

```text
Factuality
Citation Accuracy
Completeness
Reasoning Quality
Temporal Robustness
Latency
Cost
```

Example table:

| System | Factuality | Citation | Completeness | Cost | Latency |
|---|---:|---:|---:|---:|---:|
| LLM | - | - | - | - | - |
| LLM + RAG | - | - | - | - | - |
| Multi-Agent | - | - | - | - | - |
| + Verification | - | - | - | - | - |
| Full System | - | - | - | - | - |

Fill these values only after running experiments.

---

# 22. Cost & Latency Tracking

Track every execution.

Store:

```text
Run ID
Agent Name
Input Tokens
Output Tokens
Tool Calls
Retrieval Calls
Latency
Model
Estimated Cost
Errors
Judge Score
```

Example dashboard:

```text
Research Run

Agents Executed: 11
LLM Calls: 27
Sources Retrieved: 37
Latency: 18.4 sec
Estimated Cost: $0.07

Factuality: 94%
Citation Accuracy: 96%
Completeness: 91%
```

---

# 23. Observability

Store traces for every agent.

Example:

```text
Final Synthesis Agent
        |
        +--> Fundamental Agent
        |       |
        |       +--> Financial Data Tool
        |
        +--> News Agent
        |       |
        |       +--> News Search
        |
        +--> Risk Agent
                |
                +--> SEC Retrieval
```

The user should be able to inspect why a final answer received a particular judge score.

Track:

```text
Agent
Input
Output
Tool Calls
Latency
Tokens
Errors
Sources
Judge Scores
```

---

# 24. MCP Integration

Create a dedicated stock-data MCP server.

Possible tools:

```text
get_price_history()
get_company_profile()
get_financials()
get_sec_filings()
search_news()
get_earnings()
get_peers()
get_market_data()
calculate_indicators()
```

Architecture:

```text
Agents
   |
   v
MCP Client
   |
   v
Stock MCP Server
   |
   +------ SEC
   +------ Market Data
   +------ News
   +------ Financial Data
```

This provides a clean tool interface for the agents.

---

# 25. Suggested Tech Stack

## Backend

```text
Python
FastAPI
LangGraph
Pydantic
```

## Database

```text
PostgreSQL
pgvector
Redis
```

## Data Processing

```text
pandas
numpy
polars
```

## Machine Learning

```text
scikit-learn
XGBoost
LightGBM
PyTorch
```

## RAG

```text
pgvector
or
Qdrant
```

## Frontend

```text
React
TypeScript
Tailwind CSS
```

## Agent Infrastructure

```text
LangGraph
Tool Calling
MCP
Structured Outputs
```

## Observability

```text
OpenTelemetry
LangSmith or equivalent tracing system
```

---

# 26. Suggested Repository Structure

```text
stock-agent/
│
├── agents/
│   ├── planner.py
│   ├── fundamental.py
│   ├── technical.py
│   ├── news.py
│   ├── peer.py
│   ├── risk.py
│   ├── bull.py
│   ├── bear.py
│   ├── debate.py
│   ├── synthesis.py
│   └── verification.py
│
├── judges/
│   ├── factuality.py
│   ├── citation.py
│   ├── reasoning.py
│   ├── completeness.py
│   └── consistency.py
│
├── tools/
│   ├── market_data.py
│   ├── financial_data.py
│   ├── sec.py
│   ├── news.py
│   └── technical_indicators.py
│
├── mcp/
│   └── stock_server.py
│
├── rag/
│   ├── ingestion.py
│   ├── retrieval.py
│   ├── embeddings.py
│   └── evidence.py
│
├── ml/
│   ├── features.py
│   ├── train.py
│   ├── predict.py
│   └── evaluation.py
│
├── evaluation/
│   ├── benchmark.py
│   ├── temporal.py
│   ├── backtest.py
│   ├── calibration.py
│   └── ablation.py
│
├── database/
│   ├── models.py
│   └── migrations/
│
├── api/
│   └── main.py
│
├── frontend/
│
├── tests/
│
├── notebooks/
│
├── configs/
│
├── README.md
└── requirements.txt
```

---

# 27. Development Roadmap

## Phase 1 — Data Layer

Build:

```text
Market Data
Financial Data
SEC Data
News Data
```

Create normalized schemas.

---

## Phase 2 — Quantitative Analysis

Implement:

```text
Financial metrics
Technical indicators
Peer metrics
Risk metrics
```

Make calculations deterministic.

---

## Phase 3 — Single Agent

Build a simple:

```text
Research Agent
```

with tool calling.

This becomes your baseline.

---

## Phase 4 — RAG

Add:

```text
Document ingestion
Chunking
Embeddings
Vector DB
Retrieval
Citations
```

---

## Phase 5 — Multi-Agent

Add:

```text
Planner
Fundamental
Technical
News
Peer
Risk
Bull
Bear
Synthesis
```

Use LangGraph to orchestrate them.

---

## Phase 6 — Verification

Implement:

```text
Citation Checker
Fact Checker
Consistency Checker
```

---

## Phase 7 — Judges

Implement:

```text
Factuality Judge
Citation Judge
Reasoning Judge
Completeness Judge
Consistency Judge
```

---

## Phase 8 — Historical Evaluation

Build:

```text
Temporal Dataset
Walk-Forward Evaluation
Backtesting
Benchmark
```

---

## Phase 9 — ML

Add:

```text
Feature Engineering
XGBoost/LightGBM
Probability Prediction
Calibration
```

---

## Phase 10 — Ablation Study

Compare:

```text
LLM
LLM + RAG
Multi-Agent
Multi-Agent + Verification
Full System
```

---

## Phase 11 — UI

Build an interactive research dashboard.

---

## Phase 12 — Deployment

Deploy:

```text
Frontend
Backend
Database
Vector DB
MCP Server
Evaluation Service
```

---

# 28. Final Dashboard

The UI should look more like an equity research terminal than a chatbot.

Example:

```text
+------------------------------------------------------+
| NVDA Equity Research                                 |
+------------------------------------------------------+
| Fundamental       Positive       Confidence: 76%     |
| Technical         Neutral        Confidence: 58%     |
| Valuation         Expensive      Confidence: 81%     |
| Risk              Elevated       Confidence: 73%     |
+------------------------------------------------------+

Fundamental Analysis
--------------------------------------------------------
Revenue Growth        ...
Gross Margin          ...
FCF Margin            ...
ROIC                  ...
Debt/Equity            ...

Peer Comparison
--------------------------------------------------------
                 NVDA       AMD       AVGO
Revenue Growth    ...        ...       ...
Gross Margin      ...        ...       ...
P/E               ...        ...       ...
ROIC              ...        ...       ...

Bull Case
--------------------------------------------------------
...

Bear Case
--------------------------------------------------------
...

Key Risks
--------------------------------------------------------
...

Evidence
--------------------------------------------------------
[10-K] [10-Q] [Earnings] [News]

Evaluation
--------------------------------------------------------
Factuality           94%
Citation Accuracy    96%
Completeness         91%
```

---

# 29. Resume Positioning

Do not position this as:

> Stock prediction chatbot

Position it as:

> **Autonomous Multi-Agent Equity Research & Evaluation System**

Potential resume bullets after the project is actually implemented:

- Built an end-to-end multi-agent equity research system using LangGraph, RAG, tool calling, and MCP, orchestrating specialized agents for fundamental, technical, news, peer, risk, and competing bull/bear analysis.
- Developed an evidence-grounded reporting pipeline linking quantitative and textual claims to primary financial documents and automatically evaluating citation entailment, factuality, reasoning consistency, and completeness.
- Designed a temporal stock-analysis benchmark with leakage-resistant walk-forward evaluation across historical research tasks, measuring prediction performance, calibration, robustness, latency, and inference cost.
- Implemented automated judge agents and ablation experiments comparing single-agent, RAG, multi-agent, and verification-enhanced architectures.

**Only insert numerical results after actually measuring them.**

---

# 30. What Makes This Project Resume-Worthy?

The project should demonstrate all of the following:

```text
                    Resume Value
                         |
       +-----------------+-----------------+
       |                 |                 |
       v                 v                 v
   GenAI/Agents        ML/Research      Engineering
       |                 |                 |
   LangGraph          XGBoost          FastAPI
   RAG                Backtesting      PostgreSQL
   MCP                Calibration      React
   Tool Calling       Evaluation       Docker
       |                 |                 |
       +-----------------+-----------------+
                         |
                         v
                Automated Evaluation
                         |
                         v
                 Reproducible Results
```

The strongest aspect of the project should be **not the number of agents**, but the ability to demonstrate experimentally that your architecture improves measurable research quality while controlling cost, latency, and temporal leakage.

---

# 31. Final Target

The completed project should answer:

> **Can an autonomous multi-agent system perform evidence-grounded equity research, and can we quantitatively measure how reliable its analysis is?**

That gives the project a clear engineering question and a clear research question.

The final deliverable should contain:

```text
1. Working web application
2. Multi-agent LangGraph workflow
3. RAG + evidence system
4. Financial/market tools
5. MCP server
6. ML prediction model
7. Automated judge system
8. Historical benchmark
9. Walk-forward evaluation
10. Ablation study
11. Cost/latency tracking
12. Observability/tracing
13. Research report
14. Reproducible experiments
15. Strong README with architecture + results
```
