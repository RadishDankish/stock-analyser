# ML layer

**No model is trained automatically.** `ml/predict.py` uses the newest checkpoint in
`data/models/` that is safe for the analysis date (training labels end on or before it) and
was trained on the current data source. Otherwise it shows an explicit
`placeholder (untrained)` prediction with a 0.5 prior and the reason.

Current baseline (2026-11-28, real data, 10 tickers, 300 rows): walk-forward AUC ≈ 0.50, so
**no skill**. See README section 2.11.

## What is already implemented

- `ml/features.py` — leakage-safe feature builder:
  momentum (1/3/6/12M), RSI, MACD histogram, volatility, drawdown, volume ratio,
  price vs 200DMA, revenue/EPS growth, margins, ROIC, P/E, P/S, EV/EBITDA, debt/equity,
  market momentum. Features use only data available at the analysis date.
- `ml/train.py` — walk-forward dataset, year-based splits, logistic regression and
  histogram gradient boosting, artifact saving, metrics.
- `ml/evaluation.py` — accuracy, precision, recall, AUC, Brier score, ECE.
- `ml/predict.py` — loads an artifact and returns an `MLPrediction`; otherwise returns the
  placeholder.
- `evaluation/calibration.py` — reliability tables, ECE, Brier score.

## Train the current baseline (CPU)

```bash
python scripts/train_ml.py --source local --yearly 2021
```

This writes `data/models/model_3m_logistic.joblib` plus one checkpoint per year, and records
metadata in SQLite. No registration step is needed. `EQUITY_ML_ARTIFACT` can add an extra
checkpoint, for example one trained elsewhere; it is still subject to the date and data-source checks.

or allow on-demand training (not recommended for benchmark runs):

```bash
EQUITY_ML_AUTO_TRAIN=true
```

## Checkpoint contract

`ml/predict.py` only depends on these bundle fields:

```python
{
    "model": estimator,              # must implement predict_proba(X)[:, 1]
    "feature_names": [...],
    "horizon": "3M",
    "model_type": "logistic",
    "trained_through": "2025-12-31",   # last feature date
    "labels_through": "2026-03-28",    # last date used by any label (required for safety)
    "data_source": "local",            # must match EQUITY_DATA_SOURCE at prediction time
    "metrics": {...},
    "trained_at": "...",
}
```

Leakage rules (enforced by `ml/train.py` and `ml/predict.py`):

- features at date `t` may only use data published/filed on or before `t`;
- labels may use forward returns after `t`;
- validation must be walk-forward by time, never random splits;
- `labels_through` must be on or before the analysis date for historical predictions.

The current `ml/train.py` already enforces the cutoff when `as_of` is passed and stores
`trained_through` in the bundle.
