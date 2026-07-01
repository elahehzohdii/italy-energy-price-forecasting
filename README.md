# Italy Day-Ahead Electricity Price Intelligence

Interactive dashboard forecasting Italian day-ahead electricity prices,
benchmarking an interpretable model (LEAR) against a non-linear one
(XGBoost), and generating a daily plain-English market summary with an LLM.

## Why this project

Extends the energy price forecasting work from my MSc thesis into a public,
interactive tool. Rather than picking one forecasting method arbitrarily,
this benchmarks against the field's standard reference (Lago, Marcjasz,
De Schutter & Weron, 2021 — the paper behind the `epftoolbox` benchmark
library) and reports accuracy with proper statistical testing, not just a
single error number.

## Quickstart

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in ENTSOE_API_KEY and ANTHROPIC_API_KEY (both optional — app runs on mock data without them)
python -m streamlit run app.py
```

The app runs out of the box on synthetic demo data with a mocked AI
narrative — no API keys required to see it working. Turn off "mock" in the
sidebar once you have real keys.

### Troubleshooting (macOS)

- **Run with `python -m streamlit run app.py`, not bare `streamlit run app.py`.**
  If you have both a conda base environment and this project's venv active
  at once, the bare `streamlit` command can resolve to an old conda-installed
  copy instead of the one in this venv.
- **`XGBoostError: ... libomp.dylib ... Symbol not found`** — XGBoost needs a
  current OpenMP runtime. Run `conda deactivate` (repeat until no `(base)`
  shows in your prompt), then `brew install libomp`, then
  `source venv/bin/activate` again. The mix of conda + venv active
  simultaneously is what causes this.
- ENTSO-E requires "Restful API" access to be enabled on your account
  separately from just having an account — check "My Account Settings" on
  the Transparency Platform if requests fail with an auth error.

## How it works

1. **Data** (`src/data_fetch.py`) — pulls day-ahead prices, load, and
   generation mix from the ENTSO-E Transparency Platform.
2. **Features** (`src/features.py`) — calendar effects (hour/day-of-week,
   cyclically encoded), price lags at legitimate horizons (>=24h, since
   day-ahead prices are set a day in advance), and fundamentals (load,
   renewable share).
3. **Models** (`src/models.py`) — LEAR (Lasso-regularized autoregression,
   interpretable) and XGBoost (gradient boosting, captures non-linear
   interactions), trained on a strict time-based train/test split.
4. **Evaluation** (`src/evaluate.py`) — MAE, RMSE, MASE (relative to a
   naive seasonal baseline), and a Diebold-Mariano test for whether the
   accuracy difference between models is statistically real.
5. **AI narrative** (`src/ai_narrative.py`) — one cached LLM call per day,
   fed only computed statistics (never raw data), generating a short
   plain-English market summary.

## Results (real ENTSO-E data, IT_NORD zone, 120-day window, 30-day hold-out)

| Model | MAE (EUR/MWh) | RMSE | MASE |
|---|---|---|---|
| XGBoost | 15.17 | 22.44 | 0.85 |
| LEAR | 15.42 | 23.85 | 0.86 |

Diebold-Mariano test: stat=0.55, p=0.585 — **the accuracy difference is not
statistically significant.** On real data the two models are essentially
tied, unlike an earlier run on synthetic data where LEAR won convincingly.
Given a statistical tie, LEAR is the more defensible default: it's more
interpretable and doesn't outperform XGBoost enough to justify the loss of
transparency.

What LEAR's coefficients revealed once trained on real prices:
- `price_lag_24h` and `price_lag_168h` (yesterday and same-hour-last-week)
  are by far the strongest predictors — real prices have genuine
  autocorrelation that a from-scratch synthetic series doesn't.
- Calendar features (hour, day-of-week) were zeroed out by Lasso once price
  lags were included — the lags already encode time-of-day implicitly
  (yesterday's price at 6pm already reflects "it's evening"), so the
  redundant calendar dummies get dropped by the regularization.
- `renewable_share_lag_24h` has a negative coefficient, consistent with the
  merit-order effect: more renewable generation pushes expensive gas plants
  off the margin, lowering price.
- Both models systematically underpredict price spikes (real prices hit
  ~€300/MWh on the most volatile days in the test window; forecasts topped
  out much lower) — the clearest evidence for why uncertainty bands
  (conformal prediction) would be a meaningful next addition, not just a
  nice-to-have.

## What would make this more accurate (not yet implemented)

- Gas price (TTF) and EU carbon price (EUA) feeds — the two biggest
  fundamentals commercial forecasters use that this project doesn't pull
  yet, since the marginal price-setting plant in Italy is usually gas.
- Weather *forecasts* (not just historical generation) for the day being
  predicted — improves accuracy at 2-4 day horizons especially.
- A zero-shot time-series foundation model (e.g. Amazon's Mitra via
  AutoGluon) as a third comparison point against LEAR/XGBoost.
- Conformal prediction for real uncertainty bands instead of a single
  point forecast.

See `LEARNING_GUIDE.md` for the concepts behind all of this.
