# Learning Guide: Energy Price Intelligence Dashboard

This is not a coding tutorial. It's the conceptual knowledge you need so
that when a recruiter, interviewer, or a curious LinkedIn connection asks
"how does this work" or "why did you build it this way," you can answer
from understanding, not from memory of what Claude wrote. Every section
ends with the kind of question an interviewer would actually ask.

---

## 1. How electricity markets actually set prices

**Day-ahead market basics.** Producers and buyers submit bids for each
hour of the next day. The market clears at the price where supply meets
demand for that hour — this is called **marginal pricing**: every accepted
generator gets paid the price of the *most expensive* generator needed to
meet demand in that hour, not their own bid price.

**Merit order.** Generators are dispatched cheapest-first: nuclear and
renewables (near-zero marginal cost) go first, then hydro, then gas, then
oil/coal as peakers. The price is set by whichever plant is the last one
needed. In Italy, that's very often a **gas plant** — which is why gas
prices (TTF) are one of the strongest predictors of Italian electricity
prices, more so than in countries with more nuclear or hydro.

**Why prices are volatile.** Electricity can't be stored cheaply at scale
and demand is inelastic in the short run (people don't stop using power
because it got expensive for an hour) — so small supply/demand imbalances
cause large price swings. Add weather-dependent renewables and you get a
market that moves more than most financial markets on a given day.

**The "duck curve" / negative prices.** On sunny, windy days with low
demand, renewable supply can exceed demand — prices can go to zero or
negative (producers pay to keep running rather than shut down and restart,
which is often more costly). This is happening more often across Europe as
renewable penetration rises, and it's a real pattern your dashboard should
be able to show and explain, not just treat as noise.

**Interview question to expect:** *"Why does renewable share matter so much
for price, mechanistically — not just correlationally?"*
Answer: because it shifts *which* plant is on the margin. High renewables
push expensive gas plants out of the merit order, lowering the marginal
(and thus market) price — this is called the "merit order effect."

---

## 2. Time series forecasting — the concepts, not the syntax

**Stationarity.** A time series is stationary if its statistical properties
(mean, variance) don't change over time. Raw electricity prices aren't
stationary (there are trends, seasonal patterns) — but daily *log returns*
or *differences* often are, closer to it. Why it matters: many classical
models assume stationarity, and violating that assumption silently breaks
them.

**Autocorrelation & seasonality.** Prices are highly self-correlated: today
at 6pm looks like yesterday at 6pm (daily seasonality) and like last
Tuesday at 6pm (weekly seasonality, since weekday demand differs from
weekend demand). This is *why* lag features work as predictors at all.

**Mean reversion.** Prices tend to drift back toward a "normal" range after
spikes, because extreme prices trigger demand response and generator
entry. This is part of why naive models (predict tomorrow = today) work
surprisingly well as a baseline, and why beating that baseline convincingly
is the actual bar to clear.

**Data leakage — the single most common mistake in this domain.** Day-ahead
prices are set the day before delivery. That means at forecast time, you
only legitimately know prices up to ~24-38 hours before the hour you're
predicting. Using a "1-hour-ago" lag as a feature would be *using
information you won't have in production* — it makes your backtest look
great and your live model useless. This is exactly why the project only
uses lags of 24h, 48h, and 168h (never smaller), and why the train/test
split is time-based, never random.

**Interview question to expect:** *"How did you make sure you weren't
leaking future information into your forecast?"* — Have a real answer:
lag floor of 24h + strict chronological split.

---

## 3. The models — what they are and why you'd pick each

**LEAR (Lasso-Estimated AutoRegression).** Conceptually, it's linear
regression (predict price as a weighted sum of lag/fundamental features)
with **L1 regularization**: a penalty that pushes unhelpful feature
weights all the way to zero. The effect is *automatic feature selection* —
you feed it 15+ candidate features and it tells you, via which
coefficients survive, which ones actually matter. This is why it's the
academic field's standard interpretable baseline: you can literally read
off "this model is using yesterday's price, last week's price, and
renewable share, and ignoring the rest."

**XGBoost (gradient-boosted trees).** Builds many small decision trees in
sequence, where each new tree corrects the errors of the ones before it.
Unlike LEAR, it can capture *interactions* — e.g. "renewable share only
matters a lot when load is also high" — without you having to manually
specify that interaction term. The cost: much harder to explain *why* it
made a specific prediction (this is what SHAP values are for — see
Section 5).

**Why compare both instead of just picking one.** Because the real,
defensible answer to "which model is better" is "here's the accuracy
difference, and here's whether it's statistically significant" — not a
vibe. It also lets you speak to a genuine trade-off: LEAR is explainable
and robust with limited data; XGBoost is more accurate but more of a
black box and more prone to overfitting on noisy data if not tuned
carefully.

**Where the frontier is now (2025-26), for context.** Time-series
*foundation models* (pretrained on huge collections of time series, used
zero-shot with no fine-tuning) are an active research area for this exact
problem — Amazon's Mitra, and domain-specific ones like PriceFM. These
aren't yet standard in production the way LEAR/XGBoost are, but knowing
they exist — and why they haven't fully displaced feature-engineered
models yet (data availability, domain-specific fundamentals still matter
more than raw pattern-matching for a market this driven by discrete
events like outages and policy) — is a good "what's next" answer.

**Interview question to expect:** *"Why not just use deep learning /
foundation models from the start?"* Answer: because with a limited
historical dataset and features that are genuinely interpretable and
causal (gas price, renewable share), a simpler well-regularized model
often matches or beats deep learning, and you can explain it to a
non-technical stakeholder — which matters a lot in a business/trading
context.

---

## 4. Evaluation — why "lower error" isn't the whole story

**MAE / RMSE.** Average absolute / squared error, in EUR/MWh. RMSE
penalizes large errors more (squares them), which matters in this domain
because price spikes are exactly the events you most need to get right.

**MASE (Mean Absolute Scaled Error).** Your error *relative to* a naive
baseline (predicting today = same hour yesterday). MASE < 1 means you beat
the naive forecast; MASE > 1 means your sophisticated model is actually
losing to "just repeat yesterday" — which happens more often than people
expect, and is an important thing to check rather than assume away.

**Statistical significance (Diebold-Mariano test).** If XGBoost's MAE is
2.1 and LEAR's is 2.3, is that a real difference or noise from which 30
days happened to be in your test set? The DM test answers that. Reporting
a p-value alongside your comparison table is a small detail that signals
real methodological maturity — most portfolio projects never do this.

**Backtesting / walk-forward validation.** A single train/test split tells
you how the model did over one period. A more rigorous approach retrains
and re-evaluates repeatedly over a rolling window, which is closer to how
the model would actually behave in production. Worth mentioning as a
"next step" even if the scaffold currently uses a single split for
simplicity.

**Interview question to expect:** *"How do you know your model actually
works, not just that it worked on this one test set?"*

---

## 5. Uncertainty — why a single number isn't enough

A point forecast ("tomorrow's average price will be €82/MWh") hides how
confident the model actually is. **Conformal prediction** is a
distribution-free method for turning any point forecast into a valid
prediction interval ("82 ± 12, with 90% confidence") without needing to
assume the errors are normally distributed — which they usually aren't in
this domain (price errors are skewed; spikes are more common on the
upside).

**Why this matters commercially.** A trader or utility doesn't just want
"the price will be X" — they want to know the *range* of plausible outcomes
to manage risk. This is part of why the project README lists conformal
prediction as a "not yet implemented, here's why it would help" item —
it's a legitimate, fairly quick upgrade that shows you understand what
real decision-makers need beyond a single number.

---

## 6. Explainability — reading the model, not just the numbers

**Lasso coefficients (LEAR).** Directly readable: a positive coefficient
on `price_lag_24h` means "yesterday's price at this hour pulls today's
prediction up." A near-zero coefficient on a feature means the model
found it unhelpful once other features were accounted for — not that the
feature is meaningless in the world, just redundant given what else is in
the model.

**SHAP values (for XGBoost, a natural extension).** SHAP breaks down a
single prediction into "how much did each feature push this specific
forecast up or down from the average." It's the standard way to make
tree-based models explainable, and would be a strong "here's how I'd
extend this" answer if asked how you'd make the XGBoost model less of a
black box.

---

## 7. The AI narrative layer — think critically about this part

This is the part most likely to get scrutinized, because "I added an AI
chatbot" is now a red flag for interviewers unless you can show you
thought about it properly. Be ready to explain:

- **Grounding.** The LLM is given *computed statistics*, never raw data —
  it can't invent a number because it's only asked to narrate numbers you
  already calculated and verified. This is the difference between "AI
  wrapper" and "AI feature done responsibly."
- **Cost and latency design.** One cached call per day, not per page
  view. Know roughly what that costs (a few cents/month at real traffic)
  and why that matters at scale.
- **Failure modes.** What happens if the LLM call fails, times out, or
  (despite grounding) still says something misleading? The current
  scaffold falls back to a mock/template narrative — a real product needs
  a similar graceful degradation path.
- **The honest limitation.** An LLM narrating pre-computed stats is not
  "AI doing forecasting" — the forecasting is still LEAR/XGBoost. Be
  precise about this distinction if asked; conflating the two is the
  fastest way to lose credibility with a technical interviewer.

---

## 8. How this compares to what Montel / QuantRisk actually do

Realistically, you cannot fully replicate what enterprise tools do,
because:

- They ingest **paid, proprietary data** — weather forecast feeds
  (not just historical weather), scheduled outage reports, cross-border
  transmission capacity forecasts, and often direct feeds from grid
  operators that aren't public.
- They forecast at **finer resolution and longer horizons** (down to
  5-minute intraday, up to 45 days ahead) with dedicated infrastructure.
- Their models are almost certainly **ensembles of many specialized
  models**, tuned and retrained continuously by full-time quant teams —
  not something a single portfolio project reproduces.

What you *can* legitimately claim: the same core methodology family
(fundamentals + autoregression, or ML on engineered features) that the
public literature says these tools are built on, benchmarked with the
same academic reference points the field uses. The honest, accurate
pitch is "built on the same methodological foundations as commercial
tools, using public data" — not "as accurate as a paid enterprise
product." Overclaiming the latter in an interview is a credibility risk;
the former is both true and still impressive for a self-directed
portfolio project.

---

## 9. Reflection questions to be able to answer out loud

Practice answering these in plain language, no notes:

1. Why did prices spike on [some specific day in your data] — walk me
   through the mechanism, not just "the model predicted it."
2. What's the biggest weakness of your current approach?
3. If you had another month, what's the single highest-value thing you'd
   add — and why that, not something else?
4. Why is this different from just asking ChatGPT to predict electricity
   prices?
5. What would break if Italy's generation mix changed dramatically (e.g.
   a large new gas plant, or a big nuclear restart)? Would your model
   silently keep giving bad predictions, and how would you catch that?
   (This is really asking about *model drift monitoring* — a real
   production concern worth having a one-sentence answer for.)

---

## 10. If you want to go deeper

- Lago, Marcjasz, De Schutter & Weron (2021), *"Forecasting day-ahead
  electricity prices: A review of state-of-the-art algorithms, best
  practices and an open-access benchmark,"* Applied Energy — the paper
  behind this project's baseline methodology.
- `epftoolbox` (github.com/jeslago/epftoolbox) — the open-source
  implementation of the above, worth skimming even if you don't use it
  directly.
- ENTSO-E Transparency Platform docs — for understanding exactly what
  data is and isn't publicly available for European power markets.
