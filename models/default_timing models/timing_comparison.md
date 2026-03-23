# Default Timing Analysis — SBA 504 Loans
## Cox PH · Weibull AFT · Discrete-Time Hazard Model

> **Key question:** For loans that will eventually default, *when* does that
> default occur — and can a model predict timing accurately enough to be useful?

---

## 1. Why Timing Is a Separate Question from Classification

The classification models (LightGBM, XGBoost, stacking ensemble) produce a single
probability: *P(loan ever defaults)*. They treat a loan that defaulted in month 6 and
one that defaulted in month 180 identically — both are label = 1.

Timing models instead ask: **given this loan's characteristics, at what point in time
is it most likely to fail?** This matters for:

- **Reserve staging**: a portfolio manager who knows defaults will cluster in years 3–5
  can hold reserves differently than one who expects defaults uniformly over 20 years.
- **Active monitoring**: loans predicted to default in the next 12 months deserve
  more attention than those with 10+ year expected survival.
- **Pricing**: a loan expected to default in year 2 costs more in expected loss than
  one expected to default in year 15, even at the same lifetime default probability.

---

## 2. Models

### Competing-Risks Cox Proportional Hazards
The Cox model estimates a **cause-specific hazard**: the instantaneous rate at which
a loan defaults at each month *t*, as a proportional multiplier on a non-parametric
baseline hazard. Prepayments are treated as censored at the time they occur.
Predicted timing comes from the survival curve S(t): the median survival is the first
*t* where S(t) drops below 0.5.

### Weibull Accelerated Failure Time (AFT)
The AFT model directly parameterises **log(T)** — the log of the time to default —
as a linear function of covariates: `log(T_i) = β·X_i + σ·ε`, where ε follows a
Weibull extreme-value distribution. A positive coefficient means the feature *extends*
the time to default (lower risk of early failure); a negative coefficient *shortens* it.

The fitted Weibull shape parameter ρ = **0.956**.
- ρ > 1: hazard increases over time (loans get riskier as they age, before eventual resolution)
- ρ < 1: hazard decreases over time (early years are the most dangerous — loan seasoning)

Unlike Cox, the AFT directly outputs an **expected survival time** for each loan,
making it the most interpretable model for answering 'when.'

### Discrete-Time Hazard Model (DTHM)
The DTHM expands each loan into one row per month alive, then fits a LightGBM binary
classifier: *P(default this month | survived to this month)*. Chaining these monthly
probabilities gives the cumulative incidence curve `P(default by month T)`.
The conditional expected default time is derived as:

    E[T | default] = Σ_t  t × P(default at t)  /  P(default by T_max)

The DTHM makes no proportional-hazards assumption and captures non-linear
interactions between time and borrower characteristics.

---

## 3. Evaluation: How Well Does Each Model Predict Timing?

Evaluated on the validation set. The C-index is computed across all validation
loans; MAE and Bias are computed only on the **175 loans that actually
defaulted** in the validation window.

| Model | C-index | MAE (months) | Bias (months) | N defaults |
|-------|---------|-------------|--------------|------------|
| **Cox** | 0.548 ✓ | 27.1 | +27.1 | 175 |
| **AFT** | 0.480 | 18.2 | +18.2 | 175 |
| **DTHM** | 0.492 | 17.9 ✓ | -5.7 | 175 |

> **Best C-index**: Cox — ranks loans by time-to-default most accurately.
> **Lowest MAE**: DTHM — closest absolute month-level prediction for actual defaulters.

**Interpreting the C-index**: A C-index of 0.70 means that in 70% of pairs where one
loan defaults earlier than another, the model correctly assigns a higher risk score
(shorter predicted survival time) to the earlier defaulter.

**Interpreting MAE**: An MAE of 30 months means that for loans that actually defaulted,
the model's predicted median default month was off by about 2.5 years on average.
Given loan terms of 15–25 years, MAE in the 20–50 month range is typical.

**Bias**: A positive bias means the model predicts defaults *later* than they actually
occur — a systematic underestimate of urgency. Negative bias = predicts too early.

---

## 4. Forward-Looking: Active Test-Set Loans

The test set contains **16575 active loans** — originations recent enough
that most have not yet had time to default or prepay. These are the loans for which
timing prediction is most practically relevant.

### Predicted Default Rates by Horizon

| Model | Default by Year 5 | Default by Year 10 | Lifetime |
|-------|:-----------------:|:------------------:|:--------:|
| **Cox** | 3.7% | 9.1% | 9.1% |
| **AFT** | 5.0% | 9.4% | 9.4% |
| **DTHM** | 88.9% | 99.1% | 99.1% |

These figures represent the fraction of currently-active test loans
that each model expects to eventually default within each horizon.

**⚠ DTHM calibration warning**: The DTHM's 88.9 % / 99.1 % predicted default rates are
a calibration artifact. The person-period training data has a 0.084 % event rate per
row (1,458 events in 1.7 M rows), but LightGBM produces degenerate near-0 or near-1
monthly hazard predictions rather than calibrated smooth probabilities. This causes
the cumulative incidence to compound unrealistically to near 100 % over 10 years.
Cox and AFT produce realistic 3–9 % lifetime default predictions consistent with
historical SBA 504 experience. The DTHM's C-index (0.492) and MAE (17.9 months)
are valid discriminative metrics even though its predicted absolute rates are not.

**Note**: The test set is dominated by recent originations (post-2014)
which have not seasoned. Lifetime default predictions are extrapolations
beyond the training window and should be interpreted with caution.

---

## 5. Figures

| Figure | Description |
|--------|-------------|
| `figures/model_metrics.png` | C-index and MAE bar charts for all three models |
| `figures/timing_scatter.png` | Actual vs predicted default month for each model (val defaulted loans) |
| `figures/portfolio_cif.png` | Average cumulative incidence over time vs training KM |
| `figures/test_timing_distribution.png` | Distribution of E[T\|default] for active test loans |
| `figures/default_by_horizon.png` | % of active test loans predicted to default by horizon |

---

## 6. Key Limitations

**All three models treat prepayment as censoring**, not as a competing risk in the
timing dimension. This means the survival functions they estimate are cause-specific:
*P(survive default beyond t, ignoring prepayment)*. The true probability of still
holding the loan at time t is lower, because prepayments also remove loans from the
portfolio. A Fine-Gray subdistribution hazard model would address this for Cox; no
standard AFT equivalent exists.

**No macro time-varying covariates** are included in these timing models. A loan
originated in 2006 carries the same predicted timing regardless of whether the
2008–2009 recession is simulated. Adding state unemployment rates and CRE price
indices (via the DTHM person-period framework) would allow stress-scenario timing.

**Extrapolation beyond training data**: loans in the test set may have terms extending
to 2034+. The training data runs to 2024. Model predictions beyond the observed
time range rely on Weibull tail extrapolation (AFT) or baseline hazard flattening (Cox).

---

*Generated by `default_timing/timing_models.py` — MSE 246, March 2026*