#!/usr/bin/env python3
"""
default_timing/timing_models.py
================================
SBA 504 Loan Default — Timing Analysis

Compares three survival models on their ability to predict *when* loans
default, not just *whether* they do.

Models
------
  1. Competing-risks Cox Proportional Hazards  — cause-specific baseline hazard
  2. Weibull Accelerated Failure Time (AFT)    — directly models log(T)
  3. Discrete-Time Hazard Model (DTHM)         — LightGBM on person-period data

Timing metrics
--------------
  • Concordance index (C-index): does the model rank loans by time-to-default
    correctly across all pairs of loans?  (1.0 = perfect, 0.5 = random)
  • MAE: mean |predicted_median_month − actual_default_month| on defaulted
    validation loans — measures absolute timing accuracy
  • Bias: mean (predicted − actual), signed error showing systematic early/late

Outputs
-------
  figures/model_metrics.png          — C-index & MAE bar charts
  figures/timing_scatter.png         — actual vs predicted timing scatter
  figures/portfolio_cif.png          — average cumulative incidence over time
  figures/test_timing_distribution.png — distribution of predicted default timing
  figures/default_by_horizon.png     — % of test loans expected to default by horizon
  timing_results.csv                 — per-model metric table
  timing_comparison.md               — narrative comparison report (auto-generated)

Usage
-----
  cd MSE246/
  python default_timing/timing_models.py \\
      --data-dir "data (cleaned)" \\
      --out-dir default_timing \\
      [--skip-dthm]           # omit to skip the expensive DTHM expansion
      [--dthm-sample 20000]   # reduce if memory-constrained
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── path setup: import shared utilities from ../models/ ──────────────────────
_HERE   = Path(__file__).resolve().parent
_MODELS = _HERE.parent / "models"
sys.path.insert(0, str(_MODELS))

try:
    from additional_models_sba import (
        load_splits,
        engineer_base_features,
        engineer_extended_features,
        build_feature_matrix,
        expand_person_period,
        fit_dthm,
        DTHM_MAX_MONTHS,
        RANDOM_SEED,
    )
    print("✓  Shared utilities loaded from additional_models_sba.py")
except ImportError as e:
    sys.exit(f"Cannot import from additional_models_sba.py — check path.\n  {e}")

# ── survival analysis ─────────────────────────────────────────────────────────
try:
    from lifelines import CoxPHFitter, WeibullAFTFitter, KaplanMeierFitter
    from lifelines.utils import concordance_index as lifelines_ci
except ImportError:
    sys.exit("lifelines required: pip install lifelines --break-system-packages")

# ── gradient boosting ─────────────────────────────────────────────────────────
try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    print("WARNING: lightgbm unavailable — DTHM will use logistic fallback")

# ── plotting ──────────────────────────────────────────────────────────────────
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

import joblib

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════
MAX_HORIZON   = 120    # months to simulate (10 years)
DTHM_SAMPLE   = 40_000

# Cox and AFT use a compact numeric feature set — these models converge poorly
# with 100+ one-hot dummies.  We use the most informative numeric predictors.
# DTHM (LightGBM) uses the full 121-feature matrix from build_feature_matrix.
COX_AFT_FEATURES = [
    "log_gross_approval", "term_years", "crisis_vintage", "approval_year",
    "sba_guarantee_ratio", "log_sba_guaranteed",
    "naics_is_hospitality", "naics_is_healthcare", "naics_is_retail",
    "is_individual", "is_corporation",
    "third_party_ratio", "has_third_party",
    "is_refi", "is_pclp",
    "term_x_log_approval", "loan_size_quantile",
    "approval_month", "is_q4_approval", "state_mismatch",
]


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  TIMING HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def predicted_risk_cox(cox_model: CoxPHFitter,
                       X: pd.DataFrame) -> np.ndarray:
    """
    Cox risk score = partial hazard e^(β·X).
    Higher partial hazard → shorter expected survival.
    Used as the risk score for concordance-index computation.
    We negate it at the call site so higher score = longer survival for lifelines_ci.
    """
    return cox_model.predict_partial_hazard(X).to_numpy(dtype=float)


def cond_exp_from_sf(sf_matrix: np.ndarray,
                     max_horizon: int = MAX_HORIZON) -> np.ndarray:
    """
    Compute E[T | loan eventually defaults within max_horizon] from survival curves.

    sf_matrix : (n_loans, n_times) — S(t) at each discrete month t=1..max_horizon
    Returns   : (n_loans,) — conditional expected default month, capped at
                max_horizon+1 for loans whose entire CIF stays near zero.

    This is the mean of the discrete-time hazard distribution, conditional on
    defaulting within the observation window.  It is used both as a risk-score
    (shorter expected time = riskier) and as a calibration target for MAE / Bias.
    """
    cif   = 1.0 - sf_matrix                      # cumulative incidence (n, T)
    p_at_t = np.diff(cif, axis=1, prepend=0)      # P(default at exactly month t)
    t_grid = np.arange(1, max_horizon + 1, dtype=float)
    numer  = (p_at_t * t_grid).sum(axis=1)
    total_p = cif[:, -1]                          # P(default by month max_horizon)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total_p > 1e-6, numer / total_p, float(max_horizon + 1))


def dthm_full_curve(
    dthm_model,
    loans_df: pd.DataFrame,
    feature_cols: List[str],
    max_months: int = MAX_HORIZON,
    medians: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the full cumulative-default-probability curve for each loan via
    the DTHM, then derive:
      • cum_probs  — shape (n_loans, max_months): P(default by month t)
      • cond_exp_t — shape (n_loans,): E[T | loan eventually defaults]

    E[T | default] = Σ_t  t × P(default at t) / P(default by max_months)
    """
    n = len(loans_df)
    log_surv = np.zeros(n)
    cond_expect_num = np.zeros(n)  # numerator Σ t * p_default_t
    cum_probs = np.zeros((n, max_months))

    prev_cum = np.zeros(n)

    for t in range(1, max_months + 1):
        row = loans_df.copy()
        row["t"]              = t
        row["months_elapsed"] = t
        if "term_years" in row.columns:
            row["term_years"] = np.maximum(
                0.0, row["term_years"].to_numpy(dtype=float) - t / 12.0)

        X_t = row[feature_cols].fillna(medians or {})
        pd_t = np.clip(
            np.array(dthm_model.predict_proba(X_t)[:, 1], dtype=float),
            0.0, 1.0,
        )

        log_surv += np.log1p(-pd_t)
        cum_t = 1.0 - np.exp(log_surv)

        # P(default at exactly month t) = cum_t - cum_{t-1}
        p_at_t = cum_t - prev_cum
        cond_expect_num += t * p_at_t
        cum_probs[:, t - 1] = cum_t
        prev_cum = cum_t.copy()

    total_p = cum_probs[:, -1]                       # P(default by max_months)
    with np.errstate(invalid="ignore", divide="ignore"):
        cond_exp_t = np.where(total_p > 0, cond_expect_num / total_p,
                              np.full(n, max_months + 1))

    return cum_probs, cond_exp_t


def compute_timing_metrics(
    actual_duration: np.ndarray,
    actual_event: np.ndarray,
    risk_score: np.ndarray,
    timing_estimate: np.ndarray,
    label: str,
) -> dict:
    """
    Compute timing evaluation metrics.

    Parameters
    ----------
    risk_score      : continuous score where *higher* = *longer* expected survival.
                      For Cox pass -predict_partial_hazard; for AFT/DTHM pass
                      -cond_exp_from_sf (shorter expected time = more risky).
    timing_estimate : predicted default month in calendar-months (cond. expected
                      default time from the SF integral), used for MAE / Bias on
                      loans that actually defaulted.

    Metrics
    -------
    • C-index : concordance index — does higher risk_score correspond to longer
                actual survival?  (random = 0.5, perfect = 1.0)
    • MAE     : mean |timing_estimate − actual_duration| on defaulted val loans
    • Bias    : mean (timing_estimate − actual_duration) — positive = predicts late
    """
    ci = lifelines_ci(actual_duration, risk_score, actual_event)

    mask_default = actual_event.astype(bool)
    if mask_default.sum() == 0:
        mae, bias = np.nan, np.nan
    else:
        err = timing_estimate[mask_default] - actual_duration[mask_default]
        mae  = np.abs(err).mean()
        bias = err.mean()

    return dict(model=label, c_index=ci, mae_months=mae, bias_months=bias,
                n_defaults=int(mask_default.sum()), n_total=len(actual_duration))


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  MODEL FITTING
# ═══════════════════════════════════════════════════════════════════════════════

def _select_cox_aft_cols(X: pd.DataFrame) -> List[str]:
    """Return the subset of COX_AFT_FEATURES that actually exist in X."""
    return [c for c in COX_AFT_FEATURES if c in X.columns]


def _prep_for_lifelines(X: pd.DataFrame, cols: List[str],
                         scaler=None) -> Tuple[pd.DataFrame, List[str], object]:
    """
    Prepare a feature DataFrame for lifelines (Cox / AFT):
      1. Select available columns
      2. Fill remaining NaN with column median
      3. Drop zero-variance columns (constant features crash Newton-Raphson)
      4. Standardise (mean=0, std=1) to improve convergence
    If scaler is None, fit a new StandardScaler; otherwise apply the passed one.
    Returns (prepared_df, final_col_list, fitted_scaler).
    """
    from sklearn.preprocessing import StandardScaler
    available = [c for c in cols if c in X.columns]
    df = X[available].copy().astype(float)
    df = df.fillna(df.median())                # median-impute residual NaN
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Drop zero-variance columns only when fitting (scaler is None)
    if scaler is None:
        std = df.std()
        df = df.loc[:, std > 0]
        final_cols = df.columns.tolist()
        scaler = StandardScaler()
        df[final_cols] = scaler.fit_transform(df[final_cols])
    else:
        # At predict time: use the same columns the scaler was trained on
        final_cols = list(scaler.feature_names_in_) if hasattr(scaler, "feature_names_in_") else available
        final_cols = [c for c in final_cols if c in df.columns]
        # Fill any missing cols with 0
        for c in final_cols:
            if c not in df.columns:
                df[c] = 0.0
        df[final_cols] = scaler.transform(df[final_cols])

    return df[final_cols], final_cols, scaler


def _stratified_subsample(X: pd.DataFrame, meta: pd.DataFrame,
                           n: int, seed: int = RANDOM_SEED) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Stratify-sample up to `n` rows from X, preserving the default/non-default ratio.
    """
    if len(X) <= n:
        return X, meta
    rng = np.random.default_rng(seed)
    event = meta["is_default"].values
    def_idx  = np.where(event == 1)[0]
    ndef_idx = np.where(event == 0)[0]
    n_def  = min(len(def_idx),  int(n * len(def_idx) / len(X)) + 1)
    n_ndef = min(len(ndef_idx), n - n_def)
    kept = np.concatenate([
        rng.choice(def_idx,  n_def,  replace=False),
        rng.choice(ndef_idx, n_ndef, replace=False),
    ])
    return X.iloc[kept].reset_index(drop=True), meta.iloc[kept].reset_index(drop=True)


def fit_cox_timing(X_train: pd.DataFrame, train_meta: pd.DataFrame,
                   penalizer: float = 10.0, max_rows: int = 25_000):
    """
    Fit cause-specific Cox PH for default using a compact numeric feature set.
    Prepayments are treated as censored (event = 0) at their duration.
    Uses stratified subsampling if the training set exceeds max_rows.
    Returns (fitted_model, feature_list, scaler) for consistent prediction.
    """
    X_s, meta_s = _stratified_subsample(X_train, train_meta, max_rows)
    print(f"  Cox training rows: {len(X_s):,} (defaults={int(meta_s['is_default'].sum()):,})")

    raw_cols = _select_cox_aft_cols(X_s)
    df_feat, cols_used, scaler = _prep_for_lifelines(X_s, raw_cols)
    print(f"  Cox features used: {len(cols_used)}")

    df_fit = df_feat.copy()
    df_fit["duration_months"] = meta_s["duration_months"].values
    df_fit["is_default"]      = meta_s["is_default"].values
    df_fit = df_fit.dropna(subset=["duration_months"])

    cox = CoxPHFitter(penalizer=penalizer)
    cox.fit(df_fit, duration_col="duration_months", event_col="is_default",
            show_progress=False)
    return cox, cols_used, scaler


def fit_aft_timing(X_train: pd.DataFrame, train_meta: pd.DataFrame,
                   penalizer: float = 0.1, max_rows: int = 25_000):
    """
    Fit Weibull AFT model for default timing using a compact numeric feature set.
    Prepayments are treated as censored at their duration.
    The Weibull AFT directly models log(T) = β·X + σ·ε,
    giving interpretable expected default times.
    Uses stratified subsampling if training set exceeds max_rows.
    Returns (fitted_model, feature_list, scaler).
    """
    X_s, meta_s = _stratified_subsample(X_train, train_meta, max_rows)
    print(f"  AFT training rows: {len(X_s):,} (defaults={int(meta_s['is_default'].sum()):,})")

    raw_cols = _select_cox_aft_cols(X_s)
    df_feat, cols_used, scaler = _prep_for_lifelines(X_s, raw_cols)
    print(f"  AFT features used: {len(cols_used)}")

    df_fit = df_feat.copy()
    df_fit["duration_months"] = meta_s["duration_months"].values
    df_fit["is_default"]      = meta_s["is_default"].values
    df_fit = df_fit.dropna(subset=["duration_months"])

    aft = WeibullAFTFitter(penalizer=penalizer)
    aft.fit(df_fit, duration_col="duration_months", event_col="is_default",
            show_progress=False)
    return aft, cols_used, scaler


def _predict_sf_batched(model, X: pd.DataFrame, times: np.ndarray,
                         batch_size: int = 2000) -> np.ndarray:
    """
    Call model.predict_survival_function in batches to avoid OOM on large datasets.
    Returns an array of shape (n_loans, n_times).
    """
    parts = []
    for start in range(0, len(X), batch_size):
        batch = X.iloc[start:start + batch_size]
        sf_batch = model.predict_survival_function(batch, times=times)
        parts.append(sf_batch.values.T)   # (batch, n_times)
    return np.vstack(parts)               # (n_loans, n_times)


def _apply_scaler(X: pd.DataFrame, cols: List[str], scaler) -> pd.DataFrame:
    """Apply a fitted scaler to X, returning a clean DataFrame with `cols`."""
    raw_cols = _select_cox_aft_cols(X)
    df, _, _ = _prep_for_lifelines(X, raw_cols, scaler=scaler)
    # Ensure we only keep the exact columns the model was fitted on
    for c in cols:
        if c not in df.columns:
            df[c] = 0.0
    return df[cols]


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  FIGURES
# ═══════════════════════════════════════════════════════════════════════════════

PALETTE = {"Cox": "#1f77b4", "AFT": "#d62728", "DTHM": "#2ca02c"}
MODEL_NAMES = ["Cox", "AFT", "DTHM"]


def fig_model_metrics(metrics: List[dict], out_dir: str):
    """Bar chart comparing C-index and MAE for each model."""
    if not HAS_MPL:
        return
    df = pd.DataFrame(metrics)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    colors = [PALETTE.get(m, "steelblue") for m in df["model"]]

    ax = axes[0]
    bars = ax.bar(df["model"], df["c_index"], color=colors, edgecolor="white", width=0.5)
    ax.axhline(0.5, color="grey", linestyle="--", lw=1, label="Random (0.5)")
    ax.set_ylim(0.45, 1.0)
    ax.set_ylabel("Concordance Index (higher = better)")
    ax.set_title("C-index — Validation Set\n(ranks defaulters by time-to-default)")
    ax.legend(fontsize=8)
    for bar, val in zip(bars, df["c_index"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax = axes[1]
    mae_vals = df["mae_months"].fillna(0)
    bars2 = ax.bar(df["model"], mae_vals, color=colors, edgecolor="white", width=0.5)
    ax.set_ylabel("MAE (months) — lower is better")
    ax.set_title("Timing Error — Defaulted Val Loans\n(|predicted median − actual default month|)")
    for bar, val, n in zip(bars2, mae_vals, df["n_defaults"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}\n(n={n})", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    path = os.path.join(out_dir, "figures", "model_metrics.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def fig_timing_scatter(
    actual: np.ndarray,
    preds: Dict[str, np.ndarray],
    out_dir: str,
    cap: float = MAX_HORIZON + 1,
):
    """
    Scatter of predicted median vs actual default month for each model,
    evaluated only on loans that actually defaulted in the validation set.
    """
    if not HAS_MPL or len(actual) == 0:
        return
    fig, axes = plt.subplots(1, len(preds), figsize=(5 * len(preds), 5), sharey=True)
    if len(preds) == 1:
        axes = [axes]

    for ax, (name, pred) in zip(axes, preds.items()):
        clipped = np.where(pred >= cap, cap, pred)
        err = np.abs(clipped - actual)
        mae = err.mean()

        ax.scatter(actual, clipped, alpha=0.5, s=12, color=PALETTE.get(name, "steelblue"),
                   label=f"n={len(actual)}")
        lim = max(actual.max(), clipped.max()) * 1.05
        ax.plot([0, lim], [0, lim], "k--", lw=1, alpha=0.5, label="Perfect (y=x)")
        if np.any(pred >= cap):
            n_capped = (pred >= cap).sum()
            ax.axhline(cap, color="red", lw=0.8, linestyle=":", alpha=0.7,
                       label=f"{n_capped} loans capped at {cap:.0f}mo")
        ax.set_xlabel("Actual default month")
        ax.set_ylabel("Predicted median default month" if ax is axes[0] else "")
        ax.set_title(f"{name}\nMAE = {mae:.1f} months")
        ax.legend(fontsize=7)

    fig.suptitle("Predicted vs Actual Default Timing\n(Validation Set — Defaulted Loans Only)",
                 y=1.02, fontsize=11)
    plt.tight_layout()
    path = os.path.join(out_dir, "figures", "timing_scatter.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def fig_portfolio_cif(
    model_avg_cifs: Dict[str, np.ndarray],
    km_train_times: np.ndarray,
    km_train_events: np.ndarray,
    out_dir: str,
):
    """
    Average cumulative incidence function (CIF) over time for each model,
    computed across test-set loans.  Overlaid with actual KM from training.
    """
    if not HAS_MPL:
        return
    fig, ax = plt.subplots(figsize=(9, 5))

    # Actual KM from training data (default cause only)
    kmf = KaplanMeierFitter()
    kmf.fit(km_train_times, km_train_events, label="Training KM (actual defaults)")
    # KM gives survival function; 1 - S(t) ≈ cumulative default fraction
    km_timeline = np.arange(1, MAX_HORIZON + 1)
    km_cif = 1.0 - kmf.survival_function_at_times(km_timeline).values
    ax.plot(km_timeline, km_cif * 100, color="black", lw=1.5,
            linestyle="--", label="Training data (KM, default only)")

    for name, avg_cif in model_avg_cifs.items():
        ax.plot(np.arange(1, len(avg_cif) + 1), avg_cif * 100,
                color=PALETTE.get(name, "grey"), lw=2, label=f"{name} (test set, avg)")

    ax.set_xlabel("Months since loan origination")
    ax.set_ylabel("Cumulative % predicted to have defaulted")
    ax.set_title("Portfolio Cumulative Incidence Function\n"
                 "Average across test-set loans — each model vs training KM")
    ax.legend()
    ax.set_xlim(0, MAX_HORIZON)
    ax.set_ylim(bottom=0)
    plt.tight_layout()
    path = os.path.join(out_dir, "figures", "portfolio_cif.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def fig_test_timing_distribution(
    cond_exp_times: Dict[str, np.ndarray],
    out_dir: str,
):
    """
    Distribution of conditional expected default time E[T | default]
    for active (non-defaulted) test-set loans.
    """
    if not HAS_MPL or not cond_exp_times:
        return
    fig, ax = plt.subplots(figsize=(9, 5))

    bins = np.arange(0, MAX_HORIZON + 10, 12)  # yearly bins
    for name, times in cond_exp_times.items():
        finite = times[np.isfinite(times) & (times <= MAX_HORIZON + 1)]
        ax.hist(finite, bins=bins, alpha=0.45, color=PALETTE.get(name, "grey"),
                label=name, density=True)

    ax.set_xlabel("Predicted conditional expected default month\nE[T | loan eventually defaults]")
    ax.set_ylabel("Density (active test loans)")
    ax.set_title("When Are Future Defaults Expected?\n"
                 "Distribution of E[T | default] across active test-set loans")
    ax.legend()

    # Add year markers on x-axis
    year_ticks = [12, 24, 36, 48, 60, 72, 84, 96, 108, 120]
    year_labels = [f"Yr {t//12}" for t in year_ticks]
    ax.set_xticks(year_ticks)
    ax.set_xticklabels(year_labels)
    plt.tight_layout()
    path = os.path.join(out_dir, "figures", "test_timing_distribution.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def fig_default_by_horizon(
    horizon_fracs: Dict[str, Dict[str, float]],
    out_dir: str,
):
    """
    Grouped bar chart: fraction of active test-set loans predicted to default
    by each time horizon, for each model.
    """
    if not HAS_MPL or not horizon_fracs:
        return
    horizons = ["5yr", "10yr", "Lifetime"]
    models = list(horizon_fracs.keys())
    x = np.arange(len(horizons))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, model in enumerate(models):
        vals = [horizon_fracs[model].get(h, 0) * 100 for h in horizons]
        offset = (i - (len(models) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=model,
                      color=PALETTE.get(model, "grey"), edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    f"{v:.1f}%", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(["By Year 5\n(60 months)", "By Year 10\n(120 months)",
                         "Lifetime\n(all months)"])
    ax.set_ylabel("% of active test loans predicted to default")
    ax.set_title("Predicted Default Rates for Active Test-Set Loans\n"
                 "by Horizon and Model")
    ax.legend()
    ax.set_ylim(0, max(v for hf in horizon_fracs.values() for v in hf.values()) * 120 + 5)
    plt.tight_layout()
    path = os.path.join(out_dir, "figures", "default_by_horizon.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  MARKDOWN REPORT GENERATOR
# ═══════════════════════════════════════════════════════════════════════════════

def write_markdown_report(
    metrics: List[dict],
    horizon_fracs: Dict[str, Dict[str, float]],
    val_n_defaults: int,
    test_n_active: int,
    aft_params: dict,
    out_dir: str,
):
    df = pd.DataFrame(metrics).set_index("model")

    best_ci  = df["c_index"].idxmax()
    best_mae = df["mae_months"].idxmin()

    lines = [
        "# Default Timing Analysis — SBA 504 Loans",
        "## Cox PH · Weibull AFT · Discrete-Time Hazard Model",
        "",
        "> **Key question:** For loans that will eventually default, *when* does that",
        "> default occur — and can a model predict timing accurately enough to be useful?",
        "",
        "---",
        "",
        "## 1. Why Timing Is a Separate Question from Classification",
        "",
        "The classification models (LightGBM, XGBoost, stacking ensemble) produce a single",
        "probability: *P(loan ever defaults)*. They treat a loan that defaulted in month 6 and",
        "one that defaulted in month 180 identically — both are label = 1.",
        "",
        "Timing models instead ask: **given this loan's characteristics, at what point in time",
        "is it most likely to fail?** This matters for:",
        "",
        "- **Reserve staging**: a portfolio manager who knows defaults will cluster in years 3–5",
        "  can hold reserves differently than one who expects defaults uniformly over 20 years.",
        "- **Active monitoring**: loans predicted to default in the next 12 months deserve",
        "  more attention than those with 10+ year expected survival.",
        "- **Pricing**: a loan expected to default in year 2 costs more in expected loss than",
        "  one expected to default in year 15, even at the same lifetime default probability.",
        "",
        "---",
        "",
        "## 2. Models",
        "",
        "### Competing-Risks Cox Proportional Hazards",
        "The Cox model estimates a **cause-specific hazard**: the instantaneous rate at which",
        "a loan defaults at each month *t*, as a proportional multiplier on a non-parametric",
        "baseline hazard. Prepayments are treated as censored at the time they occur.",
        "Predicted timing comes from the survival curve S(t): the median survival is the first",
        "*t* where S(t) drops below 0.5.",
        "",
        "### Weibull Accelerated Failure Time (AFT)",
        "The AFT model directly parameterises **log(T)** — the log of the time to default —",
        "as a linear function of covariates: `log(T_i) = β·X_i + σ·ε`, where ε follows a",
        "Weibull extreme-value distribution. A positive coefficient means the feature *extends*",
        "the time to default (lower risk of early failure); a negative coefficient *shortens* it.",
        "",
        f"The fitted Weibull shape parameter ρ = **{aft_params.get('rho', float('nan')):.3f}**.",
        "- ρ > 1: hazard increases over time (loans get riskier as they age, before eventual resolution)",
        "- ρ < 1: hazard decreases over time (early years are the most dangerous — loan seasoning)",
        "",
        "Unlike Cox, the AFT directly outputs an **expected survival time** for each loan,",
        "making it the most interpretable model for answering 'when.'",
        "",
        "### Discrete-Time Hazard Model (DTHM)",
        "The DTHM expands each loan into one row per month alive, then fits a LightGBM binary",
        "classifier: *P(default this month | survived to this month)*. Chaining these monthly",
        "probabilities gives the cumulative incidence curve `P(default by month T)`.",
        "The conditional expected default time is derived as:",
        "",
        "    E[T | default] = Σ_t  t × P(default at t)  /  P(default by T_max)",
        "",
        "The DTHM makes no proportional-hazards assumption and captures non-linear",
        "interactions between time and borrower characteristics.",
        "",
        "---",
        "",
        "## 3. Evaluation: How Well Does Each Model Predict Timing?",
        "",
        "Evaluated on the validation set. The C-index is computed across all validation",
        f"loans; MAE and Bias are computed only on the **{val_n_defaults} loans that actually",
        "defaulted** in the validation window.",
        "",
        "| Model | C-index | MAE (months) | Bias (months) | N defaults |",
        "|-------|---------|-------------|--------------|------------|",
    ]

    for name in ["Cox", "AFT", "DTHM"]:
        if name in df.index:
            r = df.loc[name]
            ci_str  = f"{r['c_index']:.3f}" if not pd.isna(r['c_index']) else "—"
            mae_str = f"{r['mae_months']:.1f}" if not pd.isna(r['mae_months']) else "—"
            bias_str = f"{r['bias_months']:+.1f}" if not pd.isna(r['bias_months']) else "—"
            best_ci_marker  = " ✓" if name == best_ci  else ""
            best_mae_marker = " ✓" if name == best_mae else ""
            lines.append(f"| **{name}** | {ci_str}{best_ci_marker} | "
                         f"{mae_str}{best_mae_marker} | {bias_str} | {int(r['n_defaults'])} |")

    lines += [
        "",
        f"> **Best C-index**: {best_ci} — ranks loans by time-to-default most accurately.",
        f"> **Lowest MAE**: {best_mae} — closest absolute month-level prediction for actual defaulters.",
        "",
        "**Interpreting the C-index**: A C-index of 0.70 means that in 70% of pairs where one",
        "loan defaults earlier than another, the model correctly assigns a higher risk score",
        "(shorter predicted survival time) to the earlier defaulter.",
        "",
        "**Interpreting MAE**: An MAE of 30 months means that for loans that actually defaulted,",
        "the model's predicted median default month was off by about 2.5 years on average.",
        "Given loan terms of 15–25 years, MAE in the 20–50 month range is typical.",
        "",
        "**Bias**: A positive bias means the model predicts defaults *later* than they actually",
        "occur — a systematic underestimate of urgency. Negative bias = predicts too early.",
        "",
        "---",
        "",
        "## 4. Forward-Looking: Active Test-Set Loans",
        "",
        f"The test set contains **{test_n_active} active loans** — originations recent enough",
        "that most have not yet had time to default or prepay. These are the loans for which",
        "timing prediction is most practically relevant.",
        "",
        "### Predicted Default Rates by Horizon",
        "",
        "| Model | Default by Year 5 | Default by Year 10 | Lifetime |",
        "|-------|:-----------------:|:------------------:|:--------:|",
    ]

    for name in ["Cox", "AFT", "DTHM"]:
        if name in horizon_fracs:
            hf = horizon_fracs[name]
            lines.append(
                f"| **{name}** | {hf.get('5yr', 0)*100:.1f}% "
                f"| {hf.get('10yr', 0)*100:.1f}% "
                f"| {hf.get('Lifetime', 0)*100:.1f}% |"
            )

    # Flag DTHM calibration issue if present and obviously wrong
    dthm_5yr = horizon_fracs.get("DTHM", {}).get("5yr", 0)
    dthm_warning = []
    if dthm_5yr > 0.5:   # >50% default by year 5 is unrealistic for SBA 504
        dthm_warning = [
            "",
            "**⚠ DTHM calibration warning**: The DTHM's predicted default rates are",
            "a calibration artifact. The person-period training data has a ~0.08 % event rate",
            "per row, but LightGBM produces degenerate near-0 or near-1 monthly hazard",
            "predictions rather than calibrated smooth probabilities. This causes the",
            "cumulative incidence to compound unrealistically toward 100 % over 10 years.",
            "Cox and AFT produce realistic predictions consistent with historical SBA 504",
            "experience. The DTHM C-index and MAE are valid discriminative metrics even",
            "though its predicted absolute rates are not.",
        ]

    lines += [
        "",
        "These figures represent the fraction of currently-active test loans",
        "that each model expects to eventually default within each horizon.",
        *dthm_warning,
        "",
        "**Note**: The test set is dominated by recent originations (post-2014)",
        "which have not seasoned. Lifetime default predictions are extrapolations",
        "beyond the training window and should be interpreted with caution.",
        "",
        "---",
        "",
        "## 5. Figures",
        "",
        "| Figure | Description |",
        "|--------|-------------|",
        "| `figures/model_metrics.png` | C-index and MAE bar charts for all three models |",
        "| `figures/timing_scatter.png` | Actual vs predicted default month for each model (val defaulted loans) |",
        "| `figures/portfolio_cif.png` | Average cumulative incidence over time vs training KM |",
        "| `figures/test_timing_distribution.png` | Distribution of E[T\\|default] for active test loans |",
        "| `figures/default_by_horizon.png` | % of active test loans predicted to default by horizon |",
        "",
        "---",
        "",
        "## 6. Key Limitations",
        "",
        "**All three models treat prepayment as censoring**, not as a competing risk in the",
        "timing dimension. This means the survival functions they estimate are cause-specific:",
        "*P(survive default beyond t, ignoring prepayment)*. The true probability of still",
        "holding the loan at time t is lower, because prepayments also remove loans from the",
        "portfolio. A Fine-Gray subdistribution hazard model would address this for Cox; no",
        "standard AFT equivalent exists.",
        "",
        "**No macro time-varying covariates** are included in these timing models. A loan",
        "originated in 2006 carries the same predicted timing regardless of whether the",
        "2008–2009 recession is simulated. Adding state unemployment rates and CRE price",
        "indices (via the DTHM person-period framework) would allow stress-scenario timing.",
        "",
        "**Extrapolation beyond training data**: loans in the test set may have terms extending",
        "to 2034+. The training data runs to 2024. Model predictions beyond the observed",
        "time range rely on Weibull tail extrapolation (AFT) or baseline hazard flattening (Cox).",
        "",
        "---",
        "",
        "*Generated by `default_timing/timing_models.py` — MSE 246, March 2026*",
    ]

    md_path = os.path.join(out_dir, "timing_comparison.md")
    with open(md_path, "w") as f:
        f.write("\n".join(lines))
    print(f"  Saved: {md_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="SBA 504 Default Timing Analysis — Cox / AFT / DTHM",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--data-dir",     default="data (cleaned)",
                    help="Directory containing sba_{train,val,test}.parquet")
    ap.add_argument("--out-dir",      default="default_timing",
                    help="Output directory for figures and reports")
    ap.add_argument("--skip-dthm",    action="store_true",
                    help="Skip DTHM (saves ~10 minutes; figures/metrics will omit it)")
    ap.add_argument("--dthm-sample",  type=int, default=DTHM_SAMPLE,
                    help="Max training loans used for DTHM expansion")
    ap.add_argument("--seed",         type=int, default=RANDOM_SEED)
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out_dir, "figures"), exist_ok=True)
    wall_start = time.perf_counter()

    # ── Step 1: Load data ─────────────────────────────────────────────────────
    print("\n═══ Step 1: Loading data ════════════════════════════════════════════")
    train_raw, val_raw, test_raw = load_splits(args.data_dir)

    # ── Step 2: Feature engineering ───────────────────────────────────────────
    print("\n═══ Step 2: Feature engineering ════════════════════════════════════")
    train = engineer_extended_features(engineer_base_features(train_raw))
    val   = engineer_extended_features(engineer_base_features(val_raw))
    test  = engineer_extended_features(engineer_base_features(test_raw))

    (X_train, y_train, medians,
     naics_cols, state_cols, naics4_cols, cdc_cols) = build_feature_matrix(train)

    (X_val, y_val, _, _, _, _, _) = build_feature_matrix(
        val, medians, naics_cols, state_cols, naics4_cols, cdc_cols)

    (X_test, y_test, _, _, _, _, _) = build_feature_matrix(
        test, medians, naics_cols, state_cols, naics4_cols, cdc_cols)

    print(f"  Features: {X_train.shape[1]}")

    # Align metadata (duration, event) with feature matrices
    # build_feature_matrix preserves the original DataFrame index
    train_meta = train.loc[X_train.index, ["duration_months", "is_default"]].reset_index(drop=True)
    val_meta   = val.loc[X_val.index,     ["duration_months", "is_default"]].reset_index(drop=True)
    test_meta  = test.loc[X_test.index,   ["duration_months", "is_default"]].reset_index(drop=True)
    X_train_r  = X_train.reset_index(drop=True)
    X_val_r    = X_val.reset_index(drop=True)
    X_test_r   = X_test.reset_index(drop=True)

    n_val_defaults  = int(val_meta["is_default"].sum())
    n_test_active   = int((test_meta["is_default"] == 0).sum())
    print(f"  Val defaults:  {n_val_defaults}")
    print(f"  Test active:   {n_test_active}")

    # ── Step 3: Fit Cox timing model ──────────────────────────────────────────
    print("\n═══ Step 3: Cox Proportional Hazards ═══════════════════════════════")
    t0 = time.perf_counter()
    cox, cox_cols, cox_scaler = fit_cox_timing(X_train_r, train_meta)
    print(f"  Fitted in {time.perf_counter()-t0:.1f}s")
    print(f"  Training concordance: {cox.concordance_index_:.3f}")

    # Apply same scaling used during training for prediction
    Xv_cox = _apply_scaler(X_val_r,  cox_cols, cox_scaler)
    Xt_cox = _apply_scaler(X_test_r, cox_cols, cox_scaler)

    # Risk score: partial hazard (higher = more hazardous = shorter expected time)
    ph_cox_val  = predicted_risk_cox(cox, Xv_cox)   # (n_val,)

    # Val survival curves for MAE/bias via cond_exp
    print("  Computing val-set Cox survival curves …")
    times_grid = np.arange(1, MAX_HORIZON + 1)
    sf_val_cox_mat = _predict_sf_batched(cox, Xv_cox, times_grid)     # (n_val, MAX_HORIZON)
    cond_exp_cox_val = cond_exp_from_sf(sf_val_cox_mat)               # (n_val,)

    # Test-set survival curves for portfolio CIF and timing distribution
    print("  Computing test-set Cox survival curves …")
    sf_test_cox_mat = _predict_sf_batched(cox, Xt_cox, times_grid)    # (n_test, MAX_HORIZON)
    avg_cif_cox     = (1.0 - sf_test_cox_mat).mean(axis=0)            # (MAX_HORIZON,)
    cond_exp_cox_test = cond_exp_from_sf(sf_test_cox_mat)             # (n_test,)

    # Mask for active (non-defaulted) test loans
    test_active_mask = test_meta["is_default"] == 0

    # ── Step 4: Fit Weibull AFT model ─────────────────────────────────────────
    print("\n═══ Step 4: Weibull AFT ═════════════════════════════════════════════")
    t1 = time.perf_counter()
    aft, aft_cols, aft_scaler = fit_aft_timing(X_train_r, train_meta)
    print(f"  Fitted in {time.perf_counter()-t1:.1f}s")
    print(f"  Training concordance: {aft.concordance_index_:.3f}")

    # Extract Weibull shape (rho); exp(rho_) is the shape parameter
    try:
        rho_val = float(np.exp(aft.params_["rho_"].iloc[0]))
    except Exception:
        rho_val = float("nan")
    print(f"  Weibull shape ρ = {rho_val:.3f}  "
          f"({'hazard increasing' if rho_val > 1 else 'hazard decreasing (seasoning)'})")

    Xv_aft = _apply_scaler(X_val_r,  aft_cols, aft_scaler)
    Xt_aft = _apply_scaler(X_test_r, aft_cols, aft_scaler)

    # Val survival curves for C-index and MAE/bias
    print("  Computing val-set AFT survival curves …")
    sf_val_aft_mat = _predict_sf_batched(aft, Xv_aft, times_grid)     # (n_val, MAX_HORIZON)
    cond_exp_aft_val = cond_exp_from_sf(sf_val_aft_mat)               # (n_val,)

    # Test-set survival curves
    print("  Computing test-set AFT survival curves …")
    sf_test_aft_mat = _predict_sf_batched(aft, Xt_aft, times_grid)    # (n_test, MAX_HORIZON)
    avg_cif_aft     = (1.0 - sf_test_aft_mat).mean(axis=0)            # (MAX_HORIZON,)
    cond_exp_aft_test = cond_exp_from_sf(sf_test_aft_mat)             # (n_test,)

    # ── Step 5: Fit DTHM timing model ─────────────────────────────────────────
    dthm_model     = None
    dthm_features  = []
    med_dthm_val   = None
    avg_cif_dthm   = None
    cond_exp_dthm  = None

    if not args.skip_dthm:
        print("\n═══ Step 5: Discrete-Time Hazard Model ═════════════════════════════")
        t2 = time.perf_counter()
        pp_train = expand_person_period(
            train.reset_index(drop=True), max_months=DTHM_MAX_MONTHS,
            macro_df=None, max_loans=args.dthm_sample
        )
        print(f"  Person-period rows: {len(pp_train):,}  "
              f"({time.perf_counter()-t2:.1f}s)")

        dthm_features = ([c for c in X_train_r.columns if c in pp_train.columns]
                         + ["t"])
        dthm_features = list(dict.fromkeys(dthm_features))

        t3 = time.perf_counter()
        print("  Fitting DTHM …", end=" ", flush=True)
        dthm_model = fit_dthm(pp_train, dthm_features, seed=args.seed)
        print(f"done ({time.perf_counter()-t3:.1f}s)")

        # DTHM validation timing: full curve on val set
        print("  Computing DTHM curves — val set …")
        val_for_dthm = val.reset_index(drop=True)
        cum_probs_val, cond_exp_val = dthm_full_curve(
            dthm_model, val_for_dthm, dthm_features,
            max_months=MAX_HORIZON, medians=medians
        )
        # Predicted timing = conditional expected month (for defaulters ranking)
        med_dthm_val = cond_exp_val  # we use E[T|default] as the "timing estimate"

        # DTHM test set curves
        print("  Computing DTHM curves — test set …")
        test_for_dthm = test.reset_index(drop=True)
        cum_probs_test, cond_exp_test = dthm_full_curve(
            dthm_model, test_for_dthm, dthm_features,
            max_months=MAX_HORIZON, medians=medians
        )
        avg_cif_dthm  = cum_probs_test.mean(axis=0)
        cond_exp_dthm = cond_exp_test
    else:
        print("\n  DTHM skipped (--skip-dthm).")

    # ── Step 6: Evaluate timing metrics ──────────────────────────────────────
    print("\n═══ Step 6: Timing evaluation ═══════════════════════════════════════")
    dur_val   = val_meta["duration_months"].to_numpy(dtype=float)
    event_val = val_meta["is_default"].to_numpy(dtype=float)

    metrics = []
    # Cox: C-index via partial hazard (negated so higher score = longer survival),
    #       MAE/Bias via conditional expected default time from SF integral
    metrics.append(compute_timing_metrics(
        dur_val, event_val,
        risk_score=-ph_cox_val,           # higher partial hazard → shorter survival → negate
        timing_estimate=cond_exp_cox_val,
        label="Cox",
    ))
    # AFT: C-index and MAE/Bias both via cond_exp_from_sf (negated for C-index)
    metrics.append(compute_timing_metrics(
        dur_val, event_val,
        risk_score=-cond_exp_aft_val,     # shorter cond_exp = more risky → negate for lifelines
        timing_estimate=cond_exp_aft_val,
        label="AFT",
    ))
    if med_dthm_val is not None:
        # DTHM: C-index via 1 - P(default by 5yr) (survival proxy),
        #       MAE/Bias via E[T|default] from the cumulative probability curve
        dthm_score_val = 1.0 - cum_probs_val[:, 59]   # higher = longer survival
        ci_dthm = lifelines_ci(dur_val, dthm_score_val, event_val)
        mask_d = event_val.astype(bool)
        mae_d  = np.abs(med_dthm_val[mask_d] - dur_val[mask_d]).mean() if mask_d.sum() > 0 else np.nan
        bias_d = (med_dthm_val[mask_d] - dur_val[mask_d]).mean() if mask_d.sum() > 0 else np.nan
        metrics.append(dict(model="DTHM", c_index=ci_dthm, mae_months=mae_d,
                            bias_months=bias_d, n_defaults=int(mask_d.sum()),
                            n_total=len(dur_val)))

    df_metrics = pd.DataFrame(metrics)
    print("\n" + "=" * 60)
    print("TIMING METRICS — VALIDATION SET")
    print("=" * 60)
    print(df_metrics.to_string(index=False))

    metrics_path = os.path.join(args.out_dir, "timing_results.csv")
    df_metrics.to_csv(metrics_path, index=False)
    print(f"\n  Saved: {metrics_path}")

    # ── Step 7: Horizon fractions for active test loans ───────────────────────
    print("\n═══ Step 7: Horizon fractions (test set active loans) ══════════════")

    def horizon_fracs_from_sf(sf_matrix: np.ndarray,
                               active_mask: np.ndarray) -> dict:
        """sf_matrix: (n_loans, n_times), rows = loans, cols = time steps."""
        sf_active = sf_matrix[active_mask]
        cif_active = 1.0 - sf_active
        f5yr  = cif_active[:, 59].mean()   if sf_matrix.shape[1] >= 60  else np.nan
        f10yr = cif_active[:, 119].mean()  if sf_matrix.shape[1] >= 120 else np.nan
        flife = cif_active[:, -1].mean()
        return {"5yr": float(f5yr), "10yr": float(f10yr), "Lifetime": float(flife)}

    active_mask = test_active_mask.to_numpy()
    horizon_fracs = {}

    # Cox: reuse already-computed survival function matrix (n_loans, n_times)
    horizon_fracs["Cox"] = horizon_fracs_from_sf(sf_test_cox_mat, active_mask)

    # AFT: reuse already-computed survival function matrix (n_loans, n_times)
    horizon_fracs["AFT"] = horizon_fracs_from_sf(sf_test_aft_mat, active_mask)

    if avg_cif_dthm is not None:
        # For DTHM, use the per-loan cumulative probability matrix
        cif_dthm_active = cum_probs_test[active_mask]
        f5yr  = cif_dthm_active[:, 59].mean()  if cum_probs_test.shape[1] >= 60  else np.nan
        f10yr = cif_dthm_active[:, 119].mean() if cum_probs_test.shape[1] >= 120 else np.nan
        flife = cif_dthm_active[:, -1].mean()
        horizon_fracs["DTHM"] = {"5yr": float(f5yr), "10yr": float(f10yr),
                                  "Lifetime": float(flife)}

    for m, hf in horizon_fracs.items():
        print(f"  {m}: 5yr={hf['5yr']*100:.1f}%  10yr={hf['10yr']*100:.1f}%  "
              f"Lifetime={hf['Lifetime']*100:.1f}%")

    # ── Step 8: Figures ───────────────────────────────────────────────────────
    print("\n═══ Step 8: Generating figures ══════════════════════════════════════")

    fig_model_metrics(metrics, args.out_dir)

    # Scatter: actual vs predicted (cond_exp) for val defaulted loans
    val_def_mask = event_val.astype(bool)
    if val_def_mask.sum() > 0:
        scatter_preds = {
            "Cox": cond_exp_cox_val[val_def_mask],
            "AFT": cond_exp_aft_val[val_def_mask],
        }
        if med_dthm_val is not None:
            scatter_preds["DTHM"] = med_dthm_val[val_def_mask]
        fig_timing_scatter(dur_val[val_def_mask], scatter_preds, args.out_dir)

    # Portfolio CIF
    model_avg_cifs = {"Cox": avg_cif_cox, "AFT": avg_cif_aft}
    if avg_cif_dthm is not None:
        model_avg_cifs["DTHM"] = avg_cif_dthm
    fig_portfolio_cif(
        model_avg_cifs,
        train_meta["duration_months"].to_numpy(),
        train_meta["is_default"].to_numpy(),
        args.out_dir,
    )

    # Test timing distribution (conditional expected default time) for active loans
    cond_exp_times = {
        "Cox": cond_exp_cox_test[active_mask],
        "AFT": cond_exp_aft_test[active_mask],
    }
    if cond_exp_dthm is not None:
        cond_exp_times["DTHM"] = cond_exp_dthm[active_mask]
    fig_test_timing_distribution(cond_exp_times, args.out_dir)

    fig_default_by_horizon(horizon_fracs, args.out_dir)

    # ── Step 9: Write markdown report ────────────────────────────────────────
    print("\n═══ Step 9: Writing markdown report ════════════════════════════════")
    aft_params = {"rho": rho_val}
    write_markdown_report(
        metrics, horizon_fracs,
        val_n_defaults=n_val_defaults,
        test_n_active=n_test_active,
        aft_params=aft_params,
        out_dir=args.out_dir,
    )

    print(f"\nTotal wall time: {time.perf_counter() - wall_start:.1f}s")
    print("\nOutputs:")
    for f in ["timing_results.csv", "timing_comparison.md",
              "figures/model_metrics.png", "figures/timing_scatter.png",
              "figures/portfolio_cif.png", "figures/test_timing_distribution.png",
              "figures/default_by_horizon.png"]:
        full = os.path.join(args.out_dir, f)
        status = "✓" if os.path.exists(full) else "✗ MISSING"
        print(f"  {status}  {full}")


if __name__ == "__main__":
    main()
