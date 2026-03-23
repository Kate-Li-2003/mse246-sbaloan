#!/usr/bin/env python3
"""
monte_carlo_sba.py — SBA Portfolio Loss Monte Carlo Simulation
==============================================================

Estimates the distribution of total loss on a portfolio of 1,000 SBA loans
randomly sampled from the test set over 5-year and 10-year horizons.

Models used (matching mse_246_modelfitting.ipynb):
  - Logistic Regression           (reference / comparative)
  - Random Forest classifier      (reference / comparative)
  - Cox PH competing-risks        (default + prepay) ← drives the simulation
  - Random Forest LGD regressor   (Loss Given Default per loan)

Performance strategy — fully vectorised Monte Carlo:
  The Cox partial hazard exp(β·X_i(t)) is a deterministic function of each
  loan's features and the current month t.  We pre-compute the full
  (n_loans × n_steps) default-probability matrix pd_mat and prepay-probability
  matrix pp_mat ONCE before any simulation begins.  The Monte Carlo loop then
  reduces to a sequence of NumPy matrix operations — no Python loops over
  loans or per-step model calls.

  Rough throughput: 1,000 sims × 1,000 loans × 120 months ~0.5 s on a laptop.
  For N_SIM > USE_MP_THRESHOLD (default 5,000) the work is automatically split
  across all available CPU cores via ProcessPoolExecutor.

Model caching:
  Fitted models are saved with joblib so that re-runs skip training.
  Delete the cache directory or pass --no-cache to force retraining.

Usage:
  python monte_carlo_sba.py                        # defaults
  python monte_carlo_sba.py --n-sim 10000          # more sims
  python monte_carlo_sba.py --data-dir /path/to/   # custom data location
  python monte_carlo_sba.py --no-cache             # force model refit
  python monte_carlo_sba.py --help

Requirements (same as the notebook):
  numpy, pandas, scikit-learn, lifelines, scipy, matplotlib, joblib
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ── Optional / conditional imports ────────────────────────────────────────────
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

# ── DTHM feature engineering import ───────────────────────────────────────────
_MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
HAS_DTHM_ENG = False
if os.path.isdir(_MODELS_DIR):
    sys.path.insert(0, _MODELS_DIR)
    try:
        from additional_models_sba import (
            engineer_base_features,
            engineer_extended_features,
        )
        HAS_DTHM_ENG = True
    except Exception:
        pass

try:
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
except ImportError as e:
    sys.exit(f"scikit-learn required: pip install scikit-learn  ({e})")

try:
    from lifelines import CoxPHFitter
    from lifelines.utils import concordance_index
except ImportError as e:
    sys.exit(f"lifelines required: pip install lifelines  ({e})")

try:
    from scipy.stats import binom
except ImportError as e:
    sys.exit(f"scipy required: pip install scipy  ({e})")

import joblib

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
# GLOBAL DEFAULTS  (override via CLI)
# ══════════════════════════════════════════════════════════════════════════════
RANDOM_SEED       = 42
PORTFOLIO_N       = 1_000
N_SIM             = 1_000
HORIZONS_YR       = [5, 10]
MEZZ_ATTACH       = 0.05
MEZZ_DETACH       = 0.15
SENIOR_ATTACH     = 0.15
SENIOR_DETACH     = 1.00
USE_MP_THRESHOLD  = 5_000   # multiprocessing kicks in above this

# Feature lists (matching the notebook)
CANDIDATE_NUM = [
    "log_gross_approval",
    "log_sba_guaranteed",
    "sba_guarantee_ratio",
    "term_years",
    "terminmonths",
    "term_is_multiple_12",
    "term_multiple_12",
    "approval_year",
    "crisis_vintage",
    "covid_vintage",
    "months_elapsed",
]
COX_CANDIDATES = ["log_gross_approval", "term_years", "crisis_vintage"]

# ══════════════════════════════════════════════════════════════════════════════
# 1.  DATA LOADING & FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def load_splits(data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load pre-built train / val / test parquet splits."""
    def _load(name):
        p = os.path.join(data_dir, name)
        if not os.path.exists(p):
            raise FileNotFoundError(f"Expected file not found: {p}")
        return pd.read_parquet(p)

    train = _load("sba_train.parquet")
    val   = _load("sba_val.parquet")
    test  = _load("sba_test.parquet")
    print(f"  Loaded  train={len(train):,}  val={len(val):,}  test={len(test):,}")
    return train, val, test


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add is_prepay, event_competing, and months_elapsed columns.
    Mirrors engineer_prepay() + add_months_elapsed() from the notebook.
    """
    d = df.copy()
    status = (d["loanstatus"].astype(str).str.strip().str.upper()
              if "loanstatus" in d.columns
              else pd.Series("", index=d.index))
    d["is_prepay"] = (status == "PIF").astype(int)
    d["event_competing"] = 0
    d.loc[d["is_default"] == 1, "event_competing"] = 1
    d.loc[d["is_prepay"]  == 1, "event_competing"] = 2
    d["months_elapsed"] = 0
    return d


def build_feature_matrix(
    df: pd.DataFrame,
    fit_medians: Optional[dict] = None,
    fit_naics_cols: Optional[List[str]] = None,
    fit_state_cols: Optional[List[str]] = None,
):
    """
    Construct the numeric feature matrix X with one-hot NAICS / state dummies.
    Pass fit_medians / fit_naics_cols / fit_state_cols from the training set
    when transforming val/test to prevent leakage.

    Returns
    -------
    X, y_default, y_prepay, y_severity, fit_medians, fit_naics_cols, fit_state_cols
    """
    d = df.copy()
    num_features = [c for c in CANDIDATE_NUM if c in d.columns]

    if "naics2" in d.columns:
        naics_dum = pd.get_dummies(d["naics2"].astype(str), prefix="naics", drop_first=False)
        if fit_naics_cols is None:
            fit_naics_cols = list(naics_dum.columns)
        else:
            for c in fit_naics_cols:
                if c not in naics_dum.columns:
                    naics_dum[c] = 0
            naics_dum = naics_dum[fit_naics_cols]
        d = pd.concat([d, naics_dum], axis=1)
        num_features += fit_naics_cols

    if "borrstate" in d.columns:
        if fit_state_cols is None:
            top_states = d["borrstate"].value_counts().head(20).index.tolist()
        else:
            top_states = [c.replace("state_", "") for c in fit_state_cols
                          if c != "state_other"]
        d["borrstate_grp"] = d["borrstate"].where(
            d["borrstate"].isin(top_states), other="other")
        state_dum = pd.get_dummies(d["borrstate_grp"], prefix="state", drop_first=False)
        if fit_state_cols is None:
            fit_state_cols = list(state_dum.columns)
        else:
            for c in fit_state_cols:
                if c not in state_dum.columns:
                    state_dum[c] = 0
            state_dum = state_dum[fit_state_cols]
        d = pd.concat([d, state_dum], axis=1)
        num_features += fit_state_cols

    num_features = list(dict.fromkeys(num_features))
    X = d[num_features].copy()

    if fit_medians is None:
        fit_medians = X.median(numeric_only=True).to_dict()
    X = X.fillna(fit_medians)

    y_default  = d["is_default"].astype(int)  if "is_default"     in d.columns else None
    y_prepay   = d["is_prepay"].astype(int)   if "is_prepay"      in d.columns else None
    y_severity = d["loss_severity"]           if "loss_severity"  in d.columns else None

    return X, y_default, y_prepay, y_severity, fit_medians, fit_naics_cols, fit_state_cols


# ══════════════════════════════════════════════════════════════════════════════
# 2.  MODEL FITTING
# ══════════════════════════════════════════════════════════════════════════════

def fit_logit(X_train: pd.DataFrame, y_train: pd.Series, seed: int):
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            penalty="l2", C=0.5, max_iter=3_000,
            class_weight="balanced", solver="lbfgs", random_state=seed,
        )),
    ])
    model.fit(X_train, y_train)
    return model


def fit_rf_classifier(X_train: pd.DataFrame, y_train: pd.Series, seed: int):
    model = RandomForestClassifier(
        n_estimators=400, max_depth=12,
        min_samples_leaf=150, min_samples_split=300,
        max_features="sqrt", class_weight="balanced_subsample",
        n_jobs=-1, random_state=seed,
    )
    model.fit(X_train, y_train)
    return model


def _build_cox_df(df: pd.DataFrame, event_col: str) -> Tuple[pd.DataFrame, List[str]]:
    """Assemble the DataFrame fed to CoxPHFitter; returns (cox_df, used_features)."""
    d    = df.copy()
    feats = [c for c in COX_CANDIDATES if c in d.columns]
    cox  = d[feats].copy()
    for c in feats:
        cox[c] = pd.to_numeric(cox[c], errors="coerce").fillna(cox[c].median())
    cox["duration"] = pd.to_numeric(d["duration_months"], errors="coerce").values
    cox["event"]    = d[event_col].astype(int).values
    cox = cox.replace([np.inf, -np.inf], np.nan).dropna()
    cox = cox[cox["duration"] > 0]
    # Drop zero-variance columns (would make Cox matrix singular)
    final_feats = [c for c in feats if cox[c].std() >= 1e-8]
    dropped = set(feats) - set(final_feats)
    if dropped:
        print(f"    Cox: dropping zero-variance cols {dropped}")
    return cox[final_feats + ["duration", "event"]], final_feats


def fit_cox_models(train: pd.DataFrame):
    """
    Fit CoxPHFitter models for default (cause 1) and prepay (cause 2).
    Returns (cph_default, cph_prepay, cox_feats_def, cox_feats_pre).
    """
    cdf, feats_def = _build_cox_df(train, "is_default")
    cpf, feats_pre = _build_cox_df(train, "is_prepay")

    cph_d = CoxPHFitter(penalizer=10.0)
    cph_d.fit(cdf[feats_def + ["duration", "event"]],
              duration_col="duration", event_col="event")

    cph_p = CoxPHFitter(penalizer=10.0)
    cph_p.fit(cpf[feats_pre + ["duration", "event"]],
              duration_col="duration", event_col="event")

    return cph_d, cph_p, feats_def, feats_pre


def fit_lgd_model(
    train: pd.DataFrame,
    medians: dict,
    naics_cols: List[str],
    state_cols: List[str],
    seed: int,
):
    """Fit a Random Forest regressor for Loss Given Default."""
    X_all, _, _, y_sev, _, _, _ = build_feature_matrix(
        train, medians, naics_cols, state_cols)
    mask = (train["is_default"] == 1) & train["loss_severity"].notna()
    X_lgd = X_all[mask.values]
    y_lgd = y_sev[mask.values]
    print(f"    LGD training samples: {len(X_lgd):,}  mean={y_lgd.mean():.4f}")
    model = RandomForestRegressor(
        n_estimators=300, max_depth=8, min_samples_leaf=50,
        n_jobs=-1, random_state=seed,
    )
    model.fit(X_lgd, y_lgd)
    return model


# ══════════════════════════════════════════════════════════════════════════════
# 3.  BASELINE HAZARD & PROBABILITY PRE-COMPUTATION
# ══════════════════════════════════════════════════════════════════════════════

def monthly_baseline_increments(cph: CoxPHFitter, max_months: int = 120) -> np.ndarray:
    """
    Extract non-negative monthly increments of the baseline cumulative hazard
    Λ⁰(t).  Linearly interpolates between observed event times.
    """
    bh     = cph.baseline_cumulative_hazard_
    col    = bh.columns[0]
    times  = np.arange(0, max_months + 1, dtype=float)
    cumhaz = np.interp(times, bh.index.astype(float), bh[col].values,
                       left=0.0, right=float(bh[col].iloc[-1]))
    return np.maximum(np.diff(cumhaz), 0.0)   # shape (max_months,)


def precompute_probabilities(
    portfolio_df: pd.DataFrame,
    cox_feats_def: List[str],
    cox_feats_pre: List[str],
    cph_default: CoxPHFitter,
    cph_prepay: CoxPHFitter,
    delta_lam0_D: np.ndarray,
    delta_lam0_P: np.ndarray,
    n_steps: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pre-compute monthly competing-risk probabilities for all portfolio loans
    across all simulation steps.

    The Cox partial hazard for loan i at month t factors as:

        ph_D_i(t) = exp( Σ_{j ≠ term_years} β_D_j · x_ij
                         + β_D_term · max(0, term_0_i - t/12) )

    The static part is computed once; the time-varying term_years contribution
    is vectorised over (n_loans, n_steps) via broadcasting.

    Then, using the competing-risks decomposition from the notebook:

        q_i(t)   = ΔΛ⁰_D(t)·ph_D_i(t) + ΔΛ⁰_P(t)·ph_P_i(t)
        pd_i(t)  = [ΔΛ⁰_D(t)·ph_D_i(t) / q_i(t)] · (1 − e^{−q_i(t)})
        pp_i(t)  = [ΔΛ⁰_P(t)·ph_P_i(t) / q_i(t)] · (1 − e^{−q_i(t)})

    Returns
    -------
    pd_mat : np.ndarray, shape (n_loans, n_steps), float32 — monthly P(default)
    pp_mat : np.ndarray, shape (n_loans, n_steps), float32 — monthly P(prepay)
    """
    n_loans = len(portfolio_df)
    steps   = np.arange(n_steps, dtype=np.float64)          # (n_steps,)

    def _ph_matrix(cph: CoxPHFitter, feats: List[str]) -> np.ndarray:
        """Returns (n_loans, n_steps) partial-hazard matrix."""
        coef = cph.params_

        # Static linear score: sum β_j · x_j for all features except term_years
        static = np.zeros(n_loans, dtype=np.float64)
        for feat in feats:
            if feat == "term_years":
                continue
            vals = (portfolio_df[feat]
                    .fillna(portfolio_df[feat].median()).values
                    if feat in portfolio_df.columns
                    else np.zeros(n_loans))
            if feat in coef.index:
                static += float(coef[feat]) * vals.astype(np.float64)

        # Time-varying contribution from term_years
        beta_ty = float(coef.get("term_years", 0.0))
        term_0  = (portfolio_df["term_years"]
                   .fillna(portfolio_df["term_years"].median())
                   .values.astype(np.float64))          # (n_loans,)

        # term_years for each loan at each step: (n_loans, n_steps)
        term_t = np.maximum(0.0, term_0[:, None] - steps[None, :] / 12.0)

        # Partial hazard matrix
        return np.exp(static[:, None] + beta_ty * term_t)   # (n_loans, n_steps)

    ph_D = _ph_matrix(cph_default, cox_feats_def)   # (n_loans, n_steps)
    ph_P = _ph_matrix(cph_prepay,  cox_feats_pre)   # (n_loans, n_steps)

    # Broadcast baseline increments: (1, n_steps)
    dlam_D = delta_lam0_D[:n_steps][None, :]
    dlam_P = delta_lam0_P[:n_steps][None, :]

    # Competing-risks probabilities
    q       = dlam_D * ph_D + dlam_P * ph_P
    q       = np.maximum(q, 1e-12)
    p_event = 1.0 - np.exp(-q)

    pd_mat = np.clip((dlam_D * ph_D / q) * p_event, 0.0, 1.0).astype(np.float32)
    pp_mat = np.clip((dlam_P * ph_P / q) * p_event, 0.0, 1.0).astype(np.float32)

    return pd_mat, pp_mat


# ══════════════════════════════════════════════════════════════════════════════
# 3b.  DTHM PROBABILITY PRE-COMPUTATION
# ══════════════════════════════════════════════════════════════════════════════

def _build_dthm_static_features(
    portfolio_df: pd.DataFrame,
    dthm_features: List[str],
    medians: Optional[dict],
) -> pd.DataFrame:
    """
    Apply extended feature engineering to portfolio_df so that all static
    DTHM features are present.  Falls back gracefully if the engineering
    module isn't importable.
    """
    df = portfolio_df.copy()

    if HAS_DTHM_ENG:
        df = engineer_base_features(df)
        df = engineer_extended_features(df)

    # Guarantee all static feature columns exist (fill missing with median/0)
    static_feats = [c for c in dthm_features
                    if c not in ("t", "months_elapsed", "term_years")]
    for c in static_feats:
        if c not in df.columns:
            df[c] = medians.get(c, 0.0) if medians else 0.0

    return df


def precompute_dthm_probabilities(
    portfolio_df: pd.DataFrame,
    dthm_model,
    dthm_features: List[str],
    n_steps: int,
    medians: Optional[dict] = None,
    macro_df: Optional[pd.DataFrame] = None,
    zip_df: Optional[pd.DataFrame] = None,
) -> np.ndarray:
    """
    Pre-compute (n_loans × n_steps) monthly conditional P(default at t | survived)
    using the trained DTHM (LightGBM) model.

    For each step t = 1..n_steps:
      - Updates time-varying loan features: t, months_elapsed, term_years
      - Looks up macro covariates by observation date (approval_date + t months)
      - Looks up zip-level covariates by borrzip × obs_year × obs_month
      - Calls model.predict_proba → fills pd_mat[:, t-1]

    Returns
    -------
    pd_mat : np.ndarray of shape (n_loans, n_steps), float32
    """
    n_loans = len(portfolio_df)

    # Build full static feature base
    base_df = _build_dthm_static_features(portfolio_df, dthm_features, medians)

    # Identify which DTHM features are macro / zip (absent from base_df)
    macro_cols = []
    zip_cols   = []
    if macro_df is not None:
        macro_cols = [c for c in dthm_features
                      if c in macro_df.columns
                      and c not in base_df.columns
                      and c not in ("t", "months_elapsed", "term_years")]
    if zip_df is not None:
        zip_cols = [c for c in dthm_features
                    if c in zip_df.columns
                    and c not in base_df.columns
                    and c not in macro_cols
                    and c not in ("t", "months_elapsed", "term_years", "zip5",
                                  "year", "month")]

    # Pre-compute per-loan approval year/month for time-varying lookups
    has_appr = False
    if "approvaldate" in portfolio_df.columns and (macro_cols or zip_cols):
        appr_dates = pd.to_datetime(portfolio_df["approvaldate"].values, errors="coerce")
        appr_year  = appr_dates.year.fillna(2000).astype(int).values
        appr_month = appr_dates.month.fillna(1).astype(int).values
        has_appr   = True
        if macro_df is not None:
            macro_min = macro_df.index.min()
            macro_max = macro_df.index.max()

    # Pre-index zip lookup for fast reindex
    zip_lookup = None
    loan_zips  = None
    if zip_df is not None and zip_cols and "borrzip" in portfolio_df.columns:
        zf = zip_df.set_index(["zip5", "year", "month"])[zip_cols]
        zip_lookup = zf
        loan_zips  = portfolio_df["borrzip"].astype(str).str.zfill(5).values

    term_0 = (base_df["term_years"].fillna(10.0).values.astype(np.float64)
              if "term_years" in base_df.columns
              else np.full(n_loans, 10.0))

    pd_mat = np.zeros((n_loans, n_steps), dtype=np.float32)

    for t in range(1, n_steps + 1):
        row = base_df.copy()
        row["t"]             = t
        row["months_elapsed"] = t
        row["term_years"]    = np.maximum(0.0, term_0 - t / 12.0)

        # Macro features at obs_date = approval_date + t months
        if macro_cols and has_appr:
            total_m   = appr_month.astype(float) + t - 1
            obs_year  = (appr_year + total_m // 12).astype(int)
            obs_month = (total_m % 12 + 1).astype(int)
            obs_dates = pd.to_datetime(
                {"year": obs_year, "month": obs_month, "day": 1},
                errors="coerce",
            ).clip(lower=macro_min, upper=macro_max)
            for c in macro_cols:
                row[c] = macro_df[c].reindex(obs_dates.values).values

        # Zip features at obs_date
        if zip_lookup is not None and has_appr:
            total_m   = appr_month.astype(float) + t - 1
            obs_year  = (appr_year + total_m // 12).astype(int)
            obs_month = (total_m % 12 + 1).astype(int)
            keys = list(zip(loan_zips, obs_year.tolist(), obs_month.tolist()))
            idx  = pd.MultiIndex.from_tuples(keys, names=["zip5", "year", "month"])
            zvals = zip_lookup.reindex(idx).values
            for i, c in enumerate(zip_cols):
                row[c] = zvals[:, i]

        # Fill remaining NaNs with medians
        X_t = row[dthm_features].fillna(medians or {})
        X_t = X_t.fillna(0.0)
        pd_t = np.array(dthm_model.predict_proba(X_t)[:, 1], dtype=np.float32)
        pd_mat[:, t - 1] = np.clip(pd_t, 0.0, 1.0)

    return pd_mat


# ══════════════════════════════════════════════════════════════════════════════
# 4.  VECTORISED MONTE CARLO ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def _run_mc_chunk(
    pd_mat: np.ndarray,
    pp_mat: np.ndarray,
    ead_lgd: np.ndarray,
    portfolio_notional: float,
    n_sim: int,
    n_steps: int,
    seed: int,
) -> np.ndarray:
    """
    Core vectorised simulation.

    State: alive[n_sim, n_loans] — bool mask of loans that have not yet
    defaulted or prepaid.

    At each month t:
      1. Draw u ~ Uniform(0,1) for every (simulation, loan) pair simultaneously.
      2. Loans with u < pd_mat[:,t]                     → charge-off
         Loans with pd ≤ u < pd + pp_mat[:,t]           → prepay
         Remainder                                       → survive
      3. Accumulate dollar losses:
         chargeoff_mask (n_sim×n_loans) @ ead_lgd (n_loans,) → (n_sim,) vector
         normalised by portfolio notional.

    Losses are stored as negative numbers (more negative = larger loss),
    consistent with the TA's simulation.py convention.

    Parameters
    ----------
    pd_mat, pp_mat   : (n_loans, n_steps) float32 probability matrices
    ead_lgd          : (n_loans,) float32  EAD × LGD per loan
    portfolio_notional : total gross approval of the portfolio
    n_sim            : number of independent simulations in this chunk
    n_steps          : number of monthly steps
    seed             : RNG seed for this chunk

    Returns
    -------
    np.ndarray of shape (n_sim,) — total portfolio loss fraction (≤ 0)
    """
    rng     = np.random.default_rng(seed)
    n_loans = pd_mat.shape[0]

    alive = np.ones((n_sim, n_loans), dtype=bool)
    total = np.zeros(n_sim, dtype=np.float64)

    for t in range(n_steps):
        if not alive.any():
            break

        pd_t = pd_mat[:, t]               # (n_loans,)
        pp_t = pp_mat[:, t]               # (n_loans,)

        # All simulations & loans in one draw: (n_sim, n_loans)
        u = rng.random((n_sim, n_loans), dtype=np.float32)

        chargeoff = alive & (u < pd_t[None, :])
        prepay    = alive & (u >= pd_t[None, :]) & (u < (pd_t + pp_t)[None, :])

        alive &= ~chargeoff
        alive &= ~prepay

        # chargeoff (n_sim, n_loans) @ ead_lgd (n_loans,) → (n_sim,)
        total -= (chargeoff.astype(np.float32) @ ead_lgd) / portfolio_notional

    return total


def _worker(args: tuple) -> np.ndarray:
    """Unpack args and run a simulation chunk (used by ProcessPoolExecutor)."""
    return _run_mc_chunk(*args)


def run_simulation(
    pd_mat: np.ndarray,
    pp_mat: np.ndarray,
    ead_lgd: np.ndarray,
    portfolio_notional: float,
    n_sim: int,
    n_steps: int,
    seed: int,
    label: str = "",
) -> np.ndarray:
    """
    Run Monte Carlo simulation, using multiprocessing when n_sim is large.

    For n_sim ≤ USE_MP_THRESHOLD: single vectorised call (fastest for ≤5k sims).
    For n_sim  > USE_MP_THRESHOLD: work split across CPU cores; each worker
    receives its own chunk and seed offset.

    Returns np.ndarray of shape (n_sim,) with losses as negative fractions.
    """
    t0  = time.perf_counter()
    tag = f"[{label}]" if label else ""

    if n_sim <= USE_MP_THRESHOLD:
        losses = _run_mc_chunk(
            pd_mat, pp_mat, ead_lgd, portfolio_notional, n_sim, n_steps, seed)
    else:
        n_cores   = min(os.cpu_count() or 4, 8)
        base      = n_sim // n_cores
        rem       = n_sim - base * n_cores
        sizes     = [base + (1 if i < rem else 0) for i in range(n_cores)]
        seeds     = [seed + i * 100_000 for i in range(n_cores)]
        args_list = [(pd_mat, pp_mat, ead_lgd, portfolio_notional,
                      s, n_steps, sd) for s, sd in zip(sizes, seeds)]
        with ProcessPoolExecutor(max_workers=n_cores) as pool:
            chunks = list(pool.map(_worker, args_list))
        losses = np.concatenate(chunks)

    elapsed = time.perf_counter() - t0
    print(f"  {tag} {n_sim:,} sims × {n_steps} steps  →  {elapsed:.2f}s  "
          f"mean_loss={-losses.mean():.6f}  std={losses.std():.6f}")
    return losses


# ══════════════════════════════════════════════════════════════════════════════
# 5.  RISK METRICS
# ══════════════════════════════════════════════════════════════════════════════
# Losses are stored as NEGATIVE values; VaR/CVaR are returned as POSITIVE values.

def compute_var(losses: np.ndarray, alpha: float) -> float:
    return float(-np.quantile(losses, 1.0 - alpha, method="higher"))


def compute_cvar(losses: np.ndarray, alpha: float) -> float:
    threshold = float(np.quantile(losses, 1.0 - alpha, method="lower"))
    tail = losses[losses <= threshold]
    return float(-np.mean(tail)) if tail.size > 0 else -threshold


def compute_var_ci(losses: np.ndarray, alpha: float = 0.95) -> Tuple[float, float]:
    """Binomial confidence interval for the VaR estimate (Slide 23 method)."""
    r     = np.sort(losses)
    n     = len(r)
    kappa = 1.0 - alpha
    m     = max(1, min(n, int(round((n + 1) * kappa))))
    for w in range(n):
        l = max(1, m - w)
        u = min(n, m + w)
        p = binom.cdf(u - 1, n, kappa) - binom.cdf(l - 1, n, kappa)
        if p >= alpha:
            return (-float(r[u - 1]), -float(r[l - 1]))
    return (-float(r[-1]), -float(r[0]))


def tranche_losses(
    portfolio_losses: np.ndarray,
    attach: float,
    detach: float,
) -> np.ndarray:
    """
    Map portfolio loss fractions to tranche loss fractions ∈ [0, 1].
    portfolio_losses are in TA convention (negative).
    Returns positive tranche loss fractions.
    """
    L         = -portfolio_losses               # positive portfolio loss fraction
    thickness = detach - attach
    return np.clip(L - attach, 0.0, thickness) / thickness


# ══════════════════════════════════════════════════════════════════════════════
# 6.  OUTPUT
# ══════════════════════════════════════════════════════════════════════════════

def _risk_row(losses_neg: np.ndarray, is_tranche: bool = False) -> dict:
    """Compute EL, VaR, CVaR for a loss vector."""
    if is_tranche:
        # tranche losses are positive fractions; negate for var/cvar helpers
        losses_for_metrics = -losses_neg          # losses_neg is already -(tranche_rate)
    else:
        losses_for_metrics = losses_neg

    return dict(
        el   = float(-losses_for_metrics.mean()),
        v95  = compute_var(losses_for_metrics, 0.95),
        v99  = compute_var(losses_for_metrics, 0.99),
        c95  = compute_cvar(losses_for_metrics, 0.95),
        c99  = compute_cvar(losses_for_metrics, 0.99),
        ci95 = compute_var_ci(losses_for_metrics, 0.95),
        ci99 = compute_var_ci(losses_for_metrics, 0.99),
    )


def print_results(results: Dict[int, dict], n_sim: int, portfolio_notional: float):
    """Print the full risk summary table."""
    sep = "=" * 100
    print(f"\n{sep}")
    print("PORTFOLIO LOSS SIMULATION — RISK SUMMARY")
    print(f"  Simulations : {n_sim:,}")
    print(f"  Portfolio notional : ${portfolio_notional:,.0f}")
    print(sep)
    hdr = (f"{'Layer':<38} {'Horizon':<8} {'E[Loss]':>8}"
           f" {'VaR95':>8} {'VaR99':>8} {'CVaR95':>9} {'CVaR99':>9}")
    print(hdr)
    print("-" * len(hdr))

    for yr in sorted(results.keys()):
        r     = results[yr]
        label = f"{yr}yr"
        rp    = _risk_row(r["portfolio"])
        print(f"{'Full portfolio':<38} {label:<8}"
              f" {rp['el']:>8.4f} {rp['v95']:>8.4f} {rp['v99']:>8.4f}"
              f" {rp['c95']:>9.4f} {rp['c99']:>9.4f}")
        print(f"  VaR95 CI: [{rp['ci95'][0]:.4f}, {rp['ci95'][1]:.4f}]"
              f"   VaR99 CI: [{rp['ci99'][0]:.4f}, {rp['ci99'][1]:.4f}]")
        for tname, tl_pos in r["tranches"].items():
            tl_neg = -tl_pos
            rt = _risk_row(tl_neg, is_tranche=True)
            print(f"  {tname:<36} {label:<8}"
                  f" {rt['el']:>8.4f} {rt['v95']:>8.4f} {rt['v99']:>8.4f}"
                  f" {rt['c95']:>9.4f} {rt['c99']:>9.4f}")
        print()
    print(sep)


def save_risk_metrics_table(
    results: Dict[int, dict],
    out_dir: str,
    n_sim: int,
    notional: float,
    model_label: str = "Cox PH",
):
    """
    Write a portfolio risk metrics table (CSV + printed) with:
      EL, VaR95, VaR99, ES95 (CVaR95), ES99 (CVaR99)
    for the full portfolio and each tranche, at each horizon.
    """
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for yr in sorted(results.keys()):
        r = results[yr]

        # Full portfolio
        losses = r["portfolio"]
        rp = _risk_row(losses)
        rows.append({
            "model":   model_label,
            "horizon": f"{yr}yr",
            "layer":   "Full Portfolio",
            "EL":      rp["el"],
            "VaR95":   rp["v95"],
            "VaR99":   rp["v99"],
            "ES95":    rp["c95"],
            "ES99":    rp["c99"],
            "VaR95_CI_lo": rp["ci95"][0],
            "VaR95_CI_hi": rp["ci95"][1],
        })

        # Tranches — tl_pos is already a positive loss fraction [0,1]
        for tname, tl_pos in r["tranches"].items():
            el   = float(tl_pos.mean())
            v95  = float(np.quantile(tl_pos, 0.95))
            v99  = float(np.quantile(tl_pos, 0.99))
            tail95 = tl_pos[tl_pos >= np.quantile(tl_pos, 0.95)]
            tail99 = tl_pos[tl_pos >= np.quantile(tl_pos, 0.99)]
            es95 = float(tail95.mean()) if len(tail95) > 0 else v95
            es99 = float(tail99.mean()) if len(tail99) > 0 else v99
            # Binomial CI for VaR95 on tranche
            ci = compute_var_ci(-tl_pos, 0.95)
            rows.append({
                "model":   model_label,
                "horizon": f"{yr}yr",
                "layer":   tname,
                "EL":      el,
                "VaR95":   v95,
                "VaR99":   v99,
                "ES95":    es95,
                "ES99":    es99,
                "VaR95_CI_lo": -ci[1],
                "VaR95_CI_hi": -ci[0],
            })

    df = pd.DataFrame(rows)
    path = os.path.join(out_dir, "risk_metrics_table.csv")
    df.to_csv(path, index=False, float_format="%.6f")
    print(f"  Saved: {path}")

    # Pretty-print
    sep = "=" * 110
    print(f"\n{sep}")
    print(f"PORTFOLIO RISK METRICS TABLE  |  Model: {model_label}  |  N={n_sim:,}  |  Notional=${notional:,.0f}")
    print(sep)
    hdr = (f"{'Layer':<42} {'Horizon':<7}  {'E[L]':>7} {'VaR95':>7} {'VaR99':>7}"
           f"  {'ES95':>7} {'ES99':>7}  VaR95 95%-CI")
    print(hdr)
    print("-" * len(hdr))
    for row in rows:
        ci_lo = abs(row["VaR95_CI_lo"])
        ci_hi = abs(row["VaR95_CI_hi"])
        print(f"{row['layer']:<42} {row['horizon']:<7}  "
              f"{row['EL']:>7.4f} {row['VaR95']:>7.4f} {row['VaR99']:>7.4f}  "
              f"{row['ES95']:>7.4f} {row['ES99']:>7.4f}  "
              f"[{min(ci_lo,ci_hi):.4f}, {max(ci_lo,ci_hi):.4f}]")
    print(sep)

    return df


def save_plots(results: Dict[int, dict], out_dir: str, n_sim: int,
               model_label: str = "Cox PH"):
    if not HAS_MPL:
        print("matplotlib not available — skipping plots.")
        return
    os.makedirs(out_dir, exist_ok=True)

    yr_list      = sorted(results.keys())
    tranche_list = list(results[yr_list[0]]["tranches"].keys())

    # ── Full-portfolio distributions ──────────────────────────────────────────
    fig, axes = plt.subplots(1, len(yr_list), figsize=(7 * len(yr_list), 5))
    if len(yr_list) == 1:
        axes = [axes]
    for ax, yr in zip(axes, yr_list):
        losses = results[yr]["portfolio"]
        pos    = -losses
        ax.hist(pos, bins=60, color="steelblue", edgecolor="white", alpha=0.85,
                label="Simulated losses")
        for alpha, col, ls in [(0.95, "darkorange", "-"), (0.99, "crimson", "--")]:
            v = compute_var(losses, alpha)
            c = compute_cvar(losses, alpha)
            ax.axvline(v, color=col, lw=1.8, ls=ls,
                       label=f"VaR{int(alpha*100)}={v:.4f}")
            ax.axvline(c, color=col, lw=1.8, ls=":",
                       label=f"ES{int(alpha*100)}={c:.4f}")
        ax.set_xlabel("Portfolio Loss Rate (fraction of notional)", fontsize=10)
        ax.set_ylabel("Frequency", fontsize=10)
        ax.set_title(f"{yr}-Year Portfolio Loss Distribution\n"
                     f"Model: {model_label}  |  N={n_sim:,}", fontsize=11)
        ax.legend(fontsize=8)
    plt.tight_layout()
    path = os.path.join(out_dir, "portfolio_loss_distribution.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")

    # ── Tranche loss distributions — main requested figure ────────────────────
    # Layout: rows = tranches [Mezz, Senior], cols = horizons [5yr, 10yr]
    TRANCHE_COLORS = {
        "mezz":   "#E07B39",   # amber — junior / riskier
        "senior": "#2E6FAB",   # blue  — senior / safer
    }

    def _tranche_color(tname: str) -> str:
        tl = tname.lower()
        if "mezz" in tl:
            return TRANCHE_COLORS["mezz"]
        return TRANCHE_COLORS["senior"]

    n_rows = len(tranche_list)
    n_cols = len(yr_list)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(7 * n_cols, 5.5 * n_rows),
        squeeze=False,
    )
    fig.suptitle(
        f"Tranche Loss Distributions — {model_label} Simulation  (N={n_sim:,})",
        fontsize=14, fontweight="bold", y=1.01,
    )

    for row, tname in enumerate(tranche_list):
        color = _tranche_color(tname)
        for col, yr in enumerate(yr_list):
            ax  = axes[row][col]
            tl  = results[yr]["tranches"][tname]   # positive loss fractions
            tln = -tl                               # negate for metric helpers

            el  = float(tl.mean())
            v95 = compute_var(tln, 0.95)
            v99 = compute_var(tln, 0.99)
            es95 = compute_cvar(tln, 0.95)
            es99 = compute_cvar(tln, 0.99)

            # Histogram
            ax.hist(tl, bins=70, color=color, edgecolor="white",
                    alpha=0.80, label="Simulated loss rate")

            # Risk lines
            ax.axvline(el,  color="forestgreen",  lw=1.6, ls="-",
                       label=f"E[L]={el:.4f}")
            ax.axvline(v95, color="darkorange",   lw=1.8, ls="-",
                       label=f"VaR95={v95:.4f}")
            ax.axvline(v99, color="crimson",      lw=1.8, ls="--",
                       label=f"VaR99={v99:.4f}")
            ax.axvline(es95, color="darkorange",  lw=1.5, ls=":",
                       label=f"ES95={es95:.4f}")
            ax.axvline(es99, color="crimson",     lw=1.5, ls="-.",
                       label=f"ES99={es99:.4f}")

            # Risk metrics box
            txt = (f"E[L]  = {el:.4f}\n"
                   f"VaR95 = {v95:.4f}\n"
                   f"VaR99 = {v99:.4f}\n"
                   f"ES95  = {es95:.4f}\n"
                   f"ES99  = {es99:.4f}")
            ax.text(0.97, 0.97, txt,
                    transform=ax.transAxes,
                    fontsize=8, va="top", ha="right",
                    bbox=dict(boxstyle="round,pad=0.4",
                              facecolor="white", alpha=0.8, edgecolor="gray"))

            ax.set_xlabel("Tranche Loss Rate (fraction of tranche notional)",
                          fontsize=9)
            ax.set_ylabel("Frequency", fontsize=9)
            ax.set_title(f"{tname}  —  {yr}-Year Horizon", fontsize=11)
            ax.legend(fontsize=7.5, loc="upper left")

    plt.tight_layout()
    path = os.path.join(out_dir, "tranche_loss_distribution.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")

    # ── Overlay comparison: both tranches on one axis per horizon ─────────────
    fig, axes = plt.subplots(1, n_cols, figsize=(7 * n_cols, 5), squeeze=False)
    for col, yr in enumerate(yr_list):
        ax = axes[0][col]
        for tname in tranche_list:
            color = _tranche_color(tname)
            tl    = results[yr]["tranches"][tname]
            tln   = -tl
            v95   = compute_var(tln, 0.95)
            es95  = compute_cvar(tln, 0.95)
            ax.hist(tl, bins=70, color=color, alpha=0.55, edgecolor="white",
                    label=tname)
            ax.axvline(v95, color=color, lw=2.0, ls="--",
                       label=f"{tname[:4]} VaR95={v95:.4f}")
            ax.axvline(es95, color=color, lw=1.8, ls=":",
                       label=f"{tname[:4]} ES95={es95:.4f}")
        ax.set_xlabel("Tranche Loss Rate", fontsize=10)
        ax.set_ylabel("Frequency", fontsize=10)
        ax.set_title(f"Tranche Comparison — {yr}-Year Horizon\n"
                     f"Model: {model_label}", fontsize=11)
        ax.legend(fontsize=8)
    plt.tight_layout()
    path = os.path.join(out_dir, "tranche_comparison.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def save_loss_arrays(results: Dict[int, dict], out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    for yr in sorted(results.keys()):
        path = os.path.join(out_dir, f"losses_{yr}yr.npy")
        np.save(path, results[yr]["portfolio"])
        print(f"  Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# 7.  MODEL CACHE HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _cache_path(out_dir: str) -> str:
    return os.path.join(out_dir, "model_cache")

def _cache_exists(out_dir: str) -> bool:
    p = _cache_path(out_dir)
    return (os.path.exists(os.path.join(p, "cph_default.pkl")) and
            os.path.exists(os.path.join(p, "lgd_model.pkl")))

def save_models(out_dir: str, **models):
    p = _cache_path(out_dir)
    os.makedirs(p, exist_ok=True)
    for name, obj in models.items():
        joblib.dump(obj, os.path.join(p, f"{name}.pkl"))
    print(f"  Models cached to {p}/")

def load_models(out_dir: str, names: List[str]) -> dict:
    p = _cache_path(out_dir)
    return {n: joblib.load(os.path.join(p, f"{n}.pkl")) for n in names}


# ══════════════════════════════════════════════════════════════════════════════
# 8.  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="SBA Portfolio Loss Monte Carlo Simulation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--data-dir",    default=".",        help="Directory containing the parquet files")
    ap.add_argument("--out-dir",     default="results",  help="Output directory for plots and arrays")
    ap.add_argument("--n-sim",       type=int, default=N_SIM,       help="Number of Monte Carlo simulations")
    ap.add_argument("--portfolio",   type=int, default=PORTFOLIO_N, help="Portfolio size (loans sampled from test set)")
    ap.add_argument("--seed",        type=int, default=RANDOM_SEED, help="Master random seed")
    ap.add_argument("--no-cache",    action="store_true",           help="Ignore cached models and retrain")
    ap.add_argument("--dthm-cache",  default=None,
                    help="Path to DTHM model cache dir (e.g. results_extended_macro/model_cache). "
                         "When set, DTHM replaces Cox PH for default PD.")
    ap.add_argument("--macro-parquet", default=None,
                    help="Path to macro_data.parquet for time-varying macro features in DTHM")
    ap.add_argument("--zip-features",  default=None,
                    help="Path to zip_features_panel.parquet for zip-level features in DTHM")
    ap.add_argument("--pool",  default="train",
                    choices=["train", "val", "test", "all"],
                    help="Which data split(s) to sample the portfolio from. "
                         "Use 'train' for full vintage diversity (1990-2008), "
                         "'test' for recent loans (2012-2014), 'all' to pool all splits.")
    args = ap.parse_args()

    wall_start = time.perf_counter()
    np.random.seed(args.seed)

    # ── Step 1: Load data ─────────────────────────────────────────────────────
    print("\n═══ Step 1: Loading data ════════════════════════════════════════════")
    train, val, test = load_splits(args.data_dir)

    # ── Step 2: Feature engineering ───────────────────────────────────────────
    print("\n═══ Step 2: Feature engineering ════════════════════════════════════")
    train = engineer_features(train)
    val   = engineer_features(val)
    test  = engineer_features(test)

    (X_train, y_train, yp_train, _,
     medians, naics_cols, state_cols) = build_feature_matrix(train)
    (X_val, y_val, yp_val, _, _, _, _) = build_feature_matrix(
        val, medians, naics_cols, state_cols)
    (X_test, y_test, yp_test, _, _, _, _) = build_feature_matrix(
        test, medians, naics_cols, state_cols)
    print(f"  Features: {X_train.shape[1]}")
    print(f"  Default rates  — train: {y_train.mean():.2%}  val: {y_val.mean():.2%}  test: {y_test.mean():.2%}")
    print(f"  Prepay  rates  — train: {yp_train.mean():.2%}  val: {yp_val.mean():.2%}  test: {yp_test.mean():.2%}")

    # ── Step 3: Load DTHM model (if requested) ────────────────────────────────
    use_dthm = args.dthm_cache is not None
    dthm_model    = None
    dthm_features = None
    dthm_medians  = None
    macro_df      = None
    zip_df        = None
    model_label   = "Cox PH"

    if use_dthm:
        print("\n═══ Step 3: Loading DTHM model ══════════════════════════════════════")
        dthm_cache = args.dthm_cache
        dthm_model_path    = os.path.join(dthm_cache, "dthm_model.pkl")
        dthm_features_path = os.path.join(dthm_cache, "dthm_features.pkl")
        if not os.path.exists(dthm_model_path):
            print(f"  ERROR: DTHM model not found at {dthm_model_path}")
            use_dthm = False
        else:
            dthm_model    = joblib.load(dthm_model_path)
            dthm_features = joblib.load(dthm_features_path)
            print(f"  DTHM model loaded  ({len(dthm_features)} features)")

            # Load macro panel
            macro_path = args.macro_parquet or os.path.join(
                os.path.dirname(dthm_cache), "macro_data.parquet")
            if os.path.exists(macro_path):
                macro_df = pd.read_parquet(macro_path)
                macro_df.index = pd.to_datetime(macro_df.index)
                print(f"  Macro data loaded: {macro_df.shape}  "
                      f"({macro_df.index[0].date()} → {macro_df.index[-1].date()})")
            else:
                print(f"  WARNING: macro_data.parquet not found at {macro_path}")

            # Load zip features
            zip_path = args.zip_features
            if zip_path and os.path.exists(zip_path):
                zip_df = pd.read_parquet(zip_path)
                zip_df["zip5"] = zip_df["zip5"].astype(str).str.zfill(5)
                print(f"  Zip features loaded: {zip_df.shape}")
            elif zip_path:
                print(f"  WARNING: zip_features_panel not found at {zip_path}")

            model_label = "DTHM (LightGBM)"

    # ── Step 3b: Fit or load Cox / LGD models ─────────────────────────────────
    print("\n═══ Step 3b: Cox PH / LGD model fitting ════════════════════════════")
    use_cache = (not args.no_cache) and _cache_exists(args.out_dir)
    if use_cache:
        print("  Loading models from cache (pass --no-cache to retrain) …")
        m = load_models(args.out_dir,
                        ["logit", "rf_clf", "cph_default", "cph_prepay",
                         "lgd_model", "cox_feats_def", "cox_feats_pre",
                         "medians", "naics_cols", "state_cols"])
        logit         = m["logit"]
        rf_clf        = m["rf_clf"]
        cph_default   = m["cph_default"]
        cph_prepay    = m["cph_prepay"]
        lgd_model     = m["lgd_model"]
        cox_feats_def = m["cox_feats_def"]
        cox_feats_pre = m["cox_feats_pre"]
        medians       = m["medians"]
        naics_cols    = m["naics_cols"]
        state_cols    = m["state_cols"]
    else:
        t0 = time.perf_counter()
        print("  [1/4] Logistic regression …", end=" ", flush=True)
        logit = fit_logit(X_train, y_train, args.seed)
        print(f"done ({time.perf_counter()-t0:.1f}s)")

        t1 = time.perf_counter()
        print("  [2/4] Random forest classifier …", end=" ", flush=True)
        rf_clf = fit_rf_classifier(X_train, y_train, args.seed)
        print(f"done ({time.perf_counter()-t1:.1f}s)")

        t2 = time.perf_counter()
        print("  [3/4] Cox PH competing-risks …")
        cph_default, cph_prepay, cox_feats_def, cox_feats_pre = fit_cox_models(train)
        print(f"    done ({time.perf_counter()-t2:.1f}s)")

        t3 = time.perf_counter()
        print("  [4/4] LGD random forest …", end=" ", flush=True)
        lgd_model = fit_lgd_model(train, medians, naics_cols, state_cols, args.seed)
        print(f"done ({time.perf_counter()-t3:.1f}s)")

        save_models(
            args.out_dir,
            logit=logit, rf_clf=rf_clf,
            cph_default=cph_default, cph_prepay=cph_prepay,
            lgd_model=lgd_model,
            cox_feats_def=cox_feats_def, cox_feats_pre=cox_feats_pre,
            medians=medians, naics_cols=naics_cols, state_cols=state_cols,
        )

    # Quick validation AUCs
    print("\n  Model validation:")
    for name, model in [("Logit", logit), ("RF", rf_clf)]:
        auc_v = roc_auc_score(y_val,  model.predict_proba(X_val)[:, 1])
        auc_t = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        print(f"    {name:<6}  val AUC={auc_v:.4f}  test AUC={auc_t:.4f}")

    # ── Step 4: Baseline hazard increments (Cox PH prepay) ────────────────────
    print("\n═══ Step 4: Baseline hazard increments ═════════════════════════════")
    max_months   = max(HORIZONS_YR) * 12
    delta_lam0_D = monthly_baseline_increments(cph_default, max_months)
    delta_lam0_P = monthly_baseline_increments(cph_prepay,  max_months)
    print(f"  Default  baseline  mean={delta_lam0_D.mean():.6f}"
          f"  cumulative(5yr)={delta_lam0_D[:60].sum():.4f}"
          f"  cumulative(10yr)={delta_lam0_D[:120].sum():.4f}")
    print(f"  Prepay   baseline  mean={delta_lam0_P.mean():.6f}"
          f"  cumulative(5yr)={delta_lam0_P[:60].sum():.4f}"
          f"  cumulative(10yr)={delta_lam0_P[:120].sum():.4f}")

    # ── Step 5: Sample portfolio ───────────────────────────────────────────────
    print(f"\n═══ Step 5: Portfolio sampling ({args.portfolio} loans from '{args.pool}') ═")
    pool_map = {"train": train, "val": val, "test": test,
                "all": pd.concat([train, val, test], ignore_index=True)}
    pool_set = pool_map[args.pool]
    rng_port = np.random.default_rng(args.seed)
    n_avail  = len(pool_set)
    idx      = rng_port.choice(n_avail, size=min(args.portfolio, n_avail), replace=False)
    port_df  = pool_set.iloc[idx].reset_index(drop=True)
    ead      = (port_df["grossapproval"]
                .fillna(port_df["grossapproval"].median())
                .values.astype(np.float32)
                if "grossapproval" in port_df.columns
                else np.ones(args.portfolio, dtype=np.float32))
    notional = float(ead.sum())
    print(f"  Notional         : ${notional:,.0f}")
    print(f"  Mean loan size   : ${ead.mean():,.0f}")
    print(f"  Default rate     : {port_df['is_default'].mean():.2%}")
    print(f"  Prepay  rate     : {port_df['is_prepay'].mean():.2%}")

    # ── Step 6: Pre-compute per-loan LGD ──────────────────────────────────────
    print("\n═══ Step 6: Per-loan LGD prediction ════════════════════════════════")
    X_port, _, _, _, _, _, _ = build_feature_matrix(
        port_df, medians, naics_cols, state_cols)
    lgd     = lgd_model.predict(X_port).clip(0, 1).astype(np.float32)
    ead_lgd = (ead * lgd).astype(np.float32)
    print(f"  Mean LGD             : {lgd.mean():.4f}")
    print(f"  Mean EAD × LGD       : ${ead_lgd.mean():,.0f}")
    print(f"  Total expected loss$ : ${ead_lgd.sum():,.0f}"
          f"  ({ead_lgd.sum()/notional:.4%} of notional)")

    # ── Step 7: Pre-compute probability matrices & run simulation ─────────────
    print(f"\n═══ Step 7: Probability pre-computation & Monte Carlo "
          f"[{model_label}] ═══")
    TRANCHE_DEFS = {
        f"Mezz [{int(MEZZ_ATTACH*100)}%–{int(MEZZ_DETACH*100)}%]":
            (MEZZ_ATTACH, MEZZ_DETACH),
        f"Senior [{int(SENIOR_ATTACH*100)}%–100%]":
            (SENIOR_ATTACH, SENIOR_DETACH),
    }
    results: Dict[int, dict] = {}

    for yr in HORIZONS_YR:
        n_steps = yr * 12
        print(f"\n  ── Horizon: {yr} years ({n_steps} steps) ──────────────────────")

        t_pre = time.perf_counter()

        if use_dthm and dthm_model is not None:
            # ── DTHM path: step-by-step conditional PD from LightGBM ──────────
            print("  Building pd_mat from DTHM …", end=" ", flush=True)
            pd_mat = precompute_dthm_probabilities(
                port_df, dthm_model, dthm_features, n_steps,
                medians=dthm_medians, macro_df=macro_df, zip_df=zip_df,
            )
            # Cox PH prepay matrix (DTHM has no competing prepay model)
            _, pp_mat = precompute_probabilities(
                port_df,
                cox_feats_def, cox_feats_pre,
                cph_default, cph_prepay,
                delta_lam0_D, delta_lam0_P,
                n_steps,
            )
            print(f"done ({time.perf_counter()-t_pre:.1f}s)")
        else:
            # ── Cox PH path (original) ─────────────────────────────────────────
            pd_mat, pp_mat = precompute_probabilities(
                port_df,
                cox_feats_def, cox_feats_pre,
                cph_default, cph_prepay,
                delta_lam0_D, delta_lam0_P,
                n_steps,
            )
            print(f"  Probability matrices ready in {time.perf_counter()-t_pre:.3f}s")

        print(f"  shapes={pd_mat.shape}")
        print(f"  Avg monthly P(default)={pd_mat.mean():.6f}"
              f"  P(prepay)={pp_mat.mean():.6f}")
        avg_pd_cum = 1.0 - np.prod(1.0 - pd_mat.mean(axis=0))
        avg_pp_cum = 1.0 - np.prod(1.0 - pp_mat.mean(axis=0))
        print(f"  Implied P(default by {yr}yr) ≈ {avg_pd_cum:.4f}"
              f"  P(prepay by {yr}yr) ≈ {avg_pp_cum:.4f}")

        seed_yr = args.seed + yr * 1_000_000
        losses  = run_simulation(
            pd_mat, pp_mat, ead_lgd, notional,
            args.n_sim, n_steps, seed_yr,
            label=f"{yr}yr",
        )
        tranches = {
            name: tranche_losses(losses, A, D)
            for name, (A, D) in TRANCHE_DEFS.items()
        }
        results[yr] = dict(portfolio=losses, tranches=tranches)

    # ── Step 8: Results ────────────────────────────────────────────────────────
    print_results(results, args.n_sim, notional)

    print("\n═══ Step 8: Saving outputs ══════════════════════════════════════════")
    save_loss_arrays(results, args.out_dir)
    save_risk_metrics_table(results, args.out_dir, args.n_sim, notional, model_label)
    save_plots(results, args.out_dir, args.n_sim, model_label)

    total = time.perf_counter() - wall_start
    print(f"\nTotal wall time: {total:.1f}s\n")


if __name__ == "__main__":
    main()
