"""
phase2b_linear_regression.py

Implements PHASE 2B — Linear / Panel Regression (Baseline).

Fits the interpretable statistical baseline for the yield-weather
relationship: pooled OLS, zone fixed effects, district fixed effects,
and zone-specific regressions. This is the anchor that Phase 2C's
non-linear models must beat out-of-sample (LOYO-CV RMSE), not just
in-sample R-squared.

Inputs
------
  phase2/output/weather_yield_dataset.csv         (Phase 2A)
  phase2/output/predictor_screening_report.csv     (Phase 2A)

Outputs
-------
  phase2/output/summary_statistics.csv
  phase2/output/correlation_matrix.csv
  phase2/output/vif_report.csv
  phase2/output/regression_coefficients.csv
  phase2/output/regression_results.csv
  phase2/output/model_diagnostics.json
  phase2/output/loyo_cv_results.csv
  phase2/output/model_comparison.csv

Usage
-----
  python phase2b_linear_regression.py
  python phase2b_linear_regression.py --base-dir /path/to/SURGE
"""

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════

BASE_DIR = "/Users/sthitpragye/Desktop/Finance/SURGE"
CROP = "Wheat"

DEPENDENT_VAR = "detrended_yield"          # primary fitting target
SECONDARY_VARS = ["yield_anomaly", "standardized_yield_anomaly"]

VIF_THRESHOLD = 5.0
MIN_OBS_ZONE_MODEL = 10                    # min obs to fit a zone-specific OLS


def build_paths(base_dir: str) -> dict:
    p2 = os.path.join(base_dir, "phase2","output")
    os.makedirs(p2, exist_ok=True)
    return {
        "dataset":    os.path.join(p2, "weather_yield_dataset.csv"),
        "screening":  os.path.join(p2, "predictor_screening_report.csv"),
        "summary":    os.path.join(p2, "summary_statistics.csv"),
        "corr_matrix":os.path.join(p2, "correlation_matrix.csv"),
        "vif":        os.path.join(p2, "vif_report.csv"),
        "coefs":      os.path.join(p2, "regression_coefficients.csv"),
        "results":    os.path.join(p2, "regression_results.csv"),
        "diagnostics":os.path.join(p2, "model_diagnostics.json"),
        "loyo":       os.path.join(p2, "loyo_cv_results.csv"),
        "comparison": os.path.join(p2, "model_comparison.csv"),
    }


def section(title: str) -> None:
    bar = "=" * 70
    print(f"\n{bar}\n{title}\n{bar}")


def subsection(title: str) -> None:
    print(f"\n  ── {title}")


def check_input(path: str, label: str) -> None:
    if not os.path.isfile(path):
        print(f"\nERROR: {label} not found at:\n  {path}")
        print("Run phase2a_data_assembly.py first.")
        sys.exit(1)


# ═══════════════════════════════════════════════════════════════════════
# PHASE 1 — LOAD & VALIDATE
# ═══════════════════════════════════════════════════════════════════════

def phase1_load(paths: dict) -> tuple:
    section("PHASE 1 — LOAD & VALIDATE")

    check_input(paths["dataset"], "weather_yield_dataset.csv")
    check_input(paths["screening"], "predictor_screening_report.csv")

    df = pd.read_csv(paths["dataset"])
    screening = pd.read_csv(paths["screening"])

    print(f"  Dataset: {len(df)} rows, "
      f"{df['district'].nunique()} districts, "
      f"{df['zone_name'].nunique()} zones")

    # Predictor list sourced from the screening report, not hardcoded,
    # so Phase 2A and 2B cannot silently drift apart.
    keep_flags = ["retain", "retain_nonlinear_candidate"]
    predictors = sorted(
        screening.loc[
            screening["screening_flag"].isin(keep_flags),
            "predictor"
        ].unique().tolist()
    )
    predictors = [p for p in predictors if p in df.columns]

    # Keep only mean temperature to avoid severe multicollinearity
    predictors = [
        p for p in predictors
        if p not in ["seasonal_tmax", "seasonal_tmin"]
    ]

    if not predictors:
        print("\nERROR: no predictors with screening_flag in "
              f"{keep_flags} found in dataset columns.")
        sys.exit(1)

    print(f"  Predictors sourced from screening report ({len(predictors)}): {predictors}")

    missing_dep = df[DEPENDENT_VAR].isna().sum()
    print(f"  Missing values — {DEPENDENT_VAR}: {missing_dep}  "
          f"(dropped per-model at fit time, not globally)")
    for p in predictors:
        n_miss = df[p].isna().sum()
        if n_miss:
            print(f"    {p}: {n_miss} missing")

    return df, predictors


# ═══════════════════════════════════════════════════════════════════════
# PHASE 2 — EXPLORATORY SUMMARY
# ═══════════════════════════════════════════════════════════════════════

def phase2_summary(df: pd.DataFrame, predictors: list, paths: dict) -> None:
    section("PHASE 2 — EXPLORATORY SUMMARY")

    summary = df[predictors + [DEPENDENT_VAR]].describe().T
    summary.insert(0, "crop", CROP)
    summary.to_csv(paths["summary"])
    print(f"  Saved → {paths['summary']}")

    corr = df[predictors + [DEPENDENT_VAR]].corr()
    corr.insert(0, "crop", CROP)
    corr.to_csv(paths["corr_matrix"])
    print(f"  Saved → {paths['corr_matrix']}")


# ═══════════════════════════════════════════════════════════════════════
# PHASE 3 — MULTICOLLINEARITY (VIF)
# ═══════════════════════════════════════════════════════════════════════

def phase3_vif(df: pd.DataFrame, predictors: list, paths: dict) -> pd.DataFrame:
    section("PHASE 3 — MULTICOLLINEARITY (VIF)")

    X = df[predictors].dropna()
    X_const = sm.add_constant(X)

    rows = []
    for i, col in enumerate(X_const.columns):
        if col == "const":
            continue
        vif = variance_inflation_factor(X_const.values, i)
        rows.append({"crop": CROP, "predictor": col, "vif": vif,
                    "flagged": vif > VIF_THRESHOLD})

    vif_df = pd.DataFrame(rows).sort_values("vif", ascending=False)
    vif_df.to_csv(paths["vif"], index=False)
    print(f"  Saved → {paths['vif']}")

    flagged = vif_df[vif_df["flagged"]]
    if not flagged.empty:
        print(f"\n  NOTE: {len(flagged)} predictor(s) flagged VIF > {VIF_THRESHOLD} "
              f"(not auto-dropped — manual review, since correlated seasonal "
              f"temperature terms are expected by construction):")
        for _, r in flagged.iterrows():
            print(f"    {r['predictor']}: VIF={r['vif']:.2f}")
    else:
        print(f"  ✓ No predictors exceed VIF > {VIF_THRESHOLD}")

    return vif_df


# ═══════════════════════════════════════════════════════════════════════
# PHASE 4/5 — MODEL SPECIFICATIONS & ESTIMATION
# ═══════════════════════════════════════════════════════════════════════

def _standardize(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        mu, sd = out[c].mean(), out[c].std(ddof=1)
        out[c] = (out[c] - mu) / sd if sd else 0.0
    return out


def _fit_ols(y: pd.Series, X: pd.DataFrame) -> "sm.regression.linear_model.RegressionResultsWrapper":
    X = X.astype(float)   # guards against bool-dtype dummy columns (pandas >= 2.x default)
    X_const = sm.add_constant(X)
    return sm.OLS(y, X_const, missing="drop").fit(cov_type="HC3")


def _extract_coef_rows(model, model_type: str, zone_name: str, predictors: list) -> list:
    rows = []
    for pred in model.params.index:
        rows.append({
            "crop": CROP, "model_type": model_type, "zone_name": zone_name,
            "predictor": pred,
            "coefficient": model.params[pred],
            "std_error": model.bse[pred],
            "t_stat": model.tvalues[pred],
            "p_value": model.pvalues[pred],
            "ci_lower": model.conf_int().loc[pred, 0],
            "ci_upper": model.conf_int().loc[pred, 1],
        })
    return rows


def phase4_5_fit_models(df: pd.DataFrame, predictors: list, paths: dict) -> dict:
    section("PHASE 4/5 — MODEL SPECIFICATIONS & ESTIMATION")

    fit_df = df.dropna(subset=[DEPENDENT_VAR] + predictors).copy()
    # fit_df = _standardize(fit_df, predictors)   # z-score predictors for comparable coefficients

    y = fit_df[DEPENDENT_VAR]
    coef_rows, results_rows = [], {}

    # ── 1. Pooled OLS ────────────────────────────────────────────────
    subsection("1. Pooled OLS")
    m_pooled = _fit_ols(y, fit_df[predictors])
    coef_rows += _extract_coef_rows(m_pooled, "pooled_ols", "ALL", predictors)
    results_rows["pooled_ols__ALL"] = m_pooled
    print(f"    R2={m_pooled.rsquared:.4f}  AdjR2={m_pooled.rsquared_adj:.4f}  n={int(m_pooled.nobs)}")

    # ── 2. Zone Fixed Effects ────────────────────────────────────────
    subsection("2. Zone Fixed Effects")
    zone_dummies = pd.get_dummies(fit_df["zone_name"], prefix="zone", drop_first=True)
    X_zfe = pd.concat([fit_df[predictors], zone_dummies], axis=1)
    m_zfe = _fit_ols(y, X_zfe)
    coef_rows += _extract_coef_rows(m_zfe, "zone_fe", "ALL", predictors)
    results_rows["zone_fe__ALL"] = m_zfe
    print(f"    R2={m_zfe.rsquared:.4f}  AdjR2={m_zfe.rsquared_adj:.4f}  n={int(m_zfe.nobs)}")

    # ── 3. District Fixed Effects ────────────────────────────────────
    subsection("3. District Fixed Effects")
    dist_dummies = pd.get_dummies(fit_df["district"], prefix="dist", drop_first=True)
    X_dfe = pd.concat([fit_df[predictors], dist_dummies], axis=1)
    m_dfe = _fit_ols(y, X_dfe)
    coef_rows += _extract_coef_rows(m_dfe, "district_fe", "ALL", predictors)
    results_rows["district_fe__ALL"] = m_dfe
    print(f"    R2={m_dfe.rsquared:.4f}  AdjR2={m_dfe.rsquared_adj:.4f}  n={int(m_dfe.nobs)}")

    # ── 4. Zone-Specific Regressions ──────────────────────────────────
    subsection("4. Zone-Specific Regressions (min 10 obs to fit)")
    for zone, grp in fit_df.groupby("zone_name"):
        if len(grp) < MIN_OBS_ZONE_MODEL:
            print(f"    {zone}: SKIPPED (n={len(grp)} < {MIN_OBS_ZONE_MODEL})")
            continue
        m_zone = _fit_ols(grp[DEPENDENT_VAR], grp[predictors])
        coef_rows += _extract_coef_rows(m_zone, "zone_specific", zone, predictors)
        results_rows[f"zone_specific__{zone}"] = m_zone
        print(f"    {zone}: R2={m_zone.rsquared:.4f}  AdjR2={m_zone.rsquared_adj:.4f}  n={int(m_zone.nobs)}")

    coef_df = pd.DataFrame(coef_rows)
    coef_df.to_csv(paths["coefs"], index=False)
    print(f"\n  Saved → {paths['coefs']}")

    return {"fit_df": fit_df, "predictors": predictors, "models": results_rows}


# ═══════════════════════════════════════════════════════════════════════
# PHASE 6 — DIAGNOSTICS
# ═══════════════════════════════════════════════════════════════════════

def phase6_diagnostics(fit_state: dict, paths: dict) -> dict:
    section("PHASE 6 — DIAGNOSTICS")

    diagnostics = {}
    for name, model in fit_state["models"].items():
        try:
            bp_stat, bp_p, _, _ = het_breuschpagan(model.resid, model.model.exog)
        except Exception:
            bp_stat, bp_p = np.nan, np.nan
        dw = durbin_watson(model.resid)

        diagnostics[name] = {
            "r2": float(model.rsquared),
            "adj_r2": float(model.rsquared_adj),
            "rmse": float(np.sqrt(np.mean(model.resid ** 2))),
            "aic": float(model.aic),
            "bic": float(model.bic),
            "f_stat": float(model.fvalue) if model.fvalue is not None else None,
            "f_pvalue": float(model.f_pvalue) if model.f_pvalue is not None else None,
            "breusch_pagan_stat": float(bp_stat) if pd.notna(bp_stat) else None,
            "breusch_pagan_pvalue": float(bp_p) if pd.notna(bp_p) else None,
            "durbin_watson": float(dw),
            "n_obs": int(model.nobs),
        }
        print(f"  {name:30s}  R2={diagnostics[name]['r2']:.4f}  "
              f"RMSE={diagnostics[name]['rmse']:.4f}  DW={dw:.3f}")

    with open(paths["diagnostics"], "w") as f:
        json.dump(diagnostics, f, indent=2)
    print(f"\n  Saved → {paths['diagnostics']}")
    return diagnostics


# ═══════════════════════════════════════════════════════════════════════
# PHASE 7 — OUT-OF-SAMPLE VALIDATION (LEAVE-ONE-YEAR-OUT)
# ═══════════════════════════════════════════════════════════════════════

def _loyo_cv(df: pd.DataFrame, predictors: list, fe_col: str = None) -> dict:
    """Leave-one-crop_year-out CV. fe_col: 'zone_name', 'district', or None."""
    years = sorted(df["crop_year"].unique())
    if len(years) < 3:
        return {"loyo_rmse": np.nan, "loyo_mae": np.nan, "n_folds": len(years)}

    errors = []
    for held_out_year in years:
        train = df[df["crop_year"] != held_out_year]
        test  = df[df["crop_year"] == held_out_year]
        if train.empty or test.empty:
            continue

        means = train[predictors].mean()
        stds  = train[predictors].std(ddof=1).replace(0, 1.0)
        train[predictors] = (train[predictors] - means) / stds
        test[predictors]  = (test[predictors]  - means) / stds

        X_train = train[predictors].copy()
        X_test  = test[predictors].copy()
        if fe_col is not None:
            dummies_train = pd.get_dummies(train[fe_col], prefix=fe_col[:4], drop_first=True)
            dummies_test  = pd.get_dummies(test[fe_col], prefix=fe_col[:4], drop_first=True)
            dummies_test  = dummies_test.reindex(columns=dummies_train.columns, fill_value=0)
            X_train = pd.concat([X_train, dummies_train], axis=1)
            X_test  = pd.concat([X_test, dummies_test], axis=1)

        try:
            model = _fit_ols(train[DEPENDENT_VAR], X_train)
            X_test_const = sm.add_constant(X_test, has_constant="add")
            X_test_const = X_test_const.reindex(columns=model.params.index, fill_value=0)
            preds = model.predict(X_test_const)
            err = test[DEPENDENT_VAR].values - preds.values
            errors.extend(err.tolist())
        except Exception:
            continue

    errors = np.array(errors)
    errors = errors[~np.isnan(errors)]
    if len(errors) == 0:
        return {"loyo_rmse": np.nan, "loyo_mae": np.nan, "n_folds": len(years)}

    return {
        "loyo_rmse": float(np.sqrt(np.mean(errors ** 2))),
        "loyo_mae": float(np.mean(np.abs(errors))),
        "n_folds": len(years),
    }


def phase7_loyo_cv(fit_state: dict, paths: dict) -> pd.DataFrame:
    section("PHASE 7 — OUT-OF-SAMPLE VALIDATION (LEAVE-ONE-YEAR-OUT)")

    df, predictors = fit_state["fit_df"], fit_state["predictors"]
    rows = []

    for zone, grp in df.groupby("zone_name"):
        for model_type, fe_col in [("pooled_ols", None), ("zone_specific", None)]:
            sub = grp if model_type == "zone_specific" else df
            if model_type == "zone_specific" and len(grp) < MIN_OBS_ZONE_MODEL:
                print(f"  {zone} / {model_type}: SKIPPED (n={len(grp)} < {MIN_OBS_ZONE_MODEL})")
                continue
            res = _loyo_cv(sub, predictors, fe_col=fe_col)
            rows.append({"crop": CROP, "zone_name": zone, "model_type": model_type, **res})
            print(f"  {zone:10s} / {model_type:15s}  LOYO-RMSE={res['loyo_rmse']:.4f}  "
                  f"folds={res['n_folds']}")

    # Zone-FE and District-FE evaluated once, pooled (they use ALL zones jointly)
    for model_type, fe_col in [("zone_fe", "zone_name"), ("district_fe", "district")]:
        res = _loyo_cv(df, predictors, fe_col=fe_col)
        rows.append({"crop": CROP, "zone_name": "ALL", "model_type": model_type, **res})
        print(f"  {'ALL':10s} / {model_type:15s}  LOYO-RMSE={res['loyo_rmse']:.4f}  "
              f"folds={res['n_folds']}")

    loyo_df = pd.DataFrame(rows)
    loyo_df.to_csv(paths["loyo"], index=False)
    print(f"\n  Saved → {paths['loyo']}")
    return loyo_df


# ═══════════════════════════════════════════════════════════════════════
# PHASE 8 — MODEL SELECTION (CV-GATED: ZONE-SPECIFIC VS POOLED)
# ═══════════════════════════════════════════════════════════════════════

def phase8_model_selection(loyo_df: pd.DataFrame, paths: dict,
                           improvement_threshold_pct: float = 5.0) -> pd.DataFrame:
    section("PHASE 8 — MODEL SELECTION (CV-GATED: ZONE-SPECIFIC VS POOLED)")

    zone_df = (
        loyo_df[
            (loyo_df["model_type"] == "zone_specific") &
            (loyo_df["zone_name"] != "ALL")
        ]
        .copy()
        .sort_values("zone_name")
    )

    pooled_rows = loyo_df[loyo_df["model_type"] == "pooled_ols"]["loyo_rmse"].dropna()
    pooled_rmse = pooled_rows.iloc[0] if not pooled_rows.empty else np.nan

    rows = []
    for _, r in zone_df.iterrows():
        zone_rmse = r["loyo_rmse"]
        pct_improvement = (((pooled_rmse - zone_rmse) / pooled_rmse * 100)
                           if pd.notna(pooled_rmse) and pooled_rmse else np.nan)
        zone_specific_preferred = bool(pd.notna(pct_improvement)
                                       and pct_improvement >= improvement_threshold_pct)

        selected_model = "zone_specific" if zone_specific_preferred else "pooled_ols"
        selected_rmse = zone_rmse if zone_specific_preferred else pooled_rmse

        rows.append({
            "crop": r["crop"],
            "zone_name": r["zone_name"],
            "zone_specific_loyo_rmse": zone_rmse,
            "pooled_loyo_rmse": pooled_rmse,
            "pct_improvement_vs_pooled": pct_improvement,
            "zone_specific_preferred": zone_specific_preferred,
            "selected_model": selected_model,
            "loyo_rmse": selected_rmse,
            "loyo_mae": r["loyo_mae"],
            "n_folds": r["n_folds"],
        })

        flag = "zone-specific" if zone_specific_preferred else "FALLBACK to pooled"
        print(f"  {r['zone_name']:10s}  zone={zone_rmse:.2f}  pooled={pooled_rmse:.2f}  "
              f"improvement={pct_improvement:+.1f}%  -> {flag}")

    comparison_df = pd.DataFrame(rows)
    comparison_df.to_csv(paths["comparison"], index=False)

    print(f"\n  Saved → {paths['comparison']}")
    print("\nSelected model for each zone (CV-gated):")
    print(comparison_df.to_string(index=False))

    n_fallback = int((~comparison_df["zone_specific_preferred"]).sum())
    if n_fallback:
        print(f"\n  NOTE: {n_fallback}/{len(comparison_df)} zone(s) fell back to pooled "
              f"OLS — zone-specific model did not clear the "
              f"{improvement_threshold_pct}% LOYO-RMSE improvement bar "
              f"(same materiality rule Phase 2C uses against this baseline).")
    else:
        print(f"\n  All zones cleared the {improvement_threshold_pct}% bar — "
              f"zone-specific retained everywhere.")

    print("\n  NOTE:")
    print("    Global models (Pooled OLS, Zone FE, District FE) remain available")
    print("    as statistical benchmarks. Phase 2E now reads zone_specific_preferred")
    print("    from this file to decide, per zone, which linear coefficient to use.")

    return comparison_df

# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Phase 2B — linear/panel regression baseline")
    parser.add_argument("--base-dir", default=BASE_DIR)
    args = parser.parse_args()

    paths = build_paths(args.base_dir)

    print("\n" + "=" * 70)
    print("PHASE 2B — LINEAR / PANEL REGRESSION (BASELINE)")
    print("=" * 70)

    df, predictors = phase1_load(paths)
    phase2_summary(df, predictors, paths)
    phase3_vif(df, predictors, paths)
    fit_state = phase4_5_fit_models(df, predictors, paths)
    phase6_diagnostics(fit_state, paths)
    loyo_df = phase7_loyo_cv(fit_state, paths)
    comparison_df = phase8_model_selection(loyo_df, paths)

    section("PHASE 2B COMPLETE")
    print(f"""
  Outputs → {os.path.dirname(paths['summary'])}
    summary_statistics.csv
    correlation_matrix.csv
    vif_report.csv
    regression_coefficients.csv
    model_diagnostics.json
    loyo_cv_results.csv
    model_comparison.csv

  Next step -> Phase 2C (tree-based nonlinear modeling), which must beat
  the loyo_rmse values in loyo_cv_results.csv by >= 5% to be preferred
  over this linear baseline.
""")
    return comparison_df


if __name__ == "__main__":
    main()