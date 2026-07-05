"""
phase2c_tree_models.py

Implements PHASE 2C — Nonlinear Tree-Based Modeling (RF / GBM).

Tests whether the yield-weather relationship is meaningfully non-linear,
ranks which weather variables actually drive yield once interactions and
threshold effects are allowed to emerge freely, and produces partial-
dependence evidence for Phase 2E's functional-form decision.

This phase does NOT produce a final index-selection coefficient — its
output is importance ranking + functional-form evidence, reconciled
against the Phase 2B linear baseline in Phase 2E.

Inputs
------
  phase2/output/weather_yield_dataset.csv
  phase2/output/predictor_screening_report.csv
  phase2/output/loyo_cv_results.csv          (Phase 2B baseline to beat)

Outputs
-------
  phase2/output/rf_gbm_hyperparameter_search.csv
  phase2/output/rf_gbm_model_diagnostics.json
  phase2/output/rf_gbm_variable_importance.csv
  phase2/output/rf_gbm_partial_dependence.csv
  phase2/output/nonlinear_vs_linear_cv_comparison.csv

Usage
-----
  python phase2c_tree_models.py
  python phase2c_tree_models.py --base-dir /path/to/SURGE
"""

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════

BASE_DIR = "/Users/sthitpragye/Desktop/Finance/SURGE"
CROP = "Wheat"
DEPENDENT_VAR = "detrended_yield"

RANDOM_STATE = 42

# Sample-size thresholds per the plan (Phase 1)
MIN_OBS_FOR_TREE_FIT = 30     # below this: fall back to pooled-with-zone-feature
GRID_SEARCH_THRESHOLD = 150   # below this (but >= MIN_OBS_FOR_TREE_FIT): fixed config

# Fixed shallow configuration used for thin-but-fittable zones
FIXED_CONFIG = {
    "max_depth": 3,
    "n_estimators": 100,
    "learning_rate": 0.1,   # GBM only
}

# Materiality threshold for preferring a tree model over the linear baseline
CV_IMPROVEMENT_THRESHOLD_PCT = 5.0

RF_GRID = {
    "n_estimators": [100, 300],
    "max_depth": [3, 5, None],
}
GBM_GRID = {
    "n_estimators": [100, 300],
    "max_depth": [2, 3],
    "learning_rate": [0.05, 0.1],
}


def build_paths(base_dir: str) -> dict:
    p2 = os.path.join(base_dir, "phase2", "output")
    os.makedirs(p2, exist_ok=True)
    return {
        "dataset":     os.path.join(p2, "weather_yield_dataset.csv"),
        "screening":   os.path.join(p2, "predictor_screening_report.csv"),
        "loyo_linear": os.path.join(p2, "loyo_cv_results.csv"),

        "hp_search":   os.path.join(p2, "rf_gbm_hyperparameter_search.csv"),
        "diagnostics": os.path.join(p2, "rf_gbm_model_diagnostics.json"),
        "importance":  os.path.join(p2, "rf_gbm_variable_importance.csv"),
        "pdp":         os.path.join(p2, "rf_gbm_partial_dependence.csv"),
        "comparison":  os.path.join(p2, "nonlinear_vs_linear_cv_comparison.csv"),
    }


def section(title: str) -> None:
    bar = "=" * 70
    print(f"\n{bar}\n{title}\n{bar}")


def subsection(title: str) -> None:
    print(f"\n  ── {title}")


def check_input(path: str, label: str) -> None:
    if not os.path.isfile(path):
        print(f"\nERROR: {label} not found at:\n  {path}")
        print("Run phase2a_data_assembly.py and phase2b_linear_regression.py first.")
        sys.exit(1)


# ═══════════════════════════════════════════════════════════════════════
# PHASE 1 — LOAD & VALIDATE (+ sample-size threshold logic)
# ═══════════════════════════════════════════════════════════════════════

def phase1_load(paths: dict) -> tuple:
    section("PHASE 1 — LOAD & VALIDATE")

    check_input(paths["dataset"], "weather_yield_dataset.csv")
    check_input(paths["screening"], "predictor_screening_report.csv")
    check_input(paths["loyo_linear"], "loyo_cv_results.csv (Phase 2B baseline)")

    df = pd.read_csv(paths["dataset"])
    screening = pd.read_csv(paths["screening"])
    loyo_linear = pd.read_csv(paths["loyo_linear"])

    df = df[df["crop"] == CROP].copy()
    print(f"  Dataset filtered to crop='{CROP}': {len(df)} rows, "
          f"{df['zone_name'].nunique()} zones")

    keep_flags = ["retain", "retain_nonlinear_candidate"]
    predictors = sorted(screening.loc[screening["screening_flag"].isin(keep_flags),
                                       "predictor"].unique().tolist())
    predictors = [p for p in predictors if p in df.columns]
    if not predictors:
        print("\nERROR: no screened predictors found in dataset columns.")
        sys.exit(1)
    print(f"  Predictors: {predictors}")

    fit_df = df.dropna(subset=[DEPENDENT_VAR] + predictors).copy()

    # zone_n_obs / zone_n_districts come from the screening report — the
    # same single source of truth Phase 2A already attached, so this phase
    # doesn't recompute its own version that could disagree.
    zone_sizes = screening[["zone_name", "zone_n_districts", "zone_n_obs"]].drop_duplicates()
    zone_sizes = zone_sizes.set_index("zone_name")

    subsection("Zone sample-size classification")
    zone_tier = {}
    for zone in fit_df["zone_name"].unique():
        n_obs = int(zone_sizes.loc[zone, "zone_n_obs"]) if zone in zone_sizes.index else fit_df[fit_df["zone_name"] == zone].shape[0]
        if n_obs < MIN_OBS_FOR_TREE_FIT:
            tier = "insufficient"
        elif n_obs < GRID_SEARCH_THRESHOLD:
            tier = "fixed_fallback"
        else:
            tier = "grid_searched"
        zone_tier[zone] = {"n_obs": n_obs, "tier": tier}
        print(f"    {zone:10s}  n_obs={n_obs:4d}  -> {tier}")

    insufficient_zones = [z for z, v in zone_tier.items() if v["tier"] == "insufficient"]
    if insufficient_zones:
        print(f"\n  NOTE: zones with < {MIN_OBS_FOR_TREE_FIT} obs "
              f"({insufficient_zones}) fall back to a pooled-across-zones fit "
              f"with zone_name as a categorical feature, per the plan.")

    return fit_df, predictors, zone_tier, loyo_linear


# ═══════════════════════════════════════════════════════════════════════
# PHASE 2/3 — MODEL SPECS + HYPERPARAMETER SELECTION VIA LOYO-CV
# ═══════════════════════════════════════════════════════════════════════

def _loyo_rmse_for_params(data: pd.DataFrame, predictors: list, model_cls,
                          params: dict, extra_cat_col: str = None) -> tuple:
    """LOYO-CV (leave-one-crop_year-out) RMSE/MAE for a fixed hyperparameter set."""
    years = sorted(data["crop_year"].unique())
    if len(years) < 3:
        return np.nan, np.nan

    X_base = data[predictors].copy()
    if extra_cat_col is not None:
        dummies = pd.get_dummies(data[extra_cat_col], prefix=extra_cat_col[:4], drop_first=True).astype(float)
        X_base = pd.concat([X_base, dummies], axis=1)

    y = data[DEPENDENT_VAR].values
    errors = []
    for held_out_year in years:
        train_mask = data["crop_year"].values != held_out_year
        test_mask = ~train_mask
        if train_mask.sum() == 0 or test_mask.sum() == 0:
            continue
        model = model_cls(random_state=RANDOM_STATE, **params)
        model.fit(X_base[train_mask], y[train_mask])
        preds = model.predict(X_base[test_mask])
        errors.extend((y[test_mask] - preds).tolist())

    errors = np.array(errors)
    if len(errors) == 0:
        return np.nan, np.nan
    return float(np.sqrt(np.mean(errors ** 2))), float(np.mean(np.abs(errors)))


def _grid_search(data: pd.DataFrame, predictors: list, model_cls, grid: dict,
                 extra_cat_col: str = None) -> tuple:
    """Simple exhaustive grid search over `grid`, selecting by LOYO-CV RMSE."""
    import itertools
    keys = list(grid.keys())
    combos = list(itertools.product(*[grid[k] for k in keys]))

    results = []
    best_params, best_rmse = None, np.inf
    for combo in combos:
        params = dict(zip(keys, combo))
        rmse, mae = _loyo_rmse_for_params(data, predictors, model_cls, params, extra_cat_col)
        results.append({**params, "loyo_rmse": rmse, "loyo_mae": mae})
        if pd.notna(rmse) and rmse < best_rmse:
            best_rmse, best_params = rmse, params

    return best_params, best_rmse, results


def _nested_loyo_grid_search(data, predictors, model_cls, grid, extra_cat_col=None):
    """Outer LOYO loop for unbiased RMSE; inner grid search picks params
    using only the outer-training years each time."""
    years = sorted(data["crop_year"].unique())
    outer_errors = []
    chosen_params_per_fold = []

    for held_out_year in years:
        train = data[data["crop_year"] != held_out_year]
        test  = data[data["crop_year"] == held_out_year]
        if train.empty or test.empty:
            continue
        # inner selection uses only `train` (no leakage from held_out_year)
        inner_best_params, _, _ = _grid_search(train, predictors, model_cls, grid, extra_cat_col)
        chosen_params_per_fold.append(inner_best_params)

        X_train = train[predictors].copy()
        X_test  = test[predictors].copy()
        if extra_cat_col is not None:
            d_train = pd.get_dummies(train[extra_cat_col], prefix=extra_cat_col[:4], drop_first=True)
            d_test  = pd.get_dummies(test[extra_cat_col], prefix=extra_cat_col[:4], drop_first=True)
            d_test  = d_test.reindex(columns=d_train.columns, fill_value=0)
            X_train = pd.concat([X_train, d_train], axis=1)
            X_test  = pd.concat([X_test, d_test], axis=1)

        model = model_cls(random_state=RANDOM_STATE, **inner_best_params)
        model.fit(X_train, train[DEPENDENT_VAR])
        preds = model.predict(X_test)
        outer_errors.extend((test[DEPENDENT_VAR].values - preds).tolist())

    outer_errors = np.array(outer_errors)
    rmse = float(np.sqrt(np.mean(outer_errors ** 2))) if len(outer_errors) else np.nan
    mae  = float(np.mean(np.abs(outer_errors))) if len(outer_errors) else np.nan
    # final params for the "production" model: most frequently chosen, or refit on all data
    final_params, _, _ = _grid_search(data, predictors, model_cls, grid, extra_cat_col)
    return final_params, rmse, chosen_params_per_fold


def phase2_3_fit_and_tune(fit_df: pd.DataFrame, predictors: list,
                          zone_tier: dict, paths: dict) -> dict:
    section("PHASE 2/3 — MODEL SPECS & HYPERPARAMETER SELECTION (LOYO-CV)")

    hp_rows = []
    fitted = {}   # (zone_name, model_type) -> dict with model, params, rmse, tuning mode

    fittable_zones = [z for z, v in zone_tier.items() if v["tier"] != "insufficient"]
    insufficient_zones = [z for z, v in zone_tier.items() if v["tier"] == "insufficient"]

    scopes = [(z, fit_df[fit_df["zone_name"] == z], None) for z in fittable_zones]
    if insufficient_zones:
        pooled = fit_df[fit_df["zone_name"].isin(insufficient_zones)]
        scopes.append(("POOLED_INSUFFICIENT_ZONES", pooled, "zone_name"))

    for zone, data, cat_col in scopes:
        tier = zone_tier.get(zone, {"tier": "grid_searched"})["tier"]
        subsection(f"{zone}  (n={len(data)}, tier={tier})")

        for model_name, model_cls, grid in [
            ("random_forest", RandomForestRegressor, RF_GRID),
            ("gbm", GradientBoostingRegressor, GBM_GRID),
        ]:
            if tier == "fixed_fallback" or (zone == "POOLED_INSUFFICIENT_ZONES"):
                params = {"max_depth": FIXED_CONFIG["max_depth"],
                         "n_estimators": FIXED_CONFIG["n_estimators"]}
                if model_name == "gbm":
                    params["learning_rate"] = FIXED_CONFIG["learning_rate"]
                rmse, mae = _loyo_rmse_for_params(data, predictors, model_cls, params, cat_col)
                hp_rows.append({"crop": CROP, "zone_name": zone, "model_type": model_name,
                                "param_set": json.dumps(params), "loyo_rmse": rmse, "loyo_mae": mae})
                tuning_mode = "fixed_fallback"
                print(f"    {model_name:15s}  fixed config  LOYO-RMSE={rmse:.4f}")
            else:
                best_params, best_rmse, chosen_params_per_fold = _nested_loyo_grid_search(
                    data, predictors, model_cls, grid, cat_col)
                # chosen_params_per_fold holds only the winning hyperparameter
                # dict per outer LOYO fold (no rmse/mae attached - the whole
                # point of nested CV is that inner-fold rmse never leaks out
                # as an unbiased estimate). Log fold choices with rmse/mae
                # left null, plus one "final" row carrying the true outer
                # unbiased rmse for the params used in the production model.
                for fold_idx, fold_params in enumerate(chosen_params_per_fold):
                    hp_rows.append({"crop": CROP, "zone_name": zone, "model_type": model_name,
                                    "param_set": json.dumps(fold_params),
                                    "loyo_rmse": np.nan, "loyo_mae": np.nan,
                                    "fold": fold_idx})
                hp_rows.append({"crop": CROP, "zone_name": zone, "model_type": model_name,
                                "param_set": json.dumps(best_params),
                                "loyo_rmse": best_rmse, "loyo_mae": np.nan,
                                "fold": "final_outer_unbiased"})
                params, rmse = best_params, best_rmse
                mae = np.nan
                tuning_mode = "grid_searched"
                print(f"    {model_name:15s}  grid-searched  best={params}  LOYO-RMSE={rmse:.4f}")

            fitted[(zone, model_name)] = {
                "params": params, "loyo_rmse": rmse, "loyo_mae": mae,
                "tuning_mode": tuning_mode, "cat_col": cat_col, "n_obs": len(data),
            }

    hp_df = pd.DataFrame(hp_rows)
    hp_df.to_csv(paths["hp_search"], index=False)
    print(f"\n  Saved → {paths['hp_search']}")

    return {"fitted": fitted, "fit_df": fit_df, "predictors": predictors}


# ═══════════════════════════════════════════════════════════════════════
# PHASE 4 — FINAL MODEL FITTING
# ═══════════════════════════════════════════════════════════════════════

def phase4_final_fit(tune_state: dict, paths: dict, zone_tier: dict) -> dict:
    section("PHASE 4 — FINAL MODEL FITTING")

    fit_df, predictors, fitted = tune_state["fit_df"], tune_state["predictors"], tune_state["fitted"]
    insufficient_zones = [z for z, v in zone_tier.items() if v["tier"] == "insufficient"]

    diagnostics = {}
    final_models = {}

    for (zone, model_name), info in fitted.items():
        if zone == "POOLED_INSUFFICIENT_ZONES":
            data = fit_df[fit_df["zone_name"].isin(insufficient_zones)]
        else:
            data = fit_df[fit_df["zone_name"] == zone]

        X = data[predictors].copy()
        if info["cat_col"] is not None:
            dummies = pd.get_dummies(data[info["cat_col"]], prefix="zone", drop_first=True).astype(float)
            X = pd.concat([X, dummies], axis=1)
        y = data[DEPENDENT_VAR].values

        model_cls = RandomForestRegressor if model_name == "random_forest" else GradientBoostingRegressor
        model = model_cls(random_state=RANDOM_STATE, **info["params"])
        model.fit(X, y)

        oob_score = None
        if model_name == "random_forest":
            try:
                model_oob = RandomForestRegressor(random_state=RANDOM_STATE, oob_score=True,
                                                  **info["params"])
                model_oob.fit(X, y)
                oob_score = float(model_oob.oob_score_)
                model = model_oob
            except Exception:
                oob_score = None

        final_models[(zone, model_name)] = {"model": model, "X_columns": list(X.columns), "X": X, "y": y}

        key = f"{zone}__{model_name}"
        diagnostics[key] = {
            "crop": CROP,
            "zone_name": zone,
            "model_type": model_name,
            "n_obs": info["n_obs"],
            "n_features": X.shape[1],
            "oob_score": oob_score,
            "loyo_rmse": info["loyo_rmse"],
            "loyo_mae": info["loyo_mae"],
            "params": info["params"],
            "hyperparam_tuning": info["tuning_mode"],
        }
        print(f"  {key:40s}  LOYO-RMSE={info['loyo_rmse']:.4f}  "
              f"tuning={info['tuning_mode']}"
              + (f"  OOB={oob_score:.4f}" if oob_score is not None else ""))

    with open(paths["diagnostics"], "w") as f:
        json.dump(diagnostics, f, indent=2)
    print(f"\n  Saved → {paths['diagnostics']}")

    return {"final_models": final_models, "diagnostics": diagnostics,
           "fit_df": fit_df, "predictors": predictors}


# ═══════════════════════════════════════════════════════════════════════
# PHASE 5 — VARIABLE IMPORTANCE
# ═══════════════════════════════════════════════════════════════════════

def phase5_variable_importance(fit_state: dict, paths: dict) -> pd.DataFrame:
    section("PHASE 5 — VARIABLE IMPORTANCE")

    rows = []
    for (zone, model_name), bundle in fit_state["final_models"].items():
        model, X, y = bundle["model"], bundle["X"], bundle["y"]

        impurity = dict(zip(X.columns, model.feature_importances_))

        perm = permutation_importance(model, X, y, n_repeats=20,
                                      random_state=RANDOM_STATE, scoring="neg_root_mean_squared_error")
        perm_importance = dict(zip(X.columns, perm.importances_mean))

        # Rank by permutation importance (primary)
        ranked = sorted(perm_importance.items(), key=lambda kv: -kv[1])
        for rank, (feat, perm_val) in enumerate(ranked, start=1):
            imp_val = impurity.get(feat, np.nan)
            imp_rank_order = sorted(impurity.items(), key=lambda kv: -kv[1])
            imp_rank = [f for f, _ in imp_rank_order].index(feat) + 1 if feat in impurity else None

            agreement_flag = abs(rank - imp_rank) > 2 if imp_rank is not None else True

            rows.append({
                "crop": CROP, "zone_name": zone, "predictor": feat, "model_type": model_name,
                "permutation_importance": perm_val, "impurity_importance": imp_val,
                "importance_rank": rank, "agreement_flag": bool(agreement_flag),
            })

        print(f"  {zone} / {model_name}: top predictor by permutation = {ranked[0][0]}")

    imp_df = pd.DataFrame(rows)
    imp_df.to_csv(paths["importance"], index=False)
    print(f"\n  Saved → {paths['importance']}")
    return imp_df


# ═══════════════════════════════════════════════════════════════════════
# PHASE 6 — PARTIAL DEPENDENCE
# ═══════════════════════════════════════════════════════════════════════

def phase6_partial_dependence(fit_state: dict, imp_df: pd.DataFrame, paths: dict,
                              screening_df: pd.DataFrame) -> pd.DataFrame:
    section("PHASE 6 — PARTIAL DEPENDENCE")

    rows = []
    nonlin_candidates = set(screening_df.loc[
        screening_df["screening_flag"] == "retain_nonlinear_candidate", "predictor"])

    for (zone, model_name), bundle in fit_state["final_models"].items():
        model, X = bundle["model"], bundle["X"]

        top_pred = imp_df[(imp_df["zone_name"] == zone) & (imp_df["model_type"] == model_name)
                          & (imp_df["importance_rank"] == 1)]["predictor"]
        top_pred = top_pred.iloc[0] if not top_pred.empty else None

        targets = set()
        if top_pred is not None:
            targets.add(top_pred)
        targets |= {p for p in nonlin_candidates if p in X.columns}

        for pred in targets:
            if pred not in X.columns:
                continue
            try:
                pd_result = partial_dependence(model, X, features=[pred], kind="average")
                grid = pd_result["grid_values"][0]
                avg = pd_result["average"][0]
                for gv, av in zip(grid, avg):
                    rows.append({
                        "crop": CROP, "zone_name": zone, "predictor": pred,
                        "model_type": model_name, "predictor_value": gv,
                        "partial_dependence_value": av,
                    })
            except Exception as e:
                print(f"    WARNING: PDP failed for {zone}/{model_name}/{pred}: {e}")

        print(f"  {zone} / {model_name}: PDP computed for {sorted(targets)}")

    pdp_df = pd.DataFrame(rows)
    pdp_df.to_csv(paths["pdp"], index=False)
    print(f"\n  Saved → {paths['pdp']}")
    return pdp_df


# ═══════════════════════════════════════════════════════════════════════
# PHASE 7 — LINEAR VS NON-LINEAR COMPARISON
# ═══════════════════════════════════════════════════════════════════════

def phase7_comparison(fit_state: dict, loyo_linear: pd.DataFrame, paths: dict) -> pd.DataFrame:
    section("PHASE 7 — LINEAR VS NON-LINEAR COMPARISON")

    rows = []
    diagnostics = fit_state["diagnostics"]

    # Best linear model per zone (excluding "ALL"-scope FE rows, which aren't zone-specific)
    linear_by_zone = loyo_linear[loyo_linear["zone_name"] != "ALL"].copy()

    for key, d in diagnostics.items():
        zone = d["zone_name"]
        model_type = d["model_type"]
        tree_rmse = d["loyo_rmse"]

        lin_rows = linear_by_zone[linear_by_zone["zone_name"] == zone].dropna(subset=["loyo_rmse"])
        if lin_rows.empty:
            # fall back to the pooled/ALL-scope linear models if no zone-specific one exists
            lin_rows = loyo_linear.dropna(subset=["loyo_rmse"])
        if lin_rows.empty or pd.isna(tree_rmse):
            continue

        best_linear = lin_rows.loc[lin_rows["loyo_rmse"].idxmin()]
        linear_rmse = best_linear["loyo_rmse"]

        pct_improvement = ((linear_rmse - tree_rmse) / linear_rmse * 100) if linear_rmse else np.nan
        tree_preferred = bool(pd.notna(pct_improvement) and pct_improvement >= CV_IMPROVEMENT_THRESHOLD_PCT)

        rows.append({
            "crop": CROP, "zone_name": zone,
            "best_linear_model": best_linear["model_type"],
            "linear_loyo_rmse": linear_rmse,
            "best_tree_model": model_type,
            "tree_loyo_rmse": tree_rmse,
            "pct_improvement": pct_improvement,
            "tree_preferred": tree_preferred,
        })

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(paths["comparison"], index=False)
    print(f"  Saved → {paths['comparison']}")
    print(f"\n{comp_df.to_string(index=False)}")

    n_preferred = comp_df["tree_preferred"].sum() if not comp_df.empty else 0
    print(f"\n  Tree model preferred (>= {CV_IMPROVEMENT_THRESHOLD_PCT}% LOYO-RMSE improvement) "
          f"in {n_preferred}/{len(comp_df)} zone-model combinations.")

    return comp_df


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Phase 2C — nonlinear tree-based modeling (RF/GBM)")
    parser.add_argument("--base-dir", default=BASE_DIR)
    args = parser.parse_args()

    paths = build_paths(args.base_dir)

    print("\n" + "=" * 70)
    print("PHASE 2C — NONLINEAR TREE-BASED MODELING (RF / GBM)")
    print("=" * 70)

    fit_df, predictors, zone_tier, loyo_linear = phase1_load(paths)
    tune_state = phase2_3_fit_and_tune(fit_df, predictors, zone_tier, paths)
    fit_state = phase4_final_fit(tune_state, paths, zone_tier)

    screening_df = pd.read_csv(paths["screening"])
    imp_df = phase5_variable_importance(fit_state, paths)
    phase6_partial_dependence(fit_state, imp_df, paths, screening_df)
    comp_df = phase7_comparison(fit_state, loyo_linear, paths)

    section("PHASE 2C COMPLETE")
    print(f"""
  Outputs → {os.path.dirname(paths['hp_search'])}
    rf_gbm_hyperparameter_search.csv
    rf_gbm_model_diagnostics.json
    rf_gbm_variable_importance.csv
    rf_gbm_partial_dependence.csv
    nonlinear_vs_linear_cv_comparison.csv

  Next step -> Phase 2D (EVT / tail-risk analysis on candidate indices),
  then Phase 2E (reconciliation into selected_weather_indices.csv).
""")
    return comp_df


if __name__ == "__main__":
    main()