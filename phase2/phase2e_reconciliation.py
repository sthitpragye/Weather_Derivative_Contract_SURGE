"""
phase2e_reconciliation.py

Implements PHASE 2E — Model Reconciliation & Index Selection.

Consolidates the linear baseline (2B), tree-based non-linear evidence
(2C), and tail-risk profile (2D) into one final weather index per
crop-zone, with a documented rationale and a usable sensitivity
coefficient. This is the last step of the yield-weather relationship
work; its sole output interface to Phase 3 (contract design) is
selected_weather_indices.csv.

Inputs
------
  phase2/output/loyo_cv_results.csv                    (2B)
  phase2/output/regression_coefficients.csv             (2B)
  phase2/output/model_diagnostics.json                  (2B)
  phase2/output/predictor_screening_report.csv          (2A)
  phase2/output/rf_gbm_variable_importance.csv          (2C)
  phase2/output/rf_gbm_partial_dependence.csv           (2C)
  phase2/output/rf_gbm_model_diagnostics.json           (2C)
  phase2/output/nonlinear_vs_linear_cv_comparison.csv   (2C)
  phase2/output/evt_tail_risk_summary.csv               (2D)

Outputs
-------
  phase2/output/selected_weather_indices.csv            (FINAL — sole
                                                          interface to Phase 3)
  phase2/output/index_candidate_shortlist.csv
  phase2/output/functional_form_classification.csv
  phase2/output/model_selection_decision.csv
  phase2/output/index_selection_rationale.csv
  phase2/output/yield_weather_modeling_metadata.json

Usage
-----
  python phase2e_reconciliation.py
  python phase2e_reconciliation.py --base-dir /path/to/SURGE
"""

import argparse
import datetime
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════

BASE_DIR = "/Users/sthitpragye/Desktop/Finance/SURGE"
CROP = "Wheat"
SEASON = "Rabi"
OBSERVATION_WINDOW_DEFAULT = "full"   # Oct-Mar; overridden per-predictor if a
                                       # lagged window was the recommended one

SIGNIFICANCE_ALPHA = 0.05
CV_IMPROVEMENT_THRESHOLD_PCT = 5.0    # must match Phase 2C's materiality rule

# Partial-dependence functional-form classification thresholds
LINEARITY_R2_THRESHOLD = 0.9          # PD curve vs. straight-line fit R^2
THRESHOLD_JUMP_RATIO = 3.0            # local slope jump vs. median slope magnitude


def build_paths(base_dir: str) -> dict:
    p2 = os.path.join(base_dir, "phase2", "output")
    os.makedirs(p2, exist_ok=True)
    return {
        "loyo":         os.path.join(p2, "loyo_cv_results.csv"),
        "coefs":        os.path.join(p2, "regression_coefficients.csv"),
        "lin_diag":     os.path.join(p2, "model_diagnostics.json"),
        "screening":    os.path.join(p2, "predictor_screening_report.csv"),
        "importance":   os.path.join(p2, "rf_gbm_variable_importance.csv"),
        "pdp":          os.path.join(p2, "rf_gbm_partial_dependence.csv"),
        "tree_diag":    os.path.join(p2, "rf_gbm_model_diagnostics.json"),
        "cv_compare":   os.path.join(p2, "nonlinear_vs_linear_cv_comparison.csv"),
        "evt_summary":  os.path.join(p2, "evt_tail_risk_summary.csv"),
        "model_sel_2b": os.path.join(p2, "model_comparison.csv"),
        "final":        os.path.join(p2, "selected_weather_indices.csv"),
        "shortlist":    os.path.join(p2, "index_candidate_shortlist.csv"),
        "func_form":    os.path.join(p2, "functional_form_classification.csv"),
        "model_sel":    os.path.join(p2, "model_selection_decision.csv"),
        "rationale":    os.path.join(p2, "index_selection_rationale.csv"),
        "metadata":     os.path.join(p2, "yield_weather_modeling_metadata.json"),
    }


def section(title: str) -> None:
    bar = "=" * 70
    print(f"\n{bar}\n{title}\n{bar}")


def subsection(title: str) -> None:
    print(f"\n  ── {title}")


def check_input(path: str, label: str) -> None:
    if not os.path.isfile(path):
        print(f"\nERROR: {label} not found at:\n  {path}")
        print("Run phase2a/2b/2c/2d scripts first.")
        sys.exit(1)


# ═══════════════════════════════════════════════════════════════════════
# LOAD ALL INPUTS
# ═══════════════════════════════════════════════════════════════════════

def load_inputs(paths: dict) -> dict:
    section("LOADING INPUTS")

    for key, label in [("loyo", "loyo_cv_results.csv"), ("coefs", "regression_coefficients.csv"),
                        ("lin_diag", "model_diagnostics.json"), ("screening", "predictor_screening_report.csv"),
                        ("importance", "rf_gbm_variable_importance.csv"), ("pdp", "rf_gbm_partial_dependence.csv"),
                        ("tree_diag", "rf_gbm_model_diagnostics.json"), ("cv_compare", "nonlinear_vs_linear_cv_comparison.csv"),
                        ("evt_summary", "evt_tail_risk_summary.csv")]:
        check_input(paths[key], label)

    data = {
        "loyo": pd.read_csv(paths["loyo"]),
        "coefs": pd.read_csv(paths["coefs"]),
        "screening": pd.read_csv(paths["screening"]),
        "importance": pd.read_csv(paths["importance"]),
        "pdp": pd.read_csv(paths["pdp"]),
        "cv_compare": pd.read_csv(paths["cv_compare"]),
        "model_comparison": pd.read_csv(paths["model_sel_2b"]),
        "evt_summary": pd.read_csv(paths["evt_summary"]),
    }
    with open(paths["lin_diag"]) as f:
        data["lin_diag"] = json.load(f)
    with open(paths["tree_diag"]) as f:
        data["tree_diag"] = json.load(f)

    for k, v in data.items():
        if isinstance(v, pd.DataFrame):
            print(f"  {k:12s}: {len(v)} rows")
        else:
            print(f"  {k:12s}: {len(v)} entries")

    return data


# ═══════════════════════════════════════════════════════════════════════
# PHASE 1 — CANDIDATE SHORTLIST PER ZONE
# ═══════════════════════════════════════════════════════════════════════

def phase1_shortlist(data: dict, paths: dict) -> pd.DataFrame:
    section("PHASE 1 — CANDIDATE SHORTLIST PER ZONE")

    rows = []
    coefs, importance, screening = data["coefs"], data["importance"], data["screening"]

    zones = sorted(set(coefs["zone_name"]) | set(importance["zone_name"]))
    zones = [z for z in zones if z not in ("ALL",)]

    for zone in zones:
        # Top linear predictor (significant at p<0.05), from zone_specific model
        # if available, else pooled_ols as a fallback.
        zone_coefs = coefs[(coefs["zone_name"] == zone) & (coefs["model_type"] == "zone_specific")
                          & (coefs["predictor"] != "const")]
        if zone_coefs.empty:
            zone_coefs = coefs[(coefs["zone_name"] == "ALL") & (coefs["model_type"] == "pooled_ols")
                              & (coefs["predictor"] != "const")]
        sig_coefs = zone_coefs[zone_coefs["p_value"] < SIGNIFICANCE_ALPHA]
        top_linear = None
        if not sig_coefs.empty:
            top_linear = sig_coefs.loc[sig_coefs["coefficient"].abs().idxmax(), "predictor"]
            rows.append({"crop": CROP, "zone_name": zone, "predictor": top_linear,
                        "source": "linear", "rank": 1})

        # Top tree predictor by permutation importance (best of RF/GBM for this zone)
        zone_imp = importance[importance["zone_name"] == zone]
        top_tree = None
        if not zone_imp.empty:
            best_row = zone_imp.loc[zone_imp["permutation_importance"].idxmax()]
            top_tree = best_row["predictor"]
            rows.append({"crop": CROP, "zone_name": zone, "predictor": top_tree,
                        "source": "tree", "rank": 1})

        # retain_nonlinear_candidate predictors with a usable EVT tail profile
        nonlin = screening[(screening["zone_name"] == zone)
                          & (screening["screening_flag"] == "retain_nonlinear_candidate")]["predictor"]
        evt_available = set(data["evt_summary"][data["evt_summary"]["zone_name"] == zone]["predictor"])
        for pred in nonlin:
            if pred in evt_available:
                rows.append({"crop": CROP, "zone_name": zone, "predictor": pred,
                            "source": "screening", "rank": 2})

        agree = (top_linear is not None and top_linear == top_tree)
        print(f"  {zone:10s}  linear_top={top_linear}  tree_top={top_tree}  "
              f"{'AGREE -> default candidate' if agree else 'DISAGREE -> both proceed'}")

    shortlist_df = pd.DataFrame(rows).drop_duplicates(subset=["zone_name", "predictor", "source"])
    shortlist_df.to_csv(paths["shortlist"], index=False)
    print(f"\n  Saved → {paths['shortlist']}")
    return shortlist_df


# ═══════════════════════════════════════════════════════════════════════
# PHASE 2 — FUNCTIONAL FORM DECISION
# ═══════════════════════════════════════════════════════════════════════

def _classify_pdp_shape(pdp_curve: pd.DataFrame) -> str:
    """Classify a partial-dependence curve as linear / threshold / nonmonotonic.

    Tree-ensemble PDP curves are inherently piecewise-constant/step-like, so
    raw first-differences can show many small sign flips that are a tree-
    structure artifact, not genuine non-monotonicity. A light moving-average
    smoothing pass is applied first so the classification reflects the
    underlying shape rather than step noise.
    """
    curve = pdp_curve.sort_values("predictor_value")
    x = curve["predictor_value"].values
    y_raw = curve["partial_dependence_value"].values
    if len(x) < 5:
        return "linear"  # not enough grid points to say otherwise; default conservative

    # Light smoothing (centered moving average, window scales with curve length)
    win = max(3, len(y_raw) // 10 | 1)  # odd window, >=3
    if win < len(y_raw):
        kernel = np.ones(win) / win
        y = np.convolve(y_raw, kernel, mode="same")
        # fix edge effects from 'same' mode by re-normalizing edge windows
        for i in range(win // 2):
            y[i] = np.mean(y_raw[:i + win // 2 + 1])
            y[-(i + 1)] = np.mean(y_raw[-(i + win // 2 + 1):])
    else:
        y = y_raw

    # Linear fit R^2 (on smoothed curve)
    coeffs = np.polyfit(x, y, 1)
    y_hat = np.polyval(coeffs, x)
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0

    if r2 >= LINEARITY_R2_THRESHOLD:
        return "linear"

    # Non-monotonicity check on the smoothed curve: require sign changes that
    # each represent a non-trivial swing (>2% of the curve's total range),
    # not noise-level wiggles.
    dy = np.diff(y)
    y_range = y.max() - y.min()
    noise_floor = 0.02 * y_range if y_range > 0 else 0
    meaningful_dy = dy[np.abs(dy) > noise_floor]
    sign_changes = np.sum(np.diff(np.sign(meaningful_dy)) != 0) if len(meaningful_dy) > 1 else 0
    if sign_changes >= 2:
        return "nonmonotonic"

    # Threshold check: local slope jump much larger than median slope elsewhere
    slopes = np.abs(dy)
    if len(slopes) >= 3:
        median_slope = np.median(slopes)
        max_slope = np.max(slopes)
        if median_slope > 0 and max_slope > THRESHOLD_JUMP_RATIO * median_slope:
            return "threshold"

    return "nonmonotonic"  # doesn't fit linear or clean threshold -> flag explicitly


def phase2_functional_form(data: dict, shortlist_df: pd.DataFrame, paths: dict) -> pd.DataFrame:
    section("PHASE 2 — FUNCTIONAL FORM DECISION")

    rows = []
    pdp = data["pdp"]
    combos = shortlist_df[["zone_name", "predictor"]].drop_duplicates()

    for _, r in combos.iterrows():
        zone, pred = r["zone_name"], r["predictor"]
        curve = pdp[(pdp["zone_name"] == zone) & (pdp["predictor"] == pred)]
        if curve.empty:
            rows.append({"crop": CROP, "zone_name": zone, "predictor": pred,
                        "functional_form": "linear",
                        "notes": "No partial-dependence curve available (tree "
                                "model didn't rank this predictor #1 for any "
                                "zone-model) — defaulting to linear per the "
                                "Phase 2B coefficient."})
            continue

        # Average across model types (RF/GBM) if both are present
        avg_curve = curve.groupby("predictor_value", as_index=False)["partial_dependence_value"].mean()
        shape = _classify_pdp_shape(avg_curve)
        rows.append({"crop": CROP, "zone_name": zone, "predictor": pred,
                    "functional_form": shape,
                    "notes": f"Classified from partial dependence curve, "
                            f"{len(avg_curve)} grid points."})
        print(f"  {zone:10s} / {pred:25s}  -> {shape}")

    form_df = pd.DataFrame(rows)
    form_df.to_csv(paths["func_form"], index=False)
    print(f"\n  Saved → {paths['func_form']}")
    return form_df


# ═══════════════════════════════════════════════════════════════════════
# PHASE 3 — MODEL SELECTION (CV-GATED)
# ═══════════════════════════════════════════════════════════════════════

def phase3_model_selection(data: dict, shortlist_df: pd.DataFrame, form_df: pd.DataFrame,
                           paths: dict) -> pd.DataFrame:
    section("PHASE 3 — MODEL SELECTION (CV-GATED)")

    rows = []
    cv_compare = data["cv_compare"]
    coefs = data["coefs"]

    def _has_linear_coefficient(zone: str, predictor: str) -> bool:
        """A predictor is only a valid linear fallback if Phase 2B actually
        fit a coefficient for it (zone_specific or pooled_ols) — tree models
        can use predictors (e.g. seasonal_tmin) that Phase 2B deliberately
        excluded for multicollinearity reasons, and those can never resolve
        to a linear sensitivity coefficient in Phase 4."""
        zone_hit = coefs[(coefs["zone_name"] == zone) & (coefs["model_type"] == "zone_specific")
                        & (coefs["predictor"] == predictor)]
        pooled_hit = coefs[(coefs["zone_name"] == "ALL") & (coefs["model_type"] == "pooled_ols")
                          & (coefs["predictor"] == predictor)]
        return not zone_hit.empty or not pooled_hit.empty

    for zone in shortlist_df["zone_name"].unique():
        zone_candidates = shortlist_df[shortlist_df["zone_name"] == zone]
        linear_top = zone_candidates[zone_candidates["source"] == "linear"]["predictor"]
        tree_top = zone_candidates[zone_candidates["source"] == "tree"]["predictor"]

        default_pred = None
        fallback_note = ""

        if not linear_top.empty and not tree_top.empty and linear_top.iloc[0] == tree_top.iloc[0]:
            default_pred = linear_top.iloc[0]
        elif not linear_top.empty:
            default_pred = linear_top.iloc[0]
        elif not tree_top.empty:
            tree_pred = tree_top.iloc[0]
            # Tree-only candidate: only usable as default_pred if it can
            # ALSO resolve to a linear coefficient, since the CV gate below
            # may reject the tree model and force a fallback to linear.
            if _has_linear_coefficient(zone, tree_pred):
                default_pred = tree_pred
            else:
                # No linear fallback exists for this predictor. Rather than
                # declaring the zone unresolved outright, check whether the
                # tree's partial-dependence shape is one Phase 2E already
                # knows how to handle without a linear coefficient
                # (threshold -> segmented slope; nonmonotonic ->
                # tree_informed flag). If so, use it as a last-resort
                # override, bypassing the CV-improvement gate (there is no
                # linear alternative to gate against here).
                form_row = form_df[(form_df["zone_name"] == zone) & (form_df["predictor"] == tree_pred)]
                tree_func_form = form_row["functional_form"].iloc[0] if not form_row.empty else "linear"

                if tree_func_form in ("threshold", "nonmonotonic"):
                    zone_cv = cv_compare[cv_compare["zone_name"] == zone]
                    cv_improvement = zone_cv["pct_improvement"].max() if not zone_cv.empty else np.nan
                    model_type_used = "segmented" if tree_func_form == "threshold" else "tree_informed"

                    print(f"  {zone:10s}  NO linear coefficient for tree_top={tree_pred!r} "
                          f"(excluded from Phase 2B predictor set), but PDP shape is "
                          f"'{tree_func_form}' -- resolving via {model_type_used} instead "
                          f"of requiring a linear coefficient.")
                    print(f"  {zone:10s}  NOTE: CV gate bypassed for {tree_pred!r} -- no "
                          f"linear coefficient exists to compare against "
                          f"(cv_improvement={cv_improvement} shown for reference only, "
                          f"not used as a gate here).")

                    rows.append({
                        "crop": CROP, "zone_name": zone, "selected_predictor": tree_pred,
                        "model_type_used": model_type_used, "tree_preferred": True,
                        "cv_improvement_pct": cv_improvement,
                        "resolution_note": (f"Segmented slope used because {tree_pred!r} "
                                            f"has no Phase 2B linear coefficient (excluded "
                                            f"for multicollinearity) and its PDP shape is "
                                            f"'{tree_func_form}' -- resolved via "
                                            f"tree-informed segmented slope instead of a "
                                            f"linear coefficient."),
                    })
                    continue
                else:
                    print(f"  {zone:10s}  NO VALID CANDIDATE: tree_top={tree_pred!r} has "
                          f"no linear coefficient available (likely excluded in Phase 2B "
                          f"for multicollinearity), no significant linear_top exists, and "
                          f"functional form ('{tree_func_form}') doesn't qualify for a "
                          f"no-linear-fallback override either.")
                    rows.append({
                        "crop": CROP, "zone_name": zone, "selected_predictor": None,
                        "model_type_used": "unresolved", "tree_preferred": False,
                        "cv_improvement_pct": np.nan,
                        "resolution_note": (f"tree_top={tree_pred!r} excluded from Phase "
                                            f"2B linear predictor set; no significant "
                                            f"linear_top candidate available; functional "
                                            f"form did not qualify for override."),
                    })
                    continue

        if default_pred is None:
            continue

        zone_cv = cv_compare[cv_compare["zone_name"] == zone]
        cv_improvement = zone_cv["pct_improvement"].max() if not zone_cv.empty else np.nan
        tree_preferred = bool(pd.notna(cv_improvement) and cv_improvement >= CV_IMPROVEMENT_THRESHOLD_PCT)

        func_form_row = form_df[(form_df["zone_name"] == zone) & (form_df["predictor"] == default_pred)]
        func_form = func_form_row["functional_form"].iloc[0] if not func_form_row.empty else "linear"

        if tree_preferred and func_form in ("threshold", "nonmonotonic"):
            model_type_used = "segmented" if func_form == "threshold" else "tree_informed"
        else:
            model_type_used = "linear"
            tree_preferred = False

        rows.append({
            "crop": CROP, "zone_name": zone, "selected_predictor": default_pred,
            "model_type_used": model_type_used, "tree_preferred": tree_preferred,
            "cv_improvement_pct": cv_improvement,
        })
        print(f"  {zone:10s}  selected={default_pred:25s}  model_type={model_type_used:10s}  "
              f"tree_preferred={tree_preferred}  cv_improvement={cv_improvement}")

    decision_df = pd.DataFrame(rows)
    decision_df.to_csv(paths["model_sel"], index=False)
    print(f"\n  Saved → {paths['model_sel']}")
    return decision_df


# ═══════════════════════════════════════════════════════════════════════
# PHASE 4 — SENSITIVITY COEFFICIENT ASSIGNMENT
# ═══════════════════════════════════════════════════════════════════════

def _segmented_slope(pdp_curve: pd.DataFrame) -> tuple:
    """Fit a simple two-piece linear model around the largest slope-jump
    point; return (slope beyond threshold, threshold value)."""
    curve = pdp_curve.sort_values("predictor_value")
    x = curve["predictor_value"].values
    y = curve["partial_dependence_value"].values
    if len(x) < 5:
        return np.nan, np.nan

    dy = np.diff(y)
    break_idx = int(np.argmax(np.abs(dy))) + 1
    break_idx = max(2, min(break_idx, len(x) - 2))
    threshold_value = x[break_idx]

    x_post, y_post = x[break_idx:], y[break_idx:]
    if len(x_post) < 2:
        return np.nan, threshold_value
    slope = np.polyfit(x_post, y_post, 1)[0]
    return float(slope), float(threshold_value)


def phase4_sensitivity_coefficients(data: dict, decision_df: pd.DataFrame, form_df: pd.DataFrame,
                                    paths: dict) -> pd.DataFrame:
    section("PHASE 4 — SENSITIVITY COEFFICIENT ASSIGNMENT")

    coefs, lin_diag, pdp = data["coefs"], data["lin_diag"], data["pdp"]
    rows = []

    for _, dec in decision_df.iterrows():

        zone, pred, model_type = dec["zone_name"], dec["selected_predictor"], dec["model_type_used"]

        if model_type == "unresolved" or pd.isna(pred):
            rec = {"crop": CROP, "zone_name": zone, "selected_predictor": None,
                  "functional_form": None, "model_type_used": "unresolved",
                  "cv_improvement_pct": np.nan,
                  "sensitivity_coefficient": np.nan, "standard_error": np.nan,
                  "p_value": np.nan, "direction": None, "adjusted_r2": np.nan,
                  "note": dec.get("resolution_note",
                                 "No resolvable predictor for this zone.")}
            rows.append(rec)
            print(f"  {zone:10s} / {'(unresolved)':25s}  coef=nan  direction=None")
            continue

        func_form_row = form_df[(form_df["zone_name"] == zone) & (form_df["predictor"] == pred)]
        func_form = func_form_row["functional_form"].iloc[0] if not func_form_row.empty else "linear"

        rec = {"crop": CROP, "zone_name": zone, "selected_predictor": pred,
              "functional_form": func_form, "model_type_used": model_type,
              "cv_improvement_pct": dec.get("cv_improvement_pct", np.nan)}

        # Branch on model_type_used (Phase 3's actual decision), not func_form.
        # func_form only matters to CHOOSE the coefficient extraction method
        # when a non-linear model was actually selected.

        if model_type == "linear":
            # Phase 3 chose linear regardless of what the PDP shape looked like
            # (e.g. tree didn't clear the 5% materiality bar). Always pull the
            # Phase 2B regression coefficient here — never the tree PDP slope.
            #
            # Which linear model (zone_specific vs pooled_ols) is gated by
            # Phase 2B's own CV comparison (model_comparison.csv), not by
            # simple availability -- a present-but-worse zone_specific row
            # must not silently win over pooled_ols.
            comp_row = data["model_comparison"][data["model_comparison"]["zone_name"] == zone]
            use_pooled = bool(not comp_row.empty
                            and "zone_specific_preferred" in comp_row.columns
                            and not comp_row["zone_specific_preferred"].iloc[0])

            if use_pooled:
                zone_coefs = coefs[(coefs["zone_name"] == "ALL") & (coefs["model_type"] == "pooled_ols")
                                & (coefs["predictor"] == pred)]
            else:
                zone_coefs = coefs[(coefs["zone_name"] == zone) & (coefs["model_type"] == "zone_specific")
                                & (coefs["predictor"] == pred)]
                if zone_coefs.empty:
                    zone_coefs = coefs[(coefs["zone_name"] == "ALL") & (coefs["model_type"] == "pooled_ols")
                                    & (coefs["predictor"] == pred)]

            if zone_coefs.empty:
                rec.update({"sensitivity_coefficient": np.nan, "standard_error": np.nan,
                        "p_value": np.nan, "direction": None, "adjusted_r2": np.nan,
                        "note": "No matching regression coefficient found."})
            else:
                c = zone_coefs.iloc[0]
                diag_key = f"zone_specific__{zone}" if f"zone_specific__{zone}" in lin_diag else "pooled_ols__ALL"
                adj_r2 = lin_diag.get(diag_key, {}).get("adj_r2", np.nan)

                if use_pooled:
                    fallback_note = (" Zone-specific model did not clear Phase 2B's LOYO-RMSE "
                                    "improvement threshold vs. pooled OLS — pooled coefficient "
                                    "used instead (see model_comparison.csv).")
                else:
                    fallback_note = ""

                # --- NEW: reconcile direction against Phase 2D's EVT-fitted direction ---
                # The regression coefficient's sign and Phase 2D's EVT direction are
                # derived independently. severity_at_1in10/1in20 and the GEV params
                # attached to this index were fit under Phase 2D's direction — so
                # that direction, not the coefficient sign, must be what's used
                # downstream (Phase 3 strike/direction, Phase 4 payout function).
                # A mismatch here does NOT mean the coefficient is wrong; it means
                # the two methods disagree on which tail is damaging, and EVT's
                # judgment is authoritative for anything tail-risk-dependent.
                coef_direction = "high_index_damaging" if c["coefficient"] > 0 else "low_index_damaging"

                evt_row = data["evt_summary"][(data["evt_summary"]["zone_name"] == zone)
                                            & (data["evt_summary"]["predictor"] == pred)]
                if not evt_row.empty:
                    evt_direction = evt_row["direction"].iloc[0]
                    if evt_direction != coef_direction:
                        print(f"  WARNING: {zone}/{pred} direction mismatch — regression "
                            f"coefficient sign implies '{coef_direction}' but Phase 2D's "
                            f"EVT tail profile was fit as '{evt_direction}'. Using the "
                            f"EVT direction (authoritative — matches severity_at_1inN "
                            f"and the GEV parameters attached to this index) rather "
                            f"than the coefficient sign.")
                    direction = evt_direction
                    direction_note = (f" Direction set from Phase 2D EVT profile "
                                    f"('{evt_direction}'); this "
                                    + ("differs from" if evt_direction != coef_direction else "matches")
                                    + f" the raw coefficient sign ('{coef_direction}').")
                else:
                    direction = coef_direction
                    direction_note = (f" No EVT tail profile found for this predictor — "
                                    f"direction inferred from coefficient sign "
                                    f"('{coef_direction}').")

                rec.update({
                    "sensitivity_coefficient": c["coefficient"], "standard_error": c["std_error"],
                    "p_value": c["p_value"],
                    "direction": direction,
                    "adjusted_r2": adj_r2,
                    "note": f"Phase 2B {diag_key} coefficient used directly "
                            f"(model_type_used='linear'; PDP shape was '{func_form}' "
                            f"but tree was not preferred, so the linear coefficient "
                            f"is used regardless of shape)." + fallback_note + direction_note,
                })

        elif model_type == "segmented":
            # Phase 3 explicitly chose the tree-informed segmented slope
            zone_pdp = pdp[(pdp["zone_name"] == zone) & (pdp["predictor"] == pred)]
            avg_curve = zone_pdp.groupby("predictor_value", as_index=False)["partial_dependence_value"].mean()
            slope, threshold_val = _segmented_slope(avg_curve)
            rec.update({"sensitivity_coefficient": slope, "standard_error": np.nan,
                       "p_value": np.nan,
                       "direction": ("high_index_damaging" if pd.notna(slope) and slope > 0
                                    else "low_index_damaging" if pd.notna(slope) else None),
                       "adjusted_r2": np.nan,
                       "threshold_value": threshold_val,
                       "note": f"segmented-regression slope beyond threshold "
                               f"({threshold_val:.3f} on the predictor's raw scale) "
                               f"used as sensitivity_coefficient; threshold recorded "
                               f"as a candidate strike anchor in the threshold_value "
                               f"column (NOT the same quantity as an EVT return level)."})

        elif model_type == "tree_informed":
            # Phase 3 chose tree-informed for a nonmonotonic shape — no single
            # linear coefficient can represent this relationship.
            rec.update({"sensitivity_coefficient": np.nan, "standard_error": np.nan,
                       "p_value": np.nan, "direction": None, "adjusted_r2": np.nan,
                       "note": "nonmonotonic partial dependence — no single linear "
                               "coefficient would represent the true relationship; "
                               "Phase 3 must handle as a special case."})
            
        elif model_type == "unresolved":
            rec.update({"sensitivity_coefficient": np.nan, "standard_error": np.nan,
                       "p_value": np.nan, "direction": None, "adjusted_r2": np.nan,
                       "note": dec.get("resolution_note", "No resolvable predictor for this zone.")})

        else:
            rec.update({"sensitivity_coefficient": np.nan, "standard_error": np.nan,
                       "p_value": np.nan, "direction": None, "adjusted_r2": np.nan,
                       "note": f"Unrecognized model_type_used='{model_type}'."})

        rows.append(rec)
        print(f"  {zone:10s} / {pred:25s}  coef={rec['sensitivity_coefficient']}  "
              f"direction={rec['direction']}")

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════
# PHASE 5 — TAIL RISK ATTACHMENT
# ═══════════════════════════════════════════════════════════════════════

def phase5_attach_tail_risk(coef_df: pd.DataFrame, data: dict) -> pd.DataFrame:
    section("PHASE 5 — TAIL RISK ATTACHMENT")

    evt = data["evt_summary"]
    merged = coef_df.merge(
        evt[["zone_name", "predictor", "severity_at_1in10", "severity_at_1in20",
            "tail_shape", "arch_lm_flag", "zone_n_years", "thin_sample_flag"]],
        # ^ NOTE: "zone_n_districts" must NOT appear in this list —
        # otherwise it collides with the screening-based merge below and
        # both get silently suffixed away (zone_n_districts_x/_y), which
        # then fails the exact-name filter in main()'s final_cols and the
        # column vanishes from the final CSV without any error.
        left_on=["zone_name", "selected_predictor"], right_on=["zone_name", "predictor"],
        how="left"
    ).drop(columns=["predictor"])

    # zone_n_obs AND zone_n_districts come from the screening report — the
    # single source of truth that doesn't depend on a predictor having been
    # successfully selected.
    zone_sizes = data["screening"][["zone_name", "zone_n_districts", "zone_n_obs"]].drop_duplicates()
    merged = merged.merge(zone_sizes, on="zone_name", how="left")

    # Defensive check: fail loudly if a naming collision slipped through,
    # rather than silently dropping a column downstream.
    assert "zone_n_districts" in merged.columns, (
        "zone_n_districts missing after merge — check for a duplicate "
        "column contributed by an earlier merge (e.g. the evt merge above) "
        "causing a silent _x/_y suffix collision."
    )
    assert "zone_n_districts_x" not in merged.columns and "zone_n_districts_y" not in merged.columns, (
        "zone_n_districts was suffixed (_x/_y) due to a merge collision — "
        "remove the duplicate source column before merging."
    )

    n_missing = merged["severity_at_1in10"].isna().sum()
    if n_missing:
        print(f"  NOTE: {n_missing} selected index(es) have no EVT tail profile "
              f"(predictor wasn't in the Phase 2D candidate list) — tail fields left null.")
    print(f"  Attached tail-risk fields for {len(merged) - n_missing}/{len(merged)} selected indices.")

    return merged


# ═══════════════════════════════════════════════════════════════════════
# PHASE 6 — RATIONALE DOCUMENTATION
# ═══════════════════════════════════════════════════════════════════════

def phase6_rationale(final_df: pd.DataFrame, data: dict, screening_zone_sizes: pd.DataFrame,
                     paths: dict) -> pd.DataFrame:
    section("PHASE 6 — RATIONALE DOCUMENTATION")

    rows = []
    for _, r in final_df.iterrows():
        zone, pred = r["zone_name"], r["selected_predictor"]

        if pd.isna(pred) or r.get("model_type_used") == "unresolved":
            rationale = (f"No weather index could be selected for {zone}: "
                        f"{r.get('note', 'no resolvable predictor')}.")
            rows.append({"crop": CROP, "zone_name": zone, "selected_predictor": None,
                        "zone_n_districts": np.nan, "zone_n_obs": np.nan,
                        "thin_sample_flag": None, "hyperparam_tuning": None,
                        "rationale": rationale})
            print(f"  {zone}: {rationale}")
            continue

        zsize = screening_zone_sizes[screening_zone_sizes["zone_name"] == zone]
        n_dist = int(zsize["zone_n_districts"].iloc[0]) if not zsize.empty else r.get("zone_n_districts")
        n_obs = int(zsize["zone_n_obs"].iloc[0]) if not zsize.empty else np.nan
        thin_flag = bool(r.get("thin_sample_flag", False))

        tree_diag = data["tree_diag"]
        tuning_key = next((k for k in tree_diag if k.startswith(f"{zone}__")), None)
        hyperparam_tuning = tree_diag.get(tuning_key, {}).get("hyperparam_tuning", "not_applicable")

        screen_row = data["screening"][(data["screening"]["zone_name"] == zone)
                                       & (data["screening"]["predictor"] == pred)]
        screen_flag = screen_row["screening_flag"].iloc[0] if not screen_row.empty else "unknown"

        sig_note = (f"significant at p={r['p_value']:.4f}" if pd.notna(r.get("p_value"))
                   else "significance not applicable (nonmonotonic/threshold case)")

        if r.get("model_type_used") in ("segmented", "tree_informed"):
            cv_note = (f"tree model preferred, {r.get('cv_improvement_pct', np.nan):.1f}% "
                      f"LOYO-RMSE improvement (hyperparam_tuning={hyperparam_tuning})")
        else:
            shape = r.get("functional_form")
            cv_note = (f"linear model retained — tree improvement "
                    f"({r.get('cv_improvement_pct', np.nan):.1f}%) was below the "
                    f"{CV_IMPROVEMENT_THRESHOLD_PCT}% materiality threshold"
                    + (f", despite PDP shape being classified '{shape}'" if shape != "linear" else ""))

        rationale = (
            f"Selected {pred} for {zone} on {n_obs} district-year observations "
            f"across {n_dist} districts; screening flag='{screen_flag}'; {sig_note}; "
            f"{cv_note}; functional form classified as "
            f"'{r.get('functional_form')}'; EVT return levels "
            f"{'carry thin_sample_flag=True' if thin_flag else 'are based on a non-thin sample'}."
        )

        rows.append({
            "crop": CROP, "zone_name": zone, "selected_predictor": pred,
            "zone_n_districts": n_dist, "zone_n_obs": n_obs,
            "thin_sample_flag": thin_flag, "hyperparam_tuning": hyperparam_tuning,
            "rationale": rationale,
        })
        print(f"  {zone}: {rationale}")

    rationale_df = pd.DataFrame(rows)
    rationale_df.to_csv(paths["rationale"], index=False)
    print(f"\n  Saved → {paths['rationale']}")
    return rationale_df


# ═══════════════════════════════════════════════════════════════════════
# PHASE 7 — FINAL VALIDATION
# ═══════════════════════════════════════════════════════════════════════

def phase7_validation(final_df: pd.DataFrame, shortlist_df: pd.DataFrame) -> bool:
    section("PHASE 7 — FINAL VALIDATION")
    all_passed = True

    def ok(msg):
        print(f"  ✓ {msg}")

    def bad(msg):
        nonlocal all_passed
        print(f"  ✗ {msg}")
        all_passed = False

    shortlisted_zones = set(shortlist_df["zone_name"].unique())
    decided_zones = set(final_df["zone_name"].unique())
    missing_zones = shortlisted_zones - decided_zones
    ok("Every zone with a Phase 1 candidate has a final decision.") if not missing_zones else \
        bad(f"Zones with a candidate but no final decision: {missing_zones}")

    linear_threshold_rows = final_df[
        final_df["functional_form"].isin(["linear", "threshold"])
        & (final_df.get("model_type", final_df.get("model_type_used")) != "unresolved")
    ]
    null_coef = linear_threshold_rows["sensitivity_coefficient"].isna().sum()
    ok("Every linear/threshold case has a non-null sensitivity_coefficient.") if null_coef == 0 else \
        bad(f"{null_coef} linear/threshold row(s) have a null sensitivity_coefficient.")

    valid_directions = {"low_index_damaging", "high_index_damaging", None}
    bad_directions = final_df[~final_df["direction"].isin(valid_directions)]
    ok("Every direction is a valid value or explicitly null.") if bad_directions.empty else \
        bad(f"{len(bad_directions)} row(s) with invalid direction values.")

    dup = final_df.duplicated(subset=["crop", "zone_name"]).sum()
    ok("No duplicate crop-zone entries.") if dup == 0 else bad(f"{dup} duplicate crop-zone rows.")

    return all_passed


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Phase 2E — model reconciliation & index selection")
    parser.add_argument("--base-dir", default=BASE_DIR)
    args = parser.parse_args()

    paths = build_paths(args.base_dir)

    print("\n" + "=" * 70)
    print("PHASE 2E — MODEL RECONCILIATION & INDEX SELECTION")
    print("=" * 70)

    data = load_inputs(paths)

    shortlist_df = phase1_shortlist(data, paths)
    form_df = phase2_functional_form(data, shortlist_df, paths)
    decision_df = phase3_model_selection(data, shortlist_df, form_df, paths)
    coef_df = phase4_sensitivity_coefficients(data, decision_df, form_df, paths)
    final_df = phase5_attach_tail_risk(coef_df, data)

    screening_zone_sizes = data["screening"][["zone_name", "zone_n_districts", "zone_n_obs"]].drop_duplicates()
    rationale_df = phase6_rationale(final_df, data, screening_zone_sizes, paths)

    final_df = final_df.merge(
        rationale_df[["zone_name", "selected_predictor", "hyperparam_tuning"]],
        on=["zone_name", "selected_predictor"], how="left"
    )
    final_df["season"] = SEASON
    final_df["observation_window"] = OBSERVATION_WINDOW_DEFAULT

    final_df = final_df.rename(columns={"selected_predictor": "selected_index"})
    final_cols = ["crop", "zone_name", "season", "selected_index", "direction",
                 "observation_window", "sensitivity_coefficient", "standard_error",
                 "p_value", "model_type_used", "adjusted_r2", "functional_form",
                 "threshold_value",
                 "severity_at_1in10", "severity_at_1in20", "tail_shape", "arch_lm_flag",
                 "zone_n_districts", "zone_n_obs", "thin_sample_flag", "hyperparam_tuning"]
    final_cols = [c for c in final_cols if c in final_df.columns]
    final_df = final_df.rename(columns={"model_type_used": "model_type"})
    final_cols = ["model_type" if c == "model_type_used" else c for c in final_cols]
    final_df = final_df[final_cols]

    passed = phase7_validation(
        final_df.rename(columns={"selected_index": "selected_predictor"}), shortlist_df
    )

    final_df.to_csv(paths["final"], index=False)
    print(f"\n  Saved FINAL OUTPUT → {paths['final']}")

    meta = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "crop": CROP,
        "n_zones_selected": int(final_df["zone_name"].nunique()),
        "functional_form_counts": final_df["functional_form"].value_counts().to_dict(),
        "cv_improvement_threshold_pct": CV_IMPROVEMENT_THRESHOLD_PCT,
        "validation_passed": passed,
    }
    with open(paths["metadata"], "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"  Saved → {paths['metadata']}")

    section("PHASE 2E COMPLETE — END OF YIELD-WEATHER RELATIONSHIP WORK (PHASE 2)")
    print(f"""
  FINAL OUTPUT: {paths['final']}
  {final_df.to_string(index=False)}

  Contract design, pricing, and backtesting (Phase 3) consume
  selected_weather_indices.csv as their sole input from this body of work.
""")
    return final_df


if __name__ == "__main__":
    main()



# """
# phase2e_reconciliation.py

# Implements PHASE 2E — Model Reconciliation & Index Selection.

# Consolidates the linear baseline (2B), tree-based non-linear evidence
# (2C), and tail-risk profile (2D) into one final weather index per
# crop-zone, with a documented rationale and a usable sensitivity
# coefficient. This is the last step of the yield-weather relationship
# work; its sole output interface to Phase 3 (contract design) is
# selected_weather_indices.csv.

# Inputs
# ------
#   phase2/output/loyo_cv_results.csv                    (2B)
#   phase2/output/regression_coefficients.csv             (2B)
#   phase2/output/model_diagnostics.json                  (2B)
#   phase2/output/predictor_screening_report.csv          (2A)
#   phase2/output/rf_gbm_variable_importance.csv          (2C)
#   phase2/output/rf_gbm_partial_dependence.csv           (2C)
#   phase2/output/rf_gbm_model_diagnostics.json           (2C)
#   phase2/output/nonlinear_vs_linear_cv_comparison.csv   (2C)
#   phase2/output/evt_tail_risk_summary.csv               (2D)

# Outputs
# -------
#   phase2/output/selected_weather_indices.csv            (FINAL — sole
#                                                           interface to Phase 3)
#   phase2/output/index_candidate_shortlist.csv
#   phase2/output/functional_form_classification.csv
#   phase2/output/model_selection_decision.csv
#   phase2/output/index_selection_rationale.csv
#   phase2/output/yield_weather_modeling_metadata.json

# Usage
# -----
#   python phase2e_reconciliation.py
#   python phase2e_reconciliation.py --base-dir /path/to/SURGE
# """

# import argparse
# import datetime
# import json
# import os
# import sys
# import warnings

# import numpy as np
# import pandas as pd

# warnings.filterwarnings("ignore")

# # ═══════════════════════════════════════════════════════════════════════
# # CONFIG
# # ═══════════════════════════════════════════════════════════════════════

# BASE_DIR = "/Users/sthitpragye/Desktop/Finance/SURGE"
# CROP = "Wheat"
# SEASON = "Rabi"
# OBSERVATION_WINDOW_DEFAULT = "full"   # Oct-Mar; overridden per-predictor if a
#                                        # lagged window was the recommended one

# SIGNIFICANCE_ALPHA = 0.05
# CV_IMPROVEMENT_THRESHOLD_PCT = 5.0    # must match Phase 2C's materiality rule

# # Partial-dependence functional-form classification thresholds
# LINEARITY_R2_THRESHOLD = 0.9          # PD curve vs. straight-line fit R^2
# THRESHOLD_JUMP_RATIO = 3.0            # local slope jump vs. median slope magnitude


# def build_paths(base_dir: str) -> dict:
#     p2 = os.path.join(base_dir, "phase2", "output")
#     os.makedirs(p2, exist_ok=True)
#     return {
#         "loyo":         os.path.join(p2, "loyo_cv_results.csv"),
#         "coefs":        os.path.join(p2, "regression_coefficients.csv"),
#         "lin_diag":     os.path.join(p2, "model_diagnostics.json"),
#         "screening":    os.path.join(p2, "predictor_screening_report.csv"),
#         "importance":   os.path.join(p2, "rf_gbm_variable_importance.csv"),
#         "pdp":          os.path.join(p2, "rf_gbm_partial_dependence.csv"),
#         "tree_diag":    os.path.join(p2, "rf_gbm_model_diagnostics.json"),
#         "cv_compare":   os.path.join(p2, "nonlinear_vs_linear_cv_comparison.csv"),
#         "evt_summary":  os.path.join(p2, "evt_tail_risk_summary.csv"),
#         "model_sel_2b": os.path.join(p2, "model_comparison.csv"),
#         "final":        os.path.join(p2, "selected_weather_indices.csv"),
#         "shortlist":    os.path.join(p2, "index_candidate_shortlist.csv"),
#         "func_form":    os.path.join(p2, "functional_form_classification.csv"),
#         "model_sel":    os.path.join(p2, "model_selection_decision.csv"),
#         "rationale":    os.path.join(p2, "index_selection_rationale.csv"),
#         "metadata":     os.path.join(p2, "yield_weather_modeling_metadata.json"),
#     }


# def section(title: str) -> None:
#     bar = "=" * 70
#     print(f"\n{bar}\n{title}\n{bar}")


# def subsection(title: str) -> None:
#     print(f"\n  ── {title}")


# def check_input(path: str, label: str) -> None:
#     if not os.path.isfile(path):
#         print(f"\nERROR: {label} not found at:\n  {path}")
#         print("Run phase2a/2b/2c/2d scripts first.")
#         sys.exit(1)


# # ═══════════════════════════════════════════════════════════════════════
# # LOAD ALL INPUTS
# # ═══════════════════════════════════════════════════════════════════════

# def load_inputs(paths: dict) -> dict:
#     section("LOADING INPUTS")

#     for key, label in [("loyo", "loyo_cv_results.csv"), ("coefs", "regression_coefficients.csv"),
#                         ("lin_diag", "model_diagnostics.json"), ("screening", "predictor_screening_report.csv"),
#                         ("importance", "rf_gbm_variable_importance.csv"), ("pdp", "rf_gbm_partial_dependence.csv"),
#                         ("tree_diag", "rf_gbm_model_diagnostics.json"), ("cv_compare", "nonlinear_vs_linear_cv_comparison.csv"),
#                         ("evt_summary", "evt_tail_risk_summary.csv")]:
#         check_input(paths[key], label)

#     data = {
#         "loyo": pd.read_csv(paths["loyo"]),
#         "coefs": pd.read_csv(paths["coefs"]),
#         "screening": pd.read_csv(paths["screening"]),
#         "importance": pd.read_csv(paths["importance"]),
#         "pdp": pd.read_csv(paths["pdp"]),
#         "cv_compare": pd.read_csv(paths["cv_compare"]),
#         "model_comparison": pd.read_csv(paths["model_sel_2b"]),
#         "evt_summary": pd.read_csv(paths["evt_summary"]),
#     }
#     with open(paths["lin_diag"]) as f:
#         data["lin_diag"] = json.load(f)
#     with open(paths["tree_diag"]) as f:
#         data["tree_diag"] = json.load(f)

#     for k, v in data.items():
#         if isinstance(v, pd.DataFrame):
#             print(f"  {k:12s}: {len(v)} rows")
#         else:
#             print(f"  {k:12s}: {len(v)} entries")

#     return data


# # ═══════════════════════════════════════════════════════════════════════
# # PHASE 1 — CANDIDATE SHORTLIST PER ZONE
# # ═══════════════════════════════════════════════════════════════════════

# def phase1_shortlist(data: dict, paths: dict) -> pd.DataFrame:
#     section("PHASE 1 — CANDIDATE SHORTLIST PER ZONE")

#     rows = []
#     coefs, importance, screening = data["coefs"], data["importance"], data["screening"]

#     zones = sorted(set(coefs["zone_name"]) | set(importance["zone_name"]))
#     zones = [z for z in zones if z not in ("ALL",)]

#     for zone in zones:
#         # Top linear predictor (significant at p<0.05), from zone_specific model
#         # if available, else pooled_ols as a fallback.
#         zone_coefs = coefs[(coefs["zone_name"] == zone) & (coefs["model_type"] == "zone_specific")
#                           & (coefs["predictor"] != "const")]
#         if zone_coefs.empty:
#             zone_coefs = coefs[(coefs["zone_name"] == "ALL") & (coefs["model_type"] == "pooled_ols")
#                               & (coefs["predictor"] != "const")]
#         sig_coefs = zone_coefs[zone_coefs["p_value"] < SIGNIFICANCE_ALPHA]
#         top_linear = None
#         if not sig_coefs.empty:
#             top_linear = sig_coefs.loc[sig_coefs["coefficient"].abs().idxmax(), "predictor"]
#             rows.append({"crop": CROP, "zone_name": zone, "predictor": top_linear,
#                         "source": "linear", "rank": 1})

#         # Top tree predictor by permutation importance (best of RF/GBM for this zone)
#         zone_imp = importance[importance["zone_name"] == zone]
#         top_tree = None
#         if not zone_imp.empty:
#             best_row = zone_imp.loc[zone_imp["permutation_importance"].idxmax()]
#             top_tree = best_row["predictor"]
#             rows.append({"crop": CROP, "zone_name": zone, "predictor": top_tree,
#                         "source": "tree", "rank": 1})

#         # retain_nonlinear_candidate predictors with a usable EVT tail profile
#         nonlin = screening[(screening["zone_name"] == zone)
#                           & (screening["screening_flag"] == "retain_nonlinear_candidate")]["predictor"]
#         evt_available = set(data["evt_summary"][data["evt_summary"]["zone_name"] == zone]["predictor"])
#         for pred in nonlin:
#             if pred in evt_available:
#                 rows.append({"crop": CROP, "zone_name": zone, "predictor": pred,
#                             "source": "screening", "rank": 2})

#         agree = (top_linear is not None and top_linear == top_tree)
#         print(f"  {zone:10s}  linear_top={top_linear}  tree_top={top_tree}  "
#               f"{'AGREE -> default candidate' if agree else 'DISAGREE -> both proceed'}")

#     shortlist_df = pd.DataFrame(rows).drop_duplicates(subset=["zone_name", "predictor", "source"])
#     shortlist_df.to_csv(paths["shortlist"], index=False)
#     print(f"\n  Saved → {paths['shortlist']}")
#     return shortlist_df


# # ═══════════════════════════════════════════════════════════════════════
# # PHASE 2 — FUNCTIONAL FORM DECISION
# # ═══════════════════════════════════════════════════════════════════════

# def _classify_pdp_shape(pdp_curve: pd.DataFrame) -> str:
#     """Classify a partial-dependence curve as linear / threshold / nonmonotonic.

#     Tree-ensemble PDP curves are inherently piecewise-constant/step-like, so
#     raw first-differences can show many small sign flips that are a tree-
#     structure artifact, not genuine non-monotonicity. A light moving-average
#     smoothing pass is applied first so the classification reflects the
#     underlying shape rather than step noise.
#     """
#     curve = pdp_curve.sort_values("predictor_value")
#     x = curve["predictor_value"].values
#     y_raw = curve["partial_dependence_value"].values
#     if len(x) < 5:
#         return "linear"  # not enough grid points to say otherwise; default conservative

#     # Light smoothing (centered moving average, window scales with curve length)
#     win = max(3, len(y_raw) // 10 | 1)  # odd window, >=3
#     if win < len(y_raw):
#         kernel = np.ones(win) / win
#         y = np.convolve(y_raw, kernel, mode="same")
#         # fix edge effects from 'same' mode by re-normalizing edge windows
#         for i in range(win // 2):
#             y[i] = np.mean(y_raw[:i + win // 2 + 1])
#             y[-(i + 1)] = np.mean(y_raw[-(i + win // 2 + 1):])
#     else:
#         y = y_raw

#     # Linear fit R^2 (on smoothed curve)
#     coeffs = np.polyfit(x, y, 1)
#     y_hat = np.polyval(coeffs, x)
#     ss_res = np.sum((y - y_hat) ** 2)
#     ss_tot = np.sum((y - y.mean()) ** 2)
#     r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0

#     if r2 >= LINEARITY_R2_THRESHOLD:
#         return "linear"

#     # Non-monotonicity check on the smoothed curve: require sign changes that
#     # each represent a non-trivial swing (>2% of the curve's total range),
#     # not noise-level wiggles.
#     dy = np.diff(y)
#     y_range = y.max() - y.min()
#     noise_floor = 0.02 * y_range if y_range > 0 else 0
#     meaningful_dy = dy[np.abs(dy) > noise_floor]
#     sign_changes = np.sum(np.diff(np.sign(meaningful_dy)) != 0) if len(meaningful_dy) > 1 else 0
#     if sign_changes >= 2:
#         return "nonmonotonic"

#     # Threshold check: local slope jump much larger than median slope elsewhere
#     slopes = np.abs(dy)
#     if len(slopes) >= 3:
#         median_slope = np.median(slopes)
#         max_slope = np.max(slopes)
#         if median_slope > 0 and max_slope > THRESHOLD_JUMP_RATIO * median_slope:
#             return "threshold"

#     return "nonmonotonic"  # doesn't fit linear or clean threshold -> flag explicitly


# def phase2_functional_form(data: dict, shortlist_df: pd.DataFrame, paths: dict) -> pd.DataFrame:
#     section("PHASE 2 — FUNCTIONAL FORM DECISION")

#     rows = []
#     pdp = data["pdp"]
#     combos = shortlist_df[["zone_name", "predictor"]].drop_duplicates()

#     for _, r in combos.iterrows():
#         zone, pred = r["zone_name"], r["predictor"]
#         curve = pdp[(pdp["zone_name"] == zone) & (pdp["predictor"] == pred)]
#         if curve.empty:
#             rows.append({"crop": CROP, "zone_name": zone, "predictor": pred,
#                         "functional_form": "linear",
#                         "notes": "No partial-dependence curve available (tree "
#                                 "model didn't rank this predictor #1 for any "
#                                 "zone-model) — defaulting to linear per the "
#                                 "Phase 2B coefficient."})
#             continue

#         # Average across model types (RF/GBM) if both are present
#         avg_curve = curve.groupby("predictor_value", as_index=False)["partial_dependence_value"].mean()
#         shape = _classify_pdp_shape(avg_curve)
#         rows.append({"crop": CROP, "zone_name": zone, "predictor": pred,
#                     "functional_form": shape,
#                     "notes": f"Classified from partial dependence curve, "
#                             f"{len(avg_curve)} grid points."})
#         print(f"  {zone:10s} / {pred:25s}  -> {shape}")

#     form_df = pd.DataFrame(rows)
#     form_df.to_csv(paths["func_form"], index=False)
#     print(f"\n  Saved → {paths['func_form']}")
#     return form_df


# # ═══════════════════════════════════════════════════════════════════════
# # PHASE 3 — MODEL SELECTION (CV-GATED)
# # ═══════════════════════════════════════════════════════════════════════

# def phase3_model_selection(data: dict, shortlist_df: pd.DataFrame, form_df: pd.DataFrame,
#                            paths: dict) -> pd.DataFrame:
#     section("PHASE 3 — MODEL SELECTION (CV-GATED)")

#     rows = []
#     cv_compare = data["cv_compare"]
#     coefs = data["coefs"]

#     def _has_linear_coefficient(zone: str, predictor: str) -> bool:
#         zone_hit = coefs[(coefs["zone_name"] == zone) & (coefs["model_type"] == "zone_specific")
#                         & (coefs["predictor"] == predictor)]
#         pooled_hit = coefs[(coefs["zone_name"] == "ALL") & (coefs["model_type"] == "pooled_ols")
#                           & (coefs["predictor"] == predictor)]
#         return not zone_hit.empty or not pooled_hit.empty

#     for zone in shortlist_df["zone_name"].unique():
#         zone_candidates = shortlist_df[shortlist_df["zone_name"] == zone]
#         linear_top = zone_candidates[zone_candidates["source"] == "linear"]["predictor"]
#         tree_top = zone_candidates[zone_candidates["source"] == "tree"]["predictor"]

#         default_pred = None
#         forced_segmented = False   # NEW: tracks the no-linear-coefficient escape hatch

#         if not linear_top.empty and not tree_top.empty and linear_top.iloc[0] == tree_top.iloc[0]:
#             default_pred = linear_top.iloc[0]
#         elif not linear_top.empty:
#             default_pred = linear_top.iloc[0]
#         elif not tree_top.empty:
#             if _has_linear_coefficient(zone, tree_top.iloc[0]):
#                 default_pred = tree_top.iloc[0]
#             else:
#                 # No linear coefficient exists for this predictor anywhere
#                 # (e.g. excluded from Phase 2B's predictor set for
#                 # multicollinearity, as with seasonal_tmin vs seasonal_tmean).
#                 # Before giving up, check whether its PDP shape is a clean
#                 # 'threshold' form -- if so, this is exactly the case the
#                 # segmented-slope machinery (_segmented_slope, used in
#                 # Phase 4) was built for, and we can resolve via that path
#                 # WITHOUT requiring a Phase 2B linear coefficient at all.
#                 candidate = tree_top.iloc[0]
#                 func_form_row = form_df[(form_df["zone_name"] == zone)
#                                         & (form_df["predictor"] == candidate)]
#                 func_form = func_form_row["functional_form"].iloc[0] if not func_form_row.empty else None

#                 if func_form == "threshold":
#                     default_pred = candidate
#                     forced_segmented = True
#                     print(f"  {zone:10s}  NO linear coefficient for tree_top={candidate!r} "
#                           f"(excluded from Phase 2B predictor set), but PDP shape is "
#                           f"'threshold' -- resolving via segmented slope instead of "
#                           f"requiring a linear coefficient.")
#                 else:
#                     print(f"  {zone:10s}  NO VALID CANDIDATE: tree_top={candidate!r} has no "
#                           f"linear coefficient available and PDP shape "
#                           f"({func_form!r}) is not 'threshold', so the segmented-slope "
#                           f"escape hatch does not apply either.")
#                     rows.append({
#                         "crop": CROP, "zone_name": zone, "selected_predictor": None,
#                         "model_type_used": "unresolved", "tree_preferred": False,
#                         "cv_improvement_pct": np.nan,
#                         "resolution_note": (f"tree_top={candidate!r} excluded from Phase 2B "
#                                             f"linear predictor set; PDP shape "
#                                             f"'{func_form}' does not qualify for the "
#                                             f"segmented-slope fallback; no significant "
#                                             f"linear_top candidate available either."),
#                     })
#                     continue

#         if default_pred is None:
#             continue

#         zone_cv = cv_compare[cv_compare["zone_name"] == zone]
#         cv_improvement = zone_cv["pct_improvement"].max() if not zone_cv.empty else np.nan
#         tree_preferred = bool(pd.notna(cv_improvement) and cv_improvement >= CV_IMPROVEMENT_THRESHOLD_PCT)

#         func_form_row = form_df[(form_df["zone_name"] == zone) & (form_df["predictor"] == default_pred)]
#         func_form = func_form_row["functional_form"].iloc[0] if not func_form_row.empty else "linear"

#         if forced_segmented:
#             # This predictor has no linear coefficient by construction, so
#             # the normal tree_preferred CV gate doesn't apply -- there is no
#             # linear alternative to fall back to. Route straight to
#             # 'segmented' regardless of cv_improvement, but record the CV
#             # number for transparency in the rationale.
#             model_type_used = "segmented"
#             print(f"  {zone:10s}  NOTE: CV gate bypassed for {default_pred!r} -- no linear "
#                   f"coefficient exists to compare against (cv_improvement={cv_improvement} "
#                   f"shown for reference only, not used as a gate here).")
#         elif tree_preferred and func_form in ("threshold", "nonmonotonic"):
#             model_type_used = "segmented" if func_form == "threshold" else "tree_informed"
#         else:
#             model_type_used = "linear"
#             tree_preferred = False

#         rows.append({
#             "crop": CROP, "zone_name": zone, "selected_predictor": default_pred,
#             "model_type_used": model_type_used, "tree_preferred": tree_preferred,
#             "cv_improvement_pct": cv_improvement,
#             "resolution_note": (f"Segmented slope used because {default_pred!r} has no "
#                                 f"Phase 2B linear coefficient (excluded for multicollinearity) "
#                                 f"and its PDP shape is 'threshold' -- resolved via tree-informed "
#                                 f"segmented slope instead of a linear coefficient."
#                                 if forced_segmented else None),
#         })
#         print(f"  {zone:10s}  selected={default_pred:25s}  model_type={model_type_used:10s}  "
#               f"tree_preferred={tree_preferred}  cv_improvement={cv_improvement}")

#     decision_df = pd.DataFrame(rows)
#     decision_df.to_csv(paths["model_sel"], index=False)
#     print(f"\n  Saved → {paths['model_sel']}")
#     return decision_df

# # ═══════════════════════════════════════════════════════════════════════
# # PHASE 4 — SENSITIVITY COEFFICIENT ASSIGNMENT
# # ═══════════════════════════════════════════════════════════════════════

# def _segmented_slope(pdp_curve: pd.DataFrame) -> tuple:
#     """Fit a simple two-piece linear model around the largest slope-jump
#     point; return (slope beyond threshold, threshold value)."""
#     curve = pdp_curve.sort_values("predictor_value")
#     x = curve["predictor_value"].values
#     y = curve["partial_dependence_value"].values
#     if len(x) < 5:
#         return np.nan, np.nan

#     dy = np.diff(y)
#     break_idx = int(np.argmax(np.abs(dy))) + 1
#     break_idx = max(2, min(break_idx, len(x) - 2))
#     threshold_value = x[break_idx]

#     x_post, y_post = x[break_idx:], y[break_idx:]
#     if len(x_post) < 2:
#         return np.nan, threshold_value
#     slope = np.polyfit(x_post, y_post, 1)[0]
#     return float(slope), float(threshold_value)


# def phase4_sensitivity_coefficients(data: dict, decision_df: pd.DataFrame, form_df: pd.DataFrame,
#                                     paths: dict) -> pd.DataFrame:
#     section("PHASE 4 — SENSITIVITY COEFFICIENT ASSIGNMENT")

#     coefs, lin_diag, pdp = data["coefs"], data["lin_diag"], data["pdp"]
#     rows = []

#     for _, dec in decision_df.iterrows():

#         zone, pred, model_type = dec["zone_name"], dec["selected_predictor"], dec["model_type_used"]

#         if model_type == "unresolved" or pd.isna(pred):
#             rec = {"crop": CROP, "zone_name": zone, "selected_predictor": None,
#                   "functional_form": None, "model_type_used": "unresolved",
#                   "cv_improvement_pct": np.nan,
#                   "sensitivity_coefficient": np.nan, "standard_error": np.nan,
#                   "p_value": np.nan, "direction": None, "adjusted_r2": np.nan,
#                   "note": dec.get("resolution_note",
#                                  "No resolvable predictor for this zone.")}
#             rows.append(rec)
#             print(f"  {zone:10s} / {'(unresolved)':25s}  coef=nan  direction=None")
#             continue

#         func_form_row = form_df[(form_df["zone_name"] == zone) & (form_df["predictor"] == pred)]
#         func_form = func_form_row["functional_form"].iloc[0] if not func_form_row.empty else "linear"

#         rec = {"crop": CROP, "zone_name": zone, "selected_predictor": pred,
#               "functional_form": func_form, "model_type_used": model_type,
#               "cv_improvement_pct": dec.get("cv_improvement_pct", np.nan)}
#         rec["resolution_note"] = dec.get("resolution_note")

#         # Branch on model_type_used (Phase 3's actual decision), not func_form.
#         # func_form only matters to CHOOSE the coefficient extraction method
#         # when a non-linear model was actually selected.

#         if model_type == "linear":
#             # Phase 3 chose linear regardless of what the PDP shape looked like
#             # (e.g. tree didn't clear the 5% materiality bar). Always pull the
#             # Phase 2B regression coefficient here — never the tree PDP slope.
#             #
#             # Which linear model (zone_specific vs pooled_ols) is gated by
#             # Phase 2B's own CV comparison (model_comparison.csv), not by
#             # simple availability -- a present-but-worse zone_specific row
#             # must not silently win over pooled_ols.
#             comp_row = data["model_comparison"][data["model_comparison"]["zone_name"] == zone]
#             use_pooled = bool(not comp_row.empty
#                               and "zone_specific_preferred" in comp_row.columns
#                               and not comp_row["zone_specific_preferred"].iloc[0])

#             if use_pooled:
#                 zone_coefs = coefs[(coefs["zone_name"] == "ALL") & (coefs["model_type"] == "pooled_ols")
#                                   & (coefs["predictor"] == pred)]
#             else:
#                 zone_coefs = coefs[(coefs["zone_name"] == zone) & (coefs["model_type"] == "zone_specific")
#                                   & (coefs["predictor"] == pred)]
#                 if zone_coefs.empty:
#                     zone_coefs = coefs[(coefs["zone_name"] == "ALL") & (coefs["model_type"] == "pooled_ols")
#                                       & (coefs["predictor"] == pred)]

#             if zone_coefs.empty:
#                 rec.update({"sensitivity_coefficient": np.nan, "standard_error": np.nan,
#                            "p_value": np.nan, "direction": None, "adjusted_r2": np.nan,
#                            "note": "No matching regression coefficient found."})
#             else:
#                 c = zone_coefs.iloc[0]
#                 diag_key = f"zone_specific__{zone}" if f"zone_specific__{zone}" in lin_diag else "pooled_ols__ALL"
#                 adj_r2 = lin_diag.get(diag_key, {}).get("adj_r2", np.nan)

#                 if use_pooled:
#                     fallback_note = (" Zone-specific model did not clear Phase 2B's LOYO-RMSE "
#                                       "improvement threshold vs. pooled OLS — pooled coefficient "
#                                       "used instead (see model_comparison.csv).")
#                 else:
#                     fallback_note = ""

#                 rec.update({
#                     "sensitivity_coefficient": c["coefficient"], "standard_error": c["std_error"],
#                     "p_value": c["p_value"],
#                     "direction": ("high_index_damaging" if c["coefficient"] > 0
#                                  else "low_index_damaging"),
#                     "adjusted_r2": adj_r2,
#                     "note": f"Phase 2B {diag_key} coefficient used directly "
#                             f"(model_type_used='linear'; PDP shape was '{func_form}' "
#                             f"but tree was not preferred, so the linear coefficient "
#                             f"is used regardless of shape)." + fallback_note,
#                 })

#         elif model_type == "segmented":
#             # Phase 3 explicitly chose the tree-informed segmented slope
#             zone_pdp = pdp[(pdp["zone_name"] == zone) & (pdp["predictor"] == pred)]
#             avg_curve = zone_pdp.groupby("predictor_value", as_index=False)["partial_dependence_value"].mean()
#             slope, threshold_val = _segmented_slope(avg_curve)
#             rec.update({"sensitivity_coefficient": slope, "standard_error": np.nan,
#                        "p_value": np.nan,
#                        "direction": ("high_index_damaging" if pd.notna(slope) and slope > 0
#                                     else "low_index_damaging" if pd.notna(slope) else None),
#                        "adjusted_r2": np.nan,
#                        "note": f"segmented-regression slope beyond threshold "
#                                f"({threshold_val:.3f} on the predictor's raw scale) "
#                                f"used as sensitivity_coefficient; threshold recorded "
#                                f"as a candidate strike anchor."})

#         elif model_type == "tree_informed":
#             # Phase 3 chose tree-informed for a nonmonotonic shape — no single
#             # linear coefficient can represent this relationship.
#             rec.update({"sensitivity_coefficient": np.nan, "standard_error": np.nan,
#                        "p_value": np.nan, "direction": None, "adjusted_r2": np.nan,
#                        "note": "nonmonotonic partial dependence — no single linear "
#                                "coefficient would represent the true relationship; "
#                                "Phase 3 must handle as a special case."})
            
#         elif model_type == "unresolved":
#             rec.update({"sensitivity_coefficient": np.nan, "standard_error": np.nan,
#                        "p_value": np.nan, "direction": None, "adjusted_r2": np.nan,
#                        "note": dec.get("resolution_note", "No resolvable predictor for this zone.")})

#         else:
#             rec.update({"sensitivity_coefficient": np.nan, "standard_error": np.nan,
#                        "p_value": np.nan, "direction": None, "adjusted_r2": np.nan,
#                        "note": f"Unrecognized model_type_used='{model_type}'."})

#         rows.append(rec)
#         print(f"  {zone:10s} / {pred:25s}  coef={rec['sensitivity_coefficient']}  "
#               f"direction={rec['direction']}")

#     return pd.DataFrame(rows)


# # ═══════════════════════════════════════════════════════════════════════
# # PHASE 5 — TAIL RISK ATTACHMENT
# # ═══════════════════════════════════════════════════════════════════════

# def phase5_attach_tail_risk(coef_df: pd.DataFrame, data: dict) -> pd.DataFrame:
#     section("PHASE 5 — TAIL RISK ATTACHMENT")

#     evt = data["evt_summary"]
#     merged = coef_df.merge(
#         evt[["zone_name", "predictor", "severity_at_1in10", "severity_at_1in20",
#             "tail_shape", "arch_lm_flag", "zone_n_years", "thin_sample_flag"]],
#         # ^ NOTE: "zone_n_districts" must NOT appear in this list —
#         # otherwise it collides with the screening-based merge below and
#         # both get silently suffixed away (zone_n_districts_x/_y), which
#         # then fails the exact-name filter in main()'s final_cols and the
#         # column vanishes from the final CSV without any error.
#         left_on=["zone_name", "selected_predictor"], right_on=["zone_name", "predictor"],
#         how="left"
#     ).drop(columns=["predictor"])

#     # zone_n_obs AND zone_n_districts come from the screening report — the
#     # single source of truth that doesn't depend on a predictor having been
#     # successfully selected.
#     zone_sizes = data["screening"][["zone_name", "zone_n_districts", "zone_n_obs"]].drop_duplicates()
#     merged = merged.merge(zone_sizes, on="zone_name", how="left")

#     # Defensive check: fail loudly if a naming collision slipped through,
#     # rather than silently dropping a column downstream.
#     assert "zone_n_districts" in merged.columns, (
#         "zone_n_districts missing after merge — check for a duplicate "
#         "column contributed by an earlier merge (e.g. the evt merge above) "
#         "causing a silent _x/_y suffix collision."
#     )
#     assert "zone_n_districts_x" not in merged.columns and "zone_n_districts_y" not in merged.columns, (
#         "zone_n_districts was suffixed (_x/_y) due to a merge collision — "
#         "remove the duplicate source column before merging."
#     )

#     n_missing = merged["severity_at_1in10"].isna().sum()
#     if n_missing:
#         print(f"  NOTE: {n_missing} selected index(es) have no EVT tail profile "
#               f"(predictor wasn't in the Phase 2D candidate list) — tail fields left null.")
#     print(f"  Attached tail-risk fields for {len(merged) - n_missing}/{len(merged)} selected indices.")

#     return merged


# # ═══════════════════════════════════════════════════════════════════════
# # PHASE 6 — RATIONALE DOCUMENTATION
# # ═══════════════════════════════════════════════════════════════════════

# def phase6_rationale(final_df: pd.DataFrame, data: dict, screening_zone_sizes: pd.DataFrame,
#                      paths: dict) -> pd.DataFrame:
#     section("PHASE 6 — RATIONALE DOCUMENTATION")

#     rows = []
#     for _, r in final_df.iterrows():
#         zone, pred = r["zone_name"], r["selected_predictor"]

#         if pd.isna(pred) or r.get("model_type_used") == "unresolved":
#             rationale = (f"No weather index could be selected for {zone}: "
#                         f"{r.get('note', 'no resolvable predictor')}.")
#             rows.append({"crop": CROP, "zone_name": zone, "selected_predictor": None,
#                         "zone_n_districts": np.nan, "zone_n_obs": np.nan,
#                         "thin_sample_flag": None, "hyperparam_tuning": None,
#                         "rationale": rationale})
#             print(f"  {zone}: {rationale}")
#             continue

#         zsize = screening_zone_sizes[screening_zone_sizes["zone_name"] == zone]
#         n_dist = int(zsize["zone_n_districts"].iloc[0]) if not zsize.empty else r.get("zone_n_districts")
#         n_obs = int(zsize["zone_n_obs"].iloc[0]) if not zsize.empty else np.nan
#         thin_flag = bool(r.get("thin_sample_flag", False))

#         tree_diag = data["tree_diag"]
#         tuning_key = next((k for k in tree_diag if k.startswith(f"{zone}__")), None)
#         hyperparam_tuning = tree_diag.get(tuning_key, {}).get("hyperparam_tuning", "not_applicable")

#         screen_row = data["screening"][(data["screening"]["zone_name"] == zone)
#                                        & (data["screening"]["predictor"] == pred)]
#         screen_flag = screen_row["screening_flag"].iloc[0] if not screen_row.empty else "unknown"

#         sig_note = (f"significant at p={r['p_value']:.4f}" if pd.notna(r.get("p_value"))
#                    else "significance not applicable (nonmonotonic/threshold case)")

#         if r.get("model_type_used") in ("segmented", "tree_informed"):
#             if pd.notna(r.get("resolution_note")):
#                 cv_note = (f"CV gate bypassed ({r.get('cv_improvement_pct', np.nan):.1f}% "
#                         f"LOYO-RMSE vs. linear shown for reference only, not used as a gate "
#                         f"here since no linear coefficient exists): {r['resolution_note']}")
#             else:
#                 cv_note = (f"tree model preferred, {r.get('cv_improvement_pct', np.nan):.1f}% "
#                         f"LOYO-RMSE improvement (hyperparam_tuning={hyperparam_tuning})")
#         else:
#             shape = r.get("functional_form")
#             cv_note = (f"linear model retained — tree improvement "
#                     f"({r.get('cv_improvement_pct', np.nan):.1f}%) was below the "
#                     f"{CV_IMPROVEMENT_THRESHOLD_PCT}% materiality threshold"
#                     + (f", despite PDP shape being classified '{shape}'" if shape != "linear" else ""))

#         rationale = (
#             f"Selected {pred} for {zone} on {n_obs} district-year observations "
#             f"across {n_dist} districts; screening flag='{screen_flag}'; {sig_note}; "
#             f"{cv_note}; functional form classified as "
#             f"'{r.get('functional_form')}'; EVT return levels "
#             f"{'carry thin_sample_flag=True' if thin_flag else 'are based on a non-thin sample'}."
#         )

#         rows.append({
#             "crop": CROP, "zone_name": zone, "selected_predictor": pred,
#             "zone_n_districts": n_dist, "zone_n_obs": n_obs,
#             "thin_sample_flag": thin_flag, "hyperparam_tuning": hyperparam_tuning,
#             "rationale": rationale,
#         })
#         print(f"  {zone}: {rationale}")

#     rationale_df = pd.DataFrame(rows)
#     rationale_df.to_csv(paths["rationale"], index=False)
#     print(f"\n  Saved → {paths['rationale']}")
#     return rationale_df


# # ═══════════════════════════════════════════════════════════════════════
# # PHASE 7 — FINAL VALIDATION
# # ═══════════════════════════════════════════════════════════════════════

# def phase7_validation(final_df: pd.DataFrame, shortlist_df: pd.DataFrame) -> bool:
#     section("PHASE 7 — FINAL VALIDATION")
#     all_passed = True

#     def ok(msg):
#         print(f"  ✓ {msg}")

#     def bad(msg):
#         nonlocal all_passed
#         print(f"  ✗ {msg}")
#         all_passed = False

#     shortlisted_zones = set(shortlist_df["zone_name"].unique())
#     decided_zones = set(final_df["zone_name"].unique())
#     missing_zones = shortlisted_zones - decided_zones
#     ok("Every zone with a Phase 1 candidate has a final decision.") if not missing_zones else \
#         bad(f"Zones with a candidate but no final decision: {missing_zones}")

#     linear_threshold_rows = final_df[
#         final_df["functional_form"].isin(["linear", "threshold"])
#         & (final_df.get("model_type", final_df.get("model_type_used")) != "unresolved")
#     ]
#     null_coef = linear_threshold_rows["sensitivity_coefficient"].isna().sum()
#     ok("Every linear/threshold case has a non-null sensitivity_coefficient.") if null_coef == 0 else \
#         bad(f"{null_coef} linear/threshold row(s) have a null sensitivity_coefficient.")

#     valid_directions = {"low_index_damaging", "high_index_damaging", None}
#     bad_directions = final_df[~final_df["direction"].isin(valid_directions)]
#     ok("Every direction is a valid value or explicitly null.") if bad_directions.empty else \
#         bad(f"{len(bad_directions)} row(s) with invalid direction values.")

#     dup = final_df.duplicated(subset=["crop", "zone_name"]).sum()
#     ok("No duplicate crop-zone entries.") if dup == 0 else bad(f"{dup} duplicate crop-zone rows.")

#     return all_passed


# # ═══════════════════════════════════════════════════════════════════════
# # MAIN
# # ═══════════════════════════════════════════════════════════════════════

# def main():
#     parser = argparse.ArgumentParser(description="Phase 2E — model reconciliation & index selection")
#     parser.add_argument("--base-dir", default=BASE_DIR)
#     args = parser.parse_args()

#     paths = build_paths(args.base_dir)

#     print("\n" + "=" * 70)
#     print("PHASE 2E — MODEL RECONCILIATION & INDEX SELECTION")
#     print("=" * 70)

#     data = load_inputs(paths)

#     shortlist_df = phase1_shortlist(data, paths)
#     form_df = phase2_functional_form(data, shortlist_df, paths)
#     decision_df = phase3_model_selection(data, shortlist_df, form_df, paths)
#     coef_df = phase4_sensitivity_coefficients(data, decision_df, form_df, paths)
#     final_df = phase5_attach_tail_risk(coef_df, data)

#     screening_zone_sizes = data["screening"][["zone_name", "zone_n_districts", "zone_n_obs"]].drop_duplicates()
#     rationale_df = phase6_rationale(final_df, data, screening_zone_sizes, paths)

#     final_df = final_df.merge(
#         rationale_df[["zone_name", "selected_predictor", "hyperparam_tuning"]],
#         on=["zone_name", "selected_predictor"], how="left"
#     )
#     final_df["season"] = SEASON
#     final_df["observation_window"] = OBSERVATION_WINDOW_DEFAULT

#     final_df = final_df.rename(columns={"selected_predictor": "selected_index"})
#     final_cols = ["crop", "zone_name", "season", "selected_index", "direction",
#                  "observation_window", "sensitivity_coefficient", "standard_error",
#                  "p_value", "model_type_used", "adjusted_r2", "functional_form",
#                  "severity_at_1in10", "severity_at_1in20", "tail_shape", "arch_lm_flag",
#                  "zone_n_districts", "zone_n_obs", "thin_sample_flag", "hyperparam_tuning"]
#     final_cols = [c for c in final_cols if c in final_df.columns]
#     final_df = final_df.rename(columns={"model_type_used": "model_type"})
#     final_cols = ["model_type" if c == "model_type_used" else c for c in final_cols]
#     final_df = final_df[final_cols]

#     passed = phase7_validation(
#         final_df.rename(columns={"selected_index": "selected_predictor"}), shortlist_df
#     )

#     final_df.to_csv(paths["final"], index=False)
#     print(f"\n  Saved FINAL OUTPUT → {paths['final']}")

#     meta = {
#         "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
#         "crop": CROP,
#         "n_zones_selected": int(final_df["zone_name"].nunique()),
#         "functional_form_counts": final_df["functional_form"].value_counts().to_dict(),
#         "cv_improvement_threshold_pct": CV_IMPROVEMENT_THRESHOLD_PCT,
#         "validation_passed": passed,
#     }
#     with open(paths["metadata"], "w") as f:
#         json.dump(meta, f, indent=2, default=str)
#     print(f"  Saved → {paths['metadata']}")

#     section("PHASE 2E COMPLETE — END OF YIELD-WEATHER RELATIONSHIP WORK (PHASE 2)")
#     print(f"""
#   FINAL OUTPUT: {paths['final']}
#   {final_df.to_string(index=False)}

#   Contract design, pricing, and backtesting (Phase 3) consume
#   selected_weather_indices.csv as their sole input from this body of work.
# """)
#     return final_df


# if __name__ == "__main__":
#     main()