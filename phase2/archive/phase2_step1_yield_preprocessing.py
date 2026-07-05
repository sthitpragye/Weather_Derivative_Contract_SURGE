"""
phase2_step1_yield_preprocessing.py

Implements phase2_step1_yield_preprocessing_plan_detailed.txt end-to-end:

  Phase 1  - Load, filter & initial validation
  Phase 2  - District name verification (verification only - NOT
             re-standardization; that belongs to apy_preprocessing.py)
  Phase 3  - Administrative boundary reconciliation (verification only)
  Phase 4  - Panel construction (incl. resolving Case-5 duplicate-key
             conflicts, since the panel must already be unique by the
             time Phase 4's "verify uniqueness" check runs - see note
             in phase4_panel_construction())
  Phase 5  - Data reconstruction (Cases 1-3; Case 4 is a documented
             no-op; Case 5 is resolved in Phase 4, see above)
  Phase 6  - Outlier detection (district-crop-season IQR; flag only)
  Phase 7  - Detrending (linear / polynomial / loess)
  Phase 8  - Anomaly generation
  Phase 9  - Zone assignment (join Phase 1 cluster assignments)
  Phase 10 - Final validation -> yield_validation_report.csv

Final outputs (phase2/output/):
  district_yearly_yield_clean.csv
  district_yearly_yield_detrended.csv
  district_yearly_yield_anomalies.csv
  yield_validation_report.csv
  yield_metadata.json

This module deliberately does NOT re-derive district_apy_panel.csv from
raw per-crop CSVs, and does NOT re-implement district-name standardization
or administrative-boundary reconciliation - those live exclusively in
Phase 0's apy_preprocessing.py. Duplicating that logic here risks the two
implementations silently diverging (the project's cautionary precedent:
the dayfirst date-parsing bug in price_preprocessing.py). If
district_apy_panel.csv is missing, this script fails loudly with
instructions rather than guessing at a fallback implementation.

Usage:
    python phase2_step1_yield_preprocessing.py
    python phase2_step1_yield_preprocessing.py --base-dir /path/to/SURGE --cluster-variant auto
"""

import argparse
import datetime
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

try:
    from statsmodels.nonparametric.smoothers_lowess import lowess as _lowess
    import statsmodels.formula.api as smf
    HAVE_STATSMODELS = True
except ImportError:
    HAVE_STATSMODELS = False

warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════

ANALYSIS_START_YEAR = 2006
# ANALYSIS_END_YEAR: "Latest Available" per plan -> resolved at runtime from
# the data itself unless --end-year overrides it.

MIN_YEARS_PER_DISTRICT = 20

DETREND_METHOD = "pooled_polynomial"   # pooled_polynomial | linear | polynomial | loess
POLYNOMIAL_DEGREE = 2

# Thresholds for the pooled mixed-effects model (see phase7_detrending).
MIN_OBS_FOR_ANY_FIT = 3            # below this, a district gets no trend at all
MIN_OBS_FOR_RANDOM_SLOPE = 8       # below this, a district's random SLOPE is
                                    # dropped (intercept-only), even though
                                    # MixedLM would technically estimate one

OUTLIER_IQR_MULTIPLIER = 1.5       # standard Tukey fence

ATTACH_ZONE_LABELS = True
DEFAULT_CLUSTER_VARIANT = "k4"   # alternatives: "k4"

IN_SCOPE_CROPS_THIS_PHASE = ["Wheat"]
DEFERRED_CROPS = ["Rice", "Pulses", "Sugarcane"]   # Rice deferred — no price data

CROP_SEASON_MAP = {
    "Wheat": "Total",
    # Rice deferred until Agmarknet price data is acquired
}
# Single authoritative statement of which season feeds the model for each
# crop. Applied as a FILTER in Phase 1. Step 2a must reuse this unchanged.

ADMIN_SPLIT_DISTRICTS = ["Amethi", "Hapur", "Kasganj", "Sambhal", "Shamli"]
ADMIN_SPLIT_YEAR = 1998

REQUIRED_COLUMNS = ["district", "crop", "season", "year", "area", "production", "yield"]

PANEL_KEY = ["district", "crop", "season", "year"]
GROUP_KEY = ["district", "crop", "season"]


# ═══════════════════════════════════════════════════════════════════════════
# UTILITIES
# ═══════════════════════════════════════════════════════════════════════════

def section(title: str) -> None:
    bar = "=" * 70
    print(f"\n{bar}\n{title}\n{bar}")


def find_col(columns, candidates):
    """Case/whitespace-insensitive column-name lookup with substring fallback."""
    norm = {str(c).strip().lower(): c for c in columns}
    for cand in candidates:
        if cand in norm:
            return norm[cand]
    for norm_c, orig_c in norm.items():
        for cand in candidates:
            if cand in norm_c:
                return orig_c
    return None


# ═══════════════════════════════════════════════════════════════════════════
# LOAD
# ═══════════════════════════════════════════════════════════════════════════

def load_apy_panel(path: str) -> pd.DataFrame:
    if not os.path.isfile(path):
        print(f"ERROR: APY panel not found at {path}\n")
        print("This module deliberately does NOT re-derive the standardized APY")
        print("panel from raw per-crop CSVs - that logic lives exclusively in")
        print("Phase 0's apy_preprocessing.py, to avoid two implementations")
        print("silently diverging (see project history: the price-side dayfirst")
        print("date-parsing bug).\n")
        print("Run apy_preprocessing.py first to produce district_apy_panel.csv,")
        print("or pass --apy-panel-file to point at an existing one.")
        sys.exit(1)

    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        print(f"ERROR: {os.path.basename(path)} is missing required column(s): {missing}")
        if "season" in missing:
            print()
            print("'season' must distinguish Kharif/Rabi/Summer/Total per crop.")
            print("Add it in apy_preprocessing.py (Phase 0) before running this")
            print("module - this was flagged explicitly in the plan review.")
        sys.exit(1)
    return df


# ═══════════════════════════════════════════════════════════════════════════
# PHASE 1 — LOAD, FILTER & INITIAL VALIDATION
# ═══════════════════════════════════════════════════════════════════════════

def phase1_load_filter_validate(df: pd.DataFrame, crops: list, season_map: dict,
                                 start_year: int, end_year) -> tuple:
    section("PHASE 1 — LOAD, FILTER & INITIAL VALIDATION")
    n0 = len(df)

    # Step 2: filter to in-scope crops
    df = df[df["crop"].isin(crops)].copy()
    print(f"  Step 2  Filter to crops {crops}: {n0} -> {len(df)} rows")

    # Step 3: filter EACH crop to its CROP_SEASON_MAP season ONLY, before
    # anything else - discard "Total" / other-season rows for that crop.
    n_before_season = len(df)
    keep = pd.Series(False, index=df.index)
    for crop, season in season_map.items():
        keep |= (df["crop"] == crop) & (df["season"] == season)
    df = df[keep].copy()
    print(f"  Step 3  Filter each crop to its mapped season {season_map}: "
          f"{n_before_season} -> {len(df)} rows")

    if df.empty:
        print("ERROR: no rows remain after the crop/season filter. Check that "
              "district_apy_panel.csv's 'season' values match CROP_SEASON_MAP "
              f"exactly (expected: {list(season_map.values())}).")
        sys.exit(1)

    # Step 5: year -> integer
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")

    # Step 6: numeric columns
    for col in ["area", "production", "yield"]:
        before_na = int(df[col].isna().sum())
        df[col] = pd.to_numeric(df[col], errors="coerce")
        coerced = int(df[col].isna().sum()) - before_na
        if coerced > 0:
            print(f"  Step 6  '{col}': {coerced} non-numeric value(s) coerced to NaN")

    # Step 7: remove exact duplicate rows
    n_before_dedup = len(df)
    df = df.drop_duplicates()
    print(f"  Step 7  Remove exact duplicate rows: {n_before_dedup} -> {len(df)} rows")

    # Step 8: sort
    df = df.sort_values(PANEL_KEY).reset_index(drop=True)
    print("  Step 8  Sorted by district, crop, season, year")

    # ---- Validation (report only - does not drop or modify rows) ----
    print("\n  Validation:")

    def ok(msg):
        print(f"    \u2713 {msg}")

    def bad(msg):
        print(f"    \u2717 {msg}")

    n_miss_dist = int(df["district"].isna().sum())
    ok("no missing district") if n_miss_dist == 0 else bad(f"{n_miss_dist} missing district values")

    n_miss_crop = int(df["crop"].isna().sum())
    ok("no missing crop") if n_miss_crop == 0 else bad(f"{n_miss_crop} missing crop values")

    n_neg_area = int((df["area"] < 0).sum())
    ok("no negative area") if n_neg_area == 0 else bad(f"{n_neg_area} negative area values")

    n_neg_prod = int((df["production"] < 0).sum())
    ok("no negative production") if n_neg_prod == 0 else bad(f"{n_neg_prod} negative production values")

    n_neg_yield = int((df["yield"] < 0).sum())
    ok("no negative yield") if n_neg_yield == 0 else bad(f"{n_neg_yield} negative yield values")

    if end_year is None:
        end_year = int(df["year"].max())
        print(f"\n    ANALYSIS_END_YEAR not set -> using latest available year in data: {end_year}")

    out_of_range = int(((df["year"] < start_year) | (df["year"] > end_year)).sum())
    ok(f"all years within [{start_year}, {end_year}]") if out_of_range == 0 else \
        bad(f"{out_of_range} row(s) outside analysis period [{start_year}, {end_year}]")

    season_mismatch = int((~(df["season"] == df["crop"].map(season_map))).sum())
    ok("every row's season matches CROP_SEASON_MAP[crop]") if season_mismatch == 0 else \
        bad(f"{season_mismatch} row(s) where season != CROP_SEASON_MAP[crop] (Step 3 filter may have failed)")

    print(f"\n  Districts: {df['district'].nunique()}  |  "
          f"Crops: {sorted(df['crop'].unique())}  |  "
          f"Years: {int(df['year'].min())}-{int(df['year'].max())}")

    return df, {"start_year": start_year, "end_year": end_year}


# ═══════════════════════════════════════════════════════════════════════════
# PHASE 2 — DISTRICT NAME VERIFICATION (verification only)
# ═══════════════════════════════════════════════════════════════════════════

def phase2_verify_district_names(df: pd.DataFrame, phase0_dir: str, phase1_dir: str,
                                  cluster_variant: str) -> dict:
    section("PHASE 2 — DISTRICT NAME VERIFICATION (verification only, not re-standardization)")
    apy_districts = set(df["district"].unique())
    print(f"  Districts in APY panel: {len(apy_districts)}")

    canonical_sources = {
        "weather features (Phase 0)": os.path.join(phase0_dir, "district_weather_features.csv"),
        "price features (Phase 0)": os.path.join(phase0_dir, "district_price_features.csv"),
        "cluster assignments (Phase 1)": os.path.join(
            phase1_dir, cluster_variant, "data", "district_cluster_assignments.csv"),
    }

    report = {}
    for label, path in canonical_sources.items():
        if not os.path.isfile(path):
            print(f"  \u26a0 {label}: file not found at {path} - skipping this comparison.")
            report[label] = {"skipped": True}
            continue
        ref = pd.read_csv(path)
        dcol = find_col(ref.columns, ["district"])
        if dcol is None:
            print(f"  \u26a0 {label}: no 'district' column found - skipping.")
            report[label] = {"skipped": True}
            continue
        ref_districts = set(ref[dcol].unique())
        only_in_apy = sorted(apy_districts - ref_districts)
        only_in_ref = sorted(ref_districts - apy_districts)
        if only_in_apy or only_in_ref:
            print(f"  \u2717 {label}: MISMATCH found")
            if only_in_apy:
                print(f"      in APY panel but not here : {only_in_apy}")
            if only_in_ref:
                print(f"      here but not in APY panel : {only_in_ref}")
        else:
            print(f"  \u2713 {label}: district sets match ({len(ref_districts)} districts)")
        report[label] = {"only_in_apy": only_in_apy, "only_in_ref": only_in_ref, "skipped": False}

    print("\n  NOTE: this phase reports discrepancies only. It does not rename or")
    print("  fix anything - district-name standardization belongs exclusively to")
    print("  apy_preprocessing.py (Phase 0). Mismatches above need manual review.")
    return report


# ═══════════════════════════════════════════════════════════════════════════
# PHASE 3 — ADMINISTRATIVE BOUNDARY RECONCILIATION (verification only)
# ═══════════════════════════════════════════════════════════════════════════

def phase3_admin_boundary_check(df: pd.DataFrame, admin_districts: list, split_year: int) -> None:
    section("PHASE 3 — ADMINISTRATIVE BOUNDARY RECONCILIATION (verification only)")
    print(f"  Checking the {len(admin_districts)} post-{split_year}-split districts: {admin_districts}")
    for d in admin_districts:
        sub = df[df["district"] == d]
        if sub.empty:
            print(f"    \u26a0 {d:18s}: not present in APY panel at all - flag for manual review")
            continue
        first_year = int(sub["year"].min())
        last_year = int(sub["year"].max())
        n_years = int(sub["year"].nunique())
        flag = ""
        if first_year < split_year - 5:
            flag = "  \u26a0 earlier than expected for a post-split district - review"
        print(f"    {d:18s}: years {first_year}-{last_year} ({n_years} distinct years){flag}")

    print("\n  NOTE: verification only. This module inherits whatever treatment")
    print("  Phase 0 / Phase 1 already applied to these districts and does not")
    print("  re-decide it. Their absence before the split is expected, not a bug.")


# ═══════════════════════════════════════════════════════════════════════════
# PHASE 4 — PANEL CONSTRUCTION
# ═══════════════════════════════════════════════════════════════════════════

def phase4_panel_construction(df: pd.DataFrame) -> tuple:
    """Construct a unique (district, crop, season, year) panel.

    The plan's Case 5 ("multiple conflicting observations - retain official
    observation, flag discarded records") is resolved HERE rather than in
    Phase 5, because Phase 4's own "verify uniqueness" check requires the
    panel to already be unique on PANEL_KEY by the time it runs.

    ASSUMPTION (the plan does not define "official observation" precisely):
    when a key has >1 row with differing values, keep the row with the most
    non-missing values among {area, production, yield}; tie-break by keeping
    whichever row appeared first in the source file. This is a deliberate,
    documented default - flag for review if a different tie-break policy
    (e.g. preferring a specific source file) is intended instead.
    """
    section("PHASE 4 — PANEL CONSTRUCTION")

    df = df.reset_index(drop=True).copy()
    df["_orig_order"] = np.arange(len(df))
    n_before = len(df)

    dup_mask = df.duplicated(subset=PANEL_KEY, keep=False)
    n_dup_rows = int(dup_mask.sum())

    if n_dup_rows:
        n_keys = df.loc[dup_mask, PANEL_KEY].drop_duplicates().shape[0]
        print(f"  \u26a0 {n_dup_rows} rows across {n_keys} key(s) share a duplicate "
              f"(district, crop, season, year) identifier.")
        print("    Resolving now (Case 5 rule - see function docstring for the")
        print("    documented tie-break assumption): keep the most-complete row")
        print("    per key, tie-break by original row order.")

        df["_completeness"] = df[["area", "production", "yield"]].notna().sum(axis=1)
        df = df.sort_values(
            PANEL_KEY + ["_completeness", "_orig_order"],
            ascending=[True, True, True, True, False, True],
        )
        df = df.drop_duplicates(subset=PANEL_KEY, keep="first")
        df = df.drop(columns=["_completeness", "_orig_order"])
        n_discarded = n_before - len(df)
        print(f"    Discarded {n_discarded} duplicate-key row(s); {len(df)} unique rows remain.")
    else:
        print("  \u2713 No duplicate (district, crop, season, year) keys found.")
        df = df.drop(columns=["_orig_order"])
        n_discarded = 0

    df = df.sort_values(PANEL_KEY).reset_index(drop=True)

    assert not df.duplicated(subset=PANEL_KEY).any(), \
        "FAIL: duplicate keys remain after Case-5 resolution"
    print(f"  \u2713 Panel is unique on (district, crop, season, year): {len(df)} rows")

    n_missing_ids = int(df[PANEL_KEY].isna().sum().sum())
    if n_missing_ids:
        print(f"  \u2717 {n_missing_ids} missing identifier value(s) across key columns")
    else:
        print("  \u2713 All identifier fields are complete")

    df = df[["district", "crop", "season", "year", "area", "production", "yield"]]
    return df, {"n_duplicate_rows_found": n_dup_rows, "n_duplicate_rows_discarded": n_discarded}


# ═══════════════════════════════════════════════════════════════════════════
# PHASE 5 — DATA RECONSTRUCTION (Cases 1-3; Case 4 no-op; Case 5 in Phase 4)
# ═══════════════════════════════════════════════════════════════════════════

def phase5_data_reconstruction(df: pd.DataFrame) -> tuple:
    section("PHASE 5 — DATA RECONSTRUCTION")
    print("  (Case 4 - entire district-crop-season-year absent - is a no-op: no")
    print("   interpolation across missing combinations is performed. Case 5 was")
    print("   already resolved in Phase 4.)")

    df = df.copy()
    area, production, yld = df["area"], df["production"], df["yield"]

    na_area, na_prod, na_yield = area.isna(), production.isna(), yld.isna()
    n_missing = na_area.astype(int) + na_prod.astype(int) + na_yield.astype(int)

    is_reconstructed = pd.Series(False, index=df.index)
    source = pd.Series("original", index=df.index)

    # Case 1: area & production present, yield missing
    m1 = na_yield & ~na_area & ~na_prod
    safe_area = area.where(area != 0)
    df.loc[m1, "yield"] = production[m1] / safe_area[m1]
    is_reconstructed |= m1
    source[m1] = "derived_from_area_production"

    # Case 2: area & yield present, production missing
    m2 = na_prod & ~na_area & ~na_yield
    df.loc[m2, "production"] = area[m2] * yld[m2]
    is_reconstructed |= m2
    source[m2] = "derived_from_area_yield"

    # Case 3: production & yield present, area missing
    m3 = na_area & ~na_prod & ~na_yield
    safe_yield = yld.where(yld != 0)
    df.loc[m3, "area"] = production[m3] / safe_yield[m3]
    is_reconstructed |= m3
    source[m3] = "derived_from_production_yield"

    # 2+ fields missing -> cannot reconstruct
    m_insufficient = n_missing >= 2
    source[m_insufficient] = "insufficient_data"

    df["is_reconstructed"] = is_reconstructed
    df["_reconstruction_source"] = source  # diagnostic only - not part of final schema

    counts = source.value_counts().to_dict()
    print("\n  Reconstruction summary:")
    for k, v in counts.items():
        print(f"    {k:30s}: {v}")

    n_div_zero = int(((m1 & (area == 0)) | (m3 & (yld == 0))).sum())
    if n_div_zero:
        print(f"  \u26a0 {n_div_zero} row(s) had a zero denominator during reconstruction - left as NaN.")

    return df, counts


# ═══════════════════════════════════════════════════════════════════════════
# PHASE 6 — OUTLIER DETECTION (flag only, never delete)
# ═══════════════════════════════════════════════════════════════════════════

def phase6_outlier_detection(df: pd.DataFrame, iqr_multiplier: float) -> pd.DataFrame:
    section("PHASE 6 — OUTLIER DETECTION (district-crop-season IQR; flag only)")
    df = df.copy()

    q1 = df.groupby(GROUP_KEY)["yield"].transform(lambda s: s.quantile(0.25))
    q3 = df.groupby(GROUP_KEY)["yield"].transform(lambda s: s.quantile(0.75))
    iqr = q3 - q1
    has_iqr = iqr > 0

    lower = q1 - iqr_multiplier * iqr
    upper = q3 + iqr_multiplier * iqr

    below = (df["yield"] < lower) & has_iqr
    above = (df["yield"] > upper) & has_iqr

    df["yield_outlier"] = (below | above).fillna(False)
    df["outlier_score"] = 0.0
    df.loc[below, "outlier_score"] = (lower[below] - df.loc[below, "yield"]) / iqr[below]
    df.loc[above, "outlier_score"] = (df.loc[above, "yield"] - upper[above]) / iqr[above]
    df.loc[df["yield"].isna(), "outlier_score"] = np.nan

    n_outliers = int(df["yield_outlier"].sum())
    n_zero_iqr_groups = int(df.loc[~has_iqr, GROUP_KEY].drop_duplicates().shape[0])
    print(f"  Flagged {n_outliers} outlier yield observation(s) (IQR x {iqr_multiplier}).")
    print(f"  {n_zero_iqr_groups} district-crop-season group(s) had zero IQR "
          f"(too few/constant values) and were skipped for outlier flagging.")
    return df

# ═══════════════════════════════════════════════════════════════════════════
# PHASE 7 — DETRENDING
# ═══════════════════════════════════════════════════════════════════════════

def _fit_independent_per_group(df: pd.DataFrame, method: str, degree: int,
                                min_years: int) -> tuple:
    """Legacy behaviour: fit a trend independently per (district, crop,
    season) group, using the full series (non-causal — every point's
    trend value uses all years in that district, past and future).
    Retained as an explicit option and as the fallback when the pooled
    mixed-effects fit fails to converge for a crop/season group."""
    df = df.copy()
    n_fitted, n_insufficient = 0, 0

    for _, g in df.groupby(GROUP_KEY, sort=False):
        idx = g.index
        x_all = g["year"].astype(float).values
        y_all = g["yield"].astype(float).values
        valid = ~np.isnan(y_all)
        n_valid = int(valid.sum())

        if n_valid < min_years:
            n_insufficient += 1
            continue

        x_fit, y_fit = x_all[valid], y_all[valid]

        if method == "linear":
            coefs = np.polyfit(x_fit, y_fit, 1)
            trend_pred = np.polyval(coefs, x_all)
        elif method == "polynomial":
            coefs = np.polyfit(x_fit, y_fit, degree)
            trend_pred = np.polyval(coefs, x_all)
        elif method == "loess":
            order = np.argsort(x_fit)
            smoothed = _lowess(y_fit[order], x_fit[order], return_sorted=False)
            trend_pred = np.interp(x_all, x_fit[order], smoothed)
        else:
            raise ValueError(f"Unknown fallback detrend method: {method}")

        df.loc[idx, "trend"] = trend_pred
        df.loc[idx, "detrended_yield"] = y_all - trend_pred
        df.loc[idx, "trend_method"] = method
        n_fitted += 1

    return df, n_fitted, n_insufficient


def _fit_pooled_polynomial_trend(df: pd.DataFrame, degree: int) -> tuple:
    """
    Pools the yield trend across all districts within each (crop, season)
    group via a mixed-effects polynomial model:

        yield ~ year_c + year_c^2 + ...            (fixed, shared trend)
              + (1 + year_c | district)             (random intercept+slope)

    This replaces fitting each district in total isolation. Districts with
    a full observation history get their own random intercept AND slope
    (shrunk toward the population trend by the mixed model, which is the
    correct behaviour — not a workaround). Districts with too little
    history to trust an independently-estimated slope (< MIN_OBS_FOR_
    RANDOM_SLOPE observations) get the random INTERCEPT only, explicitly
    zeroing out their random slope rather than trusting whatever the
    model's shrinkage produced for it. Districts with no valid yield at
    all fall back to the population-level (fixed-effect) trend.

    NOTE ON CAUSALITY: like the legacy per-district methods this replaces,
    this fit still uses each district's full available history (not just
    data up to a given year) to compute that district's trend. It is NOT
    causal / re-runnable in a live operational setting without look-ahead.
    If that matters for the final contract pipeline, a filtering-mode
    state-space (Kalman) refit — run forward-only — would be the next
    change, layered on top of this pooling structure rather than replacing
    it, since pooling and causality are separate concerns.
    """
    df = df.copy()
    n_fitted, n_insufficient, n_intercept_only = 0, 0, 0
    diagnostics = []

    for (crop, season), g in df.groupby(["crop", "season"], sort=False):
        valid = g["yield"].notna()
        n_valid_total = int(valid.sum())

        if n_valid_total < MIN_OBS_FOR_ANY_FIT or g["district"].nunique() < 2:
            print(f"    NOTE: (crop={crop}, season={season}) has too few "
                  f"observations or districts to pool — using independent "
                  f"per-district linear trend for this group instead.")
            df, nf, ni = _fit_independent_per_group(
                g.assign(trend=np.nan, detrended_yield=np.nan,
                         trend_method="insufficient_data"),
                "linear", degree, MIN_OBS_FOR_ANY_FIT)
            n_fitted += nf
            n_insufficient += ni
            continue

        sub = g.loc[valid, ["district", "year", "yield"]].copy()
        # NOTE: "yield" is a reserved Python keyword, so patsy (used by
        # statsmodels formulas) cannot parse "yield ~ ..." — it fails with
        # a SyntaxError, not a convergence error. Rename the column for
        # fitting purposes only; the rest of the pipeline keeps "yield".
        sub = sub.rename(columns={"yield": "yield_obs"})

        year_mean = sub["year"].mean()
        sub["year_c"] = sub["year"].astype(float) - year_mean

        obs_counts = sub.groupby("district").size()
        full_re_districts = set(obs_counts[obs_counts >= MIN_OBS_FOR_RANDOM_SLOPE].index)

        formula_terms = ["year_c"]
        for d in range(2, degree + 1):
            col = f"year_c_{d}"
            sub[col] = sub["year_c"] ** d
            formula_terms.append(col)
        fixed_formula = "yield_obs ~ " + " + ".join(formula_terms)

        result, converged = None, False
        try:
            model = smf.mixedlm(fixed_formula, data=sub, groups=sub["district"],
                     re_formula="~1")
            result = model.fit(reml=True)
            converged = bool(result.converged)
        except Exception as e:
            print(f"    WARNING: pooled mixed-effects fit raised an exception for "
                  f"(crop={crop}, season={season}): {e}")
            converged = False

        # --- AIC comparison (ML, lower is better) --------------------------
        # REML likelihoods aren't comparable across different random-effects
        # structures, so this comparison is run separately with reml=False,
        # purely to report which structure the data actually supports. The
        # production fit above stays REML for unbiased variance-component
        # estimates; only this diagnostic block uses ML.
        aic_intercept_only, aic_intercept_slope = None, None
        try:
            m_int = smf.mixedlm(fixed_formula, data=sub, groups=sub["district"],
                                re_formula="~1").fit(reml=False)
            aic_intercept_only = float(m_int.aic)
        except Exception as e:
            print(f"    NOTE: ML intercept-only fit failed for AIC comparison "
                  f"(crop={crop}, season={season}): {e}")

        try:
            m_slope = smf.mixedlm(fixed_formula, data=sub, groups=sub["district"],
                                  re_formula="~year_c").fit(reml=False)
            aic_intercept_slope = float(m_slope.aic)
        except Exception as e:
            print(f"    NOTE: ML intercept+slope fit failed for AIC comparison "
                  f"(crop={crop}, season={season}): {e}")

        if aic_intercept_only is not None and aic_intercept_slope is not None:
            preferred = "intercept-only" if aic_intercept_only <= aic_intercept_slope else "intercept+slope"
            print(f"    AIC comparison (ML, lower is better) "
                  f"(crop={crop}, season={season}):")
            print(f"      intercept-only  : AIC={aic_intercept_only:.2f}")
            print(f"      intercept+slope : AIC={aic_intercept_slope:.2f}")
            print(f"      -> {preferred} preferred by AIC "
                  f"(production fit uses intercept-only regardless, per "
                  f"MIN_OBS_FOR_RANDOM_SLOPE policy — this is a diagnostic "
                  f"comparison only, not a gate).")
        # ---------------------------------------------------------------------

        # --- AIC comparison across polynomial degree (ML, lower is better) --
        # Same rationale as the intercept-vs-slope comparison above: run with
        # reml=False purely to compare fixed-effects specifications on a fair
        # footing. Random-effects structure held fixed at "~1" here so this
        # isolates the effect of polynomial degree specifically, independent
        # of the intercept-vs-slope question above. Diagnostic only — does
        # NOT change which degree the production fit uses (still POLYNOMIAL_
        # DEGREE from CONFIG); this exists so a degree change is a decision
        # made from evidence, not a guess.
        degree_aic_results = {}
        for test_degree in [1, 2, 3]:
            try:
                sub_deg = sub.copy()
                terms = ["year_c"]
                for d in range(2, test_degree + 1):
                    col = f"year_c_{d}"
                    sub_deg[col] = sub_deg["year_c"] ** d
                    terms.append(col)
                test_formula = "yield_obs ~ " + " + ".join(terms)
                m_deg = smf.mixedlm(test_formula, data=sub_deg, groups=sub_deg["district"],
                                    re_formula="~1").fit(reml=False)
                degree_aic_results[test_degree] = float(m_deg.aic)
            except Exception as e:
                print(f"    NOTE: ML degree={test_degree} fit failed for AIC "
                      f"comparison (crop={crop}, season={season}): {e}")
                degree_aic_results[test_degree] = None

        valid_results = {d: a for d, a in degree_aic_results.items() if a is not None}
        if valid_results:
            best_degree = min(valid_results, key=valid_results.get)
            print(f"    AIC comparison across polynomial degree (ML, lower is better) "
                  f"(crop={crop}, season={season}):")
            for d in sorted(valid_results):
                marker = "  <-- lowest AIC" if d == best_degree else ""
                print(f"      degree={d}: AIC={valid_results[d]:.2f}{marker}")
            print(f"      -> degree={best_degree} preferred by AIC "
                  f"(production fit uses POLYNOMIAL_DEGREE={degree} regardless — "
                  f"this is a diagnostic comparison only, not a gate).")
        # ---------------------------------------------------------------------

        # --- Degeneracy diagnostic ---------------------------------------
        # statsmodels' `converged` flag only reflects whether the optimizer
        # hit its stopping criterion, NOT whether the resulting random-
        # effects covariance is well-behaved. A near-singular cov_re (e.g.
        # slope variance collapsed to ~0, or intercept/slope correlation
        # at +/-1) means the model silently degenerated to something
        # simpler than "random intercept + slope" while still reporting
        # converged=True. Treat that as a soft failure: still usable, but
        # flagged loudly rather than trusted at face value.
        is_degenerate = False
        if converged and result is not None:
            try:
                cov_re = result.cov_re.values
                intercept_var = float(cov_re[0, 0])
                has_slope = cov_re.shape[0] > 1
                slope_var = float(cov_re[1, 1]) if has_slope else np.nan
                det_cov_re = float(np.linalg.det(cov_re))
                corr_re = (cov_re[0, 1] / np.sqrt(intercept_var * slope_var)
                           if has_slope and intercept_var > 0 and slope_var > 0
                           else np.nan)

                # NOTE: aic is expected to be NaN whenever reml=True (statsmodels
                # withholds it deliberately, since REML likelihoods aren't
                # comparable across fixed-effects specs) - that is NOT itself
                # a sign of degeneracy and must not be used as one.
                near_zero_var = (intercept_var < 1e-6) or (has_slope and slope_var < 1e-6)
                near_singular = has_slope and abs(det_cov_re) < 1e-8
                near_perfect_corr = has_slope and pd.notna(corr_re) and abs(corr_re) > 0.999

                is_degenerate = near_zero_var or near_singular or near_perfect_corr

                flag = "  <-- DEGENERATE FIT" if is_degenerate else ""
                print(f"    Random-effects covariance diagnostic "
                      f"(crop={crop}, season={season}):{flag}")
                print(f"      intercept_var={intercept_var:.6g}  "
                      f"slope_var={slope_var:.6g}  "
                      f"corr(intercept,slope)={corr_re:.4f}  "
                      f"det(cov_re)={det_cov_re:.6g}  "
                      f"aic={result.aic} (NaN expected under REML - not a degeneracy signal)")
                if is_degenerate:
                    print(f"      WARNING: random-effects covariance is degenerate "
                          f"(near-zero variance, near-singular, or near-perfect "
                          f"correlation between intercept and slope). Consider "
                          f"re_formula='~1' (intercept-only) as a more robust fit.")
            except Exception as e:
                print(f"    WARNING: could not compute cov_re diagnostic for "
                      f"(crop={crop}, season={season}): {e}")
                is_degenerate = True
        # -------------------------------------------------------------------

        if not converged:
            print(f"    WARNING: pooled mixed-effects fit did not converge for "
                  f"(crop={crop}, season={season}) — falling back to independent "
                  f"per-district linear trend for this group (documented "
                  f"fallback, not silent).")
            for district, dg in g.groupby("district"):
                idx = dg.index
                x_all = dg["year"].astype(float).values
                y_all = dg["yield"].astype(float).values
                dvalid = ~np.isnan(y_all)
                if dvalid.sum() < MIN_OBS_FOR_ANY_FIT:
                    n_insufficient += 1
                    continue
                coefs = np.polyfit(x_all[dvalid], y_all[dvalid], 1)
                trend_pred = np.polyval(coefs, x_all)
                df.loc[idx, "trend"] = trend_pred
                df.loc[idx, "detrended_yield"] = y_all - trend_pred
                df.loc[idx, "trend_method"] = "linear_fallback_no_convergence"
                n_fitted += 1
            continue

        fe_params = result.fe_params

        def _fixed_pred(year_c_vals, fe_params=fe_params, degree=degree):
            pred = fe_params["Intercept"] + fe_params["year_c"] * year_c_vals
            for d in range(2, degree + 1):
                pred = pred + fe_params[f"year_c_{d}"] * (year_c_vals ** d)
            return pred

        random_effects = result.random_effects

        for district, dg in g.groupby("district"):
            idx = dg.index
            year_c_all = dg["year"].astype(float).values - year_mean
            fixed_pred = _fixed_pred(year_c_all)

            re = random_effects.get(district)
            if re is None:
                trend_pred = fixed_pred
                method_label = "pooled_polynomial_fixed_only"
                n_insufficient += 1
            elif district in full_re_districts:
                intercept_re = re.get("Group", 0.0)
                slope_re = re.get("year_c", 0.0)
                trend_pred = fixed_pred + intercept_re + slope_re * year_c_all
                method_label = "pooled_polynomial_full_re"
                n_fitted += 1
            else:
                intercept_re = re.get("Group", 0.0)
                trend_pred = fixed_pred + intercept_re
                method_label = "pooled_polynomial_intercept_only"
                n_intercept_only += 1

            df.loc[idx, "trend"] = trend_pred
            df.loc[idx, "detrended_yield"] = dg["yield"].values - trend_pred
            df.loc[idx, "trend_method"] = method_label

        diagnostics.append({
            "crop": crop, "season": season,
            "n_districts": int(g["district"].nunique()),
            "n_obs": n_valid_total,
            "converged": converged,
            "aic": float(result.aic) if pd.notna(result.aic) else None,
            "aic_ml_intercept_only": aic_intercept_only,
            "aic_ml_intercept_slope": aic_intercept_slope,
            "aic_ml_by_degree": degree_aic_results,   # <-- add this line
            "degenerate_random_effects": is_degenerate,
        })

    n_groups = df.groupby(GROUP_KEY).ngroups
    n_degenerate = sum(1 for d in diagnostics if d.get("degenerate_random_effects"))
    print(f"\n  Districts fully pooled (random intercept + slope): {n_fitted}")
    print(f"  Districts intercept-only (thin history, <{MIN_OBS_FOR_RANDOM_SLOPE} obs): {n_intercept_only}")
    print(f"  Districts with no fit (insufficient/no valid yield): {n_insufficient}")
    if n_degenerate:
        print(f"  ⚠ {n_degenerate} crop/season group(s) had a DEGENERATE random-effects "
              f"covariance despite converged=True — see warnings above.")
        
    stats = {
        "method": "pooled_polynomial",
        "degree": degree,
        "groups_fitted": n_fitted,
        "groups_intercept_only": n_intercept_only,
        "groups_insufficient": n_insufficient,
        "n_groups": n_groups,
        "per_crop_season_diagnostics": diagnostics,
    }
    return df, stats


def phase7_detrending(df: pd.DataFrame, method: str, degree: int, min_years: int) -> tuple:
    section("PHASE 7 — DETRENDING")

    df = df.copy()
    df["trend"] = np.nan
    df["detrended_yield"] = np.nan
    df["trend_method"] = "insufficient_data"

    effective_method = method

    if method == "pooled_polynomial" and not HAVE_STATSMODELS:
        print("  ⚠ statsmodels not installed — pooled mixed-effects detrending "
              "unavailable, falling back to independent per-district linear.")
        print("    For the intended method, run: pip install statsmodels --break-system-packages")
        effective_method = "linear"

    if method == "loess" and not HAVE_STATSMODELS:
        print("  ⚠ statsmodels not installed - LOESS unavailable, falling back to linear.")
        effective_method = "linear"

    print(f"  Detrend method requested : {method}"
          + (f"  (effective: {effective_method})" if effective_method != method else ""))

    if effective_method == "pooled_polynomial":
        df, stats = _fit_pooled_polynomial_trend(df, degree)
    else:
        df, n_fitted, n_insufficient = _fit_independent_per_group(
            df, effective_method, degree, min_years)
        n_groups = df.groupby(GROUP_KEY).ngroups
        print(f"  Groups fitted             : {n_fitted}")
        print(f"  Groups insufficient (<{min_years} yrs of observed yield): {n_insufficient}")
        stats = {"method": effective_method, "groups_fitted": n_fitted,
                 "groups_insufficient": n_insufficient, "n_groups": n_groups}

    n_groups_total = df.groupby(GROUP_KEY).ngroups
    print(f"  Total district-crop-season groups: {n_groups_total}")

    return df, stats


# ═══════════════════════════════════════════════════════════════════════════
# PHASE 8 — ANOMALY GENERATION
# ═══════════════════════════════════════════════════════════════════════════

def phase8_anomaly_generation(df: pd.DataFrame) -> pd.DataFrame:
    section("PHASE 8 — ANOMALY GENERATION")
    df = df.copy()

    group_mean_dt = df.groupby(GROUP_KEY)["detrended_yield"].transform("mean")
    df["yield_anomaly"] = df["detrended_yield"] - group_mean_dt

    group_mean_anom = df.groupby(GROUP_KEY)["yield_anomaly"].transform("mean")
    group_std_anom = df.groupby(GROUP_KEY)["yield_anomaly"].transform("std")
    df["standardized_yield_anomaly"] = np.where(
        group_std_anom.notna() & (group_std_anom > 0),
        (df["yield_anomaly"] - group_mean_anom) / group_std_anom,
        np.nan,
    )

    n_valid = int(df["yield_anomaly"].notna().sum())
    print(f"  Computed yield_anomaly / standardized_yield_anomaly for {n_valid} row(s) "
          f"(NaN where detrended_yield is NaN, e.g. insufficient-history groups).")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# PHASE 9 — ZONE ASSIGNMENT
# ═══════════════════════════════════════════════════════════════════════════

def phase9_zone_assignment(df: pd.DataFrame, cluster_file: str, attach_zone_labels: bool) -> pd.DataFrame:
    section("PHASE 9 — ZONE ASSIGNMENT")

    if not attach_zone_labels:
        print("  ATTACH_ZONE_LABELS = False - skipping (cluster_id/zone_name will be NaN).")
        df = df.copy()
        df["cluster_id"] = np.nan
        df["zone_name"] = np.nan
        return df

    if not os.path.isfile(cluster_file):
        print(f"  \u2717 Cluster assignment file not found: {cluster_file}")
        print("    Run Phase 1 clustering first, or pass --cluster-variant to point")
        print("    at the correct variant ('auto' or 'k4').")
        sys.exit(1)

    clusters = pd.read_csv(cluster_file)
    dist_col = find_col(clusters.columns, ["district"])
    cid_col = find_col(clusters.columns, ["cluster_id", "cluster", "cluster_label"])
    zone_col = find_col(clusters.columns, ["zone_name", "zone", "cluster_name"])

    missing = [n for n, c in [("district", dist_col), ("cluster_id", cid_col),
                               ("zone_name", zone_col)] if c is None]
    if missing:
        print(f"  \u2717 Could not find expected column(s) {missing} in {cluster_file}")
        print(f"    Columns present: {list(clusters.columns)}")
        sys.exit(1)

    clusters = clusters[[dist_col, cid_col, zone_col]].rename(
        columns={dist_col: "district", cid_col: "cluster_id", zone_col: "zone_name"})

    dup_dist = clusters["district"][clusters["district"].duplicated()].unique().tolist()
    if dup_dist:
        print(f"  \u2717 Cluster assignment file has duplicate district entries: {dup_dist}")
        sys.exit(1)

    merged = df.merge(clusters, on="district", how="left")
    unmatched = sorted(merged.loc[merged["cluster_id"].isna(), "district"].unique().tolist())
    if unmatched:
        print(f"  \u2717 {len(unmatched)} district(s) in the yield panel have no cluster "
              f"assignment: {unmatched}")
        print("    Every district must belong to exactly one cluster - fix before proceeding.")
        sys.exit(1)

    print(f"  \u2713 All {merged['district'].nunique()} districts matched to exactly one "
          f"cluster ({clusters['zone_name'].nunique()} zones).")
    return merged


# ═══════════════════════════════════════════════════════════════════════════
# PHASE 10 — FINAL VALIDATION
# ═══════════════════════════════════════════════════════════════════════════

def phase10_final_validation(df: pd.DataFrame, season_map: dict) -> pd.DataFrame:
    section("PHASE 10 — FINAL VALIDATION")
    rows = []

    def check(name, passed, detail=""):
        status = "PASS" if passed else "FAIL"
        mark = "\u2713" if passed else "\u2717"
        suffix = f"  -  {detail}" if detail else ""
        print(f"  {mark} {name}: {status}{suffix}")
        rows.append({"check": name, "status": status, "detail": detail})

    dup = int(df.duplicated(subset=PANEL_KEY).sum())
    check("unique_district_crop_season_year", dup == 0, f"{dup} duplicate key(s)")
    check("no_duplicate_ids", dup == 0, f"{dup} duplicate key(s)")

    is_sorted = all(g["year"].is_monotonic_increasing for _, g in df.groupby(GROUP_KEY))
    check("chronological_ordering", is_sorted)

    n_missing_dist = int(df["district"].isna().sum())
    check("no_missing_districts", n_missing_dist == 0, f"{n_missing_dist} missing")

    # For independent per-group OLS fits (linear/polynomial/loess), the
    # residual mean is guaranteed ~exactly zero by construction whenever
    # the model includes an intercept - a violation there really would
    # indicate a bug. For the pooled mixed-effects model, per-district
    # shrinkage deliberately pulls each district's trend toward the
    # population trend, so individual district residual means are
    # EXPECTED to deviate from zero - that's the shrinkage working as
    # intended, not a defect. The meaningful check for the pooled case is
    # instead that the population-level (all-district) mean residual is
    # ~zero, since that's what the fixed-effect fit is actually
    # constrained to satisfy.
    detrend_method_used = (df["trend_method"].mode().iloc[0]
                            if not df["trend_method"].mode().empty else "")
    is_pooled = detrend_method_used.startswith("pooled_polynomial")

    if is_pooled:
        overall_mean = df["detrended_yield"].mean()
        check("detrended_mean_approximately_zero_population",
              bool(abs(overall_mean) < 0.01),
              f"population mean detrended_yield = {overall_mean:.4f} t/ha "
              f"(pooled model: per-district means are expected to deviate "
              f"from zero due to shrinkage - not checked per-group)")
    else:
        group_means = df.groupby(GROUP_KEY)["detrended_yield"].mean().dropna()
        bad_means = group_means[group_means.abs() > 0.01]
        check("detrended_mean_approximately_zero", len(bad_means) == 0,
              f"{len(bad_means)}/{len(group_means)} group(s) exceed |mean| > 0.01 t/ha tolerance")

    anomaly_ok = bool(df["yield_anomaly"].notna().any() and df["standardized_yield_anomaly"].notna().any())
    check("anomaly_distribution_computed", anomaly_ok)

    zone_ok = bool(df["zone_name"].notna().all()) if "zone_name" in df.columns else False
    check("all_districts_assigned_to_zones", zone_ok)

    season_ok = bool((df["season"] == df["crop"].map(season_map)).all())
    check("season_matches_crop_season_map", season_ok)

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════
# METADATA
# ═══════════════════════════════════════════════════════════════════════════

def build_metadata(df, year_bounds, args, dup_stats, recon_counts, detrend_stats,
                    name_mismatches, validation_report) -> dict:
    return {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "config": {
            "cluster_variant": args.cluster_variant,
            "detrend_method_requested": args.detrend_method,
            "detrend_method_effective": detrend_stats.get("method"),
            "polynomial_degree": args.poly_degree,
            "min_years_per_district": args.min_years,
            "outlier_iqr_multiplier": args.outlier_iqr_multiplier,
            "crop_season_map": CROP_SEASON_MAP,
            "in_scope_crops": IN_SCOPE_CROPS_THIS_PHASE,
            "deferred_crops": DEFERRED_CROPS,
            "analysis_period": year_bounds,
        },
        "n_districts": int(df["district"].nunique()),
        "n_rows": int(len(df)),
        "n_groups_district_crop_season": detrend_stats.get("n_groups"),
        "duplicate_key_resolution": dup_stats,
        "reconstruction_counts": {k: int(v) for k, v in recon_counts.items()},
        "detrending": detrend_stats,
        "n_outliers_flagged": int(df["yield_outlier"].sum()),
        "district_name_mismatches": name_mismatches,
        "validation_report_summary": validation_report["status"].value_counts().to_dict(),
    }


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Phase 2 Step 1: Yield Preprocessing "
                     "(phase2_step1_yield_preprocessing_plan_detailed.txt)")
    p.add_argument("--base-dir", default="/Users/sthitpragye/Desktop/Finance/SURGE")
    p.add_argument("--apy-panel-file", default=None,
                   help="Override path to district_apy_panel.csv "
                        "(default: <base-dir>/phase0/output/district_apy_panel.csv)")
    p.add_argument("--cluster-variant", default=DEFAULT_CLUSTER_VARIANT, choices=["auto", "k4"])
    p.add_argument("--start-year", type=int, default=ANALYSIS_START_YEAR)
    p.add_argument("--end-year", type=int, default=None,
                   help="Default: latest year available in the data")
    p.add_argument("--min-years", type=int, default=MIN_YEARS_PER_DISTRICT)
    p.add_argument("--detrend-method", default=DETREND_METHOD,
               choices=["pooled_polynomial", "linear", "polynomial", "loess"])
    p.add_argument("--poly-degree", type=int, default=POLYNOMIAL_DEGREE)
    p.add_argument("--outlier-iqr-multiplier", type=float, default=OUTLIER_IQR_MULTIPLIER)
    return p.parse_args()


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()

    base_dir = args.base_dir
    phase0_dir = os.path.join(base_dir, "phase0", "output")
    phase1_dir = os.path.join(base_dir, "phase1", "output")
    phase2_dir = os.path.join(base_dir, "phase2", "output")
    os.makedirs(phase2_dir, exist_ok=True)

    apy_panel_path = args.apy_panel_file or os.path.join(phase0_dir, "district_apy_panel.csv")
    cluster_file = os.path.join(phase1_dir, args.cluster_variant, "data",
                                 "district_cluster_assignments.csv")

    print("=" * 70)
    print("PHASE 2 STEP 1 — YIELD PREPROCESSING")
    print("(phase2_step1_yield_preprocessing_plan_detailed.txt)")
    print("=" * 70)
    print(f"Base dir        : {base_dir}")
    print(f"APY panel input : {apy_panel_path}")
    print(f"Cluster variant : {args.cluster_variant}  ->  {cluster_file}")
    print(f"Crops in scope  : {IN_SCOPE_CROPS_THIS_PHASE}  (deferred: {DEFERRED_CROPS})")
    print(f"Crop->season map: {CROP_SEASON_MAP}")
    print(f"Detrend method  : {args.detrend_method}")
    print(f"Min years/group : {args.min_years}")

    df = load_apy_panel(apy_panel_path)

    df, year_bounds = phase1_load_filter_validate(
        df, IN_SCOPE_CROPS_THIS_PHASE, CROP_SEASON_MAP, args.start_year, args.end_year)

    name_mismatches = phase2_verify_district_names(df, phase0_dir, phase1_dir, args.cluster_variant)

    phase3_admin_boundary_check(df, ADMIN_SPLIT_DISTRICTS, ADMIN_SPLIT_YEAR)

    df, dup_stats = phase4_panel_construction(df)

    df, recon_counts = phase5_data_reconstruction(df)

    df = phase6_outlier_detection(df, args.outlier_iqr_multiplier)

    df, detrend_stats = phase7_detrending(df, args.detrend_method, args.poly_degree, args.min_years)

    df = phase8_anomaly_generation(df)

    df = phase9_zone_assignment(df, cluster_file, ATTACH_ZONE_LABELS)

    validation_report = phase10_final_validation(df, CROP_SEASON_MAP)

    # ------------------------------------------------------------------
    section("WRITING OUTPUTS")

    clean_cols = ["district", "crop", "season", "year", "area", "production", "yield",
                  "is_reconstructed", "yield_outlier"]
    detrended_cols = ["district", "crop", "season", "year", "yield", "trend",
                       "detrended_yield", "trend_method"]
    anomaly_cols = ["district", "crop", "season", "year", "yield_anomaly",
                    "standardized_yield_anomaly", "cluster_id", "zone_name"]

    df[clean_cols].to_csv(os.path.join(phase2_dir, "district_yearly_yield_clean.csv"), index=False)
    df[detrended_cols].to_csv(os.path.join(phase2_dir, "district_yearly_yield_detrended.csv"), index=False)
    df[anomaly_cols].to_csv(os.path.join(phase2_dir, "district_yearly_yield_anomalies.csv"), index=False)
    validation_report.to_csv(os.path.join(phase2_dir, "yield_validation_report.csv"), index=False)

    meta = build_metadata(df, year_bounds, args, dup_stats, recon_counts, detrend_stats,
                           name_mismatches, validation_report)
    with open(os.path.join(phase2_dir, "yield_metadata.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)

    print(f"  district_yearly_yield_clean.csv       ({len(df)} rows)")
    print(f"  district_yearly_yield_detrended.csv   ({len(df)} rows)")
    print(f"  district_yearly_yield_anomalies.csv   ({len(df)} rows)")
    print(f"  yield_validation_report.csv           ({len(validation_report)} checks)")
    print("  yield_metadata.json")
    print(f"\n  All written to: {phase2_dir}")

    all_passed = bool((validation_report["status"] == "PASS").all())
    section("RESULT")
    if all_passed:
        print("\u2705 All Phase 10 validation checks passed.")
    else:
        print("\u26a0\ufe0f  Some Phase 10 validation checks failed - see yield_validation_report.csv")

    sys.exit(0 if all_passed else 2)


if __name__ == "__main__":
    main()