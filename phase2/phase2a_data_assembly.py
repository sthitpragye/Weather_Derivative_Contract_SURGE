"""
phase2a_data_assembly.py

Implements PHASE 2A — Data Assembly & Correlation Screening, per the
phase2a plan. Produces the district-year weather-yield modeling dataset
and the correlation-screening evidence used to select predictors for
Phase 2B (linear baseline), 2C (tree-based), and 2D (EVT / tail risk).

No predictive model is fit here — only the dataset and screening
evidence.

Phases
------
  1. Load & Validate Inputs
  2. Seasonal Weather Aggregation (crop-year-aware, Oct-Mar window)
  3. Merge & Zone Attachment
  4. Correlation Screening (contemporaneous, lagged, zone-wise)
  5. Predictor Screening Report
  6. Validation

Inputs
------
  phase2/output/district_yearly_yield_clean/detrended/anomalies.csv
  phase0/output/district_monthly_weather.csv
  phase0/output/district_monthly_spi.csv
  phase1/output/<variant>/data/district_cluster_assignments.csv

Outputs
-------
  phase2/output/weather_yield_dataset.csv
  phase2/output/correlation_pearson.csv
  phase2/output/correlation_spearman.csv
  phase2/output/correlation_lagged.csv
  phase2/output/correlation_by_zone.csv
  phase2/output/predictor_screening_report.csv
  phase2/output/weather_yield_dataset_metadata.json

Usage
-----
  python phase2a_data_assembly.py
  python phase2a_data_assembly.py --base-dir /path/to/SURGE --run auto
"""

import argparse
import datetime
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════

BASE_DIR = "/Users/sthitpragye/Desktop/Finance/SURGE"
RUN      = "k4"     # must match the folder clustering.py wrote to

CROP = "Wheat"

# Rabi season window: Oct (of crop_year) through Mar (of crop_year + 1)
EARLY_MONTHS = [10, 11, 12]      # Oct-Dec  -> vernalization window
LATE_MONTHS  = [1, 2, 3]         # Jan-Mar  -> grain-fill window
FULL_MONTHS  = EARLY_MONTHS + LATE_MONTHS

# Districts excluded by name, not silently dropped by a NaN filter.
# Gautam Buddha Nagar: pre-2018 data gap makes it an unresolved
# clustering/data-quality anomaly per Phase 1.
# EXCLUDED_DISTRICTS = ["Gautam Buddha Nagar"]
EXCLUDED_DISTRICTS = [" "]

SIGNIFICANCE_ALPHA = 0.05


# ═══════════════════════════════════════════════════════════════════════
# PATHS
# ═══════════════════════════════════════════════════════════════════════

def build_paths(base_dir: str, run: str) -> dict:
    p2_in  = os.path.join(base_dir, "phase2", "output")
    p0     = os.path.join(base_dir, "phase0", "output")
    p1     = os.path.join(base_dir, "phase1", "output", run, "data")
    out    = os.path.join(base_dir, "phase2", "output")
    os.makedirs(out, exist_ok=True)

    return {
        # Primary (nested) location for the yield anomaly panel.
        "anomalies":      os.path.join(p2_in, "district_yearly_yield_clean",
                                       "detrended", "anomalies.csv"),
        # Legacy/flat fallback locations (seen in older output/ folders where
        # yield prep wrote three separate flat CSVs directly into phase2/output/
        # instead of the nested anomalies.csv this script expects by default).
        "anomalies_flat":         os.path.join(p2_in, "district_yearly_yield_anomalies.csv"),
        "yield_detrended_flat":   os.path.join(p2_in, "district_yearly_yield_detrended.csv"),
        "yield_clean_flat":       os.path.join(p2_in, "district_yearly_yield_clean.csv"),

        "monthly_weather":os.path.join(p0, "district_monthly_weather.csv"),
        "monthly_spi":    os.path.join(p0, "district_monthly_spi.csv"),
        "cluster_assign": os.path.join(p1, "district_cluster_assignments.csv"),

        "dataset":        os.path.join(out, "weather_yield_dataset.csv"),
        "corr_pearson":   os.path.join(out, "correlation_pearson.csv"),
        "corr_spearman":  os.path.join(out, "correlation_spearman.csv"),
        "corr_lagged":    os.path.join(out, "correlation_lagged.csv"),
        "corr_by_zone":   os.path.join(out, "correlation_by_zone.csv"),
        "screening":      os.path.join(out, "predictor_screening_report.csv"),
        "metadata":       os.path.join(out, "weather_yield_dataset_metadata.json"),
    }


REQUIRED_ANOMALY_COLS = ["district", "crop_year", "detrended_yield",
                         "yield_anomaly", "standardized_yield_anomaly"]


def _load_yield_anomalies(paths: dict) -> pd.DataFrame:
    """Load the yield-anomaly panel, trying the nested (preferred) location
    first and falling back to a flat legacy layout (up to three separate
    CSVs, merged on district+crop_year) if the nested file isn't present.
    Hard-fails with a clear message if neither layout yields all required
    columns — never silently proceeds with a partial panel."""

    if os.path.isfile(paths["anomalies"]):
        df = pd.read_csv(paths["anomalies"])
        print(f"  Loaded yield anomalies (nested layout) ← {paths['anomalies']}")
        missing = [c for c in REQUIRED_ANOMALY_COLS if c not in df.columns]
        if missing:
            print(f"\nERROR: {paths['anomalies']} is missing required columns: {missing}")
            sys.exit(1)
        return df

    print(f"  NOTE: nested anomalies.csv not found at {paths['anomalies']}")
    print(f"  Falling back to flat legacy layout in phase2/output/ ...")

    flat_candidates = [paths["anomalies_flat"], paths["yield_detrended_flat"],
                       paths["yield_clean_flat"]]
    frames = []
    for p in flat_candidates:
        if os.path.isfile(p):
            f = pd.read_csv(p)
            f["district"] = f["district"].astype(str).str.strip()
            print(f"    Found: {p}  ({len(f)} rows, columns: {list(f.columns)})")
            frames.append(f)

    if not frames:
        print(f"\nERROR: no yield-anomaly source found. Checked:")
        for p in [paths["anomalies"]] + flat_candidates:
            print(f"    {p}")
        sys.exit(1)

    # Merge all found flat files on (district, crop_year) — later files'
    # columns win on overlap only if the earlier value is null, so we don't
    # silently overwrite a populated column with an all-NaN one from a
    # differently-scoped file.
    merged = frames[0]
    key_candidates = ["crop_year", "year"]
    key = next((k for k in key_candidates if k in merged.columns), None)
    if key is None:
        print(f"\nERROR: first flat yield file has neither 'crop_year' nor 'year' "
              f"column to merge on: {list(merged.columns)}")
        sys.exit(1)
    if key == "year":
        merged = merged.rename(columns={"year": "crop_year"})

    for f in frames[1:]:
        f_key = "crop_year" if "crop_year" in f.columns else ("year" if "year" in f.columns else None)
        if f_key is None:
            print(f"    WARNING: skipping a flat file with no crop_year/year column.")
            continue
        if f_key == "year":
            f = f.rename(columns={"year": "crop_year"})
        merged = merged.merge(f, on=["district", "crop_year"], how="outer",
                              suffixes=("", "_dupe"))
        dupe_cols = [c for c in merged.columns if c.endswith("_dupe")]
        if dupe_cols:
            merged = merged.drop(columns=dupe_cols)

    missing = [c for c in REQUIRED_ANOMALY_COLS if c not in merged.columns]
    if missing:
        print(f"\nERROR: after merging flat legacy yield files, still missing "
              f"required columns: {missing}")
        print(f"  Available columns: {list(merged.columns)}")
        print(f"  Update REQUIRED_ANOMALY_COLS handling or check the flat files' "
              f"column names before proceeding.")
        sys.exit(1)

    print(f"  Assembled yield anomaly panel from flat legacy files: "
          f"{len(merged)} rows, {merged['district'].nunique()} districts")
    return merged


def section(title: str) -> None:
    bar = "=" * 70
    print(f"\n{bar}\n{title}\n{bar}")


def subsection(title: str) -> None:
    print(f"\n  ── {title}")


def check_input(path: str, label: str) -> None:
    if not os.path.isfile(path):
        print(f"\nERROR: {label} not found at:\n  {path}")
        sys.exit(1)


# ═══════════════════════════════════════════════════════════════════════
# PHASE 1 — LOAD & VALIDATE INPUTS
# ═══════════════════════════════════════════════════════════════════════

def phase1_load_and_validate(paths: dict) -> tuple:
    section("PHASE 1 — LOAD & VALIDATE INPUTS")

    for key, label in [("monthly_weather", "monthly weather"),
                        ("monthly_spi", "monthly SPI"),
                        ("cluster_assign", "cluster assignments")]:
        check_input(paths[key], label)

    anomalies = _load_yield_anomalies(paths)
    weather   = pd.read_csv(paths["monthly_weather"])
    spi       = pd.read_csv(paths["monthly_spi"])
    clusters  = pd.read_csv(paths["cluster_assign"])

    for df in (anomalies, weather, spi, clusters):
        df["district"] = df["district"].astype(str).str.strip()

    print(f"  Yield anomalies : {len(anomalies):,} rows, "
          f"{anomalies['district'].nunique()} districts")
    print(f"  Monthly weather : {len(weather):,} rows, "
          f"{weather['district'].nunique()} districts")
    print(f"  Monthly SPI     : {len(spi):,} rows, "
          f"{spi['district'].nunique()} districts")
    print(f"  Cluster assign. : {len(clusters):,} rows, "
          f"{clusters['district'].nunique()} districts")

    # ── Step 6: exclude Gautam Buddha Nagar explicitly ─────────────────
    subsection("Excluding named districts (documented, not silently dropped)")
    for label, df_name, df in [("anomalies", "anomalies", anomalies),
                                ("weather", "weather", weather),
                                ("spi", "spi", spi),
                                ("clusters", "clusters", clusters)]:
        pass  # exclusion applied below, after we know pre-exclusion counts

    excl_counts = {}
    for name, df in [("anomalies", anomalies), ("monthly_weather", weather),
                      ("monthly_spi", spi), ("cluster_assign", clusters)]:
        n_before = df["district"].nunique()
        excl_counts[name] = int((df["district"].isin(EXCLUDED_DISTRICTS)).sum())

    anomalies = anomalies[~anomalies["district"].isin(EXCLUDED_DISTRICTS)].copy()
    weather   = weather[~weather["district"].isin(EXCLUDED_DISTRICTS)].copy()
    spi       = spi[~spi["district"].isin(EXCLUDED_DISTRICTS)].copy()
    clusters  = clusters[~clusters["district"].isin(EXCLUDED_DISTRICTS)].copy()

    for name, cnt in excl_counts.items():
        print(f"    {name:16s}: excluded {cnt} row(s) for {EXCLUDED_DISTRICTS}")

    # ── Step 4: district-name consistency, hard-fail on mismatch ───────
    subsection("Validating district-name consistency across sources")
    d_anom = set(anomalies["district"].unique())
    d_wthr = set(weather["district"].unique())
    d_spi  = set(spi["district"].unique())
    d_clus = set(clusters["district"].unique())

    all_sets = {"anomalies": d_anom, "monthly_weather": d_wthr,
                "monthly_spi": d_spi, "cluster_assign": d_clus}
    union_all = set().union(*all_sets.values())

    mismatch_report = {}
    for name, s in all_sets.items():
        missing_here = sorted(union_all - s)
        if missing_here:
            mismatch_report[name] = missing_here

    if mismatch_report:
        print("\n  ERROR: district-name mismatch across sources "
              "(hard-fail per standing project rule — no silent drop/impute):")
        for name, missing_here in mismatch_report.items():
            print(f"    {name} is missing: {missing_here}")
        print("\n  Resolve via the appropriate name crosswalk before proceeding.")
        sys.exit(1)
    else:
        print(f"    ✓ All {len(union_all)} districts present and consistently "
              f"named across all four sources.")

    # ── Step 5: every yield-panel crop_year has a corresponding weather
    #     window available (Oct crop_year through Mar crop_year+1) ─────
    subsection("Validating weather-window coverage per (district, crop_year)")
    weather["year"] = weather["year"].astype(int)
    weather["month"] = weather["month"].astype(int)

    missing_windows = []
    for _, row in anomalies[["district", "crop_year"]].drop_duplicates().iterrows():
        d, cy = row["district"], int(row["crop_year"])
        early = weather[(weather["district"] == d) & (weather["year"] == cy)
                        & (weather["month"].isin(EARLY_MONTHS))]
        late  = weather[(weather["district"] == d) & (weather["year"] == cy + 1)
                        & (weather["month"].isin(LATE_MONTHS))]
        if len(early) < len(EARLY_MONTHS) or len(late) < len(LATE_MONTHS):
            missing_windows.append((d, cy))

    if missing_windows:
        print(f"    NOTE: {len(missing_windows)} (district, crop_year) pairs have "
              f"incomplete Oct-Mar weather coverage; these rows will be dropped "
              f"in Phase 3 (documented, not imputed):")
        preview = missing_windows[:10]
        for d, cy in preview:
            print(f"      {d}, crop_year={cy}")
        if len(missing_windows) > 10:
            print(f"      ... and {len(missing_windows) - 10} more")
    else:
        print("    ✓ Every (district, crop_year) has full Oct-Mar weather coverage.")

    return anomalies, weather, spi, clusters, missing_windows


# ═══════════════════════════════════════════════════════════════════════
# PHASE 2 — SEASONAL WEATHER AGGREGATION
# ═══════════════════════════════════════════════════════════════════════

def _season_slice(monthly: pd.DataFrame, district: str, crop_year: int,
                  months: list, year_offset_map: dict) -> pd.DataFrame:
    """Return monthly rows for `district` covering `months`, using the
    correct absolute year for each month per year_offset_map
    (month -> 0 if it falls in crop_year, 1 if it falls in crop_year+1)."""
    frames = []
    for m in months:
        yr = crop_year + year_offset_map[m]
        frames.append(monthly[(monthly["district"] == district)
                              & (monthly["year"] == yr)
                              & (monthly["month"] == m)])
    if frames:
        return pd.concat(frames, ignore_index=True)
    return pd.DataFrame(columns=monthly.columns)


def phase2_seasonal_aggregation(weather: pd.DataFrame, spi: pd.DataFrame,
                                 anomalies: pd.DataFrame) -> pd.DataFrame:
    section("PHASE 2 — SEASONAL WEATHER AGGREGATION")

    # Oct/Nov/Dec belong to crop_year; Jan/Feb/Mar belong to crop_year+1
    year_offset = {10: 0, 11: 0, 12: 0, 1: 1, 2: 1, 3: 1}

    spi["year"] = spi["year"].astype(int)
    spi["month"] = spi["month"].astype(int)

    weather_col_map = {
        "rainfall": ("monthly_rainfall", "sum"),
        "hdd18":    ("HDD_18", "sum"),
        "rainy":    ("rainy_days", "sum"),
        "heavy":    ("heavy_rain_days", "sum") if "heavy_rain_days" in weather.columns else None,
        "tmax":     ("avg_tmax", "mean"),
        "tmin":     ("avg_tmin", "mean"),
        "tmean":    ("avg_tmean", "mean"),
    }

    rows = []
    pairs = anomalies[["district", "crop_year"]].drop_duplicates()
    print(f"  Aggregating seasonal weather for {len(pairs)} (district, crop_year) pairs...")

    for _, r in pairs.iterrows():
        d, cy = r["district"], int(r["crop_year"])

        full_w  = _season_slice(weather, d, cy, FULL_MONTHS, year_offset)
        full_s  = _season_slice(spi, d, cy, FULL_MONTHS, year_offset)

        if full_w.empty or full_w["month"].nunique() < len(FULL_MONTHS):
            continue  # incomplete coverage -> dropped in Phase 3, not here

        rec = {"district": d, "crop_year": cy}
        rec["seasonal_rainfall"]       = full_w["monthly_rainfall"].sum()
        rec["seasonal_tmax"]           = full_w["avg_tmax"].mean()
        rec["seasonal_tmin"]           = full_w["avg_tmin"].mean()
        rec["seasonal_tmean"]          = full_w["avg_tmean"].mean()
        rec["seasonal_hdd18"]          = full_w["HDD_18"].sum() if "HDD_18" in full_w.columns else np.nan
        rec["seasonal_rainy_days"]     = full_w["rainy_days"].sum() if "rainy_days" in full_w.columns else np.nan
        # rec["seasonal_heavy_rain_days"]= (full_w["heavy_rain_days"].sum() if "heavy_rain_days" in full_w.columns else np.nan)
        rec["seasonal_spi1"]           = full_s["SPI1"].mean() if not full_s.empty and "SPI1" in full_s.columns else np.nan
        rec["seasonal_spi3"]           = full_s["SPI3"].mean() if not full_s.empty and "SPI3" in full_s.columns else np.nan

        # Early/late window aggregates, used later for lagged correlation
        early_w = _season_slice(weather, d, cy, EARLY_MONTHS, year_offset)
        late_w  = _season_slice(weather, d, cy, LATE_MONTHS, year_offset)
        early_s = _season_slice(spi, d, cy, EARLY_MONTHS, year_offset)
        late_s  = _season_slice(spi, d, cy, LATE_MONTHS, year_offset)

        window_months = {"early": EARLY_MONTHS, "late": LATE_MONTHS}

        for label, w, s in [("early", early_w, early_s), ("late", late_w, late_s)]:
            complete = (not w.empty) and (w["month"].nunique() == len(window_months[label]))

            rec[f"{label}_rainfall"] = w["monthly_rainfall"].sum() if complete else np.nan
            rec[f"{label}_tmax"]     = w["avg_tmax"].mean() if complete else np.nan
            rec[f"{label}_tmin"]     = w["avg_tmin"].mean() if complete else np.nan
            rec[f"{label}_tmean"]    = w["avg_tmean"].mean() if complete else np.nan
            rec[f"{label}_hdd18"]    = (w["HDD_18"].sum() if complete and "HDD_18" in w.columns else np.nan)
            rec[f"{label}_spi1"]     = (s["SPI1"].mean() if complete and not s.empty and "SPI1" in s.columns else np.nan)
            rec[f"{label}_spi3"]     = (s["SPI3"].mean() if complete and not s.empty and "SPI3" in s.columns else np.nan)

        rows.append(rec)

    seasonal = pd.DataFrame(rows)
    print(f"  Seasonal aggregates built: {len(seasonal)} (district, crop_year) rows")
    return seasonal


# ═══════════════════════════════════════════════════════════════════════
# PHASE 3 — MERGE & ZONE ATTACHMENT
# ═══════════════════════════════════════════════════════════════════════

def phase3_merge_and_attach(seasonal: pd.DataFrame, anomalies: pd.DataFrame,
                            clusters: pd.DataFrame, paths: dict) -> pd.DataFrame:
    section("PHASE 3 — MERGE & ZONE ATTACHMENT")

    merged = anomalies.drop(columns=["cluster_id", "zone_name"], errors="ignore").merge(seasonal,on=["district", "crop_year"], how="inner")
    print(f"  After merge with seasonal weather: {len(merged)} rows "
          f"(from {len(anomalies)} yield-anomaly rows)")

    n_dropped = len(anomalies) - len(merged)
    if n_dropped > 0:
        print(f"    NOTE: {n_dropped} rows dropped for incomplete seasonal "
              f"weather coverage (documented, not imputed).")

    cluster_cols = ["district", "cluster_id", "zone_name"]
    cluster_cols = [c for c in cluster_cols if c in clusters.columns]
    merged = merged.merge(clusters[cluster_cols], on="district", how="left")

    unmatched = merged[merged["zone_name"].isna()]["district"].unique()
    if len(unmatched) > 0:
        print(f"\n  ERROR: {len(unmatched)} district(s) have no zone_name after "
              f"attaching cluster assignments: {sorted(unmatched)}")
        sys.exit(1)
    print(f"  ✓ Every row has a zone_name attached.")

    merged.to_csv(paths["dataset"], index=False)
    print(f"  Saved → {paths['dataset']}")
    return merged


# ═══════════════════════════════════════════════════════════════════════
# PHASE 4 — CORRELATION SCREENING
# ═══════════════════════════════════════════════════════════════════════

FULL_PREDICTORS = ["seasonal_rainfall", "seasonal_tmax", "seasonal_tmin",
                   "seasonal_tmean", "seasonal_hdd18", "seasonal_spi1",
                   "seasonal_spi3", "seasonal_rainy_days"]

TARGETS = ["yield_anomaly", "standardized_yield_anomaly"]


def _corr_pair(x: pd.Series, y: pd.Series) -> dict:
    valid = pd.concat([x, y], axis=1).dropna()
    if len(valid) < 5:
        return {"pearson_r": np.nan, "pearson_p": np.nan,
                "spearman_rho": np.nan, "spearman_p": np.nan, "n_obs": len(valid)}
    pr, pp = stats.pearsonr(valid.iloc[:, 0], valid.iloc[:, 1])
    sr, sp = stats.spearmanr(valid.iloc[:, 0], valid.iloc[:, 1])
    return {"pearson_r": pr, "pearson_p": pp,
            "spearman_rho": sr, "spearman_p": sp, "n_obs": len(valid)}


def phase4_correlation_screening(df: pd.DataFrame, paths: dict) -> tuple:
    section("PHASE 4 — CORRELATION SCREENING")

    predictors = [c for c in FULL_PREDICTORS if c in df.columns]

    # ── 4.1 Contemporaneous (pooled) ────────────────────────────────
    subsection("4.1 Contemporaneous correlation (pooled)")
    pearson_rows, spearman_rows = [], []
    for pred in predictors:
        for target in TARGETS:
            r = _corr_pair(df[pred], df[target])
            base = {"predictor": pred, "target": target, "n_obs": r["n_obs"]}
            pearson_rows.append({**base, "pearson_r": r["pearson_r"], "pearson_p": r["pearson_p"]})
            spearman_rows.append({**base, "spearman_rho": r["spearman_rho"], "spearman_p": r["spearman_p"]})

    pearson_df  = pd.DataFrame(pearson_rows)
    spearman_df = pd.DataFrame(spearman_rows)
    pearson_df.to_csv(paths["corr_pearson"], index=False)
    spearman_df.to_csv(paths["corr_spearman"], index=False)
    print(f"    Saved → {paths['corr_pearson']}")
    print(f"    Saved → {paths['corr_spearman']}")

    # ── 4.2 Lagged (early / late / full) ────────────────────────────
    subsection("4.2 Lagged correlation (early / late / full)")
    lagged_rows = []
    base_names = ["rainfall", "tmax", "tmin", "tmean", "hdd18", "spi1", "spi3"]

    for base_name in base_names:
        for window, prefix in [("early", "early"), ("late", "late"), ("full", "seasonal")]:
            col = f"{prefix}_{base_name}"
            if col not in df.columns:
                continue
            for target in TARGETS:
                r = _corr_pair(df[col], df[target])
                lagged_rows.append({
                    "district_pool": "all",
                    "predictor": base_name,
                    "window": window,
                    "target": target,
                    "pearson_r": r["pearson_r"], "pearson_p": r["pearson_p"],
                    "spearman_rho": r["spearman_rho"], "spearman_p": r["spearman_p"],
                    "n_obs": r["n_obs"],
                })

    lagged_df = pd.DataFrame(lagged_rows)
    lagged_df.to_csv(paths["corr_lagged"], index=False)
    print(f"    Saved → {paths['corr_lagged']}")

    # ── 4.3 Zone-wise ────────────────────────────────────────────────
    subsection("4.3 Zone-wise correlation")
    zone_rows = []
    for zone, grp in df.groupby("zone_name"):
        for pred in predictors:
            for target in TARGETS:
                r = _corr_pair(grp[pred], grp[target])
                zone_rows.append({
                    "zone_name": zone, "predictor": pred, "target": target,
                    "pearson_r": r["pearson_r"], "pearson_p": r["pearson_p"],
                    "spearman_rho": r["spearman_rho"], "spearman_p": r["spearman_p"],
                    "n_obs": r["n_obs"],
                })

    zone_df = pd.DataFrame(zone_rows)
    zone_df.to_csv(paths["corr_by_zone"], index=False)
    print(f"    Saved → {paths['corr_by_zone']}")

    return pearson_df, spearman_df, lagged_df, zone_df


# ═══════════════════════════════════════════════════════════════════════
# PHASE 5 — PREDICTOR SCREENING REPORT
# ═══════════════════════════════════════════════════════════════════════

def phase5_screening_report(df: pd.DataFrame, pearson_df: pd.DataFrame,
                            spearman_df: pd.DataFrame, lagged_df: pd.DataFrame,
                            zone_df: pd.DataFrame, paths: dict) -> pd.DataFrame:
    section("PHASE 5 — PREDICTOR SCREENING REPORT")

    # zone_n_districts / zone_n_obs: single source of truth, computed once.
    zone_sizes = df.groupby("zone_name").agg(
        zone_n_districts=("district", "nunique"),
        zone_n_obs=("district", "size"),
    ).reset_index()

    predictors = [c for c in FULL_PREDICTORS if c in df.columns]
    rows = []

    for zone, zsize_row in zone_sizes.set_index("zone_name").iterrows():
        for pred in predictors:
            zone_pred = zone_df[(zone_df["zone_name"] == zone) & (zone_df["predictor"] == pred)]
            lag_pred  = lagged_df[lagged_df["predictor"] == pred.replace("seasonal_", "")]

            candidates = []
            for _, r in zone_pred.iterrows():
                candidates.append(("full", abs(r["pearson_r"]) if pd.notna(r["pearson_r"]) else 0,
                                   abs(r["spearman_rho"]) if pd.notna(r["spearman_rho"]) else 0,
                                   r["pearson_p"], r["spearman_p"]))
            for _, r in lag_pred.iterrows():
                candidates.append((r["window"], abs(r["pearson_r"]) if pd.notna(r["pearson_r"]) else 0,
                                   abs(r["spearman_rho"]) if pd.notna(r["spearman_rho"]) else 0,
                                   r["pearson_p"], r["spearman_p"]))

            if not candidates:
                continue

            best = max(candidates, key=lambda c: max(c[1], c[2]))
            window, abs_pr, abs_sr, pp, sp = best
            signal_strength = max(abs_pr, abs_sr)
            significant = bool((pd.notna(pp) and pp < SIGNIFICANCE_ALPHA) or
                               (pd.notna(sp) and sp < SIGNIFICANCE_ALPHA))

            if signal_strength >= 0.3 and significant:
                if abs_sr > abs_pr + 0.1:
                    flag = "retain_nonlinear_candidate"
                else:
                    flag = "retain"
            else:
                flag = "weak_signal"

            rows.append({
                "zone_name": zone,
                "predictor": pred,
                "signal_strength": round(signal_strength, 4),
                "significant_at_05": significant,
                "recommended_window": window,
                "screening_flag": flag,
                "zone_n_districts": int(zsize_row["zone_n_districts"]),
                "zone_n_obs": int(zsize_row["zone_n_obs"]),
            })

    screening_df = pd.DataFrame(rows).sort_values(["zone_name", "predictor"]).reset_index(drop=True)
    screening_df.to_csv(paths["screening"], index=False)
    print(f"  Saved → {paths['screening']}")

    subsection("Screening summary")
    print(screening_df["screening_flag"].value_counts().to_string())

    return screening_df


# ═══════════════════════════════════════════════════════════════════════
# PHASE 6 — VALIDATION
# ═══════════════════════════════════════════════════════════════════════

def phase6_validation(df: pd.DataFrame, screening_df: pd.DataFrame,
                      zone_df: pd.DataFrame) -> bool:
    section("PHASE 6 — VALIDATION")
    all_passed = True

    def ok(msg):
        print(f"  ✓ {msg}")

    def bad(msg):
        nonlocal all_passed
        print(f"  ✗ {msg}")
        all_passed = False

    dup = df.duplicated(subset=["district", "crop_year"]).sum()
    ok("One row per (district, crop, crop_year).") if dup == 0 else \
        bad(f"{dup} duplicate (district, crop, crop_year) rows.")

    dupe_cols = df.columns[df.columns.duplicated()].tolist()
    ok("No duplicate columns.") if not dupe_cols else bad(f"Duplicate columns: {dupe_cols}")

    no_zone = df["zone_name"].isna().sum()
    ok("Every district has a zone_name.") if no_zone == 0 else \
        bad(f"{no_zone} rows missing zone_name.")

    predictors = [c for c in FULL_PREDICTORS if c in df.columns]
    zones = df["zone_name"].unique()
    expected = len(predictors) * len(zones)
    actual = len(screening_df[["zone_name", "predictor"]].drop_duplicates())
    if actual >= expected * 0.9:  # allow for predictors with no variance in a thin zone
        ok(f"Correlation outputs cover predictors × zones "
           f"({actual}/{expected} combinations present).")
    else:
        bad(f"Correlation coverage incomplete: {actual}/{expected} combinations.")

    subsection("Missing-value counts per weather column post-merge")
    miss = df[predictors].isna().sum()
    miss = miss[miss > 0]
    print(miss.to_string() if not miss.empty else "    None")

    return all_passed


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Phase 2A — data assembly & correlation screening")
    parser.add_argument("--base-dir", default=BASE_DIR)
    parser.add_argument("--run", default=RUN,
                         help="Clustering run/folder name under phase1/output/ (e.g. 'auto', 'k4')")
    args = parser.parse_args()

    paths = build_paths(args.base_dir, args.run)

    print("\n" + "=" * 70)
    print("PHASE 2A — DATA ASSEMBLY & CORRELATION SCREENING")
    print("=" * 70)

    anomalies, weather, spi, clusters, missing_windows = phase1_load_and_validate(paths)
    seasonal = phase2_seasonal_aggregation(weather, spi, anomalies)
    merged = phase3_merge_and_attach(seasonal, anomalies, clusters, paths)
    pearson_df, spearman_df, lagged_df, zone_df = phase4_correlation_screening(merged, paths)
    screening_df = phase5_screening_report(merged, pearson_df, spearman_df, lagged_df, zone_df, paths)
    passed = phase6_validation(merged, screening_df, zone_df)

    meta = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "crop": CROP,
        "excluded_districts": EXCLUDED_DISTRICTS,
        "n_rows": int(len(merged)),
        "n_districts": int(merged["district"].nunique()),
        "n_zones": int(merged["zone_name"].nunique()),
        "crop_year_range": [int(merged["crop_year"].min()), int(merged["crop_year"].max())],
        "n_incomplete_weather_windows_dropped": len(missing_windows),
        "predictors_screened": [c for c in FULL_PREDICTORS if c in merged.columns],
        "validation_passed": passed,
    }
    with open(paths["metadata"], "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\n  Saved → {paths['metadata']}")

    section("PHASE 2A COMPLETE" if passed else "PHASE 2A COMPLETE (WITH VALIDATION WARNINGS)")
    print(f"""
  Dataset  : {paths['dataset']}
  Shape    : {len(merged)} rows × {merged.shape[1]} columns
  Districts: {merged['district'].nunique()}
  Zones    : {sorted(merged['zone_name'].unique())}

  Next step -> Phase 2B (linear/panel regression baseline), reading
  predictor_screening_report.csv for the retain / retain_nonlinear_candidate
  predictor list.
""")
    return merged


if __name__ == "__main__":
    main()