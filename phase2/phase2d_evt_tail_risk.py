"""
phase2d_evt_tail_risk.py

Implements PHASE 2D — Extreme Value & Tail Risk Analysis.

Characterizes the tail behavior of the weather indices most strongly
linked to yield (from Phase 2A/2B/2C): how severe and how frequent
extreme droughts/deficits/excesses are historically. GARCH is
deliberately not used here (see plan rationale — annual-frequency,
short panels are ill-suited to variance-recursion models); EVT (GEV /
GPD) is used instead, since strike-setting needs "how severe is a
1-in-N-year event", not "does variance cluster".

Inputs
------
  phase2/output/weather_yield_dataset.csv
  phase2/output/predictor_screening_report.csv
  phase2/output/nonlinear_vs_linear_cv_comparison.csv   (Phase 2C)
  phase0/output/district_monthly_weather.csv             (optional, for POT)
  phase0/output/district_monthly_spi.csv                 (optional, for POT)

Outputs
-------
  phase2/output/arch_lm_test_results.csv
  phase2/output/evt_distribution_parameters.csv
  phase2/output/evt_return_levels.csv
  phase2/output/evt_goodness_of_fit.csv
  phase2/output/evt_tail_risk_summary.csv

Usage
-----
  python phase2d_evt_tail_risk.py
  python phase2d_evt_tail_risk.py --base-dir /path/to/SURGE
"""

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.diagnostic import het_arch
from statsmodels.tools import add_constant

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════

BASE_DIR = "/Users/sthitpragye/Desktop/Finance/SURGE"
CROP = "Wheat"
RANDOM_STATE = 42

RETURN_PERIODS = [5, 10, 20, 50]     # years; 50 is extrapolation beyond ~20yr record
N_BOOTSTRAP = 300                    # for return-level CIs; lower to ~100-150 if slow

# Direction: which tail is damaging for each predictor family.
# low_index_damaging  -> fit GEV to the NEGATED series (models the left/low tail)
# high_index_damaging -> fit GEV directly (models the right/high tail)
LOW_INDEX_DAMAGING_KEYWORDS  = ["rainfall", "spi"]
HIGH_INDEX_DAMAGING_KEYWORDS = ["tmax", "tmean", "hdd"]

# Thin-sample flag thresholds — same criteria Phase 2C already applies,
# so a zone flagged there is flagged here too.
THIN_SAMPLE_MIN_DISTRICTS = 10
THIN_SAMPLE_MIN_YEARS = 20

POT_PERCENTILE = {"low": 10, "high": 90}   # percentile threshold for POT, by direction


def build_paths(base_dir: str) -> dict:
    p2 = os.path.join(base_dir, "phase2", "output")
    p0 = os.path.join(base_dir, "phase0", "output")
    os.makedirs(p2, exist_ok=True)
    return {
        "dataset":     os.path.join(p2, "weather_yield_dataset.csv"),
        "screening":   os.path.join(p2, "predictor_screening_report.csv"),
        "cv_compare":  os.path.join(p2, "nonlinear_vs_linear_cv_comparison.csv"),
        "monthly_weather": os.path.join(p0, "district_monthly_weather.csv"),
        "monthly_spi":     os.path.join(p0, "district_monthly_spi.csv"),
        "corr_by_zone": os.path.join(p2, "correlation_by_zone.csv"),
        "arch_lm":     os.path.join(p2, "arch_lm_test_results.csv"),
        "evt_params":  os.path.join(p2, "evt_distribution_parameters.csv"),
        "evt_returns": os.path.join(p2, "evt_return_levels.csv"),
        "evt_gof":     os.path.join(p2, "evt_goodness_of_fit.csv"),
        "evt_summary": os.path.join(p2, "evt_tail_risk_summary.csv"),
    }


def section(title: str) -> None:
    bar = "=" * 70
    print(f"\n{bar}\n{title}\n{bar}")


def subsection(title: str) -> None:
    print(f"\n  ── {title}")


def check_input(path: str, label: str, required: bool = True) -> bool:
    exists = os.path.isfile(path)
    if not exists and required:
        print(f"\nERROR: {label} not found at:\n  {path}")
        sys.exit(1)
    return exists


def _direction_for(predictor: str, zone: str, zone_df: pd.DataFrame) -> str:
    p = predictor.lower()
    # HDD is physically unambiguous (more cold-degree-days = more stress on
    # wheat) — don't let a noisy small-sample correlation override this.
    if "hdd" in p:
        return "high_index_damaging"

    row = zone_df[(zone_df["zone_name"] == zone) & (zone_df["predictor"] == predictor)]
    if row.empty or pd.isna(row["pearson_r"].iloc[0]):
        p_low = p
        if any(k in p_low for k in LOW_INDEX_DAMAGING_KEYWORDS):
            return "low_index_damaging"
        return "high_index_damaging"
    r = row["pearson_r"].iloc[0]
    return "high_index_damaging" if r < 0 else "low_index_damaging"


# ═══════════════════════════════════════════════════════════════════════
# INPUT LOADING & CANDIDATE SELECTION
# ═══════════════════════════════════════════════════════════════════════

def load_inputs(paths: dict) -> tuple:
    section("LOADING INPUTS")

    check_input(paths["dataset"], "weather_yield_dataset.csv")
    check_input(paths["screening"], "predictor_screening_report.csv")
    check_input(paths["cv_compare"], "nonlinear_vs_linear_cv_comparison.csv")
    check_input(paths["corr_by_zone"], "correlation_by_zone.csv")   # NEW

    df = pd.read_csv(paths["dataset"])
    df = df[df["crop"] == CROP].copy()
    screening = pd.read_csv(paths["screening"])
    cv_compare = pd.read_csv(paths["cv_compare"])
    corr_by_zone = pd.read_csv(paths["corr_by_zone"])   # NEW

    have_monthly = (check_input(paths["monthly_weather"], "monthly weather", required=False)
                    and check_input(paths["monthly_spi"], "monthly SPI", required=False))
    monthly_weather = pd.read_csv(paths["monthly_weather"]) if have_monthly else None
    monthly_spi = pd.read_csv(paths["monthly_spi"]) if have_monthly else None
    if not have_monthly:
        print("  NOTE: monthly weather/SPI files not found — POT robustness "
              "cross-check (Phase 2, step 2.2) will be skipped; GEV block-maxima "
              "results are unaffected.")

    print(f"  Seasonal dataset: {len(df)} rows, {df['zone_name'].nunique()} zones")

    screened = set(screening.loc[screening["screening_flag"].isin(
        ["retain", "retain_nonlinear_candidate"]), "predictor"].unique())
    candidates = sorted([c for c in screened if any(
        c == f"seasonal_{k}" or k in c for k in
        ["rainfall", "tmax", "tmean", "tmin", "hdd", "spi1", "spi3"])])
    candidates = [c for c in candidates if c in df.columns]

    print(f"  Candidate indices for tail-profiling: {candidates}")

    return df, screening, cv_compare, corr_by_zone, candidates, monthly_weather, monthly_spi


# ═══════════════════════════════════════════════════════════════════════
# PHASE 1 — HETEROSKEDASTICITY DIAGNOSTIC (ARCH-LM)
# ═══════════════════════════════════════════════════════════════════════

def phase1_arch_lm(df: pd.DataFrame, candidates: list, paths: dict) -> pd.DataFrame:
    section("PHASE 1 — HETEROSKEDASTICITY DIAGNOSTIC (ARCH-LM)")

    rows = []
    for zone, grp in df.groupby("zone_name"):
        for pred in candidates:
            series = (grp.groupby("crop_year")[pred].mean()
                     .sort_index().dropna())
            if len(series) < 8:
                rows.append({"zone_name": zone, "predictor": pred,
                            "arch_lm_stat": np.nan, "arch_lm_pvalue": np.nan,
                            "n_obs": len(series), "flag": "insufficient_obs"})
                continue

            y = series.values
            x = np.arange(len(y))
            X = add_constant(x)
            # AR(1): regress y_t on y_{t-1}
            y_t, y_lag = y[1:], y[:-1]
            try:
                ar1 = OLS(y_t, add_constant(y_lag)).fit()
                lm_stat, lm_p, f_stat, f_p = het_arch(ar1.resid, nlags=1)
                flag = "significant" if lm_p < 0.05 else "not_significant"
            except Exception:
                lm_stat, lm_p, flag = np.nan, np.nan, "fit_failed"

            rows.append({"zone_name": zone, "predictor": pred,
                        "arch_lm_stat": lm_stat, "arch_lm_pvalue": lm_p,
                        "n_obs": len(series), "flag": flag})

    arch_df = pd.DataFrame(rows)
    arch_df.to_csv(paths["arch_lm"], index=False)
    print(f"  Saved → {paths['arch_lm']}")

    n_sig = (arch_df["flag"] == "significant").sum()
    print(f"  {n_sig}/{len(arch_df)} zone-index combinations flagged significant "
          f"(diagnostic only — reported as a Phase 4 pricing caveat, no GARCH fit).")

    return arch_df


# ═══════════════════════════════════════════════════════════════════════
# PHASE 2 — DISTRIBUTION FITTING FOR EXTREMES
# ═══════════════════════════════════════════════════════════════════════

def _fit_gev(annual_series: np.ndarray, direction: str) -> dict:
    series = -annual_series if direction == "low_index_damaging" else annual_series
    if len(series) < 8:
        return {"xi": np.nan, "mu": np.nan, "sigma": np.nan, "n_obs": len(series), "aic": np.nan}
    try:
        xi, mu, sigma = stats.genextreme.fit(series)
        loglik = np.sum(stats.genextreme.logpdf(series, xi, loc=mu, scale=sigma))
        aic = 2 * 3 - 2 * loglik

        # Sanity guard: a GEV fit whose implied return level is wildly
        # outside the observed data range (or whose shape parameter is
        # extreme) indicates a degenerate fit, not a real tail estimate.
        obs_range = series.max() - series.min()
        implied_10yr = _gev_return_level(xi, mu, sigma, 10)
        if obs_range > 0 and abs(implied_10yr - series.mean()) > 20 * obs_range:
            return {"xi": np.nan, "mu": np.nan, "sigma": np.nan,
                    "n_obs": len(series), "aic": np.nan,
                    "degenerate_fit_flag": True}

        return {"xi": xi, "mu": mu, "sigma": sigma, "n_obs": len(series), "aic": aic}
    except Exception:
        return {"xi": np.nan, "mu": np.nan, "sigma": np.nan, "n_obs": len(series), "aic": np.nan}


def _fit_gpd(monthly_series: np.ndarray, direction: str) -> dict:
    """Peaks-Over-Threshold: fit GPD to exceedances above/below a percentile threshold."""
    series = -monthly_series if direction == "low_index_damaging" else monthly_series
    series = series[~np.isnan(series)]
    if len(series) < 20:
        return {"xi": np.nan, "threshold": np.nan, "sigma": np.nan, "n_obs": 0, "aic": np.nan}

    pct = POT_PERCENTILE["low" if direction == "low_index_damaging" else "high"]
    threshold = np.percentile(series, pct if direction == "high_index_damaging" else 100 - pct)
    # For low_index_damaging we negated the series, so "high" exceedance in
    # negated-space corresponds to the original low tail; use the 90th pct
    # of the negated series as the exceedance threshold either way.
    threshold = np.percentile(series, 90)
    exceedances = series[series > threshold] - threshold
    if len(exceedances) < 10:
        return {"xi": np.nan, "threshold": threshold, "sigma": np.nan,
                "n_obs": len(exceedances), "aic": np.nan}
    try:
        xi, loc, sigma = stats.genpareto.fit(exceedances, floc=0)
        loglik = np.sum(stats.genpareto.logpdf(exceedances, xi, loc=0, scale=sigma))
        aic = 2 * 2 - 2 * loglik
        return {"xi": xi, "threshold": threshold, "sigma": sigma,
                "n_obs": len(exceedances), "aic": aic}
    except Exception:
        return {"xi": np.nan, "threshold": threshold, "sigma": np.nan,
                "n_obs": len(exceedances), "aic": np.nan}


def phase2_distribution_fitting(df: pd.DataFrame, candidates: list, corr_by_zone: pd.DataFrame,
                                monthly_weather, monthly_spi, paths: dict) -> pd.DataFrame:
    section("PHASE 2 — DISTRIBUTION FITTING FOR EXTREMES")

    rows = []
    for zone, grp in df.groupby("zone_name"):
        for pred in candidates:
            direction = _direction_for(pred, zone, corr_by_zone) 

            district_gevs = []
            for district, dgrp in grp.groupby("district"):
                d_annual = dgrp.groupby("crop_year")[pred].mean().sort_index().dropna().values
                d_gev = _fit_gev(d_annual, direction)
                if pd.notna(d_gev["xi"]):
                    district_gevs.append(d_gev)

            if district_gevs:
                gev = {
                    "xi":    float(np.mean([g["xi"] for g in district_gevs])),
                    "mu":    float(np.mean([g["mu"] for g in district_gevs])),
                    "sigma": float(np.mean([g["sigma"] for g in district_gevs])),
                    "n_obs": int(np.sum([g["n_obs"] for g in district_gevs])),
                    "aic":   float(np.mean([g["aic"] for g in district_gevs if pd.notna(g["aic"])])),
                }

                # NEW: re-check the AGGREGATED zone-level fit against the zone's own
                # historical range. The per-district guard in _fit_gev only checks
                # each district individually before averaging — it can't catch a
                # degenerate result produced by averaging xi/mu/sigma across
                # heterogeneous districts.
                zone_annual = (grp.groupby("crop_year")[pred].mean()
                            .sort_index().dropna())
                zone_series = -zone_annual.values if direction == "low_index_damaging" else zone_annual.values
                obs_range = zone_series.max() - zone_series.min() if len(zone_series) else 0
                implied_10yr = _gev_return_level(gev["xi"], gev["mu"], gev["sigma"], 10)
                if obs_range > 0 and abs(implied_10yr - zone_series.mean()) > 20 * obs_range:
                    print(f"    WARNING: {zone}/{pred} aggregated zone-level GEV is degenerate "
                        f"(implied 10yr level far outside historical range) — flagging NaN "
                        f"instead of emitting an extrapolated strike.")
                    gev = {"xi": np.nan, "mu": np.nan, "sigma": np.nan,
                        "n_obs": gev["n_obs"], "aic": np.nan}
            else:
                gev = {"xi": np.nan, "mu": np.nan, "sigma": np.nan, "n_obs": 0, "aic": np.nan}

            rows.append({"zone_name": zone, "predictor": pred, "direction": direction,
                        "method": "gev", "xi": gev["xi"], "mu_or_threshold": gev["mu"],
                        "sigma": gev["sigma"], "n_obs": gev["n_obs"], "aic": gev["aic"]})

            # POT robustness cross-check, only where monthly data is available
            # and the predictor is rainfall/SPI-family (per the plan).
            base_name = pred.replace("seasonal_", "")
            monthly_col_map = {"rainfall": ("monthly_rainfall", monthly_weather),
                               "spi1": ("SPI1", monthly_spi), "spi3": ("SPI3", monthly_spi)}
            if monthly_weather is not None and base_name in monthly_col_map:
                col, src = monthly_col_map[base_name]
                if src is not None and col in src.columns:
                    zone_districts = grp["district"].unique()
                    monthly_vals = src[src["district"].isin(zone_districts)][col].dropna().values
                    gpd = _fit_gpd(monthly_vals, direction)
                    rows.append({"zone_name": zone, "predictor": pred, "direction": direction,
                                "method": "gpd", "xi": gpd["xi"],
                                "mu_or_threshold": gpd.get("threshold", np.nan),
                                "sigma": gpd["sigma"], "n_obs": gpd["n_obs"], "aic": gpd["aic"]})

        print(f"  {zone}: fitted {len(candidates)} predictor(s)")

    evt_df = pd.DataFrame(rows)
    evt_df.to_csv(paths["evt_params"], index=False)
    print(f"\n  Saved → {paths['evt_params']}")
    return evt_df


# ═══════════════════════════════════════════════════════════════════════
# PHASE 3 — RETURN LEVEL / RETURN PERIOD ESTIMATION
# ═══════════════════════════════════════════════════════════════════════

def _gev_return_level(xi: float, mu: float, sigma: float, return_period: int) -> float:
    p = 1.0 / return_period
    return float(stats.genextreme.ppf(1 - p, xi, loc=mu, scale=sigma))


def _bootstrap_ci(annual: np.ndarray, direction: str, return_period: int,
                  n_boot: int = N_BOOTSTRAP) -> tuple:
    rng = np.random.RandomState(RANDOM_STATE)
    levels = []
    series = -annual if direction == "low_index_damaging" else annual
    n = len(series)
    if n < 8:
        return np.nan, np.nan
    for _ in range(n_boot):
        sample = rng.choice(series, size=n, replace=True)
        try:
            xi, mu, sigma = stats.genextreme.fit(sample)
            lvl = _gev_return_level(xi, mu, sigma, return_period)
            if direction == "low_index_damaging":
                lvl = -lvl
            levels.append(lvl)
        except Exception:
            continue
    if not levels:
        return np.nan, np.nan
    return float(np.percentile(levels, 2.5)), float(np.percentile(levels, 97.5))


def phase3_return_levels(df: pd.DataFrame, evt_df: pd.DataFrame, candidates: list,
                         paths: dict) -> pd.DataFrame:
    section("PHASE 3 — RETURN LEVEL / RETURN PERIOD ESTIMATION")

    rows = []
    gev_rows = evt_df[evt_df["method"] == "gev"]

    for _, r in gev_rows.iterrows():
        zone, pred, direction = r["zone_name"], r["predictor"], r["direction"]
        xi, mu, sigma = r["xi"], r["mu_or_threshold"], r["sigma"]
        if pd.isna(xi):
            continue

        annual = (df[df["zone_name"] == zone].groupby("crop_year")[pred]
                 .mean().sort_index().dropna().values)

        for rp in RETURN_PERIODS:
            level = _gev_return_level(xi, mu, sigma, rp)
            if direction == "low_index_damaging":
                level = -level
            ci_lo, ci_hi = _bootstrap_ci(annual, direction, rp)

            extrapolated = rp > len(annual)
            rows.append({
                "zone_name": zone, "predictor": pred, "direction": direction,
                "return_period_years": rp, "return_level": level,
                "ci_lower": ci_lo, "ci_upper": ci_hi,
                "extrapolated_beyond_record": bool(extrapolated), "n_obs": len(annual),
            })
        print(f"  {zone} / {pred}: return levels computed for {RETURN_PERIODS}")

    ret_df = pd.DataFrame(rows)
    ret_df.to_csv(paths["evt_returns"], index=False)
    print(f"\n  Saved → {paths['evt_returns']}")
    return ret_df


# ═══════════════════════════════════════════════════════════════════════
# PHASE 4 — HISTORICAL VS THEORETICAL TAIL COMPARISON
# ═══════════════════════════════════════════════════════════════════════

def phase4_goodness_of_fit(df: pd.DataFrame, evt_df: pd.DataFrame,
                           ret_df: pd.DataFrame, paths: dict) -> pd.DataFrame:
    section("PHASE 4 — HISTORICAL VS THEORETICAL TAIL COMPARISON")

    rows = []
    gev_rows = evt_df[evt_df["method"] == "gev"]

    for _, r in gev_rows.iterrows():
        zone, pred, direction = r["zone_name"], r["predictor"], r["direction"]
        xi, mu, sigma = r["xi"], r["mu_or_threshold"], r["sigma"]
        if pd.isna(xi):
            continue

        annual = (df[df["zone_name"] == zone].groupby("crop_year")[pred]
                 .mean().sort_index().dropna().values)
        series = -annual if direction == "low_index_damaging" else annual

        try:
            ks_stat, ks_p = stats.kstest(series, "genextreme", args=(xi, mu, sigma))
        except Exception:
            ks_stat, ks_p = np.nan, np.nan

        n = len(annual)
        for rp in RETURN_PERIODS:
            level_rows = ret_df[(ret_df["zone_name"] == zone) & (ret_df["predictor"] == pred)
                                & (ret_df["return_period_years"] == rp)]
            if level_rows.empty:
                continue
            level = level_rows["return_level"].iloc[0]

            if direction == "low_index_damaging":
                empirical_exceedances = int((annual <= level).sum())
            else:
                empirical_exceedances = int((annual >= level).sum())

            theoretical_expected = n / rp

            rows.append({
                "zone_name": zone, "predictor": pred, "return_period_years": rp,
                "empirical_exceedances": empirical_exceedances,
                "theoretical_expected": round(theoretical_expected, 2),
                "ks_statistic": ks_stat, "ks_pvalue": ks_p,
            })

    gof_df = pd.DataFrame(rows)
    gof_df.to_csv(paths["evt_gof"], index=False)
    print(f"  Saved → {paths['evt_gof']}")
    return gof_df


# ═══════════════════════════════════════════════════════════════════════
# PHASE 5 — TAIL RISK SUMMARY PER ZONE-INDEX
# ═══════════════════════════════════════════════════════════════════════

def phase5_tail_risk_summary(df: pd.DataFrame, evt_df: pd.DataFrame, ret_df: pd.DataFrame,
                             arch_df: pd.DataFrame, screening: pd.DataFrame, paths: dict) -> pd.DataFrame:
    section("PHASE 5 — TAIL RISK SUMMARY PER ZONE-INDEX")

    zone_sizes = screening[["zone_name", "zone_n_districts", "zone_n_obs"]].drop_duplicates().set_index("zone_name")

    rows = []
    gev_rows = evt_df[evt_df["method"] == "gev"]

    for _, r in gev_rows.iterrows():
        zone, pred, direction, xi = r["zone_name"], r["predictor"], r["direction"], r["xi"]
        if pd.isna(xi):
            continue

        annual_years = df[df["zone_name"] == zone]["crop_year"].nunique()
        n_districts = int(zone_sizes.loc[zone, "zone_n_districts"]) if zone in zone_sizes.index else np.nan

        sev_10 = ret_df[(ret_df["zone_name"] == zone) & (ret_df["predictor"] == pred)
                        & (ret_df["return_period_years"] == 10)]["return_level"]
        sev_20 = ret_df[(ret_df["zone_name"] == zone) & (ret_df["predictor"] == pred)
                        & (ret_df["return_period_years"] == 20)]["return_level"]

        arch_flag = arch_df[(arch_df["zone_name"] == zone) & (arch_df["predictor"] == pred)]["flag"]
        arch_flag = arch_flag.iloc[0] if not arch_flag.empty else "not_computed"

        tail_shape = ("heavy_tailed" if xi > 0.1 else
                      "bounded" if xi < -0.1 else "light_tailed")

        thin_sample_flag = bool(
            (pd.notna(n_districts) and n_districts < THIN_SAMPLE_MIN_DISTRICTS) or
            annual_years < THIN_SAMPLE_MIN_YEARS
        )

        rows.append({
            "crop": CROP, "zone_name": zone, "predictor": pred, "direction": direction,
            "severity_at_1in10": sev_10.iloc[0] if not sev_10.empty else np.nan,
            "severity_at_1in20": sev_20.iloc[0] if not sev_20.empty else np.nan,
            "tail_shape": tail_shape, "xi": xi,
            "arch_lm_flag": arch_flag,
            "thin_sample_flag": thin_sample_flag,
            "zone_n_districts": n_districts,
            "zone_n_years": annual_years,
        })

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(paths["evt_summary"], index=False)
    print(f"  Saved → {paths['evt_summary']}")
    print(f"\n{summary_df.to_string(index=False)}")

    n_thin = summary_df["thin_sample_flag"].sum() if not summary_df.empty else 0
    print(f"\n  {n_thin}/{len(summary_df)} zone-index rows carry thin_sample_flag=True "
          f"(wide bootstrap CIs on severity_at_1in10/1in20 for these are expected, "
          f"not narrowed or hidden).")

    return summary_df


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Phase 2D — extreme value & tail risk analysis")
    parser.add_argument("--base-dir", default=BASE_DIR)
    args = parser.parse_args()

    paths = build_paths(args.base_dir)

    print("\n" + "=" * 70)
    print("PHASE 2D — EXTREME VALUE & TAIL RISK ANALYSIS")
    print("=" * 70)

    df, screening, cv_compare, corr_by_zone, candidates, monthly_weather, monthly_spi = load_inputs(paths)

    if not candidates:
        print("\nERROR: no candidate indices to profile. Check Phase 2A screening flags.")
        sys.exit(1)

    arch_df = phase1_arch_lm(df, candidates, paths)
    evt_df = phase2_distribution_fitting(df, candidates, corr_by_zone, monthly_weather, monthly_spi, paths)
    ret_df = phase3_return_levels(df, evt_df, candidates, paths)
    gof_df = phase4_goodness_of_fit(df, evt_df, ret_df, paths)
    summary_df = phase5_tail_risk_summary(df, evt_df, ret_df, arch_df, screening, paths)

    section("PHASE 2D COMPLETE")
    print(f"""
  Outputs → {os.path.dirname(paths['evt_summary'])}
    arch_lm_test_results.csv
    evt_distribution_parameters.csv
    evt_return_levels.csv
    evt_goodness_of_fit.csv
    evt_tail_risk_summary.csv

  Next step -> Phase 2E (model reconciliation & index selection), which
  consolidates this with Phase 2B/2C into selected_weather_indices.csv.
""")
    return summary_df


if __name__ == "__main__":
    main()