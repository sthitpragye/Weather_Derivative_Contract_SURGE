"""
phase4_pricing.py

Implements PHASE 4 — Pricing, per phase4_pricing_plan.txt.

Prices every active Phase 3 contract using two independent methods —
historical burn analysis and Monte Carlo simulation — and reconciles
them, rather than trusting either method alone.

Resolved decisions (see plan doc for full rationale):
  1. Burn window: full 2006-2025 sample (thin data everywhere; a
     shorter window would make Zone_1's 6-district burn analysis
     nearly meaningless).
  2. Monte Carlo draws: ONE simulated index value per zone per
     iteration, applied to all districts in that zone (matches
     Phase 2D's zone-level EVT fit — simulating independently per
     district would fabricate cross-district independence the
     underlying model never claimed). Only tick_size/cap differ by
     district (via price), so per-district payout uses the same
     simulated zone-level draw.
  3. Iterations: 50,000 per zone.
  4. Loading/margin: OUT OF SCOPE. This script reports pure premium
     (expected payout) plus a bootstrap confidence interval only — no
     loading factor is invented. Loading is a downstream underwriting
     decision.

Item 3 (Zone_1 caveat, carried through to output): Zone_1's STRIKE came
from the tree model's PDP threshold (Phase 2E, model_type=segmented),
but its Monte Carlo SIMULATED DISTRIBUTION comes from a separately-
fitted GEV curve (Phase 2D). These are two different models describing
seasonal_tmin. A larger burn-vs-MC gap for Zone_1 than for Zones 2-4 is
expected, not necessarily a red flag — flagged explicitly in the output
notes rather than silently reconciled away.

Inputs
------
  phase3/output/contract_specifications.csv
  phase2/output/weather_yield_dataset.csv
  phase2/output/evt_distribution_parameters.csv

Outputs
-------
  phase4/output/burn_analysis_premiums.csv
  phase4/output/monte_carlo_premiums.csv
  phase4/output/premium_reconciliation.csv
  phase4/output/contract_pricing.csv            (FINAL)
  phase4/output/pricing_metadata.json

Usage
-----
  python phase4_pricing.py
  python phase4_pricing.py --base-dir /path/to/SURGE
  python phase4_pricing.py --mc-iterations 50000 --bootstrap-resamples 1000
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
CROP = "Wheat"
RANDOM_STATE = 42

# Decision 3
DEFAULT_MC_ITERATIONS = 50_000
# Item 2
DEFAULT_BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_CI_LOWER_PCT = 5
BOOTSTRAP_CI_UPPER_PCT = 95

# Decision 4 — flag if the two methods disagree by more than this
RECONCILIATION_FLAG_THRESHOLD_PCT = 25.0

# Maps a zone's selected_index to the column name in weather_yield_dataset.csv
INDEX_COLUMN_MAP = {
    "seasonal_rainfall": "seasonal_rainfall",
    "seasonal_tmax": "seasonal_tmax",
    "seasonal_tmin": "seasonal_tmin",
    "seasonal_tmean": "seasonal_tmean",
    "seasonal_hdd18": "seasonal_hdd18",
    "seasonal_spi1": "seasonal_spi1",
    "seasonal_spi3": "seasonal_spi3",
}


def build_paths(base_dir: str) -> dict:
    p2 = os.path.join(base_dir, "phase2", "output")
    p3 = os.path.join(base_dir, "phase3", "output")
    p4 = os.path.join(base_dir, "phase4", "output")
    os.makedirs(p4, exist_ok=True)
    return {
        "contracts": os.path.join(p3, "contract_specifications.csv"),
        "weather_yield": os.path.join(p2, "weather_yield_dataset.csv"),
        "evt_params": os.path.join(p2, "evt_distribution_parameters.csv"),

        "burn": os.path.join(p4, "burn_analysis_premiums.csv"),
        "mc": os.path.join(p4, "monte_carlo_premiums.csv"),
        "recon": os.path.join(p4, "premium_reconciliation.csv"),
        "final": os.path.join(p4, "contract_pricing.csv"),
        "metadata": os.path.join(p4, "pricing_metadata.json"),
    }


def section(title: str) -> None:
    bar = "=" * 70
    print(f"\n{bar}\n{title}\n{bar}")


def subsection(title: str) -> None:
    print(f"\n  ── {title}")


def check_input(path: str, label: str) -> None:
    if not os.path.isfile(path):
        print(f"\nERROR: {label} not found at:\n  {path}")
        print("Run the required upstream phase(s) first.")
        sys.exit(1)


# ═══════════════════════════════════════════════════════════════════════
# PHASE 4A — PAYOUT FUNCTION RECONSTRUCTION
# ═══════════════════════════════════════════════════════════════════════

def payout_function(index_value, strike, direction, tick_size, cap, floor=0.0):
    """Reconstructs the payout contract from Phase 3's stored terms.
    Used identically by burn analysis (4B) and Monte Carlo (4C) so both
    methods price the exact same contract.

    Vectorized: index_value may be a scalar or a numpy array.
    """
    index_value = np.asarray(index_value, dtype=float)

    if direction == "low_index_damaging":
        deviation = np.maximum(0.0, strike - index_value)
    elif direction == "high_index_damaging":
        deviation = np.maximum(0.0, index_value - strike)
    else:
        raise ValueError(f"Unrecognized direction: {direction!r}")

    payout = tick_size * deviation
    if cap is not None and not (isinstance(cap, float) and np.isnan(cap)):
        payout = np.minimum(payout, cap)
    payout = np.maximum(payout, floor)
    return payout


def _self_test_payout_function() -> None:
    """Hand-verified fixtures, per this project's stated testing practice."""
    assert payout_function(2.0, 3.0, "low_index_damaging", 100, 500) == 100.0
    assert payout_function(3.0, 3.0, "low_index_damaging", 100, 500) == 0.0
    assert payout_function(4.0, 3.0, "low_index_damaging", 100, 500) == 0.0
    assert payout_function(-3.0, 3.0, "low_index_damaging", 100, 500) == 500.0

    assert payout_function(3.0, 2.0, "high_index_damaging", 200, 1000) == 200.0
    assert payout_function(1.0, 2.0, "high_index_damaging", 200, 1000) == 0.0
    assert payout_function(10.0, 2.0, "high_index_damaging", 200, 1000) == 1000.0

    arr = np.array([1.0, 2.0, 3.0, 4.0])
    out = payout_function(arr, 2.0, "high_index_damaging", 100, 300)
    expected = np.array([0.0, 0.0, 100.0, 200.0])
    assert np.allclose(out, expected), f"vectorized mismatch: {out} vs {expected}"

    print("  \u2713 payout_function self-test passed (7 scalar cases + 1 vectorized case).")


# ═══════════════════════════════════════════════════════════════════════
# LOAD INPUTS
# ═══════════════════════════════════════════════════════════════════════

def load_inputs(paths: dict) -> dict:
    section("LOADING INPUTS")

    for key, label in [("contracts", "contract_specifications.csv"),
                        ("weather_yield", "weather_yield_dataset.csv"),
                        ("evt_params", "evt_distribution_parameters.csv")]:
        check_input(paths[key], label)

    data = {
        "contracts": pd.read_csv(paths["contracts"]),
        "weather_yield": pd.read_csv(paths["weather_yield"]),
        "evt_params": pd.read_csv(paths["evt_params"]),
    }

    for k, v in data.items():
        if "district" in v.columns:
            v["district"] = v["district"].astype(str).str.strip()
        print(f"  {k:16s}: {len(v)} rows")

    return data


# ═══════════════════════════════════════════════════════════════════════
# PHASE 4B — HISTORICAL BURN ANALYSIS
# ═══════════════════════════════════════════════════════════════════════

def phase4b_burn_analysis(contracts: pd.DataFrame, weather_yield: pd.DataFrame,
                          bootstrap_resamples: int, rng: np.random.RandomState) -> pd.DataFrame:
    section("PHASE 4B — HISTORICAL BURN ANALYSIS")

    active = contracts[~contracts["excluded"]].copy()
    rows = []

    for _, r in active.iterrows():
        zone, district = r["zone_name"], r["district"]
        selected_index = r["selected_index"]
        direction, strike = r["direction"], r["strike"]
        tick_size, cap, floor = r["tick_size"], r["cap"], r["floor"]

        col = INDEX_COLUMN_MAP.get(selected_index)
        if col is None or col not in weather_yield.columns:
            print(f"  {zone:10s} / {district:20s}  SKIPPED — no weather_yield_dataset.csv "
                  f"column for index {selected_index!r}.")
            rows.append({"zone_name": zone, "district": district,
                        "pure_premium_burn": np.nan, "burn_ci_lower": np.nan,
                        "burn_ci_upper": np.nan, "n_years_used": 0})
            continue

        series = weather_yield.loc[weather_yield["district"] == district, col].dropna().values
        n_years = len(series)

        if n_years < 3:
            print(f"  {zone:10s} / {district:20s}  SKIPPED — only {n_years} historical "
                  f"observation(s), too thin to burn-test.")
            rows.append({"zone_name": zone, "district": district,
                        "pure_premium_burn": np.nan, "burn_ci_lower": np.nan,
                        "burn_ci_upper": np.nan, "n_years_used": n_years})
            continue

        payouts = payout_function(series, strike, direction, tick_size, cap, floor)
        pure_premium = float(np.mean(payouts))

        # Item 2: bootstrap CI via resampling crop-years with replacement
        boot_means = np.empty(bootstrap_resamples)
        for i in range(bootstrap_resamples):
            resample = rng.choice(payouts, size=n_years, replace=True)
            boot_means[i] = resample.mean()
        ci_lower = float(np.percentile(boot_means, BOOTSTRAP_CI_LOWER_PCT))
        ci_upper = float(np.percentile(boot_means, BOOTSTRAP_CI_UPPER_PCT))

        rows.append({"zone_name": zone, "district": district,
                    "pure_premium_burn": pure_premium,
                    "burn_ci_lower": ci_lower, "burn_ci_upper": ci_upper,
                    "n_years_used": n_years})

    burn_df = pd.DataFrame(rows)
    for zone, grp in burn_df.groupby("zone_name"):
        valid = grp["pure_premium_burn"].dropna()
        if not valid.empty:
            print(f"  {zone:10s}  burn premium range across districts: "
                  f"{valid.min():.2f} - {valid.max():.2f} Rs/ha "
                  f"(n={len(valid)} districts, ~{grp['n_years_used'].median():.0f} years each)")
    return burn_df


# ═══════════════════════════════════════════════════════════════════════
# PHASE 4C — MONTE CARLO SIMULATION
# ═══════════════════════════════════════════════════════════════════════

def phase4c_monte_carlo(contracts: pd.DataFrame, evt_params: pd.DataFrame,
                        n_iterations: int, rng: np.random.RandomState) -> pd.DataFrame:
    section("PHASE 4C — MONTE CARLO SIMULATION")

    active = contracts[~contracts["excluded"]].copy()
    rows = []

    gev_params = evt_params[evt_params["method"] == "gev"]

    for zone, zone_grp in active.groupby("zone_name"):
        sample_row = zone_grp.iloc[0]
        selected_index, direction = sample_row["selected_index"], sample_row["direction"]

        param_row = gev_params[(gev_params["zone_name"] == zone)
                               & (gev_params["predictor"] == selected_index)]
        if param_row.empty:
            print(f"  {zone:10s}  SKIPPED — no GEV parameters found for "
                  f"{selected_index!r} in evt_distribution_parameters.csv.")
            for _, r in zone_grp.iterrows():
                rows.append({"zone_name": zone, "district": r["district"],
                            "pure_premium_mc": np.nan, "mc_std_error": np.nan,
                            "n_iterations": 0})
            continue

        xi = param_row["xi"].iloc[0]
        mu = param_row["mu_or_threshold"].iloc[0]
        sigma = param_row["sigma"].iloc[0]

        if pd.isna(xi) or pd.isna(mu) or pd.isna(sigma):
            print(f"  {zone:10s}  SKIPPED — GEV parameters contain NaN for "
                  f"{selected_index!r}.")
            for _, r in zone_grp.iterrows():
                rows.append({"zone_name": zone, "district": r["district"],
                            "pure_premium_mc": np.nan, "mc_std_error": np.nan,
                            "n_iterations": 0})
            continue

        # Draw from the fitted GEV. Per Phase 2D's own fitting convention,
        # the GEV was fit to the NEGATED series for low_index_damaging
        # predictors (models the left/low tail as a right tail) — negate
        # back to recover simulated values on the index's original scale.
        raw_draws = stats.genextreme.rvs(xi, loc=mu, scale=sigma,
                                         size=n_iterations, random_state=rng)
        simulated_index = -raw_draws if direction == "low_index_damaging" else raw_draws

        # Decision 2: ONE simulated zone-level series, applied to every
        # district in this zone with that district's own tick_size/cap —
        # not independent per-district draws.
        for _, r in zone_grp.iterrows():
            district = r["district"]
            strike, tick_size, cap, floor = r["strike"], r["tick_size"], r["cap"], r["floor"]

            payouts = payout_function(simulated_index, strike, direction, tick_size, cap, floor)
            pure_premium = float(np.mean(payouts))
            std_error = float(np.std(payouts, ddof=1) / np.sqrt(n_iterations))

            rows.append({"zone_name": zone, "district": district,
                        "pure_premium_mc": pure_premium, "mc_std_error": std_error,
                        "n_iterations": n_iterations})

        print(f"  {zone:10s}  simulated {n_iterations:,} draws from GEV(xi={xi:.3f}, "
              f"mu={mu:.3f}, sigma={sigma:.3f}) for {selected_index!r}, "
              f"applied to {len(zone_grp)} districts.")

    mc_df = pd.DataFrame(rows)
    for zone, grp in mc_df.groupby("zone_name"):
        valid = grp["pure_premium_mc"].dropna()
        if not valid.empty:
            print(f"  {zone:10s}  MC premium range across districts: "
                  f"{valid.min():.2f} - {valid.max():.2f} Rs/ha")
    return mc_df


# ═══════════════════════════════════════════════════════════════════════
# PHASE 4D — RECONCILIATION
# ═══════════════════════════════════════════════════════════════════════

def phase4d_reconciliation(burn_df: pd.DataFrame, mc_df: pd.DataFrame) -> pd.DataFrame:
    section("PHASE 4D — RECONCILIATION")

    merged = burn_df.merge(mc_df, on=["zone_name", "district"], how="outer")

    def _pct_diff(row):
        b, m = row["pure_premium_burn"], row["pure_premium_mc"]
        if pd.isna(b) or pd.isna(m) or m == 0:
            return np.nan
        return abs(b - m) / m * 100

    merged["pct_difference"] = merged.apply(_pct_diff, axis=1)
    merged["flagged_for_review"] = merged["pct_difference"] > RECONCILIATION_FLAG_THRESHOLD_PCT

    n_flagged = int(merged["flagged_for_review"].sum())
    n_comparable = int(merged["pct_difference"].notna().sum())
    print(f"  {n_flagged}/{n_comparable} district-contracts flagged for review "
          f"(burn vs. MC differ by > {RECONCILIATION_FLAG_THRESHOLD_PCT}%).")

    for zone, grp in merged.groupby("zone_name"):
        valid = grp["pct_difference"].dropna()
        if not valid.empty:
            print(f"  {zone:10s}  burn-vs-MC %% difference range: "
                  f"{valid.min():.1f}% - {valid.max():.1f}%")

    if "Zone_1" in merged["zone_name"].values:
        print("\n  NOTE: Zone_1's strike came from a PDP threshold (Phase 2E, "
              "model_type=segmented) while its Monte Carlo distribution comes "
              "from a separately-fitted GEV curve (Phase 2D) — a larger "
              "burn-vs-MC gap here than in Zones 2-4 is expected, per the "
              "plan doc's Item 3, not necessarily a data-quality problem.")

    return merged


# ═══════════════════════════════════════════════════════════════════════
# PHASE 4E — FINAL PRICING OUTPUT
# ═══════════════════════════════════════════════════════════════════════

def phase4e_final_output(contracts: pd.DataFrame, recon_df: pd.DataFrame,
                         paths: dict) -> pd.DataFrame:
    section("PHASE 4E — FINAL PRICING OUTPUT")

    keep_cols = ["crop", "zone_name", "district", "selected_index", "direction",
                "strike", "tick_size", "cap", "floor", "model_type",
                "excluded", "data_quality_note"]
    keep_cols = [c for c in keep_cols if c in contracts.columns]

    final_df = contracts[keep_cols].merge(recon_df, on=["zone_name", "district"], how="left")

    final_df["zone1_caveat"] = np.where(
        (final_df["zone_name"] == "Zone_1") & (~final_df["excluded"]),
        "Strike (PDP threshold) and MC distribution (GEV fit) come from "
        "different models — larger burn-vs-MC gap expected here, see plan doc.",
        None
    )

    final_cols = ["crop", "zone_name", "district", "selected_index", "direction",
                 "strike", "tick_size", "cap", "floor",
                 "pure_premium_burn", "burn_ci_lower", "burn_ci_upper", "n_years_used",
                 "pure_premium_mc", "mc_std_error", "n_iterations",
                 "pct_difference", "flagged_for_review",
                 "model_type", "excluded", "data_quality_note", "zone1_caveat"]
    final_cols = [c for c in final_cols if c in final_df.columns]
    final_df = final_df[final_cols].sort_values(["zone_name", "district"]).reset_index(drop=True)

    final_df.to_csv(paths["final"], index=False)
    print(f"  Saved FINAL OUTPUT -> {paths['final']}")

    return final_df


# ═══════════════════════════════════════════════════════════════════════
# PHASE 4F — VALIDATION
# ═══════════════════════════════════════════════════════════════════════

def phase4f_validation(final_df: pd.DataFrame, contracts: pd.DataFrame) -> bool:
    section("PHASE 4F — VALIDATION")
    all_passed = True

    def ok(msg):
        print(f"  \u2713 {msg}")

    def bad(msg):
        nonlocal all_passed
        print(f"  \u2717 {msg}")
        all_passed = False

    active_contracts = set(zip(contracts.loc[~contracts["excluded"], "zone_name"],
                               contracts.loc[~contracts["excluded"], "district"]))
    priced = set(zip(final_df.loc[~final_df["excluded"], "zone_name"],
                     final_df.loc[~final_df["excluded"], "district"]))
    missing = active_contracts - priced
    ok("Every active Phase 3 contract has a corresponding pricing row.") if not missing else \
        bad(f"{len(missing)} active contract(s) missing a pricing row: {missing}")

    active = final_df[~final_df["excluded"]]
    neg_burn = (active["pure_premium_burn"].dropna() < 0).sum()
    neg_mc = (active["pure_premium_mc"].dropna() < 0).sum()
    ok("No negative premiums (burn or MC).") if (neg_burn == 0 and neg_mc == 0) else \
        bad(f"{neg_burn} negative burn premium(s), {neg_mc} negative MC premium(s).")

    over_cap_burn = active[(active["pure_premium_burn"].notna()) &
                          (active["cap"].notna()) &
                          (active["pure_premium_burn"] > active["cap"] + 1e-6)]
    over_cap_mc = active[(active["pure_premium_mc"].notna()) &
                        (active["cap"].notna()) &
                        (active["pure_premium_mc"] > active["cap"] + 1e-6)]
    ok("Every premium is <= that district's cap.") if (over_cap_burn.empty and over_cap_mc.empty) else \
        bad(f"{len(over_cap_burn)} burn premium(s) and {len(over_cap_mc)} MC premium(s) "
            f"exceed the district's cap — payout_function's cap enforcement is broken.")

    excluded_rows = final_df[final_df["excluded"]]
    excluded_null = bool(excluded_rows.empty or
                        excluded_rows[["pure_premium_burn", "pure_premium_mc"]].isna().all().all())
    ok("Excluded districts carry null premiums, reason still visible.") if excluded_null else \
        bad("Excluded districts have non-null premiums — should be null.")

    ci_present = active["pure_premium_burn"].notna() & active["burn_ci_lower"].isna()
    ok("Every burn premium has a bootstrap CI (no bare point estimate).") if ci_present.sum() == 0 else \
        bad(f"{int(ci_present.sum())} burn premium(s) missing a bootstrap CI.")

    return all_passed


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Phase 4 — pricing (burn analysis + Monte Carlo)")
    parser.add_argument("--base-dir", default=BASE_DIR)
    parser.add_argument("--mc-iterations", type=int, default=DEFAULT_MC_ITERATIONS)
    parser.add_argument("--bootstrap-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    args = parser.parse_args()

    paths = build_paths(args.base_dir)
    rng = np.random.RandomState(RANDOM_STATE)

    print("\n" + "=" * 70)
    print("PHASE 4 — PRICING (BURN ANALYSIS + MONTE CARLO)")
    print("=" * 70)

    section("PHASE 4A — PAYOUT FUNCTION RECONSTRUCTION")
    _self_test_payout_function()

    data = load_inputs(paths)
    contracts = data["contracts"]

    burn_df = phase4b_burn_analysis(contracts, data["weather_yield"],
                                    args.bootstrap_resamples, rng)
    burn_df.to_csv(paths["burn"], index=False)
    print(f"\n  Saved -> {paths['burn']}")

    mc_df = phase4c_monte_carlo(contracts, data["evt_params"], args.mc_iterations, rng)
    mc_df.to_csv(paths["mc"], index=False)
    print(f"\n  Saved -> {paths['mc']}")

    recon_df = phase4d_reconciliation(burn_df, mc_df)
    recon_df.to_csv(paths["recon"], index=False)
    print(f"\n  Saved -> {paths['recon']}")

    final_df = phase4e_final_output(contracts, recon_df, paths)
    passed = phase4f_validation(final_df, contracts)

    meta = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "crop": CROP,
        "mc_iterations": args.mc_iterations,
        "bootstrap_resamples": args.bootstrap_resamples,
        "reconciliation_flag_threshold_pct": RECONCILIATION_FLAG_THRESHOLD_PCT,
        "n_contracts_priced": int((~final_df["excluded"]).sum()),
        "n_flagged_for_review": int(final_df["flagged_for_review"].sum(skipna=True)),
        "loading_applied": False,
        "validation_passed": passed,
    }
    with open(paths["metadata"], "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"\n  Saved -> {paths['metadata']}")

    section("PHASE 4 COMPLETE" if passed else "PHASE 4 COMPLETE (WITH VALIDATION WARNINGS)")
    print(f"""
  FINAL OUTPUT: {paths['final']}
  {final_df.to_string(index=False)}

  NOTE: These are PURE premiums (expected payout only) — no loading/margin
  has been applied (Item 4, deferred to underwriting per the plan doc).
  Do not quote these directly as tradeable prices without adding a loading.

  Phase 5 (historical backtesting, basis risk, hedge effectiveness) is the
  next and final modeling phase — it checks whether these priced contracts
  would have actually protected farmers against real historical yield losses.
""")
    return final_df


if __name__ == "__main__":
    main()