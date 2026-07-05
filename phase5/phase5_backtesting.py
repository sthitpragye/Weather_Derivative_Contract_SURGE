"""
phase5_backtesting.py

Implements PHASE 5 — Historical Backtesting, Basis Risk & Hedge
Effectiveness, per the project's final modeling phase.

Checks whether the Phase 3/4 priced contracts would have actually
protected farmers against real historical yield losses — not just
whether the pricing math is internally consistent (Phase 4 already
validated that).

Definitions (documented, not implicit):
  - "Bad year" for a district = standardized_yield_anomaly below
    BAD_YEAR_Z_THRESHOLD (a below-trend yield shock, in yield-std-dev
    units, not a raw yield level - keeps the definition comparable
    across districts with different yield baselines).
  - "Payout triggered" = payout > 0 for that district-year, using the
    exact same payout_function as Phase 4 (re-declared here with the
    same self-test, so the two phases can never silently diverge).
  - Basis risk is reported as a confusion matrix (hit / miss / false
    alarm / correct no-payout), NOT collapsed into a single score -
    a single number would hide whether a contract's weakness is
    missing real droughts (miss) or paying out when nothing was wrong
    (false alarm), which call for different fixes.
  - Hedge effectiveness = variance reduction in Rs/ha revenue-anomaly
    terms (yield_anomaly x district price_per_kg), comparing the
    unhedged revenue anomaly to the hedged outcome
    (revenue_anomaly + payout). This requires price_per_kg, which is
    NOT in contract_pricing.csv's final columns - re-attached here
    from contract_specifications.csv (Phase 3), not recomputed.

Inputs
------
  phase4/output/contract_pricing.csv
  phase3/output/contract_specifications.csv   (for price_per_kg per district)
  phase2/output/weather_yield_dataset.csv

Outputs
-------
  phase5/output/district_year_backtest.csv
  phase5/output/basis_risk_confusion_matrix.csv
  phase5/output/hedge_effectiveness.csv
  phase5/output/zone_backtest_summary.csv
  phase5/output/backtest_metadata.json

Usage
-----
  python phase5_backtesting.py
  python phase5_backtesting.py --base-dir /path/to/SURGE
  python phase5_backtesting.py --bad-year-z -1.5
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

# A district-year counts as a "bad year" (real yield shock worth
# insuring against) if standardized_yield_anomaly falls below this.
# -1.0 = more than one yield-std-dev below trend; a documented,
# tunable choice, not a statistically derived cutoff.
BAD_YEAR_Z_THRESHOLD_DEFAULT = -1.0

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
    p5 = os.path.join(base_dir, "phase5", "output")
    os.makedirs(p5, exist_ok=True)
    return {
        "pricing":        os.path.join(p4, "contract_pricing.csv"),
        "contracts":      os.path.join(p3, "contract_specifications.csv"),
        "weather_yield":  os.path.join(p2, "weather_yield_dataset.csv"),

        "backtest":       os.path.join(p5, "district_year_backtest.csv"),
        "confusion":      os.path.join(p5, "basis_risk_confusion_matrix.csv"),
        "hedge_eff":      os.path.join(p5, "hedge_effectiveness.csv"),
        "zone_summary":   os.path.join(p5, "zone_backtest_summary.csv"),
        "metadata":       os.path.join(p5, "backtest_metadata.json"),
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
# PHASE 5A — PAYOUT FUNCTION (identical to Phase 4, re-declared with its
# own self-test so this phase can never silently diverge from how the
# contracts were actually priced)
# ═══════════════════════════════════════════════════════════════════════

def payout_function(index_value, strike, direction, tick_size, cap, floor=0.0):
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
    assert payout_function(2.0, 3.0, "low_index_damaging", 100, 500) == 100.0
    assert payout_function(3.0, 3.0, "low_index_damaging", 100, 500) == 0.0
    assert payout_function(-3.0, 3.0, "low_index_damaging", 100, 500) == 500.0
    assert payout_function(3.0, 2.0, "high_index_damaging", 200, 1000) == 200.0
    assert payout_function(1.0, 2.0, "high_index_damaging", 200, 1000) == 0.0
    assert payout_function(10.0, 2.0, "high_index_damaging", 200, 1000) == 1000.0
    print("  \u2713 payout_function self-test passed (identical logic to Phase 4).")


# ═══════════════════════════════════════════════════════════════════════
# LOAD INPUTS
# ═══════════════════════════════════════════════════════════════════════

def load_inputs(paths: dict) -> dict:
    section("LOADING INPUTS")

    for key, label in [("pricing", "contract_pricing.csv"),
                        ("contracts", "contract_specifications.csv"),
                        ("weather_yield", "weather_yield_dataset.csv")]:
        check_input(paths[key], label)

    data = {
        "pricing": pd.read_csv(paths["pricing"]),
        "contracts": pd.read_csv(paths["contracts"]),
        "weather_yield": pd.read_csv(paths["weather_yield"]),
    }

    for k, v in data.items():
        if "district" in v.columns:
            v["district"] = v["district"].astype(str).str.strip()
        print(f"  {k:16s}: {len(v)} rows")

    if "standardized_yield_anomaly" not in data["weather_yield"].columns:
        print("\nERROR: weather_yield_dataset.csv has no 'standardized_yield_anomaly' "
              "column - cannot define bad years on a comparable cross-district scale.")
        sys.exit(1)

    return data


# ═══════════════════════════════════════════════════════════════════════
# PHASE 5B — DISTRICT-YEAR BACKTEST TABLE
# ═══════════════════════════════════════════════════════════════════════

def phase5b_backtest_table(data: dict, bad_year_z: float, paths: dict) -> pd.DataFrame:
    section("PHASE 5B — DISTRICT-YEAR BACKTEST TABLE")

    pricing = data["pricing"]
    contracts = data["contracts"]
    wy = data["weather_yield"]

    # price_per_kg lives in contract_specifications.csv (Phase 3), not in
    # contract_pricing.csv's final columns - re-attach it here rather than
    # recomputing, so this phase reuses Phase 3's exact price basis.
    price_lookup = contracts.set_index("district")["price_per_kg"].to_dict()

    active = pricing[~pricing["excluded"]].copy()
    rows = []

    for _, r in active.iterrows():
        zone, district = r["zone_name"], r["district"]
        selected_index, direction = r["selected_index"], r["direction"]
        strike, tick_size, cap, floor = r["strike"], r["tick_size"], r["cap"], r["floor"]
        price_per_kg = price_lookup.get(district, np.nan)

        col = INDEX_COLUMN_MAP.get(selected_index)
        if col is None or col not in wy.columns:
            print(f"  {zone:10s} / {district:20s}  SKIPPED — no weather_yield_dataset.csv "
                  f"column for index {selected_index!r}.")
            continue

        dgrp = wy.loc[wy["district"] == district,
                     ["crop_year", col, "yield_anomaly", "standardized_yield_anomaly"]].dropna(
                     subset=[col, "standardized_yield_anomaly"])

        if dgrp.empty:
            print(f"  {zone:10s} / {district:20s}  SKIPPED — no usable district-year rows.")
            continue

        index_vals = dgrp[col].values
        payouts = payout_function(index_vals, strike, direction, tick_size, cap, floor)

        yield_anomaly = dgrp["yield_anomaly"].values
        # Revenue-anomaly proxy: yield deviation (kg/ha, per Phase 2A units)
        # converted to Rs/ha via the district's own price basis, so it's on
        # the same monetary footing as the payout it's meant to offset.
        revenue_anomaly_rs = (yield_anomaly * price_per_kg if pd.notna(price_per_kg)
                              else np.full_like(yield_anomaly, np.nan))

        bad_year = dgrp["standardized_yield_anomaly"].values < bad_year_z
        payout_triggered = payouts > 0

        for i, cy in enumerate(dgrp["crop_year"].values):
            rows.append({
                "crop": CROP, "zone_name": zone, "district": district,
                "crop_year": int(cy), "selected_index": selected_index,
                "index_value": index_vals[i], "strike": strike, "direction": direction,
                "payout": payouts[i],
                "yield_anomaly": yield_anomaly[i],
                "standardized_yield_anomaly": dgrp["standardized_yield_anomaly"].values[i],
                "revenue_anomaly_rs": revenue_anomaly_rs[i],
                "hedged_outcome_rs": (revenue_anomaly_rs[i] + payouts[i]
                                      if pd.notna(revenue_anomaly_rs[i]) else np.nan),
                "bad_year": bool(bad_year[i]),
                "payout_triggered": bool(payout_triggered[i]),
            })

    backtest_df = pd.DataFrame(rows)
    backtest_df.to_csv(paths["backtest"], index=False)
    print(f"\n  Built backtest table: {len(backtest_df)} district-year rows "
          f"across {backtest_df['district'].nunique()} districts.")
    print(f"  Bad-year threshold: standardized_yield_anomaly < {bad_year_z}")
    print(f"  Saved → {paths['backtest']}")
    return backtest_df


# ═══════════════════════════════════════════════════════════════════════
# PHASE 5C — BASIS RISK CONFUSION MATRIX
# ═══════════════════════════════════════════════════════════════════════

def phase5c_confusion_matrix(backtest_df: pd.DataFrame, paths: dict) -> pd.DataFrame:
    section("PHASE 5C — BASIS RISK CONFUSION MATRIX")

    rows = []
    for (zone, district), grp in backtest_df.groupby(["zone_name", "district"]):
        n = len(grp)
        hit = int(((grp["bad_year"]) & (grp["payout_triggered"])).sum())
        miss = int(((grp["bad_year"]) & (~grp["payout_triggered"])).sum())
        false_alarm = int(((~grp["bad_year"]) & (grp["payout_triggered"])).sum())
        correct_no_payout = int(((~grp["bad_year"]) & (~grp["payout_triggered"])).sum())

        n_bad = hit + miss
        n_good = false_alarm + correct_no_payout

        rows.append({
            "zone_name": zone, "district": district, "n_years": n,
            "n_bad_years": n_bad, "n_good_years": n_good,
            "hit": hit, "miss": miss, "false_alarm": false_alarm,
            "correct_no_payout": correct_no_payout,
            "hit_rate": hit / n_bad if n_bad else np.nan,
            "miss_rate": miss / n_bad if n_bad else np.nan,
            "false_alarm_rate": false_alarm / n_good if n_good else np.nan,
        })

    conf_df = pd.DataFrame(rows)
    conf_df.to_csv(paths["confusion"], index=False)
    print(f"  Saved → {paths['confusion']}")

    for zone, grp in conf_df.groupby("zone_name"):
        valid_hit = grp["hit_rate"].dropna()
        valid_miss = grp["miss_rate"].dropna()
        if not valid_hit.empty:
            print(f"  {zone:10s}  hit_rate range: {valid_hit.min():.2f} - {valid_hit.max():.2f}  "
                  f"|  miss_rate range: {valid_miss.min():.2f} - {valid_miss.max():.2f}")

    n_zero_bad = int((conf_df["n_bad_years"] == 0).sum())
    if n_zero_bad:
        print(f"\n  NOTE: {n_zero_bad} district(s) recorded zero bad years at this "
              f"threshold over their observed record — hit_rate/miss_rate are NaN "
              f"for these, not zero (there's nothing to have hit or missed).")

    return conf_df


# ═══════════════════════════════════════════════════════════════════════
# PHASE 5D — HEDGE EFFECTIVENESS
# ═══════════════════════════════════════════════════════════════════════

def phase5d_hedge_effectiveness(backtest_df: pd.DataFrame, paths: dict) -> pd.DataFrame:
    section("PHASE 5D — HEDGE EFFECTIVENESS")

    rows = []
    for (zone, district), grp in backtest_df.groupby(["zone_name", "district"]):
        grp = grp.dropna(subset=["revenue_anomaly_rs", "hedged_outcome_rs"])
        n = len(grp)
        if n < 3:
            rows.append({"zone_name": zone, "district": district, "n_years": n,
                        "unhedged_std_rs": np.nan, "hedged_std_rs": np.nan,
                        "variance_reduction_pct": np.nan,
                        "corr_payout_vs_shortfall": np.nan,
                        "mean_payout_rs": np.nan})
            continue

        unhedged = grp["revenue_anomaly_rs"].values
        hedged = grp["hedged_outcome_rs"].values
        payout = grp["payout"].values

        unhedged_std = float(np.std(unhedged, ddof=1))
        hedged_std = float(np.std(hedged, ddof=1))
        var_reduction = (1 - (hedged_std ** 2) / (unhedged_std ** 2)) * 100 \
                        if unhedged_std > 0 else np.nan

        # Basis-risk correlation: payout should rise as revenue shortfall
        # deepens, i.e. corr(payout, -revenue_anomaly_rs) should be
        # strongly positive for a well-designed hedge.
        if np.std(payout) > 0 and np.std(unhedged) > 0:
            corr = float(np.corrcoef(payout, -unhedged)[0, 1])
        else:
            corr = np.nan

        rows.append({
            "zone_name": zone, "district": district, "n_years": n,
            "unhedged_std_rs": unhedged_std, "hedged_std_rs": hedged_std,
            "variance_reduction_pct": var_reduction,
            "corr_payout_vs_shortfall": corr,
            "mean_payout_rs": float(np.mean(payout)),
        })

    hedge_df = pd.DataFrame(rows)
    hedge_df.to_csv(paths["hedge_eff"], index=False)
    print(f"  Saved → {paths['hedge_eff']}")

    for zone, grp in hedge_df.groupby("zone_name"):
        valid = grp["variance_reduction_pct"].dropna()
        if not valid.empty:
            print(f"  {zone:10s}  variance reduction range: "
                  f"{valid.min():.1f}% - {valid.max():.1f}%")

    n_negative = int((hedge_df["variance_reduction_pct"] < 0).sum())
    if n_negative:
        print(f"\n  NOTE: {n_negative} district(s) show NEGATIVE variance reduction "
              f"— the hedge added revenue volatility rather than reducing it "
              f"(payout is poorly correlated with, or mistimed against, actual "
              f"yield shortfalls there). Flagged, not silently averaged away.")

    return hedge_df


# ═══════════════════════════════════════════════════════════════════════
# PHASE 5E — ZONE-LEVEL SUMMARY
# ═══════════════════════════════════════════════════════════════════════

def phase5e_zone_summary(conf_df: pd.DataFrame, hedge_df: pd.DataFrame, paths: dict) -> pd.DataFrame:
    section("PHASE 5E — ZONE-LEVEL SUMMARY")

    merged = conf_df.merge(hedge_df.drop(columns=["n_years"]), on=["zone_name", "district"], how="left")

    zone_rows = []
    for zone, grp in merged.groupby("zone_name"):
        zone_rows.append({
            "zone_name": zone,
            "n_districts": grp["district"].nunique(),
            "total_bad_years": int(grp["n_bad_years"].sum()),
            "total_hits": int(grp["hit"].sum()),
            "total_misses": int(grp["miss"].sum()),
            "total_false_alarms": int(grp["false_alarm"].sum()),
            "mean_hit_rate": grp["hit_rate"].mean(),
            "mean_false_alarm_rate": grp["false_alarm_rate"].mean(),
            "mean_variance_reduction_pct": grp["variance_reduction_pct"].mean(),
            "mean_corr_payout_vs_shortfall": grp["corr_payout_vs_shortfall"].mean(),
            "districts_with_negative_variance_reduction": int(
                (grp["variance_reduction_pct"] < 0).sum()),
        })

    zone_df = pd.DataFrame(zone_rows)
    zone_df.to_csv(paths["zone_summary"], index=False)
    print(f"  Saved → {paths['zone_summary']}")
    print(f"\n{zone_df.to_string(index=False)}")
    return zone_df


# ═══════════════════════════════════════════════════════════════════════
# PHASE 5F — VALIDATION
# ═══════════════════════════════════════════════════════════════════════

def phase5f_validation(backtest_df: pd.DataFrame, conf_df: pd.DataFrame,
                       hedge_df: pd.DataFrame, pricing: pd.DataFrame) -> bool:
    section("PHASE 5F — VALIDATION")
    all_passed = True

    def ok(msg):
        print(f"  \u2713 {msg}")

    def bad(msg):
        nonlocal all_passed
        print(f"  \u2717 {msg}")
        all_passed = False

    active_districts = set(pricing.loc[~pricing["excluded"], "district"].unique())
    backtested_districts = set(backtest_df["district"].unique())
    missing = active_districts - backtested_districts
    if missing:
        print(f"  \u26a0 {len(missing)} active-priced district(s) have no backtest rows "
              f"(likely no weather_yield_dataset.csv coverage): {sorted(missing)}")
    else:
        ok("Every active priced district has backtest rows.")

    neg_payout = (backtest_df["payout"] < 0).sum()
    ok("No negative payouts in the backtest table.") if neg_payout == 0 else \
        bad(f"{neg_payout} negative payout(s) found — payout_function is broken.")

    conf_sum_ok = ((conf_df["hit"] + conf_df["miss"] + conf_df["false_alarm"]
                   + conf_df["correct_no_payout"]) == conf_df["n_years"]).all()
    ok("Confusion-matrix cells sum to n_years for every district.") if conf_sum_ok else \
        bad("Confusion-matrix cells do not sum to n_years for at least one district.")

    bad_corr = hedge_df["corr_payout_vs_shortfall"].dropna()
    out_of_range = ((bad_corr < -1.0001) | (bad_corr > 1.0001)).sum()
    ok("All basis-risk correlations are within [-1, 1].") if out_of_range == 0 else \
        bad(f"{out_of_range} correlation value(s) outside [-1, 1] — computation error.")

    dup = backtest_df.duplicated(subset=["district", "crop_year"]).sum()
    ok("No duplicate (district, crop_year) rows in the backtest table.") if dup == 0 else \
        bad(f"{dup} duplicate (district, crop_year) rows.")

    return all_passed


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Phase 5 — historical backtesting, basis risk, hedge effectiveness")
    parser.add_argument("--base-dir", default=BASE_DIR)
    parser.add_argument("--bad-year-z", type=float, default=BAD_YEAR_Z_THRESHOLD_DEFAULT,
                        help="standardized_yield_anomaly cutoff defining a 'bad year' "
                             "(default: %(default)s)")
    args = parser.parse_args()

    paths = build_paths(args.base_dir)

    print("\n" + "=" * 70)
    print("PHASE 5 — HISTORICAL BACKTESTING, BASIS RISK & HEDGE EFFECTIVENESS")
    print("=" * 70)

    section("PHASE 5A — PAYOUT FUNCTION RECONSTRUCTION")
    _self_test_payout_function()

    data = load_inputs(paths)
    backtest_df = phase5b_backtest_table(data, args.bad_year_z, paths)

    if backtest_df.empty:
        print("\nERROR: backtest table is empty — nothing to analyze. "
              "Check Phase 4 output and weather_yield_dataset.csv coverage.")
        sys.exit(1)

    conf_df = phase5c_confusion_matrix(backtest_df, paths)
    hedge_df = phase5d_hedge_effectiveness(backtest_df, paths)
    zone_df = phase5e_zone_summary(conf_df, hedge_df, paths)
    passed = phase5f_validation(backtest_df, conf_df, hedge_df, data["pricing"])

    meta = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "crop": CROP,
        "bad_year_z_threshold": args.bad_year_z,
        "n_district_years": int(len(backtest_df)),
        "n_districts_backtested": int(backtest_df["district"].nunique()),
        "overall_hit_rate": float(conf_df["hit_rate"].mean(skipna=True)),
        "overall_false_alarm_rate": float(conf_df["false_alarm_rate"].mean(skipna=True)),
        "overall_variance_reduction_pct": float(hedge_df["variance_reduction_pct"].mean(skipna=True)),
        "n_districts_negative_variance_reduction": int(
            (hedge_df["variance_reduction_pct"] < 0).sum()),
        "validation_passed": passed,
    }
    with open(paths["metadata"], "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"\n  Saved → {paths['metadata']}")

    section("PHASE 5 COMPLETE" if passed else "PHASE 5 COMPLETE (WITH VALIDATION WARNINGS)")
    print(f"""
  Outputs → {os.path.dirname(paths['backtest'])}
    district_year_backtest.csv       (per district-year: index, payout, yield anomaly)
    basis_risk_confusion_matrix.csv  (hit / miss / false alarm / correct-no-payout)
    hedge_effectiveness.csv          (variance reduction, basis-risk correlation)
    zone_backtest_summary.csv        (zone-level rollup)
    backtest_metadata.json

  Bad-year threshold used: standardized_yield_anomaly < {args.bad_year_z}

  Zone-level summary:
{zone_df.to_string(index=False)}

  This is the final modeling phase. Read basis_risk_confusion_matrix.csv
  alongside hedge_effectiveness.csv before recommending any contract for
  deployment — a high hit_rate with a high false_alarm_rate, or a positive
  variance_reduction_pct built on a thin/negative basis-risk correlation,
  both indicate a contract that looks good on one metric but is fragile
  in practice.
""")
    return zone_df


if __name__ == "__main__":
    main()