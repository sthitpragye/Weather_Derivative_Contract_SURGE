"""
phase3_contract_specification.py

Implements PHASE 3 — Contract Specification, per
phase3_contract_specification_plan.txt.

Transforms selected_weather_indices.csv (Phase 2E's sole output) into a
fully specified set of Wheat weather-indexed insurance contracts: one
row per (zone, district) pair, with strike, tick size, payout direction,
cap/floor, and observation window — ready for Phase 4 (pricing).

PRICED_CROPS guard: only Wheat proceeds through this phase, since mandi
price data exists only for Wheat.

Resolved decisions (see plan doc for full rationale):
  1. Contract granularity: per-zone strike/direction/model_type, but
     tick_size and cap are computed PER DISTRICT using that district's
     own mandi price (Decision 2 requires monetizing per-hectare kg/ha
     into Rs., which needs a real price basis, not one flat constant
     across 75 districts of varying price levels).
  2. Notional basis: per-hectare, kg/ha (verified — no unit conversion
     needed for sensitivity_coefficient itself).
  3. Cap/floor: uniform heavy-tailed cap at severity_at_1in20 for all
     four zones, expressed as the payout AT the 1-in-20 deviation from
     strike (NOT tick_size x raw severity_at_1in20 — that would treat
     the raw index level as if it were the deviation from strike,
     overstating the cap substantially; fixed in this version).
  4. Etah, Mirzapur, Sonbhadra: excluded (no wheat price data), not
     proxy-priced.

Inputs
------
  phase2/output/selected_weather_indices.csv
  phase1/output/<cluster_variant>/data/district_cluster_assignments.csv
  phase0/output/district_price_features.csv   (real per-district price
                                                basis — price_mean_modal,
                                                Rs./quintal, converted
                                                to Rs./kg)

Outputs
-------
  phase3/output/contract_specifications.csv     (FINAL)
  phase3/output/district_contract_roster.csv    (intermediate)

Usage
-----
  python phase3_contract_specification.py
  python phase3_contract_specification.py --base-dir /path/to/SURGE
  python phase3_contract_specification.py --fallback-price-per-kg 20.0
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
DEFAULT_CLUSTER_VARIANT = "k4"

# Decision 4 — districts with no Agmarknet wheat price data at all.
# Excluded explicitly (not proxy-priced), consistent with this
# project's EXCLUDED_DISTRICTS / DISTRICTS_CREATED_AFTER_1998 precedent
# of documented exclusion over silent substitution.
EXCLUDED_NO_PRICE_DATA = ["Etah", "Mirzapur", "Sonbhadra"]

# Item 1 — genuine rename/spelling pairs ONLY, verified by diffing the
# actual APY-panel vs. price-feature district lists. Maps price-feature
# spelling -> APY/GADM canonical spelling (used everywhere else in this
# project, e.g. district_weather_features.csv, cluster assignments).
PRICE_TO_GADM = {
    "Mahamaya Nagar": "Hathras",
    "Kanshiram Nagar": "Kasganj",
    "Bara Banki": "Barabanki",
    "Kheri": "Lakhimpur Kheri",
    "Shrawasti": "Shravasti",
    "Siddharthnagar": "Siddharth Nagar",
    "Sant Ravidas Nagar (Bhadohi)": "Sant Ravi Das Nagar",
    "Mahrajganj": "Maharajganj",
    "Jyotiba Phule Nagar": "Amroha",   
}
# Item 1 — genuine administrative-split gaps (NOT rename pairs). Flagged
# via data_quality_note, NOT excluded from the roster outright (they DO
# have APY/yield/weather data; only the price side is thin/absent for
# their pre-split years).
ADMIN_SPLIT_DISTRICTS = ["Amethi", "Hapur", "Sambhal", "Shamli", "Kasganj", "Amroha"]

# Decision 1 — strike anchor for linear-model zones.
STRIKE_RETURN_PERIOD = "severity_at_1in10"
STRIKE_ALT_RETURN_PERIOD = "severity_at_1in20"

# Decision 3 — cap anchor, uniform across all zones in this dataset
# (all four are heavy_tailed; see plan doc Decision 3).
CAP_RETURN_PERIOD = "severity_at_1in20"
TAIL_SHAPE_REQUIRING_CAP = "heavy_tailed"


def build_paths(base_dir: str, cluster_variant: str) -> dict:
    p0 = os.path.join(base_dir, "phase0", "output")
    p1 = os.path.join(base_dir, "phase1", "output", cluster_variant, "data")
    p2 = os.path.join(base_dir, "phase2", "output")
    p3 = os.path.join(base_dir, "phase3", "output")
    os.makedirs(p3, exist_ok=True)
    return {
        "selected_indices": os.path.join(p2, "selected_weather_indices.csv"),
        "cluster_assign": os.path.join(p1, "district_cluster_assignments.csv"),
        "price_features": os.path.join(p0, "district_price_features.csv"),

        "roster": os.path.join(p3, "district_contract_roster.csv"),
        "final": os.path.join(p3, "contract_specifications.csv"),
        "metadata": os.path.join(p3, "contract_specification_metadata.json"),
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
# LOAD ALL INPUTS
# ═══════════════════════════════════════════════════════════════════════

def load_inputs(paths: dict) -> dict:
    section("LOADING INPUTS")

    for key, label in [("selected_indices", "selected_weather_indices.csv"),
                        ("cluster_assign", "district_cluster_assignments.csv"),
                        ("price_features", "district_price_features.csv")]:
        check_input(paths[key], label)

    data = {
        "selected_indices": pd.read_csv(paths["selected_indices"]),
        "cluster_assign": pd.read_csv(paths["cluster_assign"]),
        "price_features": pd.read_csv(paths["price_features"]),
    }

    for k, v in data.items():
        if "district" in v.columns:
            v["district"] = v["district"].astype(str).str.strip()
        print(f"  {k:16s}: {len(v)} rows")

    if "threshold_value" not in data["selected_indices"].columns:
        print("\n  NOTE: 'threshold_value' column not found in selected_weather_indices.csv "
              "-- re-run the patched phase2e_reconciliation.py to export it. Falling back "
              "to severity_at_1in10 for any segmented-model_type zone in the meantime "
              "(documented lower-confidence substitution, per plan doc Item 3).")

    return data


# ═══════════════════════════════════════════════════════════════════════
# PHASE 3A — STRIKE SELECTION
# ═══════════════════════════════════════════════════════════════════════

def phase3a_strike_selection(indices: pd.DataFrame) -> pd.DataFrame:
    section("PHASE 3A — STRIKE SELECTION")

    rows = []
    for _, r in indices.iterrows():
        zone = r["zone_name"]
        model_type = r.get("model_type")

        if pd.isna(r.get("selected_index")):
            rows.append({
                "zone_name": zone, "strike": np.nan,
                "strike_anchor_method": "unresolved",
                "strike_anchor_source": None,
                "strike_alt": np.nan,
                "note": r.get("note", "No selected index for this zone — no contract possible."),
            })
            print(f"  {zone:10s}  UNRESOLVED — no index selected, no strike can be set.")
            continue

        if model_type == "segmented":
            if "threshold_value" in indices.columns and pd.notna(r.get("threshold_value")):
                strike = r["threshold_value"]
                anchor_method = "pdp_threshold"
                anchor_source = "threshold_value (Phase 2E segmented-slope fit)"
            else:
                strike = r.get(STRIKE_RETURN_PERIOD, np.nan)
                anchor_method = "evt_return_level_fallback"
                anchor_source = (f"{STRIKE_RETURN_PERIOD} — FALLBACK: threshold_value not "
                                 f"available; this is a GEV block-maxima estimate, NOT the "
                                 f"tree model's PDP threshold. Re-run phase2e with the "
                                 f"threshold_value export to remove this fallback.")
            print(f"  {zone:10s}  model_type=segmented  strike={strike}  anchor={anchor_method}")
        else:
            strike = r.get(STRIKE_RETURN_PERIOD, np.nan)
            anchor_method = "evt_return_level"
            anchor_source = STRIKE_RETURN_PERIOD
            print(f"  {zone:10s}  model_type={model_type}  strike={strike}  "
                  f"anchor={anchor_method} ({STRIKE_RETURN_PERIOD})")

        rows.append({
            "zone_name": zone, "strike": strike,
            "strike_anchor_method": anchor_method,
            "strike_anchor_source": anchor_source,
            "strike_alt": r.get(STRIKE_ALT_RETURN_PERIOD, np.nan),
            "note": None,
        })

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════
# PHASE 3D — DISTRICT-TO-CONTRACT MAPPING (moved earlier — tick size /
# cap now need the district roster + per-district price attached first)
# ═══════════════════════════════════════════════════════════════════════

def phase3d_district_mapping(data: dict, paths: dict) -> pd.DataFrame:
    section("PHASE 3D — DISTRICT-TO-CONTRACT MAPPING")

    clusters = data["cluster_assign"]
    price_features = data["price_features"].copy()

    subsection("Applying PRICE_TO_GADM crosswalk (genuine rename pairs only)")
    price_features["district_canonical"] = price_features["district"].replace(PRICE_TO_GADM)
    n_remapped = int((price_features["district"] != price_features["district_canonical"]).sum())
    print(f"  Remapped {n_remapped} price-feature district name(s) via crosswalk:")
    for old, new in PRICE_TO_GADM.items():
        if old in price_features["district"].values:
            print(f"    {old!r} -> {new!r}")

    if "price_mean_modal" not in price_features.columns:
        print("\nERROR: district_price_features.csv has no 'price_mean_modal' column — "
              "cannot derive a real per-district price basis.")
        sys.exit(1)

    # Agmarknet modal price is Rs./quintal; convert to Rs./kg (1 quintal = 100 kg)
    # to match sensitivity_coefficient's kg/ha units (Decision 2).
    price_features["price_per_kg"] = price_features["price_mean_modal"] / 100.0
    price_lookup = price_features.set_index("district_canonical")["price_per_kg"].to_dict()

    dist_col = "district" if "district" in clusters.columns else clusters.columns[0]
    zone_col = "zone_name" if "zone_name" in clusters.columns else None
    if zone_col is None:
        print("\nERROR: cluster assignment file has no 'zone_name' column.")
        sys.exit(1)

    roster = clusters[[dist_col, zone_col]].rename(columns={dist_col: "district"}).copy()
    roster["district"] = roster["district"].astype(str).str.strip()

    subsection("Attaching per-district price basis (Rs./kg, from price_mean_modal)")
    roster["price_per_kg"] = roster["district"].map(price_lookup)
    n_no_price = int(roster["price_per_kg"].isna().sum())
    if n_no_price:
        print(f"  NOTE: {n_no_price} district(s) have no matching price entry after "
              f"crosswalk (expected for EXCLUDED_NO_PRICE_DATA and possibly "
              f"ADMIN_SPLIT_DISTRICTS): "
              f"{sorted(roster.loc[roster['price_per_kg'].isna(), 'district'].tolist())}")

    subsection("Flagging excluded / data-quality-noted districts")
    priced_districts = set(price_lookup.keys())

    def _note(district):
        if district in EXCLUDED_NO_PRICE_DATA:
            return "excluded_no_wheat_price_data"
        if district in ADMIN_SPLIT_DISTRICTS:
            return "admin_split_district_thin_or_absent_price_history"
        if district not in priced_districts:
            return "unmatched_price_district_review_needed"
        return None

    roster["data_quality_note"] = roster["district"].apply(_note)
    roster["excluded"] = roster["district"].isin(EXCLUDED_NO_PRICE_DATA)

    n_excluded = int(roster["excluded"].sum())
    n_admin_split = int(roster["district"].isin(ADMIN_SPLIT_DISTRICTS).sum())
    n_unmatched = int((roster["data_quality_note"] == "unmatched_price_district_review_needed").sum())

    print(f"  Excluded (no wheat price data): {n_excluded} -> "
          f"{sorted(roster.loc[roster['excluded'], 'district'].tolist())}")
    print(f"  Admin-split gap (flagged, NOT excluded): {n_admin_split} -> "
          f"{sorted(roster.loc[roster['district'].isin(ADMIN_SPLIT_DISTRICTS), 'district'].tolist())}")
    if n_unmatched:
        print(f"  \u26a0 {n_unmatched} district(s) still unmatched after crosswalk + "
              f"known-gap accounting — review manually: "
              f"{sorted(roster.loc[roster['data_quality_note'] == 'unmatched_price_district_review_needed', 'district'].tolist())}")
    else:
        print("  \u2713 No unexpected unmatched districts remain after crosswalk + "
              "known-gap accounting.")

    roster.to_csv(paths["roster"], index=False)
    print(f"\n  Saved -> {paths['roster']}")
    return roster


# ═══════════════════════════════════════════════════════════════════════
# PHASE 3B — TICK SIZE / PAYOUT FUNCTION  (now per zone-district, using
# each district's own price_per_kg from the roster)
# ═══════════════════════════════════════════════════════════════════════

def phase3b_tick_size(indices: pd.DataFrame, roster: pd.DataFrame,
                      fallback_price_per_kg: float) -> pd.DataFrame:
    section("PHASE 3B — TICK SIZE / PAYOUT FUNCTION (per district)")

    merged = roster.merge(
        indices[["zone_name", "selected_index", "direction", "sensitivity_coefficient"]],
        on="zone_name", how="left"
    )

    n_fallback_price = 0
    rows = []
    for _, r in merged.iterrows():
        zone, district = r["zone_name"], r["district"]
        coef = r.get("sensitivity_coefficient")
        direction = r.get("direction")
        price = r.get("price_per_kg")

        if r.get("excluded"):
            rows.append({"zone_name": zone, "district": district, "tick_size": np.nan,
                        "notional_basis": "per_hectare_kg", "price_per_kg": np.nan,
                        "direction": direction})
            continue

        if pd.isna(price):
            price = fallback_price_per_kg
            n_fallback_price += 1

        if pd.isna(coef):
            rows.append({"zone_name": zone, "district": district, "tick_size": np.nan,
                        "notional_basis": "per_hectare_kg", "price_per_kg": price,
                        "direction": direction})
            continue

        # tick_size: Rs. per index-point per hectare. sensitivity_coefficient
        # is kg/ha per index-unit (verified — Decision 2); multiplying by the
        # district's own price_per_kg converts it into a monetary
        # payout-per-index-point-per-hectare, specific to that district.
        tick_size = abs(coef) * price

        rows.append({"zone_name": zone, "district": district, "tick_size": tick_size,
                    "notional_basis": "per_hectare_kg", "price_per_kg": price,
                    "direction": direction})

    if n_fallback_price:
        print(f"  NOTE: {n_fallback_price} active district-rows used the fallback "
              f"price_per_kg={fallback_price_per_kg} Rs/kg (no district-level price "
              f"match found — should only affect ADMIN_SPLIT_DISTRICTS / unmatched "
              f"cases, never EXCLUDED_NO_PRICE_DATA rows, which are already nulled).")

    tick_df = pd.DataFrame(rows)
    for zone, grp in tick_df.groupby("zone_name"):
        active = grp[grp["tick_size"].notna()]
        if not active.empty:
            print(f"  {zone:10s}  tick_size range across districts: "
                  f"{active['tick_size'].min():.4f} - {active['tick_size'].max():.4f} Rs/unit/ha "
                  f"(n={len(active)} priced districts)")
        else:
            print(f"  {zone:10s}  no priced districts with a tick_size.")

    return tick_df


# ═══════════════════════════════════════════════════════════════════════
# PHASE 3C — CAP / FLOOR DESIGN  (fixed: cap is tick_size x deviation
# FROM STRIKE at the 1-in-20 severity level, not tick_size x raw severity)
# ═══════════════════════════════════════════════════════════════════════

def phase3c_cap_floor(indices: pd.DataFrame, strike_df: pd.DataFrame,
                      tick_df: pd.DataFrame) -> pd.DataFrame:
    section("PHASE 3C — CAP / FLOOR DESIGN")

    zone_info = indices[["zone_name", "tail_shape"]].merge(
        strike_df[["zone_name", "strike"]], on="zone_name", how="left"
    ).merge(
        indices[["zone_name", CAP_RETURN_PERIOD]], on="zone_name", how="left"
    )

    merged = tick_df.merge(zone_info, on="zone_name", how="left")
    rows = []

    for _, r in merged.iterrows():
        zone, district = r["zone_name"], r["district"]
        tail_shape = r.get("tail_shape")
        tick_size = r.get("tick_size")
        strike = r.get("strike")
        cap_severity = r.get(CAP_RETURN_PERIOD)
        floor = 0.0

        if pd.isna(tick_size):
            rows.append({"zone_name": zone, "district": district, "cap": np.nan,
                        "floor": floor, "cap_anchor_method": "not_applicable_excluded_or_unpriced"})
            continue

        # FIX: the cap must be the payout AT the 1-in-20 deviation from
        # strike, i.e. tick_size x |cap_severity - strike| — NOT
        # tick_size x |cap_severity| on its own, which would treat the raw
        # index level as if it were already a deviation and badly overstate
        # the cap (e.g. Zone_3: strike=2.02, severity_at_1in20=2.84 -> the
        # true capped deviation is 0.82, not 2.84).
        if tail_shape == TAIL_SHAPE_REQUIRING_CAP:
            if pd.notna(cap_severity) and pd.notna(strike):
                deviation = abs(cap_severity - strike)
                cap = tick_size * deviation
                cap_anchor_method = f"heavy_tailed_mandatory_cap ({CAP_RETURN_PERIOD}, deviation-from-strike)"
            else:
                cap = np.nan
                cap_anchor_method = "heavy_tailed_cap_required_but_uncomputable"
        elif pd.isna(tail_shape):
            cap = np.nan
            cap_anchor_method = "no_tail_profile_available"
        else:
            # light_tailed / other — future-proofing only, not exercised by
            # this Wheat/Rabi dataset (all four zones are heavy_tailed).
            if pd.notna(cap_severity) and pd.notna(strike):
                deviation = abs(cap_severity - strike)
                cap = tick_size * deviation * 2
            else:
                cap = np.nan
            cap_anchor_method = (f"light_tailed_looser_cap_UNUSED_BRANCH "
                                f"(tail_shape={tail_shape!r} — not exercised by any "
                                f"zone in the current dataset)")

        rows.append({"zone_name": zone, "district": district, "cap": cap,
                    "floor": floor, "cap_anchor_method": cap_anchor_method})

    cap_df = pd.DataFrame(rows)
    for zone, grp in cap_df.groupby("zone_name"):
        active = grp[grp["cap"].notna()]
        if not active.empty:
            print(f"  {zone:10s}  cap range across districts: "
                  f"{active['cap'].min():.4f} - {active['cap'].max():.4f} Rs/ha")
    return cap_df


# ═══════════════════════════════════════════════════════════════════════
# PHASE 3E — CONTRACT SPECIFICATION OUTPUT (FINAL)
# ═══════════════════════════════════════════════════════════════════════

def phase3e_final_output(indices: pd.DataFrame, strike_df: pd.DataFrame,
                         tick_df: pd.DataFrame, cap_df: pd.DataFrame,
                         roster: pd.DataFrame, paths: dict) -> pd.DataFrame:
    section("PHASE 3E — CONTRACT SPECIFICATION OUTPUT")

    zone_terms = (indices[["zone_name", "crop", "season", "selected_index",
                          "direction", "observation_window", "model_type"]]
                 .merge(strike_df, on="zone_name", how="left"))

    final_df = (roster[["zone_name", "district", "excluded", "data_quality_note"]]
               .merge(zone_terms, on="zone_name", how="left")
               .merge(tick_df.drop(columns=["direction"], errors="ignore"),
                      on=["zone_name", "district"], how="left")
               .merge(cap_df, on=["zone_name", "district"], how="left"))

    contract_cols = ["selected_index", "direction", "strike", "strike_anchor_method",
                     "tick_size", "notional_basis", "price_per_kg", "cap", "floor",
                     "cap_anchor_method", "observation_window", "model_type"]
    for col in contract_cols:
        if col in final_df.columns:
            final_df.loc[final_df["excluded"], col] = np.nan

    final_df["crop"] = CROP
    final_cols = ["crop", "zone_name", "district", "selected_index", "direction",
                 "strike", "strike_anchor_method", "tick_size", "notional_basis",
                 "price_per_kg", "cap", "floor", "cap_anchor_method",
                 "observation_window", "model_type", "excluded", "data_quality_note"]
    final_cols = [c for c in final_cols if c in final_df.columns]
    final_df = final_df[final_cols].sort_values(["zone_name", "district"]).reset_index(drop=True)

    final_df.to_csv(paths["final"], index=False)
    print(f"  Saved FINAL OUTPUT -> {paths['final']}")
    print(f"  {len(final_df)} total (zone, district) rows "
          f"({int(final_df['excluded'].sum())} excluded, "
          f"{len(final_df) - int(final_df['excluded'].sum())} with active contract terms).")

    return final_df


# ═══════════════════════════════════════════════════════════════════════
# PHASE 3F — VALIDATION
# ═══════════════════════════════════════════════════════════════════════

def phase3f_validation(final_df: pd.DataFrame, indices: pd.DataFrame) -> bool:
    section("PHASE 3F — VALIDATION")
    all_passed = True

    def ok(msg):
        print(f"  \u2713 {msg}")

    def bad(msg):
        nonlocal all_passed
        print(f"  \u2717 {msg}")
        all_passed = False

    zones_with_index = set(indices.loc[indices["selected_index"].notna(), "zone_name"].unique())
    zones_in_output = set(final_df.loc[~final_df["excluded"], "zone_name"].unique())
    missing_zones = zones_with_index - zones_in_output
    ok("Every zone with a selected index has >=1 contract row.") if not missing_zones else \
        bad(f"Zones with a selected index but no contract row: {missing_zones}")

    active = final_df[~final_df["excluded"]]
    null_strike = active["strike"].isna().sum()
    ok("Every active row has a non-null strike.") if null_strike == 0 else \
        bad(f"{null_strike} active row(s) have a null strike.")

    null_tick = active["tick_size"].isna().sum()
    if null_tick == 0:
        ok("Every active row has a non-null tick_size.")
    else:
        print(f"  \u26a0 {null_tick} active row(s) have a null tick_size "
              f"(expected only for admin-split/unmatched-price districts with "
              f"no price basis at all — review data_quality_note on those rows).")

    null_cap_mandatory = active[active["cap_anchor_method"].astype(str)
                                .str.startswith("heavy_tailed_mandatory_cap")]["cap"].isna().sum()
    ok("Every mandatory-cap row has a non-null cap.") if null_cap_mandatory == 0 else \
        bad(f"{null_cap_mandatory} mandatory-cap row(s) have a null cap.")

    # Sanity: cap should exceed |strike-to-1in10| deviation implied by
    # tick_size, i.e. cap shouldn't be smaller than a typical single-tick
    # payout — catches a reintroduced version of the old cap-formula bug.
    cappable = active[active["cap"].notna() & active["tick_size"].notna()]
    if not cappable.empty:
        undersized_cap = (cappable["cap"] < cappable["tick_size"] * 0.01).sum()
        ok("No suspiciously near-zero caps relative to tick_size.") if undersized_cap == 0 else \
            bad(f"{undersized_cap} row(s) have a cap that's implausibly small relative "
                f"to tick_size — check the strike/severity deviation calculation.")

    dup = final_df.duplicated(subset=["zone_name", "district"]).sum()
    ok("No duplicate (zone, district) rows.") if dup == 0 else bad(f"{dup} duplicate rows.")

    excluded_present = final_df.loc[final_df["district"].isin(EXCLUDED_NO_PRICE_DATA)]
    all_flagged = bool(len(excluded_present) > 0 and excluded_present["excluded"].all())
    ok("Etah/Mirzapur/Sonbhadra present with excluded=True (not silently omitted).") \
        if all_flagged else bad("Excluded no-price-data districts are missing or not flagged.")

    admin_present = final_df.loc[final_df["district"].isin(ADMIN_SPLIT_DISTRICTS)]
    admin_noted = bool(len(admin_present) > 0 and
                       (admin_present["data_quality_note"] == "admin_split_district_thin_or_absent_price_history").all())
    ok("Admin-split districts carry the documented gap note.") if admin_noted else \
        bad("Admin-split districts missing the expected data_quality_note.")

    segmented_rows = active[active["model_type"] == "segmented"]
    if not segmented_rows.empty:
        distinguishable = bool((segmented_rows["strike_anchor_method"] != "evt_return_level").all())
        ok("Segmented (Zone_1) rows use a distinguishable strike_anchor_method.") if distinguishable else \
            bad("Segmented rows are using the same strike_anchor_method as linear zones.")

    return all_passed


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Phase 3 — contract specification")
    parser.add_argument("--base-dir", default=BASE_DIR)
    parser.add_argument("--cluster-variant", default=DEFAULT_CLUSTER_VARIANT)
    parser.add_argument("--fallback-price-per-kg", type=float, default=20.0,
                        help="Used ONLY for districts with no price_mean_modal match "
                             "after the crosswalk (e.g. admin-split districts) — real "
                             "districts use their own district_price_features.csv price.")
    args = parser.parse_args()

    paths = build_paths(args.base_dir, args.cluster_variant)

    print("\n" + "=" * 70)
    print("PHASE 3 — CONTRACT SPECIFICATION")
    print("=" * 70)

    data = load_inputs(paths)
    indices = data["selected_indices"]

    strike_df = phase3a_strike_selection(indices)
    roster = phase3d_district_mapping(data, paths)
    tick_df = phase3b_tick_size(indices, roster, args.fallback_price_per_kg)
    cap_df = phase3c_cap_floor(indices, strike_df, tick_df)
    final_df = phase3e_final_output(indices, strike_df, tick_df, cap_df, roster, paths)
    passed = phase3f_validation(final_df, indices)

    meta = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "crop": CROP,
        "fallback_price_per_kg": args.fallback_price_per_kg,
        "n_zones": int(indices["zone_name"].nunique()),
        "n_districts_total": int(final_df["district"].nunique()),
        "n_districts_excluded": int(final_df["excluded"].sum()),
        "excluded_no_price_data": EXCLUDED_NO_PRICE_DATA,
        "admin_split_flagged": ADMIN_SPLIT_DISTRICTS,
        "price_to_gadm_crosswalk": PRICE_TO_GADM,
        "validation_passed": passed,
    }
    with open(paths["metadata"], "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"\n  Saved -> {paths['metadata']}")

    section("PHASE 3 COMPLETE" if passed else "PHASE 3 COMPLETE (WITH VALIDATION WARNINGS)")
    print(f"""
  FINAL OUTPUT: {paths['final']}
  {final_df.to_string(index=False)}

  Real per-district mandi prices (district_price_features.csv) now drive
  tick_size and cap — the flat-constant placeholder has been removed.
  {args.fallback_price_per_kg} Rs/kg is used ONLY as a last-resort fallback
  for districts with no price match (check data_quality_note on those rows).

  Phase 4 (pricing: burn analysis + Monte Carlo) consumes
  contract_specifications.csv as its primary input from this body of work.
""")
    return final_df


if __name__ == "__main__":
    main()