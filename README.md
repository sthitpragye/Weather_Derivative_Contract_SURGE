# Weather-Based Derivative Contracts for Wheat Farmers in Uttar Pradesh

An end-to-end pipeline that turns weather, crop-yield and market-price data into weather-indexed contracts for wheat, then prices and backtests them for all 75 districts of Uttar Pradesh.

SURGE 2026 project, Indian Institute of Technology Kanpur
**Author:** Sthit Pragye, Department of Economic Sciences
**Supervisor:** Prof. Sourav Majumdar, Department of Management Sciences

## Overview

Conventional crop insurance pays out after field assessment, which is slow. A weather-indexed contract instead pays when a measured weather index crosses a set level. The main difficulty is **basis risk**: the index may not match the farmer's actual loss.

The project groups districts into four zones, selects one weather index per zone, builds a contract for each district, and tests how well those contracts would have worked.

**Main finding:** the pipeline produces a priced contract for every district, but the contracts are weak hedges in backtesting. They paid out in 49 of 163 bad-yield district-years (30%) and reduced revenue variance by 0.8% overall. Zone 3 performed best.

## Pipeline

| Phase | What it does | Main output |
|---|---|---|
| 0. Preprocessing | Maps gridded weather to districts, cleans yields and prices, builds features | `district_*_features.csv` |
| 1. Clustering | PCA (90% of variance) and Ward clustering into 4 zones | `district_cluster_assignments.csv` |
| 2. Weather–yield modelling | Correlation screening, linear regression, Random Forest and gradient boosting, extreme value analysis, index selection | `selected_weather_indices.csv` |
| 3. Contract specification | Sets strike, tick size and payout cap | `contract_specifications.csv` |
| 4. Pricing | Historical burn analysis and Monte Carlo (50,000 draws) | `contract_pricing.csv` |
| 5. Backtesting | Replays contracts on past seasons | `zone_backtest_summary.csv` |

Models are compared using leave-one-year-out cross-validation.

## Data

| Data | Source | Coverage |
|---|---|---|
| Daily rainfall, 0.25° grid | India Meteorological Department (IMD) | 1966–2025 |
| Daily max/min temperature, 1° grid | IMD | 1966–2025 |
| District wheat area, production, yield | Government crop statistics, collected by web scraper | 1998–2025; modelling uses 2006 onwards |
| Daily mandi wheat prices | Agmarknet, via the CEDA (Ashoka University) API | 2006–2025 |
| District boundaries | GADM 4.1, geoBoundaries | n/a |

Weather is aggregated over October–March, the wheat season. The modelling dataset has 1,395 district-years.

The raw data is not included in this repository because of its size.

## Contracts

| Zone | Districts | Weather index | Pays when index is | Strike | Cap (₹/ha) |
|---|---|---|---|---|---|
| 1 | 6 | Seasonal minimum temperature | above | 12.05 °C | 239–245 |
| 2 | 7 | Seasonal SPI-3 | below | −0.976 | 457–513 |
| 3 | 23 | Seasonal mean temperature | above | 20.96 °C | 312–332 |
| 4 | 39 | Seasonal SPI-3 | below | −1.111 | 457–518 |

SPI-3 is the 3-month Standardized Precipitation Index; low values mean drought.

```
payout = min(cap, tick size × distance beyond the strike)
tick size = |yield sensitivity of the zone| × average district wheat price
```

Strikes use the 1-in-10-year level, except in Zone 1, which uses a threshold from the tree model. Caps use the 1-in-20-year level.

## Results

| Zone | Mean burn premium (₹/ha) | Mean Monte Carlo premium (₹/ha) | Hit rate | False alarm rate | Mean variance reduction |
|---|---|---|---|---|---|
| 1 | 13.58 | 13.68 | 22.2% | 3.4% | 0.52% |
| 2 | 51.07 | 34.99 | 31.0% | 11.3% | 0.49% |
| 3 | 35.98 | 23.44 | 54.3% | 11.5% | 1.35% |
| 4 | 46.23 | 35.75 | 27.4% | 11.6% | 0.58% |

- **Hit rate:** share of bad years in which the contract paid. A bad year has a standardized yield anomaly below −1.
- **False alarm rate:** share of normal years in which it paid.
- Both rates are averages across the districts in a zone.
- Premiums are pure premiums, with no expenses, profit or reinsurance loading.

## Limitations

- **Weak hedging:** revenue variance increased in 21 of 75 districts, 17 of them in Zone 4.
- **Pricing uncertainty:** the two pricing methods differed by more than the 25% review threshold for 54 of 75 contracts.
- **Zone 1 is the least reliable contract:** it rests on 6 districts. The chosen tree model had a cross-validation error 12.7% higher than the linear model. The tick size also uses the slope above the threshold, which is positive, although the contract treats high temperatures as damaging.
- **Number of zones is a judgement:** both automatic rules (silhouette and dendrogram) chose 2 zones, of 69 and 6 districts. Four zones were set manually, with a lower silhouette score (0.13, against 0.33 for two).
- **Short yield history:** about two decades, so rare-event estimates are uncertain.
- **Reconstructed data:** some missing price years were filled from nearby years and adjusted for wholesale inflation. Newly created districts use their parent district's yield history.
- **In-sample backtest:** contracts were designed and tested on the same period, so future performance could be worse.

## Running the code

**1. Install the dependencies** (Python 3):

```bash
pip install numpy pandas scipy scikit-learn statsmodels matplotlib geopandas shapely xarray netCDF4 ruptures
```

**2. Place the raw data** in the project root:

```
Rainfall_data/      IMD rainfall, yearly .nc files
Max_temp_data/      IMD maximum temperature, yearly .GRD files
Min_temp_data/      IMD minimum temperature, yearly .GRD files
Wheat_APY/          District wheat area, production and yield
gadm41_IND_shp/     GADM district shapefile
analysing_data_debug/wheat_prices_processed/    Cleaned mandi prices
```

**3. Set the project path.** Change `BASE_DIR` at the top of each script to your own folder. Many scripts also accept `--base-dir`.

**4. Run the scripts in this order:**

```bash
# Phase 0
python phase0/weather_preprocessing.py
# This script writes to output/. Move its files to phase0/output/ before continuing.
python phase0/weather_feature_engineering.py
python phase0/apy_preprocessing.py
python phase0/apy_feature_engineering.py
python phase0/price_preprocessing.py
python phase0/price_feature_engineering.py
python phase0/mask_imputation_confounded_features.py

# Phase 1
python phase1/clustering.py --k 4

# Phase 2 (the first script is in archive/ but is still required)
python phase2/archive/phase2_step1_yield_preprocessing.py --cluster-variant k4
python phase2/phase2a_data_assembly.py --run k4
python phase2/phase2b_linear_regression.py
python phase2/phase2c_tree_models.py
python phase2/phase2d_evt_tail_risk.py
python phase2/phase2e_reconciliation.py

# Phases 3 to 5
python phase3/phase3_contract_specification.py --cluster-variant k4
python phase4/phase4_pricing.py
python phase5/phase5_backtesting.py
```

Each phase writes its results to its own `output/` folder.

## Repository structure

```
phase0/    Preprocessing and feature engineering
phase1/    Clustering and zone map
phase2/    Weather–yield modelling (archive/ holds earlier versions)
phase3/    Contract specification
phase4/    Pricing
phase5/    Backtesting
analysing_data_debug/    Price data quality checks
scrapper.py              Crop statistics scraper
get_price_data.ipynb     Mandi price download
price_cleaning.py        Fills missing price years
```

## Future work

- Extend to other crops and states
- Add soil, irrigation, remote-sensing and seasonal-forecast data to reduce basis risk
- Test contracts on seasons not used to design them
- Add commercial loadings to the premiums
