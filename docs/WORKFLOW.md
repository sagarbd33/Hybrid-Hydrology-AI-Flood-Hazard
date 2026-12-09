# WORKFLOW.md — Running the AHEAD Framework

This document walks through one complete run of **AHEAD**, from the CMIP6 extraction to the hazard–exposure zones.
Each step names the script, what it reads, what it writes and the paper section it supports.

For the internal logic and settings of each script, see [`MODULES.md`](MODULES.md).
For file formats and the folder layout, see [`DATA.md`](DATA.md).

---

## 0. Overview

```
Module A  Climate forcing         gee/01–04  →  01  →  02  →  03/03b/03c  →  04  →  05/05b/05c
Module B  Streamflow              HEC-HMS GUI calibration  →  06  →  06b  →  07
Module C  Stage and frequency     08  →  08b  →  08c, 08d  →  09
Module D  Inundation, exposure    ArcGIS 10.5 (Section 5 below)
```

| Period | Use |
|---|---|
| 1984–1985 | HEC-HMS warm-up (CMIP6 historical) |
| 1986–2005 / 2006–2014 | Bias-correction fitting / independent check |
| 1986–2014 | Baseline; final bias-correction fit |
| 2018–2020 / 2021 | HEC-HMS and GRU calibration / independent validation |
| 2015–2020 | SSP warm-up |
| 2021–2047, 2048–2073, 2074–2099 | Near-future, mid-future and end-century periods |

---

## 1. Module A — Climate Forcing

```
Step A1 ▸ gee/01_nexgddp_cmip6_all_models.js          (Paper 2.3)
          - NEX-GDDP-CMIP6 daily pr, tasmin, tasmax, rsds for every model, historical.
          - Area-weighted catchment mean ('areal' mode).
          - Writes: CMIP6/Areal_historical_<model>_1984_2014.csv

Step A2 ▸ gee/04_cpc_subbasin_temperature.js           (Paper 2.2)
          - CPC observed mean temperature of the 12 sub-basins.
          - Writes: Observed Data/Subbasin_TAVG_CPC_1984_2014.csv

Step A3 ▸ scripts/01_areal_rainfall.py                 (Paper 2.2)
          - Rain-gauge QC: non-numeric codes, zero annual totals and zero monthly totals in Apr–Oct = missing.
          - Thiessen weights of the 12 gauges; daily areal rainfall from the gauges reporting each day.
          - Merges CPC temperature and ERA5 solar radiation.
          - Writes: Results/01_observed/Observed_areal_daily.csv, Thiessen_weights_all.csv, QC tables

Step A4 ▸ scripts/02_rank_gcms.py                      (Paper 3.1, 4.1; Fig. 3)
          - Monthly means 1986–2014; Rank Score (Eq. 1) from RMSE, MSE and R², equal weights.
          - Selects five GCMs per variable.
          - Writes: Results/02_gcm_ranking/Top5_GCMs_and_Weights.csv, Ranking_<var>.csv, Fig_3_GCM_Ranking.png

Step A5 ▸ gee/02_nexgddp_cmip6_top5.js, gee/03_nexgddp_cmip6_hechms_inputs.js   (Paper 2.3)
          - Selected GCMs only: basin means for SSP245 and SSP585 (GRU forcing),
            rainfall at the 12 gauges and sub-basin mean temperature (HEC-HMS forcing).
          - Writes: CMIP6/SSPs/, CMIP6/Stationwise/(SSPs/), CMIP6/Subbasin/(SSPs/)

Step A6 ▸ scripts/03_bias_correction_xgboost.py, 03b_…station.py, 03c_…subbasin.py   (Paper 3.1)
          - Quantile-trained XGBoost transfer tables per calendar month (3-month window).
          - Fitted on 1986–2005, checked on 2006–2014, refitted on 1986–2014.
          - 03: basin means (four variables); 03b: gauge rainfall; 03c: sub-basin temperature.
          - Writes: Results/03_bias_correction/(station/, subbasin/) Transfer_*.csv, Validation_summary_*.csv

Step A7 ▸ scripts/04_bias_correction_comparison.py     (Paper 4.1; Fig. 4, Table 4)
          - Raw GCM vs quantile mapping vs quantile-trained XGBoost on 2006–2014.
          - Quantile RMSE and MSE, extreme-rainfall indices.
          - Writes: Results/04_bias_correction_comparison/, Fig_4_Bias_Correction_RMSE_MSE.png

Step A8 ▸ scripts/05_apply_bias_correction.py, 05b_…station.py, 05c_…subbasin.py   (Paper 3.1, 4.1)
          - Quantile delta mapping (Cannon et al., 2015) with 30-year moving windows,
            so the GCM change signal is kept.
          - Checks the far-future change signal, raw vs corrected.
          - Writes: Results/05_bias_corrected/forcing/ (GRU), station/forcing/ and subbasin/forcing/ (HEC-HMS)
```

---

## 2. Module B — Streamflow

```
Step B0 ▸ HEC-HMS 4.10 GUI (outside the scripts)        (Paper 3.2)
          - SMA loss, Clark unit hydrograph, Muskingum routing; 12 sub-basins.
          - Calibrated on 2018–2020 (Differential Evolution, RMSE, population 120, 100 iterations),
            validated on 2021.
          - Project saved as HEC-HMS/HMS_Projects/Observed_CalVal (run "Cal").
          - Daily observed forcing and the simulated discharge of this run form
            GRU/HEC-HMS-GRU/GRU_training_2018_2020.csv and GRU_validation_2021.csv.

Step B1 ▸ scripts/06_hms_cmip6_runs.py                  (Paper 3.2)
          - Copies the calibrated project 15 times (5 GCMs × historical, SSP245, SSP585).
          - Writes the bias-corrected gauge rainfall and sub-basin temperature into each project's DSS file.
          - Runs all 15 projects in one HEC-HMS engine call (Jython).
          - Reads the Outlet discharge for 1986–2014 and 2021–2099.
          - Writes: Results/06_hec_hms/HMS_Q_<scenario>.csv, HMS_Q_summary.csv

Step B2 ▸ scripts/06b_train_hybrid_gru.py               (Paper 3.2, 4.2; Table 5)
          - Inputs: precip, tmin, tmax, srad and HEC-HMS discharge; target: observed discharge.
          - 15-day look-back window; 70/30 split of 2018–2020; independent check on 2021.
          - Writes: GRU/HEC-HMS-GRU/Model_GRU.keras, Scaler_GRU.pkl;
                    Results/06b_hybrid_gru_training/GRU_performance.csv, Predictions_*.csv

Step B3 ▸ scripts/07_gru_cmip6.py                       (Paper 3.2, 4.4)
          - Applies the trained network to the 15 runs (bias-corrected basin forcing + HEC-HMS discharge).
          - Checks the projected inputs against the training range.
          - Writes: Results/07_hybrid_gru/GRU_Q_<scenario>.csv, GRU_Q_summary.csv, GRU_change_summary.csv
```

---

## 3. Module C — Stage and Frequency

```
Step C1 ▸ scripts/08_rating_curve_fit.py                (Paper 3.3, 4.3; Table 6)
          - PELT change points on the standardised rating residuals → current stable rating period.
          - Bayesian power law H = h0 + (Q/a)^(1/b) + ε with heteroscedastic error, emcee MCMC.
          - Test 1: record flood of June–July 2022, change point from earlier data only.
          - Test 2: blocked cross-validation (2-month blocks) inside the current period.
          - Benchmark: XGBoost stage model.
          - Writes: Results/08_rating_curve/Table6_rating_curve.csv, models/Rating_curve_posterior.csv

Step C2 ▸ scripts/08b_stage_projection.py               (Paper 3.3, 4.4)
          - 500 posterior rating curves applied to the hybrid discharge of each GCM.
          - Daily and annual maximum stage; ensemble mean of the five GCMs.
          - Writes: Stage_<scenario>.csv, Stage_AMS_<scenario>.csv, Ensemble_AMS_<scenario>.csv

Step C3 ▸ scripts/08d_trend_analysis.py                 (Paper 3.3, 4.4; Table 7)
          - Period means and change from the baseline.
          - Mann–Kendall (Hamed–Rao if lag-1 autocorrelation is significant), Sen's slope,
            on the ensemble mean and on each GCM.
          - Writes: Table7_trends.csv, Trend_ensemble.csv, Trend_per_GCM.csv

Step C4 ▸ scripts/08c_paper_figures.py                  (Paper 4.3, 4.4; Figs 8–10)

Step C5 ▸ scripts/09_flood_frequency.py                 (Paper 3.4, 4.5; Table 8, Figs 11–12)
          - L-moment fits of GEV, Gumbel, Log10-Normal, Gamma and Log-Logistic to each GCM.
          - K-S and A-D with bootstrap p-values, chi-square on equiprobable classes, AIC.
          - Return levels per GCM, ensemble mean, 90% bootstrap interval.
          - Non-stationary GEV (location linear in time), likelihood-ratio test.
          - Design stages at T = 10, 100, 1000 years → hazard classes H1–H4.
          - Writes: Results/09_flood_frequency/Table8_design_levels.csv, Return_levels.csv, FFA_*.csv
```

---

## 4. Hazard Classes

| Class | Flood frequency | Stage range |
|---|---|---|
| H1 (very high) | More frequent than 10-year | ≤ H₁₀ |
| H2 (high) | 10- to 100-year | H₁₀ – H₁₀₀ |
| H3 (moderate) | 100- to 1000-year | H₁₀₀ – H₁₀₀₀ |
| H4 (low) | Rarer than 1000-year | ≥ H₁₀₀₀ |

The design stages come from `Table8_design_levels.csv`. They are converted to water surface elevation by adding the
gauge zero of Bairabi, **12.79 m above mean sea level**.

---

## 5. Module D — Inundation and Exposure (ArcGIS 10.5)

These steps were carried out in ArcGIS 10.5 with Spatial Analyst and are not scripted.

```
Step D1 ▸ DEM preparation                                (Paper 3.5)
          - SRTM 30 m DEM → Fill → Flow Direction → Flow Accumulation → river network (source layer).

Step D2 ▸ Depth condition
          - For each class boundary: H_T = design stage + 12.79 m.
          - D_i = H_T − Z_i (Raster Calculator); cells with D_i > 0 are candidates.

Step D3 ▸ Hydraulic connection
          - Slope (rise over run) → cost raster C_i = 1 + β·S_i, with β = 1.
          - Cost Distance from the river network.
          - Region Group on the candidate cells; only regions connected to the river network are kept.
          - No maximum accumulated cost is applied, so the extent does not depend on β.

Step D4 ▸ Hazard map                                     (Paper 4.6; Table 9)
          - Each cell takes the class of the most frequent flood that inundates it (H1–H4).

Step D5 ▸ Validation
          - Flood of 11–14 June 2018: GPS-surveyed flood mark and Sentinel-1 SAR flood extent.

Step D6 ▸ Exposure                                       (Paper 3.6, 4.7; Table 10)
          - Area of interest: Bairabi administrative boundary (3.42 km²).
          - Inventory: 1,630 buildings (digitised and field-checked), 21 critical facilities,
            NH6, NH6 bypass and railway.
          - Each building and facility takes the class of the zone it lies in;
            road and railway lines are split at zone boundaries to get their length per zone.
          - Zones: E1 (H1), E2 (H2), E3 (H3), E4 (H4). The inventory is held fixed in both scenarios.
```
