# MODULES.md — Source Code Reference

This document describes each script in `gee/` and `scripts/`: its purpose, main settings, inputs and outputs.
Scripts are listed in execution order. All Python paths are relative to the project folder `BASE`
(see [`DATA.md`](DATA.md)). All settings sit in the first cell (`#%% Paths and settings`) of each script.

---

## Module A — Climate Forcing

### `gee/01_nexgddp_cmip6_all_models.js`

**Purpose:** Extracts daily NEX-GDDP-CMIP6 series for every available model, used to rank the GCMs.

**Key settings:** `MODE` (`'areal'` area-weighted catchment mean, or `'station'` grid cell at each gauge);
`SCENARIOS` (default `['historical']`); variables `pr` (mm/day), `tasmax`, `tasmin` (°C), `rsds` (kWh/m²/day),
converted from the native units on the server.

**Outputs:** `CMIP6/Areal_historical_<model>_1984_2014.csv` (Google Drive export).

---

### `gee/02_nexgddp_cmip6_top5.js`

**Purpose:** Same extraction for the selected GCMs only, for SSP245 and SSP585 (2015–2099).

**Outputs:** `CMIP6/SSPs/Areal_<ssp>_<model>_2015_2099.csv`; station-wise rainfall in `'station'` mode.

---

### `gee/03_nexgddp_cmip6_hechms_inputs.js`

**Purpose:** HEC-HMS forcing of the selected GCMs: rainfall at the 12 gauges (`VARIABLE = 'pr'`) or mean temperature of
the 12 sub-basins (`VARIABLE = 'tavg'`), for historical, SSP245 and SSP585.

**Outputs:** `CMIP6/Stationwise/(SSPs/)Station_PR_<scenario>_<model>_*.csv`,
`CMIP6/Subbasin/(SSPs/)Subbasin_TAVG_<scenario>_<model>_*.csv`.

---

### `gee/04_cpc_subbasin_temperature.js`

**Purpose:** Observed daily mean temperature of the 12 sub-basins from NOAA CPC (1984–2014), averaged at 1 km.

**Outputs:** `Observed Data/Subbasin_TAVG_CPC_1984_2014.csv` (missing = −9999).

---

### `scripts/01_areal_rainfall.py`

**Purpose:** Observed basin forcing for 1986–2014.

**Key features:**
- Rain-gauge QC. Non-numeric codes, station-years with a zero total and station-months with a zero total in the wet
  months (April–October) are set to missing.
- Thiessen polygons of the 12 gauges, clipped to the sub-basins (UTM 46N).
- Daily areal rainfall uses only the gauges that reported on that day, with weights renormalised.
- Merges basin-mean CPC temperature and ERA5 solar radiation.

**Inputs:** `Observed Data/ObservedPr.csv`, `Tlawng_Temp_Min_Max_CPC.csv`, `Solar_Radiation_Tlawng_ERA5.csv`,
`Rainfall_Lat_Lon.csv`, `Tlawng Subbasin.zip`.

**Outputs (`Results/01_observed/`):** `Observed_areal_daily.csv`, `Thiessen_weights_all.csv`,
`Rain_station_QC.csv`, `Rain_missing_by_year.csv`, `Thiessen_map.png`.

---

### `scripts/02_rank_gcms.py`

**Purpose:** Ranks the GCMs and selects five per variable (Paper Eq. 1, Fig. 3).

**Key features:**
- Compares monthly means of 1986–2014 (348 values) with the observed basin forcing (`TIME_SCALE = "monthly"`).
- Rank Score from normalised RMSE, MSE and R² with equal weights (`RS_WEIGHTS`).
- Selects `TOP_N = 5` models per variable and their weights.

**Outputs (`Results/02_gcm_ranking/`):** `Ranking_<var>.csv`, `Top5_GCMs_and_Weights.csv`, `Fig_3_GCM_Ranking.png`.

---

### `scripts/03_bias_correction_xgboost.py`, `03b_bias_correction_station.py`, `03c_bias_correction_subbasin.py`

**Purpose:** Quantile-trained XGBoost bias correction (Paper Section 3.1).

**Key features:**
- For each calendar month, 200 matched quantile pairs (0.5–99.5%) are taken from a 3-month window (`WINDOW = 1`).
- XGBoost (400 trees, depth 3, learning rate 0.05) learns observed from modelled quantiles; isotonic regression makes
  the transfer function monotonic, stored as a 400-point table.
- Rainfall below 0.1 mm/day is dry; the GCM dry-day threshold is set so that its dry-day frequency matches the observed one.
- Fitted on 1986–2005 and checked on 2006–2014 (`CAL`, `VAL`), then refitted on 1986–2014 (`FIT`) for the projections.
- `03`: basin means of the four variables (GRU forcing). `03b`: rainfall at each gauge, with the gauge QC of 01.
  `03c`: sub-basin mean temperature, with outliers beyond 5 SD of the monthly mean removed.

**Outputs:** `Results/03_bias_correction/` (`station/`, `subbasin/`): `Transfer_*.csv`, `Validation_summary_*.csv`,
quantile-RMSE figures.

---

### `scripts/04_bias_correction_comparison.py`

**Purpose:** Compares raw GCM output, empirical quantile mapping and quantile-trained XGBoost on the independent
period 2006–2014 (Paper Section 4.1, Fig. 4, Table 4).

**Key features:** quantile RMSE and MSE over the 1–99% quantiles; extreme-rainfall indices with a 1 mm wet-day
threshold; Kolmogorov–Smirnov distance; mean of the top-5 GCMs.

**Outputs (`Results/04_bias_correction_comparison/`):** comparison tables, `Fig_4_Bias_Correction_RMSE_MSE.png`.

---

### `scripts/05_apply_bias_correction.py`, `05b_apply_bias_correction_station.py`, `05c_apply_bias_correction_subbasin.py`

**Purpose:** Applies the transfer tables to the historical and SSP series.

**Key features:**
- Quantile delta mapping (`METHOD = "qdm"`, Cannon et al., 2015). Future quantiles come from 30-year moving windows
  centred on each decade. Rainfall changes are relative (ratio, not used below 1 mm/day); temperature and radiation
  changes are additive.
- Rainfall screening limit of 3 × the seasonal historical maximum.
- Historical output covers 1984–2014, including two warm-up years for HEC-HMS.
- Check that the far-future (2070–2099) change signal of the raw GCM is kept after correction.
- `05`: basin forcing sets, one per precipitation GCM (GRU). `05b`: gauge rainfall. `05c`: sub-basin temperature
  (HEC-HMS).

**Outputs:** `Results/05_bias_corrected/` (`forcing/`, `station/forcing/`, `subbasin/forcing/`),
`Change_signal_check.csv` and `.png`.

---

## Module B — Streamflow

### `scripts/06_hms_cmip6_runs.py`

**Purpose:** Runs the calibrated HEC-HMS model with the bias-corrected forcing of the five GCMs for the historical,
SSP245 and SSP585 scenarios (15 runs).

**Key features:**
- **Step 1.** Copies the calibrated project `Observed_CalVal` to `HEC-HMS/HMS_Projects/CMIP6/CMIP6_<scenario>_<model>`
  and updates the control dates. Basin model (`Tlawng_SMA_FN`), meteorological model and parameters are unchanged.
- **Step 2.** Writes daily gauge rainfall (`PER-CUM`, mm) and sub-basin temperature into each project's DSS file
  with `pydsstools`, using the pathnames of the existing gages.
- **Step 3.** Writes one Jython script that opens and computes run `Cal` of all 15 projects, and runs it with the
  HEC-HMS 4.10 Java runtime. Progress and errors are printed; each run's log is checked.
- **Step 4.** Reads the daily flow of element `OUTLET` (Bairabi) for 1986–2014 and 2021–2099.

**Inputs:** `HEC-HMS/HEC-HMS-4.10/`, `HEC-HMS/HMS_Projects/Observed_CalVal/`, outputs of 05b and 05c.

**Outputs (`Results/06_hec_hms/`):** `HMS_Q_<scenario>.csv` (one column per GCM), `HMS_Q_summary.csv`,
`Fig_HMS_annual_max.png`.

---

### `scripts/06b_train_hybrid_gru.py`

**Purpose:** Trains the hybrid HEC-HMS–GRU network and evaluates it (Paper Sections 3.2, 4.2, Table 5).

**Key features:**
- Inputs: `precip`, `tmin`, `tmax`, `srad`, `simdischarge` (HEC-HMS); target: observed `discharge`.
- Min–max scaling of inputs and target; 15-day look-back window (`N_STEPS = 15`).
- 2018–2020 split 70/30 into training and testing (`train_test_split`, seed 42); 2021 kept for independent validation.
- Network: GRU 256 (ReLU, L2 0.01) → GRU 128 → GRU 16, dropout 0.2 after each, Dense(1, swish).
- Nadam (learning rate 0.001), MSE loss, batch size 24, at most 150 epochs, early stopping on the validation loss (patience 20,
  best weights restored).
- Metrics: NSE, RMSE, MAE, PBIAS, R².

**Inputs:** `GRU/HEC-HMS-GRU/GRU_training_2018_2020.csv`, `GRU_validation_2021.csv`.

**Outputs:** `GRU/HEC-HMS-GRU/Model_GRU.keras`, `Scaler_GRU.pkl` (tuple of input and target scalers);
`Results/06b_hybrid_gru_training/GRU_performance.csv`, `Predictions_<set>.csv`, `Fig_GRU_training.png`.

---

### `scripts/07_gru_cmip6.py`

**Purpose:** Hybrid HEC-HMS–GRU discharge for the 15 CMIP6 runs.

**Key features:**
- Loads `Model_GRU.keras` and `Scaler_GRU.pkl`; builds 15-day input sequences from the bias-corrected basin forcing
  (05) and the HEC-HMS discharge (06), in the training order of the features.
- Reports the share of projected inputs outside the training range (`Input_range_check.csv`).
- Period means for 1986–2014, 2021–2047, 2048–2073 and 2074–2099, and change from the baseline.

**Outputs (`Results/07_hybrid_gru/`):** `GRU_Q_<scenario>.csv`, `GRU_Q_summary.csv`, `GRU_change_summary.csv`,
`Fig_GRU_annual_max.png`.

---

## Module C — Stage and Frequency

### `scripts/08_rating_curve_fit.py`

**Purpose:** Bayesian discharge–stage rating curve for the current rating period (Paper Sections 3.3, 4.3, Table 6).

**Key features:**
- Power law H = h₀ + (Q/a)^(1/b) + ε, with heteroscedastic error σ = g₁ + g₂Q^τ and flat priors inside physical bounds.
- **Step 1.** PELT change points (`ruptures`, minimum segment 120 days, penalty 40) on the standardised residuals of a
  maximum-likelihood fit; the last segment is the current rating period.
- **Step 2 – Test 1.** Record flood of June–July 2022 predicted from a curve fitted only to earlier data.
- **Step 3 – Test 2.** Blocked cross-validation with 2-month blocks inside the current period.
- Benchmark: XGBoost stage model (300 trees, depth 2) on the same tests.
- MCMC with `emcee` (32 walkers, 6,000 steps, 3,000 burn-in); scores: NSE, RMSE, bias, RMSE of the top 10%, CRPS,
  90% coverage and width.
- **Steps 6–7.** Final fit on the whole current period, saved as the posterior sample.

**Inputs:** `Observed Data/Stage_Discharge.csv` (Date, stage, discharge).

**Outputs (`Results/08_rating_curve/`):** `Table6_rating_curve.csv`, `Rating_curve_parameters.csv`,
`models/Rating_curve_posterior.csv`, `models/Rating_curve_settings.csv`, `*_predictions.csv`, figures.

---

### `scripts/08b_stage_projection.py`

**Purpose:** Converts the hybrid discharge to stage.

**Key features:** 500 posterior rating curves (`N_CURVES`) applied to each GCM's daily discharge; daily and annual
maximum stage per GCM; ensemble mean of the five GCMs; period summaries.

**Outputs (`Results/08_rating_curve/`):** `Stage_<scenario>.csv`, `Stage_AMS_<scenario>.csv`,
`Ensemble_AMS_<scenario>.csv`, `Stage_summary.csv`, `Fig_annual_max_Q_H.png`.

---

### `scripts/08d_trend_analysis.py`

**Purpose:** Period changes and trends of annual maximum discharge and stage (Paper Table 7).

**Key features:** Mann–Kendall test at α = 0.05, switched to the Hamed–Rao modification when the lag-1
autocorrelation is significant; Sen's slope; tests on the ensemble mean and on each GCM, with the number of GCMs
that agree.

**Outputs (`Results/08_rating_curve/`):** `Table7_trends.csv`, `Trend_ensemble.csv`, `Trend_per_GCM.csv`.

---

### `scripts/08c_paper_figures.py`

**Purpose:** Publication figures 8 (rating curve evaluation), 9 (annual maxima with 11-year moving average and GCM
range) and 10 (period comparison), at 600 dpi.

**Outputs:** `Results/Figures/Fig_8_RatingCurve.png`, `Fig_9_AnnMax.png`, `Fig_10_Periods.png`.

---

### `scripts/09_flood_frequency.py`

**Purpose:** Flood frequency analysis of the annual maximum stage and design levels of the hazard classes
(Paper Sections 3.4, 4.5, Table 8, Figs 11–12).

**Key features:**
- **Step 1.** L-moment fits of GEV, Gumbel, Log10-Normal, Gamma and Log-Logistic to each GCM and scenario.
  Goodness of fit by Kolmogorov–Smirnov and Anderson–Darling with parametric-bootstrap p-values, chi-square on
  equiprobable classes, and AIC.
- **Step 2.** Return levels for T = 2–1000 years per GCM; ensemble mean and 90% bootstrap interval (500 samples).
- **Step 3.** Design stages at T = 10, 100 and 1000 years from the adopted distribution (`ADOPTED = "GEV"`).
- **Step 4.** Non-stationarity check: GEV with a location parameter linear in time, likelihood-ratio test.

**Outputs:** `Results/09_flood_frequency/Table8_design_levels.csv`, `Return_levels.csv`, `FFA_parameters.csv`,
`FFA_GoF.csv`, `FFA_GoF_summary.csv`, `FFA_nonstationary.csv`; `Results/Figures/Fig_11_GoF.png`,
`Fig_12_FrequencyCurves.png`.

---

## Module D — Inundation and Exposure

Carried out in ArcGIS 10.5; see [`WORKFLOW.md`](WORKFLOW.md), Section 5.
