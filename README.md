# AHEAD: Assessing Hazard and Exposure under climate-Altered Discharge

Code for:

> Debbarma, S., Bandyopadhyay, A., Bhadra, A. *AHEAD: a novel hybrid framework translating
> climate projections into local-scale flood hazard and exposure in a data-scarce mountain basin.*
> Submitted to *Hydrological Sciences Journal*.

**Study area:** Tlawng River Basin above the Bairabi gauge, Mizoram, India.

**Contact:** Sagar Debbarma (sagarbd33@gmail.com), Department of Agricultural Engineering,
North Eastern Regional Institute of Science and Technology (NERIST), Arunachal Pradesh, India.

The repository contains code only. No observed or model data are included (see [Data](#data)).

## Workflow

AHEAD carries CMIP6 projections through to flood hazard and exposure in four modules (Fig. 2 of the paper).

```
A  Climate forcing        NEX-GDDP-CMIP6 -> GCM ranking -> quantile-trained XGBoost bias correction (QDM)
        |  bias-corrected rainfall, temperature and solar radiation, five GCMs
B  Streamflow             HEC-HMS (SMA, Clark, Muskingum) -> hybrid HEC-HMS–GRU
        |  daily discharge at Bairabi, 1986–2014 and 2021–2099, per GCM
C  Stage and frequency    Bayesian power-law rating curve with change-point detection
                          -> annual maximum stage -> trends -> GEV flood frequency analysis
        |  design water levels of the hazard classes H1–H4
D  Inundation, exposure   terrain-based cost-distance mapping and exposure overlay (ArcGIS, see below)
```

## Scripts

Run the scripts in numerical order. Each script reads the outputs of the earlier ones.

| Script | Purpose | Paper |
|---|---|---|
| `gee/01_nexgddp_cmip6_all_models.js` | NEX-GDDP-CMIP6 daily basin means, all models, historical (for ranking) | 2.3 |
| `gee/02_nexgddp_cmip6_top5.js` | Basin means of the selected GCMs, SSP245 and SSP585 | 2.3 |
| `gee/03_nexgddp_cmip6_hechms_inputs.js` | Rainfall at the 12 gauges and sub-basin mean temperature (HEC-HMS inputs) | 2.3 |
| `gee/04_cpc_subbasin_temperature.js` | Observed CPC sub-basin mean temperature | 2.2 |
| `scripts/01_areal_rainfall.py` | Rain-gauge quality control, Thiessen areal rainfall, observed basin forcing | 2.2 |
| `scripts/02_rank_gcms.py` | Rank Score (Eq. 1), five GCMs per variable and their weights | 3.1, 4.1, Fig. 3, Table 4 |
| `scripts/03_bias_correction_xgboost.py` | Quantile-trained XGBoost transfer tables, basin means | 3.1 |
| `scripts/03b_bias_correction_station.py` | Same, rainfall at each gauge | 3.1, 4.1 |
| `scripts/03c_bias_correction_subbasin.py` | Same, mean temperature of each sub-basin | 3.1, 4.1 |
| `scripts/04_bias_correction_comparison.py` | Raw vs quantile mapping vs XGBoost on 2006–2014, extreme indices | 4.1, Fig. 4, Table 4 |
| `scripts/05_apply_bias_correction.py` | Quantile delta mapping of the projections, forcing sets for the GRU | 3.1, 4.1 |
| `scripts/05b_apply_bias_correction_station.py` | Same, gauge rainfall for HEC-HMS | 3.1 |
| `scripts/05c_apply_bias_correction_subbasin.py` | Same, sub-basin temperature for HEC-HMS | 3.1 |
| `scripts/06_hms_cmip6_runs.py` | 15 HEC-HMS runs (5 GCMs × historical, SSP245, SSP585) | 3.2 |
| `scripts/06b_train_hybrid_gru.py` | Training of the hybrid HEC-HMS–GRU network (2018–2020) and its evaluation, including 2021 | 3.2, 4.2, Table 5 |
| `scripts/07_gru_cmip6.py` | Hybrid HEC-HMS–GRU discharge for the 15 runs | 3.2, 4.4 |
| `scripts/08_rating_curve_fit.py` | Rating shifts (PELT), Bayesian rating curve (MCMC), tests against XGBoost | 3.3, 4.3, Table 6 |
| `scripts/08b_stage_projection.py` | Daily and annual maximum stage, ensemble mean of the GCMs | 3.3, 4.4 |
| `scripts/08c_paper_figures.py` | Figures 8, 9 and 10 | 4.3, 4.4 |
| `scripts/08d_trend_analysis.py` | Period changes, Mann–Kendall and Sen's slope | 3.3, 4.4, Table 7 |
| `scripts/09_flood_frequency.py` | L-moment frequency analysis, goodness of fit, return levels, non-stationarity check | 3.4, 4.5, Table 8, Figs. 11, 12 |

Each Python script is written in Spyder cells (`#%%`). Set the project folder once at the top of
each script:

```python
BASE = Path(r"C:\Users\AE-lab\Downloads\Paper 6")
```

### Steps carried out outside these scripts

* **HEC-HMS calibration** (Section 3.2) was done in the HEC-HMS 4.10 interface. Script 06 copies the
  calibrated project (`HEC-HMS/HMS_Projects/Observed_CalVal`) and changes only the forcing.
* **Inundation mapping and exposure** (Sections 3.5, 3.6) were done in ArcGIS 10.5: sink filling,
  slope cost raster, Cost Distance from the river network, depth condition and Region Group,
  then overlay of the hazard classes on buildings, roads and critical facilities.

## Expected folder layout

```
<BASE>/
├── Observed Data/      ObservedPr.csv, Tlawng_Temp_Min_Max_CPC.csv, Solar_Radiation_Tlawng_ERA5.csv,
│                       Subbasin_TAVG_CPC_1984_2014.csv, Stage_Discharge.csv, Discharge Obs.csv
├── Rainfall_Lat_Lon.csv, Tlawng Subbasin.zip
├── CMIP6/              Areal_historical_<model>_1984_2014.csv
│   ├── SSPs/           Areal_<ssp>_<model>_2015_2099.csv
│   ├── Stationwise/    Station_PR_historical_<model>_1984_2014.csv   (+ SSPs/)
│   └── Subbasin/       Subbasin_TAVG_historical_<model>_1984_2014.csv (+ SSPs/)
├── HEC-HMS/            HEC-HMS-4.10/, HMS_Projects/Observed_CalVal/
├── GRU/HEC-HMS-GRU/    GRU_training_2018_2020.csv, GRU_validation_2021.csv
│                       (Date, precip, tmin, tmax, srad, simdischarge, discharge);
│                       Model_GRU.keras and Scaler_GRU.pkl are written by 06b
└── Results/            created by the scripts (01_observed … 09_flood_frequency, Figures)
```

## Installation

Python 3.10–3.12.

```
git clone https://github.com/sagarbd33/Hybrid-Hydrology-AI-Flood-Hazard.git
cd Hybrid-Hydrology-AI-Flood-Hazard
pip install -r requirements.txt
```

Scripts 06 and 07 also need HEC-HMS 4.10 (U.S. Army Corps of Engineers, free) and `pydsstools` 2.x
to read and write HEC-DSS files. The Earth Engine scripts run in the Google Earth Engine Code Editor;
the catchment and sub-basin polygons must first be uploaded as Earth Engine assets, and the asset
paths at the top of each script changed accordingly.

## Data

The data are not redistributed here.

| Data | Source | Access |
|---|---|---|
| Daily rainfall, 12 gauges, 1986–2024; soil texture | Irrigation and Water Resources Department (IWRD), Mizoram | On request to IWRD |
| Daily discharge and stage at Bairabi, 2017–2022 | Central Water Commission (CWC), India | Restricted; on request to CWC |
| Daily minimum and maximum temperature | NOAA CPC Global Unified Temperature | Public |
| Surface solar radiation | ECMWF ERA5 | Public |
| Climate projections | NASA NEX-GDDP-CMIP6 (via Google Earth Engine) | Public |
| DEM | SRTM 30 m (USGS Earth Explorer) | Public |
| Land use and land cover | Esri Sentinel-2 Land Cover, 2022 | Public |

The calibrated HEC-HMS project, the trained GRU network and the derived data are available from the
corresponding author on reasonable request.

## Citation

See `CITATION.cff`. The code submitted with the first version of the manuscript is kept under the
tag `v1-submitted`.

## Licence

MIT (see `LICENSE`).
