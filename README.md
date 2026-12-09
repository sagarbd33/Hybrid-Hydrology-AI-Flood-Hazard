# AHEAD: Assessing Hazard and Exposure under climate-Altered Discharge
### From CMIP6 projections to local-scale flood hazard and exposure in a data-scarce mountain basin

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.12-blue.svg)](https://www.python.org/)
[![Earth Engine](https://img.shields.io/badge/Google%20Earth%20Engine-JavaScript-orange.svg)](https://code.earthengine.google.com/)
[![HEC-HMS](https://img.shields.io/badge/HEC--HMS-4.10-lightgrey.svg)](https://www.hec.usace.army.mil/software/hec-hms/)
[![Version](https://img.shields.io/badge/version-2.0.0-green.svg)](CITATION.cff)
[![Status](https://img.shields.io/badge/article-under%20review%20(HSJ)-blue.svg)](#7-citation)

---

## 1. Overview

**AHEAD** is a hybrid framework that carries daily CMIP6 climate projections through river discharge and stage to
probabilistic flood hazard and the exposure of buildings, critical facilities and transport networks. It is built for
mountain basins with short gauge records, unstable rating curves and no hydrodynamic model.

The framework is applied to the **Tlawng River Basin above the Bairabi gauge, Mizoram, northeast India**
(basin area about 3,500 km²; area of interest of 3.42 km² at Bairabi town), for the baseline (1986–2014) and for SSP245
and SSP585 (2021–2099).

AHEAD has four modules:

| Module | What it does | Code in this repository |
|---|---|---|
| **A. Climate forcing** | GCM ranking, quantile-trained XGBoost bias correction, quantile delta mapping | `gee/01–04`, `scripts/01–05c` |
| **B. Streamflow** | HEC-HMS (SMA, Clark, Muskingum) and a hybrid HEC-HMS–GRU network | `scripts/06–07` |
| **C. Stage and frequency** | Bayesian power-law rating curve with change-point detection, trends, GEV flood frequency analysis | `scripts/08–09` |
| **D. Inundation and exposure** | Terrain-based cost-distance mapping and exposure overlay | ArcGIS 10.5 (described in [`docs/WORKFLOW.md`](docs/WORKFLOW.md)) |

The associated article is under review in *Hydrological Sciences Journal*:

> Debbarma, S., Bandyopadhyay, A., & Bhadra, A. AHEAD: a novel hybrid framework translating climate projections into
> local-scale flood hazard and exposure in a data-scarce mountain basin. *Hydrological Sciences Journal* (under review).

---

## 2. Scientific Highlights

- **Hybrid streamflow model.** In independent validation (2021) the hybrid HEC-HMS–GRU raised NSE from **0.619**
  (HEC-HMS) to **0.734** and reduced RMSE by **15.5%**. The standalone GRU reached NSE = 0.686.
- **Unstable rating curve handled explicitly.** The rating shifted by up to **1.6 m** within five years. The
  change-point Bayesian rating curve predicted the record flood of June 2022 within **0.77 m**, whereas XGBoost
  underestimated it by 5.39 m.
- **Projected flows.** By 2074–2099 the ensemble-mean annual maximum discharge rises by **13.1%** (SSP245) and
  **26.2%** (SSP585), with significant increasing trends in three and five of the five GCMs.
- **Flood frequency.** The 100-year stage rises by **0.91 m** (SSP245) and **1.68 m** (SSP585). The present
  100-year flood would recur about every **34** and **18 years**.
- **Exposure.** Under SSP585, the buildings and the road and railway length in zones flooded more often than once a
  century are **3.7** and **5.4 times** those under SSP245.

---

## 3. Framework Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                     MODULE A: CLIMATE FORCING                       │
├─────────────────────────────────────────────────────────────────────┤
│  NASA NEX-GDDP-CMIP6 (Google Earth Engine)                          │
│        │                                                            │
│        ▼ [gee/01–04]                                                │
│  Basin means, gauge rainfall, sub-basin temperature, CPC observed   │
│        │                                                            │
│        ▼ [01_areal_rainfall.py]                                     │
│  Gauge QC, Thiessen areal rainfall, observed basin forcing          │
│        │                                                            │
│        ▼ [02_rank_gcms.py]                                          │
│  Rank Score (RMSE, MSE, R²) → five GCMs per variable                │
│        │                                                            │
│        ▼ [03 / 03b / 03c, checked by 04]                            │
│  Quantile-trained XGBoost transfer tables (1986–2005 vs 2006–2014)  │
│        │                                                            │
│        ▼ [05 / 05b / 05c]                                           │
│  Quantile delta mapping of SSP245 and SSP585 (change signal kept)   │
└─────────────────────────────────────────────────────────────────────┘
                                  │
┌─────────────────────────────────────────────────────────────────────┐
│                       MODULE B: STREAMFLOW                          │
├─────────────────────────────────────────────────────────────────────┤
│  HEC-HMS 4.10 calibrated in the GUI (2018–2020), validated (2021)   │
│        │                                                            │
│        ▼ [06_hms_cmip6_runs.py]                                     │
│  15 runs: 5 GCMs × historical, SSP245, SSP585 (Jython, HEC-DSS)     │
│        │                                                            │
│        ▼ [06b_train_hybrid_gru.py]                                  │
│  GRU on forcing + HEC-HMS discharge, 15-day window                  │
│        │                                                            │
│        ▼ [07_gru_cmip6.py]                                          │
│  Hybrid HEC-HMS–GRU daily discharge at Bairabi for the 15 runs      │
└─────────────────────────────────────────────────────────────────────┘
                                  │
┌─────────────────────────────────────────────────────────────────────┐
│                  MODULE C: STAGE AND FREQUENCY                      │
├─────────────────────────────────────────────────────────────────────┤
│  [08_rating_curve_fit.py]                                           │
│  PELT change points → current rating period → Bayesian power law   │
│  (heteroscedastic, emcee MCMC); tests against XGBoost               │
│        │                                                            │
│        ▼ [08b_stage_projection.py]                                  │
│  500 posterior curves → daily and annual maximum stage, ens. mean   │
│        │                                                            │
│        ▼ [08d_trend_analysis.py, 08c_paper_figures.py]              │
│  Period changes, Mann–Kendall / Hamed–Rao, Sen's slope; Figs 8–10   │
│        │                                                            │
│        ▼ [09_flood_frequency.py]                                    │
│  L-moment fits, K-S / A-D / χ² / AIC, GEV return levels, 90% CI,    │
│  non-stationary GEV check → hazard classes H1–H4 (T 10/100/1000)    │
└─────────────────────────────────────────────────────────────────────┘
                                  │
┌─────────────────────────────────────────────────────────────────────┐
│               MODULE D: INUNDATION AND EXPOSURE (ArcGIS)            │
├─────────────────────────────────────────────────────────────────────┤
│  Water level = stage + 12.79 m (gauge zero) → cost-distance flood   │
│  extent from the river network → overlay on buildings, roads,       │
│  railway, critical facilities → exposure zones E1–E4                │
└─────────────────────────────────────────────────────────────────────┘
```

Script-by-script details are in [`docs/WORKFLOW.md`](docs/WORKFLOW.md) and [`docs/MODULES.md`](docs/MODULES.md).

---

## 4. Repository Structure

```
Hybrid-Hydrology-AI-Flood-Hazard/
│
├── README.md                       ← This file
├── LICENSE                         ← MIT licence
├── CITATION.cff                    ← GitHub "Cite this repository" widget
├── requirements.txt                ← Python dependencies
├── .gitignore                      ← Excludes data, results and trained models
│
├── gee/                            ← Google Earth Engine (JavaScript)
│   ├── 01_nexgddp_cmip6_all_models.js     ← Module A: all GCMs, historical (ranking)
│   ├── 02_nexgddp_cmip6_top5.js           ← Module A: selected GCMs, SSP245 / SSP585
│   ├── 03_nexgddp_cmip6_hechms_inputs.js  ← Module A: gauge rainfall, sub-basin temperature
│   └── 04_cpc_subbasin_temperature.js     ← Module A: observed CPC sub-basin temperature
│
├── scripts/                        ← Python (Spyder cells, run in numerical order)
│   ├── 01_areal_rainfall.py                ← Module A: observed forcing
│   ├── 02_rank_gcms.py                     ← Module A: Rank Score, Fig. 3
│   ├── 03_bias_correction_xgboost.py       ← Module A: transfer tables, basin means
│   ├── 03b_bias_correction_station.py      ← Module A: transfer tables, gauges
│   ├── 03c_bias_correction_subbasin.py     ← Module A: transfer tables, sub-basins
│   ├── 04_bias_correction_comparison.py    ← Module A: Raw vs QM vs XGBoost, Fig. 4
│   ├── 05_apply_bias_correction.py         ← Module A: QDM, basin means (GRU forcing)
│   ├── 05b_apply_bias_correction_station.py   ← Module A: QDM, gauges (HEC-HMS)
│   ├── 05c_apply_bias_correction_subbasin.py  ← Module A: QDM, sub-basins (HEC-HMS)
│   ├── 06_hms_cmip6_runs.py                ← Module B: 15 HEC-HMS runs
│   ├── 06b_train_hybrid_gru.py             ← Module B: hybrid GRU training, Table 5
│   ├── 07_gru_cmip6.py                     ← Module B: hybrid discharge, 15 runs
│   ├── 08_rating_curve_fit.py              ← Module C: Bayesian rating curve, Table 6
│   ├── 08b_stage_projection.py             ← Module C: stage projections
│   ├── 08c_paper_figures.py                ← Module C: Figs 8–10
│   ├── 08d_trend_analysis.py               ← Module C: trends, Table 7
│   └── 09_flood_frequency.py               ← Module C: FFA, Table 8, Figs 11–12
│
└── docs/
    ├── INSTALL.md                  ← Installation and software set-up
    ├── WORKFLOW.md                 ← Step-by-step run of the full framework
    ├── MODULES.md                  ← Code reference per script
    └── DATA.md                     ← Data sources, file formats and folder layout
```

---

## 5. Quick Start

```bash
git clone https://github.com/sagarbd33/Hybrid-Hydrology-AI-Flood-Hazard.git
cd Hybrid-Hydrology-AI-Flood-Hazard

conda create -n ahead python=3.11 -y
conda activate ahead
pip install -r requirements.txt
```

1. Place the input data in a project folder with the layout given in [`docs/DATA.md`](docs/DATA.md).
2. Set the project folder once at the top of each Python script:
   ```python
   BASE = Path(r"C:\Users\AE-lab\Downloads\Paper 6")
   ```
3. Run the Earth Engine scripts in the [Code Editor](https://code.earthengine.google.com/) and download the CSV
   exports into `CMIP6/` and `Observed Data/`.
4. Run the Python scripts in numerical order (`01` → `09`). Each script reads the outputs of the earlier ones and
   writes to `Results/<step>/`. The scripts are organised in Spyder cells (`#%%`) and can also be run whole:
   ```bash
   python scripts/01_areal_rainfall.py
   ```

Scripts 06 and 07 need **HEC-HMS 4.10** and **pydsstools** on Windows. Full instructions are in
[`docs/INSTALL.md`](docs/INSTALL.md) and [`docs/WORKFLOW.md`](docs/WORKFLOW.md).

---

## 6. Data and Model Files

The repository contains **source code only**. The following are required to reproduce the results and are
**not redistributed here**:

| Artefact | Source | Distribution |
|---|---|---|
| Daily discharge and stage at Bairabi, 2017–2022 | **Central Water Commission (CWC), India** | Restricted; CWC Headquarters consent required |
| Daily rainfall at 12 gauges, 1986–2024; soil texture | **Irrigation and Water Resources Department (IWRD), Mizoram** | On request to IWRD |
| Daily minimum and maximum temperature | **NOAA CPC Global Unified Temperature** | Open access |
| Surface solar radiation | **ECMWF ERA5** | Open access |
| Climate projections | **NASA NEX-GDDP-CMIP6** (via Google Earth Engine) | Open access |
| DEM (SRTM 30 m) | **USGS Earth Explorer** | Open access |
| Land use and land cover (2022) | **Esri Sentinel-2 Land Cover** | Open access |
| Calibrated HEC-HMS project, trained GRU network, derived data | Authors | On reasonable request |

Full details are given in [`docs/DATA.md`](docs/DATA.md).

---

## 7. Citation

If you use this code or the methodology, please cite:

```bibtex
@article{debbarma_ahead,
  title   = {AHEAD: a novel hybrid framework translating climate projections into local-scale flood hazard and exposure in a data-scarce mountain basin},
  author  = {Debbarma, Sagar and Bandyopadhyay, Arnab and Bhadra, Aditi},
  journal = {Hydrological Sciences Journal},
  note    = {Under review}
}

@software{ahead_repo_2026,
  author  = {Debbarma, Sagar and Bandyopadhyay, Arnab and Bhadra, Aditi},
  title   = {AHEAD: Assessing Hazard and Exposure under climate-Altered Discharge (v2.0.0)},
  year    = {2026},
  url     = {https://github.com/sagarbd33/Hybrid-Hydrology-AI-Flood-Hazard},
  version = {2.0.0}
}
```

A formal `CITATION.cff` is provided for the GitHub "Cite this repository" widget.

---

## 8. Authors

| Name | Email |
|---|---|
| **Sagar Debbarma** | sagarbd33@gmail.com |
| **Arnab Bandyopadhyay** *(Corresponding Author)* | arnabbandyo@yahoo.co.in |
| **Aditi Bhadra** | aditibhadra@yahoo.co.in |

**Affiliation:** Department of Agricultural Engineering, **North Eastern Regional Institute of Science and
Technology (NERIST)**, Nirjuli (Itanagar), Arunachal Pradesh, India.

---

## 9. Acknowledgements

The authors thank the officials and staff of:
- **Central Water Commission (Mizoram)**
- **Agriculture Department of Mizoram**
- **Irrigation and Water Resources Department of Mizoram**
- **Mizoram State Meteorological Centre**

for their support with data and logistics. Special thanks to **Dr P.C. Vanlalnunchhani** for coordinating
communication with Mizoram Government officials.

This work was financially supported by the **Irrigation and Water Resources Department of Mizoram through the
National Hydrology Project, Government of India**.

---

## 10. Licence

Released under the **MIT Licence**. See [`LICENSE`](LICENSE).

If you use the software in academic work, please also cite the associated article (see Section 7).
