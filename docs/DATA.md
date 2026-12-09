# DATA.md — Data Sources, Formats and Folder Layout

This document describes every data set that AHEAD reads and the folder layout the scripts expect.
The repository contains **code only**. No observed, model or derived data are distributed here.

---

## 1. External Data Sources

| Source | Provider | URL | Licence / access | Variable(s) |
|---|---|---|---|---|
| **Discharge and stage at Bairabi** | Central Water Commission (CWC), India | (restricted) | Restricted; CWC Headquarters, New Delhi, consent required | Daily discharge and stage, 2017–2022 |
| **Station rainfall** | Irrigation and Water Resources Department (IWRD), Mizoram | (institutional) | On request to IWRD | Daily rainfall at 12 gauges, 1986–2024 |
| **Soil texture** | IWRD, Mizoram | (institutional) | On request to IWRD | Soil texture map (HEC-HMS SMA parameters) |
| **CPC temperature** | NOAA Climate Prediction Center | https://psl.noaa.gov/data/gridded/data.cpc.globaltemp.html | Open | Daily minimum and maximum temperature |
| **ERA5** | Copernicus Climate Change Service | https://cds.climate.copernicus.eu/ | Open | Surface solar radiation |
| **NEX-GDDP-CMIP6** | NASA | https://developers.google.com/earth-engine/datasets/catalog/NASA_GDDP-CMIP6 | Open | pr, tasmin, tasmax, rsds; historical, SSP245, SSP585 |
| **DEM** | SRTM 30 m, USGS Earth Explorer | https://earthexplorer.usgs.gov/ | Open | Elevation |
| **Land use and land cover** | Esri Sentinel-2 Land Cover (2022) | https://livingatlas.arcgis.com/landcoverexplorer | Open | Land cover |
| **Buildings** | Digitised from Google Earth imagery, field-checked | — | Authors | 1,630 building footprints in the AoI |
| **Flood validation** | GPS flood mark; Sentinel-1 SAR (Copernicus) | https://dataspace.copernicus.eu/ | Authors / open | Flood of 11–14 June 2018 |

The calibrated HEC-HMS project, the trained GRU network, the GIS layers and the derived data are available from the
corresponding author on reasonable request.

---

## 2. Folder Layout

Set `BASE` at the top of each script to the project folder. The scripts expect:

```
<BASE>/
│
├── Observed Data/
│   ├── ObservedPr.csv                      ← Gauge rainfall (Date, one column per gauge)
│   ├── Tlawng_Temp_Min_Max_CPC.csv         ← Basin-mean CPC temperature (date, tmin, tmax)
│   ├── Solar_Radiation_Tlawng_ERA5.csv     ← Basin-mean ERA5 radiation (date, solar_kw_m2_day)
│   ├── Subbasin_TAVG_CPC_1984_2014.csv     ← From gee/04 (Date, one column per sub-basin)
│   ├── Stage_Discharge.csv                 ← Bairabi gauge (Date, stage m, discharge m³/s)
│   └── Discharge Obs.csv                   ← Bairabi daily discharge (Date, Bairabi)
│
├── Rainfall_Lat_Lon.csv                    ← Gauge coordinates (Stations, Lat, Lon)
├── Tlawng Subbasin.zip                     ← Sub-basin shapefile, 12 polygons (attribute 'name')
│
├── CMIP6/                                  ← Earth Engine exports
│   ├── Areal_historical_<model>_1984_2014.csv
│   ├── SSPs/Areal_<ssp>_<model>_2015_2099.csv
│   ├── Stationwise/Station_PR_historical_<model>_1984_2014.csv
│   ├── Stationwise/SSPs/Station_PR_<ssp>_<model>_2015_2099.csv
│   ├── Subbasin/Subbasin_TAVG_historical_<model>_1984_2014.csv
│   └── Subbasin/SSPs/Subbasin_TAVG_<ssp>_<model>_2015_2099.csv
│
├── HEC-HMS/
│   ├── HEC-HMS-4.10/                       ← HEC-HMS distribution (engine and Java runtime)
│   └── HMS_Projects/
│       ├── Observed_CalVal/                ← Calibrated project (basin Tlawng_SMA_FN, run Cal)
│       └── CMIP6/                          ← Created by 06 (15 projects)
│
├── GRU/HEC-HMS-GRU/
│   ├── GRU_training_2018_2020.csv          ← Date, precip, tmin, tmax, srad, simdischarge, discharge
│   ├── GRU_validation_2021.csv             ← Same columns
│   ├── Model_GRU.keras                     ← Written by 06b
│   └── Scaler_GRU.pkl                      ← Written by 06b
│
└── Results/                                ← Created by the scripts
    ├── 01_observed/
    ├── 02_gcm_ranking/
    ├── 03_bias_correction/ (station/, subbasin/)
    ├── 04_bias_correction_comparison/
    ├── 05_bias_corrected/ (forcing/, station/, subbasin/)
    ├── 06_hec_hms/
    ├── 06b_hybrid_gru_training/
    ├── 07_hybrid_gru/
    ├── 08_rating_curve/ (models/)
    ├── 09_flood_frequency/
    └── Figures/
```

---

## 3. Units and Conventions

| Variable | Unit | Notes |
|---|---|---|
| Rainfall (`pr`, `precip`) | mm/day | Below 0.1 mm/day = dry day |
| Temperature (`tasmin`, `tasmax`, `tmin`, `tmax`, `tavg`) | °C | Converted from K in Earth Engine |
| Solar radiation (`rsds`, `srad`) | kWh/m²/day | Converted from W/m² in Earth Engine |
| Discharge | m³/s | Daily mean |
| Stage | m above gauge zero | Gauge zero of Bairabi = 12.79 m above mean sea level |
| Water level (hazard maps) | m above mean sea level | Stage + 12.79 m |
| Dates | `YYYY-MM-DD` | Column `Date` unless noted |
| Missing values | blank or −9999 | −9999 only in Earth Engine temperature exports |

---

## 4. Periods

| Data | Period |
|---|---|
| Observed forcing, baseline | 1986–2014 |
| CMIP6 historical (with HEC-HMS warm-up) | 1984–2014 |
| CMIP6 SSP245, SSP585 (with warm-up) | 2015–2099, analysed 2021–2099 |
| Observed discharge and stage | 2017–2022 |
| HEC-HMS and GRU calibration / validation | 2018–2020 / 2021 |
| Rating curve tests | Current rating period from April 2021; record flood June–July 2022 |
