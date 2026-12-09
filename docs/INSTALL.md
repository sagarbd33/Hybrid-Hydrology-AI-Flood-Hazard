# INSTALL.md — Installation Guide

AHEAD uses three kinds of software. Only the Python environment is needed for most scripts.

| Component | Needed for | Platform |
|---|---|---|
| **Python 3.10–3.12** with `requirements.txt` | All scripts in `scripts/` | Windows, Linux, macOS |
| **HEC-HMS 4.10** and **pydsstools 2.x** | `06_hms_cmip6_runs.py`, `07_gru_cmip6.py` | Windows |
| **Google Earth Engine** account | `gee/01–04` | Web browser |
| **ArcGIS 10.5** (Spatial Analyst) or an equivalent GIS | Module D (inundation and exposure) | Windows |

---

## 1. Prerequisites

| Requirement | Minimum | Recommended |
|---|---|---|
| OS | Windows 10 (64-bit) | Windows 11 (64-bit) |
| RAM | 8 GB | 16 GB |
| Disk free | 10 GB (CMIP6 extracts, 15 HEC-HMS projects, results) | 20 GB |
| Python | 3.10 | 3.11 |
| Earth Engine | Registered Cloud project | — |

---

## 2. Python Environment

```bash
git clone https://github.com/sagarbd33/Hybrid-Hydrology-AI-Flood-Hazard.git
cd Hybrid-Hydrology-AI-Flood-Hazard

conda create -n ahead python=3.11 -y
conda activate ahead
conda install -c conda-forge geopandas -y     # GDAL-based stack installs most reliably from conda-forge
pip install -r requirements.txt
```

### 2.1 Package roles

| Package | Used by | Purpose |
|---|---|---|
| `numpy`, `pandas`, `scipy`, `matplotlib` | all | Data handling, statistics, figures |
| `geopandas`, `shapely` | 01 | Thiessen polygons and areal rainfall |
| `scikit-learn` | 03–06b | Isotonic regression, scaling, data split |
| `xgboost` | 03–04, 08 | Quantile-trained bias correction; XGBoost rating benchmark |
| `tensorflow` (Keras 3) | 06b, 07 | Hybrid HEC-HMS–GRU network |
| `emcee` | 08 | MCMC sampling of the Bayesian rating curve |
| `ruptures` | 08 | PELT change-point detection |
| `pymannkendall` | 08d | Mann–Kendall, Hamed–Rao, Sen's slope |
| `pydsstools` | 06, 07 | Read and write HEC-DSS files |

### 2.2 pydsstools

`pydsstools` ships compiled HEC-DSS libraries and is available as a wheel for 64-bit Windows. If `pip install -r
requirements.txt` fails on this package, install the others first and then:

```bash
pip install pydsstools
```

Only scripts 06 and 07 import it, so scripts 01–05c, 06b and 08–09 run without it.

---

## 3. HEC-HMS 4.10

1. Download HEC-HMS 4.10 from the U.S. Army Corps of Engineers
   (https://www.hec.usace.army.mil/software/hec-hms/downloads.aspx). It is free.
2. Install or unzip it to `<BASE>/HEC-HMS/HEC-HMS-4.10/`. Script 06 writes a Jython script and runs it with the
   Java runtime bundled in this folder (`jre/bin/java.exe`, `hms.jar`, `lib/`, `bin/`), so the folder must keep
   the structure of the HEC-HMS distribution.
3. Place the calibrated project in `<BASE>/HEC-HMS/HMS_Projects/Observed_CalVal/`. Script 06 copies it 15 times and
   changes only the forcing (see [`WORKFLOW.md`](WORKFLOW.md), Step B1).

---

## 4. Google Earth Engine

1. Sign in to the Code Editor (https://code.earthengine.google.com/) with a registered Cloud project.
2. Upload the catchment boundary, the 12 sub-basin polygons and the rain-gauge locations as assets.
3. Change the asset paths in the `OPTIONS` block at the top of each `gee/*.js` script to your own assets.
4. Run the script and start the export tasks from the **Tasks** tab. Exports are written to Google Drive as CSV.

---

## 5. Setting the Project Folder

Every Python script defines its paths from one variable in the first cell:

```python
BASE = Path(r"C:\Users\AE-lab\Downloads\Paper 6")
```

Change it to your own project folder. All inputs are read from, and all outputs written to, sub-folders of `BASE`
(see [`DATA.md`](DATA.md)).

---

## 6. Checking the Installation

```bash
python -c "import numpy, pandas, scipy, sklearn, xgboost, geopandas, emcee, ruptures, pymannkendall, keras; print('OK')"
python -c "from pydsstools.heclib.dss import HecDss; print('pydsstools OK')"    # Windows, scripts 06 and 07
```

---

## 7. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: pydsstools` | Package not installed or not available for the platform | Install on 64-bit Windows; skip 06 and 07 elsewhere |
| HEC-HMS run ends without results in `Cal.dss` | Wrong engine path or project name | Check `HMS_DIR`, `TEMPLATE_NAME`, `RUN` in the first cell of 06 |
| `FileNotFoundError` for `Top5_GCMs_and_Weights.csv` | Script run out of order | Run 02 before 03–07 |
| Keras cannot load `Model_GRU.keras` | Model saved with a different Keras major version | Re-run 06b in the same environment as 07 |
| `invalid value encountered in scalar subtract` in 08 | MCMC proposal outside the parameter bounds | Harmless; the proposal is rejected (warning suppressed) |
