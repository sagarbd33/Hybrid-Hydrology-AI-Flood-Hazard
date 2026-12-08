# -*- coding: utf-8 -*-

#%% Paths and settings
from pathlib import Path

import numpy as np
import pandas as pd
import pymannkendall as mk

BASE = Path(r"C:\Users\AE-lab\Downloads\Paper 6")
OUT  = BASE / "Results" / "08_rating_curve"

ALPHA = 0.05
SCENARIOS = ["historical", "ssp245", "ssp585"]
PERIODS = {"historical": {"1986–2014": (1986, 2014)},
           "ssp245": {"2021–2047": (2021, 2047), "2048–2073": (2048, 2073), "2074–2099": (2074, 2099)},
           "ssp585": {"2021–2047": (2021, 2047), "2048–2073": (2048, 2073), "2074–2099": (2074, 2099)}}
VARS = {"Q": "Q_max", "H": "H_max"}


#%% Mann–Kendall with a check for serial correlation
def lag1_significant(x):
    """Lag-1 autocorrelation outside the 95% bound of a white-noise series."""
    x = np.asarray(x, float) - np.mean(x)
    r1 = np.sum(x[:-1] * x[1:]) / np.sum(x * x)
    return abs(r1) > 1.96 / np.sqrt(len(x)), r1


def trend(x):
    sig, r1 = lag1_significant(x)
    res = mk.hamed_rao_modification_test(x) if sig else mk.original_test(x)
    return {"n": len(x), "r1": round(r1, 3), "Test": "Hamed–Rao" if sig else "Original",
            "Z": round(res.z, 2), "p": round(res.p, 3), "Sen_slope": round(res.slope, 4),
            "Trend": res.trend}


#%% Ensemble-mean and per-GCM tests
ens_rows, gcm_rows = [], []
for sc in SCENARIOS:
    ens = pd.read_csv(OUT / f"Ensemble_AMS_{sc}.csv")
    ams = pd.read_csv(OUT / f"Stage_AMS_{sc}.csv")
    for v, col in VARS.items():
        ens_rows.append({"Scenario": sc, "Variable": v, **trend(ens[f"{col}_mean"].values)})
        for m, g in ams.groupby("Model"):
            gcm_rows.append({"Scenario": sc, "Variable": v, "Model": m,
                             **trend(g.sort_values("Year")[col].values)})

ens_t = pd.DataFrame(ens_rows)
gcm_t = pd.DataFrame(gcm_rows)
ens_t.to_csv(OUT / "Trend_ensemble.csv", index=False)
gcm_t.to_csv(OUT / "Trend_per_GCM.csv", index=False)
print(ens_t.to_string(index=False))


#%% Period means, change from the baseline and GCM agreement
hist = pd.read_csv(OUT / "Stage_AMS_historical.csv")
base_gcm = hist.groupby("Model")[["Q_max", "H_max"]].mean()

rows = []
for sc in SCENARIOS:
    ams = pd.read_csv(OUT / f"Stage_AMS_{sc}.csv")
    for per, (y0, y1) in PERIODS[sc].items():
        gcm_mean = ams[ams.Year.between(y0, y1)].groupby("Model")[["Q_max", "H_max"]].mean()
        row = {"Scenario": sc, "Period": per}
        for v, col in VARS.items():
            m = gcm_mean[col].mean()
            b = base_gcm[col].mean()
            row[f"{v}_mean"] = round(m, 2)
            row[f"{v}_GCM_min"] = round(gcm_mean[col].min(), 2)
            row[f"{v}_GCM_max"] = round(gcm_mean[col].max(), 2)
            row[f"{v}_change"] = round(100 * (m / b - 1), 1) if v == "Q" else round(m - b, 2)
            row[f"{v}_GCMs_increase"] = int((gcm_mean[col] > base_gcm[col]).sum())
        rows.append(row)

tab = pd.DataFrame(rows)
for v in VARS:
    e = ens_t[ens_t.Variable == v].set_index("Scenario")
    g = gcm_t[(gcm_t.Variable == v) & (gcm_t.p < ALPHA) & (gcm_t.Z > 0)].groupby("Scenario").size()
    tab[f"{v}_MK_Z"] = tab.Scenario.map(e.Z)
    tab[f"{v}_MK_p"] = tab.Scenario.map(e.p)
    tab[f"{v}_Sen"] = tab.Scenario.map(e.Sen_slope)
    tab[f"{v}_GCMs_sig_increase"] = tab.Scenario.map(g).fillna(0).astype(int)

tab.to_csv(OUT / "Table7_trends.csv", index=False)
print(tab.T.to_string())
