# -*- coding: utf-8 -*-

#%% Paths and settings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.isotonic import IsotonicRegression
from xgboost import XGBRegressor

BASE = Path(r"C:\Users\AE-lab\Downloads\Paper 6")

OBS_TEMP  = BASE / "Observed Data" / "Subbasin_TAVG_CPC_1984_2014.csv"
GCM_DIR   = BASE / "CMIP6" / "Subbasin"
TOP5_FILE = BASE / "Results" / "02_gcm_ranking" / "Top5_GCMs_and_Weights.csv"
OUT       = BASE / "Results" / "03_bias_correction" / "subbasin"

MODELS = "top5"                          # the five precipitation GCMs
# MODELS = ["BCC-CSM2-MR"]               # or a list of models

# ---- periods ---------------------------------------------------------------
CAL = ("1986-01-01", "2005-12-31")       # fitting for the independent check
VAL = ("2006-01-01", "2014-12-31")       # independent check
FIT = ("1986-01-01", "2014-12-31")       # final fit, used for projections

# ---- observed QC -----------------------------------------------------------
NODATA     = -9999
OUTLIER_SD = 5                           # |x - monthly mean| > 5 SD -> missing

# ---- method ----------------------------------------------------------------
PROBS  = np.linspace(0.005, 0.995, 200)  # quantile pairs per month
WINDOW = 1                               # months either side (3-month window)
N_GRID = 400                             # points of the monotonic transfer table
XGB_PARAMS = dict(n_estimators=400, max_depth=3, learning_rate=0.05,
                  subsample=0.8, random_state=42)

(OUT / "models").mkdir(parents=True, exist_ok=True)

if MODELS == "top5":
    top5 = pd.read_csv(TOP5_FILE)
    MODELS = top5.loc[top5.Variable == "pr", "Model"].tolist()
print("Models:", ", ".join(MODELS))

#%% Observed temperature with QC
obs = pd.read_csv(OBS_TEMP, parse_dates=["Date"], index_col="Date")
obs = obs.mask(obs <= NODATA + 1)
m_mean = obs.groupby(obs.index.month).transform("mean")
m_sd   = obs.groupby(obs.index.month).transform("std")
outlier = ((obs - m_mean) / m_sd).abs() > OUTLIER_SD
obs = obs.mask(outlier).loc[FIT[0]:FIT[1]]

SUBBASINS = sorted(obs.columns, key=lambda s: int(s.replace("SUB", "")))
obs = obs[SUBBASINS]
print("Removed outliers:", sorted({d.date().isoformat() for d in outlier.index[outlier.any(axis=1)]}))
print("Missing days per sub-basin (1986–2014):", int(obs.isna().sum().max()))


#%% Functions
def window_months(m):
    return [(m - 1 + k) % 12 + 1 for k in range(-WINDOW, WINDOW + 1)]


def features(x, months):
    return np.c_[x, np.sin(2 * np.pi * months / 12), np.cos(2 * np.pi * months / 12)]


def fit_xgb(o, g):
    """XGBoost on quantile pairs -> (model, monotonic transfer table)."""
    X, y = [], []
    for m in range(1, 13):
        qo = np.quantile(o[o.index.month.isin(window_months(m))].dropna(), PROBS)
        qg = np.quantile(g[g.index.month.isin(window_months(m))].dropna(), PROBS)
        X.append(features(qg, np.full(len(PROBS), m)))
        y.append(qo - qg)
    X, y = np.vstack(X), np.concatenate(y)
    model = XGBRegressor(**XGB_PARAMS).fit(X, y)

    grid = np.linspace(X[:, 0].min(), X[:, 0].max(), N_GRID)
    rows = []
    for m in range(1, 13):
        corrected = grid + model.predict(features(grid, np.full(N_GRID, m)))
        corrected = IsotonicRegression(increasing=True).fit_transform(grid, corrected)
        rows.append(pd.DataFrame({"month": m, "z_gcm": grid, "z_corrected": corrected}))
    return model, pd.concat(rows, ignore_index=True)


def apply_xgb(g, table):
    """Correct a GCM series with the monotonic transfer table."""
    g = g.dropna()
    out = pd.Series(np.nan, index=g.index)
    for m, t in table.groupby("month"):
        mask = g.index.month == m
        z = g[mask].values
        zg, zc = t["z_gcm"].values, t["z_corrected"].values
        y = np.interp(z, zg, zc)
        hi, lo = z > zg[-1], z < zg[0]
        y[hi] = z[hi] + (zc[-1] - zg[-1])
        y[lo] = z[lo] + (zc[0] - zg[0])
        out[mask] = y
    return out


def skill(x, o):
    """Distribution statistics of x, with quantile errors, KS D and PSS against o."""
    p = np.linspace(0.01, 0.99, 99)
    dq = np.quantile(x, p) - np.quantile(o, p)
    edges = np.arange(min(x.min(), o.min()), max(x.max(), o.max()) + 0.5, 0.5)      # PSS bins, as in 04
    pss = np.minimum(np.histogram(x, edges)[0] / len(x), np.histogram(o, edges)[0] / len(o)).sum()
    clim = x.groupby(x.index.month).mean() - o.groupby(o.index.month).mean()
    return {"Mean": x.mean(), "SD": x.std(), "P05": x.quantile(0.05), "P95": x.quantile(0.95),
            "Annual_max": x.groupby(x.index.year).max().mean(),
            "Q_RMSE": np.sqrt((dq ** 2).mean()), "Q_MSE": (dq ** 2).mean(),
            "KS_D": ks_2samp(x, o).statistic, "PSS": pss,
            "RMSE_monthly_clim": np.sqrt((clim ** 2).mean())}


#%% Fit, validate and save
rows = []

for model in MODELS:
    gcm = pd.read_csv(GCM_DIR / f"Subbasin_TAVG_historical_{model}_1984_2014.csv",
                      parse_dates=["Date"], index_col="Date")
    gcm = gcm.groupby(level=0).mean().replace(NODATA, np.nan)[SUBBASINS]
    tables = []

    for sb in SUBBASINS:
        o, g = obs[sb], gcm[sb]

        # independent check: fit on CAL, evaluate on VAL
        _, t_cal = fit_xgb(o.loc[CAL[0]:CAL[1]].dropna(), g.loc[CAL[0]:CAL[1]])
        ov = o.loc[VAL[0]:VAL[1]].dropna()
        cv = apply_xgb(g.loc[VAL[0]:VAL[1]], t_cal).loc[ov.index]
        for name, x in [("Observed", ov), ("Raw", g.loc[ov.index]), ("Corrected", cv)]:
            rows.append({"Model": model, "Subbasin": sb, "Series": name, **skill(x, ov)})

        # final fit on the full baseline
        xgb, table = fit_xgb(o.dropna(), g.loc[FIT[0]:FIT[1]])
        xgb.save_model(OUT / "models" / f"XGB_tavg_{model}_subbasin_{sb}.json")
        table.insert(0, "Subbasin", sb)
        tables.append(table)

    pd.concat(tables).round(6).to_csv(OUT / f"Transfer_tavg_{model}_subbasin.csv", index=False)
    print(f"  done: {model}")

#%% Validation summary
check = pd.DataFrame(rows)
check.round(3).to_csv(OUT / "Validation_summary_tavg_subbasin.csv", index=False)

print(f"\nMean of the five GCMs and twelve sub-basins, {VAL[0][:4]}–{VAL[1][:4]}")
print(check.groupby("Series")[["Mean", "SD", "P05", "P95", "Annual_max", "Q_RMSE", "RMSE_monthly_clim"]]
      .mean().reindex(["Observed", "Raw", "Corrected"]).round(2).to_string())

#%% Figure: quantile RMSE per sub-basin, raw vs corrected
q = (check[check.Series != "Observed"].groupby(["Subbasin", "Series"])["Q_RMSE"].mean()
     .unstack().reindex(index=SUBBASINS, columns=["Raw", "Corrected"]))
x = np.arange(len(q))
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.bar(x - 0.2, q["Raw"], 0.4, color="#9e9e9e", label="Raw GCM")
ax.bar(x + 0.2, q["Corrected"], 0.4, color="#264653", label="Quantile-trained XGBoost")
ax.set_xticks(x, q.index)
ax.set_ylabel("Q-RMSE (°C)")
ax.set_title(f"Sub-basin mean temperature, mean of five GCMs, {VAL[0][:4]}–{VAL[1][:4]}", loc="left")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "Fig_Subbasin_QRMSE.png", dpi=300)
plt.show()

print(f"\nTransfer tables for projections: {OUT}")
