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

OBS_RAIN  = BASE / "Observed Data" / "ObservedPr.csv"
GCM_DIR   = BASE / "CMIP6" / "Stationwise"
TOP5_FILE = BASE / "Results" / "02_gcm_ranking" / "Top5_GCMs_and_Weights.csv"
OUT       = BASE / "Results" / "03_bias_correction" / "station"

MODELS = "top5"                          # top-5 precipitation GCMs
# MODELS = ["BCC-CSM2-MR"]               # or a list of models

# ---- periods ---------------------------------------------------------------
CAL = ("1986-01-01", "2005-12-31")       # fitting for the independent check
VAL = ("2006-01-01", "2014-12-31")       # independent check
FIT = ("1986-01-01", "2014-12-31")       # final fit, used for projections

# ---- gauge QC (same as 01) -------------------------------------------------
WET_MONTHS = range(4, 11)                # Apr–Oct: a zero monthly total = missing
MIN_DAYS   = 365                         # fewer observed days -> period skipped

# ---- method ----------------------------------------------------------------
PROBS  = np.linspace(0.005, 0.995, 200)  # quantile pairs per month
WINDOW = 1                               # months either side (3-month window)
N_GRID = 400                             # points of the monotonic transfer table
DRY    = 0.1                             # rainfall below this = dry day (mm/day)
XGB_PARAMS = dict(n_estimators=400, max_depth=3, learning_rate=0.05,
                  subsample=0.8, random_state=42)

(OUT / "models").mkdir(parents=True, exist_ok=True)

if MODELS == "top5":
    top5 = pd.read_csv(TOP5_FILE)
    MODELS = top5.loc[top5.Variable == "pr", "Model"].tolist()
print("Models:", ", ".join(MODELS))

#%% Observed rainfall with gauge QC
raw = pd.read_csv(OBS_RAIN, parse_dates=["Date"], index_col="Date")
obs = raw.apply(pd.to_numeric, errors="coerce")

year_tot  = obs.groupby(obs.index.year).transform("sum")
month_tot = obs.groupby([obs.index.year, obs.index.month]).transform("sum")
wet       = obs.index.month.isin(WET_MONTHS)
obs = obs.mask(year_tot == 0)
obs = obs.mask((month_tot == 0) & wet[:, None])
obs = obs.loc[FIT[0]:FIT[1]]

STATIONS = obs.columns.tolist()
print("Observed days per station:", obs.notna().sum().to_dict())


#%% Functions
def window_months(m):
    return [(m - 1 + k) % 12 + 1 for k in range(-WINDOW, WINDOW + 1)]


def to_scale(x):
    return np.log1p(np.clip(x, 0, None))


def features(x, months):
    return np.c_[to_scale(x), np.sin(2 * np.pi * months / 12), np.cos(2 * np.pi * months / 12)]


def fit_xgb(o, g):
    """XGBoost on quantile pairs -> (model, monotonic transfer table)."""
    X, y = [], []
    for m in range(1, 13):
        qo = np.quantile(o[o.index.month.isin(window_months(m))].dropna(), PROBS)
        qg = np.quantile(g[g.index.month.isin(window_months(m))].dropna(), PROBS)
        X.append(features(qg, np.full(len(PROBS), m)))
        y.append(to_scale(qo) - to_scale(qg))
    X, y = np.vstack(X), np.concatenate(y)
    model = XGBRegressor(**XGB_PARAMS).fit(X, y)

    grid = np.linspace(X[:, 0].min(), X[:, 0].max(), N_GRID)
    rows = []
    for m in range(1, 13):
        corrected = grid + model.predict(features(np.expm1(grid), np.full(N_GRID, m)))
        corrected = IsotonicRegression(increasing=True).fit_transform(grid, corrected)
        om = o[o.index.month.isin(window_months(m))].dropna()
        gm = g[g.index.month.isin(window_months(m))].dropna()
        rows.append(pd.DataFrame({"month": m, "z_gcm": grid, "z_corrected": corrected,
                                  "dry_gcm": np.quantile(gm, (om < DRY).mean())}))
    return model, pd.concat(rows, ignore_index=True)


def apply_xgb(g, table):
    """Correct a GCM series with the monotonic transfer table."""
    g = g.dropna()
    z_out = pd.Series(np.nan, index=g.index)
    for m, t in table.groupby("month"):
        mask = g.index.month == m
        z = to_scale(g[mask].values)
        zg, zc = t["z_gcm"].values, t["z_corrected"].values
        y = np.interp(z, zg, zc)
        hi, lo = z > zg[-1], z < zg[0]
        y[hi] = z[hi] + (zc[-1] - zg[-1])
        y[lo] = z[lo] + (zc[0] - zg[0])
        y[g[mask].values <= t["dry_gcm"].iloc[0]] = 0.0
        z_out[mask] = y
    return pd.Series(np.expm1(z_out.values), index=g.index).clip(lower=0)


def skill(x, o):
    """Distribution and extreme statistics of x, with quantile errors, KS D and PSS against o."""
    p = np.linspace(0.01, 0.99, 99)
    dq = np.quantile(x, p) - np.quantile(o, p)
    edges = np.arange(min(x.min(), o.min()), max(x.max(), o.max()) + 1.0, 1.0)      # PSS bins, as in 04
    pss = np.minimum(np.histogram(x, edges)[0] / len(x), np.histogram(o, edges)[0] / len(o)).sum()
    return {"Mean": x.mean(), "SD": x.std(), "P95": x.quantile(0.95), "P99": x.quantile(0.99),
            "Wet_days_%": (x >= 1).mean() * 100,
            "Rx1day": x.groupby(x.index.year).max().mean(),
            "Q_RMSE": np.sqrt((dq ** 2).mean()), "Q_MSE": (dq ** 2).mean(),
            "KS_D": ks_2samp(x, o).statistic, "PSS": pss}


#%% Fit, validate and save
rows = []

for model in MODELS:
    gcm = pd.read_csv(GCM_DIR / f"Station_PR_historical_{model}_1984_2014.csv",
                      parse_dates=["Date"], index_col="Date")
    gcm = gcm.groupby(level=0).mean().replace(-9999, np.nan)[STATIONS]
    tables = []

    for st in STATIONS:
        o, g = obs[st], gcm[st]
        oc, ov = o.loc[CAL[0]:CAL[1]].dropna(), o.loc[VAL[0]:VAL[1]].dropna()

        # independent check: fit on CAL, evaluate on VAL
        if len(oc) >= MIN_DAYS and len(ov) >= MIN_DAYS:
            _, t_cal = fit_xgb(oc, g.loc[CAL[0]:CAL[1]])
            cv = apply_xgb(g.loc[VAL[0]:VAL[1]], t_cal).loc[ov.index]
            rv = g.loc[ov.index]
            for name, x in [("Observed", ov), ("Raw", rv), ("Corrected", cv)]:
                rows.append({"Model": model, "Station": st, "Series": name, **skill(x, ov)})

        # final fit on the full baseline
        xgb, table = fit_xgb(o.dropna(), g.loc[FIT[0]:FIT[1]])
        xgb.save_model(OUT / "models" / f"XGB_pr_{model}_station_{st}.json")
        table.insert(0, "Station", st)
        tables.append(table)

    pd.concat(tables).round(6).to_csv(OUT / f"Transfer_pr_{model}_station.csv", index=False)
    print(f"  done: {model}")

#%% Validation summary
check = pd.DataFrame(rows)
check.round(3).to_csv(OUT / "Validation_summary_pr_station.csv", index=False)

by_station = (check[check.Series != "Observed"]
              .groupby(["Station", "Series"])[["Q_RMSE", "P99", "Rx1day", "Wet_days_%"]].mean()
              .unstack("Series"))
obs_ref = check[check.Series == "Observed"].groupby("Station")[["P99", "Rx1day", "Wet_days_%"]].mean()
print(f"\nMean of the top-5 GCMs, {VAL[0][:4]}–{VAL[1][:4]}")
print(by_station["Q_RMSE"].round(2).to_string())
print("\nObserved reference")
print(obs_ref.round(1).to_string())
skipped = sorted(set(STATIONS) - set(check.Station))
if skipped:
    print("\nNo independent check (too few observed days):", ", ".join(skipped))

#%% Figure: quantile RMSE per station, raw vs corrected
q = by_station["Q_RMSE"].reindex(columns=["Raw", "Corrected"])
x = np.arange(len(q))
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.bar(x - 0.2, q["Raw"], 0.4, color="#9e9e9e", label="Raw GCM")
ax.bar(x + 0.2, q["Corrected"], 0.4, color="#264653", label="Quantile-trained XGBoost")
ax.set_xticks(x, q.index, rotation=30, ha="right")
ax.set_ylabel("Q-RMSE (mm/day)")
ax.set_title(f"Station-wise precipitation, mean of top-5 GCMs, {VAL[0][:4]}–{VAL[1][:4]}", loc="left")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "Fig_Station_QRMSE.png", dpi=300)
plt.show()

print(f"\nTransfer tables for projections: {OUT}")
