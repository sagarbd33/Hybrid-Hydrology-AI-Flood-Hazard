# -*- coding: utf-8 -*-

#%% Paths and settings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from xgboost import XGBRegressor

BASE = Path(r"C:\Users\AE-lab\Downloads\Paper 6")

OBS_DIR   = BASE / "Results" / "01_observed"
TOP5_FILE = BASE / "Results" / "02_gcm_ranking" / "Top5_GCMs_and_Weights.csv"
OUT       = BASE / "Results" / "03_bias_correction"

# ---- what to fit -----------------------------------------------------------
RUN = "top5"                              # every variable with its top-5 GCMs (20 fits)
# RUN = [("pr", "BCC-CSM2-MR")]           # or a list of (variable, model) pairs

# ---- spatial mode ----------------------------------------------------------
MODE = "areal"               # basin mean (GRU input)
# MODE = "station"           # 12 rain gauges (HEC-HMS input; pr only – no station obs for T and rsds)

# ---- periods ---------------------------------------------------------------
CAL = ("1986-01-01", "2005-12-31")    # fitting for the independent check
VAL = ("2006-01-01", "2014-12-31")    # independent check
FIT = ("1986-01-01", "2014-12-31")    # final fit, used for projections

# ---- method ----------------------------------------------------------------
PROBS  = np.linspace(0.005, 0.995, 200)       # quantile pairs per month
WINDOW = 1                                    # months either side (1 -> 3-month window)
N_GRID = 400                                  # points of the monotonic transfer function
DRY    = 0.1                                  # rainfall below this = dry day (mm/day)
XGB_PARAMS = dict(n_estimators=400, max_depth=3, learning_rate=0.05,
                  subsample=0.8, random_state=42)
UNITS = {"pr": "mm/day", "tasmax": "°C", "tasmin": "°C", "rsds": "kWh/m²/day"}

(OUT / "figures").mkdir(parents=True, exist_ok=True)

#%% List of fits
if RUN == "top5":
    top5 = pd.read_csv(TOP5_FILE)
    fits = list(top5[["Variable", "Model"]].itertuples(index=False, name=None))
else:
    fits = RUN
if MODE == "station":
    fits = [(v, m) for v, m in fits if v == "pr"]

print(f"{len(fits)} fits | mode: {MODE}")


#%% Functions
def load(var, model):
    """Observed and GCM daily series, one column per site ('Basin' or station names)."""
    if MODE == "areal":
        obs = pd.read_csv(OBS_DIR / "Observed_areal_daily.csv", parse_dates=["Date"], index_col="Date")
        gcm = pd.read_csv(BASE / "CMIP6" / f"Areal_historical_{model}_1984_2014.csv",
                          parse_dates=["Date"], index_col="Date")
        obs = obs[[var]].rename(columns={var: "Basin"})
        gcm = gcm.groupby(level=0).mean()[[var]].rename(columns={var: "Basin"})   # duplicate dates (GFDL-CM4)
    else:
        obs = pd.read_csv(OBS_DIR / "Rain_station_QC.csv", parse_dates=["Date"], index_col="Date")
        gcm = pd.read_csv(BASE / "CMIP6_Station" / f"Station_{var.upper()}_historical_{model}_1984_2014.csv",
                          parse_dates=["Date"], index_col="Date")
        gcm = gcm.groupby(level=0).mean().replace(-9999, np.nan)[obs.columns]
    return obs, gcm


def window_months(m):
    return [(m - 1 + k) % 12 + 1 for k in range(-WINDOW, WINDOW + 1)]


def to_scale(x, var):
    return np.log1p(np.clip(x, 0, None)) if var == "pr" else np.asarray(x, float)


def from_scale(z, var):
    return np.expm1(z) if var == "pr" else z


def features(x, months, var):
    return np.c_[to_scale(x, var), np.sin(2 * np.pi * months / 12), np.cos(2 * np.pi * months / 12)]


def fit_xgb(o, g, var):
    """XGBoost on quantile pairs -> (model, monotonic transfer table)."""
    X, y = [], []
    for m in range(1, 13):
        qo = np.quantile(o[o.index.month.isin(window_months(m))].dropna(), PROBS)
        qg = np.quantile(g[g.index.month.isin(window_months(m))].dropna(), PROBS)
        X.append(features(qg, np.full(len(PROBS), m), var))
        y.append(to_scale(qo, var) - to_scale(qg, var))
    X, y = np.vstack(X), np.concatenate(y)
    model = XGBRegressor(**XGB_PARAMS).fit(X, y)

    grid = np.linspace(X[:, 0].min(), X[:, 0].max(), N_GRID)       # GCM value, transformed scale
    rows = []
    for m in range(1, 13):
        corrected = grid + model.predict(features(from_scale(grid, var), np.full(N_GRID, m), var))
        corrected = IsotonicRegression(increasing=True).fit_transform(grid, corrected)
        t = pd.DataFrame({"month": m, "z_gcm": grid, "z_corrected": corrected})
        if var == "pr":                                             # dry-day threshold (mm/day)
            om = o[o.index.month.isin(window_months(m))].dropna()
            gm = g[g.index.month.isin(window_months(m))].dropna()
            t["dry_gcm"] = np.quantile(gm, (om < DRY).mean())
        rows.append(t)
    return model, pd.concat(rows, ignore_index=True)


def apply_xgb(g, table, var):
    """Correct a GCM series with the monotonic transfer table."""
    g = g.dropna()
    z_out = pd.Series(np.nan, index=g.index)
    for m, t in table.groupby("month"):
        mask = g.index.month == m
        z = to_scale(g[mask].values, var)
        zg, zc = t["z_gcm"].values, t["z_corrected"].values
        y = np.interp(z, zg, zc)
        hi, lo = z > zg[-1], z < zg[0]
        y[hi] = z[hi] + (zc[-1] - zg[-1])
        y[lo] = z[lo] + (zc[0] - zg[0])
        if var == "pr":
            y[g[mask].values <= t["dry_gcm"].iloc[0]] = to_scale(0.0, var)
        z_out[mask] = y
    out = pd.Series(from_scale(z_out.values, var), index=g.index)
    return out.clip(lower=0) if var in ("pr", "rsds") else out


def summary(x, var):
    """Distribution and extreme statistics of a daily series."""
    x = x.dropna()
    s = {"Mean": x.mean(), "SD": x.std(),
         "P05": x.quantile(0.05), "P95": x.quantile(0.95), "P99": x.quantile(0.99)}
    if var == "pr":
        s["Dry_days_%"] = (x < DRY).mean() * 100
        s["Wet_days_%"] = (x >= 1).mean() * 100
        s["Annual_max_1d"] = x.groupby(x.index.year).max().mean()
        s["Annual_max_3d"] = x.rolling(3).sum().groupby(x.index.year).max().mean()
    return s


def plot_validation(s, var, model, site, path):
    """Q–Q plot and monthly climatology for the validation period."""
    p = np.linspace(0.01, 0.999, 300)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))

    qo = s["Observed"].quantile(p)
    a1.plot(qo, s["Raw"].quantile(p), "o", ms=3, color="#9e9e9e", label="Raw GCM")
    a1.plot(qo, s["Corrected"].quantile(p), "o", ms=3, color="#264653", label="Quantile-trained XGBoost")
    lim = [min(qo.min(), s["Raw"].quantile(0.01)), max(qo.max(), s["Raw"].quantile(0.999))]
    a1.plot(lim, lim, "k--", lw=0.8)
    a1.set_xlabel(f"Observed ({UNITS[var]})")
    a1.set_ylabel(f"GCM ({UNITS[var]})")
    a1.set_title(f"(a) Q–Q plot, {VAL[0][:4]}–{VAL[1][:4]}", loc="left", fontweight="bold")
    a1.legend()

    months = range(1, 13)
    for name, sty, c, lab in [("Observed", "-", "k", "Observed"),
                              ("Raw", "--", "#9e9e9e", "Raw GCM"),
                              ("Corrected", "-", "#264653", "Quantile-trained XGBoost")]:
        x = s[name]
        a2.plot(months, x.groupby(x.index.month).mean(), sty, color=c, marker="o", ms=4, label=lab)
    a2.set_xticks(list(months), list("JFMAMJJASOND"))
    a2.set_ylabel(f"Mean {var} ({UNITS[var]})")
    a2.set_title("(b) Monthly climatology", loc="left", fontweight="bold")
    a2.legend()

    fig.suptitle(f"{model} – {var} – {site}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


#%% Fit, validate and save every (variable, model)
rows = []

for var, model in fits:
    obs, gcm = load(var, model)
    tables = []

    for site in obs.columns:
        o, g = obs[site], gcm[site]

        # independent check: fit on CAL, evaluate on VAL
        _, t_cal = fit_xgb(o.loc[CAL[0]:CAL[1]], g.loc[CAL[0]:CAL[1]], var)
        ov = o.loc[VAL[0]:VAL[1]].dropna()
        gv = g.loc[VAL[0]:VAL[1]]
        cv = apply_xgb(gv, t_cal, var)
        s = {"Observed": ov, "Raw": gv.loc[ov.index], "Corrected": cv.loc[ov.index]}

        clim_obs = ov.groupby(ov.index.month).mean()
        for name, x in s.items():
            clim = x.groupby(x.index.month).mean()
            rows.append({"Variable": var, "Model": model, "Site": site, "Series": name,
                         **summary(x, var),
                         "RMSE_monthly_clim": np.sqrt(((clim - clim_obs) ** 2).mean())})
        if site == obs.columns[0]:
            plot_validation(s, var, model, site, OUT / "figures" / f"Validation_{var}_{model}_{MODE}.png")

        # final fit on the full baseline
        model_fit, table = fit_xgb(o.loc[FIT[0]:FIT[1]], g.loc[FIT[0]:FIT[1]], var)
        model_fit.save_model(OUT / f"XGB_{var}_{model}_{MODE}_{site}.json")
        table.insert(0, "Site", site)
        tables.append(table)

    pd.concat(tables).round(6).to_csv(OUT / f"Transfer_{var}_{model}_{MODE}.csv", index=False)
    print(f"  done: {var:7s} {model}")

#%% Validation summary (all fits)
check = pd.DataFrame(rows)

for var in check.Variable.unique():
    c = check[check.Variable == var].dropna(axis=1, how="all")          # only the columns of this variable
    c.round(3).to_csv(OUT / f"Validation_summary_{var}_{MODE}.csv", index=False)
    table = c.groupby("Series").mean(numeric_only=True).reindex(["Observed", "Raw", "Corrected"]).T
    print(f"\n{var} – mean of its top-5 GCMs, {VAL[0][:4]}–{VAL[1][:4]}")
    print(table.round(2).to_string())

print(f"\nTransfer tables for projections: {OUT}")
