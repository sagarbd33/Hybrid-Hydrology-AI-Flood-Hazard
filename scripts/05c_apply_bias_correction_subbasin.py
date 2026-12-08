# -*- coding: utf-8 -*-

#%% Paths and settings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(r"C:\Users\AE-lab\Downloads\Paper 6")

HIST_DIR  = BASE / "CMIP6" / "Subbasin"                      # Subbasin_TAVG_historical_<model>_1984_2014.csv
SSP_DIR   = BASE / "CMIP6" / "Subbasin" / "SSPs"             # Subbasin_TAVG_<ssp>_<model>_2015_2099.csv
BC_DIR    = BASE / "Results" / "03_bias_correction" / "subbasin"  # Transfer_tavg_<model>_subbasin.csv
OBS_TEMP  = BASE / "Observed Data" / "Subbasin_TAVG_CPC_1984_2014.csv"
TOP5_FILE = BASE / "Results" / "02_gcm_ranking" / "Top5_GCMs_and_Weights.csv"
OUT       = BASE / "Results" / "05_bias_corrected" / "subbasin"

SCENARIOS = ["historical", "ssp245", "ssp585"]

BASELINE = ("1986-01-01", "2014-12-31")    # period the transfer tables were fitted on
HIST_OUT = ("1984-01-01", "2014-12-31")    # historical output (incl. 2-year warm-up)
WINDOW_YEARS = 30                          # moving window for the future quantiles
STEP_YEARS   = 10                          # window centred on each decade
WINDOW = 1                                 # months either side (3-month season, as in 03c)
FAR    = ("2070-01-01", "2099-12-31")      # far future, for the change-signal check
NODATA, OUTLIER_SD = -9999, 5              # observed QC, as in 03c

(OUT / "corrected").mkdir(parents=True, exist_ok=True)
(OUT / "forcing").mkdir(parents=True, exist_ok=True)

top5 = pd.read_csv(TOP5_FILE)
MODELS = top5.loc[top5.Variable == "pr", "Model"].tolist()

#%% Observed temperature with QC (for the historical files)
obs = pd.read_csv(OBS_TEMP, parse_dates=["Date"], index_col="Date")
obs = obs.mask(obs <= NODATA + 1)
z = (obs - obs.groupby(obs.index.month).transform("mean")) / obs.groupby(obs.index.month).transform("std")
obs = obs.mask(z.abs() > OUTLIER_SD)
SUBBASINS = sorted(obs.columns, key=lambda s: int(s.replace("SUB", "")))
print(f"{len(MODELS)} models | {len(SUBBASINS)} sub-basins")


#%% Functions
def window_months(m):
    return [(m - 1 + k) % 12 + 1 for k in range(-WINDOW, WINDOW + 1)]


def read_gcm(path):
    d = pd.read_csv(path, parse_dates=["Date"]).groupby("Date").mean()
    return d.replace(NODATA, np.nan)[SUBBASINS]


def transfer(x, month, table):
    """Apply the transfer table of one month to temperature values x."""
    t = table[table.month == month]
    zg, zc = t["z_gcm"].values, t["z_corrected"].values
    x = np.asarray(x, float)
    y = np.interp(x, zg, zc)
    hi, lo = x > zg[-1], x < zg[0]
    y[hi] = x[hi] + (zc[-1] - zg[-1])
    y[lo] = x[lo] + (zc[0] - zg[0])
    return y


def correct_direct(g, table):
    out = pd.Series(np.nan, index=g.index)
    for m in range(1, 13):
        mask = g.index.month == m
        out[mask] = transfer(g[mask].values, m, table)
    return out


def correct_qdm(fut, hist, table):
    """Quantile delta mapping with the transfer table, 30-year moving windows."""
    fut = fut.dropna()
    out = pd.Series(np.nan, index=fut.index)
    y0, y1 = fut.index.year.min(), fut.index.year.max()

    for d0 in range(y0, y1 + 1, STEP_YEARS):
        d1 = min(d0 + STEP_YEARS - 1, y1)
        w0 = max(y0, min((d0 + d1) // 2 - WINDOW_YEARS // 2, y1 - WINDOW_YEARS + 1))
        in_win = (fut.index.year >= w0) & (fut.index.year <= w0 + WINDOW_YEARS - 1)

        for m in range(1, 13):
            target = (fut.index.year >= d0) & (fut.index.year <= d1) & (fut.index.month == m)
            if not target.any():
                continue
            x = fut[target].values
            f_ref = np.sort(fut[in_win & fut.index.month.isin(window_months(m))].values)
            h_ref = hist[hist.index.month.isin(window_months(m))].dropna().values

            tau = (np.searchsorted(f_ref, x, side="right") - 0.5) / len(f_ref)
            tau = np.clip(tau, 0.5 / len(f_ref), 1 - 0.5 / len(f_ref))
            x_h = np.quantile(h_ref, tau)
            out[fut.index[target]] = transfer(x_h, m, table) + (x - x_h)
    return out


#%% Bias-correct every model, scenario and sub-basin
corrected, raw = {}, {}          # (scenario, model) -> DataFrame (sub-basins)
missing = []

for model in MODELS:
    table_all = pd.read_csv(BC_DIR / f"Transfer_tavg_{model}_subbasin.csv")
    hist = read_gcm(HIST_DIR / f"Subbasin_TAVG_historical_{model}_1984_2014.csv")

    for scenario in SCENARIOS:
        if scenario == "historical":
            data = hist.loc[HIST_OUT[0]:HIST_OUT[1]]
        else:
            path = SSP_DIR / f"Subbasin_TAVG_{scenario}_{model}_2015_2099.csv"
            if not path.exists():
                missing.append(f"{scenario} {model}")
                continue
            data = read_gcm(path)

        c_all, cols = {}, {}
        for sb in SUBBASINS:
            table = table_all[table_all.Subbasin == sb]
            x = data[sb]
            if scenario == "historical":
                c = correct_direct(x, table)
                cols[f"{sb}_observed"] = obs[sb].reindex(c.index)
            else:
                c = correct_qdm(x, hist[sb].loc[BASELINE[0]:BASELINE[1]], table)
            c_all[sb] = c
            cols[f"{sb}_raw"] = x
            cols[f"{sb}_corrected"] = c

        corrected[(scenario, model)] = pd.DataFrame(c_all)
        raw[(scenario, model)] = data[SUBBASINS]
        pd.DataFrame(cols).rename_axis("Date").round(3).to_csv(
            OUT / "corrected" / f"TAVG_{scenario}_{model}.csv")
        corrected[(scenario, model)].rename_axis("Date").round(3).to_csv(
            OUT / "forcing" / f"Subbasin_TAVG_BC_{scenario}_{model}.csv")
        print(f"  {scenario:10s} {model}")

if missing:
    print("Not available:", ", ".join(missing))

#%% Check: is the GCM change signal kept? (far future vs baseline, per sub-basin)
amax = lambda x: x.groupby(x.index.year).max().mean()
rows = []
for (scenario, model), c in corrected.items():
    if scenario == "historical":
        continue
    rh = raw[("historical", model)].loc[BASELINE[0]:BASELINE[1]]
    ch = corrected[("historical", model)].loc[BASELINE[0]:BASELINE[1]]
    rf = raw[(scenario, model)].loc[FAR[0]:FAR[1]]
    cf = c.loc[FAR[0]:FAR[1]]
    for sb in SUBBASINS:
        for stat, f in [("Mean change (°C)", lambda x: x.mean()),
                        ("P95 change (°C)", lambda x: x.quantile(0.95)),
                        ("Annual max change (°C)", amax)]:
            rows.append({"Scenario": scenario, "Model": model, "Subbasin": sb, "Statistic": stat,
                         "Raw": f(rf[sb]) - f(rh[sb]), "Corrected": f(cf[sb]) - f(ch[sb])})

change = pd.DataFrame(rows)
change.round(3).to_csv(OUT / "Change_signal_check.csv", index=False)
print("\nChange 2070–2099 vs 1986–2014, mean over GCMs and sub-basins (Raw vs Corrected):")
print(change.groupby(["Statistic", "Scenario"])[["Raw", "Corrected"]].mean().round(2).to_string())

#%% Figure – change signal: raw GCM vs bias-corrected (points = GCM x sub-basin)
stats = ["Mean change (°C)", "P95 change (°C)", "Annual max change (°C)"]
colors = {"ssp245": "#2A9D8F", "ssp585": "#E76F51"}

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, stat, letter in zip(axes, stats, "abc"):
    d = change[change.Statistic == stat]
    for sc, col in colors.items():
        s = d[d.Scenario == sc]
        ax.scatter(s.Raw, s.Corrected, color=col, edgecolor="k", lw=0.3, s=18, label=sc.upper(), zorder=3)
    lim = [min(d.Raw.min(), d.Corrected.min()), max(d.Raw.max(), d.Corrected.max())]
    pad = 0.1 * (lim[1] - lim[0] + 1e-9)
    lim = [lim[0] - pad, lim[1] + pad]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_title(f"({letter}) {stat}", loc="left", fontweight="bold", fontsize=10)
    ax.set_xlabel("Raw GCM change")
    ax.grid(alpha=0.3, linestyle="--")
axes[0].set_ylabel("Bias-corrected change")
axes[0].legend(fontsize=9)
fig.suptitle("Sub-basin Tavg: projected change 2070–2099 vs 1986–2014 (1:1 line = change kept)", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "Change_signal_check.png", dpi=300)
plt.show()
