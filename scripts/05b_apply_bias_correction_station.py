# -*- coding: utf-8 -*-

#%% Paths and settings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(r"C:\Users\AE-lab\Downloads\Paper 6")

HIST_DIR  = BASE / "CMIP6" / "Stationwise"                   # Station_PR_historical_<model>_1984_2014.csv
SSP_DIR   = BASE / "CMIP6" / "Stationwise" / "SSPs"          # Station_PR_<ssp>_<model>_2015_2099.csv
BC_DIR    = BASE / "Results" / "03_bias_correction" / "station"   # Transfer_pr_<model>_station.csv
OBS_RAIN  = BASE / "Observed Data" / "ObservedPr.csv"
TOP5_FILE = BASE / "Results" / "02_gcm_ranking" / "Top5_GCMs_and_Weights.csv"
OUT       = BASE / "Results" / "05_bias_corrected" / "station"

SCENARIOS = ["historical", "ssp245", "ssp585"]

BASELINE = ("1986-01-01", "2014-12-31")    # period the transfer tables were fitted on
HIST_OUT = ("1984-01-01", "2014-12-31")    # historical output (incl. 2-year warm-up)
WINDOW_YEARS = 30                          # moving window for the future quantiles
STEP_YEARS   = 10                          # window centred on each decade
WINDOW = 1                                 # months either side (3-month season, as in 03b)
WET    = 1.0                               # below this x_h the ratio is not used (mm/day)
FAR    = ("2070-01-01", "2099-12-31")      # far future, for the change-signal check
SCREEN_FACTOR = 3.0                        # screening limit (x seasonal historical maximum)
WET_MONTHS = range(4, 11)                  # gauge QC, as in 01

(OUT / "corrected").mkdir(parents=True, exist_ok=True)
(OUT / "forcing").mkdir(parents=True, exist_ok=True)

top5 = pd.read_csv(TOP5_FILE)
MODELS = top5.loc[top5.Variable == "pr", "Model"].tolist()

#%% Observed rainfall with gauge QC (for the historical files)
obs = pd.read_csv(OBS_RAIN, parse_dates=["Date"], index_col="Date").apply(pd.to_numeric, errors="coerce")
year_tot  = obs.groupby(obs.index.year).transform("sum")
month_tot = obs.groupby([obs.index.year, obs.index.month]).transform("sum")
obs = obs.mask(year_tot == 0).mask((month_tot == 0) & obs.index.month.isin(WET_MONTHS)[:, None])
STATIONS = obs.columns.tolist()
print(f"{len(MODELS)} models | {len(STATIONS)} stations")


#%% Functions
def window_months(m):
    return [(m - 1 + k) % 12 + 1 for k in range(-WINDOW, WINDOW + 1)]


def read_gcm(path):
    d = pd.read_csv(path, parse_dates=["Date"]).groupby("Date").mean()
    return d.replace(-9999, np.nan)[STATIONS]


def transfer(x, month, table):
    """Apply the transfer table of one month to rainfall values x."""
    t = table[table.month == month]
    zg, zc = t["z_gcm"].values, t["z_corrected"].values
    z = np.log1p(np.clip(x, 0, None))
    y = np.interp(z, zg, zc)
    hi, lo = z > zg[-1], z < zg[0]
    y[hi] = z[hi] + (zc[-1] - zg[-1])
    y[lo] = z[lo] + (zc[0] - zg[0])
    y[np.asarray(x) <= t["dry_gcm"].iloc[0]] = 0.0
    return np.clip(np.expm1(y), 0, None)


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

            y = transfer(x, m, table)                                   # light rain / dry days
            wet = x_h >= WET
            y[wet] = transfer(x_h, m, table)[wet] * x[wet] / x_h[wet]
            out[fut.index[target]] = y
    return out.clip(lower=0)


def screen(fut, hist, label):
    """Replace implausible future values; returns the screened series and a log."""
    fut = fut.copy()
    log = []
    for m in range(1, 13):
        h_max = hist[hist.index.month.isin(window_months(m))].max()
        bad = (fut.index.month == m) & (fut.values > SCREEN_FACTOR * h_max)
        for d, v in fut[bad].items():
            log.append({**label, "Date": d.date(), "Raw_value": round(v, 1),
                        "Limit": round(SCREEN_FACTOR * h_max, 1), "Replaced_by": round(h_max, 1)})
        fut[bad] = h_max
    return fut, log


#%% Bias-correct every model, scenario and station
corrected, raw = {}, {}          # (scenario, model) -> DataFrame (stations)
missing, screened = [], []

for model in MODELS:
    table_all = pd.read_csv(BC_DIR / f"Transfer_pr_{model}_station.csv")
    hist = read_gcm(HIST_DIR / f"Station_PR_historical_{model}_1984_2014.csv")

    for scenario in SCENARIOS:
        if scenario == "historical":
            data = hist.loc[HIST_OUT[0]:HIST_OUT[1]]
        else:
            path = SSP_DIR / f"Station_PR_{scenario}_{model}_2015_2099.csv"
            if not path.exists():
                missing.append(f"{scenario} {model}")
                continue
            data = read_gcm(path)

        c_all, r_all, cols = {}, {}, {}
        for st in STATIONS:
            table = table_all[table_all.Station == st]
            h = hist[st].loc[BASELINE[0]:BASELINE[1]]
            x = original = data[st]
            if scenario == "historical":
                c = correct_direct(x, table)
            else:
                x, log = screen(x, h, {"Scenario": scenario, "Model": model, "Station": st})
                screened += log
                c = correct_qdm(x, h, table)
            c_all[st], r_all[st] = c, x

            if scenario == "historical":
                cols[f"{st}_observed"] = obs[st].reindex(c.index)
            cols[f"{st}_raw"] = original
            cols[f"{st}_corrected"] = c

        corrected[(scenario, model)] = pd.DataFrame(c_all)
        raw[(scenario, model)] = pd.DataFrame(r_all)
        pd.DataFrame(cols).rename_axis("Date").round(4).to_csv(
            OUT / "corrected" / f"PR_{scenario}_{model}.csv")
        corrected[(scenario, model)].rename_axis("Date").round(4).to_csv(
            OUT / "forcing" / f"Station_PR_BC_{scenario}_{model}.csv")
        print(f"  {scenario:10s} {model}")

if missing:
    print("Not available:", ", ".join(missing))
pd.DataFrame(screened, columns=["Scenario", "Model", "Station", "Date", "Raw_value", "Limit", "Replaced_by"]).to_csv(
    OUT / "Screened_values.csv", index=False)
print(f"Screened values: {len(screened)}")
for r in screened:
    print(f"  {r['Scenario']} {r['Model']} {r['Station']} {r['Date']}: {r['Raw_value']} -> {r['Replaced_by']} mm/day")

#%% Check: is the GCM change signal kept? (far future vs baseline, per station)
amax = lambda x: x.groupby(x.index.year).max().mean()
rows = []
for (scenario, model), c in corrected.items():
    if scenario == "historical":
        continue
    rh = raw[("historical", model)].loc[BASELINE[0]:BASELINE[1]]
    ch = corrected[("historical", model)].loc[BASELINE[0]:BASELINE[1]]
    rf = raw[(scenario, model)].loc[FAR[0]:FAR[1]]
    cf = c.loc[FAR[0]:FAR[1]]
    for st in STATIONS:
        for stat, f in [("Mean change (%)", lambda x: x.mean()),
                        ("P99 change (%)", lambda x: x.quantile(0.99)),
                        ("Annual max change (%)", amax)]:
            rows.append({"Scenario": scenario, "Model": model, "Station": st, "Statistic": stat,
                         "Raw": (f(rf[st]) / f(rh[st]) - 1) * 100,
                         "Corrected": (f(cf[st]) / f(ch[st]) - 1) * 100})

change = pd.DataFrame(rows)
change.round(3).to_csv(OUT / "Change_signal_check.csv", index=False)
print("\nChange 2070–2099 vs 1986–2014, mean over GCMs and stations (Raw vs Corrected):")
print(change.groupby(["Statistic", "Scenario"])[["Raw", "Corrected"]].mean().round(2).to_string())

#%% Figure – change signal: raw GCM vs bias-corrected (points = GCM x station)
stats = ["Mean change (%)", "P99 change (%)", "Annual max change (%)"]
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
fig.suptitle("Station rainfall: projected change 2070–2099 vs 1986–2014 (1:1 line = change kept)", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "Change_signal_check.png", dpi=300)
plt.show()
