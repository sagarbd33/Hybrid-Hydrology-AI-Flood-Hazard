# -*- coding: utf-8 -*-

#%% Paths and settings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(r"C:\Users\AE-lab\Downloads\Paper 6")

HIST_DIR  = BASE / "CMIP6"                                   # Areal_historical_<model>_1984_2014.csv
SSP_DIR   = BASE / "CMIP6" / "SSPs"                          # Areal_<ssp>_<model>_2015_2099.csv
TOP5_FILE = BASE / "Results" / "02_gcm_ranking" / "Top5_GCMs_and_Weights.csv"
BC_DIR    = BASE / "Results" / "03_bias_correction"          # Transfer_<var>_<model>_areal.csv
OBS_FILE  = BASE / "Results" / "01_observed" / "Observed_areal_daily.csv"
OUT       = BASE / "Results" / "05_bias_corrected"

SCENARIOS = ["historical", "ssp245", "ssp585"]
VARIABLES = ["pr", "tasmax", "tasmin", "rsds"]

METHOD = "qdm"               # trend-preserving quantile delta mapping  [recommended]
# METHOD = "direct"          # transfer table applied directly (does not preserve the GCM change)

BASELINE = ("1986-01-01", "2014-12-31")    # period the transfer tables were fitted on
HIST_OUT = ("1984-01-01", "2014-12-31")    # historical output (incl. 2-year warm-up)
WINDOW_YEARS = 30                          # moving window for the future quantiles
STEP_YEARS   = 10                          # window centred on each decade
WINDOW = 1                                 # months either side (3-month season, as in 03)
WET    = 1.0                               # pr: below this x_h the ratio is not used (mm/day)
FAR    = ("2070-01-01", "2099-12-31")      # far future, for the change-signal check
SCREEN_FACTOR = 3.0                        # pr screening limit (x seasonal historical maximum)

(OUT / "corrected").mkdir(parents=True, exist_ok=True)
(OUT / "forcing").mkdir(parents=True, exist_ok=True)

#%% Top-5 models and weights
top5 = pd.read_csv(TOP5_FILE)
MODEL_VARS = top5.groupby("Model")["Variable"].apply(list).to_dict()
obs = pd.read_csv(OBS_FILE, parse_dates=["Date"], index_col="Date")
print(f"{len(MODEL_VARS)} models | method: {METHOD}")


#%% Functions
def window_months(m):
    return [(m - 1 + k) % 12 + 1 for k in range(-WINDOW, WINDOW + 1)]


def to_scale(x, var):
    return np.log1p(np.clip(x, 0, None)) if var == "pr" else np.asarray(x, float)


def from_scale(z, var):
    return np.expm1(z) if var == "pr" else z


def read_gcm(path, variables):
    d = pd.read_csv(path, parse_dates=["Date"]).groupby("Date").mean()     # duplicate dates (GFDL-CM4)
    return d[[v for v in variables if v in d.columns]]


def transfer(x, month, table, var):
    """Apply the XGBoost transfer table of one month to values x."""
    t = table[table.month == month]
    zg, zc = t["z_gcm"].values, t["z_corrected"].values
    z = to_scale(x, var)
    y = np.interp(z, zg, zc)
    hi, lo = z > zg[-1], z < zg[0]
    y[hi] = z[hi] + (zc[-1] - zg[-1])
    y[lo] = z[lo] + (zc[0] - zg[0])
    if var == "pr":
        y[np.asarray(x) <= t["dry_gcm"].iloc[0]] = 0.0
    out = from_scale(y, var)
    return np.clip(out, 0, None) if var in ("pr", "rsds") else out


def correct_direct(g, table, var):
    out = pd.Series(np.nan, index=g.index)
    for m in range(1, 13):
        mask = g.index.month == m
        out[mask] = transfer(g[mask].values, m, table, var)
    return out


def correct_qdm(fut, hist, table, var):
    """Quantile delta mapping with the transfer table, 30-year moving windows."""
    fut = fut.dropna()
    out = pd.Series(np.nan, index=fut.index)
    y0, y1 = fut.index.year.min(), fut.index.year.max()

    for d0 in range(y0, y1 + 1, STEP_YEARS):
        d1 = min(d0 + STEP_YEARS - 1, y1)
        w0 = max(y0, min((d0 + d1) // 2 - WINDOW_YEARS // 2, y1 - WINDOW_YEARS + 1))
        w1 = w0 + WINDOW_YEARS - 1
        in_win = (fut.index.year >= w0) & (fut.index.year <= w1)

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
            c_h = transfer(x_h, m, table, var)

            if var == "pr":
                y = transfer(x, m, table, var)                          # light rain / dry days
                wet = x_h >= WET
                y[wet] = c_h[wet] * x[wet] / x_h[wet]
            else:
                y = c_h + (x - x_h)
            out[fut.index[target]] = y

    return out.clip(lower=0) if var in ("pr", "rsds") else out


def screen(fut, hist, label):
    """Replace implausible future pr values; returns the screened series and a log."""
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


def weighted_mean(series, weights):
    """Weighted mean of the available series; weights renormalised per day."""
    df = pd.DataFrame(series)
    w = pd.Series(weights)[df.columns]
    return df.mul(w, axis=1).sum(axis=1, min_count=1) / df.notna().mul(w, axis=1).sum(axis=1)


#%% Bias-correct every model, variable and scenario
corrected = {}            # (scenario, model, var) -> corrected daily series
raw = {}                  # (scenario, model, var) -> raw daily series
missing, screened = [], []

for model, variables in MODEL_VARS.items():
    hist = read_gcm(HIST_DIR / f"Areal_historical_{model}_1984_2014.csv", variables)

    for scenario in SCENARIOS:
        if scenario == "historical":
            data = hist.loc[HIST_OUT[0]:HIST_OUT[1]]
        else:
            path = SSP_DIR / f"Areal_{scenario}_{model}_2015_2099.csv"
            if not path.exists():
                missing.append(f"{scenario} {model}")
                continue
            data = read_gcm(path, variables)

        for var in variables:
            table = pd.read_csv(BC_DIR / f"Transfer_{var}_{model}_areal.csv")
            table = table[table.Site == "Basin"]
            x = original = data[var]
            h = hist[var].loc[BASELINE[0]:BASELINE[1]]
            if scenario != "historical" and var == "pr":
                x, log = screen(x, h, {"Scenario": scenario, "Model": model})
                screened += log
            if scenario == "historical" or METHOD == "direct":
                c = correct_direct(x, table, var)
            else:
                c = correct_qdm(x, h, table, var)
            corrected[(scenario, model, var)] = c
            raw[(scenario, model, var)] = x

            cols = {f"{var}_raw": original, f"{var}_corrected": c}
            if scenario == "historical":                                # observed alongside (1986–2014)
                cols = {f"{var}_observed": obs[var].reindex(c.index), **cols}
            pd.DataFrame(cols).rename_axis("Date").round(4).to_csv(
                OUT / "corrected" / f"{var}_{scenario}_{model}.csv")
            print(f"  {var:7s} {scenario:10s} {model}")

if missing:
    print("Not available:", ", ".join(missing))
pd.DataFrame(screened, columns=["Scenario", "Model", "Date", "Raw_value", "Limit", "Replaced_by"]).to_csv(
    OUT / "Screened_values.csv", index=False)
print(f"Screened pr values: {len(screened)}")
for r in screened:
    print(f"  {r['Scenario']} {r['Model']} {r['Date']}: {r['Raw_value']} -> {r['Replaced_by']} mm/day")

#%% Forcing sets for HEC-HMS / GRU: one per precipitation GCM
weights = {v: dict(zip(top5[top5.Variable == v].Model, top5[top5.Variable == v].Weight)) for v in VARIABLES}

sources = []

for scenario in SCENARIOS:
    others, used = {}, {}
    for var in ["tasmax", "tasmin", "rsds"]:
        avail = {m: corrected[(scenario, m, var)] for m in weights[var] if (scenario, m, var) in corrected}
        others[var] = weighted_mean(avail, weights[var])
        w = pd.Series({m: weights[var][m] for m in avail})
        used[var] = (w / w.sum()).round(4).to_dict()                     # renormalised weights
        if len(avail) < len(weights[var]):
            print(f"  {scenario} {var}: {len(avail)} of {len(weights[var])} GCMs (weights renormalised)")

    for model in weights["pr"]:
        if (scenario, model, "pr") not in corrected:
            continue
        name = f"Forcing_BC_{scenario}_pr-{model}.csv"
        forcing = pd.DataFrame({"pr": corrected[(scenario, model, "pr")], **others}).dropna()
        forcing[VARIABLES].rename_axis("Date").round(4).to_csv(OUT / "forcing" / name)

        sources.append({"File": name, "Scenario": scenario, "Variable": "pr", "GCM": model, "Weight": 1.0})
        for var, wts in used.items():
            sources += [{"File": name, "Scenario": scenario, "Variable": var, "GCM": m, "Weight": wt}
                        for m, wt in wts.items()]

pd.DataFrame(sources).to_csv(OUT / "forcing" / "Forcing_sources.csv", index=False)
print(f"Forcing files (bias-corrected, one per precipitation GCM): {OUT / 'forcing'}")

#%% Check: is the GCM change signal kept? (far future vs baseline)
rows = []
for (scenario, model, var), c in corrected.items():
    if scenario == "historical":
        continue
    r = raw[(scenario, model, var)]
    rh = raw[("historical", model, var)].loc[BASELINE[0]:BASELINE[1]]
    ch = corrected[("historical", model, var)].loc[BASELINE[0]:BASELINE[1]]
    rf, cf = r.loc[FAR[0]:FAR[1]], c.loc[FAR[0]:FAR[1]]

    if var == "pr":
        amax = lambda x: x.groupby(x.index.year).max().mean()
        rows += [{"Scenario": scenario, "Model": model, "Variable": var, "Statistic": "Mean change (%)",
                  "Raw": (rf.mean() / rh.mean() - 1) * 100, "Corrected": (cf.mean() / ch.mean() - 1) * 100},
                 {"Scenario": scenario, "Model": model, "Variable": var, "Statistic": "P99 change (%)",
                  "Raw": (rf.quantile(0.99) / rh.quantile(0.99) - 1) * 100,
                  "Corrected": (cf.quantile(0.99) / ch.quantile(0.99) - 1) * 100},
                 {"Scenario": scenario, "Model": model, "Variable": var, "Statistic": "Annual max change (%)",
                  "Raw": (amax(rf) / amax(rh) - 1) * 100, "Corrected": (amax(cf) / amax(ch) - 1) * 100}]
    else:
        rows.append({"Scenario": scenario, "Model": model, "Variable": var, "Statistic": "Mean change (abs)",
                     "Raw": rf.mean() - rh.mean(), "Corrected": cf.mean() - ch.mean()})

change = pd.DataFrame(rows)
change.round(3).to_csv(OUT / "Change_signal_check.csv", index=False)
print("\nChange 2070–2099 vs 1986–2014, mean over GCMs (Raw vs Corrected):")
print(change.groupby(["Variable", "Statistic", "Scenario"])[["Raw", "Corrected"]].mean().round(2).to_string())

#%% Figure – change signal: raw GCM vs bias-corrected (points = GCMs)
stats = [("pr", "Mean change (%)"), ("pr", "Annual max change (%)"),
         ("tasmax", "Mean change (abs)"), ("tasmin", "Mean change (abs)"), ("rsds", "Mean change (abs)")]
labels = ["PR mean (%)", "PR annual max (%)", "Tmax (°C)", "Tmin (°C)", "Solar rad. (kWh/m²/day)"]
colors = {"ssp245": "#2A9D8F", "ssp585": "#E76F51"}

fig, axes = plt.subplots(1, len(stats), figsize=(16, 3.6))
for ax, (var, stat), lab, letter in zip(axes, stats, labels, "abcde"):
    d = change[(change.Variable == var) & (change.Statistic == stat)]
    for sc, c in colors.items():
        s = d[d.Scenario == sc]
        ax.scatter(s.Raw, s.Corrected, color=c, edgecolor="k", s=40, label=sc.upper(), zorder=3)
    lim = [min(d.Raw.min(), d.Corrected.min()), max(d.Raw.max(), d.Corrected.max())]
    pad = 0.1 * (lim[1] - lim[0] + 1e-9)
    lim = [lim[0] - pad, lim[1] + pad]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_title(f"({letter}) {lab}", loc="left", fontweight="bold", fontsize=10)
    ax.set_xlabel("Raw GCM change")
    ax.grid(alpha=0.3, linestyle="--")
axes[0].set_ylabel("Bias-corrected change")
axes[0].legend(fontsize=9)
fig.suptitle("Projected change 2070–2099 vs 1986–2014 (1:1 line = change kept)", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "Change_signal_check.png", dpi=300)
plt.show()
