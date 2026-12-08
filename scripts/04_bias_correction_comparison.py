# -*- coding: utf-8 -*-

#%% Paths and settings
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.isotonic import IsotonicRegression
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

BASE = Path(r"C:\Users\AE-lab\Downloads\Paper 6")

CMIP6_DIR = BASE / "CMIP6"
OBS_FILE  = BASE / "Results" / "01_observed" / "Observed_areal_daily.csv"
TOP5_FILE = BASE / "Results" / "02_gcm_ranking" / "Top5_GCMs_and_Weights.csv"
OUT       = BASE / "Results" / "04_bias_correction_comparison"

VARIABLES = ["pr", "tasmin", "tasmax", "rsds"]          # panel order of the figures
CAL = ("1986-01-01", "2005-12-31")
VAL = ("2006-01-01", "2014-12-31")

MODELS = "top5"         # only the top-5 per variable (Top5_GCMs_and_Weights.csv)
# MODELS = "all"        # every GCM in CMIP6_DIR

PROBS  = np.linspace(0.005, 0.995, 200)
Q_EVAL = np.linspace(0.01, 0.99, 99)        # quantiles used for Q_RMSE / Q_MSE
WINDOW = 1
N_GRID = 400
SEED   = 42
WET    = 1.0                                # wet-day threshold for indices (mm/day)
DRY    = 0.1                                # rainfall below this = dry day (frequency adaptation)

APPROACHES = ["Raw", "QM", "XGB_quantile"]
LABELS = {"Raw": "Raw GCM", "QM": "Quantile mapping", "XGB_quantile": "Quantile-trained XGBoost"}
COLORS = {"Raw": "#E76F51", "QM": "#E9C46A", "XGB_quantile": "#2A9D8F"}
UNITS  = {"pr": "mm/day", "tasmin": "°C", "tasmax": "°C", "rsds": "kWh/m²/day"}
NAMES  = {"pr": "Precipitation", "tasmin": "Tmin", "tasmax": "Tmax", "rsds": "Solar radiation"}

OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"]})

#%% Load data
obs_all = pd.read_csv(OBS_FILE, parse_dates=["Date"], index_col="Date")

gcms = {}
for f in sorted(CMIP6_DIR.glob("Areal_historical_*.csv")):
    name = re.match(r"Areal_historical_(.+)_\d{4}_\d{4}$", f.stem).group(1)
    gcms[name] = pd.read_csv(f, parse_dates=["Date"]).groupby("Date")[VARIABLES].mean()

if MODELS == "top5":
    top = pd.read_csv(TOP5_FILE)
    model_list = {v: list(top.loc[top.Variable == v, "Model"]) for v in VARIABLES}
else:
    model_list = {v: list(gcms) for v in VARIABLES}


#%% Bias-correction functions
def window_months(m):
    return [(m - 1 + k) % 12 + 1 for k in range(-WINDOW, WINDOW + 1)]


def monthly_quantiles(o, g, m):
    qo = np.quantile(o[o.index.month.isin(window_months(m))].dropna(), PROBS)
    qg = np.quantile(g[g.index.month.isin(window_months(m))].dropna(), PROBS)
    return qo, qg


def dry_days(oc, gc, gv):
    """Dry-day frequency adaptation: GCM days below the monthly threshold that
    reproduces the observed dry-day fraction are set to dry."""
    mask = pd.Series(False, index=gv.index)
    for m in range(1, 13):
        om = oc[oc.index.month.isin(window_months(m))].dropna()
        gm = gc[gc.index.month.isin(window_months(m))].dropna()
        th = np.quantile(gm, (om < DRY).mean())
        sel = gv.index.month == m
        mask[sel] = gv[sel].values <= th
    return mask


def qm(oc, gc, gv, var):
    """Empirical quantile mapping, upper tail extended with the slope of quantiles >= 0.95."""
    out = pd.Series(np.nan, index=gv.index)
    i = np.searchsorted(PROBS, 0.95)
    for m in range(1, 13):
        qo, qg = monthly_quantiles(oc, gc, m)
        slope = (qo[-1] - qo[i]) / max(qg[-1] - qg[i], 1e-6)
        mask = gv.index.month == m
        x = gv[mask].values
        y = np.interp(x, qg, qo)
        hi, lo = x > qg[-1], x < qg[0]
        y[hi] = qo[-1] + (x[hi] - qg[-1]) * slope
        y[lo] = x[lo] + (qo[0] - qg[0])
        out[mask] = y
    if var == "pr":
        out[dry_days(oc, gc, gv)] = 0.0
    return out.clip(lower=0) if var in ("pr", "rsds") else out


def xgb_quantile(oc, gc, gv, var):
    """XGBoost on quantile pairs + monotonic transfer (as in script 03)."""
    log = var == "pr"
    sc = (lambda x: np.log1p(np.clip(x, 0, None))) if log else (lambda x: np.asarray(x, float))
    inv = np.expm1 if log else (lambda z: z)
    feat = lambda x, m: np.c_[sc(x), np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)]

    X, y = [], []
    for m in range(1, 13):
        qo, qg = monthly_quantiles(oc, gc, m)
        X.append(feat(qg, np.full(len(PROBS), m)))
        y.append(sc(qo) - sc(qg))
    X, y = np.vstack(X), np.concatenate(y)
    model = XGBRegressor(n_estimators=400, max_depth=3, learning_rate=0.05,
                         subsample=0.8, random_state=SEED).fit(X, y)

    grid = np.linspace(X[:, 0].min(), X[:, 0].max(), N_GRID)
    out = pd.Series(np.nan, index=gv.index)
    for m in range(1, 13):
        zc = grid + model.predict(feat(inv(grid), np.full(N_GRID, m)))
        zc = IsotonicRegression(increasing=True).fit_transform(grid, zc)
        mask = gv.index.month == m
        z = sc(gv[mask].values)
        r = np.interp(z, grid, zc)
        hi, lo = z > grid[-1], z < grid[0]
        r[hi] = z[hi] + (zc[-1] - grid[-1])
        r[lo] = z[lo] + (zc[0] - grid[0])
        out[mask] = inv(r)
    if var == "pr":
        out[dry_days(oc, gc, gv)] = 0.0
    return out.clip(lower=0) if var in ("pr", "rsds") else out


CORRECT = {"Raw": lambda oc, gc, gv, var: gv, "QM": qm, "XGB_quantile": xgb_quantile}


#%% Evaluation functions
def statistics(x, var):
    """Distribution statistics."""
    s = {"Mean": x.mean(), "SD": x.std(), "P05": x.quantile(0.05),
         "P95": x.quantile(0.95), "P99": x.quantile(0.99)}
    if var == "pr":
        s["Wet_days_%"] = (x >= WET).mean() * 100
    return s


def max_spell(flags):
    """Longest run of True values."""
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def extreme_indices(x, var, p95_wet):
    """ETCCDI indices, mean of annual values."""
    yr = x.groupby(x.index.year)
    if var == "pr":
        idx = {"Rx1day": yr.max(),
               "Rx5day": x.rolling(5).sum().groupby(x.index.year).max(),
               "R20mm": yr.apply(lambda v: (v >= 20).sum()),
               "R95pTOT": yr.apply(lambda v: v[v > p95_wet].sum()),
               "CWD": yr.apply(lambda v: max_spell(v >= WET)),
               "CDD": yr.apply(lambda v: max_spell(v < WET)),
               "PRCPTOT": yr.apply(lambda v: v[v >= WET].sum())}
    elif var == "tasmax":
        idx = {"TXx": yr.max(), "TXn": yr.min()}
    elif var == "tasmin":
        idx = {"TNx": yr.max(), "TNn": yr.min()}
    else:
        idx = {}
    return {k: v.mean() for k, v in idx.items()}


def skill(x, o, var):
    """Distribution-based skill of x against observed o."""
    qx, qo = np.quantile(x, Q_EVAL), np.quantile(o, Q_EVAL)
    q_mse = np.mean((qx - qo) ** 2)
    cx, co = x.groupby(x.index.month).mean(), o.groupby(o.index.month).mean()

    width = 1.0 if var == "pr" else (0.5 if var.startswith("tas") else 0.1)
    edges = np.arange(min(x.min(), o.min()), max(x.max(), o.max()) + width, width)
    fx = np.histogram(x, edges)[0] / len(x)
    fo = np.histogram(o, edges)[0] / len(o)

    return {"Bias_%": (x.mean() - o.mean()) / o.mean() * 100,
            "SD_ratio": x.std() / o.std(),
            "Q_RMSE": np.sqrt(q_mse),
            "Q_MSE": q_mse,
            "Clim_RMSE": np.sqrt(((cx - co) ** 2).mean()),
            "KS_D": ks_2samp(x, o).statistic,
            "PSS": np.minimum(fx, fo).sum()}


#%% Run all variables, models and approaches
stat_rows, skill_rows = [], []

for var in VARIABLES:
    o = obs_all[var]
    oc, ov = o.loc[CAL[0]:CAL[1]], o.loc[VAL[0]:VAL[1]].dropna()
    p95_wet = oc[oc >= WET].quantile(0.95) if var == "pr" else None

    stat_rows.append({"Variable": var, "Model": "OBSERVED", "Approach": "Observed",
                      **statistics(ov, var), **extreme_indices(ov, var, p95_wet)})

    for name in model_list[var]:
        g = gcms[name][var]
        gc, gv = g.loc[CAL[0]:CAL[1]], g.loc[VAL[0]:VAL[1]]
        for app in APPROACHES:
            x = CORRECT[app](oc, gc, gv, var).loc[ov.index]
            stat_rows.append({"Variable": var, "Model": name, "Approach": app,
                              **statistics(x, var), **extreme_indices(x, var, p95_wet)})
            skill_rows.append({"Variable": var, "Model": name, "Approach": app, **skill(x, ov, var)})
        print(f"{var:7s} {name}")

stats_df = pd.DataFrame(stat_rows)
skill_df = pd.DataFrame(skill_rows)

#%% Errors relative to observed
err_rows = []
for var in VARIABLES:
    s = stats_df[stats_df.Variable == var].dropna(axis=1, how="all")
    cols = [c for c in s.columns if c not in ("Variable", "Model", "Approach")]
    ref = s[s.Approach == "Observed"].iloc[0]
    for _, r in s[s.Approach != "Observed"].iterrows():
        e = {c: abs(r[c] - ref[c]) / abs(ref[c]) * 100 for c in cols if ref[c] != 0}
        err_rows.append({"Variable": var, "Model": r.Model, "Approach": r.Approach, **e,
                         "Mean_error_%": np.mean(list(e.values()))})
errors = pd.DataFrame(err_rows)

#%% Tables (mean of the top-5 GCMs)
skill_table = (skill_df.groupby(["Variable", "Approach"]).mean(numeric_only=True)
               .reindex(pd.MultiIndex.from_product([VARIABLES, APPROACHES])))

ext_cols = ["Rx1day", "Rx5day", "R20mm", "R95pTOT", "CWD", "CDD", "PRCPTOT", "TXx", "TXn", "TNx", "TNn"]
ext = stats_df[["Variable", "Approach"] + [c for c in ext_cols if c in stats_df]]
extreme_table = (ext.groupby(["Variable", "Approach"]).mean(numeric_only=True)
                 .reindex(pd.MultiIndex.from_product([VARIABLES, ["Observed"] + APPROACHES]))
                 .dropna(how="all"))

error_table = (errors.groupby(["Variable", "Approach"])["Mean_error_%"].agg(["mean", "min", "max"])
               .reindex(pd.MultiIndex.from_product([VARIABLES, APPROACHES])))

def tidy(df):
    """Flat table: Variable and Approach repeated on every row, empty columns dropped."""
    return df.reset_index().rename(columns={"level_0": "Variable", "level_1": "Approach"}).dropna(axis=1, how="all")


with pd.ExcelWriter(OUT / "Bias_correction_evaluation.xlsx") as xl:
    tidy(skill_table).round(3).to_excel(xl, sheet_name="Table_skill", index=False)
    tidy(error_table).round(2).to_excel(xl, sheet_name="Table_mean_error", index=False)
    for var in VARIABLES:                                               # one sheet per variable
        e = tidy(extreme_table.loc[[var]]) if var in extreme_table.index.get_level_values(0) else None
        if e is not None and e.shape[1] > 2:
            e.round(2).to_excel(xl, sheet_name=f"Extremes_{var}", index=False)
        stats_df[stats_df.Variable == var].dropna(axis=1, how="all").round(3).to_excel(
            xl, sheet_name=f"Stats_{var}", index=False)
        errors[errors.Variable == var].dropna(axis=1, how="all").round(2).to_excel(
            xl, sheet_name=f"Errors_{var}", index=False)
    skill_df.round(4).to_excel(xl, sheet_name="Skill_by_model", index=False)

print(tidy(skill_table).round(3).to_string(index=False))
for var in extreme_table.index.get_level_values(0).unique():
    print(f"\n{var} – extreme indices (mean of top-5 GCMs)")
    print(tidy(extreme_table.loc[[var]]).round(2).to_string(index=False))

#%% Fig. 4 – Q_RMSE and Q_MSE per model and approach
fig, axes = plt.subplots(len(VARIABLES), 2, figsize=(12, 12.5),
                         gridspec_kw=dict(hspace=0.42, wspace=0.16))
w = 0.27

for row, (var, letter) in enumerate(zip(VARIABLES, "abcd")):
    d = skill_df[skill_df.Variable == var]
    models = model_list[var]
    x = np.arange(len(models))

    for col, metric in enumerate(["Q_RMSE", "Q_MSE"]):
        ax = axes[row, col]
        for k, app in enumerate(APPROACHES):
            vals = d[d.Approach == app].set_index("Model").loc[models, metric]
            ax.bar(x + (k - 1) * w, vals, w, color=COLORS[app], edgecolor="black",
                   linewidth=0.6, label=LABELS[app])
        ax.set_xticks(x, models, rotation=15, ha="right", fontsize=9)
        ax.tick_params(axis="x", pad=1)
        name = metric.replace("Q_", "")
        unit = UNITS[var] if metric == "Q_RMSE" else f"({UNITS[var]})²"
        ax.set_ylabel(f"{name} ({unit})", fontsize=10, labelpad=2)
        ax.set_title(f"({letter}{col + 1}) {NAMES[var]} – {name}", loc="left",
                     fontweight="bold", fontsize=11, pad=3)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.set_ylim(0, d[metric].max() * 1.32)
        ax.margins(x=0.02)

        raw = d[d.Approach == "Raw"][metric].mean()
        txt = "   ".join(f"Δ{name} {lab}: {(d[d.Approach == a][metric].mean() - raw) / raw * 100:+.1f}%"
                         for a, lab in [("QM", "QM"), ("XGB_quantile", "XGBoost")])
        ax.text(0.015, 0.965, txt, transform=ax.transAxes, va="top", ha="left", fontsize=8.5,
                fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF3CD", edgecolor="#666"))

handles = [plt.Rectangle((0, 0), 1, 1, facecolor=COLORS[a], edgecolor="black") for a in APPROACHES]
fig.legend(handles, [LABELS[a] for a in APPROACHES], loc="upper center", ncol=3,
           bbox_to_anchor=(0.5, 0.935), frameon=True, fontsize=11)
fig.savefig(OUT / "Fig_4_Bias_Correction_RMSE_MSE.png", dpi=600, bbox_inches="tight", facecolor="white")
plt.show()
