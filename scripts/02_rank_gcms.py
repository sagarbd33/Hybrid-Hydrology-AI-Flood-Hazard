# -*- coding: utf-8 -*-

#%% Paths and settings
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

BASE = Path(r"C:\Users\AE-lab\Downloads\Paper 6")

CMIP6_DIR = BASE / "CMIP6"                                  # Areal_historical_<model>_1984_2014.csv
OBS_FILE  = BASE / "Results" / "01_observed" / "Observed_areal_daily.csv"
OUT       = BASE / "Results" / "02_gcm_ranking"

START, END = "1986-01-01", "2014-12-31"
VARIABLES  = ["pr", "tasmin", "tasmax", "rsds"]             # also the panel order of Fig. 3
TOP_N      = 5                                              # models selected for the ensemble
N_PLOT     = 10                                             # models shown per panel
RS_WEIGHTS = (1 / 3, 1 / 3, 1 / 3)                          # RMSE, MSE, R² terms

# Time scale of comparison
#   'monthly'     -> monthly means 1986–2014 (348 values)  [recommended]
#   'climatology' -> 12 long-term monthly means
#   'daily'       -> day by day (GCM weather is not in phase with observations)
TIME_SCALE = "monthly"

OUT.mkdir(parents=True, exist_ok=True)

#%% Load observed and model data
obs = pd.read_csv(OBS_FILE, parse_dates=["Date"], index_col="Date")[VARIABLES]

models = {}
for f in sorted(CMIP6_DIR.glob("Areal_historical_*.csv")):
    name = re.match(r"Areal_historical_(.+)_\d{4}_\d{4}$", f.stem).group(1)
    d = pd.read_csv(f, parse_dates=["Date"])
    models[name] = d.groupby("Date")[VARIABLES].mean().loc[START:END]   # averages duplicate dates (GFDL-CM4)

print(f"{len(models)} models | time scale: {TIME_SCALE}")


#%% Functions
def pair(o, s):
    """Observed and simulated values at TIME_SCALE; days missing in obs are dropped."""
    both = pd.concat({"obs": o, "sim": s}, axis=1).dropna()
    if TIME_SCALE == "monthly":
        both = both.resample("ME").mean().dropna()
    elif TIME_SCALE == "climatology":
        both = both.groupby(both.index.month).mean()
    return both["obs"], both["sim"]


def metrics(o, s):
    mse = np.mean((s - o) ** 2)
    return {"RMSE": np.sqrt(mse), "MSE": mse, "R2": np.corrcoef(o, s)[0, 1] ** 2}


def rank_score(df):
    w1, w2, w3 = RS_WEIGHTS
    return (w1 * df["RMSE"].min() / df["RMSE"]
            + w2 * df["MSE"].min() / df["MSE"]
            + w3 * df["R2"])


#%% Metrics, Rank Score and ranking per variable
ranking, top = {}, []

for var in VARIABLES:
    df = pd.DataFrame({m: metrics(*pair(obs[var], d[var])) for m, d in models.items()}).T
    df["RS"] = rank_score(df)
    df = df.sort_values("RS", ascending=False)
    df.insert(0, "Rank", range(1, len(df) + 1))
    df.round(4).to_csv(OUT / f"Ranking_{var}.csv", index_label="Model")
    ranking[var] = df

    sel = df.head(TOP_N).copy()
    sel["Weight"] = sel["RS"] / sel["RS"].sum()
    sel.insert(0, "Variable", var)
    top.append(sel)

top_models = pd.concat(top).reset_index(names="Model")
top_models = top_models[["Variable", "Rank", "Model", "RMSE", "MSE", "R2", "RS", "Weight"]]
top_models.round(4).to_csv(OUT / "Top5_GCMs_and_Weights.csv", index=False)
print(top_models[["Variable", "Rank", "Model", "RS", "Weight"]].round(3).to_string(index=False))

#%% Fig. 3 – Top-10 GCMs by Rank Score
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"]})
bar_color, highlight = "#264653", "#E9C46A"

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

for ax, var, letter in zip(axes.flat, VARIABLES, "abcd"):
    d = ranking[var].head(N_PLOT)
    rs = d["RS"].values
    y = np.arange(len(d))

    colors = [highlight if i < TOP_N else bar_color for i in y]
    ax.barh(y, rs, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_yticks(y, d.index, fontsize=11)
    ax.invert_yaxis()

    span = rs.max() - rs.min()
    xmin, xmax = rs.min() - 0.15 * span, rs.max() + 0.15 * span    # room for value labels
    ax.set_xlim(xmin, xmax)
    for i, v in enumerate(rs):
        ax.text(v + 0.01 * (xmax - xmin), i, f"{v:.3f}", va="center", fontsize=10)

    ax.set_xlabel("Rank Score (RS)", fontsize=13)
    ax.set_title(f"({letter}) {var.upper()}", loc="left", fontweight="bold", fontsize=14)
    ax.grid(axis="x", alpha=0.3, linestyle="--")

legend = [Patch(facecolor=highlight, edgecolor="black", label=f"Top-{TOP_N} (selected for ensemble)"),
          Patch(facecolor=bar_color, edgecolor="black", label=f"Ranks {TOP_N + 1}–{N_PLOT}")]
fig.legend(handles=legend, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.995),
           frameon=True, fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.965])
fig.savefig(OUT / "Fig_3_GCM_Ranking.png", dpi=600, bbox_inches="tight", facecolor="white")
plt.show()
