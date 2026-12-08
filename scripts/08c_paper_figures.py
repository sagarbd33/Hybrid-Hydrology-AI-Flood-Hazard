# -*- coding: utf-8 -*-

#%% Paths and settings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(r"C:\Users\AE-lab\Downloads\Paper 6")
RC_DIR = BASE / "Results" / "08_rating_curve"
FIG_DIR = BASE / "Results" / "Figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

WINDOW = 11                                             # years, moving average in Fig. 9
DPI = 600

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 13, "mathtext.fontset": "stix"})

SCEN = {"historical": ("Historical (1986–2014)", "#1D3557"),
        "ssp245": ("SSP245 (2021–2099)", "#457B9D"),
        "ssp585": ("SSP585 (2021–2099)", "#E63946")}
PERIOD_BANDS = [(1986, 2014, "#E0E0E0", "Historical"), (2021, 2047, "#FFF8E1", "Near-future"),
                (2048, 2073, "#FFE0B2", "Mid-future"), (2074, 2099, "#FFCCBC", "End-century")]
BAYES_C, XGB_C = "#E76F51", "#2A9D8F"


#%% Fig. 8 – rating curve evaluation
t1 = pd.read_csv(RC_DIR / "Test1_predictions.csv")
t2 = pd.read_csv(RC_DIR / "Test2_predictions.csv")


def nse_rmse(o, p):
    return 1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2), np.sqrt(np.mean((p - o) ** 2))


lo = min(t1.H_obs.min(), t2.H_obs.min(), t1.XGB.min(), t2.XGB.min(), t1.Bayes_median.min(), t2.Bayes_median.min()) - 0.3
hi = max(t1.H_obs.max(), t2.H_obs.max(), t1.Bayes_median.max(), t2.Bayes_median.max()) + 0.3

fig, axes = plt.subplots(2, 2, figsize=(12, 11))
for col, (df, title) in enumerate([(t1, "Test 1: June–July 2022 (extreme event)"),
                                   (t2, "Test 2: blocked cross-validation (2021–2022)")]):
    ax = axes[0, col]
    ax.scatter(df.H_obs, df.Bayes_median, s=26, color=BAYES_C, edgecolor="black", linewidth=0.3,
               alpha=0.8, label="Bayesian power law", zorder=3)
    ax.scatter(df.H_obs, df.XGB, s=26, color=XGB_C, edgecolor="black", linewidth=0.3,
               alpha=0.8, label="XGBoost", zorder=3)
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.3, label="1:1 line")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Observed water level (m)"); ax.set_ylabel("Predicted water level (m)")
    ax.set_title(f"({'ab'[col]}) {title}", loc="left", fontweight="bold", fontsize=12)
    nb, rb = nse_rmse(df.H_obs, df.Bayes_median); nx, rx = nse_rmse(df.H_obs, df.XGB)
    ax.text(0.04, 0.96, f"Bayesian: NSE = {nb:.2f}, RMSE = {rb:.2f} m\nXGBoost:  NSE = {nx:.2f}, RMSE = {rx:.2f} m",
            transform=ax.transAxes, va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#666"))
    ax.legend(loc="lower right", fontsize=9, framealpha=0.95)
    ax.grid(alpha=0.3, linestyle="--")

    ax = axes[1, col]
    ax.scatter(df.H_obs, df.Bayes_median - df.H_obs, s=26, color=BAYES_C, edgecolor="black", linewidth=0.3,
               alpha=0.8, label="Bayesian power law")
    ax.scatter(df.H_obs, df.XGB - df.H_obs, s=26, color=XGB_C, edgecolor="black", linewidth=0.3,
               alpha=0.8, label="XGBoost")
    ax.axhline(0, color="black", linestyle="--", lw=1.2)
    ax.set_xlabel("Observed water level (m)"); ax.set_ylabel("Residual (predicted − observed) (m)")
    ax.set_title(f"({'cd'[col]}) Residuals, {title.split(':')[0]}", loc="left", fontweight="bold", fontsize=12)
    ax.legend(loc="lower left", fontsize=10, framealpha=0.95)
    ax.grid(alpha=0.3, linestyle="--")
res = pd.concat([t1.Bayes_median - t1.H_obs, t1.XGB - t1.H_obs, t2.Bayes_median - t2.H_obs, t2.XGB - t2.H_obs])
yr = res.abs().max() * 1.1
axes[1, 0].set_ylim(-yr, yr); axes[1, 1].set_ylim(-yr, yr)
fig.tight_layout()
fig.savefig(FIG_DIR / "Fig_8_RatingCurve.png", dpi=DPI, bbox_inches="tight", facecolor="white")
plt.show()

#%% Fig. 9 – annual maximum discharge and water level (ensemble mean and GCM range)
ens = {sc: pd.read_csv(RC_DIR / f"Ensemble_AMS_{sc}.csv", index_col=0) for sc in SCEN}
sm = lambda x: x.rolling(WINDOW, center=True, min_periods=1).mean()

fig, axes = plt.subplots(2, 1, figsize=(13, 10))
for ax, var, ylab, title in [(axes[0], "Q", "Annual maximum discharge (m³/s)", "(a) Discharge"),
                             (axes[1], "H", "Annual maximum water level (m)", "(b) Water level")]:
    for y0, y1, c, name in PERIOD_BANDS:
        ax.axvspan(y0 - 0.5, y1 + 0.5, color=c, alpha=0.55, zorder=0)
        ax.text((y0 + y1) / 2, 0.965, name, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=10, fontweight="bold", color="#444",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#888", alpha=0.85))
    for sc, (label, color) in SCEN.items():
        e = ens[sc]
        ax.fill_between(e.index, sm(e[f"{var}_max_min"]), sm(e[f"{var}_max_max"]), color=color, alpha=0.18, zorder=2)
        ax.plot(e.index, sm(e[f"{var}_max_mean"]), color=color, lw=2.5, label=label, zorder=4)
    ax.set_ylabel(ylab); ax.set_title(title, loc="left", fontweight="bold")
    ax.legend(loc="lower right", framealpha=0.95, ncol=3)
    ax.grid(alpha=0.3, linestyle="--", zorder=1); ax.set_xlim(1985, 2100)
    top = max(sm(ens[sc][f"{var}_max_max"]).max() for sc in SCEN)
    bottom = min(sm(ens[sc][f"{var}_max_min"]).min() for sc in SCEN)
    ax.set_ylim(bottom - 0.05 * (top - bottom), top + 0.18 * (top - bottom))
axes[1].set_xlabel("Year")
fig.tight_layout()
fig.savefig(FIG_DIR / "Fig_9_AnnMax.png", dpi=DPI, bbox_inches="tight", facecolor="white")
plt.show()

#%% Fig. 10 – period comparison (ensemble mean of five GCMs)
s = pd.read_csv(RC_DIR / "Stage_summary.csv")
labels = ["Historical\n(1986–2014)", "Near-future\n(2021–2047)", "Mid-future\n(2048–2073)", "End-century\n(2074–2099)"]
fut = ["2021–2047", "2048–2073", "2074–2099"]
w = 0.35

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, var, ylab, title, fmt, off in [(axes[0], "Q", "Mean annual maximum discharge (m³/s)", "(a) Discharge", "{:.1f}", 3),
                                       (axes[1], "H", "Mean annual maximum water level (m)", "(b) Water level", "{:.2f}", 0.05)]:
    h = s[s.Scenario == "historical"].iloc[0]
    mean = f"{var}_max_ens_mean"
    ax.bar(0, h[mean], width=0.55, color=SCEN["historical"][1], edgecolor="black", lw=0.6, label="Historical")
    ymax = h[mean]
    for k, (sc, dx) in enumerate([("ssp245", -w / 2), ("ssp585", w / 2)]):
        d = s[s.Scenario == sc].set_index("Period").loc[fut]
        ax.bar(np.arange(1, 4) + dx, d[mean], width=w, color=SCEN[sc][1], edgecolor="black", lw=0.6,
               label=sc.upper())
        for x, v, top in zip(np.arange(1, 4) + dx, d[mean], d[mean]):
            ax.text(x, top + off, fmt.format(v), ha="center", fontsize=9)
        ymax = max(ymax, d[mean].max())
    ax.text(0, h[mean] + off, fmt.format(h[mean]), ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel(ylab); ax.set_title(title, loc="left", fontweight="bold")
    ax.legend(loc="upper left", framealpha=0.95, ncol=3, fontsize=10)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    if var == "Q":
        ax.set_ylim(0, ymax * 1.25)
    else:                                               # stage has no physical zero: start below the data
        base_h = np.floor(s[mean].min()) - 1
        ax.set_ylim(base_h, ymax + 0.35 * (ymax - base_h))
fig.tight_layout()
fig.savefig(FIG_DIR / "Fig_10_Periods.png", dpi=DPI, bbox_inches="tight", facecolor="white")
plt.show()

print(f"Figures: {FIG_DIR}")
