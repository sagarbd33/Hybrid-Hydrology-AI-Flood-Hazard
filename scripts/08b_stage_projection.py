# -*- coding: utf-8 -*-

#%% Paths and settings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(r"C:\Users\AE-lab\Downloads\Paper 6")

GRU_DIR   = BASE / "Results" / "07_hybrid_gru"
OUT       = BASE / "Results" / "08_rating_curve"
MODEL_DIR = OUT / "models"

N_CURVES = 500                    # posterior rating curves used for the projections
SEED = 42

SCENARIOS = ["historical", "ssp245", "ssp585"]
PERIODS = {"1986–2014": (1986, 2014),                   # time slices as in the paper (Table 7)
           "2021–2047": (2021, 2047),                   # near-future
           "2048–2073": (2048, 2073),                   # mid-future
           "2074–2099": (2074, 2099)}                   # end-century

rng = np.random.default_rng(SEED)


#%% Load the fitted rating curve
def stage(q, h0, a, b):
    """Power-law rating curve, discharge -> stage."""
    return h0 + (np.maximum(q, 1e-6) / a) ** (1 / b)


def sigma(q, g1, g2, tau):
    """Heteroscedastic standard deviation of the stage error."""
    return g1 + g2 * np.maximum(q, 1e-6) ** tau


def unpack(th):
    h0, ln_a, b, ln_g1, ln_g2, tau = th
    return h0, np.exp(ln_a), b, np.exp(ln_g1), np.exp(ln_g2), tau


def predict_bayes(chain, q, n, inflate):
    """Stage ensemble (n x len(q)): posterior curves plus the stage error."""
    ens = np.empty((n, len(q)))
    for i, th in enumerate(chain[:n]):
        h0, a, b, g1, g2, tau = unpack(th)
        ens[i] = stage(q, h0, a, b) + inflate * sigma(q, g1, g2, tau) * rng.standard_normal(len(q))
    return ens


chain = pd.read_csv(MODEL_DIR / "Rating_curve_posterior.csv").to_numpy()
settings = pd.read_csv(MODEL_DIR / "Rating_curve_settings.csv").set_index("Setting").Value
INFLATE = float(settings["Stage_error_inflation"])
q_max_fit = float(settings["Q_max_fitted"])
curves = chain[rng.choice(len(chain), N_CURVES, replace=False)]
print(f"Rating curve: {len(chain)} posterior samples, fitted {settings['Segment_start']} – "
      f"{settings['Segment_end']}, Q up to {q_max_fit:.0f} m³/s")


#%% Daily and annual maximum stage for the 15 CMIP6 runs, then the ensemble mean
# Each GCM is converted separately; the ensemble mean is taken afterwards, year by year,
# over the five GCMs' annual maxima (a daily ensemble mean would smooth out the floods).
summary, ens_tables = [], {}
for sc in SCENARIOS:
    gq = pd.read_csv(GRU_DIR / f"GRU_Q_{sc}.csv", parse_dates=["Date"], index_col="Date")
    models = [c for c in gq.columns if not c.startswith("Ensemble")]
    daily, ams, h_curves = {}, [], []
    for m in models:
        q = gq[m].values
        ens = predict_bayes(curves, q, N_CURVES, INFLATE)
        daily[f"{m}_median"] = np.median(ens, 0)
        daily[f"{m}_P05"], daily[f"{m}_P95"] = np.percentile(ens, [5, 95], axis=0)
        # annual maximum: each posterior curve applied to the annual maximum discharge
        qam = gq[m].groupby(gq.index.year).max()
        hs = np.array([stage(qam.values, *unpack(th)[:3]) for th in curves])      # curves x years
        h_curves.append(hs)
        ams.append(pd.DataFrame({"Year": qam.index, "Model": m, "Q_max": qam.values,
                                 "H_max": np.median(hs, 0), "H_max_P05": np.percentile(hs, 5, 0),
                                 "H_max_P95": np.percentile(hs, 95, 0)}))
        above = 100 * np.mean(q > q_max_fit)
        print(f"  {sc:<10} {m:<15} max Q {q.max():6.0f} m³/s, max stage {np.median(hs, 0).max():5.2f} m"
              + (f"  ({above:.2f}% of days above the fitted range)" if above > 0 else ""))
    pd.DataFrame(daily, index=gq.index).round(3).to_csv(OUT / f"Stage_{sc}.csv")
    ams = pd.concat(ams)
    ams.round(3).to_csv(OUT / f"Stage_AMS_{sc}.csv", index=False)

    # ensemble mean of the five GCMs, per year
    qw = ams.pivot(index="Year", columns="Model", values="Q_max")
    hw = ams.pivot(index="Year", columns="Model", values="H_max")
    h_ens = np.mean(h_curves, axis=0)                                            # curves x years
    ens_tab = pd.DataFrame({"Q_max_mean": qw.mean(axis=1), "Q_max_min": qw.min(axis=1), "Q_max_max": qw.max(axis=1),
                            "H_max_mean": hw.mean(axis=1), "H_max_min": hw.min(axis=1), "H_max_max": hw.max(axis=1),
                            "H_max_mean_P05": np.percentile(h_ens, 5, 0), "H_max_mean_P95": np.percentile(h_ens, 95, 0)},
                           index=qw.index)
    ens_tab.round(3).to_csv(OUT / f"Ensemble_AMS_{sc}.csv")
    ens_tables[sc] = ens_tab

    for name, (y0, y1) in PERIODS.items():
        sel = ams[(ams.Year >= y0) & (ams.Year <= y1)]
        if sel.empty:
            continue
        gcm_q = sel.groupby("Model").Q_max.mean()
        gcm_h = sel.groupby("Model").H_max.mean()
        e = ens_tab.loc[y0:y1]
        summary.append({"Scenario": sc, "Period": name,
                        "Q_max_ens_mean": gcm_q.mean(), "Q_max_GCM_min": gcm_q.min(), "Q_max_GCM_max": gcm_q.max(),
                        "H_max_ens_mean": gcm_h.mean(), "H_max_GCM_min": gcm_h.min(), "H_max_GCM_max": gcm_h.max(),
                        "H_max_rating_P05": e.H_max_mean_P05.mean(), "H_max_rating_P95": e.H_max_mean_P95.mean()})
summary = pd.DataFrame(summary)
base = summary.loc[summary.Scenario == "historical"].iloc[0]
summary["Q_change_%"] = 100 * (summary.Q_max_ens_mean / base.Q_max_ens_mean - 1)
summary["H_change_m"] = summary.H_max_ens_mean - base.H_max_ens_mean
summary.round(2).to_csv(OUT / "Stage_summary.csv", index=False)
print("\n" + summary.round(2).to_string(index=False))

#%% Figure – annual maximum discharge and water level (ensemble mean and range of five GCMs)
SMOOTH = 0                         # years of centred moving average for the lines (0 = none)
colors = {"historical": "#1d3557", "ssp245": "#457b9d", "ssp585": "#e63946"}
labels = {"historical": "Historical (1986–2014)", "ssp245": "SSP245 (2021–2099)", "ssp585": "SSP585 (2021–2099)"}
shade = {"Historical": ((1986, 2014), "#d9d9d9"), "Near-future": ((2021, 2047), "#fff3d6"),
         "Mid-future": ((2048, 2073), "#ffe0b3"), "End-century": ((2074, 2099), "#ffd0c2")}

def smooth(x):
    return x.rolling(SMOOTH, center=True, min_periods=1).mean() if SMOOTH else x

fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
for ax, var, ylab, title in [(axes[0], "Q", "Annual maximum discharge (m³/s)", "(a) Discharge"),
                             (axes[1], "H", "Annual maximum water level (m)", "(b) Water level")]:
    for name, ((y0, y1), c) in shade.items():
        ax.axvspan(y0 - 0.5, y1 + 0.5, color=c, alpha=0.5, lw=0)
        ax.text((y0 + y1) / 2, 0.95, name, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=9, fontweight="bold", bbox=dict(boxstyle="round", fc="white", ec="grey", alpha=0.9))
    for sc, e in ens_tables.items():
        ax.fill_between(e.index, smooth(e[f"{var}_max_min"]), smooth(e[f"{var}_max_max"]),
                        color=colors[sc], alpha=0.2, lw=0)
        ax.plot(e.index, smooth(e[f"{var}_max_mean"]), color=colors[sc], lw=2, label=labels[sc])
    ax.set_ylabel(ylab); ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(alpha=0.3, linestyle="--"); ax.legend(frameon=True, ncol=3, loc="lower right", fontsize=9)
axes[1].set_xlabel("Year")
fig.tight_layout(); fig.savefig(OUT / "Fig_annual_max_Q_H.png", dpi=300); plt.show()

print(f"\nResults: {OUT}")
