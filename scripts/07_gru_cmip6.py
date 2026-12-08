# -*- coding: utf-8 -*-

#%% Paths and settings
import os
import pickle
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")      # quieter TensorFlow

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydsstools.heclib.dss import HecDss

BASE = Path(r"C:\Users\AE-lab\Downloads\Paper 6")

GRU_DIR    = BASE / "GRU" / "HEC-HMS-GRU"
MODEL_FILE = GRU_DIR / "Model_GRU.keras"
SCALER_FILE = GRU_DIR / "Scaler_GRU.pkl"
FORCING_DIR = BASE / "Results" / "05_bias_corrected" / "forcing"
PROJ_DIR   = BASE / "HEC-HMS" / "HMS_Projects" / "CMIP6"
OBS_FILE   = BASE / "Observed Data" / "Discharge Obs.csv"
TOP5_FILE  = BASE / "Results" / "02_gcm_ranking" / "Top5_GCMs_and_Weights.csv"
OUT        = BASE / "Results" / "07_hybrid_gru"

RESULTS_DSS, OUTLET = "Cal.dss", "OUTLET"
N_STEPS = 15                                             # look-back window (days)
FEATURES = ["precip", "tmin", "tmax", "srad", "simdischarge"]   # order used in training
FORCING_COLS = {"pr": "precip", "tasmin": "tmin", "tasmax": "tmax", "rsds": "srad"}

SCENARIOS = ["historical", "ssp245", "ssp585"]
ANALYSIS = {"historical": ("1986-01-01", "2014-12-31"),
            "ssp245":     ("2021-01-01", "2099-12-31"),
            "ssp585":     ("2021-01-01", "2099-12-31")}
PERIODS = {"1986–2014": (1986, 2014),              # historical baseline
           "2021–2047": (2021, 2047),              # near-future (27 years, Table 7)
           "2048–2073": (2048, 2073),              # mid-future (26 years)
           "2074–2099": (2074, 2099)}              # end-century (26 years)

top5 = pd.read_csv(TOP5_FILE)
MODELS = top5.loc[top5.Variable == "pr", "Model"].tolist()
OUT.mkdir(parents=True, exist_ok=True)


#%% Functions
def read_hms(sc, model, start, end):
    """HEC-HMS Outlet discharge of one CMIP6 run (Cal.dss)."""
    dss = PROJ_DIR / f"CMIP6_{sc}_{model}" / RESULTS_DSS
    with HecDss.Open(str(dss)) as fid:
        paths = fid.getPathnameList(f"/*/{OUTLET}/FLOW/*/1DAY/*/", sort=1)
        ts = fid.read_ts(paths[0], window=(start.strftime("%d%b%Y 00:00:00"),
                                           (end + pd.Timedelta(days=1)).strftime("%d%b%Y 00:00:00")),
                         trim_missing=True)
    q = pd.Series(np.array(ts.values, float), index=pd.DatetimeIndex(ts.pytimes).normalize())
    return q.loc[start:end]


def gru_input(sc, model):
    """Daily table: forcing of the GCM + its HEC-HMS discharge, from 14 days before the analysis period."""
    a0, a1 = (pd.Timestamp(d) for d in ANALYSIS[sc])
    start = a0 - pd.Timedelta(days=N_STEPS - 1)
    f = pd.read_csv(FORCING_DIR / f"Forcing_BC_{sc}_pr-{model}.csv", parse_dates=["Date"], index_col="Date")
    df = f.rename(columns=FORCING_COLS)[FEATURES[:-1]]
    df["simdischarge"] = read_hms(sc, model, start, a1)
    df = df.loc[start:a1]
    if df.isna().any().any():
        raise ValueError(f"{sc} {model}: missing inputs\n{df.isna().sum()}")
    return df


def run_gru(df):
    """Discharge on the last day of every 15-day window."""
    values = df[FEATURES].to_numpy(float)
    X = np.lib.stride_tricks.sliding_window_view(values, N_STEPS, axis=0).transpose(0, 2, 1)
    Xs = scaler_X.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)
    q = scaler_y.inverse_transform(model_gru.predict(Xs, verbose=0, batch_size=2048)).ravel()
    return pd.Series(q, index=df.index[N_STEPS - 1:])


def annual_max(q):
    return q.groupby(q.index.year).max()


#%% Load the trained hybrid GRU
model_gru = keras.models.load_model(MODEL_FILE, compile=False)
with open(SCALER_FILE, "rb") as f:
    scaler_X, scaler_y = pickle.load(f, encoding="latin1")
lo, hi = scaler_X.data_min_, scaler_X.data_max_
print("Training range of the inputs:")
for name, a, b in zip(FEATURES, lo, hi):
    print(f"  {name:<13} {a:8.2f} – {b:8.2f}")
print(f"  {'discharge':<13} {scaler_y.data_min_[0]:8.2f} – {scaler_y.data_max_[0]:8.2f}")

#%% Run the GRU for the 15 CMIP6 runs
gru, hms, checks = {}, {}, []
n = len(SCENARIOS) * len(MODELS)
for i, (sc, model) in enumerate([(s, m) for s in SCENARIOS for m in MODELS], 1):
    df = gru_input(sc, model)
    gru[(sc, model)] = run_gru(df)
    hms[(sc, model)] = df["simdischarge"].loc[ANALYSIS[sc][0]:]
    above = (df[FEATURES] > hi).mean()
    checks.append({"Scenario": sc, "Model": model,
                   **{f"Above_max_{c}_%": round(100 * above[c], 2) for c in FEATURES},
                   "Max_simdischarge": round(df.simdischarge.max(), 1),
                   "Max_GRU": round(gru[(sc, model)].max(), 1)})
    print(f"[{i}/{n}] {sc:<10} {model:<15} HEC-HMS max {df.simdischarge.max():7.1f}  "
          f"GRU max {gru[(sc, model)].max():7.1f} m³/s")

pd.DataFrame(checks).to_csv(OUT / "Input_range_check.csv", index=False)

#%% Save daily discharge and summaries
for sc in SCENARIOS:
    d = pd.DataFrame({m: gru[(sc, m)] for m in MODELS})
    d["Ensemble_mean"] = d.mean(axis=1)
    d.rename_axis("Date").round(3).to_csv(OUT / f"GRU_Q_{sc}.csv")

rows = []
for (sc, model), q in gru.items():
    for name, (y0, y1) in PERIODS.items():
        if (sc == "historical") != (name == "1986–2014"):
            continue
        h = hms[(sc, model)]
        rows.append({"Scenario": sc, "Model": model, "Period": name,
                     "HMS_mean_annual_max": annual_max(h).loc[y0:y1].mean(),
                     "GRU_mean_annual_max": annual_max(q).loc[y0:y1].mean(),
                     "HMS_mean_Q": h.loc[str(y0):str(y1)].mean(),
                     "GRU_mean_Q": q.loc[str(y0):str(y1)].mean()})
summary = pd.DataFrame(rows)
summary.round(1).to_csv(OUT / "GRU_Q_summary.csv", index=False)

# change from 1986–2014 (each GCM against its own historical run)
base = summary[summary.Scenario == "historical"].set_index("Model")
chg = []
for (sc, period), g in summary[summary.Scenario != "historical"].groupby(["Scenario", "Period"]):
    g = g.set_index("Model")
    for var in ["GRU_mean_annual_max", "GRU_mean_Q", "HMS_mean_annual_max", "HMS_mean_Q"]:
        c = 100 * (g[var] / base.loc[g.index, var] - 1)
        chg.append({"Scenario": sc, "Period": period, "Variable": var,
                    "Ens_mean_%": c.mean(), "Min_%": c.min(), "Max_%": c.max(),
                    "GCMs_increase": int((c > 0).sum())})
chg = pd.DataFrame(chg)
chg.round(1).to_csv(OUT / "GRU_change_summary.csv", index=False)
print("\nChange from 1986–2014 (ensemble mean and range of 5 GCMs, %):")
print(chg.round(1).to_string(index=False))

#%% Figure – annual maximum discharge, ensemble mean and range of the five GCMs
obs = pd.read_csv(OBS_FILE, parse_dates=["Date"], index_col="Date")["Bairabi"]
obs_am = obs.groupby(obs.index.year).max()
colors = {"historical": "#6c757d", "ssp245": "#2A9D8F", "ssp585": "#E76F51"}
labels = {"historical": "Historical", "ssp245": "SSP245", "ssp585": "SSP585"}

fig, ax = plt.subplots(figsize=(11, 4))
for sc in SCENARIOS:
    am = pd.DataFrame({m: annual_max(gru[(sc, m)]) for m in MODELS})
    ax.fill_between(am.index, am.min(axis=1), am.max(axis=1), color=colors[sc], alpha=0.25, lw=0)
    ax.plot(am.index, am.mean(axis=1), color=colors[sc], lw=1.4, label=labels[sc])
ax.scatter(obs_am.index, obs_am.values, color="k", s=18, zorder=3, label="Observed (2018–2021)")
ax.set_ylabel("Annual maximum discharge (m³/s)")
ax.set_title("Hybrid HEC-HMS–GRU at Bairabi: ensemble mean and range of five GCMs", loc="left")
ax.grid(alpha=0.3, linestyle="--")
ax.legend(frameon=False, ncol=4)
fig.tight_layout()
fig.savefig(OUT / "Fig_GRU_annual_max.png", dpi=300)
plt.show()

print(f"\nResults: {OUT}")
