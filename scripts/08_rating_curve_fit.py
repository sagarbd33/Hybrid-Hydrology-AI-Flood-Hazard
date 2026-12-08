# -*- coding: utf-8 -*-

#%% Paths and settings
import warnings
from pathlib import Path

import emcee
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ruptures as rpt
import xgboost as xgb
from scipy.optimize import minimize

BASE = Path(r"C:\Users\AE-lab\Downloads\Paper 6")

OBS_FILE = BASE / "Observed Data" / "Stage_Discharge.csv"
OUT      = BASE / "Results" / "08_rating_curve"

MIN_SEGMENT = 120                 # days, minimum length of a stable rating period
PENALTY = 40                      # PELT penalty
TEST1_START = "2022-06-01"        # extreme-event test period: June–July 2022
N_WALKERS, N_STEPS, BURN = 32, 6000, 3000
SEED = 42

# emcee prints "invalid value in scalar subtract" when a proposal falls outside the
# parameter bounds (log posterior = -inf); such proposals are simply rejected.
warnings.filterwarnings("ignore", message="invalid value encountered in scalar subtract")
rng = np.random.default_rng(SEED)
np.random.seed(SEED)                                    # emcee uses the global generator
(OUT / "models").mkdir(parents=True, exist_ok=True)

obs = pd.read_csv(OBS_FILE, parse_dates=["Date"])
obs.columns = ["Date", "H", "Q"]
obs = obs.dropna().reset_index(drop=True)
print(f"{len(obs)} stage–discharge pairs, {obs.Date.min().date()} – {obs.Date.max().date()}, "
      f"Q {obs.Q.min():.1f}–{obs.Q.max():.1f} m³/s")


#%% Functions – rating curve
def stage(q, h0, a, b):
    """Power-law rating curve, discharge -> stage."""
    return h0 + (np.maximum(q, 1e-6) / a) ** (1 / b)


def sigma(q, g1, g2, tau):
    """Heteroscedastic standard deviation of the stage error."""
    return g1 + g2 * np.maximum(q, 1e-6) ** tau


def unpack(th):
    h0, ln_a, b, ln_g1, ln_g2, tau = th
    return h0, np.exp(ln_a), b, np.exp(ln_g1), np.exp(ln_g2), tau


def log_post(th, Q, H):
    """Log posterior with flat priors inside physical bounds."""
    h0, ln_a, b, ln_g1, ln_g2, tau = th
    if not (0 < h0 < H.min() - 0.01 and 1 < b < 5 and -5 < ln_a < 10
            and -10 < ln_g1 < 3 and -15 < ln_g2 < 3 and -1 < tau < 2):
        return -np.inf
    h0, a, b, g1, g2, tau = unpack(th)
    s = sigma(Q, g1, g2, tau)
    return -np.sum(np.log(s) + 0.5 * ((H - stage(Q, h0, a, b)) / s) ** 2)


def fit_ml(Q, H):
    """Maximum-likelihood fit (start of the MCMC and pooled fit for the change points)."""
    nll = lambda th: -log_post(th, Q, H) if np.isfinite(log_post(th, Q, H)) else 1e12
    starts = [[H.min() - d, np.log(10), 2, np.log(0.2), np.log(0.01), 0.5] for d in (0.5, 1, 2, 3)]
    return min((minimize(nll, s, method="Nelder-Mead", options=dict(maxiter=40000, maxfev=40000))
                for s in starts), key=lambda r: r.fun).x


def fit_bayes(Q, H, n_steps=N_STEPS, burn=BURN):
    """Posterior samples of the rating curve (emcee)."""
    th0 = fit_ml(Q, H)
    p0 = th0 + 1e-3 * rng.standard_normal((N_WALKERS, len(th0)))
    p0[:, 0] = np.minimum(p0[:, 0], H.min() - 0.02)
    sampler = emcee.EnsembleSampler(N_WALKERS, len(th0), log_post, args=(Q, H))
    sampler.run_mcmc(p0, n_steps, progress=False)
    return sampler.get_chain(discard=burn, thin=10, flat=True)


def predict_bayes(chain, q, n=400, inflate=1.0, noise=True):
    """Stage ensemble (n x len(q)): posterior curves plus the stage error."""
    idx = rng.choice(len(chain), n, replace=False)
    ens = np.empty((n, len(q)))
    for i, th in enumerate(chain[idx]):
        h0, a, b, g1, g2, tau = unpack(th)
        ens[i] = stage(q, h0, a, b)
        if noise:
            ens[i] += inflate * sigma(q, g1, g2, tau) * rng.standard_normal(len(q))
    return ens


def fit_xgb(Q, H):
    m = xgb.XGBRegressor(n_estimators=300, max_depth=2, learning_rate=0.05, subsample=0.9, random_state=SEED)
    m.fit(Q.reshape(-1, 1), H)
    sd = np.std(H - m.predict(Q.reshape(-1, 1)))
    return lambda q, n=400: m.predict(q.reshape(-1, 1)) + sd * rng.standard_normal((n, len(q)))


def segment_start(df):
    """Start of the last stable rating period from change points in the standardised residuals."""
    Q, H = df.Q.values, df.H.values
    h0, a, b, g1, g2, tau = unpack(fit_ml(Q, H))
    z = (H - stage(Q, h0, a, b)) / sigma(Q, g1, g2, tau)
    breaks = rpt.Pelt(model="l2", min_size=MIN_SEGMENT).fit(z).predict(pen=PENALTY)[:-1]
    return (df.Date.iloc[breaks[-1]] if breaks else df.Date.iloc[0]), z, [df.Date.iloc[i] for i in breaks]


def crps(ens, o):
    s = np.sort(ens, 0); n = s.shape[0]
    w = (2 * np.arange(1, n + 1) - n - 1)[:, None]
    return np.mean(np.mean(np.abs(s - o), 0) - np.sum(w * s, 0) / n ** 2)


def scores(o, ens, q=None):
    med = np.median(ens, 0); e = med - o
    top = o >= np.quantile(o, 0.9)
    lo, hi = np.percentile(ens, [5, 95], axis=0)
    out = {"N": len(o), "NSE": 1 - np.sum(e ** 2) / np.sum((o - o.mean()) ** 2),
           "RMSE_m": np.sqrt(np.mean(e ** 2)), "Bias_m": e.mean(),
           "Top10_RMSE_m": np.sqrt(np.mean(e[top] ** 2)), "CRPS_m": crps(ens, o),
           "Cover90_%": 100 * np.mean((o >= lo) & (o <= hi)), "Width90_m": np.mean(hi - lo)}
    if q is not None:
        k = np.argmax(q)
        out.update({"Peak_Q": q[k], "Peak_H_obs": o[k], "Peak_H_pred": med[k], "Peak_error_m": med[k] - o[k]})
    return out


#%% Step 1 – rating shift (change points) and current segment
seg_start, z_all, breaks_all = segment_start(obs)
current = obs[obs.Date >= seg_start]
print("Change points:", ", ".join(str(b.date()) for b in breaks_all))
print(f"Current rating period: {seg_start.date()} – {obs.Date.max().date()} ({len(current)} pairs, "
      f"Q up to {current.Q.max():.0f} m³/s)")

#%% Step 2 – Test 1: extreme event (June–July 2022), change point from earlier data only
pre, test = obs[obs.Date < TEST1_START], obs[obs.Date >= TEST1_START]
seg1, _, _ = segment_start(pre)
train1 = pre[pre.Date >= seg1]
chain1 = fit_bayes(train1.Q.values, train1.H.values)
q1, h1 = test.Q.values, test.H.values
t1 = {"Bayesian power law": predict_bayes(chain1, q1),
      "XGBoost": fit_xgb(train1.Q.values, train1.H.values)(q1)}
print(f"Test 1: fitted {seg1.date()} – {train1.Date.max().date()} (Q up to {train1.Q.max():.0f} m³/s), "
      f"tested on {len(test)} days (Q up to {q1.max():.0f} m³/s)")

#%% Step 3 – Test 2: blocked cross-validation inside the current segment (2-month blocks)
blocks = current.Date.dt.to_period("2M")
t2_obs, t2_q, t2_dates, t2_bayes_curve, t2_bayes_sig, t2_xgb = [], [], [], [], [], []
for blk in blocks.unique():
    te, tr = current[blocks == blk], current[blocks != blk]
    if len(te) < 10:
        continue
    ch = fit_bayes(tr.Q.values, tr.H.values, n_steps=3000, burn=1500)
    t2_bayes_curve.append(predict_bayes(ch, te.Q.values, noise=False))
    idx = rng.choice(len(ch), 400, replace=False)
    t2_bayes_sig.append(np.array([sigma(te.Q.values, *unpack(th)[3:]) for th in ch[idx]]))
    t2_xgb.append(fit_xgb(tr.Q.values, tr.H.values)(te.Q.values))
    t2_obs.append(te.H.values); t2_q.append(te.Q.values); t2_dates.append(te.Date.values)
    print(f"  block {blk}: {len(te)} days")
o2, q2 = np.concatenate(t2_obs), np.concatenate(t2_q)
curve2, sig2 = np.concatenate(t2_bayes_curve, 1), np.concatenate(t2_bayes_sig, 1)
z2 = rng.standard_normal(curve2.shape)

# widen the stage error until the 90% band covers 90% of the held-out stages
def coverage(k):
    ens = curve2 + k * sig2 * z2
    lo, hi = np.percentile(ens, [5, 95], axis=0)
    return np.mean((o2 >= lo) & (o2 <= hi))
lo_k, hi_k = 1.0, 10.0
for _ in range(30):
    mid = 0.5 * (lo_k + hi_k)
    lo_k, hi_k = (mid, hi_k) if coverage(mid) < 0.90 else (lo_k, mid)
INFLATE = max(1.0, hi_k)
print(f"Stage error widened by a factor {INFLATE:.2f} (90% coverage in blocked CV)")

t2 = {"Bayesian power law": curve2 + INFLATE * sig2 * z2, "XGBoost": np.concatenate(t2_xgb, 1)}
t1["Bayesian power law"] = predict_bayes(chain1, q1, inflate=INFLATE)

#%% Step 4 – save the test predictions (for the paper figure)
for name, ens_dict, o, q, dates in [("Test1", t1, h1, q1, test.Date.values),
                                    ("Test2", t2, o2, q2, np.concatenate(t2_dates))]:
    b, x = ens_dict["Bayesian power law"], ens_dict["XGBoost"]
    pd.DataFrame({"Date": dates, "Q": q, "H_obs": o,
                  "Bayes_median": np.median(b, 0), "Bayes_P05": np.percentile(b, 5, 0),
                  "Bayes_P95": np.percentile(b, 95, 0), "XGB": np.median(x, 0)}) \
        .round(3).to_csv(OUT / f"{name}_predictions.csv", index=False)

#%% Step 5 – Table 6
rows = []
for test_name, ens_dict, o, q in [("Test 1: June–July 2022 (extreme event)", t1, h1, q1),
                                  ("Test 2: blocked CV, current segment", t2, o2, q2)]:
    for model, ens in ens_dict.items():
        rows.append({"Test": test_name, "Model": model, **scores(o, ens, q if test_name.startswith("Test 1") else None)})
table6 = pd.DataFrame(rows)
table6.round(3).to_csv(OUT / "Table6_rating_curve.csv", index=False)
print("\n" + table6.round(2).to_string(index=False))

#%% Step 6 – final rating curve (current segment, includes the June 2022 flood)
chain = fit_bayes(current.Q.values, current.H.values)
names = ["h0", "a", "b", "g1", "g2", "tau"]
post = np.array([unpack(th) for th in chain])
par = pd.DataFrame({"Parameter": names, "Median": np.median(post, 0),
                    "P05": np.percentile(post, 5, 0), "P95": np.percentile(post, 95, 0)})
par.loc[len(par)] = ["Segment_start", str(seg_start.date()), "", ""]
par.loc[len(par)] = ["Change_points", "; ".join(str(b.date()) for b in breaks_all), "", ""]
par.loc[len(par)] = ["Stage_error_inflation", INFLATE, "", ""]
par.to_csv(OUT / "Rating_curve_parameters.csv", index=False)
print("\n" + par.to_string(index=False))


#%% Step 7 – save the fitted model
cols = ["h0", "ln_a", "b", "ln_g1", "ln_g2", "tau"]
pd.DataFrame(chain, columns=cols).to_csv(OUT / "models" / "Rating_curve_posterior.csv", index=False)
pd.DataFrame({"Setting": ["Segment_start", "Segment_end", "Q_max_fitted", "Stage_error_inflation", "N_pairs"],
              "Value": [seg_start.date(), obs.Date.max().date(), current.Q.max(), INFLATE, len(current)]}) \
    .to_csv(OUT / "models" / "Rating_curve_settings.csv", index=False)
print(f"Model saved: {OUT / 'models'}")

#%% Figures
# rating curve
qg = np.linspace(1, max(1000, obs.Q.max() * 1.1), 400)
band = predict_bayes(chain, qg, n=4000, inflate=INFLATE)
xg = xgb.XGBRegressor(n_estimators=300, max_depth=2, learning_rate=0.05, subsample=0.9, random_state=SEED) \
    .fit(current.Q.values.reshape(-1, 1), current.H.values).predict(qg.reshape(-1, 1))
fig, ax = plt.subplots(figsize=(7, 4.5))
old = obs[obs.Date < seg_start]
ax.scatter(old.Q, old.H, s=7, color="#b0b0b0", label=f"Before {seg_start:%b %Y}")
ax.scatter(current.Q, current.H, s=9, color="#264653", label=f"{seg_start:%b %Y} – {obs.Date.max():%b %Y}")
ax.fill_between(qg, *np.percentile(band, [5, 95], axis=0), color="#E76F51", alpha=0.25, lw=0)
ax.plot(qg, np.median(band, 0), color="#E76F51", lw=2, label="Bayesian power law (90% band)")
ax.plot(qg, xg, "k--", lw=1.2, label="XGBoost")
ax.set_xlabel("Discharge (m³/s)"); ax.set_ylabel("Stage (m)")
ax.grid(alpha=0.3, linestyle="--"); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "Fig_rating_curve.png", dpi=300); plt.show()

# rating shift: standardised residuals of the pooled curve
fig, ax = plt.subplots(figsize=(9, 3))
ax.plot(obs.Date, z_all, ".", ms=3, color="#264653")
ax.plot(obs.Date, pd.Series(z_all).rolling(60, center=True, min_periods=20).mean(), color="#E76F51", lw=1.5)
for b in breaks_all:
    ax.axvline(b, color="k", lw=1, ls="--")
ax.axhline(0, color="grey", lw=0.8)
ax.set_ylabel("Standardised residual"); ax.grid(alpha=0.3, linestyle="--")
fig.tight_layout(); fig.savefig(OUT / "Fig_rating_shift.png", dpi=300); plt.show()

print(f"\nResults: {OUT}")
