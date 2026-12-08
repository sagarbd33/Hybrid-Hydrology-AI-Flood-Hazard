# -*- coding: utf-8 -*-

#%% Paths and settings
from math import gamma as G
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

BASE = Path(r"C:\Users\AE-lab\Downloads\Paper 6")
AMS_DIR = BASE / "Results" / "08_rating_curve"
OUT = BASE / "Results" / "09_flood_frequency"
FIG_DIR = BASE / "Results" / "Figures"

SCENARIOS = {"historical": (1986, 2014), "ssp245": (2021, 2099), "ssp585": (2021, 2099)}
VARIABLE = "H_max"                                 # annual maximum water level (m)
DISTS = ["GEV", "Gumbel", "Log10-Normal", "Gamma", "Log-Logistic"]
ADOPTED = "GEV"                                    # operational distribution (best GoF; tail checked below)
T_LIST = [2, 5, 10, 25, 50, 100, 200, 500, 1000]
T_CLASS = [2, 10, 100, 1000]                       # H1 lower bound and class boundaries
N_BOOT = 500                                       # bootstrap samples (p-values and intervals)
SEED = 42
DPI = 600

rng = np.random.default_rng(SEED)
OUT.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


#%% Functions – L-moments and distributions
def lmoments(x):
    """Sample L-moments l1, l2 and L-skewness t3 (unbiased probability-weighted moments)."""
    x = np.sort(x); n = len(x); j = np.arange(n)
    b0 = x.mean()
    b1 = np.sum(j * x) / (n * (n - 1))
    b2 = np.sum(j * (j - 1) * x) / (n * (n - 1) * (n - 2))
    l1, l2, l3 = b0, 2 * b1 - b0, 6 * b2 - 6 * b1 + b0
    return l1, l2, l3 / l2


class Log10:
    """Distribution of x whose log10 follows the frozen distribution `d`."""
    def __init__(self, d): self.d = d
    def cdf(self, x): return self.d.cdf(np.log10(np.maximum(x, 1e-9)))
    def ppf(self, p): return 10 ** self.d.ppf(p)
    def logpdf(self, x):
        x = np.maximum(x, 1e-9)
        return self.d.logpdf(np.log10(x)) - np.log(x * np.log(10))


def fit(name, x):
    """L-moment fit; returns (frozen distribution, parameter dict)."""
    if name == "Gumbel":
        l1, l2, _ = lmoments(x)
        scale = l2 / np.log(2); loc = l1 - 0.5772157 * scale
        return stats.gumbel_r(loc, scale), {"loc": loc, "scale": scale}
    if name == "GEV":
        l1, l2, t3 = lmoments(x)
        c = 2 / (3 + t3) - np.log(2) / np.log(3)
        k = 7.8590 * c + 2.9554 * c ** 2                       # Hosking's shape (= scipy's c)
        scale = l2 * k / ((1 - 2 ** -k) * G(1 + k))
        loc = l1 - scale * (1 - G(1 + k)) / k
        return stats.genextreme(k, loc, scale), {"loc": loc, "scale": scale, "shape": -k}  # shape: xi = -k
    if name == "Log10-Normal":
        l1, l2, _ = lmoments(np.log10(x))
        return Log10(stats.norm(l1, l2 * np.sqrt(np.pi))), {"mu_log10": l1, "sigma_log10": l2 * np.sqrt(np.pi)}
    if name == "Log-Logistic":
        l1, l2, _ = lmoments(np.log10(x))
        return Log10(stats.logistic(l1, l2)), {"loc_log10": l1, "scale_log10": l2}
    if name == "Gamma":
        l1, l2, _ = lmoments(x); t = l2 / l1
        if t < 0.5:
            z = np.pi * t ** 2; a = (1 - 0.3080 * z) / (z - 0.05812 * z ** 2 + 0.01765 * z ** 3)
        else:
            z = 1 - t; a = (0.7213 * z - 0.5947 * z ** 2) / (1 - 2.1817 * z + 1.2113 * z ** 2)
        return stats.gamma(a, scale=l1 / a), {"shape": a, "scale": l1 / a}
    raise ValueError(name)


N_PAR = {"GEV": 3, "Gumbel": 2, "Log10-Normal": 2, "Gamma": 2, "Log-Logistic": 2}


def ks_ad(x, d):
    """K-S and A-D statistics of the sample x against the fitted distribution d."""
    xs = np.sort(x); n = len(xs)
    F = np.clip(d.cdf(xs), 1e-10, 1 - 1e-10)
    i = np.arange(1, n + 1)
    ks = max(np.max(i / n - F), np.max(F - (i - 1) / n))
    ad = -n - np.mean((2 * i - 1) * (np.log(F) + np.log(1 - F[::-1])))
    return ks, ad


def chi_square(x, d, k_par):
    """Chi-square with equiprobable classes (k = 2 n^0.4, Mann–Wald)."""
    n = len(x); k = max(int(np.ceil(2 * n ** 0.4)), k_par + 2)
    edges = d.ppf(np.linspace(0, 1, k + 1)[1:-1])
    counts = np.bincount(np.searchsorted(edges, x), minlength=k)
    chi = np.sum((counts - n / k) ** 2 / (n / k))
    return chi, stats.chi2.sf(chi, k - 1 - k_par)


def gof(name, x):
    """GoF statistics with parametric-bootstrap p-values for K-S and A-D."""
    d, _ = fit(name, x)
    ks, ad = ks_ad(x, d)
    chi, p_chi = chi_square(x, d, N_PAR[name])
    ks_b, ad_b = [], []
    for _ in range(N_BOOT):
        xb = d.ppf(rng.uniform(size=len(x)))
        try:
            k_, a_ = ks_ad(xb, fit(name, xb)[0])
        except (ValueError, FloatingPointError, OverflowError):
            continue
        ks_b.append(k_); ad_b.append(a_)
    aic = 2 * N_PAR[name] - 2 * np.sum(d.logpdf(x))
    return {"KS": ks, "KS_p": np.mean(np.array(ks_b) >= ks), "AD": ad, "AD_p": np.mean(np.array(ad_b) >= ad),
            "ChiSq": chi, "ChiSq_p": p_chi, "AIC": aic}


#%% Load annual maximum series
ams = {}
for sc, (y0, y1) in SCENARIOS.items():
    a = pd.read_csv(AMS_DIR / f"Stage_AMS_{sc}.csv")
    ams[sc] = a[(a.Year >= y0) & (a.Year <= y1)].pivot(index="Year", columns="Model", values=VARIABLE)
    print(f"{sc:<10} {len(ams[sc])} years x {ams[sc].shape[1]} GCMs, "
          f"{VARIABLE} {ams[sc].values.min():.2f}–{ams[sc].values.max():.2f} m")
MODELS = list(ams["ssp245"].columns)

#%% Step 1 – fit and goodness of fit (each GCM, each distribution)
par_rows, gof_rows = [], []
for sc in SCENARIOS:
    for m in MODELS:
        x = ams[sc][m].dropna().values
        for name in DISTS:
            _, p = fit(name, x)
            par_rows.append({"Scenario": sc, "Model": m, "Distribution": name, **p})
            gof_rows.append({"Scenario": sc, "Model": m, "Distribution": name, "N": len(x), **gof(name, x)})
    print(f"  fitted {sc}")
params = pd.DataFrame(par_rows); gofs = pd.DataFrame(gof_rows)
params.round(4).to_csv(OUT / "FFA_parameters.csv", index=False)
gofs.round(4).to_csv(OUT / "FFA_GoF.csv", index=False)

g = gofs.groupby(["Scenario", "Distribution"], sort=False)
summary = g[["KS", "AD", "ChiSq", "AIC"]].mean()
for t in ["KS", "AD", "ChiSq"]:
    summary[f"GCMs_accepted_{t}"] = g[f"{t}_p"].apply(lambda p: int((p > 0.05).sum()))
summary["Rank_mean"] = summary.groupby(level=0)[["KS", "AD", "ChiSq"]].rank().mean(axis=1)
summary.round(3).to_csv(OUT / "FFA_GoF_summary.csv")
print("\nGoodness of fit (ensemble mean of five GCMs; accepted = GCMs with p > 0.05):")
print(summary.round(3).to_string())

#%% Step 2 – return levels (each GCM), ensemble mean and 90% bootstrap interval
p_T = 1 - 1 / np.array(T_LIST, float)
rl_rows = []
for sc in SCENARIOS:
    for name in DISTS:
        per_gcm, boot = [], []
        for m in MODELS:
            x = ams[sc][m].dropna().values
            d, _ = fit(name, x)
            per_gcm.append(d.ppf(p_T))
            bq = []
            for _ in range(N_BOOT):
                xb = rng.choice(x, len(x), replace=True)
                try:
                    bq.append(fit(name, xb)[0].ppf(p_T))
                except (ValueError, FloatingPointError, OverflowError):
                    bq.append(np.full(len(T_LIST), np.nan))
            boot.append(np.array(bq))
        per_gcm = np.array(per_gcm)
        ens_boot = np.nanmean(np.array(boot), axis=0)                    # boot x T (mean over GCMs)
        lo, hi = np.nanpercentile(ens_boot, [5, 95], axis=0)
        for j, T in enumerate(T_LIST):
            rl_rows.append({"Scenario": sc, "Distribution": name, "T": T, "AEP_%": 100 / T,
                            **{m: per_gcm[i, j] for i, m in enumerate(MODELS)},
                            "Ens_mean": per_gcm[:, j].mean(), "GCM_min": per_gcm[:, j].min(),
                            "GCM_max": per_gcm[:, j].max(), "CI90_low": lo[j], "CI90_high": hi[j]})
rl = pd.DataFrame(rl_rows)
rl.round(3).to_csv(OUT / "Return_levels.csv", index=False)

# tail check: SSP585 should not fall below SSP245, and T = 1000 yr against the largest simulated annual maximum
chk = rl[rl["T"] == 1000].pivot(index="Distribution", columns="Scenario", values="Ens_mean")
chk["Max_simulated_SSP585"] = ams["ssp585"].values.max()
chk["SSP585_ge_SSP245"] = chk.ssp585 >= chk.ssp245
print("\nT = 1000 yr water level (ensemble mean, m):\n" + chk.round(2).to_string())

#%% Step 3 – Table 8: design water levels of the hazard classes (adopted distribution)
a = rl[rl.Distribution == ADOPTED].set_index(["Scenario", "T"])
classes = [("H1 (very frequent)", "T < 10", "> 10", 2, 10), ("H2 (occasional)", "10 ≤ T < 100", "1 < AEP ≤ 10", 10, 100),
           ("H3 (rare)", "100 ≤ T < 1000", "0.1 < AEP ≤ 1", 100, 1000), ("H4 (very rare)", "T ≥ 1000", "≤ 0.1", 1000, None)]
rows = []
for cls, trange, aep, t0, t1 in classes:
    r = {"Hazard class": cls, "Return period (yr)": trange, "AEP (%)": aep}
    for sc in SCENARIOS:
        lo_, hi_ = a.loc[(sc, t0), "Ens_mean"], (a.loc[(sc, t1), "Ens_mean"] if t1 else None)
        r[f"{sc} (m)"] = f"{lo_:.2f}–{hi_:.2f}" if t1 else f"≥ {lo_:.2f}"
    if t1:
        u245, u585 = a.loc[("ssp245", t1), "Ens_mean"], a.loc[("ssp585", t1), "Ens_mean"]
        r["Δ upper SSP585 vs SSP245 (m)"] = round(u585 - u245, 2)
        r["Δ upper SSP585 vs historical (m)"] = round(u585 - a.loc[("historical", t1), "Ens_mean"], 2)
    rows.append(r)
table8 = pd.DataFrame(rows)
table8.to_csv(OUT / "Table8_design_levels.csv", index=False)
print(f"\nTable 8 ({ADOPTED}, ensemble mean of five GCMs):\n" + table8.to_string(index=False))

#%% Step 4 – non-stationarity check: GEV with a location parameter linear in time
def gev_nll(p, x, t, ns):
    """Negative log-likelihood; p = (mu0, mu1, log sigma, xi) or (mu0, log sigma, xi)."""
    mu0, mu1, ls, xi = p if ns else (p[0], 0.0, p[1], p[2])
    return -stats.genextreme.logpdf(x, -xi, loc=mu0 + mu1 * t, scale=np.exp(ls)).sum()


NM = dict(method="Nelder-Mead", options=dict(maxiter=20000, xatol=1e-8, fatol=1e-8))
ns_rows = []
for sc in SCENARIOS:
    for m in MODELS:
        s = ams[sc][m].dropna()
        x, yr = s.values, s.index.values
        t = (yr - yr.mean()) / 10                                   # decades from the centre of the period
        # *_start / *_end: non-stationary level in the first / last year of the period
        c, l, sc_ = stats.genextreme.fit(x)
        st = optimize.minimize(gev_nll, [l, np.log(sc_), -c], args=(x, t, False), **NM)
        ns = optimize.minimize(gev_nll, [l, 0.0, np.log(sc_), -c], args=(x, t, True), **NM)
        D = 2 * (st.fun - ns.fun)                                   # likelihood-ratio statistic, 1 df
        mu0, mu1, ls, xi = ns.x
        rl_st = lambda T: stats.genextreme.ppf(1 - 1 / T, -st.x[2], loc=st.x[0], scale=np.exp(st.x[1]))
        rl_ns = lambda T, y: stats.genextreme.ppf(1 - 1 / T, -xi, loc=mu0 + mu1 * (y - yr.mean()) / 10,
                                                  scale=np.exp(ls))
        ns_rows.append({"Scenario": sc, "Model": m, "LR": D, "p": stats.chi2.sf(D, 1),
                        "Location_trend_m_per_decade": mu1, "xi_stationary": st.x[2], "xi_nonstationary": xi,
                        "H10_stationary": rl_st(10), "H10_end": rl_ns(10, yr.max()),
                        "H100_stationary": rl_st(100), "H100_start": rl_ns(100, yr.min()),
                        "H100_end": rl_ns(100, yr.max())})
nsd = pd.DataFrame(ns_rows)
nsd.round(4).to_csv(OUT / "FFA_nonstationary.csv", index=False)
print("\nNon-stationary GEV (likelihood-ratio test, p < 0.05 = significant location trend):")
print(nsd.round(3).to_string(index=False))
print(nsd.groupby("Scenario", sort=False).agg(GCMs_significant=("p", lambda p: int((p < 0.05).sum())))
      .join(nsd.groupby("Scenario", sort=False).mean(numeric_only=True).round(2)).to_string())


#%% Fig. 11 – goodness of fit (ensemble mean of the five GCMs)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 13, "axes.labelsize": 14, "axes.titlesize": 15, "legend.fontsize": 12,
                     "xtick.labelsize": 11, "ytick.labelsize": 12})
COL = {"ssp245": "#2E86AB", "ssp585": "#C8102E"}
labels = [d.replace("Log10-", "Log10-\n").replace("Log-", "Log-\n") for d in DISTS]
x = np.arange(len(DISTS)); w = 0.38
fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
for ax, (stat, title, ylab, fmt) in zip(axes, [("KS", "(a) Kolmogorov–Smirnov", "K-S test statistic", "{:.3f}"),
                                               ("ChiSq", "(b) Chi-Square", "Chi-Square test statistic", "{:.1f}"),
                                               ("AD", "(c) Anderson–Darling", "A-D test statistic", "{:.2f}")]):
    vals = {sc: [summary.loc[(sc, d), stat] for d in DISTS] for sc in COL}
    ymax = max(max(v) for v in vals.values())
    for k, (sc, dx) in enumerate([("ssp245", -w / 2), ("ssp585", w / 2)]):
        bars = ax.bar(x + dx, vals[sc], w, color=COL[sc], edgecolor="black", linewidth=0.6)
        for b, v in zip(bars, vals[sc]):
            ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.015, fmt.format(v), ha="center", va="bottom",
                    fontsize=7.5, color="#222222")
    i = DISTS.index(ADOPTED)
    ax.axvspan(i - 0.5, i + 0.5, color="#FFF2CC", alpha=0.55, zorder=0)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_title(title, fontsize=13, pad=10)
    ax.set_ylabel(ylab); ax.set_ylim(0, ymax * 1.18)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5); ax.set_axisbelow(True)
handles = [plt.Rectangle((0, 0), 1, 1, color=COL["ssp245"], ec="black", lw=0.6),
           plt.Rectangle((0, 0), 1, 1, color=COL["ssp585"], ec="black", lw=0.6),
           plt.Rectangle((0, 0), 1, 1, color="#FFF2CC", ec="#888888", lw=0.6)]
fig.legend(handles, ["SSP245", "SSP585", f"Adopted distribution ({ADOPTED})"], loc="upper center", ncol=3,
           bbox_to_anchor=(0.5, 1.02), frameon=True, framealpha=0.95)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(FIG_DIR / "Fig_11_GoF.png", dpi=DPI, bbox_inches="tight"); plt.show()

#%% Fig. 12 – frequency curves (adopted distribution, ensemble mean of five GCMs)
Tg = np.logspace(np.log10(1.01), np.log10(2000), 400)
curves = {}
for sc in SCENARIOS:
    curves[sc] = np.mean([fit(ADOPTED, ams[sc][m].dropna().values)[0].ppf(1 - 1 / Tg) for m in MODELS], axis=0)
CLASS_EDGES = [1.01, 10, 100, 1000, 2000]
CLASS_COLORS = ["#FFF3B0", "#FFD27A", "#F4A261", "#E76F51"]
LINE = {"historical": ("black", "Historical (1986–2014)", "--"), "ssp245": ("#2E86AB", "SSP245", "-"),
        "ssp585": ("#C8102E", "SSP585", "-")}
fig, ax = plt.subplots(figsize=(9, 6))
ymin = min(c.min() for c in curves.values()); ymax = max(c.max() for c in curves.values())
pad = 0.08 * (ymax - ymin); ymin, ymax = ymin - pad, ymax + 3 * pad
for i in range(4):
    ax.axvspan(CLASS_EDGES[i], CLASS_EDGES[i + 1], color=CLASS_COLORS[i], alpha=0.35, zorder=0)
for sc, (c, lab, ls) in LINE.items():
    ax.plot(Tg, curves[sc], color=c, lw=2.4, ls=ls, label=lab, zorder=3)
    if sc != "historical":
        for tb in [10, 100, 1000]:
            ax.scatter([tb], [np.interp(np.log(tb), np.log(Tg), curves[sc])], color=c, s=55,
                       edgecolor="white", linewidth=1.2, zorder=4)
for tb in [10, 100, 1000]:
    ax.axvline(tb, color="#555555", linestyle="--", linewidth=0.9, alpha=0.7, zorder=1)
for xc, lab in zip([np.sqrt(CLASS_EDGES[i] * CLASS_EDGES[i + 1]) for i in range(4)], ["H1", "H2", "H3", "H4"]):
    ax.text(xc, ymax - pad, lab, ha="center", va="center", fontsize=12, fontweight="bold", color="#333333",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#888888", linewidth=0.7))
ax.set_xscale("log"); ax.set_xlim(1.01, 2000); ax.set_ylim(ymin, ymax)
ax.set_xticks([2, 5, 10, 25, 50, 100, 200, 500, 1000, 2000])
ax.set_xticklabels(["2", "5", "10", "25", "50", "100", "200", "500", "1000", "2000"])
ax.set_xlabel("Return period, T (years)"); ax.set_ylabel("Annual maximum water level (m)")
ax.grid(True, which="major", linestyle=":", alpha=0.5); ax.legend(loc="lower right", frameon=True, framealpha=0.95)
plt.tight_layout(); plt.savefig(FIG_DIR / "Fig_12_FrequencyCurves.png", dpi=DPI, bbox_inches="tight"); plt.show()

print(f"\nResults: {OUT}\nFigures: {FIG_DIR}")
