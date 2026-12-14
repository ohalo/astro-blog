# -*- coding: utf-8 -*-
"""CVA with stochastic intensity and wrong-way risk via Monte Carlo expected exposure.

A long forward contract on a GBM underlying is valued against a counterparty whose
default intensity may be tied to the same Brownian driver as the underlying. We
compute CVA under an independent-intensity model and under wrong-way intensity,
quantify how much the independent model underestimates CVA, and study sensitivity
to beta (wrong-way strength), recovery and intensity level.

Outputs five PNG figures and results.json under public/images/cva-counterparty-credit-exposure/.
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "cva-counterparty-credit-exposure")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.unicode_minus": False, "figure.dpi": 110})

SEED = 20261214
rng = np.random.default_rng(SEED)

# ---- contract and market parameters ----
S0 = 100.0
r = 0.03
sigma = 0.25
T = 5.0
N_STEPS = 260                 # weekly grid
N_PATHS = 40000
dt = T / N_STEPS
K = S0 * np.exp(r * T)        # forward strike -> zero value at inception
RECOVERY = 0.40
LGD = 1.0 - RECOVERY
LAMBDA0 = 0.02                # base default intensity (per year)

tgrid = np.linspace(0.0, T, N_STEPS + 1)
DF = np.exp(-r * tgrid)

# ---- simulate GBM paths with a single shared Brownian driver ----
Z = rng.standard_normal((N_PATHS, N_STEPS))
dW = np.sqrt(dt) * Z
W = np.concatenate([np.zeros((N_PATHS, 1)), np.cumsum(dW, axis=1)], axis=1)
logS = np.log(S0) + (r - 0.5 * sigma ** 2) * tgrid[None, :] + sigma * W
S = np.exp(logS)
# long forward value at t: S_t - K*exp(-r(T-t))
V = S - K * np.exp(-r * (T - tgrid[None, :]))
E = np.maximum(V, 0.0)                       # exposure at each grid point
EE = E.mean(axis=0)                          # expected exposure
dEE = DF * EE                                # discounted EE
Zstd = W / np.sqrt(T)                        # standardized systematic state

# common default triggers so independent / wrong-way differ only in intensity
triggers = rng.exponential(1.0, N_PATHS)


def cva_mc(beta, trig):
    """MC CVA when default intensity lambda_t = LAMBDA0*exp(beta*Zstd_t)."""
    if beta == 0.0:
        lam = np.full((N_PATHS, N_STEPS + 1), LAMBDA0)
    else:
        lam = LAMBDA0 * np.exp(beta * Zstd)
    inc = np.concatenate([np.zeros((N_PATHS, 1)), lam[:, 1:] * dt], axis=1)
    cum = np.cumsum(inc, axis=1)
    hit = cum >= trig[:, None]
    idx = np.argmax(hit, axis=1)
    anyhit = hit.any(axis=1)
    cva_path = np.where(anyhit, LGD * DF[idx] * E[np.arange(N_PATHS), idx], 0.0)
    return float(cva_path.mean()), cva_path, idx, anyhit


BETAS = [0.0, 0.5, 1.0, 1.5, 2.0]
cva_by_beta = {}
for b in BETAS:
    m, _, _, _ = cva_mc(b, triggers)
    cva_by_beta[b] = m

cva_ind = cva_by_beta[0.0]
cva_wwr = cva_by_beta[1.5]
underest = (cva_wwr - cva_ind) / cva_wwr

# default probability implied by intensity for reference (independent case)
pd_ind = 1.0 - np.exp(-LAMBDA0 * T)

# ---------------- figure 1: paths, value and exposure ----------------
fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
for k in range(3):
    ax[0].plot(tgrid, S[k], lw=1, label="path %d" % (k + 1))
    ax[1].plot(tgrid, V[k], lw=1, label="V path %d" % (k + 1))
    ax[1].plot(tgrid, E[k], lw=1.4, ls="--")
ax[0].axhline(K * np.exp(-r * T), color="k", ls=":", lw=1, label="forward strike PV")
ax[0].set_ylabel("Underlying S_t")
ax[1].set_ylabel("Forward value / exposure")
ax[1].set_xlabel("time (years)")
ax[0].set_title("Sample GBM paths and long-forward value (dashed = positive exposure)")
ax[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_paths_exposure.png"))
plt.close(fig)

# ---------------- figure 2: expected exposure profile ----------------
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(tgrid, EE, lw=2, label="EE(t)")
ax.plot(tgrid, dEE, lw=2, label="discounted EE(t)")
ax.axvline(T, color="k", ls=":", lw=1)
ax.set_xlabel("time (years)")
ax.set_ylabel("exposure")
ax.set_title("Expected exposure and discounted expected exposure")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_expected_exposure.png"))
plt.close(fig)

# ---------------- figure 3: wrong-way intensity vs exposure ----------------
fig, ax = plt.subplots(figsize=(9, 4.5))
sub = np.arange(0, N_PATHS, 10)
for b, col in [(0.0, "tab:blue"), (1.5, "tab:red")]:
    lam = LAMBDA0 * np.exp(b * Zstd)
    lam_t = lam[sub, 130]
    e_t = E[sub, 130]
    ax.scatter(e_t, lam_t, s=6, alpha=0.35, color=col,
               label="beta=%.1f" % b)
ax.set_xlabel("exposure at t=2.5y")
ax.set_ylabel("default intensity")
ax.set_title("Wrong-way risk: intensity rises with exposure when beta>0")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_wrongway_intensity.png"))
plt.close(fig)

# ---------------- figure 4: CVA vs wrong-way strength ----------------
fig, ax = plt.subplots(figsize=(9, 4.5))
xs = BETAS
ys = [cva_by_beta[b] for b in xs]
ax.plot(xs, ys, "o-", lw=2, color="tab:red", label="true CVA (wrong-way model)")
ax.axhline(cva_ind, color="tab:blue", ls="--", lw=1.6,
           label="independent model CVA (beta=0)")
ax.set_xlabel("wrong-way strength beta")
ax.set_ylabel("CVA (fraction of notional)")
ax.set_title("Ignoring wrong-way risk underestimates CVA")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_cva_vs_beta.png"))
plt.close(fig)

# ---------------- figure 5: sensitivity to recovery and intensity ----------------
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
recs = [0.0, 0.2, 0.4, 0.6, 0.8]
cva_rec = [(1.0 - R) / LGD * cva_wwr for R in recs]
ax[0].plot(recs, cva_rec, "o-", color="tab:green")
ax[0].set_xlabel("recovery rate R")
ax[0].set_ylabel("CVA (beta=1.5)")
ax[0].set_title("CVA scales with loss given default")
lams = [0.01, 0.02, 0.04, 0.06]
base_lam = LAMBDA0
cva_ind_l, cva_wwr_l = [], []
for L in lams:
    LAMBDA0 = L
    mi, _, _, _ = cva_mc(0.0, triggers)
    mw, _, _, _ = cva_mc(1.5, triggers)
    cva_ind_l.append(mi)
    cva_wwr_l.append(mw)
LAMBDA0 = base_lam
ax[1].plot(lams, cva_ind_l, "o-", color="tab:blue", label="independent")
ax[1].plot(lams, cva_wwr_l, "o-", color="tab:red", label="wrong-way")
ax[1].set_xlabel("base default intensity lambda0")
ax[1].set_ylabel("CVA")
ax[1].set_title("Wrong-way gap widens with intensity")
ax[1].legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig5_sensitivity.png"))
plt.close(fig)

results = {
    "n_paths": N_PATHS,
    "n_steps": N_STEPS,
    "forward_strike": K,
    "pd_independent_5y": pd_ind,
    "ee_peak": float(EE.max()),
    "ee_peak_time": float(tgrid[int(EE.argmax())]),
    "discounted_ee_peak": float(dEE.max()),
    "cva_by_beta": {str(k): round(v, 8) for k, v in cva_by_beta.items()},
    "cva_independent": round(cva_ind, 8),
    "cva_wrongway_beta1_5": round(cva_wwr, 8),
    "underestimation_fraction": round(underest, 6),
    "cva_vs_recovery": [round(x, 8) for x in cva_rec],
    "cva_independent_vs_lambda": [round(x, 8) for x in cva_ind_l],
    "cva_wrongway_vs_lambda": [round(x, 8) for x in cva_wwr_l],
}
if __name__ == "__main__":
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))
