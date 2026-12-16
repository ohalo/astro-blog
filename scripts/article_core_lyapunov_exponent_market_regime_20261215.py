# -*- coding: utf-8 -*-
"""Largest Lyapunov exponent via Rosenstein's small-data algorithm.
Benettin QR spectrum as ground truth on Lorenz, systematic bias of Rosenstein,
false positive on a random walk, Theiler-window and fit-window sensitivity,
data-length convergence, and an AR(1)/iid control. Deterministic seeds.
"""
import os
import json
import numpy as np
from scipy.spatial import cKDTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "lyapunov-exponent-market-regime")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.unicode_minus": False, "figure.dpi": 110})

SEED = 20261215
S, RHO, BETA = 10.0, 28.0, 8.0 / 3.0
DT = 0.005


def f(x):
    return np.array([S * (x[1] - x[0]), x[0] * (RHO - x[2]) - x[1], x[0] * x[1] - BETA * x[2]])


def jac(x):
    return np.array([[-S, S, 0], [RHO - x[2], -1, -x[0]], [x[1], x[0], -BETA]])


def lorenz(n, dt=DT, transient=3000, seed=None):
    x = np.array([1.0, 1.0, 1.0])
    for _ in range(transient):
        k1 = f(x); k2 = f(x + dt / 2 * k1); k3 = f(x + dt / 2 * k2); k4 = f(x + dt * k3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    out = np.empty((n, 3))
    for i in range(n):
        out[i] = x
        k1 = f(x); k2 = f(x + dt / 2 * k1); k3 = f(x + dt / 2 * k2); k4 = f(x + dt * k3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return out


def benettin_spectrum(n=40000, burn=2000, dt=DT):
    x = np.array([1.0, 1.0, 1.0]); V = np.eye(3); ls = np.zeros(3)
    for i in range(n):
        k1 = f(x); k2 = f(x + dt / 2 * k1); k3 = f(x + dt / 2 * k2); k4 = f(x + dt * k3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        V = (np.eye(3) + dt * jac(x)) @ V
        Q, R = np.linalg.qr(V); V = Q
        if i >= burn:
            ls += np.log(np.abs(np.diag(R)))
    return ls / (n - burn) / dt


def embed(x, m, tau):
    n = len(x)
    return np.array([x[i:i + n - (m - 1) * tau] for i in range(m)]).T


def rosenstein(M, theiler=50, fit_lo=5, fit_hi=30, maxk=60, step=3):
    M = (M - M.mean(0)) / (M.std(0) + 1e-12)
    N = len(M); tree = cKDTree(M); nn = np.empty(N, dtype=int)
    for i in range(N):
        ds, idx = tree.query(M[i], k=min(12 + theiler, N))
        cand = idx[np.abs(idx - i) > theiler]
        nn[i] = cand[0] if len(cand) > 0 else i
    sm = np.zeros(maxk); c = 0
    for i in range(0, N - 1, step):
        j = nn[i]; kk = min(maxk, N - i, N - j)
        sm[:kk] += np.log(np.linalg.norm(M[i:i + kk] - M[j:j + kk], axis=1) + 1e-12); c += 1
    d = sm / c; t = np.arange(maxk)
    sl = np.polyfit(t[fit_lo:fit_hi], d[fit_lo:fit_hi], 1)[0]
    return float(sl), d


# ---- benettin ground truth ----
spec = benettin_spectrum()
true_l1 = float(spec[0]); spec_sum = float(spec.sum())
expected_sum = -(S + 1 + BETA)

# ---- Lorenz full 3D state, Rosenstein fit-window sensitivity ----
L = lorenz(10000)
ros_full = {}
for hi in [20, 30, 40, 50]:
    sl, d = rosenstein(L, theiler=100, fit_lo=5, fit_hi=hi)
    ros_full[hi] = {"lam_step": sl, "lam_sec": sl / DT}
# reference full-state curve at fit_hi=30
sl_full30, d_full = rosenstein(L, theiler=100, fit_lo=5, fit_hi=30)

# ---- Lorenz single-variable embedding, embedding-dim sensitivity ----
x = L[:, 0]
ros_embed = {}
for m in [2, 3, 4, 5, 6]:
    sl, d = rosenstein(embed(x, m, 10), theiler=50)
    ros_embed[m] = {"lam_step": sl, "lam_sec": sl / DT}

# ---- stochastic controls ----
rng = np.random.default_rng(SEED)
n = 8000
ar = np.zeros(n)
for i in range(1, n):
    ar[i] = 0.7 * ar[i - 1] + rng.standard_normal()
iid = rng.standard_normal(n)
rw = np.cumsum(rng.standard_normal(n))
controls = {}
for name, ser in [("ar1", ar), ("iid", iid), ("random_walk", rw)]:
    sl, d = rosenstein(embed(ser, 3, 10), theiler=50)
    controls[name] = {"lam_step": sl, "div_curve": d}

# ---- Theiler window on random walk (false positive persists) ----
theiler_scan = {}
for th in [0, 5, 20, 50, 100, 300]:
    sl, _ = rosenstein(embed(rw, 3, 10), theiler=th)
    theiler_scan[th] = sl

# ---- data-length convergence of Rosenstein on Lorenz embedding ----
len_scan = {}
for nn_ in [2000, 4000, 8000, 16000]:
    Ls = lorenz(nn_)
    sl, _ = rosenstein(embed(Ls[:, 0], 3, 10), theiler=50)
    len_scan[nn_] = sl / DT

# ---- figure 1: Lorenz attractor ----
fig = plt.figure(figsize=(6, 5))
ax = fig.add_subplot(111, projection="3d")
ax.plot(L[:2500, 0], L[:2500, 1], L[:2500, 2], lw=0.4, color="#1f77b4")
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z"); ax.set_title("Lorenz attractor (reference chaos)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_attractor.png")); plt.close(fig)

# ---- figure 2: divergence curves ----
fig, ax = plt.subplots(figsize=(7, 4))
t = np.arange(60)
ax.plot(t, d_full[:60], label="Lorenz (full state)")
ax.plot(t, controls["random_walk"]["div_curve"][:60], label="random walk")
ax.plot(t, controls["ar1"]["div_curve"][:60], label="AR(1)")
ax.set_xlabel("evolution step"); ax.set_ylabel("mean log divergence")
ax.set_title("Divergence curves: chaos vs stochastic"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_divergence.png")); plt.close(fig)

# ---- figure 3: Benettin spectrum ----
fig, ax = plt.subplots(figsize=(7, 4))
inds = np.arange(3)
ax.bar(inds, spec, color=["#d62728", "#1f77b4", "#2ca02c"])
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(inds); ax.set_xticklabels(["lambda1", "lambda2", "lambda3"])
ax.set_ylabel("exponent (1/sec)")
ax.set_title(f"Benettin QR spectrum: sum={spec_sum:.2f} vs theory {expected_sum:.2f}")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_spectrum.png")); plt.close(fig)

# ---- figure 4: Rosenstein bias vs fit window ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
his = sorted(ros_full.keys())
ax[0].plot(his, [ros_full[h]["lam_sec"] for h in his], "o-", label="Rosenstein")
ax[0].axhline(true_l1, color="k", ls="--", label=f"Benettin truth {true_l1:.3f}")
ax[0].set_xlabel("fit window upper bound"); ax[0].set_ylabel("lambda (1/sec)")
ax[0].set_title("Rosenstein overshoots true lambda"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
ms = sorted(ros_embed.keys())
ax[1].plot(ms, [ros_embed[m]["lam_sec"] for m in ms], "o-")
ax[1].axhline(true_l1, color="k", ls="--", label=f"truth {true_l1:.3f}")
ax[1].set_xlabel("embedding dimension m"); ax[1].set_ylabel("lambda (1/sec)")
ax[1].set_title("Embedding dimension changes the estimate"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_bias.png")); plt.close(fig)

# ---- figure 5: false positive + convergence ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ths = sorted(theiler_scan.keys())
ax[0].plot(ths, [theiler_scan[th] for th in ths], "o-")
ax[0].axhline(0, color="k", lw=0.8)
ax[0].set_xlabel("Theiler window"); ax[0].set_ylabel("lambda (per step)")
ax[0].set_title("Random walk: false positive survives Theiler"); ax[0].grid(alpha=0.3)
lns = sorted(len_scan.keys())
ax[1].plot(lns, [len_scan[k] for k in lns], "o-")
ax[1].axhline(true_l1, color="k", ls="--", label=f"truth {true_l1:.3f}")
ax[1].set_xlabel("data length N"); ax[1].set_ylabel("lambda (1/sec)")
ax[1].set_title("Estimate drifts with data length"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_false_positive.png")); plt.close(fig)

def rnd(x):
    if isinstance(x, dict): return {k: rnd(v) for k, v in x.items()}
    if isinstance(x, (list, np.ndarray)): return [rnd(v) for v in x]
    if isinstance(x, (np.floating, float)): return round(float(x), 8)
    if isinstance(x, (np.integer, int)): return int(x)
    return x

results = {
    "benettin": {"spectrum": rnd(spec), "sum": spec_sum, "expected_sum": expected_sum},
    "rosenstein_full_fit": rnd(ros_full),
    "rosenstein_embedding": rnd(ros_embed),
    "controls": {k: {"lam_step": rnd(v["lam_step"])} for k, v in controls.items()},
    "theiler_scan": rnd(theiler_scan),
    "length_scan": rnd(len_scan),
}
if __name__ == "__main__":
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fp:
        json.dump(results, fp, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))
