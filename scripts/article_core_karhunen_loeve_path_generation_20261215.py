# -*- coding: utf-8 -*-
"""Karhunen-Loeve expansion for Brownian path generation.

Analytic eigenpairs for Brownian motion / Brownian bridge, numerical eigenpairs
for fractional Brownian motion, truncation-error decay, optimality against
alternative bases, endpoint conditioning, and geometric Asian option pricing.
All randomness uses a fixed seed so results.json is exactly reproducible.
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import eigh

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "karhunen-loeve-path-generation")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.unicode_minus": False, "figure.dpi": 110})

SEED = 20261215
NGRID = 256
T_END = 1.0
t = np.linspace(0.0, T_END, NGRID + 1)
DT_GRID = T_END / NGRID


def bm_modes(kmax):
    """Analytic KL basis of standard Brownian motion on [0,1]."""
    k = np.arange(1, kmax + 1, dtype=float)
    lam = 1.0 / (((k - 0.5) * np.pi) ** 2)
    E = np.sqrt(2.0) * np.sin(np.outer(k - 0.5, np.pi * t))
    return lam, E


def bridge_modes(kmax):
    """Analytic KL basis of the standard Brownian bridge (B(0)=B(1)=0)."""
    k = np.arange(1, kmax + 1, dtype=float)
    lam = 1.0 / ((k * np.pi) ** 2)
    E = np.sqrt(2.0) * np.sin(np.outer(k, np.pi * t))
    return lam, E


def fbm_modes(H, kmax):
    """Numerical KL basis of fBm from the discretized covariance operator."""
    lag = np.abs(t[:, None] - t[None, :])
    C = 0.5 * (t[:, None] ** (2 * H) + t[None, :] ** (2 * H) - lag ** (2 * H))
    w, V = eigh(C)
    idx = np.argsort(w)[::-1][:kmax]
    # integral-operator eigenvalues = matrix eigenvalues * grid spacing
    return w[idx] * DT_GRID, V[:, idx].T


def discrete_orthonormal(E):
    """Rescale KL modes so rows are orthonormal under the discrete inner product."""
    norm = np.sqrt(np.mean(E ** 2, axis=1))[:, None]
    return E / norm


def reconstruct(xi, lam, E, M):
    """Reconstruct paths with the first M KL modes: (n_paths, NGRID+1)."""
    return (xi[:, :M] * np.sqrt(lam[:M])) @ E[:M]


# ---------- Experiment 1: eigenvalue decay ----------
KS = np.arange(1, 26)
lam_bm, _ = bm_modes(25)
lam_br, _ = bridge_modes(25)
lam_rough, _ = fbm_modes(0.3, 25)
lam_smooth, _ = fbm_modes(0.8, 25)


def log_slope(lam):
    return float(np.polyfit(np.log(KS[5:]), np.log(np.maximum(lam[5:], 1e-18)), 1)[0])


slopes = {
    "brownian": log_slope(lam_bm),
    "bridge": log_slope(lam_br),
    "rough_h030": log_slope(lam_rough),
    "smooth_h080": log_slope(lam_smooth),
}

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(KS, lam_bm, "o-", label="Brownian 4/((2k-1)^2 pi^2)")
ax[0].plot(KS, lam_br, "s-", label="bridge 1/(k^2 pi^2)")
ax[0].plot(KS, lam_rough, "^-", label="fBm H=0.30 (numeric)")
ax[0].plot(KS, lam_smooth, "d-", label="fBm H=0.80 (numeric)")
ax[0].set_yscale("log")
ax[0].set_xlabel("mode k")
ax[0].set_ylabel("eigenvalue lambda_k")
ax[0].set_title("KL eigenvalue decay")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)
labels = list(slopes.keys())
vals = [slopes[k] for k in labels]
bar_colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]
ax[1].bar(labels, vals, color=bar_colors)
ax[1].axhline(-2.0, color="k", ls="--", lw=1, label="theory -2.0")
ax[1].set_ylabel("log-log slope (k=6..25)")
ax[1].set_title("Decay exponent: rough is slower")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_eigen_decay.png"))
plt.close(fig)

# ---------- Experiment 2: truncation error for Brownian motion ----------
KFULL = 200
lam_full, E_full = bm_modes(KFULL)
E_full_o = discrete_orthonormal(E_full)
rng = np.random.default_rng(SEED)
NPATH = 600
xi = rng.standard_normal((NPATH, KFULL))
path_full = reconstruct(xi, lam_full, E_full_o, KFULL)

M_GRID = [1, 2, 5, 10, 20, 50, 100]
trunc_rmse = []
lam_big, _ = bm_modes(20000)
for M in M_GRID:
    app = reconstruct(xi, lam_full, E_full_o, M)
    rmse = float(np.mean(np.sqrt(np.mean((app - path_full) ** 2, axis=1))))
    theory = float(np.sqrt(np.sum(lam_big[M:])))
    trunc_rmse.append({"M": M, "rmse": round(rmse, 8), "theory": round(theory, 8)})

# ---------- Experiment 3: optimality of KL against other M-term bases ----------
M_COMPARE = 10
k = np.arange(1, M_COMPARE + 1, dtype=float)
E_fourier = np.sqrt(2.0) * np.sin(np.outer(k, np.pi * t))
E_random = rng.standard_normal((M_COMPARE, NGRID + 1))
# Gram-Schmidt rows so the random basis spans the same dimension orthonormally
for i in range(M_COMPARE):
    for j in range(i):
        E_random[i] -= np.dot(E_random[i], E_random[j]) / np.dot(E_random[j], E_random[j]) * E_random[j]
E_random = discrete_orthonormal(E_random)
E_fourier = discrete_orthonormal(E_fourier)

basis_rmse = {}
for name, E_b in [("KL_Brownian", E_full_o[:M_COMPARE]),
                  ("bridge_sine", E_fourier),
                  ("random_ortho", E_random)]:
    coef = (E_b @ path_full.T) / (NGRID + 1)
    app = (E_b.T @ coef).T
    basis_rmse[name] = round(float(np.mean(np.sqrt(np.mean((app - path_full) ** 2, axis=1)))), 8)

# ---------- Experiment 4: endpoint conditioning (bridge) ----------
lam_br_full, E_br_full = bridge_modes(KFULL)
E_br_o = discrete_orthonormal(E_br_full)
bridge_true = path_full - t[None, :] * path_full[:, -1][:, None]
br_coef = (E_br_o @ bridge_true.T) / (NGRID + 1)  # optimal bridge-KL coefficients
bridge_rows = []
for M in [2, 5, 10, 20, 50]:
    # optimal M-term projection onto the bridge eigenbasis of the SAME bridge path
    br_app = (E_br_o[:M].T @ br_coef[:M]).T
    e_br = float(np.mean(np.sqrt(np.mean((br_app - bridge_true) ** 2, axis=1))))
    # naive route: truncate BM first, then force the endpoint to zero
    bm_app = reconstruct(xi, lam_full, E_full_o, M)
    bm_cond = bm_app - t[None, :] * bm_app[:, -1][:, None]
    e_bm = float(np.mean(np.sqrt(np.mean((bm_cond - bridge_true) ** 2, axis=1))))
    bridge_rows.append({"M": M, "bridge_kl": round(e_br, 8), "conditioned_bm_kl": round(e_bm, 8)})

# ---------- Experiment 5: geometric Asian option pricing bias ----------
NPATH_P = 12000
S0, R, SIG = 100.0, 0.05, 0.20
xi_p = np.random.default_rng(SEED + 1).standard_normal((NPATH_P, KFULL))
paths_p = reconstruct(xi_p, lam_full, E_full_o, KFULL)
logS_full = np.log(S0) + (R - 0.5 * SIG ** 2) * t[None, :] + SIG * paths_p
G_full = np.exp(np.mean(logS_full, axis=1))
ref_price = float(np.exp(-R * T_END) * np.mean(np.maximum(G_full - S0, 0.0)))
asian_rows = []
for M in [1, 2, 5, 10, 20, 50, 100]:
    pM = reconstruct(xi_p, lam_full, E_full_o, M)
    logS = np.log(S0) + (R - 0.5 * SIG ** 2) * t[None, :] + SIG * pM
    G = np.exp(np.mean(logS, axis=1))
    price = float(np.exp(-R * T_END) * np.mean(np.maximum(G - S0, 0.0)))
    asian_rows.append({"M": M, "price": round(price, 8),
                       "bias": round(price - ref_price, 8)})

# ---------- figures 2..5 ----------
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
sample = path_full[0]
ax[0].plot(t, sample, color="0.7", lw=1, label="full KL (200 modes)")
for M in [2, 5, 10]:
    ax[0].plot(t, reconstruct(xi[:1], lam_full, E_full_o, M)[0], lw=1.2, label=f"M={M}")
ax[0].set_xlabel("time t")
ax[0].set_ylabel("B(t)")
ax[0].set_title("Truncated path reconstruction")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)
Ms = [r["M"] for r in trunc_rmse]
ax[1].loglog(Ms, [r["rmse"] for r in trunc_rmse], "o-", label="MC empirical")
ax[1].loglog(Ms, [r["theory"] for r in trunc_rmse], "s--", label="tail std theory")
ax[1].loglog(Ms, 0.45 / np.sqrt(np.array(Ms, dtype=float)), ":", color="k", label="0.45/sqrt(M)")
ax[1].set_xlabel("modes M")
ax[1].set_ylabel("path L2 RMSE")
ax[1].set_title("Truncation error ~ 1/sqrt(M)")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_path_reconstruction.png"))
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
names = list(basis_rmse.keys())
ax.bar(names, [basis_rmse[n] for n in names], color=bar_colors[:3])
ax.set_ylabel("path L2 RMSE at M=10")
ax.set_title("KL basis is the optimal M-term basis")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_basis_optimality.png"))
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
Ms_b = [r["M"] for r in bridge_rows]
x = np.arange(len(Ms_b))
w = 0.38
ax.bar(x - w / 2, [r["bridge_kl"] for r in bridge_rows], w, label="bridge KL")
ax.bar(x + w / 2, [r["conditioned_bm_kl"] for r in bridge_rows], w, label="BM KL then condition")
ax.set_xticks(x)
ax.set_xticklabels([str(m) for m in Ms_b])
ax.set_xlabel("modes M")
ax.set_ylabel("L2 RMSE to true bridge")
ax.set_title("Endpoint conditioning halves the tail")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_bridge_conditioning.png"))
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
Ma = [r["M"] for r in asian_rows]
ax[0].plot(Ma, [r["price"] for r in asian_rows], "o-")
ax[0].axhline(ref_price, color="r", ls="--", label=f"full {ref_price:.6f}")
ax[0].set_xlabel("modes M")
ax[0].set_ylabel("Asian call price")
ax[0].set_title("Price bias from truncation")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)
ax[1].semilogy(Ma, [max(abs(r["bias"]), 1e-12) for r in asian_rows], "s-")
ax[1].set_xlabel("modes M")
ax[1].set_ylabel("abs price bias")
ax[1].set_title("Bias decays slowly with M")
ax[1].grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig5_asian_pricing_bias.png"))
plt.close(fig)

results = {
    "slopes": {k: round(v, 6) for k, v in slopes.items()},
    "truncation": trunc_rmse,
    "basis_rmse_M10": basis_rmse,
    "bridge": bridge_rows,
    "asian": {"reference": round(ref_price, 8), "rows": asian_rows},
}
if __name__ == "__main__":
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))
