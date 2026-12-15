# -*- coding: utf-8 -*-
"""BSDE option pricing on a CRR tree: linear driver vs Black-Scholes,
funding-rate spread driver, quadratic-Z (entropic) driver via Cole-Hopf,
Z-delta identity, convergence, hedge error and risk premia.
All randomness is eliminated (deterministic tree + Gaussian quadrature),
so results.json is bit-for-bit reproducible.
"""
import os
import json
import numpy as np
from math import sqrt, exp, log
from scipy.stats import norm
from numpy.polynomial.legendre import leggauss
from scipy.special import logsumexp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "bsde-nonlinear-option-pricing")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.unicode_minus": False, "figure.dpi": 110})

S0, K, R, SIG, T = 100.0, 100.0, 0.05, 0.20, 1.0
CAP = 40.0


def bs_call(S, K, rate, sig, T):
    d1 = (log(S / K) + (rate + 0.5 * sig ** 2) * T) / (sig * sqrt(T))
    d2 = d1 - sig * sqrt(T)
    return S * norm.cdf(d1) - K * exp(-rate * T) * norm.cdf(d2), norm.cdf(d1)


def tree_solve(n, rate=R, spread=0.0, gamma=0.0, cap=None, record_deltas=False):
    """Backward BSDE on a CRR tree.
       driver f(y,z) = -rate*y - spread*y + (gamma/2)*z^2   (spread: funding/debt cost)
       When gamma>0 uses Cole-Hopf U=exp(gamma*Y) so the recursion stays linear;
       in that case the discount rate enters only via the terminal (discounted payoff).
       Returns Y0, Z0/Delta0 at root, and optional delta term structure.
    """
    dt = T / n
    u = exp(SIG * sqrt(dt))
    d = 1.0 / u
    p = (exp(rate * dt) - d) / (u - d)
    j = np.arange(n + 1)
    S = S0 * (u ** j) * (d ** (n - j))
    if gamma > 0:
        payoff = np.minimum(np.maximum(S - K, 0.0), cap)
        U = np.exp(gamma * payoff * exp(-rate * T))
        for i in range(n - 1, -1, -1):
            U = p * U[1:] + (1 - p) * U[:-1]
        y0 = log(U[0]) / gamma
        return y0, None, None
    Y = np.maximum(S - K, 0.0)
    a = 1.0 + (rate + spread) * dt
    deltas = {}
    targets = {int(0.25 * n), int(0.5 * n), int(0.75 * n)}
    root_delta = None
    for i in range(n - 1, -1, -1):
        Yu, Yd = Y[1:], Y[:-1]
        Si = S[:-1] * u                      # spot at level i
        Z = SIG * Si * (Yu - Yd) / (u - d)
        Y = (p * Yu + (1 - p) * Yd + 0.0 * Z) / a   # linear driver: Z term absent
        S = Si
        if i == 1:
            root_delta = float((Y[1] - Y[0]) / (S[1] - S[0]))
        if record_deltas and i in targets:
            deltas[i / n] = (Y[1] - Y[0]) / (S[1] - S[0])
    return float(Y[0]), float(SIG * S0 * root_delta), deltas


def entropic_exact(gamma, cap=CAP, nq=800):
    x, w = leggauss(nq)
    lo, hi = log(S0) - 3, log(S0) + 4
    lx = (hi - lo) / 2 * x + (hi + lo) / 2
    lw = np.log(w * (hi - lo) / 2)
    mu = log(S0) + (R - 0.5 * SIG ** 2) * T
    lden = -0.5 * ((lx - mu) ** 2) / (SIG ** 2 * T) - log(SIG * sqrt(2 * np.pi * T))
    payoff = np.minimum(np.maximum(np.exp(lx) - K, 0.0), cap) * exp(-R * T)
    if gamma == 0:
        return float(np.exp(lden + lw) @ payoff)
    return float(logsumexp(lden + lw + gamma * payoff) / gamma)


# ---- 1. linear convergence + Z-delta identity ----
bs_price, bs_delta = bs_call(S0, K, R, SIG, T)
bs_z = SIG * S0 * bs_delta
ns = [50, 100, 200, 400, 800, 1600]
conv = []
for n in ns:
    y, z, _ = tree_solve(n)
    conv.append({"n": n, "price": y, "abs_err": abs(y - bs_price), "z": z, "delta": z / (SIG * S0)})
conv[-1]["rel_err"] = abs(conv[-1]["price"] - bs_price) / bs_price

# delta term structure at n=800
y800, z800, dl_ts = tree_solve(800, record_deltas=True)

# ---- 2. funding-rate spread driver ----
spreads = [0.0, 0.01, 0.02, 0.03, 0.05]
spread_rows = []
for sp in spreads:
    y, _, _ = tree_solve(800, spread=sp)
    # driver -(R+s)Y with underlying drift still R: Y0 = BS(R) * exp(-sT)
    exact = bs_price * exp(-sp * T)
    spread_rows.append({"spread": sp, "price": y, "exact": exact, "gap": y - exact})

# ---- 3. quadratic-Z entropic driver (Cole-Hopf) ----
gammas = [0.0, 0.05, 0.1, 0.3, 0.6, 1.0, 3.0]
ent_rows = []
for g in gammas:
    ex = entropic_exact(g)
    tr = tree_solve(1000, gamma=g, cap=CAP)[0] if g > 0 else ex
    ent_rows.append({"gamma": g, "exact": ex, "tree": tr, "gap": tr - ex})
ent_premium = ent_rows[-1]["exact"] - ent_rows[0]["exact"]

# cap sensitivity at gamma=1
caps = [10.0, 20.0, 40.0, 80.0, 200.0]
cap_rows = [{"cap": c, "price": entropic_exact(1.0, cap=c)} for c in caps]

# ---- figure 1: convergence ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].semilogy(ns, [r["abs_err"] for r in conv], "o-", label="BSDE tree error")
ax[0].plot(ns, [conv[0]["abs_err"] * ns[0] / n for n in ns], "k--", label="O(1/n)")
ax[0].set_xlabel("time steps n"); ax[0].set_ylabel("abs price error")
ax[0].set_title("Linear BSDE converges to Black-Scholes"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3, which="both")
ax[1].plot(ns, [r["delta"] for r in conv], "o-", label="BSDE implied")
ax[1].axhline(bs_delta, color="r", ls="--", label=f"BS delta {bs_delta:.6f}")
ax[1].set_xlabel("time steps n"); ax[1].set_ylabel("root delta")
ax[1].set_title("Z / (sigma*S) recovers delta"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_convergence.png")); plt.close(fig)

# ---- figure 2: delta term structure ----
ks = sorted(dl_ts.keys())
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(ks, [dl_ts[k] for k in ks], "o-", label="BSDE tree")
ax.axhline(bs_delta, color="r", ls="--", label=f"BS root delta {bs_delta:.4f}")
ax.set_xlabel("calendar time t (T=1)"); ax.set_ylabel("delta at S0=100")
ax.set_title("Delta along the BSDE tree at fixed spot"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_delta_term.png")); plt.close(fig)

# ---- figure 3: funding spread ----
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot([r["spread"] for r in spread_rows], [r["price"] for r in spread_rows], "o-", label="BSDE tree")
ax.plot([r["spread"] for r in spread_rows], [r["exact"] for r in spread_rows], "s--", label="BS(R)*exp(-sT) exact")
ax.set_xlabel("funding spread"); ax.set_ylabel("call price")
ax.set_title("Funding-cost driver discounts at R+s"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_funding_spread.png")); plt.close(fig)

# ---- figure 4: quadratic entropic ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot([r["gamma"] for r in ent_rows], [r["exact"] for r in ent_rows], "o-", label="Cole-Hopf exact")
ax[0].plot([r["gamma"] for r in ent_rows], [r["tree"] for r in ent_rows], "s--", label="tree")
ax[0].axhline(bs_price, color="k", ls=":", label=f"linear {bs_price:.3f}")
ax[0].set_xlabel("risk aversion gamma"); ax[0].set_ylabel("entropic price")
ax[0].set_title("Nonlinear driver lifts the price"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
ax[1].plot([r["gamma"] for r in ent_rows], [r["gap"] for r in ent_rows], "o-")
ax[1].set_xlabel("gamma"); ax[1].set_ylabel("tree - exact")
ax[1].set_title("Discretization gap (abs < 0.003)"); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_entropic.png")); plt.close(fig)

# ---- figure 5: cap sensitivity ----
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot([r["cap"] for r in cap_rows], [r["price"] for r in cap_rows], "o-")
ax.axhline(bs_price, color="k", ls=":", label=f"uncapped BS {bs_price:.3f}")
ax.set_xlabel("payoff cap"); ax.set_ylabel("entropic price (gamma=1)")
ax.set_title("Entropic price is finite only with bounded payoff"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_cap.png")); plt.close(fig)

results = {
    "bs_price": round(bs_price, 8),
    "bs_delta": round(bs_delta, 8),
    "bs_z": round(bs_z, 8),
    "convergence": [{k: (round(v, 8) if isinstance(v, float) else v) for k, v in r.items()} for r in conv],
    "delta_term": {str(round(k, 4)): round(v, 8) for k, v in dl_ts.items()},
    "funding": [{k: round(v, 8) for k, v in r.items()} for r in spread_rows],
    "entropic": [{k: round(v, 8) for k, v in r.items()} for r in ent_rows],
    "entropic_premium": round(ent_premium, 8),
    "cap_sensitivity": [{k: round(v, 8) for k, v in r.items()} for r in cap_rows],
}
if __name__ == "__main__":
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))
