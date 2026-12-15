# -*- coding: utf-8 -*-
"""Chebyshev collocation for the transformed Black-Scholes PDE.

Compares global single-domain spectral convergence (kinked call payoff) against
an analytic smooth payoff and a two-domain C1 split at the strike kink, then
examines greeks, time-stepping and payoff-smoothing sensitivity.
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "chebyshev-collocation-option-pricing")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.unicode_minus": False, "figure.dpi": 110})

R = 0.05
SIGMA = 0.20
T = 1.0
K = 100.0
KAPPA = 2.0 * R / SIGMA ** 2          # 2r/sigma^2 = 2.5
TAU_MAX = 0.5 * SIGMA ** 2 * T        # 0.02
XL, XR = -1.2, 1.2
NT = 400
DT = TAU_MAX / NT


def cheb(N):
    """Trefethen cheb.m: nodes descending 1..-1 and first-derivative matrix."""
    y = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.concatenate([[2.0], np.ones(N - 1), [2.0]]) * (-1.0) ** np.arange(N + 1)
    dX = y[:, None] - y[None, :]
    D = np.outer(c, 1.0 / c) / (dX + np.eye(N + 1))
    D -= np.diag(D.sum(axis=1))
    return y, D


def build_ops(N, a, b):
    """Return nodes x and differentiation matrices Dx, Dxx on [a,b]."""
    y, D = cheb(N)
    x = 0.5 * (b - a) * y + 0.5 * (a + b)
    scale = 2.0 / (b - a)
    Dx = scale * D
    Dxx = scale ** 2 * (D @ D)
    return x, Dx, Dxx


def bs_call(x):
    S = K * np.exp(x)
    d1 = (np.log(S / K) + (R + 0.5 * SIGMA ** 2) * T) / (SIGMA * np.sqrt(T))
    d2 = d1 - SIGMA * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-R * T) * norm.cdf(d2)


def payoff_call(x):
    return K * np.maximum(np.exp(x) - 1.0, 0.0)


def payoff_smooth(x, alpha=1.5):
    return K * np.exp(alpha * x)


def solve_single(N, kind):
    """Global collocation, interior unknowns, CN time stepping."""
    x, Dx, Dxx = build_ops(N, XL, XR)
    L = Dxx + (KAPPA - 1.0) * Dx - KAPPA * np.eye(N + 1)
    idx = np.arange(1, N)
    M = L[np.ix_(idx, idx)]
    GL = L[idx, N]     # coefficient for left boundary u[N] (x=XL)
    GR = L[idx, 0]     # coefficient for right boundary u[0] (x=XR)

    if kind == "call":
        u0 = payoff_call(x)
        bcL = lambda t: 0.0
        bcR = lambda t: K * (np.exp(XR) - np.exp(-KAPPA * t))
    else:
        alpha = 1.5
        lam = alpha ** 2 + (KAPPA - 1.0) * alpha - KAPPA
        u0 = payoff_smooth(x, alpha)
        bcL = lambda t: K * np.exp(alpha * XL + lam * t)
        bcR = lambda t: K * np.exp(alpha * XR + lam * t)

    z = u0[idx].copy()
    A = np.eye(N - 1) - 0.5 * DT * M
    B = np.eye(N - 1) + 0.5 * DT * M
    Ainv = np.linalg.inv(A)
    for n in range(NT):
        t0, t1 = n * DT, (n + 1) * DT
        g = GL * bcL(t0) + GR * bcR(t0)
        gp = GL * bcL(t1) + GR * bcR(t1)
        z = Ainv @ (B @ z + 0.5 * DT * (g + gp))
    u = np.zeros(N + 1)
    u[idx] = z
    u[N] = bcL(TAU_MAX)
    u[0] = bcR(TAU_MAX)
    return x, u


def solve_two_domain(N, kind="call"):
    """Split at x=0, C1 fit at interface, shared interface unknown."""
    xa, Dxa, Dxxa = build_ops(N, XL, 0.0)
    xb, Dxb, Dxxb = build_ops(N, 0.0, XR)
    La = Dxxa + (KAPPA - 1.0) * Dxa - KAPPA * np.eye(N + 1)
    Lb = Dxxb + (KAPPA - 1.0) * Dxb - KAPPA * np.eye(N + 1)
    ia = np.arange(1, N)
    ib = np.arange(1, N)
    n_int = N - 1
    M = np.zeros((2 * n_int + 1, 2 * n_int + 1))
    M[np.ix_(np.arange(n_int), np.arange(n_int))] = La[np.ix_(ia, ia)]
    M[np.ix_(np.arange(n_int, 2 * n_int), np.arange(n_int, 2 * n_int))] = Lb[np.ix_(ib, ib)]
    M[:n_int, -1] = La[ia, 0]
    M[n_int:2 * n_int, -1] = Lb[ib, N]
    # interface derivative continuity row
    M[-1, :n_int] = Dxa[0, ia]
    M[-1, n_int:2 * n_int] = -Dxb[N, ib]
    M[-1, -1] = Dxa[0, 0] - Dxb[N, N]

    def bcL(t):
        return 0.0

    def bcR(t):
        return K * (np.exp(XR) - np.exp(-KAPPA * t))

    ga = La[ia, N]      # times bcL
    gb = Lb[ib, 0]      # times bcR
    fa = Dxa[0, N]      # interface forcing from bcL
    fb = -Dxb[N, 0]     # interface forcing from bcR

    u0a = payoff_call(xa)
    u0b = payoff_call(xb)
    z = np.concatenate([u0a[ia], u0b[ib], [0.0]])
    # The last row is an algebraic C1 constraint, not an ODE: enforce it at the
    # new time level instead of applying the CN trapezoidal rule to it.
    A = np.eye(2 * n_int + 1) - 0.5 * DT * M
    B = np.eye(2 * n_int + 1) + 0.5 * DT * M
    A[-1, :] = M[-1, :]
    B[-1, :] = 0.0
    Ainv = np.linalg.inv(A)

    def forcing(t):
        g = np.zeros(2 * n_int + 1)
        g[:n_int] = ga * bcL(t)
        g[n_int:2 * n_int] = gb * bcR(t)
        g[-1] = fa * bcL(t) + fb * bcR(t)
        return g

    for n in range(NT):
        g0, g1 = forcing(n * DT), forcing((n + 1) * DT)
        h = 0.5 * DT * (g0 + g1)
        h[-1] = -g1[-1]
        z = Ainv @ (B @ z + h)
    ua = np.zeros(N + 1)
    ua[ia] = z[:n_int]
    ua[N] = bcL(TAU_MAX)
    ua[0] = z[-1]
    ub = np.zeros(N + 1)
    ub[ib] = z[n_int:2 * n_int]
    ub[0] = bcR(TAU_MAX)
    ub[N] = z[-1]
    return xa, ua, xb, ub


# ---- Experiment 1: convergence of global collocation for kinked vs smooth ----
Ns = [8, 12, 16, 20, 24, 32, 40, 48, 64]
exact_atm = bs_call(0.0)
conv_call, conv_smooth = [], []
for N in Ns:
    x, u = solve_single(N, "call")
    j0 = int(np.argmin(np.abs(x)))
    conv_call.append({"N": N, "price": float(u[j0]),
                      "abs_error": float(abs(u[j0] - exact_atm))})
    xs, us = solve_single(N, "smooth")
    js = int(np.argmin(np.abs(xs)))
    alpha = 1.5
    lam = alpha ** 2 + (KAPPA - 1.0) * alpha - KAPPA
    exact_smooth = K * np.exp(lam * TAU_MAX)
    conv_smooth.append({"N": N, "price": float(us[js]),
                        "abs_error": float(abs(us[js] - exact_smooth))})

# ---- Experiment 2: two-domain split at the kink ----
Ns2 = [8, 12, 16, 20, 24, 32, 40, 48, 64]
conv_split = []
for N in Ns2:
    xa, ua, xb, ub = solve_two_domain(N)
    conv_split.append({"N": N, "price": float(ua[0]),
                       "abs_error": float(abs(ua[0] - exact_atm))})

# ---- Experiment 3: delta / gamma from collocation vs analytic ----
N = 40
x, u = solve_single(N, "call")
_, DxN, DxxN = build_ops(N, XL, XR)
delta_num = DxN @ u / K
gamma_num = (DxxN @ u - DxN @ u) / (K ** 2)
d1 = (R + 0.5 * SIGMA ** 2) / SIGMA
d2 = d1 - SIGMA * np.sqrt(T)
delta_exact = norm.cdf(d1)
gamma_exact = norm.pdf(d1) / (K * SIGMA * np.sqrt(T))
j0 = int(np.argmin(np.abs(x)))
delta_atm, gamma_atm = float(delta_num[j0]), float(gamma_num[j0])

# ---- Experiment 3b: two-domain plateau is time-step limited ----
old_nt, old_dt = NT, DT
split_time_error = []
for nt in [100, 200, 400, 800, 1600]:
    globals()["NT"], globals()["DT"] = nt, TAU_MAX / nt
    xx, uu, _, _ = solve_two_domain(32)
    split_time_error.append({"nt": nt,
                             "error": round(float(abs(uu[0] - exact_atm)), 10)})
globals()["NT"], globals()["DT"] = old_nt, old_dt

# ---- Experiment 4: time-stepping CN vs backward Euler ----
NTs = [25, 50, 100, 200, 400, 800]
time_conv = []
for nt in NTs:
    old_nt, old_dt = NT, DT
    globals()["NT"] = nt
    globals()["DT"] = TAU_MAX / nt
    xx, uu = solve_single(40, "call")
    globals()["NT"] = old_nt
    globals()["DT"] = old_dt
    jj = int(np.argmin(np.abs(xx)))
    time_conv.append({"nt": nt, "price": float(uu[jj]),
                      "abs_error": float(abs(uu[jj] - exact_atm))})

# ---- Experiment 5: payoff smoothing width epsilon ----
from scipy.stats import qmc

def smoothed_payoff_price(eps, n=2 ** 20, batch=2 ** 18):
    """Sobol reference for the softplus-smoothed payoff itself (not vanilla)."""
    if eps == 0.0:
        return bs_call(0.0)
    engine = qmc.Sobol(d=1, scramble=True, seed=20261215)
    total, cnt = 0.0, 0
    while cnt < n:
        z = norm.ppf(np.clip(engine.random(batch)[:, 0], 1e-12, 1 - 1e-12))
        xT = (R - 0.5 * SIGMA ** 2) * T + SIGMA * np.sqrt(T) * z
        vals = np.exp(-R * T) * eps * K * np.logaddexp(0.0, (np.exp(xT) - 1.0) / eps)
        total += vals.sum()
        cnt += batch
    return float(total / cnt)

eps_values = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20]
smoothing = []
for eps in eps_values:
    if eps == 0.0:
        price = float(u[j0])
    else:
        # softplus smoothed call: eps*K*log(1+exp((e^x-1)/eps))
        Nf = 48
        xf, Dxf, Dxxf = build_ops(Nf, XL, XR)
        Lf = Dxxf + (KAPPA - 1.0) * Dxf - KAPPA * np.eye(Nf + 1)
        idx = np.arange(1, Nf)
        Mf = Lf[np.ix_(idx, idx)]
        GLf, GRf = Lf[idx, Nf], Lf[idx, 0]
        zz = np.zeros(Nf + 1)
        arg = (np.exp(xf) - 1.0) / eps
        zz = eps * K * np.logaddexp(0.0, arg)
        z = zz[idx].copy()
        Af = np.eye(Nf - 1) - 0.5 * DT * Mf
        Bf = np.eye(Nf - 1) + 0.5 * DT * Mf
        Ainv = np.linalg.inv(Af)
        bcRf = lambda t: K * (np.exp(XR) - np.exp(-KAPPA * t)) + eps * np.exp(-np.abs(np.exp(XR) - 1.0) / eps) * K
        for n in range(NT):
            g0 = GLf * 0.0 + GRf * bcRf(n * DT)
            g1 = GLf * 0.0 + GRf * bcRf((n + 1) * DT)
            z = Ainv @ (Bf @ z + 0.5 * DT * (g0 + g1))
        uu = np.zeros(Nf + 1)
        uu[idx] = z
        price = float(uu[int(np.argmin(np.abs(xf)))])
    ref = smoothed_payoff_price(eps) if eps > 0 else exact_atm
    smoothing.append({"eps": eps, "price": price, "reference": round(ref, 8),
                      "abs_error": float(abs(price - ref))})

# ---- Figures ----
y12, D12 = cheb(12)
y32, D32 = cheb(32)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(y12, np.zeros_like(y12), "o", label="N=12")
ax[0].plot(y32, np.zeros_like(y32) + 0.1, ".", label="N=32", alpha=0.7)
ax[0].set_title("Chebyshev-Lobatto nodes on [-1,1]")
ax[0].legend()
xxplot = np.linspace(-1.2, 1.2, 400)
ax[1].plot(xxplot, payoff_call(xxplot), label="vanilla call (kink)")
ax[1].plot(xxplot, payoff_smooth(xxplot), "--", label="smooth e^(1.5x)")
ax[1].set_title("Payoffs in log-price x")
ax[1].legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_nodes_payoffs.png"))
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 5))
ax.semilogy([d["N"] for d in conv_call], [max(d["abs_error"], 1e-15) for d in conv_call], "o-", label="global, kinked call")
ax.semilogy([d["N"] for d in conv_smooth], [max(d["abs_error"], 1e-15) for d in conv_smooth], "s--", label="global, smooth payoff")
ax.semilogy([d["N"] for d in conv_split], [max(d["abs_error"], 1e-15) for d in conv_split], "^-", label="two-domain C1 split")
ax.set_xlabel("N (nodes per domain)")
ax.set_ylabel("ATM price absolute error")
ax.set_title("Spectral convergence: kink destroys it, split restores it")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_convergence.png"))
plt.close(fig)

xa, ua, xb, ub = solve_two_domain(40)
fig, ax = plt.subplots(figsize=(7, 4.5))
xp = np.linspace(XL, XR, 400)
ax.plot(xp, bs_call(xp) / K, label="analytic BS")
ax.plot(xa, ua / K, "o-", ms=4, label="left domain")
ax.plot(xb, ub / K, "s-", ms=4, label="right domain")
ax.axvline(0, color="k", ls=":", alpha=0.5)
ax.set_xlabel("x = ln(S/K)")
ax.set_ylabel("call price / K")
ax.set_title("Two-domain collocation vs analytic (N=40 each)")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_two_domain.png"))
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
i0 = int(np.argmin(np.abs(x)))
lo, hi = max(0, i0 - 6), min(len(x), i0 + 7)
ax[0].plot(x[lo:hi], delta_num[lo:hi], "o-", label="collocation")
ax[0].axhline(delta_exact, color="r", ls="--", label=f"BS {delta_exact:.6f}")
ax[0].set_title(f"Delta near ATM (num {delta_atm:.6f})")
ax[0].legend()
ax[1].plot(x[lo:hi], gamma_num[lo:hi], "o-", label="collocation")
ax[1].axhline(gamma_exact, color="r", ls="--", label=f"BS {gamma_exact:.6f}")
ax[1].set_title(f"Gamma near ATM (num {gamma_atm:.6f})")
ax[1].legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_greeks.png"))
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].semilogy([r["nt"] for r in time_conv], [max(r["abs_error"], 1e-15) for r in time_conv], "o-")
ax[0].set_xlabel("time steps Nt")
ax[0].set_ylabel("ATM price error")
ax[0].set_title("CN time-stepping convergence")
ax[1].semilogy([r["eps"] + 1e-4 for r in smoothing], [max(r["abs_error"], 1e-15) for r in smoothing], "o-")
ax[1].set_xlabel("smoothing width eps")
ax[1].set_ylabel("ATM price error")
ax[1].set_title("Payoff smoothing bias vs spectral gain")
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig5_time_smoothing.png"))
plt.close(fig)

results = {
    "bs_price_atm": round(exact_atm, 8),
    "kappa": round(KAPPA, 6),
    "tau_max": round(TAU_MAX, 8),
    "global_kink_errors": [{"N": d["N"], "error": round(d["abs_error"], 10)} for d in conv_call],
    "global_smooth_errors": [{"N": d["N"], "error": round(d["abs_error"], 10)} for d in conv_smooth],
    "two_domain_errors": [{"N": d["N"], "error": round(d["abs_error"], 10)} for d in conv_split],
    "split_time_error": split_time_error,
    "delta_exact": round(float(delta_exact), 8),
    "delta_collocation": round(delta_atm, 8),
    "gamma_exact": round(float(gamma_exact), 8),
    "gamma_collocation": round(gamma_atm, 8),
    "time_convergence": [{"nt": r["nt"], "error": round(r["abs_error"], 10)} for r in time_conv],
    "smoothing": [{"eps": r["eps"], "reference": r["reference"], "error": round(r["abs_error"], 10)} for r in smoothing],
}
if __name__ == "__main__":
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))
