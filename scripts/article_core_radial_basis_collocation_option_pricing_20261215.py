# -*- coding: utf-8 -*-
"""Meshfree Gaussian RBF collocation for the Black-Scholes PDE in log-price.

Polynomial-augmented RBF differentiation matrices (degree 2) reproduce
1, x, x^2 exactly. Experiments:
  (1) spectral convergence for a smooth quadratic payoff;
  (2) shape-parameter scan: flat basis -> ill-conditioning, steep basis -> local bias;
  (3) algebraic convergence for a kinked call payoff;
  (4) spatial error profile showing the kink at x=0;
  (5) time-step and domain-truncation sensitivity.
All numbers are deterministic; no random sampling is used.
"""
import os
import json
import warnings
from math import log, sqrt, exp

import numpy as np
from scipy.linalg import solve
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import LinAlgWarning

warnings.filterwarnings("ignore", category=LinAlgWarning)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "radial-basis-collocation-option-pricing")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.unicode_minus": False, "figure.dpi": 115})

S0, K, SIG, T, R = 100.0, 100.0, 0.20, 1.0, 0.0
DRIFT = R - 0.5 * SIG ** 2
NT = 400
C_SHAPE = 0.30


def bs_call(S, tau):
    if tau <= 0:
        return max(S - K, 0.0)
    d1 = (log(S / K) + 0.5 * SIG ** 2 * tau) / (SIG * sqrt(tau))
    d2 = d1 - SIG * sqrt(tau)
    return S * norm.cdf(d1) - K * exp(-R * tau) * norm.cdf(d2)


def smooth_price(S, tau):
    """Closed-form expectation of the smooth payoff (S_T-K)^2 / K."""
    return (S * S * exp(SIG ** 2 * tau) - 2.0 * K * S + K * K) / K


def rbf_ops(x, eps, degree=2):
    n = len(x)
    d = x[:, None] - x[None, :]
    A = np.exp(-(eps * d) ** 2)
    D1 = -2.0 * eps ** 2 * d * A
    D2 = (4.0 * eps ** 4 * d ** 2 - 2.0 * eps ** 2) * A
    P = np.vstack([x ** k for k in range(degree + 1)]).T
    block = np.block([[A, P], [P.T, np.zeros((degree + 1, degree + 1))]])
    rhs = np.vstack([np.eye(n), np.zeros((degree + 1, n))])
    C = solve(block, rhs, assume_a="sym")
    cb, cp = C[:n, :n], C[n:, :n]
    p1 = np.vstack([k * x ** (k - 1) if k > 0 else np.zeros(n)
                    for k in range(degree + 1)]).T
    p2 = np.vstack([k * (k - 1) * x ** (k - 2) if k > 1 else np.zeros(n)
                    for k in range(degree + 1)]).T
    return D1 @ cb + p1 @ cp, D2 @ cb + p2 @ cp, np.linalg.cond(A)


def solve_pde(n, c_shape=C_SHAPE, nt=NT, L=1.0, payoff="call"):
    x = np.linspace(-L, L, n)
    h = x[1] - x[0]
    eps = c_shape / h
    S = K * np.exp(x)
    m1, m2, cond = rbf_ops(x, eps)
    generator = DRIFT * m1 + 0.5 * SIG ** 2 * m2 - R * np.eye(n)
    dt = T / nt
    ident = np.eye(n)
    mat = ident - 0.5 * dt * generator
    prop = ident + 0.5 * dt * generator
    v = np.maximum(S - K, 0.0) if payoff == "call" else (S - K) ** 2 / K
    for step in range(nt):
        tau = (step + 1) * dt
        rhs = prop @ v
        if payoff == "call":
            b_lo, b_hi = bs_call(K * exp(-L), tau), bs_call(K * exp(L), tau)
        else:
            b_lo, b_hi = smooth_price(K * exp(-L), tau), smooth_price(K * exp(L), tau)
        mat[0, :] = 0.0
        mat[0, 0] = 1.0
        rhs[0] = b_lo
        mat[-1, :] = 0.0
        mat[-1, -1] = 1.0
        rhs[-1] = b_hi
        v = solve(mat, rhs, assume_a="gen")
    return x, S, v, m1, m2, eps, cond


def price_at(n, c_shape, nt=NT, L=1.0, payoff="call"):
    x, S, v, _, _, eps, cond = solve_pde(n, c_shape, nt, L, payoff)
    mid = n // 2
    ref = bs_call(S0, T) if payoff == "call" else smooth_price(S0, T)
    return v[mid], ref, cond, eps


def main():
    ns = [15, 21, 27, 33, 39]
    smooth_conv = []
    for n in ns:
        val, ref, cond, eps = price_at(n, C_SHAPE, payoff="smooth")
        smooth_conv.append([n, eps, abs(val - ref), cond])
    fig, ax1 = plt.subplots(figsize=(6.4, 3.8))
    ax1.semilogy([r[0] for r in smooth_conv], [r[2] for r in smooth_conv],
                 "o-", color="#1565c0", label="smooth payoff error")
    ax1.set_xlabel("number of RBF centers N")
    ax1.set_yscale("log")
    ax1.set_ylabel("absolute price error (log scale)")
    ax2 = ax1.twinx()
    ax2.semilogy([r[0] for r in smooth_conv], [r[3] for r in smooth_conv],
                 "s--", color="#c62828", label="cond(A)")
    ax2.set_ylabel("condition number of RBF matrix")
    ax1.set_title("Spectral convergence and growing ill-conditioning")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_smooth_convergence.png"))
    plt.close(fig)

    shape_scan = []
    n0 = 33
    for c in [0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00]:
        val, ref, cond, eps = price_at(n0, c, payoff="smooth")
        shape_scan.append([c, eps, abs(val - ref), cond])
    fig, ax1 = plt.subplots(figsize=(6.4, 3.8))
    ax1.semilogy([r[0] for r in shape_scan], [r[2] for r in shape_scan],
                 "o-", color="#1565c0")
    ax1.set_xlabel("shape ratio c = epsilon / h")
    ax1.set_ylabel("absolute price error (log scale)")
    ax1.set_yscale("log")
    ax2 = ax1.twinx()
    ax2.semilogy([r[0] for r in shape_scan], [r[3] for r in shape_scan],
                 "s--", color="#c62828")
    ax2.set_ylabel("condition number")
    ax2.set_yscale("log")
    ax1.set_title("Shape parameter trade-off at N=33")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_shape_parameter.png"))
    plt.close(fig)

    kink_conv = []
    for n in ns:
        val, ref, cond, eps = price_at(n, C_SHAPE, payoff="call")
        kink_conv.append([n, val, abs(val - ref)])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.loglog([r[0] for r in smooth_conv], [r[2] for r in smooth_conv],
              "o-", color="#1565c0", label="smooth quadratic")
    ax.loglog([r[0] for r in kink_conv], [r[2] for r in kink_conv],
              "s-", color="#ef6c00", label="kinked call")
    ax.set_xlabel("number of RBF centers N")
    ax.set_ylabel("absolute price error at S=K")
    ax.set_title("Smooth payoff converges spectrally, kink only algebraically")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_smooth_vs_kink.png"))
    plt.close(fig)

    x, S, v, m1, m2, eps, cond = solve_pde(n0, C_SHAPE, payoff="call")
    exact = np.array([bs_call(s, T) for s in S])
    err = np.abs(v - exact)
    mid = n0 // 2
    fig, ax1 = plt.subplots(figsize=(6.4, 3.8))
    ax1.plot(x, v, "o-", ms=3, color="#1565c0", label="RBF collocation")
    ax1.plot(x, exact, "-", color="#424242", label="Black-Scholes")
    ax1.set_xlabel("log-price x = ln(S/K)")
    ax1.set_ylabel("option value")
    ax2 = ax1.twinx()
    ax2.semilogy(x, err + 1e-16, "^--", ms=3, color="#c62828")
    ax2.set_ylabel("absolute error (log scale)")
    ax1.set_title("Error concentrates around the kink at x=0")
    ax1.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_error_profile.png"))
    plt.close(fig)

    timestep_scan = []
    for nt in [50, 100, 200, 400, 800]:
        val, ref, _, _ = price_at(n0, C_SHAPE, nt=nt, payoff="call")
        timestep_scan.append([nt, abs(val - ref)])
    domain_scan = []
    for L in [0.5, 0.7, 1.0, 1.3, 1.6]:
        val, ref, _, _ = price_at(n0, C_SHAPE, nt=NT, L=L, payoff="call")
        domain_scan.append([L, val, abs(val - ref)])
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
    axes[0].loglog([r[0] for r in timestep_scan], [r[1] for r in timestep_scan],
                   "o-", color="#1565c0")
    axes[0].set_xlabel("Crank-Nicolson time steps")
    axes[0].set_ylabel("price error")
    axes[0].set_title("Time discretization")
    axes[1].plot([r[0] for r in domain_scan], [r[2] for r in domain_scan],
                 "s-", color="#6a1b9a")
    axes[1].set_xlabel("log-price domain half width L")
    axes[1].set_ylabel("price error")
    axes[1].set_title("Domain truncation")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_sensitivity.png"))
    plt.close(fig)

    delta = m1 @ v
    gamma = m2 @ v
    results = {
        "smooth_payoff_reference": smooth_price(S0, T),
        "call_reference": bs_call(S0, T),
        "smooth_convergence": [[int(a), float(b), float(c), float(d)]
                               for a, b, c, d in smooth_conv],
        "shape_scan": [[float(a), float(b), float(c), float(d)]
                       for a, b, c, d in shape_scan],
        "kink_convergence": [[int(a), float(b), float(c)] for a, b, c in kink_conv],
        "error_profile": {
            "max_error": float(err.max()),
            "error_at_kink": float(err[mid]),
            "error_at_x_minus_half": float(err[np.argmin(abs(x + 0.5))]),
            "error_at_x_plus_half": float(err[np.argmin(abs(x - 0.5))]),
        },
        "greeks_at_kink": {
            "delta_rbf": float(delta[mid] / S[mid]),
            "gamma_rbf": float((gamma[mid] - delta[mid]) / S[mid] ** 2),
        },
        "timestep_scan": [[int(a), float(b)] for a, b in timestep_scan],
        "domain_scan": [[float(a), float(b), float(c)] for a, b, c in domain_scan],
        "n_centers": n0,
        "shape_ratio": C_SHAPE,
        "epsilon": float(eps),
        "condition_number": float(cond),
    }
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, sort_keys=True))


if __name__ == "__main__":
    main()
