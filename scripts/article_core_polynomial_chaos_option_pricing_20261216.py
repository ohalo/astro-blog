# -*- coding: utf-8 -*-
"""Generalized polynomial chaos (Hermite) option pricing experiment."""
import json
import math
import os

import numpy as np
from numpy.polynomial import hermite_e as HE
from numpy.polynomial.hermite import hermgauss
from scipy.integrate import quad
from scipy.stats import norm, t as tdist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "public", "images", "polynomial-chaos-option-pricing")
os.makedirs(IMG, exist_ok=True)

S0, K, R, SIG, T = 100.0, 100.0, 0.05, 0.20, 1.0
A = SIG * math.sqrt(T)
MU = (R - 0.5 * SIG * SIG) * T
DISCOUNT = math.exp(-R * T)


def call_from_z(z):
    return np.maximum(S0 * np.exp(MU + A * np.asarray(z)) - K, 0.0)


def gh_nodes(m):
    x, w = hermgauss(m)
    return math.sqrt(2.0) * x, w / math.sqrt(math.pi)


def gpc_coeffs(gfun, p, m):
    z, w = gh_nodes(m)
    v = HE.hermevander(z, p)
    f = np.array([math.sqrt(float(math.factorial(n))) for n in range(p + 1)])
    psi = v / f
    gz = np.asarray(gfun(z), dtype=float)
    return (w[:, None] * gz[:, None] * psi).sum(axis=0)


def bs_call(sig):
    d1 = (math.log(S0 / K) + (R + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    d2 = d1 - sig * math.sqrt(T)
    return S0 * norm.cdf(d1) - K * math.exp(-R * T) * norm.cdf(d2)


def implied_vol(target):
    lo, hi = 1e-4, 3.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if bs_call(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def t_price(nu):
    scale = math.sqrt((nu - 2.0) / nu)

    def integrand(w):
        return float(call_from_z(scale * w)) * tdist.pdf(w, nu)

    val, _ = quad(integrand, -60.0, 60.0, limit=600)
    return DISCOUNT * val


def main():
    res = {}
    pmax, mgh = 16, 240

    # Experiment 1: Hermite coefficient decay (smooth vs kinked payoff)
    c_smooth = gpc_coeffs(lambda z: np.exp(A * np.asarray(z)), pmax, mgh)
    c_call = gpc_coeffs(call_from_z, pmax, mgh)
    ns = np.arange(pmax + 1)
    c_analytic = np.exp(0.5 * A * A) * np.power(A, ns) / np.array(
        [math.sqrt(float(math.factorial(n))) for n in ns]
    )
    res["coeff_smooth_n0"] = float(c_smooth[0])
    res["coeff_smooth_n15"] = float(c_smooth[15])
    res["coeff_call_n1"] = float(c_call[1])
    res["coeff_call_n15"] = float(c_call[15])
    res["smooth_gh_max_abs_err"] = float(np.max(np.abs(c_smooth - c_analytic)))

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(ns, np.log10(np.abs(c_smooth)), "o-", color="#c0392b", label="smooth exp(aZ)")
    ax.plot(ns, np.log10(np.abs(c_call)), "s-", color="#2980b9", label="kinked call")
    ax.set_xlabel("Hermite order n")
    ax.set_ylabel("log10 |c_n|")
    ax.set_title("gPC coefficient decay: spectral vs algebraic")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig1_coefficient_decay.png"), dpi=130)
    plt.close(fig)

    # Experiment 2: Parseval tail (L2 reconstruction error) vs truncation order
    tail_smooth = []
    tail_call = []
    ps = np.arange(0, 13)
    for p in ps:
        tail_smooth.append(math.sqrt(float(np.sum(c_smooth[p + 1:] ** 2))))
        tail_call.append(math.sqrt(float(np.sum(c_call[p + 1:] ** 2))))
    res["tail_l2_p1_smooth"] = tail_smooth[1]
    res["tail_l2_p8_smooth"] = tail_smooth[8]
    res["tail_l2_p1_call"] = tail_call[1]
    res["tail_l2_p8_call"] = tail_call[8]
    res["price_gpc"] = float(DISCOUNT * c_call[0])
    res["price_bs"] = float(bs_call(SIG))
    res["price_gpc_bs_abs_err"] = abs(float(DISCOUNT * c_call[0]) - float(bs_call(SIG)))

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.semilogy(ps, tail_smooth, "o-", color="#c0392b", label="smooth (spectral)")
    ax.semilogy(ps, tail_call, "s-", color="#2980b9", label="call (algebraic)")
    ax.set_xlabel("truncation order p")
    ax.set_ylabel("L2 tail sqrt(sum_{n>p} c_n^2)")
    ax.set_title("Reconstruction error by truncation order")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig2_truncation_error.png"), dpi=130)
    plt.close(fig)

    # Experiment 3: distribution mismatch - Gaussian gPC vs true t-innovations
    nus = [3, 4, 5, 7, 10, 30]
    p_gauss = float(bs_call(SIG))
    p_ts = [t_price(nu) for nu in nus]
    iv_ts = [implied_vol(p) for p in p_ts]
    res["price_gaussian"] = p_gauss
    res["price_t_nu5"] = float(p_ts[2])
    res["bias_nu5"] = float(p_gauss - p_ts[2])
    res["iv_bias_nu5_bp"] = float((SIG - iv_ts[2]) * 10000.0)
    res["bias_nu30"] = float(p_gauss - p_ts[5])

    fig, ax1 = plt.subplots(figsize=(7.2, 4.4))
    ax1.plot(nus, p_ts, "s-", color="#2980b9", label="true t-innovation price")
    ax1.axhline(p_gauss, color="#c0392b", ls="--", label="Gaussian gPC price")
    ax1.set_xlabel("Student-t degrees of freedom nu")
    ax1.set_ylabel("option price")
    ax1.set_title("Distribution mismatch: Gaussian gPC under fat tails")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig3_fat_tail_mismatch.png"), dpi=130)
    plt.close(fig)

    # Experiment 4: Sobol first-order index (single input) vs log-return scale a
    av = [0.05, 0.1, 0.2, 0.4, 0.8]
    s1_smooth, s1_call = [], []
    for aa in av:
        cs = gpc_coeffs(lambda z: np.exp(aa * np.asarray(z)), 20, 300)
        cc = gpc_coeffs(lambda z: np.maximum(S0 * np.exp(MU + aa * np.asarray(z)) - K, 0.0), 20, 300)
        s1_smooth.append(float(cs[1] ** 2 / np.sum(cs[1:] ** 2)))
        s1_call.append(float(cc[1] ** 2 / np.sum(cc[1:] ** 2)))
    res["sobol_smooth_a02"] = s1_smooth[2]
    res["sobol_call_a02"] = s1_call[2]
    res["sobol_call_a08"] = s1_call[4]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(av, s1_smooth, "o-", color="#c0392b", label="smooth exp(aZ)")
    ax.plot(av, s1_call, "s-", color="#2980b9", label="kinked call")
    ax.set_xlabel("log-return scale a = sigma*sqrt(T)")
    ax.set_ylabel("Sobol first-order index S1")
    ax.set_title("Variance share on the linear chaos mode")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig4_sobol_index.png"), dpi=130)
    plt.close(fig)

    # Experiment 5: payoff reconstruction near the kink (Gibbs-like oscillation)
    zgrid = np.linspace(-2.0, 2.0, 500)
    true_pay = call_from_z(zgrid) * DISCOUNT
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(zgrid, true_pay, color="black", lw=2.0, label="true discounted call")
    colors = ["#27ae60", "#f39c12", "#8e44ad"]
    zk = (math.log(K / S0) - MU) / A
    for j, p in enumerate([1, 3, 8]):
        v = HE.hermevander(zgrid, p)
        f = np.array([math.sqrt(float(math.factorial(n))) for n in range(p + 1)])
        recon = (v / f) @ c_call[: p + 1] * DISCOUNT
        ax.plot(zgrid, recon, color=colors[j], ls="--", label="reconstruct p=%d" % p)
    ax.axvline(zk, color="grey", ls=":", label="kink z*")
    ax.set_xlabel("standard normal shock z")
    ax.set_ylabel("discounted payoff")
    ax.set_title("Payoff reconstruction near the kink")
    ax.set_ylim(-0.05 * S0, 0.45 * S0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig5_payoff_reconstruction.png"), dpi=130)
    plt.close(fig)

    with open(os.path.join(IMG, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
