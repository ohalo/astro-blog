# -*- coding: utf-8 -*-
"""One-factor Gaussian copula & CDO tranche pricing - five deterministic experiments.

Only numpy + scipy are used. All seeds fixed, no wall-clock fields in results.json.
  exp1: conditional default probability & loss distribution vs correlation;
  exp2: analytic (Gaussian quadrature) tranche expected loss vs Monte Carlo;
  exp3: base correlation skew - one rho cannot price all detaches;
  exp4: term structure of correlation across maturities;
  exp5: imperfect recovery / heterogeneous PD and the equity tranche leverage.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, beta as beta_dist

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "gaussian-copula-cdo-tranche")
os.makedirs(_OUT, exist_ok=True)
SEED = 20261218

# Gauss-Hermite nodes for E over the systematic factor M ~ N(0,1)
_NQ = 96
_xq, _wq = np.polynomial.hermite.hermgauss(_NQ)
_MQ = np.sqrt(2) * _xq
_WQ = _wq / np.sqrt(np.pi)


def cond_pd(F, rho, M):
    """P(default by horizon | systematic factor M)."""
    z = (norm.ppf(F) - np.sqrt(rho) * M) / np.sqrt(1 - rho)
    return np.clip(norm.cdf(z), 1e-9, 1 - 1e-9)


def tranche_loss_fraction(L, a, b):
    """Fraction of the [a,b] tranche notional that is wiped out."""
    return np.clip((L - a) / (b - a), 0.0, 1.0)


def expected_tranche_loss_quad(F, rho, R, a, b, N=125):
    """Exact E[tranche loss] by Gauss-Hermite over M + binomial over defaults."""
    q = cond_pd(F, rho, _MQ)
    q = np.clip(q, 0.0, 1.0)
    k = np.arange(N + 1)
    L = (1 - R) * k / N
    tl = tranche_loss_fraction(L, a, b)
    # E_M[ sum_k binomial(k|N,q(M)) * tl(k) ]
    from scipy.stats import binom
    pmf = binom.pmf(k[:, None], N, q[None, :])   # (N+1, NQ)
    return float(tl @ (pmf @ _WQ))


def expected_tranche_loss_mc(F, rho, R, a, b, N=125, nsim=400000, seed=SEED):
    rng = np.random.default_rng(seed)
    M = rng.normal(size=nsim)
    q = cond_pd(F, rho, M)
    D = rng.binomial(N, q)
    L = (1 - R) * D / N
    return float(np.mean(tranche_loss_fraction(L, a, b))), L


def exp1_conditional_defaults():
    F = 0.02
    Ms = np.linspace(-3, 3, 400)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for rho, col in [(0.0, "#2166ac"), (0.3, "#7b3294"), (0.7, "#b2182b")]:
        ax[0].plot(Ms, cond_pd(F, rho, Ms), color=col, label="rho=%.1f" % rho, lw=2)
    ax[0].set_xlabel("systematic factor M"); ax[0].set_ylabel("P(default | M)")
    ax[0].legend(); ax[0].grid(alpha=0.3); ax[0].set_title("Conditional PD steepens with rho")
    # loss distribution implied by quadrature over M (default count PMF)
    N = 125
    k = np.arange(30)
    for rho, col in [(0.0, "#2166ac"), (0.3, "#7b3294"), (0.7, "#b2182b")]:
        q = np.clip(cond_pd(F, rho, _MQ), 0, 1)
        from scipy.stats import binom
        pmf = binom.pmf(k[:, None], N, q[None, :])
        pr = pmf @ _WQ
        ax[1].plot(k, pr, "o-", color=col, label="rho=%.1f" % rho, ms=3)
    ax[1].set_xlabel("number of defaults (N=125)")
    ax[1].set_ylabel("probability")
    ax[1].legend(); ax[1].grid(alpha=0.3); ax[1].set_title("Loss dispersion grows with rho")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_conditional_pd.png"), dpi=130)
    plt.close(fig)
    q_at = {str(r): float(cond_pd(F, r, np.array([-2.0, 0.0, 2.0]))[1])
            for r in (0.0, 0.3, 0.7)}
    q_lo = {str(r): float(cond_pd(F, r, np.array([-2.0]))[0])
            for r in (0.0, 0.3, 0.7)}
    q_hi = {str(r): float(cond_pd(F, r, np.array([2.0]))[0])
            for r in (0.0, 0.3, 0.7)}
    return {"unconditional_PD": F, "rho_tested": [0.0, 0.3, 0.7],
            "conditional_pd_at_M0": q_at,
            "conditional_pd_at_M_minus2": q_lo,
            "conditional_pd_at_M_plus2": q_hi}


def exp2_quad_vs_mc():
    F, R, N = 0.02, 0.40, 125
    tranches = [(0.00, 0.03), (0.03, 0.06), (0.06, 0.09), (0.09, 0.15), (0.15, 1.00)]
    rho = 0.30
    quad = [expected_tranche_loss_quad(F, rho, R, a, b, N) for a, b in tranches]
    mc, Ls = expected_tranche_loss_mc(F, rho, R, tranches[0][0], tranches[0][1], N)
    mcs = []
    for a, b in tranches:
        m, _ = expected_tranche_loss_mc(F, rho, R, a, b, N, seed=SEED)
        mcs.append(m)
    # Monte Carlo loss distribution histogram (one seed)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax[0].bar([f"{a:.0%}-{b:.0%}" for a, b in tranches], quad,
              color="#2166ac", label="Gauss-Hermite quadrature")
    ax[0].bar([f"{a:.0%}-{b:.0%}" for a, b in tranches], mcs,
              color="#b2182b", alpha=0.55, label="Monte Carlo (400k)")
    ax[0].set_ylabel("expected tranche loss (fraction of tranche notional)")
    ax[0].legend(); ax[0].grid(alpha=0.3, axis="y")
    ax[0].set_title("Analytic vs Monte Carlo tranche loss")
    ax[1].hist(Ls, bins=np.linspace(0, 0.5, 60), density=True,
               color="#7f8c8d", alpha=0.8)
    ax[1].axvline(0.03, color="#b2182b", ls="--", label="3% attachment")
    ax[1].axvline(0.09, color="#2166ac", ls="--", label="9% attachment")
    ax[1].set_xlabel("portfolio loss fraction"); ax[1].set_ylabel("density")
    ax[1].legend(); ax[1].grid(alpha=0.3)
    ax[1].set_title("Simulated portfolio loss distribution")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_quad_vs_mc.png"), dpi=130)
    plt.close(fig)
    diffs = [abs(q - m) for q, m in zip(quad, mcs)]
    return {"F": F, "R": R, "N": N, "rho": rho,
            "tranches": [[a, b] for a, b in tranches],
            "quadrature_loss": quad, "monte_carlo_loss": mcs,
            "absolute_diffs": diffs, "max_diff": float(max(diffs)),
            "mean_loss_fraction": float(np.mean(Ls))}


def exp3_base_correlation_skew():
    F, R, N = 0.02, 0.40, 125
    detaches = [0.03, 0.06, 0.09, 0.15, 0.30]
    # "market" prices generated by rho varying with detach (skew)
    mkt_rho = [0.10, 0.22, 0.35, 0.52, 0.68]
    mkt_loss = [expected_tranche_loss_quad(F, mrho, R, 0.0, K, N)
                for mrho, K in zip(mkt_rho, detaches)]
    # invert: single rho that reproduces each market price for [0,K]
    grid = np.linspace(0.0, 0.95, 96)
    base_rho, inv_err = [], []
    for K, target in zip(detaches, mkt_loss):
        curve = [expected_tranche_loss_quad(F, r, R, 0.0, K, N) for r in grid]
        best = int(np.argmin([abs(c - target) for c in curve]))
        base_rho.append(float(grid[best]))
        inv_err.append(float(abs(curve[best] - target)))
    # flat rho fitted only to the 0-3% tranche, applied to all
    flat = base_rho[0]
    flat_loss = [expected_tranche_loss_quad(F, flat, R, 0.0, K, N)
                 for K in detaches]
    flat_err = [float(abs(fl - mk)) for fl, mk in zip(flat_loss, mkt_loss)]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax[0].plot(detaches, mkt_rho, "o-", color="#b2182b", label="true skew (market)")
    ax[0].plot(detaches, base_rho, "s--", color="#2166ac", label="implied base corr")
    ax[0].set_xlabel("detachment K"); ax[0].set_ylabel("correlation")
    ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].set_title("Base correlation rises with detachment")
    ax[1].bar(detaches, flat_err, color="#c0392b", alpha=0.8,
              label="flat rho from equity")
    ax[1].set_xlabel("detachment K"); ax[1].set_ylabel("absolute pricing error")
    ax[1].legend(); ax[1].grid(alpha=0.3, axis="y")
    ax[1].set_title("One rho cannot fit every tranche")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_base_correlation.png"), dpi=130)
    plt.close(fig)
    return {"detachments": detaches, "market_rho": mkt_rho,
            "market_loss": mkt_loss, "implied_base_rho": base_rho,
            "max_inversion_error": float(max(inv_err)),
            "flat_rho_from_equity": flat,
            "flat_rho_pricing_error": flat_loss,
            "flat_rho_absolute_error": flat_err,
            "max_error_excluding_fitted_equity": float(max(flat_err[1:])),
            "base_rho_monotone_increasing": bool(all(
                base_rho[i] < base_rho[i + 1] for i in range(len(base_rho) - 1)))}


def exp4_term_structure():
    # same 5y PD but different implied correlations by maturity
    mats = [1, 3, 5, 7, 10]
    Fs = [0.005, 0.012, 0.020, 0.028, 0.040]
    rhos = [0.18, 0.24, 0.30, 0.34, 0.38]
    R, N = 0.40, 125
    eq = [expected_tranche_loss_quad(F, r, R, 0.0, 0.03, N)
          for F, r in zip(Fs, rhos)]
    mezz = [expected_tranche_loss_quad(F, r, R, 0.03, 0.06, N)
            for F, r in zip(Fs, rhos)]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax[0].plot(mats, rhos, "o-", color="#c0392b", label="implied correlation")
    ax[0].set_xlabel("maturity (years)"); ax[0].set_ylabel("correlation")
    ax[0].grid(alpha=0.3); ax[0].legend(); ax[0].set_title("Correlation term structure")
    ax[1].plot(mats, eq, "s-", color="#2166ac", label="equity 0-3%")
    ax[1].plot(mats, mezz, "^-", color="#7b3294", label="mezzanine 3-6%")
    ax[1].set_xlabel("maturity (years)"); ax[1].set_ylabel("expected loss")
    ax[1].grid(alpha=0.3); ax[1].legend(); ax[1].set_title("Tranche loss vs maturity")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_term_structure.png"), dpi=130)
    plt.close(fig)
    return {"maturities": mats, "PD_by_maturity": Fs,
            "correlation_by_maturity": rhos,
            "equity_loss": eq, "mezzanine_loss": mezz,
            "equity_loss_1y_to_10y": float(eq[-1] / eq[0]),
            "mezz_loss_1y_to_10y": float(mezz[-1] / mezz[0])}


def exp5_recovery_heterogeneity():
    F, N = 0.02, 125
    Rs = [0.0, 0.20, 0.40, 0.60]
    grid = np.linspace(0.01, 0.95, 95)
    # equity tranche loss vs correlation for different recoveries
    curves = []
    for R in Rs:
        curves.append([expected_tranche_loss_quad(F, r, R, 0.0, 0.03, N)
                       for r in grid])
    # heterogeneous PD: split portfolio into two halves with different PDs
    Fs = [0.005, 0.035]
    R = 0.40
    mix = [expected_tranche_loss_quad(F, 0.30, R, 0.0, 0.03, 62)
           for F in Fs]
    mix_avg = float(np.mean(mix))
    homo = expected_tranche_loss_quad(np.mean(Fs), 0.30, R, 0.0, 0.03, N)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for R, curve, col in zip(Rs, curves, ["#2166ac", "#7b3294", "#c0392b", "#7f8c8d"]):
        ax[0].plot(grid, curve, color=col, label="recovery %.0f%%" % (R * 100))
    ax[0].set_xlabel("correlation rho"); ax[0].set_ylabel("equity loss")
    ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].set_title("Higher recovery protects equity")
    ax[1].bar(["low-PD half", "high-PD half", "homogeneous avg PD"],
              [mix[0], mix[1], homo], color=["#2166ac", "#c0392b", "#7f8c8d"])
    ax[1].set_ylabel("equity tranche loss")
    ax[1].grid(alpha=0.3, axis="y")
    ax[1].set_title("Heterogeneous PD vs averaged PD")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_recovery_heterogeneity.png"), dpi=130)
    plt.close(fig)
    return {"recoveries": Rs, "rho_grid_endpoints": [float(grid[0]), float(grid[-1])],
            "equity_loss_at_rho_0_01": [float(c[0]) for c in curves],
            "equity_loss_at_rho_0_95": [float(c[-1]) for c in curves],
            "heterogeneous_PD": Fs,
            "equity_loss_low_PD": float(mix[0]),
            "equity_loss_high_PD": float(mix[1]),
            "heterogeneous_average_loss": mix_avg,
            "homogeneous_average_PD_loss": homo,
            "heterogeneity_gap": float(mix_avg - homo)}


def main():
    results = {"exp1": exp1_conditional_defaults(),
               "exp2": exp2_quad_vs_mc(),
               "exp3": exp3_base_correlation_skew(),
               "exp4": exp4_term_structure(),
               "exp5": exp5_recovery_heterogeneity()}
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
