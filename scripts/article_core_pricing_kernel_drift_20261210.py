# -*- coding: utf-8 -*-
"""Pricing-kernel drift decomposition experiment.

Single deterministic data source: kernel risk price, Monte Carlo measure
comparison, option-implied risk-neutral density, horizon compounding and
short-sample risk price estimation. Writes five figures and results.json.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "pricing-kernel-implied-drift-decomposition")
os.makedirs(_OUT, exist_ok=True)

S0 = 100.0
R = 0.03
DIV = 0.02
SIG = 0.20
ETA_TRUE = 0.35
MU_Q = R - DIV
MU_P = MU_Q + SIG * ETA_TRUE
T = 1.0
N_PATHS = 200000


def mc_terminal(mu, sigma, n, seed, t=T):
    z = np.random.default_rng(seed).normal(size=n)
    log_ret = (mu - 0.5 * sigma ** 2) * t + sigma * np.sqrt(t) * z
    return np.exp(log_ret) - 1.0


def bs_call(F, K, sigma, t, r):
    v = sigma * np.sqrt(t)
    d1 = (np.log(F / K) + 0.5 * sigma ** 2 * t) / v
    d2 = d1 - v
    return np.exp(-r * t) * (F * norm.cdf(d1) - K * norm.cdf(d2))


def exp1_decomposition():
    etas = np.array([0.0, 0.15, ETA_TRUE, 0.60])
    physical = MU_Q + SIG * etas
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(etas))
    ax.bar(x, np.full(len(etas), MU_Q), color="#3b6ea8", label="risk-neutral base r-q")
    ax.bar(x, SIG * etas, bottom=MU_Q, color="#b03a3a", label="kernel premium sigma*eta")
    ax.set_xticks(x, [f"{e:.2f}" for e in etas])
    ax.set_xlabel("Kernel risk price eta")
    ax.set_ylabel("Annual drift")
    ax.set_title("Physical drift = (r-q) + sigma times risk price")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_kernel_decomposition.png"), dpi=150)
    plt.close(fig)
    return {"risk_neutral_drift": MU_Q, "eta_true": ETA_TRUE,
            "physical_drift": MU_P,
            "risk_premium": SIG * ETA_TRUE,
            "gap_pp": 100.0 * (MU_P - MU_Q),
            "physical_by_eta": [float(v) for v in physical]}


def exp2_measure_comparison():
    ret_p = mc_terminal(MU_P, SIG, N_PATHS, seed=91001)
    ret_q = mc_terminal(MU_Q, SIG, N_PATHS, seed=91002)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    bins = np.linspace(-0.5, 0.8, 90)
    ax.hist(ret_p, bins=bins, density=True, alpha=0.55, color="#3b6ea8", label="physical P")
    ax.hist(ret_q, bins=bins, density=True, alpha=0.55, color="#b03a3a", label="risk-neutral Q")
    ax.axvline(np.exp(MU_P) - 1, color="#3b6ea8", ls="--", lw=1.5)
    ax.axvline(np.exp(MU_Q) - 1, color="#b03a3a", ls="--", lw=1.5)
    ax.set_xlabel("One-year simple return")
    ax.set_ylabel("Density")
    ax.set_title("Same asset, two measures, different expected returns")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_measure_distributions.png"), dpi=150)
    plt.close(fig)
    return {"mc_physical_return": float(np.mean(ret_p)),
            "theory_physical_return": float(np.exp(MU_P) - 1),
            "mc_riskneutral_return": float(np.mean(ret_q)),
            "theory_riskneutral_return": float(np.exp(MU_Q) - 1),
            "loss_prob_physical": float(np.mean(ret_p < 0)),
            "loss_prob_riskneutral": float(np.mean(ret_q < 0))}


def exp3_option_implied_density():
    strikes = np.arange(20.0, 350.1, 0.5)
    F = S0 * np.exp((R - DIV) * T)
    call = np.array([bs_call(F, float(K), SIG, T, R) for K in strikes])
    h = strikes[1] - strikes[0]
    second = np.zeros_like(strikes)
    second[1:-1] = (call[2:] - 2 * call[1:-1] + call[:-2]) / h ** 2
    density = np.exp(R * T) * second
    keep = (strikes >= 25) & (strikes <= 345) & (density > 0)
    kk, dd = strikes[keep], density[keep]
    implied_mean = float(np.sum(kk * dd) / np.sum(dd))
    implied_simple = implied_mean / S0 - 1.0
    mode = float(kk[int(np.argmax(dd))])
    physical_median = float(S0 * np.exp((MU_P - 0.5 * SIG ** 2) * T))
    theoretical_q_mean = float(F)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    axes[0].plot(strikes, call, color="#3b6ea8", lw=1.8)
    axes[0].set_xlabel("Strike")
    axes[0].set_ylabel("Call price")
    axes[0].set_title("Risk-neutral call prices")
    axes[0].grid(alpha=0.2)
    axes[1].plot(kk, dd, color="#b03a3a", lw=1.8)
    axes[1].axvline(implied_mean, color="#3b6ea8", ls="--", label="implied mean")
    axes[1].axvline(physical_median, color="0.3", ls=":", label="physical median")
    axes[1].set_xlabel("Strike")
    axes[1].set_ylabel("Breeden-Litzenberger density")
    axes[1].set_title("Option-implied density")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_implied_density.png"), dpi=150)
    plt.close(fig)
    return {"forward": theoretical_q_mean,
            "implied_mean_from_density": implied_mean,
            "implied_simple_return": implied_simple,
            "forward_simple_return": float(np.exp(MU_Q * T) - 1),
            "physical_expected_return": float(np.exp(MU_P * T) - 1),
            "forecast_gap_pp": 100.0 * (np.exp(MU_P * T) - 1 - implied_simple),
            "density_mode": mode,
            "physical_median": physical_median}


def exp4_horizon():
    horizons = np.array([1.0, 5.0, 10.0, 20.0])
    implied = np.exp(MU_Q * horizons) - 1.0
    physical = np.exp(MU_P * horizons) - 1.0
    loss_q = norm.cdf(-(MU_Q - 0.5 * SIG ** 2) * np.sqrt(horizons) / SIG)
    loss_p = norm.cdf(-(MU_P - 0.5 * SIG ** 2) * np.sqrt(horizons) / SIG)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    axes[0].plot(horizons, implied, "o-", color="#b03a3a", label="option-implied")
    axes[0].plot(horizons, physical, "s-", color="#3b6ea8", label="physical expectation")
    axes[0].set_xlabel("Horizon (years)")
    axes[0].set_ylabel("Cumulative simple return")
    axes[0].set_title("Compounding widens the gap")
    axes[0].legend(frameon=False, fontsize=9)
    axes[0].grid(alpha=0.2)
    axes[1].plot(horizons, loss_q, "o-", color="#b03a3a", label="under Q")
    axes[1].plot(horizons, loss_p, "s-", color="#3b6ea8", label="under P")
    axes[1].set_xlabel("Horizon (years)")
    axes[1].set_ylabel("Probability of loss")
    axes[1].set_title("Risk-neutral loss odds can exceed 50 percent")
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_horizon_compounding.png"), dpi=150)
    plt.close(fig)
    return {"horizons": [float(v) for v in horizons],
            "implied_cumulative": [float(v) for v in implied],
            "physical_cumulative": [float(v) for v in physical],
            "loss_prob_q": [float(v) for v in loss_q],
            "loss_prob_p": [float(v) for v in loss_p],
            "gap_1y_pp": 100.0 * float(physical[0] - implied[0]),
            "gap_20y_pp": 100.0 * float(physical[-1] - implied[-1])}


def exp5_estimation():
    n_assets = 60
    reps = 120
    sigmas = np.linspace(0.10, 0.45, n_assets)
    rng = np.random.default_rng(20261210)
    alphas = rng.normal(0.0, 0.01, n_assets)
    sdev = sigmas - np.mean(sigmas)
    alphas = alphas - sdev * (np.dot(sdev, alphas) / np.dot(sdev, sdev))
    true_mu = MU_Q + ETA_TRUE * sigmas + alphas
    sample_sizes = [60, 252, 1260]
    slope_hat = {str(n): [] for n in sample_sizes}
    slope_truevol = {str(n): [] for n in sample_sizes}
    r2_hat = {str(n): [] for n in sample_sizes}
    example_x, example_y = None, None
    for n in sample_sizes:
        for _ in range(reps):
            daily = rng.normal((true_mu - 0.5 * sigmas ** 2) / 252.0,
                               sigmas / np.sqrt(252.0), (n, n_assets))
            sig_hat = daily.std(axis=0, ddof=1) * np.sqrt(252.0)
            mu_hat = daily.mean(axis=0) * 252.0 + 0.5 * sig_hat ** 2
            y = mu_hat - MU_Q
            x1 = sig_hat - np.mean(sig_hat)
            x2 = sigmas - np.mean(sigmas)
            b1 = float(np.dot(x1, y) / np.dot(x1, x1))
            b2 = float(np.dot(x2, y) / np.dot(x2, x2))
            yhat = np.mean(y) + b1 * x1
            r2 = float(1.0 - np.sum((y - yhat) ** 2) / np.sum((y - np.mean(y)) ** 2))
            slope_hat[str(n)].append(b1)
            slope_truevol[str(n)].append(b2)
            r2_hat[str(n)].append(r2)
            if n == 252 and example_x is None:
                example_x, example_y = sig_hat, y
    summary = {str(n): {
        "mean_slope": float(np.mean(slope_hat[str(n)])),
        "sd_slope": float(np.std(slope_hat[str(n)], ddof=1)),
        "mean_slope_with_true_vol": float(np.mean(slope_truevol[str(n)])),
        "mean_r2": float(np.mean(r2_hat[str(n)])),
    } for n in sample_sizes}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    axes[0].scatter(example_x, example_y, s=18, alpha=0.6, color="#3b6ea8")
    xx = np.linspace(0.08, 0.48, 50)
    axes[0].plot(xx, summary["252"]["mean_slope"] * (xx - np.mean(sigmas))
                 + float(np.mean(example_y)), color="#b03a3a", lw=1.5)
    axes[0].set_xlabel("Estimated volatility")
    axes[0].set_ylabel("Estimated excess mean over r-q")
    axes[0].set_title("One 252-day cross-section")
    axes[0].grid(alpha=0.2)
    keys = ["60", "252", "1260"]
    axes[1].bar(keys, [summary[k]["mean_slope"] for k in keys], color="#3b6ea8")
    axes[1].axhline(ETA_TRUE, color="#b03a3a", ls="--", label="true eta")
    axes[1].set_xlabel("Sample days")
    axes[1].set_ylabel("Mean estimated risk price")
    axes[1].set_title("Volatility noise attenuates eta")
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_risk_price_estimation.png"), dpi=150)
    plt.close(fig)
    return {"true_eta": ETA_TRUE, "assets": n_assets, "replications": reps,
            "by_sample": summary,
            "attenuation_60": ETA_TRUE - summary["60"]["mean_slope"],
            "attenuation_1260": ETA_TRUE - summary["1260"]["mean_slope"]}


def main():
    results = {
        "exp1_decomposition": exp1_decomposition(),
        "exp2_measure_comparison": exp2_measure_comparison(),
        "exp3_option_implied_density": exp3_option_implied_density(),
        "exp4_horizon": exp4_horizon(),
        "exp5_estimation": exp5_estimation(),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
