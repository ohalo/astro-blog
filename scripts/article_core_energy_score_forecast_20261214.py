# -*- coding: utf-8 -*-
"""Energy score for multivariate probabilistic forecasts.

Deterministic experiment: marginal CRPS and point MSE are blind to a wrong
correlation matrix, while the energy score ranks the correct covariance first.
Running this file regenerates five figures and results.json under
public/images/energy-score-multivariate-forecast/.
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
                    "public", "images", "energy-score-multivariate-forecast")
os.makedirs(_OUT, exist_ok=True)

SEED = 20261214
N_OBS = 600
N_DRAW = 512
B_BOOT = 400


def cov_equicorr(d, rho, scale=1.0):
    c = np.full((d, d), rho)
    np.fill_diagonal(c, 1.0)
    return (scale ** 2) * c


def es_parts(Y, Z, chunk=96):
    """Energy-score terms from common random draws.

    term1[i] = mean_j ||Z_j - Y_i||, term2 = mean_{j,k} ||Z_j - Z_k||.
    Self pairs are included with the same count for every forecast, so the
    small downward bias cancels in all model comparisons below.
    """
    t1 = np.empty(len(Y))
    for s in range(0, len(Y), chunk):
        diff = Z[None, :, :] - Y[s:s + chunk, None, :]
        t1[s:s + chunk] = np.mean(np.sqrt(np.sum(diff * diff, axis=2)), axis=1)
    tot, cnt = 0.0, 0
    for s in range(0, len(Z), chunk):
        diff = Z[None, :, :] - Z[s:s + chunk, None, :]
        d = np.sqrt(np.sum(diff * diff, axis=2))
        tot += float(d.sum())
        cnt += d.size
    return t1, tot / cnt


def mean_es(Y, Z):
    t1, t2 = es_parts(Y, Z)
    return float(np.mean(t1) - 0.5 * t2)


def crps_normal(mu, s, y):
    z = (y - mu) / s
    return s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))


def forecast_draws(G, cov):
    return G @ np.linalg.cholesky(cov).T


def paired_gap_ci(gap_vec, n_boot=B_BOOT, seed=SEED):
    """Paired bootstrap of the per-observation ES difference."""
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(gap_vec), size=(n_boot, len(gap_vec)))
    means = gap_vec[idx].mean(axis=1)
    return {
        "mean": float(gap_vec.mean()),
        "se": float(means.std(ddof=1)),
        "lo": float(np.quantile(means, 0.025)),
        "hi": float(np.quantile(means, 0.975)),
        "p_positive": float(np.mean(means > 0)),
    }


def exp1_marginal_blindness():
    r = np.random.default_rng(SEED)
    rho_true = 0.7
    ct = cov_equicorr(2, rho_true)
    Y = r.multivariate_normal(np.zeros(2), ct, size=N_OBS)
    G = r.normal(size=(N_DRAW, 2))
    variants = {
        "correct_rho070": rho_true,
        "independent_rho000": 0.0,
        "sign_flip_rho-070": -rho_true,
        "too_tight_rho095": 0.95,
    }
    rows, gap_obs = {}, {}
    for name, rho in variants.items():
        Z = forecast_draws(G, cov_equicorr(2, rho))
        t1, t2 = es_parts(Y, Z)
        es_obs = t1 - 0.5 * t2
        rows[name] = {
            "rho": rho,
            "es": float(es_obs.mean()),
            "marginal_crps": float(np.mean(crps_normal(0.0, 1.0, Y[:, 0]))),
            "point_mse": float(np.mean(np.sum(Y ** 2, axis=1))),
        }
        gap_obs[name] = es_obs - (t1 - 0.5 * t2) if name == "correct_rho070" else None
    # Recompute paired per-observation gaps against the correct forecast.
    Zc = forecast_draws(G, ct)
    t1c, t2c = es_parts(Y, Zc)
    es_c = t1c - 0.5 * t2c
    for name, rho in variants.items():
        if name == "correct_rho070":
            continue
        Zo = forecast_draws(G, cov_equicorr(2, rho))
        t1o, t2o = es_parts(Y, Zo)
        rows[name]["gap_vs_correct"] = float(np.mean(t1o - 0.5 * t2o - es_c))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    names = list(variants)
    vals = [rows[n]["es"] for n in names]
    bars = ax.bar(names, vals, color=["#2a7f62", "#b03a3a", "#b06b3a", "#6b6bb0"])
    ax.bar_label(bars, fmt="%.4f", fontsize=8)
    ax.set_ylabel("Mean energy score (lower is better)")
    ax.set_title("Identical marginals, very different joint scores")
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_marginal_blindness.png"), dpi=150)
    plt.close(fig)
    return {
        "rho_true": rho_true,
        "es": {k: rows[k]["es"] for k in names},
        "marginal_crps": rows["correct_rho070"]["marginal_crps"],
        "point_mse": rows["correct_rho070"]["point_mse"],
        "gap_independent": rows["independent_rho000"]["gap_vs_correct"],
        "gap_sign_flip": rows["sign_flip_rho-070"]["gap_vs_correct"],
        "gap_too_tight": rows["too_tight_rho095"]["gap_vs_correct"],
    }


def exp2_rho_recovery():
    r = np.random.default_rng(SEED + 1)
    rho_true = 0.7
    Y = r.multivariate_normal(np.zeros(2), cov_equicorr(2, rho_true), size=N_OBS)
    G = r.normal(size=(N_DRAW, 2))
    grid = np.round(np.linspace(-0.9, 0.95, 20), 4)
    es = []
    for rho in grid:
        Z = forecast_draws(G, cov_equicorr(2, float(rho)))
        es.append(mean_es(Y, Z))
    es = np.array(es)
    imin = int(np.argmin(es))
    Zc = forecast_draws(G, cov_equicorr(2, rho_true))
    Zi = forecast_draws(G, cov_equicorr(2, 0.0))
    t1c, t2c = es_parts(Y, Zc)
    t1i, t2i = es_parts(Y, Zi)
    gap = (t1i - 0.5 * t2i) - (t1c - 0.5 * t2c)
    ci = paired_gap_ci(gap, seed=SEED + 11)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(grid, es, marker="o", ms=3.5, color="#235789")
    ax.axvline(rho_true, color="#2a7f62", ls="--", lw=1.4, label="true rho = 0.70")
    ax.axvline(float(grid[imin]), color="#b03a3a", ls=":", lw=1.4, label="argmin = %.2f" % grid[imin])
    ax.set_xlabel("Forecast correlation")
    ax.set_ylabel("Energy score")
    ax.set_title("Proper scoring recovers the hidden correlation")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_rho_recovery.png"), dpi=150)
    plt.close(fig)
    return {
        "grid": grid.tolist(),
        "es": [float(x) for x in es],
        "rho_argmin": float(grid[imin]),
        "es_min": float(es[imin]),
        "es_at_independence": float(es[np.argmin(np.abs(grid - 0.0))]),
        "gap_ci": ci,
    }


def exp3_scale_and_dimension():
    r = np.random.default_rng(SEED + 2)
    ct2 = cov_equicorr(2, 0.7)
    Y = r.multivariate_normal(np.zeros(2), ct2, size=N_OBS)
    G = r.normal(size=(N_DRAW, 2))
    scales = [0.6, 0.8, 1.0, 1.3, 1.8]
    es_scale = []
    for s in scales:
        Z = forecast_draws(G, cov_equicorr(2, 0.7, s))
        es_scale.append(mean_es(Y, Z))
    dim_rows = {}
    for d in (2, 5, 10, 20):
        rd = np.random.default_rng(SEED + 100 + d)
        Yd = rd.multivariate_normal(np.zeros(d), cov_equicorr(d, 0.5), size=400)
        Gd = rd.normal(size=(320, d))
        # An equicorrelation matrix needs rho > -1/(d-1); keep the flipped
        # correlation inside the positive-definite region for every dimension.
        rho_flip = max(-0.5, -0.8 / (d - 1))
        scores = {}
        for tag, rho in (("correct", 0.5), ("independent", 0.0), ("sign_flip", rho_flip)):
            Zd = forecast_draws(Gd, cov_equicorr(d, rho))
            scores[tag] = mean_es(Yd, Zd)
        dim_rows[str(d)] = {
            "rho_flip": float(rho_flip),
            "correct": scores["correct"],
            "independent": scores["independent"],
            "sign_flip": scores["sign_flip"],
            "gap_independent": scores["independent"] - scores["correct"],
            "gap_sign_flip": scores["sign_flip"] - scores["correct"],
        }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(scales, es_scale, marker="o", color="#235789")
    axes[0].axvline(1.0, color="#2a7f62", ls="--", lw=1.2)
    axes[0].set_xlabel("Forecast scale")
    axes[0].set_ylabel("Energy score")
    axes[0].set_title("Sharpness is rewarded only up to truth")
    axes[0].grid(alpha=0.2)
    dims = [int(k) for k in dim_rows]
    axes[1].plot(dims, [dim_rows[str(d)]["gap_independent"] for d in dims],
                 marker="s", color="#b03a3a", label="independent - correct")
    axes[1].plot(dims, [dim_rows[str(d)]["gap_sign_flip"] for d in dims],
                 marker="^", color="#b06b3a", label="sign flip - correct")
    axes[1].set_xlabel("Dimension")
    axes[1].set_ylabel("Mean ES gap")
    axes[1].set_title("Correlation errors cost more in high dimension")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_scale_dimension.png"), dpi=150)
    plt.close(fig)
    return {
        "scales": scales,
        "es_scale": [float(x) for x in es_scale],
        "scale_argmin": float(scales[int(np.argmin(es_scale))]),
        "by_dim": dim_rows,
    }


def exp4_portfolio_covariance():
    beta = np.array([0.8, 0.5, 0.0, -0.4, -0.7])
    sig_idio = 0.2
    st = np.diag(np.full(5, sig_idio ** 2)) + np.outer(beta, beta)
    beta_wrong = beta * np.array([1.0, -1.0, 1.0, -1.0, 1.0])
    sw = np.diag(np.full(5, sig_idio ** 2)) + np.outer(beta_wrong, beta_wrong)
    si = np.diag(np.diag(st))
    ss = 0.5 * st + 0.5 * si
    r = np.random.default_rng(SEED + 3)
    Y = r.multivariate_normal(np.zeros(5), st, size=700)
    G = r.normal(size=(N_DRAW, 5))
    names = {"factor_truth": st, "diagonal": si, "half_shrink": ss, "sign_flip": sw}
    scores, weights = {}, {}
    for name, cov in names.items():
        Z = forecast_draws(G, cov)
        scores[name] = mean_es(Y, Z)
        inv = np.linalg.inv(cov)
        one = np.ones(5)
        w = inv @ one / (one @ inv @ one)
        weights[name] = w
    realized = {}
    for name, w in weights.items():
        rv = Y @ w
        realized[name] = {
            "vol": float(np.std(rv)),
            "turnover_from_truth": float(np.sum(np.abs(w - weights["factor_truth"]))),
            "weights": [float(x) for x in w],
        }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ks = list(names)
    bars = axes[0].bar(ks, [scores[k] for k in ks],
                       color=["#2a7f62", "#b03a3a", "#b06b3a", "#6b6bb0"])
    axes[0].bar_label(bars, fmt="%.3f", fontsize=8)
    axes[0].set_ylabel("Energy score")
    axes[0].set_title("Covariance models ranked jointly")
    axes[0].grid(alpha=0.2, axis="y")
    x = np.arange(5)
    axes[1].plot(x, weights["factor_truth"], marker="o", label="truth")
    axes[1].plot(x, weights["diagonal"], marker="s", label="diagonal")
    axes[1].plot(x, weights["sign_flip"], marker="^", label="sign flip")
    axes[1].axhline(0, color="0.6", lw=0.8)
    axes[1].set_xlabel("Asset")
    axes[1].set_ylabel("Minimum-variance weight")
    axes[1].set_title("Wrong covariance distorts the portfolio")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_portfolio_covariance.png"), dpi=150)
    plt.close(fig)
    return {"energy_score": scores, "realized": realized}


def exp5_sample_size():
    r = np.random.default_rng(SEED + 4)
    ct = cov_equicorr(4, 0.6)
    Y = r.multivariate_normal(np.zeros(4), ct, size=400)
    G = r.normal(size=(320, 4))
    Zc = forecast_draws(G, ct)
    Zi = forecast_draws(G, cov_equicorr(4, 0.0))
    t1c, t2c = es_parts(Y, Zc)
    t1i, t2i = es_parts(Y, Zi)
    gap_all = (t1i - 0.5 * t2i) - (t1c - 0.5 * t2c)
    rows = {}
    for n in (30, 100, 400):
        g = gap_all[:n]
        ci = paired_gap_ci(g, n_boot=B_BOOT, seed=SEED + n)
        rows[str(n)] = {
            "gap": ci["mean"], "se": ci["se"], "lo": ci["lo"], "hi": ci["hi"],
            "p_positive": ci["p_positive"],
            "t_stat": float(ci["mean"] / ci["se"]) if ci["se"] > 0 else None,
        }
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ns = [30, 100, 400]
    est = [rows[str(n)]["gap"] for n in ns]
    err = [[rows[str(n)]["gap"] - rows[str(n)]["lo"] for n in ns],
           [rows[str(n)]["hi"] - rows[str(n)]["gap"] for n in ns]]
    ax.errorbar(ns, est, yerr=err, fmt="o", capsize=4, color="#b03a3a")
    ax.axhline(0, color="0.5", lw=1.0)
    ax.set_xlabel("Number of forecast targets")
    ax.set_ylabel("ES gap: independent minus correct")
    ax.set_title("How many periods to detect a correlation error")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_sample_size.png"), dpi=150)
    plt.close(fig)
    return rows


def main():
    results = {
        "exp1_marginal_blindness": exp1_marginal_blindness(),
        "exp2_rho_recovery": exp2_rho_recovery(),
        "exp3_scale_and_dimension": exp3_scale_and_dimension(),
        "exp4_portfolio_covariance": exp4_portfolio_covariance(),
        "exp5_sample_size": exp5_sample_size(),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
