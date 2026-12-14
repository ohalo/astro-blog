# -*- coding: utf-8 -*-
"""Spike-and-slab Bayesian factor selection: deterministic controlled study.

The script regenerates five figures and results.json under
public/images/spike-slab-factor-selection/. It uses only numpy/matplotlib.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "spike-slab-factor-selection")
os.makedirs(_OUT, exist_ok=True)

BASE_SEED = 20261214
TRUE_IDX = np.array([2, 7, 13, 21, 29, 35])
TRUE_BETA = np.array([1.00, -0.80, 0.60, -0.50, 0.40, -0.35])
N, P = 240, 40


def sigmoid(z):
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def gibbs_spike_slab(X, y, pi=0.15, v0=1e-4, v1=1.0,
                     n_iter=4000, burn=2000, thin=2, seed=0):
    """Collapsed-ish Gibbs: gamma | beta, beta | gamma/sigma2, sigma2 | beta."""
    rng = np.random.default_rng(seed)
    n, p = X.shape
    xtx, xty = X.T @ X, X.T @ y
    gamma = rng.random(p) < pi
    if not gamma.any():
        gamma[int(rng.integers(p))] = True
    beta = np.zeros(p)
    sigma2 = float(np.var(y))
    keep_g, keep_b = [], []
    log_odds_prior = np.log(pi / (1.0 - pi)) - 0.5 * np.log(v1 / v0)
    shrink_gap = 1.0 / v0 - 1.0 / v1
    for it in range(n_iter):
        logodds = log_odds_prior + 0.5 * beta * beta * shrink_gap
        gamma = rng.random(p) < sigmoid(logodds)
        if not gamma.any():
            gamma[int(rng.integers(p))] = True
        d = np.where(gamma, 1.0 / v1, 1.0 / v0)
        V = np.linalg.inv(xtx / sigma2 + np.diag(d))
        m = V @ (xty / sigma2)
        beta = m + np.linalg.cholesky(V) @ rng.standard_normal(p)
        rss = float(np.sum((y - X @ beta) ** 2))
        sigma2 = 1.0 / rng.gamma((n + 2.0) / 2.0, 1.0 / (rss + 1.0))
        if it >= burn and (it - burn) % thin == 0:
            keep_g.append(gamma.astype(float))
            keep_b.append(beta.copy())
    G = np.asarray(keep_g)
    B = np.asarray(keep_b)
    sizes = G.sum(axis=1)
    acf1 = float(np.corrcoef(sizes[:-1], sizes[1:])[0, 1]) if len(sizes) > 2 else 0.0
    return {
        "pip": G.mean(axis=0),
        "beta_mean": B.mean(axis=0),
        "G": G,
        "sizes": sizes,
        "size_mean": float(sizes.mean()),
        "size_sd": float(sizes.std(ddof=1)),
        "acf1": acf1,
        "sigma2": float(sigma2),
    }


def lasso_cd(X, y, lam=0.14, n_iter=700):
    rng = np.random.default_rng(7)
    b = np.zeros(X.shape[1])
    denom = np.sum(X * X, axis=0) / len(y)
    for _ in range(n_iter):
        order = rng.permutation(X.shape[1])
        for j in order:
            r = y - X @ b + X[:, j] * b[j]
            rho = float(X[:, j] @ r) / len(y)
            b[j] = np.sign(rho) * max(abs(rho) - lam, 0.0) / denom[j]
    return b


def r2_score(y, pred):
    return float(1.0 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def make_base(seed=BASE_SEED, noise=1.0):
    rng = np.random.default_rng(seed)
    b = np.zeros(P)
    b[TRUE_IDX] = TRUE_BETA
    Xtr = rng.standard_normal((N, P))
    ytr = Xtr @ b + noise * rng.standard_normal(N)
    Xte = rng.standard_normal((360, P))
    yte = Xte @ b + noise * rng.standard_normal(360)
    return Xtr, ytr, Xte, yte, b


def main():
    Xtr, ytr, Xte, yte, b_true = make_base()
    fit = gibbs_spike_slab(Xtr, ytr, seed=11)
    pip = fit["pip"]
    b_ss = fit["beta_mean"]
    b_lasso = lasso_cd(Xtr, ytr)
    b_ridge = np.linalg.solve(Xtr.T @ Xtr + 20.0 * np.eye(P), Xtr.T @ ytr)
    b_ols = np.linalg.lstsq(Xtr, ytr, rcond=None)[0]
    preds = {
        "spikeslab": Xte @ b_ss,
        "lasso": Xte @ b_lasso,
        "ridge": Xte @ b_ridge,
        "ols": Xte @ b_ols,
        "oracle": Xte @ b_true,
    }
    oos = {k: r2_score(yte, v) for k, v in preds.items()}
    b_mse = {
        "spikeslab": float(np.mean((b_ss - b_true) ** 2)),
        "lasso": float(np.mean((b_lasso - b_true) ** 2)),
        "ridge": float(np.mean((b_ridge - b_true) ** 2)),
        "ols": float(np.mean((b_ols - b_true) ** 2)),
    }
    tpr = float(np.mean(pip[TRUE_IDX] >= 0.5))
    fpr = float(np.mean(pip[np.setdiff1d(np.arange(P), TRUE_IDX)] >= 0.5))
    base = {
        "pip_true_min": float(pip[TRUE_IDX].min()),
        "pip_true_max": float(pip[TRUE_IDX].max()),
        "pip_null_max": float(np.delete(pip, TRUE_IDX).max()),
        "pip_null_mean": float(np.delete(pip, TRUE_IDX).mean()),
        "tpr": tpr,
        "fpr": fpr,
        "model_size_mean": fit["size_mean"],
        "model_size_sd": fit["size_sd"],
        "model_size_acf1": fit["acf1"],
        "sigma2_post": fit["sigma2"],
        "oos_r2": oos,
        "beta_mse": b_mse,
        "pip": [float(x) for x in pip],
    }

    # ---- figure 1: posterior inclusion probabilities ----
    fig, ax = plt.subplots(figsize=(9, 4.2))
    colors = ["#c0392b" if j in TRUE_IDX else "#7f8c8d" for j in range(P)]
    ax.bar(np.arange(P), pip, color=colors)
    ax.axhline(0.5, color="black", lw=1, ls="--", label="PIP = 0.5")
    ax.set_xlabel("candidate factor index")
    ax.set_ylabel("posterior inclusion probability")
    ax.set_ylim(0, 1.02)
    ax.set_title("Spike-and-slab PIP: red bars are the six true signals")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_pip.png"), dpi=140)
    plt.close(fig)

    # ---- figure 2: prediction and coefficient recovery ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    names = ["spikeslab", "lasso", "ridge", "ols", "oracle"]
    axes[0].bar(names, [oos[k] for k in names], color=["#c0392b", "#2980b9", "#27ae60", "#8e44ad", "#f39c12"])
    axes[0].set_title("Out-of-sample R^2")
    axes[0].tick_params(axis="x", rotation=25)
    axes[1].bar(names[:4], [b_mse[k] for k in names[:4]], color=["#c0392b", "#2980b9", "#27ae60", "#8e44ad"])
    axes[1].set_title("Coefficient MSE (mean squared error)")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_prediction.png"), dpi=140)
    plt.close(fig)

    # ---- figure 3: prior inclusion probability sensitivity ----
    pi_grid = [0.01, 0.03, 0.08, 0.15, 0.30, 0.50]
    prior_rows = []
    for pi in pi_grid:
        f = gibbs_spike_slab(Xtr, ytr, pi=pi, n_iter=2200, burn=1200, thin=2, seed=23)
        p = f["pip"]
        row = {
            "pi": pi,
            "pip_true_min": float(p[TRUE_IDX].min()),
            "pip_null_max": float(np.delete(p, TRUE_IDX).max()),
            "tpr": float(np.mean(p[TRUE_IDX] >= 0.5)),
            "fpr": float(np.mean(np.delete(p, TRUE_IDX) >= 0.5)),
            "model_size": f["size_mean"],
        }
        prior_rows.append(row)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(pi_grid, [r["pip_true_min"] for r in prior_rows], "o-", color="#c0392b", label="weakest true signal PIP")
    ax.plot(pi_grid, [r["pip_null_max"] for r in prior_rows], "s-", color="#2980b9", label="strongest null PIP")
    ax.axhline(0.5, color="black", lw=1, ls="--")
    ax.set_xlabel("prior inclusion probability pi")
    ax.set_ylabel("PIP")
    ax.set_title("Prior sensitivity: where nulls start to look real")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_prior.png"), dpi=140)
    plt.close(fig)

    # ---- figure 4: correlated twin factors ----
    rho_grid = [0.0, 0.3, 0.6, 0.85, 0.95]
    twin_rows = []
    for rho in rho_grid:
        rng = np.random.default_rng(440 + int(rho * 1000))
        z0 = rng.standard_normal(120)
        z1 = rng.standard_normal(120)
        Xt = rng.standard_normal((120, 8))
        Xt[:, 0] = z0
        Xt[:, 1] = rho * z0 + np.sqrt(1.0 - rho * rho) * z1
        bb = np.zeros(8)
        bb[0] = 0.45
        yy = Xt @ bb + rng.standard_normal(120)
        f = gibbs_spike_slab(Xt, yy, n_iter=2400, burn=1400, thin=2, seed=11)
        g = f["pip"]
        joint = float(np.mean(f["G"][:, 0] * f["G"][:, 1]))
        twin_rows.append({
            "rho": rho,
            "pip_true": float(g[0]),
            "pip_twin": float(g[1]),
            "pip_sum": float(g[0] + g[1]),
            "joint_inclusion": joint,
        })
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(rho_grid, [r["pip_true"] for r in twin_rows], "o-", color="#c0392b", label="true factor PIP")
    ax.plot(rho_grid, [r["pip_twin"] for r in twin_rows], "s-", color="#2980b9", label="correlated null PIP")
    ax.plot(rho_grid, [r["joint_inclusion"] for r in twin_rows], "^--", color="#27ae60", label="joint inclusion freq")
    ax.axhline(0.5, color="black", lw=1, ls=":")
    ax.set_xlabel("correlation rho with a null twin")
    ax.set_ylabel("posterior probability")
    ax.set_title("Identifiability: probability splits between twins")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_twins.png"), dpi=140)
    plt.close(fig)

    # ---- figure 5: noise level scan ----
    sigma_grid = [0.5, 1.0, 1.5, 2.0, 3.0]
    noise_rows = []
    for s in sigma_grid:
        Xs, ys, Xz, yz, bt = make_base(noise=s)
        f = gibbs_spike_slab(Xs, ys, n_iter=2400, burn=1400, thin=2, seed=57)
        p = f["pip"]
        b = f["beta_mean"]
        r2s = r2_score(yz, Xz @ b)
        bl = lasso_cd(Xs, ys)
        r2l = r2_score(yz, Xz @ bl)
        noise_rows.append({
            "sigma": s,
            "tpr": float(np.mean(p[TRUE_IDX] >= 0.5)),
            "fpr": float(np.mean(np.delete(p, TRUE_IDX) >= 0.5)),
            "oos_r2_spikeslab": r2s,
            "oos_r2_lasso": r2l,
            "oos_gap": r2s - r2l,
        })
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(sigma_grid, [r["tpr"] for r in noise_rows], "o-", color="#c0392b", label="true positive rate")
    ax.plot(sigma_grid, [r["fpr"] for r in noise_rows], "s-", color="#2980b9", label="false positive rate")
    ax.set_xlabel("noise standard deviation")
    ax.set_ylabel("rate at PIP >= 0.5")
    ax.set_ylim(0, 1.02)
    ax.set_title("Signal-to-noise boundary for a 0.5 PIP cutoff")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_noise.png"), dpi=140)
    plt.close(fig)

    results = {
        "base": base,
        "prior_scan": prior_rows,
        "twin_scan": twin_rows,
        "noise_scan": noise_rows,
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
