# -*- coding: utf-8 -*-
"""Matrix-normal factor model with Kronecker covariance: deterministic study.

Regenerates five figures and results.json under
public/images/matrix-normal-factor-model/. Only numpy and matplotlib.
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
                    "public", "images", "matrix-normal-factor-model")
os.makedirs(_OUT, exist_ok=True)

SCALE = 0.01
N_ASSET = 40
SEED = 20261214


def ar1_corr(t, phi):
    lag = np.abs(np.subtract.outer(np.arange(t), np.arange(t)))
    return phi ** lag.astype(float)


def true_asset_cov(n, seed=5, k=3):
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((n, k)) * 0.45
    d = 0.55 + 0.35 * rng.random(n)
    C = B @ B.T + np.diag(d)
    sd = np.sqrt(np.diag(C))
    return C / np.outer(sd, sd)


def simulate(t, cov_a, phi=None, block_phi=None, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((t, cov_a.shape[0]))
    if block_phi is not None:
        h = t // 2
        u = np.zeros((t, t))
        u[:h, :h] = ar1_corr(h, block_phi[0])
        u[h:, h:] = ar1_corr(t - h, block_phi[1])
    else:
        u = ar1_corr(t, phi)
    us = np.linalg.cholesky(u)
    cs = np.linalg.cholesky(cov_a / SCALE ** 2)
    return SCALE * (us @ z @ cs.T), u


def flipflop(x, n_iter=90):
    """Matrix-normal MLE for Sigma = U (time) kron V (assets).

    U is renormalized to trace(T) at every step; V is then recomputed from
    that normalized U, so the two factors stay on a consistent scale.
    """
    t, n = x.shape
    xc = x - x.mean(axis=0, keepdims=True)
    rho = np.mean([
        np.corrcoef(xc[:-1, j], xc[1:, j])[0, 1] for j in range(n)
    ])
    rho = float(np.clip(rho, 0.01, 0.95))
    lag = np.abs(np.subtract.outer(np.arange(t), np.arange(t)))
    u = rho ** lag.astype(float)
    v = np.eye(n)
    for _ in range(n_iter):
        u = u / (float(np.trace(u)) / t)
        u_reg = u + 1e-7 * np.eye(t)
        v = xc.T @ np.linalg.solve(u_reg, xc) / t
        v = (v + v.T) / 2.0
        v_reg = v + 1e-7 * float(np.trace(v) / n) * np.eye(n)
        u = xc @ np.linalg.solve(v_reg, xc.T) / n
        u = (u + u.T) / 2.0
        if not np.isfinite(v).all() or not np.isfinite(u).all():
            break
    u = u / (float(np.trace(u)) / t)
    v = xc.T @ np.linalg.solve(u + 1e-7 * np.eye(t), xc) / t
    return u, (v + v.T) / 2.0


def shrink_to_diag(v, delta):
    return (1.0 - delta) * v + delta * np.diag(np.diag(v))


def rel_err(v, truth):
    return float(np.linalg.norm(v - truth, "fro") / np.linalg.norm(truth, "fro"))


def minvar_weights(v):
    ones = np.ones(v.shape[0])
    inv1 = np.linalg.solve(v, ones)
    denom = float(ones @ inv1)
    if denom <= 0:
        inv1 = np.ones_like(ones)
        denom = float(ones @ inv1)
    return inv1 / denom


def main():
    cov_true = true_asset_cov(N_ASSET) * SCALE ** 2

    # ---- experiment 1: sample size scan ----
    t_grid = [30, 60, 120, 300]
    t_rows = []
    for t in t_grid:
        x, u_true = simulate(t, cov_true, phi=0.6, seed=100 + t)
        u_hat, v_hat = flipflop(x)
        s = x.T @ x / t
        delta = min(1.0, N_ASSET / float(t)) * 0.6
        s_sh = shrink_to_diag(s, delta)
        v_sh = shrink_to_diag(v_hat, 0.15)
        t_rows.append({
            "T": t,
            "sample": rel_err(s, cov_true),
            "shrink": rel_err(s_sh, cov_true),
            "matrixnormal": rel_err(v_hat, cov_true),
            "mn_shrink": rel_err(v_sh, cov_true),
            "delta_sample": delta,
        })

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for key, color, label in [
        ("sample", "#8e44ad", "sample covariance"),
        ("shrink", "#2980b9", "shrunk sample"),
        ("matrixnormal", "#c0392b", "matrix normal MLE"),
        ("mn_shrink", "#27ae60", "MN + ridge shrink"),
    ]:
        ax.plot(t_grid, [r[key] for r in t_rows], "o-", color=color, label=label)
    ax.set_xlabel("time observations T")
    ax.set_ylabel("relative Frobenius error")
    ax.set_title("Asset covariance recovery (N=40, phi=0.6)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_T_scan.png"), dpi=140)
    plt.close(fig)

    # ---- experiment 2: serial correlation scan ----
    phi_grid = [0.0, 0.3, 0.6, 0.9]
    phi_rows = []
    for phi in phi_grid:
        x, _ = simulate(60, cov_true, phi=phi, seed=220 + int(phi * 100))
        u_hat, v_hat = flipflop(x)
        s = x.T @ x / 60
        phi_rows.append({
            "phi": phi,
            "sample": rel_err(s, cov_true),
            "matrixnormal": rel_err(v_hat, cov_true),
            "mn_shrink": rel_err(shrink_to_diag(v_hat, 0.15), cov_true),
        })

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(phi_grid, [r["sample"] for r in phi_rows], "s-", color="#8e44ad", label="sample covariance")
    ax.plot(phi_grid, [r["matrixnormal"] for r in phi_rows], "o-", color="#c0392b", label="matrix normal MLE")
    ax.plot(phi_grid, [r["mn_shrink"] for r in phi_rows], "^-", color="#27ae60", label="MN + ridge shrink")
    ax.set_xlabel("true AR(1) phi of the time covariance")
    ax.set_ylabel("relative Frobenius error")
    ax.set_title("Where the Kronecker structure pays off (T=60, N=40)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_phi_scan.png"), dpi=140)
    plt.close(fig)

    # ---- experiment 3: minimum variance portfolio ----
    n_small = 20
    cov_small = true_asset_cov(n_small, seed=9, k=3) * SCALE ** 2
    repeats = 40
    vols = {"sample": [], "shrink": [], "matrixnormal": [], "equal": []}
    turn = {"sample": [], "shrink": [], "matrixnormal": []}
    for rep in range(repeats):
        xtr, _ = simulate(60, cov_small, phi=0.6, seed=300 + rep)
        xte, _ = simulate(240, cov_small, phi=0.6, seed=900 + rep)
        s = xtr.T @ xtr / len(xtr)
        delta = min(1.0, n_small / 60.0) * 0.6
        s_sh = shrink_to_diag(s, delta)
        _, v_hat = flipflop(xtr)
        w = {
            "sample": minvar_weights(s),
            "shrink": minvar_weights(s_sh),
            "matrixnormal": minvar_weights(v_hat),
        }
        eq = np.ones(n_small) / n_small
        for k in w:
            vols[k].append(float(np.std(xte @ w[k]) * np.sqrt(252) * 100))
            turn[k].append(float(np.sum(np.abs(w[k] - eq))))
        vols["equal"].append(float(np.std(xte @ eq) * np.sqrt(252) * 100))
    port_rows = {
        k: {"vol_mean": float(np.mean(v)), "vol_sd": float(np.std(v))}
        for k, v in vols.items()
    }
    turn_rows = {k: {"turnover_mean": float(np.mean(v))} for k, v in turn.items()}

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    keys = ["sample", "shrink", "matrixnormal", "equal"]
    axes[0].bar(keys, [port_rows[k]["vol_mean"] for k in keys],
                color=["#8e44ad", "#2980b9", "#c0392b", "#7f8c8d"])
    axes[0].set_title("Out-of-sample annualized volatility (%)")
    axes[0].tick_params(axis="x", rotation=20)
    axes[1].bar(keys[:3], [turn_rows[k]["turnover_mean"] for k in keys[:3]],
                color=["#8e44ad", "#2980b9", "#c0392b"])
    axes[1].set_title("Turnover vs equal weight")
    axes[1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_portfolio.png"), dpi=140)
    plt.close(fig)

    # ---- experiment 4: regime switching in the time dimension ----
    regime_rows = []
    for phi2 in [0.85, 0.99]:
        x, _ = simulate(60, cov_true, block_phi=(0.0, phi2), seed=500 + int(phi2 * 100))
        u_hat, v_hat = flipflop(x)
        s = x.T @ x / 60
        regime_rows.append({
            "phi2": phi2,
            "sample": rel_err(s, cov_true),
            "shrink": rel_err(shrink_to_diag(s, 0.24), cov_true),
            "matrixnormal": rel_err(v_hat, cov_true),
        })

    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = [r["phi2"] for r in regime_rows]
    w = 0.18
    for i, (key, color, label) in enumerate([
        ("sample", "#8e44ad", "sample"),
        ("shrink", "#2980b9", "shrunk sample"),
        ("matrixnormal", "#c0392b", "matrix normal (single U)"),
    ]):
        ax.bar(np.array(xs) + (i - 1) * w, [r[key] for r in regime_rows], width=w, label=label, color=color)
    ax.set_xlabel("AR(1) phi in the second half")
    ax.set_ylabel("relative Frobenius error")
    ax.set_title("Regime switching: a single average U still helps")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_regime.png"), dpi=140)
    plt.close(fig)

    # ---- experiment 5: time covariance recovery ----
    t = 60
    x, u_true = simulate(t, cov_true, phi=0.6, seed=555)
    u_hat, v_hat = flipflop(x)
    u_corr = u_hat / np.sqrt(np.outer(np.diag(u_hat), np.diag(u_hat)))
    lag1 = float(np.mean(np.diag(u_corr, 1)))
    lag5 = float(np.mean(np.diag(u_corr, 5)))
    sample_corr = np.corrcoef(x, rowvar=False)
    v_corr = cov_true
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    im0 = axes[0].imshow(u_true[:30, :30], cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0].set_title("true time covariance (first 30)")
    im1 = axes[1].imshow(u_corr[:30, :30], cmap="RdBu_r", vmin=-1, vmax=1)
    axes[1].set_title("estimated U, normalized")
    err_v = (v_hat - v_corr) / np.maximum(np.abs(v_corr), 0.05)
    im2 = axes[2].imshow(err_v[:25, :25], cmap="RdBu_r", vmin=-2, vmax=2)
    axes[2].set_title("asset covariance relative error")
    for im, ax in zip([im0, im1, im2], axes):
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_cov_recovery.png"), dpi=140)
    plt.close(fig)

    results = {
        "T_scan": t_rows,
        "phi_scan": phi_rows,
        "portfolio": port_rows,
        "turnover": turn_rows,
        "regime": regime_rows,
        "time_recovery": {
            "lag1_hat": lag1,
            "lag1_true": 0.6,
            "lag5_hat": lag5,
            "lag5_true": 0.6 ** 5,
            "u_rel_err": rel_err(u_hat / np.trace(u_hat) * t, u_true / np.trace(u_true) * t),
        },
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
