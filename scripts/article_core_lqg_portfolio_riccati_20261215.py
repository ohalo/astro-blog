# -*- coding: utf-8 -*-
"""Discrete-time LQG portfolio control with a discounted algebraic Riccati equation.

State x=[w_{t-1}; s_t], control u=w_t, reward u'N x - 0.5(x'Qx+u'Ru).
Baselines: myopic mean-variance, rolling mean-variance, equal weight.
Experiments: transaction-cost scan, signal-persistence scan, equity paths,
and parameter-estimation mismatch. All paths use fixed random seeds.
"""
import os
import json

import numpy as np
from scipy.linalg import solve_discrete_are
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "lqg-portfolio-riccati")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.unicode_minus": False, "figure.dpi": 115})

N_ASSET = 3
RHO = 0.90
SIG_R = 0.01
KAPPA = 0.20
LAMBDA = 10.0
BETA = 0.999
SIG_S = 0.0005
C_COST = 1e-3
T_STEPS = 20000
BURN = 2000

SIGMA = SIG_R ** 2 * ((1 - KAPPA) * np.eye(N_ASSET)
                      + KAPPA * np.ones((N_ASSET, N_ASSET)))
ETA_SD = SIG_S * np.sqrt(1 - RHO ** 2)
CHOLESKY = np.linalg.cholesky(SIGMA)


def riccati_gain(cost, rho=RHO, sigma=SIGMA):
    n = N_ASSET
    A = np.zeros((2 * n, 2 * n))
    A[n:, n:] = rho * np.eye(n)
    B = np.zeros((2 * n, n))
    B[:n, :] = np.eye(n)
    Q = cost * np.block([[np.eye(n), np.zeros((n, n))],
                         [np.zeros((n, n)), np.zeros((n, n))]])
    Rmat = LAMBDA * sigma + cost * np.eye(n)
    Ncross = np.hstack([cost * np.eye(n), np.eye(n)])
    a, b = np.sqrt(BETA) * A, np.sqrt(BETA) * B
    P = solve_discrete_are(a, b, Q, Rmat, s=-Ncross.T)
    K = -np.linalg.solve(Rmat + b.T @ P @ b, b.T @ P @ a - Ncross)
    return K, P


def dare_residual(cost, rho=RHO, sigma=SIGMA):
    n = N_ASSET
    A = np.zeros((2 * n, 2 * n))
    A[n:, n:] = rho * np.eye(n)
    B = np.zeros((2 * n, n))
    B[:n, :] = np.eye(n)
    Q = cost * np.block([[np.eye(n), np.zeros((n, n))],
                         [np.zeros((n, n)), np.zeros((n, n))]])
    Rmat = LAMBDA * sigma + cost * np.eye(n)
    Ncross = np.hstack([cost * np.eye(n), np.eye(n)])
    a, b = np.sqrt(BETA) * A, np.sqrt(BETA) * B
    P = solve_discrete_are(a, b, Q, Rmat, s=-Ncross.T)
    lhs = a.T @ P @ a - P + Q
    lhs -= (a.T @ P @ b - Ncross.T) @ np.linalg.solve(
        Rmat + b.T @ P @ b, b.T @ P @ a - Ncross)
    return float(np.max(np.abs(lhs)))


def simulate(K=None, cost=C_COST, rho=RHO, seed=7, policy="lqg",
             t_steps=T_STEPS, burn=BURN, window=60):
    rng = np.random.default_rng(seed)
    eta_sd = SIG_S * np.sqrt(1 - rho ** 2)
    s = np.zeros(N_ASSET)
    w = np.zeros(N_ASSET)
    pnl, gross, turnover, weights = [], [], [], []
    history = []
    for _ in range(t_steps):
        if policy == "lqg":
            u = K @ np.concatenate([w, s])
        elif policy == "myopic":
            u = np.linalg.solve(LAMBDA * SIGMA, s)
        elif policy == "rolling":
            if len(history) >= window:
                block = np.array(history[-window:])
                mu = block.mean(axis=0)
                cov = np.cov(block.T) + 1e-9 * np.eye(N_ASSET)
                u = np.clip(np.linalg.solve(LAMBDA * cov, mu), -5.0, 5.0)
            else:
                u = np.zeros(N_ASSET)
        else:
            u = np.ones(N_ASSET) / N_ASSET
        eps = CHOLESKY @ rng.standard_normal(N_ASSET)
        r = s + eps
        g = float(u @ r)
        net = g - 0.5 * cost * float(np.sum((u - w) ** 2))
        pnl.append(net)
        gross.append(g)
        turnover.append(float(np.sum(np.abs(u - w))))
        weights.append(float(u[0]))
        history.append(r.copy())
        w = u
        s = rho * s + eta_sd * rng.standard_normal(N_ASSET)
    pnl = np.array(pnl)
    gross = np.array(gross)
    part = pnl[burn:]
    equity = np.cumprod(1.0 + part)
    peak = np.maximum.accumulate(equity)
    drawdown = (peak - equity) / peak
    return {
        "sharpe": float(part.mean() / part.std() * np.sqrt(252)),
        "gross_sharpe": float(gross[burn:].mean() / gross[burn:].std() * np.sqrt(252)),
        "turnover": float(np.mean(turnover[burn:])),
        "max_drawdown": float(drawdown.max()),
        "equity": equity,
        "weights": np.array(weights),
    }


def main():
    costs = [0.0, 1e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
    cost_scan = []
    for c in costs:
        k, _ = riccati_gain(c)
        lqg = simulate(K=k, cost=c)
        myo = simulate(cost=c, policy="myopic")
        roll = simulate(cost=c, policy="rolling")
        cost_scan.append([c, lqg["sharpe"], myo["sharpe"], roll["sharpe"],
                          lqg["turnover"], myo["turnover"]])

    fig, ax1 = plt.subplots(figsize=(7.0, 3.9))
    ax1.plot(costs, [r[1] for r in cost_scan], "o-", color="#1565c0", label="LQG")
    ax1.plot(costs, [r[2] for r in cost_scan], "s--", color="#ef6c00", label="myopic MV")
    ax1.plot(costs, [r[3] for r in cost_scan], "^:", color="#616161", label="rolling MV")
    ax1.set_xscale("symlog", linthresh=1e-5)
    ax1.set_xlabel("quadratic cost coefficient c")
    ax1.set_ylabel("annualized net Sharpe ratio")
    ax2 = ax1.twinx()
    ax2.plot(costs, [r[4] for r in cost_scan], "D-", color="#c62828",
             ms=4, label="LQG turnover")
    ax2.plot(costs, [r[5] for r in cost_scan], "D--", color="#f9a825",
             ms=4, label="myopic turnover")
    ax2.set_ylabel("mean daily L1 turnover")
    ax1.set_title("Cost scan: net Sharpe and turnover")
    ax1.legend(loc="lower left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_cost_scan.png"))
    plt.close(fig)

    rhos = [0.0, 0.3, 0.6, 0.9, 0.98]
    rho_scan = []
    for rho in rhos:
        k, _ = riccati_gain(C_COST, rho=rho)
        lqg = simulate(K=k, rho=rho)
        myo = simulate(rho=rho, policy="myopic")
        rho_scan.append([rho, lqg["sharpe"], myo["sharpe"],
                         lqg["turnover"], myo["turnover"]])

    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ax.plot([r[0] for r in rho_scan], [r[1] for r in rho_scan],
            "o-", color="#1565c0", label="LQG")
    ax.plot([r[0] for r in rho_scan], [r[2] for r in rho_scan],
            "s--", color="#ef6c00", label="myopic MV")
    ax.set_xlabel("signal persistence rho")
    ax.set_ylabel("annualized net Sharpe ratio")
    ax.set_title("Signal decay removes the absolute edge")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_signal_persistence.png"))
    plt.close(fig)

    k_opt, _ = riccati_gain(C_COST)
    paths = {
        "lqg": simulate(K=k_opt),
        "myopic": simulate(policy="myopic"),
        "rolling": simulate(policy="rolling"),
        "equal": simulate(policy="equal"),
    }
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.4), sharex=True)
    for name, color in [("lqg", "#1565c0"), ("myopic", "#ef6c00"),
                        ("rolling", "#616161"), ("equal", "#7b1fa2")]:
        axes[0].plot(paths[name]["equity"], color=color, lw=1.0, label=name)
    axes[0].set_ylabel("terminal wealth (log scale)")
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Net-of-cost equity paths, 18k evaluated periods")
    for name, color in [("lqg", "#1565c0"), ("myopic", "#ef6c00"),
                        ("rolling", "#616161")]:
        eq = paths[name]["equity"]
        peak = np.maximum.accumulate(eq)
        axes[1].plot((peak - eq) / peak, color=color, lw=1.0, label=name)
    axes[1].set_xlabel("evaluated period")
    axes[1].set_ylabel("drawdown")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_equity_paths.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    ax.plot(paths["lqg"]["weights"][BURN:BURN + 400], color="#1565c0",
            lw=1.0, label="LQG weight")
    ax.plot(paths["myopic"]["weights"][BURN:BURN + 400], color="#ef6c00",
            lw=1.0, alpha=0.8, label="myopic weight")
    ax.axhline(0.0, color="#424242", lw=0.6)
    ax.set_xlabel("evaluated period")
    ax.set_ylabel("first-asset portfolio weight")
    ax.set_title("Riccati feedback damps the myopic position swings")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_weight_paths.png"))
    plt.close(fig)

    rng = np.random.default_rng(11)
    s = np.zeros(N_ASSET)
    s_hist, r_hist = [], []
    for _ in range(6000):
        s_hist.append(s.copy())
        r = s + CHOLESKY @ rng.standard_normal(N_ASSET)
        r_hist.append(r.copy())
        s = RHO * s + ETA_SD * rng.standard_normal(N_ASSET)
    sh, rh = np.array(s_hist), np.array(r_hist)
    windows = [20, 60, 250, 1000, 3000]
    mismatch = []
    for w in windows:
        x, y = sh[-w - 1:-1], sh[-w:]
        rho_hat = float(np.sum(x * y) / np.sum(x * x))
        resid = rh[-w:] - x
        sig_hat = resid.T @ resid / w
        k_hat, _ = riccati_gain(C_COST, rho=rho_hat, sigma=sig_hat)
        out = simulate(K=k_hat)
        mismatch.append([w, rho_hat, out["sharpe"]])

    fig, ax1 = plt.subplots(figsize=(6.8, 3.8))
    ax1.semilogx([r[0] for r in mismatch], [r[2] for r in mismatch],
                 "o-", color="#1565c0")
    ax1.axhline(paths["lqg"]["sharpe"], color="#1565c0", ls="--", lw=0.9)
    ax1.set_xlabel("estimation window (periods)")
    ax1.set_ylabel("net Sharpe ratio")
    ax2 = ax1.twinx()
    ax2.semilogx([r[0] for r in mismatch], [r[1] for r in mismatch],
                 "s--", color="#c62828")
    ax2.axhline(RHO, color="#c62828", ls=":", lw=0.9)
    ax2.set_ylabel("estimated rho")
    ax1.set_title("Parameter estimation mismatch")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_estimation_mismatch.png"))
    plt.close(fig)

    results = {
        "parameters": {
            "n_assets": N_ASSET, "rho": RHO, "lambda": LAMBDA,
            "beta": BETA, "cost": C_COST, "signal_sd": SIG_S,
            "return_sd": SIG_R, "correlation": KAPPA,
        },
        "myopic_gain_signal_block": riccati_gain(0.0)[0][:, N_ASSET:].tolist(),
        "optimal_gain_signal_block": k_opt[:, N_ASSET:].tolist(),
        "riccati_residual": dare_residual(C_COST),
        "cost_scan": [[float(a), float(b), float(c), float(d), float(e), float(f)]
                      for a, b, c, d, e, f in cost_scan],
        "rho_scan": [[float(a), float(b), float(c), float(d), float(e)]
                     for a, b, c, d, e in rho_scan],
        "baseline": {name: {"sharpe": paths[name]["sharpe"],
                            "turnover": paths[name]["turnover"],
                            "max_drawdown": paths[name]["max_drawdown"]}
                     for name in paths},
        "mismatch": [[int(a), float(b), float(c)] for a, b, c in mismatch],
        "oracle_sharpe": paths["lqg"]["sharpe"],
    }
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, sort_keys=True))


if __name__ == "__main__":
    main()
