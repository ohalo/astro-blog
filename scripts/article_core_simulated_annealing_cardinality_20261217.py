# -*- coding: utf-8 -*-
"""Simulated annealing for cardinality-constrained portfolio optimization.

The constraint ||w||_0 <= K makes mean-variance optimization combinatorial (non-convex).
For any chosen subset we solve the long-only max-Sharpe sub-problem by SLSQP, then let
simulated annealing search over subsets with swap moves and a Metropolis rule.

Five deterministic experiments:
  1) SA vs greedy vs exact enumeration on a small universe (the global optimum is known);
  2) initial temperature sweep - acceptance rises with T but a too-hot chain never settles;
  3) cooling schedule - on a harder universe slow cooling / reheating find better optima;
  4) cardinality K sweep - objective rises with diminishing returns, SA-greedy gap;
  5) estimation error - selecting on noisy in-sample means overstates the realizable Sharpe.

All seeds fixed; scipy SLSQP is deterministic; no wall-clock fields in results.json.
"""
import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "simulated-annealing-cardinality")
os.makedirs(_OUT, exist_ok=True)
SEED = 20261217


def make_market(n, seed, k=3):
    """Factor model: mu and covariance with realistic dispersion."""
    rng = np.random.default_rng(seed)
    B = rng.normal(size=(n, k)) * 0.12
    f_var = np.array([0.9, 0.6, 0.4])
    Sigma = B @ np.diag(f_var) @ B.T
    idio = rng.uniform(0.06, 0.16, size=n)
    Sigma += np.diag(idio ** 2)
    mu = 0.06 + B @ np.array([0.9, 0.5, 0.3]) + rng.normal(0, 0.012, size=n)
    return mu, Sigma


def subset_sharpe(mu, Sigma, subset):
    """Long-only max-Sharpe portfolio restricted to `subset`."""
    idx = list(subset)
    m = mu[idx]
    C = Sigma[np.ix_(idx, idx)]
    k = len(idx)

    def neg_sharpe(w):
        var = float(w @ C @ w)
        return -(float(m @ w) / np.sqrt(var)) if var > 1e-16 else 1e6

    cons = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
    res = minimize(neg_sharpe, np.ones(k) / k, method="SLSQP",
                   bounds=[(0.0, 1.0)] * k, constraints=cons,
                   options={"maxiter": 150, "ftol": 1e-10})
    w = np.clip(res.x, 0.0, None)
    sw = w.sum()
    if sw <= 0:
        return 0.0
    w = w / sw
    return float(w @ m / np.sqrt(max(float(w @ C @ w), 1e-16)))


def exact_best(mu, Sigma, n, K):
    best, best_set = -np.inf, None
    for comb in itertools.combinations(range(n), K):
        s = subset_sharpe(mu, Sigma, comb)
        if s > best:
            best, best_set = s, comb
    return best, best_set


def greedy_select(mu, Sigma, n, K):
    chosen = []
    for _ in range(K):
        best, best_add = -np.inf, None
        for j in range(n):
            if j in chosen:
                continue
            s = subset_sharpe(mu, Sigma, tuple(chosen + [j]))
            if s > best:
                best, best_add = s, j
        chosen.append(best_add)
    return subset_sharpe(mu, Sigma, tuple(chosen)), tuple(chosen)


def anneal(mu, Sigma, n, K, T0=0.08, alpha=0.995, n_iter=800, seed=SEED,
           reheat_every=0):
    """SA over subsets with one-asset swap moves + Metropolis acceptance."""
    rng = np.random.default_rng(seed)
    cur = sorted(rng.choice(n, size=K, replace=False).tolist())
    cur_v = subset_sharpe(mu, Sigma, cur)
    best, best_set = cur_v, cur
    T = T0
    accepts = 0
    trace = []
    for it in range(n_iter):
        if reheat_every and it % reheat_every == reheat_every - 1:
            T = T0 * 0.4
        out_idx = [j for j in range(n) if j not in cur]
        leave = int(rng.integers(K))
        enter = int(out_idx[rng.integers(len(out_idx))])
        cand = list(cur)
        cand[leave] = enter
        cand = sorted(cand)
        cand_v = subset_sharpe(mu, Sigma, cand)
        d = cand_v - cur_v
        if d >= 0 or rng.random() < np.exp(d / max(T, 1e-12)):
            cur, cur_v = cand, cand_v
            accepts += 1
            if cur_v > best:
                best, best_set = cur_v, cur
        trace.append(best)
        T *= alpha
    return {"best_sharpe": float(best), "final_sharpe": float(cur_v),
            "best_set": list(best_set), "accept_rate": float(accepts / n_iter),
            "trace": [float(x) for x in trace[:: max(1, n_iter // 40)]]}


def exp1_sa_vs_exact():
    n, K = 12, 4
    mu, Sigma = make_market(n, SEED + 1)
    exact_v, exact_set = exact_best(mu, Sigma, n, K)
    greedy_v, _ = greedy_select(mu, Sigma, n, K)
    sa = anneal(mu, Sigma, n, K, T0=0.10, alpha=0.997, n_iter=1200, seed=SEED + 2)
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.plot(sa["trace"], color="#c0392b", lw=1.8, label="SA best-so-far")
    ax.axhline(exact_v, ls="--", color="#1b7837", label="exact optimum")
    ax.axhline(greedy_v, ls=":", color="#2166ac", label="greedy")
    ax.set_xlabel("iteration (sampled)")
    ax.set_ylabel("in-sample max Sharpe")
    ax.set_title("Exp 1: SA reaches the exact optimum; greedy stops short")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_convergence.png"), dpi=130)
    plt.close(fig)
    return {"exact_sharpe": float(exact_v), "exact_set": list(exact_set),
            "greedy_sharpe": float(greedy_v),
            "sa_sharpe": sa["best_sharpe"], "sa_set": sa["best_set"],
            "sa_accept_rate": sa["accept_rate"],
            "sa_gap": float(exact_v - sa["best_sharpe"]),
            "greedy_gap": float(exact_v - greedy_v)}


def exp2_temperature():
    n, K = 16, 5
    mu, Sigma = make_market(n, SEED + 3)
    t0s = [0.001, 0.005, 0.02, 0.08, 0.3, 1.0]
    bests, finals, acc = [], [], []
    for t0 in t0s:
        r = anneal(mu, Sigma, n, K, T0=t0, alpha=0.996, n_iter=900,
                   seed=SEED + 4)
        bests.append(r["best_sharpe"])
        finals.append(r["final_sharpe"])
        acc.append(r["accept_rate"])
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.plot(t0s, bests, "o-", color="#c0392b", label="best-so-far Sharpe")
    ax.plot(t0s, finals, "D--", color="#8e44ad", label="final-chain Sharpe")
    ax2 = ax.twinx()
    ax2.plot(t0s, acc, "s:", color="#2166ac", label="acceptance rate")
    ax.set_xscale("log")
    ax.set_xlabel("initial temperature T0 (log scale)")
    ax.set_ylabel("max Sharpe", color="#c0392b")
    ax2.set_ylabel("acceptance rate", color="#2166ac")
    ax.set_title("Exp 2: temperature controls exploration, cooling still settles the chain")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_temperature.png"), dpi=130)
    plt.close(fig)
    return {"t0s": t0s, "best_sharpe": [float(x) for x in bests],
            "final_sharpe": [float(x) for x in finals],
            "accept_rates": [float(x) for x in acc],
            "cold_final": float(finals[0]), "hot_final": float(finals[-1]),
            "cold_accept": float(acc[0]), "hot_accept": float(acc[-1])}


def exp3_cooling():
    n, K = 22, 7
    mu, Sigma = make_market(n, SEED + 5)
    schedules = [("fast 0.97", 0.97, 0), ("medium 0.99", 0.99, 0),
                 ("slow 0.998", 0.998, 0), ("slow + reheat", 0.998, 150)]
    labels, bests, traces = [], [], []
    for name, alpha, reheat in schedules:
        r = anneal(mu, Sigma, n, K, T0=0.15, alpha=alpha, n_iter=1000,
                   seed=SEED + 6, reheat_every=reheat)
        labels.append(name)
        bests.append(r["best_sharpe"])
        traces.append(r["trace"])
    colors = ["#2166ac", "#7f8c8d", "#c0392b", "#8e44ad"]
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    for lab, tr, c in zip(labels, traces, colors):
        ax.plot(tr, color=c, lw=1.4, label=lab)
    ax.set_xlabel("iteration (sampled)")
    ax.set_ylabel("best Sharpe so far")
    ax.set_title("Exp 3: on this smooth landscape fast cooling already suffices")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_cooling.png"), dpi=130)
    plt.close(fig)
    return {"schedules": labels, "sharpe": [float(x) for x in bests],
            "best_schedule": labels[int(np.argmax(bests))],
            "fast_sharpe": float(bests[0]), "slow_sharpe": float(bests[2])}


def exp4_cardinality():
    n = 18
    mu, Sigma = make_market(n, SEED + 7)
    ks = list(range(1, 11))
    sa_v, gr_v = [], []
    for K in ks:
        sa = anneal(mu, Sigma, n, K, T0=0.10, alpha=0.996,
                    n_iter=700, seed=SEED + 8)
        gr, _ = greedy_select(mu, Sigma, n, K)
        sa_v.append(sa["best_sharpe"])
        gr_v.append(gr)
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.plot(ks, sa_v, "o-", color="#c0392b", label="simulated annealing")
    ax.plot(ks, gr_v, "s--", color="#2166ac", label="greedy forward")
    ax.set_xlabel("cardinality K (number of held names)")
    ax.set_ylabel("in-sample max Sharpe")
    ax.set_title("Exp 4: more names help, with diminishing returns")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_cardinality.png"), dpi=130)
    plt.close(fig)
    return {"ks": ks, "sa_sharpe": [float(x) for x in sa_v],
            "greedy_sharpe": [float(x) for x in gr_v],
            "mean_gap": float(np.mean(np.array(sa_v) - np.array(gr_v))),
            "gain_k1_to_k4": float(sa_v[3] - sa_v[0]),
            "gain_k6_to_k10": float(sa_v[9] - sa_v[5])}


def exp5_sample_error():
    n, K = 16, 4
    mu_true, Sigma_true = make_market(n, SEED + 9)
    rng = np.random.default_rng(SEED + 10)
    sample_sizes = [20, 60, 200, 2000]
    in_sharpes, true_sharpes = [], []
    for T in sample_sizes:
        R = rng.multivariate_normal(mu_true, Sigma_true, size=T)
        mu_hat = R.mean(axis=0)
        Sigma_hat = np.cov(R, rowvar=False)
        sa = anneal(mu_hat, Sigma_hat, n, K, T0=0.12, alpha=0.996,
                    n_iter=600, seed=SEED + 11)
        subset = sa["best_set"]
        in_sharpes.append(subset_sharpe(mu_hat, Sigma_hat, tuple(subset)))
        true_sharpes.append(subset_sharpe(mu_true, Sigma_true, tuple(subset)))
    ew = np.ones(n) / n
    ew_true = float(ew @ mu_true / np.sqrt(float(ew @ Sigma_true @ ew)))
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    x = np.arange(len(sample_sizes))
    ax.plot(x, in_sharpes, "o-", color="#c0392b", label="in-sample (on estimates)")
    ax.plot(x, true_sharpes, "s--", color="#1b7837", label="realized (true params)")
    ax.axhline(ew_true, ls=":", color="#2166ac", label="equal-weight (true params)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in sample_sizes])
    ax.set_xlabel("estimation window length (days)")
    ax.set_ylabel("Sharpe ratio")
    ax.set_title("Exp 5: short samples inflate the selected portfolio's Sharpe")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_sample_error.png"), dpi=130)
    plt.close(fig)
    return {"sample_sizes": sample_sizes,
            "in_sample_sharpe": [float(v) for v in in_sharpes],
            "true_sharpe": [float(v) for v in true_sharpes],
            "equal_weight_true_sharpe": ew_true,
            "gap_short": float(in_sharpes[0] - true_sharpes[0]),
            "gap_long": float(in_sharpes[-1] - true_sharpes[-1])}


def main():
    results = {"exp1": exp1_sa_vs_exact(), "exp2": exp2_temperature(),
               "exp3": exp3_cooling(), "exp4": exp4_cardinality(),
               "exp5": exp5_sample_error()}
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
