# -*- coding: utf-8 -*-
"""Multiplicative weights (Hedge) for aggregating strategy experts.

Deterministic switching-regime experiment: regret, learning-rate choice,
collective expert failure, randomized vs deterministic weighting and
turnover costs. Running this file regenerates five figures and results.json
under public/images/multiplicative-weights-expert-advice/.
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
                    "public", "images", "multiplicative-weights-expert-advice")
os.makedirs(_OUT, exist_ok=True)

SEED = 20261214
T = 1200
N_EXP = 5
EXPERT_NAMES = ["mom20", "rev20", "trend60", "carry_long", "carry_short"]
BLOCK = 300
DRIFTS = np.array([0.0030, -0.0030, 0.0035, -0.0025])
SIG = 0.010
CONTEXT = 60


def make_losses(seed=SEED, common_fail=False):
    """Binary direction loss in [0,1] for five simple experts."""
    r = np.random.default_rng(seed)
    ret = np.empty(T)
    for t in range(T):
        drift = DRIFTS[min(t // BLOCK, len(DRIFTS) - 1)]
        ret[t] = r.normal(drift, SIG)
    sign = np.sign(ret)
    pred = np.zeros((T, N_EXP))
    for t in range(CONTEXT, T):
        pred[t, 0] = np.sign(np.sum(ret[t - 20:t]))
        pred[t, 1] = -pred[t, 0]
        pred[t, 2] = np.sign(np.sum(ret[t - 60:t]))
        pred[t, 3] = 1.0
        pred[t, 4] = -1.0
    loss = 0.5 * (1.0 - pred * sign[:, None])
    loss[:CONTEXT] = 0.5
    if common_fail:
        # A synchronized shock: every expert is wrong on the same 80% of days.
        bad = r.random(T) < 0.80
        loss[bad] = 1.0
    return ret, loss


def mwu_run(loss, eta, randomized=False, seed=SEED, cost=0.0):
    """Return average loss, realized loss, turnover and weight trace."""
    t, n = loss.shape
    w = np.ones(n) / n
    p_hist = np.empty((t, n))
    realized = np.empty(t)
    avg = np.empty(t)
    for i in range(t):
        p_hist[i] = w
        avg[i] = float(w @ loss[i])
        if randomized:
            rr = np.random.default_rng(seed + i)
            pick = rr.choice(n, p=w)
            realized[i] = loss[i, pick]
        else:
            realized[i] = avg[i]
        w = w * np.exp(-eta * loss[i])
        w /= w.sum()
    turnover = float(np.mean(np.sum(np.abs(np.diff(p_hist, axis=0)), axis=1)))
    net = float(avg.mean() + cost * turnover)
    ent = -np.sum(p_hist * np.log(np.maximum(p_hist, 1e-300)), axis=1)
    eff = float(np.mean(np.exp(ent)))
    return {
        "avg_loss": float(avg.mean()),
        "realized_loss": float(realized.mean()),
        "cum_avg": float(avg.sum()),
        "cum_realized": float(realized.sum()),
        "turnover": turnover,
        "net": net,
        "effective_experts": eff,
        "p_hist": p_hist,
        "avg_trace": np.cumsum(avg),
    }


def best_fixed(loss):
    c = loss.sum(axis=0)
    return float(c.min()), float(c.max()), int(np.argmin(c))


def exp1_regret():
    ret, loss = make_losses()
    eta = float(np.sqrt(2.0 * np.log(N_EXP) / T))
    m = mwu_run(loss, eta)
    best, worst, idx = best_fixed(loss)
    uni = float(loss.mean())
    bound = np.log(N_EXP) / eta + 0.5 * eta * T
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(m["avg_trace"], label="MWU average loss")
    ax.plot(np.cumsum(np.full(T, uni)), ls="--", label="uniform")
    ax.axhline(best, color="#2a7f62", lw=1.4, label="best fixed expert")
    ax.set_xlabel("Period")
    ax.set_ylabel("Cumulative loss")
    ax.set_title("MWU tracks the best expert in a switching world")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_regret_path.png"), dpi=150)
    plt.close(fig)
    return {
        "eta_opt": eta,
        "mwu_cum": m["cum_avg"],
        "uniform_cum": uni * T,
        "best_fixed_cum": best,
        "best_expert": EXPERT_NAMES[idx],
        "worst_fixed_cum": worst,
        "regret": m["cum_avg"] - best,
        "theoretical_bound": float(bound),
        "bound_holds": bool(m["cum_avg"] - best <= bound),
    }


def exp2_eta_sweep():
    ret, loss = make_losses()
    best, _, _ = best_fixed(loss)
    etas = [0.005, 0.01, 0.03, 0.06, 0.12, 0.30, 1.00, 3.00]
    rows = {}
    for e in etas:
        m = mwu_run(loss, e)
        rows[str(e)] = {
            "eta": e,
            "regret": m["cum_avg"] - best,
            "avg_loss": m["avg_loss"],
            "turnover": m["turnover"],
            "effective_experts": m["effective_experts"],
        }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(etas, [rows[str(e)]["regret"] for e in etas], marker="o", color="#235789")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Learning rate eta (log scale)")
    axes[0].set_ylabel("Regret vs best fixed expert")
    axes[0].set_title("Interior optimum, collapse at large eta")
    axes[0].grid(alpha=0.2)
    axes[1].plot(etas, [rows[str(e)]["effective_experts"] for e in etas],
                 marker="s", color="#b03a3a", label="effective experts")
    axes[1].plot(etas, [rows[str(e)]["turnover"] for e in etas],
                 marker="^", color="#b06b3a", label="turnover")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Learning rate eta (log scale)")
    axes[1].set_ylabel("Count / per-period turnover")
    axes[1].set_title("Large eta spends the whole budget on one expert")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_eta_sweep.png"), dpi=150)
    plt.close(fig)
    return rows


def exp3_collective_failure():
    ret, loss = make_losses(common_fail=True)
    best, worst, _ = best_fixed(loss)
    eta = float(np.sqrt(2.0 * np.log(N_EXP) / T))
    m = mwu_run(loss, eta)
    cash = 0.5
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(m["avg_trace"], label="MWU")
    ax.plot(np.cumsum(np.full(T, cash)), ls="--", color="0.4", label="flat cash (0.5)")
    ax.axhline(best, color="#2a7f62", lw=1.4, label="best fixed expert")
    ax.set_xlabel("Period")
    ax.set_ylabel("Cumulative loss")
    ax.set_title("Small regret, terrible absolute outcome")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_collective_failure.png"), dpi=150)
    plt.close(fig)
    return {
        "mwu_avg_loss": m["avg_loss"],
        "best_fixed_loss": best / T,
        "cash_loss": cash,
        "regret": m["cum_avg"] - best,
        "excess_over_cash": m["avg_loss"] - cash,
        "worst_fixed_loss": worst / T,
    }


def exp4_randomized_vs_average():
    ret, loss = make_losses()
    best, _, _ = best_fixed(loss)
    eta = float(np.sqrt(2.0 * np.log(N_EXP) / T))
    det = mwu_run(loss, eta, randomized=False)
    sims = []
    for j in range(240):
        m = mwu_run(loss, eta, randomized=True, seed=SEED + 5000 + j)
        sims.append(m["cum_realized"] - best)
    sims = np.array(sims)
    det_reg = det["cum_avg"] - best
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.hist(sims, bins=32, color="#6b8fb0", edgecolor="white")
    ax.axvline(det_reg, color="#b03a3a", lw=1.6, label="deterministic average")
    ax.set_xlabel("Realized regret vs best fixed expert")
    ax.set_ylabel("Frequency")
    ax.set_title("Randomized Hedge: expected regret, noisy outcome")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_randomized_regret.png"), dpi=150)
    plt.close(fig)
    return {
        "deterministic_regret": float(det_reg),
        "randomized_mean_regret": float(sims.mean()),
        "randomized_sd": float(sims.std(ddof=1)),
        "q05": float(np.quantile(sims, 0.05)),
        "q95": float(np.quantile(sims, 0.95)),
        "p_beat_uniform": float(np.mean(sims < 0.5 * T - best)),
        "p_negative_regret": float(np.mean(sims < 0)),
    }


def exp5_turnover_cost():
    ret, loss = make_losses()
    best, _, _ = best_fixed(loss)
    etas = [0.005, 0.01, 0.03, 0.06, 0.12, 0.30, 1.00]
    costs = [0.0, 0.05, 0.20]
    rows = {}
    for c in costs:
        key = str(c)
        entries = {}
        for e in etas:
            m = mwu_run(loss, e, cost=c)
            entries[str(e)] = {
                "net": m["net"],
                "loss": m["avg_loss"],
                "turnover": m["turnover"],
                "regret": m["cum_avg"] - best,
            }
        imin = int(np.argmin([entries[str(e)]["net"] for e in etas]))
        rows[key] = {"by_eta": entries, "eta_min_net": etas[imin],
                     "min_net": entries[str(etas[imin])]["net"]}
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for c, color in zip(costs, ["#235789", "#2a7f62", "#b03a3a"]):
        ax.plot(etas, [rows[str(c)]["by_eta"][str(e)]["net"] for e in etas],
                marker="o", ms=3.5, color=color, label="cost = %.2f" % c)
    ax.set_xscale("log")
    ax.set_xlabel("Learning rate eta (log scale)")
    ax.set_ylabel("Average loss + cost * turnover")
    ax.set_title("Turnover cost pushes the optimum learning rate down")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_turnover_cost.png"), dpi=150)
    plt.close(fig)
    return rows


def main():
    results = {
        "exp1_regret": exp1_regret(),
        "exp2_eta_sweep": exp2_eta_sweep(),
        "exp3_collective_failure": exp3_collective_failure(),
        "exp4_randomized_vs_average": exp4_randomized_vs_average(),
        "exp5_turnover_cost": exp5_turnover_cost(),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
