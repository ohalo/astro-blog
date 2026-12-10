# -*- coding: utf-8 -*-
"""Deterministic data source for the Gittins-index bandit article.

Computes the Bernoulli Beta(1,1) Gittins table by a retirement-option
dynamic program, then compares index, Thompson, greedy and epsilon-greedy
allocation under common reward draws. Writes five figures and results.json.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "gittins-index-discounted-bandit-allocation")
os.makedirs(_OUT, exist_ok=True)

SEED = 20261210
MAXN = 340
GRID = 400
TABLE_CACHE = {}


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, name), dpi=150)
    plt.close(fig)


def _continuation(gamma, max_n, lam):
    """Scaled value W=(1-gamma)V and continuation term for a fixed retirement rate."""
    w = np.zeros((max_n + 1, max_n + 1))
    c = np.zeros_like(w)
    for n in range(max_n, -1, -1):
        a = np.arange(n + 1)
        b = n - a
        p = np.where(n > 0, a / max(n, 1), 0.5)
        if n == max_n:
            w[a, b] = p
            c[a, b] = p
        else:
            cont = (1.0 - gamma) * p + gamma * (p * w[a + 1, b] + (1.0 - p) * w[a, b + 1])
            c[a, b] = cont
            w[a, b] = np.maximum(lam, cont)
    return c


def gittins_table(gamma, max_n=MAXN, grid=GRID):
    """Index = lambda where continuation equals the retirement rate lambda."""
    lo = np.zeros((max_n + 1, max_n + 1))
    hi = np.ones_like(lo)
    for lam in np.linspace(0.0, 1.0, grid):
        c = _continuation(gamma, max_n, lam)
        up = c > lam
        lo = np.where(up & (lam > lo), lam, lo)
        hi = np.where((~up) & (lam < hi), lam, hi)
    return (lo + hi) / 2.0


def get_table(gamma):
    if gamma not in TABLE_CACHE:
        TABLE_CACHE[gamma] = gittins_table(gamma)
    return TABLE_CACHE[gamma]


def _index_of(tab, a, b, gamma):
    if a + b > MAXN:
        return a / (a + b)
    return float(tab[a, b])


def _run_bandit(policies, true_p, horizon, reps, gamma, seed, pulls_per_step=1):
    """Common rewards, common arm permutations, random tie-breaks across policies."""
    k = len(true_p)
    rng = np.random.default_rng(seed)
    u_all = rng.random((reps, horizon, k))
    perm_all = np.array([rng.permutation(k) for _ in range(reps)])
    thompson_rng = np.random.default_rng(seed + 101)
    tie_rng = np.random.default_rng(seed + 202)
    eps_rng = np.random.default_rng(seed + 303)
    tab = get_table(gamma)
    weights = gamma ** np.arange(horizon)
    out = {}
    for pol in policies:
        regret = np.empty(reps)
        share = np.empty(reps)
        for rep in range(reps):
            p = np.asarray(true_p)[perm_all[rep]]
            best = int(np.argmax(p))
            u = u_all[rep]
            a = np.ones(k, dtype=int)
            b = np.ones(k, dtype=int)
            rr = 0.0
            hits = 0
            for t in range(horizon):
                if pol == "gittins":
                    scores = np.array([_index_of(tab, a[i], b[i], gamma) for i in range(k)])
                elif pol == "thompson":
                    scores = thompson_rng.beta(a, b)
                else:
                    scores = a / (a + b)
                scores = scores + 1e-12 * tie_rng.random(k)
                if pol == "eps":
                    chosen = []
                    for j in range(pulls_per_step):
                        if eps_rng.random() < 0.10:
                            jj = int(eps_rng.integers(k))
                        else:
                            jj = int(np.argmax(scores))
                        while jj in chosen:
                            jj = (jj + 1) % k
                        chosen.append(jj)
                    chosen = np.array(chosen)
                else:
                    chosen = np.argsort(-scores, kind="stable")[:pulls_per_step]
                for arm in chosen:
                    reward = float(u[t, arm] < p[arm])
                    rr += weights[t] * (max(true_p) - p[arm])
                    if arm == best:
                        hits += 1
                    if reward > 0.5:
                        a[arm] += 1
                    else:
                        b[arm] += 1
            regret[rep] = rr
            share[rep] = hits / (horizon * pulls_per_step)
        out[pol] = {"regret": regret, "share": share}
    return out


def exp1_index_table():
    tab = get_table(0.95)
    states = [(1, 1), (2, 1), (5, 1), (1, 5), (10, 2), (20, 2)]
    vals = [_index_of(tab, a, b, 0.95) for a, b in states]
    aa = np.arange(1, 16)
    inc = [_index_of(tab, int(a), 1, 0.95) for a in aa]
    dec = [_index_of(tab, 1, int(b), 0.95) for b in aa]
    mean_line = [a / (a + 1) for a in aa]
    violations = sum(1 for i in range(len(aa) - 1) if inc[i + 1] < inc[i] - 1e-12)
    violations += sum(1 for i in range(len(aa) - 1) if dec[i + 1] > dec[i] + 1e-12)
    above = sum(1 for i in range(len(aa)) if inc[i] < mean_line[i] - 1e-12)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    grid = np.full((20, 20), np.nan)
    for a in range(1, 21):
        for b in range(1, 21):
            grid[a - 1, b - 1] = _index_of(tab, a, b, 0.95)
    im = axes[0].imshow(grid, origin="lower", cmap="viridis", vmin=0.3, vmax=1.0)
    axes[0].set_xlabel("posterior failures b")
    axes[0].set_ylabel("posterior successes a")
    axes[0].set_title("Gittins index, gamma=0.95")
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    axes[1].plot(aa, inc, "o-", label="index at (a,1)")
    axes[1].plot(aa, dec, "s-", label="index at (1,b)")
    axes[1].plot(aa, mean_line, "--", color="grey", label="posterior mean at (a,1)")
    axes[1].set_xlabel("posterior count")
    axes[1].set_ylabel("index / posterior mean")
    axes[1].set_title("Index beats the naive posterior mean")
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].grid(alpha=0.2)
    _save(fig, "fig1_index_table.png")
    return {
        "gamma": 0.95,
        "states": [list(s) for s in states],
        "index_values": vals,
        "posterior_means": [a / (a + b) for a, b in states],
        "index_at_1_1": vals[0],
        "monotonicity_violations": violations,
        "index_below_mean_violations": above,
        "index_at_a10_b1": inc[9],
        "index_at_a1_b10": dec[9],
    }


def exp2_policy_comparison():
    p = [0.08, 0.22, 0.38, 0.55]
    r = _run_bandit(["gittins", "thompson", "greedy", "eps"], p, 200, 800, 0.95, SEED + 1)
    names = ["gittins", "thompson", "greedy", "eps"]
    means = [float(np.mean(r[n]["regret"])) for n in names]
    sds = [float(np.std(r[n]["regret"], ddof=1)) for n in names]
    shares = [float(np.mean(r[n]["share"])) for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    x = np.arange(len(names))
    axes[0].bar(x, means, yerr=sds, capsize=4, color=["#2b6cb0", "#4c9f70", "#c05621", "#805ad5"])
    axes[0].set_xticks(x, ["Gittins", "Thompson", "greedy", "eps=0.1"])
    axes[0].set_ylabel("discounted regret")
    axes[0].set_title("Common reward draws, 800 runs, T=200")
    axes[0].grid(alpha=0.2, axis="y")
    axes[1].bar(x, shares, color=["#2b6cb0", "#4c9f70", "#c05621", "#805ad5"])
    axes[1].set_xticks(x, ["Gittins", "Thompson", "greedy", "eps=0.1"])
    axes[1].set_ylabel("share of pulls on best arm")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Exploration is paid for by regret")
    axes[1].grid(alpha=0.2, axis="y")
    _save(fig, "fig2_policy_comparison.png")
    return {
        "true_p": p,
        "horizon": 200,
        "reps": 800,
        "policies": names,
        "mean_discounted_regret": means,
        "sd_discounted_regret": sds,
        "best_arm_share": shares,
        "gittins_over_thompson": means[0] / means[1],
    }


def exp3_discount_scan():
    gammas = [0.8, 0.9, 0.95, 0.99]
    p = [0.08, 0.22, 0.38, 0.55]
    idx11 = []
    regrets = []
    shares = []
    for g in gammas:
        idx11.append(_index_of(get_table(g), 1, 1, g))
        r = _run_bandit(["gittins"], p, 200, 400, g, SEED + 2)
        regrets.append(float(np.mean(r["gittins"]["regret"])))
        shares.append(float(np.mean(r["gittins"]["share"])))
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    axes[0].plot(gammas, idx11, "o-", color="#2b6cb0")
    axes[0].set_xlabel("discount gamma")
    axes[0].set_ylabel("index at Beta(1,1)")
    axes[0].set_title("Longer horizon raises the option value")
    axes[0].grid(alpha=0.2)
    axes[1].plot(gammas, regrets, "s-", color="#c05621")
    axes[1].set_xlabel("discount gamma")
    axes[1].set_ylabel("discounted regret")
    axes[1].set_title("Same policy, different evaluation horizon")
    axes[1].grid(alpha=0.2)
    _save(fig, "fig3_discount_scan.png")
    return {
        "gammas": gammas,
        "index_at_1_1": idx11,
        "mean_discounted_regret": regrets,
        "best_arm_share": shares,
        "effective_horizons": [1.0 / (1.0 - g) for g in gammas],
    }


def exp4_arm_count_scan():
    counts = [2, 5, 10, 20]
    rows = []
    for k in counts:
        p = [0.05 + 0.90 * (k - 1 - i) / max(k - 1, 1) for i in range(k)]
        r = _run_bandit(["gittins", "thompson", "greedy"], p, 240, 400, 0.95, SEED + 3)
        rows.append({
            "k": k,
            "mean_discounted_regret": [float(np.mean(r[n]["regret"])) for n in ["gittins", "thompson", "greedy"]],
            "best_arm_share": [float(np.mean(r[n]["share"])) for n in ["gittins", "thompson", "greedy"]],
        })
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    xs = np.arange(len(counts))
    for j, (lab, col) in enumerate([("Gittins", "#2b6cb0"), ("Thompson", "#4c9f70"), ("greedy", "#c05621")]):
        axes[0].plot(xs, [row["mean_discounted_regret"][j] for row in rows], "o-", label=lab, color=col)
        axes[1].plot(xs, [row["best_arm_share"][j] for row in rows], "s-", label=lab, color=col)
    axes[0].set_xticks(xs, [str(c) for c in counts])
    axes[0].set_xlabel("number of arms")
    axes[0].set_ylabel("discounted regret")
    axes[0].set_title("More arms, more exploration cost")
    axes[1].set_xticks(xs, [str(c) for c in counts])
    axes[1].set_xlabel("number of arms")
    axes[1].set_ylabel("best-arm pull share")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Identification degrades with K")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=9)
    _save(fig, "fig4_arm_count.png")
    return {"by_k": rows}


def exp5_parallel_allocation():
    p = [0.10 + 0.10 * i for i in range(8)]
    r = _run_bandit(["gittins", "thompson", "greedy"], p, 200, 400, 0.95, SEED + 4, pulls_per_step=2)
    names = ["gittins", "thompson", "greedy"]
    means = [float(np.mean(r[n]["regret"])) for n in names]
    sds = [float(np.std(r[n]["regret"], ddof=1)) for n in names]
    shares = [float(np.mean(r[n]["share"])) for n in names]
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    x = np.arange(3)
    ax.bar(x, means, yerr=sds, capsize=4, color=["#2b6cb0", "#4c9f70", "#c05621"])
    ax.set_xticks(x, ["index top-2", "Thompson top-2", "greedy top-2"])
    ax.set_ylabel("discounted regret")
    ax.set_title("Two strategies funded per period, 400 runs")
    ax.grid(alpha=0.2, axis="y")
    _save(fig, "fig5_parallel_allocation.png")
    return {
        "true_p": p,
        "arms_funded_per_step": 2,
        "reps": 400,
        "policies": names,
        "mean_discounted_regret": means,
        "sd_discounted_regret": sds,
        "top_arm_share": shares,
    }


def main():
    results = {
        "index_table": exp1_index_table(),
        "policy_comparison": exp2_policy_comparison(),
        "discount_scan": exp3_discount_scan(),
        "arm_count_scan": exp4_arm_count_scan(),
        "parallel_allocation": exp5_parallel_allocation(),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
