# -*- coding: utf-8 -*-
"""Westfall-Young maxT factor screening: all numbers and five figures.

Self-contained: fixed seed, correlated factor returns, sign-flip permutations,
five experiments. Writes public/images/westfall-young-max-t-factor-screening/
results.json and five PNG files, then prints the same JSON for replay.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 20261209
SLUG = "westfall-young-max-t-factor-screening"
OUT = os.path.join("public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
ALPHA = 0.05


def make_data(rho, m1, delta, n=120, m=200, seed=SEED):
    """m candidate factor return series with a 3-factor correlation structure."""
    rng = np.random.default_rng(seed)
    sf = np.sqrt(rho / (3.0 * (1.0 - rho))) if rho > 0 else 0.0
    z = rng.standard_normal((n, 3))
    f = rng.standard_normal((m, 3)) * sf
    x = rng.standard_normal((n, m)) + z @ f.T
    truth = np.zeros(m, dtype=bool)
    truth[:m1] = True
    x[:, truth] += delta
    return x, truth


def tstats(x):
    """One-sample t statistics; sign flips only change the mean column-wise."""
    n = x.shape[0]
    mean = x.mean(axis=0)
    m2 = np.mean(x * x, axis=0)
    denom = np.sqrt(np.maximum(m2 - mean ** 2, 1e-12) / (n - 1))
    return mean / denom, mean, m2


def adjusted_p(t_obs, x, b, signs):
    """maxT adjusted p-values from whole-row sign flips (Westfall-Young)."""
    n, m = x.shape
    m2 = np.mean(x * x, axis=0)
    padj = np.ones(m)
    for k in range(b):
        mp = x.T @ signs[k] / n
        den = np.sqrt(np.maximum(m2 - mp ** 2, 1e-12) / (n - 1))
        mx = float(np.max(np.abs(mp / den)))
        padj += (np.abs(t_obs) <= mx).astype(float)
    return padj / (b + 1)


def stepdown(padj):
    """Westfall-Young step-down monotonicity: sorted running maximum."""
    order = np.argsort(padj)
    out = np.empty(len(padj))
    run = 0.0
    for idx in order:
        run = max(run, padj[idx])
        out[idx] = min(1.0, run)
    return out


def holm(p):
    order = np.argsort(p)
    m = len(p)
    out = np.empty(m)
    run = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        run = max(run, val)
        out[idx] = min(1.0, run)
    return out


def bh(p):
    order = np.argsort(p)
    m = len(p)
    out = np.empty(m)
    run = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        run = min(run, m * p[idx] / (rank + 1))
        out[idx] = run
    return out


def run_one(rho, m1, delta, b=199, n=120, m=200, seed=SEED, oracle=False):
    x, truth = make_data(rho, m1, delta, n=n, m=m, seed=seed)
    n = x.shape[0]
    t, _, _ = tstats(x)
    p_raw = 2.0 * norm.sf(np.abs(t))
    signs = np.random.default_rng(seed + 17).choice((-1.0, 1.0), size=(b, n))
    padj_max = adjusted_p(t, x, b, signs)
    if oracle and m1 < m:
        xn = x[:, ~truth]
        m2n = np.mean(xn * xn, axis=0)
        tb = np.empty(b)
        for k in range(b):
            mp = xn.T @ signs[k] / n
            den = np.sqrt(np.maximum(m2n - mp ** 2, 1e-12) / (n - 1))
            tb[k] = np.max(np.abs(mp / den))
        crit = np.sort(tb)[int(np.floor((1 - ALPHA) * (b + 1)))]
        reject_or = np.abs(t) > crit
    else:
        reject_or = None
    p_holm = holm(p_raw)
    p_bh = bh(p_raw)
    p_bonf = np.minimum(1.0, p_raw * m)
    step = stepdown(padj_max)
    methods = {
        "raw": p_raw <= ALPHA,
        "bonferroni": p_bonf <= ALPHA,
        "holm": p_holm <= ALPHA,
        "maxT_single": padj_max <= ALPHA,
        "maxT_stepdown": step <= ALPHA,
        "BH": p_bh <= 0.10,
    }
    if reject_or is not None:
        methods["maxT_oracle"] = reject_or
    out = {}
    for name, rej in methods.items():
        false = int(np.sum(rej & ~truth))
        hits = int(np.sum(rej & truth))
        tot = int(np.sum(rej))
        out[name] = {
            "fwer": float(false > 0),
            "power": float(hits / max(1, m1)),
            "fdr": float(false / tot) if tot else 0.0,
            "disc": float(tot),
        }
    return out


def replicate(rho, m1, delta, reps, b=199, seed=SEED, oracle=False):
    keys = None
    acc = {}
    for r in range(reps):
        out = run_one(rho, m1, delta, b=b, seed=seed + 10000 * r, oracle=oracle)
        if keys is None:
            keys = list(out)
            acc = {k: {m: [] for m in out[k]} for k in keys}
        for k in keys:
            for m in out[k]:
                acc[k][m].append(out[k][m])
    return {
        k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in acc.items()
    }


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), dpi=130)
    plt.close()


def main():
    null_rho = {}
    for rho in (0.0, 0.3, 0.6, 0.9):
        null_rho[str(rho)] = replicate(rho, 0, 0.0, 250, b=199)
    pow_rho = {}
    for rho in (0.0, 0.3, 0.6, 0.9):
        pow_rho[str(rho)] = replicate(rho, 20, 0.35, 200, b=199)
    b_scan = {}
    for b in (19, 49, 99, 199, 499):
        b_scan[str(b)] = replicate(0.6, 20, 0.35, 150, b=b)
    dens = {}
    for m1 in (0, 5, 20, 60, 100):
        dens[str(m1)] = replicate(0.6, m1, 0.40, 150, b=199, oracle=True)
    q_scan = {}
    # BH q levels are recomputed from the same raw p distribution post hoc.
    for q in (0.05, 0.10, 0.20):
        vals = []
        for r in range(150):
            x, truth = make_data(0.6, 20, 0.35, seed=SEED + 20000 * r)
            t, _, _ = tstats(x)
            p = 2.0 * norm.sf(np.abs(t))
            padj = bh(p)
            rej = padj <= q
            f = int(np.sum(rej & ~truth))
            vals.append({
                "fwer": float(f > 0),
                "power": float(np.sum(rej & truth) / 20),
                "fdr": float(f / max(1, int(np.sum(rej)))),
            })
        q_scan[str(q)] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}

    # fig 01: null FWER vs correlation
    plt.figure(figsize=(9, 5))
    rhos = [float(k) for k in null_rho]
    for k, lab in (("raw", "raw t"), ("bonferroni", "Bonferroni"), ("holm", "Holm"), ("maxT_stepdown", "maxT step-down")):
        plt.plot(rhos, [null_rho[str(r)][k]["fwer"] for r in rhos], "o-", label=lab)
    plt.axhline(ALPHA, color="k", ls="--", label="nominal 0.05")
    plt.xlabel("factor correlation rho")
    plt.ylabel("family-wise error rate")
    plt.title("All-null screening: raw t explodes under dependence")
    plt.legend()
    save("fig01_null_fwer.png")

    # fig 02: power vs correlation with 20 true signals
    plt.figure(figsize=(9, 5))
    for k, lab in (("raw", "raw t"), ("bonferroni", "Bonferroni"), ("holm", "Holm"), ("maxT_single", "maxT single"), ("maxT_stepdown", "maxT step-down")):
        plt.plot(rhos, [pow_rho[str(r)][k]["power"] for r in rhos], "o-", label=lab)
    plt.xlabel("factor correlation rho")
    plt.ylabel("average power over 20 signals")
    plt.title("Same data, different multiplicity corrections")
    plt.legend()
    save("fig02_power_vs_correlation.png")

    # fig 03: permutation count
    bs = [int(k) for k in b_scan]
    plt.figure(figsize=(9, 5))
    plt.plot(bs, [b_scan[str(b)]["maxT_stepdown"]["power"] for b in bs], "o-", label="maxT power")
    plt.plot(bs, [b_scan[str(b)]["maxT_stepdown"]["fwer"] for b in bs], "s--", label="maxT FWER")
    plt.axhline(ALPHA, color="k", ls=":")
    plt.xlabel("number of sign-flip permutations B")
    plt.ylabel("rate")
    plt.title("Resolution floor: adjusted p cannot go below 1/(B+1)")
    plt.legend()
    save("fig03_permutation_budget.png")

    # fig 04: subset pivotality with dense signals
    m1s = [int(k) for k in dens]
    plt.figure(figsize=(9, 5))
    plt.plot(m1s, [dens[str(k)]["maxT_stepdown"]["power"] for k in m1s], "o-", label="practical maxT")
    plt.plot(m1s, [dens[str(k)]["maxT_oracle"]["power"] for k in m1s], "s-", label="oracle null-only maxT")
    plt.xlabel("number of true signals among 200 factors")
    plt.ylabel("power")
    plt.title("Subset pivotality: real signals inflate the null reference")
    plt.legend()
    save("fig04_subset_pivotality.png")

    # fig 05: FDR tradeoff
    qs = [float(k) for k in q_scan]
    plt.figure(figsize=(9, 5))
    plt.plot(qs, [q_scan[str(q)]["power"] for q in qs], "o-", label="BH power")
    plt.plot(qs, [q_scan[str(q)]["fdr"] for q in qs], "s-", label="BH realized FDR")
    plt.plot(qs, [pow_rho["0.6"]["maxT_stepdown"]["power"] for q in qs], "^--", label="maxT power (alpha=0.05)")
    plt.xlabel("BH nominal FDR level q")
    plt.ylabel("rate")
    plt.title("Different targets: FDR discoveries vs FWER guarantee")
    plt.legend()
    save("fig05_fdr_tradeoff.png")

    res = {
        "setup": {"m": 200, "n": 120, "alpha": ALPHA, "seed": SEED},
        "null_rho": null_rho,
        "power_rho": pow_rho,
        "b_scan": b_scan,
        "density": dens,
        "bh_q": q_scan,
    }
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(res, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
