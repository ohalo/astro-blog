# -*- coding: utf-8 -*-
"""乘数自助经验过程：sup 型检验的临界值、参数估计投影修正与序列依赖。
自包含：5 组蒙特卡洛实验、5 张真实计算图与 results.json。系统 python3 + numpy/scipy/matplotlib 即可运行。
"""
import os
import json
import numpy as np
from scipy.stats import norm

SEED = 20261204
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "multiplier-bootstrap-empirical-process")
os.makedirs(OUT, exist_ok=True)
plt_mod = __import__("matplotlib")
plt_mod.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
GRID = np.linspace(-3.5, 3.5, 81)


def empirical_cdf(x, grid):
    return (x[:, None] <= grid[None, :]).mean(axis=0)


def sup_stat(x, grid, cdf):
    return float(np.max(np.abs(empirical_cdf(x, grid) - cdf)))


def mult_sup(psi, xi, n):
    """psi: (n,G) 影响函数值；xi: (B,n) 乘子；返回 B 个 sup 统计量。"""
    return np.max(np.abs(xi @ psi), axis=1) / np.sqrt(n)


def block_signs(rng, b, n, length):
    n_blk = int(np.ceil(n / length))
    g = rng.choice((-1.0, 1.0), size=(b, n_blk))
    return g[:, np.arange(n) // length]


def projected_influence(x, grid, fit_params=True):
    """经验过程的乘数自助影响函数；估计参数时减掉 score 投影（有效影响函数）。"""
    n = len(x)
    f_all = (x[:, None] <= grid[None, :]).astype(float)
    if not fit_params:
        mu, sd = 0.0, 1.0
        score = np.zeros((n, 0))
        info = np.eye(0)
    else:
        mu, sd = float(x.mean()), float(x.std(ddof=0))
        z = (x - mu) / sd
        score = np.column_stack([z / sd, (z * z - 1.0) / sd])
        info = (score.T @ score) / n
    cdf = norm.cdf((grid - mu) / sd)
    f = f_all - cdf[None, :]
    if fit_params:
        proj = (f.T @ score / n) @ np.linalg.inv(info + 1e-10 * np.eye(2))
        f = f - (proj @ score.T).T
    return f, cdf, mu, sd


def one_sample_run(x, grid, rng, b, fit_params):
    psi, cdf, mu, sd = projected_influence(x, grid, fit_params)
    d = sup_stat(x, grid, cdf)
    xi = rng.choice((-1.0, 1.0), size=(b, len(x)))
    dstar = mult_sup(psi, xi, len(x))
    return d, float(np.quantile(dstar, 0.95)), psi, cdf, mu, sd, dstar


def run_known_f():
    rng = np.random.default_rng(SEED)
    n, reps, b = 200, 600, 299
    crit_cls = 1.36 / np.sqrt(n)
    d_vals, crit_vals, rej = [], [], {"classic": 0, "multiplier": 0}
    for _ in range(reps):
        x = rng.standard_normal(n)
        d, c, *_ = one_sample_run(x, GRID, rng, b, fit_params=False)
        d_vals.append(d)
        crit_vals.append(c)
        rej["classic"] += d > crit_cls
        rej["multiplier"] += d > c / np.sqrt(n)
    return {"n": n, "reps": reps, "b": b, "classic_crit": crit_cls,
            "mean_mult_crit": float(np.mean(crit_vals)) / np.sqrt(n),
            "mean_d": float(np.mean(d_vals)),
            "size_classic": rej["classic"] / reps,
            "size_multiplier": rej["multiplier"] / reps}


def run_lilliefors(ns=(50, 100, 200, 500, 1000)):
    out = {}
    for j, n in enumerate(ns):
        rng = np.random.default_rng(SEED + 100 + j)
        reps, b = 400, 249
        rr = {"classic": 0, "naive": 0, "corrected": 0}
        crits, d_null, c_null = [], [], []
        for _ in range(reps):
            x = rng.standard_normal(n)
            psi, cdf, mu, sd = projected_influence(x, GRID, True)
            d = sup_stat(x, GRID, cdf)
            xi = rng.choice((-1.0, 1.0), size=(b, n))
            c_corr = float(np.quantile(mult_sup(psi, xi, n), 0.95))
            f_naive = (x[:, None] <= GRID[None, :]).astype(float) - cdf[None, :]
            c_naive = float(np.quantile(mult_sup(f_naive, xi, n), 0.95))
            crits.append((c_corr, c_naive))
            d_null.append(d)
            c_null.append(c_corr)
            rr["classic"] += d > 1.36 / np.sqrt(n)
            rr["naive"] += d > c_naive / np.sqrt(n)
            rr["corrected"] += d > c_corr / np.sqrt(n)
        out[str(n)] = {"size_classic": rr["classic"] / reps,
                       "size_naive": rr["naive"] / reps,
                       "size_corrected": rr["corrected"] / reps,
                       "mean_crit_corrected": float(np.mean([c[0] for c in crits])) / np.sqrt(n),
                       "mean_crit_naive": float(np.mean([c[1] for c in crits])) / np.sqrt(n)}
    return out


def run_ar1():
    rng = np.random.default_rng(SEED + 300)
    phi, n, reps, b = 0.5, 200, 500, 249
    lengths = (2, 5, 10, 20, 40, 80)
    rej = {f"L{L}": 0 for L in lengths}
    rej["iid"] = 0
    rej["classic"] = 0
    dvals = []
    for _ in range(reps):
        x = np.empty(n)
        x[0] = rng.standard_normal()
        e = rng.standard_normal(n - 1) * np.sqrt(1 - phi * phi)
        for i in range(1, n):
            x[i] = phi * x[i - 1] + e[i - 1]
        cdf = norm.cdf(GRID)
        d = sup_stat(x, GRID, cdf)
        dvals.append(d)
        rej["classic"] += d > 1.36 / np.sqrt(n)
        psi = (x[:, None] <= GRID[None, :]).astype(float) - cdf[None, :]
        xi = rng.choice((-1.0, 1.0), size=(b, n))
        rej["iid"] += d > np.quantile(mult_sup(psi, xi, n), 0.95) / np.sqrt(n)
        for L in lengths:
            xb = block_signs(rng, b, n, L)
            rej[f"L{L}"] += d > np.quantile(mult_sup(psi, xb, n), 0.95) / np.sqrt(n)
    rho = 1.0
    arcsin_sum = 0.0
    for _ in range(500):
        rho *= phi
        arcsin_sum += np.arcsin(rho)
    return {"phi": phi, "n": n, "reps": reps, "b": b,
            "theory_lrv_factor_at_median": 1.0 + 4.0 * arcsin_sum / np.pi,
            "mean_d": float(np.mean(dvals)),
            "sizes": {k: v / reps for k, v in rej.items()},
            "block_lengths": list(lengths)}


def run_alpha_curve():
    """用同一批 Lilliefors 零分布看名义水平到实际拒绝率的映射。"""
    rng = np.random.default_rng(SEED + 400)
    n, reps, b = 200, 500, 249
    ds, stars = [], []
    for _ in range(reps):
        x = rng.standard_normal(n)
        psi, cdf, mu, sd = projected_influence(x, GRID, True)
        d = sup_stat(x, GRID, cdf)
        xi = rng.choice((-1.0, 1.0), size=(b, n))
        stars.append(mult_sup(psi, xi, n))
        ds.append(d)
    alphas = (0.01, 0.025, 0.05, 0.10, 0.20)
    out = {}
    for a in alphas:
        crits = np.array([np.quantile(s, 1 - a) / np.sqrt(n) for s in stars])
        out[str(a)] = {"classic": float(np.mean(np.array(ds) > 1.36 / np.sqrt(n))),
                       "multiplier": float(np.mean(np.array(ds) > crits))}
    return {"n": n, "reps": reps, "alphas": list(alphas), "rates": out,
            "mean_crit_95": float(np.mean([np.quantile(s, 0.95) for s in stars])) / np.sqrt(n)}


def run_power():
    rng = np.random.default_rng(SEED + 500)
    n, reps, b = 200, 400, 249
    mixes = (0.0, 0.05, 0.10, 0.20, 0.30)
    out = {}
    for p in mixes:
        rc = rm = 0
        for _ in range(reps):
            heavy = rng.random(n) < p
            scale = np.where(heavy, 3.0, 1.0)
            x = rng.standard_normal(n) * scale
            psi, cdf, mu, sd = projected_influence(x, GRID, True)
            d = sup_stat(x, GRID, cdf)
            xi = rng.choice((-1.0, 1.0), size=(b, n))
            c = float(np.quantile(mult_sup(psi, xi, n), 0.95))
            rc += d > 1.36 / np.sqrt(n)
            rm += d > c / np.sqrt(n)
        out[str(p)] = {"classic": rc / reps, "multiplier": rm / reps}
    return {"n": n, "reps": reps, "mixes": list(mixes), "power": out}


def make_illustration():
    rng = np.random.default_rng(SEED + 600)
    n, b = 160, 40
    x = rng.standard_normal(n)
    psi, cdf, mu, sd = projected_influence(x, GRID, True)
    xi = rng.choice((-1.0, 1.0), size=(b, n))
    paths = xi @ psi / np.sqrt(n)
    fn = empirical_cdf(x, GRID)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(GRID, cdf, color="black", lw=2, label="F_hat (estimated)")
    axes[0].step(GRID, fn, where="mid", color="tab:blue", lw=1.6, label="F_n")
    axes[0].set_title("Empirical vs fitted normal CDF")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("CDF")
    axes[0].legend(fontsize=9)
    for k in range(15):
        axes[1].plot(GRID, paths[k], color="tab:orange", alpha=0.5, lw=0.8)
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_title("Multiplier bootstrap processes (projected)")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("Z*(x)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_process_paths.png"), dpi=150)
    plt.close(fig)


def main():
    known = run_known_f()
    lill = run_lilliefors()
    ar1 = run_ar1()
    alpha = run_alpha_curve()
    power = run_power()
    make_illustration()

    # fig02: known F size
    fig, ax = plt.subplots(figsize=(7, 4.2))
    names = ["classic 1.36/sqrt(n)", "multiplier"]
    vals = [known["size_classic"], known["size_multiplier"]]
    ax.bar(names, vals, color=["tab:blue", "tab:orange"])
    ax.axhline(0.05, color="black", ls="--", lw=1, label="nominal 5%")
    ax.set_ylim(0, max(vals) * 1.4 + 0.02)
    ax.set_ylabel("rejection rate")
    ax.set_title("Known F: size of KS sup test (n=200)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_known_size.png"), dpi=150)
    plt.close(fig)

    # fig03: Lilliefors size vs n
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ns = [int(k) for k in lill]
    for key, lab in [("size_classic", "classic KS table"),
                     ("size_naive", "multiplier, no projection"),
                     ("size_corrected", "multiplier, projected")]:
        ax.plot(ns, [lill[str(n)][key] for n in ns], marker="o", label=lab)
    ax.axhline(0.05, color="black", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("sample size n")
    ax.set_ylabel("rejection rate")
    ax.set_title("mu and sigma estimated: size distortion")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_lilliefors_size.png"), dpi=150)
    plt.close(fig)

    # fig04: AR(1) block length scan
    fig, ax = plt.subplots(figsize=(7, 4.2))
    labs = ["iid"] + [f"L{L}" for L in ar1["block_lengths"]]
    vals = [ar1["sizes"][k] for k in labs]
    ax.bar(labs, vals, color="tab:red")
    ax.axhline(0.05, color="black", ls="--", lw=1, label="nominal 5%")
    ax.set_ylabel("rejection rate")
    ax.set_title(f"AR(1) phi={ar1['phi']}: block multiplier vs iid (n=200)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_ar1_block.png"), dpi=150)
    plt.close(fig)

    # fig05: alpha map + power
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    als = alpha["alphas"]
    axes[0].plot(als, [alpha["rates"][str(a)]["classic"] for a in als],
                 marker="o", label="classic KS table")
    axes[0].plot(als, [alpha["rates"][str(a)]["multiplier"] for a in als],
                 marker="s", label="multiplier (projected)")
    axes[0].plot(als, als, color="black", ls=":", label="ideal")
    axes[0].set_xlabel("nominal alpha")
    axes[0].set_ylabel("actual rejection")
    axes[0].set_title("Level mapping under estimated parameters")
    axes[0].legend(fontsize=8)
    mixes = power["mixes"]
    axes[1].plot(mixes, [power["power"][str(p)]["classic"] for p in mixes],
                 marker="o", label="classic")
    axes[1].plot(mixes, [power["power"][str(p)]["multiplier"] for p in mixes],
                 marker="s", label="multiplier (projected)")
    axes[1].set_xlabel("share of 3x-scale contamination")
    axes[1].set_ylabel("rejection rate")
    axes[1].set_title("Power: same data, two critical values")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_level_power.png"), dpi=150)
    plt.close(fig)

    results = {"seed": SEED, "known_f": known, "lilliefors": lill,
               "ar1_block": ar1, "alpha_curve": alpha, "power_mix": power}
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
