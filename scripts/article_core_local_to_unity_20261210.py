# -*- coding: utf-8 -*-
"""Deterministic data source for the local-to-unity mean reversion article.

Monte Carlo confidence sets for c in rho = 1 + c/T are built once from a
simulated quantile table, then evaluated on independent replications.
All numbers and five figures come from this file.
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
                    "public", "images", "local-to-unity-mean-reversion-inference")
os.makedirs(_OUT, exist_ok=True)

SEED = 20261210
T = 240
DF_CRIT = -2.87
Z95 = 1.959963984540054
GRID = np.array(sorted(list(np.arange(-80, 1, 2)) + [5, 10]), dtype=float)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, name), dpi=150)
    plt.close(fig)


def draw_t(c, reps, seed):
    """OLS t statistic for H0: rho=1 when rho=1+c/T."""
    rng = np.random.default_rng(seed)
    rho = 1.0 + c / T
    eps = rng.standard_normal((reps, T))
    y = np.zeros((reps, T + 1))
    for t in range(T):
        y[:, t + 1] = rho * y[:, t] + eps[:, t]
    lag = y[:, :-1]
    d = y[:, 1:] - lag
    # Augmented regression with an estimated intercept: dy = a + (rho-1) y_-1 + eps.
    # This is the standard Dickey-Fuller parameterisation behind the -2.87 table.
    lc = lag - lag.mean(axis=1, keepdims=True)
    dc = d - d.mean(axis=1, keepdims=True)
    den = np.sum(lc * lc, axis=1)
    slope = np.sum(lc * dc, axis=1) / den
    resid = dc - slope[:, None] * lc
    se = np.sqrt(np.sum(resid * resid, axis=1) / (T - 2) / den)
    return slope / se, T * slope, se


def build_table(reps=3000):
    q025, q975 = [], []
    for i, c in enumerate(GRID):
        t, _, _ = draw_t(c, reps, SEED + 1000 + i)
        q025.append(float(np.quantile(t, 0.025)))
        q975.append(float(np.quantile(t, 0.975)))
    q025 = np.maximum.accumulate(np.array(q025))
    q975 = np.maximum.accumulate(np.array(q975))
    q975 = np.maximum(q975, q025 + 0.05)
    return q025, q975


def invert(t, q025, q975):
    """Grid inversion of the local-to-unity t distribution."""
    lo = float(np.interp(t, q975, GRID, left=GRID[0], right=GRID[-1]))
    hi = float(np.interp(t, q025, GRID, left=GRID[0], right=GRID[-1]))
    return lo, max(hi, lo)


def half_life(rho):
    return None if rho >= 1.0 else float(-np.log(2.0) / np.log(rho))


def evaluate(c, q025, q975, reps=2000, seed_offset=0):
    t, chat, se = draw_t(c, reps, SEED + 50000 + seed_offset)
    lohi = np.array([invert(v, q025, q975) for v in t])
    lo, hi = lohi[:, 0], lohi[:, 1]
    naive_lo, naive_hi = chat - Z95 * T * se, chat + Z95 * T * se
    rho_true = 1.0 + c / T
    h_true = half_life(rho_true)
    rho_lo, rho_hi = 1.0 + lo / T, 1.0 + hi / T
    with np.errstate(divide="ignore", invalid="ignore"):
        # rho larger (c closer to 0) means a LONGER half-life: rho_hi maps to
        # the upper interval bound, rho_lo to the lower one.
        h_hi_arr = np.where(rho_hi < 1.0, -np.log(2.0) / np.log(rho_hi), np.nan)
        h_lo_arr = np.where(rho_lo < 1.0, -np.log(2.0) / np.log(rho_lo), 0.0)
        h_point_arr = np.where(chat < 0.0, -np.log(2.0) / np.log(1.0 + chat / T), np.nan)
    if h_true is None:
        cov_rate = float(np.mean(hi >= 0.0))
    else:
        cov_rate = float(np.mean((h_true >= h_lo_arr) & (np.isnan(h_hi_arr) | (h_true <= h_hi_arr))))
    finite_point = h_point_arr[np.isfinite(h_point_arr)]
    point_median = float(np.median(finite_point)) if finite_point.size else None
    return {
        "c": float(c),
        "true_half_life": h_true,
        "local_coverage": float(np.mean((lo <= c) & (c <= hi))),
        "naive_coverage": float(np.mean((naive_lo <= c) & (c <= naive_hi))),
        "mean_ci_length": float(np.mean(hi - lo)),
        "upper_includes_unit_root": float(np.mean(hi >= 0)),
        "df_reject_rate": float(np.mean(t < DF_CRIT)),
        "naive_t_reject_rate": float(np.mean(t < -Z95)),
        "chat_mean": float(np.mean(chat)),
        "chat_sd": float(np.std(chat)),
        "rho_hat_ge_one": float(np.mean(chat >= 0)),
        "half_life_point_median": point_median,
        "half_life_ci_coverage": cov_rate,
        "half_life_upper_infinite": float(np.mean(np.isnan(h_hi_arr))),
    }


def exp1_distributions(q025, q975):
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, c in enumerate((0.0, -5.0, -20.0)):
        t, _, _ = draw_t(c, 4000, SEED + 700 + i)
        ax.hist(t, bins=70, density=True, alpha=0.45, label=f"c={c:g}")
    ax.axvline(DF_CRIT, color="k", ls="--", lw=2, label=f"DF 5% 临界值 {DF_CRIT}")
    ax.axvline(-Z95, color="tab:red", ls=":", lw=2, label="正态 5% 临界值")
    ax.set_xlim(-12, 5)
    ax.set_xlabel("OLS t 统计量")
    ax.set_ylabel("密度")
    ax.set_title("同一个 t 统计量在不同局部备择下的分布")
    ax.legend()
    _save(fig, "fig1_t_distributions.png")
    return {"df_critical": DF_CRIT, "grid_size": len(GRID)}


def exp2_quantile_table(q025, q975):
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(GRID, q025, "o-", ms=3, label="2.5% 分位")
    ax.plot(GRID, q975, "s-", ms=3, label="97.5% 分位")
    ax.axvline(0, color="k", ls="--", lw=1)
    ax.set_xlabel("局部参数 c（rho=1+c/T）")
    ax.set_ylabel("t 统计量分位数")
    ax.set_title("用模拟分位数表把 t 读数翻译成 c 的区间")
    ax.legend()
    _save(fig, "fig2_quantile_table.png")
    picks = [int(np.argmin(np.abs(GRID - c))) for c in (-40, -20, -10, -5, 0, 10)]
    return {"table": [{"c": float(GRID[i]), "q025": float(q025[i]), "q975": float(q975[i])} for i in picks]}


def exp3_coverage(q025, q975):
    evals = [evaluate(c, q025, q975, reps=2000, seed_offset=i * 37)
             for i, c in enumerate((0, -2, -5, -10, -20, -40, -60))]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    cs = [v["c"] for v in evals]
    ax.plot(cs, [v["local_coverage"] for v in evals], "o-", label="局部单位根反演")
    ax.plot(cs, [v["naive_coverage"] for v in evals], "s-", label="朴素 OLS t 区间")
    ax.axhline(0.95, color="k", ls="--", lw=1)
    ax.set_xlabel("真局部参数 c")
    ax.set_ylabel("95% 区间覆盖率")
    ax.set_title("独立 2000 次检验：两种区间对 c 的覆盖")
    ax.legend()
    _save(fig, "fig3_coverage_comparison.png")
    return {"evaluations": evals}


def exp4_interval_shape(q025, q975):
    evals = [evaluate(c, q025, q975, reps=1600, seed_offset=500 + i * 41)
             for i, c in enumerate((0, -5, -10, -20, -40, -60))]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    cs = [v["c"] for v in evals]
    ax.plot(cs, [v["mean_ci_length"] for v in evals], "o-", color="tab:blue")
    ax.set_xlabel("真局部参数 c")
    ax.set_ylabel("c 的区间平均长度", color="tab:blue")
    axb = ax.twinx()
    axb.plot(cs, [v["upper_includes_unit_root"] for v in evals], "s--", color="tab:red")
    axb.set_ylabel("上界仍含单位根的比例", color="tab:red")
    ax.set_title("区间越靠近单位根越宽，且上界常碰到 0")
    _save(fig, "fig4_interval_shape.png")
    return {"evaluations": evals}


def exp5_half_life(q025, q975):
    evals = [evaluate(c, q025, q975, reps=1600, seed_offset=900 + i * 43)
             for i, c in enumerate((-5, -10, -20, -40))]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    cs = [v["c"] for v in evals]
    ax.plot(cs, [v["true_half_life"] for v in evals], "k-o", label="真实半衰期")
    ax.plot(cs, [v["half_life_point_median"] for v in evals], "s--", label="点估计中位数")
    ax.set_xlabel("真局部参数 c")
    ax.set_ylabel("半衰期（期）")
    ax.set_title("接近单位根时半衰期点估计中位数")
    ax.legend()
    _save(fig, "fig5_half_life_estimates.png")
    return {"evaluations": evals}


def main():
    q025, q975 = build_table()
    results = {
        "setting": {"T": T, "grid_points": len(GRID), "table_reps": 3000, "eval_reps": 2000},
        "t_distributions": exp1_distributions(q025, q975),
        "quantile_table": exp2_quantile_table(q025, q975),
        "coverage": exp3_coverage(q025, q975),
        "interval_shape": exp4_interval_shape(q025, q975),
        "half_life": exp5_half_life(q025, q975),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
