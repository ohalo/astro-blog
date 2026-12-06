# -*- coding: utf-8 -*-
"""聚类随机实验的 Fisher 随机化推断：个体置换的假阳性、精确性与可分辨性边界。
自包含：numpy/scipy/matplotlib 即可运行；固定随机流；输出 5 张真实图与 results.json。
"""
import json
import math
import os
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from scipy import stats

SEED = 20261206
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "randomization-inference-cluster-permutation")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"
B_NAIVE = 399


def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        v = float(v)
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def prepare(G, m, rng):
    """聚类层面穷举所有平衡分配；个体层面抽 B_NAIVE 个非法分配做对照。"""
    half = G // 2
    A = np.array([[1.0 if i in c else -1.0 for i in range(G)]
                  for c in combinations(range(G), half)])
    n_total = G * m
    perms = np.array([rng.permutation(n_total) for _ in range(B_NAIVE)])
    mask = np.zeros((B_NAIVE, n_total), dtype=bool)
    for i, p in enumerate(perms):
        mask[i, p[:n_total // 2]] = True
    M = np.where(mask, 2.0 / n_total, -2.0 / n_total)
    return A, M


def run_case(G, m, sigma_a, tau, reps, seed, hetero=False):
    rng = np.random.default_rng(seed)
    A, M = prepare(G, m, rng)
    half = G // 2
    eff = np.where(np.arange(G) < 2, tau * (G - 2) / 2.0, -tau) if hetero else np.full(G, tau)
    cnt = {"ri": 0, "naive": 0, "cluster_t": 0}
    for _ in range(reps):
        alpha = rng.normal(0.0, sigma_a, G)
        eps = rng.standard_t(3.0, size=(G, m)) / math.sqrt(3.0)
        s = A[rng.integers(0, len(A))]
        y = alpha[:, None] + eps + (s[:, None] > 0) * eff[:, None]
        ybar = y.mean(axis=1)
        obs = float(s @ ybar)
        p_ri = float(np.mean(np.abs(A @ ybar) >= abs(obs) - 1e-12))
        yflat = y.ravel()
        treated_individual = np.repeat(s > 0, m)
        obs_naive = float(yflat[treated_individual].mean() - yflat[~treated_individual].mean())
        p_naive = float(np.mean(np.abs(M @ yflat) >= abs(obs_naive) - 1e-12))
        yt, yc = ybar[s > 0], ybar[s < 0]
        se = math.sqrt(float(yt.var(ddof=1) / half + yc.var(ddof=1) / half))
        p_t = 2.0 * stats.t.sf(abs(float(yt.mean() - yc.mean()) / se), df=G - 2) if se > 0 else 1.0
        cnt["ri"] += p_ri <= 0.05
        cnt["naive"] += p_naive <= 0.05
        cnt["cluster_t"] += p_t <= 0.05
    return {"G": G, "m": m, "sigma_alpha": sigma_a, "tau": tau,
            "hetero": hetero, "reps": reps, "n_assignments": len(A),
            "ri_reject": cnt["ri"] / reps, "naive_reject": cnt["naive"] / reps,
            "cluster_t_reject": cnt["cluster_t"] / reps,
            "min_p": 1.0 / len(A)}


def main():
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "alpha_level": 0.05}

    # 实验一：聚类数量从 4 到 12，零效应下的三种检验拒绝率
    gs = [4, 6, 8, 12]
    g_rows = [run_case(g, 12, 0.8, 0.0, 600, SEED + g) for g in gs]
    res["null_by_clusters"] = g_rows
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    x = np.arange(len(gs)); w = 0.26
    axes[0].bar(x - w, [r["naive_reject"] for r in g_rows], w, color=RED, label="个体层面置换")
    axes[0].bar(x, [r["ri_reject"] for r in g_rows], w, color=GREEN, label="聚类精确随机化")
    axes[0].bar(x + w, [r["cluster_t_reject"] for r in g_rows], w, color=BLUE, label="聚类稳健 t")
    axes[0].axhline(0.05, color="k", ls=":", lw=1.2, label="名义 5%")
    axes[0].set_xticks(x, [str(g) for g in gs]); axes[0].set_ylim(0, 0.62)
    axes[0].set_xlabel("聚类个数 G"); axes[0].set_ylabel("零假设下拒绝率")
    axes[0].set_title("个体置换的虚警是结构性的")
    axes[0].legend(fontsize=8)
    axes[1].plot(gs, [r["min_p"] for r in g_rows], "o-", color=PURPLE)
    axes[1].axhline(0.05, color=RED, ls="--", lw=1.2, label="5% 门槛")
    axes[1].set_xlabel("聚类个数 G"); axes[1].set_ylabel("最小可达 p 值")
    axes[1].set_title("聚类太少时，精确检验根本到不了 5%")
    axes[1].legend(fontsize=8)
    for a in axes:
        a.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig01_null_rejection.png"), dpi=140); plt.close(fig)

    # 实验二：把聚类效应标准差从 0 扫到 1.2，定位个体置换虚警的来源
    sigmas = [0.0, 0.3, 0.6, 0.9, 1.2]
    s_rows = [run_case(12, 12, s, 0.0, 500, SEED + 100 + int(10 * s)) for s in sigmas]
    res["cluster_variance_scan"] = s_rows
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].plot(sigmas, [r["naive_reject"] for r in s_rows], "o-", color=RED, label="个体置换")
    axes[0].plot(sigmas, [r["ri_reject"] for r in s_rows], "s-", color=GREEN, label="聚类随机化")
    axes[0].plot(sigmas, [r["cluster_t_reject"] for r in s_rows], "^-", color=BLUE, label="聚类 t")
    axes[0].axhline(0.05, color="k", ls=":", lw=1.2)
    axes[0].set_xlabel("聚类随机效应标准差"); axes[0].set_ylabel("虚警率")
    axes[0].set_title("虚警随聚类方差单调上升")
    axes[0].legend(fontsize=8)
    axes[1].plot(sigmas, [r["naive_reject"] - r["ri_reject"] for r in s_rows], "o-", color=ORANGE)
    axes[1].set_xlabel("聚类随机效应标准差"); axes[1].set_ylabel("虚警率之差")
    axes[1].set_title("差额来自被忽略的分配单位")
    for a in axes:
        a.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig02_cluster_variance.png"), dpi=140); plt.close(fig)

    # 实验三：真效应从 0 到 2，三种口径的“功效”；个体置换那条线没有解释力
    taus = [0.0, 0.6, 1.0, 1.4, 2.0]
    p_rows = [run_case(12, 12, 0.8, t, 500, SEED + 200 + int(10 * t)) for t in taus]
    res["power_scan"] = p_rows
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].plot(taus, [r["ri_reject"] for r in p_rows], "o-", color=GREEN, label="聚类随机化")
    axes[0].plot(taus, [r["cluster_t_reject"] for r in p_rows], "s-", color=BLUE, label="聚类 t")
    axes[0].plot(taus, [r["naive_reject"] for r in p_rows], "^--", color=RED, label="个体置换")
    axes[0].axhline(0.05, color="k", ls=":", lw=1.2)
    axes[0].set_xlabel("真处理效应 tau"); axes[0].set_ylabel("拒绝率")
    axes[0].set_title("有效的两条线几乎重合")
    axes[0].legend(fontsize=8)
    axes[1].plot(taus, [r["naive_reject"] - r["ri_reject"] for r in p_rows], "o-", color=ORANGE)
    axes[1].set_xlabel("真处理效应 tau"); axes[1].set_ylabel("个体置换虚高")
    axes[1].set_title("把零效应也算成“有效”的差额")
    for a in axes:
        a.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig03_power_scan.png"), dpi=140); plt.close(fig)

    # 实验四：平衡分配的穷举数量决定 p 值的最小步进
    gran = []
    for g in [4, 6, 8, 10, 12, 14, 16]:
        n_perm = int(math.comb(g, g // 2))
        gran.append({"G": g, "assignments": n_perm, "min_p": 1.0 / n_perm,
                     "can_reject_5pct": 1.0 / n_perm <= 0.05})
    res["granularity"] = gran
    fig, axes = plt.subplots(1, 1, figsize=(9, 4.6))
    axes.semilogy([r["G"] for r in gran], [r["min_p"] for r in gran], "o-", color=PURPLE)
    axes.axhline(0.05, color=RED, ls="--", lw=1.3, label="5% 门槛")
    for r in gran:
        axes.annotate(f"{r['assignments']}", (r["G"], r["min_p"]),
                      textcoords="offset points", xytext=(5, -12), fontsize=8)
    axes.set_xlabel("聚类个数 G"); axes.set_ylabel("最小可达双侧 p 值")
    axes.set_title("标注为分配总数 C(G, G/2)")
    axes.legend(fontsize=8); axes.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig04_granularity.png"), dpi=140); plt.close(fig)

    # 实验五：效应异质但总体均值为零时，两种检验都不能再读出“平均效应为零”
    cs = [0.0, 0.4, 0.8, 1.2, 1.6, 2.0]
    h_rows = [run_case(12, 12, 0.8, c, 500, SEED + 300 + int(10 * c), hetero=True) for c in cs]
    res["heterogeneous_effects"] = {"design": "2 个聚类 +tau*(G-2)/2，10 个聚类 -tau，总体均值恰为 0",
                                    "rows": h_rows}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].plot(cs, [r["ri_reject"] for r in h_rows], "o-", color=GREEN, label="锐零假设随机化")
    axes[0].plot(cs, [r["cluster_t_reject"] for r in h_rows], "s-", color=BLUE, label="聚类 t")
    axes[0].axhline(0.05, color="k", ls=":", lw=1.2, label="名义 5%")
    axes[0].set_xlabel("异质效应幅度 c"); axes[0].set_ylabel("拒绝率")
    axes[0].set_title("平均效应为零，拒绝率却在上升")
    axes[0].legend(fontsize=8)
    axes[1].plot(cs, [r["naive_reject"] for r in h_rows], "o-", color=RED)
    axes[1].set_xlabel("异质效应幅度 c"); axes[1].set_ylabel("拒绝率")
    axes[1].set_title("个体置换依然被聚类结构主导")
    for a in axes:
        a.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig05_heterogeneous_effects.png"), dpi=140); plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
