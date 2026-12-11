# -*- coding: utf-8 -*-
"""Rank IC 与 Winsor 在脏横截面数据下的稳健性：偏差、方向判对率与 ICIR 假象。
自包含：numpy/scipy/matplotlib 即可运行。所有数字来自共同随机数，seed=20261211。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from scipy.stats import rankdata, kendalltau

SEED = 20261211
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "rank-ic-winsorization-robustness")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"


def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        v = float(v)
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def corr(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    sa, sb = a.std(), b.std()
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))


def winsor(v, p):
    if p <= 0:
        return np.asarray(v, float)
    lo, hi = np.quantile(v, p), np.quantile(v, 1 - p)
    return np.clip(v, lo, hi)


def all_ics(x, y, with_kendall=True):
    res = {
        "pearson": corr(x, y),
        "spearman": corr(rankdata(x), rankdata(y)),
        "winsor1": corr(winsor(x, 0.01), winsor(y, 0.01)),
        "winsor5": corr(winsor(x, 0.05), winsor(y, 0.05)),
    }
    if with_kendall:
        res["kendall"] = float(kendalltau(x, y).statistic)
    return res


def panel(rng, n, beta, df, gamma, contamin, jump=12.0):
    """生成一个横截面：x~N(0,1)，y=beta·sign(x)|x|^gamma + eps(t_df / N)，随机注入极端污染。"""
    x = rng.standard_normal(n)
    if df < 30:
        eps = rng.standard_t(df, size=n) / np.sqrt(df / (df - 2))
    else:
        eps = rng.standard_normal(size=n)
    y = beta * np.sign(x) * np.abs(x) ** gamma + eps
    if contamin > 0:
        k = int(round(n * contamin))
        if k > 0:
            idx = rng.choice(n, size=k, replace=False)
            sgn = rng.choice([-1.0, 1.0], size=k)
            y[idx] += sgn * jump
    return x, y


def sweep(rng, n, periods, beta, df, gamma, contamin, with_kendall=True):
    acc = {}
    sign_ok = {}
    for _ in range(periods):
        x, y = panel(rng, n, beta, df, gamma, contamin)
        ics = all_ics(x, y, with_kendall=with_kendall)
        for k, v in ics.items():
            acc.setdefault(k, []).append(v)
            sign_ok.setdefault(k, []).append(1 if (v > 0) == (beta > 0) else 0)
    return {k: dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1))) for k, v in acc.items()}, \
           {k: float(np.mean(v)) for k, v in sign_ok.items()}


def main():
    r = np.random.default_rng(SEED)
    res = {"config": dict(seed=SEED, beta=0.35, jump=12.0)}

    # 参考真值：大样本无污染、多期平均，作为每个估计量自身的目标基准
    ref, _ = sweep(r, 3000, 60, 0.35, 30, 1.0, 0.0, with_kendall=True)
    res["reference"] = ref

    # ---- exp1：离群污染比例扫描（偏差，相对各自参考真值）----
    rows1 = []
    rg1 = np.random.default_rng(SEED + 1)
    for p in [0.0, 0.005, 0.01, 0.02, 0.05, 0.10]:
        stats, _ = sweep(rg1, 100, 400, 0.35, 30, 1.0, p, with_kendall=False)
        row = dict(contamin=p)
        for k in ("pearson", "spearman", "winsor1", "winsor5"):
            row[k] = stats[k]["mean"]
            row[k + "_bias"] = stats[k]["mean"] - ref[k]["mean"]
            row[k + "_sd"] = stats[k]["sd"]
        rows1.append(row)
    res["exp1_contamination"] = rows1

    # ---- exp2：方向判对率（受污染后 IC 符号是否仍指向真因子方向）----
    rows2 = []
    rg2 = np.random.default_rng(SEED + 2)
    for p in [0.0, 0.005, 0.01, 0.02, 0.05, 0.10]:
        _, ok = sweep(rg2, 60, 600, 0.35, 30, 1.0, p, with_kendall=False)
        rows2.append(dict(contamin=p, **{k: v for k, v in ok.items()}))
    res["exp2_sign"] = rows2

    # ---- exp3：厚尾噪声 df 扫描（无污染，比较 Pearson 与秩相关的稳定性）----
    rows3 = []
    rg3 = np.random.default_rng(SEED + 3)
    for df in [2.5, 4.0, 8.0, 30.0]:
        stats, _ = sweep(rg3, 100, 400, 0.35, df, 1.0, 0.0, with_kendall=False)
        row = dict(df=df)
        for k in ("pearson", "spearman", "winsor5"):
            row[k] = stats[k]["mean"]
            row[k + "_sd"] = stats[k]["sd"]
        rows3.append(row)
    res["exp3_heavytail"] = rows3

    # ---- exp4：非线性单调关系 y=β·sign(x)|x|^γ ----
    rows4 = []
    rg4 = np.random.default_rng(SEED + 4)
    for g in [0.5, 1.0, 2.0, 3.0]:
        stats, _ = sweep(rg4, 120, 300, 0.35, 30, g, 0.0, with_kendall=True)
        rows4.append(dict(gamma=g, pearson=stats["pearson"]["mean"],
                          spearman=stats["spearman"]["mean"],
                          kendall=stats["kendall"]["mean"]))
    res["exp4_nonlinear"] = rows4

    # ---- exp5：样本量 n 扫描 + ICIR 假象（污染下 t 统计虚高）----
    rows5 = []
    rg5 = np.random.default_rng(SEED + 5)
    for n in [30, 60, 100, 300]:
        stats, _ = sweep(rg5, n, 300, 0.35, 30, 1.0, 0.01, with_kendall=False)
        pear = stats["pearson"]
        rows5.append(dict(n=n, pearson=pear["mean"], sd=pear["sd"],
                          icir=pear["mean"] / pear["sd"] if pear["sd"] > 0 else None,
                          spearman=stats["spearman"]["mean"]))
    res["exp5_sample_size"] = rows5

    # ---- 图 1：污染比例 → 各估计量偏差 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ps = [r["contamin"] for r in rows1]
    axes[0].plot(ps, [r["pearson_bias"] for r in rows1], "o-", color=RED, label="Pearson")
    axes[0].plot(ps, [r["spearman_bias"] for r in rows1], "s-", color=BLUE, label="Spearman")
    axes[0].plot(ps, [r["winsor1_bias"] for r in rows1], "^-", color=ORANGE, label="Winsor 1%")
    axes[0].plot(ps, [r["winsor5_bias"] for r in rows1], "d-", color=GREEN, label="Winsor 5%")
    axes[0].axhline(0, color="0.3", lw=0.8)
    axes[0].set_xlabel("极端污染比例")
    axes[0].set_ylabel("IC 相对干净基准的偏差")
    axes[0].set_title("离群值把 Pearson IC 压向零")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.2)
    axes[1].plot(ps, [r["pearson"] for r in rows1], "o-", color=RED, label="Pearson")
    axes[1].plot(ps, [r["spearman"] for r in rows1], "s-", color=BLUE, label="Spearman")
    axes[1].plot(ps, [r["winsor5"] for r in rows1], "d-", color=GREEN, label="Winsor 5%")
    axes[1].axhline(ref["pearson"]["mean"], color=RED, ls=":", lw=1)
    axes[1].axhline(ref["spearman"]["mean"], color=BLUE, ls=":", lw=1)
    axes[1].set_xlabel("极端污染比例")
    axes[1].set_ylabel("IC 估计均值")
    axes[1].set_title("虚线为各自干净基准")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_contamination.png"), dpi=140)
    plt.close(fig)

    # ---- 图 2：方向判对率 ----
    fig, ax = plt.subplots(figsize=(9, 5.4))
    ps2 = [r["contamin"] for r in rows2]
    ax.plot(ps2, [r["pearson"] for r in rows2], "o-", color=RED, label="Pearson")
    ax.plot(ps2, [r["spearman"] for r in rows2], "s-", color=BLUE, label="Spearman")
    ax.plot(ps2, [r["winsor1"] for r in rows2], "^-", color=ORANGE, label="Winsor 1%")
    ax.plot(ps2, [r["winsor5"] for r in rows2], "d-", color=GREEN, label="Winsor 5%")
    ax.axhline(0.5, color="0.3", ls="--", lw=0.8)
    ax.set_xlabel("极端污染比例")
    ax.set_ylabel("IC 方向判对率")
    ax.set_title("污染到 10% 时，哪种 IC 还能指对因子方向")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_sign_accuracy.png"), dpi=140)
    plt.close(fig)

    # ---- 图 3：厚尾 df ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    dfs = [r["df"] for r in rows3]
    axes[0].plot(dfs, [r["pearson"] for r in rows3], "o-", color=RED, label="Pearson 均值")
    axes[0].plot(dfs, [r["spearman"] for r in rows3], "s-", color=BLUE, label="Spearman 均值")
    axes[0].set_xlabel("噪声 t 分布自由度")
    axes[0].set_ylabel("IC 均值")
    axes[0].set_title("厚尾噪声下两类 IC 的水平")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.2)
    axes[1].plot(dfs, [r["pearson_sd"] for r in rows3], "o-", color=RED, label="Pearson 标准差")
    axes[1].plot(dfs, [r["spearman_sd"] for r in rows3], "s-", color=BLUE, label="Spearman 标准差")
    axes[1].set_xlabel("噪声 t 分布自由度")
    axes[1].set_ylabel("跨期 IC 标准差")
    axes[1].set_title("厚尾抬高估计噪声：影响 ICIR")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_heavy_tail.png"), dpi=140)
    plt.close(fig)

    # ---- 图 4：非线性单调 ----
    fig, ax = plt.subplots(figsize=(9, 5.2))
    gs = [r["gamma"] for r in rows4]
    ax.plot(gs, [r["pearson"] for r in rows4], "o-", color=RED, label="Pearson IC")
    ax.plot(gs, [r["spearman"] for r in rows4], "s-", color=BLUE, label="Spearman Rank IC")
    ax.plot(gs, [r["kendall"] for r in rows4], "^-", color=GREEN, label="Kendall τ")
    ax.set_xlabel("真关系幂次 γ（y=β·sign(x)|x|^γ）")
    ax.set_ylabel("IC 均值")
    ax.set_title("单调非线性下，秩相关捕捉到 Pearson 漏掉的依赖")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_nonlinear.png"), dpi=140)
    plt.close(fig)

    # ---- 图 5：样本量与 ICIR ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ns = [r["n"] for r in rows5]
    axes[0].plot(ns, [r["pearson"] for r in rows5], "o-", color=RED, label="Pearson")
    axes[0].plot(ns, [r["spearman"] for r in rows5], "s-", color=BLUE, label="Spearman")
    axes[0].set_xlabel("横截面股票数 n")
    axes[0].set_ylabel("IC 均值")
    axes[0].set_title("小样本 + 污染时 Pearson 水平更不稳")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.2)
    axes[1].plot(ns, [r["icir"] for r in rows5], "o-", color=PURPLE)
    axes[1].set_xlabel("横截面股票数 n")
    axes[1].set_ylabel("ICIR（均值/跨期标准差）")
    axes[1].set_title("1% 污染下的 ICIR 幻觉")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_sample_icir.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
