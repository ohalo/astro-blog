---
title: "因子里混进 1% 的乌龙指，Pearson IC 从 0.33 掉到 0.22 还会指错方向：Rank IC 只掉 0.01"
description: "横截面因子评价的真值已知实验：干净基准 IC=0.3302，注入 1% 极端污染后 Pearson IC 掉到 0.2158、方向判对率从 0.995 跌到 0.928；Spearman Rank IC 只从 0.3158 掉到 0.3073、判对率仍 0.992。Winsor 缩尾在 1%–2% 污染时接近秩相关，到 5% 以上失效。厚尾噪声下秩相关反而更高（df=2.5 时 0.478 对 0.390），非线性单调关系里 Pearson 又反超——附完整可运行代码与五张真实计算图。"
publishDate: '2026-12-11T14:40:00Z'
tags:
  - 量化
  - 因子评价
  - 秩相关
  - 稳健统计
  - Python
language: zh
difficulty: advanced
---

## 一、结论先行：IC 的估计量选择，是一个脏数据问题

因子研究里最常报的数字是 IC——因子值与下期收益的横截面相关系数。默认实现几乎清一色是 Pearson。但真实行情里有停牌补跌、除权没复权、乌龙指、流动性枯竭造成的极端收益，这些点不多，却足以把 Pearson 掀翻。本实验用真值已知的蒙特卡洛把这笔账算清楚（种子 20261211，四种估计量同源比较）：

- **干净基准**：大样本无污染多期平均，Pearson 0.3302、Spearman 0.3158、Winsor 1% 0.3294、Winsor 5% 0.3225、Kendall τ 0.2137。几种量级不同、不能直接横向比大小，各自跟自己的基准比。
- **1% 极端污染是分水岭**：Pearson IC 从 0.3302 掉到 0.2158（偏差 −0.1145），方向判对率从 0.995 跌到 0.928；Spearman 只从 0.3158 掉到 0.3073（偏差 −0.0085），判对率仍 0.992。5% 污染时 Pearson 掉到 0.1237、判对率 0.788，Spearman 还有 0.2847、判对率 0.993。
- **Winsor 缩尾有效但有边界**：1%–2% 污染时 Winsor 5% 的表现接近秩相关（2% 污染 IC 0.3070、判对率 0.995）；到 10% 污染时 Winsor 5% 掉到 0.1361、判对率 0.810，秩相关还有 0.2589、判对率 0.972。缩尾按固定分位切，污染比例超过切点后一样被打穿。
- **两个反直觉结果**：噪声 t 分布自由度 2.5（极厚尾）时，Spearman IC 反而高于 Pearson（0.4778 对 0.3901），因为厚尾噪声把 Pearson 的分母撑大；真关系为凸幂次 y=β·sign(x)|x|³ 时，Pearson IC 反而更高（0.620 对 0.479），因为幂次放大了大 x 处的信号，Pearson 对幅值敏感在这里是优势。

先把话说清：这是**估计量稳健性**实验，不是「哪个 IC 更赚钱」的实验。IC 高低与策略收益之间还隔着分层、组合构建和成本，本站 `robust-statistics-quant` 讲的是中位数/MAD 工具箱，本文只盯 IC 这一个指标在脏数据下的行为。

## 二、五个估计量与真值基准

比较对象：Pearson（原始值）、Spearman（先转秩再算 Pearson）、Kendall τ（一致对减不一致对）、Winsor 1% 与 5%（先按分位截尾再算 Pearson）。横截面生成机制是 x∼N(0,1)，y=β·sign(x)|x|^γ+ε，β=0.35；噪声 ε 可取标准正态或标准化 t 分布；污染以给定概率把某只股票的 y 加上 ±12 倍跳跃，模拟乌龙指。

「真值」的定义是关键：不能拿 Pearson 的理论值当所有估计量的靶子。做法是先用 n=3000、60 期、无污染的大样本算出每个估计量各自的均值，当作它自己的干净基准；后面所有偏差都相对这个基准算。这样比较公平——Spearman 与 Pearson 对同一分布本来就有不同的期望值。

方向判对率是另一条更贴近实盘的指标：真 β>0 时，估计出的 IC 也>0 就算对。因子研究里最贵的错误不是 IC 偏低，而是符号判反导致多空做反。

实现上有两个细节会影响复现。第一，Spearman 是把两列各自转成秩次（用平均秩处理并列）后再算 Pearson，不是先四舍五入收益；Kendall τ 按一致性对计数，本文直接调用科学计算库的实现，与手算公式在同一样本上一致到浮点精度。第二，所有比较共用同一组随机数流：污染比例扫描从同一个种子重新生成每个比例的样本，厚尾扫描也复用同一批因子值 x，只替换噪声 ε。如果不共用随机数，1% 与 5% 档之间的差异会被抽样噪声污染，结论方向可能反过来——本站关于共同随机数的踩坑记录里已有这类先例。

为什么污染用「加 ±12 倍跳跃」而不是直接替换为极端值？因为真实乌龙指是叠加在正常成交上的一笔异常价，不是把当天收益整体换掉。跳跃方向随机取正负，避免把因子方向人为绑定；污染个股按无放回抽样，保证同一期的脏点互不重复。这些设定都写在代码里，读者可以改成自己数据里的脏点分布再跑一遍。

再看基准数字的内部一致性：干净基准 Pearson 0.3302、Spearman 0.3158，差距来自 x 与 ε 都是连续分布但 Pearson 用幅值、Spearman 用排序；Kendall τ 0.2137 与 Spearman 的比值约 1.48，接近连续分布下的理论关系 2/π 的倒数 1.57，差异来自有限样本与 β 不为零时的分布偏度。这个校验说明模拟设置没有系统性错误。


## 三、污染比例：1% 就够把 Pearson 打歪

污染比例从 0 扫到 10%，结果不是线性的。0.5% 时四种估计量都还稳（Pearson 0.3222、偏差 −0.0081）。到 1%，Pearson 突然掉到 0.2158、偏差 −0.1145，同时方向判对率从 0.995 跌到 0.928；Spearman 只微降到 0.3073。原因是 Pearson 的相关系数对离群点按幅值平方加权，一个 ±12 倍的跳跃能顶掉几十个正常观测；秩相关只看排序，跳跃多大都一样。

Winsor 的行为值得单独说：1% 污染时 Winsor 5% 的 IC 是 0.3143、判对率 0.988，几乎和秩相关一样好——因为截尾把跳跃压到了分位边界。但 5% 污染时 Winsor 5% 掉到 0.2856、判对率 0.983，Winsor 1% 已崩到 0.1277、判对率 0.812；10% 时 Winsor 5% 也掉到 0.1361。缩尾不是万能药，切点必须比污染比例宽，一旦污染超过切点，被截掉的观测本身就带着信号，截尾反而制造偏差。

实践含义直接：如果数据管线可能有 1%–2% 的脏收益，把默认的 Pearson IC 换成 Spearman，或者至少同时报一个秩相关；用 Winsor 的话，切点要按脏数据比例定，5% 是本文设定下的下限而非通用安全值。

## 四、厚尾与非线性：两个方向的反转

厚尾实验（无污染，只改噪声 t 分布自由度）给出第一个反转：df=2.5 时 Pearson IC 0.3901、Spearman 0.4778；df=8 时两者几乎相等（0.3231 对 0.3242）；df=30 时 Pearson 反超（0.3291 对 0.3130）。机制在标准差列：df=2.5 时 Pearson 的跨期标准差 0.1186，Spearman 只有 0.0877——厚尾把 Pearson 的分母（收益标准差）撑得忽大忽小，IC 被压低且不稳；秩相关对幅值不敏感，反而稳定地捕捉到单调关系。

第二个反转在非线性。真关系 y=β·sign(x)|x|^γ，γ 从 0.5 扫到 3。γ=1（线性）时 Pearson 0.330、Spearman 0.316，符合直觉；γ=3 时 Pearson 升到 0.620、Spearman 只到 0.479，Kendall τ 0.345。常见说法「非线性关系用秩相关」在这里不成立：幂次变换是**单调**的，没有打乱排序，但把大 x 处的信号放大，Pearson 对幅值敏感恰好成了优势。秩相关丢掉了「大信号更重要」这层信息。所以正确的判断标准不是线性/非线性，而是**关系是否单调、以及信号是否集中在尾部**：排序被打乱时秩相关赢，信号集中在尾部时 Pearson 可能赢。

## 五、样本量与 ICIR 幻觉

1% 污染下把横截面股票数 n 从 30 扫到 300：Pearson IC 均值在 0.1845–0.3237 间跳动，Spearman 稳定在 0.2981–0.3111；Pearson 的 ICIR（均值/跨期标准差）从 1.834 升到 4.146，看起来「样本越多因子越稳」，其实是污染下分子被压低但分母随 n 收敛更快造成的假象。只看 ICIR 会误判因子质量，必须同时看 IC 水平与污染敏感性。

```python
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
```


## 六、落地清单

1. **默认报 Spearman，Pearson 作对照**。若两者差距超过 0.02，先查脏数据再谈因子。
2. **Winsor 切点按脏数据比例定**，不要固定 1%/5%；超过 5% 污染时优先换秩相关。
3. **方向判对率单列**。IC 均值接近零但判对率 0.99 和判对率 0.75 是完全不同的因子。
4. **厚尾行情（df<4）别迷信 Pearson**；本文 df=2.5 时秩相关高 0.09。
5. **非线性先判断是否单调**。单调幂次关系下 Pearson 可能更优，非单调或排序被打乱才轮到秩相关。
6. **ICIR 必须与 IC 水平同报**，否则小样本污染会伪装成高稳定性。

## 七、五张图怎么读

![污染比例对各估计量偏差的影响](/images/rank-ic-winsorization-robustness/fig1_contamination.png)

图 1 左面板是相对各自干净基准的偏差，右面板是 IC 估计均值与基准虚线；Pearson 在 1% 处的断崖清晰可见。

![方向判对率](/images/rank-ic-winsorization-robustness/fig2_sign_accuracy.png)

图 2 显示 5% 污染时 Pearson 判对率掉到 0.788，秩相关仍 0.993——这是本文最实用的一张图。

![厚尾噪声下的 IC 与标准差](/images/rank-ic-winsorization-robustness/fig3_heavy_tail.png)

图 3 左面板是 IC 均值，右面板是跨期标准差；厚尾阶段秩相关标准差更小。

![非线性单调关系](/images/rank-ic-winsorization-robustness/fig4_nonlinear.png)

图 4 是 γ 扫描，显示 Pearson 在凸幂次关系下反超的反直觉结果。

![样本量与 ICIR](/images/rank-ic-winsorization-robustness/fig5_sample_icir.png)

图 5 左面板是 IC 均值随 n 的变化，右面板是 ICIR 的单调上升假象。
