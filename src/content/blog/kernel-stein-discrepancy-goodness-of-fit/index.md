---
title: "同方差 t3 偏离抓到 99.8%、KS 只有 88.4%：核 Stein 检验在均值平移上却输给 KS 15.8 个百分点"
description: "n=200、500 次共同随机数的拟合优度对照：IMQ 核 Stein 判别在标准差放大 1.3 倍时功效 0.768 对 KS 的 0.544，在同方差 t3 上是 0.998 对 0.884；但均值平移 0.3 时只有 0.796 对 KS 的 0.954。U 统计量在原假设下均值 0.0000314，含对角项的 V 统计量却有 0.0250 的正偏。带宽 h=0.05 时尺度检验拒绝率 0.066、h=20 时双峰检验 0.081，看似全盲。对只需得分的 quartic 密度，虚警 5.0%、功效 0.746；把真实标准差 1.3 的数据当标准正态写得分，虚警升到 0.775。附完整代码与五张真实计算图。"
publishDate: '2026-12-06T01:20:00Z'
tags:
  - 量化
  - 拟合优度检验
  - 核方法
  - 统计推断
  - Python
language: zh
difficulty: advanced
image: "/images/kernel-stein-discrepancy-goodness-of-fit/fig02_power_compare.png"
---

## 一、结论先行：KSD 赢在形状，不赢在位置

检验一组收益是否来自某个理论分布，常用 KS 比经验分布与理论分布的差距。KS 需要完整的累积分布函数；当模型只写得出未归一化密度 $p(x)\propto\tilde p(x)$，配分函数算不出来，KS 就无从下手。核 Stein 判别（KSD）只用对数密度的梯度 $\nabla\log p$，绕开了归一化常数。

但绕开常数不等于全面更优。在 $n=200$、500 次共同随机数的对照里：标准差放大 1.3 倍时 KSD 功效 0.768，KS 只有 0.544；同方差 $t_3$ 厚尾下 KSD 是 0.998，KS 是 0.884；均值平移 0.3 个标准差时 KSD 反而只有 0.796，KS 达到 0.954。**KSD 的优势在尾部与形状，均值漂移这种一阶位置变化，KS 更直接。**

![四种检验在五类分布上的拒绝率](/images/kernel-stein-discrepancy-goodness-of-fit/fig02_power_compare.png)

## 二、 Stein 算子为什么能把分布变成零均值检验

若 $p$ 是可微密度，对任意满足条件的光滑函数 $f$ 有 Stein 恒等式

$$

\mathbb E_p\big[\nabla\log p(X)f(X)+\nabla f(X)\big]=0.

$$

把 $f$ 取成再生核希尔伯特空间里的代表元 $k(x,\cdot)$，就得到一个在 $H_0$ 下期望为零的核函数。取一维 inverse multi-quadratic 核 $k(x,y)=1/(1+(x-y)^2/h)$，记 $s(x)=\nabla\log p(x)$、$d=x-y$，则 Stein 核为

$$

h_p(x,y)=s(x)s(y)k+s(x)\partial_y k+s(y)\partial_x k+\partial_x\partial_y k.

$$

对应的 U 统计量排除对角项：

$$

U=\frac{1}{n(n-1)}\sum_{i\ne j}h_p(X_i,X_j).

$$

这一步不是洁癖。对角项 $h_p(x,x)$ 在 $H_0$ 下的均值一般是正的，把 $i=j$ 算进来的 V 统计量会因为自相似而系统偏高。450 次标准正态重复里，U 的均值是 0.0000314、标准差 0.01121，V 的均值却是 0.02505、标准差 0.01113——V 的 95% 分位是 0.0461，已经远超 U 的 0.0211。**用 V 做检验会把核函数自身的对角偏差当成分布偏离。**

![U 与 V 在原假设下的分布差异](/images/kernel-stein-discrepancy-goodness-of-fit/fig01_u_stat_null.png)

## 三、功效对照：赢在哪里，输在哪里

五种分布共用同一批重复数据：原假设 $N(0,1)$、均值平移 0.3、尺度放大 1.3、$t_3$ 除以 $\sqrt3$ 使方差为 1、两个标准差分量为 $\pm1.2$ 的双峰混合（总方差也归一为 1）。KSD 的 5% 阈值由 500 次原假设样本的经验 95% 分位给出，为 0.0207；KS 用已知正态的临界值 $1.3581/\sqrt n=0.0960$，不偷用数据估计参数。

原假设下 KSD 拒绝率 0.064、KS 0.066，都略高于名义 5%，这是 500 次重复和阈值估计的蒙特卡洛误差，不是系统性膨胀。四类偏离上的差异很清晰：

- 均值平移：KSD 0.796，KS 0.954，单看均值的 z 检验 0.988。位置变化本来就是 KS 的强项；
- 尺度放大：KSD 0.768，KS 0.544，方差 z 检验 0.998。KS 看的是最大累积概率差，同均值尺度扩张会部分抵消；
- 同方差 $t_3$：KSD 0.998，KS 0.884，方差检验只有 0.588。尾部形状差异正好落在 KSD 的得分信息上；
- 同方差双峰：KSD 1.000，KS 0.974，方差检验 0。方差完全相同的双峰骗过了矩检验，但没有骗过得分。

这里没有「谁全面碾压谁」的结论。真要盯均值漂移，先做 z 检验；担心未知形状偏离、又写不出归一化常数时，KSD 才是合适的工具。把两种检验并列报告，比只报一个漂亮数字诚实得多。

## 四、带宽是隐藏的超参数：一端看不见尾部，一端方差失控

IMQ 核的带宽 $h$ 决定「多远的点算相似」。$h$ 很小的时候，核只在邻近点之间传递信息，远处的尾部偏离被压到接近零；$h$ 很大的时候，核趋近常数，Stein 算子的信号被噪声淹没。320 次重复、每档带宽单独用 320 次原假设标定阈值的扫描结果：

- $h=0.05$：均值平移功效 0.091，尺度放大 0.066，几乎全盲；双峰仍有 0.963，因为两个峰各自内部很近；
- $h=0.5$：均值 0.713，尺度 0.700，厚尾 1.000；
- $h=1.5$：均值 0.953，尺度 0.950，厚尾 1.000，整体最好；
- $h=20$：均值 0.984，尺度 0.831，但厚尾掉到 0.369、双峰掉到 0.081。

![带宽从 0.05 到 20 的拒绝率扫描](/images/kernel-stein-discrepancy-goodness-of-fit/fig03_bandwidth.png)

所以「KSD 对双峰极敏感」是有条件的：在 $h=0.05$ 对双峰 0.963，在 $h=20$ 只有 0.081。任何不报带宽的 KSD 功效数字都不完整。实务做法是在多个尺度上算统计量再合并阈值，或者像本文这样把带宽当作模型选择项，用独立的原假设模拟标定后再报告。

## 五、只用得分：未归一化密度的检验

设目标密度 $\tilde p(x)\propto\exp(-x^4/4)$，配分函数没有简单闭式，得分是 $s(x)=-x^3$。用 Metropolis 采样生成原假设样本（同时由样本估出标准差 0.8183），再用等标准差正态作为备择。260 次重复下，quartic 原假设的拒绝率是 0.0500，对等方差正态的功效是 0.7462，原假设统计量均值 0.0000279、备择均值 0.0479。

![未归一化 quartic 目标上的 KSD 统计分布](/images/kernel-stein-discrepancy-goodness-of-fit/fig04_unnormalized_target.png)

这正是 KSD 相对 KS 的实质优势：整个检验只需要 $\nabla\log\tilde p$，不需要算 $\int\tilde p$。做贝叶斯模型检查、能量模型诊断或任何只知得分的密度时，这条路径是可用的。代价是必须能写出正确得分，下一节说明写错的后果。

## 六、得分错设才是真正的硬约束

把来自 $N(0,\sigma^2)$ 的数据当成标准正态，却仍用 $s(x)=-x$ 去算 KSD。以标准正态样本标定的阈值 0.0207 判定：真实 $\sigma=1.0$ 时拒绝率 0.0438；$\sigma=1.05$ 升到 0.0844；$\sigma=1.10$ 是 0.0938；$\sigma=1.20$ 跳到 0.3875；$\sigma=1.30$ 已达 0.7750；$\sigma=1.50$ 是 1.0000。统计量均值从 $-0.0012$ 单调升到 0.0864。

![得分模型错设下的虚警失控](/images/kernel-stein-discrepancy-goodness-of-fit/fig05_score_misspecification.png)

原因很直接：Stein 恒等式属于真实分布。用错得分后 $H_0$ 下的期望不再为零，KSD 检验的是「数据是否服从我写的那个得分模型」，而不是「数据是否服从任何合理分布」。所以报告格式应该是：写明完整得分函数、写明带宽及阈值来源、用同一批数据并列给出 KS 或矩检验，并把得分错设的敏感性作为边界条件写出来。**没有正确的得分，KSD 的零假设优势会变成虚警机器。**

## 七、放进量化流程：它该站在哪一关

KSD 检验的是分布假设，不是策略收益。一个合适的落点是风险模型残差：先用波动率模型标准化日收益，再检验标准化残差是否真的服从假定的标准正态或 $t$ 分布。本文的尺度实验说明，如果残差标准差被低估 30%，KSD 有 0.768 的概率识别出来，而只看突破次数的 VaR 回测经常放过这种尾部形状错误。不过，若模型本来就是标准正态且配分函数已知，KS 加均值方差检验已经足够便宜，没必要为了用核方法而用核方法；KSD 真正不可替代的场景，是密度只写得出未归一化形式、或形状偏离比一阶矩更重要的时候。

建议按三步落地：第一步，从自己写的得分函数抽样，确认检验在纸上数据的虚警率接近名义水平；第二步，人为注入已知强度与已知形状的偏离，测出该样本量下能抓住什么，不能抓住什么，不要把论文里的 0.998 直接搬到自己的样本量；第三步，在真实数据上报告统计量、带宽、阈值来源，并列给出 KS 或矩检验的结果。拒绝只说明数据与写的分布不一致，不能告诉你是哪一维出了问题——核把多维差异压成了一个标量，归因还得靠条件投影或逐维诊断补上。

```python
# -*- coding: utf-8 -*-
"""核 Stein  discrepancy 拟合优度检验：无归一化常数、带宽、功效与得分错设。
自包含：numpy/scipy/matplotlib 即可运行；固定随机流；输出 5 张真实图与 results.json。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from scipy.stats import kstest

SEED = 20261206
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "kernel-stein-discrepancy-goodness-of-fit")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"
N = 200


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


def ks_u_v(x, score, h):
    """一维 IMQ 核的 Stein 核 U/V 统计量；U 排除对角，H0 下期望为 0。"""
    s = score(x)
    d = x[:, None] - x[None, :]
    b = 1.0 + d * d / h
    k = 1.0 / b
    dk = -2.0 * d / (h * b * b)
    ddk = -2.0 / (h * b * b) + 8.0 * d * d / (h * h * b ** 3)
    mat = s[:, None] * s[None, :] * k - s[:, None] * dk + s[None, :] * dk - ddk
    n = x.size
    u = (mat.sum() - np.trace(mat)) / (n * (n - 1))
    v = mat.sum() / (n * n)
    return float(u), float(v)


def normal_score(x):
    return -x


def quartic_score(x):
    return -(x ** 3)


def sample_quartic(rng, n, burn=800, thin=8, scale=1.4):
    """Metropolis 采样 p(x) ∝ exp(-x^4/4)，无需归一化常数。"""
    x = 0.0
    out = []
    lp = -(x ** 4) / 4.0
    for i in range(burn + n * thin):
        prop = x + scale * rng.standard_normal()
        lq = -(prop ** 4) / 4.0
        if np.log(rng.random()) < lq - lp:
            x, lp = prop, lq
        if i >= burn and (i - burn) % thin == 0:
            out.append(x)
    return np.asarray(out)


def draw_alternatives(rng):
    z = rng.standard_normal(N)
    mix = np.where(rng.random(N) < 0.5, -1.2, 1.2) + 0.6 * rng.standard_normal(N)
    mix /= np.sqrt(1.44 + 0.36)
    return {
        "null": z,
        "shift": z + 0.30,
        "scale": 1.30 * z,
        "t3": rng.standard_t(3, N) / np.sqrt(3.0),
        "mixture": mix,
    }


def main():
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "n": N}

    # 实验一：U 统计无偏、V 统计有正偏（对角线自相关）
    reps1 = 450
    us, vs = [], []
    for _ in range(reps1):
        x = rng.standard_normal(N)
        u, v = ks_u_v(x, normal_score, 0.5)
        us.append(u)
        vs.append(v)
    us, vs = np.asarray(us), np.asarray(vs)
    res["unbiasedness"] = {
        "reps": reps1, "h": 0.5,
        "u_mean": float(us.mean()), "u_sd": float(us.std(ddof=1)),
        "v_mean": float(vs.mean()), "v_sd": float(vs.std(ddof=1)),
        "u_95": float(np.quantile(us, 0.95)), "v_95": float(np.quantile(vs, 0.95)),
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].hist(us, bins=30, color=BLUE, alpha=0.8)
    axes[0].axvline(0, color="k", ls="--", lw=1.3)
    axes[0].axvline(us.mean(), color=RED, lw=1.5, label=f"均值 {us.mean():.5f}")
    axes[0].set_title("U 统计：H0 下围绕 0")
    axes[1].hist(vs, bins=30, color=ORANGE, alpha=0.8)
    axes[1].axvline(0, color="k", ls="--", lw=1.3)
    axes[1].axvline(vs.mean(), color=RED, lw=1.5, label=f"均值 {vs.mean():.5f}")
    axes[1].set_title("V 统计：对角项带来正偏")
    for a in axes:
        a.set_xlabel("统计量取值")
        a.set_ylabel("重复次数")
        a.legend(fontsize=9)
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_u_stat_null.png"), dpi=140)
    plt.close(fig)

    # 实验二：同一批随机数上比较 KSD、KS 与均值/方差 z 检验的功效
    h0 = 0.5
    reps2 = 500
    null_stats = []
    for _ in range(reps2):
        x = rng.standard_normal(N)
        null_stats.append(ks_u_v(x, normal_score, h0)[0])
    crit = float(np.quantile(null_stats, 0.95))
    names = ["null", "shift", "scale", "t3", "mixture"]
    hits = {k: {"ksd": 0, "ks": 0, "zmean": 0, "zvar": 0} for k in names}
    ks_crit = 1.3581 / np.sqrt(N)
    for _ in range(reps2):
        data = draw_alternatives(rng)
        for name, x in data.items():
            if ks_u_v(x, normal_score, h0)[0] > crit:
                hits[name]["ksd"] += 1
            if kstest(x, "norm").statistic > ks_crit:
                hits[name]["ks"] += 1
            if abs(x.mean()) * np.sqrt(N) > 1.96:
                hits[name]["zmean"] += 1
            if abs(np.var(x, ddof=1) - 1.0) * np.sqrt(N / 2.0) > 1.96:
                hits[name]["zvar"] += 1
    power = {k: {m: v[m] / reps2 for m in v} for k, v in hits.items()}
    res["power"] = {"h": h0, "reps": reps2, "critical_95": crit,
                    "ks_critical": float(ks_crit), "rates": power}
    fig, ax = plt.subplots(figsize=(11, 4.6))
    xpos = np.arange(len(names))
    width = 0.2
    for i, (m, color) in enumerate((("ksd", BLUE), ("ks", RED), ("zmean", GREEN), ("zvar", ORANGE))):
        ax.bar(xpos + (i - 1.5) * width, [power[n][m] for n in names], width,
               color=color, label=m)
    ax.axhline(0.05, color="k", ls=":", lw=1)
    ax.set_xticks(xpos, ["正态(H0)", "均值+0.3", "尺度×1.3", "t3 同方差", "双峰同方差"])
    ax.set_ylabel("5% 水平下拒绝率")
    ax.set_title("同一批样本上四种检验的功效：KSD 不靠均值或方差取胜")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_power_compare.png"), dpi=140)
    plt.close(fig)

    # 实验三：IMQ 带宽扫描——带宽决定检验能看见多远的偏离
    hs = [0.05, 0.2, 0.5, 1.5, 5.0, 20.0]
    reps3 = 320
    bw = {}
    for h in hs:
        nulls = np.array([ks_u_v(rng.standard_normal(N), normal_score, h)[0]
                          for _ in range(reps3)])
        c3 = float(np.quantile(nulls, 0.95))
        row = {"critical": c3}
        for name in ["shift", "scale", "t3", "mixture"]:
            cnt = 0
            for _ in range(reps3):
                data = draw_alternatives(rng)
                if ks_u_v(data[name], normal_score, h)[0] > c3:
                    cnt += 1
            row[name] = cnt / reps3
        bw[str(h)] = row
    res["bandwidth_scan"] = {"reps": reps3, "rows": bw}
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for name, color in (("shift", GREEN), ("scale", RED), ("t3", ORANGE), ("mixture", PURPLE)):
        ax.plot(hs, [bw[str(h)][name] for h in hs], "o-", color=color, label=name)
    ax.axhline(0.05, color="k", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("IMQ 带宽 h")
    ax.set_ylabel("拒绝率")
    ax.set_title("带宽扫描：太小看不见尾部，太大方差失控")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_bandwidth.png"), dpi=140)
    plt.close(fig)

    # 实验四： quartic 目标只有得分，没有归一化常数；KSD 依然可做检验
    reps4 = 260
    quartic_null = []
    quartic_sd = []
    for _ in range(reps4):
        x = sample_quartic(rng, N)
        quartic_sd.append(float(np.std(x, ddof=1)))
        quartic_null.append(ks_u_v(x, quartic_score, 0.5)[0])
    c4 = float(np.quantile(quartic_null, 0.95))
    q_sd = float(np.mean(quartic_sd))
    q_alt, normal_wrong = [], []
    for _ in range(reps4):
        x = q_sd * rng.standard_normal(N)
        q_alt.append(ks_u_v(x, quartic_score, 0.5)[0])
        y = sample_quartic(rng, N)
        normal_wrong.append(ks_u_v(y, normal_score, 0.5)[0])
    res["quartic_unnormalized"] = {
        "reps": reps4, "h": 0.5, "target_sd": q_sd, "critical": c4,
        "null_reject": float(np.mean(np.asarray(quartic_null) > c4)),
        "power_vs_matched_normal": float(np.mean(np.asarray(q_alt) > c4)),
        "normal_score_reject_on_quartic": float(np.mean(np.asarray(normal_wrong) > c4)),
        "mean_stat_null": float(np.mean(quartic_null)),
        "mean_stat_alt": float(np.mean(q_alt)),
    }
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.hist(quartic_null, bins=25, color=BLUE, alpha=0.75, label="quartic H0")
    ax.hist(q_alt, bins=25, color=RED, alpha=0.65, label="等方差正态")
    ax.axvline(c4, color="k", ls="--", lw=1.4, label=f"95% 阈值 {c4:.4f}")
    ax.set_xlabel("KSD U 统计量（得分 -x³，无需归一化常数）")
    ax.set_ylabel("重复次数")
    ax.set_title("只用得分也能检验未归一化密度")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_unnormalized_target.png"), dpi=140)
    plt.close(fig)

    # 实验五：得分模型错设——把 N(0,sigma^2) 当成标准正态去检验
    sigmas = [1.0, 1.05, 1.10, 1.20, 1.30, 1.50]
    reps5 = 320
    rows5 = []
    for sg in sigmas:
        cnt = 0
        vals = []
        for _ in range(reps5):
            x = sg * rng.standard_normal(N)
            stat = ks_u_v(x, normal_score, 0.5)[0]
            vals.append(stat)
            cnt += stat > crit
        rows5.append({"sigma": sg, "reject_rate": cnt / reps5,
                      "mean_stat": float(np.mean(vals))})
    res["score_misspecification"] = {"reps": reps5, "null_critical_from_normal": crit,
                                     "rows": rows5}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].plot(sigmas, [r["reject_rate"] for r in rows5], "o-", color=RED)
    axes[0].axhline(0.05, color="k", ls=":", lw=1)
    axes[0].set_xlabel(r"真实标准差 $\sigma$（假设仍写 -x）")
    axes[0].set_ylabel("拒绝率")
    axes[0].set_title("得分错设：虚警迅速失控")
    axes[1].plot(sigmas, [r["mean_stat"] for r in rows5], "o-", color=PURPLE)
    axes[1].axhline(0, color="k", ls=":", lw=1)
    axes[1].set_xlabel(r"真实标准差 $\sigma$")
    axes[1].set_ylabel("KSD 统计量均值")
    axes[1].set_title("错设让 H0 下的期望不再为零")
    for a in axes:
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_score_misspecification.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
```

