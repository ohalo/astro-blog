---
title: "零分布右移 0.4，Storey 把 pi0 从 0.90 估成 0.68：理论 p 值让 BH 的假发现率冲到 47.7%，经验零修回 8.6%"
description: "12000 个单侧检验、真零 N(0.4,1.3²)、真备择 N(3.8,1²)、pi0=0.9：理论 N(0,1) 配 BH 找出 2075 个信号，其中 1018 个是真零，实际 FDR 0.4906。中心匹配估出零分布中心 0.427、尺度 1.266，换成经验零 p 值后 BH 找出 750 个、假 91 个、FDR 0.1213；局部 FDR 阈值进一步压到 0.0554，代价是功效从 0.9523 降到 0.3838。中心从 0 扫到 1.0 时理论 p 值下的 Storey pi0 从 0.899 掉到 0.398，经验 p 值下稳定在 0.904 到 0.908。附完整可运行代码与五张真实计算图。"
publishDate: '2026-12-07T10:25:00Z'
tags:
  - 量化
  - 多重检验
  - 经验零假设
  - 局部FDR
  - 因子筛选
  - Python
language: zh
difficulty: advanced
image: "/images/empirical-null-local-fdr-calibration/fig02_fdr_control.png"
---

## 一、结论先行：p 值的前提错在零分布

多因子筛选、事件研究、异常检测都在用同一套流程：把统计量转成 p 值，再跑 Benjamini-Hochberg 控制 FDR。这套流程有个很少被检查的前提——零假设下的统计量真的服从理论分布。

实盘数据里这个前提经常不成立。未建模的共同成分、截面相关、样本期的结构性漂移，都会让"真零"的 z 值整体偏移、变宽。此时理论 $N(0,1)$ 只是个方便的说法，不是数据里真实存在的分布。

12000 个单侧检验、真零 $N(0.4,1.3^2)$、真备择 $N(3.8,1^2)$、真比例 $\pi_0=0.9$，90 次重复：

- 理论 p 值配 BH，名义 $q=0.10$ 下的实际 FDR 是 **0.477**，中心漂到 1.0 时是 **0.706**。名义上的"每 10 个发现错 1 个"，实际错了将近一半。
- Storey 的 $\pi_0$ 估计在同一扫描里从 **0.899 掉到 0.398**，把真比例 0.9 读成 0.4。它测的不是零假设比例，而是零分布尾巴有多厚。
- 中心匹配从数据里估出零分布中心 **0.409**（真值 0.4）、尺度 **1.311**（真值 1.3）；换成经验零 p 值后，BH 的 FDR 回到 **0.086**，$\pi_0$ 估计稳定在 **0.905** 附近。
- 局部 FDR 更保守：FDR **0.043**，但功效只有 **0.330**；经验零 BH 是 **0.526**，理论零 BH 是 **0.955**——最后一个数字是假的，它靠把真零误判成信号堆出来的。
- 单次样本里，理论 BH 报告 2075 个发现、**1018 个是真零**；经验零 BH 报告 750 个、91 个真零；局部 FDR 报告 451 个、25 个真零。

一句话：先确认零分布长什么样，再谈多重检验校正。否则 BH 控制的是它以为的那个世界里的 FDR。

![理论零与真实零的错位](/images/empirical-null-local-fdr-calibration/fig01_null_mismatch.png)

## 二、实验设定：零分布自己会跑偏

每个样本抽 $m=12000$ 个 z 值，其中 90% 来自零分布、10% 来自备择：

$$
z_i\mid H_0\sim N(\delta,\sigma^2),\qquad z_i\mid H_1\sim N(3.8,1^2),
$$

基准设定 $\delta=0.4$、$\sigma=1.3$。单侧检验，$p_i=1-\Phi(z_i)$。真零的标签在模拟里是已知的，所以可以直接数出每次筛选里混进多少假发现——这是实盘里永远拿不到的裁判信息。

要比较三种校正：

1. **理论零 BH**：用 $p_i=1-\Phi(z_i)$ 直接跑 BH，这是最常见的默认做法。
2. **经验零 BH**：先从数据估出 $(\hat\delta,\hat\sigma)$，改用 $p_i=1-\Phi\bigl((z_i-\hat\delta)/\hat\sigma\bigr)$ 再跑 BH。
3. **局部 FDR**：在 z 的连续刻度上算后验零概率 $\mathrm{fdr}(z)=\pi_0 f_0(z)/f(z)$，取右侧连续满足 $\mathrm{fdr}\le q$ 的区间。

$\pi_0$ 用 Storey 估计 $\hat\pi_0(\lambda)=\#\{p_i>\lambda\}/((1-\lambda)m)$，$\lambda=0.5$。注意第 1 和第 2 种方法用的是不同的 p 值，因此得到的 $\hat\pi_0$ 也不同——这正是本文要量化的后果。

## 三、中心匹配：从直方图中央把零分布估出来

Efron 的经验零思路是：绝大多数检验落在零分布里，直方图中央那一段几乎全是真零，备择只在右尾泄漏一点。在中央窗口内，对数密度是二次的：

$$
\log f(z)=c+\frac{\delta}{\sigma^2}z-\frac{z^2}{2\sigma^2}.
$$

对中心区间的直方图计数取对数、按 $\sqrt{\text{count}}$ 加权做二次拟合，若二次项系数是 $a<0$、一次项是 $b$，则

$$
\hat\sigma=\sqrt{-\frac{1}{2a}},\qquad \hat\delta=b\,\hat\sigma^2.
$$

基准单次样本估出 $\hat\delta=0.427$、$\hat\sigma=1.266$，对真值 0.4 和 1.3 都算贴合。90 次重复的均值是 **0.409** 和 **1.311**。中心扫描从 0 到 1.0 时，$\hat\delta$ 从 **0.009** 跟到 **1.017**，没有系统压缩。

尺度扫描也能对上：$\sigma$ 从 1.0 到 1.5 时，$\hat\sigma$ 是 **1.005 / 1.152 / 1.307 / 1.517**。中心匹配在这组设定里是可用的，不需要更重的非参数拟合。

## 四、FDR 失控的算术

单次样本里，理论 p 值配 BH 选出 2075 个 z 值，其中 1018 个来自真零，**实际 FDR 0.4906**。原因不难算：真零 $N(0.4,1.3^2)$ 的 95% 分位是 $0.4+1.645\times1.3\approx2.54$，而理论阈值 1.645 会把大量落在 1.645 到 2.54 之间的真零判成显著。

换成经验零后，同一批数据里阈值移到 $0.427+1.645\times1.266\approx2.51$（再加上 BH 的排序修正），发现数从 2075 掉到 750，假发现从 1018 掉到 91，FDR **0.1213**。局部 FDR 的阈值在 $z\approx4.16$，只选 451 个、25 个假，FDR **0.0554**。

重复 90 次的平均结果更清楚：

| 真实中心 $\delta$ | 理论零 BH 的 FDR | 经验零 BH 的 FDR | 局部 FDR 的 FDR |
| --- | --- | --- | --- |
| 0.0（仅尺度错） | 0.296 | 0.085 | 0.031 |
| 0.2 | 0.385 | 0.083 | 0.037 |
| 0.4 | 0.477 | 0.086 | 0.043 |
| 0.6 | 0.564 | 0.084 | 0.047 |
| 0.8 | 0.642 | 0.086 | 0.056 |
| 1.0 | 0.706 | 0.085 | 0.058 |

注意 $\delta=0$ 那一行：中心没错，但尺度是 1.3，理论零 BH 的 FDR 仍有 **0.296**。只检查均值是否为零远远不够，尺度错一样会把 FDR 顶爆。经验零 BH 全程稳在 0.083 到 0.086，局部 FDR 更保守但随中心漂移略升。

![FDR 与功效随零分布中心漂移](/images/empirical-null-local-fdr-calibration/fig02_fdr_control.png)

## 五、$\pi_0$ 估计：理论 p 值把 0.90 读成 0.68

Storey 估计依赖"真零的 p 值近似均匀"这个条件。零分布错位时，真零的 p 值堆在小值区，尾部 $p>0.5$ 的比例被掏空，$\hat\pi_0$ 就往下掉。

中心扫描里，理论 p 值下的 $\hat\pi_0$ 从 **0.899**（$\delta=0$）一路掉到 **0.398**（$\delta=1.0$）；真值始终是 0.9。经验 p 值下，同一扫描给出 **0.904 到 0.908**，几乎贴着真值。

稀疏度扫描把这件事再验一遍：真 $\pi_0=0.7/0.8/0.9/0.95$ 时，理论 p 值估成 **0.531/0.606/0.681/0.720**，经验 p 值估成 **0.715/0.810/0.902/0.951**。低估 $\pi_0$ 会让 BH 的临界线 $q\,k/m$ 看起来更容易跨过，进一步放大 FDR——所以"错在零分布"和"错在稀疏度估计"是同一个源头。

![零分布参数与稀疏度的估计](/images/empirical-null-local-fdr-calibration/fig03_parameter_estimation.png)

![pi0 估计与中心窗口敏感性](/images/empirical-null-local-fdr-calibration/fig05_pi0_and_window.png)

## 六、局部 FDR：连续阈值不是免费升级

BH 给出一个全局阈值，低于它的所有 z 值一视同仁。局部 FDR 给每个 z 值一个后验零概率，信息更细，但代价有两层。

第一层是功效。$\delta=0.4$ 下，理论零 BH 的功效是 **0.955**、经验零 BH 是 **0.526**、局部 FDR 是 **0.330**。前者的高功效建立在 1018 个假发现上，不能算数；后两者才是"控制住错误"之后的真实代价。$\delta=1.0$ 时局部 FDR 功效只剩 **0.096**，经验零 BH 还有 **0.156**——零分布越往右跑，备择和零越难分开。

第二层是密度估计。局部 FDR 要估混合密度 $f(z)$，尾部样本稀疏时平滑窗口直接决定结果。本文用直方图加高斯平滑，单次样本在 $z\approx4.16$ 处跨过 0.1；窗口半宽从 0.8 放到 2.5，中心匹配的 $\hat\delta$ 从 **0.404** 挪到 **0.439**、$\hat\sigma$ 从 **1.314** 挪到 **1.331**，局部 FDR 的实际 FDR 从 **0.056** 降到 **0.035**。变化不大，但不能宣称对窗口不敏感——这是特定设定下的观察。

![局部 FDR 随 z 的连续变化](/images/empirical-null-local-fdr-calibration/fig04_local_fdr_curve.png)

## 七、边界与落地清单

- **单侧与双侧要分开。** 本文是右尾单侧检验，中心匹配用的也是对称中央窗口。双侧检验需要分别处理两尾，不能照搬。
- **经验零不是万能修复。** 它假设真零在中央区占绝对多数。若 $\pi_0$ 很低（比如 0.3 以下），中央区被备择污染，中心匹配会失准，本文没有覆盖这个区间。
- **先估零分布再算 p 值，顺序不能倒。** 用理论 p 值估出的 $\pi_0$ 再去修正 p 值，等于用错的结果当输入。
- **控制 FDR 不等于最大化发现数。** 经验零把 FDR 从 0.477 压到 0.086，发现数从 2075 掉到 750。少发现的那些里既有真零，也有真信号，这是必须接受的代价。
- **报告估计出的 $(\hat\delta,\hat\sigma)$。** 只报校正后的发现数，读者无法判断经验零是否可信。

## 八、完整代码

```python
# -*- coding: utf-8 -*-
"""经验零假设与局部 FDR：把理论 N(0,1) 当成真零分布，大规模检验会系统性错。
自包含：numpy/scipy/matplotlib 即可运行；所有密度估计与错误发现率来自真实模拟。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from scipy.stats import norm
from scipy.ndimage import gaussian_filter1d

SEED = 20261207
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "empirical-null-local-fdr-calibration")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"
M = 12000
Q = 0.10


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


def central_matching(z, halfwidth=1.5, nbins=90, lo=-4.5, hi=4.5):
    """Efron 中心匹配：在中央区对 log 直方图做加权二次拟合。
    log f(z) = c + (delta/sigma^2) z - z^2/(2 sigma^2)。
    """
    counts, edges = np.histogram(z, bins=nbins, range=(lo, hi))
    centers = (edges[:-1] + edges[1:]) / 2
    sel = (np.abs(centers) <= halfwidth) & (counts > 3)
    if sel.sum() < 8:
        return 0.0, 1.0
    a, b, _ = np.polyfit(centers[sel], np.log(counts[sel]), 2,
                         w=np.sqrt(counts[sel]))
    if a >= 0:
        return 0.0, 1.0
    sigma = np.sqrt(-1.0 / (2.0 * a))
    delta = b * sigma ** 2
    return float(delta), float(sigma)


def storey_pi0(p, lam=0.5):
    return float(np.clip(np.mean(p > lam) / (1.0 - lam), 0.01, 1.0))


def bh_index(p, q):
    order = np.argsort(p)
    m = len(p)
    hits = np.where(p[order] <= q * np.arange(1, m + 1) / m)[0]
    return order[:hits[-1] + 1] if len(hits) else np.array([], dtype=int)


def local_fdr_curve(z, delta, sigma, pi0, grid, bw_bins=3.0, nbins=120):
    f0 = norm.pdf(grid, delta, sigma)
    counts, edges = np.histogram(z, bins=nbins, range=(-5.0, 6.0), density=True)
    centers = (edges[:-1] + edges[1:]) / 2
    step = centers[1] - centers[0]
    smooth = gaussian_filter1d(counts, sigma=bw_bins * step / step, mode="nearest")
    f = np.interp(grid, centers, smooth, left=smooth[0], right=smooth[-1])
    return pi0 * f0 / np.maximum(f, 1e-8), f, f0


def lfdr_index(lf, grid, q):
    ok = lf <= q
    if not ok[-1]:
        return None
    k = len(grid) - 1
    while k > 0 and ok[k - 1]:
        k -= 1
    return float(grid[k])


def one_run(delta, sigma, pi0, alt_mu, alt_sd, rng, halfwidth=1.5):
    nul = rng.random(M) < pi0
    z = np.empty(M)
    z[nul] = delta + sigma * rng.standard_normal(int(nul.sum()))
    z[~nul] = rng.normal(alt_mu, alt_sd, int((~nul).sum()))

    p_th = 1.0 - norm.cdf(z)
    dhat, shat = central_matching(z, halfwidth=halfwidth)
    p_em = 1.0 - norm.cdf((z - dhat) / shat)
    pi_th = storey_pi0(p_th)
    pi_em = storey_pi0(p_em)

    grid = np.linspace(-3.5, 5.5, 451)
    lf, fmix, f0hat = local_fdr_curve(z, dhat, shat, pi_em, grid)
    thr = lfdr_index(lf, grid, Q)

    out = {}
    for name, mask in [
        ("bh_theory", np.isin(np.arange(M), bh_index(p_th, Q))),
        ("bh_empirical", np.isin(np.arange(M), bh_index(p_em, Q))),
        ("lfdr", np.zeros(M, dtype=bool) if thr is None else (z >= thr)),
    ]:
        found = int(mask.sum())
        false = int((mask & nul).sum())
        true = int((mask & ~nul).sum())
        out[name] = dict(found=found, false=false,
                         fdr=false / found if found else 0.0,
                         power=true / int((~nul).sum()))
    out.update(dict(dhat=dhat, shat=shat, pi_th=pi_th, pi_em=pi_em,
                    thr=thr if thr is not None else float(grid[-1]),
                    z=z, nul=nul, grid=grid, lf=lf, fmix=fmix, f0hat=f0hat,
                    pi0=pi0, delta=delta, sigma=sigma))
    return out


def summarize(delta, sigma, pi0, nrep, seed0, halfwidth=1.5):
    rows = []
    for k in range(nrep):
        r = one_run(delta, sigma, pi0, 3.8, 1.0,
                    np.random.default_rng(seed0 + k), halfwidth)
        rows.append(r)
    g = lambda key, sub=None: np.array([r[key] if sub is None else r[key][sub] for r in rows])
    return dict(
        delta=delta, sigma=sigma, pi0=pi0, nrep=nrep,
        dhat=g("dhat").mean(), dhat_sd=g("dhat").std(ddof=1),
        shat=g("shat").mean(), shat_sd=g("shat").std(ddof=1),
        pi_th=g("pi_th").mean(), pi_em=g("pi_em").mean(),
        thr=g("thr").mean(),
        bh_theory_fdr=g("bh_theory", "fdr").mean(),
        bh_theory_power=g("bh_theory", "power").mean(),
        bh_empirical_fdr=g("bh_empirical", "fdr").mean(),
        bh_empirical_power=g("bh_empirical", "power").mean(),
        lfdr_fdr=g("lfdr", "fdr").mean(),
        lfdr_power=g("lfdr", "power").mean(),
        bh_theory_found=g("bh_theory", "found").mean(),
        bh_empirical_found=g("bh_empirical", "found").mean(),
        lfdr_found=g("lfdr", "found").mean(),
    )


def main():
    base = one_run(0.4, 1.3, 0.9, 3.8, 1.0, np.random.default_rng(SEED))
    # 零分布中心漂移扫描：理论 p 值失效的主战场
    d_list = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    dscan = [summarize(d, 1.3, 0.9, 90, SEED + 1000 * (i + 1)) for i, d in enumerate(d_list)]
    # 尺度错设扫描
    s_list = [1.0, 1.15, 1.3, 1.5]
    sscan = [summarize(0.4, s, 0.9, 90, SEED + 5000 * (i + 1)) for i, s in enumerate(s_list)]
    # 稀疏度扫描
    p_list = [0.7, 0.8, 0.9, 0.95]
    pscan = [summarize(0.4, 1.3, p, 90, SEED + 7000 * (i + 1)) for i, p in enumerate(p_list)]
    # 中心匹配窗口敏感性：窗口越宽，备择泄漏越多
    w_list = [0.8, 1.2, 1.5, 2.0, 2.5]
    wscan = [summarize(0.4, 1.3, 0.9, 60, SEED + 11000 * (i + 1), hw)
             for i, hw in enumerate(w_list)]

    res = {
        "design": dict(seed=SEED, m=M, q=Q, alt_mu=3.8, alt_sd=1.0, nrep=90,
                       central_halfwidth=1.5),
        "baseline": dict(
            delta=0.4, sigma=1.3, pi0=0.9,
            dhat=base["dhat"], shat=base["shat"],
            pi_th=base["pi_th"], pi_em=base["pi_em"], thr=base["thr"],
            **{f"{k}_{s}": base[k][s] for k in
               ("bh_theory", "bh_empirical", "lfdr") for s in ("found", "false", "fdr", "power")},
        ),
        "delta_scan": dscan, "sigma_scan": sscan,
        "pi0_scan": pscan, "window_scan": [{**r, "halfwidth": w} for r, w in zip(wscan, w_list)],
    }
    # 图 4 需要的曲线
    res["curve"] = dict(grid=base["grid"].tolist(),
                        lfdr=base["lf"].tolist(),
                        fmix=base["fmix"].tolist(),
                        f0hat=base["f0hat"].tolist(),
                        thr=base["thr"])
    # 图 1 需要的单次样本 z
    res["sample"] = dict(z=base["z"].tolist(), nul=base["nul"].astype(int).tolist(),
                         dhat=base["dhat"], shat=base["shat"])

    # 图 1：理论零与真实零错位
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    zz = np.linspace(-3.5, 5.0, 500)
    ax.hist(base["z"], bins=90, range=(-4, 5), density=True, color="#cbd5e0", label="12000 个 z 统计量")
    ax.plot(zz, norm.pdf(zz), color=RED, lw=2, label="理论零 N(0,1)")
    ax.plot(zz, 0.9 * norm.pdf(zz, 0.4, 1.3) + 0.1 * norm.pdf(zz, 3.8, 1.0),
            color=BLUE, lw=2, label="真实混合分布")
    ax.plot(zz, 0.9 * norm.pdf(zz, base["dhat"], base["shat"]), color=GREEN, ls="--",
            lw=2, label=f"中心匹配：delta={base['dhat']:.2f}, sigma={base['shat']:.2f}")
    ax.axvline(1.645, color=ORANGE, ls=":", label="理论 p<0.05 阈值")
    ax.set_xlabel("z 统计量")
    ax.set_ylabel("密度")
    ax.set_title("零分布右移 0.4、放大 1.3 倍：理论阈值放进太多真零")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_null_mismatch.png"), dpi=140)
    plt.close(fig)

    # 图 2：FDR 控制
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ds = [r["delta"] for r in dscan]
    for key, col, lab in [("bh_theory_fdr", RED, "理论零 + BH"),
                          ("bh_empirical_fdr", BLUE, "经验零 + BH"),
                          ("lfdr_fdr", GREEN, "局部 FDR")]:
        axes[0].plot(ds, [r[key] for r in dscan], "o-", color=col, label=lab)
    axes[0].axhline(Q, color="k", ls="--", label="名义 q=0.10")
    axes[0].set_xlabel("真实零分布中心 delta")
    axes[0].set_ylabel("实际 FDR")
    axes[0].set_title("错用理论零：FDR 随中心漂移失控")
    for key, col, lab in [("bh_theory_power", RED, "理论零 + BH"),
                          ("bh_empirical_power", BLUE, "经验零 + BH"),
                          ("lfdr_power", GREEN, "局部 FDR")]:
        axes[1].plot(ds, [r[key] for r in dscan], "o-", color=col, label=lab)
    axes[1].set_xlabel("真实零分布中心 delta")
    axes[1].set_ylabel("功效")
    axes[1].set_title("控制住 FDR 的代价：功效曲线")
    for a in axes:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_fdr_control.png"), dpi=140)
    plt.close(fig)

    # 图 3：参数与 pi0 估计
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axes[0].plot(ds, [r["dhat"] for r in dscan], "o-", color=BLUE, label="估计 delta")
    axes[0].plot(ds, ds, color="k", ls="--", label="真值")
    axes[0].set_xlabel("真实 delta")
    axes[0].set_ylabel("中心匹配 delta")
    axes[0].set_title("中心漂移能被估出来")
    axes[1].plot(ds, [r["shat"] for r in dscan], "o-", color=ORANGE, label="估计 sigma")
    axes[1].axhline(1.3, color="k", ls="--", label="真值 1.3")
    axes[1].set_xlabel("真实 delta")
    axes[1].set_ylabel("中心匹配 sigma")
    axes[1].set_title("尺度被备择尾部轻微抬高")
    for a in axes:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_parameter_estimation.png"), dpi=140)
    plt.close(fig)

    # 图 4：局部 FDR 曲线
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    grid = np.array(res["curve"]["grid"])
    ax.plot(grid, res["curve"]["lfdr"], color=PURPLE, lw=2, label="local FDR")
    ax.axhline(Q, color="k", ls="--", label="q=0.10")
    ax.axvline(base["thr"], color=GREEN, ls=":", label=f"拒绝阈值 z={base['thr']:.2f}")
    ax.set_xlim(-1.5, 5.0)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("z 统计量")
    ax.set_ylabel("局部假发现概率")
    ax.set_title("局部 FDR 随 z 连续下降：不是一刀切阈值")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_local_fdr_curve.png"), dpi=140)
    plt.close(fig)

    # 图 5：pi0 估计与中心窗口敏感性
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ps = [r["pi0"] for r in pscan]
    axes[0].plot(ps, [r["pi_th"] for r in pscan], "o-", color=RED, label="理论 p 的 Storey 估计")
    axes[0].plot(ps, [r["pi_em"] for r in pscan], "o-", color=BLUE, label="经验 p 的 Storey 估计")
    axes[0].plot(ps, ps, color="k", ls="--", label="真值")
    axes[0].set_xlabel("真实 pi0")
    axes[0].set_ylabel("估计 pi0")
    axes[0].set_title("零分布错位时 pi0 估计跟着歪")
    ws = [r["halfwidth"] for r in res["window_scan"]]
    axes[1].plot(ws, [r["dhat"] for r in wscan], "o-", color=BLUE, label="估计 delta")
    axes[1].plot(ws, [r["shat"] for r in wscan], "o-", color=ORANGE, label="估计 sigma")
    axes[1].axhline(0.4, color=BLUE, ls=":", lw=1)
    axes[1].axhline(1.3, color=ORANGE, ls=":", lw=1)
    axes[1].set_xlabel("中心匹配窗口半宽")
    axes[1].set_ylabel("估计值")
    axes[1].set_title("窗口放宽：备择泄漏进来")
    for a in axes:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_pi0_and_window.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
```


## 参考文献

- Efron, B. (2004). Large-Scale Simultaneous Hypothesis Testing: The Choice of a Null Hypothesis. *Journal of the American Statistical Association*, 99(465), 96–104.
- Efron, B., Tibshirani, R., Storey, J. D., and Tusher, V. (2001). Empirical Bayes Analysis of a Microarray Experiment. *Journal of the American Statistical Association*, 96(456), 1151–1160.
- Benjamini, Y., and Hochberg, Y. (1995). Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing. *Journal of the Royal Statistical Society: Series B*, 57(1), 289–300.
- Storey, J. D. (2002). A Direct Approach to False Discovery Rates. *Journal of the Royal Statistical Society: Series B*, 64(3), 479–498.
