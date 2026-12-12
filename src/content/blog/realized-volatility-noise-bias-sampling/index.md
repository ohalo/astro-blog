---
title: "采样越密波动率越不准：五种估计器在同一条含噪价格上的偏差地图——RV 从 −0.3% 爆到 +320%，归一化核守住 0.1%"
description: "本站写过已实现核、TSRV 与预平均各自怎么把微观结构噪声剥掉，但没有回答一个实操问题：同一条价格上到底该选谁。本文让五种估计器吃完全相同的 300 天路径：固定噪声 η=0.0004，把每日采样点从 20 加到 4000，朴素 RV 的相对偏差从 −0.29% 冲到 +320.6%，归一化三角核全程待在 −3.13%~+0.14%，预平均最差 −10.18%。固定 n=1000 扫噪声，η 从 0 加到 0.0032 时 RV 偏差 +5133%、稀疏 RV +153%，核只到 −6.1%、预平均 −1.4%。但核并非通吃：每日 1 次跳跃就把五种估计的中位数全部抬高，只有截尾 RV 稳在 1.80；噪声带 MA(1) 相关 ρ=−0.6 时 H=1 的核偏差 −38.5%，把带宽加到 H=10 才收到 −5.7%。n=1000、η=0.0004 的共同随机数配对里，核的相对 RMSE 9.95% 对 RV 80.3%，300 天中 100% 跑赢 RV、97% 跑赢 TSRV。附五张真实计算图与自包含脚本。"
publishDate: '2026-12-12T12:20:00Z'
tags:
  - 量化
  - 交易
  - 波动率估计
  - 高频数据
  - 微观结构噪声
  - Python
language: zh
difficulty: advanced
image: "/images/realized-volatility-noise-bias-sampling/fig1_sampling_grid.png"
---

## 一、结论先行：工具不是越多越好，是要知道边界在哪

本站已经把单件工具讲清楚了：[已实现核与微观结构噪声](/blog/realized-kernel-microstructure-noise/)用 lag1 自协方差抵消 2Nη²，[TSRV 二次变差](/blog/tsrv-two-scale-volatility/)用两尺度外推，[预平均去噪](/blog/realized-kernel-preaveraging/)给出波动分解。这一篇做的是**选择图**：让五种估计器在同一批价格路径上比赛，看谁在什么格子赢。

固定当日积分波动 IV=0.0004、噪声 η=0.0004、300 个交易日，五个估计器在 n=1000 上的相对偏差与 RMSE：

| 估计器 | 相对偏差 | 相对 RMSE | 中位数/真值 |
|---|---|---|---|
| RV 全采样 | +79.80% | 80.28% | 1.792 |
| 稀疏 RV（K≈√n） | −0.46% | 24.39% | 0.972 |
| TSRV | −0.93% | 37.82% | 0.907 |
| 归一化三角核 | −0.58% | 9.95% | 0.997 |
| 预平均 | −1.65% | 18.71% | 0.961 |

结论很直接：**iid 噪声下归一化核在偏差和方差上同时最好**；预平均偏差小但方差大，稀疏 RV 与 TSRV 是「便宜但抖」的备选。但这个排序会在跳跃和相关噪声面前翻掉，第四、五节给出反转点。

## 二、实验设计：真值已知，噪声可控

有效对数价格是当日 IV 固定的布朗运动，观测价 p_i = f_i + ε_i。iid 噪声时收益的一阶自协方差 E[r_i r_(i−1)] = −η²，所以噪声方差直接从数据估：η̂² = max(0, −mean(r_i r_(i−1)))。五种估计器都用当日观测价格，不偷看真值：

- RV：Σr_i²，期望 IV + 2nη²；
- 稀疏 RV：步长 K=√n 的非重叠收益平方和，期望 IV + 2nη²/K；
- TSRV：K 个错位子采样的平均减去 RV/K，再乘 K/(K−1) 修有限样本端点；
- 归一化三角核：γ0 + 2Σ w_h γ_h，w_h=(H+1−h)/H，**特意让 w1=1**，否则 lag1 的 2Nη² 永远扣不干净；
- 预平均：三角权 g_j=min(j/K, 1−j/K) 的移动平均增量平方和，减去 η̂²·φ/ψ 的偏差项。

## 三、采样密度：RV 的爆炸是确定性的

![](/images/realized-volatility-noise-bias-sampling/fig1_sampling_grid.png)

η 固定在 0.0004，把每日采样点从 20 加到 4000：RV 偏差从 −0.29% 一路涨到 +320.6%，几乎与 n 成正比（20→50→100→200→500→1000→2000→4000 对应 −0.29%/2.72%/8.01%/16.17%/39.82%/79.76%/160.14%/320.60%）。这不是「高频数据更准」，是把噪声平方和当成了波动。四种抗噪估计器全程贴在零附近：归一化核 −3.13%~+0.14%，预平均 −10.18%~+0.03%，稀疏 RV −4.66%~+4.82%，TSRV −4.60%~+1.01%。**采样密度本身不是问题，用错估计器才是。**

## 四、噪声量级：稀疏 RV 先扛不住

![](/images/realized-volatility-noise-bias-sampling/fig2_noise_level.png)

固定 n=1000 扫 η。η=0 时五种估计器偏差都在 ±2.4% 内，说明实现本身没有系统性错误。η 抬到 0.0032 时，RV 偏差 +5133.3%、稀疏 RV +153.0%，而 TSRV 仍是 +1.8%，归一化核 −6.1%，预平均 −1.4%。稀疏 RV 的优势依赖 √n 的步长把噪声项 K 倍缩小，噪声一大这个缩小就不够；预平均的三角权把噪声压得更狠，代价是方差更大。

## 五、跳跃：五种估计器一起失守

![](/images/realized-volatility-noise-bias-sampling/fig3_jump_contamination.png)

给每日加 1、2、4 次幅度 1.2% 的跳跃，真 IV 不变。五种估计的中位数全部被抬高：RV 从 1.803 倍涨到 3.233 倍，TSRV 0.909→2.266，预平均 0.963→2.431，归一化核 0.997→2.425。唯一稳住的是截尾 RV：1.802→1.796→1.794→1.796，阈值用 4 倍局部中位数绝对偏差。**抗噪不等于抗跳**——核与预平均设计出来对付的是零均值噪声，跳跃是带方向的大幅真收益，它们的交叉项只会把它算进波动。实盘里遇到财报、涨跌停打开、指数调仓，先把跳点剔出来再估 IV。

## 六、相关噪声：带宽这时候才值钱

![](/images/realized-volatility-noise-bias-sampling/fig4_kernel_bandwidth.png)

把噪声改成 MA(1)，系数 ρ 从 −0.6 扫到 +0.6。iid 假设下 H=1 的归一化核本该完美，但 ρ=−0.6 时它的偏差是 −38.5%，ρ=+0.6 时 +37.9%；把带宽加到 H=10，同样两端收窄到 −5.7% 和 +1.7%。H=2 与 H=5 居中（ρ=−0.6 时 −19.7% 与 −8.7%）。预平均因为三角权对相邻噪声做了平滑，全程只有 −3.0%~−1.4%；TSRV 在 −1.4%~−0.7% 之间。**结论不是「H 越大越好」，而是 iid 噪声用 H=1~2、噪声有明显序列相关再加大带宽**——带宽选择是个模型选择问题，不是调参审美的问题。

## 七、配对比较：共同随机数下的胜率

![](/images/realized-volatility-noise-bias-sampling/fig5_bias_variance_map.png)

在 n=1000、η=0.0004 的同一批 300 天价格上逐日配对（差值均值除以标准误给出 t）：核减 RV 的均值 −0.0003215、t=−118.4、300 天里 100% 更接近真值；预平均减 RV 的 t=−70.9、同样 100% 胜出；TSRV 减 RV 的 t=−35.4、胜率 97%。这里有个诚实的提醒：t 值这么大是因为 RV 的偏差是系统性的，不是因为核没有抽样误差——核自身的相对 RMSE 仍有 9.95%，只是比 RV 的 80.3% 小一个量级。

## 八、落地清单

一张判断表就够：(1) 先看噪声/信号比，n 大而 η 也大时直接弃用 RV；(2) iid 噪声优先归一化三角核 H=1~2，确认噪声有 MA 结构再扩到 H=5~10；(3) 数据里可能有跳点时先做截尾，或者干脆用截尾 RV 当稳健基准；(4) 只想快速看个量级、能接受 20% 量级抖动时用稀疏 RV；(5) TSRV 在本文设定下偏差虽小但 RMSE 37.8%，别被「无偏」两个字骗了，报数要同时报方差。与[HAR-RV 建模](/blog/realized-volatility-har-model/)衔接时，注意输入序列的估计误差会直接传进回归，本文的偏差地图可以当作前置体检。

边界：本文的有效价格是纯扩散加有限次跳跃，没有日内周期性与杠杆效应；噪声方差靠收益一阶自协方差估计，若噪声本身相关（第六节）这一项就不再等于 −η²，核偏差会随 ρ 变化。所有数字可由下方脚本复跑。

为什么预平均的偏差能稳住，值得把账算一遍。三角权 g_j=min(j/K, 1−j/K) 把相邻 K 个噪声差分做加权平均，有效价格部分的方差是 σ²·Σg_j²，噪声部分的方差是 η²·Σ(g_j−g_(j+1))²，两者之比 φ/ψ 随 K 增大按 1/K² 衰减。所以预平均把噪声压成小量，再按估计出的 η̂² 做一次显式扣减。代价也很明确：K 取 √n 时只有约 n/K 个近似独立的移动平均增量，方差下降慢，这就是它 RMSE 18.7% 高于核 9.95% 的原因。核走的是另一条路——不去平滑，而是直接把 γ_1 里那 −nη² 乘二扣掉，样本里这一项的信息量更大，方差自然更小。两条路在理论上都一致，差距全在有限样本效率。

再看 TSRV 为什么「偏差小、RMSE 大」。它用 K 个错位子采样估同一个 IV，再把全采样 RV 的噪声平台减掉，期望上抵消得很干净；但每个子采样只有 n/K 个收益，估计量本身抖。本文把 K 取 n^(2/3) 并限制不超过 n/4，同时对每个子采样按自己的可用收益数归一化——如果不做这一步，端点处少一两个收益就会制造 8%~10% 的假偏差，这是初版实现里真实踩到的坑，修正后 η=0 时偏差从 −7.9% 回到 +2.3%。这也解释了为什么第三节的 TSRV 曲线在大 n 才贴近零：子采样长度不足时，有限样本端点效应比噪声本身更碍事。

把这两条实现细节并进落地判断：如果你要的是**点估计**，核优先；如果要的是**稳定进入 HAR 回归的序列**，可以比较核与预平均在你自己数据上的滚动均值方差，别只看单日 RMSE；如果噪声结构未知，可以同时报 H=1 与 H=10 两个核读数，它们的差距本身就是噪声序列相关的诊断量。

## 九、完整代码

```python
# -*- coding: utf-8 -*-
"""五种已实现波动率估计器在同一条含噪价格上的选择图.

DGP：有效对数价格是布朗运动（当日积分波动 IV 固定），叠加 iid 微观结构噪声，
可选跳跃层与 MA(1) 相关噪声。五种估计：RV、稀疏 RV、TSRV、Parzen 已实现核、
三角预平均。全部估计只用当日观测价格，噪声二阶矩由收益率一阶自协方差估计。

五组实验：采样密度 n 扫描、噪声量级 η 扫描、跳跃污染、相关噪声与核带宽、
共同随机数下的配对 RMSE。图与 results.json 写到
public/images/realized-volatility-noise-bias-sampling/。
"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "realized-volatility-noise-bias-sampling")
os.makedirs(OUT, exist_ok=True)

SEED = 20261212
IV = 0.0004
DAYS = 300
BLUE, RED, GREEN, ORANGE, PURPLE, GRAY = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1", "#4a5568"


def generate(n, eta, seed, n_jump=0, jump_size=0.01, ma_rho=0.0):
    """生成一条日内观测价格。有效价格 IV 固定；返回 (价格, 有效价格)。"""
    rng = np.random.default_rng(seed)
    inc = rng.standard_normal(n) * math.sqrt(IV / n)
    eff = np.concatenate([[0.0], np.cumsum(inc)])
    if n_jump > 0:
        idx = rng.choice(np.arange(1, n + 1), size=n_jump, replace=False)
        signs = rng.choice([-1.0, 1.0], size=n_jump)
        for at, sg in zip(idx, signs):
            eff[at:] += jump_size * sg
    w = rng.standard_normal(n + 1)
    if abs(ma_rho) > 1e-12:
        eps = np.empty(n + 1)
        eps[0] = w[0]
        eps[1:] = ma_rho * w[:-1] + math.sqrt(1.0 - ma_rho**2) * w[1:]
        eps *= eta
    else:
        eps = w * eta
    return eff + eps, eff


def eta2_from_r(r):
    """微观结构噪声方差：收益一阶自协方差为 −η²。"""
    return max(0.0, -float(np.mean(r[1:] * r[:-1])))


def rv(p):
    r = np.diff(p)
    return float(r @ r)


def rv_sparse(p):
    """单尺度稀疏 RV：步长 K 的非重叠收益平方和，期望 IV + 2nη²/K。"""
    n = len(p) - 1
    K = max(2, int(round(math.sqrt(n))))
    d = np.diff(p[::K])
    return float(d @ d)


def tsrv(p):
    """两尺度：子采样稀疏和乘 K²/n，减 K 倍全样本 RV/n 的噪声平台。"""
    n = len(p) - 1
    K = max(2, min(int(round(n ** (2.0 / 3.0))), n // 4))
    r = np.diff(p)
    sparse = 0.0
    used = 0
    for k in range(K):
        q = p[k::K]
        cnt = len(q) - 1
        if cnt < 2:
            continue
        d = np.diff(q)
        sparse += float(d @ d) * (n / (K * cnt))
        used += 1
    if used == 0:
        return float(r @ r)
    sparse /= used
    return (K / (K - 1.0)) * (sparse - float(r @ r) / K)


def realized_kernel(p, H=2):
    """归一化三角核：γ0 + 2Σ w_h γ_h，w_h = (H+1−h)/H 保证 w_1=1。"""
    r = np.diff(p)
    out = float(r @ r)
    for h in range(1, min(H, len(r) - 1) + 1):
        w = (H + 1.0 - h) / H
        out += 2.0 * w * float(r[h:] @ r[:-h])
    return out


def preaverage(p):
    """三角预平均：减去由噪声一阶差分估计出的偏差项。"""
    r = np.diff(p)
    n = len(r)
    K = max(4, min(int(round(math.sqrt(n))), n // 3))
    if K < 4:
        return float(r @ r)
    j = np.arange(1, K)
    g = np.minimum(j / K, 1.0 - j / K)
    psi = float(g @ g) / K
    dg = np.concatenate([[g[0]], np.diff(g), [-g[-1]]])
    phi = float(dg @ dg) / K
    if psi <= 1e-12:
        return float(r @ r)
    s = np.convolve(r, g[::-1], mode="valid")
    m = len(s)
    if m == 0:
        return float(r @ r)
    return n * (float(s @ s) / (m * K * psi) - eta2_from_r(r) * phi / psi)


def truncated_rv(p, c=4.0):
    r = np.diff(p)
    scale = 1.4826 * np.median(np.abs(r - np.median(r)))
    if scale <= 0:
        return float(r @ r)
    keep = np.abs(r) < c * scale
    return float(r[keep] @ r[keep])


def all_estimates(p, H=2):
    return {
        "rv": rv(p),
        "sparse": rv_sparse(p),
        "tsrv": tsrv(p),
        "kernel": realized_kernel(p, H),
        "preavg": preaverage(p),
        "rv_trunc": truncated_rv(p),
    }


def stats(vals):
    a = np.asarray(vals)
    return {
        "bias": round(float(np.mean(a) / IV - 1.0), 6),
        "rmse": round(float(np.sqrt(np.mean((a - IV) ** 2)) / IV), 6),
        "median": round(float(np.median(a) / IV), 6),
    }


def exp1():
    ns = [20, 50, 100, 200, 500, 1000, 2000, 4000]
    eta = 0.0004
    out = {"ns_grid": ns, "eta_grid": eta}
    for name in ("rv", "sparse", "tsrv", "kernel", "preavg"):
        out[name] = []
    for n in ns:
        acc = {k: [] for k in ("rv", "sparse", "tsrv", "kernel", "preavg")}
        for d in range(DAYS):
            p, _ = generate(n, eta, SEED + 7919 * d)
            e = all_estimates(p)
            for k in acc:
                acc[k].append(e[k])
        for k in acc:
            out[k].append(stats(acc[k])["bias"])
    return out


def exp2():
    etas = [0.0, 0.0001, 0.0002, 0.0004, 0.0008, 0.0016, 0.0032]
    n = 1000
    out = {"eta_levels": etas, "n_fixed": n}
    for name in ("rv", "sparse", "tsrv", "kernel", "preavg"):
        out[name] = []
    for eta in etas:
        acc = {k: [] for k in ("rv", "sparse", "tsrv", "kernel", "preavg")}
        for d in range(DAYS):
            p, _ = generate(n, eta, SEED + 100000 + 7919 * d)
            e = all_estimates(p)
            for k in acc:
                acc[k].append(e[k])
        for k in acc:
            out[k].append(stats(acc[k])["bias"])
    return out


def exp3():
    out = {"jumps_per_day": [0, 1, 2, 4], "rv": [], "rv_trunc": [], "tsrv": [], "preavg": [], "kernel": []}
    n, eta, js = 1000, 0.0004, 0.012
    for nj in out["jumps_per_day"]:
        acc = {k: [] for k in ("rv", "rv_trunc", "tsrv", "preavg", "kernel")}
        for d in range(DAYS):
            p, _ = generate(n, eta, SEED + 200000 + 7919 * d, n_jump=nj, jump_size=js)
            e = all_estimates(p)
            for k in acc:
                acc[k].append(e[k])
        for k in acc:
            out[k].append(stats(acc[k])["median"])
    return out


def exp4():
    """相关噪声下核带宽的作用：MA(1) 噪声的 lag2 交叉项不再为零。"""
    out = {"rho": [-0.6, -0.3, 0.0, 0.3, 0.6], "kernel_h1": [], "kernel_h2": [], "kernel_h5": [], "kernel_h10": [], "tsrv": [], "preavg": []}
    n, eta = 1000, 0.0004
    for rho in out["rho"]:
        acc = {k: [] for k in ("kernel_h1", "kernel_h2", "kernel_h5", "kernel_h10", "tsrv", "preavg")}
        for d in range(DAYS):
            p, _ = generate(n, eta, SEED + 300000 + 7919 * d, ma_rho=rho)
            e = all_estimates(p, H=2)
            acc["kernel_h1"].append(realized_kernel(p, 1))
            acc["kernel_h2"].append(e["kernel"])
            acc["kernel_h5"].append(realized_kernel(p, 5))
            acc["kernel_h10"].append(realized_kernel(p, 10))
            acc["tsrv"].append(e["tsrv"])
            acc["preavg"].append(e["preavg"])
        for k in acc:
            out[k].append(stats(acc[k])["bias"])
    return out


def exp5():
    """共同随机数配对：同一批日内价格上逐日比较，给出差值均值与标准误。"""
    n, eta = 1000, 0.0004
    names = ("rv", "sparse", "tsrv", "kernel", "preavg")
    acc = {k: [] for k in names}
    for d in range(DAYS):
        p, _ = generate(n, eta, SEED + 400000 + 7919 * d)
        e = all_estimates(p)
        for k in names:
            acc[k].append(e[k])
    out = {"n_main": n, "eta_main": eta, "iv_main": IV, "summary": {}, "paired": {}}
    for k in names:
        out["summary"][k] = stats(acc[k])
    for k in names:
        if k == "rv":
            continue
        diff = np.asarray(acc[k]) - np.asarray(acc["rv"])
        out["paired"][f"{k}_minus_rv"] = {
            "mean": round(float(np.mean(diff)), 9),
            "se": round(float(np.std(diff, ddof=1) / math.sqrt(len(diff))), 9),
            "t": round(float(np.mean(diff) / (np.std(diff, ddof=1) / math.sqrt(len(diff)))), 4),
            "win_rate": round(float(np.mean(np.abs(np.asarray(acc[k]) - IV) < np.abs(np.asarray(acc["rv"]) - IV))), 6),
        }
    return out


def fig1(res):
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    x = res["ns_grid"]
    for k, c, lb in (("rv", RED, "RV 全采样"), ("sparse", ORANGE, "稀疏 RV"), ("tsrv", BLUE, "TSRV"), ("kernel", GREEN, "已实现核 H=2"), ("preavg", PURPLE, "预平均")):
        ax.plot(x, res[k], marker="o", ms=4, label=lb, color=c, lw=1.7)
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_xscale("log"); ax.set_xticks(x); ax.set_xticklabels([str(v) for v in x], fontsize=8)
    ax.set_xlabel("每日采样点数 n（对数轴）")
    ax.set_ylabel("相对偏差")
    ax.set_title("采样越密，RV 越爆炸；抗噪估计器各自稳住", fontsize=11)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "fig1_sampling_grid.png")
    fig.savefig(p); plt.close(fig); return p


def fig2(res):
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    x = res["eta_levels"]
    for k, c, lb in (("rv", RED, "RV"), ("sparse", ORANGE, "稀疏 RV"), ("tsrv", BLUE, "TSRV"), ("kernel", GREEN, "已实现核"), ("preavg", PURPLE, "预平均")):
        ax.plot(x, res[k], marker="o", ms=4, label=lb, color=c, lw=1.7)
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_xlabel("微观结构噪声标准差 η")
    ax.set_ylabel("相对偏差")
    ax.set_title("固定 n=1000：噪声抬升时哪些估计器先崩", fontsize=11)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "fig2_noise_level.png")
    fig.savefig(p); plt.close(fig); return p


def fig3(res):
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    x = res["jumps_per_day"]
    for k, c, lb in (("rv", RED, "RV"), ("rv_trunc", ORANGE, "截尾 RV"), ("tsrv", BLUE, "TSRV"), ("kernel", GREEN, "已实现核"), ("preavg", PURPLE, "预平均")):
        ax.plot(x, res[k], marker="o", ms=4, label=lb, color=c, lw=1.7)
    ax.axhline(1.0, color=GRAY, lw=1, ls="--")
    ax.set_xlabel("每日跳跃次数")
    ax.set_ylabel("IV 估计 / 真值（中位数）")
    ax.set_title("跳跃不是噪声：五种估计器一起被抬高", fontsize=11)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "fig3_jump_contamination.png")
    fig.savefig(p); plt.close(fig); return p


def fig4(res):
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    x = res["rho"]
    for k, c, lb in (("kernel_h1", GRAY, "核 H=1"), ("kernel_h2", BLUE, "核 H=2"), ("kernel_h5", GREEN, "核 H=5"), ("kernel_h10", ORANGE, "核 H=10"), ("preavg", PURPLE, "预平均")):
        ax.plot(x, res[k], marker="o", ms=4, label=lb, color=c, lw=1.7)
    ax.axhline(0, color=GRAY, lw=0.8, ls="--")
    ax.set_xlabel("微观结构噪声 MA(1) 系数 ρ")
    ax.set_ylabel("相对偏差")
    ax.set_title("噪声相关时带宽才真正起作用", fontsize=11)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "fig4_kernel_bandwidth.png")
    fig.savefig(p); plt.close(fig); return p


def fig5(res):
    names = ("rv", "sparse", "tsrv", "kernel", "preavg")
    xs = [res["summary"][k]["bias"] * 100 for k in names]
    ys = [res["summary"][k]["rmse"] * 100 for k in names]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for x, y, k in zip(xs, ys, names):
        ax.scatter(x, y, s=70)
        ax.annotate(k, (x, y), textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xlabel("相对偏差（%）")
    ax.set_ylabel("相对 RMSE（%）")
    ax.set_title("同一批 300 天：偏差与方差的取舍位置", fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "fig5_bias_variance_map.png")
    fig.savefig(p); plt.close(fig); return p


def main():
    e1, e2, e3, e4, e5 = exp1(), exp2(), exp3(), exp4(), exp5()
    res = {"exp1": e1, "exp2": e2, "exp3": e3, "exp4": e4, "exp5": e5}
    figs = [fig1(e1), fig2(e2), fig3(e3), fig4(e4), fig5(e5)]
    print("figs:", *figs, sep="\n  ")
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```


## 参考文献

- Andersen, T. G., Bollerslev, T., Diebold, F. X., & Labys, P. (2003). Modeling and forecasting realized volatility. *Econometrica*, 71(2), 579–625.
- Zhang, L., Mykland, P. A., & Aït-Sahalia, Y. (2005). A tale of two time scales. *JASA*, 100(472), 1394–1411.
- Barndorff-Nielsen, O. E., Hansen, P. R., Lunde, A., & Shephard, N. (2009). Realized kernels in practice. *Econometrics Journal*, 12, 1–23.
- Jacod, J., Li, Y., Mykland, P. A., Podolskij, M., & Vetter, M. (2009). Microstructure noise in the continuous case: the pre-averaging approach. *Stochastic Processes and their Applications*, 119(7), 2249–2276.
