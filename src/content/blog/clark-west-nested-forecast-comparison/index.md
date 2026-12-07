---
title: "历史均值多加一个动量因子，DM 检验双尾虚警 11.1%：Clark-West 修正把 −0.80 的统计量偏误拉回 −0.13"
description: "R=100 滚动窗口、P=200 期样本外预测、1600 次共同随机数：真实斜率 beta=0 时，大模型因为多估一个参数把 MSPE 从 1.0153 顶到 1.0261，原始 DM 统计量均值 −0.7998、双尾虚警 11.13%。Clark-West 加上预测差平方的修正项后，统计量均值回到 −0.1346、双尾虚警 4.63%。窗口从 40 缩到 400 时 DM 双尾虚警从 19.8% 降到 7.3%。beta=0.1 的弱信号下功效从 6.6% 提到 19.0%，beta=0.2 时从 36.2% 提到 66.3%。样本外 R² 只有 0.0242 时检验已经显著。附完整可运行代码与五张真实计算图。"
publishDate: '2026-12-07T10:20:00Z'
tags:
  - 量化
  - 预测检验
  - 嵌套模型
  - Diebold-Mariano
  - 蒙特卡洛
  - Python
language: zh
difficulty: advanced
image: "/images/clark-west-nested-forecast-comparison/fig03_power_curve.png"
---

## 一、结论先行：小模型赢在没估参数

比较两个预测模型时，最常见的做法是算两组样本外均方误差，再用 Diebold-Mariano 检验判断差距是否显著。但如果一个模型严格嵌套在另一个里——比如小模型是历史均值，大模型是"历史均值 + 一个动量斜率"——这个检验从一开始就站歪了。

真斜率 $\beta=0$ 时大模型本应和小模型打平，可它还要从有限窗口里估出一个噪声斜率。这个斜率真值是零，估出来却不是零，于是大模型的预测平白多抖了一层，MSPE 被系统性抬高。小模型没这个负担，自然"赢"。

1600 次共同随机数实验（$R=100$ 滚动窗口、$P=200$ 期样本外、$x_t$ 为 AR(1) 且 $\phi=0.5$）：

- 原始损失差均值 **−0.0108**，大模型 MSPE **1.0261** 对小模型 **1.0153**，样本外 $R^2$ 是 **−0.0107**。
- 原始 DM 统计量均值 **−0.7998**、标准差 **0.9397**；双尾 5% 虚警率 **11.13%**，单尾反而只有 **0.63%**——分布整体左移，两个尾巴都不是正态该有的样子。
- Clark-West 修正项 $(\hat y_1-\hat y_2)^2$ 的均值是 **0.0106**，几乎正好等于那部分虚高的 MSPE。修正后统计量均值回到 **−0.1346**、标准差 **1.0039**，双尾虚警 **4.63%**、单尾 **3.88%**。
- 这不是"修完变保守"。$\beta=0.1$ 的弱信号下，原始 DM 的功效只有 **6.6%**，修正后是 **19.0%**；$\beta=0.2$ 时是 **36.2% 对 66.3%**。
- 窗口从 $R=40$ 拉到 $R=400$，估计噪声从 **0.0267** 缩到 **0.0025**，DM 双尾虚警从 **19.8%** 降到 **7.3%**。

一句话：嵌套比较里，大模型的"输"有一部分是估计成本，不是预测能力差。先把这部分成本扣掉，再谈谁更准。

![估计噪声如何抬高完整模型的样本外误差](/images/clark-west-nested-forecast-comparison/fig01_estimation_noise.png)

## 二、实验设计：一个真嵌套的比较

数据生成过程刻意做到"小模型就是真模型"：

$$
y_t=\beta x_{t-1}+\varepsilon_t,\qquad x_t=0.5x_{t-1}+u_t,\qquad \varepsilon_t,u_t\sim N(0,1).
$$

小模型只用历史均值 $\hat y_{1,t}=\bar y_{1:t-1}$；大模型在同样的滚动窗口上做带截距的 OLS，$\hat y_{2,t}=\hat a+\hat b x_{t-1}$。当 $\beta=0$，设 $\hat b=0$ 大模型就退化成小模型，嵌套关系严格成立。

每期都用窗口 $[t-R,\,t)$ 内的数据拟合，预测 $y_t$，再向前滚动一期。所有方法吃的是同一批随机数，只有统计量的构造不同：

$$
d_t=(\hat e_{1,t})^2-(\hat e_{2,t})^2,\qquad
f_t=d_t+\bigl(\hat y_{1,t}-\hat y_{2,t}\bigr)^2.
$$

$d_t$ 是原始 Diebold-Mariano 用的损失差，$f_t$ 是 Clark 与 West 建议的修正损失差。两者都除以各自的标准误，得到接近标准正态的单尾 $t$ 统计量。

## 三、机制：修正项恰好补回估计噪声

先看 $\beta=0$ 的单条路径。小模型 MSPE 是 **0.8167**，大模型是 **0.8214**，两者只差 0.0047；而 $(\hat y_2-\hat y_1)^2$ 的均值是 **0.0105**。把这块扣掉，修正后大模型 MSPE 变成 **0.8109**，反而略优于小模型。

为什么会这样？带截距 OLS 的斜率是

$$
\hat b=\frac{\sum (x-\bar x)(y-\bar y)}{\sum (x-\bar x)^2},
$$

当 $\beta=0$ 时 $\hat b$ 的期望是零、方差是 $\sigma^2/S_{xx}$，但它**平方的期望不是零**。大模型预测里多出来的那一项 $\hat b(x_{t-1}-\bar x)$，均值为零、方差为正，直接进到 MSPE。窗口越短，$S_{xx}$ 越小，这块噪声越大。

对 1600 次重复取均值，虚高的 MSPE 是 **1.0261 − 1.0153 = 0.0108**，修正项均值是 **0.0106**，两者相差 0.0002。修正项不是拍脑袋加的惩罚，而是把估计方差的期望从损失差中扣掉。

## 四、虚警率：DM 的左尾比右尾危险

原始 DM 统计量均值 −0.7998、标准差 0.9397，5% 分位是 **−2.2625**；修正后的 CW 均值 −0.1346、标准差 1.0039，5% 分位是 **−1.7368**。标准正态的 5% 分位是 −1.645，CW 已经相当接近。

这解释了两种虚警率的分裂：

- **单尾（检验大模型更好）**：DM 只有 **0.63%**，远低于 5%。做单边"新因子有没有用"的检验时，你会极度保守，把真信号当噪音。
- **双尾（检验两者不同）**：DM 有 **11.13%**，是名义水平的两倍多。左边的厚尾把本该在 −1.96 以内的值推出去。
- CW 对应的是 **3.88%** 和 **4.63%**，都落在可接受的区间内——文献里说标准正态临界值给出"接近但略小于"名义水平，实测吻合。

窗口扫描把机制钉得更死。$R=40$ 时修正项均值 **0.0267**、DM 双尾虚警 **19.8%**；$R=400$ 时修正项 **0.0025**、虚警 **7.3%**。估计噪声越大，原始 DM 越不可信。这也意味着"样本不够长就别急着比模型"不是经验之谈，而是能算出量级的约束。

![窗口长度、估计噪声与虚警率](/images/clark-west-nested-forecast-comparison/fig02_size_window.png)

## 五、功效：扣掉噪声之后反而更容易发现真信号

修正项从损失差里减去了大模型"因为估计而多付"的那部分成本，因此对真信号的检测更有利。美化不了这一点，也隐藏不了——直接看功效曲线。

$\beta=0.1$ 时，样本外 $R^2$ 只有 **−0.0022**，表面看大模型甚至更差；原始 DM 功效 **6.6%**，CW 是 **19.0%**。$\beta=0.2$ 时样本外 $R^2$ 为 **0.0242**，只有 2.4 个百分点，原始 DM 功效 **36.2%**，CW **66.3%**。到 $\beta=0.35$，$R^2$ **0.0878**，两者都接近满功效（**91.9% 对 97.7%**）。

这里有个实务上很好用的观察：**$R^2_{OS}$ 只要为正就兴奋、为负就放弃，都会误判**。$\beta=0.1$ 时 $R^2_{OS}$ 是负的，但检验已经比抛硬币强；$\beta=0.2$ 时 2.4% 的 $R^2$ 在 200 期样本上就能被 CW 以三分之二的概率抓到。决定是否采用一个预测因子，看的是修正后统计量，不是那个直观的百分比。

![真实斜率扫描下的功效曲线](/images/clark-west-nested-forecast-comparison/fig03_power_curve.png)

## 六、多步预测：HAC 在这组数据里没有显示出威力

Clark-West 原文提醒，一步预测误差可以用普通最小二乘标准误，多步重叠预测要用自相关一致的 standard error。本文照此实现了 Bartlett 核的 Newey-West 方差，自动带宽取 $\lfloor 4(P/100)^{2/9}\rfloor=4$。

实测结果需要诚实说：$h=1/2/4/8$ 四档下，普通标准误的 CW 单尾拒绝率是 **3.8%/4.7%/5.8%/3.8%**，HAC 版本是 **4.2%/4.0%/5.9%/4.9%**，全部落在 5% 附近，看不出系统性差异。900 次重复下，5% 水平的蒙特卡洛标准误约 0.7 个百分点，这些波动完全在噪声范围内。

因此不能从这个实验得出"重叠预测必须上 HAC"的结论，也不能得出"HAC 没用"。能说的是：当损失差本身自相关很弱（本文 $x_t$ 的 $\phi=0.5$，预测差主要来自斜率估计误差），HAC 与普通标准误的差距小到测不出来。如果预测差来自持续性很强的状态变量，结论可能不同，那需要另做实验验证，而不是照搬本文数字。

![统计量分布与多步预测下的拒绝率](/images/clark-west-nested-forecast-comparison/fig04_statistic_distribution.png)

![样本外 R² 与功效的错位](/images/clark-west-nested-forecast-comparison/fig05_hac_and_r2os.png)

## 七、落地清单

把实验翻译成实盘检查项：

1. **先确认嵌套关系。** 小模型必须是大模型把某些系数设为零后的特例。两个不相干的模型（比如历史均值 vs 机器学习）不该用 CW，那种场景回到普通 DM 加 HAC。
2. **修正项要逐期算，不能只改总数。** $(\hat y_{1,t}-\hat y_{2,t})^2$ 是每一期预测差的平方，先逐期求和再减，不是拿两个 MSPE 的差减一个总体平均。
3. **窗口长度要显式报告。** $R=40$ 和 $R=400$ 的虚警率差了一倍多，不写窗口长度的 CW 结果无法复现。
4. **单尾方向别搞反。** 备择是"大模型更小"，所以拒绝域在右边；把 $d_t$ 定义反了，统计量符号也反。
5. **样本外 $R^2$ 只做描述。** 它不服从标准推断分布，正负都不能替代显著性判断。
6. **滚动窗口要用严格过去数据。** 本文第 $t$ 期只用 $[t-R,t)$ 的样本，任何把第 $t$ 期观测放进拟合窗口的实现都会让结果失真。

## 八、完整代码

```python
# -*- coding: utf-8 -*-
"""嵌套预测比较：Clark-West 修正把被估计噪声拖偏的 DM 统计量拉回正态。
自包含：numpy/scipy/matplotlib 即可运行；所有拒绝率与均值来自共同随机数蒙特卡洛。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from scipy.signal import lfilter
from scipy.stats import norm

SEED = 20261207
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "clark-west-nested-forecast-comparison")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"
Z95 = 1.6448536269514722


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


def hac_var(z, lags):
    """Bartlett 核长期方差，除以 n 后才是均值的方差。"""
    z = z - z.mean()
    n = len(z)
    v = z @ z / n
    for k in range(1, lags + 1):
        v += 2.0 * (1.0 - k / (lags + 1.0)) * (z[k:] @ z[:-k]) / n
    return max(v, 1e-12)


def one_path(beta, R, P, h, phi, rng):
    """滚动窗口：小模型历史均值，大模型 y=a+b*x_{t-1}（beta=0 时真嵌套）。"""
    T = R + P + h
    e = rng.standard_normal(T)
    x = lfilter([1.0], [1.0, -phi], rng.standard_normal(T))
    y = np.zeros(T)
    y[1:] = beta * x[:-1] + e[1:]

    idx = np.arange(R, R + P)
    csx = np.concatenate(([0.0], np.cumsum(x)))
    csy = np.concatenate(([0.0], np.cumsum(y)))
    csxx = np.concatenate(([0.0], np.cumsum(x * x)))
    csxy = np.concatenate(([0.0], np.cumsum(x * y)))
    sx = csx[idx] - csx[idx - R]
    sy = csy[idx] - csy[idx - R]
    sxx = csxx[idx] - csxx[idx - R]
    sxy = csxy[idx] - csxy[idx - R]
    xbar, ybar = sx / R, sy / R
    b = (sxy - R * xbar * ybar) / np.maximum(sxx - R * xbar ** 2, 1e-10)
    a = ybar - b * xbar

    f1 = np.full(P, ybar)                 # 受限模型：历史均值
    f2 = a + b * x[idx - 1]               # 完整模型：多估一个斜率
    yt = y[idx + h - 1]
    e1, e2 = yt - f1, yt - f2
    d = e1 ** 2 - e2 ** 2                 # 原始 Diebold-Mariano 损失差
    adj = (f1 - f2) ** 2                  # Clark-West 噪声修正项
    f = d + adj
    L = int(np.floor(4.0 * (P / 100.0) ** (2.0 / 9.0)))
    se_d = d.std(ddof=1) / np.sqrt(P)
    se_f = f.std(ddof=1) / np.sqrt(P)
    se_fhac = np.sqrt(hac_var(f, L) / P)
    dm = d.mean() / se_d
    cw = f.mean() / se_f
    cwh = f.mean() / se_fhac
    return dict(dm=dm, cw=cw, cwh=cwh,
                mean_d=d.mean(), mean_f=f.mean(), mean_adj=adj.mean(),
                mse1=(e1 ** 2).mean(), mse2=(e2 ** 2).mean(),
                mse2adj=(e2 ** 2).mean() - adj.mean(),
                r2os=1.0 - (e2 ** 2).mean() / (e1 ** 2).mean(),
                b_mean=b.mean(), f1=f1, f2=f2, yt=yt, d=d, f=f)


def batch(beta, R, P, h, nrep, phi=0.5, seed0=SEED):
    rows = [one_path(beta, R, P, h, phi, np.random.default_rng(seed0 + k)) for k in range(nrep)]
    g = lambda k: np.array([r[k] for r in rows])
    dms, cws, cwhs = g("dm"), g("cw"), g("cwh")
    return dict(
        R=R, P=P, h=h, beta=beta, nrep=nrep,
        dm_one=(dms > Z95).mean(), cw_one=(cws > Z95).mean(), cwh_one=(cwhs > Z95).mean(),
        dm_two=(np.abs(dms) > 1.959963984540054).mean(),
        cw_two=(np.abs(cws) > 1.959963984540054).mean(),
        mean_dm=dms.mean(), sd_dm=dms.std(ddof=1),
        mean_cw=cws.mean(), sd_cw=cws.std(ddof=1),
        mean_d=g("mean_d").mean(), mean_f=g("mean_f").mean(), mean_adj=g("mean_adj").mean(),
        mse1=g("mse1").mean(), mse2=g("mse2").mean(), mse2adj=g("mse2adj").mean(),
        r2os=g("r2os").mean(), b_mean=g("b_mean").mean(),
        dm_vals=dms.tolist(), cw_vals=cws.tolist(),
        example=rows[0],
    )


def main():
    # 基准：beta=0，R=100，P=200，一步预测
    base = batch(0.0, 100, 200, 1, 1600)
    # 窗口扫描：估计噪声越大，原始 DM 偏得越狠
    r_list = [40, 70, 100, 200, 400]
    rscan = [batch(0.0, R, 200, 1, 900) for R in r_list]
    # 功效扫描：真实预测力逐步增强
    beta_list = [0.0, 0.1, 0.2, 0.35, 0.5, 0.8]
    pscan = [batch(b, 100, 200, 1, 900) for b in beta_list]
    # 多步重叠预测：HAC 是否必要
    h_list = [1, 2, 4, 8]
    hscan = [batch(0.0, 100, 200, h, 900) for h in h_list]

    res = {
        "design": dict(seed=SEED, phi=0.5, sigma=1.0, R=100, P=200, h=1,
                       nrep_base=1600, nrep_scan=900, critical_one=Z95),
        "baseline": {k: v for k, v in base.items()
                     if k not in ("dm_vals", "cw_vals", "example")},
        "window_scan": [{k: v for k, v in r.items()
                         if k not in ("dm_vals", "cw_vals", "example")} for r in rscan],
        "power_scan": [{k: v for k, v in r.items()
                        if k not in ("dm_vals", "cw_vals", "example")} for r in pscan],
        "hstep_scan": [{k: v for k, v in r.items()
                        if k not in ("dm_vals", "cw_vals", "example")} for r in hscan],
    }
    # 图 4 需要统计量样本分布
    dm_vals, cw_vals = np.array(base["dm_vals"]), np.array(base["cw_vals"])
    bins = np.linspace(-4, 4, 61)
    res["dist"] = {
        "bins": ((bins[:-1] + bins[1:]) / 2).tolist(),
        "dm_hist": np.histogram(dm_vals, bins=bins, density=True)[0].tolist(),
        "cw_hist": np.histogram(cw_vals, bins=bins, density=True)[0].tolist(),
        "normal_pdf": norm.pdf((bins[:-1] + bins[1:]) / 2).tolist(),
        "dm_q05": float(np.quantile(dm_vals, 0.05)),
        "cw_q05": float(np.quantile(cw_vals, 0.05)),
    }
    # 图 1 需要一条样本路径的预测差与损失差
    ex = base["example"]
    res["case"] = {
        "mse1": float(np.mean((ex["yt"] - ex["f1"]) ** 2)),
        "mse2": float(np.mean((ex["yt"] - ex["f2"]) ** 2)),
        "adj": float(np.mean((ex["f1"] - ex["f2"]) ** 2)),
        "f2": ex["f2"].tolist(), "gap": (ex["f2"] - ex["f1"]).tolist(),
        "d": ex["d"].tolist(), "f": ex["f"].tolist(),
    }

    # 图 1：估计噪声如何抬高完整模型的 MSPE
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axes[0].hist(np.array(res["case"]["gap"]) ** 2, bins=40, color=ORANGE, alpha=0.8)
    axes[0].axvline(res["case"]["adj"], color=RED, ls="--", lw=2,
                    label=f"均值修正项 {res['case']['adj']:.4f}")
    axes[0].set_xlabel("(y2hat - y1hat)^2")
    axes[0].set_ylabel("频数")
    axes[0].set_title("beta=0 时的估计噪声：不等于零")
    axes[0].legend(fontsize=9)
    labels = ["小模型 MSPE", "大模型 MSPE", "修正后 MSPE"]
    vals = [res["case"]["mse1"], res["case"]["mse2"],
            res["case"]["mse2"] - res["case"]["adj"]]
    axes[1].bar(labels, vals, color=[BLUE, RED, GREEN], alpha=0.85)
    axes[1].set_ylabel("均方预测误差")
    axes[1].set_title("修正项恰好补回估计噪声")
    for a in axes:
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_estimation_noise.png"), dpi=140)
    plt.close(fig)

    # 图 2：窗口扫描的虚警率
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    Rs = [r["R"] for r in rscan]
    axes[0].plot(Rs, [r["dm_one"] for r in rscan], "o-", color=RED, label="原始 DM（单尾）")
    axes[0].plot(Rs, [r["dm_two"] for r in rscan], "s--", color=ORANGE, label="原始 DM（双尾）")
    axes[0].plot(Rs, [r["cw_one"] for r in rscan], "o-", color=BLUE, label="Clark-West（单尾）")
    axes[0].axhline(0.05, color="k", ls=":", label="5% 名义水平")
    axes[0].set_xlabel("滚动估计窗口 R")
    axes[0].set_ylabel("拒绝率")
    axes[0].set_title("beta=0：窗口越短，DM 越保守")
    axes[1].plot(Rs, [r["mean_d"] for r in rscan], "o-", color=RED, label="原始损失差均值")
    axes[1].plot(Rs, [r["mean_f"] for r in rscan], "o-", color=BLUE, label="修正后损失差均值")
    axes[1].axhline(0, color="k", ls="--", lw=1)
    axes[1].set_xlabel("滚动估计窗口 R")
    axes[1].set_ylabel("平均损失差")
    axes[1].set_title("修正项把负偏拉回零")
    for a in axes:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_size_window.png"), dpi=140)
    plt.close(fig)

    # 图 3：功效曲线
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    bs = [r["beta"] for r in pscan]
    ax.plot(bs, [r["dm_one"] for r in pscan], "o-", color=RED, label="原始 DM")
    ax.plot(bs, [r["cw_one"] for r in pscan], "o-", color=BLUE, label="Clark-West")
    ax.plot(bs, [r["cwh_one"] for r in pscan], "s--", color=GREEN, label="CW + HAC")
    ax.axhline(0.05, color="k", ls=":", label="5% 水平")
    ax.set_xlabel("真实斜率 beta")
    ax.set_ylabel("单尾拒绝率（功效）")
    ax.set_title("修正项不是白给的：beta>0 时功效更高")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_power_curve.png"), dpi=140)
    plt.close(fig)

    # 图 4：统计量分布
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    xs = np.array(res["dist"]["bins"])
    ax.plot(xs, res["dist"]["dm_hist"], color=RED, lw=2, label="原始 DM")
    ax.plot(xs, res["dist"]["cw_hist"], color=BLUE, lw=2, label="Clark-West")
    ax.plot(xs, res["dist"]["normal_pdf"], color="k", ls="--", label="标准正态")
    ax.axvline(Z95, color=GREEN, ls=":", label="5% 单尾临界值")
    ax.set_xlabel("统计量取值")
    ax.set_ylabel("密度")
    ax.set_title("嵌套零假设下 DM 整体左移，CW 回到正态附近")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_statistic_distribution.png"), dpi=140)
    plt.close(fig)

    # 图 5：多步重叠预测的 HAC
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    hs = [r["h"] for r in hscan]
    axes[0].plot(hs, [r["cw_one"] for r in hscan], "o-", color=RED, label="普通标准误")
    axes[0].plot(hs, [r["cwh_one"] for r in hscan], "o-", color=BLUE, label="HAC 标准误")
    axes[0].axhline(0.05, color="k", ls=":", label="5%")
    axes[0].set_xlabel("预测步长 h")
    axes[0].set_ylabel("CW 单尾拒绝率")
    axes[0].set_title("重叠预测：本设定下两种标准误都在 5% 附近")
    axes[1].plot(bs, [r["r2os"] for r in pscan], "o-", color=PURPLE, label="样本外 R²OS")
    axes[1].axhline(0, color="k", ls="--", lw=1)
    axes[1].set_xlabel("真实斜率 beta")
    axes[1].set_ylabel("样本外 R² (相对历史均值)")
    axes[1].set_title("R²OS 为正不等于检验显著")
    for a in axes:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_hac_and_r2os.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
```


## 参考文献

- Clark, T. E., and West, K. D. (2007). Approximately Normal Tests for Equal Predictive Accuracy in Nested Models. *Journal of Econometrics*, 138(1), 291–311.
- Clark, T. E., and West, K. D. (2006). Approximately Normal Tests for Equal Predictive Accuracy in Nested Models. NBER Technical Working Paper No. 326.
- Diebold, F. X., and Mariano, R. S. (1995). Comparing Predictive Accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
- Clark, T. E., and McCracken, M. W. (2001). Tests of Equal Forecast Accuracy and Encompassing for Nested Models. *Journal of Econometrics*, 105(1), 85–110.
