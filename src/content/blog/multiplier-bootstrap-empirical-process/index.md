---
title: "均值方差都要从数据里估时，KS 查表的虚警率是 0%：乘数自助把临界值从 0.096 修到 0.056，AR(1) 下块长 20 才把虚警拉回 5.4%"
description: "Kolmogorov-Smirnov 检验的 1.36/√n 临界值假设分布完全已知。一旦均值和标准差由同一批数据估计，600 次重复里经典查表的虚警率是 0%，乘数自助经 score 投影修正后回到 5.25%。AR(1) 系数 0.5 时边际检验的虚警升到 24%，独立乘子修不了；重叠度按块长取 20–40 才回到 5.8%/5.4%，块长增到 80 又反弹到 14%。全部数字来自可运行代码与五张真实计算图。"
publishDate: '2026-12-04T12:10:00Z'
tags:
  - 量化
  - 统计推断
  - 自助法
  - 经验过程
  - Python
language: zh
difficulty: advanced
image: "/images/multiplier-bootstrap-empirical-process/fig01_process_paths.png"
---

## 一、结论先行：查表法在参数估计后彻底失灵

分布拟合检验里最常见的动作是：先算样本均值和标准差，再把经验分布函数和这个正态分布比，最后套用 1.36/√n 的 5% 临界值。本文用真实蒙特卡洛说明，这套流程的临界值是错的，而且错得很稳定。

- 均值和标准差都由同一批数据估计时，经典 KS 表在 n=50 到 1000 的五档样本量上虚警率全部是 0%——不是偶尔保守，是永远不报警。
- 乘数自助若不修正参数估计的影响，虚警率同样是 0%，临界值平均 0.0882（n=200），比经典 0.0962 还宽；加入 score 投影后临界值降到 0.0561，虚警回到 5.25%。
- 用经典临界值做形状污染检验几乎没有功效：10% 的观测标准差放大到 3 倍时，经典法只拒绝 8.75%，修正自助拒绝 60.75%。
- 数据有序列相关时，独立乘子比查表更糟：AR(1) 系数 0.5 下独立乘子虚警 24.0%，经典表 17.4%；按块长 20 和 40 取共同乘子后降到 5.8% 和 5.4%，块长 80 又反弹到 14.0%。

![经验分布、拟合正态与乘数自助过程](/images/multiplier-bootstrap-empirical-process/fig01_process_paths.png)

一句话：sup 型检验的临界值不是一张表，它是「数据怎么生成、参数怎么估、观测是否独立」三件事的函数。

## 二、经验过程与乘数自助到底在重抽什么

记 $F_n(x)=n^{-1}\sum_{i=1}^n \mathbf 1\{X_i\le x\}$，经验过程是 $\sqrt n\,(F_n-F)$。Donsker 定理保证它收敛到布朗桥，于是 $\sqrt n\sup_x|F_n(x)-F(x)|$ 的极限就是 Kolmogorov 分布，查表法由此而来。它的硬前提是 $F$ 完全已知，不含任何从样本里估出来的东西。

乘数自助不重抽样本，而是在原样本上给每个观测乘一个随机的 Rademacher 变量 $\xi_i\in\{-1,+1\}$，生成过程：

$$
Z_n^*(x)=\frac{1}{\sqrt n}\sum_{i=1}^n \xi_i\,a_i(x)
$$

其中 $a_i(x)$ 是影响函数。分布已知时 $a_i(x)=\mathbf 1\{X_i\le x\}-F(x)$；条件于样本，$\xi$ 的随机性复刻了布朗桥的协方差结构，所以 $\sup_x|Z_n^*(x)|$ 的分位数可以直接当临界值。

参数估计后情况变了。令 $\theta=(\mu,\sigma)$，$\hat\theta$ 来自同一批数据，此时 $\sqrt n(F_n-F_{\hat\theta})$ 的极限不是普通布朗桥，而是布朗桥减去它在 score 张成空间上的投影。要给自助过程补上这块，需要把影响函数改成有效影响函数：

$$
a_i(x)=f_i(x)-\dot F_{\hat\theta}(x)^{\top}\hat I^{-1}s_i,\qquad f_i(x)=\mathbf 1\{X_i\le x\}-F_{\hat\theta}(x)
$$

其中 $s_i$ 是第 $i$ 个观测对 $(\mu,\sigma)$ 的 score，$\hat I$ 是样本信息矩阵。代码里这一步由 `projected_influence` 完成，用样本内积算投影系数，不依赖任何外部包。少了它，自助分布比真实零分布宽得多，临界值自然虚高。

## 三、先看分布已知的情形：方法本身没坏

先做体检。数据来自标准正态，$F$ 直接写死，样本量 200，600 次重复，每次 299 个乘子向量。经典临界值是 1.36/√200 = 0.0962，乘数自助每次从自己的 299 条路径取 95% 分位，平均 0.0882；KS 统计量均值 0.0544。两种临界值的实际虚警率分别是 1.67% 和 3.67%，都低于名义 5%。

![分布已知时的两类临界值虚警率](/images/multiplier-bootstrap-empirical-process/fig02_known_size.png)

自助法略保守有明确原因：乘子只有 299 个，分位数本身有抽样误差；网格取 81 点，sup 的离散近似也会压低极值。这不是方法缺陷，而是有限重抽的代价——把 B 提高到几千会更贴近 5%，代价是计算量线性上升。重要的是，乘数自助在没有参数估计时并没有凭空制造虚警，它和查表法处在同一个量级。

还有一处口径值得写清楚，因为它直接决定结论能否复现：自助路径按 $\sqrt n$ 尺度生成，统计量 $Z_n^*$ 的绝对值本身不是 KS 距离，必须除以 $\sqrt n$ 才能和 $D_n=\sup_x|F_n(x)-F(x)|$ 比较。把这两个尺度混用，会得到「所有方法虚警率都是 0%」的假象——笔者在调试时确实撞过这个坑。同理，代码里经典临界值写成 1.36/√200 = 0.0962，自助临界值先按 $\sqrt n$ 尺度取 95% 分位再除以 $\sqrt{200}\approx14.14$，两者才在同一把尺子上。网格点数也参与结果：81 个等距点是 $[-3.5,3.5]$ 上的折中，加密到几百点会让 sup 更接近连续上确界，但边际收益很小，因为经验分布函数本身只在样本点处跳变。

## 四、参数估计之后：查表和朴素自助一起沉默

把 $\mu$ 和 $\sigma$ 改成从样本估计，重复同样的检验。经典表仍然拿 0.0962 当阈值，朴素乘数自助用未投影的 $f_i(x)$ 构造过程，修正版用有效影响函数。五档样本量、每档 400 次重复的结果很整齐：经典表和朴素自助在 n=50、100、200、500、1000 上虚警率全部是 0%。

![参数估计后三种临界值的虚警率随样本量变化](/images/multiplier-bootstrap-empirical-process/fig03_lilliefors_size.png)

原因从临界值就能看出来。n=200 时朴素自助的平均临界值是 0.0882，比经典的 0.0962 还大；修正自助是 0.0561，只有前者的 64%。样本自身估出的正态分布天然贴着样本走，$F_n$ 与 $F_{\hat\theta}$ 的距离被系统性压缩，用为「分布已知」设计的宽阈值当然一辈子不报警。样本量从 50 涨到 1000，修正版虚警率在 8.25%、5.75%、5.25%、2.25%、5.25% 之间波动，围绕 5% 的起伏符合每档 400 次重复的蒙特卡洛误差；朴素版始终 0%，不随样本量改善。这就是 Lilliefors 修正要解决的老问题，乘数自助只是给出了一个不需要新表格的解法。

更实际的问题是功效。把 10% 观测的生成尺度放大到 3 倍，再按估计参数做正态检验：经典表拒绝 8.75%，修正自助拒绝 60.75%；比例升到 20% 时分别是 34.75% 和 93.25%。经典法的低虚警不是「稳健」，是把检出能力一起关掉了。

## 五、序列相关：独立乘子比查表还糟

金融收益率不独立。构造平稳 AR(1)：$X_t=0.5X_{t-1}+\sqrt{1-0.5^2}\,\varepsilon_t$，边际分布仍是标准正态。在 t=0 处，高斯 couple 的指示函数协方差是 $\arcsin(\rho_k)/(2\pi)$，代入 $\rho_k=0.5^k$ 求和，中位处的长跑方差相对独立情形放大约 2.307 倍。于是为独立观测设计的 0.0962 阈值明显偏窄，实测虚警率 17.4%。

![AR(1) 序列下块长对虚警率的影响](/images/multiplier-bootstrap-empirical-process/fig04_ar1_block.png)

直接套独立 Rademacher 乘子没有帮忙，虚警率反升到 24.0%——自助过程假设了不存在的独立性。改成块乘子：把 200 个观测切成若干段，同一段共用一个符号，段与段之间独立。块长 2 时虚警 15.4%，5 时 8.0%，10 时 6.4%，20 时 5.8%，40 时 5.4%，已经落到名义水平附近；块长增到 80 又反弹到 14.0%。这是典型的取舍：块太短留不住自相关，块太长则独立块只有两三个，符号组合太少，自助分布反而失真。本设定下 20 到 40 是可用区间，但换一个持续度就必须重扫。

## 六、名义水平映射与适用边界

把名义水平从 1% 扫到 20%，修正自助在参数估计场景下的实际拒绝率是 1.6%、3.8%、6.0%、11.2%、22.4%——略高于名义值，但单调且不塌缩；经典表在同一批数据上始终是 0%。这意味着自助法给出的 p 值可以当作连续刻度使用，查表法给出的 p 值则被压在一个不响应备择的区间里。

![名义水平到实际拒绝率的映射和污染检验的功效](/images/multiplier-bootstrap-empirical-process/fig05_level_power.png)

方法有三个边界。第一，乘数自助的 $\xi_i$ 必须独立同分布且均值为零、方差为一，Rademacher 只是最省事的选择；若观测本身有依赖，依赖必须靠块结构显式搬进乘子，不能指望乘子自己发现。第二，score 投影要求参数可微且信息矩阵可逆，参数落在边界或不可辨识时光靠这段代码会失效。第三，以上结论针对 sup 型统计量；换成积分型统计量（如 Cramér–von Mises）时临界值不同，但「估计参数必须投影」的规则不变。想省事的话，最稳妥的做法是永远用同一批数据同时报告查表与自助两个结论——两者一旦分歧，分歧本身就是关于模型假设的诊断信息。

```python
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
```

