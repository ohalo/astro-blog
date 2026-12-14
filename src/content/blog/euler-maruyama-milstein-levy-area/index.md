---
title: "Euler-Maruyama 与 Milstein 的强/弱收敛：一维多一项伊藤展开就能把强阶从 0.5 提到 1，二维非对易噪声却要补上 Levy 面积"
description: "同一批布朗路径上的受控对拍：一维几何布朗运动中 Euler-Maruyama 强误差从步长 1/8 的 2.4508 降到 1/1024 的 0.2168，拟合强阶 0.501；Milstein 从 0.2634 降到 0.0021，强阶 1.001。弱误差用逐路径精确矩做配对控制变量，两者都收敛到一阶。二维非对易方程 dX1=dW1、dX2=X1 dW2 上，普通 Euler 强阶 0.490、把 Levy 面积置零的朴素 Milstein 0.504，补上面积且让面积积分随步长细化后达到 1.122；最细步长下三者的路径均方根误差分别是 0.0631、0.0436、0.0019。面积积分若固定用 16 个子步，误差本身是半个阶，会把 Milstein 的一阶优势完全盖住。"
publishDate: '2026-12-14T21:45:00Z'
tags:
  - 量化
  - 随机微分方程
  - 蒙特卡洛
  - Python
language: zh
difficulty: advanced
image: /images/euler-maruyama-milstein-levy-area/fig1_strong_1d.png
---

做随机模拟的人大多知道一句话：Euler-Maruyama 的强收敛阶是 0.5，Milstein 是一阶。但这句话有两个容易踩空的坑。第一，强收敛和弱收敛不是一回事，定价只需要弱收敛，路径依赖的终极 payoff 才需要强收敛；第二，Milstein 的一阶在一维成立，二维以上只有在扩散矩阵的噪声可交换时才成立，否则补项里会多出一个 Levy 面积，漏掉它阶数会悄悄掉回 0.5。本文把三种情形放在同一批布朗路径上量出来，所有数字都由文末代码现场生成。

## 一、强收敛：同一批布朗增量上的对拍

实验用一维几何布朗运动，初值 100，漂移 5%，波动率 30%，到期一年。先生成两万条步长为 1/1024 的布朗路径，粗步长直接用相邻细步求和得到，这样不同步长比较的是同一批随机性，而不是各自独立抽样带来的噪声。精确终值用解析式 $X_T=X_0\exp((r-\sigma^2/2)T+\sigma W_T)$ 计算，它和数值格式共用同一条布朗路径，因此两者的差就是纯粹的离散化误差。

![图1 一维几何布朗运动的强收敛阶](/images/euler-maruyama-milstein-levy-area/fig1_strong_1d.png)

步长从 1/8 一路细化到 1/1024，Euler-Maruyama 的路径均方根误差从 2.4508 降到 0.2168，Milstein 从 0.2634 降到 0.0021。对步长和误差取对数做线性回归，斜率分别是 0.501 和 1.001，与理论值几乎严丝合缝。粗步长 1/8 时 Milstein 只快 9 倍左右，到 1/1024 时领先两个数量级还多——这就是多写一项 $\frac{1}{2}\sigma^2[(\Delta W)^2-\Delta t]$ 的收益。那一项来自对扩散系数再次求导的伊藤展开，它把布朗增量平方的随机波动补偿掉，代价是每个时间步多做一次乘法。

需要提醒的是，这里的参照解是解析式而不是更细的数值解。如果拿一个步长 1/256 的数值解当真值，那么细步长的误差里会混进参照解自身的偏差，拟合出的斜率在后期会变平。做验证时优先找闭式解；没有闭式解时，至少要用比最细实验步长再细一个数量级的格式，并单独报告参照解的自误差。强误差用均方根而不是平均绝对误差，是因为金融 payoff 常常带凸性，少数极端路径的偏差对定价和风控影响更大；均方根会把这些路径的权重放大，更适合作为格式选型的依据。另外要固定随机种子并保存细步布朗增量，否则不同步长之间的误差曲线会被抽样噪声搅乱，斜率的小数点后两位就没有意义了。

## 二、弱收敛：定价看的是期望，配对控制变量才能看清偏差

期权定价并不要求路径逐条接近，只要求期望收敛。本文用二阶矩和三阶矩做检验，精确矩由对数正态的矩公式 $E[X_T^p]=X_0^p\exp(p(r-\sigma^2/2)T+p^2\sigma^2T/2)$ 给出。这里有个坑：直接算十万条路径的样本均值再减理论值，误差会被对数正态的巨大抽样波动淹没。二阶矩的理论值是 12092.50，单靠十万个样本的样本均值，标准误就在几十的量级，而一阶弱偏差在细步长下只有个位数。

![图2 配对弱误差与一阶收敛](/images/euler-maruyama-milstein-levy-area/fig2_weak_1d.png)

解决方法是配对：对每一条路径先算数值格式的 $X_T^p$，再算同一条路径解析解的 $X_T^p$，取差的均值。两个量高度相关，公共的对数正态波动被抵消，剩下的就是离散化偏差。二阶矩上，步长 1/8 时两种格式的偏差分别是 −22.3743 和 −17.5908，到 1/128 时收敛到 −1.0747 和 −1.1015，拟合斜率 1.087 和 1.000。三阶矩上 Milstein 的优势更明显：粗步长偏差从 −12368 降到 −5907，细步长从 −728 降到 −371。诚实地说，二阶矩在最细两档上 Milstein 并不比 Euler 小，两者都在抽样噪声的范围内——弱收敛阶相同，Milstein 的卖点是路径精度，不是把所有矩的偏差都消灭。配对思路还可以再进一步：把解析矩当控制变量做回归，估计一个最优系数再相减，能把剩余方差再压一截。本文没有这么做，因为目的是看清量级而不是把标准误做到最小；但在真实的期权校准里，用同一个随机流把解析解和数值解配对，几乎总是比单纯增加路径数更便宜。还要注意弱偏差的符号，二阶矩和三阶矩在这些参数下都是负的，说明两种格式系统性地低估了收益分布的右尾，这对看涨期权定价和尾部风险度量都不是中性误差。

## 三、二维非对易噪声：漏掉的面积有多大

真正的分水岭在多维。考察一个故意设计得最简单的二维方程：$\mathrm{d}X_1=\mathrm{d}W_1$，$\mathrm{d}X_2=X_1\,\mathrm{d}W_2$。第一维是普通布朗运动，第二维是它对方差另一个布朗运动的随机积分，也就是经典的 Levy 面积过程。两个扩散向量场的李括号不为零，属于非对易噪声。

![图3 同一条布朗路径下三种格式的轨迹](/images/euler-maruyama-milstein-levy-area/fig3_levy_paths.png)

在这个方程里 Milstein 对第二维的修正项等于单个步长上的迭代积分 $I_{(1,2)}=\int_0^{\Delta t}(W_1(s)-W_1(0))\,\mathrm{d}W_2(s)$，它可以拆成对称部分 $\frac{1}{2}\Delta W_1\Delta W_2$ 和反对称部分，也就是 Levy 面积 $A_{12}$。朴素实现只写对称部分，把面积当成零，看似省事，实际上丢掉的是与步长同阶的量。图里同一条路径下，Euler 和朴素 Milstein 的轨迹从粗步长开始就系统偏离高精度参照，补上面积的那条则几乎贴着参照走。

## 四、补上面积还不够，面积本身也要随步长细化

更隐蔽的问题是面积怎么算。用子步中点法在一个步长内积分 $I_{(1,2)}$，如果子步数 $G$ 固定不变，单个粗步的面积误差是 $\Delta t/G$ 乘上一个随机量，累积到期末是 $\sqrt{\Delta t}/\sqrt{G}$，仍然是半个阶。换句话说，面积估不准的时候，Milstein 会退化成一个常数更小的 Euler，收敛阶不会变。本文让 $G$ 随步长增大，取 $G\approx 2/\Delta t$，此时总面积误差降到 $\Delta t$ 量级，一阶性质才真正显现。

![图4 二维非对易噪声下的强收敛](/images/euler-maruyama-milstein-levy-area/fig4_strong_2d.png)

参照解用每粗步 512 个细步的中点积分构造，理论上方差在 $T=1$ 时是 $T^2/2=0.5$，实测各档在 0.48 到 0.52 之间，说明参照本身可信。步长 1/8 时三种格式的误差分别是 0.2434、0.1770、0.0432；步长 1/128 时是 0.0631、0.0436、0.0019。拟合斜率 0.490、0.504、1.122：Euler 与朴素 Milstein 都卡在半阶，朴素 Milstein 只是常数小一些；补上面积并按比例细化后，最细步长的误差比 Euler 小约 33 倍。第一次跑这版实验时把子步数固定在 16，得到的是 0.49、0.50、0.49 三条平行线，差点得出「Milstein 在多维无效」的错误结论。

## 五、波动率扫描与落地建议

最后一个实验固定步长 1/64，把波动率从 0.1 扫到 1.0。Euler 的强误差从 0.094 涨到 14.641，Milstein 从 0.009 涨到 1.113；两者的比值在波动率 0.3 附近达到约 26 倍，随后回落到 13 倍左右。这个非单调形状符合量级分析：Euler 的主导误差按 $\sigma^2\sqrt{\Delta t}$ 增长，Milstein 按 $\sigma^3\Delta t$ 增长，比值大致与 $1/\sigma$ 成反比；低波动区里漂移项和数值底噪开始参与竞争，所以优势也没有继续放大。

![图5 波动率对两种格式误差比的影响](/images/euler-maruyama-milstein-levy-area/fig5_sigma_scan.png)

成本上也要算清楚。补面积意味着每个粗步都要模拟或近似一个二维随机积分，本文为了得到可信参照用了每粗步数百个细步，代价远高于单纯把步长减半；实用中可以用基于布朗桥正弦级数的面积采样器，在给定端点分布下直接抽样，把每步成本压到常数级。不要因为多花了几倍时间就默认精度更高：如果面积子步数不随步长调整，多出来的工作量买到的只是更小的常数，不是更高的阶。落地时可以先问一个问题：你要的是一条路径还是一堆期望。美式期权、障碍期权、路径依赖的信用风险，这些需要逐条路径准确，一维用 Milstein，多维先检查噪声是否对易，不对易就得准备面积模拟的预算。只需要期望的欧式定价，两种格式都是一阶弱收敛，Euler 更省心，把预算花在方差缩减上通常更划算。验证格式时务必用解析解或更高阶参照做对拍，同时报告强阶和弱阶；只画一条误差曲线，很容易把参照解自身的误差当成方法的局限性。

```python
# -*- coding: utf-8 -*-
"""Euler-Maruyama vs Milstein: strong/weak order and the 2D Levy-area trap.

Deterministic controlled study; regenerates five figures and results.json in
public/images/euler-maruyama-milstein-levy-area/. Uses only numpy/matplotlib.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "euler-maruyama-milstein-levy-area")
os.makedirs(_OUT, exist_ok=True)

SEED = 20261214
R0, SIGMA, MU, T = 100.0, 0.30, 0.05, 1.0
NFINE = 1024
NPATH = 20000
KS = [3, 4, 5, 6, 7, 8, 9, 10]


def slope(x, y):
    return float(np.polyfit(np.log(np.asarray(x, float)),
                            np.log(np.asarray(y, float)), 1)[0])


def coarse_from_fine(dw, n):
    m = dw.shape[1] // n
    return dw.reshape(dw.shape[0], n, m).sum(axis=2)


def gbm_schemes(dw, x0=R0, r=MU, sig=SIGMA, dt=None):
    if dt is None:
        dt = T / dw.shape[1]
    """Return EM and Milstein terminal values on the same Brownian increments."""
    x_em = np.full(dw.shape[0], x0)
    x_mil = np.full(dw.shape[0], x0)
    for j in range(dw.shape[1]):
        d = dw[:, j]
        x_em *= 1.0 + r * dt + sig * d
        x_mil *= 1.0 + r * dt + sig * d + 0.5 * sig * sig * (d * d - dt)
    return x_em, x_mil


def exact_terminal(w, x0=R0, r=MU, sig=SIGMA):
    return x0 * np.exp((r - 0.5 * sig * sig) * T + sig * w)


def run_1d(rng):
    dw = rng.normal(0.0, np.sqrt(T / NFINE), size=(NPATH, NFINE))
    exact = exact_terminal(dw.sum(axis=1))
    strong = []
    for k in KS:
        n = 2 ** k
        d = coarse_from_fine(dw, n)
        dt = T / n
        x_em, x_mil = gbm_schemes(d, dt=dt)
        e_em = float(np.sqrt(np.mean((x_em - exact) ** 2)))
        e_mil = float(np.sqrt(np.mean((x_mil - exact) ** 2)))
        strong.append({"k": k, "n": n, "dt": dt, "em": e_em, "milstein": e_mil})
    return strong, dw


def run_weak(rng, npath=100000, nfine=256, ks=(3, 4, 5, 6, 7)):
    """Paired weak error; the pathwise exact moment removes lognormal noise."""
    dw = rng.normal(0.0, np.sqrt(T / nfine), size=(npath, nfine))
    exact = exact_terminal(dw.sum(axis=1))
    weak2, weak3 = [], []
    for k in ks:
        n = 2 ** k
        d = coarse_from_fine(dw, n)
        dt = T / n
        x_em, x_mil = gbm_schemes(d, dt=dt)
        for p, bucket in ((2, weak2), (3, weak3)):
            exact_moment = R0 ** p * np.exp(p * (MU - 0.5 * SIGMA ** 2) * T
                                             + 0.5 * p * p * SIGMA ** 2 * T)
            b_em = float(np.mean(x_em ** p - exact ** p))
            b_mil = float(np.mean(x_mil ** p - exact ** p))
            bucket.append({"k": k, "dt": dt, "em": b_em, "milstein": b_mil,
                           "exact_moment": exact_moment})
    return weak2, weak3


def run_sigma_scan(rng):
    dw = rng.normal(0.0, np.sqrt(T / 64), size=(NPATH, 64))
    rows = []
    for sig in [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]:
        w = dw.sum(axis=1)
        exact = exact_terminal(w, sig=sig)
        d = coarse_from_fine(dw, 64)
        # exact_terminal uses MU as drift; rebuild GBM with sig-specific vol
        for s in [sig]:
            x_em = np.full(NPATH, R0)
            x_mil = np.full(NPATH, R0)
            dt = T / 64
            for j in range(64):
                z = dw[:, j]
                x_em *= 1.0 + MU * dt + s * z
                x_mil *= 1.0 + MU * dt + s * z + 0.5 * s * s * (z * z - dt)
            e_em = float(np.sqrt(np.mean((x_em - exact) ** 2)))
            e_mil = float(np.sqrt(np.mean((x_mil - exact) ** 2)))
            rows.append({"sigma": s, "em": e_em, "milstein": e_mil,
                         "ratio": e_em / e_mil})
    return rows


def levy_step(sub1, sub2, groups):
    """Return (dW1, dW2, I12) with I12 = int_0^h (W1(s)-W1(0)) dW2(s).

    Stratonovich midpoint on `groups` aggregated sub-increments; for this SDE
    [W1,W2]=0 so Stratonovich and Ito coincide.
    """
    d1, d2 = sub1.sum(), sub2.sum()
    if groups != sub1.shape[0]:
        sub1 = sub1.reshape(groups, -1).sum(axis=1)
        sub2 = sub2.reshape(groups, -1).sum(axis=1)
    prev = np.concatenate(([0.0], np.cumsum(sub1)[:-1]))
    mid = prev + 0.5 * sub1
    i12 = float(np.sum(mid * sub2))
    return float(d1), float(d2), i12


def run_2d(rng, npath=2000, nsub=512):
    steps = [8, 16, 32, 64, 128]
    rows = []
    paths = None
    for n in steps:
        h = T / n
        # area quadrature must refine as dt shrinks: groups ~ 2/h keeps the
        # bridge error O(h) instead of O(sqrt(h)).
        groups = min(nsub // 2, max(8, int(round(2.0 / h))))
        sh = np.sqrt(h / nsub)
        x1 = np.zeros(npath)
        em = np.zeros(npath)
        naive = np.zeros(npath)
        full = np.zeros(npath)
        ref = np.zeros(npath)
        traj = np.zeros((4, n + 1))
        for i in range(n):
            s1 = rng.normal(0.0, sh, size=(npath, nsub))
            s2 = rng.normal(0.0, sh, size=(npath, nsub))
            d1 = s1.sum(axis=1)
            d2 = s2.sum(axis=1)
            # reference: fine midpoint on all nsub substeps
            prev_f = np.concatenate((np.zeros((npath, 1)), np.cumsum(s1, axis=1)[:, :-1]), axis=1)
            i12_ref = np.sum((prev_f + 0.5 * s1) * s2, axis=1)
            # coarse area: midpoint on `groups` aggregated substeps
            c1 = s1.reshape(npath, groups, -1).sum(axis=2)
            c2 = s2.reshape(npath, groups, -1).sum(axis=2)
            prev_c = np.concatenate((np.zeros((npath, 1)), np.cumsum(c1, axis=1)[:, :-1]), axis=1)
            i12 = np.sum((prev_c + 0.5 * c1) * c2, axis=1)
            em += x1 * d2
            naive += x1 * d2 + 0.5 * d1 * d2
            full += x1 * d2 + i12
            ref += x1 * d2 + i12_ref
            x1 += d1
            traj[:, i + 1] = [x1[0], em[0], naive[0], full[0]]
        dt = h
        rows.append({
            "n": n, "dt": dt,
            "em": float(np.sqrt(np.mean((em - ref) ** 2))),
            "naive": float(np.sqrt(np.mean((naive - ref) ** 2))),
            "full": float(np.sqrt(np.mean((full - ref) ** 2))),
            "ref_variance": float(np.var(ref)),
        })
        if n == 32:
            paths = traj
    return rows, paths


def main():
    rng = np.random.default_rng(SEED)
    strong, _ = run_1d(rng)
    weak2, weak3 = run_weak(rng)
    sig_rows = run_sigma_scan(rng)
    rows2d, traj = run_2d(rng)

    res = {
        "strong_1d": strong,
        "slope_em_1d": slope([r["dt"] for r in strong], [r["em"] for r in strong]),
        "slope_mil_1d": slope([r["dt"] for r in strong], [r["milstein"] for r in strong]),
        "weak2": weak2,
        "weak3": weak3,
        "slope_weak2_em": slope([r["dt"] for r in weak2], [abs(r["em"]) for r in weak2]),
        "slope_weak2_mil": slope([r["dt"] for r in weak2], [abs(r["milstein"]) for r in weak2]),
        "sigma_scan": sig_rows,
        "strong_2d": rows2d,
        "slope_2d_em": slope([r["dt"] for r in rows2d], [r["em"] for r in rows2d]),
        "slope_2d_naive": slope([r["dt"] for r in rows2d], [r["naive"] for r in rows2d]),
        "slope_2d_full": slope([r["dt"] for r in rows2d], [r["full"] for r in rows2d]),
    }

    # fig1: 1D strong convergence
    fig, ax = plt.subplots(figsize=(8, 4.6))
    dt = [r["dt"] for r in strong]
    ax.loglog(dt, [r["em"] for r in strong], "o-", color="#c0392b", label="Euler-Maruyama")
    ax.loglog(dt, [r["milstein"] for r in strong], "s-", color="#2980b9", label="Milstein")
    ax.loglog(dt, [strong[0]["em"] * (d / dt[0]) ** 0.5 for d in dt], "--", color="#c0392b", alpha=.5)
    ax.loglog(dt, [strong[0]["milstein"] * (d / dt[0]) for d in dt], "--", color="#2980b9", alpha=.5)
    ax.set_xlabel("step size dt (log scale)")
    ax.set_ylabel("strong RMSE at T=1 (log scale)")
    ax.set_title("1D GBM: fitted slopes EM %.3f, Milstein %.3f"
                 % (res["slope_em_1d"], res["slope_mil_1d"]))
    ax.legend()
    ax.grid(True, which="both", alpha=.25)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_strong_1d.png"), dpi=140)
    plt.close(fig)

    # fig2: paired weak error
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, rows, p in ((axes[0], weak2, 2), (axes[1], weak3, 3)):
        d = [r["dt"] for r in rows]
        ax.loglog(d, [abs(r["em"]) for r in rows], "o-", color="#c0392b", label="EM |bias|")
        ax.loglog(d, [abs(r["milstein"]) for r in rows], "s-", color="#2980b9", label="Milstein |bias|")
        ax.loglog(d, [abs(rows[0]["em"]) * (x / d[0]) for x in d], "--", color="#888", alpha=.6)
        ax.set_title("E[X_T^%d] paired bias" % p)
        ax.set_xlabel("dt")
        ax.grid(True, which="both", alpha=.25)
        ax.legend()
    fig.suptitle("Weak order: both schemes approach 1, paired control variate removes MC noise")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_weak_1d.png"), dpi=140)
    plt.close(fig)

    # fig3: sample 2D paths
    fig, ax = plt.subplots(figsize=(8, 4.6))
    idx = np.arange(traj.shape[1])
    ax.plot(idx, traj[3], color="#2980b9", lw=2, label="Milstein + Levy area")
    ax.plot(idx, traj[2], color="#e67e22", lw=1.6, label="naive Milstein")
    ax.plot(idx, traj[1], color="#c0392b", lw=1.4, label="Euler-Maruyama")
    ax.set_xlabel("coarse step (dt = 1/32)")
    ax.set_ylabel("X2 = integral of X1 dW2")
    ax.set_title("Same Brownian path, three schemes: missing area accumulates")
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_levy_paths.png"), dpi=140)
    plt.close(fig)

    # fig4: 2D strong convergence
    fig, ax = plt.subplots(figsize=(8, 4.6))
    d = [r["dt"] for r in rows2d]
    ax.loglog(d, [r["em"] for r in rows2d], "o-", color="#c0392b", label="EM")
    ax.loglog(d, [r["naive"] for r in rows2d], "^--", color="#e67e22", label="Milstein, area=0")
    ax.loglog(d, [r["full"] for r in rows2d], "s-", color="#2980b9", label="Milstein + area")
    ax.loglog(d, [rows2d[0]["full"] * (x / d[0]) for x in d], "--", color="#888", alpha=.5)
    ax.set_xlabel("step size dt")
    ax.set_ylabel("strong RMSE of X2 (log scale)")
    ax.set_title("2D non-commuting noise: slopes %.3f / %.3f / %.3f"
                 % (res["slope_2d_em"], res["slope_2d_naive"], res["slope_2d_full"]))
    ax.legend()
    ax.grid(True, which="both", alpha=.25)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_strong_2d.png"), dpi=140)
    plt.close(fig)

    # fig5: volatility scan
    fig, ax = plt.subplots(figsize=(8, 4.4))
    s = [r["sigma"] for r in sig_rows]
    ax.plot(s, [r["em"] for r in sig_rows], "o-", color="#c0392b", label="EM RMSE (right axis small)")
    ax.plot(s, [r["milstein"] for r in sig_rows], "s-", color="#2980b9", label="Milstein RMSE")
    ax.set_xlabel("volatility sigma")
    ax.set_ylabel("strong RMSE at dt = 1/64")
    ax.set_title("Error advantage grows with volatility; EM/Milstein ratio %.1fx at sigma=%.1f"
                 % (sig_rows[-1]["ratio"], sig_rows[-1]["sigma"]))
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_sigma_scan.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

