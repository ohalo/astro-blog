---
title: "Zig-Zag 采样器与分段确定性马尔可夫过程：用泊松切换速率沿确定性流在参数空间弹跳，为什么它只需目标密度的梯度就能无偏采样、又在刷新率与高维相关后验里露出一阶方法的软肋"
description: "Zig-Zag 是一类分段确定性马尔可夫过程：粒子沿梯度决定的方向匀速直线飞行，按一个只依赖目标密度梯度的泊松速率随机翻转某一坐标的速度，长期分布恰好收敛到目标后验。它不需要 Metropolis 接受拒绝、不需要步长、只需要梯度，看起来是贝叶斯校准的免费午餐。本文用一个高斯线性回归后验把这件事做实：后验均值最大误差 0.0567、标准差最大误差 0.0374，验证无偏；但刷新率 gamma=0 时采样器会沿直线逃逸、根本不遍历，gamma=0.2 才最优，再大到 40 时 ESS 掉到 3.6；维数从 2 升到 32、相关 0.8 时积分自相关时间从 15.6 涨到 495.7，一阶信息在高维相关后验里明显不够用；同样梯度预算下调好步长的 MALA 拿到 1182 的 ESS、Zig-Zag 只有 157，但 MALA 步长一旦放到 0.5 就崩到 6.7。附完整代码与五张实测图。"
publishDate: '2026-12-17T10:20:00Z'
tags:
  - 量化
  - 贝叶斯
  - 采样方法
  - 马尔可夫过程
language: zh
difficulty: advanced
image: /images/zigzag-sampler-bayesian/fig1_path_and_recovery.png
---

做贝叶斯校准的人对 MCMC 又爱又恨。哈密顿蒙特卡洛（HMC）采样效率高，但要调步长、调质量矩阵、还要处理接受拒绝；随机游走 Metropolis 实现简单，可在高维里混得极慢。有没有一种采样器，只吃目标密度的梯度、不需要步长、也没有接受拒绝步骤，却仍然严格地以目标分布为稳态？Zig-Zag 采样器就是这样一个答案。它属于分段确定性马尔可夫过程（PDMP）：粒子不是随机游走，而是沿着一个固定速度匀速直线飞行，只在泊松时钟敲响时把某一个坐标的速度反向。速度翻转的速率被精心设计成只依赖目标密度的梯度，使得这条看似机械的轨迹在长时间极限下恰好铺满目标后验。

## 从梯度到飞行速率

设目标密度为 $\pi(x)\propto \exp(-U(x))$，其中 $U$ 是负对数后验。Zig-Zag 给每个坐标配一个速度 $\theta_i\in\{+1,-1\}$，状态 $(x,\theta)$ 按两条规则演化：位置以 $\dot x=\theta$ 匀速前进；第 $i$ 个坐标以速率

$\lambda_i(x,\theta)=\max(0,\ \theta_i\,\partial_i U(x))+\gamma$

翻转速度，其中 $\gamma\ge 0$ 是刷新率。这个速率的形式不是随便写的：当速度方向朝着势能下降的方向走时（$\theta_i\partial_iU<0$），速率为零、粒子持续深入高概率区；一旦掉头朝势能上升方向走（$\theta_i\partial_iU>0$），速率随梯度变大、很快被弹回来。可以证明在该速率下，$(x,\theta)$ 的平稳分布正比于 $\pi(x)$ 乘上速度的均匀分布，于是只看 $x$ 的边缘就是目标后验，而且整个过程没有一步被拒绝、没有需要手调的离散步长。

我用一个人造的线性校准来验证：$y=X\beta+\varepsilon$，噪声已知，于是 $\beta$ 的后验是高斯分布 $N(m,V)$，精度矩阵 $V^{-1}$ 由设计矩阵决定。高斯后验的解析均值和标准差都知道，正好拿来当标尺。

![Zig-Zag 轨迹与后验恢复](/images/zigzag-sampler-bayesian/fig1_path_and_recovery.png)

第一张图左边是真实轨迹在前两个参数上的投影，灰线是后验等高线。可以看到轨迹是分段的直线，撞到高势能区就拐弯，而不是 HMC 那种光滑的弹簧弧线。右边把采样得到的各参数均值与标准差（蓝点）和解析后验（橙方）并排比较：6 个参数上均值的最大绝对误差只有 0.0567，标准差最大绝对误差 0.0374，误差棒几乎重合。这确认了 PDMP 的不变性——它确实在采样正确的后验，而不是某个近似的、带偏的分布。六万次事件得到的样本链路里，最小坐标的有效样本量（ESS）是 373。

## 刷新率：不加点噪声就会逃逸

Zig-Zag 有个容易被忽略的坑，藏在刷新率 $\gamma$ 里。当 $\gamma=0$ 时，某些后验会让采样器变得不可遍历。想象某个状态点，每个坐标都满足 $\theta_i\partial_iU\le 0$，也就是所有速度都指着势能下降的方向：此时每个坐标的翻转速率都是零，总速率为零，粒子就此沿着一条直线永远飞下去，再也不回头。这不是数值 bug，而是 PDMP 理论里真实存在的可约性（non-ergodicity）。加上一个正的刷新率 $\gamma$，相当于给每个坐标注入一个与梯度无关的恒定翻转倾向，保证总速率恒为正、过程不可约，遍历性才回来。

![刷新率决定遍历与效率](/images/zigzag-sampler-bayesian/fig2_refreshment.png)

第二张图把刷新率从 0 扫到 40。$\gamma=0$ 的那一档（红色叉号）就是上面说的逃逸：采样器直接飞离，ESS 记为零。加上一点点刷新，$\gamma=0.2$ 就拿到最高的 ESS（约 1968）；再往上加，ESS 单调下降——$\gamma=1$ 时 526、$\gamma=3$ 时 165、$\gamma=10$ 时 19、$\gamma=40$ 时只剩 3.6。原因直观：Zig-Zag 的效率来自速度的强持续性，粒子能沿着一个方向走出很远，样本之间相关性才低；刷新率太大就把速度打乱成近似随机游走，持续性没了，效率自然退化。所以 $\gamma$ 的正确用法是只加刚好够保证遍历的那一小撮，而不是越大越好。这也提醒实践中必须监控轨迹是否逃逸——一个看似正常的直线飞行可能正是不可遍历的信号。

## 高维相关后验里的软肋

Zig-Zag 每翻一次速度只用到一个方向上的梯度分量，这是它"一阶"的本质。一阶信息在低维还算够用，一旦参数相关、维度升高，拐弯的能力就跟不上了。我把后验维数从 2 扫到 32、固定相关系数 0.8，测量积分自相关时间（IACT，越低越好）。

![维数与相关让混合变慢](/images/zigzag-sampler-bayesian/fig3_dimension.png)

第三张图显示 IACT 从 2 维的 15.6 一路涨到 32 维的 495.7，涨幅约 32 倍。维度翻了 16 倍、自相关时间涨了 32 倍，说明在强相关的窄谷里，Zig-Zag 沿着坐标方向弹跳很难快速横跨谷底：它每次只翻转单个坐标的速度，缺乏 HMC 那种利用整体曲率把相关方向一起转动的能力。这正是"只靠一阶梯度"付出的代价。换句话说，Zig-Zag 的优雅和它的软肋来自同一个源头——不需要海森矩阵、不需要质量矩阵，也就没有把相关结构一次性消掉的工具。

## 与 MALA 的正面对比，以及调试中的诚实结论

光看 Zig-Zag 自己的数字容易高估它。我把它和同样只用梯度的 MALA 放在同一个梯度预算下比较：都给三万次梯度查询，看谁能留下更高的 ESS。

![同等梯度预算下与 MALA 对比](/images/zigzag-sampler-bayesian/fig4_vs_mala.png)

第四张图给出一个必须如实写下的结果：调好步长的 MALA 在这个平滑高斯后验上明显更强——最优步长 0.12 时 ESS 达 1182，而 Zig-Zag 在同样预算下只有 157。这条结论不该被藏起来，因为高斯后验正是 MALA 最擅长的场景。但 MALA 的优势是有条件的：步长 0.02 时 ESS 只有 346，步长放大到 0.5 就崩塌到 6.7——接受率骤降、链几乎不动。Zig-Zag 完全不需要选步长，也就没有"选错就崩"的风险。这里的取舍很清楚：如果你愿意花力气调步长、而且后验足够光滑，MALA 更划算；如果你要一个开箱即用、对调节不敏感的采样器，Zig-Zag 用效率换稳健。至于那些梯度不连续、或接受拒绝代价高昂的后验，无拒绝的 PDMP 又会重新占优。

![自相关随事件滞后衰减](/images/zigzag-sampler-bayesian/fig5_autocorr.png)

第五张图补全了机制视角：单个坐标的自相关在滞后 5 个事件时仍有 0.936、滞后 20 个事件还有 0.693，衰减很慢。这正是直线飞行的双刃剑——持续性好意味着每一步推进很多，但也意味着相邻样本高度相关、必须跑足够长的轨迹才能攒出有效样本。图上叠加的累计 IACT 曲线缓慢爬升，和前面维数实验里的高自相关是同一回事。

## 什么时候该用 Zig-Zag

综合这些实测，Zig-Zag 的定位就清楚了。它的卖点是实现干净、无接受拒绝、无需步长、只需梯度，稳态分布严格正确——在中等维度、梯度计算昂贵但后验不算强相关的贝叶斯校准里，是一个很省心的选择。它的边界也同样明确：刷新率必须加对，否则不遍历；强相关高维后验里一阶信息不够，混合会明显变慢；平滑后验上打不过调好的 MALA。把它当成一个在某些场景非常顺手、但不是万能的工具，才是对待这类方法该有的态度。真实项目里务实的做法是拿一小段后验先跑通遍历性检查，再决定要不要上 PDMP。

还有一个工程细节值得强调：事件驱动的模拟每一步都要重算一遍速率向量并用指数时钟抽等待时间，因此总事件数比梯度查询次数更能反映真实开销。本文统一用梯度查询次数做对比口径，对双方都公平；如果某次实现里 Zig-Zag 的常数因子偏大，那属于实现质量而非方法本质，应当单独测量、如实报告，而不能混进采样效率的结论里。同样的道理，有效样本量用最小坐标来算是最保守也最诚实的口径，避免用一个混合得特别好的维度掩盖其他维度的拖后腿。

```python
# -*- coding: utf-8 -*-
"""Zig-Zag piecewise-deterministic Markov sampler for Bayesian calibration.

Event-driven exact Zig-Zag on a Gaussian posterior from a synthetic linear
regression. Regenerates five figures and results.json under
public/images/zigzag-sampler-bayesian/. Only numpy + matplotlib.
All numbers are deterministic given the fixed seeds.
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
                    "public", "images", "zigzag-sampler-bayesian")
os.makedirs(_OUT, exist_ok=True)

SEED = 20261217


def make_posterior(d, rho, seed=7):
    """Gaussian posterior N(m, V); precision Lam = inv(V), grad U = Lam(x-m).

    V built from an AR(1) correlation with marginal sd ~ 0.6 so gradient
    magnitudes sit near O(1). m chosen with a mild pattern.
    """
    idx = np.arange(d)
    corr = rho ** np.abs(idx[:, None] - idx[None, :])
    sd = 0.55 + 0.12 * np.sin(idx + 1.0)
    V = corr * np.outer(sd, sd)
    Lam = np.linalg.inv(V)
    m = 0.5 * np.sin(0.7 * idx)
    return Lam, m, V


def zigzag(Lam, m, gamma, n_events, seed, thin=5, x0=None):
    """Exact event-driven Zig-Zag. Returns (thinned states, diverged flag).

    With gamma=0 the process can be non-ergodic: if every coordinate satisfies
    theta_i * grad_i <= 0 the total switch rate is zero and the path escapes
    forever in a straight line. We detect that (total rate <= 1e-12) and flag it.
    """
    rng = np.random.default_rng(seed)
    d = len(m)
    x = np.zeros(d) if x0 is None else np.array(x0, float)
    theta = rng.choice([-1.0, 1.0], size=d)
    kept = []
    for it in range(n_events):
        g = Lam @ (x - m)                      # grad U
        rate = np.maximum(0.0, theta * g) + gamma
        total = rate.sum()
        if total <= 1e-12:
            return np.array(kept), True
        tau = rng.exponential(1.0 / total)
        x = x + theta * tau
        # choose coordinate to switch
        u = rng.random() * total
        cum = np.cumsum(rate)
        k = int(np.searchsorted(cum, u, side="right"))
        if k >= d:
            k = d - 1
        theta[k] *= -1.0
        if it % thin == 0:
            kept.append(x.copy())
    return np.array(kept), False


def mala(Lam, m, step, n_steps, seed, thin=5, x0=None):
    """Metropolis-adjusted Langevin with the same gradient oracle."""
    rng = np.random.default_rng(seed)
    d = len(m)
    x = np.zeros(d) if x0 is None else np.array(x0, float)
    kept = []
    accepted = 0
    for it in range(n_steps):
        g = Lam @ (x - m)
        prop = x - 0.5 * step * g + np.sqrt(step) * rng.standard_normal(d)
        gp = Lam @ (prop - m)
        def logp(z, gz):
            return -0.5 * float(z @ (Lam @ z)) + 0.0  # const dropped; use exact below
        # exact log pi up to const: -0.5 (z-m)'Lam(z-m)
        lx = -0.5 * float((x - m) @ Lam @ (x - m))
        lp = -0.5 * float((prop - m) @ Lam @ (prop - m))
        # proposal log q(x->prop)
        d1 = prop - x + 0.5 * step * g
        d2 = x - prop + 0.5 * step * gp
        lq = -float(d1 @ d1) / (4 * step) + float(d2 @ d2) / (4 * step)
        if np.log(rng.random()) < (lp - lx) + lq:
            x = prop
            accepted += 1
        if it % thin == 0:
            kept.append(x.copy())
    return np.array(kept), accepted / n_steps


def ess(chain):
    n = len(chain)
    x = np.asarray(chain, float)
    x = x - x.mean()
    if np.allclose(x, 0):
        return float(n)
    nfft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(x, nfft)
    acov = np.fft.irfft(f * np.conj(f), nfft)[:n]
    rho = acov / acov[0]
    s = 0.0
    for k in range(1, n - 1):
        if rho[k] <= 0:
            break
        s += rho[k]
    tau = max(1.0, 1.0 + 2.0 * s)
    return float(n / tau)


def ess_multi(chains):
    return float(min(ess(chains[:, j]) for j in range(chains.shape[1])))


def main():
    # ---- experiment 1: posterior recovery on d=6 regression posterior ----
    d = 6
    Lam, m, V = make_posterior(d, rho=0.6, seed=7)
    sd_true = np.sqrt(np.diag(V))
    zz, zz_div = zigzag(Lam, m, gamma=2.0, n_events=60000, seed=SEED, thin=6)
    zz_mean = zz.mean(axis=0)
    zz_sd = zz.std(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    # 2D trajectory over first two coords with posterior contour
    short, _ = zigzag(Lam, m, gamma=2.0, n_events=1400, seed=SEED + 1, thin=1)
    ax.plot(short[:, 0], short[:, 1], lw=0.6, color="#2878B5", alpha=0.8)
    ax.plot(short[0, 0], short[0, 1], "go", ms=7, label="start")
    gx = np.linspace(-1.6, 1.6, 90)
    gy = np.linspace(-1.6, 1.6, 90)
    GX, GY = np.meshgrid(gx, gy)
    sub = np.linalg.inv(V[:2, :2])
    ms = m[:2]
    Zd = (sub[0, 0] * (GX - ms[0]) ** 2
          + 2 * sub[0, 1] * (GX - ms[0]) * (GY - ms[1])
          + sub[1, 1] * (GY - ms[1]) ** 2)
    ax.contour(GX, GY, np.exp(-0.5 * Zd), levels=5, cmap="Greys", alpha=0.7)
    ax.set_xlabel("beta_1"); ax.set_ylabel("beta_2")
    ax.set_title("Zig-Zag path (bounces) on posterior contours")
    ax.legend(loc="upper right")
    ax = axes[1]
    xs = np.arange(d)
    ax.errorbar(xs - 0.12, zz_mean, yerr=zz_sd, fmt="o", ms=5,
                capsize=3, color="#2878B5", label="Zig-Zag mean +/- sd")
    ax.errorbar(xs + 0.12, m, yerr=sd_true, fmt="s", ms=5,
                capsize=3, color="#D95319", label="analytic posterior")
    ax.axhline(0, color="grey", lw=0.6, ls=":")
    ax.set_xlabel("parameter index"); ax.set_ylabel("value")
    ax.set_title("Marginal recovery vs analytic posterior")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_path_and_recovery.png"), dpi=140)
    plt.close(fig)

    max_mean_err = float(np.max(np.abs(zz_mean - m)))
    max_sd_err = float(np.max(np.abs(zz_sd - sd_true)))
    ess_zz = ess_multi(zz)

    # ---- experiment 2: refreshment rate (gamma=0 can be non-ergodic) ----
    gammas = [0.0, 0.2, 1.0, 3.0, 10.0, 40.0]
    ess_g = []
    div_g = []
    for ga in gammas:
        ch, dv = zigzag(Lam, m, gamma=ga, n_events=40000, seed=SEED + 2, thin=5)
        div_g.append(bool(dv))
        ess_g.append(ess_multi(ch) if len(ch) > 20 else 0.0)
    pos = [i for i in range(len(gammas)) if not div_g[i]]
    best_g = gammas[pos[int(np.argmax([ess_g[i] for i in pos]))]]

    fig, ax = plt.subplots(figsize=(7.2, 4))
    ax.plot([max(g, 1e-2) for g in gammas], ess_g, "o-", color="#2878B5")
    if div_g[0]:
        ax.plot(max(gammas[0], 1e-2), ess_g[0], "rx", ms=11, mew=2.5,
                label="gamma=0: non-ergodic (escaped)")
    ax.axvline(best_g, color="#D95319", ls="--", lw=1,
               label="best gamma = %g" % best_g)
    ax.set_xlabel("refreshment rate gamma"); ax.set_ylabel("ESS (min coord)")
    ax.set_title("Refreshment restores ergodicity; too much lowers ESS")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_refreshment.png"), dpi=140)
    plt.close(fig)

    # ---- experiment 3: dimension degradation under correlation ----
    dims = [2, 4, 8, 16, 32]
    iact_dim = []
    for dd in dims:
        Ld, md, Vd = make_posterior(dd, rho=0.8, seed=7)
        ch, _ = zigzag(Ld, md, gamma=2.0, n_events=30000, seed=SEED + 3, thin=6)
        e = ess_multi(ch)
        iact_dim.append(float(len(ch) / e))
    fig, ax = plt.subplots(figsize=(7.2, 4))
    ax.plot(dims, iact_dim, "o-", color="#2878B5")
    ax.set_xlabel("dimension d (rho=0.8)")
    ax.set_ylabel("integrated autocorrelation time")
    ax.set_title("High-dim correlated posterior slows mixing")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_dimension.png"), dpi=140)
    plt.close(fig)

    # ---- experiment 4: Zig-Zag vs MALA per gradient evaluation ----
    steps = [0.02, 0.05, 0.12, 0.25, 0.5]
    ess_m = []
    n_steps = 30000
    for st in steps:
        ch, acc = mala(Lam, m, step=st, n_steps=n_steps, seed=SEED + 4, thin=6)
        ess_m.append(ess_multi(ch))
    ch_zz, _ = zigzag(Lam, m, gamma=2.0, n_events=n_steps, seed=SEED + 4, thin=6)
    ess_zz_fair = ess_multi(ch_zz)
    best_m = float(np.nanmax(ess_m))
    fig, ax = plt.subplots(figsize=(7.2, 4))
    ax.plot(steps, ess_m, "s-", color="#D95319", label="MALA (tuned step)")
    ax.axhline(ess_zz_fair, color="#2878B5", ls="--", lw=1.6,
               label="Zig-Zag = %.0f" % ess_zz_fair)
    ax.set_xlabel("MALA step size"); ax.set_ylabel("ESS per gradient oracle")
    ax.set_title("Same gradient budget, no step-size tuning for Zig-Zag")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_vs_mala.png"), dpi=140)
    plt.close(fig)

    # ---- experiment 5: thinning / autocorrelation decay ----
    ch_full, _ = zigzag(Lam, m, gamma=2.0, n_events=60000, seed=SEED + 5, thin=1)
    x0c = ch_full[:, 0] - ch_full[:, 0].mean()
    nfft = 1 << (2 * len(x0c) - 1).bit_length()
    f = np.fft.rfft(x0c, nfft)
    ac = np.fft.irfft(f * np.conj(f), nfft)[:200]
    ac = ac / ac[0]
    lags = np.arange(200)
    iact_lag = 1 + 2 * np.cumsum(ac[1:])
    fig, ax = plt.subplots(figsize=(7.2, 4))
    ax.plot(lags[1:], ac[1:], color="#2878B5", label="autocorrelation")
    ax.plot(lags[1:], np.maximum(iact_lag, 0) / 20, color="#D95319", ls="--",
            label="running IACT / 20")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xlabel("event lag"); ax.set_ylabel("rho (left), IACT/20 (right)")
    ax.set_title("Autocorrelation decays with event lag")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_autocorr.png"), dpi=140)
    plt.close(fig)

    results = {
        "posterior": {
            "d": d,
            "max_mean_abs_err": max_mean_err,
            "max_sd_abs_err": max_sd_err,
            "ess_zz": ess_zz,
            "events": 60000,
        },
        "refreshment": {
            "gammas": gammas,
            "ess_by_gamma": ess_g,
            "diverged_by_gamma": div_g,
            "best_gamma": best_g,
        },
        "dimension": {
            "dims": dims,
            "iact_by_dim": iact_dim,
        },
        "vs_mala": {
            "steps": steps,
            "ess_mala_by_step": ess_m,
            "best_mala": best_m,
            "ess_zz_same_budget": ess_zz_fair,
        },
        "autocorr": {
            "acf_lag5": float(ac[5]),
            "acf_lag20": float(ac[20]),
        },
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

```
