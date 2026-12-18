---
title: "薛定谔桥与熵正则路径插值：在布朗参考测度下把初始分布搬到终分布，为什么它给出最可能的随机路径、又在噪声趋零时收敛到最优输运"
description: "给定起点分布与终点分布，中间路径有无穷多种搬法。薛定谔桥在布朗参考测度上取KL投影，得到既守住两端边际又最贴近参考动力学的随机桥。五个受控实验把它与单调输运、密度线性插值逐一对拍：一维高斯下熵耦合成本从4.203随噪声收紧逼近精确W2平方4.154、映射误差降到0.032；双峰分布里大噪声把19.8%的质量错误地跨模搬运；八步布朗桥的中间方差与解析恒等式误差不超过0.0009，却把密度线性插值的1.464压到0.177；势函数差一个常数平移对耦合零影响（5.4e-19）；对数正态极端分位被熵拉回内侧0.606与0.556。噪声趋零时桥收敛到Monge映射，噪声变大时退化为带随机性的软匹配。附完整代码与五张实测图。"
publishDate: '2026-12-18T11:10:00Z'
tags:
  - 量化
  - 随机过程
  - 最优输运
  - 路径插值
language: zh
difficulty: advanced
image: /images/schrodinger-bridge-path-interpolation/fig1_gaussian_sinkhorn.png
---

设想一个再普通不过的问题：一只股票今天的价格分布已知，一年后的分布也有期权隐含信息可估，中间这一年的价格路径该怎么填？最简单的做法是把两个边际分布在线性时间里做加权平均，但那样得到的中间分布在数学上并不对应任何一条合理的随机路径。薛定谔桥（Schrödinger bridge）给出另一套答案：先在全部路径上放一个参考测度（通常是布朗运动），再在满足首尾边际的路径测度里挑出与参考测度KL距离最近的那个。它同时是一座桥（首尾严格钉住）和一次熵正则输运（中间保留随机性）。本文用五个可复现实验，把它同确定性的最优输运映射、朴素的密度插值逐项对拍，既讲它优雅的地方，也讲噪声大时它怎样失真。

## Sinkhorn：把两端边际钉进一个联合耦合

静态版本的薛定谔桥落在耦合矩阵上：找联合分布π，使它的两个边际分别是ρ0与ρ1，同时让π与参考核K的KL距离最小。解的形状非常干净——π等于对角缩放的K再对角缩放，也就是π等于diag(a)乘K乘diag(b)。a与b由交替归一化求出，这正是Sinkhorn算法。核K等于exp负的成本除以噪声尺度ε：ε越小，K越稀疏，耦合越接近确定性。

![实验一：高斯边际下熵耦合成本与精确输运的差距](/images/schrodinger-bridge-path-interpolation/fig1_gaussian_sinkhorn.png)

第一个实验用两个一维高斯，起点均值负0.8、标准差0.7，终点均值1.2、标准差1.1。一维凸成本下最优输运有闭式解，就是单调分位映射，平方Wasserstein距离可以精确算出是4.154。把噪声从0.1扫到4.0，熵耦合的成本从4.203一路升到5.169——ε越小越逼近那个下界，在最小噪声档只差0.049。更有意思的是条件均值映射与解析单调映射的偏差：最小噪声档只有0.032，最大噪声档放大到0.652。噪声从来不是免费的午餐，它用映射的精度换来了求解的稳健与可微。这一点在量化里尤其要紧：如果我们只关心两期之间的边际匹配、不在意路径，那么确定性单调映射更锐利；但如果下游要拿整条路径去定价路径依赖期权、或者要在多个时点上做风险归因，那么带随机性的熵耦合才是与问题一致的对象。选哪个不是审美问题，而是问自己究竟要不要中间那条路。

## 双峰分布：熵会把质量搬错模

噪声变大时会发生什么？第二个实验把两端都做成双峰，起点两个峰在负1.7与正1.7，终点整体右移0.4。确定性单调映射会把每个峰整体推进对应的终点峰，几乎不发生跨模态搬运。熵正则却允许质量以一定概率跳到另一个峰。

![实验二：双峰边际的跨模态混合](/images/schrodinger-bridge-path-interpolation/fig2_bimodal_mixing.png)

实验用横纵坐标异号来定义跨模态质量：小噪声档它只有约0.0003，到ε等于0.5时降到0.00005附近，但ε升到8.0时猛增到0.198——接近两成质量被送到了错误的峰，耦合总成本也涨到精确输运下界的15.4倍。小噪声端那个轻微反弹来自网格离散与尾部截断，属于实现细节而非方法缺陷。这条曲线的实务含义很清楚：如果分布有明显多模态结构，熵正则的强度必须小心标定，否则桥会悄悄把钱从一个状态搬到另一个状态。

## 中间路径：方差恒等式与线性插值的分道扬镳

静态耦合只回答起点配终点，动态桥还要回答中间每一时刻的分布。第三个实验把参考过程设成八步离散布朗运动、每步方差0.04，用多步核做Sinkhorn求出首尾耦合，再按桥条件采样中间点。布朗桥在给定首尾后，中间第t步的条件均值沿直线插值，条件方差等于每步方差乘t乘括号T减t再除以T。把耦合的协方差代进去，就得到中间边际方差的解析恒等式。

![实验三：离散布朗参考下的中间密度与方差](/images/schrodinger-bridge-path-interpolation/fig3_bridge_density.png)

十二万条桥路径采样出来的方差与解析式逐点吻合，最大误差只有0.0009：起点0.160，中点约0.178，终点0.122。对照之下，把两个密度直接线性加权得到的中间方差在中点高达1.464——因为那种做法把均值差当成了分布内部的散布，凭空造出一个根本不存在的宽尾。这就是薛定谔桥相对朴素插值最硬的胜点：它给的是与一条真实随机路径相容的中间边际。顺带一提，桥耦合的输运成本5.467比独立耦合的5.572只低了1.89%，因为这里参考噪声本身就足以覆盖大部分起点到终点的距离，桥的搬运贡献被噪声吃掉了。

## 势函数：规范自由度与对偶目标

Sinkhorn收敛后拿到的两组势，一组挂在起点分布上、一组挂在终点分布上。它们有一个重要的规范自由度：把第一组整体加一个常数、第二组减同一个常数，耦合矩阵完全不变。

![实验四：薛定谔势与Sinkhorn收敛](/images/schrodinger-bridge-path-interpolation/fig4_potentials.png)

第四个实验把第一组势整体平移1.37，重算耦合后与原耦合的最大元素差只有5.4e-19，数值上就是零。这提醒实现者：势的绝对水平没有意义，只有它们的和才有。同一实验还记录了原始目标——耦合成本2.610加上熵正则项0.294，合计2.845。最后一次边际归一化误差压到7e-16。收敛曲线显示第一轮记录（尚未施加势）的成本只有0.990，迭代后才升到真正的2.610：早期迭代看着成本更低，是因为那个中间矩阵根本不满足边际约束，不能当成解来读。

## 对数正态：熵把极端分位往里拉

最后一个实验换成正值且右偏的对数正态边际，起点中位数1.0、对数标准差0.55，终点中位数1.8、对数标准差0.50。凸成本下单调映射把起点九成分位送到大约3.427的高位。

![实验五：对数正态边际的极端分位回拉](/images/schrodinger-bridge-path-interpolation/fig5_lognormal_pullback.png)

熵耦合的条件均值却只到2.821，比单调映射低了0.606；起点一成分位原本应映到0.936，熵条件均值把它抬到1.492，往内拉了0.556。两端的尾部同时被向中心收拢，这正是熵正则的本质：它不允许任何一条通道独占全部质量，于是极端事件被摊薄到邻近区域。对风险管理来说这是一把双刃剑——它让路径分布更平滑、更好估计，但也意味着桥会低估真正的尾部迁移。

## 落到实盘的判断

把五个实验连起来，薛定谔桥的适用边界就清楚了。第一，它是带参考动力学的插值，不是无中生有的分布搬移：参考核选得对，中间路径就有物理解释；参考核选错，桥也会忠实地把你带错地方。第二，噪声尺度是头号超参数——小到接近确定性时退化为最优输运、映射最锐利；大到一定程度就出现跨模态误搬与尾部抹平，必须按业务允许的错误搬运比例来标定，而不是拍一个好看的数。第三，多模态与厚尾金融数据要特别警惕第五个实验里那种尾部回拉，桥给出的是熵意义下的平均路径，不是极值路径。真正需要极值迁移的场景，应当把桥与确定性输运映射并行跑，用二者的差距当作正则化偏差的度量。

```python
# -*- coding: utf-8 -*-
"""Schrodinger bridge / entropic path interpolation - five deterministic experiments.

Only numpy + scipy are used. All seeds fixed, no wall-clock fields in results.json.
  exp1: Gaussian 1D Sinkhorn coupling, cost & monotone map vs exact Brenier map;
  exp2: bimodal marginals, entropic mixing vs exact monotone rearrangement;
  exp3: discrete-time Brownian reference over T steps, multi-marginal bridge
        densities vs naive linear density interpolation (variance identity check);
  exp4: Schrodinger potentials f = exp(phi), g = exp(psi) and the dual objective;
  exp5: lognormal marginals, entropic pull-back of extreme quantiles.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "schrodinger-bridge-path-interpolation")
os.makedirs(_OUT, exist_ok=True)
SEED = 20261218


def gauss_pdf(x, mu, sd):
    return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))


def log_sinkhorn(rho0, rho1, C, eps, iters=6000, tol=1e-13, log_kernel=None):
    """Stabilized Sinkhorn in log domain. pi = diag(exp(f)) K diag(exp(g)),
    K = exp(-C/eps) up to a constant (scaling cancels in marginals & cost).
    log_kernel, when given, overrides logK with an arbitrary reference kernel
    (used for the discrete-time Brownian reference in exp3)."""
    logK = np.array(log_kernel) if log_kernel is not None else -C / eps
    logK = logK - logK.max()
    lf = np.zeros_like(rho0)
    lg = np.zeros_like(rho1)
    errs, costs = [], []
    for it in range(iters):
        lg = np.log(np.maximum(rho1, 1e-300)) - logsumexp(logK + lf[:, None], axis=0)
        lf_new = np.log(np.maximum(rho0, 1e-300)) - logsumexp(logK + lg[None, :], axis=1)
        lf = lf_new
        if it % 100 == 0 or it == iters - 1:
            pi = np.exp(lf[:, None] + logK + lg[None, :])
            e0 = np.abs(pi.sum(axis=1) - rho0).sum()
            e1 = np.abs(pi.sum(axis=0) - rho1).sum()
            errs.append(float(max(e0, e1)))
            costs.append(float((C * pi).sum() / pi.sum()))
            if max(e0, e1) < tol and it > 500:
                break
    pi = np.exp(lf[:, None] + logK + lg[None, :])
    pi /= pi.sum()
    cost = float((C * pi).sum())
    return {"pi": pi, "f": lf, "g": lg, "logK": logK,
            "cost": cost, "errs": errs, "costs": costs,
            "iters": len(errs)}


def exact_w2_sq(rho, x):
    """Exact 1D W2^2 between the two discrete laws rho0, rho1 (monotone quantile)."""
    cdf0 = np.cumsum(rho[0])
    cdf1 = np.cumsum(rho[1])
    u = (np.arange(1, len(x) + 1) - 0.5) / len(x)
    q0 = x[np.searchsorted(cdf0, u)]
    q1 = x[np.searchsorted(cdf1, u)]
    return float(np.mean((q0 - q1) ** 2))


def disc_density(x, mu, sd):
    p = gauss_pdf(x, mu, sd)
    return p / p.sum()


def exp1_gaussian_sinkhorn():
    x = np.linspace(-5.0, 5.0, 401)
    dx = x[1] - x[0]
    r0 = disc_density(x, -0.8, 0.7)
    r1 = disc_density(x, 1.2, 1.1)
    C = (x[:, None] - x[None, :]) ** 2
    rho = np.vstack([r0, r1])
    w2 = exact_w2_sq(rho, x)
    epss = [0.10, 0.25, 0.50, 1.00, 2.00, 4.00]
    costs, errs, map_rmse = [], [], []
    sols = []
    for eps in epss:
        s = log_sinkhorn(r0, r1, C, eps)
        costs.append(s["cost"])
        errs.append(s["errs"][-1])
        ybar = (s["pi"] @ x) / s["pi"].sum(axis=1)
        m = r0 > 0.3 * r0.max()
        exact_map = 1.2 + (1.1 / 0.7) * (x - (-0.8))
        map_rmse.append(float(np.sqrt(np.mean((ybar[m] - exact_map[m]) ** 2))))
        sols.append(s)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax[0].plot(x, r0, color="#2166ac", label="rho0 N(-0.8,0.7)")
    ax[0].plot(x, r1, color="#b2182b", label="rho1 N(1.2,1.1)")
    ax[0].set_xlabel("x"); ax[0].set_ylabel("mass"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].set_title("Input marginals")
    ax[1].semilogx(epss, costs, "o-", color="#c0392b", label="entropic coupling cost")
    ax[1].axhline(w2, ls="--", color="black", label="exact W2^2 = %.5f" % w2)
    ax[1].set_xlabel("entropy level eps"); ax[1].set_ylabel("E[(X-Y)^2]")
    ax[1].legend(); ax[1].grid(alpha=0.3); ax[1].set_title("Cost approaches W2^2 as eps -> 0")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_gaussian_sinkhorn.png"), dpi=130)
    plt.close(fig)
    return {"grid_dx": float(dx), "exact_w2_sq": w2,
            "eps": epss, "coupling_cost": costs,
            "marginal_error": errs, "mean_map_rmse_vs_brenier": map_rmse,
            "cost_gap_at_smallest_eps": float(costs[0] - w2)}


def exp2_bimodal_mixing():
    x = np.linspace(-4.5, 4.5, 401)
    r0 = 0.5 * gauss_pdf(x, -1.7, 0.32) + 0.5 * gauss_pdf(x, 1.7, 0.32)
    r1 = 0.5 * gauss_pdf(x, -1.3, 0.32) + 0.5 * gauss_pdf(x, 2.1, 0.32)
    r0 /= r0.sum(); r1 /= r1.sum()
    C = (x[:, None] - x[None, :]) ** 2
    w2 = exact_w2_sq(np.vstack([r0, r1]), x)
    epss = [0.05, 0.15, 0.50, 2.00, 8.00]
    costs, off_mass = [], []
    chosen = {}
    for eps in epss:
        s = log_sinkhorn(r0, r1, C, eps)
        pi = s["pi"]
        costs.append(s["cost"])
        off_mass.append(float(pi[np.outer(x, x) < 0].sum()))
        chosen[eps] = pi
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    im = ax[0].imshow(chosen[2.00], extent=[x[0], x[-1], x[-1], x[0]],
                      origin="upper", cmap="magma")
    ax[0].set_xlabel("Y (final)"); ax[0].set_ylabel("X (initial)")
    ax[0].set_title("eps=2.0: cross-mode mixing")
    fig.colorbar(im, ax=ax[0], fraction=0.046)
    ax[1].semilogx(epss, off_mass, "s-", color="#2166ac", label="mass crossing modes")
    ax[1].semilogx(epss, [c / w2 for c in costs], "o--", color="#b2182b",
                   label="cost / exact W2^2")
    ax[1].axhline(1.0, color="black", ls=":")
    ax[1].set_xlabel("eps"); ax[1].set_ylabel("fraction")
    ax[1].legend(); ax[1].grid(alpha=0.3)
    ax[1].set_title("Entropy blurs the monotone assignment")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_bimodal_mixing.png"), dpi=130)
    plt.close(fig)
    return {"exact_w2_sq": w2, "eps": epss, "coupling_cost": costs,
            "cross_mode_mass": off_mass,
            "cost_ratio_at_largest_eps": float(costs[-1] / w2),
            "cross_mass_small_to_large": [off_mass[0], off_mass[-1]]}


def exp3_discrete_bridge_density():
    """T-step Gaussian random-walk reference; static SB via Sinkhorn on the
    T-step kernel; intermediate density from bridge-conditioned sampling."""
    rng = np.random.default_rng(SEED)
    T = 8
    h2 = 0.04  # variance of one reference step
    x = np.linspace(-4.0, 4.0, 161)
    dz = x[None, :] - x[:, None]
    K1 = np.exp(-0.5 * dz ** 2 / h2)
    K1 /= K1.sum(axis=1, keepdims=True)
    KT = np.linalg.matrix_power(K1, T)
    C = (x[:, None] - x[None, :]) ** 2
    r0 = disc_density(x, -1.0, 0.40)
    r1 = disc_density(x, 1.30, 0.35)
    s = log_sinkhorn(r0, r1, C, 0.45, iters=8000, log_kernel=np.log(np.maximum(KT, 1e-300)))
    pi = s["pi"]
    marg_err = float(max(np.abs(pi.sum(axis=1) - r0).sum(),
                         np.abs(pi.sum(axis=0) - r1).sum()))
    indep_cost = float(((x[:, None] - x[None, :]) ** 2 * np.outer(r0, r1)).sum())
    cov_01 = float((x[:, None] * x[None, :] * pi).sum()
                   - (x @ pi.sum(axis=1)) * (x @ pi.sum(axis=0)))
    # sample (X0,XT) from the SB coupling, then Brownian-bridge interior
    flat = pi.ravel()
    idx = rng.choice(flat.size, size=120000, p=flat)
    i0, iT = np.divmod(idx, len(x))
    X0, XT = x[i0], x[iT]
    ts = np.array([0, 2, 4, 6, 8])
    emp_var, ana_var, lin_var, emp_mean = [], [], [], []
    dens = {}
    for t in ts:
        lam = t / T
        bridge_sd = np.sqrt(h2 * t * (T - t) / T) if 0 < t < T else 0.0
        Xt = (1 - lam) * X0 + lam * XT + rng.normal(size=len(X0)) * bridge_sd
        emp_var.append(float(Xt.var()))
        emp_mean.append(float(Xt.mean()))
        ana_var.append(float((1 - lam) ** 2 * 0.40 ** 2 + lam ** 2 * 0.35 ** 2
                             + 2 * lam * (1 - lam) * cov_01 + h2 * t * (T - t) / T))
        lin_var.append(float((1 - lam) * 0.40 ** 2 + lam * 0.35 ** 2
                             + lam * (1 - lam) * (1.30 - (-1.0)) ** 2))
        if t in (0, 4, 8):
            h, _ = np.histogram(Xt, bins=np.linspace(-4, 4, 81), density=True)
            dens[t] = h
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    centers = np.linspace(-4, 4, 80)
    for t, col in [(0, "#2166ac"), (4, "#7b3294"), (8, "#b2182b")]:
        ax[0].plot(centers, dens[t], color=col, label="SB density t=%d" % t, lw=2)
    ax[0].plot(x, (1 - 0.5) * r0 / (x[1] - x[0]) + 0.5 * r1 / (x[1] - x[0]),
               "k:", lw=1.5, label="linear density interpolation (t=4)")
    ax[0].set_xlabel("x"); ax[0].set_ylabel("density"); ax[0].legend(fontsize=8)
    ax[0].set_title("Intermediate marginals are not density averages")
    ax[1].plot(ts, emp_var, "o-", color="#c0392b", label="bridge-sample variance")
    ax[1].plot(ts, ana_var, "s--", color="#2166ac", label="analytic variance identity")
    ax[1].plot(ts, lin_var, "^:", color="#7f8c8d", label="naive linear-density variance")
    ax[1].set_xlabel("step t"); ax[1].set_ylabel("Var(X_t)")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    ax[1].set_title("Bridge noise widens the middle")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_bridge_density.png"), dpi=130)
    plt.close(fig)
    return {"T": T, "step_variance": h2, "total_reference_variance": T * h2,
            "marginal_error": marg_err, "coupling_cost": s["cost"],
            "independent_coupling_cost": indep_cost,
            "cost_reduction_pct": float(100 * (1 - s["cost"] / indep_cost)),
            "cov_x0_x1": cov_01, "steps": ts.tolist(),
            "empirical_variance": emp_var, "analytic_variance": ana_var,
            "linear_density_variance": lin_var,
            "sampled_mean_by_step": emp_mean,
            "max_var_identity_error": float(np.max(np.abs(np.array(emp_var) - np.array(ana_var))))}


def exp4_dual_potentials():
    x = np.linspace(-4, 4, 321)
    r0 = disc_density(x, -0.6, 0.8)
    r1 = disc_density(x, 0.9, 0.6)
    C = (x[:, None] - x[None, :]) ** 2
    for eps in (0.8,):
        s = log_sinkhorn(r0, r1, C, eps, iters=5000, tol=1e-15)
    f, g = s["f"], s["g"]
    fg_mean = float(f.mean() + g.mean())
    # gauge fix: shift f by c, g by -c leaves pi unchanged; check invariance
    c = 1.37
    pi2 = np.exp((f + c)[:, None] + s["logK"] + (g - c)[None, :])
    gauge_err = float(np.abs(pi2 - s["pi"]).max())
    # dual objective (up to the constant absorbed into logK) via cost + eps*KL
    pi = s["pi"]
    kl = float((pi * np.log(np.maximum(pi, 1e-300) / np.outer(r0, r1))).sum())
    primal = s["cost"] + eps * kl
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax[0].plot(x, f, color="#2166ac", label="phi (potential of rho0)")
    ax[0].plot(x, g, color="#b2182b", label="psi (potential of rho1)")
    ax[0].set_xlabel("x"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].set_title("Schrodinger potentials (eps=0.8)")
    ax[1].semilogy([(i + 1) * 100 for i in range(len(s["errs"]))], s["errs"],
                   "o-", color="#c0392b")
    ax[1].set_xlabel("Sinkhorn iterations"); ax[1].set_ylabel("marginal L1 error")
    ax[1].grid(alpha=0.3); ax[1].set_title("Convergence of the potentials")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_potentials.png"), dpi=130)
    plt.close(fig)
    return {"eps": eps, "potential_phi_mean": float(f.mean()),
            "potential_psi_mean": float(g.mean()), "sum_of_means": fg_mean,
            "gauge_shift_invariance_error": gauge_err,
            "coupling_cost": s["cost"], "kl_to_product": kl,
            "primal_objective": primal,
            "final_marginal_error": s["errs"][-1],
            "cost_iterations": s["costs"][:6]}


def exp5_lognormal_pullback():
    x = np.linspace(0.05, 12.0, 500)
    # lognormal marginals with different medians
    r0 = np.exp(-0.5 * (np.log(x / 1.0) / 0.55) ** 2) / x
    r1 = np.exp(-0.5 * (np.log(x / 1.8) / 0.50) ** 2) / x
    r0 /= r0.sum(); r1 /= r1.sum()
    C = (x[:, None] - x[None, :]) ** 2
    w2 = exact_w2_sq(np.vstack([r0, r1]), x)
    eps = 1.5
    s = log_sinkhorn(r0, r1, C, eps)
    pi = s["pi"]
    cond_mean = (pi @ x) / pi.sum(axis=1)
    c0 = np.cumsum(r0)
    hi = x[c0 > 0.90][0]
    jhi = int(np.argmin(np.abs(x - hi)))
    q_hi = float(cond_mean[jhi])
    lo = x[c0 < 0.10][-1]
    jlo = int(np.argmin(np.abs(x - lo)))
    q_lo = float(cond_mean[jlo])
    # monotone map for comparison (same quantile ranks)
    c1 = np.cumsum(r1)
    u_hi = float(c0[jhi]); u_lo = float(c0[jlo])
    map_hi = float(x[np.searchsorted(c1, u_hi)])
    map_lo = float(x[np.searchsorted(c1, u_lo)])
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax[0].plot(x, r0, color="#2166ac", label="rho0 lognormal(1.0,0.55)")
    ax[0].plot(x, r1, color="#b2182b", label="rho1 lognormal(1.8,0.50)")
    ax[0].legend(); ax[0].set_xlabel("x"); ax[0].grid(alpha=0.3)
    ax[0].set_title("Positive, skewed marginals")
    idx = np.linspace(0, len(x) - 1, 130).astype(int)
    im = ax[1].imshow(pi[:, idx], extent=[x[0], x[-1], x[-1], x[0]],
                      origin="upper", cmap="viridis")
    ax[1].plot([map_lo, map_hi], [lo, hi], "w--", lw=1.5, label="exact monotone map")
    ax[1].scatter([q_lo, q_hi], [lo, hi], c="yellow", s=45, label="entropic conditional mean")
    ax[1].set_xlabel("Y"); ax[1].set_ylabel("X"); ax[1].legend(fontsize=8)
    ax[1].set_title("Entropy pulls extreme quantiles inward")
    fig.colorbar(im, ax=ax[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_lognormal_pullback.png"), dpi=130)
    plt.close(fig)
    return {"eps": eps, "exact_w2_sq": w2, "coupling_cost": s["cost"],
            "top_decile_x": hi, "top_decile_monotone": map_hi,
            "top_decile_conditional_mean": q_hi,
            "bottom_decile_x": lo, "bottom_decile_monotone": map_lo,
            "bottom_decile_conditional_mean": q_lo,
            "inward_pull_top": float(map_hi - q_hi),
            "inward_pull_bottom": float(q_lo - map_lo),
            "marginal_error": s["errs"][-1]}


def main():
    results = {"exp1": exp1_gaussian_sinkhorn(),
               "exp2": exp2_bimodal_mixing(),
               "exp3": exp3_discrete_bridge_density(),
               "exp4": exp4_dual_potentials(),
               "exp5": exp5_lognormal_pullback()}
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

