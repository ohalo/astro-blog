---
title: "多项式混沌展开期权定价：用广义多项式混沌把 Black-Scholes 的随机输入展开成正交多项式基，为什么高斯世界里系数按谱速衰减、厚尾与行权价折点又让精度塌回代数阶"
description: "把欧式期权价格看成对标准正态冲击 z 的一个函数 g(z)，再用 Hermite 正交多项式把它展开成系数序列，定价就变成读零阶系数一次求和。实测平滑函数 exp(aZ) 的 Hermite 系数在第 15 阶已衰减到 9.02e-17，Gauss-Hermite 求积与解析系数误差 5.68e-16；带行权价折点的看涨期权系数停在 0.1 量级缓慢下降，截断到第 8 阶仍有 0.666 的 L2 残差，而平滑函数同期只剩 8.69e-10。若真实冲击是 t(5) 厚尾却仍用高斯基定价，会把 9.937 的价算成 10.451，虚高 0.513、隐含波动率错 137 个基点。附完整代码与五张实测图。"
publishDate: '2026-12-16T13:10:00Z'
tags:
  - 量化
  - 期权定价
  - 多项式混沌
  - 敏感性分析
language: zh
difficulty: advanced
image: /images/polynomial-chaos-option-pricing/fig1_coefficient_decay.png
---

做期权的人大多在两种数值方法之间来回：要么解 Black-Scholes 偏微分方程，要么跑蒙特卡洛。前者对光滑初值收敛快，但每次换模型都要重写离散格式；后者什么 payoff 都能算，收敛却只有根号阶。多项式混沌展开（polynomial chaos expansion，简称 PCE）提供第三条路：不去离散标的价格的随机过程，而是把最终 payoff 当成对那个随机冲击的函数，用一族正交多项式把它展开。价格、希腊字母、敏感性全部落在展开系数上，算一次系数就全都有了。

## 从随机冲击到正交基

考虑一个最干净的设定。标的到期价可以写成 S_T = S_0·exp(μ + a·z)，其中 z 是标准正态冲击，a = σ√T，μ = (r − 0.5σ²)T。欧式看涨的贴现价格就是 e^{−rT}·E[(S_T − K)^+]，本质上是对 z 的一个积分，记作 g(z)。多项式混沌的核心想法是把 g(z) 投影到一组关于标准正态测度正交的基上：

$$
g(z) = \sum_{n=0}^{\infty} c_n \, \Psi_n(z), \qquad \Psi_n(z) = \frac{\mathrm{He}_n(z)}{\sqrt{n!}}
$$

这里 He_n 是概率论版本的 Hermite 多项式，满足 E[He_m·He_n] = n!·δ_{mn}，除以 √n! 之后得到标准正交的 Ψ_n。系数 c_n = E[g·Ψ_n] 可以用 Gauss-Hermite 求积高精度算出。最关键的一条：零阶系数 c_0 = E[g]，所以期权价格就是 e^{−rT}·c_0。至于希腊字母，对 S_0 求导等价于对 payoff 求导后再投影，一阶系数 c_1 则直接度量结果对冲击方向的线性敏感度。

这个框架属于 Wiener-Askey 家族：高斯输入配 Hermite， Gamma 输入配 Laguerre，均匀输入配 Legendre。基函数与输入分布匹配时，展开享有谱收敛——系数随阶数按几何甚至阶乘速度衰减；一旦错配，好处就荡然无存。下文的所有数值都来自文末那段可独立运行的脚本。

为什么这套展开对量化建模有吸引力？因为它把随机性从一个不可控的抽样过程，变成了一组可预先计算的正交坐标。传统蒙特卡洛每想要一个更准的价，就得再多跑一倍路径；多项式混沌把整条输入—输出映射压进有限个系数，一旦系数算好，任意冲击下的 payoff、任意阶敏感性都能几乎零成本地读出。这种"先建代理、后反复查询"的模式，尤其适合需要反复调用定价内核的场景：校准模型时对成百上千组参数反复估价、实时计算风险敞口、或者在一篮子期权上同时求 Delta 与 Vega。代价是前期要一次性把系数算准，而这一步的质量完全取决于基函数选得对不对、payoff 够不够光滑。

## 谱收敛与代数阶的分水岭

先看第一张图。红色曲线是平滑函数 exp(aZ) 的 Hermite 系数绝对值（取 log10），它几乎是一条直线往下掉，到第 15 阶已经到 9.02e-17，接近机器精度。这不是巧合：对 exp(aZ) 有闭式系数 c_n = e^{a²/2}·a^n/√n!，分母的阶乘让衰减快过任何几何级数。脚本用 Gauss-Hermite 求积重算这套系数，与解析解的最大偏差只有 5.68e-16，说明求积本身没有引入误差。

![平滑函数与折线 payoff 的 Hermite 系数衰减对比](/images/polynomial-chaos-option-pricing/fig1_coefficient_decay.png)

蓝色曲线是行权价在 K=100 的看涨 payoff。它的系数在第 0 阶之后就卡在 0.1 附近来回振荡，一直不掉下去。原因在于 payoff 在 z* = (ln(K/S_0) − μ)/a 处有一个折点：二阶导数在那里变成 Dirac 测度，函数不再解析，Hermite 系数只剩下代数阶的衰减速度。这就是全文的分水岭——多项式混沌在面对解析函数时威力惊人，面对带折点或障碍的 payoff 时优势会被大幅削弱。

## 截断误差与定价精度

把系数按阶数截断，用 Parseval 恒等式可以直接算出重建的 L2 残差：√Σ_{n>p} c_n²。第二张图把这个残差画成阶数 p 的函数。平滑函数在 p=1 时残差 0.0290，到 p=8 已经降到 8.69e-10；同为 p=8，看涨期权还剩 0.666，量级差了九个数量级。换句话说，想用多项式混沌给一个平滑 payoff 定价，八阶就足够精确；想给一个普通看涨期权做到同样精度，得堆到几十阶甚至上百阶。

![截断阶数对重建误差的影响](/images/polynomial-chaos-option-pricing/fig2_truncation_error.png)

不过定价本身有个好消息：价格只依赖零阶系数 c_0，而 c_0 不受高阶截断影响。脚本里用 240 个 Gauss-Hermite 节点算出的 gPC 价格是 10.4528，与 Black-Scholes 解析价 10.4506 相差 0.0022。这点误差来自折线 payoff 上有限节点的求积精度，而非展开本身。真正需要高价的不是价格点估计，而是整条 payoff 曲面、隐含波动率曲面和路径依赖结构——那才是高阶系数发挥作用、也最容易露怯的地方。

## 分布错配的代价

多项式混沌的软肋在第三张图里暴露得很彻底。假设真实世界的对数冲击不是正态而是自由度 ν 的标准化 t 分布，尾部更肥。用 t 分布密度积分算出真价：ν=5 时是 9.937；若仍然套用高斯 Hermite 基定价，得到 10.451，虚高 0.513，折算成隐含波动率错了 137 个基点。即便 ν 放宽到 30，偏差仍有 0.063。问题不在求积精度，而在基函数与输入分布不匹配——高斯基无法高效表示厚尾函数，系数衰减变慢，零阶项也被系统性带偏。

![厚尾冲击下高斯基定价的系统性偏差](/images/polynomial-chaos-option-pricing/fig3_fat_tail_mismatch.png)

这对实盘有直接含义：市场收益的经验分布普遍比正态更肥尾，如果把带厚尾的模型塞进高斯多项式混沌，得到的期权价和 Greeks 会带着一个看不见的偏差。要么承认输入是高斯并接受模型风险，要么改用与厚尾匹配的基或先做分布变换，不能装作没看见。

一个实用的补救是把非高斯冲击先做概率积分变换映射到正态：用经验的边际累计分布把收益转成均匀量，再经正态分位数函数变换，然后在正态空间里展开。代价是原来的解析系数不再成立，每一步都得靠求积数值计算，而且尾部的经验映射本身噪声很大。另一种做法是干脆换用广义混沌的多项式族，让基与分布自带的正交多项式对齐——但真实的收益分布往往没有现成的正交多项式，只能近似。两条路都提醒我们：分布匹配不是一个可以跳过的细节，而是决定整个方法成败的前提。

## 敏感性看得见

第四张图看 Sobol 一阶指数，也就是方差里有多大比例落在第一阶（线性）混沌模上。对平滑函数 exp(aZ)，a=0.2 时这个比例高达 0.980——几乎所有波动都能由线性项解释；对折线看涨只有 0.750，而且 a 越大（越接近深度实值或长到期）反而降到 0.552，说明更多的方差被锁在高阶项里，线性近似越来越不够用。这个指标的好处是把"函数有多难近似"变成一个可以直接读的数，而不必盯着一长串系数。

![一阶 Sobol 指数揭示的非线性占比](/images/polynomial-chaos-option-pricing/fig4_sobol_index.png)

## 折点附近的吉布斯振荡

最后一张图把重建的 payoff 画出来。p=1 的绿色虚线是一条直线，完全抓不到 payoff 的折角；p=3 的橙色线靠近了一些但在折点两侧仍有明显偏离；p=8 的紫色线已经几乎和真实贴现 payoff 重合，唯独在折点 z* 附近残留轻微的来回摆动。这种在不可微点附近的振荡和傅里叶级数在方波跳变处的吉布斯现象同源，是全局正交基的通病。

![不同截断阶数对折点 payoff 的重建](/images/polynomial-chaos-option-pricing/fig5_payoff_reconstruction.png)

要治它只有几条路：把定义域在折点处切分成两段分别展开，或者换用带自适应局部支撑的小波基，或者对 payoff 先做平滑再展开——但平滑会改变合同本身，得到的价不再是你想卖的那个合约。天下没有免费的谱精度。

## 边界与诚实交代

必须说清楚这套方法的适用边界。第一，它天然适合低维、输入分布明确的问题；维度一高，多重指标的组合数会爆炸，得靠稀疏网格或各向异性截断救场。第二，Hermite 基要求输入近似高斯，收益的厚尾与波动率聚集会侵蚀谱收敛，实盘要先做分布诊断。第三，带折点、障碍或数字型的 payoff 会把收敛拖回代数阶，这时候偏微分方程或蒙特卡洛可能反而更省心。多项式混沌不是要取代它们，而是在光滑、低维、分布匹配的角落里，用一次系数计算换来价格和全部敏感性的高效工具。

```python
# -*- coding: utf-8 -*-
"""Generalized polynomial chaos (Hermite) option pricing experiment."""
import json
import math
import os

import numpy as np
from numpy.polynomial import hermite_e as HE
from numpy.polynomial.hermite import hermgauss
from scipy.integrate import quad
from scipy.stats import norm, t as tdist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "public", "images", "polynomial-chaos-option-pricing")
os.makedirs(IMG, exist_ok=True)

S0, K, R, SIG, T = 100.0, 100.0, 0.05, 0.20, 1.0
A = SIG * math.sqrt(T)
MU = (R - 0.5 * SIG * SIG) * T
DISCOUNT = math.exp(-R * T)


def call_from_z(z):
    return np.maximum(S0 * np.exp(MU + A * np.asarray(z)) - K, 0.0)


def gh_nodes(m):
    x, w = hermgauss(m)
    return math.sqrt(2.0) * x, w / math.sqrt(math.pi)


def gpc_coeffs(gfun, p, m):
    z, w = gh_nodes(m)
    v = HE.hermevander(z, p)
    f = np.array([math.sqrt(float(math.factorial(n))) for n in range(p + 1)])
    psi = v / f
    gz = np.asarray(gfun(z), dtype=float)
    return (w[:, None] * gz[:, None] * psi).sum(axis=0)


def bs_call(sig):
    d1 = (math.log(S0 / K) + (R + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    d2 = d1 - sig * math.sqrt(T)
    return S0 * norm.cdf(d1) - K * math.exp(-R * T) * norm.cdf(d2)


def implied_vol(target):
    lo, hi = 1e-4, 3.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if bs_call(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def t_price(nu):
    scale = math.sqrt((nu - 2.0) / nu)

    def integrand(w):
        return float(call_from_z(scale * w)) * tdist.pdf(w, nu)

    val, _ = quad(integrand, -60.0, 60.0, limit=600)
    return DISCOUNT * val


def main():
    res = {}
    pmax, mgh = 16, 240

    # Experiment 1: Hermite coefficient decay (smooth vs kinked payoff)
    c_smooth = gpc_coeffs(lambda z: np.exp(A * np.asarray(z)), pmax, mgh)
    c_call = gpc_coeffs(call_from_z, pmax, mgh)
    ns = np.arange(pmax + 1)
    c_analytic = np.exp(0.5 * A * A) * np.power(A, ns) / np.array(
        [math.sqrt(float(math.factorial(n))) for n in ns]
    )
    res["coeff_smooth_n0"] = float(c_smooth[0])
    res["coeff_smooth_n15"] = float(c_smooth[15])
    res["coeff_call_n1"] = float(c_call[1])
    res["coeff_call_n15"] = float(c_call[15])
    res["smooth_gh_max_abs_err"] = float(np.max(np.abs(c_smooth - c_analytic)))

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(ns, np.log10(np.abs(c_smooth)), "o-", color="#c0392b", label="smooth exp(aZ)")
    ax.plot(ns, np.log10(np.abs(c_call)), "s-", color="#2980b9", label="kinked call")
    ax.set_xlabel("Hermite order n")
    ax.set_ylabel("log10 |c_n|")
    ax.set_title("gPC coefficient decay: spectral vs algebraic")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig1_coefficient_decay.png"), dpi=130)
    plt.close(fig)

    # Experiment 2: Parseval tail (L2 reconstruction error) vs truncation order
    tail_smooth = []
    tail_call = []
    ps = np.arange(0, 13)
    for p in ps:
        tail_smooth.append(math.sqrt(float(np.sum(c_smooth[p + 1:] ** 2))))
        tail_call.append(math.sqrt(float(np.sum(c_call[p + 1:] ** 2))))
    res["tail_l2_p1_smooth"] = tail_smooth[1]
    res["tail_l2_p8_smooth"] = tail_smooth[8]
    res["tail_l2_p1_call"] = tail_call[1]
    res["tail_l2_p8_call"] = tail_call[8]
    res["price_gpc"] = float(DISCOUNT * c_call[0])
    res["price_bs"] = float(bs_call(SIG))
    res["price_gpc_bs_abs_err"] = abs(float(DISCOUNT * c_call[0]) - float(bs_call(SIG)))

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.semilogy(ps, tail_smooth, "o-", color="#c0392b", label="smooth (spectral)")
    ax.semilogy(ps, tail_call, "s-", color="#2980b9", label="call (algebraic)")
    ax.set_xlabel("truncation order p")
    ax.set_ylabel("L2 tail sqrt(sum_{n>p} c_n^2)")
    ax.set_title("Reconstruction error by truncation order")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig2_truncation_error.png"), dpi=130)
    plt.close(fig)

    # Experiment 3: distribution mismatch - Gaussian gPC vs true t-innovations
    nus = [3, 4, 5, 7, 10, 30]
    p_gauss = float(bs_call(SIG))
    p_ts = [t_price(nu) for nu in nus]
    iv_ts = [implied_vol(p) for p in p_ts]
    res["price_gaussian"] = p_gauss
    res["price_t_nu5"] = float(p_ts[2])
    res["bias_nu5"] = float(p_gauss - p_ts[2])
    res["iv_bias_nu5_bp"] = float((SIG - iv_ts[2]) * 10000.0)
    res["bias_nu30"] = float(p_gauss - p_ts[5])

    fig, ax1 = plt.subplots(figsize=(7.2, 4.4))
    ax1.plot(nus, p_ts, "s-", color="#2980b9", label="true t-innovation price")
    ax1.axhline(p_gauss, color="#c0392b", ls="--", label="Gaussian gPC price")
    ax1.set_xlabel("Student-t degrees of freedom nu")
    ax1.set_ylabel("option price")
    ax1.set_title("Distribution mismatch: Gaussian gPC under fat tails")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig3_fat_tail_mismatch.png"), dpi=130)
    plt.close(fig)

    # Experiment 4: Sobol first-order index (single input) vs log-return scale a
    av = [0.05, 0.1, 0.2, 0.4, 0.8]
    s1_smooth, s1_call = [], []
    for aa in av:
        cs = gpc_coeffs(lambda z: np.exp(aa * np.asarray(z)), 20, 300)
        cc = gpc_coeffs(lambda z: np.maximum(S0 * np.exp(MU + aa * np.asarray(z)) - K, 0.0), 20, 300)
        s1_smooth.append(float(cs[1] ** 2 / np.sum(cs[1:] ** 2)))
        s1_call.append(float(cc[1] ** 2 / np.sum(cc[1:] ** 2)))
    res["sobol_smooth_a02"] = s1_smooth[2]
    res["sobol_call_a02"] = s1_call[2]
    res["sobol_call_a08"] = s1_call[4]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(av, s1_smooth, "o-", color="#c0392b", label="smooth exp(aZ)")
    ax.plot(av, s1_call, "s-", color="#2980b9", label="kinked call")
    ax.set_xlabel("log-return scale a = sigma*sqrt(T)")
    ax.set_ylabel("Sobol first-order index S1")
    ax.set_title("Variance share on the linear chaos mode")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig4_sobol_index.png"), dpi=130)
    plt.close(fig)

    # Experiment 5: payoff reconstruction near the kink (Gibbs-like oscillation)
    zgrid = np.linspace(-2.0, 2.0, 500)
    true_pay = call_from_z(zgrid) * DISCOUNT
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(zgrid, true_pay, color="black", lw=2.0, label="true discounted call")
    colors = ["#27ae60", "#f39c12", "#8e44ad"]
    zk = (math.log(K / S0) - MU) / A
    for j, p in enumerate([1, 3, 8]):
        v = HE.hermevander(zgrid, p)
        f = np.array([math.sqrt(float(math.factorial(n))) for n in range(p + 1)])
        recon = (v / f) @ c_call[: p + 1] * DISCOUNT
        ax.plot(zgrid, recon, color=colors[j], ls="--", label="reconstruct p=%d" % p)
    ax.axvline(zk, color="grey", ls=":", label="kink z*")
    ax.set_xlabel("standard normal shock z")
    ax.set_ylabel("discounted payoff")
    ax.set_title("Payoff reconstruction near the kink")
    ax.set_ylim(-0.05 * S0, 0.45 * S0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig5_payoff_reconstruction.png"), dpi=130)
    plt.close(fig)

    with open(os.path.join(IMG, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

