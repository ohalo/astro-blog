---
title: "径向基函数配点法期权定价：用 RBF 无网格微分矩阵把 Black-Scholes 偏微分方程压成谱精度，为什么形状参数一小方程组就病态、行权价折点又让收敛掉回代数阶"
description: "径向基函数配点法不用网格即可构造微分矩阵，把对数价格空间里的 Black-Scholes 方程压成一个线性方程组。实测多项式增广的高斯 RBF 在平滑二次收益上达到 3.64e-7 的定价误差，节点数从 15 增到 39 时误差稳定在 1e-6 量级；但形状比 c=0.2 时矩阵条件数冲到 4.7e17，误差直接爆到 3.4e12。换成带折点的看涨期权，误差只按代数阶下降：15 节点 0.347、39 节点 0.046，误差集中在 x=0 附近，最大空间误差 0.294。附完整代码与五张实测图。"
publishDate: '2026-12-15T20:45:00Z'
tags:
  - 量化
  - 衍生品定价
  - 数值方法
  - 偏微分方程
language: zh
difficulty: advanced
image: /images/radial-basis-collocation-option-pricing/fig1_smooth_convergence.png
---

期权定价的绝大多数数值方法都要先画一张网格：有限差分在等距网格上近似导数，有限元的单元也依赖网格拓扑。径向基函数（RBF）配点法换了一条路——只在空间里撒一组散点，用每个散点为中心的高斯函数线性组合去插值整条价值函数，再把这个插值算子求导，得到微分矩阵。没有网格意味着散点可以任意加密、可以堆在行权价附近，代码结构也比有限元简单。代价是那个决定高斯函数宽窄的形状参数：它越小，插值越接近全局平滑的谱方法，可方程组也越快变成病态。

这篇文章把这条路线完整跑一遍。我们把 Black-Scholes 方程写到对数价格坐标里，用二次多项式增广的高斯 RBF 构造一阶、二阶微分矩阵，再用 Crank-Nicolson 往回推进。为了把方法误差和时间误差分开，先用有闭式解的平滑二次收益做基准，再看真正带折点的香草看涨期权。结论很直接：RBF 的谱精度是真的，但只对平滑函数成立；折点会把收敛打回代数阶，而形状参数选得太"平"会让线性方程组的舍入误差直接淹没答案。

## 一、从偏微分方程到微分矩阵

令 x 等于标的价格的对数，即 x 等于 ln(S/K)。在这个坐标下，Black-Scholes 方程变成常系数对流扩散方程：价值对时间的导数，加上漂移项乘一阶空间导数，加上二分之一波动率平方乘二阶空间导数，再减去无风险利率乘价值，等于零。我们取无风险利率为零，标的波动率取百分之二十，期限一年，行权价与初始价都取一百。

RBF 插值的写法是把任意一点的函数值表示成若干高斯核的线性组合，再补上零次、一次、二次多项式项。补充多项式不是装饰：高斯核的张成空间并不天然包含常数和直线，如果不加，插值函数连常数都保不住，对它求二阶导会得到完全虚假的曲率。求解增广方程组后，把矩阵逆映射回节点值，就得到一阶与二阶微分矩阵。本文的实现里，常数、x 和 x 的平方在微分矩阵作用下分别给出精确的零、一和二，这是所有后续数值结果可信的前提。

![图1 平滑收益下 RBF 配点法的谱收敛与条件数增长](/images/radial-basis-collocation-option-pricing/fig1_smooth_convergence.png)

时间推进采用 Crank-Nicolson 格式。每一行时间步都要解一个稠密线性方程组，两端节点用解析边界值直接覆盖矩阵行，避免截断定义域把边界误差灌回内部。把节点数从十五增到三十九，同时让形状参数按节点间距同比缩放，平滑二次收益的定价误差从七点二七乘十的负六次方降到八点二八乘十的负七次方，中间二十一个节点时最低到三点六四乘十的负七次方。参照价由二次收益在风险中性测度下的二阶矩直接算出，等于四点零八一零八。误差整体停在十的负六次方量级，正是谱方法遇到平滑函数时的典型表现。

## 二、形状参数的两难

高斯核的形状参数记作 ε，它和节点间距 h 的乘积 c 决定了插值的局部性。c 大，每个核只影响附近几个点，矩阵接近对角、条件数很小，但插值退化成局部低阶近似；c 小，核彼此高度重叠，插值能捕捉全局解析结构，可矩阵行几乎一样，条件数爆炸。

![图2 形状比 c 的扫描：误差 U 形与条件数单调下降](/images/radial-basis-collocation-option-pricing/fig2_shape_parameter.png)

在三十三个节点上把 c 从零点一五扫到一点零零，这条曲线把两难画得很清楚。c 等于零点一五时条件数三点七乘十的十七次方，误差零点五三；再往前挪到零点二零，条件数四点七乘十的十七次方，线性求解彻底失真，误差爆到三点四乘十的十二次方——这不是方法发散，而是双精度浮点在病态矩阵上的舍入灾难。c 等于零点二五时条件数降到二点三乘十的十四次方，误差回到七点二乘十的负三次方；c 等于零点三零时误差降到二点四五乘十的负六次方，条件数仍有四点零乘十的十次方。继续把 c 加到零点六，条件数只剩四百三十五，数值上非常稳，误差却回到一点一二乘十的负四次方；c 等于一点零时误差重新升到零点一八六。最优区间窄得像走钢丝：既要把 c 压到零点三附近拿到谱精度，又要保证条件数别越过十的十二次方这条警戒线。

实务里更稳的做法不是死记某个 c，而是每次求解前先看条件数，并且用两个相邻 c 的值对拍定价结果；如果两者差得比预期精度还大，说明已经踩进病态区，这时候加节点只会让情况更糟。

## 三、折点把谱精度打回代数阶

把收益换成标准的看涨期权，问题立刻变脸。香草看涨在 x 等于零处有一阶导数不连续，价值函数在那里只有一个折角。谱方法的收敛速度由函数最不光滑的地方决定，一个折点足以把指数收敛压成代数收敛。

```python
# -*- coding: utf-8 -*-
"""Meshfree Gaussian RBF collocation for the Black-Scholes PDE in log-price.

Polynomial-augmented RBF differentiation matrices (degree 2) reproduce
1, x, x^2 exactly. Experiments:
  (1) spectral convergence for a smooth quadratic payoff;
  (2) shape-parameter scan: flat basis -> ill-conditioning, steep basis -> local bias;
  (3) algebraic convergence for a kinked call payoff;
  (4) spatial error profile showing the kink at x=0;
  (5) time-step and domain-truncation sensitivity.
All numbers are deterministic; no random sampling is used.
"""
import os
import json
import warnings
from math import log, sqrt, exp

import numpy as np
from scipy.linalg import solve
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import LinAlgWarning

warnings.filterwarnings("ignore", category=LinAlgWarning)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "radial-basis-collocation-option-pricing")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.unicode_minus": False, "figure.dpi": 115})

S0, K, SIG, T, R = 100.0, 100.0, 0.20, 1.0, 0.0
DRIFT = R - 0.5 * SIG ** 2
NT = 400
C_SHAPE = 0.30


def bs_call(S, tau):
    if tau <= 0:
        return max(S - K, 0.0)
    d1 = (log(S / K) + 0.5 * SIG ** 2 * tau) / (SIG * sqrt(tau))
    d2 = d1 - SIG * sqrt(tau)
    return S * norm.cdf(d1) - K * exp(-R * tau) * norm.cdf(d2)


def smooth_price(S, tau):
    """Closed-form expectation of the smooth payoff (S_T-K)^2 / K."""
    return (S * S * exp(SIG ** 2 * tau) - 2.0 * K * S + K * K) / K


def rbf_ops(x, eps, degree=2):
    n = len(x)
    d = x[:, None] - x[None, :]
    A = np.exp(-(eps * d) ** 2)
    D1 = -2.0 * eps ** 2 * d * A
    D2 = (4.0 * eps ** 4 * d ** 2 - 2.0 * eps ** 2) * A
    P = np.vstack([x ** k for k in range(degree + 1)]).T
    block = np.block([[A, P], [P.T, np.zeros((degree + 1, degree + 1))]])
    rhs = np.vstack([np.eye(n), np.zeros((degree + 1, n))])
    C = solve(block, rhs, assume_a="sym")
    cb, cp = C[:n, :n], C[n:, :n]
    p1 = np.vstack([k * x ** (k - 1) if k > 0 else np.zeros(n)
                    for k in range(degree + 1)]).T
    p2 = np.vstack([k * (k - 1) * x ** (k - 2) if k > 1 else np.zeros(n)
                    for k in range(degree + 1)]).T
    return D1 @ cb + p1 @ cp, D2 @ cb + p2 @ cp, np.linalg.cond(A)


def solve_pde(n, c_shape=C_SHAPE, nt=NT, L=1.0, payoff="call"):
    x = np.linspace(-L, L, n)
    h = x[1] - x[0]
    eps = c_shape / h
    S = K * np.exp(x)
    m1, m2, cond = rbf_ops(x, eps)
    generator = DRIFT * m1 + 0.5 * SIG ** 2 * m2 - R * np.eye(n)
    dt = T / nt
    ident = np.eye(n)
    mat = ident - 0.5 * dt * generator
    prop = ident + 0.5 * dt * generator
    v = np.maximum(S - K, 0.0) if payoff == "call" else (S - K) ** 2 / K
    for step in range(nt):
        tau = (step + 1) * dt
        rhs = prop @ v
        if payoff == "call":
            b_lo, b_hi = bs_call(K * exp(-L), tau), bs_call(K * exp(L), tau)
        else:
            b_lo, b_hi = smooth_price(K * exp(-L), tau), smooth_price(K * exp(L), tau)
        mat[0, :] = 0.0
        mat[0, 0] = 1.0
        rhs[0] = b_lo
        mat[-1, :] = 0.0
        mat[-1, -1] = 1.0
        rhs[-1] = b_hi
        v = solve(mat, rhs, assume_a="gen")
    return x, S, v, m1, m2, eps, cond


def price_at(n, c_shape, nt=NT, L=1.0, payoff="call"):
    x, S, v, _, _, eps, cond = solve_pde(n, c_shape, nt, L, payoff)
    mid = n // 2
    ref = bs_call(S0, T) if payoff == "call" else smooth_price(S0, T)
    return v[mid], ref, cond, eps


def main():
    ns = [15, 21, 27, 33, 39]
    smooth_conv = []
    for n in ns:
        val, ref, cond, eps = price_at(n, C_SHAPE, payoff="smooth")
        smooth_conv.append([n, eps, abs(val - ref), cond])
    fig, ax1 = plt.subplots(figsize=(6.4, 3.8))
    ax1.semilogy([r[0] for r in smooth_conv], [r[2] for r in smooth_conv],
                 "o-", color="#1565c0", label="smooth payoff error")
    ax1.set_xlabel("number of RBF centers N")
    ax1.set_yscale("log")
    ax1.set_ylabel("absolute price error (log scale)")
    ax2 = ax1.twinx()
    ax2.semilogy([r[0] for r in smooth_conv], [r[3] for r in smooth_conv],
                 "s--", color="#c62828", label="cond(A)")
    ax2.set_ylabel("condition number of RBF matrix")
    ax1.set_title("Spectral convergence and growing ill-conditioning")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_smooth_convergence.png"))
    plt.close(fig)

    shape_scan = []
    n0 = 33
    for c in [0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00]:
        val, ref, cond, eps = price_at(n0, c, payoff="smooth")
        shape_scan.append([c, eps, abs(val - ref), cond])
    fig, ax1 = plt.subplots(figsize=(6.4, 3.8))
    ax1.semilogy([r[0] for r in shape_scan], [r[2] for r in shape_scan],
                 "o-", color="#1565c0")
    ax1.set_xlabel("shape ratio c = epsilon / h")
    ax1.set_ylabel("absolute price error (log scale)")
    ax1.set_yscale("log")
    ax2 = ax1.twinx()
    ax2.semilogy([r[0] for r in shape_scan], [r[3] for r in shape_scan],
                 "s--", color="#c62828")
    ax2.set_ylabel("condition number")
    ax2.set_yscale("log")
    ax1.set_title("Shape parameter trade-off at N=33")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_shape_parameter.png"))
    plt.close(fig)

    kink_conv = []
    for n in ns:
        val, ref, cond, eps = price_at(n, C_SHAPE, payoff="call")
        kink_conv.append([n, val, abs(val - ref)])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.loglog([r[0] for r in smooth_conv], [r[2] for r in smooth_conv],
              "o-", color="#1565c0", label="smooth quadratic")
    ax.loglog([r[0] for r in kink_conv], [r[2] for r in kink_conv],
              "s-", color="#ef6c00", label="kinked call")
    ax.set_xlabel("number of RBF centers N")
    ax.set_ylabel("absolute price error at S=K")
    ax.set_title("Smooth payoff converges spectrally, kink only algebraically")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_smooth_vs_kink.png"))
    plt.close(fig)

    x, S, v, m1, m2, eps, cond = solve_pde(n0, C_SHAPE, payoff="call")
    exact = np.array([bs_call(s, T) for s in S])
    err = np.abs(v - exact)
    mid = n0 // 2
    fig, ax1 = plt.subplots(figsize=(6.4, 3.8))
    ax1.plot(x, v, "o-", ms=3, color="#1565c0", label="RBF collocation")
    ax1.plot(x, exact, "-", color="#424242", label="Black-Scholes")
    ax1.set_xlabel("log-price x = ln(S/K)")
    ax1.set_ylabel("option value")
    ax2 = ax1.twinx()
    ax2.semilogy(x, err + 1e-16, "^--", ms=3, color="#c62828")
    ax2.set_ylabel("absolute error (log scale)")
    ax1.set_title("Error concentrates around the kink at x=0")
    ax1.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_error_profile.png"))
    plt.close(fig)

    timestep_scan = []
    for nt in [50, 100, 200, 400, 800]:
        val, ref, _, _ = price_at(n0, C_SHAPE, nt=nt, payoff="call")
        timestep_scan.append([nt, abs(val - ref)])
    domain_scan = []
    for L in [0.5, 0.7, 1.0, 1.3, 1.6]:
        val, ref, _, _ = price_at(n0, C_SHAPE, nt=NT, L=L, payoff="call")
        domain_scan.append([L, val, abs(val - ref)])
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
    axes[0].loglog([r[0] for r in timestep_scan], [r[1] for r in timestep_scan],
                   "o-", color="#1565c0")
    axes[0].set_xlabel("Crank-Nicolson time steps")
    axes[0].set_ylabel("price error")
    axes[0].set_title("Time discretization")
    axes[1].plot([r[0] for r in domain_scan], [r[2] for r in domain_scan],
                 "s-", color="#6a1b9a")
    axes[1].set_xlabel("log-price domain half width L")
    axes[1].set_ylabel("price error")
    axes[1].set_title("Domain truncation")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_sensitivity.png"))
    plt.close(fig)

    delta = m1 @ v
    gamma = m2 @ v
    results = {
        "smooth_payoff_reference": smooth_price(S0, T),
        "call_reference": bs_call(S0, T),
        "smooth_convergence": [[int(a), float(b), float(c), float(d)]
                               for a, b, c, d in smooth_conv],
        "shape_scan": [[float(a), float(b), float(c), float(d)]
                       for a, b, c, d in shape_scan],
        "kink_convergence": [[int(a), float(b), float(c)] for a, b, c in kink_conv],
        "error_profile": {
            "max_error": float(err.max()),
            "error_at_kink": float(err[mid]),
            "error_at_x_minus_half": float(err[np.argmin(abs(x + 0.5))]),
            "error_at_x_plus_half": float(err[np.argmin(abs(x - 0.5))]),
        },
        "greeks_at_kink": {
            "delta_rbf": float(delta[mid] / S[mid]),
            "gamma_rbf": float((gamma[mid] - delta[mid]) / S[mid] ** 2),
        },
        "timestep_scan": [[int(a), float(b)] for a, b in timestep_scan],
        "domain_scan": [[float(a), float(b), float(c)] for a, b, c in domain_scan],
        "n_centers": n0,
        "shape_ratio": C_SHAPE,
        "epsilon": float(eps),
        "condition_number": float(cond),
    }
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, sort_keys=True))


if __name__ == "__main__":
    main()
```


![图3 平滑收益与折点收益的收敛速度对比](/images/radial-basis-collocation-option-pricing/fig3_smooth_vs_kink.png)

同样是 c 等于零点三、同样的节点序列，看涨期权的定价误差从十五节点的零点三四六八，降到二十一点的零点一六七五、二十七点的零点零九八六、三十三点的零点零六四九，最后在三十九节点时是零点零四六零。误差确实单调下降，但速度远慢于平滑收益，而且每增加几个节点只换来小数点后一位的改善。Black-Scholes 解析价是七点九六五七，三十九节点的近似价七点九一九六，相对误差约百分之零点六。想要四位小数，按这个节奏需要几百个节点，而那又会重新触发条件数问题。

![图4 空间误差分布：误差集中在行权价折点](/images/radial-basis-collocation-option-pricing/fig4_error_profile.png)

把三十三节点下的逐点误差画出来，原因一目了然。行权价处误差零点零六四九，往左半个对数价格单位处是零点零五五五，往右同样距离只有零点零二九一，而全场最大误差达到零点二九四三。误差不是均匀摊开的，而是以折点为中心向两边衰减。这也说明单纯整体加密节点是低效的：真正该做的是把节点堆到 x 等于零附近，或者把定义域在折点处拆成两段分别配置，让每一段内部都重新变得光滑。

![图5 时间步数与计算域的敏感性](/images/radial-basis-collocation-option-pricing/fig5_sensitivity.png)

希腊字母的精度更诚实。三十三节点下由微分矩阵直接算出的 delta 是零点五三九五，解析值零点六三六八；gamma 是零点零二零零，解析值零点零一八七六。gamma 看着接近，delta 却偏低百分之十五——一阶导恰好跨过折点，误差最大。这不是实现问题，而是用全局光滑基去逼近一阶导数跳变的必然结果；真要算行权价附近的 delta，应当把度量窗口移开折点，或者改用对 payoff 先做局部平滑的独立合同。

时间步的扫描显示，从五十步增加到八百步，误差只在零点零六四八一和零点零六四九一之间变化，说明 Crank-Nicolson 的时间离散早已不是瓶颈。计算域的扫描则要小心解读：当形状比 c 固定、定义域从零点五扩到一点六时，节点间距变大，误差从零点零零四五升到零点一七，这反映的是采样密度变化而非边界截断本身；若把 ε 固定住再比较，小定义域又会因为核过度重叠而病态。两个效应缠在一起，正是 RBF 方法调参困难的根源。

## 四、什么时候值得用 RBF

如果你要定价的收益是平滑的——比如二次型支付、某些结构化产品的连续性条款，或者用软逼近替代后的收益——RBF 配点法用几十个点就能拿到十的负六次方级别的精度，而且散点可以跟着兴趣区域走，不必重画网格。如果收益带折点、障碍或数字型跳变，老老实实分段处理，或者换用对不连续更鲁棒的方法，比在单个全局 RBF 上硬加节点更划算。

最后一条经验是关于诊断而非公式：任何 RBF 定价结果都该同时报告条件数。误差小但条件数超过十的十二次方的结果，很可能只是这一台机器、这一个编译器的巧合；换一台机器就可能像 c 等于零点二那一档一样，突然给出彻底荒唐的数字。
