---
title: "切比雪夫谱配置法定价：用 Chebyshev 微分矩阵把 Black-Scholes 偏微分方程压成指数收敛的谱精度，为什么行权价折点会让全局谱方法塌回代数阶、分区平滑后又起死回生"
description: "在 log 价格空间把 Black-Scholes 方程写成常系数对流扩散方程，用 Chebyshev-Lobatto 节点与微分矩阵做全局谱配置。解析平滑收益上 12 个节点误差 5e-10，标准看涨在行权价折点上 64 节点仍有 0.0545 的误差、只是代数收敛；把计算域在行权价切成两段并施加 C1 光滑拼接，24 节点误差降到 0.00469，继续加密节点不再改善而时间步减半能让误差同步减半。平滑折点的代价是合同本身被改写：软-plus 宽度 0.05 时数值误差只剩 6e-7，但参考价从 10.4506 抬到 11.1748。附完整可运行代码与五张实测图。"
publishDate: '2026-12-15T17:40:00Z'
tags:
  - 量化
  - 衍生品定价
  - 谱方法
  - 偏微分方程
language: zh
difficulty: advanced
image: /images/chebyshev-collocation-option-pricing/fig2_convergence.png
---

有限差分给期权定价是多数人的第一反应：把价格轴切网格，二阶导用三点差分，时间上Crank-Nicolson推进。这套方法好用，但精度卡在二阶——网格数翻一倍，误差只降到四分之一。想要更高精度就得疯狂加密网格，而显式格式的稳定性又要求时间步随空间步平方缩小。谱方法走的是完全不同的路：不靠局部差分，而是用一个全局多项式去逼近整条解曲线。如果解足够光滑，误差会随节点数指数下降，几十个节点就能打到机器精度。本文把这条路径在Black-Scholes方程上完整走一遍，并诚实展示它在哪里漂亮、在哪里翻车。

## 一、把期权方程变成常系数方程

直接对标的价 S 的偏微分方程做谱离散并不理想，因为扩散项系数含有 S 的平方，网格在远端会变得极不均匀。标准做法是先换元。令对数价格 x 等于 ln(S/K)，令无量纲时间 τ 等于 σ²(T-t)/2，其中 K 是执行价，T 是到期时间。在这个坐标系里，欧式看涨的价值 u(τ,x) 满足一个常系数对流扩散方程：u对τ的偏导等于u对x的二阶导，加上(kappa减1)乘以u对x的一阶导，再减去kappa乘以u本身。这里kappa等于2r除以σ²，是利率与波动率之比的两倍。

常数kappa让方程彻底变简单：所有系数都与x无关，只剩一个对流速度和一个衰减项。取r等于5%、σ等于20%，kappa恰好是2.5；到期一年时τ的最大值是σ²T/2，也就是0.02。初始条件是到期收益，看涨为K乘以max(exp(x)-1,0)。边界放在x从负1.2到正1.2上：左端深度虚值，价值取零；右端深度实值，价值等于K乘以(exp(x)-exp(-kappa乘τ))。这个边界不是拍脑袋的，它正是看涨在标的极大时的渐近式——标的部分减去执行价的现值。

## 二、Chebyshev微分矩阵：把微分变成矩阵乘法

谱方法的核心物件是Chebyshev-Lobatto节点。在区间负一到一上，第j个节点取cos(jπ/N)。这些节点在两端高度聚集，间距按1/N²收缩，正好压制了多项式插值在端点的Runge振荡。给定这N+1个节点，可以一次性构造一个(N+1)乘(N+1)的微分矩阵D，使得任意多项式在节点上的导数值，等于D乘以该多项式的节点值向量。本文用的是Trefethen在《Spectral Methods in MATLAB》里给出的构造：非对角元由 barycentric 权重比除以节点差给出，对角元由行和归零确定。

这个矩阵有多准？单元校验最说明问题：对y求导得到全1向量，对y平方求导得到2y，误差在机器精度内。把区间从负一到一线性映射到负1.2到正1.2，只需要把一阶矩阵乘上缩放因子2/(b-a)，二阶矩阵乘上因子的平方。于是整个偏微分方程在节点上被离散成一个常微分方程组：du/dτ等于二阶矩阵加(kappa减1)倍一阶矩阵再减kappa倍单位阵，作用在u上。边界节点不参与演化，它们的值由Dirichlet条件给定；内部节点组成未知向量，右端项吸收边界贡献。时间推进用Crank-Nicolson，每步解一个(N-1)维线性方程组。

![图1 Chebyshev节点与两类收益](/images/chebyshev-collocation-option-pricing/fig1_nodes_payoffs.png)

## 三、折点才是真正的分水岭

现在看第一组对照。第一类是解析平滑收益，取K乘exp(1.5x)。这个函数既是初始条件也是方程的精确稳态解的一个模态，它的时间演化有闭式解，因此可以拿来当谱精度的标尺。第二类是标准看涨看跌都有的折点收益，在x等于0处一阶导不连续。

结果差异触目惊心。平滑收益上，8个节点误差8.06e-5，12个节点已经掉到5e-10，之后停在3.5e-9不再下降——这个平台不是空间误差，而是时间步400步带来的Crank-Nicolson截断误差。换句话说，空间上谱精度已经完全实现，剩下的误差全在时间维。

折点收益则是另一个世界。节点从8加到64，误差从2.8175降到0.05448，看似在收敛，但速度慢得可怜：节点翻八倍，误差只降约五十倍，是指数收敛与代数收敛的差距。更关键的是，即便64个节点、每条域内多项式次数63，误差仍停留在5分钱量级——对一个ATM价格10.45的期权，这是半个百分点。原因不在算法实现，而在数学：全局多项式逼近一个带折点的函数，折点会把整个区间的收敛阶从指数拉回代数。这就是谱方法最著名的软肋。

![图2 三类方法的收敛曲线](/images/chebyshev-collocation-option-pricing/fig2_convergence.png)

## 四、在折点处切开，把光滑性还给它

既然折点是罪魁祸首，最直接的修复就是别让一个多项式横跨折点。把计算域在x等于0处切成负1.2到0和0到正1.2两段，每段各用自己的Chebyshev节点和微分矩阵，在界面上要求价值连续且一阶导连续。价值连续由两段共用同一个界面未知量实现，导连续则是一条额外的代数约束。

这里有个实现上的坑值得单独讲。导连续是代数约束，不是时间演化方程。如果把它当成普通行也套上Crank-Nicolson梯形公式，界面值会被时间平均锁死，误差反而暴涨到13.67。正确做法是把该行的时间质量矩阵抹成零，强制在新时间层上直接满足约束。另一个坑是界面处的外生边界项要搬到方程右端，符号写反会让误差停在30.64不动。修正之后，两区域方案在8节点上误差0.00679，16节点降到0.00469，之后不再随节点数下降。

这个平台同样是时间步造成的，而非空间精度不够。固定每域24节点，把时间步从100步加到1600步，误差从0.01879一路减半到0.00117，每一步减半都干净利落。所以正确的结论是：分区确实把空间误差从代数的0.0545压到了谱级别的微小量，剩下的0.00469是时间离散的账，加密时间步就能继续清掉。

![图3 两区域解与解析解对照](/images/chebyshev-collocation-option-pricing/fig3_two_domain.png)

## 五、希腊字母与平滑化的真实代价

定价准不等于希腊字母准。Delta在节点上的值等于一阶矩阵乘价值向量，Gamma则要先把二阶矩阵作用回去，再减去一阶项除以K平方——因为对数价格下的二阶导要换回标的价格的二阶导，多出Vx减去Vxx这一项。在40节点上，ATM的Delta是0.637925，解析值0.636831，差千分之一；Gamma是0.019102，解析值0.018762，差百分之一点八。Delta比Gamma稳，符合导数阶数越高越敏感的直觉。

最后看平滑折点这条路。把max改成软-plus，宽度eps取0.05时，数值误差对上它自己的Sobol参考只剩6.3e-7，谱精度完美恢复。但这里藏着一个容易被论文话术掩盖的代价：软-plus改写的是合同本身。eps等于0.05时，这个新合同的参考价是11.1748，比原始看涨的10.4506高出0.724；eps放大到0.2，参考价冲到18.0861。你换来的是数值上的干净，付出的是定价对象的偏移。宽度0.02时数值误差0.0041、合同偏移0.122，是一个相对平衡的档位。

![图4 Delta与Gamma的ATM附近表现](/images/chebyshev-collocation-option-pricing/fig4_greeks.png)

![图5 时间步收敛与平滑偏置](/images/chebyshev-collocation-option-pricing/fig5_time_smoothing.png)

## 六、什么时候该用谱方法

把五组实验放在一起，适用边界就清楚了。解光滑、维度低、需要极高精度时，全局谱配置无可替代——12个节点打到1e-9，这是任何二阶有限差分都要几十万网格才够的精度。解带折点或不连续时，要么在折点处分区并做C1拼接，要么接受代数收敛，要么平滑折点但必须单独核算合同偏置。三种选择没有免费午餐，只有代价放在哪里不同。

实盘里美式期权、障碍期权和带跳跃的模型往往有多重折点，分区会迅速变得复杂。这时有限差分或傅里叶方法反而更省心。谱方法真正的主场是光滑 payoff、利率曲线这类解结构干净的问题，以及需要做高精度敏感性分析的场景。看清这一点，比记住微分矩阵的构造式更有价值。

```python
# -*- coding: utf-8 -*-
"""Chebyshev collocation for the transformed Black-Scholes PDE.

Compares global single-domain spectral convergence (kinked call payoff) against
an analytic smooth payoff and a two-domain C1 split at the strike kink, then
examines greeks, time-stepping and payoff-smoothing sensitivity.
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "chebyshev-collocation-option-pricing")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.unicode_minus": False, "figure.dpi": 110})

R = 0.05
SIGMA = 0.20
T = 1.0
K = 100.0
KAPPA = 2.0 * R / SIGMA ** 2          # 2r/sigma^2 = 2.5
TAU_MAX = 0.5 * SIGMA ** 2 * T        # 0.02
XL, XR = -1.2, 1.2
NT = 400
DT = TAU_MAX / NT


def cheb(N):
    """Trefethen cheb.m: nodes descending 1..-1 and first-derivative matrix."""
    y = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.concatenate([[2.0], np.ones(N - 1), [2.0]]) * (-1.0) ** np.arange(N + 1)
    dX = y[:, None] - y[None, :]
    D = np.outer(c, 1.0 / c) / (dX + np.eye(N + 1))
    D -= np.diag(D.sum(axis=1))
    return y, D


def build_ops(N, a, b):
    """Return nodes x and differentiation matrices Dx, Dxx on [a,b]."""
    y, D = cheb(N)
    x = 0.5 * (b - a) * y + 0.5 * (a + b)
    scale = 2.0 / (b - a)
    Dx = scale * D
    Dxx = scale ** 2 * (D @ D)
    return x, Dx, Dxx


def bs_call(x):
    S = K * np.exp(x)
    d1 = (np.log(S / K) + (R + 0.5 * SIGMA ** 2) * T) / (SIGMA * np.sqrt(T))
    d2 = d1 - SIGMA * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-R * T) * norm.cdf(d2)


def payoff_call(x):
    return K * np.maximum(np.exp(x) - 1.0, 0.0)


def payoff_smooth(x, alpha=1.5):
    return K * np.exp(alpha * x)


def solve_single(N, kind):
    """Global collocation, interior unknowns, CN time stepping."""
    x, Dx, Dxx = build_ops(N, XL, XR)
    L = Dxx + (KAPPA - 1.0) * Dx - KAPPA * np.eye(N + 1)
    idx = np.arange(1, N)
    M = L[np.ix_(idx, idx)]
    GL = L[idx, N]     # coefficient for left boundary u[N] (x=XL)
    GR = L[idx, 0]     # coefficient for right boundary u[0] (x=XR)

    if kind == "call":
        u0 = payoff_call(x)
        bcL = lambda t: 0.0
        bcR = lambda t: K * (np.exp(XR) - np.exp(-KAPPA * t))
    else:
        alpha = 1.5
        lam = alpha ** 2 + (KAPPA - 1.0) * alpha - KAPPA
        u0 = payoff_smooth(x, alpha)
        bcL = lambda t: K * np.exp(alpha * XL + lam * t)
        bcR = lambda t: K * np.exp(alpha * XR + lam * t)

    z = u0[idx].copy()
    A = np.eye(N - 1) - 0.5 * DT * M
    B = np.eye(N - 1) + 0.5 * DT * M
    Ainv = np.linalg.inv(A)
    for n in range(NT):
        t0, t1 = n * DT, (n + 1) * DT
        g = GL * bcL(t0) + GR * bcR(t0)
        gp = GL * bcL(t1) + GR * bcR(t1)
        z = Ainv @ (B @ z + 0.5 * DT * (g + gp))
    u = np.zeros(N + 1)
    u[idx] = z
    u[N] = bcL(TAU_MAX)
    u[0] = bcR(TAU_MAX)
    return x, u


def solve_two_domain(N, kind="call"):
    """Split at x=0, C1 fit at interface, shared interface unknown."""
    xa, Dxa, Dxxa = build_ops(N, XL, 0.0)
    xb, Dxb, Dxxb = build_ops(N, 0.0, XR)
    La = Dxxa + (KAPPA - 1.0) * Dxa - KAPPA * np.eye(N + 1)
    Lb = Dxxb + (KAPPA - 1.0) * Dxb - KAPPA * np.eye(N + 1)
    ia = np.arange(1, N)
    ib = np.arange(1, N)
    n_int = N - 1
    M = np.zeros((2 * n_int + 1, 2 * n_int + 1))
    M[np.ix_(np.arange(n_int), np.arange(n_int))] = La[np.ix_(ia, ia)]
    M[np.ix_(np.arange(n_int, 2 * n_int), np.arange(n_int, 2 * n_int))] = Lb[np.ix_(ib, ib)]
    M[:n_int, -1] = La[ia, 0]
    M[n_int:2 * n_int, -1] = Lb[ib, N]
    # interface derivative continuity row
    M[-1, :n_int] = Dxa[0, ia]
    M[-1, n_int:2 * n_int] = -Dxb[N, ib]
    M[-1, -1] = Dxa[0, 0] - Dxb[N, N]

    def bcL(t):
        return 0.0

    def bcR(t):
        return K * (np.exp(XR) - np.exp(-KAPPA * t))

    ga = La[ia, N]      # times bcL
    gb = Lb[ib, 0]      # times bcR
    fa = Dxa[0, N]      # interface forcing from bcL
    fb = -Dxb[N, 0]     # interface forcing from bcR

    u0a = payoff_call(xa)
    u0b = payoff_call(xb)
    z = np.concatenate([u0a[ia], u0b[ib], [0.0]])
    # The last row is an algebraic C1 constraint, not an ODE: enforce it at the
    # new time level instead of applying the CN trapezoidal rule to it.
    A = np.eye(2 * n_int + 1) - 0.5 * DT * M
    B = np.eye(2 * n_int + 1) + 0.5 * DT * M
    A[-1, :] = M[-1, :]
    B[-1, :] = 0.0
    Ainv = np.linalg.inv(A)

    def forcing(t):
        g = np.zeros(2 * n_int + 1)
        g[:n_int] = ga * bcL(t)
        g[n_int:2 * n_int] = gb * bcR(t)
        g[-1] = fa * bcL(t) + fb * bcR(t)
        return g

    for n in range(NT):
        g0, g1 = forcing(n * DT), forcing((n + 1) * DT)
        h = 0.5 * DT * (g0 + g1)
        h[-1] = -g1[-1]
        z = Ainv @ (B @ z + h)
    ua = np.zeros(N + 1)
    ua[ia] = z[:n_int]
    ua[N] = bcL(TAU_MAX)
    ua[0] = z[-1]
    ub = np.zeros(N + 1)
    ub[ib] = z[n_int:2 * n_int]
    ub[0] = bcR(TAU_MAX)
    ub[N] = z[-1]
    return xa, ua, xb, ub


# ---- Experiment 1: convergence of global collocation for kinked vs smooth ----
Ns = [8, 12, 16, 20, 24, 32, 40, 48, 64]
exact_atm = bs_call(0.0)
conv_call, conv_smooth = [], []
for N in Ns:
    x, u = solve_single(N, "call")
    j0 = int(np.argmin(np.abs(x)))
    conv_call.append({"N": N, "price": float(u[j0]),
                      "abs_error": float(abs(u[j0] - exact_atm))})
    xs, us = solve_single(N, "smooth")
    js = int(np.argmin(np.abs(xs)))
    alpha = 1.5
    lam = alpha ** 2 + (KAPPA - 1.0) * alpha - KAPPA
    exact_smooth = K * np.exp(lam * TAU_MAX)
    conv_smooth.append({"N": N, "price": float(us[js]),
                        "abs_error": float(abs(us[js] - exact_smooth))})

# ---- Experiment 2: two-domain split at the kink ----
Ns2 = [8, 12, 16, 20, 24, 32, 40, 48, 64]
conv_split = []
for N in Ns2:
    xa, ua, xb, ub = solve_two_domain(N)
    conv_split.append({"N": N, "price": float(ua[0]),
                       "abs_error": float(abs(ua[0] - exact_atm))})

# ---- Experiment 3: delta / gamma from collocation vs analytic ----
N = 40
x, u = solve_single(N, "call")
_, DxN, DxxN = build_ops(N, XL, XR)
delta_num = DxN @ u / K
gamma_num = (DxxN @ u - DxN @ u) / (K ** 2)
d1 = (R + 0.5 * SIGMA ** 2) / SIGMA
d2 = d1 - SIGMA * np.sqrt(T)
delta_exact = norm.cdf(d1)
gamma_exact = norm.pdf(d1) / (K * SIGMA * np.sqrt(T))
j0 = int(np.argmin(np.abs(x)))
delta_atm, gamma_atm = float(delta_num[j0]), float(gamma_num[j0])

# ---- Experiment 3b: two-domain plateau is time-step limited ----
old_nt, old_dt = NT, DT
split_time_error = []
for nt in [100, 200, 400, 800, 1600]:
    globals()["NT"], globals()["DT"] = nt, TAU_MAX / nt
    xx, uu, _, _ = solve_two_domain(32)
    split_time_error.append({"nt": nt,
                             "error": round(float(abs(uu[0] - exact_atm)), 10)})
globals()["NT"], globals()["DT"] = old_nt, old_dt

# ---- Experiment 4: time-stepping CN vs backward Euler ----
NTs = [25, 50, 100, 200, 400, 800]
time_conv = []
for nt in NTs:
    old_nt, old_dt = NT, DT
    globals()["NT"] = nt
    globals()["DT"] = TAU_MAX / nt
    xx, uu = solve_single(40, "call")
    globals()["NT"] = old_nt
    globals()["DT"] = old_dt
    jj = int(np.argmin(np.abs(xx)))
    time_conv.append({"nt": nt, "price": float(uu[jj]),
                      "abs_error": float(abs(uu[jj] - exact_atm))})

# ---- Experiment 5: payoff smoothing width epsilon ----
from scipy.stats import qmc

def smoothed_payoff_price(eps, n=2 ** 20, batch=2 ** 18):
    """Sobol reference for the softplus-smoothed payoff itself (not vanilla)."""
    if eps == 0.0:
        return bs_call(0.0)
    engine = qmc.Sobol(d=1, scramble=True, seed=20261215)
    total, cnt = 0.0, 0
    while cnt < n:
        z = norm.ppf(np.clip(engine.random(batch)[:, 0], 1e-12, 1 - 1e-12))
        xT = (R - 0.5 * SIGMA ** 2) * T + SIGMA * np.sqrt(T) * z
        vals = np.exp(-R * T) * eps * K * np.logaddexp(0.0, (np.exp(xT) - 1.0) / eps)
        total += vals.sum()
        cnt += batch
    return float(total / cnt)

eps_values = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20]
smoothing = []
for eps in eps_values:
    if eps == 0.0:
        price = float(u[j0])
    else:
        # softplus smoothed call: eps*K*log(1+exp((e^x-1)/eps))
        Nf = 48
        xf, Dxf, Dxxf = build_ops(Nf, XL, XR)
        Lf = Dxxf + (KAPPA - 1.0) * Dxf - KAPPA * np.eye(Nf + 1)
        idx = np.arange(1, Nf)
        Mf = Lf[np.ix_(idx, idx)]
        GLf, GRf = Lf[idx, Nf], Lf[idx, 0]
        zz = np.zeros(Nf + 1)
        arg = (np.exp(xf) - 1.0) / eps
        zz = eps * K * np.logaddexp(0.0, arg)
        z = zz[idx].copy()
        Af = np.eye(Nf - 1) - 0.5 * DT * Mf
        Bf = np.eye(Nf - 1) + 0.5 * DT * Mf
        Ainv = np.linalg.inv(Af)
        bcRf = lambda t: K * (np.exp(XR) - np.exp(-KAPPA * t)) + eps * np.exp(-np.abs(np.exp(XR) - 1.0) / eps) * K
        for n in range(NT):
            g0 = GLf * 0.0 + GRf * bcRf(n * DT)
            g1 = GLf * 0.0 + GRf * bcRf((n + 1) * DT)
            z = Ainv @ (Bf @ z + 0.5 * DT * (g0 + g1))
        uu = np.zeros(Nf + 1)
        uu[idx] = z
        price = float(uu[int(np.argmin(np.abs(xf)))])
    ref = smoothed_payoff_price(eps) if eps > 0 else exact_atm
    smoothing.append({"eps": eps, "price": price, "reference": round(ref, 8),
                      "abs_error": float(abs(price - ref))})

# ---- Figures ----
y12, D12 = cheb(12)
y32, D32 = cheb(32)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(y12, np.zeros_like(y12), "o", label="N=12")
ax[0].plot(y32, np.zeros_like(y32) + 0.1, ".", label="N=32", alpha=0.7)
ax[0].set_title("Chebyshev-Lobatto nodes on [-1,1]")
ax[0].legend()
xxplot = np.linspace(-1.2, 1.2, 400)
ax[1].plot(xxplot, payoff_call(xxplot), label="vanilla call (kink)")
ax[1].plot(xxplot, payoff_smooth(xxplot), "--", label="smooth e^(1.5x)")
ax[1].set_title("Payoffs in log-price x")
ax[1].legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_nodes_payoffs.png"))
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 5))
ax.semilogy([d["N"] for d in conv_call], [max(d["abs_error"], 1e-15) for d in conv_call], "o-", label="global, kinked call")
ax.semilogy([d["N"] for d in conv_smooth], [max(d["abs_error"], 1e-15) for d in conv_smooth], "s--", label="global, smooth payoff")
ax.semilogy([d["N"] for d in conv_split], [max(d["abs_error"], 1e-15) for d in conv_split], "^-", label="two-domain C1 split")
ax.set_xlabel("N (nodes per domain)")
ax.set_ylabel("ATM price absolute error")
ax.set_title("Spectral convergence: kink destroys it, split restores it")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_convergence.png"))
plt.close(fig)

xa, ua, xb, ub = solve_two_domain(40)
fig, ax = plt.subplots(figsize=(7, 4.5))
xp = np.linspace(XL, XR, 400)
ax.plot(xp, bs_call(xp) / K, label="analytic BS")
ax.plot(xa, ua / K, "o-", ms=4, label="left domain")
ax.plot(xb, ub / K, "s-", ms=4, label="right domain")
ax.axvline(0, color="k", ls=":", alpha=0.5)
ax.set_xlabel("x = ln(S/K)")
ax.set_ylabel("call price / K")
ax.set_title("Two-domain collocation vs analytic (N=40 each)")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_two_domain.png"))
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
i0 = int(np.argmin(np.abs(x)))
lo, hi = max(0, i0 - 6), min(len(x), i0 + 7)
ax[0].plot(x[lo:hi], delta_num[lo:hi], "o-", label="collocation")
ax[0].axhline(delta_exact, color="r", ls="--", label=f"BS {delta_exact:.6f}")
ax[0].set_title(f"Delta near ATM (num {delta_atm:.6f})")
ax[0].legend()
ax[1].plot(x[lo:hi], gamma_num[lo:hi], "o-", label="collocation")
ax[1].axhline(gamma_exact, color="r", ls="--", label=f"BS {gamma_exact:.6f}")
ax[1].set_title(f"Gamma near ATM (num {gamma_atm:.6f})")
ax[1].legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_greeks.png"))
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].semilogy([r["nt"] for r in time_conv], [max(r["abs_error"], 1e-15) for r in time_conv], "o-")
ax[0].set_xlabel("time steps Nt")
ax[0].set_ylabel("ATM price error")
ax[0].set_title("CN time-stepping convergence")
ax[1].semilogy([r["eps"] + 1e-4 for r in smoothing], [max(r["abs_error"], 1e-15) for r in smoothing], "o-")
ax[1].set_xlabel("smoothing width eps")
ax[1].set_ylabel("ATM price error")
ax[1].set_title("Payoff smoothing bias vs spectral gain")
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig5_time_smoothing.png"))
plt.close(fig)

results = {
    "bs_price_atm": round(exact_atm, 8),
    "kappa": round(KAPPA, 6),
    "tau_max": round(TAU_MAX, 8),
    "global_kink_errors": [{"N": d["N"], "error": round(d["abs_error"], 10)} for d in conv_call],
    "global_smooth_errors": [{"N": d["N"], "error": round(d["abs_error"], 10)} for d in conv_smooth],
    "two_domain_errors": [{"N": d["N"], "error": round(d["abs_error"], 10)} for d in conv_split],
    "split_time_error": split_time_error,
    "delta_exact": round(float(delta_exact), 8),
    "delta_collocation": round(delta_atm, 8),
    "gamma_exact": round(float(gamma_exact), 8),
    "gamma_collocation": round(gamma_atm, 8),
    "time_convergence": [{"nt": r["nt"], "error": round(r["abs_error"], 10)} for r in time_conv],
    "smoothing": [{"eps": r["eps"], "reference": r["reference"], "error": round(r["abs_error"], 10)} for r in smoothing],
}
if __name__ == "__main__":
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))
```

