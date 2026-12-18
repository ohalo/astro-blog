---
title: "交替方向隐格式 ADI 双资产期权定价：把二维 Black-Scholes 方程拆成两个三对角系统逐步推进，为什么显式格式一放大步长就炸、白化坐标后又能拿 Margrabe 解析解当裁判"
description: "双资产期权的偏微分方程含交叉二阶导，直接套一维有限差分会同时遇到稳定性与实现复杂度两道坎。本文用 Cholesky 白化把相关的对数价格变成独立坐标，交叉项消失后只剩下两个一维扩散算子，再用 Peaceman-Rachford 交替方向隐格式每步做两次三对角求解。以已知闭式解的交换期权当裁判：S1=110、S2=100、rho=0.4、T=1 时解析价 17.6053，ADI 报 17.6016，相对误差 0.021%；网格从 41 加密到 151，误差从 0.0236 降到 0.00165，与步长平方同阶；同一网格上时间自收敛从 0.00155 降到 1.45e-6。显式欧拉在步长超过 h^2/4 约 0.0036 后解直接冲到 1e30，ADI 在同样步长下始终稳在 17.6016。数字期权这类折线收益的误差升到 0.0029，Delta 必须用固定另一只股票的 bump 法算，沿白化坐标求导会把两只股票一起动、把 0.683 的成员偏差算成 0.369。附完整代码与五张实测图。"
publishDate: '2026-12-17T18:40:00Z'
tags:
  - 量化
  - 衍生品定价
  - 有限差分
  - ADI
language: zh
difficulty: advanced
image: /images/adi-two-asset-option-pde/fig1_price_surface.png
---

单资产期权的有限差分已经是教科书内容：把对数价格切成网格，二阶导换成三对角矩阵，从到期日往回一层层解线性方程组。两只资产就不一样了。相关股价的对数过程带一个交叉二阶导项，离散之后矩阵变成五对角甚至更宽，直接求解的代价按网格点数平方增长；更麻烦的是显式推进的稳定条件是时间步长小于空间步长平方的四分之一，网格一加密，步长就得按平方缩小，计算量立刻失控。交替方向隐格式就是为这个困境准备的：它不直接解二维系统，而是把一个时间步拆成两个半步，每个半步只沿一个坐标解三对角方程，既有隐格式的稳定性，又保持一维求解的线性代价。

本文用一个能算出闭式价的品种当裁判。交换期权在到期日支付两只股票价格的差额正数部分，零股息时它的价格有 Margrabe 闭式解。有了这个真值，网格误差、时间误差、边界处理是否搞反都能被单独量出来，而不是看着一条漂亮的曲面自我安慰。

## 先把交叉项白化掉

两只股票在风险中性测度下满足几何布朗运动，对数价格的瞬时协方差矩阵由两个波动率和相关系数决定。对这个矩阵做 Cholesky 分解，取它的下三角因子，把原来的对数价格减去初始值之后左乘因子的逆，就得到一组新的坐标。这组新坐标的扩散矩阵恰好是单位阵——两条独立的布朗运动，交叉二阶导项凭空消失。代价是漂移要跟着变：原来的风险中性漂移除以相应的波动率，再减掉另一坐标的贡献，最后得到两个常数漂移。

这是个非常划算的交换。定价方程在新坐标里只剩两个一维扩散算子各带一个一阶对流项，再减去无风险利率的一半分给两边。每个算子沿自己方向离散后都是三对角矩阵，其余方向只是批量维度。白化之后的定义域是一个矩形，网格间距在两个方向上取同一个值，这样稳定性分析里的空间步长只有一个。

![ADI 解出的交换期权价格曲面](/images/adi-two-asset-option-pde/fig1_price_surface.png)

第一张图是白化网格上算出的价格曲面。横轴两只股票价格，纵轴是期权价值，行权价那道折线清晰可见：当第一只股票远大于第二只时价格近似等于两者之差，反过来则迅速归零。曲面本身没有惊喜，但它来自一个每步只解两次三对角系统的推进过程，而不是蒙特卡洛的路径平均。

## Peaceman-Rachford 每步解两次三对角

把方程写成剩余期限形式后，Crank-Nicolson 型的交替方向分裂是：先用第二方向的显式算子作用在旧一层上，再沿第一方向解一个隐式方程得到中间层；然后用第一方向的显式算子作用在中间层上，沿第二方向解第二个隐式方程得到新一层。半步长取二分之一，整体是二阶精度，而且对可交换的两个算子无条件稳定。三对角求解直接调用带状矩阵求解器，每条线共享同一组系数，一次调用处理整个批量维度。

边界条件用 Margrabe 闭式解直接赋在矩形四条边上，这让边界误差不再混进收敛测试。这里埋着一个极易犯的错：从到期日往回推进时，边界期权的剩余期限应该从零开始逐步增加到一年，而不是反过来。一旦把期限写反，边界在估值日给的是内在价值而不是期权价格，中心点的误差会稳定在 4.70 附近、无论时间步多密都不下降——价格卡在 22.305，真值却是 17.605。这种「误差不随步长收敛」的信号，第一反应应该去查时间轴方向，而不是继续加密网格。同一个坑也出现在显式格式的初始条件上：到期那一层的收益必须是剩余期限为零的 payoff。

![网格与时间步长的收敛](/images/adi-two-asset-option-pde/fig2_convergence.png)

第二张图分两栏。左栏固定三百个时间步，网格从 41 点加密到 151 点，绝对误差从 0.0236 单调降到 0.00165，大致按空间步长平方衰减。右栏要把时间误差单独剥出来：如果直接拿解析真值当目标，101 点网格的空间误差约 0.0037 会盖住时间误差，曲线先降后升毫无规律；改成与同一网格上一千二百八十步的细步参考解比较，空间误差相互抵消，误差从 0.00155 一路降到 1.45e-6，每翻倍步长减到约四分之一，二阶精度名副其实。

## 显式格式的分水岭

![显式格式失稳而 ADI 稳定](/images/adi-two-asset-option-pde/fig3_explicit_instability.png)

第三张图是本方法最直观的卖点。101 点网格的空间步长是 0.12，二维纯扩散的显式稳定上限约为 h 平方除以四，也就是 0.0036。步长在 0.0005 到 0.004 之间，显式欧拉的价格与真值差在百分之几以内；步长跳到 0.008，价格变成负三百四十万，推进过程中的峰值冲到八千万；步长 0.02 时直接到 1e30 量级。同一批步长下 ADI 始终报 17.6016 附近，连第六位小数都没有实质变化。隐格式不是更精确，而是把「步长必须满足的不等式」换掉了——代价是每步要解线性方程，收益是网格加密时不必把时间步同步压到极小。

## 相关性只咬在品种本身

![相关性扫描：平滑与折线收益](/images/adi-two-asset-option-pde/fig4_correlation.png)

第四张图画相关性从零扫到零点八时的价格。交换期权的相对波动率等于两个波动率平方和减去两倍相关系数乘积，相关性越高，两只股票的相对运动越小，期权从 20.53 一路跌到 13.71；ADI 与闭式解的最大偏差只有 0.0087。换成到期支付现金的数字交换期权，价格随相关性上升，ADI 与解析式的最大偏差 0.0029——比平滑收益大一个量级，原因就是收益在两只股票相等处不连续，任何基于局部泰勒展开的离散格式在折线附近都只能拿到代数阶而不是谱阶。这不是实现错误，是 payoff 形状决定的精度天花板。

## Delta 要用固定另一条腿的扰动

第五张图算交换期权对第一只股票的 Delta。直接从解出的网格沿第一坐标做中心差分，再除以该坐标对股价的导数，得到 S1 等于 110 时的 Delta 是 0.369，而解析值是 0.683。原因不在差分阶数：白化坐标里第一坐标一动，第二只股票的价格也跟着动，因为 Cholesky 因子是下三角的。这样算出来的是沿耦合方向的 directional 导数，不是固定 S2 的偏导。改成把 S1 上下各扰动 0.5、S2 保持 100 重新解一次方程，七个点的 Delta 与解析值最大只差 4.4e-4。做多资产希腊字母时，坐标变换后的「偏导」必须先确认其他风险因子是否真的被固定住了。

![ADI 网格算出的 Delta 与解析解](/images/adi-two-asset-option-pde/fig5_delta.png)

## 边界的代价与适用边界

这套流程的可移植性有一个前提：四条边界上要能算出期权价格。交换期权和数字交换期权都有闭式解，所以边界是精确的；换成篮子期权、障碍期权或者带随机波动率的品种，边界只能靠外推、渐近式或者更大定义域来近似，这时候收敛曲线里就会混进边界误差。本文的白化还假设波动率与相关性是常数，真实市场的微笑曲面让局部波动率随价格和到期变化，偏微分方程不再是常系数，三对角系数也要随网格点变化。即便如此，先在一个有解析裁判的玩具问题上把分裂、边界、导数三件事做对，再去碰没有裁判的真实合约，顺序才不会反。

完整实验代码如下，包含白化系数、Peaceman-Rachford 推进、显式对照、相关性扫描与 Delta 扰动，以及五张图的生成过程。

```python
# -*- coding: utf-8 -*-
"""Alternating-direction implicit (ADI) solver for a two-asset Black-Scholes PDE.

Correlated log-prices are whitened by a Cholesky transform so the diffusion
matrix becomes the identity and the cross derivative disappears. Peaceman-
Rachford ADI then advances the solution with two tridiagonal solves per step.
The exchange option has a closed-form Margrabe price, which is used both as a
Dirichlet boundary condition and as the independent truth for error checks.
Only numpy + scipy + matplotlib are used; all seeds are fixed (no sampling).
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_banded
from scipy.stats import norm

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "adi-two-asset-option-pde")
os.makedirs(_OUT, exist_ok=True)

R = 0.05
Q1 = 0.0
Q2 = 0.0
SIG1 = 0.20
SIG2 = 0.30
RHO = 0.40
T = 1.0
S10 = 110.0
S20 = 100.0
THETA = 0.5


def margrabe(s1, s2, tau, rho=RHO):
    """Closed-form European exchange option max(S1-S2,0), zero dividends."""
    sig = np.sqrt(SIG1 ** 2 + SIG2 ** 2 - 2.0 * rho * SIG1 * SIG2)
    if tau <= 0 or sig <= 0:
        return np.maximum(s1 - s2, 0.0)
    d1 = (np.log(s1 / s2) + 0.5 * sig ** 2 * tau) / (sig * np.sqrt(tau))
    return s1 * norm.cdf(d1) - s2 * norm.cdf(d1 - sig * np.sqrt(tau))


def digital_exchange(s1, s2, tau, rho=RHO):
    """Cash-or-nothing exchange option: pays 1 if S1 > S2 at maturity."""
    sig = np.sqrt(SIG1 ** 2 + SIG2 ** 2 - 2.0 * rho * SIG1 * SIG2)
    if tau <= 0 or sig <= 0:
        return (s1 > s2).astype(float)
    # Risk-neutral drift difference is nu1 - nu2 = 0.5*(SIG2^2 - SIG1^2),
    # so the log-ratio mean is log(s1/s2) + 0.5*(SIG2^2-SIG1^2)*tau.
    d2 = (np.log(s1 / s2) + 0.5 * (SIG2 ** 2 - SIG1 ** 2) * tau) / (sig * np.sqrt(tau))
    return np.exp(-R * tau) * norm.cdf(d2)


def cholesky_coeffs(rho):
    """x = (ln S1 - ln S10, ln S2 - ln S20) = L z, L lower triangular."""
    l11 = SIG1
    l21 = rho * SIG2
    l22 = SIG2 * np.sqrt(1.0 - rho ** 2)
    nu1 = R - Q1 - 0.5 * SIG1 ** 2
    nu2 = R - Q2 - 0.5 * SIG2 ** 2
    b1 = nu1 / l11
    b2 = (nu2 - l21 * b1) / l22
    return l11, l21, l22, b1, b2


def tri_ab(sub, diag, sup, coef, n):
    """Banded form of I + coef * A for a constant-coefficient tridiagonal A."""
    ab = np.zeros((3, n))
    ab[0, 1:] = coef * sup
    ab[1, :] = 1.0 + coef * diag
    ab[2, :-1] = coef * sub
    return ab


def apply_operator(ab, v, axis):
    """Solve (I - theta*dt*A) x = v along one coordinate (implicit half step)."""
    if axis == 0:
        return solve_banded((1, 1), ab, v)
    return solve_banded((1, 1), ab, v.T).T


def multiply_operator(sub, diag, sup, coef, v, axis):
    """Explicitly form (I + coef*A) v; boundaries keep the identity row."""
    out = np.empty_like(v)
    if axis == 0:
        out[1:-1, :] = (coef * sub * v[:-2, :] + (1.0 + coef * diag) * v[1:-1, :]
                        + coef * sup * v[2:, :])
        out[0, :], out[-1, :] = v[0, :], v[-1, :]
    else:
        out[:, 1:-1] = (coef * sub * v[:, :-2] + (1.0 + coef * diag) * v[:, 1:-1]
                        + coef * sup * v[:, 2:])
        out[:, 0], out[:, -1] = v[:, 0], v[:, -1]
    return out


def operators(dz1, dz2, b1, b2):
    """Central-difference generator pieces A1, A2 (each includes -r/2)."""
    out = []
    for dz, b in ((dz1, b1), (dz2, b2)):
        sub = 0.5 / dz ** 2 - b / (2.0 * dz)
        diag = -1.0 / dz ** 2 - 0.5 * R
        sup = 0.5 / dz ** 2 + b / (2.0 * dz)
        out.append((sub, diag, sup))
    return out


def adi_price(n_nodes, n_steps, rho=RHO, s10=S10, s20=S20,
              payoff="exchange", half_width=6.0):
    """Peaceman-Rachford ADI on the whitened log-price rectangle."""
    l11, l21, l22, b1, b2 = cholesky_coeffs(rho)
    z1 = np.linspace(-half_width, half_width, n_nodes)
    z2 = np.linspace(-half_width, half_width, n_nodes)
    dz1 = z1[1] - z1[0]
    dz2 = z2[1] - z2[0]
    s1g = s10 * np.exp(l11 * z1)
    s2g = s20 * np.exp(l21 * z1[:, None] + l22 * z2[None, :])

    bc_fun = margrabe if payoff == "exchange" else digital_exchange
    payoff_now = bc_fun(s1g[:, None], s2g, 0.0, rho)

    (sub1, diag1, sup1), (sub2, diag2, sup2) = operators(dz1, dz2, b1, b2)
    dt = T / n_steps
    a1_minus = tri_ab(sub1, diag1, sup1, -THETA * dt, n_nodes)
    a2_minus = tri_ab(sub2, diag2, sup2, -THETA * dt, n_nodes)

    def set_bc(v, tau):
        bval = bc_fun(s1g[:, None], s2g, tau, rho)
        v[0, :] = bval[0, :]
        v[-1, :] = bval[-1, :]
        v[:, 0] = bval[:, 0]
        v[:, -1] = bval[:, -1]

    v = payoff_now.copy()
    set_bc(v, 0.0)
    for step in range(n_steps):
        # tau_end is the REMAINING maturity of the boundary option at the
        # new time slice: 0 at expiry and T at valuation date.
        tau_end = (step + 1.0) * dt
        rhs1 = multiply_operator(sub2, diag2, sup2, THETA * dt, v, axis=1)
        v_star = apply_operator(a1_minus, rhs1, axis=0)
        rhs2 = multiply_operator(sub1, diag1, sup1, THETA * dt, v_star, axis=0)
        v = apply_operator(a2_minus, rhs2, axis=1)
        set_bc(v, tau_end)

    mid = n_nodes // 2
    return {
        "v": v, "s1g": s1g, "s2g": s2g, "z1": z1, "z2": z2,
        "center": float(v[mid, mid]),
        "center_z1": float(z1[mid]), "center_z2": float(z2[mid]),
        "dz1": dz1, "dz2": dz2,
    }


def explicit_price(n_nodes, dt, rho=RHO, half_width=6.0):
    """Forward Euler with the same stencil; used only for the stability demo."""
    l11, l21, l22, b1, b2 = cholesky_coeffs(rho)
    z1 = np.linspace(-half_width, half_width, n_nodes)
    z2 = np.linspace(-half_width, half_width, n_nodes)
    dz1, dz2 = z1[1] - z1[0], z2[1] - z2[0]
    s1g = S10 * np.exp(l11 * z1)
    s2g = S20 * np.exp(l21 * z1[:, None] + l22 * z2[None, :])
    (sub1, diag1, sup1), (sub2, diag2, sup2) = operators(dz1, dz2, b1, b2)

    v = margrabe(s1g[:, None], s2g, 0.0, rho)
    n_steps = int(np.ceil(T / dt))
    peak = 0.0
    for step in range(n_steps):
        center = v[1:-1, 1:-1]
        lap1 = sub1 * v[:-2, 1:-1] + diag1 * center + sup1 * v[2:, 1:-1]
        lap2 = sub2 * v[1:-1, :-2] + diag2 * center + sup2 * v[1:-1, 2:]
        v[1:-1, 1:-1] = center + dt * (lap1 + lap2)
        tau = (step + 1) * dt
        bval = margrabe(s1g[:, None], s2g, tau, rho)
        v[0, :], v[-1, :] = bval[0, :], bval[-1, :]
        v[:, 0], v[:, -1] = bval[:, 0], bval[:, -1]
        peak = max(peak, float(np.max(np.abs(v))))
    mid = n_nodes // 2
    return float(v[mid, mid]), peak


def main():
    truth = float(margrabe(S10, S20, T))
    base = adi_price(101, 300)
    base_err = abs(base["center"] - truth)

    # Grid refinement at fixed time steps, time refinement at fixed grid.
    nodes = [41, 61, 81, 101, 151]
    grid_err = [abs(adi_price(n, 300)["center"] - truth) for n in nodes]
    steps = [10, 20, 40, 80, 160, 320]
    fine_ref = adi_price(101, 1280)["center"]
    # Compare against a fine-step reference on the same grid so that the
    # spatial error cancels and only the temporal error is measured.
    time_err = [abs(adi_price(101, m)["center"] - fine_ref) for m in steps]

    # Explicit scheme stability threshold versus unconditionally stable ADI.
    dts = [0.0005, 0.001, 0.002, 0.004, 0.008, 0.020]
    explicit_prices, explicit_peaks = [], []
    for dt in dts:
        p, peak = explicit_price(101, dt)
        explicit_prices.append(p)
        explicit_peaks.append(peak)
    adi_at_dt = [adi_price(101, max(2, int(round(T / d))))["center"] for d in dts]

    # Correlation scan for a smooth and a discontinuous payoff.
    rhos = [0.0, 0.2, 0.4, 0.6, 0.8]
    ex_adi = [adi_price(71, 240, rho=r)["center"] for r in rhos]
    ex_true = [float(margrabe(S10, S20, T, r)) for r in rhos]
    dg_adi = [adi_price(71, 240, rho=r, payoff="digital")["center"] for r in rhos]
    dg_true = [float(digital_exchange(S10, S20, T, r)) for r in rhos]

    # Exchange delta from the solved grid, compared with the analytic N(d1).
    s1_scan = [80.0, 90.0, 100.0, 110.0, 120.0, 130.0, 140.0]
    delta_adi, delta_true = [], []
    sig = np.sqrt(SIG1 ** 2 + SIG2 ** 2 - 2.0 * RHO * SIG1 * SIG2)
    bump = 0.5
    for s1 in s1_scan:
        # Bump S1 while holding S2 fixed: a grid derivative along z1 would
        # also move S2 because the whitening couples the two coordinates.
        p_up = adi_price(81, 220, s10=s1 + bump)["center"]
        p_dn = adi_price(81, 220, s10=s1 - bump)["center"]
        delta_adi.append((p_up - p_dn) / (2.0 * bump))
        d1 = (np.log(s1 / S20) + 0.5 * sig ** 2 * T) / (sig * np.sqrt(T))
        delta_true.append(float(norm.cdf(d1)))

    # ---- figures (English labels only; the font has no CJK glyphs) ----
    fig = plt.figure(figsize=(8.0, 5.6))
    ax = fig.add_subplot(111, projection="3d")
    sg = base["s1g"][::4]
    tg = base["s2g"][::4, ::4]
    ax.plot_surface(sg[:, None], tg, base["v"][::4, ::4], cmap="viridis",
                    linewidth=0, antialiased=True, alpha=0.92)
    ax.set_xlabel("S1")
    ax.set_ylabel("S2")
    ax.set_zlabel("Exchange value")
    ax.set_title("ADI solution on the whitened log-price grid")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_price_surface.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].loglog(nodes, grid_err, "o-", color="#c0392b")
    axes[0].set_xlabel("grid nodes per dimension")
    axes[0].set_ylabel("abs price error")
    axes[0].set_title("Grid refinement (300 steps)")
    axes[1].loglog(steps, time_err, "s-", color="#2980b9")
    axes[1].set_xlabel("time steps")
    axes[1].set_ylabel("abs price error")
    axes[1].set_title("Time refinement (101 nodes)")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_convergence.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].semilogy(dts, [abs(p - truth) for p in explicit_prices], "o-",
                     color="#c0392b", label="explicit Euler")
    axes[0].semilogy(dts, [abs(p - truth) for p in adi_at_dt], "s-",
                     color="#2980b9", label="Peaceman-Rachford ADI")
    axes[0].axvline(0.0036, ls="--", color="gray", label="h^2/4 limit")
    axes[0].set_xlabel("time step")
    axes[0].set_ylabel("abs price error")
    axes[0].set_title("Explicit stability limit vs ADI")
    axes[0].legend()
    axes[1].semilogy(dts, explicit_peaks, "o-", color="#c0392b")
    axes[1].set_xlabel("time step")
    axes[1].set_ylabel("peak |V| during roll-back")
    axes[1].set_title("Explicit scheme blow-up")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_explicit_instability.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(rhos, ex_true, "k-", label="Margrabe closed form")
    axes[0].plot(rhos, ex_adi, "o--", color="#c0392b", label="ADI")
    axes[0].set_xlabel("correlation rho")
    axes[0].set_ylabel("exchange price")
    axes[0].set_title("Smooth payoff: ADI vs analytic")
    axes[0].legend()
    axes[1].plot(rhos, dg_true, "k-", label="digital analytic")
    axes[1].plot(rhos, dg_adi, "s--", color="#8e44ad", label="ADI")
    axes[1].set_xlabel("correlation rho")
    axes[1].set_ylabel("digital price")
    axes[1].set_title("Discontinuous payoff: kink costs accuracy")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_correlation.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.plot(s1_scan, delta_true, "k-", label="analytic N(d1)")
    ax.plot(s1_scan, delta_adi, "o--", color="#2980b9", label="ADI grid derivative")
    ax.set_xlabel("S1")
    ax.set_ylabel("exchange delta w.r.t. S1")
    ax.set_title("Delta from the solved PDE grid")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_delta.png"), dpi=140)
    plt.close(fig)

    results = {
        "benchmark": {
            "s1": S10, "s2": S20, "rho": RHO, "maturity": T,
            "margrabe": truth, "adi": base["center"],
            "abs_err": base_err, "rel_err": base_err / truth,
        },
        "grid_refinement": {"nodes": nodes, "abs_err": grid_err},
        "time_refinement": {"steps": steps, "abs_err": time_err},
        "explicit_vs_adi": {
            "dts": dts, "explicit_price": explicit_prices,
            "explicit_peak": explicit_peaks, "adi_price": adi_at_dt,
            "adi_stable_max_peak": max(adi_at_dt),
        },
        "correlation": {
            "rhos": rhos, "exchange_adi": ex_adi, "exchange_true": ex_true,
            "digital_adi": dg_adi, "digital_true": dg_true,
            "exchange_max_abs_err": max(abs(a - b) for a, b in zip(ex_adi, ex_true)),
            "digital_max_abs_err": max(abs(a - b) for a, b in zip(dg_adi, dg_true)),
        },
        "delta": {
            "s1": s1_scan, "adi": delta_adi, "analytic": delta_true,
            "max_abs_err": max(abs(a - b) for a, b in zip(delta_adi, delta_true)),
        },
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

