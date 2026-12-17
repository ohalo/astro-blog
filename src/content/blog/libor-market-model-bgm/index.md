---
title: "LIBOR 市场模型与 BGM：用对数正态远期利率给整条收益率曲线装上随机动力学，为什么漂移项必须由无套利条件定出来、又在远期利率相关性里藏着校准难题"
description: "Black 给单个 caplet 定价时把远期利率当成一个数，可整条收益率曲线要一起演化时，每个远期利率都不能随便给个漂移。BGM 模型让每个远期利率在终端测度下对数正态演化，漂移由后面所有远期利率与相关性共同决定，少一项就系统性高估。本文用五期半年远期曲线做实验：正确漂移下五个 caplet 的蒙特卡洛价与 Black 解析解误差全部在 0.25% 以内，把漂移删掉则前四期分别高估 1.29%、1.89%、0.98%、0.93%；末端远期是无漂移鞅，标准化对数收益均值 0.0002、标准差 1.001、偏度 −0.012、峰度 2.98，正是标准正态。把相关性从 0 扫到 0.95，五个 caplet 加总的 cap 价几乎不动，而同一条曲线上的付款人互换期权价格从 0.00265 涨到 0.00561、翻了一倍多——相关性只咬在跨期品种上。附完整代码与五张实测图。"
publishDate: '2026-12-17T10:50:00Z'
tags:
  - 量化
  - 利率模型
  - BGM
  - 蒙特卡洛
language: zh
difficulty: advanced
image: /images/libor-market-model-bgm/fig1_forward_paths.png
---

利率衍生品里有一道分水岭：给单个 caplet 定价，Black 公式几行就够；可一旦要同时模拟整条远期利率曲线——比如给一个跨越多年的互换期权定价——你就得回答一个 Black 从不追问的问题：每个远期利率随时间漂移多少？答案不是拍脑袋定的。BGM 模型（Brace-Gatarek-Musiela，也叫 LIBOR 市场模型）指出，漂移必须由无套利条件从后面的远期利率和它们的相关性里推导出来，否则整个曲线彼此矛盾。本文把这套机制拆开算一遍，看看漂移项究竟在守住什么，以及相关性到底咬在哪里。

## 为什么远期利率不能直接给个漂移

先说清楚对象。设覆盖期半年，五个远期利率分别覆盖未来五个半年区间。远期利率 L_i(t) 在它的重置日 T_i 变成真实的半年利率，并按这个利率结算一笔现金流。Black 模型把 L_i(T_i) 当作一个对数正态随机变量，波动率 σ_i 固定，于是 caplet 有闭式解。这在只关心第 i 个 caplet 时完全够用。

麻烦出在"同时"。如果不指定一个统一的计价单位（numeraire），五个远期利率各自漂移，彼此之间就没有一致的测度，把它们拼成一个 cap 或互换期权时会出现套利。BGM 的做法是选终端债券 P(t,T_6) 当计价单位，定义终端测度。在这个测度下，每个远期利率都是对数正态的，但漂移不再是零——它由一条无套利恒等式锁死：

$\frac{dL_i}{L_i} = -\sigma_i \sum_{j>i} \frac{\delta\,\rho_{ij}\,\sigma_j\,L_j}{1+\delta L_j}\,dt + \sigma_i\,dW_i$

这个漂移的三个特征值得盯住。第一，它是负的，方向朝着压低远期利率，抵消对数正态的凸性偏差；第二，它只依赖序号在它**后面**的远期利率，最后一个远期利率 j 之后没有项，所以漂移为零、是个纯鞅；第三，求和里含相关性 ρ_ij，于是漂移和相关性绑在一起——这正是后面校准难题的源头。

![初始远期曲线与样本路径](/images/libor-market-model-bgm/fig1_forward_paths.png)

第一张图左边是初始远期曲线，五个利率从 4.50% 缓慢爬到 4.80%；右边是三条在终端测度下的模拟路径，每个点是一个远期利率在它自己重置日的取值。注意最靠后的远期利率（索引 5）在图中走得像个不偏不倚的鞅——它不是巧合，而是漂移公式里求和为空的直接后果。

## 漂移守住了 Black，删掉它就系统性高估

验证漂移是否正确的最硬标准，是看它能不能让蒙特卡洛价回到 Black 解析解。caplet 在终端测度下的定价要乘一个计价单位比率 1/P(T_{i+1},T_6)，它等于从该远期之后所有远期利率构成的连乘积。把这个比率路径逐期累乘进 payoff，再取平均，理论上应当精确复现 Black。

第二张图把三组价并排放。蓝色是 Black 闭式解，绿色是带正确漂移的 BGM 蒙特卡洛，红色是故意把漂移删掉的结果。绿色和蓝色几乎重合：五个 caplet 的相对误差分别是 0.24%、0.24%、0.02%、0.25% 和 0.003%，全部落在蒙特卡洛标准误之内（首个 caplet 的标准误约 3.4e-6）。这说明漂移公式和计价单位比率是自洽的一对，少一个都不行。红色则系统性地坐在蓝色上方——前四期分别高估 1.29%、1.89%、0.98%、0.93%。原因直观：正确漂移为负、把远期利率往下压，删掉它就让路径整体偏高，caplet 是看涨结构，于是价被抬高。第五期几乎没差（−0.07%），因为它本来就是无漂移鞅，删不删漂移都一样。这张图就是那句结论的证据：漂移不是装饰，它在守住整套曲线与 Black 的一致性。

![三组 caplet 价格对比](/images/libor-market-model-bgm/fig2_caplet_prices.png)

## 最后一个远期利率是纯鞅

前面说末端远期利率漂移为零，这件事值得单独验一下，因为它常被当成"实现对了没有"的试金石。若 L_5 真是终端测度下的鞅，那么 log(L_5(T)/L_5(0)) 减去它的确定性漂移 −0.5σ²T 之后，除以 σ√T，应该服从标准正态分布。

![末端远期利率的对数正态检验](/images/libor-market-model-bgm/fig4_lognormal.png)

第四张图把这个标准化量画成直方图并叠上标准正态密度。均值 0.0002、标准差 1.001、偏度 −0.012、峰度 2.98，四个数字都贴着 0、1、0、3。末端远期的终点均值 0.048006 与初始值 0.048 也几乎相等，正是鞅性质。这一节看似在验证一个技术细节，实际是在确认整个模拟器的测度设定没错——如果连末端鞅都不成立，前面的 caplet 对拍就只是碰巧。

## 从终端测度换到别的计价单位会怎样

有人会问：既然 Black 用的是 T_{i+1} 远期测度，而这里用的是终端测度，两者是不是矛盾？并不矛盾，它们只是同一笔现金流在不同计价单位下的两种写法。换计价单位时，漂移会跟着变：在 T_{i+1} 远期测度下，第 i 个远期利率恰好是无漂移的对数正态，所以 Black 闭式解成立；换到终端测度 P(t,T_6)，它就背上了一串由后面所有远期利率决定的负漂移。两种测度给出的 caplet 价必须相同——这正是第二张图里绿色柱子和蓝色柱子重合的深层原因。换句话说，漂移项不是模型额外加进去的假设，而是"换了一把尺子量同一件事"的必然代价。理解这一点，就不会把漂移当成可以随手删除的可选装饰，也不会在不同计价单位之间来回切换时把同一个产品算出两个价。

## 相关性只咬在跨期品种上

现在回答开头那句"漂移里藏着校准难题"。既然漂移求和里都是相关性 ρ_ij，那么改相关性会不会改变 cap 的价？答案是几乎不会。cap 是五个 caplet 的简单加总，每个 caplet 只认自己的远期利率和它自己的波动率，彼此的相关性进不了单个 caplet 的定价。可跨期品种完全不同：一个付款人互换期权的 payoff 依赖于期末一条互换利率，而这条利率是整条远期曲线的加权平均，权重之间的相关性直接决定它的波动。

![相关性扫描：cap 不动、互换期权翻倍](/images/libor-market-model-bgm/fig3_correlation.png)

第三张图把相关性从 0 扫到 0.95。蓝线的 cap 价（五个 caplet 之和）在 0.00710 附近一条水平线，全程波动不到 0.5%——这就是"cap 对相关性免疫"的实证。红线是同一条曲线上的付款人互换期权，行权价设为初始远期互换利率 4.67%，价格从 ρ=0 时的 0.00265 一路涨到 ρ=0.95 时的 0.00561，翻了一倍多。机制是：相关性越高，远期利率越倾向于同涨同跌，互换利率的分布越分散，期权这种凸性 payoff 就越值钱。这也点出了校准的实际困境——你没法用 cap 报价去校准相关性，因为 cap 根本不敏感；要定相关性，必须拿互换期权这类跨期工具的报价来反推，它们的价格才是相关性的函数。

## 收敛性与工程细节

最后确认蒙特卡洛估计确实在收敛而不是停留在某个偏差上。第五张图把首个 caplet 的估计误差对路径数画在双对数坐标里：从 5000 条路径的约 6.5e-6，降到 12 万条时的约 1e-6 量级，中间有起伏但整体随路径数增加而收缩，量级符合 1/√N 的蒙特卡洛律。

![首个 caplet 随路径数收敛](/images/libor-market-model-bgm/fig5_convergence.png)

工程上有两个坑值得记下。一是积分格式用指数欧拉而不是普通欧拉：远期利率是正变量，直接加性更新在大波动下可能跳成负数，指数形式 dlog L 天然保正，且这里漂移本身是冻结在上一步的状态上，一步之内视为常数。二是相关矩阵用 ρ^|i−j| 的衰减结构，它天然正定，能直接 Cholesky 分解拿到相关布朗增量；如果手工填一个不满足正定性的相关矩阵，分解会直接失败，这是好事——它逼你面对一个本就不可能的输入。下面是完整可运行代码，末尾把全部数字打成一份 JSON，与文中逐项对应。

```python
#!/usr/bin/env python3
"""LIBOR Market Model (BGM): terminal-measure simulation, caplets and swaption.
All numbers are computed deterministically and dumped as one JSON object.
"""
import json
import numpy as np
from scipy.stats import norm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ---------------- model parameters ----------------
SEED = 20261217
N = 5                       # number of forward LIBOR rates
TENOR = 0.5                 # 6-month tenor
M = 8                       # sub-steps per tenor
DT = TENOR / M
NSTEPS = N * M
F0 = np.array([0.0450, 0.0460, 0.0470, 0.0475, 0.0480])   # initial forward curve
SIG = np.array([0.20, 0.20, 0.20, 0.20, 0.20])              # flat vol
RHO_TRUE = 0.60
R_SHORT = 0.045
K_CAP = 0.05
NP_MAIN = 120000
NP_SCAN = 120000
SCAN_RHOS = [0.0, 0.2, 0.4, 0.6, 0.8, 0.95]
IMGDIR = "public/images/libor-market-model-bgm"


def corr_mat(rho):
    """Decaying correlation rho^|i-j| (valid PSD for rho in [0,1])."""
    idx = np.arange(N)
    return rho ** np.abs(idx[:, None] - idx[None, :])


def discount_factors():
    """P(0,T_1) from flat short rate, then bootstrap forwards."""
    p = np.empty(N + 2)
    p[0] = 1.0                       # P(0,T_0)=P(0,0)
    p[1] = np.exp(-R_SHORT * TENOR)  # P(0,T_1)
    for i in range(N):
        p[i + 2] = p[i + 1] / (1.0 + TENOR * F0[i])
    return p


DF = discount_factors()   # DF[k] = P(0,T_k), k=0..N+1

# forward swap rate for swap [T_1, T_{N+1}], used as ATM swaption strike
ANNUITY = TENOR * sum(DF[k + 2] for k in range(N))
S0 = (DF[1] - DF[N + 1]) / ANNUITY
K_SWAP = S0


def black_caplet(i):
    """Black price of caplet on forward i, paid at T_{i+1}."""
    Ti = (i + 1) * TENOR
    f = F0[i]
    s = SIG[i] * np.sqrt(Ti)
    d1 = (np.log(f / K_CAP) + 0.5 * s * s) / s
    d2 = d1 - s
    return DF[i + 2] * TENOR * (f * norm.cdf(d1) - K_CAP * norm.cdf(d2))


BLACK = np.array([black_caplet(i) for i in range(N)])


def simulate(rho, npaths, use_drift, seed, record_curve_at_first=False):
    """Simulate forwards under terminal measure with exp-Euler scheme.

    Returns:
        reset  : (npaths, N) L_i at its own reset T_{i+1}
        curve1 : (npaths, N) full curve L_m(T_1) if requested else None
    """
    rng = np.random.default_rng(seed)
    R = corr_mat(rho)
    chol = np.linalg.cholesky(R)
    Umat = np.triu(R, 1)              # Umat[i,j]=rho_ij for j>i
    sig = SIG[None, :]
    L = np.tile(F0, (npaths, 1))
    reset = np.empty((npaths, N))
    curve1 = None
    if record_curve_at_first:
        curve1 = L.copy()             # t=0; overwrite at first reset below
    for step in range(1, NSTEPS + 1):
        eps = rng.standard_normal((npaths, N))
        Z = eps @ chol.T
        if use_drift:
            u = TENOR * sig * L / (1.0 + TENOR * L)
            drift = -sig * (u @ Umat.T)
        else:
            drift = np.zeros_like(L)
        L = L * np.exp((drift - 0.5 * sig * sig) * DT + sig * np.sqrt(DT) * Z)
        if step % M == 0:
            i = step // M - 1
            reset[:, i] = L[:, i]
            if i == 0 and record_curve_at_first:
                curve1 = L.copy()
    return reset, curve1


def caplet_mc(reset):
    """Correct caplet MC: E[(L_i-K)^+ * prod_{k>i}(1+tenor L_k)]."""
    out = np.empty(N)
    for i in range(N):
        w = np.ones(len(reset))
        for k in range(i + 1, N):
            w *= (1.0 + TENOR * reset[:, k])
        out[i] = DF[N + 1] * TENOR * np.mean(np.maximum(reset[:, i] - K_CAP, 0.0) * w)
    return out


def caplet_mc_wrong(reset):
    """Wrong: driftless forwards but still using terminal numeraire ratio."""
    return caplet_mc(reset)   # same functional; caller passes driftless 'reset'


def swaption_from_curve(curve1):
    """Payer swaption expiring T_1 on swap [T_1,T_{N+1}], strike K_SWAP."""
    disc1 = 1.0 + TENOR * curve1
    pT = np.cumprod(disc1, axis=1)          # pT[:,k]=prod_{m=0..k}(1+tenor L_m)
    P_T_end = pT[:, -1]                     # 1/P(T_1,T_{N+1})
    P_next = np.concatenate([np.ones((len(curve1), 1)), pT[:, :-1]], axis=1)
    # P(T_1,T_{k+1})=1/prod_{m=0..k}(1+tenor L_m)=1/pT[:,k]
    Pk = 1.0 / pT                            # P(T_1,T_{k+1}), k=0..N-1
    annuity1 = TENOR * Pk.sum(axis=1)
    S = (1.0 - 1.0 / P_T_end) / annuity1
    payoff = np.maximum((1.0 - 1.0 / P_T_end) - K_SWAP * annuity1, 0.0)
    price = DF[1] * np.mean(payoff)          # under T_1 measure: P(0,T_1) E^{T1}[payoff]
    return price, S


def mc_se(x):
    return x.std(ddof=1) / np.sqrt(len(x))


def main():
    # ---- main run: correct drift ----
    reset, curve1 = simulate(RHO_TRUE, NP_MAIN, True, SEED, record_curve_at_first=True)
    cap_correct = caplet_mc(reset)

    # ---- wrong run: no drift ----
    reset_nd, _ = simulate(RHO_TRUE, NP_MAIN, False, SEED + 1, record_curve_at_first=False)
    cap_nodrift = caplet_mc(reset_nd)

    # ---- caplet standard errors (correct run) ----
    cap_se = np.empty(N)
    for i in range(N):
        w = np.ones(NP_MAIN)
        for k in range(i + 1, N):
            w *= (1.0 + TENOR * reset[:, k])
        cap_se[i] = DF[N + 1] * TENOR * mc_se(np.maximum(reset[:, i] - K_CAP, 0.0) * w)

    # ---- lognormal check on last forward (martingale under terminal measure) ----
    # L_N is a martingale under the terminal measure, so log(L_T/L_0) has mean
    # -0.5 sigma^2 T. Standardizing by that mean and sigma*sqrt(T) gives N(0,1).
    T_last = N * TENOR
    mu_log = -0.5 * SIG[-1] ** 2 * T_last
    xlast = (np.log(reset[:, -1] / F0[-1]) - mu_log) / (SIG[-1] * np.sqrt(T_last))
    mean_x = float(xlast.mean())
    std_x = float(xlast.std(ddof=1))
    skew_x = float(((xlast - xlast.mean()) ** 3).mean() / xlast.std() ** 3)
    kurt_x = float(((xlast - xlast.mean()) ** 4).mean() / xlast.std() ** 4)
    mean_last = float(reset[:, -1].mean())

    # ---- correlation scan (common random numbers) ----
    cap_scan = []
    swpt_scan = []
    for rho in SCAN_RHOS:
        rs, cv = simulate(rho, NP_SCAN, True, SEED + 100, record_curve_at_first=True)
        cap_scan.append(float(caplet_mc(rs).sum()))
        swpt_scan.append(float(swaption_from_curve(cv)[0]))

    # ---- convergence of first caplet vs path count ----
    ridx = np.random.default_rng(SEED + 7).permutation(NP_MAIN)
    conv_paths = [5000, 10000, 20000, 50000, 100000, 120000]
    conv_err = []
    w0 = np.ones(NP_MAIN)
    for k in range(1, N):
        w0 *= (1.0 + TENOR * reset[:, k])
    payoff0 = DF[N + 1] * TENOR * np.maximum(reset[:, 0] - K_CAP, 0.0) * w0
    for npth in conv_paths:
        est = payoff0[ridx[:npth]].mean()
        conv_err.append(float(est - BLACK[0]))

    result = {
        "black_caplets": [float(v) for v in BLACK],
        "caplet_correct": [float(v) for v in cap_correct],
        "caplet_nodrift": [float(v) for v in cap_nodrift],
        "caplet_mc_se": [float(v) for v in cap_se],
        "caplet_rel_err_pct": [float(100.0 * (c - b) / b) for c, b in zip(cap_correct, BLACK)],
        "nodrift_bias_pct": [float(100.0 * (c - b) / b) for c, b in zip(cap_nodrift, BLACK)],
        "last_forward_mean": mean_last,
        "last_forward_initial": float(F0[-1]),
        "lognormal_mean": mean_x,
        "lognormal_std": std_x,
        "lognormal_skew": skew_x,
        "lognormal_kurt": kurt_x,
        "scan_rhos": SCAN_RHOS,
        "scan_cap": cap_scan,
        "scan_swaption": swpt_scan,
        "forward_swap_rate_s0": float(S0),
        "conv_paths": conv_paths,
        "conv_err": conv_err,
    }

    # ---------------- figures ----------------
    # fig1: forward curve and sample paths
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(np.arange(1, N + 1), F0 * 100, "o-", color="#b2182b", lw=2)
    ax[0].set_title("Initial forward curve")
    ax[0].set_xlabel("Forward index i"); ax[0].set_ylabel("Forward rate (%)")
    ax[0].grid(alpha=0.3)
    for p in range(3):
        rs, _ = simulate(RHO_TRUE, 1, True, SEED + 200 + p)
        times = np.arange(1, N + 1) * TENOR
        ax[1].plot(np.concatenate([[0.0], times]), np.concatenate([[F0[0]], rs[0]]) * 100,
                   marker="o", ms=3, lw=1, label=f"path {p+1}")
    ax[1].plot(np.arange(1, N + 1) * TENOR, F0 * 100, "ks", ms=7, label="initial")
    ax[1].set_title("Reset values along sample paths")
    ax[1].set_xlabel("Time (years)"); ax[1].set_ylabel("Rate (%)")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig1_forward_paths.png", dpi=110); plt.close(fig)

    # fig2: caplet prices correct / Black / no-drift
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(N); w = 0.27
    ax.bar(x - w, BLACK, w, label="Black (exact)", color="#2166ac")
    ax.bar(x, cap_correct, w, yerr=cap_se, capsize=3, label="BGM MC (correct drift)", color="#4d9221")
    ax.bar(x + w, cap_nodrift, w, label="BGM MC (no drift)", color="#b2182b")
    ax.set_xticks(x); ax.set_xticklabels([f"caplet {i+1}" for i in range(N)])
    ax.set_ylabel("Price"); ax.set_title("Caplet prices: correct drift matches Black, dropping drift overprices")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig2_caplet_prices.png", dpi=110); plt.close(fig)

    # fig3: correlation scan - cap invariant, swaption sensitive
    fig, ax1 = plt.subplots(figsize=(9, 4.6))
    ax1.plot(SCAN_RHOS, cap_scan, "o-", color="#2166ac", lw=2, label="Cap price (sum caplets)")
    ax1.set_xlabel("Assumed correlation rho"); ax1.set_ylabel("Cap price", color="#2166ac")
    ax1.tick_params(axis="y", labelcolor="#2166ac"); ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(SCAN_RHOS, swpt_scan, "s-", color="#b2182b", lw=2, label="Payer swaption")
    ax2.set_ylabel("Swaption price", color="#b2182b")
    ax2.tick_params(axis="y", labelcolor="#b2182b")
    ax1.axvline(RHO_TRUE, color="grey", ls="--", lw=1)
    ax1.set_title("Cap is correlation-free; swaption is not (true rho marked)")
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig3_correlation.png", dpi=110); plt.close(fig)

    # fig4: lognormal verification of last forward
    fig, ax = plt.subplots(figsize=(9, 4.6))
    xs = np.linspace(-4, 4, 200)
    ax.hist(xlast, bins=60, density=True, alpha=0.6, color="#4d9221", label="simulated")
    ax.plot(xs, norm.pdf(xs), "k-", lw=1.8, label="standard normal")
    ax.set_xlabel("standardized log forward"); ax.set_ylabel("density")
    ax.set_title(f"Last forward is lognormal: mean={mean_x:.3f}, std={std_x:.3f}, skew={skew_x:.3f}, kurt={kurt_x:.3f}")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig4_lognormal.png", dpi=110); plt.close(fig)

    # fig5: convergence of first caplet error vs paths
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(conv_paths, np.abs(conv_err), "o-", color="#762a83", lw=2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("number of paths"); ax.set_ylabel("|MC price - Black|")
    ax.set_title("First caplet converges to Black as paths grow")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig5_convergence.png", dpi=110); plt.close(fig)

    import os
    os.makedirs(IMGDIR, exist_ok=True)
    with open(f"{IMGDIR}/results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
```

