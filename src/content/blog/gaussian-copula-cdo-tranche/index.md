---
title: "单因子高斯 Copula 与 CDO 分层定价：用条件违约概率解析算出组合损失分布，为什么同一相关参数喂不饱所有分层、基础相关又随评级档位倾斜"
description: "2008 年之前，华尔街用一个相关系数就能给整个 CDO 资本结构定价。单因子高斯 Copula 把每家公司的违约映射到一个共同市场因子与一个个体噪声上，给定因子后违约条件独立，组合损失分布可由高斯求积加二项分布解析算出。五个实验验证这套机制并揭示它的裂缝：相关从0升到0.7时，因子为负2的条件违约率从2%涨到24.4%，因子为正2则压到近乎零；解析与40万次蒙特卡洛的分层损失最大差0.00094；用同一相关去喂所有分层时，股权层校准的相关在3%到6%层造成1.13个百分点的定价误差；基础相关随 detachment 从0.10单调爬到0.68，本质是市场在不同档位隐含了不同的尾部依赖；期限从1年拉到10年，中层期望损失放大54倍远超股权层的4.2倍；异质PD组合的股权层损失比平均PD近似低3.7个百分点。附完整代码与五张实测图。"
publishDate: '2026-12-18T11:25:00Z'
tags:
  - 量化
  - 信用衍生品
  - 高斯Copula
  - CDO定价
language: zh
difficulty: advanced
image: /images/gaussian-copula-cdo-tranche/fig1_conditional_pd.png
---

结构化信用产品最迷人的地方，是把一篮子债券的违约风险切成股权层、夹层、高级层，每层承担不同区间的组合损失。要给这些分层定价，光知道每家公司的边际违约率远远不够——真正决定夹层是否被击穿的，是违约会不会扎堆。单因子高斯 Copula 在 2000 年代成为行业标准，做法是把每家公司按下式映射到潜在变量：违约时间对应的正态分位数，等于根号 rho 乘共同因子 M，再加根号一减 rho 乘个体噪声。给定 M 之后，所有名字条件独立，组合违约数就是二项分布；再对 M 做正态积分，损失分布就有了解析表达式。本文用五个实验把这套机制从头跑一遍，重点不在复述公式，而在看清它到底在哪些地方站得住、哪些地方只是把一个数字硬塞进了所有档位。

## 条件违约率：相关把违约从独立拉成抱团

先看核心机制。边际违约率设为2%，共同因子 M 取不同值，条件违约率会怎样变？

![实验一：条件违约率与组合违约数分布](/images/gaussian-copula-cdo-tranche/fig1_conditional_pd.png)

当 rho 等于0，因子完全不起作用，任何 M 下条件违约率都是2%。rho 升到0.7时曲线陡峭化：M 等于负2（市场低迷）时条件违约率冲到24.4%，M 等于正2时压到接近零。这就是相关参数的真实含义——它不是平均违约率的改变，而是把违约事件重新分配到了不同的市场状态里。右图进一步画出组合违约数的概率分布：rho 越大，分布越向两端分散，中间模态被掏空。股权层怕的是大量违约同时发生，高级层怕的恰恰是这种分散——因为它既制造了几乎全额减记的尾部，也制造了大片毫发无伤的场景。

## 解析定价：高斯求积对拍蒙特卡洛

有了条件违约率，分层期望损失可以用高斯-埃尔米特求积精确算出：在96个求积节点上，对每个节点算二项分布的违约数分布，映射到分层损失，再按权重求和。

![实验二：解析求积与蒙特卡洛对拍](/images/gaussian-copula-cdo-tranche/fig2_quad_vs_mc.png)

第二个实验用125个名字、2%违约率、40%回收率、相关0.3，把五档分层的解析损失与40万次蒙特卡洛逐档对照。股权层0到3%的期望损失是0.281，3到6%是0.070，6到9%是0.027，9到15%是0.0086，15%以上只剩0.00019。两套方法最大差0.00094——出现在股权层，来自蒙特卡洛抽样噪声；其余各档差异在万分之一以下。左图还画出模拟的组合损失分布，3%与9%两个 attachment 用虚线标出，能直观看到绝大多数场景的损失集中在左端，只有少数尾部穿过9%的门槛。解析方法的价值在这里很明确：不想跑几十万条路径时，一行求积就能给出可信价格。

## 基础相关：一个 rho 喂不饱所有分层

第三个实验直击这套模型最被诟病的地方。假设市场真实价格是由一条随 detachment 变化的相关曲线生成的——3%档用0.10、6%档0.22、9%档0.35、15%档0.52、30%档0.68。再假装我们只知道股权层的价格，用0.10这一个相关去反推所有分层。

![实验三：基础相关微笑与单一相关的定价误差](/images/gaussian-copula-cdo-tranche/fig3_base_correlation.png)

结果分两层。第一层，把市场价逐档反演成基础相关，得到的正是那条递增曲线——从0.10单调爬到0.68，反演误差低于1e-16，说明求解本身没问题。第二层，用股权层的0.10去给其余档定价，误差立刻显形：3到6%档偏离1.13个百分点，6到9%档1.10个百分点，9到15%档0.77个百分点，越往高级层偏离越小但方向一致——单一相关系统性高估了高级层的损失。原因不难理解：股权层的价格主要被高频小损失决定，一个低相关就能拟合；高级层的价格完全由极端尾部决定，需要高得多的相关才能生成足够的联合违约。把两件事塞进一个参数，注定只能顾此失彼。实务里的 base correlation 曲线就是对这件事的承认：每个 detachment 单独校准一个相关，让曲线自己弯起来。

## 期限结构：中层比股权层敏感得多

第四个实验把期限从1年拉到10年，同时让边际违约率从0.5%升到4%、隐含相关从0.18升到0.38。

![实验四：相关期限结构与分层损失](/images/gaussian-copula-cdo-tranche/fig4_term_structure.png)

股权层的期望损失从0.097涨到0.405，放大4.2倍；夹层3到6%却从0.0031涨到0.167，放大54.3倍。两者差了一个数量级。这个对比揭示了一个容易被忽略的事实：股权层在短期限就已经承受了绝大部分损失，继续拉长期限只是把已经很高的损失再抬高一点；夹层则从几乎不会被击穿，慢慢变成有相当概率被吃掉。对交易台来说，这意味着期限越长的夹层，对违约率与相关的联合假设越敏感，定价误差也越容易被放大——这正是危机前大家低估中层风险的数学根源。

## 回收率与异质性：平均参数不等于平均价格

最后一个实验考察两个现实修正。第一，回收率从0升到60%时，股权层损失在低相关端从0.596降到0.267，在高相关端从0.056降到0.050——回收率保护股权层，但保护力度随相关升高而衰减，因为高相关下损失已经大到压倒一切，回收率那点差异变得无足轻重。

![实验五：回收率与异质违约率的影响](/images/gaussian-copula-cdo-tranche/fig5_recovery_heterogeneity.png)

第二，把组合拆成违约率0.5%与3.5%两半，各自的股权层损失是0.086与0.403，平均0.244；而把整个组合当成违约率2%的均质组合去算，得到0.281——异质拆分比平均参数近似低了3.7个百分点。差距来自分层损失函数的凸性：把高风险名字与低风险名字混在一起，再用平均违约率描述，等于人为制造了一批中等风险名字，它们恰好落在最容易击穿股权层的区间。这提醒实务工作者， heterogeneity 不是可以随手抹平的噪声，尤其当分层 payout 对损失分布的中段高度敏感时。

## 落到实盘的判断

把五个实验连起来，单因子高斯 Copula 的边界就清楚了。它的最大优点是解析可解——给定相关就能立刻得到整条损失分布，这让它在数据稀缺的年代成为唯一可行的工具。它的最大弱点也恰恰是这个优点：一个标量相关试图概括全部依赖结构，于是市场不得不用基础相关曲线、期限结构、不同分层独立校准这一整套补丁去救它。第一与第二个实验说明机制本身算得准；第三个实验说明单一参数喂不饱所有分层；第四个实验说明期限越长、中层对假设越敏感；第五个实验说明平均化参数会系统性扭曲分层价格。今天更稳健的做法是用 t-Copula 或藤 Copula 引入尾部依赖，用双因子模型区分全局与行业冲击，或者直接对损失分布做非参数建模。但无论用什么模型，这五个实验给出的诊断都值得保留：先看条件违约率曲线是否陡得合理，再检验解析价格与蒙特卡洛是否对得上，最后一定要逐档反演隐含参数——如果一条相关曲线弯得厉害，那就说明你最初那个「一个参数走天下」的假设已经破产了。

```python
# -*- coding: utf-8 -*-
"""One-factor Gaussian copula & CDO tranche pricing - five deterministic experiments.

Only numpy + scipy are used. All seeds fixed, no wall-clock fields in results.json.
  exp1: conditional default probability & loss distribution vs correlation;
  exp2: analytic (Gaussian quadrature) tranche expected loss vs Monte Carlo;
  exp3: base correlation skew - one rho cannot price all detaches;
  exp4: term structure of correlation across maturities;
  exp5: imperfect recovery / heterogeneous PD and the equity tranche leverage.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, beta as beta_dist

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "gaussian-copula-cdo-tranche")
os.makedirs(_OUT, exist_ok=True)
SEED = 20261218

# Gauss-Hermite nodes for E over the systematic factor M ~ N(0,1)
_NQ = 96
_xq, _wq = np.polynomial.hermite.hermgauss(_NQ)
_MQ = np.sqrt(2) * _xq
_WQ = _wq / np.sqrt(np.pi)


def cond_pd(F, rho, M):
    """P(default by horizon | systematic factor M)."""
    z = (norm.ppf(F) - np.sqrt(rho) * M) / np.sqrt(1 - rho)
    return np.clip(norm.cdf(z), 1e-9, 1 - 1e-9)


def tranche_loss_fraction(L, a, b):
    """Fraction of the [a,b] tranche notional that is wiped out."""
    return np.clip((L - a) / (b - a), 0.0, 1.0)


def expected_tranche_loss_quad(F, rho, R, a, b, N=125):
    """Exact E[tranche loss] by Gauss-Hermite over M + binomial over defaults."""
    q = cond_pd(F, rho, _MQ)
    q = np.clip(q, 0.0, 1.0)
    k = np.arange(N + 1)
    L = (1 - R) * k / N
    tl = tranche_loss_fraction(L, a, b)
    # E_M[ sum_k binomial(k|N,q(M)) * tl(k) ]
    from scipy.stats import binom
    pmf = binom.pmf(k[:, None], N, q[None, :])   # (N+1, NQ)
    return float(tl @ (pmf @ _WQ))


def expected_tranche_loss_mc(F, rho, R, a, b, N=125, nsim=400000, seed=SEED):
    rng = np.random.default_rng(seed)
    M = rng.normal(size=nsim)
    q = cond_pd(F, rho, M)
    D = rng.binomial(N, q)
    L = (1 - R) * D / N
    return float(np.mean(tranche_loss_fraction(L, a, b))), L


def exp1_conditional_defaults():
    F = 0.02
    Ms = np.linspace(-3, 3, 400)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for rho, col in [(0.0, "#2166ac"), (0.3, "#7b3294"), (0.7, "#b2182b")]:
        ax[0].plot(Ms, cond_pd(F, rho, Ms), color=col, label="rho=%.1f" % rho, lw=2)
    ax[0].set_xlabel("systematic factor M"); ax[0].set_ylabel("P(default | M)")
    ax[0].legend(); ax[0].grid(alpha=0.3); ax[0].set_title("Conditional PD steepens with rho")
    # loss distribution implied by quadrature over M (default count PMF)
    N = 125
    k = np.arange(30)
    for rho, col in [(0.0, "#2166ac"), (0.3, "#7b3294"), (0.7, "#b2182b")]:
        q = np.clip(cond_pd(F, rho, _MQ), 0, 1)
        from scipy.stats import binom
        pmf = binom.pmf(k[:, None], N, q[None, :])
        pr = pmf @ _WQ
        ax[1].plot(k, pr, "o-", color=col, label="rho=%.1f" % rho, ms=3)
    ax[1].set_xlabel("number of defaults (N=125)")
    ax[1].set_ylabel("probability")
    ax[1].legend(); ax[1].grid(alpha=0.3); ax[1].set_title("Loss dispersion grows with rho")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_conditional_pd.png"), dpi=130)
    plt.close(fig)
    q_at = {str(r): float(cond_pd(F, r, np.array([-2.0, 0.0, 2.0]))[1])
            for r in (0.0, 0.3, 0.7)}
    q_lo = {str(r): float(cond_pd(F, r, np.array([-2.0]))[0])
            for r in (0.0, 0.3, 0.7)}
    q_hi = {str(r): float(cond_pd(F, r, np.array([2.0]))[0])
            for r in (0.0, 0.3, 0.7)}
    return {"unconditional_PD": F, "rho_tested": [0.0, 0.3, 0.7],
            "conditional_pd_at_M0": q_at,
            "conditional_pd_at_M_minus2": q_lo,
            "conditional_pd_at_M_plus2": q_hi}


def exp2_quad_vs_mc():
    F, R, N = 0.02, 0.40, 125
    tranches = [(0.00, 0.03), (0.03, 0.06), (0.06, 0.09), (0.09, 0.15), (0.15, 1.00)]
    rho = 0.30
    quad = [expected_tranche_loss_quad(F, rho, R, a, b, N) for a, b in tranches]
    mc, Ls = expected_tranche_loss_mc(F, rho, R, tranches[0][0], tranches[0][1], N)
    mcs = []
    for a, b in tranches:
        m, _ = expected_tranche_loss_mc(F, rho, R, a, b, N, seed=SEED)
        mcs.append(m)
    # Monte Carlo loss distribution histogram (one seed)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax[0].bar([f"{a:.0%}-{b:.0%}" for a, b in tranches], quad,
              color="#2166ac", label="Gauss-Hermite quadrature")
    ax[0].bar([f"{a:.0%}-{b:.0%}" for a, b in tranches], mcs,
              color="#b2182b", alpha=0.55, label="Monte Carlo (400k)")
    ax[0].set_ylabel("expected tranche loss (fraction of tranche notional)")
    ax[0].legend(); ax[0].grid(alpha=0.3, axis="y")
    ax[0].set_title("Analytic vs Monte Carlo tranche loss")
    ax[1].hist(Ls, bins=np.linspace(0, 0.5, 60), density=True,
               color="#7f8c8d", alpha=0.8)
    ax[1].axvline(0.03, color="#b2182b", ls="--", label="3% attachment")
    ax[1].axvline(0.09, color="#2166ac", ls="--", label="9% attachment")
    ax[1].set_xlabel("portfolio loss fraction"); ax[1].set_ylabel("density")
    ax[1].legend(); ax[1].grid(alpha=0.3)
    ax[1].set_title("Simulated portfolio loss distribution")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_quad_vs_mc.png"), dpi=130)
    plt.close(fig)
    diffs = [abs(q - m) for q, m in zip(quad, mcs)]
    return {"F": F, "R": R, "N": N, "rho": rho,
            "tranches": [[a, b] for a, b in tranches],
            "quadrature_loss": quad, "monte_carlo_loss": mcs,
            "absolute_diffs": diffs, "max_diff": float(max(diffs)),
            "mean_loss_fraction": float(np.mean(Ls))}


def exp3_base_correlation_skew():
    F, R, N = 0.02, 0.40, 125
    detaches = [0.03, 0.06, 0.09, 0.15, 0.30]
    # "market" prices generated by rho varying with detach (skew)
    mkt_rho = [0.10, 0.22, 0.35, 0.52, 0.68]
    mkt_loss = [expected_tranche_loss_quad(F, mrho, R, 0.0, K, N)
                for mrho, K in zip(mkt_rho, detaches)]
    # invert: single rho that reproduces each market price for [0,K]
    grid = np.linspace(0.0, 0.95, 96)
    base_rho, inv_err = [], []
    for K, target in zip(detaches, mkt_loss):
        curve = [expected_tranche_loss_quad(F, r, R, 0.0, K, N) for r in grid]
        best = int(np.argmin([abs(c - target) for c in curve]))
        base_rho.append(float(grid[best]))
        inv_err.append(float(abs(curve[best] - target)))
    # flat rho fitted only to the 0-3% tranche, applied to all
    flat = base_rho[0]
    flat_loss = [expected_tranche_loss_quad(F, flat, R, 0.0, K, N)
                 for K in detaches]
    flat_err = [float(abs(fl - mk)) for fl, mk in zip(flat_loss, mkt_loss)]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax[0].plot(detaches, mkt_rho, "o-", color="#b2182b", label="true skew (market)")
    ax[0].plot(detaches, base_rho, "s--", color="#2166ac", label="implied base corr")
    ax[0].set_xlabel("detachment K"); ax[0].set_ylabel("correlation")
    ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].set_title("Base correlation rises with detachment")
    ax[1].bar(detaches, flat_err, color="#c0392b", alpha=0.8,
              label="flat rho from equity")
    ax[1].set_xlabel("detachment K"); ax[1].set_ylabel("absolute pricing error")
    ax[1].legend(); ax[1].grid(alpha=0.3, axis="y")
    ax[1].set_title("One rho cannot fit every tranche")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_base_correlation.png"), dpi=130)
    plt.close(fig)
    return {"detachments": detaches, "market_rho": mkt_rho,
            "market_loss": mkt_loss, "implied_base_rho": base_rho,
            "max_inversion_error": float(max(inv_err)),
            "flat_rho_from_equity": flat,
            "flat_rho_pricing_error": flat_loss,
            "flat_rho_absolute_error": flat_err,
            "max_error_excluding_fitted_equity": float(max(flat_err[1:])),
            "base_rho_monotone_increasing": bool(all(
                base_rho[i] < base_rho[i + 1] for i in range(len(base_rho) - 1)))}


def exp4_term_structure():
    # same 5y PD but different implied correlations by maturity
    mats = [1, 3, 5, 7, 10]
    Fs = [0.005, 0.012, 0.020, 0.028, 0.040]
    rhos = [0.18, 0.24, 0.30, 0.34, 0.38]
    R, N = 0.40, 125
    eq = [expected_tranche_loss_quad(F, r, R, 0.0, 0.03, N)
          for F, r in zip(Fs, rhos)]
    mezz = [expected_tranche_loss_quad(F, r, R, 0.03, 0.06, N)
            for F, r in zip(Fs, rhos)]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax[0].plot(mats, rhos, "o-", color="#c0392b", label="implied correlation")
    ax[0].set_xlabel("maturity (years)"); ax[0].set_ylabel("correlation")
    ax[0].grid(alpha=0.3); ax[0].legend(); ax[0].set_title("Correlation term structure")
    ax[1].plot(mats, eq, "s-", color="#2166ac", label="equity 0-3%")
    ax[1].plot(mats, mezz, "^-", color="#7b3294", label="mezzanine 3-6%")
    ax[1].set_xlabel("maturity (years)"); ax[1].set_ylabel("expected loss")
    ax[1].grid(alpha=0.3); ax[1].legend(); ax[1].set_title("Tranche loss vs maturity")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_term_structure.png"), dpi=130)
    plt.close(fig)
    return {"maturities": mats, "PD_by_maturity": Fs,
            "correlation_by_maturity": rhos,
            "equity_loss": eq, "mezzanine_loss": mezz,
            "equity_loss_1y_to_10y": float(eq[-1] / eq[0]),
            "mezz_loss_1y_to_10y": float(mezz[-1] / mezz[0])}


def exp5_recovery_heterogeneity():
    F, N = 0.02, 125
    Rs = [0.0, 0.20, 0.40, 0.60]
    grid = np.linspace(0.01, 0.95, 95)
    # equity tranche loss vs correlation for different recoveries
    curves = []
    for R in Rs:
        curves.append([expected_tranche_loss_quad(F, r, R, 0.0, 0.03, N)
                       for r in grid])
    # heterogeneous PD: split portfolio into two halves with different PDs
    Fs = [0.005, 0.035]
    R = 0.40
    mix = [expected_tranche_loss_quad(F, 0.30, R, 0.0, 0.03, 62)
           for F in Fs]
    mix_avg = float(np.mean(mix))
    homo = expected_tranche_loss_quad(np.mean(Fs), 0.30, R, 0.0, 0.03, N)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for R, curve, col in zip(Rs, curves, ["#2166ac", "#7b3294", "#c0392b", "#7f8c8d"]):
        ax[0].plot(grid, curve, color=col, label="recovery %.0f%%" % (R * 100))
    ax[0].set_xlabel("correlation rho"); ax[0].set_ylabel("equity loss")
    ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].set_title("Higher recovery protects equity")
    ax[1].bar(["low-PD half", "high-PD half", "homogeneous avg PD"],
              [mix[0], mix[1], homo], color=["#2166ac", "#c0392b", "#7f8c8d"])
    ax[1].set_ylabel("equity tranche loss")
    ax[1].grid(alpha=0.3, axis="y")
    ax[1].set_title("Heterogeneous PD vs averaged PD")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_recovery_heterogeneity.png"), dpi=130)
    plt.close(fig)
    return {"recoveries": Rs, "rho_grid_endpoints": [float(grid[0]), float(grid[-1])],
            "equity_loss_at_rho_0_01": [float(c[0]) for c in curves],
            "equity_loss_at_rho_0_95": [float(c[-1]) for c in curves],
            "heterogeneous_PD": Fs,
            "equity_loss_low_PD": float(mix[0]),
            "equity_loss_high_PD": float(mix[1]),
            "heterogeneous_average_loss": mix_avg,
            "homogeneous_average_PD_loss": homo,
            "heterogeneity_gap": float(mix_avg - homo)}


def main():
    results = {"exp1": exp1_conditional_defaults(),
               "exp2": exp2_quad_vs_mc(),
               "exp3": exp3_base_correlation_skew(),
               "exp4": exp4_term_structure(),
               "exp5": exp5_recovery_heterogeneity()}
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

