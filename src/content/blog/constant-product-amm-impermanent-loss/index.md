---
title: "恒定乘积做市商与无常损失：把流动性提供看成持续卖出波动率，为什么手续费要跨过一道门槛才补得上再平衡的损失、集中流动性又把哪类风险放大了"
description: "自动做市商的恒定乘积曲线 x·y=k 逼着流动性提供者永不停歇地高卖低买，代价就是一个叫无常损失的缺口。本文从储备曲线推出 LP 价值恒等于 2√(kP)，证明相对持有不动的损失只取决于期末价格比 r：2√r/(1+r)−1 却把 r=2 与 r=1/2 一视同仁。三十万条几何布朗路径把公式验证到 5.6e-16 的精度，损失随波动率单调放大。接着算清一笔经济账：手续费收入随波动率线性增长，无常损失却按方差二次增长，两者交叉在 sigma=0.48，低于它做市赚钱、高于它越活跃亏得越多。最后看集中流动性——把资金压进正负 10% 的窄区间，资本效率翻到 20.4 倍，可价格一年内跑出区间的概率也高达 87.3%，效率与出局风险是一枚硬币的两面。附完整代码与五张实测图。"
publishDate: '2026-12-17T11:35:00Z'
tags:
  - 量化
  - 做市商
  - 无常损失
  - DeFi
language: zh
difficulty: advanced
image: /images/constant-product-amm-impermanent-loss/fig1_il_curve.png
---

去中心化交易所里有一笔看起来稳赚的生意：把两种币按比例存进资金池，替别人撮合交易，每笔都抽 0.3% 的手续费。可真正做过的人都知道一个扎心的现象——行情涨了一倍，你账面上的币却比一开始就拿住不动少了约 5.7%。这不是手续费没收到，而是恒定乘积这条曲线逼你做的事：价格每涨一点，你就得卖出一点上涨的资产、买入下跌的资产。用期权的话说，你卖出了波动率，收的是权利金，付的是 gamma 亏损。本文把这笔账从曲线方程开始算到底，看看手续费究竟要多少才补得上，以及把资金挤进窄区间是放大了收益还是放大了出局风险。

## 恒定乘积曲线逼你不断再平衡

先说清楚资金池的约束。恒定乘积做市商要求两种储备量的乘积永远是常数：x·y=k。当市场价格（用代币 y 计价的代币 x 价格）是 P 时，池子必须满足边际价格等于 P，也就是 y/x=P。两个方程联立，立刻解出储备量随价格走的路径：x=√(k/P)，y=√(kP)。价格涨，x 必然减少、y 必然增加——池子自动在卖 x 买 y，而且每一步都是逆着方向做。

把两份储备按市价折算，LP 的净值 V=P·x+y=√(kP)+√(kP)=2√(kP)。这个简洁的结果是关键：LP 价值正比于价格的平方根。作为对照，如果你一开始买入 x₀、y₀ 两份币就锁进钱包不动（HODL），期末市价是 P·x₀+y₀，随价格线性增长。平方根跑不赢线性，这就是无常损失的数学根源。注意净值只依赖期末这一个价格，与中间怎么走无关——这条性质让后面的闭式推导成立。

![无常损失只取决于期末价格比](/images/constant-product-amm-impermanent-loss/fig1_il_curve.png)

## 一个只认比值、不认方向的损失公式

设期末价格比 r=P₁/P₀。LP 相对 HODL 的损失为 2√r/(1+r)−1，这是个恒不大于零的量，等号仅在 r=1 时成立。第一张图把这条曲线画出来，最反直觉的一点写在图上：r=2 和 r=0.5 的损失完全相同，都是 −5.72%；涨一倍和跌一半，对做市商是对称的伤害。r=4 时损失扩大到 −20%。这条曲线下方没有任何区域能翻正——只要价格偏离初始点，做市就注定跑输持有，区别只是偏离多少。

公式不只是纸面推导。我用三十万条几何布朗路径做了逐条核对：对每条路径的期末价格，直接算 LP 净值与 HODL 净值之比，再和闭式公式比，最大偏差只有 5.6e-16，是浮点精度的极限。平均下来，在 60% 年化波动下做市一年，无常损失约 4.1%。这个验证很重要，因为它说明上面的平方根结论不是某个近似假设的产物，而是恒定乘积机制的精确后果。

值得把这条曲线和期权世界的 delta 对冲放一起看，直觉会更牢。一个持续做 delta 中性对冲的投资者，也在不停地高抛低吸，他的亏损来自标的的已实现波动率超过他收进去的隐含波动率。恒定乘积 LP 做的是同一件事，只是它的对冲比率被曲线锁死成净值对价格导数 dV/dP=√(k/P)，无法像期权那样按波动率预期调整。这个导数随价格下跌而变大，意味着越跌时池子买入得越多，仓位越往跌的方向堆——这正是负 gamma 的特征。所以无常损失和 gamma 亏损不是两个概念，是同一个东西在两种市场结构里的两种叫法。理解了这一点，就能明白为什么手续费本质上是在卖波动率的权利金：市场越平静，这份权利金越安全；越颠簸，gamma 亏损越凶。

## 损失随方差长大，手续费却随波动率长大

![损失随已实现方差放大](/images/constant-product-amm-impermanent-loss/fig2_variance_growth.png)

第二张图扫描波动率从 0.2 到 1.0：无常损失的期望随波动率单调上升，0.2 时约 0.6%，1.0 时已经超过 11%。小波动区里它贴近 −σ²T/8 这条二次近似，波动一大近似就开始低估真实损失——因为平方根净值在极端价格处的弯曲比二阶项更狠。这一条先记住：无常损失大致按方差走。

再看收入端。手续费收入等于费率乘以换手率，而换手率本身随波动率增长——行情越颠簸，交易越活跃。把换手率设成波动率的线性函数（每年换手 = 20·σ），那么手续费收入就随 σ 线性增长。一端线性、一端二次，注定有个交叉点。第三张图把它画出来：费率 0.3% 的池子，两条线在 σ=0.48 处相交，这正好是解析解 8·费率·换手系数。低于 0.48，手续费跑赢无常损失，做市是门好生意；高于 0.48，波动越剧烈亏得越多，最活跃的池子反而最伤 LP。这解释了一个常见困惑：为什么有些交易极其火爆的池子，LP 长期依然赚不到钱。

![手续费与无常损失的交叉点](/images/constant-product-amm-impermanent-loss/fig3_fee_breakeven.png)

## 集中流动性：效率与出局风险是一枚硬币

![窄区间的资本效率与出局概率](/images/constant-product-amm-impermanent-loss/fig4_concentrated_range.png)

既然资金铺在整条价格曲线上太浪费，能不能只铺在价格大概率待着的地方？这就是集中流动性的想法：只在 [P₀(1−c), P₀(1+c)] 这个区间里提供流动性，价格跑出区间就停止做市、全仓变成单边资产。第四张图给出效率公式 1/[1−(√(1−c)+1/√(1+c))/2]：区间压到正负 10%，同样的资金等效深度放大到 20.4 倍，是散户也能和做市商竞争的关键。但代价画在同一张图的另一条轴上：在 60% 波动下，价格一年内跑出正负 10% 区间的概率高达 87.3%；放宽到正负 20%，效率降到 10.4 倍，出局概率仍有 74.4%。窄区间让你在大部分时间赚到几十倍手续费，一旦突破就彻底踏空后续的手续费流，还满手接住跌下去的那种资产。集中流动性没有消灭无常损失，只是把它压缩到更频繁、更集中的出局事件里。

## 一条路径上的动态对照

![单条路径上 LP 与 HODL 的动态对照](/images/constant-product-amm-impermanent-loss/fig5_path_lp_vs_hodl.png)

第五张图把一年的价格路径和两种净值放在一起看。LP 净值永远贴在 HODL 下方，两者的缝隙在价格远离起点时张开，价格回到起点时又闭合——这正是无常损失可逆性的直观展示：只要价格回归，做市的亏损会自己补回来。但现实中资金有时间成本，价格也未必回来，这条缝隙就是持续卖出波动率的真实代价。把手续费加回来之后，LP 净值曲线会在缝隙里被抬高，能否翻过 HODL 那条线，取决于前面算的那道交叉点——波动率低时手续费填得满缝隙，波动率高时填不满。

还有一个容易被忽略的点：这里的损失是相对 HODL 的机会成本，不是 LP 净值的绝对亏损。即使无常损失是 −5.7%，只要两种币本身都涨了，LP 的绝对净值仍然是增长的，只是长得比拿住不动慢。这也是为什么很多人对无常损失没有痛感——它的计价基准是一个没被选择的参照系。真正需要警惕的是相对基准的长期拖累：如果每年都被拖掉几个百分点，复利多年之后，LP 与 HODL 之间的差距会大到无法用几笔手续费弥补。

工程上有两个坑值得记下。一是净值公式对价格为正有要求，模拟路径必须用几何布朗而不是加性布朗，否则价格可以走到负数、平方根直接报错。二是手续费收入与无常损失的量纲要对齐，二者都必须写成相对年初净值的年化率，否则交叉点会算错一个数量级。下面给出完整可运行代码，把所有数字打成一份 JSON，与文中逐项对应。

```python
#!/usr/bin/env python3
"""Constant-product AMM & impermanent loss: LP vs HODL, fee break-even,
concentrated-liquidity range risk. Deterministic computation, one JSON to stdout.
"""
import json
import os
import numpy as np
from scipy.stats import norm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 20261217
P0 = 1.0                      # initial pool price (token_y per token_x)
X0 = 1000.0                   # initial token_x reserve
Y0 = 1000.0                   # initial token_y reserve (k = X0*Y0)
K = X0 * Y0
MU = 0.10                     # real-world drift of price
T = 1.0                       # one year horizon
NPATH = 300000                # Monte Carlo paths
FEE_TIER = 0.003              # 0.30% swap fee

IMGDIR = "public/images/constant-product-amm-impermanent-loss"


def reserves_at_price(P):
    """Constant-product invariant x*y=k, price P=y/x -> x=sqrt(k/P), y=sqrt(kP)."""
    x = np.sqrt(K / P)
    y = np.sqrt(K * P)
    return x, y


def il_closed_form(r):
    """Impermanent loss (relative to HODL) for terminal price ratio r=P1/P0."""
    return 2.0 * np.sqrt(r) / (1.0 + r) - 1.0


def simulate_terminal_prices(sig, n, seed):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n)
    return P0 * np.exp((MU - 0.5 * sig ** 2) * T + sig * np.sqrt(T) * Z)


def lp_value(P):
    """LP mark-to-market in token_y units at price P."""
    x, y = reserves_at_price(P)
    return P * x + y


def hodl_value(P):
    return P * X0 + Y0


def main():
    result = {}

    # ---- 1. closed-form IL at representative price ratios ----
    ratios = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 3.00, 4.00]
    il_cf = [il_closed_form(r) for r in ratios]
    result["il_price_ratios"] = ratios
    result["il_closed_form"] = [float(v) for v in il_cf]
    result["il_at_2x"] = float(il_closed_form(2.0))
    result["il_at_4x"] = float(il_closed_form(4.0))
    result["il_at_half"] = float(il_closed_form(0.5))

    # ---- 2. Monte Carlo verify IL formula: LP/HODL ratio equals 2 sqrt(r)/(1+r) ----
    sig_mc = 0.60
    PT = simulate_terminal_prices(sig_mc, NPATH, SEED)
    rT = PT / P0
    vlp = lp_value(PT)
    vhodl = hodl_value(PT)
    realized_rel = vlp / vhodl - 1.0
    pred_rel = il_closed_form(rT)
    max_gap = float(np.max(np.abs(realized_rel - pred_rel)))
    result["mc_il_max_gap"] = max_gap
    result["mc_sig"] = sig_mc
    result["mc_mean_il"] = float(np.mean(realized_rel))
    assert max_gap < 1e-10, f"IL 公式与模拟不符 {max_gap}"

    # ---- 3. expected IL grows with variance  sigma^2*T/8 ----
    # E[IL] over GBM: integral of IL(r) phi(.). Approx -sigma^2 T /8 for small sigma.
    sig_grid = [0.2, 0.4, 0.6, 0.8, 1.0]
    mean_il_mc = []
    approx_il = []
    for s in sig_grid:
        PTs = simulate_terminal_prices(s, 120000, SEED + 1)
        rs = PTs / P0
        mean_il_mc.append(float(np.mean(il_closed_form(rs))))
        approx_il.append(float(-s ** 2 * T / 8.0))
    result["sig_grid"] = sig_grid
    result["mean_il_mc"] = mean_il_mc
    result["il_var_approx"] = approx_il

    # ---- 4. fee break-even: fee income (linear in sigma via turnover) vs IL (quadratic) ----
    # gross fee yield per year = FEE_TIER * turnover, turnover = kappa*sigma (volume/TVL)
    kappa = 20.0
    sig_fe = np.linspace(0.05, 1.20, 100)
    fee_yield = FEE_TIER * kappa * sig_fe
    il_var = sig_fe ** 2 * T / 8.0
    be_sig = 8.0 * FEE_TIER * kappa / T   # analytic break-even sigma
    result["fee_tier"] = FEE_TIER
    result["turnover_kappa"] = kappa
    result["breakeven_sig"] = float(be_sig)
    result["fee_curve_sig"] = [float(v) for v in sig_fe[::10]]
    result["fee_curve_yield"] = [float(v) for v in fee_yield[::10]]
    result["fee_curve_il"] = [float(v) for v in il_var[::10]]

    # ---- 5. concentrated liquidity: capital efficiency vs range-out probability ----
    # symmetric range [P0(1-c), P0(1+c)]; efficiency = 1/(1-(sqrt(1-c)+1/sqrt(1+c))/2)
    cs = [0.05, 0.10, 0.20, 0.30, 0.50, 0.70]
    eff = []
    p_out = []
    sig_c = 0.60
    for c in cs:
        e = 1.0 / (1.0 - (np.sqrt(1.0 - c) + 1.0 / np.sqrt(1.0 + c)) / 2.0)
        eff.append(float(e))
        lo, hi = P0 * (1.0 - c), P0 * (1.0 + c)
        zlo = (np.log(lo / P0) + 0.5 * sig_c ** 2 * T) / (sig_c * np.sqrt(T))
        zhi = (np.log(hi / P0) + 0.5 * sig_c ** 2 * T) / (sig_c * np.sqrt(T))
        p_out.append(float(norm.cdf(zlo) + 1.0 - norm.cdf(zhi)))
    result["conc_range_c"] = cs
    result["conc_efficiency"] = eff
    result["conc_sig"] = sig_c
    result["conc_p_out"] = p_out
    result["eff_at_10pct"] = eff[1]
    result["p_out_at_10pct"] = p_out[1]
    result["eff_at_20pct"] = eff[2]
    result["p_out_at_20pct"] = p_out[2]

    os.makedirs(IMGDIR, exist_ok=True)
    with open(f"{IMGDIR}/results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result))

    # ---------------- figures ----------------
    # fig1: IL curve
    fig, ax = plt.subplots(figsize=(9, 4.8))
    rr = np.linspace(0.25, 4.0, 400)
    ax.plot(rr, il_closed_form(rr) * 100, lw=2.2, color="#2166ac")
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(1, color="grey", ls="--", lw=0.8)
    for r0 in [0.5, 2.0, 4.0]:
        ax.plot(r0, il_closed_form(r0) * 100, "o", color="#b2182b")
        ax.annotate(f"r={r0:g}: {il_closed_form(r0)*100:.1f}%",
                    (r0, il_closed_form(r0) * 100), textcoords="offset points",
                    xytext=(6, 6), fontsize=9)
    ax.set_xlabel("terminal price ratio  r = P1/P0")
    ax.set_ylabel("impermanent loss vs HODL (%)")
    ax.set_title("Divergence loss depends only on terminal price ratio")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig1_il_curve.png", dpi=110); plt.close(fig)

    # fig2: expected IL vs sigma, MC vs variance approximation
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(sig_grid, np.array(mean_il_mc) * 100, "o-", lw=2, color="#2166ac", label="Monte Carlo E[IL]")
    ax.plot(sig_grid, np.array(approx_il) * 100, "s--", lw=2, color="#b2182b", label="-sigma^2 T / 8")
    ax.set_xlabel("annual volatility sigma"); ax.set_ylabel("expected IL (%)")
    ax.set_title("Divergence loss grows with realized variance")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig2_variance_growth.png", dpi=110); plt.close(fig)

    # fig3: fee break-even
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(sig_fe, fee_yield, lw=2.2, color="#4d9221", label="fee yield = 0.3% x 20 sigma")
    ax.plot(sig_fe, il_var, lw=2.2, color="#b2182b", label="IL = sigma^2 / 8")
    ax.axvline(be_sig, color="k", ls="--", lw=1)
    ax.annotate(f"break-even sigma={be_sig:.2f}", (be_sig, 0.05),
                textcoords="offset points", xytext=(6, 0), fontsize=9)
    ax.set_xlabel("annual volatility sigma"); ax.set_ylabel("annual rate")
    ax.set_title("Fee income is linear in volatility, IL is quadratic")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig3_fee_breakeven.png", dpi=110); plt.close(fig)

    # fig4: concentrated liquidity efficiency vs out probability
    fig, ax1 = plt.subplots(figsize=(9, 4.8))
    ax1.plot(cs, eff, "o-", lw=2, color="#2166ac", label="capital efficiency")
    ax1.set_xlabel("range half-width c (range = P0[1-c, 1+c])")
    ax1.set_ylabel("capital efficiency (x)", color="#2166ac")
    ax2 = ax1.twinx()
    ax2.plot(cs, p_out, "s--", lw=2, color="#b2182b", label="P(exit range)")
    ax2.set_ylabel("P(price exits range)", color="#b2182b")
    ax1.set_title("Narrower range = more efficiency, more exit risk (sigma=0.6)")
    ax1.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig4_concentrated_range.png", dpi=110); plt.close(fig)

    # fig5: one sample path, LP vs HODL
    rng = np.random.default_rng(SEED + 7)
    nstep = 252
    dt = T / nstep
    sig_path = 0.60
    Z = rng.standard_normal(nstep)
    logP = np.log(P0) + np.cumsum((MU - 0.5 * sig_path ** 2) * dt + sig_path * np.sqrt(dt) * Z)
    Ppath = np.exp(logP)
    lp = lp_value(Ppath) / lp_value(P0)
    hodl = hodl_value(Ppath) / hodl_value(P0)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(Ppath, lp, lw=2, color="#2166ac", label="LP value (relative)")
    ax.plot(Ppath, hodl, lw=2, color="#b2182b", label="HODL value (relative)")
    ax.axhline(1, color="grey", lw=0.8)
    ax.set_xlabel("simulated price P"); ax.set_ylabel("value / initial")
    ax.set_title("LP always trails HODL when price diverges")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig5_path_lp_vs_hodl.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
```

