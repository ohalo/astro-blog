---
title: "分位数对冲与成功概率最大化：用 Föllmer-Leukert 定理在给定初始资本下把对冲成功当成事件来优化，为什么它比超对冲便宜、又在测度切换里藏着一个反直觉的结论"
description: "超对冲要求初始资本等于最坏情形的复制成本，可很多时候你只有它的一小部分，却仍希望尽量别在对冲上失手。分位数对冲把这件事变成一个优化：在成本预算内挑一组路径，让对冲成功的概率最大。本文用平值看涨期权做实验：超对冲成本 12.336，当资本只有它的 10% 时分位数对冲成功概率仍有 0.622，而静态 delta 对冲只有 0.082；资本到 50% 时是 0.860 对 0.391，全程压在对手上方且接近 1 的上界。修正后的期权成本与预算逐档精确对齐。更反直觉的是同一成功集合在物理测度下的概率 0.860 低于风险中性测度的 0.885——真实漂移更高反而拉低了成功率。附完整代码与五张实测图。"
publishDate: '2026-12-17T11:05:00Z'
tags:
  - 量化
  - 对冲
  - 分位数对冲
  - 风险管理
language: zh
difficulty: advanced
image: /images/quantile-hedging-contingent-claim/fig1_success_set.png
---

对冲的目标是让到期财富覆盖赔付，超对冲把标准定到了极致：无论标的走到哪里都覆盖得住，代价是初始资本必须等于最坏情形的复制成本。可现实里资本常常不够。一个平值看涨期权的超对冲成本是 12.336，如果你手里只有 1.2，是不是只能放弃对冲、听天由命？分位数对冲给出一个更聪明的答案：不追求覆盖所有路径，而是在预算内挑出一组"最值得保住"的路径，把成功覆盖的概率顶到最大。它的理论骨架是 Föllmer-Leukert 定理，本文把它落到可运行的数值实验里，顺带挖出一个关于测度的反直觉结论。

## 把对冲成功写成一个事件

先定义什么叫成功。设期权到期赔付 H=(S_T−K)⁺，对冲组合到期财富 V_T。成功就是事件 A={V_T≥H}，成功概率是 P(A)——注意这里的 P 是真实世界的物理测度，不是定价用的风险中性测度，这一点后面会变得关键。

超对冲对应 A 等于全集，成功概率 1，成本也最高。分位数对冲放宽这一步：允许 A 不是全集，只要在 A 发生的位置上组合能覆盖赔付即可，代价是 A 之外的路径会失手。问题于是变成——给定一笔少于超对冲成本的资本 V₀，怎么选 A 才能让 P(A) 最大？

Föllmer-Leukert 定理的结论干脆得惊人：最优的 A 具有阈值结构，等于把赔付 H 从小到大排序、取最小的那一段。直觉是赔付小的路径"便宜"，用同样的预算能保住更多条。把修正后的赔付 H·1_A 拿去定价，让它的成本正好等于 V₀，就定出了阈值。这就是全部的机制。下面代码里 `quantile_success` 做的正是这件事：在风险中性路径上按赔付排序、累加成本直到用尽预算，得到阈值，再回到物理路径上数有多少比例落在阈值内。

![50% 资本下的成功集合](/images/quantile-hedging-contingent-claim/fig1_success_set.png)

第一张图把这个阈值画了出来。资本取超对冲的一半时，成功集合是 S_T 小于等于约 137.5 的那一段（绿色阴影），赔付在 37.5 以内的路径都被保住，只有极端的深实值尾部被放弃。红色虚线就是这条分界线。

## 分位数对冲全程压着静态 delta 对冲

光有定理不够，得看它到底比朴素做法强多少。对照组选一个最常见的"半吊子"对冲：期初按 Black-Scholes 的 delta 买入标的数量，之后不再调整。初始资本不足时，这个组合的到期财富是 V₀+delta₀·(S_T−S₀)，覆盖不了赔付的路径就是失手。它看似专业，实则有结构性缺陷——delta 对冲依赖连续再平衡，只建一次仓等于把凸性风险完全暴露。

![成功概率对资本比例](/images/quantile-hedging-contingent-claim/fig2_success_vs_capital.png)

第二张图是核心结果。横轴是资本占超对冲成本的比例，纵轴是成功概率。绿色实线是分位数对冲，红色虚线是静态 delta 对冲，黑色点线是对角参考。在 10% 资本这一档，分位数对冲的成功概率是 0.622，静态 delta 只有 0.082，差了七倍多；50% 资本时是 0.860 对 0.391；即便到 100%，静态 delta 也只有 0.687——因为一次性建仓的财富曲线根本追不上赔付的凸性，资本再多也补不回结构性错误。分位数对冲则随着资本增加稳步逼近 1，满资本时达到 0.9999。它全程位于对角线之上，意味着用 x 比例的成本能换到超过 x 的成功概率，这正是"把钱花在刀刃上"的量化含义。

## 成本预算有没有被真正守住

分位数对冲的理论保证建立在"修正赔付的成本恰好等于给定资本"上，这条约束在数值实现里必须逐档验证，否则优化就是空谈。第三张图做这件事：横轴是目标资本，纵轴是修正赔付在风险中性路径上实际算出来的成本。

![修正赔付成本对目标资本](/images/quantile-hedging-contingent-claim/fig3_cost.png)

蓝点与黑色对角线几乎完全重合：10% 资本 1.234 的目标对应 1.234 的实际成本，50% 对应 6.168，100% 对应 12.336，逐档精确。这说明阈值搜索没有偷跑预算——每一分钱都换成了对应路径上的赔付承诺，没有浪费也没有超支。值得注意的是满资本档：此时阈值升到最高赔付 162.8，几乎全集都进成功集合，成本自然回到完整的 Black-Scholes 价格 12.336，分位数对冲退化成超对冲，与理论预期一致。

![成功阈值对资本比例](/images/quantile-hedging-contingent-claim/fig4_threshold.png)

第四张图把这条阈值随资本的变化画出来：从 10% 时的赔付 13.6，平滑升到 50% 时的 37.5，再到 80% 时的 61.5，最后在满资本时跳到 162.8。前半段近似线性，后半段陡升，因为要覆盖尾部极端赔付的成本是凸的——越往右，多保一条路径要花的钱越多。这也解释了成功率曲线的形状：前期资本投入换来的成功概率增长快，后期越来越慢。

## 和另外几种部分对冲的关系

读者可能会拿它和止损、保护性看跌、效用最大化对冲作比较，这里理清三者的分工。止损是在路径上设触发线、跌破就减仓，它改变的是组合本身，优化的是回撤而非成功概率；分位数对冲不动组合的动态，只在期初挑定要覆盖哪一组终值，是一个静态的终值选择问题。保护性看跌则是花一笔权利金买下保底，本质是用另一个期权把赔付曲线补平，成本固定而覆盖全面，无法按预算灵活伸缩。效用最大化对冲引入对数或幂效用函数，把失手程度连续地计入目标，得到的仓位和分位数对冲不同——后者对成功与失手之间划一条硬线，线内多赚多少不加分，线外亏多少也不额外惩罚。三种方法没有谁绝对优越：如果你的损失厌恶是连续的，效用框架更贴合；如果你只关心"能不能交差"这个二元结果，分位数对冲的目标函数才是对味的。

## 一个反直觉的测度结论

最后这节是全篇最容易踩坑的地方。定理里的成功概率 P(A) 用的是物理测度，而阈值是用风险中性测度定出来的——两者不是一回事。很多人顺手就用风险中性概率去报告成功率，结果会系统性偏差。

![物理测度与风险中性测度的成功率](/images/quantile-hedging-contingent-claim/fig5_rn_vs_physical.png)

第五张图在 50% 资本这一档把两种概率并排：风险中性测度下成功概率是 0.885，物理测度下只有 0.860。方向可能和直觉相反——本文设真实漂移 8% 高于无风险利率 5%，标的在物理世界里涨得更快，于是落在"低赔付成功集合"里的路径反而更少，成功率被拉低。反过来说，如果真实漂移低于无风险利率，物理成功率会高于风险中性值。这个差异不是数值噪声，而是测度切换的必然：定价用风险中性是为了无套利，衡量真实成功率必须使用物理测度，把两者混用会让你对自己对冲的稳健性产生错误判断。

## 工程细节与适用边界

实现上有两个坑。一是排序必须稳定：赔付相等的路径在阈值边界上会成批出现，用不稳定排序会让成本累加出现抖动，阈值搜索的结果对路径顺序敏感。二是要把成功概率和成本分开算——成本在风险中性路径上估，成功率在物理路径上估，用同一批路径会把测度差异抹掉，得到看似更漂亮却错误的结果。适用边界也要说清：分位数对冲依赖一个能算得出条件期望的定价模型，在无法给出无套利价格的市场里，阈值结构不再成立；它优化的是"成功与否"这个零一损失，对成功之后财富超赔多少完全不在意，如果更关心失手时的亏损幅度，应当换成条件风险价值一类的目标。

```python
#!/usr/bin/env python3
"""Quantile hedging (Folmer-Leukert): maximize success probability under capital
constraint. Deterministic computation, one JSON object to stdout.
"""
import json
import numpy as np
from scipy.stats import norm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ---------------- market parameters ----------------
SEED = 20261217
S0 = 100.0
R = 0.05
SIG = 0.25
T = 1.0
K = 100.0                     # ATM call
NP = 400000                   # Monte Carlo paths
MU_REAL = 0.08                # real-world drift

IMGDIR = "public/images/quantile-hedging-contingent-claim"


def simulate(seed, mu):
    """Simulate ST under a measure with log-return drift mu."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(NP)
    ST = S0 * np.exp((mu - 0.5 * SIG ** 2) * T + SIG * np.sqrt(T) * Z)
    return ST, Z


def bs_call_price(S, K, r, sig, T):
    s = sig * np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sig ** 2) * T) / s
    d2 = d1 - s
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def delta0_call():
    s = SIG * np.sqrt(T)
    d1 = (np.log(S0 / K) + (R + 0.5 * SIG ** 2) * T) / s
    return float(norm.cdf(d1))


def quantile_success(ST_real, ST_q, capital, d0):
    """Folmer-Leukert: max P(A) s.t. cost of H*1_A <= capital.

    Optimal set A = {H <= c}. Choose threshold c from the risk-neutral paths:
    rank H ascending, cumulate risk-neutral cost e^{-rT}*H/N until it exhausts
    capital. Then evaluate success P(A) on the physical paths (H_real <= c),
    and report the realized risk-neutral cost on the selected RN paths.
    """
    Hq = np.maximum(ST_q - K, 0.0)
    df = np.exp(-R * T)
    order = np.argsort(Hq, kind="stable")
    Hs = Hq[order]
    cost_cum = df * np.cumsum(Hs) / NP
    n_sel = int(np.searchsorted(cost_cum, capital))
    n_sel = min(max(n_sel, 0), NP)
    c = float(Hs[n_sel - 1]) if n_sel > 0 else 0.0
    realized_cost = df * Hs[:n_sel].sum() / NP
    # physical success: fraction of real paths whose payoff <= c
    Hp = np.maximum(ST_real - K, 0.0)
    success_prob = float(np.mean(Hp <= c + 1e-12))
    # naive static delta hedge: wealth = capital + d0*(ST - S0)
    W = capital + d0 * (ST_real - S0)
    prob_naive = float(np.mean(W >= Hp))
    return success_prob, prob_naive, c, float(realized_cost)


def main():
    ST_q, _ = simulate(SEED, R)
    ST_p, _ = simulate(SEED + 1, MU_REAL)

    bs_price = bs_call_price(S0, K, R, SIG, T)
    super_price = bs_price
    d0 = delta0_call()

    caps_frac = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00]
    prob_q = []
    prob_naive = []
    realized_costs = []
    thresholds = []

    for frac in caps_frac:
        capital = frac * super_price
        p, pn, c, cost = quantile_success(ST_p, ST_q, capital, d0)
        prob_q.append(p)
        prob_naive.append(pn)
        realized_costs.append(cost)
        thresholds.append(c)

    idx05 = caps_frac.index(0.50)
    c05 = thresholds[idx05]
    H_q = np.maximum(ST_q - K, 0.0)
    H_p = np.maximum(ST_p - K, 0.0)
    p_rn05 = float(np.mean(H_q <= c05 + 1e-12))
    p_phys05 = float(np.mean(H_p <= c05 + 1e-12))

    result = {
        "bs_price": float(bs_price),
        "superhedge_price": float(super_price),
        "delta0": d0,
        "mu_real": MU_REAL,
        "caps_frac": caps_frac,
        "prob_quantile": prob_q,
        "prob_naive": prob_naive,
        "realized_cost": realized_costs,
        "threshold_H": thresholds,
        "p_phys_05": p_phys05,
        "p_rn_05": p_rn05,
        "n_paths": NP,
    }

    import os
    os.makedirs(IMGDIR, exist_ok=True)
    with open(f"{IMGDIR}/results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result))

    # ---------------- figures ----------------
    # fig1: payoff and success set at 50% capital
    fig, ax = plt.subplots(figsize=(9, 4.6))
    xs = np.linspace(60, 170, 300)
    ax.plot(xs, np.maximum(xs - K, 0), color="#2166ac", lw=2, label="payoff H")
    c_st = K + c05
    ax.axvspan(60, c_st, color="#4d9221", alpha=0.2, label=f"success ST<={c_st:.1f}")
    ax.axvline(c_st, color="#b2182b", ls="--", lw=1.5, label=f"c-ST={c_st:.1f}")
    ax.set_xlabel("ST"); ax.set_ylabel("payoff")
    ax.set_title("Quantile hedge: success set at 50% of superhedging cost")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig1_success_set.png", dpi=110); plt.close(fig)

    # fig2: success probability vs capital
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(caps_frac, prob_q, "o-", color="#4d9221", lw=2, label="quantile hedge (physical)")
    ax.plot(caps_frac, prob_naive, "s--", color="#b2182b", lw=2, label="static delta hedge")
    ax.plot([0, 1], [0, 1], "k:", lw=1, label="y=x reference")
    ax.set_xlabel("capital / superhedging price"); ax.set_ylabel("success probability")
    ax.set_title("Quantile hedge maximizes success at every capital level")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig2_success_vs_capital.png", dpi=110); plt.close(fig)

    # fig3: realized cost matches capital
    fig, ax = plt.subplots(figsize=(9, 4.6))
    target = [f*super_price for f in caps_frac]
    ax.plot(target, realized_costs, "o", color="#2166ac", label="realized cost")
    ax.plot(target, target, "k--", lw=1, label="target capital")
    ax.set_xlabel("target capital"); ax.set_ylabel("realized claim cost")
    ax.set_title("Cost of modified claim matches the capital budget")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig3_cost.png", dpi=110); plt.close(fig)

    # fig4: threshold H vs capital
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(caps_frac, thresholds, "o-", color="#762a83", lw=2)
    ax.set_xlabel("capital / superhedging price"); ax.set_ylabel("success threshold on H")
    ax.set_title("More capital admits higher-payoff states into success set")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig4_threshold.png", dpi=110); plt.close(fig)

    # fig5: physical vs risk-neutral success at 50% capital
    fig, ax = plt.subplots(figsize=(9, 4.6))
    labels = ["risk-neutral", "physical (mu=8%)"]
    vals = [p_rn05, p_phys05]
    bars = ax.bar(labels, vals, color=["#2166ac", "#4d9221"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylabel("P(success)"); ax.set_title("Physical success differs from risk-neutral at 50% capital")
    ax.set_ylim(0, 1.05); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig5_rn_vs_physical.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
```

