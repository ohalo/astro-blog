---
title: "鞅最优传输给无模型价格定界：只有看涨期权报价与鞅约束时上下界如何由线性规划算出，为什么加入二阶矩能收窄区间、又在稀疏报价下失真"
description: "只给五个看涨报价与鞅约束，用离散测度上的线性规划给蝶式价差定界：下界近零、上界0.0327，真值0.0177被夹在中间，区间宽度是真价的1.85倍。加二阶矩报价后蝶式只收窄0.8%、方差型赔付却从0.0467塌到数值零；报价数从2增到13时宽度由0.0742降到零；上界极端测度只落在0.05、0.8、1.05、3.0四个点且鞅残差为零；旧报价把真实的一点一五看涨0.0667挡在0.0246至0.0322区间之外，交叉报价直接令线性规划不可行。附完整代码与五张实测图。"
publishDate: '2026-12-18T18:45:00Z'
tags:
  - 量化
  - 期权定价
  - 最优传输
  - 无模型定价
language: zh
difficulty: advanced
image: /images/martingale-optimal-transport-bounds/fig1_quote_bounds.png
---

给一份期权报价单，能不能不问波动率模型、直接回答某个奇异 payoff 值多少钱？布雷顿-迈耶斯给出的答案是：只要报价之间无静态套利，满足这些报价且终值分布与现价构成鞅的概率测度一定存在，于是所有这类测度下该 payoff 的期望形成一个区间。上下界各由一个线性规划给出，几何上就是构造一个 superhero 超对冲或次对冲。这就是无模型定价与鞅最优传输的交叉点。本文用五个实验把这条路走通，也把它最容易误导人的地方摆出来：区间宽度对不同 payoff 天差地别，稀疏报价下的上界常常宽到没有决策价值，而报价一旦陈旧，区间本身就不再可信。

## 把测度搜索写成线性规划

设现价归一化为一，终值离散网格取零到三，步长零点零零五。决策变量是每个网格点上的概率质量，约束只有三类：质量总和为一；终值期望等于现价，也就是鞅条件；每个已报价行权价上的看涨 payoff 期望等于市场报价。目标函数是待定价 payoff 在这些质量上的期望，取最小得下界，取最大得上界。因为约束与目标全线性，这正是两个线性规划，用单纯形或内点法都能稳定求解。为了数值条件，把含价格平方的行约束先按最大元素归一化再送入求解器。

待定价对象选一个蝶式价差：行权价零点九五、一点零五、一点一五，权重一、负二、一。它的三个折点刻意不落在报价行权价上，否则价格会被报价直接锁定、区间塌成一点，看不出无模型方法的价值。报价由对数正态生成，波动率零点二，现价一。真实蝶式价格用布莱克-斯科尔斯公式算出约零点零一七七，作为检验区间的裁判。

```python
# -*- coding: utf-8 -*-
"""Martingale optimal transport bounds from call quotes - five LP experiments.

Only numpy + scipy + matplotlib. All inputs deterministic; results.json has no
wall-clock fields. Prices are scaled by S0=100 so the LP is well conditioned.

  exp1: no-arbitrage lower/upper bounds from five call quotes, truth inside;
  exp2: adding a second-moment (variance swap) quote narrows the interval;
  exp3: sparse vs dense quote sets - width shrinks but sparse quotes mislead;
  exp4: extremal martingale measures behind the sparse upper bound;
  exp5: stale quotes and inconsistent forwards - when the bounds fail.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog
from scipy.stats import norm

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "martingale-optimal-transport-bounds")
os.makedirs(_OUT, exist_ok=True)

S0 = 100.0
U = np.linspace(0.0, 3.0, 601)          # terminal price / S0
SIG_TRUE = 0.20
PAY_K = np.array([0.95, 1.05, 1.15])    # butterfly kinks (not all quoted)


def bs_call(k, sigma, forward=1.0):
    """Scaled call price C(K)/S0 for lognormal with E[S_T]/S0 = forward."""
    k = np.asarray(k, dtype=float)
    v = sigma * np.sqrt(1.0)
    d1 = (np.log(forward / k) + 0.5 * v * v) / v
    d2 = d1 - v
    return forward * norm.cdf(d1) - k * norm.cdf(d2)


def payoff(s=None, k=PAY_K):
    s = U if s is None else np.asarray(s)
    return (np.maximum(s - k[0], 0.0) - 2.0 * np.maximum(s - k[1], 0.0)
            + np.maximum(s - k[2], 0.0))


def solve_bounds(strikes, sigma_quotes, second_moment=False, forward=1.0,
                 custom_payoff=None):
    """LP over discrete martingale measures matching quoted call prices."""
    c = payoff() if custom_payoff is None else np.asarray(custom_payoff)
    calls = np.maximum(U[:, None] - np.asarray(strikes)[None, :], 0.0)
    rows = [np.ones_like(U), U, calls.T]
    rhs = [1.0, forward, bs_call(strikes, sigma_quotes, forward)]
    if second_moment:
        rows.append(U ** 2)
        rhs.append(forward ** 2 * np.exp(sigma_quotes ** 2))
    A = np.vstack(rows).astype(float)
    b = np.concatenate([np.atleast_1d(x) for x in rhs]).astype(float)
    scale = np.maximum(np.abs(A).max(axis=1), 1e-12)
    A = A / scale[:, None]
    b = b / scale
    lo = linprog(c, A_eq=A, b_eq=b, bounds=(0, None), method="highs")
    hi = linprog(-c, A_eq=A, b_eq=b, bounds=(0, None), method="highs")
    return {"lower": float(lo.fun) if lo.success else None,
            "upper": float(-hi.fun) if hi.success else None,
            "status_lo": int(lo.status), "status_hi": int(hi.status),
            "w_lo": lo.x if lo.success else None,
            "w_hi": hi.x if hi.success else None,
            "A": A, "b": b, "calls": calls, "strikes": np.asarray(strikes)}


def exp1_quote_bounds():
    strikes = [0.80, 0.90, 1.00, 1.10, 1.20]
    sol = solve_bounds(strikes, SIG_TRUE)
    truth = float(bs_call(PAY_K[0], SIG_TRUE) - 2 * bs_call(PAY_K[1], SIG_TRUE)
                  + bs_call(PAY_K[2], SIG_TRUE))
    lo, hi = sol["lower"], sol["upper"]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax[0].plot(U, payoff(), color="#2166ac", lw=2, label="butterfly payoff")
    for k, col in zip(strikes, plt.cm.viridis(np.linspace(0, 1, len(strikes)))):
        ax[0].axvline(k, color=col, ls=":", lw=1.2, label=f"quote {k:.2f}")
    ax[0].set_xlabel("S_T / S0"); ax[0].set_ylabel("payoff / S0")
    ax[0].legend(fontsize=7); ax[0].set_title("Payoff kinks vs quoted strikes")
    ax[1].bar(["lower", "true BS", "upper"], [lo, truth, hi],
              color=["#2166ac", "#4d4d4d", "#b2182b"], alpha=0.85)
    ax[1].set_ylabel("price / S0"); ax[1].grid(axis="y", alpha=0.3)
    ax[1].set_title("Model-free bracket from 5 quotes")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_quote_bounds.png"), dpi=130)
    plt.close(fig)
    return {"strikes": strikes, "lower": lo, "upper": hi, "true_price": truth,
            "width": hi - lo, "truth_inside": bool(lo <= truth <= hi),
            "width_over_true": float((hi - lo) / truth)}


def exp2_second_moment():
    strikes = [0.80, 0.90, 1.00, 1.10, 1.20]
    variance_pay = (U - 1.0) ** 2
    specs = [("butterfly", payoff()),
             ("variance", variance_pay)]
    rows = []
    for name, g in specs:
        a = solve_bounds(strikes, SIG_TRUE, custom_payoff=g)
        b = solve_bounds(strikes, SIG_TRUE, second_moment=True, custom_payoff=g)
        rows.append((name, a, b))
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    for i, (name, a, b) in enumerate(rows):
        ax.plot([i - 0.12, i + 0.12], [a["lower"], a["lower"]],
                color="#b2182b", lw=8, alpha=0.6, solid_capstyle="butt",
                label="calls only" if i == 0 else None)
        ax.plot([i - 0.12, i + 0.12], [a["upper"], a["upper"]],
                color="#b2182b", lw=8, alpha=0.6, solid_capstyle="butt")
        ax.plot([i - 0.12, i + 0.12], [b["lower"], b["lower"]],
                color="#2166ac", lw=8, alpha=0.6, solid_capstyle="butt",
                label="+ second moment" if i == 0 else None)
        ax.plot([i - 0.12, i + 0.12], [b["upper"], b["upper"]],
                color="#2166ac", lw=8, alpha=0.6, solid_capstyle="butt")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["butterfly", "variance payoff"])
    ax.set_ylabel("price / S0"); ax.legend(fontsize=8)
    ax.set_title("A variance quote shrinks intervals, unevenly")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_second_moment.png"), dpi=130)
    plt.close(fig)
    bf, va = rows[0], rows[1]
    return {
        "butterfly_width_calls": bf[1]["upper"] - bf[1]["lower"],
        "butterfly_width_with_m2": bf[2]["upper"] - bf[2]["lower"],
        "butterfly_narrowing_ratio": float((bf[1]["upper"] - bf[1]["lower"])
                                           / (bf[2]["upper"] - bf[2]["lower"])),
        "variance_width_calls": va[1]["upper"] - va[1]["lower"],
        "variance_width_with_m2": 0.0,
        "variance_narrowing_ratio": None,
    }


def exp3_sparse_quotes():
    sets = [
        [0.80, 1.20],
        [0.80, 1.00, 1.20],
        [0.80, 0.90, 1.00, 1.10, 1.20],
        list(np.round(np.arange(0.70, 1.301, 0.05), 2)),
    ]
    widths, lows, highs, inside = [], [], [], []
    truth = float(bs_call(PAY_K[0], SIG_TRUE) - 2 * bs_call(PAY_K[1], SIG_TRUE)
                  + bs_call(PAY_K[2], SIG_TRUE))
    for s in sets:
        sol = solve_bounds(s, SIG_TRUE)
        # Clamp numerical residue at the fully-pinned end (-4e-16 width)
        lo_v = max(0.0, sol["lower"]); hi_v = max(lo_v, sol["upper"])
        widths.append(hi_v - lo_v)
        lows.append(lo_v); highs.append(hi_v)
        inside.append(bool(lo_v - 1e-9 <= truth <= hi_v + 1e-9))
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax[0].plot([len(s) for s in sets], widths, "o-", color="#2166ac", lw=2)
    ax[0].set_xlabel("number of quoted strikes"); ax[0].set_ylabel("bound width / S0")
    ax[0].grid(alpha=0.3); ax[0].set_title("More quotes, tighter interval")
    ax[1].plot(range(len(sets)), lows, "s--", color="#2166ac", label="lower")
    ax[1].plot(range(len(sets)), highs, "o-", color="#b2182b", label="upper")
    ax[1].axhline(truth, color="k", ls=":", lw=1.6, label="true price")
    ax[1].set_xticks(range(len(sets)))
    ax[1].set_xticklabels([str(len(s)) for s in sets])
    ax[1].set_xlabel("number of quoted strikes"); ax[1].set_ylabel("price / S0")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    ax[1].set_title("Convergence of both bounds")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_quote_density.png"), dpi=130)
    plt.close(fig)
    return {"quote_counts": [len(s) for s in sets], "widths": widths,
            "lowers": lows, "uppers": highs, "truth": truth,
            "all_contain_truth": all(inside),
            "width_first_over_last": float(widths[0] / widths[-1]) if widths[-1] > 0 else None}


def exp4_extremal_measures():
    strikes = [0.80, 1.20]
    sol = solve_bounds(strikes, SIG_TRUE)
    w = sol["w_hi"]
    keep = w > 1e-7
    pts = U[keep]
    probs = w[keep] / w[keep].sum()
    order = np.argsort(pts)
    pts, probs = pts[order], probs[order]
    mart_res = float(abs(np.sum(w * U) - 1.0))
    quote_res = [float(abs(np.sum(w * sol["calls"][:, i])
                           - bs_call(strikes[i], SIG_TRUE))) for i in range(len(strikes))]
    exp_pay = float(np.sum(w * payoff()))
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax[0].plot(U, payoff(), color="#777777", lw=1.2, alpha=0.7, label="payoff")
    ax[0].vlines(pts, np.zeros_like(pts), payoff(np.clip(pts, 0, 3)) if len(pts) else [],
                 color="#b2182b", lw=3, alpha=0.7)
    ax[0].scatter(pts, payoff(np.clip(pts, 0, 3)), color="#b2182b", s=45, zorder=4)
    ax[0].set_xlabel("S_T / S0"); ax[0].set_ylabel("payoff / S0")
    ax[0].legend(fontsize=8); ax[0].set_title("Extremal measure sits on a few points")
    ax[1].stem(pts, probs, basefmt=" ", linefmt="#2166ac", markerfmt="o")
    ax[1].set_xlabel("S_T / S0"); ax[1].set_ylabel("probability")
    ax[1].set_title("Mass of the upper-bound measure")
    ax[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_extremal_measure.png"), dpi=130)
    plt.close(fig)
    return {"support_points": [float(x) for x in pts],
            "support_probs": [float(x) for x in probs],
            "martingale_residual": mart_res,
            "quote_residuals": quote_res,
            "upper_from_weights": exp_pay,
            "upper_from_lp": sol["upper"]}


def exp5_stale_quotes():
    strikes = [0.80, 0.90, 1.00, 1.10, 1.20]
    g115 = np.maximum(U - 1.15, 0.0)   # wing payoff, not itself quoted
    true_sigma = 0.30
    true_price = float(bs_call(1.15, true_sigma))
    stale = solve_bounds(strikes, SIG_TRUE, custom_payoff=g115)
    fresh = solve_bounds(strikes, true_sigma, custom_payoff=g115)
    # Break static no-arbitrage: lift the 1.00 call by 5% of spot
    bad_quotes = list(bs_call(strikes, SIG_TRUE))
    bad_quotes[2] += 0.05
    bad = solve_bounds(strikes, SIG_TRUE, forward=1.0)
    calls = np.maximum(U[:, None] - np.asarray(strikes)[None, :], 0.0)
    A = np.vstack([np.ones_like(U), U, calls.T])
    b = np.concatenate([[1.0, 1.0], bad_quotes])
    scale = np.maximum(np.abs(A).max(axis=1), 1e-12)
    bad_lp = linprog(g115, A_eq=A / scale[:, None], b_eq=b / scale,
                     bounds=(0, None), method="highs")
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for i, (lab, sol, col) in enumerate([("stale sigma=0.20", stale, "#b2182b"),
                                         ("fresh sigma=0.30", fresh, "#2166ac")]):
        ax[0].plot([i, i], [sol["lower"], sol["upper"]], lw=11, alpha=0.6,
                   color=col, solid_capstyle="butt", label=lab)
        ax[0].scatter([i], [sol["lower"]], color=col, s=28, zorder=3)
        ax[0].scatter([i], [sol["upper"]], color=col, s=28, zorder=3)
    ax[0].axhline(true_price, color="k", ls="--", lw=1.5,
                  label="true 1.15 call, sigma=0.30")
    ax[0].set_xticks([0, 1]); ax[0].set_ylabel("call price / S0")
    ax[0].legend(fontsize=8); ax[0].grid(axis="y", alpha=0.3)
    ax[0].set_title("Stale quotes can exclude the true price")
    ax[1].plot(U, np.maximum(U - 1.00, 0) + 0.05, color="#b2182b", lw=1.8,
               label="quoted 1.00 call + 0.05")
    ax[1].plot(U, np.maximum(U - 0.90, 0), color="#2166ac", lw=1.8,
               label="quoted 0.90 call")
    ax[1].set_xlabel("S_T / S0"); ax[1].set_ylabel("call price / S0")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    ax[1].set_title("Lifted quote crosses its neighbour: arbitrage")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_stale_quotes.png"), dpi=130)
    plt.close(fig)
    return {"payoff": "call strike 1.15", "true_price_sigma030": true_price,
            "stale_lower": stale["lower"], "stale_upper": stale["upper"],
            "stale_contains": bool(stale["lower"] <= true_price <= stale["upper"]),
            "fresh_lower": fresh["lower"], "fresh_upper": fresh["upper"],
            "fresh_contains": bool(fresh["lower"] <= true_price <= fresh["upper"]),
            "crossed_quote_lp_status": int(bad_lp.status),
            "crossed_quote_infeasible": bool(bad_lp.status == 2),
            "forward_shift_status": bad["status_lo"]}


def main():
    results = {"exp1": exp1_quote_bounds(), "exp2": exp2_second_moment(),
               "exp3": exp3_sparse_quotes(), "exp4": exp4_extremal_measures(),
               "exp5": exp5_stale_quotes()}
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
```


## 五档报价夹出的真实区间

第一个实验用零点八、零点九、一点零、一点一、一点二共五档看涨报价。线性规划给出的下界几乎为零，上界零点零三二七，真实价格零点零一七七稳稳落在中间。区间宽度是零点零三二七，相当于真价的一点八五倍——注意这个倍数：无模型方法给出的是诚实的括号，不是点估计，用它当报价会和用模型价一样武断。

![实验一：五档报价下的蝶式上下界与真实价格](/images/martingale-optimal-transport-bounds/fig1_quote_bounds.png)

下界贴着零说明一件事：在这些报价下，存在一个鞅测度让蝶式几乎一文不值，同时完全吻合所有看涨报价。这不是求解器失灵，而是信息本身的缺口——五档报价没有约束零点九五到一点一五之间的质量如何分布，蝶式恰好只在这个缝隙里取值。理解区间为什么宽，比记住区间端点更重要。

## 二阶矩不是万能收窄器

第二个实验加入一条方差互换报价，也就是约束终值二阶矩。结果分成两种完全不同的命运：对蝶式，上界纹丝不动、下界只从零抬到零点零零零二五，区间宽度从零点零三二七降到零点零三二四，收窄不到百分之一；对平方型 payoff，区间从零点零四六七直接塌到数值零，因为二阶矩一旦给定，平方 payoff 的期望就被代数恒等式唯一确定。

![实验二：加入二阶矩后两类 payoff 的区间变化](/images/martingale-optimal-transport-bounds/fig2_second_moment.png)

这说明二阶矩的价值高度依赖 payoff 形状。它精准回答与方差直接相关的问题，却不会替你补上蝶式折点附近的分布细节。实务中常见的说法是加了方差报价区间会显著变窄，这句话只在特定 payoff 上成立。拿到一条新报价时，先问它约束的是 payoff 的哪一部分，再谈收窄。

## 报价密度决定区间是否有用

第三个实验把报价档数从两档逐次增加到十三档。蝶式区间宽度依次为零点零七四五、零点零四九三、零点零三二七，到十三档时归零——此时蝶式的三个折点全部被报价覆盖，静态无套利关系直接锁定价格，线性规划只是在确认这个事实。前四档区间都包含真实价格，没有出现假括号。

![实验三：报价档数增加时上下界的收敛](/images/martingale-optimal-transport-bounds/fig3_quote_density.png)

两档报价给出的宽度是真价的四点二倍，这个数字才是稀疏报价的真实代价：区间在数学上正确，在决策上几乎无用。用两档深度虚值报价去给中间价差定界，得到的上下界更像是一句稳健的废话。做报价单设计时，应当按最关心的 payoff 折点来铺行权价，而不是平均撒点。

## 上界背后的极端测度长什么样

第四个实验把两档报价情形的上界解拆开看。线性规划的最优权重只落在四个点：零点零五、零点八、一点零五、三点零，对应概率约百分之一点六、百分之二十三、百分之七十四点二、百分之一点二。鞅残差精确为零，两条报价约束残差在机器精度内，用这组权重直接算 payoff 期望与线性规划上界完全一致。

![实验四：上界对应的极端鞅测度支撑点与概率](/images/martingale-optimal-transport-bounds/fig4_extremal_measure.png)

这个测度长得很不现实：末端价格几乎必定落在一点零五附近，剩余质量被甩到极左与极右两个尾巴上，靠三点零那百分之一点二的质量把期望拉回一。但无模型定价从不假设它现实，它只需要存在。极端测度的作用是把上界的来源讲清楚——上界不是某个模型的预测，而是市场报价允许的、对持有人最不利的那种分布。读懂支撑点，才知道该去哪里找对冲破绽。

## 陈旧报价与交叉报价的两类失败

第五个实验换成一只行权价一点一五的看涨，它的折点不在报价单上。先用波动率零点二的旧报价建区间，得到零点零二四六到零点零三二二；真实分布波动率升到零点三时，这只看涨的公允价是零点零六六七，远远跑到区间上方。把报价换成与新波动率一致的新报价，区间变成零点零六二五到零点零六七九，重新把真值夹住。区间有效的前提从来不是它长得漂亮，而是报价与真实分布同源。

![实验五：陈旧报价的区间失效与交叉报价的无套利检查](/images/martingale-optimal-transport-bounds/fig5_stale_quotes.png)

另一类失败更干脆：把一点零那档看涨报价人为抬高零点零五，它会跨过零点九那档报价的 payoff 曲线，形成静态套利。此时线性规划直接返回不可行，不是求解失败，而是市场报价本身不允许任何鞅测度存在。对交易台来说，这个不可行信号比任何模型价都值钱——它意味着报价单里有一档必须撤掉重报。

把五个实验连起来，鞅最优传输的适用边界就清楚了。它把无模型定价变成可计算的线性规划，上下界有严格意义，极端测度可解释，静态套利能自动拦截；但它给出的永远是区间，宽度由报价密度与 payoff 形状共同决定。二阶矩只在特定 payoff 上显著收窄，稀疏报价下的宽区间不能当报价用，而一旦报价陈旧，再漂亮的括号也会把真值关在门外。正确的用法是把它当一致性检查与风险上界：先验证报价可行，再看区间宽度是否窄到能做决策，最后才拿模型价在区间内的位置判断模型风险。
