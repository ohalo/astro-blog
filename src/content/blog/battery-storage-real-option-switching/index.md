---
title: "电池储能实物期权与最优切换：完美预见上界、固定价差只捕获四成，短视动态规划被效率门槛反噬"
description: "把电价写成均值回复过程，用离散动态规划给储能的充、放、等待三态定价。同一批路径上，固定价差策略平均赚 1349.90，完美预见上界 3165.19，只用八小时预测的滚动动态规划反而只有 990.23，效率与循环成本决定它能否翻盘。"
publishDate: '2026-11-30T12:56:00Z'
tags:
  - 量化
  - 实物期权
  - 能源
  - Python
language: zh
difficulty: advanced
image: /images/battery-storage-real-option-switching/fig3_policy_profits.png
---

储能电站的收益常被简化成低买高卖：电价低于某个阈值就充电，高于另一个阈值就放电。这个规则容易实现，也确实能赚钱，但它本质上是把一条动态路径压成两个静态阈值，完全没有用到未来价格的相关结构。本文把储能看成一份可以在充、放、等待之间切换的实物期权，用同一批电价路径对拍三种决策：用训练集校准的固定价差、只依赖当前状态和短窗预测的滚动动态规划，以及拥有整条未来路径的完美预见上界。先说结论：固定价差捕获了约四成上界，八小时滚动动态规划因为交易过勤反而更差，只有在效率足够高、循环成本足够低时它才翻转。

## 一、电价过程与储能约束

电价取对数均值回复过程，小时衰减系数 0.965，创新标准差 0.075，再叠加以傍晚为峰的日周期。480 小时样本上，均价 64.06，标准差 21.76，五分位 35.38，九十五分位 104.95；去掉日周期后对数价格的一阶自相关是 0.9644，与设定的 0.965 基本一致。这种高持续性意味着电价的高低状态会连续维持很多小时，正是储能可以被利用的结构。

![图1 均值回复小时电价路径](/images/battery-storage-real-option-switching/fig1_price_paths.png)

储能容量设为十个能量单位，初始半满，每小时最多充放一个单位；往返效率 0.92，每次动作还扣 1.5 的循环成本。充电现金流为负的电价支出除以效率再减成本，放电现金流是电价乘以效率再减成本，等待没有成本。这里刻意把效率与循环成本写成显式参数，因为它们是储能期权与金融期权最大的差别：金融标的可以无成本翻仓，电池每翻一次都在消耗寿命。

所有实验共用同一个随机种子和同一批路径编号，三种策略面对的是逐点相同的电价序列，因此利润差异只能来自决策规则，不能来自抽样噪声。动态规划的荷电状态被离散成 0 到 10 共 11 格，终端条件是每个状态的价值等于该状态所持电量乘以一个基准价格；这个终端条件会让上界偏保守，但对三种策略一致，不影响相对比较。文章中所有利润单位都是欧元，时间跨度是 20 天，没有做年化，因为样本太短，年化只会制造虚假的精确感。

## 二、阈值校准：训练期好看，样本外打八折

固定价差策略用两个阈值决定动作：价格低于下界且未满则充，高于上界且未空则放，其余等待。为了避免拿测试集偷看阈值，实验在 80 条训练路径上网格搜索，下界扫价格分位 5% 到 45%，上界扫 55% 到 95%，选训练平均利润最大的组合；再在另外 80 条独立路径上评估。

![图2 阈值网格的训练期利润热力图](/images/battery-storage-real-option-switching/fig2_threshold_grid.png)

最优下界是 55.475，最优上界是 65.287，训练期平均利润 1418.51，测试期降到 1349.90，缩水约 4.8%。缩水幅度不算大，说明阈值形状本身有一定稳定性；但要注意阈值间距只有不到十个单位，远小于电价的九十五减五分位区间，策略实际上做了大量短周期往返。往返效率不足时，这种勤奋可能是在给变流器与电池寿命打工。

## 三、三种策略的同路径对拍

完美预见上界用逆向动态规划计算：从最后一小时倒推，每个荷电状态取等待、充电、放电三个动作中现金流加未来价值的最大者，初始半满状态的值就是这条路径的理论上界。它不是可交易策略，因为用到了未来价格，但提供了任何因果策略都不可能越过的天花板。滚动动态规划则只用当前价格和 OU 条件预测的未来八小时电价，每次滚动求解一个有限期子问题，再只执行当下那一步。

两者之间的概念差别值得强调：完美预见的动态规划是在整条路径已知时对时间轴求最优，滚动策略是在每个时点对未来做条件期望后再求局部最优，后者满足因果性但会承受预测误差和短窗边界效应。实际交易台能实现的只可能是后者或其变体，所以把上界当成目标函数去优化会严重误导资源配置。本文刻意把上界和因果策略放在同一张图里，就是为了让这份不可逾越的距离始终可见。

![图3 三种策略的利润分布](/images/battery-storage-real-option-switching/fig3_policy_profits.png)

测试集上，固定价差平均 1349.90，滚动动态规划只有 990.23，完美预见 3165.19。滚动策略相对固定价差平均少赚 359.67，只在 18.75% 的路径上胜出，捕获上界的 31.29%；固定价差捕获 42.65%，与完美预见的差距是 1815.28。这个结果不好看，但很真实：八小时窗口太短，预测价格与实际价格接近，模型反复发出小幅套利信号，每次都被效率损耗和循环成本吃掉。等待价值不是预测得越近就越大，而是要把足够长的未来窗口纳入目标，否则短视优化会退化成过度交易。

## 四、效率与循环成本：滚动策略的翻转门槛

把效率和循环成本做成网格，在 40 条路径上重算滚动策略相对固定价差的平均增益。20 个格点里有 13 个为负，最差是效率 0.88、循环成本 5 时的负 2320.14；最好是效率 0.99、循环成本 0 时的正 1249.78。基准参数效率 0.92、成本 1.5 对应负 383.64，正好落在负值区。

![图4 效率与循环成本对策略优势的影响](/images/battery-storage-real-option-switching/fig4_efficiency_cost_grid.png)

阈值结构很清晰：效率升到 0.96 且循环成本降到 0 时，增益转正到 1008.32；效率 0.99、成本 1.5 时仍有正 1039.48。也就是说，短视动态规划要战胜固定价差，不需要更准的价格预测，先要把往返损耗压到足够低。现实项目里这意味着电池技术参数和运维条款比算法更关键；若供应商合同里把循环成本记在运营商头上，再漂亮的动态规划也可能跑不赢两个阈值。

## 五、波动放大时等待价值有多大

把电价创新标准差分别乘 0.5、1、1.5、2，其余参数不变，在 40 条路径上重算三种策略。完美预见均值从 2372.04 升到 6337.62，滚动策略从 891.04 升到 1866.96，两者差距从 1480.99 扩大到 4470.66。波动越大，未被利用的路径可选性越值钱，这也是实物期权理论最核心的直觉。

![图5 波动率倍数与等待价值](/images/battery-storage-real-option-switching/fig5_volatility_waiting_value.png)

但要注意上界的增长不等于可交易收益的增长。完美预见知道未来每一次尖峰，现实中最多只能通过更长的预测窗、跨市场信号和更精细的状态估计逼近它。本实验只给了八小时窗口，因此差距里既包含真实的期权价值，也包含模型短视。把这两部分拆开需要不同窗口长度的系统扫描，本文没有做，不能把 4470.66 全部解释成可被算法收割的利润。

## 结论与边界

实验没有用到真实市场数据，电价过程是单因子均值回复加日周期，不含燃料成本、检修、并网约束和价格上限；储能模型也没有荷电状态衰减、充放电功率曲线与容量退化。结论应限定为机制层面的警示：固定价差不是最优但捕获了相当部分价值；完美预见只能当上界，不能当业绩承诺；短视动态规划在低效率与高循环成本下会主动制造亏损交易。若要推进到真实项目，下一步应把预测窗长度作为核心超参数扫描，用滚动回测而非单条路径检验，并把电池退化成本直接写进目标函数，而不是事后从利润里扣。

```python
# -*- coding: utf-8 -*-
"""储能实物期权实验的唯一数值来源：均值回复电价、动态规划上界、因果阈值策略、
一步前瞻策略、效率与循环成本敏感性、价格波动对等待价值的影响。
运行会现场生成数据、画 5 张图到 public/images/battery-storage-real-option-switching/
并写 results.json。"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 20261130
T = 480
N_TEST = 80
N_TRAIN = 80
CAP = 10
PHI = 0.965
SIGMA = 0.075
BASE_LOG = np.log(60.0)
ETA = 0.92
CYCLE = 1.5
_OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "public", "images", "battery-storage-real-option-switching")
os.makedirs(_OUT, exist_ok=True)


def seasonal(t):
    return 0.24 * np.cos(2.0 * np.pi * (t % 24 - 18.0) / 24.0)


def simulate(n, sigma=SIGMA, seed=SEED):
    rg = np.random.default_rng(seed)
    x = np.zeros(n)
    p = np.empty((T, n))
    state = np.empty((T, n))
    for t in range(T):
        x = PHI * x + sigma * rg.standard_normal(n)
        p[t] = np.exp(BASE_LOG + seasonal(t) + x)
        state[t] = x
    return p, state


def dp_value(path, eta=ETA, cycle=CYCLE):
    dp = np.zeros(CAP + 1)
    for t in range(T - 1, -1, -1):
        p = path[t]
        hold = dp.copy()
        charge = -p / eta - cycle + np.r_[dp[1:], -1e12]
        discharge = p * eta - cycle + np.r_[-1e12, dp[:-1]]
        dp = np.maximum.reduce((hold, charge, discharge))
    return float(dp[CAP // 2])


def threshold_profit(path, lo, hi, eta=ETA, cycle=CYCLE):
    s = CAP // 2
    total = 0.0
    for p in path:
        if p <= lo and s < CAP:
            total += -p / eta - cycle
            s += 1
        elif p >= hi and s > 0:
            total += p * eta - cycle
            s -= 1
    return total


def forecast_policy(path, state, eta=ETA, cycle=CYCLE, sigma=SIGMA, horizon=8):
    """因果滚动策略：只用当前价格与 OU 条件预测的未来 8 小时价格做有限期 DP。"""
    s = CAP // 2
    total = 0.0
    for t, p_now in enumerate(path):
        x = state[t]
        forecast = np.empty(horizon)
        for h in range(horizon):
            x = PHI * x
            forecast[h] = np.exp(BASE_LOG + seasonal(t + h + 1) + x + 0.5 * sigma ** 2)
        dp = np.arange(CAP + 1, dtype=float) * float(np.median(forecast))
        for h in range(horizon - 1, -1, -1):
            pf = forecast[h]
            dp = np.maximum.reduce((
                dp,
                -pf / eta - cycle + np.r_[dp[1:], -1e12],
                pf * eta - cycle + np.r_[-1e12, dp[:-1]],
            ))
        c = dp[s + 1] - p_now / eta - cycle if s < CAP else -1e12
        d = dp[s - 1] + p_now * eta - cycle if s > 0 else -1e12
        a = max(0, c, d)
        if a == c and c > 0:
            total += -p_now / eta - cycle
            s += 1
        elif a == d and d > 0:
            total += p_now * eta - cycle
            s -= 1
    return total


def exp1():
    p, state = simulate(3, seed=SEED)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i in range(3):
        ax.plot(p[:, i], lw=0.8, alpha=0.85, label=f"Path {i + 1}")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Price (EUR/MWh)")
    ax.set_title("Mean-reverting hourly electricity price")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_price_paths.png"), dpi=150)
    plt.close(fig)
    p_all, x_all = simulate(200, seed=SEED + 1)
    return {
        "mean_price": float(p_all.mean()), "sd_price": float(p_all.std(ddof=1)),
        "q05": float(np.quantile(p_all, 0.05)), "q95": float(np.quantile(p_all, 0.95)),
        "log_lag1": float(np.corrcoef(x_all[:-1].ravel(), x_all[1:].ravel())[0, 1]),
        "theory_lag1": PHI,
    }


def exp2():
    p_train, x_train = simulate(N_TRAIN, seed=SEED + 2)
    lo_grid = np.quantile(p_train, np.linspace(0.05, 0.45, 9))
    hi_grid = np.quantile(p_train, np.linspace(0.55, 0.95, 9))
    scores = np.zeros((len(lo_grid), len(hi_grid)))
    for i, lo in enumerate(lo_grid):
        for j, hi in enumerate(hi_grid):
            scores[i, j] = np.mean([threshold_profit(p_train[:, k], lo, hi)
                                    for k in range(N_TRAIN)])
    bi, bj = np.unravel_index(np.argmax(scores), scores.shape)
    best_lo, best_hi = float(lo_grid[bi]), float(hi_grid[bj])
    p_test, x_test = simulate(N_TEST, seed=SEED + 3)
    test_profit = np.array([threshold_profit(p_test[:, k], best_lo, best_hi)
                            for k in range(N_TEST)])
    fig, ax = plt.subplots(figsize=(7, 4.4))
    im = ax.imshow(scores, origin="lower", aspect="auto", cmap="YlGnBu")
    ax.set_xticks(range(len(hi_grid)), [f"{v:.0f}" for v in hi_grid], rotation=45)
    ax.set_yticks(range(len(lo_grid)), [f"{v:.0f}" for v in lo_grid])
    ax.set_xlabel("Discharge threshold (EUR/MWh)")
    ax.set_ylabel("Charge threshold (EUR/MWh)")
    ax.set_title("Training-grid profit for the threshold rule")
    fig.colorbar(im, ax=ax, label="Mean profit (EUR)")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_threshold_grid.png"), dpi=150)
    plt.close(fig)
    return {"best_lo": best_lo, "best_hi": best_hi,
            "train_profit": float(scores[bi, bj]),
            "test_profit": float(test_profit.mean())}


def exp3():
    p_test, x_test = simulate(N_TEST, seed=SEED + 3)
    cal = exp2()
    lo, hi = cal["best_lo"], cal["best_hi"]
    th = np.array([threshold_profit(p_test[:, k], lo, hi) for k in range(N_TEST)])
    la = np.array([forecast_policy(p_test[:, k], x_test[:, k]) for k in range(N_TEST)])
    fp = np.array([dp_value(p_test[:, k]) for k in range(N_TEST)])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = 28
    ax.hist(th, bins=bins, alpha=0.65, color="#7fa6c4", label="Threshold")
    ax.hist(la, bins=bins, alpha=0.65, color="#e0a45c", label="Rolling DP forecast")
    ax.hist(fp, bins=bins, histtype="step", lw=1.7, color="#4b4b4b", label="Perfect foresight")
    ax.set_xlabel("Profit per 20-day path (EUR)")
    ax.set_ylabel("Count")
    ax.set_title("Causal policies vs the perfect-foresight bound")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_policy_profits.png"), dpi=150)
    plt.close(fig)
    return {
        "threshold_mean": float(th.mean()), "forecast_mean": float(la.mean()),
        "foresight_mean": float(fp.mean()),
        "forecast_gain": float((la - th).mean()),
        "forecast_win_rate": float(np.mean(la > th)),
        "foresight_gap": float((fp - la).mean()),
        "threshold_gap": float((fp - th).mean()),
        "causal_capture": float(la.mean() / fp.mean()),
        "threshold_capture": float(th.mean() / fp.mean()),
    }


def exp4():
    p_test, x_test = simulate(60, seed=SEED + 4)
    lo, hi = exp2()["best_lo"], exp2()["best_hi"]
    etas = [0.84, 0.88, 0.92, 0.96, 0.99]
    cycles = [0.0, 1.5, 3.0, 5.0]
    gains = np.zeros((len(etas), len(cycles)))
    for i, eta in enumerate(etas):
        for j, cyc in enumerate(cycles):
            th = np.array([threshold_profit(p_test[:, k], lo, hi, eta, cyc)
                           for k in range(40)])
            la = np.array([forecast_policy(p_test[:, k], x_test[:, k], eta, cyc)
                           for k in range(40)])
            gains[i, j] = float((la - th).mean())
    fig, ax = plt.subplots(figsize=(7, 4.4))
    im = ax.imshow(gains, origin="lower", aspect="auto", cmap="RdYlGn",
                   vmin=-max(abs(gains.min()), abs(gains.max())),
                   vmax=max(abs(gains.min()), abs(gains.max())))
    ax.set_xticks(range(len(cycles)), [str(v) for v in cycles])
    ax.set_yticks(range(len(etas)), [str(v) for v in etas])
    ax.set_xlabel("Cycle cost (EUR/MWh)")
    ax.set_ylabel("Round-trip efficiency")
    ax.set_title("Lookahead advantage over the calibrated threshold")
    fig.colorbar(im, ax=ax, label="Mean profit gain (EUR)")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_efficiency_cost_grid.png"), dpi=150)
    plt.close(fig)
    return {"etas": etas, "cycles": cycles, "gains": gains.tolist(),
            "max_gain": float(gains.max()), "min_gain": float(gains.min()),
            "negative_cells": int(np.sum(gains < 0))}


def exp5():
    scales = [0.5, 1.0, 1.5, 2.0]
    gaps, causal, profits = [], [], []
    for sc in scales:
        p, x = simulate(60, sigma=SIGMA * sc, seed=SEED + 5)
        la = np.array([forecast_policy(p[:, k], x[:, k], sigma=SIGMA * sc)
                       for k in range(40)])
        fp = np.array([dp_value(p[:, k]) for k in range(40)])
        gaps.append(float((fp - la).mean()))
        causal.append(float(la.mean()))
        profits.append(float(fp.mean()))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(scales, gaps, "o-", color="#b03a3a", label="Foresight - causal DP")
    ax.plot(scales, causal, "s--", color="#3b6ea8", label="Causal DP profit")
    ax.set_xlabel("Volatility multiplier")
    ax.set_ylabel("EUR per path")
    ax.set_title("Waiting value vs price volatility")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_volatility_waiting_value.png"), dpi=150)
    plt.close(fig)
    return {"scales": scales, "foresight_gap": gaps, "causal_profit": causal,
            "foresight_profit": profits}


def main():
    results = {
        "price_process": exp1(),
        "threshold_calibration": exp2(),
        "policy_comparison": exp3(),
        "efficiency_cost": exp4(),
        "volatility_waiting": exp5(),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```

