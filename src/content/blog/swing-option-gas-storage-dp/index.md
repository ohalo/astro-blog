---
title: "储气库摆动期权与多维动态规划：多次行权、注采速率与库存约束下，为什么贪心阈值会高估期权价值、而完美预见只是上界"
description: "把120天储气库写成价格与库存二维状态上的倒向动态规划，用240条共同随机数路径对拍动态规划、贪心阈值与完美预见。动态规划均值9.73，完美预见19.81且逐路径不低于前者，平均信息溢价10.07；无期末计划的贪心均值负224.67、期末库存偏差19.25；带40天回补并样本内调参的贪心从训练1.11掉到测试0.81，动态规划测试9.49；注采速率从0.25放到2让价值从8.38升到12.11，波动率从0.15升到0.7让价值从7.71升到15.31。附完整代码与五张实测图。"
publishDate: '2026-12-18T18:30:00Z'
tags:
  - 量化
  - 期权定价
  - 动态规划
  - 天然气
language: zh
difficulty: advanced
image: /images/swing-option-gas-storage-dp/fig1_policy_values.png
---

天然气储气库是一份被物理约束绑住的手写期权：合同期内可以反复注气与采气，但每天注采有速率上限、库存有容量上下限、期末还往往要把库存还给合同对手。它看起来像一串美式期权，却比任何单腿期权都难定价，因为每一次行权都会改变后续可用的状态。市场上常见的做法是把注入与卖出各设一个价格阈值，价格低于下界就买、高于上界就卖。这个规则直观、好实现，也极易在回测里给出漂亮的数字。本文用五个可复现实验说明它错在哪里：真正的定价对象是二维状态上的动态规划，贪心阈值在样本内调得再好也只是近似，而完美预见给出的数字只是理论上界，不是能拿去交易的利润。

## 把储气库写成二维状态上的倒向递归

模型的状态只有两个：气价与库存。气价服从对数均值回复过程，日频步长取三百六十五分之一年，长期对数价格设在三点二，回复速度每年三，波动率每年零点三五。库存容量一百，期初五十，期末也要求回到五十附近；每天的动作是库存变化量，正负分别对应采出与注入，速率上限先取一。注入时要付气价除以注入效率，采出时只能收到气价乘以采出效率，两项效率都取零点九八，于是往返一次的摩擦大约是百分之四。另外每天按库存计提少量仓储费。

倒向递归从到期日往前推：到期时的价值是期末库存偏离目标的二次惩罚，越偏离罚得越重。每个时点、每个价格网格点、每个库存网格点上，枚举所有可行注采速率，取当期现金流加上贴现后的条件期望续值，最大值就是该状态下的合同价值，对应的速率构成策略。这里最容易写错的地方不是插值，而是可行性裁剪的顺序：必须先把动作裁到库存允许的范围，再用裁后的动作计算现金流。如果只对库存做裁剪、却按原动作收钱，就等于从空库里凭空卖出天然气，动态规划会造出不存在的利润。这个错误在向量化代码里尤其隐蔽，因为程序照常跑出正数，只是正数来路不明。

```python
# -*- coding: utf-8 -*-
"""Gas-storage swing option - five deterministic DP experiments.

Only numpy + scipy + matplotlib. All seeds fixed; results.json contains no
wall-clock fields. Every number written in the article comes from these runs.

  exp1: DP value vs greedy threshold vs perfect-foresight upper bound on the
        same 240 common-random-number price paths;
  exp2: in-sample threshold tuning overfits - train vs test greedy value;
  exp3: injection/withdrawal rate limit scan + optimal policy surface;
  exp4: perfect-foresight minus DP gap distribution + one sample path;
  exp5: model-risk sensitivity to mean reversion kappa and volatility sigma.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.hermite import hermgauss

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "swing-option-gas-storage-dp")
os.makedirs(_OUT, exist_ok=True)

CAP = 100.0          # storage capacity, MWh
X0 = 50.0            # initial and terminal-target inventory
HORIZON = 120        # contract days
DT = 1.0 / 365.0
RATE_INT = 0.05
KAPPA = 3.0
THETA = np.log(3.2)
SIGMA = 0.35
S0 = 3.0
ETA_IN = 0.98
ETA_OUT = 0.98
STORE_COST = 0.002   # per MWh per day
TERM_PEN = 0.30      # quadratic penalty on terminal inventory deviation
S_GRID = S0 * np.exp(np.linspace(-0.55, 0.70, 41))
X_GRID = np.linspace(0.0, CAP, 51)
NQ = 15
Z0, W0 = hermgauss(5)          # weight exp(-u^2): E[u^2] = 1/2
Z = np.sqrt(2.0) * Z0           # rescale to a standard normal shock
W = W0 / np.sqrt(np.pi)         # weights sum to 1


def cashflow(s, dq):
    """dq > 0 inject (pay s/eta_in), dq < 0 withdraw (receive s*eta_out)."""
    return np.where(dq > 0.0, -s * dq / ETA_IN, -s * dq * ETA_OUT)


def interp2(vnext, s_vals, x_vals):
    """Bilinear interpolation of vnext[S_GRID, X_GRID] -> (len(s), len(x))."""
    si = np.clip(np.searchsorted(S_GRID, s_vals) - 1, 0, len(S_GRID) - 2)
    ws = (s_vals - S_GRID[si]) / (S_GRID[si + 1] - S_GRID[si])
    xi = np.clip(np.searchsorted(X_GRID, x_vals) - 1, 0, len(X_GRID) - 2)
    wx = (x_vals - X_GRID[xi]) / (X_GRID[xi + 1] - X_GRID[xi])
    v00 = vnext[si[:, None], xi[None, :]]
    v01 = vnext[si[:, None], xi[None, :] + 1]
    v10 = vnext[si[:, None] + 1, xi[None, :]]
    v11 = vnext[si[:, None] + 1, xi[None, :] + 1]
    return ((1.0 - ws[:, None]) * ((1.0 - wx[None, :]) * v00 + wx[None, :] * v01)
            + ws[:, None] * ((1.0 - wx[None, :]) * v10 + wx[None, :] * v11))


def build_dp(rate, kappa=KAPPA, sigma=SIGMA):
    """Backward dynamic program on the (log-price, inventory) state grid."""
    q_grid = np.linspace(-rate, rate, NQ)
    log_s = np.log(S_GRID)
    drift = log_s + kappa * (THETA - log_s) * DT
    s_next = np.exp(drift[:, None] + sigma * np.sqrt(DT) * Z[None, :])
    # Clip the CONTROL to physical feasibility before charging cashflow;
    # clipping only the resulting inventory would pay for gas never moved.
    q_eff = np.clip(q_grid[None, :], -X_GRID[:, None], CAP - X_GRID[:, None])
    xn = X_GRID[:, None] + q_eff
    immediate = (cashflow(S_GRID[:, None, None], q_eff[None, :, :])
                 - STORE_COST * X_GRID[None, :, None] * DT)
    vnext = np.broadcast_to(-TERM_PEN * (X_GRID - X0) ** 2,
                            (len(S_GRID), len(X_GRID))).copy()
    values = [vnext.copy()]
    policies = np.zeros((HORIZON, len(S_GRID), len(X_GRID)))
    for t in range(HORIZON - 1, -1, -1):
        big = interp2(vnext, s_next.ravel(), xn.ravel()).reshape(
            len(S_GRID), len(Z), len(X_GRID), NQ)
        cont = np.einsum("ikjq,k->ijq", big, W)
        qval = immediate + np.exp(-RATE_INT * DT) * cont
        pick = np.argmax(qval, axis=2)
        vnext = np.take_along_axis(qval, pick[..., None], axis=2)[..., 0]
        policies[t] = np.take_along_axis(
            np.broadcast_to(q_eff, (len(S_GRID), len(X_GRID), NQ)),
            pick[..., None], axis=2)[..., 0]
        values.append(vnext.copy())
    return values, policies, q_grid


def simulate_paths(n, seed, kappa=KAPPA, sigma=SIGMA):
    rng = np.random.default_rng(seed)
    log_s = np.full(n, np.log(S0))
    paths = np.empty((n, HORIZON + 1))
    paths[:, 0] = S0
    for t in range(HORIZON):
        log_s += kappa * (THETA - log_s) * DT + sigma * np.sqrt(DT) * rng.standard_normal(n)
        paths[:, t + 1] = np.exp(log_s)
    return paths


def eval_policy(paths, values, policies, record=False):
    """Forward simulation of the DP policy; uses conditional expectation only."""
    n = paths.shape[0]
    x = np.full(n, X0)
    total = np.zeros(n)
    traj = np.empty((n, HORIZON + 1)) if record else None
    if record:
        traj[:, 0] = x
    disc = np.exp(-RATE_INT * DT * np.arange(HORIZON))
    for t in range(HORIZON):
        si = np.clip(np.searchsorted(S_GRID, paths[:, t]) - 1, 0, len(S_GRID) - 2)
        xi = np.clip(np.searchsorted(X_GRID, x) - 1, 0, len(X_GRID) - 2)
        ws = (paths[:, t] - S_GRID[si]) / (S_GRID[si + 1] - S_GRID[si])
        wx = (x - X_GRID[xi]) / (X_GRID[xi + 1] - X_GRID[xi])
        q = ((1 - ws) * ((1 - wx) * policies[t, si, xi] + wx * policies[t, si, xi + 1])
             + ws * ((1 - wx) * policies[t, si + 1, xi] + wx * policies[t, si + 1, xi + 1]))
        q = np.clip(q, -x, CAP - x)
        total += disc[t] * (cashflow(paths[:, t], q) - STORE_COST * x * DT)
        x = np.clip(x + q, 0.0, CAP)
        if record:
            traj[:, t + 1] = x
    total -= np.exp(-RATE_INT * HORIZON * DT) * TERM_PEN * (x - X0) ** 2
    return (total, traj) if record else total


def eval_greedy(paths, s_lo, s_hi, rate, ramp=0, record=False):
    """Myopic threshold rule; optional last-`ramp` days force inventory home."""
    n = paths.shape[0]
    x = np.full(n, X0)
    total = np.zeros(n)
    traj = np.empty((n, HORIZON + 1)) if record else None
    if record:
        traj[:, 0] = x
    disc = np.exp(-RATE_INT * DT * np.arange(HORIZON))
    for t in range(HORIZON):
        s = paths[:, t]
        q = np.where(s > s_hi, -rate, np.where(s < s_lo, rate, 0.0))
        if ramp and t >= HORIZON - ramp:
            q = np.clip(X0 - x, -rate, rate)
        q = np.clip(q, -x, CAP - x)
        total += disc[t] * (cashflow(s, q) - STORE_COST * x * DT)
        x = np.clip(x + q, 0.0, CAP)
        if record:
            traj[:, t + 1] = x
    total -= np.exp(-RATE_INT * HORIZON * DT) * TERM_PEN * (x - X0) ** 2
    return (total, traj, x) if record else total


def perfect_foresight(paths, rate):
    """Deterministic DP with the whole future price path known (upper bound)."""
    q_grid = np.linspace(-rate, rate, NQ)
    n = paths.shape[0]
    out = np.empty(n)
    for p in range(n):
        v = -TERM_PEN * (X_GRID - X0) ** 2
        for t in range(HORIZON - 1, -1, -1):
            q_eff = np.clip(q_grid[None, :], -X_GRID[:, None], CAP - X_GRID[:, None])
            xn = X_GRID[:, None] + q_eff
            vn = np.interp(xn.ravel(), X_GRID, v).reshape(xn.shape)
            qval = (cashflow(paths[p, t], q_eff)
                    - STORE_COST * X_GRID[:, None] * DT
                    + np.exp(-RATE_INT * DT) * vn)
            pick = np.argmax(qval, axis=1)
            v = np.take_along_axis(qval, pick[:, None], axis=1)[:, 0]
        out[p] = float(np.interp(X0, X_GRID, v))
    return out


def exp1_common_paths():
    values, policies, _ = build_dp(1.0)
    paths = simulate_paths(240, 20260101)
    dp = eval_policy(paths, values, policies)
    greedy = eval_greedy(paths, 2.75, 3.65, 1.0)
    pf = perfect_foresight(paths, 1.0)
    gap = pf - dp
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax[0].hist(dp, bins=36, alpha=0.72, color="#2166ac", label="dynamic program")
    ax[0].hist(greedy, bins=36, alpha=0.62, color="#b2182b", label="greedy thresholds")
    ax[0].axvline(pf.mean(), color="#1a1a1a", ls="--", lw=1.6, label="perfect foresight mean")
    ax[0].set_xlabel("discounted contract value"); ax[0].set_ylabel("paths")
    ax[0].legend(fontsize=8); ax[0].set_title("Value distribution, 240 common paths")
    labels = ["DP", "Greedy", "Perfect foresight"]
    means = [dp.mean(), greedy.mean(), pf.mean()]
    errs = [dp.std(ddof=1), greedy.std(ddof=1), pf.std(ddof=1)]
    ax[1].bar(labels, means, yerr=errs, capsize=5,
              color=["#2166ac", "#b2182b", "#7a5195"], alpha=0.85)
    ax[1].set_ylabel("mean value +/- 1 sd"); ax[1].grid(axis="y", alpha=0.3)
    ax[1].set_title("Policy comparison")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_policy_values.png"), dpi=130)
    plt.close(fig)
    return {"dp_mean": float(dp.mean()), "dp_sd": float(dp.std(ddof=1)),
            "greedy_mean": float(greedy.mean()), "greedy_sd": float(greedy.std(ddof=1)),
            "pf_mean": float(pf.mean()), "pf_sd": float(pf.std(ddof=1)),
            "dp_median": float(np.median(dp)),
            "pf_ge_dp_fraction": float(np.mean(gap >= -1e-9)),
            "mean_foresight_gap": float(gap.mean())}


def exp2_threshold_overfit():
    allp = simulate_paths(240, 20260202)
    train, test = allp[:120], allp[120:]
    values, policies, _ = build_dp(1.0)
    dp_test = eval_policy(test, values, policies)
    los = np.linspace(2.40, 3.05, 14)
    his = np.linspace(3.25, 4.05, 17)
    grid = np.empty((len(los), len(his)))
    for i, lo in enumerate(los):
        for j, hi in enumerate(his):
            grid[i, j] = eval_greedy(train, lo, hi, 1.0, ramp=40).mean()
    bi, bj = np.unravel_index(np.argmax(grid), grid.shape)
    best_lo, best_hi = float(los[bi]), float(his[bj])
    g_train = float(grid[bi, bj])
    g_test = float(eval_greedy(test, best_lo, best_hi, 1.0, ramp=40).mean())
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    im = ax[0].imshow(grid, origin="lower", aspect="auto", cmap="viridis",
                      extent=[his[0], his[-1], los[0], los[-1]])
    ax[0].scatter([best_hi], [best_lo], c="red", s=70, marker="*", label="train optimum")
    ax[0].set_xlabel("sell threshold"); ax[0].set_ylabel("buy threshold")
    ax[0].legend(fontsize=8); ax[0].set_title("In-sample mean value over threshold grid")
    fig.colorbar(im, ax=ax[0], fraction=0.046)
    ax[1].bar(["greedy train", "greedy test", "DP test"], [g_train, g_test, dp_test.mean()],
              color=["#7a5195", "#b2182b", "#2166ac"], alpha=0.85)
    ax[1].set_ylabel("mean contract value"); ax[1].grid(axis="y", alpha=0.3)
    ax[1].set_title("Tuned thresholds do not travel")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_threshold_overfit.png"), dpi=130)
    plt.close(fig)
    return {"best_buy": best_lo, "best_sell": best_hi,
            "greedy_train_mean": float(g_train), "greedy_test_mean": g_test,
            "dp_test_mean": float(dp_test.mean()),
            "optimism_amount": float(g_train - g_test),
            "optimism_pct": float((g_train - g_test) / g_test),
            "dp_gain_over_greedy_test": float(dp_test.mean() - g_test)}


def exp3_rate_scan():
    rates = [0.25, 0.50, 0.75, 1.00, 1.50, 2.00]
    paths = simulate_paths(160, 20260303)
    vals = []
    for rate in rates:
        values, policies, _ = build_dp(rate)
        vals.append(float(eval_policy(paths, values, policies).mean()))
    values, policies, _ = build_dp(1.0)
    si = 22  # s near S0 on the grid
    qmat = policies[30]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax[0].plot(rates, vals, "o-", color="#2166ac", lw=2)
    ax[0].set_xlabel("max injection / withdrawal rate (MWh/day)")
    ax[0].set_ylabel("mean DP value"); ax[0].grid(alpha=0.3)
    ax[0].set_title("Flexibility saturates in the rate limit")
    im = ax[1].imshow(qmat, origin="lower", aspect="auto", cmap="RdYlBu_r",
                      extent=[X_GRID[0], X_GRID[-1], S_GRID[0], S_GRID[-1]],
                      vmin=-1.0, vmax=1.0)
    ax[1].axhline(S0, color="k", ls=":", lw=1)
    ax[1].set_xlabel("inventory MWh"); ax[1].set_ylabel("gas price")
    ax[1].set_title("Day 30 optimal rate")
    fig.colorbar(im, ax=ax[1], fraction=0.046, label="MWh/day")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_rate_scan_policy.png"), dpi=130)
    plt.close(fig)
    return {"rates": rates, "mean_values": vals,
            "gain_first_segment": float(vals[1] - vals[0]),
            "gain_last_segment": float(vals[-1] - vals[-2]),
            "value_ratio_low_high": float(vals[-1] / vals[0])}


def exp4_foresight_gap():
    values, policies, _ = build_dp(1.0)
    paths = simulate_paths(240, 20260101)
    dp, traj = eval_policy(paths, values, policies, record=True)
    greedy, gre_traj, gre_end = eval_greedy(paths, 2.75, 3.65, 1.0, record=True)
    pf = perfect_foresight(paths, 1.0)
    gap = pf - dp
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax[0].hist(gap, bins=36, color="#7a5195", alpha=0.82)
    ax[0].axvline(gap.mean(), color="k", ls="--", lw=1.5, label="mean")
    ax[0].set_xlabel("perfect foresight minus DP value"); ax[0].set_ylabel("paths")
    ax[0].legend(fontsize=8); ax[0].set_title("The clairvoyant premium")
    days = np.arange(HORIZON + 1)
    ax[1].plot(days, paths[0], color="#b2182b", lw=1.3, label="gas price (right)")
    ax[1].set_xlabel("contract day"); ax[1].set_ylabel("price", color="#b2182b")
    ax2 = ax[1].twinx()
    ax2.plot(days, traj[0], color="#2166ac", lw=1.6, label="DP inventory")
    ax2.plot(days, gre_traj[0], color="#888888", lw=1.2, ls="--", label="greedy inventory")
    ax2.set_ylabel("inventory MWh", color="#2166ac"); ax2.set_ylim(0, CAP)
    ax2.legend(loc="lower left", fontsize=8); ax[1].set_title("One common sample path")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_foresight_gap.png"), dpi=130)
    plt.close(fig)
    return {"gap_min": float(gap.min()), "gap_mean": float(gap.mean()),
            "gap_median": float(np.median(gap)), "gap_p90": float(np.quantile(gap, 0.90)),
            "gap_max": float(gap.max()),
            "gap_gt_one_fraction": float(np.mean(gap > 1.0)),
            "greedy_terminal_dev_mean": float(np.mean(np.abs(gre_end - X0))),
            "dp_terminal_dev_mean": float(np.mean(np.abs(traj[:, -1] - X0)))}


def exp5_model_risk():
    sigmas = [0.15, 0.25, 0.35, 0.50, 0.70]
    kappas = [1.0, 2.0, 3.0, 5.0, 8.0]
    v_sig, g_sig = [], []
    for sg in sigmas:
        values, policies, _ = build_dp(1.0, sigma=sg)
        p = simulate_paths(120, 20260404, sigma=sg)
        v_sig.append(float(eval_policy(p, values, policies).mean()))
        g_sig.append(float(eval_greedy(p, 2.75, 3.65, 1.0).mean()))
    v_kap, g_kap = [], []
    for kp in kappas:
        values, policies, _ = build_dp(1.0, kappa=kp)
        p = simulate_paths(120, 20260505, kappa=kp)
        v_kap.append(float(eval_policy(p, values, policies).mean()))
        g_kap.append(float(eval_greedy(p, 2.75, 3.65, 1.0).mean()))
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax[0].plot(sigmas, v_sig, "o-", color="#2166ac", label="DP")
    ax[0].plot(sigmas, g_sig, "s--", color="#b2182b", label="greedy")
    ax[0].set_xlabel("volatility sigma"); ax[0].set_ylabel("mean value")
    ax[0].grid(alpha=0.3); ax[0].legend(fontsize=8)
    ax[0].set_title("More volatility, more optionality")
    ax[1].plot(kappas, v_kap, "o-", color="#2166ac", label="DP")
    ax[1].plot(kappas, g_kap, "s--", color="#b2182b", label="greedy")
    ax[1].set_xlabel("mean-reversion kappa"); ax[1].set_ylabel("mean value")
    ax[1].grid(alpha=0.3); ax[1].legend(fontsize=8)
    ax[1].set_title("Faster reversion, more cycles")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_model_sensitivity.png"), dpi=130)
    plt.close(fig)
    return {"sigmas": sigmas, "dp_by_sigma": v_sig, "greedy_by_sigma": g_sig,
            "kappas": kappas, "dp_by_kappa": v_kap, "greedy_by_kappa": g_kap,
            "sigma_value_ratio": float(v_sig[-1] / v_sig[0]),
            "kappa_value_ratio": float(v_kap[-1] / v_kap[0])}


def main():
    results = {"exp1": exp1_common_paths(), "exp2": exp2_threshold_overfit(),
               "exp3": exp3_rate_scan(), "exp4": exp4_foresight_gap(),
               "exp5": exp5_model_risk()}
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
```


## 共同随机数下的三方对拍

第一个实验把动态规划、固定阈值贪心和完美预见放到完全相同的二百四十条价格路径上。三条路径流共用同一组随机数，所以策略之间的差异只来自决策规则本身，不来自行情抽样噪声。动态规划的路径均值为九点七三，中位数九点九六，标准差六点三五；固定阈值的贪心均值是负二百二十四点六七，标准差高达三百零九。之所以亏得这么惨，是因为贪心只盯着当日价格，从不规划期末库存，合同到期时库存离目标平均偏离十九点二五，二次惩罚把前面赚到的价差全吃光了。

![实验一：动态规划、贪心阈值与完美预见的路径价值分布](/images/swing-option-gas-storage-dp/fig1_policy_values.png)

完美预见的均值为十九点八一，在全部二百四十条路径上都不低于动态规划，平均高出十点零七。这个不等式是结构上保证的：完美预见在每条路径上用未来已知的价格做确定性优化，可行策略集合严格包含任何只依赖当前信息的规则。它的价值差衡量的是信息的价格，而不是动态规划的损失。把十九点八一当成策略收益预报，是这类研究里最常见的口径错误。

## 阈值调参的样本内幻觉

有人会反驳：真实的交易员当然知道期末要回补。于是第二个实验给贪心加上最后四十天的强制回补，再把同一批路径拆成前一百二十条调参、后一百二十条检验，买点与卖点分别扫描十四档与十七档。样本内最优是买点二点四五、卖点三点二五，训练均值一点一一；把同一组阈值原封不动搬到检验样本，均值掉到零点八一，虚高百分之三十七点七。同一批检验路径上，动态规划拿到九点四九。

![实验二：阈值网格的样本内均值与样本外落差](/images/swing-option-gas-storage-dp/fig2_threshold_overfit.png)

这里的教训和因子筛选完全一样：阈值是参数，扫描十四乘十七组参数就是在做二百多次选择，训练样本里那个最优点有多少来自真实规律、多少来自噪声，必须靠样本外回答。更关键的是量级——即便把贪心调教到样本外零点八一，它仍只有动态规划的十二分之一左右。阈值规则的问题不只是过拟合，更是它把终期约束、库存路径依赖和未来可选择性统统压缩成两个常数，丢掉的信息远多于调参能补回来的。

## 注采速率决定灵活性的价格

第三个实验扫描注采上限，从零点二五一直放到二。动态规划价值从八点三八单调升到十二点一，全程没有回撤，符合灵活性单调递增的直觉。但曲线明显变平：速率从零点二五翻到零点五，价值增加零点五三；从一点五翻到二，只增加零点八六，按绝对量看后者更大，折成每单位速率的边际却已明显下滑。速率一档的价值图上，低价区的最优动作是注入、高价区是采出，中间存在一条不动作带，库存越靠近容量边界，这条带越宽。

![实验三：注采速率扫描与第三十天的最优策略面](/images/swing-option-gas-storage-dp/fig3_rate_scan_policy.png)

这意味着设备投资有一个自然的饱和点：把速率从极小提到每天一单位能买到大部分期权价值，再往上堆硬件，边际收益迅速被价格路径本身的长度限制住。合同只有一百二十天，库存只有一百单位，跑得再快也没有更多次高价可以卖。做实物资产定价时，把速率当成越多越好的旋钮会系统性高估改造项目的回报。

## 完美预见溢价不是可交易利润

第四个实验把上界溢价摊到每条路径上看分布。差值最小一点九三、中位八点零二、均值十点零七、九十分位十七点六六、最大五十点六五，全部为正，没有一条路径出现完美预见输给动态规划的情况。同一张图上画了一条共同路径的气价与两种策略的库存轨迹：贪心在早期就把库存推离目标，动态规划则在容量内来回腾挪，期末库存偏差平均只有五点二八，约为贪心的四分之一。

![实验四：完美预见溢价分布与样本路径上的库存轨迹](/images/swing-option-gas-storage-dp/fig4_foresight_gap.png)

溢价的正偏分布说明，少数大行情路径贡献了不成比例的信息价值。如果拿完美预见的平均值去给合同报价，等于假设交易员在每一天都提前知道未来一百二十天的价格，这在实盘里不可能兑现。它真正的作用是当标尺：任何声称跑赢动态规划的启发式规则，先拿它和这条上界比一比，若超过上界，一定是实现里哪里偷了信息或者现金流口径不一致。

## 波动与回复速度共同决定模型风险

第五个实验分别扰动波动率与回复速度。波动率从零点一五升到零点七，动态规划价值从七点七一升到十五点三一，接近翻倍；固定阈值的贪心却从负九点五一路恶化到负四百七十点五。回复速度从一升到八，动态规划从七点八七升到十二点三四，贪心仍全程为负。两组曲线放在一起看，动态规划对模型参数的变化是平滑且有界的，贪心对波动的容忍度几乎为零。

![实验五：波动率与均值回复速度的价值敏感性](/images/swing-option-gas-storage-dp/fig5_model_sensitivity.png)

原因在于贪心的动作阈值是固定常数，波动一大，价格频繁穿越阈值，库存被反复推到边界，期末惩罚呈二次放大。动态规划则把同样的波动看成更多次可选择的行动机会，价值自然上升。实务上这提示了两件事：一是卖摆动期权时，波动率假设错一档的后果比普通期权更非线性；二是若对手方用固定阈值规则来对冲，波动升高时他的对冲误差会加速扩大，这本身就是一类可交易的结构性弱势。

把五个实验连起来，储气库定价的结论就清楚了。第一，状态必须带库存，任何只依赖当日价格的规则都会把路径依赖压扁。第二，可行性裁剪要先于现金流计算，否则数值实验会凭空造钱。第三，阈值参数必须样本外检验，且即便检验通过也仍有数量级的差距。第四，完美预见是上界不是预报，溢价分布右偏，不能用均值当收益。第五，波动与回复速度同时进入价值，模型风险不能被单个波动率旋钮概括。真正需要的是在二维状态上老老实实倒推，再把策略的每一步拿去和这条上界对账。
