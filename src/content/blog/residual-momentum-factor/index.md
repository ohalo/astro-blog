---
title: "残差动量因子：先剥掉市场与行业 beta 再买相对强势股，为什么它比原始动量更干净、又在行业轮动里露馅"
description: "真值已知的受控模拟把动量拆成两层：个股特质漂移、市场与行业 beta。行业因子是纯噪声时，原始动量样本外净夏普只有 −0.062，残差动量 2.161，行业中性残差动量 2.592；21 日秩 IC 从 0.018 升到 0.046。行业趋势持续时结论整个翻过来：原始动量 1.892，残差动量掉到 0.806，行业中性只剩 0.633。残差化处理的是 beta 污染，不是免费的 alpha 增强——它同时把真实的行业动量一起剥掉。本文还给出无截距回归的关键实现细节、10bp 成本下的回看窗口敏感性，以及换手率接近 0.8 时的落地边界。"
publishDate: '2026-12-14T22:45:00Z'
tags:
  - 量化
  - 因子投资
  - 动量
  - Python
language: zh
difficulty: advanced
image: /images/residual-momentum-factor/fig1_signal_scatter.png
---

动量因子最容易被忽略的一点是，过去一百多天的收益率里混着三样东西：个股自己的特质漂移、市场的共同涨跌、以及所属行业整体的强弱。直接按过去收益排序，等于把这三样东西一起当成选股信号。残差动量的做法是先用一个因子模型解释掉市场与行业部分，只对剩下的残差累加排序。直觉上这更干净，但干净不等于更强——被剥掉的部分究竟是噪声还是真信号，决定了方法的成败。本文用两个真值完全已知的模拟世界把这件事拆开，并把实现中最容易踩的坑和成本敏感性一并算清楚。

## 一、两个世界与一套选股规则

模拟 300 只股票、12 个行业、每个行业 25 只，共 2400 个交易日。前 1200 天用于形成信号，样本外从第 1218 天开始，每 21 个交易日调仓一次。个股收益由四块构成：市场因子乘以个股 beta、所属行业因子、一个衰减系数 0.99 的特质 alpha 过程、以及日度特异性噪声。特质 alpha 的平稳标准差设为 0.03%，特异性噪声 0.6%，市场因子日波动 0.8%。

两个世界的差别只在行业因子。世界 A 中行业因子是独立同分布的日度噪声，标准差 0.8%，行业之间今天谁强明天谁弱毫无延续性；世界 B 中行业因子是一阶自回归过程，衰减系数 0.99、平稳标准差 0.02%，行业强弱可以持续数月。世界 A 的行业收益是必须剥掉的污染，世界 B 的行业收益是真实可预测的趋势。除了这一处，两个世界的特质 alpha 和噪声设定完全相同。

每个调仓日，原始动量是过去 126 天收益的均值。残差动量先用同一段窗口把个股收益对市场因子和 12 个行业因子做最小二乘回归，再取残差均值。行业中性版本在此基础上再对每个行业内部做一次去均值。三个信号都做横截面排序，买前 10%、卖后 10%，等权配置，单边换手按 10 个基点计费。

![图1 两个动量信号在横截面上的分歧](/images/residual-momentum-factor/fig1_signal_scatter.png)

这里有一个实现细节决定成败：回归**不能带截距项**。带截距的最小二乘残差在样本内按构造加总为零，取均值后几乎所有股票的残差动量都变成数值噪声，信号被凭空抹掉。去掉截距后，残差均值才对应那段窗口里的特质收益。世界 A 中两个信号的横截面相关系数只有 0.597，说明排序结果有实质分歧，而不是换了个名字的同一个因子。

## 二、行业因子是噪声时，剥掉 beta 就是净赚

世界 A 的样本外结果非常直接。原始动量净夏普 −0.062，累计损益 −0.030；残差动量净夏普 2.161，累计损益 0.412；行业中性残差动量进一步升到 2.592，累计 0.389。21 日秩 IC 从原始动量的 0.018 升到残差动量的 0.046，提升约 1.5 倍。换手率三者相近，分别在 0.82、0.76、0.77，所以夏普差异不是成本口径造成的。

![图2 样本外累计损益路径](/images/residual-momentum-factor/fig2_cumulative_pnl.png)

原始动量在这里为什么完全失效？因为行业噪声在半年窗口里的均值可达千分之几，比个股特质 alpha 的信号还大。按原始收益排序，实际上是在挑哪些股票过去半年碰巧赶上了行业的随机强势，而这与未来的个股表现毫无关系。回归把行业因子解释掉之后，排序才落到真正的特质漂移上。行业中性版本再去掉行业内共同残差，把最后一个可能的行业污染来源也切掉，所以夏普再高出一截。

需要注意的是，这里假设 researcher 知道正确的因子集合。真实市场里因子模型漏掉的风格暴露会继续留在残差里，剥不干净；反过来，把有预测力的因子错当成噪声剥掉，就会滑向世界 B 的情形。

## 三、行业趋势一持续，残差化就把真信号也剥掉了

世界 B 的结论几乎完全反转。原始动量净夏普 1.892，累计损益 0.371；残差动量降到 0.806，累计 0.096；行业中性版本只剩 0.633。21 日秩 IC 从 0.067 降到 0.019。原始动量的换手率反而最低，为 0.733，残差类策略接近 1.08——在这个世界里，剥掉行业暴露不仅要承受更差的信号，还要付更多手续费。

![图3 两个世界的净夏普与 21 日秩 IC 对比](/images/residual-momentum-factor/fig3_sharpe_ic.png)

原因并不神秘：世界 B 的行业因子是自回归的，过去半年的行业强弱本身就是对未来行业强弱的有效预测。原始动量排序无意中利用了这条信息，虽然它同时还背着市场 beta 的噪声，但净效果仍然为正。残差动量严格执行行业中性，等于主动放弃了这条最值钱的信息，只剩下较弱的个股特质 alpha。这说明残差动量并不是原始动量的严格升级版，而是对「beta 部分不可预测」这一假设下注。假设成立时它显著占优，假设不成立时它会系统性跑输。

```python
# -*- coding: utf-8 -*-
"""Residual momentum vs raw momentum: controlled simulation with and without industry rotation.

Outputs five PNG figures and one results.json under public/images/residual-momentum-factor/.
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "residual-momentum-factor")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.unicode_minus": False, "figure.dpi": 110})

N, J, T = 300, 12, 2400
TRAIN, H, L = 1200, 21, 126
TOP_FRAC = 0.10


def simulate(phi_ind, seed, alpha_sd=0.0006, ind_sd=0.008, idio_sd=0.006, mkt_sd=0.008):
    rng = np.random.default_rng(seed)
    ind_of = np.repeat(np.arange(J), N // J)
    beta_m = rng.normal(1.0, 0.25, N)
    # persistent idiosyncratic alpha
    phi_a = 0.99
    sig_a = alpha_sd * np.sqrt(1.0 - phi_a ** 2)
    alpha = np.zeros((T, N))
    a = np.zeros(N)
    for t in range(T):
        a = phi_a * a + rng.normal(0.0, sig_a, N)
        alpha[t] = a
    mkt = rng.normal(0.0, mkt_sd, T)
    phi = phi_ind
    sig_f = ind_sd * np.sqrt(1.0 - phi ** 2) if phi > 0 else ind_sd
    fac = np.zeros((T, J))
    f = np.zeros(J)
    for t in range(T):
        f = phi * f + rng.normal(0.0, sig_f, J)
        fac[t] = f
    noise = rng.normal(0.0, idio_sd, (T, N))
    ind_fac = fac[:, ind_of]
    ret = beta_m[None, :] * mkt[:, None] + ind_fac + alpha + noise
    return ret, mkt, fac, alpha, ind_of, beta_m


def make_signals(ret, mkt, fac, ind_of, t, lookback=L):
    sl = slice(t - lookback, t)
    R = ret[sl]
    raw = R.mean(axis=0)
    # No intercept: an intercept forces residual sums to zero and destroys the signal.
    X = np.column_stack([mkt[sl], fac[sl]])
    coef, *_ = np.linalg.lstsq(X, R, rcond=None)
    resid = R - X @ coef
    res = resid.mean(axis=0)
    # industry-demeaned residual signal
    neu = res.copy()
    for j in range(J):
        idx = np.where(ind_of == j)[0]
        neu[idx] -= neu[idx].mean()
    return raw, res, neu


def rank_weights(sig, k):
    order = np.argsort(sig)
    n_long = int(round(len(sig) * TOP_FRAC))
    w = np.zeros(len(sig))
    w[order[-n_long:]] = 1.0 / n_long
    w[order[:n_long]] = -1.0 / n_long
    return w


def backtest(ret, signals, start, end, horizon=H, cost=0.0):
    """Signals[start], signals[start+H], ...; hold from t to t+H."""
    w_prev = None
    pnl = []
    turnover = []
    ts = []
    for t in range(start, end - horizon, horizon):
        w = rank_weights(signals[t], t)
        if w_prev is not None:
            to = 0.5 * np.abs(w - w_prev).sum()
            turnover.append(to)
        else:
            turnover.append(0.0)
        w_prev = w
        for k in range(1, horizon + 1):
            pnl.append(float(w @ ret[t + k]))
            ts.append(t + k)
        # apply cost to first day of the holding period
        pnl[-horizon] -= cost * turnover[-1]
    pnl = np.array(pnl)
    sharpe = float(pnl.mean() / pnl.std(ddof=1) * np.sqrt(252)) if pnl.std() > 0 else 0.0
    return {
        "sharpe": sharpe,
        "cum": float(np.cumsum(pnl)[-1]),
        "turnover": float(np.mean(turnover[1:])),
        "pnl": pnl,
        "ts": np.array(ts),
    }


def mean_ic(ret, sig_func, start, end, horizons):
    out = {}
    for hh in horizons:
        vals = []
        for t in range(start, end - hh, H):
            try:
                s = sig_func(t)
            except KeyError:
                continue
            fwd = ret[t + hh] - ret[t] if hh == 1 else ret[t + 1:t + hh + 1].sum(axis=0)
            vals.append(spearmanr(s, fwd).statistic)
        out[hh] = float(np.mean(vals))
    return out


def run():
    res = {}
    figs = []

    # ---- scenario A: no industry rotation ----
    retA, mktA, facA, alphaA, ind, beta = simulate(0.0, 20261214, alpha_sd=0.0003, ind_sd=0.008)
    sigA = {}
    for t in range(L, T - H, H):
        raw, r, neu = make_signals(retA, mktA, facA, ind, t)
        sigA[t] = (raw, r, neu)
    raw_arr = {t: v[0] for t, v in sigA.items()}
    res_arr = {t: v[1] for t, v in sigA.items()}
    neu_arr = {t: v[2] for t, v in sigA.items()}

    # ---- scenario B: strong industry rotation ----
    retB, mktB, facB, alphaB, _, _ = simulate(0.99, 20261215, alpha_sd=0.0003, ind_sd=0.0002)
    sigB = {}
    for t in range(L, T - H, H):
        raw, r, neu = make_signals(retB, mktB, facB, ind, t)
        sigB[t] = (raw, r, neu)
    raw_arrB = {t: v[0] for t, v in sigB.items()}
    res_arrB = {t: v[1] for t, v in sigB.items()}
    neu_arrB = {t: v[2] for t, v in sigB.items()}

    start = min(t for t in sigA if t >= TRAIN)
    res["oos_start"] = int(start)
    btA = {k: backtest(retA, v, start, T, cost=0.001) for k, v in
           (("raw", raw_arr), ("res", res_arr), ("neu", neu_arr))}
    btB = {k: backtest(retB, v, start, T, cost=0.001) for k, v in
           (("raw", raw_arrB), ("res", res_arrB), ("neu", neu_arrB))}

    for s, d in (("A", btA), ("B", btB)):
        for k, v in d.items():
            res[f"sharpe_{s}_{k}"] = round(v["sharpe"], 6)
            res[f"cum_{s}_{k}"] = round(v["cum"], 6)
            res[f"turnover_{s}_{k}"] = round(v["turnover"], 6)

    # figure 1: signal scatter, scenario A
    t0 = min(t for t in sigA if t >= start + 400)
    r0, e0, _ = sigA[t0]
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    sc = ax.scatter(r0, e0, c=ind, cmap="tab20", s=18, alpha=0.8)
    ax.axhline(0, color="0.4", lw=0.8)
    ax.axvline(0, color="0.4", lw=0.8)
    ax.set_xlabel("Raw momentum (mean past 126d return)")
    ax.set_ylabel("Residual momentum (mean OLS residual)")
    ax.set_title("Scenario A: industry beta is noise")
    fig.colorbar(sc, ax=ax, label="Industry id")
    fig.tight_layout()
    p = os.path.join(OUT, "fig1_signal_scatter.png")
    fig.savefig(p)
    plt.close(fig)
    figs.append(p)
    res["signal_corr_A"] = round(float(np.corrcoef(r0, e0)[0, 1]), 6)

    # figure 2: cumulative pnl
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, d, title in ((axes[0], btA, "A: no industry rotation"),
                         (axes[1], btB, "B: persistent industry trends")):
        for name, color in (("raw", "#c0392b"), ("res", "#2166ac"), ("neu", "#2e8b57")):
            ax.plot(d[name]["ts"], np.cumsum(d[name]["pnl"]), label=name, color=color, lw=1.2)
        ax.axhline(0, color="0.5", lw=0.7)
        ax.set_title(title)
        ax.set_xlabel("Trading day")
        ax.set_ylabel("Cumulative daily PnL")
        ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    p = os.path.join(OUT, "fig2_cumulative_pnl.png")
    fig.savefig(p)
    plt.close(fig)
    figs.append(p)

    # figure 3: Sharpe and IC comparison
    icA = mean_ic(retA, lambda t: raw_arr[t], start, T, [1, 5, 21])
    icAe = mean_ic(retA, lambda t: res_arr[t], start, T, [1, 5, 21])
    icB = mean_ic(retB, lambda t: raw_arrB[t], start, T, [1, 5, 21])
    icBe = mean_ic(retB, lambda t: res_arrB[t], start, T, [1, 5, 21])
    for k, d in (("A", (icA, icAe)), ("B", (icB, icBe))):
        for h in (1, 5, 21):
            res[f"ic_{k}_raw_{h}"] = round(d[0][h], 6)
            res[f"ic_{k}_res_{h}"] = round(d[1][h], 6)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, d, icr, ice, title in (
            (axes[0], btA, icA, icAe, "A: no rotation"),
            (axes[1], btB, icB, icBe, "B: industry rotation")):
        names = ["raw", "res", "neu"]
        vals = [d[n]["sharpe"] for n in names]
        ax.bar(names, vals, color=["#c0392b", "#2166ac", "#2e8b57"])
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
        ax.set_ylabel("Net Sharpe (10bp unit turnover)")
        ax.set_title(f"{title}   IC21 raw {icr[21]:.3f} / res {ice[21]:.3f}")
        ax.set_ylim(0, max(1.0, max(vals) * 1.2))
    fig.tight_layout()
    p = os.path.join(OUT, "fig3_sharpe_ic.png")
    fig.savefig(p)
    plt.close(fig)
    figs.append(p)

    # figure 4: cost and lookback sensitivity, scenario A
    costs = np.array([0.0, 0.0005, 0.001, 0.002, 0.004])
    looks = [63, 126, 252]
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for lb, color in zip(looks, ["#762a83", "#2166ac", "#1b7837"]):
        sig = {}
        for t in range(lb, T - H, H):
            _, e, _ = make_signals(retA, mktA, facA, ind, t, lookback=lb)
            sig[t] = e
        vals = [backtest(retA, sig, start, T, cost=float(c))["sharpe"] for c in costs]
        ax.plot(costs * 10000, vals, marker="o", color=color, label=f"lookback {lb}d")
        res[f"cost_curve_A_{lb}"] = [round(float(v), 6) for v in vals]
    ax.set_xlabel("Cost per unit one-way turnover (bp)")
    ax.set_ylabel("Net Sharpe")
    ax.set_title("Residual momentum cost sensitivity (scenario A)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = os.path.join(OUT, "fig4_cost_sensitivity.png")
    fig.savefig(p)
    plt.close(fig)
    figs.append(p)

    # figure 5: IC decay across horizons
    hz = [1, 5, 10, 21, 42]
    icA_raw = mean_ic(retA, lambda t: raw_arr[t], start, T, hz)
    icA_res = mean_ic(retA, lambda t: res_arr[t], start, T, hz)
    icB_raw = mean_ic(retB, lambda t: raw_arrB[t], start, T, hz)
    icB_res = mean_ic(retB, lambda t: res_arrB[t], start, T, hz)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, ir, ie, title in ((axes[0], icA_raw, icA_res, "A: no rotation"),
                              (axes[1], icB_raw, icB_res, "B: industry rotation")):
        ax.plot(hz, [ir[h] for h in hz], marker="o", color="#c0392b", label="raw")
        ax.plot(hz, [ie[h] for h in hz], marker="s", color="#2166ac", label="residual")
        ax.axhline(0, color="0.5", lw=0.7)
        ax.set_xlabel("Forward horizon (days)")
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Mean cross-sectional rank IC")
    fig.tight_layout()
    p = os.path.join(OUT, "fig5_ic_decay.png")
    fig.savefig(p)
    plt.close(fig)
    figs.append(p)

    for k in hz:
        res[f"icdecay_A_raw_{k}"] = round(icA_raw[k], 6)
        res[f"icdecay_A_res_{k}"] = round(icA_res[k], 6)
        res[f"icdecay_B_raw_{k}"] = round(icB_raw[k], 6)
        res[f"icdecay_B_res_{k}"] = round(icB_res[k], 6)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, sort_keys=True, indent=1)
    print(json.dumps(res, sort_keys=True))
    return res, figs


if __name__ == "__main__":
    run()
```

## 四、IC 衰减与成本：优势不是白拿的

把预测视野从 1 天拉到 42 天，世界 A 中残差动量的平均秩 IC 从 −0.012 逐步升到 0.065，原始动量则从 −0.052 只回到 0.020；世界 B 中原始动量在 10 日视野达到 0.075、42 日维持 0.092，残差动量全程在 0.012 到 0.028 之间徘徊。两条曲线的形状本身就暴露了信号来源：残差信号需要时间让特质漂移累积，行业动量信号则在短中期最强。

![图4 预测视野上的秩 IC 衰减](/images/residual-momentum-factor/fig5_ic_decay.png)

成本敏感性同样值得单独看。世界 A 的残差动量在回看窗口 126 天时，净夏普从零成本 2.382 降到 10bp 的 2.161、20bp 的 1.931、40bp 的 1.462；63 天窗口从 1.903 掉到 0.578，衰减明显更陡；252 天窗口从 1.926 降到 1.332。短窗口信号更新快但换手更高，成本一抬升就不再划算。在 10bp 这一档，126 天是三者中最优的，这也解释了为什么常见实现倾向于半年左右的残差回看期。

![图5 单边成本与回看窗口的净夏普敏感性](/images/residual-momentum-factor/fig4_cost_sensitivity.png)

## 五、落地时该记住什么

第一，残差动量的收益来自对 beta 结构的明确判断，不是来自更复杂的回归。如果组合本来就被行业风险预算约束着，行业中性是合规要求而非选股 alpha；如果目标是拿行业轮动收益，残差化就是主动放弃收益来源。第二，无截距回归是硬约束，带截距的残差均值恒为零，这类错误不会报错，只会让回测结果莫名其妙地接近零。第三，换手率在 0.76 以上，10bp 成本已经吃掉约九个百分点的夏普，实盘前必须按自己的冲击成本重算，不能照搬零成本回测。第四，本文的两个世界是刻意纯净的合成数据，真实市场里市场 beta 本身时变、行业分类有交叉、因子模型有遗漏变量，残差里剩下的东西不会像模拟里这么整齐。

一个实用的折中是把两个信号都算出来，观察它们各自与未来收益的秩 IC：当原始动量的 IC 主要来自行业内共同成分时，说明当前处在类似世界 B 的状态，可以保留行业暴露；当行业内共同成分对未来几乎没有预测力时，残差化才值得做。这个判断应当滚动更新，而不是一次设定后长期不变。

## 小结

在同一批特质 alpha 上，残差动量在行业因子不可预测时把净夏普从 −0.062 抬到 2.161，行业中性版本到 2.592；一旦行业趋势持续，原始动量反以 1.892 领先，残差类策略只剩 0.806 与 0.633。方法本身没有绝对优劣，它检验的是你对 beta 可预测性的假设。把这条假设写进策略文档，比笼统地说残差动量更干净要有用得多。
