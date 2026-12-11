---
title: "日内反转回测年化 Sharpe 10.2，A 股 T+1 下却根本执行不了：真正能落地的隔夜反转只有 2.7，成本升到 10bp 还会翻负"
description: "固定种子 20261211、500 天 60 只股票的真值已知实验：上午跌幅最大的 10 只在下午反弹，T+0 名义策略年化 Sharpe 10.23、累计收益 169.7%，但 A 股 T+1 不允许当日买入当日卖出，这条线是画饼。尾盘按全天跌幅选股、次日开盘平的隔夜策略 Sharpe 2.73；用上午信号拖到次日收盘平则 Sharpe −4.03。单边成本从 5bp 升到 10bp，隔夜策略 Sharpe 从 2.73 翻到 −3.27。附完整可运行代码与五张真实计算图。"
publishDate: '2026-12-11T04:20:00Z'
tags:
  - 量化
  - A股
  - 日内反转
  - 回测陷阱
  - Python
language: zh
difficulty: advanced
---

## 一、结论先行：回测里最赚的那条线，恰恰是不能执行的

日内反转是 A 股最经典的异象之一：上午跌得狠的股票，下午往往回补。写个回测很容易——每天午盘按上午跌幅排序买入前十只，收盘平掉，年化 Sharpe 动辄两位数。问题是 A 股实行 T+1：今天买的股票今天不能卖。那条 Sharpe 10 的曲线，从制度上就不存在。

本文用一个真值已知的蒙特卡洛把这件事的账算到底。实验把反转拆成两层：**日内反转**（下午收益对上午收益回归，真系数 −0.18）和**隔夜反转**（次日开盘收益对当日全天收益回归，真系数 −0.06）。前者只有 T+0 能抓，后者才是 T+1 制度下真正能落地的。五个结论都来自固定种子 20261211 的真实计算：

- **信号都在，估计也准**：日内回归 β=−0.1719（真 −0.18，t=−35.8），隔夜回归 β=−0.0641（真 −0.06，t=−19.5）。两层反转都是真信号，不是噪声。
- **名义与可执行差 3.7 倍**：T+0 名义策略 Sharpe 10.23、累计收益 169.7%；T+1 隔夜策略 Sharpe 2.73、累计 25.3%。差的不是运气，是制度。
- **信号过期比没有信号更糟**：用上午跌幅选股、拖到次日收盘才平，Sharpe −4.03、累计亏 44.0%。反转是短命的，错过窗口就只剩成本与噪声。
- **成本是隔夜策略的生死线**：单边成本 5bp 时 Sharpe 2.73，升到 10bp 直接翻负到 −3.27，20bp 时 −15.25。名义策略因为单日收益厚，扛成本能力强得多——这正是它虚高的原因之一。
- **隔夜信号只活一天**：滞后 1 天的回归 β=−0.064、t=−19.5；滞后 2 天 β=−0.0019、t=−0.58 已经不显著。隔夜反转是一次性的，不是可以慢慢兑现的动量。

先说边界：这是受控模拟，不是实盘收益预测。真实 A 股的涨跌停、停牌、冲击成本、可借券约束都会进一步压低可执行收益。本文的价值在于把「名义—可执行」这条裂缝量化出来，而不是给出某个能直接下单的策略。

## 二、方法：把两层反转分开，才能看清制度成本

数据生成的关键是让两层反转各归各位。上午收益 $r_{am}\sim N(\mu,\sigma_{am}^2)$；下午收益对上午的偏离做均值回复，$r_{pm}=-\theta_{intra}(r_{am}-\mu)+\epsilon$；隔夜收益对**当天全天**收益做反向，$r_{on}[t+1]=-\theta_{on}(r_{day}[t]-\bar r_{day}[t])+\epsilon$。这样日内反转只存在于 $am\to pm$，隔夜反转只存在于 $day[t]\to on[t+1]$。

三种策略的区别仅在建仓与平仓时点。T+0 名义：午盘按 $r_{am}$ 选跌幅前十，收盘平——违反 T+1，画饼。T+1 隔夜：尾盘按全天跌幅选前十，次日开盘平——合规且信号对路。T+1 过期：尾盘按上午跌幅选前十，次日收盘平——合规但信号已经衰减完。三种策略用同一批随机数、同一持仓数、同一成本，差异只来自时点。

```python
# -*- coding: utf-8 -*-
"""A 股 T+1 下的日内反转可执行性：名义 T+0 收益 vs 真正能落地的隔夜反转。

自包含：numpy/matplotlib 即可运行。所有数字来自固定种子 20261211 的真实蒙特卡洛。
数据生成含两层反转：日内 r_pm=-theta_intra*r_am（T+0 才能抓），
隔夜 r_on[t+1]=-theta_on*(当日全天收益)（T+1 尾盘建仓次日开盘平可抓）。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np

SEED = 20261211
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "t-plus-one-intraday-reversal-backtest")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"

T_DAYS, N_STOCK = 500, 60
MU_AM, SIG_AM = 0.0002, 0.012
SIG_PM = 0.010
MU_ON, SIG_ON = 0.0001, 0.008
THETA_INTRA = 0.18
THETA_ON = 0.06
COST = 0.0005  # 单边 5bp（佣金+冲击）


def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        v = float(v)
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def make_data(seed=SEED, theta_intra=THETA_INTRA, theta_on=THETA_ON):
    rng = np.random.default_rng(seed)
    r_am = rng.normal(MU_AM, SIG_AM, (T_DAYS, N_STOCK))
    r_pm = -theta_intra * (r_am - MU_AM) + rng.normal(0, SIG_PM, (T_DAYS, N_STOCK))
    # 隔夜反转：今天全天跌得多的，明早开盘反弹（T+1 尾盘建仓可抓）
    r_day = r_am + r_pm
    r_on = np.zeros((T_DAYS, N_STOCK))
    r_on[1:] = -theta_on * (r_day[:-1] - r_day[:-1].mean(axis=1, keepdims=True)) \
        + rng.normal(MU_ON, SIG_ON, (T_DAYS - 1, N_STOCK))
    r_on[0] = rng.normal(MU_ON, SIG_ON, N_STOCK)
    return r_am, r_pm, r_on


def ols_beta(x, y):
    x = x - x.mean()
    y = y - y.mean()
    beta = float((x @ y) / (x @ x))
    resid = y - beta * x
    se = float(np.sqrt((resid @ resid) / (len(x) - 2) / (x @ x)))
    return beta, se, beta / se


def strategy_returns(r_am, r_pm, r_on, k=10, cost=COST):
    """四种策略的日收益序列（等权、只做多跌幅最大的 k 只，A 股不含做空）。"""
    n = T_DAYS
    # T+0 名义（不可执行）：t 日午盘按上午跌幅选股，收盘平
    nominal = np.zeros(n)
    for t in range(n):
        losers = np.argsort(r_am[t])[:k]
        nominal[t] = r_pm[t, losers].mean() - 2 * cost
    # T+1 隔夜（可执行）：t 日尾盘按全天跌幅选股，t+1 开盘平
    overnight = np.zeros(n)
    for t in range(n - 1):
        losers = np.argsort(r_am[t] + r_pm[t])[:k]
        overnight[t + 1] = r_on[t + 1, losers].mean() - 2 * cost
    # T+1 次日平（可执行但信号过期）：t 日尾盘按上午跌幅选股，t+1 收盘平
    t1_stale = np.zeros(n)
    for t in range(n - 1):
        losers = np.argsort(r_am[t])[:k]
        t1_stale[t + 1] = (r_am[t + 1, losers] + r_pm[t + 1, losers]).mean() - 2 * cost
    # 市场基准（等权持有全池）
    bench = (r_am + r_pm).mean(axis=1)
    return nominal, overnight, t1_stale, bench


def stats(r):
    r = np.asarray(r)
    r = r[np.isfinite(r)]
    mu = float(r.mean())
    sd = float(r.std(ddof=1))
    sharpe = mu / sd * np.sqrt(252) if sd > 0 else 0.0
    cum = float(np.prod(1 + r) - 1)
    return {"mean": mu, "std": sd, "sharpe": sharpe, "cum": cum,
            "win": float(np.mean(r > 0))}


def main():
    rng = np.random.default_rng(SEED)
    res = {}
    r_am, r_pm, r_on = make_data()

    # ---- 实验 1：两层反转强度的回归估计 ----
    beta_pm, se_pm, t_pm = ols_beta(r_am.ravel(), r_pm.ravel())
    r_day = r_am + r_pm
    beta_on, se_on, t_on = ols_beta(r_day[:-1].ravel(), r_on[1:].ravel())
    res["exp1_signal"] = {"beta_pm": beta_pm, "se_pm": se_pm, "t_pm": t_pm,
                          "beta_on": beta_on, "se_on": se_on, "t_on": t_on,
                          "true_intra": THETA_INTRA, "true_on": THETA_ON}

    # ---- 实验 2：四策略对比（k=10，成本 5bp） ----
    nom, ovn, stale, bench = strategy_returns(r_am, r_pm, r_on, k=10, cost=COST)
    res["exp2_strategies"] = {"nominal": stats(nom), "overnight": stats(ovn),
                              "t1_stale": stats(stale), "benchmark": stats(bench)}

    # ---- 实验 3：成本扫描（名义 vs 隔夜 vs 过期） ----
    rows3 = []
    for c in [0.0, 0.0002, 0.0005, 0.0010, 0.0020]:
        n, o, s, _ = strategy_returns(r_am, r_pm, r_on, k=10, cost=c)
        rows3.append({"cost_bp": c * 10000,
                      "nominal_sharpe": stats(n)["sharpe"],
                      "overnight_sharpe": stats(o)["sharpe"],
                      "stale_sharpe": stats(s)["sharpe"]})
    res["exp3_cost"] = rows3

    # ---- 实验 4：持仓数 k 扫描 ----
    rows4 = []
    for k in [1, 3, 5, 10, 20, 40]:
        n, o, s, _ = strategy_returns(r_am, r_pm, r_on, k=k, cost=COST)
        rows4.append({"k": k, "nominal_sharpe": stats(n)["sharpe"],
                      "overnight_sharpe": stats(o)["sharpe"],
                      "stale_sharpe": stats(s)["sharpe"],
                      "overnight_mean_bp": stats(o)["mean"] * 10000})
    res["exp4_k"] = rows4

    # ---- 实验 5：反转信号的多日衰减（滞后 h 天） ----
    rows5 = []
    for h in [0, 1, 2, 3, 5, 10]:
        if h == 0:
            x, y = r_day.ravel(), r_on.ravel()
        else:
            x = r_day[:-h].ravel()
            y = r_on[h:].ravel()
        b, se, t = ols_beta(x, y)
        rows5.append({"lag": h, "beta": b, "t": t})
    res["exp5_decay"] = rows5

    # ---- 实验 6：反转强度参数扫描（名义/可执行 sharpe 如何变） ----
    rows6 = []
    for tie, ton in [(0.0, 0.0), (0.08, 0.03), (0.18, 0.06), (0.30, 0.12), (0.45, 0.05)]:
        ra, rp, ro = make_data(theta_intra=tie, theta_on=ton)
        n, o, s, _ = strategy_returns(ra, rp, ro, k=10, cost=COST)
        rows6.append({"theta_intra": tie, "theta_on": ton,
                      "nominal_sharpe": stats(n)["sharpe"],
                      "overnight_sharpe": stats(o)["sharpe"],
                      "gap": stats(n)["sharpe"] - stats(o)["sharpe"]})
    res["exp6_regime"] = rows6

    # ---- 图 1：两层反转散点 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    idx = rng.choice(r_am.size, 3000, replace=False)
    axes[0].scatter(r_am.ravel()[idx], r_pm.ravel()[idx], s=6, alpha=0.3, color=BLUE)
    xs = np.linspace(r_am.min(), r_am.max(), 50)
    axes[0].plot(xs, beta_pm * xs, color=RED, lw=2,
                 label=f"β={beta_pm:.3f}（真 −{THETA_INTRA}）")
    axes[0].set_xlabel("上午收益 r_am")
    axes[0].set_ylabel("下午收益 r_pm")
    axes[0].set_title(f"图1a 日内反转：t={t_pm:.1f}")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.2)
    axes[1].scatter(r_day[:-1].ravel()[idx % (r_day[:-1].size)],
                    r_on[1:].ravel()[idx % (r_on[1:].size)], s=6, alpha=0.3, color=GREEN)
    xs2 = np.linspace(r_day.min(), r_day.max(), 50)
    axes[1].plot(xs2, beta_on * xs2, color=ORANGE, lw=2,
                 label=f"β={beta_on:.3f}（真 −{THETA_ON}）")
    axes[1].set_xlabel("当日全天收益 r_day")
    axes[1].set_ylabel("次日隔夜收益 r_on")
    axes[1].set_title(f"图1b 隔夜反转：t={t_on:.1f}")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_two_reversals.png"), dpi=140)
    plt.close(fig)

    # ---- 图 2：四策略累计净值 ----
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for r, lab, col in [(nom, "T+0 名义（当日不可执行）", RED),
                        (ovn, "T+1 隔夜（可执行）", GREEN),
                        (stale, "T+1 信号过期（可执行）", ORANGE),
                        (bench, "等权持有基准", BLUE)]:
        cum = np.cumprod(1 + r)
        ax.plot(cum, label=lab, color=col, lw=1.6)
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.set_xlabel("交易日")
    ax.set_ylabel("累计净值（成本 5bp/边）")
    ax.set_title("图2 名义收益遥遥领先，但 T+0 那条线根本执行不了")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_equity_curves.png"), dpi=140)
    plt.close(fig)

    # ---- 图 3：成本扫描 ----
    fig, ax = plt.subplots(figsize=(9, 5))
    cs = [r["cost_bp"] for r in rows3]
    ax.plot(cs, [r["nominal_sharpe"] for r in rows3], "o-", color=RED, label="T+0 名义")
    ax.plot(cs, [r["overnight_sharpe"] for r in rows3], "s-", color=GREEN, label="T+1 隔夜")
    ax.plot(cs, [r["stale_sharpe"] for r in rows3], "^--", color=ORANGE, label="T+1 过期信号")
    ax.axhline(0, color="gray", lw=1)
    ax.set_xlabel("单边成本（基点）")
    ax.set_ylabel("年化 Sharpe")
    ax.set_title("图3 成本上升时隔夜策略先翻负")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_cost_scan.png"), dpi=140)
    plt.close(fig)

    # ---- 图 4：k 扫描 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ks = [r["k"] for r in rows4]
    axes[0].plot(ks, [r["nominal_sharpe"] for r in rows4], "o-", color=RED, label="T+0 名义")
    axes[0].plot(ks, [r["overnight_sharpe"] for r in rows4], "s-", color=GREEN, label="T+1 隔夜")
    axes[0].plot(ks, [r["stale_sharpe"] for r in rows4], "^--", color=ORANGE, label="T+1 过期")
    axes[0].set_xlabel("持仓股票数 k")
    axes[0].set_ylabel("年化 Sharpe")
    axes[0].set_title("图4a 持仓越集中，名义 Sharpe 越高")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.2)
    axes[1].bar([str(k) for k in ks], [r["overnight_mean_bp"] for r in rows4], color=GREEN)
    axes[1].set_xlabel("持仓股票数 k")
    axes[1].set_ylabel("隔夜策略日均收益（基点）")
    axes[1].set_title("图4b 可执行策略的收益被成本吃掉")
    axes[1].grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_k_scan.png"), dpi=140)
    plt.close(fig)

    # ---- 图 5：衰减 + 参数扫描 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    lags = [r["lag"] for r in rows5]
    axes[0].plot(lags, [r["beta"] for r in rows5], "o-", color=BLUE)
    axes[0].axhline(0, color="gray", lw=1)
    axes[0].set_xlabel("滞后天数 h")
    axes[0].set_ylabel("隔夜回归 β")
    axes[0].set_title("图5a 反转信号隔夜后迅速衰减")
    axes[0].grid(alpha=0.2)
    labels = [f"{r['theta_intra']:.2f}/{r['theta_on']:.2f}" for r in rows6]
    x = np.arange(len(labels))
    axes[1].bar(x - 0.18, [r["nominal_sharpe"] for r in rows6], 0.36,
                color=RED, label="T+0 名义")
    axes[1].bar(x + 0.18, [r["overnight_sharpe"] for r in rows6], 0.36,
                color=GREEN, label="T+1 隔夜")
    axes[1].set_xticks(x, labels)
    axes[1].set_xlabel("(日内反转, 隔夜反转) 真参数")
    axes[1].set_ylabel("年化 Sharpe")
    axes[1].set_title("图5b 名义与可执行的差距随结构变化")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_decay_regime.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```

## 三、两层信号：都很显著，但活的时间完全不同

第一张图把两层反转画在一起。左图是上午收益对下午收益，拟合线斜率 −0.1719，t 值 −35.8；右图是当日全天收益对次日隔夜收益，斜率 −0.0641，t 值 −19.5。两层都是统计上铁板钉钉的真信号。

但第五张图左半边揭示关键差别：隔夜回归的 β 只有在滞后 1 天时显著（−0.0641，t=−19.5），滞后 2 天就掉到 −0.0019、t=−0.58，滞后 5 天甚至翻正。这说明隔夜反转兑现窗口只有一天——尾盘建仓、次日开盘平，正好卡在窗口内；拖到次日收盘，信号已经没了。这不是执行细节，是决定策略生死的结构。

![1](/images/t-plus-one-intraday-reversal-backtest/fig1_two_reversals.png)

## 四、三条净值曲线：最赚的那条是画饼

第二张图是四种方案的 500 日累计净值（成本 5bp/边）。T+0 名义线一骑绝尘，累计收益 169.7%，年化 Sharpe 10.23——但它在 A 股不存在。真正可执行的 T+1 隔夜线累计 25.3%、Sharpe 2.73，虽然薄，却是真的。最触目惊心的是 T+1 过期线：用上午信号拖到次日收盘平，累计亏 44.0%、Sharpe −4.03，比什么都不做的等权基准（Sharpe 1.02）差得多。

很多人回测出场晚一点，以为只是「少赚一些」。这里的结果说：晚一个出场时点，可以把正信号做成负收益。原因就是信号寿命只有一天，隔夜的反弹第二天早就走完了，剩下的只有持仓风险和交易成本。

![2](/images/t-plus-one-intraday-reversal-backtest/fig2_equity_curves.png)

## 五、成本扫描：隔夜策略比名义策略脆弱得多

第三张图把成本从 0 扫到 20bp。零成本时 T+0 名义 Sharpe 15.37、隔夜 8.72，看着都能活；成本升到 10bp，名义还有 5.09，隔夜已经翻负到 −3.27；20bp 时名义 −5.19、隔夜 −15.25。隔夜策略的信号薄（日均收益 4.54bp），成本一吃就穿；名义策略单日收益厚，扛得住。

这个不对称有大用：它解释了为什么日内反转在学术样本里 Brilliant、在实盘里难做。学术回测常假设零成本或极低冲击，恰好把名义策略最厚的那块利润算进去了；真实交易一加成本， T+1 能兑现的隔夜部分往往所剩无几。做这类策略，成本假设比信号参数更值得较真。

![3](/images/t-plus-one-intraday-reversal-backtest/fig3_cost_scan.png)

## 六、持仓数与结构扫描：集中不是万能的

第四张图看持仓数 $k$。名义策略在 k=10 附近 Sharpe 最高（10.23），隔夜策略却在 k=3 最好（3.70），到 k=40 直接翻负到 −5.02。原因在右图：隔夜日均收益随 k 增加迅速摊薄，k=3 时 9.85bp，k=40 时 −3.95bp。信号只集中在跌幅最深的那几只，持仓一分散，收益就被噪声和成本淹没。

第五张图右半边扫了不同的反转结构。当日内反转强、隔夜反转弱时（0.45/0.05），名义 Sharpe 高达 33.07，隔夜却只有 0.14，差距 32.94——这是最典型的「画饼型」结构：所有 alpha 都在不能执行的那一层。反过来若两层都强（0.30/0.12），名义 20.76、隔夜 9.17，制度损失就小得多。做策略前先估一下 alpha 落在哪一层，比直接看总 Sharpe 有意义。

![4](/images/t-plus-one-intraday-reversal-backtest/fig4_k_scan.png)

![5](/images/t-plus-one-intraday-reversal-backtest/fig5_decay_regime.png)

## 七、落地清单与边界

把这套检验用到自己的反转回测，四条建议：

1. **先问能不能执行**——任何日内买入当日卖出的策略，在 A 股先按 T+1 重写建平仓时点，再看 Sharpe。
2. **测信号寿命**——做滞后 1/2/3/5 天的回归，确认 alpha 到底活几天；寿命一天的别拖到隔日。
3. **成本做敏感性**——单边 5/10/20bp 各跑一遍，隔夜这类薄信号策略在 10bp 就可能翻负。
4. **持仓别盲目分散**——信号集中在最极端的几只时，k 越大反而越差，用 k 扫描找最优点。

边界必须讲清：本文是均值回复的正态模拟，没有涨跌停、停牌、流动性冲击和做空约束，真实可执行收益只会更低。Sharpe 10 这类数字是受控实验的量纲标尺，不是任何实盘承诺。此外隔夜反转的 −0.06 系数是设定值，实盘要先用样本估出来再代入，别照搬。

## 八、小结

T+1 制度的代价，不是把收益打个折，而是直接砍掉一整层 alpha。日内反转年化 Sharpe 10.23 看着漂亮，可它活在 T+0 里；A 股真正能兑现的隔夜反转只有 2.73，还在成本升到 10bp 时翻负。回测时把两层反转分开估、把建平仓时点按制度重写、把成本做敏感性——三步做完，画饼和真收益就分得清了。
