---
title: "Bootstrap 做配对交易的小样本门槛：beta 稳定性筛能挡住伪协整的假仓，但会先误杀真协整"
description: "真协整与伪协整两个世界里各 200 次共同随机数重复、block bootstrap B=200：短样本里 OLS 对冲比率的标准误在真协整下降、伪协整几乎不降。用它当门槛后，伪协整 T=60 时插件法净夏普 −8.19、自助筛拒开 93% 保住本金；但真协整 T=60 也被误杀 72%，要 T≥100 才开始放行。附五张真实计算图与自包含脚本。"
publishDate: '2026-12-14T12:10:00Z'
tags:
  - 量化
  - 配对交易
  - Bootstrap
  - 小样本
  - 受控实验
language: zh
difficulty: advanced
image: "/images/bootstrap-pairs-trading-small-sample/fig1_sharpe_vs_T.png"
---

## 一、结论先行

本站写过不少配对交易的[策略实现](https://blog.halo26812.eu.org/blog/kalman-pairs-trading/)，但有一个问题很少被正面回答：**训练窗短到什么程度，这道价差就不可信了？** 本篇用真值已知的受控实验回答它。

答案是：真正危险的不是「beta 估得准不准」，而是「这两条腿到底协不协整」。短样本里，OLS 的对冲比率在伪协整（两腿各自随机游走）和真协整（价差平稳）下都能算出一个数，但只有真协整下这个数会随样本收敛。block bootstrap 给出的 beta 标准误恰好能区分这两种情形——把它当一道**准入门槛**，就能把伪协整的假仓挡在门外，代价是真协整的短样本也被一起误杀。

| 世界 | T | 插件法净夏普 | 自助筛净夏普 | 自助筛开仓率 |
|---|---|---|---|---|
| 伪协整 | 60 | −8.19 | 0（拒开） | 7% |
| 伪协整 | 200 | −5.61 | 0（拒开） | 28% |
| 真协整 | 60 | +2.36 | 0（拒开） | 28% |
| 真协整 | 100 | +2.73 | +2.21 | 68% |
| 真协整 | 200 | +2.90 | +2.88 | 98% |

![净夏普随训练窗长度的变化](/images/bootstrap-pairs-trading-small-sample/fig1_sharpe_vs_T.png)

这张表把取舍摆得很清楚：门槛在伪协整里价值巨大（把 −8 的灾难挡成 0），但在真协整里要等到 T≥100 才「放手」。它不是免费的午餐，是把一类错误（假仓巨亏）换成另一类错误（错过真机会）。

## 二、为什么 beta 标准误是关键

真协整下，价差 $u_t$ 是平稳的 AR(1)，$x_t$ 是随机游走。OLS 估计 $\hat\beta$ 的误差主要来自 $u$ 与 $x$ 的同期相关，量级随 $T$ 收敛；伪协整下 $y$ 本身就是另一条随机游走，$\hat\beta$ 是两个随机游走回归的比值，分布不随 $T$ 收缩到常数——这是伪回归的经典结论。

block bootstrap 的做法很直接：把训练窗的 $(x,y)$ 按长度为 10 的块整段重抽 200 次，每次重算一次 $\hat\beta^*$，取这 200 个 $\hat\beta^*$ 的标准差当作标准误。它不需要知道真值，只需要数据自己「抖一抖」。

![beta 标准误随训练窗的变化](/images/bootstrap-pairs-trading-small-sample/fig2_se_beta.png)

真协整的标准误从 T=20 的 0.230 单调降到 T=400 的 0.025；伪协整从 0.267 只降到 0.108，慢得多。门槛取两者的几何中点 0.113（由脚本从 T=200 的真协整 90 分位与伪协整中位数自动算出），于是真协整大约 T≥100 才稳定放行，伪协整全程大多被挡。

## 三、门槛如何变成交易决策

回测规则统一：价差 $e=y-\hat\beta x$，标准化 $z=(e-\bar e)/s_e$，$|z|>2$ 开仓、$|z|<0.5$ 平仓、$|z|>3.5$ 止损（额外记 0.6 个标准差的滑点）。「插件法」无条件开仓；「自助筛」先看 bootstrap 标准误是否超过 0.113，超过就整段观望。所有方法吃同一条价格路径与同一个随机数流，唯一差别是那道门槛。

![自助筛在伪协整短样本里拒开](/images/bootstrap-pairs-trading-small-sample/fig3_open_rate.png)

伪协整下的数字触目惊心：T=60 时插件法 200 次重复的中位净夏普 −8.19、平均触发 114 次止损——它在一个根本没有均值回复的价差上反复豪赌。自助筛只开了 7% 的仓，其余整段观望，把本金留在场外。伪协整 T=400 时插件法亏到 −0.80，自助筛仍然只有 48% 开仓，说明即便样本变长，这类价差也没有「熬出头」。

## 四、成本与稳健性

![净夏普随单边成本的变化](/images/bootstrap-pairs-trading-small-sample/fig4_cost_scan.png)

把 T 固定在 200（自助筛真正开始工作的区间），成本从 0 扫到 20bp。真协整里两法几乎重合（0.97 对 0.97，含成本后同样如此），因为此时标准误都远低于门槛、自助筛全部放行——门槛在安全区不制造摩擦。伪协整里插件法亏到 −6.85，自助筛靠拒开保持 0，且这个差距不随成本变化，因为拒开意味着根本没有交易可收成本。

![均值回复速度与厚尾稳健性](/images/bootstrap-pairs-trading-small-sample/fig5_robustness.png)

最后两把尺子：价差 AR(1) 系数 $\phi$ 从 0.2 扫到 0.98，自助筛在 $\phi\le0.5$ 时与插件法一致（都赚钱），到 $\phi=0.9$ 开始拒绝大部分仓（净夏普 0.73 对插件 1.58），$\phi=0.98$ 时全拒而插件法亏到 −0.42——$\phi$ 越高价差越接近随机游走，门槛越该亮红灯，逻辑自洽。把新息换成 t(3) 厚尾后，两法净夏普从正态的 2.96 降到 2.82 左右，差距不到 0.05，结论不被厚尾推翻。

## 五、与卡尔曼类方法的分工

本站此前用[卡尔曼滤波做配对交易](https://blog.halo26812.eu.org/blog/kalman-pairs-trading/)，让对冲比率随时间自适应。那类方法解决的是「beta 会漂移，怎么跟踪」；本篇的自助筛解决的是另一个前置问题——「这两条腿现在到底值不值得跟踪」。两者是串联关系：先用 bootstrap 标准误判断这道价差可信，再用滤波跟踪它的动态 beta。把顺序反过来，在不协整的价差上跑再精巧的滤波，也只是更精确地追踪噪声。短样本下这个前置判断尤其重要，因为滤波的初始状态同样建立在训练窗上，窗太短时它学到的「均值回复」可能根本不存在。

## 六、边界与用法

三点必须讲清楚。第一，门槛 0.113 是**这台实验的参数**，来自 $\beta=1.5$、$\sigma_x=0.015$、$\sigma_u=0.020$ 这组设定；换品种要重新用历史对的 bootstrap 分布标定，不能直接抄数字。标定的做法是：取该品种历史上一段确认协整的长窗口，按不同 T 反复重抽算出标准误随 T 的下降曲线，再取一条明显不协整的对照组曲线，在两条曲线分离的位置定门槛。第二，自助筛是「全有或全无」——本期要么开、要么整段观望，比的是一个极端保守的策略；实务中可以把它软化成按标准误缩放仓位，标准误越大仓位越轻，在「误杀真机会」和「放进假仓」之间取中间档。第三，它没有解决配对交易的根本难题：真协整关系本身会随结构变化失效，T=100 的门槛只保证「统计上这短段像协整」，不保证下一段还是。把门槛当作持续监控的实时信号、而不是上线时的一次性检查，才不会在关系漂移后继续持仓。

```python
# -*- coding: utf-8 -*-
"""Bootstrap 重抽样做配对交易：小样本门槛的受控实验。

本文所有数字的唯一来源。固定种子现场生成数据，不读任何外部文件。
与本站 kalman-pairs-trading 等策略篇互补：那些篇问「怎么交易」；本篇只问一件事——
训练窗短到与阈值估计同量级时，对 (x,y) 做 block bootstrap 得到的 beta 稳定性，
能不能当一道「这道价差可信吗」的门槛，把伪协整里的假仓挡在门外。

关键设计：
  * 真协整 y=βx+u（u 平稳 AR(1)）与伪协整（y 是独立随机游走）两个世界；
  * 插件法总按 OLS beta + 样本 std 阈值开仓；自助筛法先看 bootstrap 的 se_beta，
    超过门槛就整段观望；两者都带 3.5σ 止损；
  * 期望分叉：短样本伪协整里插件法反复开仓又被止损打穿，自助筛法拒开而全身而退；
    长样本里两者趋同——这就是「小样本门槛」。

运行后在 public/images/bootstrap-pairs-trading-small-sample/ 写 5 张图与 results.json，
并在标准输出打印同一份 JSON。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "bootstrap-pairs-trading-small-sample")
os.makedirs(OUT, exist_ok=True)

BETA_TRUE = 1.5
SIG_X = 0.015
SIG_U = 0.020
T_MAX = 400
HOLD = 240
REPS = 200
B = 200
BLOCK = 10
ENTRY, EXIT, STOP = 2.0, 0.5, 3.5
STOP_LOSS = 0.60          # 触及止损时额外记 0.6σ 的滑点损失
SEED = 20261214
TS = [20, 40, 60, 100, 200, 400]
COSTS = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0]
PHIS = [0.20, 0.50, 0.70, 0.90, 0.98]


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def _innov(rng, n, heavy):
    z = rng.standard_normal(n)
    if heavy:
        z = rng.standard_t(3.0, size=n) / np.sqrt(3.0)
    return z


def _pair(seed, phi, heavy, spurious=False):
    """x 为随机游走；真协整时 y=βx+u（u 平稳 AR(1)），伪协整时 y 是独立随机游走。"""
    rng = np.random.default_rng(seed)
    n = T_MAX + HOLD
    x = np.cumsum(SIG_X * rng.standard_normal(n))
    if spurious:
        y = np.cumsum(SIG_X * rng.standard_normal(n))
        return x, y
    u = np.empty(n)
    z = _innov(rng, n, heavy)
    u[0] = SIG_U * z[0] / np.sqrt(max(1.0 - phi * phi, 1e-6))
    for t in range(1, n):
        u[t] = phi * u[t - 1] + SIG_U * z[t]
    return x, BETA_TRUE * x + u


def _beta_ols(x, y):
    dx, dy = x - x.mean(), y - y.mean()
    den = dx @ dx
    return float((dx @ dy) / den) if den > 0 else 0.0


def _signal(x, y, method, rng):
    """估 beta / 中心 / 尺度 / bootstrap se_beta。所有方法的尺度统一为残差样本 std。"""
    beta = _beta_ols(x, y)
    e = y - beta * x
    center, scale = float(e.mean()), float(e.std(ddof=1))
    se_beta = 0.0
    if method != "plug":
        nb = int(np.ceil(len(x) / BLOCK))
        starts = rng.integers(0, len(x), size=(B, nb))
        idx = (starts[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(B, -1)[:, :len(x)] % len(x)
        xb, yb = x[idx], y[idx]
        xc, yc = xb - xb.mean(axis=1, keepdims=True), yb - yb.mean(axis=1, keepdims=True)
        den = np.sum(xc * xc, axis=1)
        bb = np.where(den > 0, np.sum(xc * yc, axis=1) / np.maximum(den, 1e-18), 0.0)
        se_beta = float(bb.std(ddof=1))
        if method == "boot":
            # 自助尺度：每次重抽残差的 std 取中位数，比单次样本 std 稳健
            scale = float(np.median((yb - bb[:, None] * xb).std(axis=1, ddof=1)))
    return beta, center, scale, se_beta


def _backtest(e, center, scale, cost_bp):
    """持仓期逐日回测：±2σ 开仓、|z|<0.5 平仓、|z|>3.5 止损。"""
    z = (e - center) / scale
    pos = 0
    pnl = np.zeros(len(e) - 1)
    trades = stops = 0
    for t in range(len(e) - 1):
        zt = z[t]
        if pos == 0:
            if zt > ENTRY:
                pos, trades = -1, trades + 1
                pnl[t] -= cost_bp * 1e-4
            elif zt < -ENTRY:
                pos, trades = 1, trades + 1
                pnl[t] -= cost_bp * 1e-4
        else:
            if abs(zt) < EXIT:
                pos, trades = 0, trades + 1
                pnl[t] -= cost_bp * 1e-4
            elif abs(zt) > STOP:
                pnl[t] -= STOP_LOSS
                pos, stops = 0, stops + 1
        if pos != 0:
            pnl[t] += pos * (e[t + 1] - e[t]) / scale
    sd = pnl.std(ddof=1)
    sharpe = float(pnl.mean() / sd * np.sqrt(252.0)) if sd > 0 else 0.0
    return sharpe, trades, stops, float(pnl.sum())


def _one(seed, T, method, cost_bp, cap, phi=0.70, heavy=False, spurious=False):
    x, y = _pair(seed, phi, heavy, spurious)
    rng = np.random.default_rng(seed + 7_000_000 + (1 if method != "plug" else 0))
    beta, center, scale, se_beta = _signal(x[:T], y[:T], method, rng)
    if method == "filter" and se_beta > cap:
        return {"sharpe": 0.0, "trades": 0, "stops": 0, "cum": 0.0, "se": se_beta, "opened": 0}
    e = y - beta * x
    seg = e[-HOLD - 1:]
    sh, tr, st, cum = _backtest(seg, center, scale, cost_bp)
    return {"sharpe": sh, "trades": tr, "stops": st, "cum": cum, "se": se_beta, "opened": 1}


def _agg(rows):
    return {
        "sharpe": float(np.median([r["sharpe"] for r in rows])),
        "cum": float(np.median([r["cum"] for r in rows])),
        "trades": float(np.median([r["trades"] for r in rows])),
        "stops": float(np.median([r["stops"] for r in rows])),
        "opened_rate": float(np.mean([r["opened"] for r in rows])),
        "se": float(np.median([r["se"] for r in rows])),
    }


def _scan_T(cap):
    rows = []
    for spurious in (False, True):
        for T in TS:
            rec = {"spurious": spurious, "T": T}
            for m in ("plug", "boot", "filter"):
                got = [_one(SEED + r * 13, T, m, 2.0, cap, spurious=spurious) for r in range(REPS)]
                rec[m] = _agg(got)
            rows.append(rec)
    return rows


def _scan_se():
    rows = []
    for spurious in (False, True):
        for T in TS:
            ses = {"plug": [], "boot": []}
            for r in range(REPS):
                x, y = _pair(SEED + 1_000_000 + r * 13, 0.70, False, spurious)
                for m in ("plug", "boot"):
                    rng = np.random.default_rng(SEED + 1_000_000 + r * 13 + 7_000_000 + (1 if m == "boot" else 0))
                    _b, _c, _s, se = _signal(x[:T], y[:T], m, rng)
                    ses[m].append(se)
            rows.append({
                "spurious": spurious, "T": T,
                "se_boot": float(np.median(ses["boot"])),
                "se_boot_q90": float(np.quantile(ses["boot"], 0.90)),
                "se_plug": 0.0,
            })
    return rows


def _scan_cost(cap):
    rows = []
    for spurious in (False, True):
        for cost in COSTS:
            rec = {"spurious": spurious, "cost_bp": cost}
            for m in ("plug", "filter"):
                got = [_one(SEED + 2_000_000 + r * 13, 200, m, cost, cap, spurious=spurious) for r in range(REPS)]
                rec[m] = _agg(got)
            rows.append(rec)
    return rows


def _scan_phi(cap):
    rows = []
    for phi in PHIS:
        rec = {"phi": phi}
        for m in ("plug", "boot", "filter"):
            got = [_one(SEED + 3_000_000 + r * 13, 200, m, 2.0, cap, phi=phi) for r in range(REPS)]
            rec[m] = _agg(got)
        rows.append(rec)
    return rows


def _scan_heavy(cap):
    rows = []
    for heavy in (False, True):
        rec = {"heavy": heavy}
        for m in ("plug", "boot", "filter"):
            got = [_one(SEED + 4_000_000 + r * 13, 200, m, 2.0, cap, heavy=heavy) for r in range(REPS)]
            rec[m] = _agg(got)
        rows.append(rec)
    return rows


def main():
    # 先用真/伪协整的 se_beta 量级自动定门槛：取真协整 T=200 的 90 分位与伪协整 T=200 的中位之间
    probe = _scan_se()
    real200 = [r for r in probe if (not r["spurious"]) and r["T"] == 200][0]
    spur200 = [r for r in probe if r["spurious"] and r["T"] == 200][0]
    cap = float(np.sqrt(max(real200["se_boot_q90"], 1e-9) * max(spur200["se_boot"], 1e-9)))
    cap = round(cap, 3)

    e1 = _scan_T(cap)
    e3 = _scan_cost(cap)
    e4 = _scan_phi(cap)
    e5 = _scan_heavy(cap)

    # 图1：净夏普随 T，真协整（左）与伪协整（右）
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, sp, title in ((axs[0], False, "真协整：价差有均值回复"), (axs[1], True, "伪协整：两腿各自随机游走")):
        sub = [r for r in e1 if r["spurious"] == sp]
        for m, lab, c in (("plug", "插件", "#c0392b"), ("boot", "自助阈值", "#1f77b4"), ("filter", "自助筛选", "#2e8b57")):
            ax.plot(TS, [r[m]["sharpe"] for r in sub], marker="o", label=lab, color=c)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("训练窗 T")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    _save(fig, "fig1_sharpe_vs_T.png")

    # 图2：se_beta 随 T，真协整下降、伪协整不降
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for sp, lab, c in ((False, "真协整", "#2e8b57"), (True, "伪协整", "#c0392b")):
        sub = [r for r in probe if r["spurious"] == sp]
        ax.plot(TS, [r["se_boot"] for r in sub], marker="o", label=lab, color=c)
        ax.fill_between(TS, [r["se_boot"] for r in sub], [r["se_boot_q90"] for r in sub], alpha=0.12, color=c)
    ax.axhline(cap, color="k", ls="--", lw=1, label=f"筛选门槛 {cap}")
    ax.set_xlabel("训练窗 T")
    ax.set_ylabel("bootstrap beta 标准误")
    ax.set_title("beta 稳定性：真协整收敛，伪协整不收敛")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save(fig, "fig2_se_beta.png")

    # 图3：开仓率随 T
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for sp, ls in ((False, "-"), (True, "--")):
        sub = [r for r in e1 if r["spurious"] == sp]
        for m, lab in (("plug", "插件"), ("filter", "自助筛")):
            ax.plot(TS, [r[m]["opened_rate"] for r in sub], marker="o", ls=ls,
                    label=f"{'真' if not sp else '伪'}·{lab}")
    ax.set_xlabel("训练窗 T")
    ax.set_ylabel("允许开仓的重复比例")
    ax.set_title("自助筛在伪协整短样本里拒开")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save(fig, "fig3_open_rate.png")

    # 图4：成本扫描（T=60）
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, sp, title in ((axs[0], False, "真协整 T=200"), (axs[1], True, "伪协整 T=200")):
        sub = [r for r in e3 if r["spurious"] == sp]
        for m, lab, c in (("plug", "插件", "#c0392b"), ("filter", "自助筛", "#2e8b57")):
            ax.plot(COSTS, [r[m]["sharpe"] for r in sub], marker="o", label=lab, color=c)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("单边成本（bp）")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    _save(fig, "fig4_cost_scan.png")

    # 图5：phi 与厚尾稳健性
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    for m, lab, c in (("plug", "插件", "#c0392b"), ("boot", "自助阈值", "#1f77b4"), ("filter", "自助筛", "#2e8b57")):
        axs[0].plot(PHIS, [r[m]["sharpe"] for r in e4], marker="o", label=lab, color=c)
    axs[0].set_title("均值回复速度 φ（T=200，含 2bp）")
    axs[0].set_xlabel("价差 AR(1) φ")
    xs = [0, 1]
    for m, lab, c in (("plug", "插件", "#c0392b"), ("boot", "自助阈值", "#1f77b4"), ("filter", "自助筛", "#2e8b57")):
        axs[1].plot(xs, [r[m]["sharpe"] for r in e5], marker="o", label=lab, color=c)
    axs[1].set_xticks(xs)
    axs[1].set_xticklabels(["正态", "t(3) 厚尾"])
    axs[1].set_title("新息厚尾（T=200，含 2bp）")
    for ax in axs:
        ax.axhline(0, color="k", lw=0.8)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    _save(fig, "fig5_robustness.png")

    result = {
        "设计": {
            "beta_true": BETA_TRUE, "SIG_X": SIG_X, "SIG_U": SIG_U,
            "REPS": REPS, "B": B, "BLOCK": BLOCK, "HOLD": HOLD,
            "entry": ENTRY, "exit": EXIT, "stop": STOP, "stop_loss": STOP_LOSS,
            "se_cap": cap, "seed": SEED,
            "se_probe": probe,
        },
        "exp1_T_scan": e1,
        "exp3_cost_scan": e3,
        "exp4_phi_scan": e4,
        "exp5_heavy_scan": e5,
    }
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

```
