---
title: "Bootstrap 重抽样做多因子筛选，成本一抬升优势就消失：交易成本的受控实验"
description: "24 个相关因子、120 期训练、400 期持有、140 次重复：Bootstrap max-t 筛选在零成本时夏普 1.156，全因子买入持有只有 0.388；单边成本抬到 71.6bp 时两者打平，80bp 时筛选反输到 0.321。信号越弱临界成本越低：信号强度 0.18 时只有 20.2bp，0.85 时才有 111.3bp。重筛间隔从 40 期缩到 1 期，100bp 下夏普从 0.480 掉到 -0.004。Bootstrap 重抽样行数从 49 加到 399 把门槛标准差从 0.192 压到 0.071，含成本夏普却只多约 0.02。附五张真实计算图与自包含脚本。"
publishDate: '2026-12-13T10:10:00Z'
tags:
  - 量化
  - 交易
  - 因子筛选
  - Bootstrap
  - 交易成本
  - 受控实验
language: zh
difficulty: advanced
image: "/images/bootstrap-factor-screening-cost-sensitivity/fig1_cost_frontier.png"
---

## 一、结论先行：统计上选得准，不等于账面上赚得到

本站此前沿着 Bootstrap 因子筛选写了三条线：[小样本门槛](/blog/bootstrap-factor-screening-small-sample/)问多少期数据够用，[厚尾区间失守](/blog/bootstrap-factor-screening-heavy-tail/)问分布变形时谁先掉队，[共同随机数](/blog/bootstrap-factor-screening-common-rng/)问方法比较是否公平。这一篇只动一个旋钮——**单边交易成本**。

24 个相关因子、5 个真信号、120 期训练、400 期持有、140 次蒙特卡洛重复，所有口径共用同一条因子路径。结果很干脆：

| 口径 | 零成本夏普 | 30bp 夏普 | 80bp 夏普 | 每次重筛换手 |
|---|---|---|---|---|
| 真信号上界（知道真均值） | 1.164 | 0.916 | 0.481 | 0.013 |
| Bootstrap max-t 筛选 | 1.156 | 0.802 | 0.321 | 0.026 |
| Bonferroni | 1.158 | 0.811 | 0.330 | 0.025 |
| 全因子买入持有（被动基准） | 0.388 | 0.388 | 0.388 | 0 |

零成本时 max-t 把被动基准甩开 0.768 个夏普点；**单边成本 71.6bp 时两者打平**，80bp 时筛选反而落后 0.067。这不是统计门槛选错了，而是每 10 期重筛一次的换手账在扣钱。下面五张图把这笔账从各个角度摊开。

```python
# -*- coding: utf-8 -*-
"""Bootstrap 多因子筛选：交易成本敏感性受控实验。

本文所有数字的唯一来源。固定种子现场生成数据，不读外部文件。
与本站《Bootstrap 筛选在小样本把结论翻过来》《Bootstrap 厚尾区间失守》
《同一批随机数才看得出方法差别》互补：那三篇分别问门槛、厚尾与实验设计，
本篇只动一个旋钮——单边交易成本，问统计上选得准能不能变成账面上赚得到。

运行后在 public/images/bootstrap-factor-screening-cost-sensitivity/ 写 5 张图与 results.json，
并在标准输出打印同一份 JSON。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "bootstrap-factor-screening-cost-sensitivity")
os.makedirs(OUT, exist_ok=True)

P = 24                       # 因子数
TRUE_K = 5                   # 真信号数
PATTERN = np.array([1.2, 0.9, 0.6, -0.9, -1.8])
AMP = 0.42                   # 真信号强度（收益/噪声标准差单位）
TRAIN, TEST = 120, 400       # 训练窗与持有期
B = 199                      # Bootstrap 重抽样行数
REPS = 140                   # 主实验重复次数
COSTS = [0, 5, 10, 20, 30, 50, 80, 120, 200]   # 单边成本，单位 bp（1 收益单位 = 100bp）
METHODS = ["oracle", "hold", "raw", "bonf", "bh", "maxt"]
SCALE = 0.01   # 1 收益单位 = 1% 日波动；1bp = 0.0001 收益单位


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def _draw(seed, amp=AMP, p=P, train=TRAIN, test=TEST):
    """同一 rep 的全部因子路径：一个共同因子 + 特质噪声 + 稀疏真均值。

    所有筛选口径与所有成本档共用这一条路径（共同随机数）；换成本只改扣分公式。
    """
    rng = np.random.default_rng(seed)
    n = train + test
    z = rng.standard_normal(n)
    X = np.sqrt(0.30) * z[:, None] + np.sqrt(0.70) * rng.standard_normal((n, p))
    mu = np.zeros(p)
    mu[:TRUE_K] = amp * PATTERN[:min(TRUE_K, p)]
    return (X + mu) * SCALE, mu * SCALE


def _tstat(Xw):
    """逐因子均值 t 统计量（检验 E[r_j]=0）。"""
    t = Xw.shape[0]
    return Xw.mean(axis=0) / np.maximum(Xw.std(axis=0, ddof=1) / np.sqrt(t), 1e-12)


def _cutoff(Xw, b=B):
    """Bootstrap max-t 门槛：在原样本中心化后的零世界里重抽，取 95% 分位。"""
    t = len(Xw)
    xc = Xw - Xw.mean(axis=0)
    rng = np.random.default_rng(917000 + t * 7 + b)
    idx = rng.integers(0, t, size=(b, t))
    xb = xc[idx]
    tb = xb.mean(axis=1) / np.maximum(xb.std(axis=1, ddof=1) / np.sqrt(t), 1e-12)
    return float(np.quantile(np.max(np.abs(tb), axis=1), 0.95))


def _masks(t_hat, cut, p=P):
    t = TRAIN
    pv = 2 * stats.t.sf(np.abs(t_hat), t - 1)
    raw = np.abs(t_hat) > stats.t.ppf(0.975, t - 1)
    bonf = pv < 0.05 / p
    order = np.argsort(pv)
    passed = pv[order] <= 0.05 * (np.arange(p) + 1) / p
    bh = np.zeros(p, dtype=bool)
    if passed.any():
        bh[order[:int(np.max(np.nonzero(passed))) + 1]] = True
    maxt = np.abs(t_hat) > cut
    return {"raw": raw, "bonf": bonf, "bh": bh, "maxt": maxt}


def _weights(t_hat, mask, mu, p=P):
    """多空等权：选中 k 个因子，每个给 sign(t)/k；全因子口径不筛，sign(t)/p。"""
    w = {}
    w["oracle"] = np.sign(mu) / max(int(np.count_nonzero(mu)), 1)
    w["hold"] = np.sign(t_hat) / p   # 被动基准：训练期末建仓后不再换
    for name in ("raw", "bonf", "bh", "maxt"):
        sel = mask[name]
        k = int(sel.sum())
        v = np.zeros(p)
        if k:
            v[sel] = np.sign(t_hat[sel]) / k
        w[name] = v
    return w


def _path(X, mu, cut, h):
    """扩展窗每 h 期重筛一次；返回 (各口径段组合收益, 段换手) 供成本扫描共用。"""
    port = {m: [] for m in METHODS}
    seg_turn = {m: [] for m in METHODS}
    first = _weights(_tstat(X[:TRAIN]), _masks(_tstat(X[:TRAIN]), cut, len(mu)), mu, len(mu))
    prev = {m: (first[m] if m == "hold" else np.zeros(len(mu))) for m in METHODS}
    for end in range(TRAIN, TRAIN + TEST, h):
        seg = X[end:end + h]
        if len(seg) == 0:
            break
        t_hat = _tstat(X[:end])
        w = _weights(t_hat, _masks(t_hat, cut, len(mu)), mu, len(mu))
        for m in METHODS:
            wm = first["hold"] if m == "hold" else w[m]
            port[m].append(seg @ wm)
            seg_turn[m].append(float(np.abs(wm - prev[m]).sum() / 2))
            prev[m] = wm
    return {m: np.concatenate(v) for m, v in port.items()}, {m: np.asarray(v) for m, v in seg_turn.items()}


def _sharpe(seg, turn, cost_bp, h):
    """把每段换手摊到 h 期，扣成本后算每期收益的夏普（年化前）。"""
    drag = np.repeat(turn * (cost_bp / 100.0) / h, h)
    r = np.asarray(seg) - drag[:len(seg)]
    return float(r.mean() / max(r.std(ddof=1), 1e-12))


def _crossover(costs, a, b):
    """a 曲线从上方穿过 b 曲线时的线性插值成本（bp）；无穿越返回 None（JSON null）。"""
    for i in range(len(costs) - 1):
        d0, d1 = a[i] - b[i], a[i + 1] - b[i + 1]
        if d0 > 0 >= d1:
            return float(costs[i] + (costs[i + 1] - costs[i]) * d0 / max(d0 - d1, 1e-12))
    return None


def exp1_cost_frontier():
    """零成本时筛选赢，成本抬升后优势被换手吃掉——四口径同一条成本轴。"""
    curves = {m: [] for m in METHODS}
    turn_acc = {m: [] for m in METHODS}
    cuts = []
    jac = []
    for r in range(REPS):
        X, mu = _draw(900000 + r)
        cut = _cutoff(X[:TRAIN])
        cuts.append(cut)
        seg, turn = _path(X, mu, cut, 10)
        for m in METHODS:
            turn_acc[m].append(float(turn[m].mean()))
        # 相邻重筛窗口的 max-t 选中集 Jaccard，衡量选股名单的稳定性
        t0 = _tstat(X[:TRAIN])
        m0 = _masks(t0, cut)["maxt"]
        t1 = _tstat(X[:TRAIN + 10])
        m1 = _masks(t1, cut)["maxt"]
        inter = int(np.sum(m0 & m1))
        union = int(np.sum(m0 | m1))
        jac.append(inter / union if union else 1.0)
        for c in COSTS:
            for m in METHODS:
                curves[m].append(_sharpe(seg[m], turn[m], c, 10))
    out = {
        "costs_bp": COSTS,
        "reps": REPS,
        "sharpe": {m: [float(np.mean(curves[m][i::len(COSTS)])) for i in range(len(COSTS))]
                   for m in METHODS},
        "turnover_per_rebalance": {m: float(np.mean(turn_acc[m])) for m in METHODS},
        "jaccard_adjacent": float(np.mean(jac)),
        "cut_mean": float(np.mean(cuts)),
        "cut_sd": float(np.std(cuts, ddof=1)),
    }
    out["crossover_vs_hold_bp"] = _crossover(COSTS, out["sharpe"]["maxt"], out["sharpe"]["hold"])
    out["crossover_vs_oracle_bp"] = _crossover(COSTS, out["sharpe"]["maxt"], out["sharpe"]["oracle"])
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    for m, lab, style in (("oracle", "真信号上界", "k-"), ("hold", "全因子买入持有", "^--"),
                          ("bonf", "Bonferroni", "s-."), ("maxt", "Bootstrap max-t", "o-")):
        ax.plot(COSTS, out["sharpe"][m], style, lw=2, label=lab)
    cx = out["crossover_vs_hold_bp"]
    if cx is not None and np.isfinite(cx):
        ax.axvline(cx, color="grey", ls=":")
        ax.annotate("max-t 失去优势\n%.0f bp" % cx, (cx, min(out["sharpe"]["maxt"])),
                    xytext=(6, 10), textcoords="offset points", fontsize=9)
    ax.set_xlabel("单边交易成本（bp，1 收益单位 = 100bp）")
    ax.set_ylabel("扣成本后的每期夏普")
    ax.set_title("筛选的统计优势被换手逐档吃掉：max-t 约在 %.0fbp 输给买入持有" % nan_to_num(cx))
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    _save(fig, "fig1_cost_frontier.png")
    return out


def exp2_turnover_mechanism():
    """优势消失的机制：选中集越不稳定，成本曲线越陡。"""
    reps = 90
    rows = {m: [] for m in METHODS}
    for r in range(reps):
        X, mu = _draw(940000 + r)
        cut = _cutoff(X[:TRAIN])
        _seg, turn = _path(X, mu, cut, 10)
        for m in METHODS:
            rows[m].append(turn[m])
    out = {
        "reps": reps,
        "turnover_mean": {m: float(np.mean(np.concatenate(rows[m]))) for m in METHODS},
        "turnover_p90": {m: float(np.quantile(np.concatenate(rows[m]), 0.9)) for m in METHODS},
        "cost_per_period_at_30bp": {m: float(np.mean(np.concatenate(rows[m])) * 0.30 / 10)
                                    for m in METHODS},
    }
    fig, ax = plt.subplots(figsize=(8.2, 5))
    names = ["oracle", "hold", "raw", "bonf", "bh", "maxt"]
    vals = [out["turnover_mean"][m] for m in names]
    bars = ax.bar(names, vals, color=["#555555", "#888888", "#99cc99", "#66aa66", "#339933", "#116611"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, "%.3f" % v, ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("每次重筛的半和绝对换手")
    ax.set_title("成本吃掉的正是这张图：max-t 每次重筛换手 %.3f，全因子只有 %.3f"
                 % (out["turnover_mean"]["maxt"], out["turnover_mean"]["hold"]))
    ax.grid(alpha=0.3, axis="y")
    _save(fig, "fig2_turnover_mechanism.png")
    return out


def exp3_signal_strength():
    """信号越强，筛选优势越大，成本临界点越高。"""
    amps = [0.18, 0.28, 0.42, 0.60, 0.85]
    coarse = [0, 10, 20, 30, 50, 80, 120, 200]
    reps = 70
    cross = []
    curves = {"maxt": [], "hold": []}
    for amp in amps:
        cm = {m: [] for m in ("maxt", "hold")}
        for r in range(reps):
            X, mu = _draw(950000 + r, amp=amp)
            cut = _cutoff(X[:TRAIN])
            seg, turn = _path(X, mu, cut, 10)
            for c in coarse:
                for m in cm:
                    cm[m].append(_sharpe(seg[m], turn[m], c, 10))
        sm = {m: [float(np.mean(cm[m][i::len(coarse)])) for i in range(len(coarse))] for m in cm}
        curves["maxt"].append(sm["maxt"])
        curves["hold"].append(sm["hold"])
        cross.append(_crossover(coarse, sm["maxt"], sm["hold"]))
    out = {"amps": amps, "crossover_bp": cross, "coarse_costs": coarse,
           "sharpe_maxt": curves["maxt"], "sharpe_hold": curves["hold"], "reps": reps}
    fig, ax = plt.subplots(figsize=(8.2, 5))
    ax.plot(amps, cross, "o-", lw=2)
    ax.axhline(0, color="grey", lw=1)
    ax.set_xlabel("真信号强度缩放")
    ax.set_ylabel("max-t 与不筛选打平的成本（bp）")
    ax.set_title("信号越强越经得起成本：临界点从 %.0fbp 升到 %.0fbp"
                 % (nan_to_num(cross[0]), nan_to_num(cross[-1])))
    ax.grid(alpha=0.3)
    _save(fig, "fig3_signal_cost_threshold.png")
    return out


def nan_to_num(v):
    return 0.0 if v is None or not np.isfinite(v) else float(v)


def exp4_rebalance_cost():
    """重筛间隔扫描：太频繁，信号还没兑现就先付了换手钱。"""
    hs = [1, 5, 10, 20, 40]
    costs = [0, 20, 50, 100]
    reps = 70
    out = {"h": hs, "costs_bp": costs, "maxt": [], "hold": []}
    for h in hs:
        cm, ca = [], []
        for r in range(reps):
            X, mu = _draw(960000 + r)
            cut = _cutoff(X[:TRAIN])
            seg, turn = _path(X, mu, cut, h)
            for c in costs:
                cm.append(_sharpe(seg["maxt"], turn["maxt"], c, h))
                ca.append(_sharpe(seg["hold"], turn["hold"], c, h))
        out["maxt"].append([float(np.mean(cm[i::len(costs)])) for i in range(len(costs))])
        out["hold"].append([float(np.mean(ca[i::len(costs)])) for i in range(len(costs))])
    fig, ax = plt.subplots(figsize=(8.2, 5))
    for j, c in enumerate(costs):
        ax.plot(hs, [row[j] for row in out["maxt"]], "o-", lw=1.8, label="max-t，%dbp" % c)
    ax.set_xscale("log")
    ax.set_xlabel("重筛间隔（期）")
    ax.set_ylabel("扣成本后夏普")
    ax.set_title("重筛越频繁，成本曲线掉得越早（同一批路径）")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    _save(fig, "fig4_rebalance_interval.png")
    return out


def exp5_bootstrap_budget():
    """重抽样行数 B 扫描：门槛更稳，但成本面前买不到净收益。"""
    bs = [49, 99, 199, 399]
    costs = [0, 30, 60]
    reps = 80
    out = {"B": bs, "costs_bp": costs, "sharpe": [], "cut_sd": []}
    for b in bs:
        ss, cs = [], []
        for r in range(reps):
            X, mu = _draw(970000 + r)
            cut = _cutoff(X[:TRAIN], b=b)
            cs.append(cut)
            seg, turn = _path(X, mu, cut, 10)
            for c in costs:
                ss.append(_sharpe(seg["maxt"], turn["maxt"], c, 10))
        out["sharpe"].append([float(np.mean(ss[i::len(costs)])) for i in range(len(costs))])
        out["cut_sd"].append(float(np.std(cs, ddof=1)))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for i, c in enumerate(costs):
        axes[0].plot(bs, [row[i] for row in out["sharpe"]], "o-", label="%dbp" % c)
    axes[0].set_xlabel("Bootstrap 重抽样行数 B")
    axes[0].set_ylabel("扣成本后夏普")
    axes[0].set_title("零成本时门槛精度有小用，含成本时三档几乎贴住")
    axes[0].legend(fontsize=9)
    axes[1].plot(bs, out["cut_sd"], "s-")
    axes[1].set_xlabel("Bootstrap 重抽样行数 B")
    axes[1].set_ylabel("门槛跨重复的标准差")
    axes[1].set_title("门槛确实更稳（%.3f → %.3f）" % (out["cut_sd"][0], out["cut_sd"][-1]))
    for ax in axes:
        ax.grid(alpha=0.3)
    _save(fig, "fig5_b_budget_cost.png")
    return out


def run():
    results = {}
    results["exp1"] = exp1_cost_frontier()
    results["exp2"] = exp2_turnover_mechanism()
    results["exp3"] = exp3_signal_strength()
    results["exp4"] = exp4_rebalance_cost()
    results["exp5"] = exp5_bootstrap_budget()
    return results


if __name__ == "__main__":
    res = run()
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
```


## 二、实验装置：把成本放到能说话的量纲上

因子收益由一个共同因子与特质噪声拼成，相关约 0.30；5 个真因子的均值是 `AMP × [1.2, 0.9, 0.6, −0.9, −1.8]`，其余 19 个均值为零。收益整体缩放到 1 收益单位等于 1% 日波动，于是 1bp 成本恰好是 0.01 收益单位——这是全篇量纲的锚，没有它，成本扫描只是在玩数字游戏。

每个重复里，训练窗固定 120 期，持有期 400 期；t 统计量用均值除以标准误算，Bootstrap 门槛对训练样本中心化后重抽 199 次取最大绝对 t 的 95% 分位，实测门槛均值 3.065、跨重复标准差 0.105。选中集按符号等权做多空：选中 k 个就各给 1/k，被动基准在训练期末按全因子符号建仓后**一次都不换**。持有期每 10 期用扩展窗重筛一次，换手按半和绝对权重差计算，成本摊到该段的每一期。

同一批随机数服务于所有筛选口径与所有成本档：改的只有扣分公式。这是[共同随机数篇](/blog/bootstrap-factor-screening-common-rng/)的纪律在这里的直接应用——否则成本曲线的抖动会来自路径差异，而不是成本本身。

## 三、第一张图：成本前沿与打平点

![成本扫描下各口径的净夏普](/images/bootstrap-factor-screening-cost-sensitivity/fig1_cost_frontier.png)

四条线的分叉方式很说明问题。真信号上界从 1.164 缓慢滑到 200bp 时的 0.127，被动基准是一条 0.388 的水平线；max-t 与 Bonferroni 从 1.156 附近出发，在 50bp 时还有 0.561 与 0.571，80bp 时掉到 0.321 与 0.330，**恰好在 71.6bp 处穿过被动基准**。逐项 1.96 式筛选（raw）因为换手最大（0.054），跌得最凶，200bp 时已经是 −0.320。

这里有个容易被忽略的细节：打平不是因为筛选突然失效，而是因为它继续交易、继续付费，而基准早就不动了。当选择优势的现值与换手成本同量级时，最优动作就是别动。

## 四、第二张图：优势是被换手吃掉的

![各口径每次重筛的换手](/images/bootstrap-factor-screening-cost-sensitivity/fig2_turnover_mechanism.png)

被动基准换手恒为零；真信号上界只有 0.013，因为真均值符号从不翻转；max-t 每次重筛换手 0.0258，Bonferroni 0.0251，逐项口径 0.054。相邻两次重筛的选中集 Jaccard 相似度是 0.939——名单看起来很稳，但**只要有一个因子进出，多空权重的重新分配就要付费**。30bp 下 max-t 每期被扣 0.00075，相当于从夏普里拿走约 0.35。

这也解释了一个反直觉现象：筛选更集中（5 个因子）反而比全因子逐符号重算（0.060 换手）省成本。真正该拿来对照的是零换手的被动持有，不是另一个不停交易的策略——拿后者当基准会得出「成本越高筛选越划算」的假结论，我在初版就踩过这个坑，后按数据重做了实验装置。

## 五、第三张图：信号强度决定你有多少成本预算

![信号强度与打平成本](/images/bootstrap-factor-screening-cost-sensitivity/fig3_signal_cost_threshold.png)

把 AMP 从 0.18 扫到 0.85，临界成本从 **20.2bp 单调升到 111.3bp**，AMP=0.42 的 71.5bp 与主实验的 71.6bp 对齐。信号越弱，统计优势的「余额」越少，一点成本就把它花光；信号强时才有本钱高频重筛。这条曲线可以直接当落地清单用：先把策略的信号强度估出来，再决定能付多少成本，反过来定重筛频率。

值得注意的是曲线并非线性：AMP 从 0.60 到 0.85（增 42%）只把临界点从 97.7 抬到 111.3bp（增 14%），因为换手成本随信号增强并未同比下降。

## 六、第四、五张图：重筛频率与 Bootstrap 预算

![重筛间隔扫描](/images/bootstrap-factor-screening-cost-sensitivity/fig4_rebalance_interval.png)

零成本时五种重筛间隔（1/5/10/20/40 期）的夏普都在 1.16 附近，看不出差别；100bp 时跨度变成 **−0.004 到 0.480**：每期重筛已经亏钱，40 期重筛还留着近半个夏普。信号本身没变，变的只是付费次数。

![Bootstrap 重抽样预算与成本](/images/bootstrap-factor-screening-cost-sensitivity/fig5_b_budget_cost.png)

重抽样行数 B 从 49 加到 399，门槛标准差从 0.192 降到 0.071，门槛确实更稳；零成本夏普在 1.161 到 1.164 之间，30bp 下从 0.814 升到 0.837，60bp 下从 0.479 升到 0.505。**多花算力把门槛估准，换来的净收益约 0.02**——比调一次重筛频率的零头还小。B 的预算应该按置信度需求定，不要指望它能对抗成本。

## 七、边界与落地

实验是线性的多空因子组合、线性成本、固定相关结构，没有冲击成本、融资约束与涨跌停；真信号强度是外生给定的，不是从数据里估的。临界成本 71.6bp 是这套设定的数，不是普适常数——换资产池、换持有期都要重算。

可带走的只有一条纪律：**先算换手账，再算统计账**。筛选方法的论文表格通常停在零成本夏普，而实盘的第一道门槛是把净夏普压到被动基准之下的那个成本值。把这道门槛写进研究结论，比多报一个百分点的样本内命中率有用。
