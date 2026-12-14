---
title: "乘性权重专家加权 MWU：后悔界只保相对不保绝对，学习率越大越贴近最佳专家却让有效专家数塌到 1.4"
description: "1200 期四段切换制度、五个方向专家：理论学习率 0.0518 下 MWU 累计损失 507.5，均匀权重 580.0，事后最佳固定专家 480.0，后悔 27.48 落在理论上界 62.15 之内。把学习率扫到 3.0，后悔降到 5.12，有效专家数却从 4.84 塌到 1.40；专家集体失效时 MWU 平均损失 0.8859，事后后悔只有 20.08，却比持有现金的 0.5 差了 0.386。随机化版本 240 次模拟从未跑赢最佳固定专家，但 100% 跑赢了均匀权重。"
publishDate: '2026-12-14T19:25:00Z'
tags:
  - 量化
  - 机器学习
  - 组合管理
  - Python
language: zh
difficulty: advanced
image: /images/multiplicative-weights-expert-advice/fig1_regret_path.png
---

把五个策略信号交给一个在线算法，让它们每天各出一个方向判断，算法按过去的对错分配权重——这是量化里最常见的专家聚合场景。教科书给的答案是乘性权重更新，也叫 Hedge 算法：哪个专家亏得多，就把它的权重按指数衰减压下去。它有一个漂亮的后悔界，保证你不会比事后看最好的那个固定专家差太多。本文用固定种子的受控实验把这个保证放到台面上检验，顺便看它在三种现实情况下还剩多少意思。所有数字均由文末代码现场生成。

## 一、实验设定：四段制度，五个朴素专家

收益序列长 1200 期，分成四段各 300 期，漂移分别是每期 0.0030、−0.0030、0.0035、−0.0025，噪声标准差 0.010。这个信噪比刻意做到让 20 期与 60 期动量能在一段制度里认出方向，但换段后需要重新学。五个专家是：20 期动量、20 期反转、60 期趋势、永远做多、永远做空。损失取方向预测的二值错误率，严格落在 0 到 1 之间，正好满足后悔界的前提。

把二值损失当作教训是有代价的简化：它只问方向对不对，不看赚了多少、亏了多少。实盘里专家给出一个仓位而不是一个符号，损失应该用带杠杆的收益或风险调整后的遗憾来定义，并且重新缩放到零一区间。这个缩放直接决定学习率的有效大小，同一个 η 在原始盈亏和二值错误上会给出完全不同的换手。本文坚持二值设定，是为了让理论界的前提严格成立，好把注意力放在算法本身而不是尺度选择上。

乘性权重更新只有两步：先按当前权重算加权损失，再把每个权重乘以 exp(−η×该专家损失) 并归一化。学习率 η 越大，对近期错误反应越猛。理论上界是 ln(5)/η 加 η×T/2，取 η 等于根号下 2ln(5)/T 时最小，本例算出 0.0518。前一项是初始权重分散带来的信息代价，后一项是每一步追错累积的偏差；专家越多，前一项越大，这也解释了为什么专家池不是越大越好。

![图1 MWU 与均匀权重的累计损失路径](/images/multiplicative-weights-expert-advice/fig1_regret_path.png)

用理论学习率跑完 1200 期，MWU 累计损失 507.48，均匀权重 580.00，事后最佳固定专家是 20 期动量、损失 480.00，最差的是永远做空、720.00。MWU 相对最佳固定专家的后悔是 27.48，确实小于理论上界 62.15。但要注意上界松了 2.3 倍，而且真正该比较的对象未必是事后最佳——它已经偷看了整段历史。换句话说，这个保证成立，却不足以证明策略好用；MWU 的价值要看它有没有把切换制度的拐点吃下来。

## 二、学习率扫描：理论最优值在这里太保守

把 η 从 0.005 扫到 3.0，后悔呈现单调下降：0.005 时 83.14，0.01 时 69.41，0.03 时 39.60，0.06 时 24.91，0.12 时 16.10，0.3 时 9.77，1.0 时 6.10，3.0 时 5.12。平均值损失也同步从 0.46928 降到 0.40427。这与教科书给的 0.0518 完全不在一个位置：理论上界用的是最坏情况损失，而本例的专家错误并非对抗性构造，实际远没有上界描述的那么凶。

![图2 学习率与后悔、有效专家数、换手](/images/multiplicative-weights-expert-advice/fig2_eta_sweep.png)

代价藏在另外两条曲线里。用权重分布的信息熵取指数定义有效专家数，η=0.005 时还有 4.84 个专家在起作用，η=3.0 时只剩 1.40 个，算法事实上变成了单押一个专家。每期权重换手从 0.00208 升到 0.01484，约七倍。这里的权衡很清楚：大学习率在这条已实现的路径上把后悔压得很低，但代价是放弃了对制度再次切换的冗余。下一段制度真的反转时，只剩 1.4 个有效专家的算法掉头会慢得多。理论界保证的是任意路径下的相对表现，不是单一路径上的最优 η。

更稳妥的做法是拿有效专家数当运行监控指标，而不是事后才看。当它持续低于 2，说明算法已经把命运交给单一信号，此时应该人为抬高学习率的分母、限制单专家权重上限，或直接引入一个与现有专家低相关的新成员。本例四段制度每段只有 300 期，大 η 在段内赢得漂亮，但换段瞬间恰恰是单押风险最大的时候。若不设这道闸门，回测里那段漂亮的低后悔曲线很可能在新样本上直接反转。

## 三、专家集体失效：后悔很小，结果很糟

现实中最难受的不是某个专家比别人差，而是所有专家一起错。构造一段同步冲击：80% 的交易日里五个专家全部判错，损失直接置 1。此时 MWU 平均损失 0.8859，事后最佳固定专家 0.8692，最差的 0.9308，MWU 的后悔只有 20.08，看起来非常体面。

![图3 专家集体失效时的累计损失](/images/multiplicative-weights-expert-advice/fig3_collective_failure.png)

可同一个窗口里，什么都不做的现金基准损失是 0.5000，MWU 比它差了 0.3859。后悔界只承诺你不会输给专家里最好的那个，如果整个专家池都烂，它保证的只是「烂得差不多」。这正是在线学习用于实盘时最容易误读的一点：相对收益的保证不能替代绝对风险的判断。专家池必须有至少一个在坏行情里站得住的成员，否则再漂亮的后悔数字也只是集体亏损的精确计量。

工程上这意味着基准要选两个：一个是以事后最佳专家为代表的相对基准，用来检验算法有没有把专家用好；另一个是现金或无条件持有的绝对基准，用来检验这个专家池值不值得继续开。只看前者，本例会给出后悔 20.08 的绿灯；加上后者，立刻暴露出 0.386 的负向暴露。把双基准写进日常监控，比事后解释为什么集体失效要有效得多。

## 四、随机化与换手成本，两个容易被忽略的折扣

教科书版本常常让算法按权重随机抽一个专家执行，而不是直接按权重加权。两者期望损失相同，实现波动却不同。用 240 条不同随机流做随机化执行，随机版本的平均后悔 30.04，标准差 9.04，5% 与 95% 分位是 16.95 和 46.0；确定性加权版本的后悔是 27.48。240 次里随机版本 100% 跑赢均匀权重，却没有一次跑赢事后最佳固定专家。

![图4 随机化执行的后悔分布](/images/multiplicative-weights-expert-advice/fig4_randomized_regret.png)

最后把换手成本加进目标函数，取每期权重绝对变化量乘以成本系数 0、0.05、0.20。直觉上成本会把最优 η 往小推，实测却没有：三档成本下最优 η 都是 1.0，净目标值分别是 0.40508、0.40582、0.40805。原因在于大 η 让权重迅速集中，收敛后的每期换手反而只有 0.0148，比中等 η 高不了多少；成本主要惩罚的是反复横跳的中段区间，而不是已经稳定的单押。真正被成本吃掉的，是学习率太小那种长期分散状态。

![图5 换手成本下的净目标](/images/multiplicative-weights-expert-advice/fig5_turnover_cost.png)

随机化还有一层执行上的含义。确定性加权意味着每个专家都拿到一点仓位，换手分散但每天都在交易；随机抽取意味着满仓押一个专家，单日换手更大、成交更集中。本文把换手成本只加在权重变化上，没有计入随机执行带来的冲击差异，所以随机版的劣势可能被低估。在小容量策略里这点可以忽略，大资金则必须把成交冲击单独建模后再决定要不要随机化。

把五节合起来看，MWU 的核心价值是给了一个不依赖预测准确率的相对保证，它在制度切换里确实能跑赢均匀权重，本例少亏 72.52 个累计损失单位。但这个保证既不覆盖绝对收益，也不替你选学习率，更不保证专家池本身有效。用的时候先把这三条边界写在纸上，再看那条漂亮的后悔曲线。

```python
# -*- coding: utf-8 -*-
"""Multiplicative weights (Hedge) for aggregating strategy experts.

Deterministic switching-regime experiment: regret, learning-rate choice,
collective expert failure, randomized vs deterministic weighting and
turnover costs. Running this file regenerates five figures and results.json
under public/images/multiplicative-weights-expert-advice/.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "multiplicative-weights-expert-advice")
os.makedirs(_OUT, exist_ok=True)

SEED = 20261214
T = 1200
N_EXP = 5
EXPERT_NAMES = ["mom20", "rev20", "trend60", "carry_long", "carry_short"]
BLOCK = 300
DRIFTS = np.array([0.0030, -0.0030, 0.0035, -0.0025])
SIG = 0.010
CONTEXT = 60


def make_losses(seed=SEED, common_fail=False):
    """Binary direction loss in [0,1] for five simple experts."""
    r = np.random.default_rng(seed)
    ret = np.empty(T)
    for t in range(T):
        drift = DRIFTS[min(t // BLOCK, len(DRIFTS) - 1)]
        ret[t] = r.normal(drift, SIG)
    sign = np.sign(ret)
    pred = np.zeros((T, N_EXP))
    for t in range(CONTEXT, T):
        pred[t, 0] = np.sign(np.sum(ret[t - 20:t]))
        pred[t, 1] = -pred[t, 0]
        pred[t, 2] = np.sign(np.sum(ret[t - 60:t]))
        pred[t, 3] = 1.0
        pred[t, 4] = -1.0
    loss = 0.5 * (1.0 - pred * sign[:, None])
    loss[:CONTEXT] = 0.5
    if common_fail:
        # A synchronized shock: every expert is wrong on the same 80% of days.
        bad = r.random(T) < 0.80
        loss[bad] = 1.0
    return ret, loss


def mwu_run(loss, eta, randomized=False, seed=SEED, cost=0.0):
    """Return average loss, realized loss, turnover and weight trace."""
    t, n = loss.shape
    w = np.ones(n) / n
    p_hist = np.empty((t, n))
    realized = np.empty(t)
    avg = np.empty(t)
    for i in range(t):
        p_hist[i] = w
        avg[i] = float(w @ loss[i])
        if randomized:
            rr = np.random.default_rng(seed + i)
            pick = rr.choice(n, p=w)
            realized[i] = loss[i, pick]
        else:
            realized[i] = avg[i]
        w = w * np.exp(-eta * loss[i])
        w /= w.sum()
    turnover = float(np.mean(np.sum(np.abs(np.diff(p_hist, axis=0)), axis=1)))
    net = float(avg.mean() + cost * turnover)
    ent = -np.sum(p_hist * np.log(np.maximum(p_hist, 1e-300)), axis=1)
    eff = float(np.mean(np.exp(ent)))
    return {
        "avg_loss": float(avg.mean()),
        "realized_loss": float(realized.mean()),
        "cum_avg": float(avg.sum()),
        "cum_realized": float(realized.sum()),
        "turnover": turnover,
        "net": net,
        "effective_experts": eff,
        "p_hist": p_hist,
        "avg_trace": np.cumsum(avg),
    }


def best_fixed(loss):
    c = loss.sum(axis=0)
    return float(c.min()), float(c.max()), int(np.argmin(c))


def exp1_regret():
    ret, loss = make_losses()
    eta = float(np.sqrt(2.0 * np.log(N_EXP) / T))
    m = mwu_run(loss, eta)
    best, worst, idx = best_fixed(loss)
    uni = float(loss.mean())
    bound = np.log(N_EXP) / eta + 0.5 * eta * T
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(m["avg_trace"], label="MWU average loss")
    ax.plot(np.cumsum(np.full(T, uni)), ls="--", label="uniform")
    ax.axhline(best, color="#2a7f62", lw=1.4, label="best fixed expert")
    ax.set_xlabel("Period")
    ax.set_ylabel("Cumulative loss")
    ax.set_title("MWU tracks the best expert in a switching world")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_regret_path.png"), dpi=150)
    plt.close(fig)
    return {
        "eta_opt": eta,
        "mwu_cum": m["cum_avg"],
        "uniform_cum": uni * T,
        "best_fixed_cum": best,
        "best_expert": EXPERT_NAMES[idx],
        "worst_fixed_cum": worst,
        "regret": m["cum_avg"] - best,
        "theoretical_bound": float(bound),
        "bound_holds": bool(m["cum_avg"] - best <= bound),
    }


def exp2_eta_sweep():
    ret, loss = make_losses()
    best, _, _ = best_fixed(loss)
    etas = [0.005, 0.01, 0.03, 0.06, 0.12, 0.30, 1.00, 3.00]
    rows = {}
    for e in etas:
        m = mwu_run(loss, e)
        rows[str(e)] = {
            "eta": e,
            "regret": m["cum_avg"] - best,
            "avg_loss": m["avg_loss"],
            "turnover": m["turnover"],
            "effective_experts": m["effective_experts"],
        }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(etas, [rows[str(e)]["regret"] for e in etas], marker="o", color="#235789")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Learning rate eta (log scale)")
    axes[0].set_ylabel("Regret vs best fixed expert")
    axes[0].set_title("Interior optimum, collapse at large eta")
    axes[0].grid(alpha=0.2)
    axes[1].plot(etas, [rows[str(e)]["effective_experts"] for e in etas],
                 marker="s", color="#b03a3a", label="effective experts")
    axes[1].plot(etas, [rows[str(e)]["turnover"] for e in etas],
                 marker="^", color="#b06b3a", label="turnover")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Learning rate eta (log scale)")
    axes[1].set_ylabel("Count / per-period turnover")
    axes[1].set_title("Large eta spends the whole budget on one expert")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_eta_sweep.png"), dpi=150)
    plt.close(fig)
    return rows


def exp3_collective_failure():
    ret, loss = make_losses(common_fail=True)
    best, worst, _ = best_fixed(loss)
    eta = float(np.sqrt(2.0 * np.log(N_EXP) / T))
    m = mwu_run(loss, eta)
    cash = 0.5
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(m["avg_trace"], label="MWU")
    ax.plot(np.cumsum(np.full(T, cash)), ls="--", color="0.4", label="flat cash (0.5)")
    ax.axhline(best, color="#2a7f62", lw=1.4, label="best fixed expert")
    ax.set_xlabel("Period")
    ax.set_ylabel("Cumulative loss")
    ax.set_title("Small regret, terrible absolute outcome")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_collective_failure.png"), dpi=150)
    plt.close(fig)
    return {
        "mwu_avg_loss": m["avg_loss"],
        "best_fixed_loss": best / T,
        "cash_loss": cash,
        "regret": m["cum_avg"] - best,
        "excess_over_cash": m["avg_loss"] - cash,
        "worst_fixed_loss": worst / T,
    }


def exp4_randomized_vs_average():
    ret, loss = make_losses()
    best, _, _ = best_fixed(loss)
    eta = float(np.sqrt(2.0 * np.log(N_EXP) / T))
    det = mwu_run(loss, eta, randomized=False)
    sims = []
    for j in range(240):
        m = mwu_run(loss, eta, randomized=True, seed=SEED + 5000 + j)
        sims.append(m["cum_realized"] - best)
    sims = np.array(sims)
    det_reg = det["cum_avg"] - best
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.hist(sims, bins=32, color="#6b8fb0", edgecolor="white")
    ax.axvline(det_reg, color="#b03a3a", lw=1.6, label="deterministic average")
    ax.set_xlabel("Realized regret vs best fixed expert")
    ax.set_ylabel("Frequency")
    ax.set_title("Randomized Hedge: expected regret, noisy outcome")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_randomized_regret.png"), dpi=150)
    plt.close(fig)
    return {
        "deterministic_regret": float(det_reg),
        "randomized_mean_regret": float(sims.mean()),
        "randomized_sd": float(sims.std(ddof=1)),
        "q05": float(np.quantile(sims, 0.05)),
        "q95": float(np.quantile(sims, 0.95)),
        "p_beat_uniform": float(np.mean(sims < 0.5 * T - best)),
        "p_negative_regret": float(np.mean(sims < 0)),
    }


def exp5_turnover_cost():
    ret, loss = make_losses()
    best, _, _ = best_fixed(loss)
    etas = [0.005, 0.01, 0.03, 0.06, 0.12, 0.30, 1.00]
    costs = [0.0, 0.05, 0.20]
    rows = {}
    for c in costs:
        key = str(c)
        entries = {}
        for e in etas:
            m = mwu_run(loss, e, cost=c)
            entries[str(e)] = {
                "net": m["net"],
                "loss": m["avg_loss"],
                "turnover": m["turnover"],
                "regret": m["cum_avg"] - best,
            }
        imin = int(np.argmin([entries[str(e)]["net"] for e in etas]))
        rows[key] = {"by_eta": entries, "eta_min_net": etas[imin],
                     "min_net": entries[str(etas[imin])]["net"]}
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for c, color in zip(costs, ["#235789", "#2a7f62", "#b03a3a"]):
        ax.plot(etas, [rows[str(c)]["by_eta"][str(e)]["net"] for e in etas],
                marker="o", ms=3.5, color=color, label="cost = %.2f" % c)
    ax.set_xscale("log")
    ax.set_xlabel("Learning rate eta (log scale)")
    ax.set_ylabel("Average loss + cost * turnover")
    ax.set_title("Turnover cost pushes the optimum learning rate down")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_turnover_cost.png"), dpi=150)
    plt.close(fig)
    return rows


def main():
    results = {
        "exp1_regret": exp1_regret(),
        "exp2_eta_sweep": exp2_eta_sweep(),
        "exp3_collective_failure": exp3_collective_failure(),
        "exp4_randomized_vs_average": exp4_randomized_vs_average(),
        "exp5_turnover_cost": exp5_turnover_cost(),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```

