---
title: "回撤概率与首次触及时间：反射原理给的只是下界，20% 回撤的真实概率接近翻倍，按平均波动算还会再低估一半"
description: "受控模拟揭示回撤概率的三个常见错算：一年期 20% 回撤，反射原理固定下轨概率只有 0.2645，日频监测的期末回撤 0.2464，而真正的最大回撤概率是 0.4660，相差 1.76 倍；监测从 252 次提到 1008 次后分别升到 0.2583 和 0.4967。漂移从 +8% 移到 −8% 时最大回撤概率从 0.3397 升到 0.5995，反射下界却固定不动。布朗桥条件概率在年终收益 −10% 时为 0.2531、模拟 0.2452，但同组路径的最大回撤概率高达 0.7202。波动率在 12% 与 45% 之间切换时真实概率 0.6042，用平均波动率算出的下界只有 0.2854，用均方根波动率也只有 0.3817。首次触及的五年概率实测 0.6060 对理论 0.6178，条件中位数 1.26 年对 1.20 年，而已触及样本的均值从两年窗口的 0.92 年涨到五年窗口的 1.64 年。"
publishDate: '2026-12-14T22:05:00Z'
tags:
  - 量化
  - 风险管理
  - 回撤
  - Python
language: zh
difficulty: advanced
image: /images/drawdown-first-passage-probability/fig1_lower_bound.png
---

风险报告里常见这样一个算法：把回撤看成价格跌破一条固定下轨，用反射原理写出 $2(1-\Phi(b/(\sigma\sqrt T)))$，代入年化波动率就得到一年内发生 20% 回撤的概率。这个式子本身没错，错在把固定下轨的触碰概率当成了最大回撤的发生概率。最大回撤是历史最高点到后来某一点的跌幅，它的起点会跟着价格创新高不断上移，比固定下轨容易触发得多。本文用真值明确的模拟把两者分开，并进一步量出漂移、监测频率、布朗桥条件信息和波动率状态切换各自带来多大的偏差。

## 一、反射原理算的是下轨，不是活动回撤

对数价格写成 $X_t=\mu t+\sigma W_t$，固定下轨事件是 $T$ 之前某时刻 $X_t\le -b$，其中 $b=-\ln(1-d)$ 对应回撤比例 $d$。零漂移时反射原理给出精确概率 $2(1-\Phi(b/(\sigma\sqrt T)))$。最大回撤事件则是存在 $s\le t$ 使 $X_s-X_t\ge b$，也就是历史的峰值与之后的低点相差超过阈值。后者完全包含前者：只要价格曾经跌破起点下方 $b$，最大回撤一定已经达到 $b$；反过来，价格可以先涨再跌 $b$ 而最终仍高于起点，固定下轨根本不会触发。

![图1 反射下界、期末回撤与最大回撤的概率对比](/images/drawdown-first-passage-probability/fig1_lower_bound.png)

取年化波动率 20%、期限一年、漂移为零，四万条日频路径。10% 回撤档，反射概率 0.5983，期末回撤模拟 0.5669，最大回撤模拟 0.9590；20% 档是 0.2645、0.2464、0.4660；30% 档是 0.0745、0.0699、0.1283。最大回撤与反射概率的比值在 1.60 到 1.76 之间，20% 这一档最接近翻倍。期末回撤的模拟值略低于连续时间公式，这是离散监测漏掉了两个观测点之间的穿越：把监测点从 252 个提高到 1008 个，期末回撤概率从 0.2464 回升到 0.2583，最大回撤从 0.4660 升到 0.4967。做风控报告时，监测频率本身就是参数，不能默认日频结果等于连续时间真值。这里的监测点密度还决定了对冲和预警的可行性：日频只能事后确认已经发生的回撤，盘中数据才可能捕捉到峰谷之间的短时穿越。如果策略本身在日内调仓，用日频净值算出的最大回撤会系统性偏低，而且偏差随波动率上升而放大。一个简单补救是对每个观测区间做布朗桥穿越概率修正，用相邻两个净值点估计区间内触及阈值的条件概率，这样不必重跑整条高频路径也能把离散偏差的大部分补回来。

## 二、漂移会把概率推向两边，而下界不动

反射公式只用了波动率和期限，漂移变化时它给出的数纹丝不动。但最大回撤对漂移非常敏感：向下漂移既压低峰值又抬高后续跌幅，双重放大回撤；向上漂移则让峰值不断上移，价格很难从高点跌够幅度。

![图2 漂移对回撤概率的影响](/images/drawdown-first-passage-probability/fig2_drift.png)

把对数漂移从 +8% 扫到 −8%，20% 最大回撤的实测概率从 0.3397 单调升到 0.5995，零漂移处是 0.4697；期末回撤从 0.1486 升到 0.3762，零漂移处 0.2512。反射下界 0.2645 恰好落在正漂移与负漂移的期末回撤之间，却远低于零漂移本身的最大回撤概率 0.4697。这意味着用一条固定公式做不同策略的风险预算会产生系统性错配：高夏普策略的回撤风险被高估，低夏普或负漂移策略被严重低估。若要用反射原理，必须把它明确标注为固定下轨的下界，而不是策略回撤概率的估计量。

## 三、布朗桥：知道年终收益，能修正什么

投资者常拿到的事后信息是年终收益，想知道「既然今年收正，中途到底有没有发生过深度回撤」。这正是布朗桥要回答的条件问题。零漂移下，给定终点 $X_T=w$，路径曾触及 $a=w+b$ 的概率为 $\exp(-2a(a-w)/(\sigma^2T))$，当 $a\le 0$ 时概率为 1。注意它算的仍是**期末**回撤：条件 $M_T\ge X_T+b$ 只用到全程最大值与终点之差，中途发生但后来修复的回撤不在其中。

![图3 给定年终收益后的条件回撤概率](/images/drawdown-first-passage-probability/fig3_bridge.png)

三万条路径、每个粗步细分成四个监测点。年终收益落在 −10% 附近时，桥公式给 0.2531，期末回撤模拟 0.2452，两者吻合；但同组路径的最大回撤概率是 0.7202。年终收益接近零时是 0.0829 对 0.0891，最大回撤却是 0.4591。年终收益 +20% 时三者是 0.0089、0.0063、0.1078——桥公式说几乎不可能，真实中途回撤仍有约一成。这条曲线是本文最值得记住的结论：终点信息能相当准确地修正「期末仍处于回撤」的概率，却完全不能回答「中途经历过回撤」的问题。要回答后者，必须对整个路径的最大值建模，或者直接用蒙特卡洛。这一点对绩效归因影响很大：如果只拿年终收益解释基金经理的风险承担，正收益年份里的深度中途回撤会被全部抹掉，投资者感受到的持有体验与报告里的风险指标因此长期错位。合理的做法是把期末回撤和中途最大回撤分两栏披露，前者可用桥公式校验，后者只能用路径级数据或带最大值的闭式分布。同理，回撤之后的修复速度也是独立维度，本文没有展开，但它与回撤幅度一起决定了资金真正承压的时间长度。

## 四、波动率状态切换：平均波动把风险算反

真实行情的波动率是聚簇的。设波动率在低状态 12% 与高状态 45% 之间切换，低状态每步有 2% 概率跳到高状态，高状态有 95% 概率留在本状态，初始为低状态。四万条一年路径实测高状态占比 26.94%，平均波动率 0.2089，均方根波动率 0.2551，平稳均方根 0.2610。

![图4 制度切换下的真实概率与各种平均波动率口径](/images/drawdown-first-passage-probability/fig4_regime.png)

真实的 20% 最大回撤概率是 0.6042。把平均波动率代入反射公式只得到 0.2854，用均方根波动率得到 0.3817，用平稳分布的均方根也只有 0.3927——三者都不到真值的三分之二。反而是一直用 45% 高波动算出的 0.6200 更接近，但这只是巧合：它把低波动时期的风险也按危机水平计。低估的机制是路径依赖，回撤偏好连续的高波动区段，而简单平均把高波动日和低波动日等同对待。风险预算里若用一个年化波动率概括全年，等于假设波动在时间上均匀铺开，这恰恰抹掉了回撤最需要的那部分信息。正确做法是把波动率路径作为状态变量纳入模拟，或至少报告高波动持续期对应的条件回撤分布。

## 五、首次触及时间：概率收敛，均值不收敛

把问题换成「多久会第一次跌破 −20%」，反射原理给出精确分布：$P(\tau\le t)=2(1-\Phi(b/(\sigma\sqrt t)))$。三万条五年路径、日频监测，理论值与模拟值在各期限上都很接近：半年 0.1146 对 0.1026，一年 0.2645 对 0.2474，三年 0.5195 对 0.5063，五年 0.6178 对 0.6060。差异始终朝一个方向，因为离散监测会漏掉步间穿越。

![图5 首次触及时间的理论与模拟分布](/images/drawdown-first-passage-probability/fig5_first_passage.png)

在五年内确实触及的样本里，实测条件中位数 1.26 年，理论条件中位数 1.20 年，吻合得不错。但这些样本触及时间的均值出现明显窗口依赖：只看两年内触及的样本，均值是 0.92 年；把窗口拉到五年，均值升到 1.64 年。这不是数值不稳定，而是首次触及时间分布右尾很厚、理论均值发散的直接后果。任何以「平均多久发生一次回撤」形式给出的风险指标，都必须同时写明观察窗口，否则换一个回测区间就会得到完全不同的答案。实务里更稳健的汇报方式是分位数加固定期限概率，把中位数和五年触发概率放在一起，读者才知道这句话是在什么时间尺度上成立。

```python
# -*- coding: utf-8 -*-
"""Drawdown probability vs reflection lower bound, bridge conditioning,
regime-switching volatility and first-passage time. Regenerates five figures
and results.json in public/images/drawdown-first-passage-probability/.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "drawdown-first-passage-probability")
os.makedirs(_OUT, exist_ok=True)

SEED = 20261214
SIG = 0.20
T = 1.0
DLEVELS = [0.10, 0.20, 0.30]
BARRIERS = [-np.log(1.0 - d) for d in DLEVELS]


def reflection_lower(b, sig=SIG, horizon=T):
    return float(2.0 * (1.0 - norm.cdf(b / (sig * np.sqrt(horizon)))))


def paths(npath, nstep, mu, sig, horizon, seed):
    rng = np.random.default_rng(seed)
    dt = horizon / nstep
    inc = rng.normal(mu * dt, sig * np.sqrt(dt), size=(npath, nstep))
    x = np.concatenate([np.zeros((npath, 1)), np.cumsum(inc, axis=1)], axis=1)
    peak = np.maximum.accumulate(x, axis=1)
    return x, peak, peak - x


def run_barriers():
    _, _, dd = paths(40000, 252, 0.0, SIG, T, SEED + 1)
    rows = []
    for d, b in zip(DLEVELS, BARRIERS):
        rows.append({
            "drawdown": d, "barrier_log": b,
            "reflection_lower": reflection_lower(b),
            "monte_carlo_max": float(np.mean(dd.max(axis=1) >= b)),
            "monte_carlo_terminal": float(np.mean(dd[:, -1] >= b)),
        })
    return rows


def run_drift():
    b = BARRIERS[1]
    rows = []
    for i, mu in enumerate([0.08, 0.04, 0.0, -0.04, -0.08]):
        _, _, dd = paths(40000, 252, mu, SIG, T, SEED + 10 + i)
        rows.append({"mu": mu, "mc_max": float(np.mean(dd.max(axis=1) >= b)),
                     "mc_terminal": float(np.mean(dd[:, -1] >= b))})
    return rows


def run_bridge():
    b = BARRIERS[1]
    x, peak, dd = paths(30000, 1008, 0.0, SIG, T, SEED + 20)
    xT = x[:, -1]
    rows = []
    for lo, hi in [(-0.25, -0.15), (-0.15, -0.05), (-0.05, 0.05),
                   (0.05, 0.15), (0.15, 0.25)]:
        sel = (xT >= lo) & (xT < hi)
        w0 = 0.5 * (lo + hi)
        a = w0 + b
        formula = 1.0 if a <= 0.0 else float(np.exp(-2.0 * a * b / (SIG ** 2 * T)))
        rows.append({
            "w0": w0, "n": int(sel.sum()), "formula": formula,
            "mc_terminal": float(np.mean(dd[sel, -1] >= b)),
            "mc_max": float(np.mean(dd[sel].max(axis=1) >= b)),
        })
    return rows, float(np.mean(dd[:, -1] >= b)), float(np.mean(dd.max(axis=1) >= b))


def run_regime():
    b = BARRIERS[1]
    npath, nstep = 40000, 252
    rng = np.random.default_rng(SEED + 30)
    state = np.zeros(npath, dtype=int)
    vol = np.zeros((npath, nstep))
    for i in range(nstep):
        vol[:, i] = np.where(state == 0, 0.12, 0.45)
        u = rng.random(npath)
        # low -> high with p=0.02; high -> high with p=0.95
        state = np.where(state == 0, (u < 0.02).astype(int), (u >= 0.05).astype(int))
    dt = T / nstep
    inc = rng.normal(0.0, 1.0, size=(npath, nstep)) * vol * np.sqrt(dt)
    x = np.concatenate([np.zeros((npath, 1)), np.cumsum(inc, axis=1)], axis=1)
    peak = np.maximum.accumulate(x, axis=1)
    drawdown = peak - x
    dd = drawdown.max(axis=1)
    avg = float(np.mean(vol))
    rms = float(np.sqrt(np.mean(vol ** 2)))
    p_low, p_high = 0.02, 0.05
    f_high = p_low / (p_low + p_high)
    stat_rms = float(np.sqrt(f_high * 0.45 ** 2 + (1 - f_high) * 0.12 ** 2))
    return {
        "mc_max": float(np.mean(dd >= b)),
        "avg_vol": avg, "rms_vol": rms, "stationary_rms": stat_rms,
        "lower_avg": reflection_lower(b, avg),
        "lower_rms": reflection_lower(b, rms),
        "lower_stationary": reflection_lower(b, stat_rms),
        "lower_high": reflection_lower(b, 0.45),
        "high_state_fraction": float(np.mean(vol == 0.45)),
    }


def run_first_passage():
    b = BARRIERS[1]
    horizon, nstep, npath = 5.0, 1260, 30000
    rng = np.random.default_rng(SEED + 40)
    dt = horizon / nstep
    inc = rng.normal(0.0, SIG * np.sqrt(dt), size=(npath, nstep))
    x = np.concatenate([np.zeros((npath, 1)), np.cumsum(inc, axis=1)], axis=1)
    hit = x <= -b
    idx = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, 0)
    times = idx * dt
    cdf = []
    for t in [0.25, 0.5, 1.0, 2.0, 3.0, 5.0]:
        cdf.append({"t": t,
                    "empirical": float(np.mean((times > 0) & (times <= t))),
                    "theory": reflection_lower(b, SIG, t)})
    hit5 = times[(times > 0) & (times <= 5.0)]
    hit2 = times[(times > 0) & (times <= 2.0)]
    p5 = reflection_lower(b, SIG, 5.0)
    # conditional median: solve 2(1-Phi(b/(sig*sqrt(t)))) = 0.5 * p5
    z = norm.ppf(1.0 - 0.25 * p5)
    median_theory = (b / (SIG * z)) ** 2
    return {
        "cdf": cdf,
        "median_empirical": float(np.median(hit5)),
        "median_theory_conditional": float(median_theory),
        "mean_hit_by_2": float(np.mean(hit2)),
        "mean_hit_by_5": float(np.mean(hit5)),
        "hit_fraction_5": float(len(hit5) / npath),
    }


def main():
    barriers = run_barriers()
    drift = run_drift()
    bridge, bridge_term, bridge_max = run_bridge()
    regime = run_regime()
    fp = run_first_passage()
    res = {
        "barriers": barriers,
        "drift": drift,
        "bridge": bridge,
        "bridge_overall_terminal": bridge_term,
        "bridge_overall_max": bridge_max,
        "regime": regime,
        "first_passage": fp,
    }

    # fig1: lower bound vs actual max drawdown
    fig, ax = plt.subplots(figsize=(8, 4.6))
    xs = np.arange(len(barriers))
    w = 0.26
    ax.bar(xs - w, [r["reflection_lower"] for r in barriers], w, color="#2980b9", label="reflection lower bound")
    ax.bar(xs, [r["monte_carlo_terminal"] for r in barriers], w, color="#f39c12", label="terminal DD (MC)")
    ax.bar(xs + w, [r["monte_carlo_max"] for r in barriers], w, color="#c0392b", label="max DD (MC)")
    ax.set_xticks(xs)
    ax.set_xticklabels(["10%", "20%", "30%"])
    ax.set_xlabel("drawdown level")
    ax.set_ylabel("probability over 1 year")
    ax.set_title("Reflection formula is a lower bound, not the max-drawdown probability")
    ax.legend()
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_lower_bound.png"), dpi=140)
    plt.close(fig)

    # fig2: drift
    fig, ax = plt.subplots(figsize=(8, 4.6))
    mus = [r["mu"] for r in drift]
    ax.plot(mus, [r["mc_max"] for r in drift], "o-", color="#c0392b", label="max DD (MC)")
    ax.plot(mus, [r["mc_terminal"] for r in drift], "s--", color="#f39c12", label="terminal DD (MC)")
    ax.axhline(barriers[1]["reflection_lower"], color="#2980b9", ls=":", label="zero-drift lower bound")
    ax.set_xlabel("log-price drift mu")
    ax.set_ylabel("probability of 20% drawdown")
    ax.set_title("Drift moves the drawdown probability; the bound does not")
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_drift.png"), dpi=140)
    plt.close(fig)

    # fig3: bridge conditioning
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ws = np.linspace(-0.3, 0.3, 121)
    curve = [1.0 if w + BARRIERS[1] <= 0 else float(np.exp(-2 * (w + BARRIERS[1]) * BARRIERS[1] / SIG ** 2)) for w in ws]
    ax.plot(ws, curve, color="#2980b9", lw=2, label="bridge formula (terminal DD)")
    ax.plot([r["w0"] for r in bridge], [r["mc_terminal"] for r in bridge], "o", color="#f39c12", ms=7, label="MC terminal DD")
    ax.plot([r["w0"] for r in bridge], [r["mc_max"] for r in bridge], "s", color="#c0392b", ms=7, label="MC max DD")
    ax.set_xlabel("terminal log return w")
    ax.set_ylabel("P(drawdown >= 20% | terminal w)")
    ax.set_title("Brownian bridge: knowing the endpoint fixes terminal DD, not max DD")
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_bridge.png"), dpi=140)
    plt.close(fig)

    # fig4: regime switching
    fig, ax = plt.subplots(figsize=(8, 4.6))
    labels = ["true\nMC", "avg vol\n%.3f" % regime["avg_vol"], "RMS vol\n%.3f" % regime["rms_vol"],
              "stationary\n%.3f" % regime["stationary_rms"], "high vol\n0.450"]
    vals = [regime["mc_max"], regime["lower_avg"], regime["lower_rms"],
            regime["lower_stationary"], regime["lower_high"]]
    ax.bar(range(5), vals, color=["#c0392b", "#95a5a6", "#95a5a6", "#95a5a6", "#2980b9"])
    for i, v in enumerate(vals):
        ax.text(i, v + .015, "%.3f" % v, ha="center", fontsize=9)
    ax.set_xticks(range(5))
    ax.set_xticklabels(labels)
    ax.set_ylabel("probability of 20% max drawdown")
    ax.set_title("Regime switching: clustered high volatility dominates drawdown")
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_regime.png"), dpi=140)
    plt.close(fig)

    # fig5: first passage CDF
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ts = [r["t"] for r in fp["cdf"]]
    ax.plot(ts, [r["theory"] for r in fp["cdf"]], "o-", color="#2980b9", label="reflection theory")
    ax.plot(ts, [r["empirical"] for r in fp["cdf"]], "s--", color="#c0392b", label="Monte Carlo (daily grid)")
    ax.axvline(fp["median_theory_conditional"], color="#2980b9", ls=":", alpha=.7)
    ax.axvline(fp["median_empirical"], color="#c0392b", ls=":", alpha=.7)
    ax.set_xlabel("horizon t (years)")
    ax.set_ylabel("P(first touch of -20% by t)")
    ax.set_title("First passage: P=%.3f over 5y, conditional median %.2f vs %.2f years"
                 % (fp["hit_fraction_5"], fp["median_theory_conditional"], fp["median_empirical"]))
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_first_passage.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

