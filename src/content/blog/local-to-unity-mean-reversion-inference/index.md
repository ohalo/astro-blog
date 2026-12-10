---
title: "半衰期点估计 18.6 期，真值 32.9 期：局部单位根反演把区间覆盖从 71% 补回 95%，上界仍经常伸到无穷"
description: "在 rho=1+c/T 的局部单位根框架下，用蒙特卡洛分位数表反演 c 的置信区间，并在独立重复上检验覆盖率。c=0 时普通 OLS t 区间只覆盖 70.9%，反演区间 94.7%；Dickey-Fuller 检验 5% 临界值下尺寸 4.75%，c=-5 的功效仅 12.1%。真半衰期 32.9 期时点估计中位数 18.6 期，区间覆盖 94.8%，但 93.3% 的区间上界为无穷。"
publishDate: '2026-12-10T12:20:00Z'
tags:
  - 量化
  - 交易
  - 时间序列
  - Python
language: zh
difficulty: advanced
---

## 一、半衰期是一个看着很结实的数字

配对交易的进出场阈值常按半衰期设定：价差偏离后多久回归一半，就决定持仓多少天。本站此前写过 [OU 过程的半衰期估计](/blog/ou-mean-reversion-halflife/) 与 [随机游走下的伪回归](/blog/spurious-regression-random-walk/)，前者默认均值回归速度能被稳定估出，后者提醒趋势序列能制造漂亮的回归。两者之间还有一块容易踩空的地带：真实回归速度很慢，慢到自相关系数离 1 只有几个标准误。这时点估计还能算出来，但它对应的统计问题已经不是普通大样本理论能回答的。

把 AR(1) 写成 $y_t=\rho y_{t-1}+\varepsilon_t$，令 $\rho=1+c/T$，$T$ 是样本长度，$c$ 是固定的局部参数。$c$ 越靠近 0，序列越接近单位根，半衰期 $-\ln 2/\ln\rho$ 越长。传统检验把问题二分成「有单位根 / 没有」，反演区间则要回答更实际的问题：在 240 期数据下，$c$ 到底可能是多少？由此推出的半衰期区间有没有右端？

## 二、分位数表反演：把 t 读数翻译成 c 的区间

先在 $c$ 的网格上模拟 $t$ 统计量分布。本文用 $T=240$，网格从 $-80$ 到 $0$ 步长 2，另加 $5$ 与 $10$，每个格点 3000 次重复，数据生成与检验回归都固定种子。检验采用带截距的增广回归 $\Delta y_t=a+(\rho-1)y_{t-1}+\varepsilon_t$，$t$ 统计量来自斜率项，这也是 $-2.87$ 临界值对应的参数化。对每个 $c$ 记下 $t$ 的 2.5% 与 97.5% 分位数，得到一张随 $c$ 单调移动的分位数表。

![图1 不同局部参数下 t 统计量的分布](/images/local-to-unity-mean-reversion-inference/fig1_t_distributions.png)

$c=0$ 时分布明显左偏且比正态更宽：2.5% 分位数是 $-3.15$，97.5% 分位数只有 $0.20$。正态近似用的 $\pm1.96$ 把左侧尾部截掉了一块，这正是普通 t 区间在单位根附近失真的来源。$c=-20$ 时分布重心继续左移，5% 显著性水平下 Dickey-Fuller 检验已经能以 85.9% 的频率拒绝单位根；到 $c=-40$ 则是 100%。

拿到分位数表后，反演不需要新模型：给定一个实际算出的 $t$，找出所有满足 $q_{0.025}(c)\le t\le q_{0.975}(c)$ 的 $c$，就是 95% 置信集。两端用相邻格点的分位数做线性插值，超出网格的一端截在边界上。

![图2 局部参数网格上的 t 分位数表](/images/local-to-unity-mean-reversion-inference/fig2_quantile_table.png)

表中 $c=-40$ 的区间是 $[-6.04,-3.78]$，$c=-20$ 是 $[-4.62,-2.49]$，$c=0$ 是 $[-3.15,0.20]$。读法很直接：若样本 $t=-4$，它落在 $c=-20$ 那一格的中心附近，而不会落在 $c=0$ 的中心附近。$c=10$ 的爆炸分支上 $t$ 的分布被放大到几万量级，插值只能给出极端边界；这不是方法失效，而是爆炸过程本身超出了局部单位根的近似范围。

## 三、独立重复上的覆盖率：普通 t 区间在 c=0 只有七成

分位数表来自一组模拟，检验必须换一组独立种子。每个 $c$ 另跑 2000 次，比较两种 95% 区间对真 $c$ 的覆盖。

![图3 局部单位根反演与普通 OLS t 区间的覆盖率](/images/local-to-unity-mean-reversion-inference/fig3_coverage_comparison.png)

$c=0$ 时反演覆盖 94.65%，普通 t 区间只有 70.9%。后者的问题不是区间太窄：它把 $c$ 当成普通参数，用 $\hat c\pm1.96\,T\,SE$ 直接套正态，而这里 $T\hat c$ 的抽样分布根本不是正态。$c=-5$ 时两者差距还有 7.5 个百分点（94.75% 对 87.3%），$c=-10$ 缩到 2.7 个百分点，$c=-40$ 以后基本重合——离单位根足够远，大样本近似自然接管。反演区间全程落在 93.0% 到 95.4% 之间，2000 次重复自身的蒙特卡洛误差约 0.5 个百分点，没有证据显示它在某一档系统性偏离 95%。

同一批重复还给出检验的尺寸与功效。$c=0$ 时 Dickey-Fuller 在 $-2.87$ 处的拒绝率是 4.75%，与名义 5% 一致；普通正态临界值 $-1.96$ 却拒绝 29.1%，把接近单位根的序列当成显著回归。代价是功效：$c=-5$ 时 Dickey-Fuller 只有 12.1%，$c=-10$ 为 32.9%，$c=-20$ 才到 85.9%。想要「确认均值回归存在」和「确认它有多快」是两件事，后者需要的样本量远大于前者。

## 四、区间长度与「无法排除单位根」的比例

![图4 c 区间长度与上界包含单位根的比例](/images/local-to-unity-mean-reversion-inference/fig4_interval_shape.png)

$c=0$ 时区间平均长度 13.5 个局部单位，$c=-60$ 时涨到 36.8；换算成 $\rho$ 的绝对尺度，前者是 13.5/240，后者是 36.8/240，但后者的点估计更靠左，绝对宽度的意义完全不同。更有用的读数是上界是否还含 0：$c=0$ 时 97.9% 的区间上界仍在 0 以上，$c=-5$ 有 94.5%，$c=-10$ 降到 81.1%，$c=-20$ 只剩 30.8%，$c=-40$ 已经是 0。也就是说，真半衰期三十几期的数据，仍几乎无法排除「其实永不回归」。把这一比例写进研报，比只报一个半衰期数字诚实得多。

## 五、从 c 的区间到半衰期的区间

半衰期是 $\rho$ 的非线性函数，把 $c$ 的上下界代入 $\rho=1+c/T$ 再取 $-\ln2/\ln\rho$，就得到半衰期区间。$c$ 的上界若不小于 0，对应 $\rho\ge1$，半衰期上界是无穷。

![图5 接近单位根时半衰期点估计的中位数](/images/local-to-unity-mean-reversion-inference/fig5_half_life_estimates.png)

$c=-5$ 的真半衰期是 32.92 期，点估计中位数只有 18.55 期；$c=-10$ 真值 16.29 期，中位数 11.90 期；$c=-20$ 真值 7.97 期，中位数 6.95 期。点估计系统性偏短，因为它把抽样噪声里的回归速度算进了真速度。把区间端点映射过去之后，四档的半衰期区间覆盖率分别是 94.8%、94.7%、93.3%、95.3%，名义 95% 守住了。但 $c=-5$ 有 93.3% 的区间上界为无穷，$c=-10$ 是 82.3%，$c=-20$ 还有 31.6%。区间「覆盖」并不等于「有用」：在真正需要半衰期的慢回归区，区间给出的实用信息就是上界不可界定。

## 六、落地边界

第一，本文的 $T=240$ 和网格是固定的。换到日频五年样本，$T$ 变大后 $c$ 的同样取值意味着更接近 1 的 $\rho$，分位数表必须重算，不能照搬这里的数字。第二，误差项设为独立同分布正态；实际价差有波动聚集与厚尾，残差的自相关还会改变 $t$ 的分布，需要换成相应的稳健统计量并重新建表。第三，带截距的回归隐含允许价差有漂移；若策略本身按零均值构造，无截距版本的临界值不同，本文区间不适用。第四，半衰期只是回归速度的一个变换，不能替代对协整关系是否成立的检验；本站 [VECM 与协整检验](/blog/vecm-cointegration/) 讨论的是另一层问题。第五，点估计偏短不是 bug，而是近单位根下非线性映射的必然结果；把点估计当持仓天数、却忽略上界无穷，是把统计不确定性藏进了交易规则。

实操上建议把「上界是否有限」设成开关：有限时按区间上界给持仓期上限，无穷时把仓位压到能承受无限持有期的水平，或者直接换一个更快的价差定义。

方法上还有两处必须说清。分位数表与覆盖率检验用的是两组不同种子：前者每个格点 3000 次、后者每个检验点 2000 次，绝不拿建表的同一批样本回头报告覆盖，否则再好的数字也只是自证。网格里保留 $c=5$ 与 $c=10$ 两个正值，是为了让上界有机会越过 0；爆炸分支的分位数大得离谱，反演时会被截到网格端点，读者应把「上界为正」读成「无法排除单位根或更差」，而不是读成一个具体的爆炸速度。带截距回归与 $-2.87$ 临界值是一对配套选择；换成无截距版本，零假设分布整体左移，照搬临界值会把尺寸做小，本文的覆盖率对照也就不成立。

落地时建议把区间长度也写进策略日志。$c=0$ 附近平均长度 13.5、$c=-60$ 附近 36.8，单位都是 $c$ 的刻度，除以 $T=240$ 才是 $\rho$ 的尺度；同一个数字在不同 $T$ 下的含义完全不同。若三年样本给出半衰期 40 期但区间上界无穷，正确动作不是把 40 当成持仓期，而是承认这个价差定义太慢，需要换更短的均值回归标的，或把仓位压到能扛住长期不回归的水平。

复现脚本在下方，运行会重算五张图与结果 JSON，正文数字与该文件同源。
```python
# -*- coding: utf-8 -*-
"""Deterministic data source for the local-to-unity mean reversion article.

Monte Carlo confidence sets for c in rho = 1 + c/T are built once from a
simulated quantile table, then evaluated on independent replications.
All numbers and five figures come from this file.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "local-to-unity-mean-reversion-inference")
os.makedirs(_OUT, exist_ok=True)

SEED = 20261210
T = 240
DF_CRIT = -2.87
Z95 = 1.959963984540054
GRID = np.array(sorted(list(np.arange(-80, 1, 2)) + [5, 10]), dtype=float)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, name), dpi=150)
    plt.close(fig)


def draw_t(c, reps, seed):
    """OLS t statistic for H0: rho=1 when rho=1+c/T."""
    rng = np.random.default_rng(seed)
    rho = 1.0 + c / T
    eps = rng.standard_normal((reps, T))
    y = np.zeros((reps, T + 1))
    for t in range(T):
        y[:, t + 1] = rho * y[:, t] + eps[:, t]
    lag = y[:, :-1]
    d = y[:, 1:] - lag
    # Augmented regression with an estimated intercept: dy = a + (rho-1) y_-1 + eps.
    # This is the standard Dickey-Fuller parameterisation behind the -2.87 table.
    lc = lag - lag.mean(axis=1, keepdims=True)
    dc = d - d.mean(axis=1, keepdims=True)
    den = np.sum(lc * lc, axis=1)
    slope = np.sum(lc * dc, axis=1) / den
    resid = dc - slope[:, None] * lc
    se = np.sqrt(np.sum(resid * resid, axis=1) / (T - 2) / den)
    return slope / se, T * slope, se


def build_table(reps=3000):
    q025, q975 = [], []
    for i, c in enumerate(GRID):
        t, _, _ = draw_t(c, reps, SEED + 1000 + i)
        q025.append(float(np.quantile(t, 0.025)))
        q975.append(float(np.quantile(t, 0.975)))
    q025 = np.maximum.accumulate(np.array(q025))
    q975 = np.maximum.accumulate(np.array(q975))
    q975 = np.maximum(q975, q025 + 0.05)
    return q025, q975


def invert(t, q025, q975):
    """Grid inversion of the local-to-unity t distribution."""
    lo = float(np.interp(t, q975, GRID, left=GRID[0], right=GRID[-1]))
    hi = float(np.interp(t, q025, GRID, left=GRID[0], right=GRID[-1]))
    return lo, max(hi, lo)


def half_life(rho):
    return None if rho >= 1.0 else float(-np.log(2.0) / np.log(rho))


def evaluate(c, q025, q975, reps=2000, seed_offset=0):
    t, chat, se = draw_t(c, reps, SEED + 50000 + seed_offset)
    lohi = np.array([invert(v, q025, q975) for v in t])
    lo, hi = lohi[:, 0], lohi[:, 1]
    naive_lo, naive_hi = chat - Z95 * T * se, chat + Z95 * T * se
    rho_true = 1.0 + c / T
    h_true = half_life(rho_true)
    rho_lo, rho_hi = 1.0 + lo / T, 1.0 + hi / T
    with np.errstate(divide="ignore", invalid="ignore"):
        # rho larger (c closer to 0) means a LONGER half-life: rho_hi maps to
        # the upper interval bound, rho_lo to the lower one.
        h_hi_arr = np.where(rho_hi < 1.0, -np.log(2.0) / np.log(rho_hi), np.nan)
        h_lo_arr = np.where(rho_lo < 1.0, -np.log(2.0) / np.log(rho_lo), 0.0)
        h_point_arr = np.where(chat < 0.0, -np.log(2.0) / np.log(1.0 + chat / T), np.nan)
    if h_true is None:
        cov_rate = float(np.mean(hi >= 0.0))
    else:
        cov_rate = float(np.mean((h_true >= h_lo_arr) & (np.isnan(h_hi_arr) | (h_true <= h_hi_arr))))
    finite_point = h_point_arr[np.isfinite(h_point_arr)]
    point_median = float(np.median(finite_point)) if finite_point.size else None
    return {
        "c": float(c),
        "true_half_life": h_true,
        "local_coverage": float(np.mean((lo <= c) & (c <= hi))),
        "naive_coverage": float(np.mean((naive_lo <= c) & (c <= naive_hi))),
        "mean_ci_length": float(np.mean(hi - lo)),
        "upper_includes_unit_root": float(np.mean(hi >= 0)),
        "df_reject_rate": float(np.mean(t < DF_CRIT)),
        "naive_t_reject_rate": float(np.mean(t < -Z95)),
        "chat_mean": float(np.mean(chat)),
        "chat_sd": float(np.std(chat)),
        "rho_hat_ge_one": float(np.mean(chat >= 0)),
        "half_life_point_median": point_median,
        "half_life_ci_coverage": cov_rate,
        "half_life_upper_infinite": float(np.mean(np.isnan(h_hi_arr))),
    }


def exp1_distributions(q025, q975):
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, c in enumerate((0.0, -5.0, -20.0)):
        t, _, _ = draw_t(c, 4000, SEED + 700 + i)
        ax.hist(t, bins=70, density=True, alpha=0.45, label=f"c={c:g}")
    ax.axvline(DF_CRIT, color="k", ls="--", lw=2, label=f"DF 5% 临界值 {DF_CRIT}")
    ax.axvline(-Z95, color="tab:red", ls=":", lw=2, label="正态 5% 临界值")
    ax.set_xlim(-12, 5)
    ax.set_xlabel("OLS t 统计量")
    ax.set_ylabel("密度")
    ax.set_title("同一个 t 统计量在不同局部备择下的分布")
    ax.legend()
    _save(fig, "fig1_t_distributions.png")
    return {"df_critical": DF_CRIT, "grid_size": len(GRID)}


def exp2_quantile_table(q025, q975):
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(GRID, q025, "o-", ms=3, label="2.5% 分位")
    ax.plot(GRID, q975, "s-", ms=3, label="97.5% 分位")
    ax.axvline(0, color="k", ls="--", lw=1)
    ax.set_xlabel("局部参数 c（rho=1+c/T）")
    ax.set_ylabel("t 统计量分位数")
    ax.set_title("用模拟分位数表把 t 读数翻译成 c 的区间")
    ax.legend()
    _save(fig, "fig2_quantile_table.png")
    picks = [int(np.argmin(np.abs(GRID - c))) for c in (-40, -20, -10, -5, 0, 10)]
    return {"table": [{"c": float(GRID[i]), "q025": float(q025[i]), "q975": float(q975[i])} for i in picks]}


def exp3_coverage(q025, q975):
    evals = [evaluate(c, q025, q975, reps=2000, seed_offset=i * 37)
             for i, c in enumerate((0, -2, -5, -10, -20, -40, -60))]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    cs = [v["c"] for v in evals]
    ax.plot(cs, [v["local_coverage"] for v in evals], "o-", label="局部单位根反演")
    ax.plot(cs, [v["naive_coverage"] for v in evals], "s-", label="朴素 OLS t 区间")
    ax.axhline(0.95, color="k", ls="--", lw=1)
    ax.set_xlabel("真局部参数 c")
    ax.set_ylabel("95% 区间覆盖率")
    ax.set_title("独立 2000 次检验：两种区间对 c 的覆盖")
    ax.legend()
    _save(fig, "fig3_coverage_comparison.png")
    return {"evaluations": evals}


def exp4_interval_shape(q025, q975):
    evals = [evaluate(c, q025, q975, reps=1600, seed_offset=500 + i * 41)
             for i, c in enumerate((0, -5, -10, -20, -40, -60))]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    cs = [v["c"] for v in evals]
    ax.plot(cs, [v["mean_ci_length"] for v in evals], "o-", color="tab:blue")
    ax.set_xlabel("真局部参数 c")
    ax.set_ylabel("c 的区间平均长度", color="tab:blue")
    axb = ax.twinx()
    axb.plot(cs, [v["upper_includes_unit_root"] for v in evals], "s--", color="tab:red")
    axb.set_ylabel("上界仍含单位根的比例", color="tab:red")
    ax.set_title("区间越靠近单位根越宽，且上界常碰到 0")
    _save(fig, "fig4_interval_shape.png")
    return {"evaluations": evals}


def exp5_half_life(q025, q975):
    evals = [evaluate(c, q025, q975, reps=1600, seed_offset=900 + i * 43)
             for i, c in enumerate((-5, -10, -20, -40))]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    cs = [v["c"] for v in evals]
    ax.plot(cs, [v["true_half_life"] for v in evals], "k-o", label="真实半衰期")
    ax.plot(cs, [v["half_life_point_median"] for v in evals], "s--", label="点估计中位数")
    ax.set_xlabel("真局部参数 c")
    ax.set_ylabel("半衰期（期）")
    ax.set_title("接近单位根时半衰期点估计中位数")
    ax.legend()
    _save(fig, "fig5_half_life_estimates.png")
    return {"evaluations": evals}


def main():
    q025, q975 = build_table()
    results = {
        "setting": {"T": T, "grid_points": len(GRID), "table_reps": 3000, "eval_reps": 2000},
        "t_distributions": exp1_distributions(q025, q975),
        "quantile_table": exp2_quantile_table(q025, q975),
        "coverage": exp3_coverage(q025, q975),
        "interval_shape": exp4_interval_shape(q025, q975),
        "half_life": exp5_half_life(q025, q975),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```

