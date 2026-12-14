---
title: "Bootstrap 做配对交易，厚尾不是第一杀手：beta 置信区间先被序列相关击穿，厚尾再补一刀"
description: "真协整价差的新息从近正态加厚到 t(2.5)，三种 beta 置信区间一起接受检验。反直觉的结论是：朴素 OLS t 区间在正态下覆盖率就只有 60%，HAC 修到 87%、bootstrap 百分位 85%；厚尾只是帮凶，把 bootstrap 从 85% 啃到 81%。真正被厚尾放大的是开仓阈值的假越界——用样本 std 设 ±2σ 几乎测不出变化，换 MAD 稳健尺度后越界率从 8.7% 单调爬到 14.5%。五张真实计算图与自包含脚本。"
publishDate: '2026-12-15T00:10:00Z'
tags:
  - 量化
  - 配对交易
  - Bootstrap
  - 厚尾
  - 受控实验
language: zh
difficulty: advanced
image: "/images/bootstrap-pairs-trading-heavy-tail/fig1_coverage.png"
---

## 一、结论先行

本站写过[bootstrap 做配对交易的小样本门槛](/blog/bootstrap-pairs-trading-small-sample/)：用 beta 标准误判断一道价差值不值得跟踪。那一篇把厚尾当脚注带过。本篇把厚尾放上手术台，问一个更尖锐的问题——**当价差的新息从近正态一路加厚到 t(2.5)，我们给 beta 画的置信区间到底塌在哪一步？**

预设的答案大概是「厚尾击穿一切」。数据给的答案是另一回事。第一杀手是**残差序列相关**：真协整价差的残差是 AR(1)，φ=0.7，朴素 OLS 把残差当独立同方差，算出的标准误比 HAC 稳健标准误小了约 1.74 倍，于是 beta 区间窄得离谱——名义 95% 的区间，正态下真实覆盖率只有 **60.3%**。厚尾登场时，这个区间覆盖率几乎不动（t(2.5) 下 59.7%），因为它本来就坏了。

| 新息分布 | 朴素 OLS 覆盖 | HAC 稳健覆盖 | bootstrap 百分位 | bootstrap-t |
|---|---|---|---|---|
| 正态 | 0.603 | 0.869 | 0.847 | 0.841 |
| t(4) | 0.644 | 0.897 | 0.853 | 0.825 |
| t(3) | 0.591 | 0.866 | 0.834 | 0.784 |
| t(2.5) | 0.597 | 0.859 | 0.812 | 0.778 |

厚尾确实是帮凶，但它咬的是**修对之后**的区间：bootstrap 百分位从正态的 0.847 掉到 t(2.5) 的 0.812，bootstrap-t 从 0.841 掉到 0.778。先修序列相关，才轮得到厚尾说话——这个先后次序，是本篇最想留下的东西。

![厚尾下 beta 置信区间覆盖率](/images/bootstrap-pairs-trading-heavy-tail/fig1_coverage.png)

## 二、为什么序列相关先出手

配对交易的价差 $e_t=y_t-\hat\beta x_t$ 几乎从不独立。真协整设定下残差是平稳 AR(1)，$\phi=0.7$ 时相邻两期相关 0.7。朴素 OLS 标准误的分母是 $\sum(x_t-\bar x)^2$，分子却用残差平方和 $/(T-2)$，等于假装残差没有记忆。当残差强烈正相关时，样本里那些连续同号的残差被当成独立信息重复计数，标准误就被系统性压小。

诊断直接看比值：把 HAC（Newey-West，Bartlett 核，6 阶滞后）标准误除以朴素 OLS 标准误，七档分布下中位数稳定在 **1.70–1.78 倍**。这个放大与厚尾无关，正态下就是 1.74 倍——它是序列相关的纯指纹。区间宽度随之改变：朴素 OLS 中位宽度 0.172，HAC 0.300，bootstrap 百分位 0.289，而 beta 估计量真实的抽样波动 $2\times1.96\,\mathrm{sd}(\hat\beta)$ 约 0.42。朴素区间只覆盖了真实波动的四成，覆盖率塌到 60% 是必然。

![区间宽度对比](/images/bootstrap-pairs-trading-heavy-tail/fig2_width.png)

bootstrap 在这里扮演的角色很有意思：它不对残差结构做任何假设，只是把 $(x,y)$ 按长度为 8 的块整段重抽 199 次。块结构天然保留了残差附近的相关性，所以 bootstrap 百分位一出手就把覆盖率从 60% 拉到 85%——接近 HAC，不需要手选滞后阶数。这就是 block bootstrap 相对解析标准误的实用价值：你不必先认清相关结构是什么，重抽会替你把它带进去。

## 三、厚尾补的那一刀

修对序列相关之后，厚尾才开始显形。观察 bootstrap 百分位区间：正态覆盖 0.847，t(4) 微升到 0.853，t(3) 掉到 0.834，t(2.5) 进一步掉到 0.812。bootstrap-t 更敏感，从 0.841 一路降到 0.778。厚尾的破坏不是均匀的：它先把分布尾巴拉长（区间该更宽才对），可尾部事件在 320 次重抽里出现得稀少且不均匀，分位数估计反而抖，两头不讨好。

这里要克制住一个常见误读。厚尾并没有让所有区间的覆盖率一起崩——朴素 OLS 覆盖率几乎是一条水平线（0.59–0.64）。不是它稳健，是它一开始就坏透了，坏到没有下降空间。**把「覆盖率对厚尾不敏感」读成「朴素区间扛住了厚尾」，是这类实验最容易踩的坑。**

真正被厚尾系统性放大的是另一件事：**开仓阈值的假越界**。价差本该平稳，用训练窗残差的样本标准差设 ±2σ 阈值，正态下越界比例约 8.3%。直觉上前移厚尾会让越界暴涨，但样本标准差自己会被极端值撑大——阈值跟着抬高，假越界几乎测不出变化（t(2.5) 下仍是 8.7%）。换成对极值不敏感的 MAD 稳健尺度（$1.4826\times$ 中位绝对偏差）当分母，真相才浮出来：越界率从正态的 8.7% 单调爬到 t(4) 的 11.6%、t(2.5) 的 **14.5%**。

![假越界率对比](/images/bootstrap-pairs-trading-heavy-tail/fig3_false_exceed.png)

这是一记隐蔽的教训：用会被污染的量去定阈值，污染会自我隐藏。样本标准差既是信号又是尺度，厚尾把两者一起顶高，比值反而不动。风控上真正该盯的不是「越界率有没有升高」，而是「尺度估计本身有没有被尾部绑架」。

## 四、落到净夏普：结论没被推翻，但也没变好

这些统计差异最终要过交易这一关。持仓期 240 天，±2σ 开仓、|z|<0.5 平仓、|z|>3.5 止损并记 0.6σ 滑点，含 2bp 成本。三种尺度下的中位净夏普在 2.78–2.98 之间，厚尾从正态到 t(2.5) 只把净夏普从约 2.86 拉到 2.78 左右——差异不到 0.1。MAD 尺度在 t(2.5) 下反而略高（2.84），代价是止损次数从 1 次升到 3 次。

![净夏普与止损次数](/images/bootstrap-pairs-trading-heavy-tail/fig4_pnl.png)

诚实地说：在这个真协整、均值回复强（$\phi=0.7$）的设定里，厚尾没有摧毁策略。价差每次偏离都会回来，厚尾只是让偏离更极端、止损更频繁，侵蚀掉一小块利润。这提醒我们别把统计上的「区间失守」直接翻译成「策略失效」——两者相关，但不是一回事。真正危险的场景是价差本身接近随机游走（$\phi\to1$），那时厚尾和序列相关叠加，才是本站小样本门槛篇讨论的拒开情形。

## 五、块长这个隐藏旋钮

block bootstrap 有一个读者容易忽略的旋钮：块长。块太短，重抽打碎了残差的相关结构，区间还是太窄；块太长，有效重抽次数下降，尾部覆盖不稳。在 t(3) 厚尾下把块长从 2 扫到 32：块长 2 时覆盖率只有 0.659，块长 4 升到 0.784，块长 8 达 0.847，块长 16 最高 0.859，块长 32 回落到 0.841。

![块长对覆盖的影响](/images/bootstrap-pairs-trading-heavy-tail/fig5_block.png)

曲线是倒 U 形，峰在 8–16 之间——恰好落在「残差自相关衰减时间」的量级。$\phi=0.7$ 时残差自相关按 $0.7^h$ 衰减，五六阶后基本归零，块长取 8 刚好把有用的相关装进块里又不浪费自由度。这个经验法则没有普适常数：换一个 $\phi$，最优块长要跟着自相关时间走。报告 bootstrap 结果时把块长写进方法说明，和报告置信水平一样重要。

## 六、可复现代码

下面这段脚本是本文所有数字的唯一来源。它现场生成数据、算三种区间、跑回测、画五张图，并把与正文一致的统计量写进 results.json。用系统 Python（需 numpy / scipy / matplotlib）直接运行即可，固定种子 20261215。

```python
# -*- coding: utf-8 -*-
"""Bootstrap 重抽样做配对交易：厚尾让常规置信区间失守的受控实验。

本文所有数字的唯一来源。固定种子现场生成数据，不读任何外部文件。
与本站 bootstrap-pairs-trading-small-sample（beta 稳定性当小样本门槛）互补：
那篇把厚尾当稳健性脚注，本篇把厚尾放在正中央——真协整价差的新息从近正态
一路加厚到 t(2.5)，看三件事怎么一起失灵：
  1. beta 的常规 OLS t 置信区间覆盖率 / 宽度；
  2. block bootstrap 百分位区间与 bootstrap-t 区间能不能守住；
  3. 用残差样本 std 设的 ±2σ 开仓阈值，越界率（假信号）怎样飙升，
     以及换成 bootstrap 稳健尺度 / MAD 尺度后能不能救回来。

真值已知：y=βx+u，u 是平稳 AR(1)，新息标准化到单位方差。
运行后在 public/images/bootstrap-pairs-trading-heavy-tail/ 写 5 张图与 results.json，
并在标准输出打印同一份 JSON。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "bootstrap-pairs-trading-heavy-tail")
os.makedirs(OUT, exist_ok=True)

BETA_TRUE = 1.5
SIG_X = 0.015
SIG_U = 0.020
PHI = 0.70
T_TRAIN = 120
HOLD = 240
REPS = 320
B = 199
BLOCK = 8
ENTRY = 2.0
EXIT = 0.5
STOP = 3.5
STOP_LOSS = 0.60
SEED = 20261215
DFS = [0, 30, 10, 6, 4, 3, 2.5]   # 0 表示正态（方差有限基准），其余为 t(df)
BLOCKS = [2, 4, 8, 16, 32]


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def _innov(rng, n, df):
    """标准化到单位方差：df=0 用正态，否则用 t(df)/sqrt(df/(df-2))。"""
    if df == 0:
        return rng.standard_normal(n)
    z = rng.standard_t(df, size=n) / np.sqrt(df / (df - 2.0))
    return z


def _pair(seed, df):
    rng = np.random.default_rng(seed)
    n = T_TRAIN + HOLD + 1
    x = np.cumsum(SIG_X * rng.standard_normal(n))
    z = _innov(rng, n, df)
    u = np.empty(n)
    u[0] = SIG_U * z[0] / np.sqrt(1.0 - PHI * PHI)
    for t in range(1, n):
        u[t] = PHI * u[t - 1] + SIG_U * z[t]
    return x, BETA_TRUE * x + u


def _beta_ols(x, y):
    dx, dy = x - x.mean(), y - y.mean()
    sxx = dx @ dx
    if sxx <= 0:
        return 0.0, 0.0, 0.0
    b = float((dx @ dy) / sxx)
    resid = dy - b * dx
    mse = float(resid @ resid) / max(len(x) - 2, 1)
    se = float(np.sqrt(mse / sxx))
    return b, se, float(np.sqrt(mse))


def _boot_beta(x, y, rng):
    """circular block bootstrap：返回 B 个 beta* 与对应的 bootstrap se_beta*。"""
    n = len(x)
    nb = int(np.ceil(n / BLOCK))
    starts = rng.integers(0, n, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(B, -1)[:, :n] % n
    xb, yb = x[idx], y[idx]
    xc = xb - xb.mean(axis=1, keepdims=True)
    yc = yb - yb.mean(axis=1, keepdims=True)
    den = np.sum(xc * xc, axis=1)
    bb = np.where(den > 0, np.sum(xc * yc, axis=1) / np.maximum(den, 1e-18), 0.0)
    se_star = np.array([
        _beta_ols(xb[i], yb[i])[1] for i in range(B)
    ])
    return bb, se_star


def _hac_se(x, resid, lags=6):
    """Newey-West HAC 标准误（Bartlett 核），修正残差序列相关。"""
    dx = x - x.mean()
    sxx = dx @ dx
    g = dx * resid
    g = g - g.mean()
    om = g @ g
    for h in range(1, lags + 1):
        w = 1.0 - h / (lags + 1)
        om += 2.0 * w * (g[h:] @ g[:-h])
    return float(np.sqrt(max(om, 1e-18)) / sxx)


def _intervals(x, y, seed_boot):
    b, se_ols, _ = _beta_ols(x, y)
    resid = y - b * x
    se_hac = _hac_se(x, resid, 6)
    rng = np.random.default_rng(seed_boot)
    bb, se_star = _boot_beta(x, y, rng)
    tcrit = stats.t.ppf(0.975, len(x) - 2)
    ols_lo, ols_hi = b - tcrit * se_ols, b + tcrit * se_ols
    hac_lo, hac_hi = b - tcrit * se_hac, b + tcrit * se_hac
    pct_lo, pct_hi = np.quantile(bb, [0.025, 0.975])
    tstar = (bb - b) / np.maximum(se_star, 1e-12)
    tq = np.quantile(tstar, [0.025, 0.975])
    bt_lo, bt_hi = b - tq[1] * se_ols, b - tq[0] * se_ols
    return {
        "b": b, "se_ols": se_ols, "se_hac": se_hac,
        "ols": (float(ols_lo), float(ols_hi)),
        "hac": (float(hac_lo), float(hac_hi)),
        "pct": (float(pct_lo), float(pct_hi)),
        "bt": (float(bt_lo), float(bt_hi)),
    }


def _coverage_scan(seed_base):
    rows = []
    for df in DFS:
        cov = {"ols": 0, "hac": 0, "pct": 0, "bt": 0}
        wid = {"ols": [], "hac": [], "pct": [], "bt": []}
        bhats, se_ratios = [], []
        for r in range(REPS):
            x, y = _pair(seed_base + int(df * 1000) * 7 + r * 13, df)
            iv = _intervals(x[:T_TRAIN], y[:T_TRAIN],
                            seed_base + int(df * 1000) * 7 + r * 13 + 5_000_000)
            bhats.append(iv["b"])
            se_ratios.append(iv["se_hac"] / max(iv["se_ols"], 1e-12))
            for m in ("ols", "hac", "pct", "bt"):
                lo, hi = iv[m]
                cov[m] += int(lo <= BETA_TRUE <= hi)
                wid[m].append(hi - lo)
        rows.append({
            "df": df,
            "cov_ols": cov["ols"] / REPS,
            "cov_hac": cov["hac"] / REPS,
            "cov_pct": cov["pct"] / REPS,
            "cov_bt": cov["bt"] / REPS,
            "wid_ols": float(np.median(wid["ols"])),
            "wid_hac": float(np.median(wid["hac"])),
            "wid_pct": float(np.median(wid["pct"])),
            "wid_bt": float(np.median(wid["bt"])),
            "se_b": float(np.std(bhats)),
            "se_hac_over_ols": float(np.median(se_ratios)),
        })
    return rows


def _scale_and_exceed(seed_base):
    """假越界率：平稳残差用 std / bootstrap 稳健尺度 / MAD 尺度标准化后 |z|>2 的比例。"""
    rows = []
    for df in DFS:
        exc = {"std": [], "boot": [], "mad": []}
        widths = {"std": [], "mad": []}
        for r in range(REPS):
            x, y = _pair(seed_base + int(df * 1000) * 7 + r * 13 + 100_000, df)
            xtr, ytr = x[:T_TRAIN], y[:T_TRAIN]
            b, _, _ = _beta_ols(xtr, ytr)
            e_tr = ytr - b * xtr
            e_ho = y[T_TRAIN:] - b * x[T_TRAIN:]
            s_std = float(e_tr.std(ddof=1))
            s_mad = 1.4826 * float(np.median(np.abs(e_tr - np.median(e_tr))))
            rng = np.random.default_rng(seed_base + r * 13 + 200_000)
            bb, _ = _boot_beta(xtr, ytr, rng)
            resid_boot = []
            nb = int(np.ceil(T_TRAIN / BLOCK))
            starts = rng.integers(0, T_TRAIN, size=(B, nb))
            idx = (starts[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(B, -1)[:, :T_TRAIN] % T_TRAIN
            for i in range(B):
                resid_boot.append(np.std(ytr[idx[i]] - bb[i] * xtr[idx[i]], ddof=1))
            s_boot = float(np.median(resid_boot))
            for key, s in (("std", s_std), ("boot", s_boot), ("mad", s_mad)):
                z = (e_ho - np.median(e_tr)) / max(s, 1e-12)
                exc[key].append(float(np.mean(np.abs(z) > ENTRY)))
            widths["std"].append(s_std)
            widths["mad"].append(s_mad)
        rows.append({
            "df": df,
            "exc_std": float(np.median(exc["std"])),
            "exc_boot": float(np.median(exc["boot"])),
            "exc_mad": float(np.median(exc["mad"])),
            "width_std": float(np.median(widths["std"])),
            "width_mad": float(np.median(widths["mad"])),
        })
    return rows


def _backtest(e, center, scale, cost_bp):
    z = (e - center) / scale
    pos = 0
    pnl = np.zeros(len(z) - 1)
    trades = stops = 0
    for t in range(len(z) - 1):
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


def _pnl_scan(seed_base):
    rows = []
    for df in DFS:
        agg = {m: [] for m in ("std", "boot", "mad")}
        for r in range(REPS):
            x, y = _pair(seed_base + int(df * 1000) * 7 + r * 13 + 300_000, df)
            xtr, ytr = x[:T_TRAIN], y[:T_TRAIN]
            b, _, _ = _beta_ols(xtr, ytr)
            e_tr = ytr - b * xtr
            e_ho = y[T_TRAIN:] - b * x[T_TRAIN:]
            center = float(np.median(e_tr))
            s_std = float(e_tr.std(ddof=1))
            s_mad = 1.4826 * float(np.median(np.abs(e_tr - center)))
            rng = np.random.default_rng(seed_base + r * 13 + 400_000)
            bb, _ = _boot_beta(xtr, ytr, rng)
            nb = int(np.ceil(T_TRAIN / BLOCK))
            starts = rng.integers(0, T_TRAIN, size=(B, nb))
            idx = (starts[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(B, -1)[:, :T_TRAIN] % T_TRAIN
            s_boot = float(np.median([np.std(ytr[idx[i]] - bb[i] * xtr[idx[i]], ddof=1) for i in range(B)]))
            for m, s in (("std", s_std), ("boot", s_boot), ("mad", s_mad)):
                agg[m].append(_backtest(e_ho, center, s, 2.0))
        rec = {"df": df}
        for m in ("std", "boot", "mad"):
            rec[m] = {
                "sharpe": float(np.median([a[0] for a in agg[m]])),
                "trades": float(np.median([a[1] for a in agg[m]])),
                "stops": float(np.median([a[2] for a in agg[m]])),
                "cum": float(np.median([a[3] for a in agg[m]])),
            }
        rows.append(rec)
    return rows


def _block_scan(seed_base):
    """厚尾 t(3) 下 block 长度对百分位区间覆盖率/宽度的影响。"""
    global BLOCK
    old = BLOCK
    rows = []
    for bl in BLOCKS:
        BLOCK = bl
        df = 3.0
        cov = 0
        wid = []
        for r in range(REPS):
            x, y = _pair(seed_base + 7000 + r * 13, df)
            iv = _intervals(x[:T_TRAIN], y[:T_TRAIN], seed_base + 7000 + r * 13 + 6_000_000)
            lo, hi = iv["pct"]
            cov += int(lo <= BETA_TRUE <= hi)
            wid.append(hi - lo)
        rows.append({"block": bl, "cov_pct": cov / REPS, "wid_pct": float(np.median(wid))})
    BLOCK = old
    return rows


def _dflabel(df):
    return "正态" if df == 0 else f"t({df:g})"


def main():
    cov = _coverage_scan(SEED)
    exc = _scale_and_exceed(SEED)
    pnl = _pnl_scan(SEED)
    blk = _block_scan(SEED)
    labels = [_dflabel(r["df"]) for r in cov]

    # 图1：beta 区间覆盖率（序列相关才是主犯，厚尾是帮凶）
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    ax.plot(labels, [r["cov_ols"] for r in cov], marker="o", label="朴素 OLS t 区间", color="#c0392b")
    ax.plot(labels, [r["cov_hac"] for r in cov], marker="D", label="HAC 稳健 t 区间", color="#8e44ad")
    ax.plot(labels, [r["cov_pct"] for r in cov], marker="s", label="bootstrap 百分位", color="#1f77b4")
    ax.plot(labels, [r["cov_bt"] for r in cov], marker="^", label="bootstrap-t", color="#2e8b57")
    ax.axhline(0.95, color="k", ls="--", lw=1, label="名义 95%")
    ax.set_ylabel("beta 真值落入区间的比例")
    ax.set_title("第一杀手是序列相关，不是厚尾")
    ax.set_ylim(0.5, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, ncol=2)
    _save(fig, "fig1_coverage.png")

    # 图2：区间宽度（HAC/bootstrap 把区间撑开到接近真波动）
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    ax.plot(labels, [r["wid_ols"] for r in cov], marker="o", label="朴素 OLS", color="#c0392b")
    ax.plot(labels, [r["wid_hac"] for r in cov], marker="D", label="HAC 稳健", color="#8e44ad")
    ax.plot(labels, [r["wid_pct"] for r in cov], marker="s", label="bootstrap 百分位", color="#1f77b4")
    ax.plot(labels, [r["wid_bt"] for r in cov], marker="^", label="bootstrap-t", color="#2e8b57")
    ax.plot(labels, [2 * 1.96 * r["se_b"] for r in cov], marker="x", ls=":",
            color="k", label="真抽样波动 2×1.96sd(β̂)")
    ax.set_ylabel("区间宽度中位数")
    ax.set_title("朴素 OLS 区间太窄，HAC/bootstrap 才够宽")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, ncol=2)
    _save(fig, "fig2_width.png")

    # 图3：假越界率
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    ax.plot(labels, [r["exc_std"] for r in exc], marker="o", label="样本 std 阈值", color="#c0392b")
    ax.plot(labels, [r["exc_boot"] for r in exc], marker="s", label="bootstrap 稳健尺度", color="#1f77b4")
    ax.plot(labels, [r["exc_mad"] for r in exc], marker="^", label="MAD 尺度", color="#2e8b57")
    ax.axhline(0.0455, color="k", ls="--", lw=1, label="正态基准 |z|>2 ≈4.55%")
    ax.set_ylabel("持仓期 |z|>2 的比例")
    ax.set_title("±2σ 阈值在厚尾下的假越界率")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save(fig, "fig3_false_exceed.png")

    # 图4：净夏普与止损次数
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    for m, lab, c in (("std", "样本 std", "#c0392b"), ("boot", "bootstrap 尺度", "#1f77b4"), ("mad", "MAD 尺度", "#2e8b57")):
        axs[0].plot(labels, [r[m]["sharpe"] for r in pnl], marker="o", label=lab, color=c)
        axs[1].plot(labels, [r[m]["stops"] for r in pnl], marker="o", label=lab, color=c)
    axs[0].axhline(0, color="k", lw=0.8)
    axs[0].set_title("净夏普（含 2bp）")
    axs[1].set_title("中位止损次数")
    for ax in axs:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    _save(fig, "fig4_pnl.png")

    # 图5：block 长度敏感性
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    ax.plot(BLOCKS, [r["cov_pct"] for r in blk], marker="o", color="#1f77b4", label="覆盖率")
    ax.axhline(0.95, color="k", ls="--", lw=1, label="名义 95%")
    ax.set_xlabel("block 长度")
    ax.set_ylabel("t(3) 下百分位区间覆盖率")
    ax.set_title("块长对 bootstrap 区间的影响")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save(fig, "fig5_block.png")

    result = {
        "设计": {
            "beta_true": BETA_TRUE, "sig_x": SIG_X, "sig_u": SIG_U, "phi": PHI,
            "T_train": T_TRAIN, "hold": HOLD, "REPS": REPS, "B": B,
            "block": 8, "entry": ENTRY, "exit": EXIT, "stop": STOP,
            "stop_loss": STOP_LOSS, "seed": SEED, "dfs": DFS, "blocks": BLOCKS,
        },
        "exp1_coverage": cov,
        "exp2_exceed": exc,
        "exp3_pnl": pnl,
        "exp4_block": blk,
    }
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
```


## 七、边界与用法

三条边界要讲清楚。第一，本篇的 1.74 倍标准误缺口是 $\phi=0.7$、训练窗 120 天的产物；$\phi$ 越高、窗越短，序列相关的破坏越大，没有固定换算系数。换品种要用自己的残差自相关重新标定。第二，bootstrap 区间在小样本下的覆盖率（85% 左右）仍低于名义 95%，它是「比朴素好得多」而非「达标」；对覆盖率有硬要求时应叠 HAC 或直接扩大样本。第三，MAD 尺度治的是「尺度被尾部污染」，不治「价差不协整」——如果两条腿本就没有长期均衡，再稳健的阈值也只是精确地给噪声画框。把三件事分开：先用经济逻辑确认协整，再用 HAC 或 block bootstrap 给 beta 算区间，最后用稳健尺度设交易阈值。顺序对了，厚尾就没那么可怕。

本站的[bootstrap 配对交易小样本门槛篇](/blog/bootstrap-pairs-trading-small-sample/)从另一个角度处理同一类价差，两篇合起来看，能拼出「先判可信、再设区间、后定阈值」的完整链条。
