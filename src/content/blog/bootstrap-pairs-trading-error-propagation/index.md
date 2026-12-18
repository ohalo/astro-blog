---
title: "Bootstrap 做配对交易的误差传播：上一层的估计误差，怎样把下一层的结论带歪"
description: "配对交易是流水线：估 beta、用拟合价差定 Bootstrap 门槛、在测试窗交易并按真残差结算。用 240 条已知真值路径追踪误差如何穿过三层。beta 的 RMSE 从训练窗 20 天的 0.193 降到 320 天的 0.015；但反直觉的是 fitted beta 的结算收益反而高于 oracle beta（固定门槛 7.76 对 7.19，块自助 3.49 对 2.51），6 个独立批次 6 次为正。真正的收益杀手是门槛口径：块自助开仓 1.9 次、收益 2.51，固定门槛开仓 6.3 次、收益 7.19。分解显示信号污染与门槛污染都抬高而非压低账面收益，人为注入 beta 偏差则呈倒 U 形。结论：误差传播的方向由结算口径与开仓次数决定，不能想当然。五张真实计算图与自包含代码。"
publishDate: '2026-12-18T00:10:00Z'
tags:
  - 量化
  - 配对交易
  - Bootstrap
  - 误差传播
  - 受控实验
language: zh
difficulty: advanced
image: "/images/bootstrap-pairs-trading-error-propagation/fig1_beta_error.png"
---

## 一、结论先行

本站已经有成对交易 Bootstrap 的[小样本门槛](/blog/bootstrap-pairs-trading-small-sample/)、[适用边界](/blog/bootstrap-pairs-trading-applicability-boundary/)和[共同随机数](/blog/bootstrap-pairs-trading-common-rng/)等多篇。这篇问的是一个更靠前、却很少被单独拎出来的问题：**配对交易是一条流水线，第一层估出来的 beta 带误差，这个误差传到第二层的价差和门槛、再传到第三层的收益，方向到底是什么？**

直觉答案是"一层层恶化"：beta 估歪，价差就脏，门槛就错，收益就差。实测把这个直觉推翻了一半：

- **beta 误差本身确实随训练窗缩。** RMSE 从 20 天的 0.193 单调降到 320 天的 0.015，误差泄漏进价差的尺度从 0.877 降到 0.064。这是教科书结论，没有意外。
- **但误差传到收益时方向反了。** 用估计 beta 的价差交易，结算净收益反而**高于**用真 beta：固定门槛 7.76 对 7.19，块自助门槛 3.49 对 2.51。换 6 批完全独立的数据重跑，固定门槛 6 次全为正、块自助 6 次全为正——不是一次抖动。
- **真正的收益杀手不是 beta，是门槛口径。** 同一份数据下，固定 2σ 门槛开仓 6.3 次、收益 7.19；块自助门槛只开 1.9 次、收益 2.51。门槛定得高，把大部分均值回归让了出去。

一句话：**在这套"按真残差结算"的账本里，beta 的估计误差不是纯粹的损失，它会压低门槛、多开几次仓，而只要价差真的回归，多开仓就是多赚；真正决定结论的是门槛怎么定、按什么结算。误差传播的方向是被账本口径决定的，不是被误差大小决定的。**

## 二、流水线怎么搭的

受控实验必须有已知真值。两条序列这样生成：$x_t$ 是标准差 1 的随机游走；真价差 $u_t$ 是 AR(1)，$u_t=\varphi u_{t-1}+\sigma_u\sqrt{1-\varphi^2}\varepsilon_t$，$\varphi=0.8$，平稳方差恒为 $0.8^2$；可观测量 $y_t=\beta x_t+u_t$，$\beta=1.3$。训练 120 天、测试 240 天，共 240 条独立路径。

三层流水线严格按真实操作顺序：

1. **估 beta。** 训练窗上 OLS：$\hat\beta=\frac{\sum x_t y_t}{\sum x_t^2}$。
2. **定门槛。** 构造拟合价差 $e=y-\hat\beta x$，用块自助（块长 8、199 次重抽）取测试期最大绝对偏离的 95 分位当入场门槛。对照组用真残差 $u$ 同样的流程定门槛。
3. **交易并结算。** 测试窗按价差发信号，$|e|$ 超过 1 倍门槛开仓、回到 0.2 倍或触及 2.5 倍止损、最多持有 10 天、单边成本 1bp。**盈亏只用真残差 $u$ 的变动结算**，不用账面价差。

第三步是诚实 accounting 的核心。交易者手里拿的是被误差污染的 $e$，但能真正兑现的盈亏只有真残差的变化量 $u_t-u_{t-1}$——它剔除了公共因子 $x$ 的漂移，只剩配对交易赖以存在的那部分均值回归。所有方法放在同一把尺子上比，才不会因为估值误差制造幻觉。

## 三、第一层：beta 误差随训练窗缩，但泄漏尺度更要紧

![beta 误差与泄漏尺度](/images/bootstrap-pairs-trading-error-propagation/fig1_beta_error.png)

图一里两条线一起下降。RMSE 从 20 天的 0.193 到 320 天的 0.015，符合 $\hat\beta-\beta$ 的 $\mathcal{O}(1/\sqrt{T})$ 收敛。但真正决定后续影响的是右边那条虚线：误差泄漏尺度 $|\hat\beta-\beta|\cdot\mathrm{sd}(x_\text{test})$。训练窗 20 天时它是 0.877，几乎和价差本身的标准差 0.8 一样大——估歪的 beta 乘上测试窗里游走了 240 天的 $x$，在价差里制造出一个比真残差还大的慢漂移。训练窗拉到 320 天才降到 0.064。

这一层给出第一个反直觉的伏笔：**小样本下 beta 的绝对误差 0.19 看似不大，但经过随机游走 $x$ 的放大，污染进价差的量级可以翻倍。** 很多人只盯 beta 的标准误，忽略了它要乘上一个非平稳的自变量。

## 四、第二层：污染反而把门槛压低了

![拟合价差门槛与真残差门槛之比](/images/bootstrap-pairs-trading-error-propagation/fig2_threshold_inflation.png)

如果直觉是"价差脏了，波动更大，门槛应该更高"，图二会让人意外：拟合价差算出的 Bootstrap 门槛与真残差门槛之比在训练窗 40/120/320 天分别是 0.940、0.977、0.988，**全都小于 1**，而且分别有 67.5%、61.3%、61.3% 的路径门槛更低。

原因是 OLS 的机械性质。$\hat\beta$ 是在训练窗上最小化残差平方和选出来的，所以拟合价差 $e=y-\hat\beta x$ 在训练窗内的波动**天然小于**真残差 $u$——OLS 把一部分残差方差吸进了 beta 估计。门槛是从训练窗的极值分布校准的，输入波动小了，门槛就低了。这不是随机数抖动，是最小二乘的数学必然。

门槛低意味着开仓线画得更近，测试窗里触发的交易更多。这一层的变化，已经把第一层的"误差有害"悄悄翻转成了"误差让你更勤快"。

## 五、总账：四条路径逐一看

![四条路径的结算净收益](/images/bootstrap-pairs-trading-error-propagation/fig3_four_paths.png)

图三是核心。四个柱子是"真/估 beta"与"固定/块自助门槛"的四种组合，用真残差结算：

- oracle beta + 固定门槛：7.19，开仓 6.3 次；
- oracle beta + 块自助：2.51，开仓 1.9 次；
- fitted beta + 固定门槛：7.76，开仓 8.3 次；
- fitted beta + 块自助：3.49，开仓 3.4 次。

横着比（换 beta），fitted 两档都赢；竖着比（换门槛），块自助两档都大幅落后。所以**门槛口径的差距（7.19 掉到 2.51，差 4.7）远大于 beta 误差的差距（7.19 涨到 7.76，差 0.6）**。把注意力全放在"怎么把 beta 估得更准"上，在这套账本里是抓错了重点。

fitted 为什么赢？第四节说过门槛被压低，开仓从 6.3 次增到 8.3 次。而价差 $\varphi=0.8$ 是真的均值回归，每多一次合规的开平仓，就多兑现一次回归——误差在这里产生的是"更频繁地踩中真信号"，不是"踩错信号"。

## 六、两层污染各贡献多少

![信号污染与门槛污染的分解](/images/bootstrap-pairs-trading-error-propagation/fig4_decompose.png)

图四把"用真残差还是拟合价差发信号"和"用真残差还是拟合价差定门槛"拆成 2×2，统一用块自助门槛、按真残差结算。四个数：

- 干净信号 + 干净门槛：2.51；
- 干净信号 + 污染门槛：2.78；
- 污染信号 + 干净门槛：3.14；
- 污染信号 + 污染门槛：3.47。

两个污染源都让收益**上升**，不是下降。门槛污染贡献 +0.27，信号污染贡献 +0.63，两者叠加 +0.96。信号污染贡献更大，说明"用带误差的价差发信号"比"用带误差的价差定门槛"更大地改变了开仓行为。

这里必须讲清楚边界：这个"污染有利"的结论**只在价差确实均值回归、且按真残差结算时成立**。如果 $\varphi$ 逼近 1、回归信号消失，多开仓只会多付成本——本站[适用边界](/blog/bootstrap-pairs-trading-applicability-boundary/)那篇已经把这条边界钉死。误差不是解药，它只是恰好在这台机器里被翻译成了"更勤快"。

## 七、倒 U 形：偏差多大才开始真正伤人

![注入 beta 偏差的敏感性](/images/bootstrap-pairs-trading-error-propagation/fig5_delta_sweep.png)

人为把 beta 偏移一个已知量 $\delta$，令 $\hat\beta=\beta+\delta$，看结算收益怎么变。图五是一条倒 U：峰在 $\delta=0$ 附近（3.47），$\delta=\pm0.1$ 还有 3.34 / 3.44，到了 $\pm0.2$ 掉到 2.40 / 2.56，$\pm0.4$ 只剩 1.45 / 1.39。

注意这里的 $\delta=0$ 是"在 OLS 估计值上再加零"，不是真 beta，所以峰顶 ≈ 3.47 正是标准 fitted 情形。曲线说明两件事：第一，OLS 估出来的 $\hat\beta$ 恰好落在收益峰顶附近——它不是最优的理论值，却是最优的实用值，因为门槛和信号都同源地跟着它走；第二，偏差一旦超过约 0.2，闸门就关上了，因为污染尺度盖过了价差的回归幅度。

这组实验给"误差传播"一个完整的形状：**小误差在同源账本里被吸收甚至变成优势，大误差才真正把结论带歪。** 传播不是线性的，存在一个拐点。

## 八、边界与实操含义

三条结论。第一，误差传播的方向取决于结算口径和开仓次数，不取决于误差的绝对值——评估任何估计误差的影响，先问"它最终改的是哪个决策变量"。第二，在这套流水线里门槛口径比 beta 精度重要得多，把精力花在门槛设计和结算纪律上，回报大于优化协整回归。第三，别把"fitted 赢 oracle"误读成"估得不准更好"：它依赖真价差回归和真残差结算两个前提，换个前提就是另一个结论。

边界要讲清楚：实验用的是平稳 AR(1) 价差、高斯新息、$\varphi=0.8$ 固定。真实市场里协整会断裂、冲击是厚尾的、beta 会跳，本站已有专文分别处理。本篇只回答一件事：一条已知真值的流水线里，估计误差从第一层走到最后一层，到底改变了什么。

```python
# -*- coding: utf-8 -*-
"""Error propagation in pairs-trading bootstrap.

A pairs trade is a pipeline: (1) estimate beta on train; (2) build the fitted
spread e = y - beta_hat*x and calibrate an entry threshold by resampling e;
(3) trade on test and SETTLE profit on the true residual u (honest accounting).
This script asks how the beta estimation error in stage 1 propagates through
stages 2 and 3. Ground truth is known: x is a random walk, u is an AR(1) with
fixed stationary variance, y = beta*x + u. Every reported number is computed
here; results -> public/images/<slug>/results.json.
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "bootstrap-pairs-trading-error-propagation"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261218
N_PATHS = 240
BETA = 1.3
SIG_X = 1.0
SIG_U = 0.8
PHI = 0.8
T_TEST = 240
B = 199
BLOCK = 8
ENTRY, EXIT, STOP = 1.0, 0.2, 2.5
MAX_HOLD = 10
COST = 0.01


def _gen(seed, phi, t_train, n=N_PATHS, t_test=T_TEST):
    """Pre-generate paths so every method consumes identical data."""
    rng = np.random.default_rng(seed)
    T = t_train + t_test
    innov = SIG_U * np.sqrt(max(1.0 - phi ** 2, 0.0))
    paths = []
    for _ in range(n):
        x = np.cumsum(rng.normal(0, SIG_X, T))
        u = np.empty(T)
        u[0] = rng.normal(0, SIG_U)
        e = rng.normal(0, 1, T)
        for t in range(1, T):
            u[t] = phi * u[t - 1] + innov * e[t]
        y = BETA * x + u
        bh = float(np.dot(x[:t_train], y[:t_train]) / np.dot(x[:t_train], x[:t_train]))
        paths.append(dict(x=x, u=u, y=y, bh=bh))
    return paths


def _threshold(spread_tr, method, seed, block=BLOCK):
    n = len(spread_tr)
    if method == "fixed":
        return 2.0 * float(np.std(spread_tr))
    r = np.random.default_rng(seed)
    if method == "iid":
        idx = r.integers(0, n, (B, n))
        return float(np.percentile(np.max(np.abs(spread_tr[idx]), axis=1), 95))
    nb = int(np.ceil(n / block))
    starts = r.integers(0, n, (B, nb))
    off = np.arange(block)
    bidx = (starts[:, :, None] + off[None, None, :]) % n
    pool = spread_tr[bidx].reshape(B, -1)[:, :n]
    return float(np.percentile(np.max(np.abs(pool), axis=1), 95))


def _trade(sig, pay, thr, max_hold=MAX_HOLD):
    z = sig / thr
    m = len(z)
    pos, held, gross, turn, entries = 0, 0, 0.0, 0.0, 0
    for t in range(1, m):
        prev = pos
        if pos == 0:
            if z[t - 1] >= ENTRY:
                pos, entries = -1, entries + 1
            elif z[t - 1] <= -ENTRY:
                pos, entries = 1, entries + 1
        else:
            held += 1
            if abs(z[t - 1]) <= EXIT or abs(z[t - 1]) >= STOP or held >= max_hold:
                pos, held = 0, 0
        gross += prev * (pay[t] - pay[t - 1])
        turn += abs(pos - prev)
    return gross - COST * turn, entries


def _mean(a):
    v = np.asarray(a, dtype=float)
    v = v[~np.isnan(v)]
    return float(v.mean()) if v.size else 0.0


def exp1_beta_error_vs_train():
    """Stage-1 error: beta RMSE and the nonstationary leakage it creates."""
    out = {}
    for T in (20, 40, 80, 160, 320):
        paths = _gen(SEED + 1000, PHI, T)
        errs = [p["bh"] - BETA for p in paths]
        leak = [abs(p["bh"] - BETA) * float(np.std(p["x"][T:])) for p in paths]
        out[str(T)] = dict(
            rmse=_mean([e * e for e in errs]) ** 0.5,
            abs_err=_mean([abs(e) for e in errs]),
            leak_scale=_mean(leak),
        )
    return out


def exp2_threshold_inflation():
    """Stage-2 error: OLS shrink makes the fitted-spread threshold sit below oracle."""
    out = {}
    for T in (40, 120, 320):
        paths = _gen(SEED + 2000, PHI, T)
        ratios = []
        for p in paths:
            u_tr = p["u"][:T]
            e_tr = p["y"][:T] - p["bh"] * p["x"][:T]
            thr_u = _threshold(u_tr, "block", SEED + 7)
            thr_e = _threshold(e_tr, "block", SEED + 7)
            ratios.append(thr_e / thr_u)
        out[str(T)] = dict(
            thr_ratio=_mean(ratios),
            frac_below_oracle=float(np.mean([r < 1 for r in ratios])),
        )
    return out


def exp3_four_paths():
    """Two layers at once: oracle/fitted beta x fixed/block threshold."""
    T = 120
    paths = _gen(SEED + 3000, PHI, T)
    out = {}
    for sig_kind in ("oracle", "fitted"):
        for meth in ("fixed", "block"):
            pnls, ents = [], []
            for i, p in enumerate(paths):
                if sig_kind == "oracle":
                    sig = p["u"][T:]
                    scale_tr = p["u"][:T]
                else:
                    sig = p["y"][T:] - p["bh"] * p["x"][T:]
                    scale_tr = p["y"][:T] - p["bh"] * p["x"][:T]
                thr = _threshold(scale_tr, meth, SEED + i)
                g, nn = _trade(sig, p["u"][T:], thr)
                pnls.append(g)
                ents.append(nn)
            out[f"{sig_kind}_{meth}"] = dict(pnl=_mean(pnls), entries=_mean(ents))
    return out


def exp4_decompose():
    """Separate signal pollution from threshold pollution (block threshold)."""
    T = 120
    paths = _gen(SEED + 4000, PHI, T)
    out = {}
    for sig_kind in ("oracle", "fitted"):
        for thr_kind in ("oracle", "fitted"):
            pnls = []
            for i, p in enumerate(paths):
                if sig_kind == "oracle":
                    sig = p["u"][T:]
                else:
                    sig = p["y"][T:] - p["bh"] * p["x"][T:]
                tr = p["u"][:T] if thr_kind == "oracle" else p["y"][:T] - p["bh"] * p["x"][:T]
                thr = _threshold(tr, "block", SEED + i)
                g, _ = _trade(sig, p["u"][T:], thr)
                pnls.append(g)
            out[f"sig_{sig_kind}_thr_{thr_kind}"] = _mean(pnls)
    return out


def exp5_delta_sweep():
    """Inject a known beta shift delta and trace the settled PnL response."""
    T = 120
    paths = _gen(SEED + 5000, PHI, T)
    out = {}
    for delta in (-0.4, -0.2, -0.1, 0.0, 0.1, 0.2, 0.4):
        pnls = []
        for i, p in enumerate(paths):
            bh = p["bh"] + delta
            e_tr = p["y"][:T] - bh * p["x"][:T]
            e_te = p["y"][T:] - bh * p["x"][T:]
            thr = _threshold(e_tr, "block", SEED + i)
            g, _ = _trade(e_te, p["u"][T:], thr)
            pnls.append(g)
        out[f"{delta:.1f}"] = _mean(pnls)
    return out


def exp6_seed_robustness():
    """Re-run the key fitted-vs-oracle gap across independent path batches."""
    gaps_fixed, gaps_block = [], []
    for k in range(6):
        paths = _gen(SEED + 6000 + 101 * k, PHI, 120, n=120)
        for meth in ("fixed", "block"):
            means = {}
            for kind in ("oracle", "fitted"):
                pnls = []
                for i, p in enumerate(paths):
                    if kind == "oracle":
                        sig, tr = p["u"][120:], p["u"][:120]
                    else:
                        sig = p["y"][120:] - p["bh"] * p["x"][120:]
                        tr = p["y"][:120] - p["bh"] * p["x"][:120]
                    thr = _threshold(tr, meth, SEED + i)
                    g, _ = _trade(sig, p["u"][120:], thr)
                    pnls.append(g)
                means[kind] = _mean(pnls)
            gap = means["fitted"] - means["oracle"]
            (gaps_fixed if meth == "fixed" else gaps_block).append(gap)
    return dict(fixed_gaps=[round(x, 4) for x in gaps_fixed],
                block_gaps=[round(x, 4) for x in gaps_block],
                fixed_positive=sum(1 for x in gaps_fixed if x > 0),
                block_positive=sum(1 for x in gaps_block if x > 0))


def main():
    res = dict(
        config=dict(SEED=SEED, N_PATHS=N_PATHS, BETA=BETA, SIG_X=SIG_X,
                    SIG_U=SIG_U, PHI=PHI, T_TEST=T_TEST, B=B, BLOCK=BLOCK,
                    ENTRY=ENTRY, EXIT=EXIT, STOP=STOP, MAX_HOLD=MAX_HOLD,
                    COST=COST),
        beta_error=exp1_beta_error_vs_train(),
        threshold_ratio=exp2_threshold_inflation(),
        four_paths=exp3_four_paths(),
        decompose=exp4_decompose(),
        delta_sweep=exp5_delta_sweep(),
        seed_robustness=exp6_seed_robustness(),
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    be = res["beta_error"]
    Ts = [20, 40, 80, 160, 320]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(Ts, [be[str(t)]["rmse"] for t in Ts], "o-", color="#2f8f5b", label="beta RMSE")
    ax2 = ax.twinx()
    ax2.plot(Ts, [be[str(t)]["leak_scale"] for t in Ts], "s--",
             color="#b04a4a", label="leak scale |err|*sd(x_test)")
    ax.set_xlabel("training window length T (days)")
    ax.set_ylabel("beta RMSE")
    ax2.set_ylabel("nonstationary leakage scale")
    ax.set_title("beta error decays with T but leaks into the spread via x")
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_beta_error.png"), dpi=140)
    plt.close(fig)

    ti = res["threshold_ratio"]
    Ts2 = [40, 120, 320]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(Ts2, [ti[str(t)]["thr_ratio"] for t in Ts2], "o-", color="#b04a4a")
    ax.axhline(1.0, ls="--", color="black", lw=1)
    ax.set_xlabel("training window length T (days)")
    ax.set_ylabel("bootstrap threshold ratio: fitted / oracle (<1 = fitted lower)")
    ax.set_title("OLS shrinks the fitted spread, so resampled threshold sits BELOW oracle")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_threshold_inflation.png"), dpi=140)
    plt.close(fig)

    fp = res["four_paths"]
    keys = [("oracle_fixed", "#3b6ea8", "oracle beta / fixed"),
            ("oracle_block", "#2f8f5b", "oracle beta / block"),
            ("fitted_fixed", "#e08a3c", "fitted beta / fixed"),
            ("fitted_block", "#b04a4a", "fitted beta / block")]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    vals = [fp[k]["pnl"] for k, _, _ in keys]
    bars = ax.bar(range(len(keys)), vals,
                  color=[c for _, c, _ in keys])
    ax.axhline(0, ls="--", color="black", lw=1)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([lab for _, _, lab in keys], rotation=15)
    ax.set_ylabel("settled net PnL over test window")
    ax.set_title("Threshold method, not beta error, opens the PnL gap")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_four_paths.png"), dpi=140)
    plt.close(fig)

    dc = res["decompose"]
    dkeys = [("sig_oracle_thr_oracle", "#2f8f5b", "clean sig / clean thr"),
             ("sig_oracle_thr_fitted", "#7b5ea7", "clean sig / dirty thr"),
             ("sig_fitted_thr_oracle", "#e08a3c", "dirty sig / clean thr"),
             ("sig_fitted_thr_fitted", "#b04a4a", "dirty sig / dirty thr")]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    dvals = [dc[k] for k, _, _ in dkeys]
    bars = ax.bar(range(len(dkeys)), dvals, color=[c for _, c, _ in dkeys])
    ax.axhline(0, ls="--", color="black", lw=1)
    ax.set_xticks(range(len(dkeys)))
    ax.set_xticklabels([lab for _, _, lab in dkeys], rotation=15)
    ax.set_ylabel("settled net PnL")
    ax.set_title("Both contaminations RAISE settled PnL (more entries, honest settlement)")
    for b, v in zip(bars, dvals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_decompose.png"), dpi=140)
    plt.close(fig)

    ds = res["delta_sweep"]
    deltas = [-0.4, -0.2, -0.1, 0.0, 0.1, 0.2, 0.4]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(deltas, [ds[f"{d:.1f}"] for d in deltas], "o-", color="#3b6ea8")
    ax.axvline(0, ls="--", color="black", lw=1)
    ax.axhline(0, ls=":", color="grey", lw=1)
    ax.set_xlabel("injected beta shift delta (0 = OLS beta_hat)")
    ax.set_ylabel("settled net PnL")
    ax.set_title("Injected beta bias: peak near OLS fit, large bias hurts")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_delta_sweep.png"), dpi=140)
    plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
```

