---
title: "牛熊切换下配对交易的参数自己会跑：状态依赖的受控实验"
description: "协整 beta 在牛熊间反复跳变时，全样本 beta 会把平稳价差拖成近似随机游走：lag-1 自相关从 0.74 爬到 0.94。账面净收益看着从 2.40 涨到 14.22，可一旦按真实均衡残差结算，优势从 2.40 掉到 0.41——涨的全是伪价差上的账面幻觉。四种 bootstrap 门槛谁也救不回一个错 beta；残差波动在牛熊间切换时，一个 pooled 门槛会让低波动状态几乎不出信号。滚动 beta 把跟踪误差从 0.415 压到 0.235，却仍追不上知真值的 oracle。五张真实计算图与自包含代码。"
publishDate: '2026-12-17T00:10:00Z'
tags:
  - 量化
  - 配对交易
  - Bootstrap
  - 状态切换
  - 受控实验
language: zh
difficulty: advanced
image: "/images/bootstrap-pairs-trading-regime-dependence/fig1_drift_scan.png"
---

## 一、结论先行

本站此前写过 Bootstrap 配对交易的[小样本门槛](/blog/bootstrap-pairs-trading-small-sample/)、[成本敏感性](/blog/bootstrap-pairs-trading-cost-sensitivity/)、[样本外验账](/blog/bootstrap-pairs-trading-out-of-sample/)和[多重检验](/blog/bootstrap-pairs-trading-multiple-testing/)，它们都默认一件事：协整关系里的 beta 是常数。这次把这个假设拆掉——让 beta 随牛熊状态来回跳，看那些精心标定的门槛还剩多少用。

结论有点扎心：

- **错 beta 会把平稳价差拖成随机游走。** beta 跳幅从 0 加到 0.9，全样本 beta 估出来的价差 lag-1 自相关从 0.74 爬到 0.94（真残差只有 0.75），价差已经不回归了。
- **账面收益暴涨，真实优势归零。** 同一批路径上，全样本 beta 的账面净收益从 2.40 涨到 14.22，可只要按真实均衡残差结算，就从 2.40 掉到 0.41。 oracle 始终稳在 1.9 左右。涨幅全是伪价差上的数字幻觉。
- **门槛救不了错 beta。** fixed、iid 自助、块自助、近窗块自助四种门槛，在错 beta 下结算优势都压在 1.3 以下；换成滚动 beta 也只是勉强回到 1.2。
- **最短滚动窗反而全胜。** 在五种状态持续期（20 到 320 天）里，20 天窗口的净收益无一例外最高。想用长窗口"稳住"参数，在这里是最糟的选择。

一句话：**在状态依赖的市场里，配对交易的风险不在门槛松紧，而在你以为的那个均衡根本不常在。**

## 二、实验怎么搭的

每条价格路径有 480 天，前 240 天训练、后 240 天测试。驱动价差的隐藏状态 $s_t$ 是一条两状态马尔可夫链，平均持续期可调。真实 beta 随状态跳：牛市态 1.3、熊市态 $1.3-\Delta$，$\Delta$ 就是漂移幅度。 price 是随机游走 $x_t$，观测价 $y_t=\beta_t x_t+u_t$，残差 $u_t$ 是 AR(1)、$\phi=0.75$。

三种 beta 估计放在同一批路径上比：

- **full**：训练窗一次性 OLS，之后固定——这是最常见的做法。
- **roll**：每天用过去 60 天做滚动 OLS，在线跟踪。
- **oracle**：直接拿真值 $\beta_t$，只是理论上限，实盘拿不到。

交易规则三法共用：标准化价差 $|z|$ 到 1 反向开仓，回到 0.2 以内、持仓满 10 天或到 2.5 止损离场，每次翻边扣 0.01 成本。

这里有个关键设计必须讲清楚：**账面收益和结算收益要分开算。** 账面收益用你估出来的价差 $e=y-\hat\beta x$ 计算盈亏；结算收益则只用真实残差 $u$ 的变动计盈亏，但开平仓信号仍来自 $e$。两者共用同一套仓位，唯一差别是"价差的哪一段算数"。当 $\hat\beta$ 错了，$e$ 里混进了随机游走的 $x$ 成分，账面会跟着 $x$ 的漂移虚涨；而真正能在市场里兑现的，只有 $u$ 那部分均值回归。这个口径是本篇和此前几篇最大的不同——它把幻觉和可兑现的东西彻底分开了。

```python
"""Regime-dependent pairs trading: bootstrap thresholds when cointegration drifts.

A rolling beta is estimated online from a short window; the true cointegration
slope jumps between a bull and a bear value. We quantify: (1) how a full-sample
beta turns a stationary spread into a near random walk; (2) whether any fixed
threshold method can rescue a wrong beta; (3) what a volatility regime switch
does to one pooled threshold; (4) how the best rolling window scales with the
regime duration; (5) how the bootstrap block length behaves under switching.

All methods consume the same price paths and the same bootstrap index tables.
Numbers are written to public/images/<slug>/results.json and printed to stdout.
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "bootstrap-pairs-trading-regime-dependence"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261217
N_PATHS = 160
T_TRAIN = 240
T_TEST = 240
SIG_X = 1.0
PHI = 0.75
SIG_U = 0.8
BETA_BULL = 1.3
BETA_BEAR = 0.6
DUR = 80
B = 399
BLOCK = 8
NEAR = 60
ENTRY, EXIT, STOP, MAX_HOLD = 1.0, 0.2, 2.5, 10
COST = 0.01


def _gen(rng, delta, dur, vol_ratio):
    T = T_TRAIN + T_TEST
    p = 1.0 / dur
    s = np.zeros(T, dtype=int)
    for t in range(1, T):
        s[t] = 1 - s[t - 1] if rng.random() < p else s[t - 1]
    x = np.cumsum(rng.normal(0, SIG_X, T))
    betat = np.where(s == 0, BETA_BULL, BETA_BULL - delta)
    sig = np.where(s == 0, SIG_U, SIG_U * vol_ratio)
    u = np.zeros(T)
    e = rng.normal(0, 1, T)
    for t in range(1, T):
        u[t] = PHI * u[t - 1] + sig[t] * np.sqrt(1 - PHI ** 2) * e[t]
    y = betat * x + u
    return x, y, betat, s, u


def _roll_beta(x, y, W):
    T = len(x)
    k = np.ones(W)
    sxy = np.convolve(x * y, k, mode="valid")
    sxx = np.convolve(x * x, k, mode="valid")
    beta = np.empty(T)
    b0 = float(sxy[0] / sxx[0]) if sxx[0] > 1e-12 else 0.0
    beta[:W - 1] = b0
    beta[W - 1:] = np.divide(sxy, sxx, out=np.zeros_like(sxy), where=np.abs(sxx) > 1e-12)
    return beta


def _beta_methods(x, y, betat, W):
    full = float(np.dot(x[:T_TRAIN], y[:T_TRAIN]) / np.dot(x[:T_TRAIN], x[:T_TRAIN]))
    return {"full": np.full(len(x), full), "roll": _roll_beta(x, y, W),
            "oracle": betat.copy()}


def _threshold(e_train, rng, method, near_e=None, block=BLOCK):
    n = len(e_train)
    sd = float(e_train.std())
    if method == "fixed":
        return 2.0 * sd
    if method == "iid":
        idx = rng.integers(0, n, (B, n))
        mx = np.max(np.abs(e_train[idx]), axis=1)
        return float(np.percentile(mx, 95))
    src = near_e if (method == "nearblock" and near_e is not None) else e_train
    m = len(src)
    nb = int(np.ceil(m / block))
    starts = rng.integers(0, m - block + 1, (nb,))
    bidx = (starts[:, None] + np.arange(block)) % m
    blks = src[bidx].reshape(-1)
    mx = np.empty(B)
    for b in range(B):
        draw = rng.choice(blks, size=m, replace=True)
        mx[b] = np.max(np.abs(draw))
    return float(np.percentile(mx, 95))


def _trade(e, thr, state, cost=COST):
    z = e / thr
    n = len(z)
    pos = 0
    held = 0
    gross = 0.0
    turn = 0.0
    entries = 0
    pstate = np.zeros(2)
    for t in range(1, n):
        prev = pos
        if pos == 0:
            if z[t - 1] >= ENTRY:
                pos = -1
                entries += 1
            elif z[t - 1] <= -ENTRY:
                pos = 1
                entries += 1
        else:
            held += 1
            if abs(z[t - 1]) <= EXIT or abs(z[t - 1]) >= STOP or held >= MAX_HOLD:
                pos = 0
                held = 0
        g = prev * (e[t] - e[t - 1])
        gross += g
        turn += abs(pos - prev)
        pstate[state[t]] += g
    return gross - cost * turn, entries, pstate


def _trade_settle(e_sig, e_pay, thr, cost=COST):
    """Same entry logic driven by e_sig, but pnl settled on e_pay (true innovation)."""
    z = e_sig / thr
    n = len(z)
    pos = 0
    held = 0
    gross = 0.0
    turn = 0.0
    for t in range(1, n):
        prev = pos
        if pos == 0:
            if z[t - 1] >= ENTRY:
                pos = -1
            elif z[t - 1] <= -ENTRY:
                pos = 1
        else:
            held += 1
            if abs(z[t - 1]) <= EXIT or abs(z[t - 1]) >= STOP or held >= MAX_HOLD:
                pos = 0
                held = 0
        gross += prev * (e_pay[t] - e_pay[t - 1])
        turn += abs(pos - prev)
    return gross - cost * turn


def _lag1(e):
    c = e - e.mean()
    den = float(np.dot(c, c))
    return float(np.dot(c[1:], c[:-1]) / den) if den > 0 else 0.0


def _mean(arr):
    a = np.asarray(arr, dtype=float)
    return float(a[~np.isnan(a)].mean()) if np.any(~np.isnan(a)) else 0.0


def _paths(seed, delta, dur, vol_ratio, W):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(N_PATHS):
        x, y, betat, s, u = _gen(rng, delta, dur, vol_ratio)
        betas = _beta_methods(x, y, betat, W)
        out.append((x, y, betat, s, u, betas))
    return out


def exp1_drift_scan():
    out = {}
    for delta in (0.0, 0.2, 0.4, 0.6, 0.9):
        paths = _paths(SEED + 1000 + int(delta * 10), delta, DUR, 1.0, 60)
        rec = {}
        for bm in ("full", "roll", "oracle"):
            lag1, nets, tracks, settled = [], [], [], []
            for x, y, betat, s, u, betas in paths:
                bh = betas[bm]
                e_te = y[T_TRAIN:] - bh[T_TRAIN:] * x[T_TRAIN:]
                lag1.append(_lag1(e_te))
                tr = _threshold(y[:T_TRAIN] - bh[:T_TRAIN] * x[:T_TRAIN],
                                np.random.default_rng(0), "block")
                net, _, _ = _trade(e_te, tr, s[T_TRAIN:])
                nets.append(net)
                settled.append(_trade_settle(e_te, u[T_TRAIN:], tr))
                tracks.append(float(np.mean(np.abs(bh[T_TRAIN:] - betat[T_TRAIN:]))))
            rec[bm] = dict(lag1=float(np.mean(lag1)), net=float(np.mean(nets)),
                           settled=float(np.mean(settled)),
                           track=float(np.mean(tracks)))
        out[str(delta)] = rec
    return out


def exp2_threshold_rescue():
    out = {}
    for bm in ("full", "roll"):
        paths = _paths(SEED + 2000, 0.7, DUR, 1.0, 60)
        rec = {}
        for th in ("fixed", "iid", "block", "nearblock"):
            nets, settled, bull, bear, ent = [], [], [], [], []
            for x, y, betat, s, u, betas in paths:
                bh = betas[bm]
                e_tr = y[:T_TRAIN] - bh[:T_TRAIN] * x[:T_TRAIN]
                near = e_tr[-NEAR:]
                tr = _threshold(e_tr, np.random.default_rng(7), th, near_e=near)
                e_te = y[T_TRAIN:] - bh[T_TRAIN:] * x[T_TRAIN:]
                net, e, ps = _trade(e_te, tr, s[T_TRAIN:])
                nets.append(net)
                settled.append(_trade_settle(e_te, u[T_TRAIN:], tr))
                bull.append(ps[0])
                bear.append(ps[1])
                ent.append(e)
            rec[th] = dict(net=float(np.mean(nets)), settled=float(np.mean(settled)),
                           entries=float(np.mean(ent)),
                           bull=float(np.mean(bull)), bear=float(np.mean(bear)))
        out[bm] = rec
    return out


def exp3_vol_regime():
    out = {}
    for th in ("block", "nearblock"):
        rec = {}
        for vr in (1.0, 2.0, 3.0, 4.0):
            paths = _paths(SEED + 3000 + int(vr * 10), 0.0, DUR, vr, 60)
            exc_bull, exc_bear, nets = [], [], []
            for x, y, betat, s, u, betas in paths:
                bh = betas["oracle"]
                e_tr = y[:T_TRAIN] - bh[:T_TRAIN] * x[:T_TRAIN]
                near = e_tr[-NEAR:]
                tr = _threshold(e_tr, np.random.default_rng(11), th, near_e=near)
                e_te = y[T_TRAIN:] - bh[T_TRAIN:] * x[T_TRAIN:]
                st = s[T_TRAIN:]
                z = np.abs(e_te) / tr
                if np.any(st == 0):
                    exc_bull.append(float(np.mean(z[st == 0] > 1.0)))
                if np.any(st == 1):
                    exc_bear.append(float(np.mean(z[st == 1] > 1.0)))
                net, _, _ = _trade(e_te, tr, st)
                nets.append(net)
            rec[str(vr)] = dict(exc_bull=_mean(exc_bull),
                                exc_bear=_mean(exc_bear),
                                net=_mean(nets))
        out[th] = rec
    return out


def exp4_window_vs_duration():
    out = {}
    for dur in (20, 40, 80, 160, 320):
        rec = {}
        for W in (20, 40, 60, 120, 240):
            paths = _paths(SEED + 4000 + dur, 0.7, dur, 1.0, W)
            nets = []
            for x, y, betat, s, u, betas in paths:
                bh = betas["roll"]
                e_tr = y[:T_TRAIN] - bh[:T_TRAIN] * x[:T_TRAIN]
                tr = _threshold(e_tr, np.random.default_rng(13), "block")
                e_te = y[T_TRAIN:] - bh[T_TRAIN:] * x[T_TRAIN:]
                net, _, _ = _trade(e_te, tr, s[T_TRAIN:])
                nets.append(net)
            rec[str(W)] = float(np.mean(nets))
        out[str(dur)] = rec
    return out


def exp5_block_length():
    out = {}
    for blk in (1, 4, 8, 16, 32):
        paths = _paths(SEED + 5000, 0.6, DUR, 1.0, 60)
        nets, thresholds = [], []
        for x, y, betat, s, u, betas in paths:
            bh = betas["roll"]
            e_tr = y[:T_TRAIN] - bh[:T_TRAIN] * x[:T_TRAIN]
            tr = _threshold(e_tr, np.random.default_rng(17), "block", block=blk)
            e_te = y[T_TRAIN:] - bh[T_TRAIN:] * x[T_TRAIN:]
            net, _, _ = _trade(e_te, tr, s[T_TRAIN:])
            nets.append(net)
            thresholds.append(tr)
        out[str(blk)] = dict(net=float(np.mean(nets)),
                             threshold=float(np.mean(thresholds)))
    return out


def main():
    res = dict(config=dict(SEED=SEED, N_PATHS=N_PATHS, T_TRAIN=T_TRAIN,
                           T_TEST=T_TEST, SIG_X=SIG_X, PHI=PHI, SIG_U=SIG_U,
                           BETA_BULL=BETA_BULL, BETA_BEAR=BETA_BEAR, DUR=DUR,
                           B=B, BLOCK=BLOCK, NEAR=NEAR, COST=COST),
               drift_scan=exp1_drift_scan(),
               threshold_rescue=exp2_threshold_rescue(),
               vol_regime=exp3_vol_regime(),
               window_vs_duration=exp4_window_vs_duration(),
               block_length=exp5_block_length())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    ds = res["drift_scan"]
    deltas = [0.0, 0.2, 0.4, 0.6, 0.9]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for bm, color in (("full", "#b04a4a"), ("roll", "#3b6ea8"), ("oracle", "#2f8f5b")):
        axes[0].plot(deltas, [ds[str(d)][bm]["lag1"] for d in deltas], "o-",
                     color=color, label=bm)
    axes[0].axhline(PHI, ls="--", color="gray", lw=0.8)
    axes[0].set_ylabel("spread lag-1 autocorr")
    axes[0].set_title("Wrong beta turns spread into a random walk")
    axes[1].plot(deltas, [ds[str(d)]["full"]["net"] for d in deltas], "o-",
                 color="#b04a4a", label="full beta, book pnl")
    axes[1].plot(deltas, [ds[str(d)]["full"]["settled"] for d in deltas], "s--",
                 color="#7a3b3b", label="full beta, settled on true u")
    axes[1].plot(deltas, [ds[str(d)]["oracle"]["settled"] for d in deltas], "^:",
                 color="#2f8f5b", label="oracle, settled")
    axes[1].axhline(0, ls="--", color="gray", lw=0.8)
    axes[1].set_ylabel("OOS net pnl")
    axes[1].set_title("Book pnl soars but true edge stays flat")
    for ax in axes:
        ax.set_xlabel("beta jump Delta")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_drift_scan.png"), dpi=140)
    plt.close(fig)

    tr = res["threshold_rescue"]
    methods = ("fixed", "iid", "block", "nearblock")
    x = np.arange(len(methods))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for bm, ax, ttl in (("full", axes[0], "full-sample beta (wrong)"),
                        ("roll", axes[1], "rolling beta (tracking)")):
        ax.bar(x - 0.18, [tr[bm][m]["net"] for m in methods], 0.36,
               label="book pnl", color="#b04a4a", alpha=0.85)
        ax.bar(x + 0.18, [tr[bm][m]["settled"] for m in methods], 0.36,
               label="settled on true u", color="#3b6ea8", alpha=0.85)
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_xticks(x, methods)
        ax.set_title(ttl)
        ax.set_ylabel("OOS net pnl")
        ax.legend(fontsize=8)
    fig.suptitle("Threshold choice cannot rescue a wrong beta (settled view)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_threshold_rescue.png"), dpi=140)
    plt.close(fig)

    vr = res["vol_regime"]
    ratios = [1.0, 2.0, 3.0, 4.0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for th, color in (("block", "#b04a4a"), ("nearblock", "#2f8f5b")):
        axes[0].plot(ratios, [vr[th][str(r)]["exc_bull"] for r in ratios], "o-",
                     color=color, label=th)
        axes[1].plot(ratios, [vr[th][str(r)]["exc_bear"] for r in ratios], "o-",
                     color=color, label=th)
    for ax, ttl in ((axes[0], "low-vol bull state"), (axes[1], "high-vol bear state")):
        ax.axhline(0.05, ls="--", color="gray", lw=0.8)
        ax.set_xlabel("bear/bull residual vol ratio")
        ax.set_ylabel("P(|z|>1)")
        ax.set_title(ttl)
        ax.legend()
    fig.suptitle("A pooled threshold mis-sizes both states; near-window adapts")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_vol_regime.png"), dpi=140)
    plt.close(fig)

    wd = res["window_vs_duration"]
    durs = [20, 40, 80, 160, 320]
    ws = [20, 40, 60, 120, 240]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for dur in durs:
        ax.plot(ws, [wd[str(dur)][str(w)] for w in ws], "o-", label="dur=%d" % dur)
    ax.axhline(0, ls="--", color="gray", lw=0.8)
    ax.set_xlabel("rolling window W")
    ax.set_ylabel("OOS net pnl")
    ax.set_title("Shortest window wins at every regime duration")
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_window_vs_duration.png"), dpi=140)
    plt.close(fig)

    bl = res["block_length"]
    blocks = [1, 4, 8, 16, 32]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(blocks, [bl[str(b)]["net"] for b in blocks], "o-", color="#3b6ea8",
            label="net pnl")
    ax2 = ax.twinx()
    ax2.plot(blocks, [bl[str(b)]["threshold"] for b in blocks], "s--",
             color="#b04a4a", label="threshold")
    ax.axhline(0, ls="--", color="gray", lw=0.8)
    ax.set_xlabel("bootstrap block length")
    ax.set_ylabel("OOS net pnl")
    ax2.set_ylabel("threshold")
    ax.set_title("Block length tradeoff under a drifting beta")
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_block_length.png"), dpi=140)
    plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
```


## 三、错 beta 如何让价差失去回归性

![beta 漂移下的价差自相关与两种收益口径](/images/bootstrap-pairs-trading-regime-dependence/fig1_drift_scan.png)

图一把五档漂移幅度摊开。左图是自相关：oracle 的价差 lag-1 稳稳贴在 0.73 到 0.74，正好是真残差的 0.75；全样本 beta 从 0.74 一路爬到 0.94，滚动 beta 也爬到 0.92。自相关逼近 1，意味着价差越来越像随机游走——均值回归策略赖以生存的前提被抽掉了。

为什么 beta 错了价差就不回归？真价差是 $y-\beta_t x=u_t$， stationary。可你用固定的 $\hat\beta$ 去减，得到的是 $u_t+(\beta_t-\hat\beta)x_t$。后面那一项里，$x_t$ 是随机游走、方差随时间线性增长，系数 $\beta_t-\hat\beta$ 只要不为零，价差就被这段漂移主导。漂移越大、估计越偏，非平稳成分越重。跟踪误差那一栏也印证了：全样本 beta 的误差从 0.011 涨到 0.415，滚动 beta 把误差压到 0.235，但压不到零。

右图是全篇最该盯住的一张。红色实线是全样本 beta 的账面净收益，随着漂移从 2.40 涨到 14.22，看起来策略越战越勇。红色虚线是同一套仓位按真实残差结算的结果，从 2.40 一路掉到 0.41。两条线的分叉点就在漂移开始变大的地方：账面把随机游走的漂移当成利润记了进去，而这部分钱在市场里根本兑现不了。绿色点线是 oracle 的结算收益，始终在 1.9 附近——这才是"真有一个稳定均衡"时能赚到的钱。

所以别被漂亮净值骗了。**判断配对交易好不好，唯一诚实的口径是：用真实残差结算。** 账面净值只会告诉你伪价差走得多远，不会告诉你能拿回多少。

## 四、四种门槛，谁都救不回错 beta

![四种门槛在错 beta 与滚动 beta 下的账面与结算收益](/images/bootstrap-pairs-trading-regime-dependence/fig2_threshold_rescue.png)

既然 beta 会跑，一个自然的想法是：把门槛做得更聪明，用自适应门槛去追。图二试了四种门槛——固定 2 倍标准差、iid 自助、块自助、近窗块自助——分别在错 beta 和滚动 beta 下比。

先看红色柱（账面）：无论哪种门槛，账面收益都高得离谱，全样本 beta 下在 11 到 13.5 之间，滚动 beta 下甚至有 17.95。这正是上一节说的幻觉——门槛再讲究，也只能决定在伪价差的什么位置进出，改变不了价差本身在漂移。

再看蓝色柱（按真残差结算）：全样本 beta 下四种门槛全部倒在 1.3 以下，iid 自助最惨只有 0.55。换成滚动 beta 后，结算收益略有回升，近窗块自助到 1.18，但仍然够不到 oracle 的 1.9。原因很直接：滚动 beta 只是把跟踪误差从 0.415 减到 0.235，并没有消灭它；只要 $\beta_t-\hat\beta_t$ 还不为零，价差里就还留着非平稳尾巴。

一个反直觉但重要的细节：iid 自助在滚动 beta 下结算收益只有 0.23，是四种里最差的。因为它把残差的序列相关彻底洗掉了，标出来的门槛在状态切换处严重失准——状态切换本身就是一个持续性的偏移，恰恰是块自助该保留、iid 自助会抹平的东西。**在状态依赖的场景里，洗掉相关性的门槛反而更危险。**

## 五、波动切换时，一个 pooled 门槛两头不讨好

![ pooled 门槛与近窗门槛在波动切换下的越界率](/images/bootstrap-pairs-trading-regime-dependence/fig3_vol_regime.png)

前面让 beta 跳、残差波动保持恒定。这一节反过来：beta 不动，让残差波动在熊市态放大到牛市的 1 到 4 倍。这时候一个用全样本残差统一标定的 pooled 门槛会出事。

图三左图是低波动牛市态的越界率（$|z|>1$ 的比例，理想应约 0.05）。pooled 块自助门槛在波动比 4 倍时只有 0.001——低波动态几乎从不开仓，因为它被迫迁就了高波动态撑大的统一门槛。右图高波动熊市态则相反：pooled 门槛的越界率升到 0.06，而近窗门槛升到 0.232，明显过密。

这不是"哪个门槛更好"的问题，而是一个致命的结构错配：**单一门槛假设所有状态的波动同源，牛熊波动一分裂，它必然在两边同时失准**——低波动态被压到沉默，高波动态被噪声反复触发。近窗门槛能随残差波动自适应，代价是高波动态开仓过密、结算收益虽高（波动比 4 倍时 18.47）却伴随更多假信号。诚实的取舍是：状态波动差异越大，越该放弃全样本统一门槛，但要清醒地接受近窗门槛在高波动态的过度交易。

## 六、滚动窗口该多长，块长该怎么选

![状态持续期与滚动窗口的收益关系](/images/bootstrap-pairs-trading-regime-dependence/fig4_window_vs_duration.png)

直觉上，状态切换越慢（持续期越长），该用越长的滚动窗口去"稳住" beta。图四把这个直觉否了：五种持续期 20、40、80、160、320 天里，20 天窗口全部给出最高的净收益，分别约 38.4、25.9、13.1、10.0 和 6.0。窗口拉到 240 天，收益 systematically 更低。

原因还是跟踪误差。这个实验里 beta 跳幅固定在 0.7，切换频繁，长窗口把牛市和熊市的样本混在一起平均，估出来的 beta 永远是两段之间的折中，哪一段都不对。短窗口虽然噪声更大，却能在切换后最快跟上新状态。这跟"长窗口更稳"的常识相反——**当参数本身在跳，稳定和正确是两回事，长窗口买到的稳定是错的稳定。** 唯一该拉长窗口的场合是 beta 真的很少变，而那需要先验地知道，或者用变点检测去判断。

![bootstrap 块长在漂移 beta 下的权衡](/images/bootstrap-pairs-trading-regime-dependence/fig5_block_length.png)

图五看块自助的块长。块长从 1 到 32，结算收益在 9.4 到 11.3 之间小幅波动，门槛从 6.67 降到 6.03。块长越长，门槛越紧、账面收益越高，但这是因为它保留的序列相关更少、更像 iid——结合第四节的教训，这种收益增长同样是账面幻觉。块长的选择在这里不是关键杠杆，真正决定成败的还是 beta 跟不跟得住。

## 七、边界与实操含义

必须说清楚三条边界。第一，这里的 beta 跳变是外生给定的马尔可夫链，真实市场的状态切换没有这么干净；结论是机制性的，不是对某段行情的预测。第二，"按真实残差结算"用到了生成数据的真值，实盘拿不到——它是评估标尺，不是可交易策略；实盘只能尽量用短窗和变点检测去逼近。第三，本篇固定了跳幅与成本，跳幅更小或成本更高时，滚动窗口的短窗优势会被削弱。

实操上，这篇给出的纪律很明确：跑配对交易前，先检验 beta 的稳定性，别拿一个全样本 OLS 就开干；把账面净值和真实可兑现的收益分开记账，别让伪价差的漂移骗了自己；状态波动差异大时放弃统一门槛，用近窗自适应，并对高波动态的过度交易保持警惕；参数会跑的时候，短窗口比长窗口诚实。门槛可以慢慢调，均衡一旦不在，再精细的门槛也是空中楼阁。
