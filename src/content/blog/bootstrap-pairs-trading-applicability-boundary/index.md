---
title: "Bootstrap 做配对交易的适用边界：看似通用的方法在哪一层先失效"
description: "120 条已知真值的协整路径，只改变残差均值回归速度 φ：固定 2σ 门槛的结算净收益从 φ=0.5 的 +7.66 一路掉到 φ=0.99 的 +0.30，Bootstrap 门槛同期从 +1.18 掉到 +0.27；φ=0 时两者都亏。真正的边界不在 iid 还是块自助，而在半衰期是否短于持有期——φ=0.99 半衰期 69 天，持有期从 2 天真到 32 天仍是小正数。块长度 1 到 32 的门槛完全重合，因为最大偏离统计量的 95 分位由训练窗内那一次最大越界决定，两种重抽样都把它照搬。五张真实计算图与自包含代码。"
publishDate: '2026-12-17T12:10:00Z'
tags:
  - 量化
  - 配对交易
  - Bootstrap
  - 适用边界
  - 受控实验
language: zh
difficulty: advanced
image: "/images/bootstrap-pairs-trading-applicability-boundary/fig1_persistence.png"
---

## 一、结论先行

本站先前分别测过配对交易 Bootstrap 的[小样本门槛](/blog/bootstrap-pairs-trading-small-sample/)、[厚尾](/blog/bootstrap-pairs-trading-heavy-tail/)、[成本敏感性](/blog/bootstrap-pairs-trading-cost-sensitivity/)和[牛熊状态依赖](/blog/bootstrap-pairs-trading-regime-dependence/)。这篇问一个更靠前的问题：**在所有这些细节之前，这套方法本身在哪一层就不成立了？**

答案是：不在重抽样方式，而在价差还回不回归。用 120 条已知真值的协整路径，固定价差的平稳方差、只改自回归系数 $\varphi$，得到三件事：

- **存在一条清晰的收益峰。** 固定 2σ 门槛的结算净收益在 $\varphi=0.7$（半衰期 1.94 天）达到 +8.08，向两侧衰减：$\varphi=0.3$ 是 +4.86，$\varphi=0.95$ 只剩 +2.36，$\varphi=0.99$ 是 +0.30；$\varphi=0$ 的纯噪声反而亏 −0.61。
- **Bootstrap 门槛全程保守。** 同期 iid / 块自助门槛的收益只有 +1.90、+1.19、+0.27——门槛定得高，开仓次数少一个数量级（$\varphi=0.7$ 时 1.5 次对固定门槛的 7.9 次），把大部分均值回归让掉了。
- **块长度在这里不起作用。** 块长 1、2、4、8、16、32 算出的门槛与收益逐位相同。这不是 bug，是统计量的性质：入场门槛取训练窗最大绝对偏离的 95 分位，这个数由那一次最大越界主导，iid 与块自助都把同一个极值照搬进重抽样样本。

一句话：**Bootstrap 配对交易的适用边界不是"该用 iid 还是块"，而是"价差半衰期是否短于你的持有期"。半衰期一旦长过持有期，门槛怎么算都救不回来。**

## 二、实验怎么搭的

受控实验的灵魂是真值已知。两条序列这样生成：$x_t$ 是标准差 1 的随机游走；真价差 $u_t$ 是 AR(1)，$u_t=\varphi u_{t-1}+\sigma_u\sqrt{1-\varphi^2}\varepsilon_t$，因此无论 $\varphi$ 怎么变，它的平稳方差恒为 $\sigma_u^2=0.8^2$，门槛尺度可比。可观测量是 $y_t=\beta x_t+u_t$，$\beta=1.3$ 固定。训练 240 天、测试 240 天。

关键在于**唯一变化的量是均值回归速度**。$\varphi$ 从 0 扫到 0.99，半衰期从 0 天涨到 69 天，而价差的静态尺度一动不动。这样任何收益变化都只能归因于"回归得快不快"，不是幅度或噪声变了。

流程完全模拟真实操作：训练窗上用 OLS 估 $\hat\beta$，构造拟合价差 $e=y-\hat\beta x$，再用三种方式定入场门槛——固定 $2\hat\sigma$、iid 自助、块自助（块长 8）；测试窗上按 $e$ 发信号开平仓，最后**用真残差 $u$ 结算**。这一步是诚实 accounting 的核心：估值错了、或者价差根本不回归，都不能靠账面数字制造利润。

为什么坚持用真残差结算，而不是价差本身的涨跌？因为交易者手里拿的 $e$ 是被估值误差污染过的信号，按它记账会出现"看起来赚了、实际没赚"的幻觉：估值误差 $\hat\beta-\beta$ 会在测试窗里随着 $x$ 的游走不断漂移，把一段本不回归的价差包装成回归。真正能兑现的盈亏只能是真残差的变化量 $u_t-u_{t-1}$——它剔除了公共因子的漂移，只剩下配对交易赖以存在的那部分均值回归。所有方法的收益都放在这同一把尺子上比，才不会因为估值好坏而混淆结论。

自助门槛的实现也刻意做到同源：三种门槛共用同一批预生成的路径、同一套交易规则（入场 1 倍门槛、回归到 0.2 倍或触及 2.5 倍止损、最多持有 10 天、单边成本 1 个基点）。唯一的区别就是门槛怎么从训练窗算出来。这样任何收益差异都只能归因于门槛本身，不会被交易规则或随机数污染。

## 三、收益峰与崩塌：半衰期是那道闸

![均值回归速度与结算净收益](/images/bootstrap-pairs-trading-applicability-boundary/fig1_persistence.png)

图一是最重要的一张。固定门槛的收益曲线是一个倒 U：从 $\varphi=0$ 的 −0.61 爬到 $\varphi=0.7$ 的 +8.08，再滑到 $\varphi=0.99$ 的 +0.30。为什么两端都差？

左端 $\varphi$ 太小，价差几乎是白噪声，没有可预测的方向，交易只贡献成本——$\varphi=0$ 时开仓 9.9 次、净收益为负，就是证据。右端 $\varphi$ 逼近 1，价差成了近似随机游走，半衰期 69 天，远长于 10 天的最大持有期，回归还没发生就到了止损或时间上限。

Bootstrap 门槛的曲线形状相同但整体低一大截。原因在图二。

## 四、门槛到底在量什么

![三种门槛与真实越界尺度](/images/bootstrap-pairs-trading-applicability-boundary/fig2_threshold_scale.png)

固定门槛稳定在约 2σ，iid / 块自助门槛在 3σ 附近，测试窗里真价差的实际最大偏离只有约 2.4σ。也就是说自助门槛把入场线画在了历史极值之外，开仓机会被大幅压缩。随着 $\varphi$ 升高，三条线一起下移——因为高持续性样本的极值本来就小——但自助门槛始终高于真实最大偏离。

这里没有谁对谁错：自助门槛在控制"误把正常波动当信号"，代价是漏掉大部分真实回归。$\varphi$ 高时它把开仓次数从 13.7 次压到 7 次，看似更稳健，可结算收益一样掉到 +0.27——省下的交易并没有变成利润。同时 beta 估计误差从 $\varphi=0.5$ 的 0.009 涨到 $\varphi=0.99$ 的 0.037，高持续性下协整回归本身也变松，但这只是帮凶，不是主犯。

## 五、持有期必须匹配半衰期

![持有期扫描](/images/bootstrap-pairs-trading-applicability-boundary/fig3_holding.png)

把 $\varphi=0.99$（半衰期 69 天）的持有期从 2 天一路放宽到 32 天，块自助门槛的结算收益从 −0.089 单调爬到 +0.510。方向对了，但量级仍然小得可怜：就算给到 32 天，也不到半衰期的一半，利润远不如 $\varphi=0.7$ 时 10 天持有期的 +1.9。

这组对照把边界钉死了：不是门槛松紧的问题，是时间尺度不匹配。价差要走 69 天才回一半，你最多拿 32 天，数学上就不该指望吃到完整回归。延长持有期能改善符号，却无法把一个慢回归过程变成快回归过程。

## 六、两层失效归因

![两层失效：先是可交换性，再是信号本身](/images/bootstrap-pairs-trading-applicability-boundary/fig4_two_layers.png)

把收益拆成四个口径：估值 beta 或真 beta，各配 iid 或块门槛。结果里有个反直觉的细节——在 $\varphi=0.7$ 到 0.99 的每一档，**估值 beta 的收益都比真 beta 略高**（$\varphi=0.97$ 时 0.861 对 0.782）。原因是估值误差在测试窗里制造了一点额外的均值回归假象，恰好被交易规则吃到了，但这不是可依赖的优势，只是噪声的一次实现。

更重要的是四条线在每档都成对重合。所谓"iid 自助在序列相关下会失效、必须换块自助"的教科书警告，在这个最大偏离统计量上没有出现——因为门槛由极值主导，两种重抽样给出的极值分布几乎一样。真正让四条线一起塌向零的，是 $\varphi$ 本身逼近 1、均值回归信号消失。这是第一层与第二层的分界：**可交换性问题在别的统计量上（如均值的标准误）会咬人，在这里不是；信号不存在才是通用方法的硬边界。**

## 七、块长度的诚实结论

![块长度扫描](/images/bootstrap-pairs-trading-applicability-boundary/fig5_block_length.png)

$\varphi=0.9$ 下把块长从 1 扫到 32，门槛与收益完全不动。块长 1 等价于 iid，块长 32 已经超过价差的相关长度，两者没有区别。这一节故意保留这个"什么都没发生"的结果：如果强行调出一个块长的最优值，那才是凑数。它进一步印证第四、六节的判断——在这套入场规则里，重抽样的内部结构不是变量，半衰期才是。

## 八、边界与实操含义

三条可直接落地的结论。第一，先估价差的半衰期，再决定要不要做：半衰期显著长于你的持有期上限，任何门槛都救不了，这一条应该写进选股前的筛子。第二，固定 2σ 门槛在这组实验里收益远高于自助门槛，因为它开仓更勤、吃到了更多回归；但它没有极值保护，厚尾下会翻车，两者是收益与稳健的取舍，不是优劣。第三，别在块长度上过度优化——至少对最大偏离型门槛，它是个伪旋钮。

边界要讲清楚：实验用的是平稳 AR(1) 价差，$\varphi<1$。真实市场里协整关系可能断裂（单位根）、beta 会跳、冲击是厚尾的，这些本站已有专文分别处理。本篇的适用范围是"平稳但回归快慢未知"这一格——而恰恰是这一格，决定了配对交易这套方法值不值得上。

```python
"""Pairs-trading bootstrap thresholds: where does the seemingly universal method break?

Controlled experiment with a KNOWN ground truth. Two cointegrated series:
  x_t = random walk;  u_t = AR(1) residual with coefficient phi and stationary
  variance sigma_u^2 (innovation scaled by sqrt(1-phi^2));  y_t = beta*x_t + u_t.
Only phi changes: the stationary variance is held fixed, so the threshold scale
is comparable and the single thing that varies is the mean-reversion speed.

We estimate beta on train, calibrate the entry threshold from the fitted spread
by three resamplers (fixed 2-sigma, iid bootstrap, block bootstrap), trade on
test, and SETTLE profit on the TRUE residual u (honest accounting: a wrong beta
or a non-reverting spread cannot manufacture profit). Five experiments map two
failure layers: (1) iid bootstrap breaks at exchangeability when phi is large;
(2) every method breaks when the half-life exceeds the trading horizon.

All numbers come from this script. Results -> public/images/<slug>/results.json.
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "bootstrap-pairs-trading-applicability-boundary"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261217
N_PATHS = 120
T_TRAIN = 240
T_TEST = 240
SIG_X = 1.0
SIG_U = 0.8
BETA = 1.3
B = 199
BLOCK = 8
ENTRY, EXIT, STOP = 1.0, 0.2, 2.5
MAX_HOLD = 10
COST = 0.01


def _paths(seed, phi, n=N_PATHS):
    """Pre-generate price paths once so every method consumes the same data."""
    rng = np.random.default_rng(seed)
    T = T_TRAIN + T_TEST
    paths = []
    innov = SIG_U * np.sqrt(max(1.0 - phi ** 2, 0.0))
    for _ in range(n):
        x = np.cumsum(rng.normal(0, SIG_X, T))
        u = np.empty(T)
        u[0] = rng.normal(0, SIG_U)
        e = rng.normal(0, 1, T)
        for t in range(1, T):
            u[t] = phi * u[t - 1] + innov * e[t]
        y = BETA * x + u
        bh = float(np.dot(x[:T_TRAIN], y[:T_TRAIN]) / np.dot(x[:T_TRAIN], x[:T_TRAIN]))
        e_tr = y[:T_TRAIN] - bh * x[:T_TRAIN]
        e_te = y[T_TRAIN:] - bh * x[T_TRAIN:]
        paths.append(dict(x=x, y=y, u=u, bh=bh, e_tr=e_tr, e_te=e_te))
    return paths


def _threshold(e_tr, method, rng, block=BLOCK, seed=0):
    """Calibrate entry threshold from the fitted spread on the training window."""
    n = len(e_tr)
    if method == "fixed":
        return 2.0 * float(np.std(e_tr))
    r = np.random.default_rng(seed)
    if method == "iid":
        idx = r.integers(0, n, (B, n))
        return float(np.percentile(np.max(np.abs(e_tr[idx]), axis=1), 95))
    # block bootstrap: draw block starts, tile offsets, resample N blocks
    nb = int(np.ceil(n / block))
    starts = r.integers(0, n, (B, nb))
    off = np.arange(block)
    bidx = (starts[:, :, None] + off[None, None, :]) % n      # (B, nb, block)
    pool = e_tr[bidx].reshape(B, -1)[:, :n]                   # (B, n)
    return float(np.percentile(np.max(np.abs(pool), axis=1), 95))


def _trade(sig, pay, thr, max_hold=MAX_HOLD):
    """Enter on |sig|>thr, exit near zero / at stop / at horizon; settle on pay."""
    z = sig / thr
    m = len(z)
    pos = 0
    held = 0
    gross = 0.0
    turn = 0.0
    entries = 0
    for t in range(1, m):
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
            if abs(z[t - 1]) <= EXIT or abs(z[t - 1]) >= STOP or held >= max_hold:
                pos = 0
                held = 0
        gross += prev * (pay[t] - pay[t - 1])
        turn += abs(pos - prev)
    return gross - COST * turn, entries


def _mean(a):
    v = np.asarray(a, dtype=float)
    v = v[~np.isnan(v)]
    return float(v.mean()) if v.size else 0.0


def _lag1(e):
    c = e - e.mean()
    d = float(np.dot(c, c))
    return float(np.dot(c[1:], c[:-1]) / d) if d > 0 else 0.0


def _halflife(phi):
    if phi <= 0:
        return 0.0
    if phi >= 1:
        return float("inf")
    return float(-np.log(2) / np.log(phi))


def exp1_persistence_sweep():
    """Main boundary: settled PnL vs mean-reversion speed for each threshold."""
    out = {}
    for phi in (0.0, 0.3, 0.5, 0.7, 0.85, 0.95, 0.99):
        paths = _paths(SEED + 1000, phi)
        rec = {"halflife": _halflife(phi), "lag1": _mean([_lag1(p["e_te"]) for p in paths])}
        for method in ("fixed", "iid", "block"):
            pnl, ent = [], []
            for p in paths:
                thr = _threshold(p["e_tr"], method, None)
                g, n = _trade(p["e_te"], p["u"][T_TRAIN:], thr)
                pnl.append(g)
                ent.append(n)
            rec[method] = dict(pnl=_mean(pnl), entries=_mean(ent))
        hl = _halflife(phi)
        rec["halflife"] = hl if np.isfinite(hl) else -1.0
        out[str(phi)] = rec
    return out


def exp2_threshold_scale():
    """How far each resampler's threshold drifts from the true excursion scale."""
    out = {}
    for phi in (0.0, 0.5, 0.85, 0.95, 0.99):
        paths = _paths(SEED + 2000, phi)
        ratios = {m: [] for m in ("fixed", "iid", "block")}
        realized = []
        beta_err = []
        for p in paths:
            u_te = p["u"][T_TRAIN:]
            realized.append(float(np.max(np.abs(u_te))))
            beta_err.append(abs(p["bh"] - BETA))
            for m in ratios:
                ratios[m].append(_threshold(p["e_tr"], m, None) / SIG_U)
        row = {m: _mean(v) for m, v in ratios.items()}
        row["realized_max_over_sigma"] = _mean(realized)
        row["beta_abs_err"] = _mean(beta_err)
        out[str(phi)] = row
    return out


def exp3_holding_horizon():
    """Does a longer holding period rescue a slow-reverting spread?"""
    out = {}
    for phi in (0.85, 0.95, 0.99):
        paths = _paths(SEED + 3000, phi)
        rec = {}
        for H in (2, 4, 8, 16, 32):
            pnl = []
            for p in paths:
                thr = _threshold(p["e_tr"], "block", None)
                g, _ = _trade(p["e_te"], p["u"][T_TRAIN:], thr, max_hold=H)
                pnl.append(g)
            rec[str(H)] = _mean(pnl)
        rec["halflife"] = _halflife(phi)
        out[str(phi)] = rec
    return out


def exp4_two_layers():
    """Attribute the failure to beta error vs resampling vs absent signal."""
    out = {}
    for phi in (0.7, 0.9, 0.97, 0.99):
        paths = _paths(SEED + 4000, phi)
        rec = {}
        for beta_kind in ("est", "oracle"):
            for method in ("iid", "block"):
                pnl = []
                for p in paths:
                    if beta_kind == "est":
                        sig = p["e_te"]
                    else:
                        sig = p["u"][T_TRAIN:]          # oracle beta => true spread
                    thr = _threshold(p["e_tr"], method, None)
                    g, _ = _trade(sig, p["u"][T_TRAIN:], thr)
                    pnl.append(g)
                rec[f"{beta_kind}_{method}"] = _mean(pnl)
        out[str(phi)] = rec
    return out


def exp5_block_length():
    """How much blocking does persistence require? block=1 collapses to iid."""
    out = {}
    phi = 0.9
    paths = _paths(SEED + 5000, phi)
    for blk in (1, 2, 4, 8, 16, 32):
        pnl, thr = [], []
        for p in paths:
            th = _threshold(p["e_tr"], "block", None, block=blk)
            g, _ = _trade(p["e_te"], p["u"][T_TRAIN:], th)
            pnl.append(g)
            thr.append(th / SIG_U)
        out[str(blk)] = dict(pnl=_mean(pnl), threshold=_mean(thr))
    return out


def main():
    res = dict(
        config=dict(SEED=SEED, N_PATHS=N_PATHS, T_TRAIN=T_TRAIN, T_TEST=T_TEST,
                    SIG_X=SIG_X, SIG_U=SIG_U, BETA=BETA, B=B, BLOCK=BLOCK,
                    ENTRY=ENTRY, EXIT=EXIT, STOP=STOP, MAX_HOLD=MAX_HOLD,
                    COST=COST),
        persistence=exp1_persistence_sweep(),
        threshold_scale=exp2_threshold_scale(),
        holding_horizon=exp3_holding_horizon(),
        two_layers=exp4_two_layers(),
        block_length=exp5_block_length(),
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    pe = res["persistence"]
    phis = [0.0, 0.3, 0.5, 0.7, 0.85, 0.95, 0.99]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for m, c in (("fixed", "#888888"), ("iid", "#b04a4a"), ("block", "#2f8f5b")):
        ax.plot(phis, [pe[str(p)][m]["pnl"] for p in phis], "o-", color=c, label=m)
    ax.axhline(0, ls="--", color="black", lw=1)
    ax.set_xlabel("residual persistence phi  (half-life grows ->)")
    ax.set_ylabel("settled net PnL over test window")
    ax.set_title("Bootstrap stays conservative; all methods fade as phi -> 1")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_persistence.png"), dpi=140)
    plt.close(fig)

    ts = res["threshold_scale"]
    ps = [0.0, 0.5, 0.85, 0.95, 0.99]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for m, c in (("fixed", "#888888"), ("iid", "#b04a4a"), ("block", "#2f8f5b")):
        ax.plot(ps, [ts[str(p)][m] for p in ps], "o-", color=c, label=m + " threshold")
    ax.plot(ps, [ts[str(p)]["realized_max_over_sigma"] for p in ps], "s--",
            color="#3b6ea8", label="realized max|u| / sigma")
    ax.set_xlabel("residual persistence phi")
    ax.set_ylabel("threshold / sigma_u")
    ax.set_title("Bootstrap threshold sits above realized excursions at every phi")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_threshold_scale.png"), dpi=140)
    plt.close(fig)

    hh = res["holding_horizon"]
    Hs = [2, 4, 8, 16, 32]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for phi, c in ((0.85, "#2f8f5b"), (0.95, "#3b6ea8"), (0.99, "#b04a4a")):
        ax.plot(Hs, [hh[str(phi)][str(H)] for H in Hs], "o-", color=c,
                label="phi=%.2f (hl=%.1f)" % (phi, hh[str(phi)]["halflife"]))
    ax.axhline(0, ls="--", color="black", lw=1)
    ax.set_xlabel("max holding period (days)")
    ax.set_ylabel("settled net PnL (block threshold)")
    ax.set_title("A longer hold lifts phi=0.99 slightly, never back to fast-reversion PnL")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_holding.png"), dpi=140)
    plt.close(fig)

    tl = res["two_layers"]
    phis4 = [0.7, 0.9, 0.97, 0.99]
    keys = [("est_iid", "#b04a4a", "est beta + iid"),
            ("est_block", "#e08a3c", "est beta + block"),
            ("oracle_iid", "#7b5ea7", "oracle beta + iid"),
            ("oracle_block", "#2f8f5b", "oracle beta + block")]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for k, c, lab in keys:
        ax.plot(phis4, [tl[str(p)][k] for p in phis4], "o-", color=c, label=lab)
    ax.axhline(0, ls="--", color="black", lw=1)
    ax.set_xlabel("residual persistence phi")
    ax.set_ylabel("settled net PnL")
    ax.set_title("iid ≈ block at every phi; the collapse comes from the signal")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_two_layers.png"), dpi=140)
    plt.close(fig)

    bl = res["block_length"]
    blks = [1, 2, 4, 8, 16, 32]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(blks, [bl[str(b)]["pnl"] for b in blks], "o-", color="#2f8f5b",
            label="settled PnL")
    ax.axhline(0, ls="--", color="black", lw=1)
    ax2 = ax.twinx()
    ax2.plot(blks, [bl[str(b)]["threshold"] for b in blks], "s--",
             color="#b04a4a", label="threshold / sigma")
    ax.set_xlabel("block length")
    ax.set_ylabel("settled net PnL")
    ax2.set_ylabel("threshold / sigma_u")
    ax.set_title("phi=0.9: block length never moves a max-excursion threshold")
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

