---
title: "分层采样与拉丁超立方做蒙特卡洛定价：把样本均匀铺进每一层为什么能把方差降一个数量级，又在维度一高、分层数一多就白忙活"
description: "蒙特卡洛定价的误差来自样本在概率空间里的扎堆与空洞。分层采样先把一维概率轴切成等概率层、每层强制放一个样本，平滑积分的均方根误差从朴素抽样的 0.1224 降到 0.0233，收敛斜率从 -0.49 提到 -0.80；拉丁超立方把这个思想搬到多维，让每一维的边际都严格分层。但实验给出三条边界：维度从 1 升到 32，LHS 相对朴素抽样的标准差缩减比从 16.3 倍塌到 1.72 倍；样本固定 4096 时分层数从 1 加到 4096 误差降到 0.00053，再往上分到 8192 层纯属白忙活，因为空层拿不到样本；16 维算术亚式期权上 LHS 只拿到约 2 倍方差缩减，参考价 6.0596。转机在高维的有效维度：64 维亚式期权若按时间增量顺序分层，估计标准差 0.0770，改用主成分或布朗桥排序后降到 0.0145，快 5.3 倍——第一主成分独占了 81.1% 的协方差。附完整代码与五张实测图。"
publishDate: '2026-12-17T19:40:00Z'
tags:
  - 量化
  - 蒙特卡洛
  - 方差缩减
  - 拉丁超立方
language: zh
difficulty: advanced
image: /images/stratified-sampling-option/fig1_convergence.png
---

蒙特卡洛的误差有个很直观的画像：把 N 个点撒进概率空间，它们不会乖乖均匀铺开，总会这里挤三五个、那里空一大片。定价一个期权就是把 payoff 在这些点上的平均值当成期望，哪儿的样本多、哪儿的样本少，直接变成价格的偏差。方差缩减的第一性原理因此很简单——既然随机抽样做不到均匀，那就人为把它弄均匀。分层采样与拉丁超立方（LHS）是这条思路最朴素也最常用的两支：前者管一维，后者管多维的每一条边际。

## 一维分层：强制每层一个点

一维的情形最容易讲清。把标准均匀的累积概率轴切成长度相等的 M 层，在第 k 层里只从这一层的区间取一个随机数，再经正态分位数函数变换成标准正态样本。这样做的好处是每个层都被代表到，不再出现整段概率区间一个样本都没有的情况。若取层数等于样本数，就是每层恰好一个点，均匀性被推到极致。

本文用一个有解析真值的平滑积分来量这件事：E[exp(0.7Z)]，Z 标准正态，真值等于 exp(0.245) 约 1.27762。朴素抽样与分层各重复 160 轮，比较均值估计的均方根误差。朴素抽样的误差从 N=64 的 0.1224 掉到 N=2048 的 0.0233，经验斜率 -0.49，正是中心极限定理承诺的 -1/2。分层抽样的误差从 0.0248 掉到 0.00151，斜率 -0.80。

![实验一：平滑积分的误差收敛](/images/stratified-sampling-option/fig1_convergence.png)

第一张图是双对数坐标下的收敛曲线。两条参考虚线分别是 -1/2 和 -1 的斜率。分层的曲线整体压在朴素抽样下方一个数量级左右，斜率也明显更陡。这里要诚实说明：教科书常说一维分层对平滑函数能达到接近 -3/2 的收敛率，但本例经过正态分位数变换后，被积函数在尾部急遽变陡，实测只有 -0.80。这正是实务里的常态——分层在主体区域效果拔群，尾部那点残余误差却顽固地不肯按理论速度消失。究其原因，分位数变换把均匀的层映射成正态样本时，靠近零和一的层被拉伸得很宽，落入极端尾部的那个点可以离主体很远，exp 型的 payoff 又恰好在那里放大贡献。想要进一步压低这部分误差，得配合对偶变量或重要性采样，而不是继续加深分层。这也提醒我们，收敛率是一个渐近概念，样本数只有几百到几千的实务区间里，实测斜率本就该打折扣看待。

## 拉丁超立方：把分层搬到每一维

多维问题不能只分一层。拉丁超立方的做法是：d 个维度，每一维都把概率轴切成 N 层，各维独立地做一次 0 到 N-1 的随机置换，第 j 个点在第 i 维取第 πᵢ(j) 层内的一个随机数。这样任何一条边际上看，N 个点严格一层一个；但联合分布上，点的排列是随机的。它保留了一维分层的边际均匀性，代价是计算量只和 N 乘 d 成正比，而不是分层的 N 的 d 次方。

问题是边际均匀不等于联合均匀。用一个乘积型的平滑函数 E[exp(c·mean(Z))] 做扫描，令 c 随维度按 sqrt(d) 放大，使真值恒为 exp(0.245)，这样每个维度的问题难度相当，可单独观察维度的效应。

![实验二：维度升高时 LHS 的优势衰减](/images/stratified-sampling-option/fig2_dimension.png)

第二张图画的是朴素抽样标准差与 LHS 标准差之比。一维时 LHS 快 16.3 倍，这是分层最甜的场景。维度升到 2 只剩 3.1 倍，4 维约 2.0 倍，之后在 8 到 16 维之间甚至出现 2.2 和 2.5 倍的轻微反弹——这是乘积函数在中等维度下边际分层仍能捕捉部分方差的结果，不是 bug。到 32 维，缩减比回落到 1.72 倍。趋势很清楚：LHS 保证的是每一维的边际均匀，可当方差被摊到几十个维度上，单维分层的那点结构化信息的占比越来越小。

## 分层数不是越多越好

一个常见的误操作是把层数设得远大于样本数，以为分得越细越均匀。做个受控实验：样本固定 4096，层数从 1 一路加到 16384，观察同一个平滑积分的误差。层数等于 1 就是朴素抽样，误差 0.0164。

![实验三：分层数超过样本数后的饱和](/images/stratified-sampling-option/fig3_strata_count.png)

第三张图里，误差随层数单调下降：8 层时 0.0079，256 层时 0.0021，到 4096 层（每层恰好一个样本）降到 0.00053，这是本设置下的最优。再往上设到 8192 和 16384 层，误差没有继续下降，反而在 0.00046 到 0.00068 之间原地徘徊。原因很实在：有效层数被样本数卡死在 4096，多出来的层根本分不到样本，等于没有。分层的记账开销却按请求的层数增长。分层数的天花板是样本数，这条线画在图上，过了线就是白忙活。

## 真实期权上的收益：有限但稳定

解析积分毕竟理想化。换成一个没有闭式解的品种：16 个观测日的算术亚式看涨期权，标的初值 100、行权价 100、无风险利率 5%、波动率 20%、期限一年。用 52 万条置乱 Sobol 路径先算出一个高精度参考价 6.0596，再比较朴素抽样与 LHS 在不同样本数下相对这个参考价的定价误差。

![实验四：算术亚式期权的定价误差](/images/stratified-sampling-option/fig4_asian.png)

第四张图显示，LHS 在全部五档样本数上都赢过朴素抽样，方差缩减比在 1.71 到 2.46 倍之间，平均约 2.1 倍。这个数字比一维积分的十几倍寒碜得多，但与维度扫描的结论一致：十几维的期权，边际分层能拿到的结构化信息就值这么多。值得强调的是基准的选取——用一个独立的、确定性的准蒙特卡洛参考价当裁判，而不是拿某一次 LHS 的输出当真值，否则误差比较会自说自话。

## 有效维度：高维也能救回来

高维并非绝路。亚式期权依赖的是整条布朗路径，但路径的协方差矩阵高度集中：越早的时间点方差贡献越大，前几个主成分就占了绝大部分。如果把独立正态先按时间增量排序（自然序），LHS 分层打在方差均匀散布的坐标上，效果平平；若改用协方差矩阵的特征向量排序，也就是布朗桥或主成分排序，最大的方差被压到头几个坐标，LHS 的分层正好打在刀刃上。

![实验五：坐标排序决定 LHS 在高维是否有效](/images/stratified-sampling-option/fig5_ordering.png)

第五张图做一个 64 维的亚式期权，样本固定 2048。自然序下价格估计量的标准差是 0.07698，换成主成分排序后降到 0.01453，快了 5.3 倍。最大特征值独占 81.1% 的方差，前三个合计 93.3%——这就是排序能起作用的根源。同一批随机数、同一个 payoff，只因为坐标的排列方式不同，效率差出五倍。这也给出一条实用规则：在高维问题上用 LHS 之前，先看一下协方差的谱分布；如果方差高度集中，花点代价做主成分或布朗桥排序，比盲目加大样本划算得多。

分层采样与拉丁超立方的价值边界，到这里就清楚了。它们用极低的代价把样本铺得更均匀，在一维和低维能换来十几倍的方差缩减，代价随维度线性增长而非指数增长；但它们优化的是边际均匀性，维度一高、方差一分散，收益就衰减到两倍上下，层数设过头也只会空转。真正决定成败的往往不是采样方案本身，而是有没有意识到有效维度的存在——把方差集中到少数坐标上，再让分层去对准它们，这才是高维定价里最值钱的一步。

```python
# -*- coding: utf-8 -*-
"""Stratified sampling and Latin hypercube sampling for Monte Carlo option pricing.

Five deterministic experiments:
  1) smooth integral error convergence: plain MC vs stratified (rate -1/2 vs ~-1);
  2) dimension sweep: LHS variance-reduction ratio decays as dimension grows;
  3) strata-count sweep: error saturates once layers exceed samples (wasted work);
  4) arithmetic Asian option: MC vs LHS vs scrambled Sobol against a QMC reference;
  5) effective dimension: PCA/Brownian-bridge ordering makes LHS effective in high d.

Only numpy + scipy are used. All seeds are fixed; no wall-clock fields.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import cholesky, eigh
from scipy.stats import norm, qmc

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "stratified-sampling-option")
os.makedirs(_OUT, exist_ok=True)
SEED = 20261217


def strat_u1(rng, n, m):
    """n uniforms stratified over m layers (effective layers capped at n)."""
    m = min(m, n)
    idx = np.arange(n) % m
    u = (idx + rng.random(n)) / m
    rng.shuffle(u)
    return u


def lhs_u(rng, n, d):
    u = np.empty((n, d), dtype=float)
    for j in range(d):
        perm = rng.permutation(n)
        u[:, j] = (perm + rng.random(n)) / n
    return u


def rmse(x, truth):
    return float(np.sqrt(np.mean((np.asarray(x) - truth) ** 2)))


def exp1_convergence():
    a = 0.7
    truth = float(np.exp(a * a / 2.0))
    ns = [64, 128, 256, 512, 1024, 2048]
    reps = 160
    mc_rmse, st_rmse = [], []
    for n in ns:
        rng = np.random.default_rng(SEED + n)
        errs_mc, errs_st = [], []
        for _ in range(reps):
            z_mc = norm.ppf(rng.random(n))
            z_st = norm.ppf(strat_u1(rng, n, n))
            errs_mc.append(np.mean(np.exp(a * z_mc)) - truth)
            errs_st.append(np.mean(np.exp(a * z_st)) - truth)
        mc_rmse.append(rmse(errs_mc, 0.0))
        st_rmse.append(rmse(errs_st, 0.0))
    # empirical convergence slopes
    lx = np.log(np.asarray(ns, dtype=float))
    slope_mc = float(np.polyfit(lx, np.log(mc_rmse), 1)[0])
    slope_st = float(np.polyfit(lx, np.log(st_rmse), 1)[0])
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.loglog(ns, mc_rmse, "o-", color="#c0392b", label="Plain MC")
    ax.loglog(ns, st_rmse, "s-", color="#2166ac", label="Stratified")
    ax.loglog(ns, 0.9 / np.sqrt(np.asarray(ns)), "--", color="#c0392b", alpha=0.6,
              label="~-1/2 reference")
    ax.loglog(ns, 1.0 / np.asarray(ns), "--", color="#2166ac", alpha=0.6,
              label="~-1 reference")
    ax.set_xlabel("samples N")
    ax.set_ylabel("RMSE of mean estimator")
    ax.set_title("Experiment 1: smooth integral E[exp(0.7 Z)]")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_convergence.png"), dpi=130)
    plt.close(fig)
    return {"ns": ns, "mc_rmse": mc_rmse, "strat_rmse": st_rmse,
            "slope_mc": slope_mc, "slope_strat": slope_st, "truth": truth}


def exp2_dimension():
    ds = [1, 2, 4, 8, 16, 32]
    n = 2048
    reps = 60
    truth = float(np.exp(0.245))
    ratios, mc_sd, lhs_sd = [], [], []
    for d in ds:
        c = 0.7 * np.sqrt(d)
        rng = np.random.default_rng(SEED + 1000 + d)
        e_mc, e_lh = [], []
        for _ in range(reps):
            z_mc = rng.standard_normal((n, d))
            z_lh = norm.ppf(lhs_u(rng, n, d))
            e_mc.append(np.mean(np.exp(c * z_mc.mean(axis=1))) - truth)
            e_lh.append(np.mean(np.exp(c * z_lh.mean(axis=1))) - truth)
        s_mc, s_lh = float(np.std(e_mc)), float(np.std(e_lh))
        mc_sd.append(s_mc)
        lhs_sd.append(s_lh)
        ratios.append(s_mc / s_lh)
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.semilogx(ds, ratios, "o-", color="#1b7837", label="MC sd / LHS sd")
    ax.axhline(1.0, color="gray", ls=":", label="no gain")
    ax.set_xlabel("dimension d")
    ax.set_ylabel("variance-reduction ratio (std)")
    ax.set_title("Experiment 2: LHS advantage fades as dimension grows")
    ax.set_xticks(ds)
    ax.set_xticklabels([str(x) for x in ds])
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_dimension.png"), dpi=130)
    plt.close(fig)
    return {"ds": ds, "mc_sd": mc_sd, "lhs_sd": lhs_sd, "ratio": ratios}


def exp3_strata_count():
    n = 4096
    a = 0.7
    truth = float(np.exp(a * a / 2.0))
    ms = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
    reps = 60
    errs, eff_layers = [], []
    for m in ms:
        rng = np.random.default_rng(SEED + 2000 + int(np.log2(max(m, 1))))
        e = []
        for _ in range(reps):
            z = norm.ppf(strat_u1(rng, n, m))
            e.append(np.mean(np.exp(a * z)) - truth)
        errs.append(rmse(e, 0.0))
        eff_layers.append(min(m, n))
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.semilogx(ms, errs, "o-", color="#762a83", label="stratified RMSE")
    ax.axvline(n, color="red", ls="--", label="layers = samples")
    ax.axhline(errs[-1], color="gray", ls=":", label="saturation floor")
    ax.set_xlabel("requested layers M")
    ax.set_ylabel("RMSE (n fixed = 4096)")
    ax.set_title("Experiment 3: extra layers beyond n buy nothing")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_strata_count.png"), dpi=130)
    plt.close(fig)
    return {"ms": ms, "rmse": errs, "eff_layers": eff_layers, "n": n}


def _asian_price(z, A, s0, r, sig, T, dt_index, K):
    # z @ A.T gives Brownian path W(t_i) directly (A encodes time scaling)
    S = s0 * np.exp((r - 0.5 * sig * sig) * dt_index * T + sig * (z @ A.T))
    payoff = np.maximum(S.mean(axis=1) - K, 0.0)
    return float(np.exp(-r * T) * payoff.mean())


def exp4_asian():
    d = 16
    s0, r, sig, T, K = 100.0, 0.05, 0.2, 1.0, 100.0
    dt_index = np.arange(1, d + 1, dtype=float) / d
    C = np.minimum.outer(dt_index, dt_index)
    A = cholesky(C, lower=True)  # natural (increments) ordering
    # high-precision scrambled Sobol reference
    sobol = qmc.Sobol(d=d, scramble=True, seed=SEED)
    z_ref = norm.ppf(sobol.random_base2(19))
    S_ref = s0 * np.exp((r - 0.5 * sig * sig) * dt_index * T + sig * (z_ref @ A.T))
    ref = float(np.exp(-r * T) * np.maximum(S_ref.mean(axis=1) - K, 0.0).mean())
    ns = [256, 512, 1024, 2048, 4096]
    reps = 48
    mc_err, lh_err = [], []
    for n in ns:
        rng = np.random.default_rng(SEED + 3000 + n)
        emc, elh = [], []
        for _ in range(reps):
            z_mc = rng.standard_normal((n, d))
            z_lh = norm.ppf(lhs_u(rng, n, d))
            emc.append(_asian_price(z_mc, A, s0, r, sig, T, dt_index, K) - ref)
            elh.append(_asian_price(z_lh, A, s0, r, sig, T, dt_index, K) - ref)
        mc_err.append(rmse(emc, 0.0))
        lh_err.append(rmse(elh, 0.0))
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.loglog(ns, mc_err, "o-", color="#c0392b", label="Plain MC")
    ax.loglog(ns, lh_err, "s-", color="#2166ac", label="LHS")
    ax.set_xlabel("samples N")
    ax.set_ylabel("RMSE of Asian call price")
    ax.set_title("Experiment 4: arithmetic Asian call (d=16), ref=%.5f" % ref)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_asian.png"), dpi=130)
    plt.close(fig)
    vr = [float(a / b) for a, b in zip(mc_err, lh_err)]
    return {"ns": ns, "mc_err": mc_err, "lhs_err": lh_err, "ref": ref,
            "vr": vr, "mean_vr": float(np.mean(vr))}


def exp5_effective_dimension():
    d = 64
    s0, r, sig, T, K = 100.0, 0.05, 0.2, 1.0, 100.0
    dt_index = np.arange(1, d + 1, dtype=float) / d
    C = np.minimum.outer(dt_index, dt_index)
    A_nat = cholesky(C, lower=True)
    w, V = eigh(C)
    order = np.argsort(w)[::-1]
    V, w = V[:, order], w[order]
    A_pca = V * np.sqrt(w)[None, :]
    n = 2048
    reps = 48
    sobol = qmc.Sobol(d=d, scramble=True, seed=SEED + 77)
    z_ref = norm.ppf(sobol.random_base2(18))
    ref = float(np.exp(-r * T) * np.maximum(
        (s0 * np.exp((r - 0.5 * sig * sig) * dt_index * T + sig * (z_ref @ A_pca.T))).mean(axis=1) - K,
        0.0).mean())
    rng = np.random.default_rng(SEED + 5000)
    e_nat, e_pca = [], []
    for _ in range(reps):
        z_lh = norm.ppf(lhs_u(rng, n, d))
        p_nat = float(np.exp(-r * T) * np.maximum(
            (s0 * np.exp((r - 0.5 * sig * sig) * dt_index * T + sig * (z_lh @ A_nat.T))).mean(axis=1) - K, 0.0).mean())
        p_pca = float(np.exp(-r * T) * np.maximum(
            (s0 * np.exp((r - 0.5 * sig * sig) * dt_index * T + sig * (z_lh @ A_pca.T))).mean(axis=1) - K, 0.0).mean())
        e_nat.append(p_nat - ref)
        e_pca.append(p_pca - ref)
    sd_nat, sd_pca = float(np.std(e_nat)), float(np.std(e_pca))
    # share of top eigenvalue
    top1 = float(w[0] / w.sum())
    top3 = float(w[:3].sum() / w.sum())
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    xs = ["LHS + natural", "LHS + PCA/bridge"]
    ax.bar(xs, [sd_nat, sd_pca], color=["#c0392b", "#1b7837"], alpha=0.85)
    ax.set_ylabel("std of price estimator (n=2048, d=64)")
    ax.set_title("Experiment 5: ordering matters (top-1 eig share %.3f)" % top1)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_ordering.png"), dpi=130)
    plt.close(fig)
    return {"sd_nat": sd_nat, "sd_pca": sd_pca, "ratio": sd_nat / sd_pca,
            "top1_share": top1, "top3_share": top3, "ref": ref, "d": d, "n": n}


def main():
    r1 = exp1_convergence()
    r2 = exp2_dimension()
    r3 = exp3_strata_count()
    r4 = exp4_asian()
    r5 = exp5_effective_dimension()
    results = {"exp1": r1, "exp2": r2, "exp3": r3, "exp4": r4, "exp5": r5}
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

