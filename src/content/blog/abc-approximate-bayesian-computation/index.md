---
title: "近似贝叶斯计算 ABC：似然写不出来时，用模拟数据与摘要统计量把参数撞出来——阈值、维度灾难与回归校正"
description: "两状态波动率隐马尔可夫模型上，12 万组先验粒子配 6 个摘要统计量做拒绝式 ABC：接受分位从 0.05 收到 0.005，高波动状态标准差后验均值从 0.021922 逼近真值 0.022，均方根误差从 0.004048 降到 0.002791，但状态转移概率始终低估约 0.012 到 0.017，和网格前向算法算出的精确后验均值 0.940848 相距明显。加入两个时间打乱的无关摘要后，固定容差内的粒子占比从 0.000875 塌到 0.000058，估计误差从 0.003146 升到 0.004086；局部线性回归校正把高波动标准差误差直接砍半，却修不好转移概率的结构性偏差。本文给出完整可运行代码与五张实测图。"
publishDate: '2026-12-14T22:50:00Z'
tags:
  - 量化
  - 贝叶斯
  - 计算统计
  - Python
language: zh
difficulty: advanced
image: /images/abc-approximate-bayesian-computation/fig1_posterior.png
---

当模型能给出发光的数据生成过程，却写不出可用的似然函数时，贝叶斯推断还能做吗。近似贝叶斯计算的回答是：绕开似然，直接从先验抽参数、用模型模拟数据、比较模拟数据与真实数据的摘要统计量，只留下足够接近的粒子。这个方法实现简单，但「足够接近」四个字藏着三个真正的旋钮：接受阈值、摘要维度、以及接受后的回归校正。本文用一个真值已知的两状态波动率模型，把这三个旋钮各自拧一遍，并用网格前向算法算出的精确后验当标尺，看看 ABC 到底近在哪里、又近似在哪里。

## 一、模型、先验与精确标尺

真实数据是一段 600 天的日收益，由两状态隐马尔可夫模型生成：低波动状态标准差 0.006，高波动状态 0.022；留在低状态的概率 0.96，留在高状态的概率 0.92。 MCMC 在这里并非不能做，但一旦隐状态动力学变得非线性、或者收益分布换成没有闭式密度的形式，似然就要靠高维积分或粒子滤波估计，ABC 的价值才显现出来。为了让结果有参照物，本文刻意选了这个似然仍可用前向算法逐格计算的 Gaussian 版本：在四个参数各取九个格点的网格上跑前向递推，得到精确后验均值 0.005932、0.020977、0.959509、0.940848，对数似然最大值 1865.405。这个精确后验只用来评分，不参与 ABC 本身。

ABC 侧从四个独立均匀先验抽 12 万组粒子：低波动标准差在 0.003 到 0.012，高波动在 0.012 到 0.035，两个转移概率分别在 0.90 到 0.99、0.85 到 0.98。摘要统计量取六个：样本标准差、超额峰度、平方收益的一阶自相关、95 分位绝对值与标准差之比、超过 2.5 倍标准差的样本占比、对数平方收益的一阶自相关。每个摘要按粒子间的中位绝对偏差标准化后算归一化欧氏距离。

![图1 先验、ABC 接受粒子与精确后验的对照](/images/abc-approximate-bayesian-computation/fig1_posterior.png)

## 二、接受阈值收紧，收益递减且伴随新偏差

拒绝式 ABC 的做法是保留距离最小的那一截粒子。接受分位设为 0.05、0.02、0.01、0.005 时，接受数分别是 6000、2400、1200、600，对应的距离门槛是 0.533、0.446、0.393、0.348。高波动状态标准差的接受均值从 0.021922 依次移到 0.021635、0.021494、0.021372，确实向真值 0.022 靠拢；但偏差的绝对值从 0.000078 涨到 0.000628，均方根误差从 0.004048 降到 0.002791。误差下降主要来自粒子数减少后方差的重新分配，而点估计并不是单调变准——阈值收得太紧，剩下的粒子少，抽样噪声反而把均值拉偏。

![图2 接受分位对偏差与均方根误差的影响](/images/abc-approximate-bayesian-computation/fig2_epsilon_tradeoff.png)

更值得警惕的是转移概率。低状态留存概率的接受均值从 0.936638 降到 0.933131，真值 0.96，精确后验均值 0.959509；高状态留存概率从 0.907769 降到 0.902693，真值 0.92，精确后验却有 0.940848。六个摘要把波动幅度刻画得不错，却没有充分携带状态持续性的信息，于是 ABC 后验在转移概率上系统性地偏向先验均值一侧。这不是把阈值再压低就能修好的问题——摘要里没有的信息，接受再多的粒子也变不出来。

```python
# -*- coding: utf-8 -*-
"""ABC for a two-state volatility HMM: rejection threshold, summary curse, regression adjustment.

Outputs five PNG figures and results.json under public/images/abc-approximate-bayesian-computation/.
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "abc-approximate-bayesian-computation")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.unicode_minus": False, "figure.dpi": 110})

T = 600
TRUE = np.array([0.006, 0.022, 0.96, 0.92])  # sig0, sig1, p00, p11
NAMES = ["sigma_low", "sigma_high", "p00", "p11"]
LO = np.array([0.003, 0.012, 0.90, 0.85])
HI = np.array([0.012, 0.035, 0.99, 0.98])
NPART = 120000
BATCH = 8000
EPS_LIST = [0.05, 0.02, 0.01, 0.005]


def simulate(theta, n, rng):
    """theta: (n,4) sig0 sig1 p00 p11 -> returns (n,T)."""
    s0, s1, p00, p11 = (theta[:, i][:, None] for i in range(4))
    u = rng.random((n, T))
    states = np.zeros((n, T), dtype=np.int8)
    cur = np.zeros(n, dtype=np.int8)
    for t in range(T):
        if t > 0:
            flip = u[:, t] < np.where(cur == 0, 1.0 - p00[:, 0], 1.0 - p11[:, 0])
            cur = np.where(flip, 1 - cur, cur)
        states[:, t] = cur
    scale = np.where(states == 0, s0, s1)
    return rng.standard_normal((n, T)) * scale


def summaries(R):
    sd = R.std(axis=1)
    z = R / sd[:, None]
    kurt = (z ** 4).mean(axis=1) - 3.0
    r2 = R ** 2
    r2c = r2 - r2.mean(axis=1)[:, None]
    var = (r2c ** 2).mean(axis=1)
    lr2 = np.log(r2 + 1e-12)
    lc = lr2 - lr2.mean(axis=1)[:, None]
    lvar = (lc ** 2).mean(axis=1)

    def acf(x, xc, vv, lag):
        return (xc[:, :-lag] * xc[:, lag:]).mean(axis=1) / vv

    acf1 = acf(r2, r2c, var, 1)
    acf2 = acf(r2, r2c, var, 2)
    acf5 = acf(r2, r2c, var, 5)
    lacf1 = acf(lr2, lc, lvar, 1)
    q95 = np.quantile(np.abs(R), 0.95, axis=1) / sd
    frac = (np.abs(z) > 2.5).mean(axis=1)
    # Time-permuted autocorrelations: data-order-only quantities that carry no
    # information about the volatility parameters. They act as noise dimensions.
    idx = np.random.default_rng(1234).permutation(T)
    Rp = R[:, idx]
    rp2 = Rp ** 2
    rp2c = rp2 - rp2.mean(axis=1)[:, None]
    rpvar = (rp2c ** 2).mean(axis=1)
    lrp = np.log(rp2 + 1e-12)
    lrpc = lrp - lrp.mean(axis=1)[:, None]
    lrpvar = (lrpc ** 2).mean(axis=1)
    perm1 = acf(rp2, rp2c, rpvar, 1)
    perm2 = acf(rp2, rp2c, rpvar, 2)
    perm5 = acf(rp2, rp2c, rpvar, 5)
    perml1 = acf(lrp, lrpc, lrpvar, 1)
    return np.column_stack([sd, kurt, acf1, acf2, acf5, q95, frac, lacf1,
                            perm1, perm2, perm5, perml1])


def exact_reference(r_obs):
    """Grid forward algorithm: exact likelihood on a 9^4 grid, used to grade ABC."""
    grid_axes = [np.linspace(LO[i], HI[i], 9) for i in range(4)]
    G = np.array(np.meshgrid(*grid_axes, indexing="ij")).reshape(4, -1).T
    s0, s1, p00, p11 = (G[:, i][:, None] for i in range(4))
    ll = np.zeros(len(G))
    alpha = np.full((len(G), 2), 0.5)
    norm_c = 1.0 / np.sqrt(2 * np.pi)
    for t in range(T):
        x = r_obs[t]
        l0 = norm_c / s0 * np.exp(-0.5 * (x / s0) ** 2)
        l1 = norm_c / s1 * np.exp(-0.5 * (x / s1) ** 2)
        pred0 = alpha[:, 0] * p00[:, 0] + alpha[:, 1] * (1.0 - p11[:, 0])
        pred1 = alpha[:, 0] * (1.0 - p00[:, 0]) + alpha[:, 1] * p11[:, 0]
        w0, w1 = pred0 * l0[:, 0], pred1 * l1[:, 0]
        zz = w0 + w1
        ll += np.log(zz)
        alpha = np.column_stack([w0 / zz, w1 / zz])
    w = np.exp(ll - ll.max())
    w /= w.sum()
    mean = (w[:, None] * G).sum(axis=0)

    def qtile(col, q):
        order = np.argsort(G[:, col])
        cum = np.cumsum(w[order])
        return float(np.interp(q, cum, G[order, col]))

    ci = np.array([[qtile(k, 0.05), qtile(k, 0.95)] for k in range(4)])
    return mean, ci, float(ll.max())


def dist_for(S, obs, scale, idx):
    return np.sqrt(np.mean(((S[:, idx] - obs[idx]) / scale[idx]) ** 2, axis=1))


def abc_stats(theta, dist, eps):
    thr = float(np.quantile(dist, eps))
    sel = dist <= thr
    th = theta[sel]
    mean = th.mean(axis=0)
    bias = mean - TRUE
    rmse = np.sqrt(((th - TRUE) ** 2).mean(axis=0))
    lo = np.quantile(th, 0.05, axis=0)
    hi = np.quantile(th, 0.95, axis=0)
    cov = ((TRUE >= lo) & (TRUE <= hi)).astype(float)
    return {"threshold": thr, "n": int(sel.sum()), "mean": mean, "bias": bias,
            "rmse": rmse, "cov": cov, "width": hi - lo,
            "sel": sel, "theta": th, "dist": dist[sel]}


def run():
    res = {}
    files = []
    obs_r = simulate(TRUE[None, :], 1, np.random.default_rng(2026))[0]
    Sob = summaries(obs_r[None, :])[0]
    ref_mean, ref_ci, ref_ll = exact_reference(obs_r)
    res["ref_loglik"] = round(ref_ll, 6)
    for k, n in enumerate(NAMES):
        res[f"ref_mean_{n}"] = round(float(ref_mean[k]), 6)
        res[f"ref_ci_{n}"] = [round(float(v), 6) for v in ref_ci[k]]
    res["obs_summaries"] = [round(float(v), 6) for v in Sob]

    rng = np.random.default_rng(20261214)
    TH = np.empty((NPART, 4))
    S = np.empty((NPART, 12))
    for st in range(0, NPART, BATCH):
        th = LO[None, :] + rng.random((BATCH, 4)) * (HI - LO)[None, :]
        R = simulate(th, BATCH, rng)
        TH[st:st + BATCH] = th
        S[st:st + BATCH] = summaries(R)
    scale = 1.4826 * np.median(np.abs(S - np.median(S, axis=0)), axis=0)
    scale = np.where(scale > 1e-10, scale, S.std(axis=0))
    res["summary_scales"] = [round(float(v), 6) for v in scale]

    clean6 = [0, 1, 2, 5, 6, 7]
    d6 = dist_for(S, Sob, scale, clean6)

    # --- figure 1: prior / accepted / exact posterior for sigma_high ---
    stats = {e: abc_stats(TH, d6, e) for e in EPS_LIST}
    for e, s in stats.items():
        tag = str(e).replace("0.", "p")
        for k, n in enumerate(NAMES):
            res[f"eps{e}_mean_{n}"] = round(float(s["mean"][k]), 6)
            res[f"eps{e}_bias_{n}"] = round(float(s["bias"][k]), 6)
            res[f"eps{e}_rmse_{n}"] = round(float(s["rmse"][k]), 6)
            res[f"eps{e}_cov_{n}"] = float(s["cov"][k])
            res[f"eps{e}_width_{n}"] = round(float(s["width"][k]), 6)
        res[f"eps{e}_n"] = s["n"]
        res[f"eps{e}_thr"] = round(s["threshold"], 6)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.hist(TH[:, 1], bins=60, density=True, histtype="step", color="0.5", label="prior")
    ax.hist(stats[0.05]["theta"][:, 1], bins=60, density=True, alpha=0.35, color="#2166ac", label="ABC eps=0.05")
    ax.hist(stats[0.01]["theta"][:, 1], bins=60, density=True, histtype="step", lw=2, color="#c0392b", label="ABC eps=0.01")
    ax.axvline(TRUE[1], color="black", ls="--", label="true sigma_high")
    ax.axvline(ref_mean[1], color="#2e8b57", ls=":", lw=2, label="exact posterior mean")
    ax.set_xlabel("sigma_high (day vol of high state)")
    ax.set_ylabel("Density")
    ax.set_title("ABC acceptance concentrates as threshold shrinks")
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(OUT, "fig1_posterior.png")
    fig.savefig(p)
    plt.close(fig)
    files.append(p)

    # --- figure 2: epsilon tradeoff, bias and rmse ---
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, metric, title in ((axes[0], "bias", "Bias vs true"), (axes[1], "rmse", "RMSE vs true")):
        for k, (col, name) in enumerate(((1, "sigma_high"), (3, "p11"))):
            ax.plot(EPS_LIST, [abs(stats[e][metric][k]) for e in EPS_LIST],
                    marker="o", label=name, color=["#c0392b", "#2166ac"][k])
        ax.set_xlabel("Acceptance quantile eps")
        ax.set_ylabel("Absolute " + metric)
        ax.set_title(title)
        ax.set_xscale("log")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    p = os.path.join(OUT, "fig2_epsilon_tradeoff.png")
    fig.savefig(p)
    plt.close(fig)
    files.append(p)

    # --- figure 3: summary dimension curse (informative + noise dims) ---
    sets = {
        "2 clean": [0, 1],
        "4 clean": [0, 1, 2, 5],
        "6 clean": clean6,
        "8 (+2 noise)": clean6 + [8, 9],
        "10 (+4 noise)": clean6 + [8, 9, 10, 11],
    }
    dim_res = {}
    for label, idx in sets.items():
        d = dist_for(S, Sob, scale, idx)
        s = abc_stats(TH, d, 0.01)
        small = float(np.mean(d < 0.25))  # fixed absolute tolerance
        dim_res[label] = {"n": s["n"], "thr": s["threshold"],
                          "rmse_s1": float(s["rmse"][1]), "frac025": small,
                          "bias_s1": float(s["bias"][1])}
        res[f"dim_{label}_rmse_s1"] = round(s["rmse"][1], 6)
        res[f"dim_{label}_frac025"] = round(small, 6)
        res[f"dim_{label}_thr"] = round(s["threshold"], 6)
        res[f"dim_{label}_bias_s1"] = round(s["bias"][1], 6)
    labels = list(sets)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))
    axes[0].bar(labels, [dim_res[k]["frac025"] for k in labels], color="#2166ac")
    axes[0].set_ylabel("Fraction within fixed tolerance 0.25")
    axes[0].set_title("Acceptance collapses with noisy summaries")
    axes[1].bar(labels, [dim_res[k]["rmse_s1"] for k in labels], color="#c0392b")
    axes[1].set_ylabel("RMSE of sigma_high at eps=0.01")
    axes[1].set_title("Estimates degrade when noise dims dominate")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=20)
    fig.tight_layout()
    p = os.path.join(OUT, "fig3_dimension_curse.png")
    fig.savefig(p)
    plt.close(fig)
    files.append(p)

    # --- figure 4: regression adjustment ---
    base = stats[0.02]
    th = base["theta"]
    dd = base["dist"]
    obs6 = Sob[clean6]
    Delta = (S[base["sel"]][:, clean6] - obs6) / scale[clean6]
    wts = np.exp(-0.5 * (dd / base["threshold"]) ** 2)
    X = np.column_stack([np.ones(len(th)), Delta])
    W = np.sqrt(wts)[:, None]
    beta, *_ = np.linalg.lstsq(X * W, th * W, rcond=None)
    adj = th - Delta @ beta[1:]
    rmse_pre = np.sqrt(((th - TRUE) ** 2).mean(axis=0))
    rmse_post = np.sqrt(((adj - TRUE) ** 2).mean(axis=0))
    res["regadj_rmse_before"] = [round(float(v), 6) for v in rmse_pre]
    res["regadj_rmse_after"] = [round(float(v), 6) for v in rmse_post]
    res["regadj_bias_before"] = [round(float(v), 6) for v in (th.mean(axis=0) - TRUE)]
    res["regadj_bias_after"] = [round(float(v), 6) for v in (adj.mean(axis=0) - TRUE)]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].hist(th[:, 1], bins=50, density=True, alpha=0.6, color="#c0392b", label="raw accepted")
    axes[0].hist(adj[:, 1], bins=50, density=True, histtype="step", lw=2, color="#2166ac", label="regression adjusted")
    axes[0].axvline(TRUE[1], color="black", ls="--", label="true")
    axes[0].set_xlabel("sigma_high")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Distribution of accepted particles")
    axes[1].bar(np.arange(4) - 0.18, rmse_pre, width=0.36, color="#c0392b", label="before")
    axes[1].bar(np.arange(4) + 0.18, rmse_post, width=0.36, color="#2166ac", label="after")
    axes[1].set_xticks(np.arange(4))
    axes[1].set_xticklabels(NAMES, rotation=20, fontsize=8)
    axes[1].set_ylabel("RMSE")
    axes[1].set_title("Local linear adjustment")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(OUT, "fig4_regression_adjustment.png")
    fig.savefig(p)
    plt.close(fig)
    files.append(p)

    # --- figure 5: interval coverage vs epsilon ---
    covmat = np.array([[stats[e]["cov"][k] for e in EPS_LIST] for k in range(4)])
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for k, name in enumerate(NAMES):
        ax.plot(EPS_LIST, covmat[k], marker="o", label=name)
    ax.axhline(0.9, color="0.4", ls="--", label="nominal 90%")
    ax.set_xscale("log")
    ax.set_xlabel("Acceptance quantile eps")
    ax.set_ylabel("Coverage of true parameter")
    ax.set_title("ABC central 90% intervals: coverage by threshold")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = os.path.join(OUT, "fig5_coverage.png")
    fig.savefig(p)
    plt.close(fig)
    files.append(p)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, sort_keys=True, indent=1)
    print(json.dumps(res, sort_keys=True))
    return res, files


if __name__ == "__main__":
    run()
```


## 三、摘要维度不是越多越好

常见的直觉是多加摘要统计量总能更接近充分统计。本文把事情反过来做了一遍：从六个有信息量的摘要出发，再加入时间被打乱后的平方收益与对数平方收益自相关。这些打乱后的量与波动参数无关，属于纯粹的干扰维度。

![图3 摘要维度增加时的接受率与估计误差](/images/abc-approximate-bayesian-computation/fig3_dimension_curse.png)

固定接受分位 0.01，再看一个绝对容差 0.25 内的粒子占比：两个干净摘要时是 0.0327，四个时 0.00365，六个时 0.000875；加入两个干扰维度后只剩 0.000058，再加到四个则一个都不剩。高波动标准差的均方根误差从六个干净摘要的 0.003146 升到八维的 0.004086、十维的 0.005477。距离是各维度平方误差的平均，维度一多，无关维度的随机波动就会主导排序，把真正有信息的粒子一起挡在门外。顺便说一句，四个干净摘要的误差 0.00285 反而略优于六个，说明即便都是有信息的摘要，重复刻画同一侧面也会稀释距离，摘要选择需要看信息增量而不是看数量。

## 四、回归校正修的是抽样误差，不是信息缺失

局部线性回归校正的思路是：在接受粒子上，把参数对「模拟摘要减真实摘要」做一次加权回归，然后把真实粒子沿回归方向推回观测点。在 0.02 接受分位、六个干净摘要的设置下，高波动标准差的均方根误差从 0.003555 降到 0.001769，几乎砍半；低波动标准差从 0.00153 降到 0.001199。这两个参数恰好是摘要刻画得比较好的对象，回归方向学得准。

![图4 局部线性回归校正前后对照](/images/abc-approximate-bayesian-computation/fig4_regression_adjustment.png)

转移概率的改善就有限得多：低状态留存概率的误差只从 0.033088 降到 0.032854，高状态从 0.036403 降到 0.034349；低状态的偏差甚至从 −0.024744 微移到 −0.024832。这与上一节的判断一致：回归校正本质上是利用接受邻域内的局部线性关系消除「模拟摘要没有精确命中观测摘要」带来的残差，它无法凭空恢复被摘要丢掉的参数信息。实操中判断校正是否有效，就看校准后参数的中心是否更靠近独立参照，而不是只看后验方差变小。

## 五、区间覆盖：真值进来了，但区间太宽

四个参数在四档阈值下的中央 90% 区间覆盖了真值，覆盖率全是 1.000。这听起来像好消息，但结合区间宽度看就未必：低状态留存概率的区间宽约 0.072，精确后验同期区间是 [0.93375, 0.97875]、宽约 0.045；高状态留存概率的 ABC 区间宽约 0.109，精确后验是 [0.915, 0.96375]、宽约 0.0488。高波动标准差的宽度则从 0.0132 收到 0.0089，已经接近精确后验的 0.002875 之外还有距离。换句话说，ABC 对波动幅度给出了可用但不算锐利的区间，对转移概率则是「区间安全、中心偏移」——如果你要的是状态持续性的点估计，摘要设计比调参重要得多。

![图5 不同接受分位下真值落入中央 90% 区间的比例](/images/abc-approximate-bayesian-computation/fig5_coverage.png)

另外要说明边界：本文的观测只有 600 天，精确后验本身就带有样本不确定性；高状态留存概率的精确后验均值 0.940848 高于真值 0.92，说明这段样本里高波动状态的持续性被高估了。评价 ABC 时应以精确后验为靶心，而不是以生成真值为唯一靶心——两把尺子量出的结论并不相同。

实际部署时还有一个预算取舍值得提前算清楚。本文为了把三个旋钮的效果分开呈现，用了 12 万组先验粒子，单次模拟 600 天、十余个摘要统计量，几分钟就能在普通笔记本上跑完；换成高维状态空间或者更长的收益序列，同样的粒子数可能需要分布式模拟。一个更省的做法是先跑少量粒子做 pilot，用摘要间的相关矩阵做降维或做半自动摘要选择，再把模拟预算集中到真正有信息增量的几个维度上。需要注意的是，pilot 阶段用到的随机样本如果又参与最终接受，阈值分布会被轻微污染，严谨的做法是把两批粒子分开。这些工程细节不会改变 ABC 的理论性质，却常常决定它在一台机器上能不能按时算出结果。

## 小结

在这段 600 天两状态波动率数据上，拒绝式 ABC 的高波动标准差估计误差随接受分位收紧从 0.004048 降到 0.002791，却修不好转移概率约 0.012 到 0.017 的低估；干扰摘要让固定容差内的粒子占比从 0.000875 掉到 0.000058，回归校正则把刻画良好的参数误差砍半、对刻画不足的参数几乎无效。这三件事指向同一个结论：ABC 的质量上限由摘要统计量决定，阈值和回归只是在这个上限之内做优化。
