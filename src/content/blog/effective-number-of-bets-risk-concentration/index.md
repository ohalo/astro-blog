---
title: "持仓 40 只，风险只押 5 注：有效下注数如何被 beta 与样本协方差改写"
description: "40 只等权持仓的权重有效数是 40，最小方差组合却只有 4.87；beta 跨度从 0 拉到 1.5，25 只等权持仓的风险有效数从 25 掉到 13.97。用样本协方差挑权重时，样本内风险有效数比真实值高 10.9%，n 增到 1000 才收敛到 0.2%；常相关收缩反而更保守。样本内偏差没有想象中致命：n=60 时样本最小方差的样本外波动 0.419，已经远低于等权的 0.905，收缩版 0.433 反而略逊。有效下注数要分开算权重和风险。"
publishDate: '2026-11-29T12:20:00Z'
tags:
  - 量化
  - 组合构建
  - 风险管理
  - 协方差估计
  - Python
language: zh
difficulty: advanced
image: "/images/effective-number-of-bets-risk-concentration/fig01_weight_vs_risk.png"
---

## 一、结论先行：数持仓没意义，数风险

组合经理最爱说「我们持有一百多只票，很分散」。这句话只有在风险贡献也均匀时才成立。有效下注数（effective number of bets，ENB）就是把这句话变成数字的指标：权重版本是 $1/\sum w_i^2$，风险版本是 $1/\sum p_i^2$，其中 $p_i=w_i(\Sigma w)_i/(w^\top\Sigma w)$ 是第 $i$ 个资产的风险贡献份额。本文用因子协方差把两者拆开算，结论有四条：

- 40 只等权资产，权重 ENB 恰好 **40**，但风险 ENB 只有 **33.75**；换成最小方差权重，权重 ENB 与风险 ENB 同时降到 **4.87**，最大单票风险份额 **35.8%**。
- 25 只等权资产，beta 全相同时风险 ENB 是 **25**；beta 跨度拉到 1.5，权重 ENB 仍是 25，风险 ENB 却掉到 **13.97**，最大风险份额从 4% 升到 **9.91%**。
- 用样本协方差挑最小方差权重，样本内看起来的风险 ENB 比真实值高 **10.9%**（n=30），n=1000 时收敛到 **0.2%**；常相关收缩版本是 11.1% 到 0.9%，在这组数据上反而更乐观、收敛更慢。收缩强度从 **0.889** 降到 **0.043**。
- 但样本内偏差并不等于样本外失败：训练样本只有 60（资产数 40）时，样本最小方差的样本外波动 **0.4192**，等权是 **0.9050**，收缩版 **0.4329**。这支因子结构足够强，样本协方差已经抓到了主要低风险方向。

![权重有效数与风险有效数](/images/effective-number-of-bets-risk-concentration/fig01_weight_vs_risk.png)

所以「有效下注数」不是给组合贴一个分散标签，而是回答两个独立问题：权重是不是摊开了，风险是不是摊开了。它们可以差好几倍，而且方向并不固定。

## 二、为什么等权也会集中

先做最小模型：25 个资产，协方差 $\Sigma=\mathrm{diag}(\sigma_i^2)+\beta\beta^\top$，每条对角线特质方差 0.6。等权 $w_i=1/N$ 时，每份风险贡献正比于 $\sigma_i^2+\bar\beta\beta_i$——低 beta 资产的贡献明显更小。beta 全相等时风险贡献退化为等份；beta 越参差，头部资产占的风险越多。

第一个实验把 beta 跨度从 0 扫到 1.5，每个资产 beta 均匀覆盖区间。权重 ENB 始终是 25，风险 ENB 从 25.0 单调降到 13.97，最大单票风险份额从 4.0% 升到 9.91%。注意这里没有任何权重倾斜，也没有任何估计误差，集中完全来自协方差结构。

这个结论对「等权指数很分散」的说法是个提醒：指数编制通常按价格或市值加权，风险贡献更像按 beta 加权。真正要问的不是买了多少只，而是剔掉共同因子后还剩几个独立赌注。

## 三、样本协方差把集中度看错了

第二个实验用 40 资产因子模型重复 80 次，训练长度从 30 扫到 1000。每次分别用样本协方差和 Ledoit-Wolf 常相关收缩矩阵求长仓最小方差权重，再比较「用估计矩阵算出来的风险 ENB」与「用真实矩阵算出来的风险 ENB」之比。

图二显示样本版从 1.1088 降到 1.0025，收缩版从 1.1112 降到 1.0086；收缩强度从 0.8885 降到 0.0427。两组都没有低于 1：用估计矩阵挑出的权重，在样本内总是看起来比真实更分散，这种乐观偏差随样本增长才慢慢消失。

![估计偏差与收缩强度](/images/effective-number-of-bets-risk-concentration/fig02_estimation_bias.png)

这里要克制住一个常见冲动：看到收缩强度大就说「收缩救了估计」。在这组因子数据上，常相关目标把不同 beta 的截面差异压平了，收缩后的权重更保守，风险 ENB 的乐观偏差反而更大。收缩不是免费的真理，它是用目标矩阵的偏差换样本噪声的方差——目标错的时候，换来的可能是另一种偏差。

## 四、四种权重方案，四种分散含义

第三个实验在已知真实协方差下比较四种 40 资产权重：等权、逆波动率、迭代风险平价、长仓最小方差。代码里风险平价用乘性更新把每个资产的风险份额推向 $1/N$，最小方差用 SLSQP 在单纯形上求解。

![策略对比](/images/effective-number-of-bets-risk-concentration/fig03_strategy_compare.png)

- 等权：权重 ENB **40.0**，风险 ENB **33.75**，真实波动 **0.8673**。名义最分散，风险仍被高 beta 资产多吃。
- 逆波动率：权重 ENB **35.96**，风险 ENB **38.47**，真实波动 **0.7576**。风险分散比等权更好，是因为它主动压低了高波动资产。
- 风险平价：权重 ENB **30.55**，风险 ENB **40.0**，风险贡献最大偏差 6.9e-18，真实波动 **0.6854**。权重明显集中，风险却真正摊平了。
- 最小方差：权重 ENB 与风险 ENB 都是 **4.87**，最大权重 35.8%，真实波动 **0.3713**。它把风险集中到少数低 beta 资产，换来了最低波动。

这一组把「分散」的歧义摊开了：风险平价牺牲权重分散换风险分散；最小方差同时牺牲两者换低波动。只看持仓个数会得出恰好相反的结论。

## 五、风险平价的偏差：样本内几乎完美，样本外有折价

第四个实验扫训练长度 60 到 2000，用样本协方差和收缩矩阵算风险平价权重，再看它们在真实协方差下的风险 ENB 与波动。

样本内算出的风险 ENB 几乎恒等于 40，这是风险平价算法的目标使然，不构成证据。用真实协方差回看，n=60 时样本版风险 ENB 是 **38.85**、收缩版 **39.30**；n=2000 时分别升到 **39.98** 和 **39.99**。波动方面 n=60 时样本版 **0.6760**、收缩版 **0.7345**，到 n=1000 收敛到 0.6835 与 0.6881，始终高于最小方差的 0.3713 量级。

![风险平价扫描](/images/effective-number-of-bets-risk-concentration/fig04_rp_scan.png)

换句话说，风险平价买到的是「风险预算均匀」，不是「风险最小」。它的样本内 ENB 有天然上限 40，样本外折价只有几个点；但把波动降下来靠的是另一套优化目标。把这两种目标混在一句话里汇报，读者会得到错误预期。

## 六、样本外波动：这次收缩没有赢

第五个实验每个训练长度重复 60 次，用 500 个独立测试日算组合波动。40 资产，训练长度 60 到 1000。

![样本外最小方差](/images/effective-number-of-bets-risk-concentration/fig05_oos_minvar.png)

n=60 时，样本最小方差的样本外波动 **0.4191**，收缩版 **0.4329**，等权 **0.9050**；n=1000 时三者是 **0.3912**、**0.3912**、**0.9174**。样本版在所有档位都不差于收缩版，差值在 n 很小时最大也只有约 1.4 个百分点的波动。原因很直白：生成数据的因子结构很强，样本协方差用 60 天就抓住了低 beta 方向，常相关收缩把这些方向抹平了一部分。

这不是「收缩没用」的普遍结论。若换成更接近真实市场的弱因子、时变协方差与厚尾新息，结论可能反转。本文只陈述这组真值已知的数据说了什么：有效 ENB 的样本内乐观偏差确实存在，但它没有大到让样本最小方差输给等权，收缩也没有在这组数据上提供额外保护。

## 七、怎么用这个指标

落地时我建议同时报三个数：权重 ENB、风险 ENB、最大风险份额。只看第一个会被「持有一百只票」糊弄；只看第二个会漏掉权重过度集中带来的容量与交易成本问题；第三个能指出是哪只票在真正扛风险。估计口径也要写清楚：用样本矩阵算出来的 ENB 是样本内的乐观值，至少要做一次滚动样本外复核。

本文所有数字来自固定种子的自包含实验，代码从因子协方差、Ledoit-Wolf 收缩、组合优化到五张图都能独立运行。想复现只需运行下方代码，结果与配图目录下的 results.json 逐项一致。

```python
# -*- coding: utf-8 -*-
"""有效下注数不是持仓个数：权重分散不等于风险分散，样本协方差还会把集中度估错。
自包含：因子协方差 + Ledoit-Wolf 收缩 + 组合优化 + 5 张真实计算图 + results.json。
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

SEED = 20261129
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "effective-number-of-bets-risk-concentration")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def equal_weights(p):
    return np.ones(p) / p


def enb_weights(w):
    """权重参与比：1 / sum(w_i^2)，等于权重平方和的倒数。"""
    return float(1.0 / np.sum(np.asarray(w) ** 2))


def risk_contrib(w, cov):
    v = float(w @ cov @ w)
    return np.asarray(w) * (cov @ w) / v


def enb_risk(w, cov):
    """风险参与比：1 / sum(风险贡献份额^2)。"""
    rc = risk_contrib(w, cov)
    return float(1.0 / np.sum(rc ** 2))


def factor_cov(beta, idio, sigma_f=1.0):
    return np.diag(idio ** 2) + sigma_f ** 2 * np.outer(beta, beta)


def shrink_cov(X):
    """Ledoit-Wolf 向常相关矩阵的解析收缩，返回 (收缩后协方差, 强度)。"""
    n, p = X.shape
    Xc = X - X.mean(axis=0)
    S = Xc.T @ Xc / n
    sd = np.sqrt(np.diag(S))
    C = S / np.outer(sd, sd)
    rbar = float((C.sum() - p) / (p * (p - 1)))
    F = rbar * np.outer(sd, sd)
    np.fill_diagonal(F, np.diag(S))
    diff = S - F
    gamma = float(np.sum(diff ** 2))
    piece = Xc[:, :, None] * Xc[:, None, :] - S[None, :, :]
    pi = float(np.mean(np.sum(piece ** 2, axis=(1, 2))) / n)
    delta = float(np.clip(pi / gamma, 0.0, 1.0)) if gamma > 0 else 1.0
    return (1 - delta) * S + delta * F, delta


def mv_weights(cov):
    """长仓最小方差权重，单纯形约束；失败时返回 None。"""
    p = len(cov)
    fun = lambda w: float(w @ cov @ w)
    jac = lambda w: 2.0 * cov @ w
    cons = [{"type": "eq", "fun": lambda w: float(w.sum() - 1),
             "jac": lambda w: np.ones(p)}]
    r = minimize(fun, np.ones(p) / p, jac=jac, bounds=[(0.0, 1.0)] * p,
                 constraints=cons, method="SLSQP",
                 options={"maxiter": 300, "ftol": 1e-11})
    if not r.success or not np.all(np.isfinite(r.x)):
        return None
    w = np.maximum(r.x, 0.0)
    return w / w.sum()


def risk_parity_weights(cov, iters=1500):
    p = len(cov)
    w = np.ones(p) / p
    for _ in range(iters):
        rc = risk_contrib(w, cov)
        w = w * (1.0 / p) / np.maximum(rc, 1e-14)
        w /= w.sum()
    return w


def make_factor_data(rng, n, p=40):
    """共同因子 + 个股特质风险；beta 决定风险参与比的异质性。"""
    beta = rng.uniform(0.2, 1.6, size=p)
    idio = rng.uniform(0.4, 0.9, size=p)
    Sigma = factor_cov(beta, idio)
    f = rng.normal(size=n)
    Z = rng.normal(size=(n, p))
    X = f[:, None] * beta[None, :] + Z * idio[None, :]
    return X, Sigma


def main():
    rng = np.random.default_rng(SEED)
    res = {}

    # 实验 1：共同因子下 beta 越参差，风险有效数比权重有效数掉得越快。
    p = 25
    equal = equal_weights(p)
    spreads = np.linspace(0.0, 1.5, 16)
    enb_w, enb_r, top_share = [], [], []
    for s in spreads:
        beta = 1.0 + s * np.linspace(-1, 1, p)
        Sigma = factor_cov(beta, np.full(p, 0.6))
        rc = risk_contrib(equal, Sigma)
        enb_w.append(enb_weights(equal))
        enb_r.append(enb_risk(equal, Sigma))
        top_share.append(float(np.max(rc)))
    res["exp1_spreads"] = [float(v) for v in spreads]
    res["exp1_enb_weights"] = enb_w
    res["exp1_enb_risk"] = enb_r
    res["exp1_top_risk_share"] = top_share
    res["exp1_enb_weight_equal"] = enb_w[0]
    res["exp1_enb_risk_uniform_beta"] = enb_r[0]
    res["exp1_enb_risk_wide_beta"] = enb_r[-1]
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax[0].plot(spreads, enb_w, "s--", color="#2c7fb8", label="weight ENB")
    ax[0].plot(spreads, enb_r, "o-", color="#c0392b", label="risk ENB")
    ax[0].set_xlabel("beta spread"); ax[0].set_ylabel("effective number")
    ax[0].set_title("Equal weights do not imply equal risk")
    ax[0].legend(fontsize=9)
    ax[1].plot(spreads, top_share, "o-", color="#c0392b")
    ax[1].set_xlabel("beta spread"); ax[1].set_ylabel("largest risk share")
    ax[1].set_title("One name can dominate the risk budget")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig01_weight_vs_risk.png"), dpi=130); plt.close()

    # 实验 2：用样本协方差挑出的权重，其风险集中度在样本内被系统性看错。
    sizes = [30, 60, 100, 200, 500, 1000]
    reps = 80
    bias = {"ratio_s": [], "ratio_lw": [], "delta": [], "fail_s": 0, "fail_lw": 0}
    for n in sizes:
        vals = {"ratio_s": [], "ratio_lw": [], "delta": []}
        for rep in range(reps):
            r = np.random.default_rng(SEED + 1000 * n + rep)
            X, Sigma = make_factor_data(r, n)
            S = X.T @ X / n
            Slw, delta = shrink_cov(X)
            for tag, cov in (("s", S), ("lw", Slw)):
                w = mv_weights(cov)
                if w is None:
                    bias["fail_" + tag] += 1
                    continue
                ratio = enb_risk(w, cov) / enb_risk(w, Sigma)
                vals["ratio_" + tag].append(ratio)
            vals["delta"].append(delta)
        for k in vals:
            bias[k].append(float(np.mean(vals[k])) if vals[k] else float("nan"))
    res["exp2_sizes"] = sizes
    res["exp2_ratio_sample"] = bias["ratio_s"]
    res["exp2_ratio_shrunk"] = bias["ratio_lw"]
    res["exp2_shrink_delta"] = bias["delta"]
    res["exp2_solver_failures"] = {"sample": bias["fail_s"], "shrunk": bias["fail_lw"]}
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax[0].plot(sizes, bias["ratio_s"], "o-", color="#c0392b", label="weights from S")
    ax[0].plot(sizes, bias["ratio_lw"], "s-", color="#2c7fb8", label="weights from shrunk S")
    ax[0].axhline(1.0, ls="--", color="#333")
    ax[0].set_xscale("log"); ax[0].set_xlabel("sample length n")
    ax[0].set_ylabel("in-sample ENB / true ENB")
    ax[0].set_title("Sample-optimal weights look safer than they are")
    ax[0].legend(fontsize=9)
    ax[1].plot(sizes, bias["delta"], "^-", color="#27ae60")
    ax[1].set_xscale("log"); ax[1].set_xlabel("sample length n")
    ax[1].set_ylabel("shrinkage intensity")
    ax[1].set_title("Constant-correlation shrinkage fades with n")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig02_estimation_bias.png"), dpi=130); plt.close()

    # 实验 3：给定真协方差，四种权重方案的权重 ENB / 风险 ENB / 真实波动。
    r = np.random.default_rng(SEED + 3000)
    X0, Sigma = make_factor_data(r, 2000)
    equal = equal_weights(len(Sigma))
    iv = 1.0 / np.sqrt(np.diag(Sigma))
    iv = iv / iv.sum()
    rp = risk_parity_weights(Sigma)
    mv = mv_weights(Sigma)
    assert mv is not None, "oracle minimum-variance solver failed"
    schemes = {"equal": equal, "inverse-vol": iv, "risk-parity": rp, "min-variance": mv}
    strat = {}
    for name, w in schemes.items():
        rc = risk_contrib(w, Sigma)
        strat[name] = {
            "enb_weights": enb_weights(w),
            "enb_risk": enb_risk(w, Sigma),
            "volatility": float(np.sqrt(w @ Sigma @ w)),
            "top_weight": float(np.max(w)),
            "top_risk_share": float(np.max(rc)),
            "rp_max_dev": float(np.max(np.abs(rc - 1.0 / len(w)))),
        }
    res["exp3_strategies"] = strat
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    names = list(strat)
    wv = [strat[k]["enb_weights"] for k in names]
    rv = [strat[k]["enb_risk"] for k in names]
    x = np.arange(len(names))
    ax[0].bar(x - 0.18, wv, width=0.36, color="#2c7fb8", label="weight ENB")
    ax[0].bar(x + 0.18, rv, width=0.36, color="#c0392b", label="risk ENB")
    ax[0].set_xticks(x); ax[0].set_xticklabels(names, rotation=15)
    ax[0].set_ylabel("effective number"); ax[0].legend(fontsize=9)
    ax[0].set_title("Where diversification actually lands")
    ax[1].bar(x, [strat[k]["volatility"] for k in names], color="#7f8c8d")
    ax[1].set_xticks(x); ax[1].set_xticklabels(names, rotation=15)
    ax[1].set_ylabel("true portfolio volatility")
    ax[1].set_title("Fewer effective bets can still lower risk")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig03_strategy_compare.png"), dpi=130); plt.close()

    # 实验 4：风险平价的重心随样本量漂移；权重看似均匀，风险份额却不均。
    train_sizes = [60, 120, 250, 500, 1000, 2000]
    rp_scan = []
    for n in train_sizes:
        r = np.random.default_rng(SEED + 4000 + n)
        X, Sigma = make_factor_data(r, n)
        S = X.T @ X / n
        Slw, _ = shrink_cov(X)
        w_s = risk_parity_weights(S)
        w_l = risk_parity_weights(Slw)
        rp_scan.append({
            "n": n,
            "true_enb_s": enb_risk(w_s, Sigma),
            "true_enb_lw": enb_risk(w_l, Sigma),
            "est_enb_s": enb_risk(w_s, S),
            "est_enb_lw": enb_risk(w_l, Slw),
            "vol_s": float(np.sqrt(w_s @ Sigma @ w_s)),
            "vol_lw": float(np.sqrt(w_l @ Sigma @ w_l)),
        })
    res["exp4_rp_scan"] = rp_scan
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ns = [v["n"] for v in rp_scan]
    ax[0].plot(ns, [v["est_enb_s"] for v in rp_scan], "o--", color="#c0392b", label="in-sample S")
    ax[0].plot(ns, [v["true_enb_s"] for v in rp_scan], "o-", color="#c0392b", label="true, weights from S")
    ax[0].plot(ns, [v["true_enb_lw"] for v in rp_scan], "s-", color="#2c7fb8", label="true, weights from LW")
    ax[0].set_xscale("log"); ax[0].set_xlabel("training length n")
    ax[0].set_ylabel("risk ENB"); ax[0].legend(fontsize=8)
    ax[0].set_title("In-sample risk ENB is optimistic")
    ax[1].plot(ns, [v["vol_s"] for v in rp_scan], "o-", color="#c0392b", label="weights from S")
    ax[1].plot(ns, [v["vol_lw"] for v in rp_scan], "s-", color="#2c7fb8", label="weights from LW")
    ax[1].plot(ns, [strat["equal"]["volatility"]] * len(ns), "--", color="#7f8c8d", label="equal weight oracle")
    ax[1].set_xscale("log"); ax[1].set_xlabel("training length n")
    ax[1].set_ylabel("realized true volatility"); ax[1].legend(fontsize=8)
    ax[1].set_title("Risk parity sits between equal and min-variance")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig04_rp_scan.png"), dpi=130); plt.close()

    # 实验 5：样本最小方差在 n 接近 p 时大失血，收缩版把损失压住。
    sizes = [60, 100, 200, 500, 1000]
    reps = 60
    oos = {n: {"equal": [], "mv_s": [], "mv_lw": [], "fail": 0} for n in sizes}
    for n in sizes:
        for rep in range(reps):
            r = np.random.default_rng(SEED + 7000 * n + rep)
            Xtr, Sigma = make_factor_data(r, n)
            Xte = r.normal(size=(500, len(Sigma))) @ np.linalg.cholesky(Sigma).T
            S = Xtr.T @ Xtr / n
            Slw, _ = shrink_cov(Xtr)
            equal_vol = float(np.sqrt(np.mean((Xte @ equal) ** 2)))
            oos[n]["equal"].append(equal_vol)
            for tag, cov in (("mv_s", S), ("mv_lw", Slw)):
                w = mv_weights(cov)
                if w is None:
                    oos[n]["fail"] += 1
                    continue
                oos[n][tag].append(float(np.sqrt(np.mean((Xte @ w) ** 2))))
    series = {}
    for n in sizes:
        series[str(n)] = {k: float(np.mean(v)) for k, v in oos[n].items() if isinstance(v, list)}
        series[str(n)]["n"] = n
    res["exp5_oos_vol"] = series
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.plot(sizes, [series[str(n)]["equal"] for n in sizes], "s--", color="#7f8c8d", label="equal weight")
    ax.plot(sizes, [series[str(n)]["mv_s"] for n in sizes], "o-", color="#c0392b", label="min-var from S")
    ax.plot(sizes, [series[str(n)]["mv_lw"] for n in sizes], "^-", color="#2c7fb8", label="min-var from LW")
    ax.set_xscale("log"); ax.set_xlabel("training length n (p=40)")
    ax.set_ylabel("out-of-sample volatility")
    ax.set_title("Min-variance already cuts risk at n=60; shrinkage adds little here")
    ax.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig05_oos_minvar.png"), dpi=130); plt.close()

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(res, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
```

