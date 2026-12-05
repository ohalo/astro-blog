---
title: "两个模型都错时 AIPW 也救不回来：OR 对 PS 错偏差 0.0007、两者都错偏差 0.621；极端倾向得分下截断把 SD 从 0.327 压到 0.051"
description: "300 次共同随机数重复中，正确结果模型配错误倾向模型时，AIPW 的 ATE 偏差 −0.00068、覆盖率 96%；正确倾向模型配错误结果模型时偏差 +0.00237、覆盖率 99.7%。两个模型都错时 AIPW 偏差 +0.62105，与 IPW 的 +0.62105、OR 的 +0.62105 几乎相同。真倾向斜率升到 3.8 时极端倾向比例 44.3%，IPW 标准差 0.327、AIPW 0.227，把倾向截断到 0.05 后 AIPW 标准差 0.0509、偏差仅 +0.0049。影响函数 SE 与 bootstrap SE 分别为经验标准差的 0.944 与 0.954 倍。附完整可运行代码与五张真实计算图。"
publishDate: '2026-12-05T04:10:00Z'
tags:
  - 量化
  - 因果推断
  - 统计估计
  - Python
language: zh
difficulty: advanced
image: "/images/aipw-doubly-robust-cross-fitting/fig01_bias_four_scenarios.png"
---

## 一、结论先行：双重稳健不是双保险

AIPW（augmented inverse probability weighting）最常被记住的一句话是「两个模型只要有一个对就一致」。这句话没错，但它没说另一半：两个都错时，AIPW 不会自动比你随便挑一个模型更好。

本文用 300 次共同随机数重复，把这句话的边界量化出来：

- 结果模型正确、倾向模型错设时，AIPW 的 ATE 偏差 −0.00068、标准差 0.0393、95% 区间覆盖 96.0%；同一情形的 IPW 偏差 +0.6210、覆盖率 0%。
- 倾向模型正确、结果模型错设时，AIPW 偏差 +0.00237、覆盖 99.7%；OR 插补偏差 +0.6210。
- 两个模型都错时，AIPW 偏差 +0.62105，和 IPW 的 +0.62105、OR 的 +0.62105 几乎一字不差。双重稳健在这里退化成双重失效。
- 真倾向得分斜率从 0.8 升到 3.8，极端 e（小于 0.05 或大于 0.95）的样本比例从 0.244% 涨到 44.3%，IPW 标准差 0.0761→0.3272，AIPW 0.0365→0.2266；把 e 截断到 [0.05, 0.95] 后 AIPW 标准差 0.0509，偏差仍只有 +0.0049。
- 影响函数给出的标准误是经验标准差的 0.944 倍，bootstrap 是 0.954 倍，250 次重复的覆盖率分别是 92.0% 与 92.8%。

![四种模型设定情形下的 ATE 偏差](/images/aipw-doubly-robust-cross-fitting/fig01_bias_four_scenarios.png)

一句话：AIPW 的价值是给正确模型留一条后路，不是给两个错误模型做平均。

## 二、估计式与双重稳健的代数来源

设处理指示 $T\in\{0,1\}$，结果 $Y$，协变量 $X$。记 $e(X)=P(T=1\mid X)$，$\mu_t(X)=E[Y\mid T=t,X]$，目标是 $\tau=E[\mu_1(X)-\mu_0(X)]$。AIPW 的逐观测得分是

$$
\phi_i=\widehat\mu_1(X_i)-\widehat\mu_0(X_i)+\frac{T_i(Y_i-\widehat\mu_1(X_i))}{\widehat e(X_i)}-\frac{(1-T_i)(Y_i-\widehat\mu_0(X_i))}{1-\widehat e(X_i)}
$$

估计量就是 $\widehat\tau=n^{-1}\sum_i\phi_i$。把期望拆开看双重稳健从哪来：若 $\widehat e$ 收敛到真 $e$ 但 $\widehat\mu$ 错，那么 $E[T(Y-\widehat\mu_1)/e]=E[\mu_1-\widehat\mu_1]$，正好抵消第一项的 $\widehat\mu_1$；若 $\widehat\mu$ 对但 $\widehat e$ 错，则两个残差的期望都是零，第一项直接给出 $\tau$。两边都错时既没有抵消，残差也不为零，偏差就由两个错误模型共同决定。

这里有个实现细节值得单独说：拟合 $\widehat\mu_1$ 只能用 $T=1$ 的子样本，拟合 $\widehat\mu_0$ 只能用 $T=0$ 的子样本。把未处理样本的 $Y$ 当成 0 一起回归，估的是 $E[TY\mid X]$ 而不是 $E[Y\mid T=1,X]$——这种写法会让「两者都对」的对照组也出现 0.35 量级的假偏差，把整张结论表带偏。

## 三、四种设定情形：什么被修好，什么没有

数据生成过程固定为五维正态 $X$、$e(X)=\mathrm{logit}(-0.2+0.8X_1-0.5X_2)$、$\mu_0=0.5X_1-0.3X_2$、$\tau=1.2+0.4X_1$、噪声标准差 0.5，真 ATE 是 1.2。正确模型用全部五个特征，错误模型只用 $X_3,X_4$ 这两个与真倾向和真结果都无关的特征。

两者都对时，IPW、OR、AIPW 的偏差分别是 +0.00154、−0.00067、−0.00021；AIPW 的标准差 0.0411 比 IPW 的 0.0563 小，比 OR 的 0.0393 略大。也就是说即使没有模型错设，AIPW 也不是「三者里最准的」，它买的是稳健性，代价是比最有效率的 OR 多付一点方差。

OR 对、PS 错这一档最能说明 augmentation 的作用：IPW 偏 +0.6210 且覆盖 0%，AIPW 偏 −0.00068、覆盖 96.0%，几乎追平原设定下的表现。反过来 PS 对、OR 错时，OR 偏 +0.6210，AIPW 偏 +0.00237、覆盖 99.7%。两档的 AIPW 标准差分别是 0.0393 和 0.0600，后一档更接近 IPW 的 0.0563——结果模型错时 augmentation 帮不上方差，但仍保住了无偏性。

两者都错时三种估计量的偏差都在 +0.6210 附近，标准差也都在 0.061 附近。这不是实现问题：两个错误模型分别把 $\mu_1-\mu_0$ 与残差项推向同一个方向，AIPW 没有第三个信息来源能纠正它。把倾向得分的错设程度扫描到系数 2.0，IPW 覆盖率始终在 0%–1.2% 之间，OR 保持在 87.6%–96.0%，AIPW 从 93.6% 缓慢降到 88.4%，下滑主要来自标准误估计偏小而非偏差重新出现。

![PS 模型错设下的覆盖率](/images/aipw-doubly-robust-cross-fitting/fig05_misspecification_coverage.png)

## 四、极端倾向得分：截断的收益与偏差

倾向得分靠近 0 或 1 时，权重 $1/e$ 与 $1/(1-e)$ 爆炸，这是 IPW 的老问题。把真倾向斜率从 0.8 扫到 3.8，每个设定跑 250 次、样本量 1200：极端比例 0.244%→6.46%→19.3%→33.5%→44.3%，IPW 标准差 0.0761→0.1159→0.1637→0.2820→0.3272，偏差也从 +0.0089 涨到 +0.1613。

![极端倾向得分下三种估计量的标准差](/images/aipw-doubly-robust-cross-fitting/fig02_extreme_propensity.png)

AIPW 在同样设定下标准差 0.0365→0.2266，全程低于 IPW，但在斜率 3.8 时也明显恶化——augmentation 减轻而非消除了权重爆炸。把估计出的 e 截断到 [0.05, 0.95] 后，AIPW 标准差被压在 0.0365–0.0509 的窄区间，五档偏差的绝对值不超过 0.0049。这里用的是真 e 做 oracle 对照，目的是把权重机制单独隔离出来；现实里 e 还要估计，截断能同时缓解估计误差和权重爆炸，但偏差不会再这么干净。截断阈值本身是调参：0.05 在这个 DGP 下几乎不引入偏差，换个重叠结构就得重看。

## 五、交叉拟合不是免费午餐

在高维或 flexible nuisance 下，同一个样本既用来拟合 $\widehat e,\widehat\mu$ 又用来算得分，会产生过拟合偏差。标准修法是 K 折交叉拟合：用其他折训练 nuisance，在当前折算 $\phi_i$。

![交叉拟合在不同样本量下的偏差与方差](/images/aipw-doubly-robust-cross-fitting/fig03_cross_fitting.png)

本文用两个变量的 4 阶多项式加交叉项（共 11 项特征）配 ridge，2 折交叉拟合，样本量 200/400/800/1600 各跑 200 次。结果和直觉相反：样本内估计的偏差在四档都接近零（−0.0047、−0.0123、−0.0048、−0.0017），交叉拟合在 n=200 时偏差 −0.1670、标准差 1.579，n=400 时偏差 −0.0358、标准差 0.1869；直到 n=1600 才追到偏差 +0.0011、标准差 0.0493，与样本内的 0.0407 同一量级。原因是每折训练样本只有一半，11 项多项式在 n=100 上仍会给出很松的 ridge 解，交叉拟合把这份不稳定性直接写进了得分。这和 [双重机器学习的正交得分](/blog/double-machine-learning-neyman-orthogonality/) 里观察到的「字典正确时同样本残差化反而更准」是同一件事的两面：交叉拟合修的是 nuisance 过拟合，不是方差本身。只有当 nuisance 足够灵活、确实会过拟合时，它的收益才大于成本。

## 六、影响函数标准误与 bootstrap 对拍

AIPW 的渐近方差可直接由 $\phi_i$ 的样本方差估计：$\widehat{\mathrm{SE}}=\mathrm{sd}(\phi)/\sqrt n$。本文在 n=600 下跑 250 次重复，每次再抽 160 个非参数 bootstrap 样本，把两种 SE 与跨重复的经验标准差对拍。

![影响函数标准误与 bootstrap 的分布对拍](/images/aipw-doubly-robust-cross-fitting/fig04_influence_function_se.png)

经验标准差 0.05227，影响函数 SE 平均 0.04936（比值 0.944），bootstrap SE 平均 0.04986（比值 0.954）；对应 95% 覆盖率 92.0% 与 92.8%。两者都略低于名义水平，量级相同，谁也没有明显优势。影响函数的好处是几乎免费：算 $\phi_i$ 时方差已经顺手得到，不需要再跑 B 次重抽样。要注意这里的 $\phi$ 是用估计出的 nuisance 算的，它的样本方差是渐近近似而非有限样本精确方差；小样本或重叠很差时，这个近似会随 nuisance 的估计误差一起失真。

## 七、适用边界与校验清单

本文的 DGP 是低维、正确设定的线性结果模型加 logistic 倾向，噪声高斯，处理效应可加。换成高维非线性 nuisance 时，AIPW 的一致性仍依赖 $\widehat e$ 与 $\widehat\mu$ 至少有一个以足够快的速度收敛，交叉拟合要按第六节的代价评估。另一个边界是重叠：第三节错设扫描里 IPW 覆盖率接近零，不是因为 AIPW 的公式失效，而是倾向模型与数据生成过程完全脱钩；[倾向得分重叠诊断](/blog/propensity-score-overlap-diagnostics/) 讨论的是另一种情形——重叠本身不足，此时截断和双重稳健都救不回结构性缺失。

发版前值得跑三条自检：第一，把「两者都对」当作对照组，确认三种估计量偏差都在 Monte Carlo 误差内，否则先查结果模型是否只在对应处理组上拟合；第二，打印两种单模型错设下的偏差与覆盖，AIPW 若在任一档失效，说明 augmentation 项写反了；第三，扫描倾向极端比例，看 IPW 与 AIPW 的标准差是否如预期分离，若两条曲线重合，检查是否误用了未截断权重。三重检验都过，再谈把 ATE 数字写进策略报告。

```python
# -*- coding: utf-8 -*-
"""AIPW 双重稳健估计：四模型情形、极端倾向得分、交叉拟合、影响函数 SE、错设覆盖。
自包含：numpy/scipy/matplotlib 即可运行；固定随机流；输出 5 张真实图与 results.json。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

SEED = 20261205
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "aipw-doubly-robust-cross-fitting")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"


def design(X, kind):
    if kind == "right":
        return X
    if kind == "wrong":
        return X[:, [2, 3]]
    raise ValueError(kind)


def fit_logit(X, t, lam=1e-8):
    Z = np.column_stack([np.ones(len(X)), X])

    def nll(b):
        z = Z @ b
        return np.sum(np.logaddexp(0.0, z) - t * z) + lam * np.dot(b[1:], b[1:])

    def gr(b):
        z = Z @ b
        g = Z.T @ (expit(z) - t)
        g[1:] += 2.0 * lam * b[1:]
        return g

    res = minimize(nll, np.zeros(Z.shape[1]), jac=gr, method="BFGS",
                   options={"maxiter": 250, "gtol": 1e-9})
    return res.x


def pred_logit(X, b):
    return expit(np.column_stack([np.ones(len(X)), X]) @ b)


def fit_ols(X, y):
    Z = np.column_stack([np.ones(len(X)), X])
    return np.linalg.lstsq(Z, y, rcond=None)[0]


def pred_ols(X, b):
    return np.column_stack([np.ones(len(X)), X]) @ b


def sample(n, rng, disc=0.0, slope=0.8):
    """真实 e 与结果模型；disc 控制 '错误' PS 特征在真倾向中的强度（实验5 用）。"""
    X = rng.normal(size=(n, 5))
    e = expit(-0.2 + slope * X[:, 0] - 0.5 * X[:, 1] + disc * (X[:, 2] + X[:, 3]))
    t = (rng.random(n) < e).astype(int)
    mu0 = 0.5 * X[:, 0] - 0.3 * X[:, 1]
    tau = 1.2 + 0.4 * X[:, 0]
    y = mu0 + t * tau + rng.normal(0.0, 0.5, n)
    return X, t, y, e, mu0, tau


def estimate(X, t, y, ps_kind, or_kind, e_true=None, folds=None, clip=None):
    """返回 (ipw_hajek, or_imp, aipw, aipw_if, e_hat, m0_hat, m1_hat)。"""
    n = len(t)
    if ps_kind == "oracle":
        e = e_true.copy()
    elif ps_kind == "wrong":
        e = pred_logit(design(X, "wrong"), fit_logit(design(X, "wrong"), t))
    else:
        e = pred_logit(X, fit_logit(X, t))
    if clip is not None:
        e = np.clip(e, clip, 1.0 - clip)

    Xo = design(X, or_kind)
    m0 = pred_ols(Xo, fit_ols(Xo[t == 0], y[t == 0]))
    m1 = pred_ols(Xo, fit_ols(Xo[t == 1], y[t == 1]))

    ipw = np.sum(t * y / e) / np.sum(t / e) - np.sum((1 - t) * y / (1 - e)) / np.sum((1 - t) / (1 - e))
    or_hat = np.mean(m1 - m0)

    if folds is None:
        phi = m1 - m0 + t * (y - m1) / e - (1 - t) * (y - m0) / (1 - e)
    else:
        phi = np.empty(n)
        idx = np.arange(n)
        for tr, te in folds:
            Xtr, ttr, ytr = X[tr], t[tr], y[tr]
            Xte, tte, yte = X[te], t[te], y[te]
            if ps_kind == "oracle":
                ete = e_true[te]
            elif ps_kind == "wrong":
                ete = pred_logit(design(Xte, "wrong"), fit_logit(design(Xtr, "wrong"), ttr))
            else:
                ete = pred_logit(Xte, fit_logit(Xtr, ttr))
            if clip is not None:
                ete = np.clip(ete, clip, 1.0 - clip)
            Xotr, Xote = design(Xtr, or_kind), design(Xte, or_kind)
            m0te = pred_ols(Xote, fit_ols(Xotr[ttr == 0], ytr[ttr == 0]))
            m1te = pred_ols(Xote, fit_ols(Xotr[ttr == 1], ytr[ttr == 1]))
            phi[te] = m1te - m0te + tte * (yte - m1te) / ete - (1 - tte) * (yte - m0te) / (1 - ete)
    return ipw, or_hat, float(np.mean(phi)), phi, e, m0, m1


def fold_indices(n, rng, k=2):
    p = rng.permutation(n)
    return [(p[i * n // k:(i + 1) * n // k], np.setdiff1d(np.arange(n), p[i * n // k:(i + 1) * n // k]))
            for i in range(k)]


results = {}

# ---------- 实验1：四种模型设定情形 ----------
rng = np.random.default_rng(SEED)
n1, reps1 = 800, 300
scen = {
    "both_right": ("right", "right"),
    "or_right_ps_wrong": ("wrong", "right"),
    "ps_right_or_wrong": ("right", "wrong"),
    "both_wrong": ("wrong", "wrong"),
}
acc1 = {s: {k: [] for k in ("ipw", "or", "aipw")} for s in scen}
z975 = 1.959963984540054
for _ in range(reps1):
    X, t, y, e, mu0, tau = sample(n1, rng)
    for s, (ps_kind, or_kind) in scen.items():
        ipw, or_hat, aipw, phi, _, _, _ = estimate(X, t, y, ps_kind, or_kind, e_true=e)
        se = np.std(phi, ddof=1) / np.sqrt(n1)
        acc1[s]["ipw"].append((ipw, se))
        acc1[s]["or"].append((or_hat, 0.0))
        acc1[s]["aipw"].append((aipw, se))
exp1 = {}
for s, d in acc1.items():
    exp1[s] = {}
    for k, vals in d.items():
        arr = np.array(vals)
        est = arr[:, 0]
        exp1[s][k] = {
            "bias": float(np.mean(est) - 1.2),
            "sd": float(np.std(est, ddof=1)),
            "rmse": float(np.sqrt(np.mean((est - 1.2) ** 2))),
            "coverage": float(np.mean(np.abs(est - 1.2) <= z975 * arr[:, 1])) if k != "or" else None,
        }
results["exp1_scenarios"] = exp1

fig, axes = plt.subplots(1, 4, figsize=(17, 4), sharey=True)
labels = {"both_right": "两者都对", "or_right_ps_wrong": "OR对 / PS错",
          "ps_right_or_wrong": "PS对 / OR错", "both_wrong": "两者都错"}
for ax, (s, d) in zip(axes, exp1.items()):
    ks = ["ipw", "or", "aipw"]
    bs = [d[k]["bias"] for k in ks]
    sds = [d[k]["sd"] for k in ks]
    ax.bar(ks, bs, yerr=np.array(sds) / np.sqrt(reps1), capsize=4,
           color=[BLUE, GREEN, RED], alpha=0.85)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title(labels[s], fontsize=11)
    ax.set_ylabel("ATE 偏差 (真值 1.2)") if ax is axes[0] else None
fig.suptitle("实验1：n=800、300 次重复，AIPW 在任一 nuisance 正确时保持无偏", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig01_bias_four_scenarios.png"), dpi=150)
plt.close(fig)

# ---------- 实验2：极端倾向得分的方差爆炸 ----------
rng = np.random.default_rng(SEED + 1)
n2, reps2 = 1200, 250
slopes = [0.8, 1.5, 2.2, 3.0, 3.8]
acc2 = {k: [] for k in ("ipw", "aipw", "aipw_clip")}
tail = []
for sl in slopes:
    vals = {"ipw": [], "aipw": [], "aipw_clip": []}
    frac = []
    for _ in range(reps2):
        X, t, y, e, mu0, tau = sample(n2, rng, slope=sl)
        frac.append(float(np.mean((e < 0.05) | (e > 0.95))))
        i1, _, a1, phi, _, _, _ = estimate(X, t, y, "oracle", "right", e_true=e)
        i2, _, a2, _, _, _, _ = estimate(X, t, y, "oracle", "right", e_true=e, clip=0.05)
        vals["ipw"].append(i1)
        vals["aipw"].append(a1)
        vals["aipw_clip"].append(a2)
    tail.append(float(np.mean(frac)))
    for k in vals:
        acc2[k].append((float(np.std(vals[k], ddof=1)), float(np.mean(np.array(vals[k]) - 1.2))))
exp2 = {"slopes": slopes, "tail_fraction": tail,
        "ipw_sd": [v[0] for v in acc2["ipw"]], "aipw_sd": [v[0] for v in acc2["aipw"]],
        "aipw_clip_sd": [v[0] for v in acc2["aipw_clip"]],
        "ipw_bias": [v[1] for v in acc2["ipw"]],
        "aipw_clip_bias": [v[1] for v in acc2["aipw_clip"]]}
results["exp2_extreme_propensity"] = exp2

fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot(slopes, exp2["ipw_sd"], "o-", color=BLUE, label="IPW（真 e）")
ax.plot(slopes, exp2["aipw_sd"], "s-", color=RED, label="AIPW（真 e）")
ax.plot(slopes, exp2["aipw_clip_sd"], "^-", color=GREEN, label="AIPW + e 截断 0.05")
ax2 = ax.twinx()
ax2.plot(slopes, tail, ":", color=PURPLE, label="e<0.05 或 e>0.95 比例")
ax.set_xlabel("真倾向得分斜率"); ax.set_ylabel("ATE 估计量的 SD")
ax2.set_ylabel("极端倾向比例", color=PURPLE)
ax.set_title("实验2：极端 e 下 IPW 方差爆炸，AIPW 显著更稳；截断引入偏差")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig02_extreme_propensity.png"), dpi=150); plt.close(fig)

# ---------- 实验3：高维 nuisance 下交叉拟合 ----------
rng = np.random.default_rng(SEED + 2)
ns3 = [200, 400, 800, 1600]
reps3 = 200
acc3 = {k: {n: [] for n in ns3} for k in ("insample", "crossfit")}


def poly_design(X, degree=4):
    cols = [np.ones(len(X))]
    for j in range(2):
        for p in range(1, degree + 1):
            cols.append(X[:, j] ** p)
    for i in range(2):
        for j in range(i + 1, 2):
            cols.append(X[:, i] * X[:, j])
    return np.column_stack(cols[1:])


def ridge_fit(X, y, lam):
    G = X.T @ X + lam * np.eye(X.shape[1])
    return np.linalg.solve(G, X.T @ y)


for n in ns3:
    for _ in range(reps3):
        X, t, y, e, mu0, tau = sample(n, rng)
        Z = poly_design(X)
        lam = 0.2
        fold = fold_indices(n, rng, k=2)
        for mode in ("insample", "crossfit"):
            phi = np.empty(n)
            if mode == "insample":
                b1 = ridge_fit(Z[t == 1], y[t == 1], lam)
                b0 = ridge_fit(Z[t == 0], y[t == 0], lam)
                m1, m0 = Z @ b1, Z @ b0
                phi = m1 - m0 + t * (y - m1) / e - (1 - t) * (y - m0) / (1 - e)
            else:
                for tr, te in fold:
                    b1 = ridge_fit(Z[tr][t[tr] == 1], y[tr][t[tr] == 1], lam)
                    b0 = ridge_fit(Z[tr][t[tr] == 0], y[tr][t[tr] == 0], lam)
                    m1, m0 = Z[te] @ b1, Z[te] @ b0
                    phi[te] = m1 - m0 + t[te] * (y[te] - m1) / e[te] - (1 - t[te]) * (y[te] - m0) / (1 - e[te])
            acc3[mode][n].append(float(np.mean(phi)))
exp3 = {m: {str(n): {"bias": float(np.mean(np.array(v) - 1.2)),
                     "sd": float(np.std(v, ddof=1))} for n, v in d.items()}
        for m, d in acc3.items()}
results["exp3_cross_fitting"] = exp3

fig, ax = plt.subplots(figsize=(8, 4.6))
x = np.arange(len(ns3)); w = 0.36
ax.bar(x - w / 2, [exp3["insample"][str(n)]["bias"] for n in ns3], w, color=ORANGE, label="样本内拟合")
ax.bar(x + w / 2, [exp3["crossfit"][str(n)]["bias"] for n in ns3], w, color=BLUE, label="2 折交叉拟合")
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels([str(n) for n in ns3])
ax.set_xlabel("样本量 n"); ax.set_ylabel("ATE 偏差")
ax.set_title("实验3：交叉拟合不是免费午餐——小样本方差反升，n 增大后才追平")
ax.legend(); fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig03_cross_fitting.png"), dpi=150); plt.close(fig)

# ---------- 实验4：影响函数 SE 与 bootstrap 对拍 ----------
rng = np.random.default_rng(SEED + 3)
n4, reps4, B4 = 600, 250, 160
se_if, se_boot, est4 = [], [], []
for _ in range(reps4):
    X, t, y, e, mu0, tau = sample(n4, rng)
    _, _, a, phi, _, _, _ = estimate(X, t, y, "right", "right", e_true=e)
    s_if = np.std(phi, ddof=1) / np.sqrt(n4)
    bs = np.empty(B4)
    rb = np.random.default_rng(int(rng.integers(1, 2 ** 31)))
    for b in range(B4):
        ii = rb.integers(0, n4, n4)
        bs[b] = estimate(X[ii], t[ii], y[ii], "right", "right", e_true=e[ii])[2]
    est4.append(a); se_if.append(s_if); se_boot.append(float(np.std(bs, ddof=1)))
emp4 = float(np.std(est4, ddof=1))
exp4 = {"empirical_sd": emp4, "mean_if_se": float(np.mean(se_if)),
        "mean_bootstrap_se": float(np.mean(se_boot)),
        "if_se_ratio": float(np.mean(se_if) / emp4),
        "boot_se_ratio": float(np.mean(se_boot) / emp4),
        "coverage_if": float(np.mean(np.abs(np.array(est4) - 1.2) <= z975 * np.array(se_if))),
        "coverage_boot": float(np.mean(np.abs(np.array(est4) - 1.2) <= z975 * np.array(se_boot)))}
results["exp4_influence_function"] = exp4

fig, ax = plt.subplots(figsize=(8, 4.6))
ax.hist(np.array(se_if) / emp4, bins=22, alpha=0.75, color=BLUE, label="影响函数 SE / 经验 SD")
ax.hist(np.array(se_boot) / emp4, bins=22, alpha=0.65, color=GREEN, label="bootstrap SE / 经验 SD")
ax.axvline(1.0, color="k", ls="--")
ax.set_xlabel("SE / 经验标准差（250 次重复）"); ax.set_ylabel("频数")
ax.set_title("实验4：影响函数方差公式与 bootstrap 在 n=600 上对拍")
ax.legend(); fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig04_influence_function_se.png"), dpi=150); plt.close(fig)

# ---------- 实验5：PS 错设强度扫描下的覆盖率 ----------
rng = np.random.default_rng(SEED + 4)
n5, reps5 = 700, 250
discs = [0.0, 0.5, 1.0, 1.5, 2.0]
acc5 = {k: [] for k in ("ipw", "or", "aipw")}
for dc in discs:
    vals = {k: [] for k in acc5}
    for _ in range(reps5):
        X, t, y, e, mu0, tau = sample(n5, rng, disc=dc)
        i1, o1, a1, phi, eh, m0h, m1h = estimate(X, t, y, "wrong", "right", e_true=e)
        se = np.std(phi, ddof=1) / np.sqrt(n5)
        psi_ipw = t * (y - m1h) / eh - (1 - t) * (y - m0h) / (1 - eh)
        se_ipw = np.std(psi_ipw, ddof=1) / np.sqrt(n5)
        vals["ipw"].append((i1, se_ipw)); vals["or"].append((o1, se)); vals["aipw"].append((a1, se))
    for k in ("ipw", "or", "aipw"):
        acc5[k].extend([abs(v - 1.2) <= z975 * s for v, s in vals[k]])
cov_split = {k: [float(np.mean(acc5[k][i * reps5:(i + 1) * reps5])) for i in range(len(discs))]
             for k in acc5}
exp5 = {"disc": discs, "coverage": cov_split}
results["exp5_misspecification_coverage"] = exp5

fig, ax = plt.subplots(figsize=(8, 4.6))
for k, c, lab in (("ipw", BLUE, "IPW（PS 错设）"), ("or", GREEN, "OR（设定正确）"),
                  ("aipw", RED, "AIPW（OR 正确）")):
    ax.plot(discs, cov_split[k], "o-", color=c, label=lab)
ax.axhline(0.95, color="k", ls="--", lw=0.8)
ax.set_xlabel("真倾向中被遗漏的 X3+X4 系数"); ax.set_ylabel("95% 区间覆盖率")
ax.set_title("实验5：PS 拟合在无关特征上——OR 正确时 AIPW 守住覆盖，IPW 全崩")
ax.legend(); fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig05_misspecification_coverage.png"), dpi=150); plt.close(fig)

with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(json.dumps(results, ensure_ascii=False, indent=2))
```

