---
title: "偏最小二乘 PLS 做监督式因子降维：让降维方向对着收益目标优化，为什么它比无监督 PCA 多抓一截样本外预测力、又在因子共线时把权重押到噪声上"
description: "主成分分析只挑方差最大的方向，完全不看这个方向能不能预测收益——可量化研究里我们真正要的恰恰是后者。偏最小二乘 PLS 在找投影方向时把自变量与收益的协方差一起优化，是有监督的降维。合成面板受控实验给出五个结论：一个纯噪声因子方差做到真信号三倍时，PLS 第一权重仍压在真因子上（余弦 0.974），而第一主成分几乎与真因子正交（−0.006）；20 因子里埋 3 个信号，PLS 两个成分样本外 R^2 达 0.885，PCA 十个成分也只爬到 0.495；噪声因子方差从 0.5 扫到 4.0，PLS 只掉 0.016，PCA 从 0.718 崩到 0.530；真因子与一个伪因子相关性升到 0.99 时，PLS 分给真因子的权重份额从 1.00 塌到 0.50，样本外 R^2 被拖到 0.888 以下、明显不如岭回归的 0.891；小样本宽面板里成分数一味增加会把样本外 R^2 从 0.234 推到负数。附完整代码与五张实测图。"
publishDate: '2026-12-17T20:45:00Z'
tags:
  - 量化
  - 因子模型
  - 偏最小二乘
  - 监督降维
language: zh
difficulty: advanced
image: /images/pls-supervised-factor/fig1_direction.png
---

多因子选股的第一步常常是降维：几十上百个候选因子，先压缩成少数几个综合方向，再拿去预测收益或构造组合。默认工具几乎总是主成分分析（PCA）。但 PCA 的目标函数和我们的目标并不一致——它最大化投影方差，衡量的是因子矩阵 X 里哪条方向"动静最大"，自始至终没有看一眼收益 y。一个方差巨大却与收益毫无关系的因子，会被 PCA 恭恭敬敬请到第一主成分的位置上。偏最小二乘（PLS）换了一种问法：有没有一条方向，既在 X 里有一定的变化，又与 y 高度相关？这就是监督式降维。本文用合成面板做受控实验，把两种方法的分歧与各自的失效边界摆到台面上。

## NIPALS：把协方差吃进投影方向

PLS1 的 canonical 算法叫 NIPALS，思路是迭代地抽取一个成分。给定中心化的因子矩阵 X 与收益 y，第一个权重方向取 w 正比于 X 转置乘 y——也就是每个因子与收益的协方差向量，再归一化。得分 t 等于 Xw，它相对于 y 的解释力就是回报率；随后把 X 与 y 里被 t 解释掉的部分扣除（称为 deflation），再在残差上抽第二个方向，如此往复。PCA 的第一载荷来自对 X 做奇异值分解后最大的那个右奇异向量，里面完全没有 y 的影子。一线之差，结果天差地别。

![实验一：PLS 权重与 PCA 载荷的对照](/images/pls-supervised-factor/fig1_direction.png)

第一张图埋了个陷阱：六个因子里，第六个是纯噪声，却把它的标准差放大到真信号的三倍；真正的预测因子只有第一个，系数 2.0。PLS 第一权重的绝对值压在因子 1 上，与真方向的余弦相似度 0.974；PCA 第一载荷几乎全部落在因子 6 上，与真方向的余弦只有 −0.006，近乎正交。换句话说，PCA 在这一步做的事情是"找到一个最吵的方向"，而它恰好一点用都没有。这不是 PCA 的 bug，是它回答的问题和我们想问的问题根本不是同一个。

## 成分数：PLS 两个就够，PCA 十个还在爬

知道了方向选择的差别，接下来看要用几个成分。实验在 20 个因子里埋 3 个真信号，其中一个因子还带了 2.5 倍标准差的噪声扰动，训练集 600 行、测试集 400 行。成分数从 1 扫到 10，分别算 PLS、PCA 加最小二乘、以及按单因子相关性挑前 k 个再做最小二乘三种方法的样本外 R^2。

![实验二：成分数与样本外表现](/images/pls-supervised-factor/fig2_components.png)

第二张图里 PLS 用两个成分就冲到 0.885，第三个成分之后曲线几乎是平的——真信号只有三个，多抽的成分只是在拟合噪声。PCA 从第一个成分的 0.016 慢慢爬，到第十个成分也只到 0.495，连 PLS 两个成分的零头优势都追不上；因为它的前几个成分被高方差的噪声方向占着，预测信号要排到很后面才被捡起来。按相关性挑因子的朴素监督方法反而是个像样的对手，三个成分时拿到 0.893 左右，与 PLS 同一梯队：这说明关键词不是"PLS 神奇"，而是"得看着 y 来降维"。PLS 的价值在于它把筛选和降维合成一步，还顺手处理了因子间的相关性。

## 噪声因子的音量：PCA 被劫持，PLS 不为所动

把上一条结论推到极端：如果一个与收益无关的因子方差越做越大，会发生什么？实验用 8 个因子、2 个真信号，真因子的固有标准差分别放大到 2 倍与 1.5 倍，再把第七个纯噪声因子的标准差从 0.5 一路扫到 4.0，只取前两个成分。

![实验三：噪声因子方差扫描](/images/pls-supervised-factor/fig3_nuisance.png)

第三张图的分水岭出现在标准差 2.0 附近：在这之前 PCA 的样本外 R^2 维持在 0.718，与 PLS 的 0.717 难分高下；一旦噪声因子的方差超过两个真因子，PCA 的前两个主成分被它强行占掉一个，R^2 瞬间跌到 0.531 并卡住不再回升。同一区间里 PLS 从 0.717 只滑到 0.701，累计跌幅 0.016，而 PCA 跌了 0.186。这条曲线把监督与非监督的差别画成了直觉能懂的形状：方差是噪声最容易伪装出声量的地方，谁只看方差，谁就最容易被嗓门大的因子牵着走。

## 共线性的代价：伪因子偷走权重

PLS 不是没有软肋。它靠协方差定方向，而协方差最怕共线。实验构造一个真因子 x0 和一个伪因子 x1，后者按不同相关系数由 x0 加噪声生成，但它对收益的真实系数是零——它是个纯粹搭便车的冒牌货。相关性从 0 扫到 0.99，看 PLS 第一成分把多少权重份额分给真因子。

![实验四：共线伪因子对 PLS 权重的侵蚀](/images/pls-supervised-factor/fig4_collinear.png)

第四张图左半边很清楚：完全不相关时真因子拿走 0.9997 的权重，相关性升到 0.8 时份额掉到 0.594，到 0.99 时只剩 0.505——两个因子几乎并驾齐驱，PLS 无法分辨谁是信号谁是回声。右半边的样本外表现更微妙：PLS 的 R^2 在中等相关时跌到 0.779，高相关时又回升到 0.888 附近，但凡是共线存在，它就没摸到只用真因子的上界 0.896。岭回归在整条曲线上稳在 0.890 到 0.894，几乎不受影响，因为它用二范数惩罚把共线方向的权重摊平，而不是像 PLS 那样把权重集中到协方差最大的那一个点上。这是实盘里要警惕的场景：两个高度相关的因子里混进一个噪声版本，PLS 会认真地把钱押在它身上。

## 小样本宽面板：成分越多越危险

最后一个实验戳破另一个幻觉。训练集压到 120 行，因子宽到 200 个，只有两个弱真信号，成分数从 1 扫到 12，同时看训练集与测试集的 R^2。

![实验五：过拟合与成分数](/images/pls-supervised-factor/fig5_overfit.png)

第五张图里样本内 R^2 随成分数单调爬到 0.9995，几乎完美记住训练数据；样本外却从 1 个成分的 0.234 一路滑到 12 个成分的 −0.071，越过了零线——预测还不如直接用均值。把收益换成纯噪声再跑一遍，样本外 R^2 从 −0.239 恶化到 −1.362，成分越多亏得越彻底。原因不神秘：PLS 的每个成分都在用训练集的协方差方向拟合，成分数接近样本量时，它拟合的是噪声协方差的结构，这东西在测试集上完全不复现。所以 PLS 里的成分数从来不是越多越好，它和岭回归的惩罚系数一样，是个必须用样本外或交叉验证选出来的超参数。

## 落到实盘的几条判断

把五个实验连起来，PLS 的适用边界就清楚了。当因子多、样本相对充足、且有明确预测目标时，它是比 PCA 更对路的降维工具：方向朝着收益来，两个成分就能顶 PCA 十个。当某个因子方差特别大却没有信息时，它完全不被带偏，这是监督信号给的免疫力。但当因子之间高度共线，尤其是一个真因子带着若干噪声影子时，它的权重会向协方差集中的方向倾斜，反而不如一个带二范数惩罚的线性模型稳。样本一小、因子一多，成分数就要当成头号风险参数来管，宁可只取一两个，也不要让它把训练噪声吃干抹净。

还有一层工程上的取舍值得说清。PLS 是监督方法，它的成分方向依赖训练期的收益标签，因此天然带有前视风格的泄漏风险：如果训练和实盘的收益生成机制发生漂移，那些当初与收益高度协变的因子方向会最先失效。相比之下 PCA 的方向只依赖因子矩阵本身，在结构突变时反而更稳。实务里一个折中做法是只用滚动窗口的早期数据定方向、留出最近一段做样本外校验，或者把 PLS 方向当成一个候选信号而非唯一真相，与等权、岭回归这类不挑方向的基准并行跑。本文第三个实验里 PLS 对噪声因子音量几乎不敏感，正是这种稳健性的体现；但第四个实验提醒我们，稳健不等于万能，共线结构一变，它的权重照样会跑偏。读懂这两张图，比记住某个方法的名字更有价值。

```python
# -*- coding: utf-8 -*-
"""Partial least squares (PLS1 / NIPALS) for supervised factor dimensionality reduction.

Five deterministic experiments on synthetic factor panels:
  1) direction: PLS weight follows the predictive factor, PCA follows the largest variance;
  2) component count: PLS vs PCA+OLS vs top-correlation OLS out-of-sample R^2 sweep;
  3) nuisance scale: widening a pure-noise factor cripples PCA but not PLS;
  4) collinear twin: a spurious factor correlated with the true one steals PLS weight;
  5) overfitting: small sample / wide panel, in-sample R^2 rises while OOS falls.

Only numpy is used. All seeds are fixed; no wall-clock fields in results.json.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "pls-supervised-factor")
os.makedirs(_OUT, exist_ok=True)
SEED = 20261217


def pls1_fit(X, yc, ncomp):
    """NIPALS PLS1 on centered X (n,p) and centered y (n,)."""
    X = np.asarray(X, dtype=float).copy()
    yc = np.asarray(yc, dtype=float).ravel().copy()
    n, p = X.shape
    W = np.zeros((p, ncomp))
    P = np.zeros((p, ncomp))
    Q = np.zeros(ncomp)
    Xr, yr = X.copy(), yc.copy()
    for h in range(ncomp):
        raw = Xr.T @ yr
        nrm = np.linalg.norm(raw)
        if nrm < 1e-12:
            break
        w = raw / nrm
        t = Xr @ w
        tt = float(t @ t)
        ph = (Xr.T @ t) / tt
        qh = float(yr @ t) / tt
        W[:, h], P[:, h], Q[h] = w, ph, qh
        Xr = Xr - np.outer(t, ph)
        yr = yr - qh * t
    return {"W": W, "P": P, "Q": Q}


def pls1_predict(model, X, ymean, ncomp):
    Xt = np.asarray(X, dtype=float).copy()
    pred = np.full(Xt.shape[0], float(ymean))
    for h in range(ncomp):
        if np.linalg.norm(model["W"][:, h]) < 1e-12:
            continue
        th = Xt @ model["W"][:, h]
        pred += model["Q"][h] * th
        Xt = Xt - np.outer(th, model["P"][:, h])
    return pred


def pca_ols_predict(Xtr, ytr, Xte, k):
    Vt = np.linalg.svd(Xtr, full_matrices=False)[2]
    V = Vt[:k].T
    A = np.column_stack([np.ones(len(Xtr)), Xtr @ V])
    B = np.column_stack([np.ones(len(Xte)), Xte @ V])
    coef = np.linalg.lstsq(A, ytr, rcond=None)[0]
    return B @ coef


def corr_ols_predict(Xtr, ytr, Xte, k):
    yc = ytr - ytr.mean()
    corr = np.abs(Xtr.T @ yc) / (np.linalg.norm(yc) + 1e-12)
    idx = np.argsort(-corr)[:k]
    A = np.column_stack([np.ones(len(Xtr)), Xtr[:, idx]])
    B = np.column_stack([np.ones(len(Xte)), Xte[:, idx]])
    coef = np.linalg.lstsq(A, ytr, rcond=None)[0]
    return B @ coef


def r2(y, pred):
    y = np.asarray(y, dtype=float)
    return 1.0 - float(np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def standardize_fit(Xtr):
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
    sd[sd < 1e-9] = 1.0
    return mu, sd


def apply_std(X, mu, sd):
    return (np.asarray(X, dtype=float) - mu) / sd


def make_panel(n, p, n_true, seed, beta=(2.0, 1.0, 0.7), noise_idx=None,
               noise_scale=1.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    if noise_idx is not None:
        X[:, noise_idx] *= noise_scale
    b = np.zeros(p)
    for j in range(n_true):
        b[j] = beta[j]
    y = X @ b + rng.normal(0.0, 0.8, size=n)
    return X, y


def exp1_direction():
    n, p = 600, 6
    rng = np.random.default_rng(SEED + 1)
    X = rng.normal(size=(n, p))
    X[:, 5] *= 3.0                       # high-variance, zero-signal factor
    beta = np.zeros(p)
    beta[0], beta[1] = 2.0, 0.5
    y = X @ beta + rng.normal(0.0, 0.5, size=n)
    w = pls1_fit(X, y - y.mean(), 1)["W"][:, 0]
    w = w / np.linalg.norm(w)
    pv = np.linalg.svd(X, full_matrices=False)[2][0]
    pv = pv / np.linalg.norm(pv)
    true_dir = np.zeros(p)
    true_dir[0] = 1.0
    cos_pls, cos_pca = float(w @ true_dir), float(pv @ true_dir)
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    idx = np.arange(1, p + 1)
    ax.bar(idx - 0.2, np.abs(w), 0.4, label="PLS weight", color="#c0392b")
    ax.bar(idx + 0.2, np.abs(pv), 0.4, label="PC1 loading", color="#2166ac")
    ax.set_xlabel("factor index")
    ax.set_ylabel("absolute loading")
    ax.set_xticks(idx)
    ax.set_title("PLS follows the predictive factor; PC1 follows variance (F6 = noise)")
    ax.legend()
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_direction.png"), dpi=130)
    plt.close(fig)
    return {"pls_top_factor": int(np.argmax(np.abs(w)) + 1),
            "pca_top_factor": int(np.argmax(np.abs(pv)) + 1),
            "pls_cos_true": cos_pls, "pca_cos_true": cos_pca}


def exp2_components():
    ntr, nte, p = 600, 400, 20
    Xtr, ytr = make_panel(ntr, p, 3, SEED + 10, noise_idx=10, noise_scale=2.5)
    Xte, yte = make_panel(nte, p, 3, SEED + 11, noise_idx=10, noise_scale=2.5)
    mu, sd = standardize_fit(Xtr)
    A, B = apply_std(Xtr, mu, sd), apply_std(Xte, mu, sd)
    yc = ytr - ytr.mean()
    ks = list(range(1, 11))
    pls, pca, cor = [], [], []
    for k in ks:
        m = pls1_fit(A, yc, k)
        pls.append(r2(yte, pls1_predict(m, B, ytr.mean(), k)))
        pca.append(r2(yte, pca_ols_predict(A, ytr, B, k)))
        cor.append(r2(yte, corr_ols_predict(A, ytr, B, k)))
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.plot(ks, pls, "o-", color="#c0392b", label="PLS1")
    ax.plot(ks, pca, "s--", color="#2166ac", label="PCA + OLS")
    ax.plot(ks, cor, "^:", color="#1b7837", label="top-|corr| OLS")
    ax.set_xlabel("number of components")
    ax.set_ylabel("out-of-sample R^2")
    ax.set_title("Experiment 2: components sweep (3 true signals in 20 factors)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_components.png"), dpi=130)
    plt.close(fig)
    return {"components": ks,
            "pls_r2": [float(x) for x in pls],
            "pca_r2": [float(x) for x in pca],
            "corr_r2": [float(x) for x in cor],
            "pls_best_k": int(ks[int(np.argmax(pls))]),
            "pca_best_k": int(ks[int(np.argmax(pca))])}


def exp3_nuisance_scale():
    ntr, nte, p = 500, 400, 8
    scales = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
    pls, pca = [], []
    for s in scales:
        Xtr, ytr = make_panel(ntr, p, 2, SEED + 20, beta=(1.0, 0.8))
        Xte, yte = make_panel(nte, p, 2, SEED + 21, beta=(1.0, 0.8))
        # true factors carry larger intrinsic variance; one nuisance factor's
        # variance is swept upward until PCA's top-2 directions get hijacked.
        for X in (Xtr, Xte):
            X[:, 0] *= 2.0
            X[:, 1] *= 1.5
            X[:, 7] *= s
        m = pls1_fit(Xtr, ytr - ytr.mean(), 2)
        pls.append(r2(yte, pls1_predict(m, Xte, ytr.mean(), 2)))
        pca.append(r2(yte, pca_ols_predict(Xtr, ytr, Xte, 2)))
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.plot(scales, pls, "o-", color="#c0392b", label="PLS1 (2 comps)")
    ax.plot(scales, pca, "s--", color="#2166ac", label="PCA + OLS (2 PCs)")
    ax.set_xlabel("std of a pure-noise nuisance factor")
    ax.set_ylabel("out-of-sample R^2")
    ax.set_title("Experiment 3: a louder noise factor hijacks PCA, not PLS")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_nuisance.png"), dpi=130)
    plt.close(fig)
    return {"noise_scales": scales,
            "pls_r2": [float(x) for x in pls],
            "pca_r2": [float(x) for x in pca],
            "pls_drop": float(pls[0] - pls[-1]),
            "pca_drop": float(pca[0] - pca[-1])}


def make_twin(n, rho, seed):
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n)
    x1 = rho * x0 + np.sqrt(max(0.0, 1.0 - rho ** 2)) * rng.normal(size=n)
    other = rng.normal(size=(n, 4))
    X = np.column_stack([x0, x1, other])
    y = 2.0 * x0 + rng.normal(0.0, 0.7, size=n)
    return X, y


def exp4_collinearity():
    ntr, nte = 300, 400
    rhos = [0.0, 0.5, 0.8, 0.95, 0.99]
    wfrac, pls, ridge, oracle = [], [], [], []
    lam = 10.0
    for rho in rhos:
        Xtr, ytr = make_twin(ntr, rho, SEED + 30)
        Xte, yte = make_twin(nte, rho, SEED + 31)
        mu, sd = standardize_fit(Xtr)
        A, B = apply_std(Xtr, mu, sd), apply_std(Xte, mu, sd)
        yc = ytr - ytr.mean()
        m = pls1_fit(A, yc, 1)
        w = m["W"][:, 0]
        wfrac.append(float(w[0] ** 2 / (w[0] ** 2 + w[1] ** 2 + 1e-15)))
        pls.append(r2(yte, pls1_predict(m, B, ytr.mean(), 1)))
        coef = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ yc)
        ridge.append(r2(yte, B @ coef + ytr.mean()))
        b0 = float((A[:, 0] @ yc) / (A[:, 0] @ A[:, 0]))
        oracle.append(r2(yte, B[:, 0] * b0 + ytr.mean()))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    axes[0].plot(rhos, wfrac, "o-", color="#c0392b")
    axes[0].axhline(1.0, ls="--", lw=1, color="grey")
    axes[0].set_xlabel("corr(true factor, spurious twin)")
    axes[0].set_ylabel("share of PLS weight on true factor")
    axes[0].set_title("collinearity steals PLS weight")
    axes[0].grid(alpha=0.3)
    axes[1].plot(rhos, pls, "o-", color="#c0392b", label="PLS1")
    axes[1].plot(rhos, ridge, "s--", color="#2166ac", label="ridge OLS")
    axes[1].plot(rhos, oracle, "^:", color="#1b7837", label="oracle: true factor only")
    axes[1].set_xlabel("corr(true factor, spurious twin)")
    axes[1].set_ylabel("out-of-sample R^2")
    axes[1].set_title("prediction degrades as twin blends in")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_collinear.png"), dpi=130)
    plt.close(fig)
    return {"rhos": rhos,
            "true_weight_share": [float(x) for x in wfrac],
            "pls_r2": [float(x) for x in pls],
            "ridge_r2": [float(x) for x in ridge],
            "oracle_r2": [float(x) for x in oracle]}


def exp5_overfit():
    ntr, nte, p = 120, 400, 200
    Xtr, ytr = make_panel(ntr, p, 2, SEED + 40, beta=(0.9, 0.6))
    Xte, yte = make_panel(nte, p, 2, SEED + 41, beta=(0.9, 0.6))
    mu, sd = standardize_fit(Xtr)
    A, B = apply_std(Xtr, mu, sd), apply_std(Xte, mu, sd)
    yc = ytr - ytr.mean()
    rng = np.random.default_rng(SEED + 42)
    yno_tr = rng.normal(size=ntr)
    yno_te = rng.normal(size=nte)
    ks = list(range(1, 13))
    ins, oos, oos_noise = [], [], []
    for k in ks:
        m = pls1_fit(A, yc, k)
        ins.append(r2(ytr, pls1_predict(m, A, ytr.mean(), k)))
        oos.append(r2(yte, pls1_predict(m, B, ytr.mean(), k)))
        mn = pls1_fit(A, yno_tr - yno_tr.mean(), k)
        oos_noise.append(r2(yno_te, pls1_predict(mn, B, yno_tr.mean(), k)))
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.plot(ks, ins, "s--", color="#7f8c8d", label="in-sample R^2 (signal)")
    ax.plot(ks, oos, "o-", color="#c0392b", label="OOS R^2 (signal)")
    ax.plot(ks, oos_noise, "^:", color="#2166ac", label="OOS R^2 (pure noise target)")
    ax.axhline(0.0, lw=1, color="black")
    ax.set_xlabel("number of PLS components")
    ax.set_ylabel("R^2")
    ax.set_title("Experiment 5: small sample, wide panel - more components overfit")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_overfit.png"), dpi=130)
    plt.close(fig)
    return {"components": ks,
            "insample_r2": [float(x) for x in ins],
            "oos_r2": [float(x) for x in oos],
            "oos_noise_r2": [float(x) for x in oos_noise],
            "oos_best_k": int(ks[int(np.argmax(oos))])}


def main():
    results = {"exp1": exp1_direction(), "exp2": exp2_components(),
               "exp3": exp3_nuisance_scale(), "exp4": exp4_collinearity(),
               "exp5": exp5_overfit()}
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

