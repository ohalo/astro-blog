---
title: "45 个资产的三个板块，谱聚类 ARI 精确到 1.000 而 PCA 加 k-means 只有 0.528：相关图建错，分组全错"
description: "用四十五个模拟资产的五组实验拆开相关图谱聚类的账本：单个高波动资产就能把主成分聚类拉近一半，波动共振在原始相关里几乎消失，k 近邻图从三增到五反而更差，共同跳跃把块内块外相关一起抬高，弱信号下前后半样本分组几乎对不上。所有数字来自固定种子的现场计算。"
publishDate: '2026-12-10T00:10:00Z'
tags:
  - 量化
  - 交易
  - 聚类
  - 图学习
  - 风险管理
language: zh
difficulty: advanced
---

把资产按相关结构分组，是组合分散、行业轮动和风险归因里最常见的动作。做法通常很直接：算相关矩阵，当相似度喂给谱聚类，结果拿来当板块。这个流程有一个很少被追问的前提——相关矩阵真的抓住了你想分的那种依赖。本文用四十五个资产、三组各十五只的固定模拟，分别制造线性共振、波动共振、符号混杂、共同跳跃和弱信号五种情形，把方法之间的差异算成数字。结论不温和：同一份数据上，谱聚类的调整兰德指数是 1.000，主成分加 k-means 只有 0.528；换一种依赖形式，原始相关上的谱聚类掉到 0.376；图建得稍微稀疏一点，指数从 0.715 掉到 0.428。

## 一、相关矩阵就是一张图

把相关矩阵的绝对值当邻接矩阵 $S_{ij}=|\rho_{ij}|$，对角线归零，节点度 $d_i=\sum_j S_{ij}$，归一化拉普拉斯是 $L=I-D^{-1/2}SD^{-1/2}$。取 $L$ 最小的三个非零特征向量按行归一化后做 k-means，就得到三个资产组。和直接对收益做 k-means 相比，这条链路只看二阶依赖：一只资产的波动放大六倍，相关不变，谱嵌入就不变。

评估用调整兰德指数，也就是两组标签在随机配对基准上的一致度，1 表示完全一致，0 表示和随机分组差不多。第一组实验里，每个资产由全局因子、所属组因子和特异噪声合成，组因子强度按一、零点六二、零点三八递减，再把第一只资产的收益乘以六。块内绝对相关均值 0.439，块间 0.079，三组界限其实清楚。

![图1 线性块相关下的相似度矩阵与四种方法对比](/images/spectral-clustering-correlation-graph-limits/fig01_linear_blocks.png)

谱聚类和 Spearman 谱聚类都是 1.000，说明它们完全忽略了那只高波动资产的尺度；不做归一化的原始收益 k-means 是 0.553，主成分加 k-means 是 0.528。主成分的前两个方向被那只放大资产占据，聚类于是按波动大小而不是按归属分组。这不是 k-means 的实现问题，而是距离口径的问题：欧氏距离量的是绝对收益差，相关图量的是共同运动。想分的是共振关系，就别把尺度带进相似度。

## 二、波动共振在原始相关里几乎不存在

第二组实验让每组共享一个持续的高斯波动因子，收益等于该波动的平方根乘独立标准正态。这样每只资产的边际分布仍然接近正态，一阶相关却几乎不携带组信息：块内原始相关只有 0.110，块间 0.031。把收益取绝对值再算相关，块内升到 0.340，块间降到 0.024。

![图2 原始收益相关与绝对收益相关的对比](/images/spectral-clustering-correlation-graph-limits/fig02_volatility_comovement.png)

用原始相关做谱聚类，ARI 只有 0.376；换成绝对收益相关，直接到 1.000；绝对收益的 Spearman 谱聚类同样是 1.000；在绝对收益上直接 k-means 是 0.542。波动共振是金融数据里最普遍的一类依赖，危机时几乎所有资产同时放大波动，但收益率的 Pearson 相关对它近乎失明。做行业轮动时如果只用日收益相关，把同涨同跌的资产当成无关，风险预算会算错。

## 三、符号混杂与 k 近邻图的反直觉

第三组实验给同组资产的因子载荷随机加正负号。收益的块内原始相关塌到 0.029，块间 0.0004；取绝对值后块内 0.633，块间 0.031。这里的正解仍然是绝对值相似度，但全连接图不是唯一选择：很多人会先做 k 近邻稀疏化，只保留每个节点最相似的若干条边。

![图3 k 近邻图的近邻数与聚类质量](/images/spectral-clustering-correlation-graph-limits/fig03_knn_graph.png)

k 取 3 时 ARI 是 0.715，连通分量数已经是 3；k 增到 5，ARI 反而掉到 0.428；k 增到 10 回到 0.870，k 取 20 和 40 才是 1.000。全连接图同样是 1.000。稀疏化不是单调变好的过程：近邻太少时，每条边都混进大量采样噪声，谱嵌入把噪声方向当成分组方向。连通分量数等于三组，只能说明图没有碎成孤立点，不能说明边权可靠。要用 k 近邻，就把 k 当作需要验证的超参数，别默认五就够。

## 四、共同跳跃把块内块外一起抬高

第四组实验先构造块内相关 0.447、块间 0.065 的干净数据，再在 26 个交易日上给所有资产加同一个大幅跳跃。污染后，块内绝对相关升到 0.733，块间升到 0.547。三者一起抬高意味着分组信号被稀释：谱聚类的 ARI 从 1.000 掉到 0.480，和未污染标签的一半一致度正好 0.480。

![图4 共同跳跃污染与缩尾处理的效果](/images/spectral-clustering-correlation-graph-limits/fig04_contamination.png)

把收益按每行两倍标准差缩尾后重算相关，块内 0.550、块间 0.236，对比度恢复，ARI 回到 1.000。缩尾没有把跳跃抹成零，只是不让少数极端日主导相关系数。这和稳健协方差的结论一致：相关阵对共同极端事件非常敏感，而聚类算法会忠实放大这种敏感。实盘里一次全市场熔断就能改写整张相似度图，所以分组前先看极端日占比，比换聚类算法更划算。

## 五、弱信号下，前后半样本各分各的

最后一组把组因子强度从 0.60 降到 0.06，再把六百期切成前后两半各三百期分别聚类。强信号档两段 ARI 都是 1.000，前后半标签互比也是 1.000；弱信号档前半 0.244、后半 0.215，前后互比只有 0.056，几乎和随机分组一样。

![图5 强弱信号下分半样本分组的稳定性](/images/spectral-clustering-correlation-graph-limits/fig05_split_stability.png)

有意思的是特征间隙没有给出清晰警报：弱信号两半分别是 0.025 和 0.026，强信号前半 0.021、后半 0.053，前半甚至比弱信号还小。单看第三与第四个特征值的差判断该分几组，在本例里会把最不稳定的情形误判成有结构。分组能不能用，要靠跨期标签一致性来验，不是靠一次谱分解的间隙。

## 六、落到流程里的四条清单

第一，先说清要分的是收益共振、波动共振还是尾部共振，再选相似度：收益相关、绝对收益相关、尾部共超阈值指标各有各的对象，不能互换。第二，把尺度归一化当成硬要求，单只高波动资产就能让主成分聚类掉三成。第三，任何稀疏化都要扫参数并同时报告连通分量数，别只看一次结果。第四，把分半标签一致度作为上线门槛，弱信号档的 0.056 就是明确的拒绝信号。

本文全部数字来自固定种子 6121001 的现场计算，代码完整附在下方，重新执行会写出同目录的 results.json 和五张图。实验没有使用预先设定的分组结果，也没有把理论值塞进经验曲线。

```python
# -*- coding: utf-8 -*-
"""资产相关图谱聚类的唯一数值来源：线性块相关、波动共振、负号载荷、污染稳健性与
分半稳定性五个实验，画 5 张图到 public/images/spectral-clustering-correlation-graph-limits/
并写 results.json。"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.vq import kmeans2
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 6121001
N = 45
BLOCK = 15
GROUPS = 3
T = 600
_HERE = os.path.dirname(os.path.abspath(__file__))
_OUT = os.path.join(os.path.dirname(_HERE), "public", "images", "spectral-clustering-correlation-graph-limits")
os.makedirs(_OUT, exist_ok=True)
TRUE = np.repeat(np.arange(GROUPS), BLOCK)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, name), dpi=150)
    plt.close(fig)


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        v = float(x)
        return None if not np.isfinite(v) else round(v, 10)
    if isinstance(x, float):
        return None if not np.isfinite(x) else round(x, 10)
    return x


def ari(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    n = len(a)
    ca = np.bincount(a)
    cb = np.bincount(b)
    table = np.zeros((len(ca), len(cb)))
    for i in range(len(ca)):
        for j in range(len(cb)):
            table[i, j] = np.sum((a == i) & (b == j))
    comb = lambda v: v * (v - 1) / 2.0
    obs = comb(table).sum()
    ea, eb = comb(ca).sum(), comb(cb).sum()
    exp = ea * eb / comb(n)
    mx = (ea + eb) / 2.0
    if abs(mx - exp) < 1e-12:
        return 1.0 if obs == mx else 0.0
    return (obs - exp) / (mx - exp)


def _corr(x):
    z = x - x.mean(axis=1, keepdims=True)
    sd = np.sqrt((z * z).sum(axis=1, keepdims=True))
    return (z @ z.T) / np.maximum(sd @ sd.T, 1e-12)


def _spearman(x):
    return _corr(np.apply_along_axis(rankdata, 1, x))


def spectral(S, k=GROUPS, seed=0):
    """归一化拉普拉斯谱嵌入 + 行归一化 + k-means。返回标签与前若干个特征值。"""
    S = np.array(S, dtype=float, copy=True)
    np.fill_diagonal(S, 0.0)
    d = S.sum(axis=1)
    dinv = 1.0 / np.sqrt(np.maximum(d, 1e-12))
    lap = np.eye(S.shape[0]) - (dinv[:, None] * S) * dinv[None, :]
    vals, vecs = np.linalg.eigh(lap)
    u = vecs[:, 1:k + 1]
    u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    _cen, lab = kmeans2(u, k, minit="++", seed=seed, iter=100)
    return lab, vals[:k + 2]


def _knn_graph(S, k):
    n = S.shape[0]
    a = np.zeros((n, n))
    for i in range(n):
        idx = np.argsort(-S[i])[:k]
        a[i, idx] = S[i, idx]
    a = np.maximum(a, a.T)
    return a


def _within_cross(S):
    w = [S[np.ix_(np.arange(g * BLOCK, (g + 1) * BLOCK), np.arange(g * BLOCK, (g + 1) * BLOCK))].mean()
         for g in range(GROUPS)]
    mask = TRUE[:, None] != TRUE[None, :]
    c = S[mask].mean()
    return float(np.mean(w)), float(c)


def exp1_linear(rng):
    z = rng.standard_normal((GROUPS + 1, T))
    amp = np.array([1.0, 0.62, 0.38])
    x = np.empty((N, T))
    for i in range(N):
        x[i] = (np.sqrt(0.05) * z[GROUPS] + amp[TRUE[i]] * np.sqrt(0.55) * z[TRUE[i]]
                + np.sqrt(0.40) * rng.standard_normal(T))
    x[0] *= 6.0  # 单一高波动资产：不改相关阵，却主导原始尺度上的主成分与距离
    c = np.abs(_corr(x))
    lab_s, eig = spectral(c, seed=11)
    # 对照一 / 二：直接在不做尺度归一化的收益上做 k-means 与主成分 k-means
    zv = x - x.mean(axis=1, keepdims=True)
    _cen, lab_k = kmeans2(zv, GROUPS, minit="++", seed=11, iter=100)
    # 对照二：取前两个主成分再 k-means
    uu, ss, _vt = np.linalg.svd(zv - zv.mean(axis=1, keepdims=True), full_matrices=False)
    pc = (uu[:, :2] * ss[:2])
    _cen, lab_p = kmeans2(pc, GROUPS, minit="++", seed=11, iter=100)
    lab_r, _ = spectral(np.abs(_spearman(x)), seed=11)
    win, cro = _within_cross(c)
    return {
        "within_abs_corr": win, "cross_abs_corr": cro,
        "ari_spectral": ari(lab_s, TRUE), "ari_spearman_spectral": ari(lab_r, TRUE),
        "ari_pca_kmeans": ari(lab_p, TRUE), "ari_raw_kmeans": ari(lab_k, TRUE),
        "eig": eig.tolist(), "eigengap": float(eig[2] - eig[1]),
        "corr": c,
    }


def exp2_volatility(rng):
    h = np.zeros((GROUPS, T))
    for g in range(GROUPS):
        for t in range(1, T):
            h[g, t] = 0.97 * h[g, t - 1] + 0.28 * rng.standard_normal()
    v = np.exp(h)
    v = v / v.mean(axis=1, keepdims=True)
    x = np.empty((N, T))
    for i in range(N):
        x[i] = np.sqrt(v[TRUE[i]]) * rng.standard_normal(T)
    ax = np.abs(x)
    c_raw = np.abs(_corr(x))
    c_abs = _corr(ax)
    lab_raw, _ = spectral(c_raw, seed=22)
    lab_abs, _ = spectral(c_abs, seed=22)
    lab_sp, _ = spectral(_spearman(ax), seed=22)
    _cen, lab_k = kmeans2(ax, GROUPS, minit="++", seed=22, iter=100)
    wr, cr = _within_cross(c_raw)
    wa, ca = _within_cross(c_abs)
    return {
        "within_raw_corr": wr, "cross_raw_corr": cr,
        "within_abs_corr": wa, "cross_abs_corr": ca,
        "ari_raw_corr": ari(lab_raw, TRUE), "ari_abs_corr": ari(lab_abs, TRUE),
        "ari_spearman_abs": ari(lab_sp, TRUE), "ari_kmeans_abs": ari(lab_k, TRUE),
        "c_raw": c_raw, "c_abs": c_abs,
    }


def exp3_signs(rng):
    z = rng.standard_normal((GROUPS, T))
    x = np.empty((N, T))
    signs = np.empty(N)
    for i in range(N):
        signs[i] = 1.0 if i % 2 == 0 else -1.0
        x[i] = signs[i] * np.sqrt(0.6) * z[TRUE[i]] + np.sqrt(0.4) * rng.standard_normal(T)
    c = np.abs(_corr(x))
    c_raw = _corr(x)
    w_raw, cross_raw = _within_cross(c_raw)
    w_abs, cross_abs = _within_cross(c)
    ks = [3, 5, 10, 20, 40]
    aris, comps = [], []
    for k in ks:
        g = _knn_graph(c, k)
        lab, _ = spectral(g, seed=33)
        nc = connected_components(csr_matrix(g), directed=False)[0]
        aris.append(ari(lab, TRUE))
        comps.append(int(nc))
    lab_full, _ = spectral(c, seed=33)
    return {
        "within_raw_corr": w_raw, "cross_raw_corr": cross_raw,
        "within_abs_corr": w_abs, "cross_abs_corr": cross_abs,
        "ks": ks, "knn_ari": aris, "knn_components": comps,
        "full_ari": ari(lab_full, TRUE), "corr": c,
    }


def exp4_contamination(rng):
    z = rng.standard_normal((GROUPS + 1, T))
    x = np.empty((N, T))
    for i in range(N):
        x[i] = np.sqrt(0.06) * z[GROUPS] + np.sqrt(0.34) * z[TRUE[i]] + np.sqrt(0.60) * rng.standard_normal(T)
    clean = x.copy()
    jump = rng.standard_normal(T) * 5.0
    bad = rng.random(T) < 0.05
    jump[~bad] = 0.0
    x = x + jump[None, :]
    sd = np.sqrt((x ** 2).mean(axis=1, keepdims=True))
    wins = np.clip(x, -2.0 * sd, 2.0 * sd)
    c0, c1, c2 = np.abs(_corr(clean)), np.abs(_corr(x)), np.abs(_corr(wins))
    l0, _ = spectral(c0, seed=44)
    l1, _ = spectral(c1, seed=44)
    l2, _ = spectral(c2, seed=44)
    w0, x0 = _within_cross(c0)
    w1, x1 = _within_cross(c1)
    w2, x2 = _within_cross(c2)
    return {
        "clean_within": w0, "clean_cross": x0, "dirty_within": w1, "dirty_cross": x1,
        "wins_within": w2, "wins_cross": x2,
        "ari_clean": ari(l0, TRUE), "ari_dirty": ari(l1, TRUE), "ari_wins": ari(l2, TRUE),
        "ari_vs_clean": ari(l1, l0), "n_jump_days": int(bad.sum()),
        "c_dirty": c1, "c_wins": c2,
    }


def exp5_split(rng):
    out = {}
    for rho in (0.06, 0.60):
        z = rng.standard_normal((GROUPS, T))
        x = np.empty((N, T))
        for i in range(N):
            x[i] = np.sqrt(rho) * z[TRUE[i]] + np.sqrt(1 - rho) * rng.standard_normal(T)
        labs, gaps = [], []
        for lo, hi in ((0, T // 2), (T // 2, T)):
            c = np.abs(_corr(x[:, lo:hi]))
            lab, eig = spectral(c, seed=55)
            labs.append(lab)
            gaps.append(float(eig[2] - eig[1]))
        ari_first, ari_second = ari(labs[0], TRUE), ari(labs[1], TRUE)
        out[f"rho_{rho:.2f}"] = {
            "ari_first": ari_first, "ari_second": ari_second,
            "ari_half_vs_half": ari(labs[0], labs[1]),
            "eigengap_first": gaps[0], "eigengap_second": gaps[1],
        }
    return out


def main():
    rng = np.random.default_rng(SEED)
    e1 = exp1_linear(rng)
    e2 = exp2_volatility(rng)
    e3 = exp3_signs(rng)
    e4 = exp4_contamination(rng)
    e5 = exp5_split(rng)

    # 图1：线性块相关的相似度矩阵 + 四种方法
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    im = ax[0].imshow(e1["corr"], cmap="magma", vmin=0, vmax=1)
    ax[0].set_title(f"块内绝对相关 {e1['within_abs_corr']:.2f} 的相似度矩阵")
    fig.colorbar(im, ax=ax[0], fraction=0.046)
    names = ["谱聚类", "Spearman\n谱聚类", "PCA+\nk-means", "原始收益\nk-means"]
    vals = [e1["ari_spectral"], e1["ari_spearman_spectral"], e1["ari_pca_kmeans"], e1["ari_raw_kmeans"]]
    bars = ax[1].bar(names, vals, color=["#c8a44a", "#7fa6c9", "#9e9e9e", "#9e9e9e"])
    ax[1].set_ylim(0, 1.05)
    ax[1].set_ylabel("调整兰德指数 ARI")
    ax[1].set_title("同一份数据，方法差多少")
    for b, v in zip(bars, vals):
        ax[1].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
    _save(fig, "fig01_linear_blocks.png")

    # 图2：波动共振在原始相关里消失
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.0))
    for a, mat, title in ((ax[0], e2["c_raw"], "原始收益 |Pearson|"),
                          (ax[1], e2["c_abs"], "绝对收益相关"),
                          (ax[2], e2["c_abs"] - e2["c_raw"], "差值")):
        im = a.imshow(mat, cmap="magma", vmin=0, vmax=1 if a is not ax[2] else 0.8)
        a.set_title(title)
        fig.colorbar(im, ax=a, fraction=0.046)
    fig.suptitle(f"块内原始相关 {e2['within_raw_corr']:.3f} / 绝对收益相关 {e2['within_abs_corr']:.3f}")
    _save(fig, "fig02_volatility_comovement.png")

    # 图3：kNN 图的连边数陷阱
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(e3["ks"], e3["knn_ari"], "o-", color="#c8a44a", label="kNN 图")
    ax[0].axhline(e3["full_ari"], ls="--", color="#7fa6c9", label=f"全连接 {e3['full_ari']:.3f}")
    ax[0].set_xlabel("每个节点保留的近邻数 k")
    ax[0].set_ylabel("ARI")
    ax[0].legend()
    ax[0].set_title("图太稀疏，谱嵌入学不到块结构")
    ax[1].plot(e3["ks"], e3["knn_components"], "s-", color="#c46a5a")
    ax[1].axhline(1, ls="--", color="#888888")
    ax[1].set_xlabel("每个节点保留的近邻数 k")
    ax[1].set_ylabel("连通分量数")
    ax[1].set_title("k 太小时图先断开")
    _save(fig, "fig03_knn_graph.png")

    # 图4：共同跳跃污染
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.0))
    for a, mat, title in ((ax[0], e4["c_dirty"], "污染后 |Pearson|"),
                          (ax[1], e4["c_wins"], "缩尾后 |Pearson|"),
                          (ax[2], np.zeros((N, N)), "ARI 对比")):
        if title == "ARI 对比":
            names = ["干净", "污染", "缩尾"]
            vals = [e4["ari_clean"], e4["ari_dirty"], e4["ari_wins"]]
            bars = a.bar(names, vals, color=["#7fa6c9", "#c46a5a", "#c8a44a"])
            a.set_ylim(0, 1.05)
            for b, v in zip(bars, vals):
                a.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
            a.set_title(title)
        else:
            im = a.imshow(mat, cmap="magma", vmin=0, vmax=1)
            a.set_title(title)
            fig.colorbar(im, ax=a, fraction=0.046)
    fig.suptitle(f"共同跳跃 {e4['n_jump_days']} 天：块内块外相关被同时抬高")
    _save(fig, "fig04_contamination.png")

    # 图5：分半稳定性
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    xs = [0.06, 0.60]
    w = 0.25
    a1 = [e5["rho_0.06"]["ari_first"], e5["rho_0.60"]["ari_first"]]
    a2 = [e5["rho_0.06"]["ari_second"], e5["rho_0.60"]["ari_second"]]
    a3 = [e5["rho_0.06"]["ari_half_vs_half"], e5["rho_0.60"]["ari_half_vs_half"]]
    for off, vals, lab, col in ((-w, a1, "前半 vs 真值", "#c8a44a"),
                                (0, a2, "后半 vs 真值", "#7fa6c9"),
                                (w, a3, "前半 vs 后半", "#c46a5a")):
        bars = ax.bar(np.array(xs) + off, vals, width=w, label=lab, color=col)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(xs, ["块内相关 0.06", "块内相关 0.60"])
    ax.set_ylabel("ARI")
    ax.set_ylim(0, 1.15)
    ax.legend()
    ax.set_title("弱信号下，前后半样本连分组都对不上")
    _save(fig, "fig05_split_stability.png")

    for key in ("corr", "c_raw", "c_abs", "c_dirty", "c_wins"):
        for d in (e1, e2, e3, e4):
            if key in d:
                d.pop(key)
    res = {"exp1_linear": e1, "exp2_volatility": e2, "exp3_signs": e3,
           "exp4_contamination": e4, "exp5_split": e5}
    res = _clean(res)
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

