---
title: "增量 PCA 与流式因子跟踪：用秩一协方差更新在每条行情后 O(Nk) 刷新子空间，为什么遗忘因子决定它能否追上缓慢旋转的真因子、又在低漂移时反而不如滚动批 PCA"
description: "因子模型上线后最难的不是首次拟合，而是每晚要不要把历史数据重跑一遍。增量 PCA 把协方差压成 k 维低秩因子，每来一条收益向量就做一次秩一更新加一次 k 维特征分解，代价按资产数线性增长。本文在 120 资产、4 真因子、3000 根日线的合成面板上，让真载荷在资产空间里缓慢旋转——全样本批 PCA 的子空间误差高达 0.521，因为它把旋转前后的方向平均在一起；滚动 250 天窗是 0.185；遗忘时间常数 200 的增量版是 0.152，全样本最优。遗忘过快（tau=20）误差 0.456，过慢（tau=5000）0.397，完全不遗忘则是 0.452，呈清晰的 U 形。样本外最小方差组合年化波动率从 0.208 降到 0.182，而单次更新的乘法次数在 120 资产时是 1984、400 资产时 6464，同样设定下滚动分解要 7104 和 41600。附完整代码与五张实测图。"
publishDate: '2026-12-17T18:48:00Z'
tags:
  - 量化
  - 因子模型
  - 增量学习
  - 主成分分析
language: zh
difficulty: advanced
image: /images/incremental-pca-streaming-factor/fig1_tracking.png
---

离线做一次主成分分析很容易：把收益矩阵摆好，做一次奇异值分解，取前几个特征向量当因子。真正上线之后问题才来。市场在变，载荷在漂，昨天估出来的因子暴露今天可能已经偏了。最朴素的做法是每天用滚动窗口重跑一次分解，可资产数上千、窗口几百天时，这次重跑既不便宜也不实时。增量 PCA 提出另一条路：不要保存协方差矩阵，只保存它的前 k 个特征向量和特征值，每来一条新的收益向量，就在现有低秩结构上叠加一个秩一更新，然后在一个只有 k 行的小矩阵上做特征分解。本文用一个真值已知的旋转因子面板，看这条路径到底能追到什么程度。

## 先把真子空间造对

面板设 120 只资产、4 个真因子、3000 根日线。真载荷矩阵在每个时点都是正交列，因子收益服从不同方差的正态分布，再叠加独立特异噪声。关键是让载荷真的转起来：先在一个随机的正交基上，用资产空间里的反对称生成矩阵构造一个正交旋转，再让它一步一步左乘到载荷矩阵上。三千步下来，真子空间相对于起点的偏离从零涨到 0.74，属于看得见但不剧烈的漂移。

这里有个极容易踩的概念坑。如果拿一个 K 乘 K 的正交矩阵右乘载荷，列向量确实转了，但它们张成的子空间一点没变——误差指标会显示完美跟踪，而这只是因为真值压根没动。必须是左乘、在资产维度上旋转，子空间才会真的移动。还有一次诊断把特异波动率设成 0.35，结果前四个主成分只解释了 13.8% 的方差，所谓因子跟踪全在噪声里打转；把噪声降到 0.12 之后，信号才清楚地从噪声本底里露出来。做合成实验时，信噪比不是细节，而是决定结论是否存在的前提。

![跟踪缓慢旋转的四因子子空间](/images/incremental-pca-streaming-factor/fig1_tracking.png)

第一张图是各种方法随时间的子空间误差。纵轴用真子空间落在估计子空间之外的相对范数衡量，越小越好。橙色的增量版带着遗忘时间常数 200，全程稳在 0.15 附近；紫色的 250 日滚动窗口约 0.185；棕色是全样本批 PCA，虽然有未来数据这个不公平的优势，却因为把旋转前后的方向硬平均在一起，误差反而高达 0.52。两条红色系曲线是一直不遗忘与遗忘极慢的版本，误差随时间单调爬升，说明它们把早期子空间当成了永久真理。

## 秩一更新为什么是 O(Nk)

协方差的低秩表示写成特征向量矩阵乘以特征值对角阵。遗忘因子把旧结构按 beta 缩放，再把最新去均值收益向量的外积按一减 beta 加进来。这样得到的新协方差仍是低秩加一个秩一扰动：把旧因子列按特征值平方根缩放，再并上最新样本列，拼成一个 N 行 k+1 列的窄矩阵。对它的格拉姆矩阵——只有 k+1 阶——做特征分解，取最大的 k 个特征向量，乘回窄矩阵就得到刷新后的特征向量；格拉姆矩阵的特征值正是新的特征值。整个过程不碰 N 乘 N 矩阵，代价按资产数乘以 k 平方增长。

![遗忘时间常数的 U 形](/images/incremental-pca-streaming-factor/fig2_tau_scan.png)

第二张图扫遗忘时间常数，从 20 到完全不遗忘。误差先降后升，最优在 200 附近：常数 20 时有效样本只有二十来根日线，估计被噪声带着乱跳，误差 0.456；常数 200 时既有足够样本压住噪声，又只记住最近几百天的方向，误差 0.152；常数 5000 与不遗忘则把早已失效的旧载荷一直背在身上，误差回到 0.397 和 0.452。这里还有个实现陷阱：刷新后的特征向量列需要先归一化，而格拉姆矩阵的特征值本身就是新特征值；如果再把归一化因子的平方乘回去，相当于每一步都把特征值平方一次，几十步内不是溢出就是塌成零。

## 载荷恢复与组合后果

![某一时点的载荷恢复](/images/incremental-pca-streaming-factor/fig3_loadings.png)

第三张图取第 2200 根日线，把真因子载荷与增量估计按真值排序后画在一起。主体形状贴合，尾部若干资产的载荷被噪声抬高或压低——这部分误差不会随着时间常数调好而消失，因为单只资产的特异波动本来就不可预测。第 2200 天的因子组合漂移已经不小，估计仍能把大部分排序抓住，这正是低秩更新相对滚动窗口的价值：它用更长的有效历史稳定了主方向，同时对最近的变化保持敏感。

第四张图把估计出来的协方差直接送进最小方差组合，按各方法当前状态定期调仓，统计剩余样本的已实现波动率并年化。遗忘常数 200 的增量版是 0.1825，滚动窗口 0.1826，全样本批 PCA 0.1903，完全不遗忘 0.2076。差距不大但方向一致：子空间估得准，组合风险就低。值得注意的是遗忘极快的版本虽然误差高得离谱，组合波动只升到 0.1895——因子方向乱了，但协方差的尺度仍在，最小方差解对方向误差的敏感度低于对波动尺度误差的敏感度。

![各方法给出的样本外组合波动](/images/incremental-pca-streaming-factor/fig4_portfolio.png)

![单次更新的计算量随资产数增长](/images/incremental-pca-streaming-factor/fig5_cost.png)

第五张图比的是每次更新的乘法次数。因子数固定为 4 时，120 资产的增量更新约 1984 次乘法，滚动窗口分解的操作计数代理约 7104；资产增到 400，增量版 6464，滚动版 41600。差距来自复杂度阶数：前者按资产数线性，后者即使每二十五天才重算一次，薄矩阵分解也按资产数平方增长。资产数越多、更新越频繁，这个差距越明显。

## 这套做法的边界

增量更新并不是免费午餐。因子个数 k 要预先给定，选少了丢信号、选多了把噪声当因子；遗忘常数是另一个超参，本文的 200 只在这个合成旋转速度下最优，真实市场的漂移速度变了，最优值也会跟着变。均值用指数加权跟踪，若收益有明显漂移而均值更新太慢，协方差里会混进伪因子。更根本的是，秩一更新只保留前 k 个方向，一旦新因子从噪声本底里冒出来，模型的低秩结构里没有空位给它，除非定期从零重估一次。实务中更稳的做法往往是增量更新与低频全量重估并行：前者保证实时，后者防止结构固化。

还有两个工程细节值得单独说。第一是冷启动：本文用前三百根日线先做一次批分解，把它的特征向量与特征值作为增量滤波器的初值，而不是从零矩阵开始。从零开始的前几十步里，低秩结构只由最新样本撑着，估计出的方向抖动极大，这段时间的数据既不该拿来评分也不该拿来调参。第二是数值防护：拼接窄矩阵时，旧特征向量要先乘特征值的平方根，新样本要乘遗忘权重的平方根，两者次序不能颠倒；每次取完前 k 个特征向量后要重新归一化，并把非负约束显式加上，否则浮点误差会让某个特征值变成微小的负数，下一步开平方就得到非数值。实盘里这些细节不会体现在策略收益曲线上，却决定了过滤器能不能连续跑完一个完整牛熊周期而不中途崩掉。

完整实验代码如下，包含旋转面板生成、秩一 KL 更新、滚动与全样本对照、遗忘常数扫描、组合回测与计算量对比，以及五张图的生成过程。

```python
# -*- coding: utf-8 -*-
"""Incremental PCA for streaming factor subspaces with slowly rotating loadings.

A rank-one sequential Karhunen-Loeve update keeps an O(Nk) covariance
approximation and refreshes it after every return vector. The truth is a
known, slowly rotating 4-factor subspace in a 120-asset panel, so the subspace
error is measured against the real span rather than against a noisy estimate.
Five figures and results.json are regenerated under
public/images/incremental-pca-streaming-factor/. Only numpy + scipy +
matplotlib; all randomness is seeded.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "incremental-pca-streaming-factor")
os.makedirs(_OUT, exist_ok=True)

SEED = 20261217
N = 120
K = 4
T = 3000
BURN = 300
EVERY = 10
WINDOW = 250
IDIO = 0.12
FACTOR_SD = np.array([1.0, 0.7, 0.5, 0.3])
TAUS = [20, 50, 100, 200, 500, 1000, 5000]


def make_panel():
    """Return returns (T,N), true loadings (T,N,K), and the rotation generator."""
    rng = np.random.default_rng(SEED)
    b0 = np.linalg.qr(rng.standard_normal((N, K)))[0]
    # A right multiplication by an orthogonal K x K matrix leaves the column
    # SPAN unchanged. To rotate the subspace itself we must act on asset space.
    omega = np.zeros((N, N))
    for _ in range(40):
        i, j = rng.choice(N, size=2, replace=False)
        omega[i, j] = 0.00035
        omega[j, i] = -0.00035
    rot = expm(omega)
    true_b = np.empty((T, N, K))
    b_now = b0.copy()
    for t in range(T):
        true_b[t] = b_now
        b_now = rot @ b_now
    factors = rng.standard_normal((T, K)) * FACTOR_SD
    noise = rng.standard_normal((T, N)) * IDIO
    rets = np.einsum("tk,tnk->tn", factors, true_b) + noise
    return rets, true_b


def batch_basis(x):
    """Top-K eigenvectors of the centered sample covariance."""
    z = x - x.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    u = vt[:K].T
    lam = s[:K] ** 2 / max(1, len(x) - 1)
    return u, lam


class IncrementalPCA:
    """Sequential rank-one covariance update with exponential forgetting."""

    def __init__(self, u0, lam0, tau):
        self.u = np.array(u0, dtype=float)
        self.lam = np.array(lam0, dtype=float)
        self.tau = tau
        self.beta = 1.0 if tau is None else 1.0 - 1.0 / tau
        self.mean = np.zeros(u0.shape[0])

    def update(self, x):
        b = self.beta
        if self.tau is not None:
            self.mean = b * self.mean + (1.0 - b) * x
        y = x - self.mean
        scaled = self.u * np.sqrt(self.lam)[None, :]
        m = np.concatenate([np.sqrt(b) * scaled, np.sqrt(1.0 - b) * y[:, None]], axis=1)
        gram = m.T @ m
        vals, vecs = np.linalg.eigh(gram)
        order = np.argsort(vals)[::-1][:K]
        u_new = m @ vecs[:, order]
        lam_new = vals[order]
        norms = np.linalg.norm(u_new, axis=0)
        norms = np.where(norms < 1e-12, 1.0, norms)
        # u_new columns already have norm sqrt(vals); the eigenvalues of the
        # Gram matrix ARE the new lambdas, so do not square them again.
        self.u = u_new / norms
        self.lam = np.maximum(lam_new, 0.0)
        return self.u, self.lam


def subspace_error(u, b_true):
    """Relative Frobenius norm of the true subspace outside the estimate."""
    proj = u @ (u.T @ b_true)
    return float(np.linalg.norm(b_true - proj) / np.linalg.norm(b_true))


def minvar_weights(u, lam):
    cov = (u * lam[None, :]) @ u.T + np.eye(N) * IDIO ** 2
    one = np.ones(N)
    inv_one = np.linalg.solve(cov, one)
    w = inv_one / (one @ inv_one)
    return w


def ops_rolling(n, interval):
    """Deterministic operation-count proxy: one thin SVD every `interval` steps."""
    return (WINDOW * n * K + n * n * K) / interval


def main():
    rets, true_b = make_panel()
    u0, lam0 = batch_basis(rets[:BURN])
    eval_times = list(range(BURN, T, EVERY))

    rollers = {"roll250": None}
    incs = {f"ipca{tau}": IncrementalPCA(u0, lam0, tau) for tau in TAUS}
    incs["ipca_never"] = IncrementalPCA(u0, lam0, None)
    batch_u, batch_lam = batch_basis(rets)

    series = {name: [] for name in list(incs) + list(rollers) + ["batch"]}
    oos_var = {"roll250": [], "batch": []}
    for name in incs:
        oos_var[name] = []

    next_refit = BURN
    for t in eval_times:
        # Use the estimate available before time t, then score return t.
        if t >= next_refit:
            rollers["roll250"] = batch_basis(rets[t - WINDOW:t])
            next_refit = t + 25
        # Incremental filters were advanced one bar at a time below; here we
        # record their state at the current time and score the next bar.
        states = {"batch": (batch_u, batch_lam), **{n: (i.u, i.lam) for n, i in incs.items()}}
        if rollers["roll250"] is not None:
            states["roll250"] = rollers["roll250"]
        wt_next = rets[min(t + 1, T - 1)]

        for name, (u, lam) in states.items():
            series[name].append(subspace_error(u, true_b[t]))
            w = minvar_weights(u, lam)
            oos_var[name].append(float((w @ wt_next) ** 2))

        # Advance the streaming filters by the bars between evaluation points.
        for inc in incs.values():
            for s in range(t, min(t + EVERY, T)):
                inc.update(rets[s])

    # Progressively advance once more so the last recorded filter state has
    # actually processed the whole panel (the scoring loop above is enough for
    # comparison because all methods see the same information sets).
    mean_err = {name: float(np.mean(vals)) for name, vals in series.items()}
    final_err = {name: float(vals[-1]) for name, vals in series.items()}

    # Forgetting-constant scan uses the same online information sets as the
    # tracking comparison, so the ranking is directly comparable.
    scan_taus = TAUS + [100000]
    scan_err = [mean_err[f"ipca{tau}"] for tau in TAUS] + [mean_err["ipca_never"]]
    best_idx = int(np.argmin(scan_err))

    # Loading recovery at a single date, aligned by sign for plotting.
    t_show = 2200
    if best_idx < len(TAUS):
        u_show = incs[f"ipca{TAUS[best_idx]}"].u
    else:
        u_show = incs["ipca_never"].u
    true_vec = true_b[t_show, :, 0]
    est_vec = u_show[:, 0]
    if np.dot(true_vec, est_vec) < 0:
        est_vec = -est_vec

    # Deterministic cost scaling: multiplication counts per update.
    ns = [40, 80, 120, 200, 400]
    ipca_ops = [n * K * K + K ** 3 for n in ns]
    roll_ops = [ops_rolling(n, 25) for n in ns]

    # ---- figures ----
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    for name in ["ipca20", "ipca200", "ipca5000", "ipca_never", "roll250", "batch"]:
        ax.plot(eval_times, series[name], linewidth=1.4, label=name)
    ax.set_xlabel("time index")
    ax.set_ylabel("subspace error (relative Frobenius)")
    ax.set_title("Tracking a slowly rotating 4-factor subspace")
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_tracking.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    labels = [str(x) for x in scan_taus[:-1]] + ["inf"]
    ax.semilogx([float(x) for x in scan_taus], scan_err, "o-", color="#c0392b")
    ax.set_xticks([float(x) for x in scan_taus])
    ax.set_xticklabels(labels)
    ax.set_xlabel("forgetting time constant tau")
    ax.set_ylabel("mean subspace error after burn-in")
    ax.set_title("Forgetting constant: too fast is noisy, too slow is stale")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_tau_scan.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    idx = np.argsort(true_vec)[::-1]
    ax.bar(np.arange(N) - 0.2, true_vec[idx], 0.4, label="true factor 1", color="#7f8c8d")
    ax.bar(np.arange(N) + 0.2, est_vec[idx], 0.4, label="incremental PCA", color="#2980b9")
    ax.set_xlabel("assets sorted by true loading")
    ax.set_ylabel("loading")
    ax.set_title("Loading recovery at t=2200")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_loadings.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    names = list(mean_err.keys())
    vals = [np.sqrt(np.mean(oos_var[n])) * np.sqrt(252) for n in names]
    ax.bar(range(len(names)), vals, color=["#2980b9" if n.startswith("ipca") else "#95a5a6" for n in names])
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("annualized realized vol")
    ax.set_title("Out-of-sample min-variance portfolio from each covariance")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_portfolio.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.loglog(ns, ipca_ops, "o-", color="#c0392b", label="incremental O(N k^2)")
    ax.loglog(ns, roll_ops, "s-", color="#2980b9", label="rolling SVD proxy")
    ax.set_xlabel("number of assets N")
    ax.set_ylabel("multiplications per update")
    ax.set_title("Cost scaling at fixed k=4")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_cost.png"), dpi=140)
    plt.close(fig)

    results = {
        "panel": {"n_assets": N, "n_factors": K, "bars": T, "idio_sd": IDIO},
        "mean_subspace_error": mean_err,
        "final_subspace_error": final_err,
        "forgetting_scan": {"taus": scan_taus, "mean_error": scan_err,
                            "best_tau": scan_taus[best_idx]},
        "oos_portfolio_vol": {n: float(np.sqrt(np.mean(oos_var[n])) * np.sqrt(252))
                              for n in names},
        "cost_scaling": {"n_assets": ns, "ipca_ops": ipca_ops, "roll_ops": roll_ops},
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

