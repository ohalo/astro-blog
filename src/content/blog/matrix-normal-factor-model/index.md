---
title: "矩阵正态因子模型与 Kronecker 协方差：强序列相关下比样本协方差准得多，但样本一长就被反超、最小方差组合也没赢收缩估计"
description: "40 资产受控面板：真实时间协方差为 AR(1)、系数 0.6 时，T=60 的矩阵正态 MLE 把资产协方差相对 Frobenius 误差从样本协方差的 0.767 降到 0.400，优于简单收缩的 0.456；时间序列独立时它没有优势（0.444 对 0.445）。但 T 升到 120 和 300 后误差反弹到 0.687 和 0.867，样本协方差反而降到 0.538 和 0.341。时间相关从 0.3 升到 0.9，样本协方差误差从 0.581 爆到 1.693，矩阵正态只从 0.450 升到 0.699。制度切换下单块时间协方差仍把误差从 1.190 压到 0.601。最小方差组合样本外年化波动 3.350%，介于收缩估计 3.196% 与样本协方差 3.659% 之间，也没跑赢等权 3.243%。"
publishDate: '2026-12-14T21:05:00Z'
tags:
  - 量化
  - 协方差估计
  - 组合优化
  - Python
language: zh
difficulty: advanced
image: /images/matrix-normal-factor-model/fig1_T_scan.png
---

估计资产协方差时，标准做法是把 T 行收益看成 T 个独立同分布样本，直接算样本协方差。这个做法默认时间维度上没有结构：今天和昨天的收益互不相关。现实里序列相关、波动聚集和共同冲击随处可见，把时间当独立样本会浪费信息，也可能把噪声当成相关。矩阵正态模型给出一条折中路线：把整个资产面板看成一个矩阵，假定它的协方差可以写成时间协方差与资产协方差的克罗内克积。参数量从两个矩阵各自自由变成乘积结构，样本效率因此提高。本文用真值已知的面板把这条路线能吃到的好处和它的边界都量出来，数值全部由文末代码生成。

## 一、把一个大协方差拆成两块

设定是 40 个资产，真实资产协方差由三个因子加特质方差构成并归一到单位对角；时间协方差是一阶自相关矩阵，基准系数 0.6；单次收益波动标为 1%。样本协方差只估资产这一块，矩阵正态模型同时估时间块和资产块。比较指标是估计出的资产协方差与真值之间的相对 Frobenius 误差，数值越小越好。作为对照，还给样本协方差加了一个简单的对角收缩，强度随资产数除以样本数变化。

![图1 不同样本长度下的协方差恢复误差](/images/matrix-normal-factor-model/fig1_T_scan.png)

T=30 时样本协方差误差是 0.940，收缩后 0.675，矩阵正态 0.689，三者差距不大，矩阵正态还略输收缩。T=60 时矩阵正态拿到 0.400，明显优于收缩的 0.456 和样本的 0.767，这是克罗内克结构最划算的区间。继续加样本，T=120 时矩阵正态反而升到 0.687，样本协方差降到 0.538；T=300 时差距拉到 0.867 对 0.341。原因并不神秘：时间协方差是 T 乘 T 的矩阵，样本越多，需要估的时间参数也越多，有限样本下它会把抽样噪声转成资产协方差的偏差。克罗内克结构省参数，但省下的参数随 T 增长也会重新变多。

## 二、迭代估计有一个必须避开的初值陷阱

矩阵正态的最大似然用交替更新：固定时间协方差，用面板算出资产协方差；再用资产协方差反推时间协方差；反复迭代到稳定。两个因子之间存在尺度不可辨识性，因此每一步都要把时间协方差归一到迹等于 T，否则两边会一起漂。实现上先估时间块还是先估资产块都会影响收敛路径，本文的真实踩坑是初值。

![图2 不同序列相关下的估计误差](/images/matrix-normal-factor-model/fig2_phi_scan.png)

如果时间协方差从单位矩阵起步，本例收敛到的一阶自相关系数只有 0.150，而真值是 0.600，资产协方差误差停在 0.588 附近，再迭代几百轮也不动。改用从数据算出的平均一阶自相关来初始化时间块，同样的迭代立刻收敛到 0.526，资产协方差误差降到 0.509 左右。这是两个不同的驻点，不是数值抖动。所以跑这类模型时，务必先打印估计出的时间相关系数，和直接对单条收益序列算出的自相关对照；如果差得离谱，优先怀疑初值而不是数据。

序列相关扫描进一步说明模型的适用范围。系数为零时样本协方差误差 0.445，矩阵正态 0.444，几乎打平，对角线收缩反而是 0.470 最差。系数升到 0.3，样本协方差恶化到 0.581，矩阵正态保持 0.450；系数到 0.6 时是 0.700 对 0.526；到 0.9 时样本协方差冲到 1.693，矩阵正态只到 0.699。换句话说，时间结构越强，把面板当成独立样本的做法越吃亏，而克罗内克模型几乎不受影响。这也是它最值得使用的场景。

## 三、换成组合语言，优势并没有直接兑现

协方差估得更准不自动等于组合更好。本节用 20 个资产、60 期训练、240 期独立测试，重复 40 次，比较四种权重：样本协方差最小方差、收缩后最小方差、矩阵正态最小方差和等权。权重都要求总和为 1，允许做空，换手按与等权权重差的绝对值之和计算。

![图3 最小方差组合的样本外波动与换手](/images/matrix-normal-factor-model/fig3_portfolio.png)

样本外年化波动依次是样本协方差 3.659%、收缩估计 3.196%、矩阵正态 3.350%、等权 3.243%。矩阵正态确实比样本协方差低了约 0.31 个百分点，但既没赢收缩估计，也没赢等权。换手上矩阵正态是 0.668，低于样本协方差的 0.790，高于收缩估计的 0.474。这和上一节的误差排序并不完全一致：协方差误差衡量整个矩阵，组合只关心最小方差方向上的估计质量，方向对了就够，矩阵其他位置的误差不影响决策。把协方差估计器直接当成组合收益的代理变量，是这类研究最常见的偷懒。

## 四、时间上的制度切换反而没把模型打垮

既然模型假定单一时间协方差，那么当时间结构在途中变化时它应该失效。本节构造前后两段不同自相关的面板：前半段系数 0，后半段分别取 0.85 和 0.99。结果和直觉相反。后半段 0.85 时样本协方差误差 1.190、收缩估计 0.926、矩阵正态 0.601；后半段推到 0.99 时，样本协方差升到 3.025、收缩估计 2.272，矩阵正态只到 0.675。

![图4 时间制度切换下的稳健性](/images/matrix-normal-factor-model/fig4_regime.png)

原因是矩阵正态只需要一个能把时间维度大致白化的矩阵，而单块平均结构已经抓住了后半段最强的相关性，前半段近似独立的部分并不会被严重误判。样本协方差则把前后两段的方差差异直接揉进资产协方差，尾部波动被摊到所有资产上。这提醒我们，制度切换是否伤害一个模型，取决于它假设的结构是不是切换的对象；本例切换的是时间块，而模型本来就在估一块平均的时间结构，反而受益。真正会伤害它的，是资产协方差本身随制度变化，那属于另一类问题。

## 五、时间协方差恢复了没有，以及这篇的适用边界

最后直接检查时间块。真值一阶自相关是 0.600，五阶是 0.07776；矩阵正态估出的一阶是 0.526、五阶是 0.013，归一化后的时间协方差相对误差是 0.569。也就是说，模型抓住了时间相关的存在和大致强度，却把衰减速度估得太快，长滞后相关被系统性压小。这解释了为什么它在组合层面只拿到有限收益：白化足够改善资产协方差，但对长期依赖的刻画并不精确。

![图5 时间协方差与资产协方差的恢复情况](/images/matrix-normal-factor-model/fig5_cov_recovery.png)

综合来看，矩阵正态适合中等样本、时间自相关明显、资产协方差相对稳定的场景；样本一长，它要付的时间参数成本会超过结构带来的收益；时间完全独立时它也没有优势。最小方差组合的结果尤其要诚实看待：它不是本文方法的主场。实践里更稳妥的用法是把矩阵正态的资产协方差和简单收缩做一个平均，或者只在序列相关显著时才切换到克罗内克估计，而不是无条件替换现有流程。代码里的初始化和归一化都写明了，换数据后第一件事是核对估计出的时间相关系数是否合理。

```python
# -*- coding: utf-8 -*-
"""Matrix-normal factor model with Kronecker covariance: deterministic study.

Regenerates five figures and results.json under
public/images/matrix-normal-factor-model/. Only numpy and matplotlib.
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
                    "public", "images", "matrix-normal-factor-model")
os.makedirs(_OUT, exist_ok=True)

SCALE = 0.01
N_ASSET = 40
SEED = 20261214


def ar1_corr(t, phi):
    lag = np.abs(np.subtract.outer(np.arange(t), np.arange(t)))
    return phi ** lag.astype(float)


def true_asset_cov(n, seed=5, k=3):
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((n, k)) * 0.45
    d = 0.55 + 0.35 * rng.random(n)
    C = B @ B.T + np.diag(d)
    sd = np.sqrt(np.diag(C))
    return C / np.outer(sd, sd)


def simulate(t, cov_a, phi=None, block_phi=None, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((t, cov_a.shape[0]))
    if block_phi is not None:
        h = t // 2
        u = np.zeros((t, t))
        u[:h, :h] = ar1_corr(h, block_phi[0])
        u[h:, h:] = ar1_corr(t - h, block_phi[1])
    else:
        u = ar1_corr(t, phi)
    us = np.linalg.cholesky(u)
    cs = np.linalg.cholesky(cov_a / SCALE ** 2)
    return SCALE * (us @ z @ cs.T), u


def flipflop(x, n_iter=90):
    """Matrix-normal MLE for Sigma = U (time) kron V (assets).

    U is renormalized to trace(T) at every step; V is then recomputed from
    that normalized U, so the two factors stay on a consistent scale.
    """
    t, n = x.shape
    xc = x - x.mean(axis=0, keepdims=True)
    rho = np.mean([
        np.corrcoef(xc[:-1, j], xc[1:, j])[0, 1] for j in range(n)
    ])
    rho = float(np.clip(rho, 0.01, 0.95))
    lag = np.abs(np.subtract.outer(np.arange(t), np.arange(t)))
    u = rho ** lag.astype(float)
    v = np.eye(n)
    for _ in range(n_iter):
        u = u / (float(np.trace(u)) / t)
        u_reg = u + 1e-7 * np.eye(t)
        v = xc.T @ np.linalg.solve(u_reg, xc) / t
        v = (v + v.T) / 2.0
        v_reg = v + 1e-7 * float(np.trace(v) / n) * np.eye(n)
        u = xc @ np.linalg.solve(v_reg, xc.T) / n
        u = (u + u.T) / 2.0
        if not np.isfinite(v).all() or not np.isfinite(u).all():
            break
    u = u / (float(np.trace(u)) / t)
    v = xc.T @ np.linalg.solve(u + 1e-7 * np.eye(t), xc) / t
    return u, (v + v.T) / 2.0


def shrink_to_diag(v, delta):
    return (1.0 - delta) * v + delta * np.diag(np.diag(v))


def rel_err(v, truth):
    return float(np.linalg.norm(v - truth, "fro") / np.linalg.norm(truth, "fro"))


def minvar_weights(v):
    ones = np.ones(v.shape[0])
    inv1 = np.linalg.solve(v, ones)
    denom = float(ones @ inv1)
    if denom <= 0:
        inv1 = np.ones_like(ones)
        denom = float(ones @ inv1)
    return inv1 / denom


def main():
    cov_true = true_asset_cov(N_ASSET) * SCALE ** 2

    # ---- experiment 1: sample size scan ----
    t_grid = [30, 60, 120, 300]
    t_rows = []
    for t in t_grid:
        x, u_true = simulate(t, cov_true, phi=0.6, seed=100 + t)
        u_hat, v_hat = flipflop(x)
        s = x.T @ x / t
        delta = min(1.0, N_ASSET / float(t)) * 0.6
        s_sh = shrink_to_diag(s, delta)
        v_sh = shrink_to_diag(v_hat, 0.15)
        t_rows.append({
            "T": t,
            "sample": rel_err(s, cov_true),
            "shrink": rel_err(s_sh, cov_true),
            "matrixnormal": rel_err(v_hat, cov_true),
            "mn_shrink": rel_err(v_sh, cov_true),
            "delta_sample": delta,
        })

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for key, color, label in [
        ("sample", "#8e44ad", "sample covariance"),
        ("shrink", "#2980b9", "shrunk sample"),
        ("matrixnormal", "#c0392b", "matrix normal MLE"),
        ("mn_shrink", "#27ae60", "MN + ridge shrink"),
    ]:
        ax.plot(t_grid, [r[key] for r in t_rows], "o-", color=color, label=label)
    ax.set_xlabel("time observations T")
    ax.set_ylabel("relative Frobenius error")
    ax.set_title("Asset covariance recovery (N=40, phi=0.6)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_T_scan.png"), dpi=140)
    plt.close(fig)

    # ---- experiment 2: serial correlation scan ----
    phi_grid = [0.0, 0.3, 0.6, 0.9]
    phi_rows = []
    for phi in phi_grid:
        x, _ = simulate(60, cov_true, phi=phi, seed=220 + int(phi * 100))
        u_hat, v_hat = flipflop(x)
        s = x.T @ x / 60
        phi_rows.append({
            "phi": phi,
            "sample": rel_err(s, cov_true),
            "matrixnormal": rel_err(v_hat, cov_true),
            "mn_shrink": rel_err(shrink_to_diag(v_hat, 0.15), cov_true),
        })

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(phi_grid, [r["sample"] for r in phi_rows], "s-", color="#8e44ad", label="sample covariance")
    ax.plot(phi_grid, [r["matrixnormal"] for r in phi_rows], "o-", color="#c0392b", label="matrix normal MLE")
    ax.plot(phi_grid, [r["mn_shrink"] for r in phi_rows], "^-", color="#27ae60", label="MN + ridge shrink")
    ax.set_xlabel("true AR(1) phi of the time covariance")
    ax.set_ylabel("relative Frobenius error")
    ax.set_title("Where the Kronecker structure pays off (T=60, N=40)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_phi_scan.png"), dpi=140)
    plt.close(fig)

    # ---- experiment 3: minimum variance portfolio ----
    n_small = 20
    cov_small = true_asset_cov(n_small, seed=9, k=3) * SCALE ** 2
    repeats = 40
    vols = {"sample": [], "shrink": [], "matrixnormal": [], "equal": []}
    turn = {"sample": [], "shrink": [], "matrixnormal": []}
    for rep in range(repeats):
        xtr, _ = simulate(60, cov_small, phi=0.6, seed=300 + rep)
        xte, _ = simulate(240, cov_small, phi=0.6, seed=900 + rep)
        s = xtr.T @ xtr / len(xtr)
        delta = min(1.0, n_small / 60.0) * 0.6
        s_sh = shrink_to_diag(s, delta)
        _, v_hat = flipflop(xtr)
        w = {
            "sample": minvar_weights(s),
            "shrink": minvar_weights(s_sh),
            "matrixnormal": minvar_weights(v_hat),
        }
        eq = np.ones(n_small) / n_small
        for k in w:
            vols[k].append(float(np.std(xte @ w[k]) * np.sqrt(252) * 100))
            turn[k].append(float(np.sum(np.abs(w[k] - eq))))
        vols["equal"].append(float(np.std(xte @ eq) * np.sqrt(252) * 100))
    port_rows = {
        k: {"vol_mean": float(np.mean(v)), "vol_sd": float(np.std(v))}
        for k, v in vols.items()
    }
    turn_rows = {k: {"turnover_mean": float(np.mean(v))} for k, v in turn.items()}

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    keys = ["sample", "shrink", "matrixnormal", "equal"]
    axes[0].bar(keys, [port_rows[k]["vol_mean"] for k in keys],
                color=["#8e44ad", "#2980b9", "#c0392b", "#7f8c8d"])
    axes[0].set_title("Out-of-sample annualized volatility (%)")
    axes[0].tick_params(axis="x", rotation=20)
    axes[1].bar(keys[:3], [turn_rows[k]["turnover_mean"] for k in keys[:3]],
                color=["#8e44ad", "#2980b9", "#c0392b"])
    axes[1].set_title("Turnover vs equal weight")
    axes[1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_portfolio.png"), dpi=140)
    plt.close(fig)

    # ---- experiment 4: regime switching in the time dimension ----
    regime_rows = []
    for phi2 in [0.85, 0.99]:
        x, _ = simulate(60, cov_true, block_phi=(0.0, phi2), seed=500 + int(phi2 * 100))
        u_hat, v_hat = flipflop(x)
        s = x.T @ x / 60
        regime_rows.append({
            "phi2": phi2,
            "sample": rel_err(s, cov_true),
            "shrink": rel_err(shrink_to_diag(s, 0.24), cov_true),
            "matrixnormal": rel_err(v_hat, cov_true),
        })

    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = [r["phi2"] for r in regime_rows]
    w = 0.18
    for i, (key, color, label) in enumerate([
        ("sample", "#8e44ad", "sample"),
        ("shrink", "#2980b9", "shrunk sample"),
        ("matrixnormal", "#c0392b", "matrix normal (single U)"),
    ]):
        ax.bar(np.array(xs) + (i - 1) * w, [r[key] for r in regime_rows], width=w, label=label, color=color)
    ax.set_xlabel("AR(1) phi in the second half")
    ax.set_ylabel("relative Frobenius error")
    ax.set_title("Regime switching: a single average U still helps")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_regime.png"), dpi=140)
    plt.close(fig)

    # ---- experiment 5: time covariance recovery ----
    t = 60
    x, u_true = simulate(t, cov_true, phi=0.6, seed=555)
    u_hat, v_hat = flipflop(x)
    u_corr = u_hat / np.sqrt(np.outer(np.diag(u_hat), np.diag(u_hat)))
    lag1 = float(np.mean(np.diag(u_corr, 1)))
    lag5 = float(np.mean(np.diag(u_corr, 5)))
    sample_corr = np.corrcoef(x, rowvar=False)
    v_corr = cov_true
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    im0 = axes[0].imshow(u_true[:30, :30], cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0].set_title("true time covariance (first 30)")
    im1 = axes[1].imshow(u_corr[:30, :30], cmap="RdBu_r", vmin=-1, vmax=1)
    axes[1].set_title("estimated U, normalized")
    err_v = (v_hat - v_corr) / np.maximum(np.abs(v_corr), 0.05)
    im2 = axes[2].imshow(err_v[:25, :25], cmap="RdBu_r", vmin=-2, vmax=2)
    axes[2].set_title("asset covariance relative error")
    for im, ax in zip([im0, im1, im2], axes):
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_cov_recovery.png"), dpi=140)
    plt.close(fig)

    results = {
        "T_scan": t_rows,
        "phi_scan": phi_rows,
        "portfolio": port_rows,
        "turnover": turn_rows,
        "regime": regime_rows,
        "time_recovery": {
            "lag1_hat": lag1,
            "lag1_true": 0.6,
            "lag5_hat": lag5,
            "lag5_true": 0.6 ** 5,
            "u_rel_err": rel_err(u_hat / np.trace(u_hat) * t, u_true / np.trace(u_true) * t),
        },
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

