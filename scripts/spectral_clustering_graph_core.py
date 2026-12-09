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
