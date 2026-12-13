# -*- coding: utf-8 -*-
"""K 均值资产配置：小样本门槛受控实验。

本文所有数字的唯一来源。固定种子现场生成三簇已知资产，不读外部文件。
簇标签、因子结构与真协方差全部由脚本掌握，因此聚类准不准可以用 ARI 直接验；
所有配置口径共用同一批测试路径，避免把数据差异误读成方法差异。

运行后在 public/images/kmeans-cluster-portfolio-allocation-small-sample/ 写 5 张图与 results.json，
并在标准输出打印同一份 JSON。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "kmeans-cluster-portfolio-allocation-small-sample")
os.makedirs(OUT, exist_ok=True)

K, PER, P = 3, 10, 30
TRUE_LABEL = np.repeat(np.arange(K), PER)
MU = np.array([0.0009, 0.0003, -0.0003])
SF, SI = 0.009, 0.011
TEST_DAYS = 240
N_DATA = 40
TS = [20, 40, 80, 160, 500]
SHRINK = 0.25


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def _panel(seed, total):
    """三簇因子模型：簇内等权因子暴露，仅时间独立性假设。"""
    rng = np.random.default_rng(seed)
    factors = rng.normal(MU, SF, size=(total, K))
    idio = rng.normal(0, SI, size=(total, P))
    return factors[:, TRUE_LABEL] + idio


def _corr(A):
    c = np.corrcoef(A, rowvar=False)
    return np.nan_to_num(c, nan=0.0)


def _features(R, kind):
    """p×d 特征矩阵；同一训练窗口供不同聚类口径比较。"""
    if kind in ("corr", "corr50"):
        a = 0.15 if kind == "corr" else 0.50
        C = (1 - a) * _corr(R) + a * np.eye(P)
        return C
    # 收益主成分：资产为行、时间为列
    Z = R - R.mean(axis=1, keepdims=True)
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    return U[:, :5] * s[:5]


def _kmeans(F, k, seed):
    """ farthest-first 初始化 + Lloyd 迭代；空簇保留旧中心。"""
    rng = np.random.default_rng(seed)
    first = int(rng.integers(len(F)))
    centers = [F[first]]
    while len(centers) < k:
        d2 = np.min(np.stack([np.sum((F - c) ** 2, axis=1) for c in centers], axis=1), axis=1)
        centers.append(F[int(np.argmax(d2))])
    C = np.asarray(centers, dtype=float).copy()
    lab = np.zeros(len(F), dtype=int)
    for _ in range(60):
        d2 = np.stack([np.sum((F - c) ** 2, axis=1) for c in C], axis=1)
        new = np.argmin(d2, axis=1)
        if np.array_equal(new, lab):
            break
        lab = new
        for j in range(k):
            if np.any(lab == j):
                C[j] = F[lab == j].mean(axis=0)
    return lab


def _silhouette_k(F, kmax=6):
    D = np.sqrt(np.maximum(np.sum(F ** 2, axis=1)[:, None]
                           + np.sum(F ** 2, axis=1)[None, :] - 2 * F @ F.T, 0))
    np.fill_diagonal(D, 0.0)
    scores = {}
    for k in range(2, kmax + 1):
        lab = _kmeans(F, k, 5000 + k)
        s = []
        for i in range(len(F)):
            same = (lab == lab[i]); same[i] = False
            a = D[i, same].mean() if same.any() else 0.0
            other = [D[i, lab == j].mean() for j in range(k) if j != lab[i] and np.any(lab == j)]
            b = min(other) if other else a
            s.append(0.0 if max(a, b) == 0 else (b - a) / max(a, b))
        scores[k] = float(np.mean(s))
    best = max(scores, key=scores.get)
    return best, scores


def _ari(a, b):
    a = np.asarray(a); b = np.asarray(b)
    table = np.zeros((a.max() + 1, b.max() + 1), dtype=float)
    for i, j in zip(a, b):
        table[i, j] += 1
    n = len(a)
    def comb(x):
        return x * (x - 1) / 2
    sum_ij = sum(comb(x) for row in table for x in row)
    sum_i = sum(comb(x) for row in table.sum(axis=1) for x in [row])
    sum_j = sum(comb(x) for col in table.sum(axis=0) for x in [col])
    expected = sum_i * sum_j / (n * (n - 1))
    maximum = 0.5 * (sum_i + sum_j)
    return float((sum_ij - expected) / (maximum - expected)) if maximum > expected else 0.0


def _minvar(R, shrink=SHRINK):
    S = np.cov(R, rowvar=False) + 1e-10 * np.eye(R.shape[1])
    S = (1 - shrink) * S + shrink * np.diag(np.diag(S))
    inv1 = np.linalg.solve(S, np.ones(len(S)))
    w = inv1 / inv1.sum()
    return w / np.sum(np.abs(w))


def _cluster_weights(R, lab, oracle=False):
    w = np.zeros(P)
    for j in range(K):
        idx = np.where(lab == j)[0]
        if len(idx) == 0:
            idx = np.arange(j * PER, (j + 1) * PER)
        if oracle:
            sub = _minvar(R[:, idx], shrink=0.05)
        else:
            sub = _minvar(R[:, idx], shrink=0.25)
        w[idx] = sub / K
    return w / np.sum(np.abs(w))


def _perf(test, w):
    r = test @ w
    sh = float(r.mean() / max(r.std(ddof=1), 1e-12) * np.sqrt(252))
    curve = np.cumprod(1 + r)
    mdd = float(np.min(curve / np.maximum.accumulate(curve) - 1))
    return sh, mdd, float(0.5 * np.sum(np.abs(w - 1 / P))), float(1 / np.sum(w ** 2))


def _one_setting(T, d):
    data = _panel(900000 + d * 1000 + T, T + TEST_DAYS)
    train, test = data[:T], data[T:]
    Fc = _features(train, "corr")
    Fp = _features(train, "returns")
    lc = _kmeans(Fc, K, 60000 + d)
    lp = _kmeans(Fp, K, 61000 + d)
    l50 = _kmeans(_features(train, "corr50"), K, 62000 + d)
    khat, _ = _silhouette_k(Fc)
    lc_hat = _kmeans(Fc, khat, 63000 + d)
    w = {
        "EW": np.ones(P) / P,
        "MV": _minvar(train),
        "KMeans-MV": _cluster_weights(train, lc),
        "Oracle-MV": _cluster_weights(train, TRUE_LABEL, oracle=True),
        "KMeans-EW": np.array([1 / P] * P),
    }
    kew = np.zeros(P)
    for j in range(K):
        idx = np.where(lc == j)[0]
        kew[idx] = 1.0 / (K * len(idx))
    w["KMeans-EW"] = kew
    perf = {nm: _perf(test, ww) for nm, ww in w.items()}
    ins = {}
    for nm in w:
        r = train @ w[nm]
        ins[nm] = float(r.mean() / max(r.std(ddof=1), 1e-12) * np.sqrt(252))
    ari = {
        "corr": _ari(lc, TRUE_LABEL),
        "returns": _ari(lp, TRUE_LABEL),
        "corr50": _ari(l50, TRUE_LABEL),
        "chosen_k": _ari(lc_hat, TRUE_LABEL),
    }
    return ari, perf, ins, khat


def _avg(xs):
    return float(np.mean(xs))


def _mean_ci(xs):
    a = np.asarray(xs, dtype=float)
    m = float(a.mean())
    se = float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0
    return m, m - 1.96 * se, m + 1.96 * se


def exp1_ari_vs_T():
    feats = ["corr", "returns", "corr50"]
    out = {"T": TS, "features": feats}
    for f in feats:
        out[f] = []
    for T in TS:
        acc = {f: [] for f in feats}
        for d in range(N_DATA):
            ari, _, _, _ = _one_setting(T, d)
            for f in feats:
                acc[f].append(ari[f])
        for f in feats:
            out[f].append(_avg(acc[f]))
    fig, ax = plt.subplots(figsize=(8, 5))
    for f, label in zip(feats, ["相关距离", "收益主成分", "强收缩相关"]):
        ax.plot(TS, out[f], "o-", label=label)
    ax.axhline(0, color="grey", lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("训练样本长度 T")
    ax.set_ylabel("调整兰德指数 ARI（1=完全命中真实三簇）")
    ax.set_title("小样本里聚类标签几乎与真簇无关，T 越过 80 才站稳")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    _save(fig, "fig1_ari_vs_T.png")
    return out


def exp2_k_selection():
    out = {"T": TS, "mean_k": [], "ari_chosen": [], "freq_k3": []}
    for T in TS:
        ks, aris = [], []
        for d in range(N_DATA):
            ari, _, _, khat = _one_setting(T, d)
            ks.append(khat); aris.append(ari["chosen_k"])
        out["mean_k"].append(_avg(ks))
        out["ari_chosen"].append(_avg(aris))
        out["freq_k3"].append(float(np.mean(np.asarray(ks) == K)))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(TS, out["mean_k"], "o-", label="轮廓系数选中的 K")
    ax.axhline(K, color="grey", ls="--", label="真簇数 3")
    ax.set_xscale("log")
    ax.set_xlabel("训练样本长度 T")
    ax.set_ylabel("选中的簇数")
    ax.set_title("轮廓系数在短样本里选不出三簇结构")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    _save(fig, "fig2_k_selection.png")
    return out


def exp3_oos_sharpe():
    names = ["EW", "MV", "KMeans-MV", "Oracle-MV", "KMeans-EW"]
    out = {"T": TS, "names": names}
    for nm in names:
        out[nm] = []
    out["mdd_kmeans"] = []
    pair_keys = [("KMeans-MV", "MV"), ("KMeans-MV", "EW"), ("Oracle-MV", "EW")]
    for key in pair_keys:
        out["diff_" + key[0] + "_vs_" + key[1]] = []
        out["ci_low_" + key[0] + "_vs_" + key[1]] = []
        out["ci_high_" + key[0] + "_vs_" + key[1]] = []
    for T in TS:
        rows = {nm: [] for nm in names}
        mdd = []
        for d in range(N_DATA):
            _, perf, _, _ = _one_setting(T, d)
            for nm in names:
                rows[nm].append(perf[nm][0])
            mdd.append(perf["KMeans-MV"][1])
        for nm in names:
            out[nm].append(_avg(rows[nm]))
        out["mdd_kmeans"].append(_avg(mdd))
        for a, b in pair_keys:
            m, lo, hi = _mean_ci(np.asarray(rows[a]) - np.asarray(rows[b]))
            out["diff_" + a + "_vs_" + b].append(m)
            out["ci_low_" + a + "_vs_" + b].append(lo)
            out["ci_high_" + a + "_vs_" + b].append(hi)
    fig, ax = plt.subplots(figsize=(8, 5))
    for nm, mk in zip(names, ["o-", "s--", "^-", "v-", "d:"]):
        ax.plot(TS, out[nm], mk, label=nm)
    ax.axhline(0, color="k", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("训练样本长度 T")
    ax.set_ylabel("样本外年化夏普")
    ax.set_title("小样本里分组配置没有稳定赢过等权")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "fig3_oos_sharpe.png")
    return out


def exp4_overfit_gap():
    names = ["MV", "KMeans-MV", "Oracle-MV"]
    out = {"T": TS, "names": names}
    for nm in names:
        out[nm + "_in"] = []
        out[nm + "_oos"] = []
    for T in TS:
        rows = {nm: ([], []) for nm in names}
        for d in range(N_DATA):
            _, perf, ins, _ = _one_setting(T, d)
            for nm in names:
                rows[nm][0].append(ins[nm])
                rows[nm][1].append(perf[nm][0])
        for nm in names:
            out[nm + "_in"].append(_avg(rows[nm][0]))
            out[nm + "_oos"].append(_avg(rows[nm][1]))
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(TS))
    ax.plot(x - 0.2, out["MV_in"], "s--", color="tab:blue", label="MV 样本内")
    ax.plot(x - 0.2, out["MV_oos"], "o-", color="tab:blue", label="MV 样本外")
    ax.plot(x + 0.2, out["KMeans-MV_in"], "s--", color="tab:orange", label="KMeans-MV 样本内")
    ax.plot(x + 0.2, out["KMeans-MV_oos"], "o-", color="tab:orange", label="KMeans-MV 样本外")
    ax.set_xticks(x); ax.set_xticklabels([str(t) for t in TS])
    ax.set_xlabel("训练样本长度 T")
    ax.set_ylabel("年化夏普")
    ax.set_title("样本内外的落差：短样本里优化器把噪声当机会")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "fig4_overfit_gap.png")
    return out


def exp5_weights():
    out = {"T": TS, "turnover_mv": [], "turnover_km": [], "effn_mv": [], "effn_km": []}
    for T in TS:
        tm, tk, em, ek = [], [], [], []
        for d in range(N_DATA):
            _, perf, _, _ = _one_setting(T, d)
            tm.append(perf["MV"][2]); tk.append(perf["KMeans-MV"][2])
            em.append(perf["MV"][3]); ek.append(perf["KMeans-MV"][3])
        out["turnover_mv"].append(_avg(tm)); out["turnover_km"].append(_avg(tk))
        out["effn_mv"].append(_avg(em)); out["effn_km"].append(_avg(ek))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(TS, out["effn_km"], "o-", label="KMeans-MV 有效持仓数")
    ax.plot(TS, out["effn_mv"], "s--", label="MV 有效持仓数")
    ax.set_xscale("log")
    ax.set_xlabel("训练样本长度 T")
    ax.set_ylabel("有效持仓数 1/∑w²")
    ax.set_title("分组把有效持仓数钉在簇数附近，但不等于更赚钱")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    _save(fig, "fig5_weights.png")
    return out


def run():
    results = {}
    results["exp1"] = exp1_ari_vs_T()
    results["exp2"] = exp2_k_selection()
    results["exp3"] = exp3_oos_sharpe()
    results["exp4"] = exp4_overfit_gap()
    results["exp5"] = exp5_weights()
    return results


if __name__ == "__main__":
    res = run()
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
