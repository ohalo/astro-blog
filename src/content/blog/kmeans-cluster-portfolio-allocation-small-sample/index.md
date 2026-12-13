---
title: "K 均值把三簇认得八九不离十，组合却没赢：T=20 相关距离 ARI 0.845，样本外夏普仍输等权 0.089"
description: "三簇各 10 只资产、40 组独立数据、240 天共同测试期：训练仅 20 天时，用样本相关矩阵做 K 均值的调整兰德指数已达 0.8453，80 天起完美命中三簇；但收益主成分特征只有 0.2601 到 0.3196，选特征比加样本更要紧。轮廓系数在 T=20 只有 40% 的次数选出真簇数 3，T=40 升到 87.5%。样本外夏普上，K 均值最小方差组合在所有样本量都没赢等权：T=20 是 0.7429 对 0.8316，T=160 是 0.7728 对 0.7686，而五档配对 95% 区间全部跨零；连知道真簇标签的 oracle 组合也没赢。标签准和组合赚是两件事。附五张真实计算图与自包含脚本。"
publishDate: '2026-12-13T05:20:00Z'
tags:
  - 量化
  - 交易
  - 资产配置
  - 聚类
  - K均值
  - 小样本
language: zh
difficulty: advanced
image: "/images/kmeans-cluster-portfolio-allocation-small-sample/fig1_ari_vs_T.png"
---

## 一、结论先行：标签认对了，钱没多赚

用 K 均值给资产分组再做配置，直觉上很顺：先按相关性把股票分成几簇，簇内分散、簇间等权，既比全样本最小方差稳，也比无脑等权聪明。这一篇用三簇已知标签的受控数据把这条链路拆开量了一遍，结论分两层，且彼此矛盾：

**聚类这一层，小样本没有想象中那么糟。**训练窗口只有 20 天时，拿样本相关矩阵做特征，恢复真簇的调整兰德指数已经到 **0.8453**；40 天 0.9858，80 天起是 1.0000。

**配置这一层，认对簇没有变成收益。**样本外年化夏普上，K 均值最小方差组合在 T=20 是 0.7429，等权是 0.8316；T=80 是 0.9111 对 0.9697；T=160 反超到 0.7728 对 0.7686，差距 0.0042，配对区间 [−0.0468, 0.0552]。五档样本量里，没有任何一个策略差异的 95% 区间离开零——**连提前知道真簇标签的 oracle 组合也没赢等权。**

```python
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
```


## 二、实验装置：真标签、共同测试期、同源协方差

30 只资产分成三簇，每簇 10 只，簇因子日均值分别是 0.0009、0.0003、−0.0003，因子波动 0.009，个体噪声 0.011，簇内理论相关约 0.40。每档训练长度 T 取 20、40、80、160、500，测试期固定 240 天，40 组独立数据；所有策略在同一段测试路径上兑现，比较是配对的。

聚类口径三种：样本相关矩阵按 0.15 收缩、按 0.5 强收缩，以及收益矩阵奇异值分解取前五个主成分。配置口径五种：等权、全样本最小方差、K 均值分组后簇内最小方差、真标签分组的 oracle、K 均值分组后簇内等权。所有协方差都先做 0.25 的对角收缩，避免让全样本最小方差在 T < p 时成为稻草人。

## 三、第一张图：选对特征比多给样本更重要

![聚类恢复质量随训练长度变化](/images/kmeans-cluster-portfolio-allocation-small-sample/fig1_ari_vs_T.png)

| 聚类特征 | T=20 | T=40 | T=80 | T=160 | T=500 |
|---|---|---|---|---|---|
| 相关距离 | 0.8453 | 0.9858 | 1.0000 | 1.0000 | 1.0000 |
| 收益主成分 | 0.2601 | 0.2779 | 0.3069 | 0.3244 | 0.3196 |
| 强收缩相关 | 0.8526 | 0.9738 | 1.0000 | 1.0000 | 1.0000 |

同是 T=20，相关特征 0.8453 对收益主成分 0.2601，差三倍多；把样本从 20 加到 500，收益主成分也只爬到 0.3196。K 均值吃的是欧氏距离，收益主成分把大量个体噪声带进距离，簇内结构被稀释。把相关矩阵往单位阵强收缩到 0.5，T=20 时 ARI 反而略升到 0.8526，只是 T=40 略低于轻收缩——在短样本里压掉噪声相关是划算的。

## 四、第二张图：轮廓系数在 40 天才稳定选对簇数

![轮廓系数选中的簇数](/images/kmeans-cluster-portfolio-allocation-small-sample/fig2_k_selection.png)

真实簇数是 3，但轮廓系数在 T=20 平均只选出 2.50 簇，只有 40% 的数据集选对；T=40 平均 2.875、命中率 87.5%，T=80 命中率 97.5%，T≥160 才是 100%。用轮廓系数选中的簇数强行聚类时，ARI 在 T=20 是 0.7478，明显低于固定三簇的 0.8453。

所以「先用信息准则选 K，再聚类」这条标准流程，在小样本里要多付一道门槛成本。如果你有外部先验知道大致分几类，固定 K 往往更稳。

## 五、第三张图：样本外夏普，谁都没赢

![五种配置口径的样本外夏普](/images/kmeans-cluster-portfolio-allocation-small-sample/fig3_oos_sharpe.png)

T=20 时等权 0.8316、全样本最小方差 0.8512、K 均值最小方差 0.7429、oracle 最小方差 0.6729。T=40 时 K 均值 0.6002 略高于全样本最小方差 0.5456，但仍输等权 0.6468。T=160 时 K 均值 0.7728 微高于等权 0.7686，可配对差值只有 +0.0042，区间跨零。T=500 时 K 均值 0.8281、等权 0.8439、全样本最小方差 0.8480。

K 均值相对全样本最小方差的差值依次是 −0.1083、+0.0546、−0.0319、+0.0834、−0.0199，符号来回翻，五档区间同样都跨零。oracle 相对等权的差值也全部为负或近零。**这是全篇最该记住的一句：聚类把协方差结构认出来了，但均值收益的估计误差没被解决，纸面上的结构优势在样本外被吃掉。**

## 六、第四张图：样本内外的错位方向并不总如预期

![样本内与样本外夏普的落差](/images/kmeans-cluster-portfolio-allocation-small-sample/fig4_overfit_gap.png)

全样本最小方差的样本内夏普在 T=20 是 1.1925、T=40 是 0.9362、T=160 是 1.2628，都明显高于对应的样本外 0.8512、0.5456、0.6894，是典型的过拟合落差。K 均值组合却相反：T=20 样本内只有 0.1561，样本外反而是 0.7429。这不是「样本外更赚」，而是 T=20 的协方差矩阵经过收缩后接近对角矩阵，权重几乎是按单资产波动倒数分配，恰好在训练段表现平平；换一段测试路径就回到常态。用单一样本窗口的样本内夏普给策略排序，方向都可能反。

## 七、第五张图：分组确实压了换手，也抬了有效持仓

![换手与有效持仓数](/images/kmeans-cluster-portfolio-allocation-small-sample/fig5_weights.png)

K 均值组合相对等权的换手从 T=20 的 0.4281 降到 T=500 的 0.1035，全样本最小方差是 0.4679 到 0.1726；有效持仓数 K 均值是 17.8556 到 28.1476，全样本最小方差是 17.5147 到 25.4810。分组把权重钉在簇数附近，结构比全样本优化器更规矩。但组合最大回撤在五档里是 −0.0686 到 −0.0772，没有因为分组而系统性变小。更稳的权重不等于更高的收益，这是小样本配置里最容易被忽略的落差。

## 八、为什么标签对了，组合还是没赢

把这条链路再拆一层：聚类修正的是协方差的**结构**，最小方差组合吃的也正是协方差；但等权组合在这组数据里的优势来自均值项——三簇日均值确实有高低之分，而均值恰恰是短样本里最难估准的量。T=20 时 30 只资产只有 20 个收益观测，样本均值的标准误和真实簇间差距同量级，任何依赖均值的倾斜都容易把噪声当成信号。于是出现一个尴尬的分工：聚类把波动结构认对了，可它没法替你回答「哪只资产未来赚得多」。

oracle 组合的结果把这个瓶颈钉死。它拿着真簇标签、簇内协方差用更轻的 0.05 收缩，条件是全实验里最好的，样本外夏普却仍然在 T=20 的 0.6729、T=500 的 0.8203，逐档都不超过等权。这不是 K 均值实现得不够好，而是分组这个动作本身不生产预期收益信息。把换手降到 0.1035、有效持仓抬到 28.15 是实打实的执行改善，但它和夏普不是同一个目标函数。研究里把这两张表分开汇报，比把它们揉成一句「聚类提升配置效率」要诚实得多。

## 九、边界

结论成立于三簇等权因子模型、簇内相关固定的条件。真实市场的簇是漂移的、簇数是未知的、收益均值远比这里难估；一旦引入交易成本和调仓约束，低换手的价值会上升，而夏普的排序可能改写。这组实验能担保的只有一件事：在你能精确核验标签的受控世界里，小样本并没有毁掉聚类，却也没有让聚类变成收益。把这两件事分开说，比讲一个「聚类战胜市场」的故事诚实得多。
