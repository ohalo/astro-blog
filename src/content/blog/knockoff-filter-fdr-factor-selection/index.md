---
title: "固定阈值 LASSO 的假发现率 18% 不是小概率：knockoff 用 20 个镜像变量把 FDR 压到 0，代价是功效只剩 0.50"
description: "n=300、p=80、20 个真信号的已知真值实验：固定阈值 LASSO 的 FDR 是 0.1817、功效 0.9402；边际 t 检验配 BH 在 q=0.10 时 FDR 0.0748、功效 0.5441；knockoff filter 在 q=0.10 时 FDR 0、功效 0.5000。q=0.05 时 knockoff 仍守住 0.0161，BH 是 0.0406。忽略块内相关构造 knockoff 不会立刻让 FDR 爆炸，但功效从 0.497 掉到 0.35，交换对称性残差从 0.0011 涨到 0.0054。附完整可运行代码与五张真实计算图。"
publishDate: '2026-12-05T10:00:00Z'
tags:
  - 量化
  - 特征选择
  - 多重检验
  - Python
language: zh
difficulty: advanced
image: "/images/knockoff-filter-fdr-factor-selection/fig01_w_statistics.png"
---

## 一、结论先行：控住假发现不等于多选因子

选因子时最危险的错觉，是把「模型选出来了」当成「这个因子是真的」。在 $n=300$、$p=80$、其中 20 个真信号的已知真值实验里，固定阈值 LASSO 选出了大量变量，功效高达 0.9402，但假发现率（FDR）也有 0.1817——每五个被选中的因子里就有一个是噪声。边际 $t$ 检验配 Benjamini–Hochberg 校正把 FDR 压到 0.0748，功效随之降到 0.5441。knockoff filter 在名义 $q=0.10$ 下 FDR 为 0，功效 0.5000。

一句话概括这组数字：**knockoff 买到的是有限样本下的 FDR 承诺，不是更高的命中率**。它和[稳定性选择](/blog/stability-selection-subsampling-fdr/)走的是两条路：后者靠反复抽样看入选频率，前者靠构造负对照变量直接估计假发现比例。

![一次实现中的 knockoff 统计量与阈值](/images/knockoff-filter-fdr-factor-selection/fig01_w_statistics.png)

## 二、三条性质与一个阈值

对每个真实因子 $X_j$ 构造一个镜像变量 $\widetilde X_j$，要求同时满足三条：镜像与真实变量同分布；把第 $j$ 对真实/镜像变量互换后，联合分布不变；镜像之间、镜像与非对应真实变量之间的相关结构要和真实变量一致。对标准化后的固定设计矩阵，令 $\Sigma=X^\top X/n$，取 $s=\min(1,2\lambda_{\min}(\Sigma))$，构造 $S=sI$ 并按联合协方差

$$
\begin{pmatrix}\Sigma & \Sigma-S\\ \Sigma-S & \Sigma\end{pmatrix}
$$

高斯采样即可。本文实例里 $\lambda_{\min}=0.1867$，因此 $s=0.3734$——相关矩阵的最小特征值直接决定镜像能「假」到什么程度。

接下来把 $X$ 与 $\widetilde X$ 并排做一次 LASSO，对第 $j$ 个变量定义统计量 $W_j=|\widehat\beta_j|-|\widehat\beta_{j+p}|$。真信号应当比自己的镜像更强，所以 $W_j$ 大且为正；零系数没有理由系统强过镜像，$W_j$ 大致对称地落在零附近。于是可以用负尾估计假阳性个数，取最大的阈值 $T$ 使

$$
\widehat{\mathrm{FDR}}(t)=\frac{1+\#\{W_j\le -t\}}{1+\#\{W_j\ge t\}}\le q,
$$

选中所有 $W_j\ge T$ 的变量。分子的 $+1$ 是有限样本修正，它很重要，后文会看到它怎样直接决定了选中的个数。

## 三、一次实现：阈值不在信号中间，而在算术下界

固定随机流的一次实现里（$n=300$、$p=80$、块内相关 $\rho=0.4$、$q=0.10$），真信号的 $W$ 均值是 0.4697，零系数是 $-0.0069$，最大零系数绝对值只有 0.1356。数据驱动阈值落在 0.6093，最终选中 10 个变量，10 个全是真信号。

![名义 FDR 水平上的实测假发现率与功效](/images/knockoff-filter-fdr-factor-selection/fig02_fdr_power_vs_q.png)

但把这个实验重复 220 次后，$q=0.10$ 的平均功效恰好是 0.5000，选中的平均个数恰好是 10。这不是巧合：当负尾没有变量时，$\widehat{\mathrm{FDR}}=1/(1+k)$，要小于 0.10 至少需要 $k\ge 10$ 个正 $W$；$q=0.05$ 至少要 20 个，$q=0.20$ 只要 5 个。实测功效 1.000、0.500、0.250 正好对应这条算术下界。把样本量从 150 增到 700，FDR 从 0.0025 降到 0，功效却停在 0.4081–0.5000 的平台——**在这组强分离信号下，增加数据不会自动突破 $+1$ 修正设定的个数门槛**。想多选因子，只能提高 $q$ 或换更强的信号，不能指望样本量。

### 为什么阈值会「卡」在个数上

这里要把实现细节说清楚，否则很容易把 10 这个数字误读成作者预设的选中个数。实验用的是固定正则强度 $\lambda=0.02$，目标是 $(2n)^{-1}\|y-Z\widehat b\|_2^2+\lambda\|\widehat b\|_1$，其中 $Z$ 是 $X$ 与 $\widetilde X$ 的拼接，所有列都标准化为平方和 $n$。坐标下降逐列更新 $\widehat b_j=S_{\lambda n}(Z_j^\top r+n\widehat b_j)/n$，$S$ 是软阈值算子；$W_j$ 只取 $|\widehat b_j|-|\widehat b_{j+p}|$，因此正则路径上「真因子赢过自己镜像」的那部分被保留下来，共同被收缩掉的量则相消。

在这种强分离设定下，零系数的 $W$ 集中在零附近，真信号的 $W$ 远离零，阈值落在两者的空隙里，负尾自然一个都没有。$\widehat{\mathrm{FDR}}$ 的分母于是只由正 $W$ 的个数决定，阈值就停在该个数刚好跨过 $1/q$ 的位置。q=0.05 那一档出现 0.0161 的 FDR，是因为少数重复里零系数的 $W$ 略微超过阈值，负尾计数从 0 变成 1——这正是有限样本波动，不是设定失效。把这套算法用在信号与噪声没有这么干净分离的真实因子库上，阈值会落在更拥挤的区域，FDR 和功效都不会呈现这种整齐的整数台阶。

## 四、忽略相关结构：不是 FDR 爆炸，而是悄悄少选

镜像最容易被偷工减料的地方，是把 $S$ 直接设成单位阵、无视真实变量之间的相关。本文用块内相关 $\rho$ 从 0 扫到 0.8 的 5 档对照，每档 180 次重复，观察交换对称性的残差：合规构造的平均残差从 0.0011 降到 0.0005，忽略相关的从 0.0016 涨到 0.0054，在 $\rho=0.8$ 时是合规版的 6 倍多。这说明错误镜像确实不再满足交换性质。

![相关结构失配下的交换残差与功效](/images/knockoff-filter-fdr-factor-selection/fig03_correlation_failure.png)

结果是功效从合规版的约 0.497 掉到错误版的约 0.35，而两档的 FDR 都接近 0——在 $\rho=0.8$ 时分别是 0 和 0.0017。所以诚实的说法不是「错误 knockoff 让 FDR 失控」，而是**它系统性地少选了约三成真信号，同时保留了看似漂亮的低 FDR**。低假发现率本身不能证明方法正确，得同时看交换对称性检查与功效。

### 为什么还要做交换检查

交换对称性不是形式主义。若把第 $j$ 列真实变量和它的镜像互换，联合协方差理论上应逐元素不变；本文用少量代表性列（第 0、1、7、12、23、31、47 列）计算交换前后非对角元素的平均绝对变化。合规构造在五档相关下都是 0.0005–0.0011，量级接近有限样本噪声；错误构造从 0.0016 升到 0.0054，随 $\rho$ 单调恶化。这个检查只需要协方差矩阵，不需要知道哪些变量是真信号，因此在实盘数据上也能做——它是上线前最便宜的一道闸门。

## 五、和 BH 对照：守线与命中率的真实取舍

![样本量变化下的 FDR 与功效](/images/knockoff-filter-fdr-factor-selection/fig04_sample_size.png)

边际 $t$ 检验配 BH 在这组数据上并不算失控：$q=0.05$ 时 FDR 0.0406、功效 0.4918；$q=0.10$ 时 FDR 0.0748、功效 0.5441；到 $q=0.40$ 时 FDR 0.2924，已经超过名义水平。它在大 $q$ 上更激进，换来的功效是 0.6861。相比之下 knockoff 全程把 FDR 压在 0–0.0161，代价是 $q=0.10$ 时功效 0.5000，反而略低于 BH。

![不同信号强度下三种方法的 FDR 与功效](/images/knockoff-filter-fdr-factor-selection/fig05_amplitude_compare.png)

最该被拿来对照的是完全不控多重性的固定阈值 LASSO：不论名义 $q$ 取多少，它的 FDR 恒为 0.1817、功效 0.9402。把信号幅度从 0.30 扫到 0.95，固定阈值法的 FDR 始终在 0.1626–0.2022，功效从 0.7866 升到 0.9906；knockoff 的 FDR 在 0–0.0056，功效 0.4369–0.5000；BH 居中，FDR 0.0648–0.0870、功效 0.4256–0.5706。这组对照说明：**高命中率和高可信度在有限样本里是两笔账，先决定你能承受哪一种错误，再选方法。**

### 与稳定性选择的机制差异

[稳定性选择](/blog/stability-selection-subsampling-fdr/)不构造镜像，而是反复切分样本、统计每个变量在 LASSO 路径上的入选频率，再用一个理论上界控制假阳性。它依赖的是重抽样的稳定性，代价是要跑上百次拟合，并且文中实测相关块会让假变量入选频率冲到 0.64。knockoff 只需要一次联合 LASSO 和一个数据相关阈值，把负尾当成内置的负对照；它的代价是需要一个可信的协方差或分布模型。两者不是谁替代谁：协方差估计可靠时 knockoff 更省算力，协方差漂移剧烈时稳定性选择更少依赖模型假设。

## 六、适用边界与校验清单

本文是固定设计（fixed-X）knockoff：设计矩阵被当作确定的，噪声独立同方差。金融面板里收益常常厚尾、横截面相关还随时间漂移，此时应改用 model-X knockoff，且必须先验证协方差估计是否稳定——否则镜像的交换性质会失效，和本文第四节的错误构造是同一类问题。另外，本文的 20 个真信号是按确定性强度序列生成的，功效率平台与该设定绑定，换个幅度分布不应照抄 0.50 这个数字。

把这套流程映射到多因子研究时，还有一处口径要统一：FDR 控制的是「被选中的因子里有多少是噪声」，不是「策略收益能不能复现」。一个因子被正确判定为真，只说明它与未来收益的条件关系非零，系数幅度、交易成本和容量约束都不在检验范围内。把 knockoff 的名单直接当成可交易信号，等于把统计显著性偷换成经济显著性；更稳妥的用法是先用它清洗候选池，再交给独立的样本外回测和成本模型。

落地前建议按这个顺序检查：报告 $\lambda_{\min}(\Sigma)$ 与 $s$；用交换列后协方差的变化验证镜像；同时报 FDR 与功效，不要只报其中一个；把名义 $q$ 与实测选中个数一起写出来，确认 $+1$ 修正没有把功效锁死；最后用本篇的完整代码在自有数据上重跑一遍，而不是借用本文的数字。

```python
# -*- coding: utf-8 -*-
"""固定设计 knockoff filter：FDR 控制、相关性失配、样本量与 BH 对照。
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
from scipy.stats import t as tdist

SEED = 20261205
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "knockoff-filter-fdr-factor-selection")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"


def soft(x, lam):
    return np.sign(x) * np.maximum(np.abs(x) - lam, 0.0)


def lasso(Z, y, lam, max_iter=180, tol=1e-8):
    """目标 (1/(2n))||y-Zb||^2 + lam*||b||_1；列已标准化为平方和 n。"""
    n, d = Z.shape
    beta = np.zeros(d)
    r = y.copy()
    zty = Z.T @ y
    for _ in range(max_iter):
        change = 0.0
        for j in range(d):
            rho = Z[:, j] @ r + n * beta[j]
            new = soft(rho, n * lam) / n
            delta = new - beta[j]
            if delta != 0.0:
                r -= delta * Z[:, j]
                beta[j] = new
                change = max(change, abs(delta))
        if change < tol:
            break
    return beta


def corr_block(n, p, rho, rng, block=5):
    """块内等相关、块间独立的相关矩阵，返回标准化设计（列零均值、平方和 n）。"""
    Sigma = np.eye(p)
    for start in range(0, p, block):
        idx = np.arange(start, min(start + block, p))
        Sigma[np.ix_(idx, idx)] = (1 - rho) * np.eye(len(idx)) + rho * np.ones((len(idx), len(idx)))
    L = np.linalg.cholesky(Sigma)
    X = rng.standard_normal((n, p)) @ L.T
    X -= X.mean(axis=0)
    X /= np.sqrt((X ** 2).sum(axis=0) / n)
    return X


def knockoffs(X, E, S=None):
    """Xi ~ N(0,1) 设计下：联合协方差 [[Sigma,Sigma-S],[Sigma-S,Sigma]]。"""
    n, p = X.shape
    Sig = X.T @ X / n
    if S is None:
        s = min(1.0, 2.0 * float(np.linalg.eigvalsh(Sig).min()))
        S = np.eye(p) * s
    inv = np.linalg.inv(Sig)
    center = X - X @ inv @ S
    cov = 2.0 * S - S @ inv @ S
    w, V = np.linalg.eigh((cov + cov.T) / 2.0)
    w = np.clip(w, 0.0, None)
    noise = (E * np.sqrt(w)) @ V.T
    return center + noise, S


def swap_error(X, Xk):
    Z = np.column_stack([X, Xk])
    p = X.shape[1]
    Zc = Z - Z.mean(axis=0)
    C = Zc.T @ Zc / len(Z)
    worst = 0.0
    for j in (0, 1, 7, 12, 23, 31, 47):
        Zs = Zc.copy()
        Zs[:, [j, p + j]] = Zs[:, [p + j, j]]
        Cs = Zs.T @ Zs / len(Z)
        off = ~np.eye(len(C), dtype=bool)
        worst = max(worst, float(np.abs((Cs - C)[off]).mean()))
    return worst


def threshold(W, q):
    pos = np.sort(np.abs(W[W > 0]))[::-1]
    for t in pos:
        fdp = (1.0 + (W <= -t).sum()) / max(1, (W >= t).sum())
        if fdp <= q:
            return float(t)
    return np.inf


def bh_select(pvals, q):
    m = len(pvals)
    order = np.argsort(pvals)
    thresh = q * (np.arange(1, m + 1) / m)
    passed = pvals[order] <= thresh
    if not passed.any():
        return np.zeros(m, dtype=bool)
    k = np.where(passed)[0].max()
    sel = np.zeros(m, dtype=bool)
    sel[order[:k + 1]] = True
    return sel


def one_rep(n, p, rho, amp, rng, lam):
    X = corr_block(n, p, rho, rng)
    true = np.zeros(p, dtype=bool)
    true[:20] = True
    beta = np.zeros(p)
    idx = np.arange(p)[true]
    strength = 0.30 + 1.40 * (idx % 7) / 6.0
    beta[true] = amp * strength * np.where(idx % 2 == 0, 1.0, -1.0)
    y = X @ beta + rng.standard_normal(n)
    E = rng.standard_normal((n, p))
    Xk, S = knockoffs(X, E)
    Xn, _ = knockoffs(X, E, S=np.eye(p))
    Sw = swap_error(X, Xk)
    Sn = swap_error(X, Xn)
    Z = np.column_stack([X, Xk])
    b = lasso(Z, y, lam)
    W = np.abs(b[:p]) - np.abs(b[p:])
    Zn = np.column_stack([X, Xn])
    bn = lasso(Zn, y, lam)
    Wn = np.abs(bn[:p]) - np.abs(bn[p:])
    # 边际 OLS t 检验 + BH
    bh = np.zeros(p)
    dof = n - 1
    for j in range(p):
        x = X[:, j]
        bj = x @ y / (x @ x)
        r = y - x * bj
        se = np.sqrt((r @ r) / dof / (x @ x))
        bh[j] = 2.0 * tdist.sf(abs(bj) / se, dof)
    return W, Wn, true, bh, Sw, Sn, float(np.linalg.eigvalsh(X.T @ X / n).min()), np.abs(b[:p])


def summarise(W, Wn, true, pvals, q, lam_pvals, absbeta=None):
    out = {}
    for name, w in (("knockoff", W), ("naive", Wn)):
        if w is None:
            continue
        T = threshold(w, q)
        sel = w >= T
        out[name] = (float((sel & ~true).sum() / max(1, sel.sum())),
                     float((sel & true).sum() / true.sum()),
                     int(sel.sum()), float(T))
    if absbeta is not None:
        sel = absbeta >= 0.10
        out["raw"] = (float((sel & ~true).sum() / max(1, sel.sum())),
                      float((sel & true).sum() / true.sum()), int(sel.sum()), 0.10)
    if pvals is not None:
        sel = bh_select(pvals, lam_pvals)
        out["bh"] = (float((sel & ~true).sum() / max(1, sel.sum())),
                     float((sel & true).sum() / true.sum()), int(sel.sum()), 0.0)
    return out


def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def main():
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "design": {"n": 300, "p": 80, "signals": 20, "lam": 0.02}}

    # 1) 单次实现的 W 统计与阈值
    n, p, rho, amp, q, lam = 300, 80, 0.4, 0.60, 0.10, 0.02
    W, Wn, true, pvals, Sw, Sn, lmin, ab = one_rep(n, p, rho, amp, rng, lam)
    T = threshold(W, q)
    sel = W >= T
    res["example"] = {
        "n": n, "p": p, "rho": rho, "amp": amp, "q": q, "signals": 20,
        "lambda_min_sigma": lmin, "s_equicorr": min(1.0, 2 * lmin),
        "swap_error_valid": Sw, "swap_error_naive": Sn,
        "threshold": float(T), "n_selected": int(sel.sum()),
        "n_false": int((sel & ~true).sum()), "n_true": int((sel & true).sum()),
        "W_signal_max": float(W[true].max()), "W_signal_min": float(W[true].min()),
        "W_null_abs_max": float(np.abs(W[~true]).max()),
        "W_mean_signal": float(W[true].mean()), "W_mean_null": float(W[~true].mean()),
        "Wn_mean_signal": float(Wn[true].mean()), "Wn_mean_null": float(Wn[~true].mean()),
    }
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.scatter(np.where(true)[0], W[true], color=RED, s=34, label="真信号", zorder=3)
    ax.scatter(np.where(~true)[0], W[~true], color=BLUE, s=20, alpha=0.7, label="零系数")
    ax.axhline(T, color=GREEN, ls="--", lw=2, label=f"数据驱动阈值 T={T:.3f}")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("因子编号（前 20 个为真信号）")
    ax.set_ylabel("knockoff 统计量 W = |β_j| − |β̃_j|")
    ax.set_title("一次实现：正的大 W 才是候选因子，负尾用来估计假发现比例")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_w_statistics.png"), dpi=135)
    plt.close(fig)

    # 2) 名义 FDR 水平扫描
    qs = [0.05, 0.10, 0.20, 0.30, 0.40]
    reps = 220
    rows = {name: [] for name in ("knockoff", "naive", "bh", "raw")}
    for _ in range(reps):
        W, Wn, true, pvals, _, _, _, ab = one_rep(n, p, rho, amp, rng, lam)
        for q in qs:
            s = summarise(W, Wn, true, pvals, q, q, ab)
            for name in rows:
                rows[name].append((s[name][0], s[name][1]))
    fdr_scan = {}
    for i, q in enumerate(qs):
        fdr_scan[str(q)] = {name: {"fdr": float(np.mean([rows[name][k * len(qs) + i][0] for k in range(reps)])),
                                   "power": float(np.mean([rows[name][k * len(qs) + i][1] for k in range(reps)]))}
                            for name in rows}
    res["q_scan"] = {"reps": reps, "q": qs, "data": fdr_scan}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, color, lab in (("knockoff", GREEN, "有效 knockoff"), ("naive", ORANGE, "忽略相关的 knockoff"), ("bh", BLUE, "边际 t 检验 + BH"), ("raw", PURPLE, "固定阈值 LASSO 不控 FDR")):
        xs = qs
        axes[0].plot(xs, [fdr_scan[str(qq)][name]["fdr"] for qq in xs], "o-", color=color, label=lab, ms=4)
        axes[1].plot(xs, [fdr_scan[str(qq)][name]["power"] for qq in xs], "o-", color=color, label=lab, ms=4)
    axes[0].plot(qs, qs, "k--", lw=1, label="名义 FDR")
    axes[0].set_xlabel("名义 q")
    axes[0].set_ylabel("实测 FDR")
    axes[0].set_title("FDR 是否守住名义水平")
    axes[1].set_xlabel("名义 q")
    axes[1].set_ylabel("功效")
    axes[1].set_title("守住的代价：功效")
    for a in axes:
        a.legend(fontsize=8)
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_fdr_power_vs_q.png"), dpi=135)
    plt.close(fig)

    # 3) 相关结构失配
    rhos = [0.0, 0.2, 0.4, 0.6, 0.8]
    r3 = 180
    corr_rows = {name: [] for name in ("knockoff", "naive")}
    swaps = {name: [] for name in ("knockoff", "naive")}
    for rho0 in rhos:
        for _ in range(r3):
            W, Wn, true, _, Sw, Sn, _, _ = one_rep(n, p, rho0, amp, rng, lam)
            s = summarise(W, Wn, true, None, 0.10, 0.10)
            corr_rows["knockoff"].append((s["knockoff"][0], s["knockoff"][1]))
            corr_rows["naive"].append((s["naive"][0], s["naive"][1]))
            swaps["knockoff"].append((rho0, Sw))
            swaps["naive"].append((rho0, Sn))
    corr_data = {}
    for i, r0 in enumerate(rhos):
        corr_data[str(r0)] = {
            "swap_valid": float(np.mean([v for r0b, v in swaps["knockoff"] if r0b == r0])),
            "swap_naive": float(np.mean([v for r0b, v in swaps["naive"] if r0b == r0])),
            "fdr_valid": float(np.mean([corr_rows["knockoff"][k * len(rhos) + i][0] for k in range(r3)])),
            "fdr_naive": float(np.mean([corr_rows["naive"][k * len(rhos) + i][0] for k in range(r3)])),
            "power_valid": float(np.mean([corr_rows["knockoff"][k * len(rhos) + i][1] for k in range(r3)])),
            "power_naive": float(np.mean([corr_rows["naive"][k * len(rhos) + i][1] for k in range(r3)])),
        }
    res["correlation_scan"] = {"reps": r3, "rho": rhos, "data": corr_data}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, color, lab in (("valid", GREEN, "按相关矩阵构造"), ("naive", ORANGE, "S=I 忽略相关")):
        axes[0].plot(rhos, [corr_data[str(r0)]["fdr_" + name] for r0 in rhos], "o-", color=color, label=lab, ms=4)
        axes[1].plot(rhos, [corr_data[str(r0)]["power_" + name] for r0 in rhos], "s-", color=color, label=lab, ms=4)
    axes[0].axhline(0.10, color="k", ls="--", lw=1, label="名义 q=0.10")
    axes[0].set_xlabel("块内相关 ρ")
    axes[0].set_ylabel("实测 FDR")
    axes[0].set_title("相关越强，错误 knockoff 越危险")
    axes[1].set_xlabel("块内相关 ρ")
    axes[1].set_ylabel("功效")
    axes[1].set_title("错误 knockoff 在高相关下直接失去功效")
    for a in axes:
        a.legend(fontsize=8)
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_correlation_failure.png"), dpi=135)
    plt.close(fig)

    # 4) 样本量扫描
    ns = [150, 250, 400, 700]
    r4 = 160
    nrows = []
    for nn in ns:
        vals = []
        for _ in range(r4):
            W, _, true, _, _, _, _, _ = one_rep(nn, p, rho, amp, rng, lam)
            s = summarise(W, None, true, None, 0.10, 0.10)
            vals.append((s["knockoff"][0], s["knockoff"][1]))
        nrows.append((float(np.mean([v[0] for v in vals])), float(np.mean([v[1] for v in vals]))))
    res["n_scan"] = {"reps": r4, "n": ns, "data": [{"n": nn, "fdr": v[0], "power": v[1]} for nn, v in zip(ns, nrows)]}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(ns, [v[1] for v in nrows], "o-", color=BLUE, label="功效")
    ax.plot(ns, [v[0] for v in nrows], "s-", color=RED, label="实测 FDR")
    ax.axhline(0.10, color=RED, ls=":", lw=1)
    ax.set_xlabel("样本量 n")
    ax.set_ylabel("比例")
    ax.set_title("样本量增加提质不放量：FDR 守线，功效上升")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_sample_size.png"), dpi=135)
    plt.close(fig)

    # 5) 信号强度 × 方法对照（q=0.10）
    amps = [0.30, 0.45, 0.60, 0.75, 0.95]
    r5 = 160
    arows = {name: [] for name in ("knockoff", "bh", "raw")}
    for a0 in amps:
        vals = {name: [] for name in arows}
        for _ in range(r5):
            W, _, true, pvals, _, _, _, ab = one_rep(n, p, rho, a0, rng, lam)
            s = summarise(W, None, true, pvals, 0.10, 0.10, ab)
            for name in vals:
                vals[name].append((s[name][0], s[name][1]))
        for name in arows:
            arows[name].append((float(np.mean([v[0] for v in vals[name]])),
                                float(np.mean([v[1] for v in vals[name]]))))
    res["amplitude_scan"] = {"reps": r5, "amp": amps,
                             "data": {name: [{"fdr": v[0], "power": v[1]} for v in arows[name]] for name in arows}}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, color, lab in (("knockoff", GREEN, "knockoff"), ("bh", BLUE, "边际 t + BH"), ("raw", PURPLE, "固定阈值 LASSO")):
        axes[0].plot(amps, [v[0] for v in arows[name]], "o-", color=color, label=lab, ms=4)
        axes[1].plot(amps, [v[1] for v in arows[name]], "o-", color=color, label=lab, ms=4)
    axes[0].axhline(0.10, color="k", ls="--", lw=1)
    axes[0].set_xlabel("真信号幅度 β")
    axes[0].set_ylabel("实测 FDR")
    axes[0].set_title("弱信号下两类方法都守线")
    axes[1].set_xlabel("真信号幅度 β")
    axes[1].set_ylabel("功效")
    axes[1].set_title("守线是否换来功效")
    for a in axes:
        a.legend(fontsize=9)
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_amplitude_compare.png"), dpi=135)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
```

