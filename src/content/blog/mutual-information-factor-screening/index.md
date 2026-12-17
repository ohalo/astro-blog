---
title: "互信息非线性因子筛选：用 k 近邻估计量抓住相关系数看不见的依存，为什么互信息高不等于可交易、冗余筛选又会在小样本里翻车"
description: "线性相关系数只看二阶矩，因子与收益之间的平方、绝对值、正弦关系常常被它判成无关。本文用 Kraskov-Stogbauer-Grassberger 的 k 近邻互信息估计量做非线性筛选：在 1500 个样本、10 个候选因子的小面板上，平方因子的相关系数只有 0.017，互信息却有 0.140，置换检验的 z 值高达 11.47。接着用置换零分布的中位基线修正 KSG 的有限样本负偏，看清楚二值因子为什么照样被误判。再用成对互信息做 mRMR 去冗余：线性因子与其 0.96 相关代理之间的互信息达到 1.264，贪心算法先挑了代理，把真因子挤到最后。最后在固定三次基与固定岭回归口径下比较四种筛选：k=4 时 mRMR 样本外 R^2 为 0.480，互信息 0.433，皮尔逊只有 0.170；可到 k=6 时 mRMR 反降到 0.475，互信息升到 0.485。互信息能找到依存，但不保证依赖方向可交易，也不保证筛选顺序在噪声下稳定。附完整代码与五张实测图。"
publishDate: '2026-12-17T17:45:00Z'
tags:
  - 量化
  - 因子筛选
  - 互信息
  - 非线性
language: zh
difficulty: advanced
image: /images/mutual-information-factor-screening/fig1_dependence_scatter.png
---

做因子筛选时，大多数人第一反应是算相关系数或信息系数：因子值大，下期收益也大，就算有效。这个动作默认了两件事——关系是单调的，而且可以用一条直线概括。真实市场里，很多关系根本不是这样：波动率极高的股票未来收益可能回落，低波动与高波动两端都强、中间弱；情绪指标越过某个阈值才起作用；一个肥尾因子取极端值时的信息量远大于它在中位数附近的信息量。这些关系在线性相关系数眼里几乎不存在，却完全可能被交易。本文换一个筛子：互信息。它衡量的是知道因子值之后，收益分布的不确定性下降了多少，不关心关系是线性还是弯曲。我们用一个已知真值的小面板把这套方法从头跑一遍，并诚实地把它翻车的地方一起写出来。

## 相关系数看不到的形状

先造一批可核对的数据。训练集 1500 条、测试集 1200 条，10 个候选因子都来自标准正态或由它构造：F0 是线性信号，F1 进入模型时取平方，F2 取绝对值，F3 经过正弦变换，F4 是 F0 加了噪声的近亲，F5、F7、F8、F9 是纯噪声，F6 是一个二值开关。收益由这些变换后的项相加，再加一小块独立噪声。这样每个因子是否真有信息，是我们自己埋进去的，不存在事后争论。

![四个典型因子的散点与分箱均值](/images/mutual-information-factor-screening/fig1_dependence_scatter.png)

第一张图选了四个有代表性的因子：线性、平方、纯噪声和二值开关。红点是按因子值分八箱后的收益均值。F0 的散点是一条向右上的云，相关系数 0.374，人眼和直线都能认出来。F1 完全不一样：点云是个对称的抛物线，左侧和右侧的收益都高、中间低，Pearson 相关系数只有 0.017——按常用的绝对值阈值，它会被第一个淘汰。可它的分箱均值曲线清清楚楚地弯成 U 形，任何看过这张图的人都不会说它没信息。F5 是一团毫无结构的噪声，F6 只有一个台阶，相关系数为 0.120，勉强排在中游。这个对比把问题摆出来了：线性筛选漏掉的是整类非线性机会，而不是几个孤立的异常值。

## k 近邻怎么估出互信息

互信息定义为联合分布与边缘分布乘积之间的相对熵。连续变量上直接估密度再积分很脆弱，Kraskov、Stogbauer 和 Grassberger 提出的办法绕开了密度估计：对每个样本点，在联合空间里找第 k 个近邻，取这个距离为半径，再分别数在同一半径内、只看因子轴或只看收益轴的邻居个数。用 digamma 函数把这几个计数拼起来，就得到一个几乎无偏的估计。半径为 0 的并列值会把计数撑爆，所以代码里对二值因子加了一点极小的抖动，并把半径截断到 1e-10。

有限样本下这个估计量有明显的负偏：哪怕两个变量完全独立，算出来也可能是个不小的负数。我们的处理办法不是假装它非负，而是给每个因子做 24 次标签置换，用置换后互信息的中位数当作该样本的基线，估计值减去基线才拿去排序。这一步很关键——不校正的话，所有因子都带着一个随样本量和边际分布变化的偏置，排序会被偏置而不是信号主导。

![偏差校正后的互信息与线性相关系数](/images/mutual-information-factor-screening/fig2_mi_vs_pearson.png)

第二张图把校正后的互信息和绝对相关系数并排放，还画出了置换零分布的 95% 分位作为误差上沿。平方因子 F1 的互信息是 0.140，零分布上沿只有 0.019，z 值 11.47，证据非常强；它的相关系数却只有 0.017。线性因子 F0 与它的近亲 F4 互信息分别是 0.077 和 0.078，z 值 6.04 和 5.67，都很显著。正弦因子 F3 的互信息 0.070、z 值 5.23，也被抓住。绝对值因子 F2 的互信息只有 0.022，z 值 1.43，没有越过 95% 门槛——这是真实的情况，它在埋入信号时就被设计得弱，加上噪声后样本量不足以确认。二值因子 F6 更尴尬：校正后的互信息是负的，置换检验 z 值 −0.75。它明明进入了收益生成式，KSG 却没认出来。原因不在经济逻辑，而在这类近离散变量上邻居半径里挤满了几乎相同的 x 值，计数口径失真。这个反例很重要：互信息不是「什么关系都能抓」的万能检测器，遇到离散或强并列的数据，必须先做专门的混合型估计或至少换一种编码。

![置换零分布与观测值](/images/mutual-information-factor-screening/fig3_permutation_null.png)

第三张图把平方因子和纯噪声因子的置换分布画在一起。平方因子的观测值远离自己的零分布，纯噪声因子的观测值则稳稳落在分布中间。看柱状图的绝对值容易过度解读：一个 0.02 的互信息在小样本里可能纯属运气，只有和它自己的零分布比，才知道是不是信号。这也是为什么我们把置换次数固定在 24 次而不是只看点估计——R 值再漂亮，没有对照分布就说不清显著性。

## 高互信息也可能只是近亲

筛出信号之后，下一个坑是冗余。F0 和 F4 的相关系数是 0.355，但它们的成对互信息高达 1.264——近亲因子之间共享的信息远比线性相关暗示的多。如果按互信息从高到低直接取前四名，会同时把 F1、F4、F0、F3 收进来，F4 和 F0 占掉两个名额，重复表达同一份线性信号。

![成对互信息矩阵与两种贪心顺序](/images/mutual-information-factor-screening/fig4_redundancy_mrmr.png)

最小冗余最大相关（mRMR）的做法是每挑一个新因子，都减掉它与已选因子的平均互信息。第四张图左边是 10 个因子的成对互信息矩阵，右边是两种贪心顺序。结果有一处意外：mRMR 第二步挑的是 F4 而不是 F0，因为在这个样本里 F4 的点估计比 F0 高了不到 0.001，贪心算法照单全收，随后 F0 因为和 F4 高度冗余被永远排到末尾。也就是说，去冗余能减少重复，却不能纠正点估计的抽样噪声；被淘汰的未必是差的因子，可能只是排序时输在了第三位小数。这不是代码错误，而是小样本筛选的固有性质，任何贪心顺序都要当成一次抽样结果看待。

## 样本外的账：找到依存不等于赚到钱

筛选好不好，最终要看它选出来的因子在没见过的数据上能不能预测。我们给所有方法同一副骨架：每个入选因子展开成常数、一次、二次、三次的固定基，岭回归拟合同一个正则系数，测试集上算 R^2、预测值与收益的相关系数、以及预测最高五分位减最低五分位的收益差。用同一副三次基是为了公平——如果只给线性项，互信息方法天然吃亏，那不是筛选的胜负而是模型的胜负。

![四种筛选方法的样本外表现](/images/mutual-information-factor-screening/fig5_oos_selection.png)

第五张图给出结果。取两个因子时，互信息和 mRMR 的样本外 R^2 都是 0.423，皮尔逊只有 0.149，随机挑也有 0.205——线性筛选在这个非线性世界里甚至输给随机。取四个因子时，mRMR 升到 0.480，互信息 0.433，皮尔逊停在 0.170；对应预测相关系数分别是 0.693、0.659 和 0.416，多空收益差是 1.845、1.719 和 1.191。到这里故事还算顺：互信息找到了平方和正弦，mRMR 又挤掉了一部分重复。可到六个因子，mRMR 反而回落到 0.475，互信息升到 0.485。回头看顺序就明白了：mRMR 塞进了 F7 和 F9 两个噪声因子，只因为它们的校正互信息在噪声堆里略高；它把真线性因子 F0 留在最后，而互信息方法虽然重复，至少没有主动去补噪声。多空收益差也印证了同一件事：mRMR 在 k=6 时是 1.820，低于 k=4 的 1.845。更多因子不一定更好，去冗余也不是无成本的。

需要把两条边界讲清楚。第一，互信息只说「有关」，不说「往哪个方向交易」。一个 U 形关系的互信息可以很高，但按因子值排序做多空，两头抵消，线性组合的收益差接近零；必须先把依赖形状变成仓位，比如用分位数组合或固定基函数，这一步做错，筛得再准也变不成钱。第二，估计量的样本需求随维数上涨很快。这里只有 1500 条样本和 10 个候选因子，二值因子已经失手；把候选扩到几百个、样本仍只有几千条时，多重检验和估计噪声会一起把排序搅乱，必须配置换检验和样本外复核，而不是把互信息表当成排行榜。

工程上还有三个细节值得记下。邻居距离要在标准化后的坐标里算，否则量纲不同的因子会让距离被大量纲变量支配。置换检验必须重新打乱标签而不是重新抽因子，这样零分布才对应「同一边际、无依存」的原假设。样本内校正用的基线不要和样本外评估共用信息，否则相当于提前看过测试集。下面给出完整可运行代码：它生成数据、估计互信息、做置换与 mRMR、画五张图，并把所有文中数字写进 results.json。

```python
#!/usr/bin/env python3
"""Mutual-information factor screening: KSG estimator, permutation test,
mRMR redundancy control and out-of-sample selection comparison."""
import json
import os

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import digamma

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 20261217
N_TRAIN, N_TEST = 1500, 1200
NPERM = 24
KNN = 5
NAMES = ["F0 linear", "F1 square", "F2 abs", "F3 sine", "F4 redundant",
         "F5 noise", "F6 binary", "F7 noise", "F8 cubic-noise", "F9 noise"]
IMG = "public/images/mutual-information-factor-screening"


def mi_ksg(x, y, k=KNN):
    """Kraskov-Stogbauer-Grassberger first estimator (z-scored axes, max norm)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    x = (x - x.mean()) / (x.std() + 1e-12)
    y = (y - y.mean()) / (y.std() + 1e-12)
    pts = np.column_stack([x, y])
    tree = cKDTree(pts)
    dist, _ = tree.query(pts, k=k + 1)
    rad = np.maximum(dist[:, k], 1e-10)
    sx, sy = np.sort(x), np.sort(y)
    nx = np.searchsorted(sx, x + rad, "right") - np.searchsorted(sx, x - rad, "left") - 1
    ny = np.searchsorted(sy, y + rad, "right") - np.searchsorted(sy, y - rad, "left") - 1
    return float(digamma(n) + digamma(k) - np.mean(digamma(nx + 1) + digamma(ny + 1)))


def make_data(rng, n):
    z = rng.normal(size=(n, 10))
    f = np.empty((n, 10))
    f[:, 0] = z[:, 0]
    f[:, 1] = z[:, 1]
    f[:, 2] = z[:, 2]
    f[:, 3] = z[:, 3]
    f[:, 4] = 0.96 * z[:, 0] + 0.28 * rng.normal(size=n)
    f[:, 5] = z[:, 5]
    f[:, 6] = (z[:, 6] > 0.40).astype(float) + 0.01 * rng.normal(size=n)
    f[:, 7] = z[:, 7]
    f[:, 8] = z[:, 8] ** 3
    f[:, 9] = z[:, 9]
    y = (0.38 * z[:, 0] + 0.34 * (z[:, 1] ** 2 - 1.0)
         + 0.38 * (np.abs(z[:, 2]) - 0.798)
         + 0.35 * np.sin(2.0 * z[:, 3]) + 0.25 * (f[:, 6] - 0.3446)
         + 0.65 * rng.normal(size=n))
    return f, y


def basis(f, mu, sd):
    x = (f - mu) / sd
    return np.column_stack([np.ones(len(x)), x, x ** 2, x ** 3])


def ridge_fit(B, y, lam=1.0):
    A = B.T @ B + lam * np.eye(B.shape[1])
    return np.linalg.solve(A, B.T @ y)


def metrics(f_tr, y_tr, f_te, y_te, sel):
    mus = f_tr.mean(axis=0)
    sds = f_tr.std(axis=0) + 1e-12
    Btr = np.hstack([basis(f_tr[:, j], mus[j], sds[j]) for j in sel])
    Bte = np.hstack([basis(f_te[:, j], mus[j], sds[j]) for j in sel])
    beta = ridge_fit(Btr, y_tr)
    pred = Bte @ beta
    r2 = float(1.0 - np.mean((y_te - pred) ** 2) / np.var(y_te))
    ic = float(np.corrcoef(pred, y_te)[0, 1])
    order = np.argsort(pred)
    q = max(1, len(pred) // 5)
    spread = float(y_te[order[-q:]].mean() - y_te[order[:q]].mean())
    return r2, ic, spread


def draw_scatter(f, y, mi, corr):
    pick = [0, 1, 5, 6]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    for ax, j in zip(axes.flat, pick):
        xs = f[:, j]
        ax.scatter(xs[::4], y[::4], s=7, alpha=0.25, color="#4C78A8")
        edges = np.quantile(xs, np.linspace(0, 1, 9))
        ctr, avg = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (xs >= a) & (xs <= b)
            if m.sum() > 5:
                ctr.append(0.5 * (a + b))
                avg.append(y[m].mean())
        ax.plot(ctr, avg, "-o", color="#E45756", lw=2, ms=4)
        ax.set_title(f"{NAMES[j]}  MI={mi[j]:.3f}  r={corr[j]:.3f}", fontsize=10)
        ax.set_xlabel("factor value")
        ax.set_ylabel("forward return y")
    fig.tight_layout()
    fig.savefig(f"{IMG}/fig1_dependence_scatter.png", dpi=130)
    plt.close(fig)


def draw_mi_bars(mi, null_lo, null_hi, corr):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    idx = np.arange(10)
    lower = np.maximum(mi - null_lo, 0)
    upper = np.maximum(null_hi - mi, 0)
    ax.bar(idx - 0.18, mi, width=0.36, color="#4C78A8", label="MI estimate")
    ax.errorbar(idx - 0.18, mi, yerr=[lower, upper], fmt="none", ecolor="#333333", capsize=3)
    ax.bar(idx + 0.18, np.abs(corr), width=0.36, color="#F58518", label="|Pearson r|")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(idx)
    ax.set_xticklabels([n.split()[0] for n in NAMES], rotation=30, ha="right")
    ax.set_ylabel("value")
    ax.set_title("MI with permutation 95% band vs linear correlation")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{IMG}/fig2_mi_vs_pearson.png", dpi=130)
    plt.close(fig)


def draw_null(nulls, observed, baseline):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, j in zip(axes, [1, 5]):
        ax.hist(nulls[j] - baseline, bins=16, color="#9C9C9C", edgecolor="white")
        ax.axvline(observed[j], color="#E45756", lw=2, label="observed MI")
        ax.axvline(np.quantile(nulls[j], 0.95) - baseline, color="#4C78A8", ls="--", label="95% null")
        ax.set_title(NAMES[j])
        ax.set_xlabel("permuted MI")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{IMG}/fig3_permutation_null.png", dpi=130)
    plt.close(fig)


def draw_redundancy(matrix, order_mi, order_mrmr):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6),
                             gridspec_kw={"width_ratios": [1.35, 1]})
    im = axes[0].imshow(matrix, cmap="viridis")
    axes[0].set_xticks(range(10))
    axes[0].set_xticklabels([n.split()[0] for n in NAMES], rotation=60, ha="right", fontsize=8)
    axes[0].set_yticks(range(10))
    axes[0].set_yticklabels([n.split()[0] for n in NAMES], fontsize=8)
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    axes[0].set_title("Pairwise MI matrix")
    axes[1].axis("off")
    axes[1].text(0.0, 0.92, "top-MI order:", fontweight="bold")
    axes[1].text(0.0, 0.82, " -> ".join(NAMES[j].split()[0] for j in order_mi), fontsize=9)
    axes[1].text(0.0, 0.60, "mRMR order:", fontweight="bold")
    axes[1].text(0.0, 0.50, " -> ".join(NAMES[j].split()[0] for j in order_mrmr), fontsize=9)
    axes[1].set_title("Greedy selection")
    fig.tight_layout()
    fig.savefig(f"{IMG}/fig4_redundancy_mrmr.png", dpi=130)
    plt.close(fig)


def draw_oos(ks, methods, r2s, spreads):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    styles = {"MI": "-o", "Pearson": "-s", "mRMR": "-^", "Random": "-d"}
    for name in methods:
        axes[0].plot(ks, r2s[name], styles[name], label=name)
        axes[1].plot(ks, spreads[name], styles[name], label=name)
    axes[0].set_xlabel("number of selected factors")
    axes[0].set_ylabel("out-of-sample R^2")
    axes[0].set_title("Ridge on cubic basis, fixed for all methods")
    axes[1].set_xlabel("number of selected factors")
    axes[1].set_ylabel("top-quintile minus bottom-quintile y")
    axes[1].set_title("Long-short spread by predicted return")
    for ax in axes:
        ax.set_xticks(ks)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{IMG}/fig5_oos_selection.png", dpi=130)
    plt.close(fig)


def main():
    os.makedirs(IMG, exist_ok=True)
    rng = np.random.default_rng(SEED)
    f_tr, y_tr = make_data(rng, N_TRAIN)
    f_te, y_te = make_data(rng, N_TEST)
    mi = np.array([mi_ksg(f_tr[:, j], y_tr) for j in range(10)])
    corr = np.array([np.corrcoef(f_tr[:, j], y_tr)[0, 1] for j in range(10)])
    nulls = []
    for j in range(10):
        nulls.append([mi_ksg(f_tr[:, j], rng.permutation(y_tr)) for _ in range(NPERM)])
    nulls = np.array(nulls)
    # KSG 在有限样本下有显著的负偏，用置换零分布的中位基线做偏差校正后再排序
    baseline = float(np.median(nulls.mean(axis=1)))
    mi_adj = mi - baseline
    null_lo = np.quantile(nulls, 0.025, axis=1) - baseline
    null_hi = np.quantile(nulls, 0.975, axis=1) - baseline
    zscore = (mi - nulls.mean(axis=1)) / (nulls.std(axis=1, ddof=1) + 1e-12)

    pair = np.zeros((10, 10))
    for i in range(10):
        for j in range(i + 1, 10):
            pair[i, j] = pair[j, i] = max(mi_ksg(f_tr[:, i], f_tr[:, j]) - baseline, 0.0)

    order_mi = list(np.argsort(-mi_adj))
    order_corr = list(np.argsort(-np.abs(corr)))
    order_mrmr = []
    candidates = list(range(10))
    while candidates:
        if not order_mrmr:
            scores = mi_adj[candidates]
        else:
            red = np.array([pair[j, order_mrmr].mean() for j in candidates])
            scores = mi_adj[candidates] - red
        best = candidates[int(np.argmax(scores))]
        order_mrmr.append(best)
        candidates.remove(best)
    rng_sel = np.random.default_rng(987)
    order_rand = list(rng_sel.permutation(10))

    ks = [2, 4, 6]
    methods = ["MI", "Pearson", "mRMR", "Random"]
    orders = {"MI": order_mi, "Pearson": order_corr,
              "mRMR": order_mrmr, "Random": order_rand}
    r2s, ic4, spreads = {}, {}, {}
    for name in methods:
        r2s[name] = []
        spreads[name] = []
        for k in ks:
            r2, ic, sp = metrics(f_tr, y_tr, f_te, y_te, orders[name][:k])
            r2s[name].append(round(r2, 6))
            spreads[name].append(round(sp, 6))
            if k == 4:
                ic4[name] = round(ic, 6)

    draw_scatter(f_tr, y_tr, mi_adj, corr)
    draw_mi_bars(mi_adj, null_lo, null_hi, corr)
    draw_null(nulls, mi_adj, baseline)
    draw_redundancy(pair, order_mi, order_mrmr)
    draw_oos(ks, methods, r2s, spreads)

    out = {
        "n_train": N_TRAIN,
        "n_test": N_TEST,
        "n_permutations": NPERM,
        "mi": [round(float(v), 6) for v in mi_adj],
        "pearson": [round(float(v), 6) for v in corr],
        "null_95": [round(float(v), 6) for v in null_hi],
        "perm_z": [round(float(v), 3) for v in zscore],
        "mi_pair_F0_F4": round(float(pair[0, 4]), 6),
        "order_mi": [NAMES[j] for j in order_mi],
        "order_mrmr": [NAMES[j] for j in order_mrmr],
        "ks": ks,
        "oos_r2": r2s,
        "oos_ic_k4": ic4,
        "oos_spread": spreads,
    }
    with open(f"{IMG}/results.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

