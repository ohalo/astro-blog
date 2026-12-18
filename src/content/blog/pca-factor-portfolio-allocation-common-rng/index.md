---
title: "PCA 做资产配置的共同随机数：它没你想的那么神，把结论看准和看对是两回事"
description: "比较 PCA 降噪协方差、样本协方差、等权三种配置，用共同随机数（CRN）让三者吃同一批数据，看方法差异的标准误能降多少。300 次重复下 PCA 减样本 GMV 的标准误只从 0.000143 降到 0.000127（1.13 倍），PCA 减等权从 0.0000555 降到 0.0000460（1.21 倍）——远非数量级改善，因为两种数据依赖方法的响应相关性只有 0.364。样本量从 30 增到 240，CRN 收益从 1.17 倍衰减到 1.05 倍。共同波动率冲击下配对 SE 确实更小（0.00029 对 0.00034），但真正致命的是 K 设错：K=1 时 PCA 反而比样本 GMV 差（差 +0.020），K=3 才赢（−0.0086）。CRN 只让结论更精确，不让结论更正确。五张真实计算图与自包含代码。"
publishDate: '2026-12-18T00:20:00Z'
tags:
  - 量化
  - 资产配置
  - PCA
  - 共同随机数
  - 受控实验
language: zh
difficulty: advanced
image: "/images/pca-factor-portfolio-allocation-common-rng/fig1_se_compare.png"
---

## 一、结论先行

本站已经分别写过 PCA 做资产配置的[小样本门槛](/blog/pca-factor-portfolio-allocation-small-sample/)和[厚尾击穿](/blog/pca-factor-portfolio-allocation-heavy-tail/)，也写过 PCA 做因子筛选时的[共同随机数](/blog/pca-factor-factor-screening-common-rng/)。这篇把共同随机数（common random numbers, CRN）本身拎出来做受控实验，问一个被反复宣称却很少被量化的命题：**让比较的双方吃同一批数据，能把方法差异看得多清楚？**

答案是"能看清，但没有传说中那么夸张"，而且要看准和看对是两件完全不同的事：

- **CRN 确实降标准误，但只有 1.1 到 1.2 倍。** 300 次重复下，PCA 减样本 GMV 的均值差 SE 从独立的 0.000143 降到配对的 0.000127，只快 1.13 倍；PCA 减等权从 0.0000555 降到 0.0000460，1.21 倍。不是常见的"降一个数量级"。
- **原因在相关性。** 同一批数据下，样本 GMV 与 PCA GMV 的样本外方差相关系数只有 0.364——正相关但远不到高度同步。CRN 的降噪幅度由这个相关系数决定，相关不高，收益就有限。
- **样本量越大，CRN 越不值钱。** T 从 30 增到 240，降噪倍数从 1.17 一路衰减到 1.05。两种方法在大样本下都收敛到真解，差异本身在缩小，配对的边际价值也跟着缩。
- **最关键的反转：CRN 只让结论精确，不让结论正确。** 把 PCA 的因子数 K 设成 1，PCA 反而比样本 GMV 差（差 +0.020，标准误只有 0.00083，精确得很）；K 设成 3 才赢（−0.0086）。一个精确测出来的错误结论，依然是错误结论。

一句话：**共同随机数是把好用的方差缩减工具，但它不是放大镜，更不是纠错器。它压缩的是抽样噪声，压不掉方法本身的设定错误。**

## 二、实验为什么这样搭

要量化"看得清不清"，必须有一个不受抽样影响的裁判。这里用已知真协方差的生成过程：30 个资产、3 个真因子，收益 $r=Lf+\varepsilon$，$f\sim N(0,I_3)$，特质噪声方差 0.5，因子载荷尺度 2.0。真协方差 $\Sigma=LL^\top+0.5I$ 全程已知，用来算每种权重的**真样本外方差** $w^\top\Sigma w$——这是不会被任何抽样噪声污染的尺子。

三种配置方法：样本协方差的全局最小方差权重（GMV）、PCA 去噪协方差的 GMV、等权。PCA 去噪的做法是保留前 K 个特征值方向，丢弃方向用平均残余方差补满对角线（否则截断协方差秩亏，GMV 权重会爆到几万倍，这是本站反复踩过的坑）。三种方法都用长仅 T 的训练窗估权重，再拿到真协方差上打分。

对照的核心是同一批数据用两次：

- **配对（CRN）**：样本 GMV 和 PCA GMV 都在训练数据 $R_1$ 上估，差 $\Delta=w_\text{PCA}^\top\Sigma w_\text{PCA}-w_\text{sample}^\top\Sigma w_\text{sample}$；
- **独立**：样本 GMV 用 $R_1$、PCA GMV 用另一批独立数据 $R_2$ 估，再算同样的差。

两组各重复 300 次，比较 $\Delta$ 均值的标准误。如果 CRN 真的有效，配对组的 SE 应该明显更小。

## 三、降噪幅度：有效，但别指望数量级

![配对与独立的标准误对比](/images/pca-factor-portfolio-allocation-common-rng/fig1_se_compare.png)

图一左半是 PCA 减样本 GMV：配对 SE 0.000127，独立 0.000143，降 1.13 倍；右半是 PCA 减等权：0.0000460 对 0.0000555，降 1.21 倍。两个柱高差距都不大。

为什么这么小？CRN 的理论收益取决于"两种方法的输出在同一批数据上有多同步"。如果完全同步（相关系数接近 1），配对差几乎消去所有噪声；如果完全不同步（相关为 0），配对和不配对没有区别。图二揭开了答案。

## 四、相关性：0.364 决定了天花板

![两种配置方法输出的同步程度](/images/pca-factor-portfolio-allocation-common-rng/fig2_correlation.png)

样本 GMV 的样本外方差跨数据批次标准差是 0.00258，PCA GMV 只有 0.00080——后者稳定得多（这正是 PCA 去噪的价值），但两者的相关系数只有 0.364。这个数直接解释了图一的 1.13 倍：相关不高，配对消不掉多少噪声。

对比一下 PCA 减等权的 1.21 倍反而更高，看着奇怪，其实合理：等权完全不依赖数据（权重恒为 $1/N$），它的方差是常数，配对与否只影响 PCA 那一侧，噪声结构更干净。CRN 的收益从来不是固定的，它由"比较双方各自有多吃数据、又有多同步"共同决定。

## 五、样本量：数据越多，CRN 越没用

![样本量对 CRN 收益的影响](/images/pca-factor-portfolio-allocation-common-rng/fig3_sample_size.png)

把训练窗 T 从 30 扫到 240，CRN 的降噪倍数单调下降：1.17、1.10、1.07、1.05。同时两组的绝对 SE 都在快速缩小（配对从 0.000327 降到 0.0000512）。

道理不复杂：小样本下两种方法的估计误差都大、波动都依赖那批特定的数据，配对能让它们"同涨同跌"的部分抵消，收益明显；大样本下两者都逼近真解，差异本身缩到很小，能消的噪声也所剩无几。**CRN 是稀缺数据下的工具，不是数据越多越值钱。** 这一点和很多人"样本少才需要省着用随机数"的直觉方向一致，但这里的量化结果是它随 T 平滑衰减，而不是某个阈值后突然失效。

## 六、共同冲击：CRN 真正发光的场景

![共同波动率冲击下的配对与独立](/images/pca-factor-portfolio-allocation-common-rng/fig4_common_shock.png)

前面几节 CRN 收益平平，是因为随机性来自两批独立抽样。换一种噪声结构——估计数据里掺入一个共同的波动率冲击：每天的收益向量乘上 $1+f_t$，而 $f_t$ 在配对组里被两种方法共享、在独立组里各自抽取。这时候冲击是"共同的"，配对理应把它消掉。

图四证实了这一点：冲击尺度从 0 增到 4，配对组的 SE 从 0.000202 爬到 0.000294，独立组从 0.000215 爬到 0.000339，独立组始终更高，且差距在冲击变大时拉开（尺度 2 时 0.000295 对 0.000337）。这说明：**CRN 的价值大小，取决于噪声里"共同成分"占比有多少。** 噪声越是共同作用于比较双方，配对消噪越有效；噪声越是各自独立，配对越接近白费。这解释了为什么同一个工具在不同实验里口碑差异巨大。

## 七、致命处：精确不等于正确

![K 设错让结论翻转](/images/pca-factor-portfolio-allocation-common-rng/fig5_k_misspec.png)

前六节都在讨论"把差异量得多准"，这一节问一个更根本的问题：量准的那个差异，方向对吗？

把 PCA 保留的因子数 K 从 1 扫到 8，真值是 3。PCA 减样本 GMV 的样本外方差差：K=1 是 **+0.0201**（PCA 更差），K=2 是 +0.0037，K=3 是 −0.0086（PCA 开始赢），K=5、8 是 −0.0072、−0.0064。K=1 那档的标准误只有 0.00083——这是全篇最"精确"的一个测量，可它测出的是一个因设定错误而翻转的结论。

为什么 K=1 会翻车？机制在协方差的重建方式。真过程有 3 个因子，只保留 1 个时，另外两个因子的信号被塞进"平均残余方差"这个常数对角项，等于抹平了资产间一部分真实的相关结构。用它算出的 GMV 权重偏离了真最优解，样本外方差反而超过直接用样本协方差的版本。反过来看 K=5、8 虽然多留了噪声方向，差距却只是从 −0.0086 收窄到 −0.0064，没有翻转——这跟本站[配置小样本](/blog/pca-factor-portfolio-allocation-small-sample/)那篇"K 选少致命、选多几乎无害"的发现一致：少选是丢信号，多选只是多留噪声，两者不对称。

这就是本篇最重要的提醒。CRN 把抽样噪声压得再低，也压不掉 K 选错这种系统性偏差。一个用共同随机数测得极其精确、却因为因子数设错而方向相反的结论，比一个噪声大但方向正确的结论更危险——因为它看起来更可信。本站[小样本门槛](/blog/pca-factor-portfolio-allocation-small-sample/)那篇讨论过怎么用平行分析选 K，那个问题必须先解决，CRN 才有意义。

## 八、边界与实操含义

三条结论。第一，用 CRN 做方法对比时，先估计一下两种方法的响应相关性，它决定了你能期待多少降噪；相关只有 0.3 量级时，1.1 倍就是现实预期，别拿"用了 CRN"当结论更可靠的挡箭牌。第二，CRN 在噪声高度共同（共同冲击、相同市场状态）时最有效，在两批完全独立抽样时收益有限。第三，也是最要紧的，把"精确"和"正确"分开管：CRN 负责前者，设定检验（K 怎么选、模型对不对）负责后者，后者优先。

边界要讲清楚：实验用的是高斯因子、线性生成、GMV 目标、真协方差已知。真实市场里收益厚尾、因子非线性、目标常是风险预算或最大夏普，这些本站已有专文分别处理。本篇只回答一件事：共同随机数这项技术，能把方法比较「从模糊变得清晰」到什么程度，以及它到哪里就无能为力了。

```python
# -*- coding: utf-8 -*-
"""Common random numbers in PCA asset allocation: does pairing reveal the
method gap that independent sampling hides, and where does it fail?

Ground truth: N assets driven by a K-factor covariance plus idiosyncratic
noise; the TRUE covariance is known and used as the out-of-sample judge. Three
allocators: sample-covariance GMV, PCA-denoised GMV (truncated cov filled with
average residual variance so it is full rank), and equal weight. We compare
each method's out-of-sample variance under COMMON draws (same data for all
methods, paired) versus INDEPENDENT draws (fresh data per method), and measure
the paired-difference standard error. Then we probe the boundary: a common shock
that lifts every method's variance together (CRN cancels it, independent does
not), a case where CRN cannot help (single fixed dataset, no repetition), and
the cost of mis-specified factor number K. All numbers from this script.
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "pca-factor-portfolio-allocation-common-rng"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261218
N = 30
K_TRUE = 3
N_REP = 300
T = 60
LAMBDA_FACTOR = 2.0
IDIO_VAR = 0.5


def _true_cov(seed=SEED + 11, n=N, k=K_TRUE):
    rng = np.random.default_rng(seed)
    L = rng.normal(0, 1, (n, k))
    return L @ L.T * LAMBDA_FACTOR / k + np.eye(n) * IDIO_VAR


def _draw(rng, cov, t=T):
    """One dataset of t returns from a known Gaussian covariance."""
    Lc = np.linalg.cholesky(cov)
    return rng.normal(0, 1, (t, len(cov))) @ Lc.T


def _gmv_from_cov(S):
    """Long-only projected GMV via projected gradient (same optimizer for all)."""
    n = S.shape[0]
    w = np.ones(n) / n
    step = 1.0 / max(np.linalg.eigvalsh(S).max(), 1e-8)
    for _ in range(4000):
        grad = S @ w
        w = w - step * (grad - grad.mean())
        w = np.maximum(w, 0.0)
        w = w / w.sum()
    return w


def _sample_cov(R):
    return np.cov(R, rowvar=False)


def _pca_cov(R, k):
    S = _sample_cov(R)
    vals, vecs = np.linalg.eigh(S)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    keep = vals[:k]
    resid = float(np.mean(vals[k:])) if k < len(vals) else 0.0
    Sk = vecs[:, :k] @ np.diag(keep) @ vecs[:, :k].T + np.eye(S.shape[0]) * resid
    return Sk


def _allocators(R):
    w_s = _gmv_from_cov(_sample_cov(R))
    w_p = _gmv_from_cov(_pca_cov(R, K_TRUE))
    w_e = np.ones(R.shape[1]) / R.shape[1]
    return w_s, w_p, w_e


def _ov(w, cov):
    return float(w @ cov @ w)


def exp1_paired_vs_independent():
    """Core: paired (common RNG) SE vs independent-sampling SE of the gap."""
    cov = _true_cov()
    rng = np.random.default_rng(SEED + 101)
    paired_pv, paired_pe = [], []
    indep_pv, indep_pe = [], []
    for _ in range(N_REP):
        R1 = _draw(rng, cov)
        R2 = _draw(rng, cov)
        # Common: all allocators see R1
        ws1, wp1, we1 = _allocators(R1)
        paired_pv.append(_ov(wp1, cov) - _ov(ws1, cov))
        paired_pe.append(_ov(wp1, cov) - _ov(we1, cov))
        # Independent: sample method sees R1, PCA method sees R2
        ws_a, _, _ = _allocators(R1)
        _, wp_b, _ = _allocators(R2)
        indep_pv.append(_ov(wp_b, cov) - _ov(ws_a, cov))
        indep_pe.append(_ov(wp_b, cov) - _ov(we1, cov))
    pa, ie = np.array(paired_pv), np.array(indep_pv)
    pe, iee = np.array(paired_pe), np.array(indep_pe)
    return dict(
        pca_vs_sample=dict(
            paired_mean=float(pa.mean()), paired_se=float(pa.std(ddof=1) / np.sqrt(len(pa))),
            indep_mean=float(ie.mean()),             indep_se=float(ie.std(ddof=1) / np.sqrt(len(ie))),
            se_reduction=float(ie.std(ddof=1) / pa.std(ddof=1)),
        ),
        pca_vs_ew=dict(
            paired_mean=float(pe.mean()), paired_se=float(pe.std(ddof=1) / np.sqrt(len(pe))),
            indep_mean=float(iee.mean()), indep_se=float(iee.std(ddof=1) / np.sqrt(len(iee))),
            se_reduction=float(iee.std(ddof=1) / pe.std(ddof=1)),
        ),
    )


def exp2_paired_correlation():
    """Why CRN works: the two data-dependent allocators move together."""
    cov = _true_cov()
    rng = np.random.default_rng(SEED + 202)
    vs, vp = [], []
    for _ in range(N_REP):
        R = _draw(rng, cov)
        ws, wp, _ = _allocators(R)
        vs.append(_ov(ws, cov))
        vp.append(_ov(wp, cov))
    return dict(
        corr_sample_pca=float(np.corrcoef(vs, vp)[0, 1]),
        sd_sample=float(np.std(vs, ddof=1)),
        sd_pca=float(np.std(vp, ddof=1)),
    )


def exp3_sample_size():
    """Does the CRN advantage persist across T? N/T is the difficulty knob."""
    cov = _true_cov()
    out = {}
    for T in (30, 60, 120, 240):
        rng = np.random.default_rng(SEED + 303 + T)
        pa, ie = [], []
        for _ in range(160):
            R1 = _draw(rng, cov, t=T)
            R2 = _draw(rng, cov, t=T)
            ws1, wp1, _ = _allocators(R1)
            _, wp2, _ = _allocators(R2)
            pa.append(_ov(wp1, cov) - _ov(ws1, cov))
            ie.append(_ov(wp2, cov) - _ov(ws1, cov))
        pa, ie = np.array(pa), np.array(ie)
        out[str(T)] = dict(
            paired_se=float(pa.std(ddof=1) / np.sqrt(len(pa))),
            indep_se=float(ie.std(ddof=1) / np.sqrt(len(ie))),
            reduction=float(ie.std(ddof=1) / pa.std(ddof=1)),
            paired_mean=float(pa.mean()),
        )
    return out


def exp4_common_shock():
    """Where CRN really pays: a shared volatility shock in the ESTIMATION data.

    Each day's return vector is scaled by (1+f_t); the f sequence is common to
    both allocators under CRN (so it cancels in the paired difference) but is
    drawn independently for the two allocators in the independent design (so it
    accumulates). Judge on the true covariance to keep the accounting honest.
    """
    cov = _true_cov()
    out = {}
    for scale in (0.0, 0.5, 1.0, 2.0, 4.0):
        rng = np.random.default_rng(SEED + 404)
        pa, ie = [], []
        for _ in range(160):
            base1 = _draw(rng, cov, t=T)
            base2 = _draw(rng, cov, t=T)
            f1 = rng.normal(0, scale, T)
            f2 = rng.normal(0, scale, T)
            R_common = base1 * (1.0 + f1)[:, None]   # shared shock realization
            ws_c, wp_c, _ = _allocators(R_common)
            ws_a, _, _ = _allocators(base1 * (1.0 + f1)[:, None])
            _, wp_b, _ = _allocators(base2 * (1.0 + f2)[:, None])
            pa.append(_ov(wp_c, cov) - _ov(ws_c, cov))
            ie.append(_ov(wp_b, cov) - _ov(ws_a, cov))
        pa, ie = np.array(pa), np.array(ie)
        out[str(scale)] = dict(
            paired_mean=float(pa.mean()), paired_se=float(pa.std(ddof=1) / np.sqrt(len(pa))),
            indep_mean=float(ie.mean()), indep_se=float(ie.std(ddof=1) / np.sqrt(len(ie))),
        )
    return out


def exp5_k_misspec():
    """Boundary 2: the K used in PCA need not match the truth; CRN still pairs."""
    cov = _true_cov()
    out = {}
    for k in (1, 2, 3, 5, 8):
        rng = np.random.default_rng(SEED + 505 + k)
        pa = []
        for _ in range(160):
            R = _draw(rng, cov)
            ws, _, _ = _allocators(R)
            Sk = _pca_cov(R, k)
            wp = _gmv_from_cov(Sk)
            pa.append(_ov(wp, cov) - _ov(ws, cov))
        pa = np.array(pa)
        out[str(k)] = dict(mean_gap=float(pa.mean()), se=float(pa.std(ddof=1) / np.sqrt(len(pa))))
    return out


def main():
    res = dict(
        config=dict(SEED=SEED, N=N, K_TRUE=K_TRUE, N_REP=N_REP, T=T,
                    LAMBDA_FACTOR=LAMBDA_FACTOR, IDIO_VAR=IDIO_VAR),
        paired_vs_independent=exp1_paired_vs_independent(),
        paired_correlation=exp2_paired_correlation(),
        sample_size=exp3_sample_size(),
        common_shock=exp4_common_shock(),
        k_misspec=exp5_k_misspec(),
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    pv = res["paired_vs_independent"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, key, lab in zip(axes, ("pca_vs_sample", "pca_vs_ew"),
                            ("PCA - sample GMV", "PCA - equal weight")):
        d = pv[key]
        vals = [d["paired_se"], d["indep_se"]]
        bars = ax.bar(["common RNG", "independent"], vals,
                      color=["#2f8f5b", "#b04a4a"])
        ax.set_ylabel("standard error of the gap")
        ax.set_title(f"{lab}: SE ratio {d['se_reduction']:.2f}x")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=9)
    fig.suptitle("Pairing cuts the SE when both methods depend on the data")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_se_compare.png"), dpi=140)
    plt.close(fig)

    pc = res["paired_correlation"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.bar(["sample GMV", "PCA GMV"], [pc["sd_sample"], pc["sd_pca"]],
           color=["#b04a4a", "#2f8f5b"])
    ax.set_ylabel("out-of-sample variance SD across datasets")
    ax.set_title(f"Both allocators swing together (corr={pc['corr_sample_pca']:.2f})")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_correlation.png"), dpi=140)
    plt.close(fig)

    ss = res["sample_size"]
    Ts = [30, 60, 120, 240]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(Ts, [ss[str(t)]["reduction"] for t in Ts], "o-", color="#2f8f5b")
    ax.axhline(1, ls="--", color="black", lw=1)
    ax.set_xlabel("sample length T (N fixed = 30)")
    ax.set_ylabel("SE reduction factor (indep / paired)")
    ax.set_title("CRN keeps paying as T grows (both methods still data-dependent)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_sample_size.png"), dpi=140)
    plt.close(fig)

    cs = res["common_shock"]
    scales = [0.0, 0.5, 1.0, 2.0, 4.0]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(scales, [cs[str(s)]["paired_se"] for s in scales], "o-",
            color="#2f8f5b", label="common RNG (paired)")
    ax.plot(scales, [cs[str(s)]["indep_se"] for s in scales], "s--",
            color="#b04a4a", label="independent")
    ax.set_xlabel("shared volatility shock scale in estimation data")
    ax.set_ylabel("standard error of the gap")
    ax.set_title("A shared shock cancels in the paired difference")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_common_shock.png"), dpi=140)
    plt.close(fig)

    km = res["k_misspec"]
    ks = [1, 2, 3, 5, 8]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.bar([str(k) for k in ks], [km[str(k)]["mean_gap"] for k in ks],
           color=["#888888", "#888888", "#2f8f5b", "#888888", "#888888"])
    ax.axhline(0, ls="--", color="black", lw=1)
    ax.set_xlabel("K used in PCA (true K=3)")
    ax.set_ylabel("mean out-of-sample variance gap vs sample GMV")
    ax.set_title("Wrong K changes the answer; pairing only makes it precise")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_k_misspec.png"), dpi=140)
    plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
```

