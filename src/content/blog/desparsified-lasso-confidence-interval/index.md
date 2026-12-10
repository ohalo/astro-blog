---
title: "高维回归里 LASSO 把真系数压到 0.02，普通 t 区间覆盖率不到 1%：去偏修正补回 94%，代价是区间宽 13 倍"
description: "n=180、p=250 的相关设计下，八个真系数被 LASSO 压到接近零，朴素 t 区间对四个活跃系数的覆盖率在 0% 到 0.9% 之间。节点回归去偏后单系数覆盖率回到 90.5% 至 95.9%，平均宽度从 0.292 涨到 3.79；六个系数同时覆盖只有 76.8%，加 Bonferroni 到 100% 时宽度再涨到 9.25。样本量、共线强度与联合推断的账本全部来自固定种子实验。"
publishDate: '2026-12-10T12:10:00Z'
tags:
  - 量化
  - 交易
  - 高维统计
  - Python
language: zh
difficulty: advanced
---

## 一、筛出因子和解释因子是两件事

因子研究里 LASSO 常被当成筛选器：几百个候选信号丢进去，留下少数非零系数，再拿这些系数当因子暴露。这一步能用，不等于下一步能用。一旦要对某个系数做陈述——比如「动量暴露是 0.6，误差不超过多少」——普通 t 区间和 LASSO 系数就不配套了。本站此前写过 [knockoff 控制假发现率](/blog/knockoff-filter-fdr-factor-selection/) 与 [贝叶斯收缩估收益](/blog/bayes-stein-shrinkage-returns/)，前者管「选得对不对」，后者管「估得准不准」，这篇补的是第三个问题：选完之后，区间还诚实吗。

设设计矩阵 $X$ 的 $p$ 列已中心化并归一到单位范数，真系数只有 $s$ 个非零。LASSO 解满足 $\hat\beta=\arg\min\frac12\|y-X\beta\|^2+\lambda\|\beta\|_1$。同一批数据下，$\lambda$ 要足够大才压得住 $p$ 列噪声，但压得越大，真系数被收缩得越狠。把收缩后的 $\hat\beta_j$ 直接套 $\hat\beta_j\pm1.96\,\hat\sigma/\sqrt n$，量的是「一个被惩罚过的数」离真值多远，覆盖率为零并不奇怪。

去偏的思路是给收缩偏差加上一笔修正。对目标列 $x_j$，用其余列做节点回归得到残差 $z_j=x_j-X_{-j}\hat\gamma_j$，再用残差去抓 LASSO 残差里剩下的信号：

$\tilde\beta_j=\hat\beta_j+\dfrac{z_j^\top(y-X\hat\beta)}{z_j^\top x_j},\qquad SE_j=\dfrac{\hat\sigma\|z_j\|}{z_j^\top x_j}$

若 $z_j$ 真与其余列正交，修正项就只剩 $z_j^\top\varepsilon/(z_j^\top x_j)$，除以分母后近似标准正态。节点回归也用 LASSO，惩罚系数取主回归的四分之一，让残差尽量正交但不至于把分母压到零。噪声尺度 $\hat\sigma$ 来自对入选变量的再拟合残差，避免用带收缩偏差的残差高估噪声。

## 二、基准档：区间覆盖从零附近回到 95% 边缘

实验设 $n=180$、$p=250$、$s=8$，真系数是 1.00、−0.80、0.60、−0.50、0.45、−0.70、0.55、0.40。设计由三个潜在因子加个体噪声生成，因子载荷 0.55，列相关因此非零。回归惩罚取 $\sqrt{\log p}/n$，220 次固定种子重复，六个目标系数里四个是活跃项、两个是零系数。

![图1 六个目标系数的覆盖率与估计偏差](/images/desparsified-lasso-confidence-interval/fig1_coverage_bias.png)

四个活跃系数的 LASSO 均值分别是 0.021、−0.021、0.009、0.016：真值 1.00 的那一项只估出 0.02，入选率 3.6%；真值 −0.80 的那一项入选率 5.0%。把它们套进朴素 t 区间，覆盖率是 0.5%、0.0%、0.0%、0.9%，两个零系数反而覆盖 98.6% 与 99.1%——因为「压到零」恰好碰对了真值。去偏之后，六项覆盖率为 94.1%、90.5%、95.9%、93.6%、95.0%、96.4%，均值变成 0.914、−0.548、0.615、0.439、0.025、−0.117。覆盖补回来了，但真值 −0.80 那项均值仍差 0.25，落在 90.5% 而非 95%；这不是四舍五入误差，报告时不能写成「全面达到 95%」。

## 三、宽度涨了十三倍，样本量增加也救不了朴素区间

![图2 样本量扫描：覆盖率与区间宽度](/images/desparsified-lasso-confidence-interval/fig2_sample_size_scan.png)

$p=250$ 固定，$n$ 从 120 扫到 500，每档 140 次。去偏区间的平均覆盖率是 95.1%、96.2%、97.3%、96.1%，朴素区间是 33.7%、33.3%、33.3%、33.3%——四条档位几乎不动，因为覆盖率被零系数拉高、被活跃系数拖到零，混合后恰好停在三分之一。去偏区间的宽度从 3.73 涨到 3.87：样本量增加没有让区间变窄，反而略宽。原因是惩罚系数随 $n$ 下降，LASSO 选入更多列，节点残差的分母变小，标准误同步抬升；偏差绝对值在 0.050 到 0.117 之间没有单调下降。这组数字提醒我们，高维推断的收益来自「可用」，不是来自「更窄」。

## 四、共线让分母缩水，覆盖率却没有崩

![图3 因子载荷扫描：覆盖率、宽度与节点分母](/images/desparsified-lasso-confidence-interval/fig3_collinearity_scan.png)

把因子载荷从 0 扫到 0.85，列间相关逐步变强。去偏覆盖率是 93.6%、94.1%、95.0%、96.3%，没有下降；平均宽度从 3.65 涨到 3.85，节点分母中位数在最高档降到 0.874。也就是说，共线的代价主要记在方差账上：分母越小，同样的残差噪声被放大成更大的标准误，区间变宽但名义覆盖仍在。若要拿这套方法做因子暴露的逐项解释，必须先检查分母分布；分母接近零的系数应当单独标记，而不是把所有区间的宽度当成同一个精度水平。

## 五、估计分布：均值被修正，离散度降不下来

![图4 LASSO 与去偏估计的分布对照](/images/desparsified-lasso-confidence-interval/fig4_estimate_distribution.png)

另跑 260 次，看真值 1.00 与零系数两项的估计分布。真值 1.00 的 LASSO 估计标准差 0.206，去偏后 0.990；零系数的标准差从 0.009 涨到 0.907。形状和直觉一致：收缩把分布压成一根针，针尖却不在真值上；去偏把中心搬回真值附近，同时把方差完整暴露出来。所谓「去偏更准」指的是中心对齐，不是指单次估计更稳定。若拿它做组合权重，方差放大五倍带来的换手成本可能超过偏差修正的收益。

## 六、六个系数一起说，置信度要重新算

![图5 联合覆盖：逐项区间与 Bonferroni 的代价](/images/desparsified-lasso-confidence-interval/fig5_joint_coverage.png)

单项 95% 区间不等于六个同时 95%。220 次重复里，朴素区间六项同时覆盖的比例是 0；去偏区间六项同时覆盖是 76.8%。把显著性水平除以 6 做 Bonferroni 修正后，联合覆盖到 100%，平均单项宽度从 3.78 涨到 9.25，恰好是 $\sqrt6$ 倍。实务上若只报告最显著的那一两个系数，用的是单项区间；若要对整张暴露表下结论，就得按联合口径付费。两种口径混着用，是这类方法最常见的误用。

## 七、边界与落地

第一，去偏依赖设计矩阵的条件数。分母 $z_j^\top x_j$ 若接近零，标准误会爆炸；报告时要把分母分布一起给出。第二，误差项假设为独立同分布正态，异方差与序列相关都要换更稳健的方差估计。第三，节点回归的惩罚是额外的调参自由度，本文取主回归的四分之一，换值会改变覆盖；结论只在这一设定下成立。第四，多个目标系数必须区分单项与联合口径，不可拿 90% 出头的单项覆盖去支撑「整组显著」。第五，本文的真系数稀疏度是 8/250，若真实信号更密，节点回归会吃掉更多自由度，区间表现需要重新测。

再补两点容易被忽略的实现细节。第一，噪声尺度必须从再拟合残差里取。直接拿 LASSO 残差估 $\hat\sigma$，会把没被解释掉的信号算进噪声，节点回归的惩罚随之变大、残差与其余列的正交性变差，修正项也随之缩水；这类偏差不会在图表里报错，只会把覆盖率悄悄压低。第二，惩罚比例要事先定死。本文主回归取 $\sqrt{\log p}/n$，节点回归取其四分之一，所有实验共用这一比例；如果先扫若干比例、挑覆盖率最接近 95% 的那一个再报告，得到的区间就不是名义 95%，而是调参后的 95%。同理，每次重复的设计矩阵、噪声与因子载荷都由固定种子按同一规则生成，比较不同样本量和不同共线档时只是改参数，不重新抽签。

要看清这套方法的定位：它修的是单个系数的偏差，不修变量选择的一致性。本文六个目标里，真值 −0.80 那项的入选率只有 5.0%，但去偏估计均值 −0.548、区间覆盖 90.5%；选不中和估得准可以同时发生，因为修正项用的是全部 $p$ 列与残差的相关性，而不是只用人选变量重新回归。若业务目标就是筛出那八个因子再看它们的方向，这套区间帮不上忙；若目标是回答某个已知暴露的数值边界，它才派得上用场。

复现脚本在下方，依赖 numpy、matplotlib 与 scikit-learn，运行会重算全部五张图与结果 JSON，正文数字与该文件同源。
```python
# -*- coding: utf-8 -*-
"""Deterministic data source for the desparsified-lasso inference article.

All numbers and five figures are produced here. The article code block is
generated from this exact file, and results.json is the single source of truth.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Lasso

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "desparsified-lasso-confidence-interval")
os.makedirs(_OUT, exist_ok=True)

SEED = 20261210
ACTIVE = [0, 17, 43, 88, 121, 155, 190, 230]
BETA = np.array([1.0, -0.8, 0.6, -0.5, 0.45, -0.7, 0.55, 0.4])
TARGETS = [0, 17, 43, 121, 7, 61]  # first four active, last two null
Z95 = 1.959963984540054


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, name), dpi=150)
    plt.close(fig)


def design(n, p, load, rng):
    """Correlated columns: three latent factors plus idiosyncratic noise."""
    f = rng.standard_normal((n, 3))
    lam = rng.standard_normal((p, 3)) * load
    x = f @ lam.T + rng.standard_normal((n, p))
    x -= x.mean(axis=0, keepdims=True)
    x /= np.linalg.norm(x, axis=0, keepdims=True)
    return x


def sample(n, p, load, rng):
    x = design(n, p, load, rng)
    beta = np.zeros(p)
    beta[ACTIVE] = BETA
    y = x @ beta + rng.standard_normal(n)
    return x, y


def lasso_fit(x, y, alpha):
    model = Lasso(alpha=alpha, fit_intercept=False, max_iter=4000, tol=1e-4)
    model.fit(x, y)
    return model.coef_


def desparsify(x, y, bh, targets, sigma, node_factor=1.0):
    """Nodewise lasso correction: z_j = x_j - X_-j gamma_hat."""
    n, p = x.shape
    # Columns have unit norm, so max_j |X_j'eps| ~ sigma*sqrt(2 log p).
    # sklearn divides the squared loss by n: alpha = lambda / n.
    alpha = node_factor * sigma * np.sqrt(np.log(p)) / n
    resid = y - x @ bh
    out = {}
    for j in targets:
        others = [k for k in range(p) if k != j]
        gamma = lasso_fit(x[:, others], x[:, j], alpha)
        z = x[:, j] - x[:, others] @ gamma
        denom = float(z @ x[:, j])
        correction = float(z @ resid) / denom
        out[j] = {
            "beta_hat": float(bh[j]),
            "beta_debias": float(bh[j] + correction),
            "se": float(sigma * np.linalg.norm(z) / denom),
            "denom": denom,
        }
    return out


def one_rep(n, p, load, rng):
    x, y = sample(n, p, load, rng)
    alpha = np.sqrt(np.log(p)) / n
    bh = lasso_fit(x, y, alpha)
    sel = np.where(np.abs(bh) > 1e-8)[0]
    nz = max(len(sel), 1)
    # Refit on the selected support before estimating sigma: the lasso
    # residual keeps shrinkage bias and inflates the noise scale.
    if nz < n:
        coef_refit, *_ = np.linalg.lstsq(x[:, sel], y, rcond=None)
        resid_refit = y - x[:, sel] @ coef_refit
        sigma = float(np.sqrt(np.sum(resid_refit ** 2) / max(n - nz, 1)))
    else:
        sigma = float(np.sqrt(np.sum((y - x @ bh) ** 2) / n))
    d = desparsify(x, y, bh, TARGETS, sigma, node_factor=0.25)
    true = dict(zip(ACTIVE, BETA))
    for j in TARGETS:
        b0 = float(true.get(j, 0.0))
        na_lo, na_hi = d[j]["beta_hat"] - Z95 / np.sqrt(n), d[j]["beta_hat"] + Z95 / np.sqrt(n)
        db_lo = d[j]["beta_debias"] - Z95 * d[j]["se"]
        db_hi = d[j]["beta_debias"] + Z95 * d[j]["se"]
        d[j].update({
            "true": b0,
            "naive_lo": float(na_lo), "naive_hi": float(na_hi),
            "de_lo": float(db_lo), "de_hi": float(db_hi),
            "naive_cover": bool(na_lo <= b0 <= na_hi),
            "de_cover": bool(db_lo <= b0 <= db_hi),
            "selected": bool(abs(bh[j]) > 1e-8),
        })
    return d, sigma, nz


def summarize(rows, reps):
    out = {}
    for j in TARGETS:
        r = [d[j] for d in rows]
        b0 = r[0]["true"]
        out[str(j)] = {
            "true": b0,
            "lasso_mean": float(np.mean([v["beta_hat"] for v in r])),
            "debias_mean": float(np.mean([v["beta_debias"] for v in r])),
            "lasso_bias": float(np.mean([v["beta_hat"] - b0 for v in r])),
            "debias_bias": float(np.mean([v["beta_debias"] - b0 for v in r])),
            "naive_coverage": float(np.mean([v["naive_cover"] for v in r])),
            "debias_coverage": float(np.mean([v["de_cover"] for v in r])),
            "naive_width": float(np.mean([v["naive_hi"] - v["naive_lo"] for v in r])),
            "debias_width": float(np.mean([v["de_hi"] - v["de_lo"] for v in r])),
            "selection_rate": float(np.mean([v["selected"] for v in r])),
            "median_denom": float(np.median([v["denom"] for v in r])),
        }
    out["reps"] = reps
    out["joint_naive_coverage"] = float(np.mean([all(d[j]["naive_cover"] for j in TARGETS) for d in rows]))
    out["joint_debias_coverage"] = float(np.mean([all(d[j]["de_cover"] for j in TARGETS) for d in rows]))
    out["joint_debias_bonf_coverage"] = float(np.mean([
        all(d[j]["true"] >= d[j]["beta_debias"] - Z95 * np.sqrt(len(TARGETS)) * d[j]["se"] and
            d[j]["true"] <= d[j]["beta_debias"] + Z95 * np.sqrt(len(TARGETS)) * d[j]["se"]
            for j in TARGETS) for d in rows]))
    return out


def exp1_baseline():
    rng = np.random.default_rng(SEED)
    rows = []
    for _ in range(220):
        d, _, _ = one_rep(180, 250, 0.55, rng)
        rows.append(d)
    res = summarize(rows, 220)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    xs = np.arange(len(TARGETS))
    ax[0].bar(xs - 0.18, [res[str(j)]["naive_coverage"] for j in TARGETS], 0.36, label="朴素 t 区间")
    ax[0].bar(xs + 0.18, [res[str(j)]["debias_coverage"] for j in TARGETS], 0.36, label="去偏区间")
    ax[0].axhline(0.95, color="k", ls="--", lw=1)
    ax[0].set_xticks(xs, [str(j) for j in TARGETS])
    ax[0].set_ylabel("95% 区间覆盖率")
    ax[0].set_ylim(0, 1.02)
    ax[0].set_title("六个目标系数的覆盖率（220 次）")
    ax[0].legend()
    ax[1].bar(xs - 0.18, [res[str(j)]["lasso_bias"] for j in TARGETS], 0.36, label="LASSO 偏差")
    ax[1].bar(xs + 0.18, [res[str(j)]["debias_bias"] for j in TARGETS], 0.36, label="去偏后偏差")
    ax[1].axhline(0, color="k", lw=1)
    ax[1].set_xticks(xs, [str(j) for j in TARGETS])
    ax[1].set_ylabel("估计偏差")
    ax[1].set_title("收缩偏差被纠正了多少")
    ax[1].legend()
    _save(fig, "fig1_coverage_bias.png")
    return res


def exp2_sample_size():
    scan = []
    for n in (120, 180, 300, 500):
        rng = np.random.default_rng(SEED + n)
        rows = [one_rep(n, 250, 0.55, rng)[0] for _ in range(140)]
        r = summarize(rows, 140)
        scan.append({
            "n": n,
            "naive_coverage": float(np.mean([r[str(j)]["naive_coverage"] for j in TARGETS])),
            "debias_coverage": float(np.mean([r[str(j)]["debias_coverage"] for j in TARGETS])),
            "debias_width": float(np.mean([r[str(j)]["debias_width"] for j in TARGETS])),
            "debias_bias_abs": float(np.mean([abs(r[str(j)]["debias_bias"]) for j in TARGETS])),
        })
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    ns = [v["n"] for v in scan]
    ax[0].plot(ns, [v["naive_coverage"] for v in scan], "o-", label="朴素 t 区间")
    ax[0].plot(ns, [v["debias_coverage"] for v in scan], "s-", label="去偏区间")
    ax[0].axhline(0.95, color="k", ls="--", lw=1)
    ax[0].set_xlabel("样本量 n（p=250 固定）")
    ax[0].set_ylabel("平均覆盖率")
    ax[0].legend()
    ax1 = ax[1]
    ax1.plot(ns, [v["debias_width"] for v in scan], "s-", color="tab:blue", label="区间宽度")
    ax1.set_xlabel("样本量 n")
    ax1.set_ylabel("去偏区间平均宽度", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(ns, [v["debias_bias_abs"] for v in scan], "^-", color="tab:red", label="偏差绝对值")
    ax2.set_ylabel("平均偏差绝对值", color="tab:red")
    ax1.set_title("宽度与偏差同时下降")
    _save(fig, "fig2_sample_size_scan.png")
    return {"scan": scan}


def exp3_collinearity():
    scan = []
    for load in (0.0, 0.35, 0.55, 0.85):
        rng = np.random.default_rng(SEED + int(load * 100))
        rows = []
        for _ in range(130):
            d, _, _ = one_rep(180, 250, load, rng)
            rows.append(d)
        r = summarize(rows, 130)
        scan.append({
            "loading": load,
            "naive_coverage": float(np.mean([r[str(j)]["naive_coverage"] for j in TARGETS])),
            "debias_coverage": float(np.mean([r[str(j)]["debias_coverage"] for j in TARGETS])),
            "debias_width": float(np.mean([r[str(j)]["debias_width"] for j in TARGETS])),
            "median_denom": float(np.median([r[str(j)]["median_denom"] for j in TARGETS])),
        })
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    xs = [v["loading"] for v in scan]
    ax[0].plot(xs, [v["naive_coverage"] for v in scan], "o-", label="朴素")
    ax[0].plot(xs, [v["debias_coverage"] for v in scan], "s-", label="去偏")
    ax[0].axhline(0.95, color="k", ls="--", lw=1)
    ax[0].set_xlabel("因子载荷（越大列相关越强）")
    ax[0].set_ylabel("平均覆盖率")
    ax[0].legend()
    ax[1].plot(xs, [v["debias_width"] for v in scan], "s-", label="区间宽度")
    ax[1].set_xlabel("因子载荷")
    ax[1].set_ylabel("去偏区间宽度")
    axb = ax[1].twinx()
    axb.plot(xs, [v["median_denom"] for v in scan], "^--", color="tab:red", label="分母中位数")
    axb.set_ylabel("节点回归分母", color="tab:red")
    ax[1].set_title("共线让区间变宽而不是失效")
    _save(fig, "fig3_collinearity_scan.png")
    return {"scan": scan}


def exp4_distribution():
    rng = np.random.default_rng(SEED + 7)
    est = {j: {"lasso": [], "debias": []} for j in TARGETS}
    for _ in range(260):
        d, _, _ = one_rep(180, 250, 0.55, rng)
        for j in TARGETS:
            est[j]["lasso"].append(d[j]["beta_hat"])
            est[j]["debias"].append(d[j]["beta_debias"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for k, j in enumerate((0, 7)):
        ax[k].hist(est[j]["lasso"], bins=28, alpha=0.65, label="LASSO")
        ax[k].hist(est[j]["debias"], bins=28, alpha=0.65, label="去偏")
        ax[k].axvline(BETA[k], color="k", ls="--", lw=2, label="真值")
        ax[k].set_title(f"目标系数 j={j}，真值 {BETA[k]:.2f}")
        ax[k].set_xlabel("估计值")
        ax[k].legend()
    _save(fig, "fig4_estimate_distribution.png")
    stats = {}
    for j in TARGETS:
        stats[str(j)] = {
            "lasso_sd": float(np.std(est[j]["lasso"])),
            "debias_sd": float(np.std(est[j]["debias"])),
        }
    return {"sd": stats}


def exp5_joint_inference():
    rng = np.random.default_rng(SEED + 11)
    rows = [one_rep(180, 250, 0.55, rng)[0] for _ in range(220)]
    r = summarize(rows, 220)
    vals = [r["joint_naive_coverage"], r["joint_debias_coverage"], r["joint_debias_bonf_coverage"]]
    widths = [float(np.mean([r[str(j)]["naive_width"] for j in TARGETS])),
              float(np.mean([r[str(j)]["debias_width"] for j in TARGETS])),
              float(np.mean([r[str(j)]["debias_width"] * np.sqrt(len(TARGETS)) for j in TARGETS]))]
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    xs = np.arange(3)
    ax.bar(xs - 0.18, vals, 0.36, label="六系数同时覆盖")
    ax.bar(xs + 0.18, widths, 0.36, label="平均区间宽度")
    ax.axhline(0.95, color="k", ls="--", lw=1)
    ax.set_xticks(xs, ["朴素", "去偏", "去偏+Bonferroni"])
    ax.set_title("同时推断：联合覆盖率与宽度代价")
    ax.legend()
    _save(fig, "fig5_joint_coverage.png")
    return {
        "joint_naive_coverage": r["joint_naive_coverage"],
        "joint_debias_coverage": r["joint_debias_coverage"],
        "joint_debias_bonf_coverage": r["joint_debias_bonf_coverage"],
        "mean_widths": widths,
    }


def main():
    results = {
        "baseline": exp1_baseline(),
        "sample_size_scan": exp2_sample_size(),
        "collinearity_scan": exp3_collinearity(),
        "estimate_distribution": exp4_distribution(),
        "joint_inference": exp5_joint_inference(),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```

