---
title: "多变量概率预测的 Energy Score：边缘 CRPS 和 MSE 都看不出相关性错配，联合评分怎样把相依结构算进账"
description: "固定种子模拟显示：四个协方差不同的高斯预测拥有完全相同的边缘 CRPS 0.52824 与点预测 MSE 1.74662，Energy Score 却从 0.80285 排到 0.86134。相关性从 0.7 改成 0 多付 0.01547，改成 −0.7 多付 0.05849；相关性扫描的最低点落在 0.6579，配对自助 95% 区间 [0.01062, 0.01610]。维度从 2 升到 20，独立预测的相对代价从 0.01040 涨到 0.05665；五资产组合里错协方差把最小方差组合的实现波动从 0.0935 抬到 0.1450。"
publishDate: '2026-12-14T19:20:00Z'
tags:
  - 量化
  - 风险管理
  - 概率预测
  - Python
language: zh
difficulty: advanced
image: /images/energy-score-multivariate-forecast/fig1_marginal_blindness.png
---

做多资产策略的人天天在报预测：明天五个品种各涨跌多少、波动多大。可真正决定组合风险的，是这些预测之间的相依结构。奇怪的是，我们用来验收预测的工具几乎全是边缘指标——每个资产单独看 CRPS，点预测看均方误差，波动看覆盖率。它们对相关性错配完全免疫。本文用一个固定随机源的受控实验把这件事量化：四个联合分布截然不同的预测，边缘分数可以一模一样，而 Energy Score 能把它们干净地排开。所有数字由文末代码现场生成。

## 一、一个专门设计的盲区

真值取二维标准正态，相关系数 0.7。四个候选预测都使用正确的边缘分布，标准差全是 1、均值全是 0，只有相关系数不同：正确值 0.7、独立 0、反号 −0.7、过度自信 0.95。目标点从真值分布抽 600 个，每个预测用 512 个共同随机数做蒙特卡洛抽样，所有方案共享同一批随机数，因此分数差异只来自协方差。

Energy Score 的定义很朴素：从预测分布抽一个样本 X，量它到实测点 y 的平均距离，再减去两个独立抽样 X、X′ 之间平均距离的一半。第一项奖励准头，第二项奖励分散；只有两项一起看，预测才既不能中心跑偏，也不能把不确定性吹得过大或压得过小。它是严格正常评分规则，期望分数在真分布处取最小。

![图1 相同边缘、不同相关性的四个预测](/images/energy-score-multivariate-forecast/fig1_marginal_blindness.png)

四个预测的平均边缘 CRPS 都是 0.52824，点预测均方误差都是 1.74662，两者完全没有区分度。Energy Score 则给出四个不同数值：正确相关 0.80285，独立 0.81832，过度自信 0.81089，反号 0.86134。相对正确预测，独立的代价是 0.01547，反号的代价是 0.05849，把相关系数从 0.7 抬到 0.95 也要多付 0.00804。注意反号的惩罚最大，而过度自信的惩罚只有它的七分之一——评分规则对方向错误的敏感度远高于对幅度保守的敏感度。

为什么会这样？连续排序概率分数把预测分布拆成对每个阈值的概率判断，然后逐阈值积分；只要每个资产的一维边缘分布不变，这个积分就不会变。均方误差更粗暴，只比较预测均值与实盘点，连分布的宽度都不看。相关系数描述的是两个资产同时偏离均值的同步性，它活在联合分布里，一维摘要天然看不见。换句话说，边缘指标全对而联合指标全错，在数学上是完全可能的，不是实验设计的巧合。评估体系如果只汇报每个品种单独的分数，再多人复核也发现不了协方差被写反。

## 二、评分能不能把隐藏的相关性反推回来

如果评分规则真的正常，那么在一格一格扫描候选相关系数时，Energy Score 的最低点应该靠近真值。把相关系数从 −0.9 扫到 0.95 共 20 格，最低点落在 0.6579，离真值 0.7 只差 0.0421；对应分数 0.86234，而独立方案的分数是 0.87663。这里的绝对水平与上一节不同，是因为这一节换了一个随机种子生成目标点，不可跨节直接相减。

![图2 相关系数扫描与最低点](/images/energy-score-multivariate-forecast/fig2_rho_recovery.png)

对逐观测的分数差做 400 次配对自助，独立减正确的平均差是 0.01349，标准误 0.00140，95% 区间 [0.01062, 0.01610]，400 次重抽全部为正。这里的关键不是显著性，而是配对：四个方案共用同一批目标点与同一批标准正态抽样，差分把蒙特卡洛噪声抵消掉大半。若各自独立抽样，同样的样本量根本分不出 0.013 量级的差别。实践中比较模型必须共用评估样本与随机流，否则评分差异里混进的是抽样噪声。

实现上还有一个容易踩的坑。第二项需要预测样本两两之间的距离，512 个抽样点就是十三万个配对，直接一次性展开成矩阵会很吃内存；本文按 96 行分块累加，同时把自身配对的零距离也计入平均。分块与零项会让单个分数相对严格定义有微小下偏，但所有候选方案的抽样数相同、偏差方向一致，排序与差值完全不受影响。如果拿它去和别人的绝对分数比，就必须改用无偏估计量并统一抽样数，否则比的是实现细节而不是预测质量。

## 三、锐度奖励有边界，维度会放大相关性错误

正常评分规则同时奖励锐度和校准，所以把预测分布压窄不会无限占便宜。固定真相关 0.7，只缩放预测的标准差：0.6 倍时分数 0.9302，0.8 倍 0.8948，1.0 倍 0.8832，1.3 倍 0.8983，1.8 倍 0.9769，最低点正好在真实尺度。0.6 倍与 1.8 倍都比正确尺度差，但 1.8 倍更差，说明高估不确定性比适度低估更伤分数。

![图3 尺度扫描与维度放大效应](/images/energy-score-multivariate-forecast/fig3_scale_dimension.png)

再看维度效应。真相关固定 0.5，维度从 2 涨到 20，独立预测相对正确预测的平均分差从 0.01040 升到 0.02302、0.03702、0.05665，单调放大。反号方案的差距同样从 0.03614 升到 0.06715。这里有个数值细节必须交代：等相关系数矩阵要求相关系数大于 −1/(d−1)，所以高维下的反号方案只能取到 −0.0421，而不是二维时的 −0.5；即便如此，惩罚仍然随维度上升。维度越高，忽略相依结构的代价越大，靠边缘指标验收也就越危险。

## 四、换成组合语言：错协方差究竟亏在哪

把实验搬到五资产。真实协方差由一个共同因子加个体噪声构成，因子载荷是 0.8、0.5、0、−0.4、−0.7，个体波动 0.2。四个候选协方差分别是真矩阵、只留对角、对半收缩到对角、以及把部分载荷反号。它们的边缘标准差完全相同，所以任何边缘指标依然分不出高下。

![图4 协方差模型评分与最小方差权重](/images/energy-score-multivariate-forecast/fig4_portfolio_covariance.png)

Energy Score 的排序是真矩阵 0.79296、对半收缩 0.80897、对角 0.83527、反号 0.88264。收缩比纯对角好，符合直觉：保留一半因子结构总比全丢强。把这四个矩阵分别拿去算最小方差权重，再在同一个真实协方差下实现，实现波动从真矩阵的 0.0935 升到收缩的 0.1237、对角的 0.1450，反号矩阵虽然分数最差，权重却接近等权，实现波动 0.1007 反而尚可。这提醒我们评分与决策目标不是一回事：评分衡量整个联合分布，组合只关心权重方向。对角矩阵的权重把 0.679 押在因子载荷为零的第三只资产上，正是丢掉相关性后的典型误配。

反号矩阵得到近似等权并不是运气。五个载荷反号其中三个后，因子项在横截面上几乎互相抵消，估计出的协方差接近对角同方差，于是最小方差解自然退化为等权。等权在很多真实市场里并不算坏，这也解释了为什么一个评分上明显错误的分布仍能给出可以接受的组合。若要让评分真正服务于决策，应该直接比较目标函数——比如预期效用或实现波动——而把联合评分当作诊断协方差是否可信的前置检查，两者缺一不可。

## 五、要多少期才能发现相关性错了

最后一个实践问题：历史样本很短时，评分差能不能稳定检出。四维、真相关 0.6、每次 320 个抽样点，对独立与正确两个预测做逐期差分，然后分别取前 30、100、400 期做配对自助。30 期时平均差 0.02451、标准误 0.00933、区间 [0.00669, 0.04133]、t 值 2.63；100 期时差 0.02575、标准误 0.00486、t 值 5.30；400 期时差 0.02636、标准误 0.00236、t 值 11.15。

![图5 样本量对相关性误差检出能力的影响](/images/energy-score-multivariate-forecast/fig5_sample_size.png)

即便只有 30 个评估点，这个量级的相关性错误也已经被检出，区间下沿仍为正。但区间宽度从 0.0346 收窄到 0.0088，估计稳定性提升近四倍。对月度调仓的策略，30 个点就是两年半，并不算短；对日频信号，一个月就够。结论不是要多攒样本，而是必须做配对差分——同一批数据、同一批随机流，才能让评分比较真正可用。

```python
# -*- coding: utf-8 -*-
"""Energy score for multivariate probabilistic forecasts.

Deterministic experiment: marginal CRPS and point MSE are blind to a wrong
correlation matrix, while the energy score ranks the correct covariance first.
Running this file regenerates five figures and results.json under
public/images/energy-score-multivariate-forecast/.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "energy-score-multivariate-forecast")
os.makedirs(_OUT, exist_ok=True)

SEED = 20261214
N_OBS = 600
N_DRAW = 512
B_BOOT = 400


def cov_equicorr(d, rho, scale=1.0):
    c = np.full((d, d), rho)
    np.fill_diagonal(c, 1.0)
    return (scale ** 2) * c


def es_parts(Y, Z, chunk=96):
    """Energy-score terms from common random draws.

    term1[i] = mean_j ||Z_j - Y_i||, term2 = mean_{j,k} ||Z_j - Z_k||.
    Self pairs are included with the same count for every forecast, so the
    small downward bias cancels in all model comparisons below.
    """
    t1 = np.empty(len(Y))
    for s in range(0, len(Y), chunk):
        diff = Z[None, :, :] - Y[s:s + chunk, None, :]
        t1[s:s + chunk] = np.mean(np.sqrt(np.sum(diff * diff, axis=2)), axis=1)
    tot, cnt = 0.0, 0
    for s in range(0, len(Z), chunk):
        diff = Z[None, :, :] - Z[s:s + chunk, None, :]
        d = np.sqrt(np.sum(diff * diff, axis=2))
        tot += float(d.sum())
        cnt += d.size
    return t1, tot / cnt


def mean_es(Y, Z):
    t1, t2 = es_parts(Y, Z)
    return float(np.mean(t1) - 0.5 * t2)


def crps_normal(mu, s, y):
    z = (y - mu) / s
    return s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))


def forecast_draws(G, cov):
    return G @ np.linalg.cholesky(cov).T


def paired_gap_ci(gap_vec, n_boot=B_BOOT, seed=SEED):
    """Paired bootstrap of the per-observation ES difference."""
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(gap_vec), size=(n_boot, len(gap_vec)))
    means = gap_vec[idx].mean(axis=1)
    return {
        "mean": float(gap_vec.mean()),
        "se": float(means.std(ddof=1)),
        "lo": float(np.quantile(means, 0.025)),
        "hi": float(np.quantile(means, 0.975)),
        "p_positive": float(np.mean(means > 0)),
    }


def exp1_marginal_blindness():
    r = np.random.default_rng(SEED)
    rho_true = 0.7
    ct = cov_equicorr(2, rho_true)
    Y = r.multivariate_normal(np.zeros(2), ct, size=N_OBS)
    G = r.normal(size=(N_DRAW, 2))
    variants = {
        "correct_rho070": rho_true,
        "independent_rho000": 0.0,
        "sign_flip_rho-070": -rho_true,
        "too_tight_rho095": 0.95,
    }
    rows, gap_obs = {}, {}
    for name, rho in variants.items():
        Z = forecast_draws(G, cov_equicorr(2, rho))
        t1, t2 = es_parts(Y, Z)
        es_obs = t1 - 0.5 * t2
        rows[name] = {
            "rho": rho,
            "es": float(es_obs.mean()),
            "marginal_crps": float(np.mean(crps_normal(0.0, 1.0, Y[:, 0]))),
            "point_mse": float(np.mean(np.sum(Y ** 2, axis=1))),
        }
        gap_obs[name] = es_obs - (t1 - 0.5 * t2) if name == "correct_rho070" else None
    # Recompute paired per-observation gaps against the correct forecast.
    Zc = forecast_draws(G, ct)
    t1c, t2c = es_parts(Y, Zc)
    es_c = t1c - 0.5 * t2c
    for name, rho in variants.items():
        if name == "correct_rho070":
            continue
        Zo = forecast_draws(G, cov_equicorr(2, rho))
        t1o, t2o = es_parts(Y, Zo)
        rows[name]["gap_vs_correct"] = float(np.mean(t1o - 0.5 * t2o - es_c))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    names = list(variants)
    vals = [rows[n]["es"] for n in names]
    bars = ax.bar(names, vals, color=["#2a7f62", "#b03a3a", "#b06b3a", "#6b6bb0"])
    ax.bar_label(bars, fmt="%.4f", fontsize=8)
    ax.set_ylabel("Mean energy score (lower is better)")
    ax.set_title("Identical marginals, very different joint scores")
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_marginal_blindness.png"), dpi=150)
    plt.close(fig)
    return {
        "rho_true": rho_true,
        "es": {k: rows[k]["es"] for k in names},
        "marginal_crps": rows["correct_rho070"]["marginal_crps"],
        "point_mse": rows["correct_rho070"]["point_mse"],
        "gap_independent": rows["independent_rho000"]["gap_vs_correct"],
        "gap_sign_flip": rows["sign_flip_rho-070"]["gap_vs_correct"],
        "gap_too_tight": rows["too_tight_rho095"]["gap_vs_correct"],
    }


def exp2_rho_recovery():
    r = np.random.default_rng(SEED + 1)
    rho_true = 0.7
    Y = r.multivariate_normal(np.zeros(2), cov_equicorr(2, rho_true), size=N_OBS)
    G = r.normal(size=(N_DRAW, 2))
    grid = np.round(np.linspace(-0.9, 0.95, 20), 4)
    es = []
    for rho in grid:
        Z = forecast_draws(G, cov_equicorr(2, float(rho)))
        es.append(mean_es(Y, Z))
    es = np.array(es)
    imin = int(np.argmin(es))
    Zc = forecast_draws(G, cov_equicorr(2, rho_true))
    Zi = forecast_draws(G, cov_equicorr(2, 0.0))
    t1c, t2c = es_parts(Y, Zc)
    t1i, t2i = es_parts(Y, Zi)
    gap = (t1i - 0.5 * t2i) - (t1c - 0.5 * t2c)
    ci = paired_gap_ci(gap, seed=SEED + 11)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(grid, es, marker="o", ms=3.5, color="#235789")
    ax.axvline(rho_true, color="#2a7f62", ls="--", lw=1.4, label="true rho = 0.70")
    ax.axvline(float(grid[imin]), color="#b03a3a", ls=":", lw=1.4, label="argmin = %.2f" % grid[imin])
    ax.set_xlabel("Forecast correlation")
    ax.set_ylabel("Energy score")
    ax.set_title("Proper scoring recovers the hidden correlation")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_rho_recovery.png"), dpi=150)
    plt.close(fig)
    return {
        "grid": grid.tolist(),
        "es": [float(x) for x in es],
        "rho_argmin": float(grid[imin]),
        "es_min": float(es[imin]),
        "es_at_independence": float(es[np.argmin(np.abs(grid - 0.0))]),
        "gap_ci": ci,
    }


def exp3_scale_and_dimension():
    r = np.random.default_rng(SEED + 2)
    ct2 = cov_equicorr(2, 0.7)
    Y = r.multivariate_normal(np.zeros(2), ct2, size=N_OBS)
    G = r.normal(size=(N_DRAW, 2))
    scales = [0.6, 0.8, 1.0, 1.3, 1.8]
    es_scale = []
    for s in scales:
        Z = forecast_draws(G, cov_equicorr(2, 0.7, s))
        es_scale.append(mean_es(Y, Z))
    dim_rows = {}
    for d in (2, 5, 10, 20):
        rd = np.random.default_rng(SEED + 100 + d)
        Yd = rd.multivariate_normal(np.zeros(d), cov_equicorr(d, 0.5), size=400)
        Gd = rd.normal(size=(320, d))
        # An equicorrelation matrix needs rho > -1/(d-1); keep the flipped
        # correlation inside the positive-definite region for every dimension.
        rho_flip = max(-0.5, -0.8 / (d - 1))
        scores = {}
        for tag, rho in (("correct", 0.5), ("independent", 0.0), ("sign_flip", rho_flip)):
            Zd = forecast_draws(Gd, cov_equicorr(d, rho))
            scores[tag] = mean_es(Yd, Zd)
        dim_rows[str(d)] = {
            "rho_flip": float(rho_flip),
            "correct": scores["correct"],
            "independent": scores["independent"],
            "sign_flip": scores["sign_flip"],
            "gap_independent": scores["independent"] - scores["correct"],
            "gap_sign_flip": scores["sign_flip"] - scores["correct"],
        }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(scales, es_scale, marker="o", color="#235789")
    axes[0].axvline(1.0, color="#2a7f62", ls="--", lw=1.2)
    axes[0].set_xlabel("Forecast scale")
    axes[0].set_ylabel("Energy score")
    axes[0].set_title("Sharpness is rewarded only up to truth")
    axes[0].grid(alpha=0.2)
    dims = [int(k) for k in dim_rows]
    axes[1].plot(dims, [dim_rows[str(d)]["gap_independent"] for d in dims],
                 marker="s", color="#b03a3a", label="independent - correct")
    axes[1].plot(dims, [dim_rows[str(d)]["gap_sign_flip"] for d in dims],
                 marker="^", color="#b06b3a", label="sign flip - correct")
    axes[1].set_xlabel("Dimension")
    axes[1].set_ylabel("Mean ES gap")
    axes[1].set_title("Correlation errors cost more in high dimension")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_scale_dimension.png"), dpi=150)
    plt.close(fig)
    return {
        "scales": scales,
        "es_scale": [float(x) for x in es_scale],
        "scale_argmin": float(scales[int(np.argmin(es_scale))]),
        "by_dim": dim_rows,
    }


def exp4_portfolio_covariance():
    beta = np.array([0.8, 0.5, 0.0, -0.4, -0.7])
    sig_idio = 0.2
    st = np.diag(np.full(5, sig_idio ** 2)) + np.outer(beta, beta)
    beta_wrong = beta * np.array([1.0, -1.0, 1.0, -1.0, 1.0])
    sw = np.diag(np.full(5, sig_idio ** 2)) + np.outer(beta_wrong, beta_wrong)
    si = np.diag(np.diag(st))
    ss = 0.5 * st + 0.5 * si
    r = np.random.default_rng(SEED + 3)
    Y = r.multivariate_normal(np.zeros(5), st, size=700)
    G = r.normal(size=(N_DRAW, 5))
    names = {"factor_truth": st, "diagonal": si, "half_shrink": ss, "sign_flip": sw}
    scores, weights = {}, {}
    for name, cov in names.items():
        Z = forecast_draws(G, cov)
        scores[name] = mean_es(Y, Z)
        inv = np.linalg.inv(cov)
        one = np.ones(5)
        w = inv @ one / (one @ inv @ one)
        weights[name] = w
    realized = {}
    for name, w in weights.items():
        rv = Y @ w
        realized[name] = {
            "vol": float(np.std(rv)),
            "turnover_from_truth": float(np.sum(np.abs(w - weights["factor_truth"]))),
            "weights": [float(x) for x in w],
        }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ks = list(names)
    bars = axes[0].bar(ks, [scores[k] for k in ks],
                       color=["#2a7f62", "#b03a3a", "#b06b3a", "#6b6bb0"])
    axes[0].bar_label(bars, fmt="%.3f", fontsize=8)
    axes[0].set_ylabel("Energy score")
    axes[0].set_title("Covariance models ranked jointly")
    axes[0].grid(alpha=0.2, axis="y")
    x = np.arange(5)
    axes[1].plot(x, weights["factor_truth"], marker="o", label="truth")
    axes[1].plot(x, weights["diagonal"], marker="s", label="diagonal")
    axes[1].plot(x, weights["sign_flip"], marker="^", label="sign flip")
    axes[1].axhline(0, color="0.6", lw=0.8)
    axes[1].set_xlabel("Asset")
    axes[1].set_ylabel("Minimum-variance weight")
    axes[1].set_title("Wrong covariance distorts the portfolio")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_portfolio_covariance.png"), dpi=150)
    plt.close(fig)
    return {"energy_score": scores, "realized": realized}


def exp5_sample_size():
    r = np.random.default_rng(SEED + 4)
    ct = cov_equicorr(4, 0.6)
    Y = r.multivariate_normal(np.zeros(4), ct, size=400)
    G = r.normal(size=(320, 4))
    Zc = forecast_draws(G, ct)
    Zi = forecast_draws(G, cov_equicorr(4, 0.0))
    t1c, t2c = es_parts(Y, Zc)
    t1i, t2i = es_parts(Y, Zi)
    gap_all = (t1i - 0.5 * t2i) - (t1c - 0.5 * t2c)
    rows = {}
    for n in (30, 100, 400):
        g = gap_all[:n]
        ci = paired_gap_ci(g, n_boot=B_BOOT, seed=SEED + n)
        rows[str(n)] = {
            "gap": ci["mean"], "se": ci["se"], "lo": ci["lo"], "hi": ci["hi"],
            "p_positive": ci["p_positive"],
            "t_stat": float(ci["mean"] / ci["se"]) if ci["se"] > 0 else None,
        }
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ns = [30, 100, 400]
    est = [rows[str(n)]["gap"] for n in ns]
    err = [[rows[str(n)]["gap"] - rows[str(n)]["lo"] for n in ns],
           [rows[str(n)]["hi"] - rows[str(n)]["gap"] for n in ns]]
    ax.errorbar(ns, est, yerr=err, fmt="o", capsize=4, color="#b03a3a")
    ax.axhline(0, color="0.5", lw=1.0)
    ax.set_xlabel("Number of forecast targets")
    ax.set_ylabel("ES gap: independent minus correct")
    ax.set_title("How many periods to detect a correlation error")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_sample_size.png"), dpi=150)
    plt.close(fig)
    return rows


def main():
    results = {
        "exp1_marginal_blindness": exp1_marginal_blindness(),
        "exp2_rho_recovery": exp2_rho_recovery(),
        "exp3_scale_and_dimension": exp3_scale_and_dimension(),
        "exp4_portfolio_covariance": exp4_portfolio_covariance(),
        "exp5_sample_size": exp5_sample_size(),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```

