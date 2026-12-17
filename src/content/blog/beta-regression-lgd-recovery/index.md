---
title: "违约损失率的 Beta 回归：把 LGD 关在 0 到 1 之间，为什么 OLS 在低违约端越界、高斯残差又把压力尾部概率低估三分之一"
description: "违约损失率天然被关在 0 到 1 之间，直接跑 OLS 会在低违约状态外推出负值，更隐蔽的失误是把尾部形状压平。本文用 1800 条训练样本与 900 条测试样本的合成回收率面板，对比 OLS、常数精度 Beta 回归与宏观相关精度 Beta 回归。真值 logit 系数为 −0.70/0.90/−0.35，拟合得到 −0.695/0.899/−0.345；宏观精度斜率真值 −0.55，估计 −0.611，似然比统计量 164.24、p 约 1.3e−37，说明离散度随宏观恶化而放大确实可被识别。常数精度 8.286 在压力状态降到 3.288。样本外校准最大偏差 Beta 为 0.041、OLS 为 0.077，均方根误差却只差 0.1828 对 0.1843——真正拉开差距的是尾部：宏观状态 M=2 时，P(LGD>0.8) 真值 0.472、Beta 报 0.482、OLS 加高斯残差只报 0.314，低估约三分之一。附完整代码与五张实测图。"
publishDate: '2026-12-17T18:05:00Z'
tags:
  - 量化
  - 信用风险
  - Beta回归
  - 违约损失率
language: zh
difficulty: advanced
image: /images/beta-regression-lgd-recovery/fig1_lgd_distribution.png
---

做信用组合时，预期损失通常写成违约概率乘以违约损失率再乘以风险敞口。违约概率有成熟的逻辑回归模型，违约损失率却经常被人用一行最小二乘应付过去。这个做法有两个毛病：LGD 严格落在 0 到 1 之间，线性预测没有这个约束；更重要的是，LGD 的分布形状会随宏观状态变——景气时大家都能收回大半，危机时回收率塌下来、损失率分布向右摊开。均值对不对只是第一层，尾部对不对才决定资本金够不够。本文用一个已知真值的合成面板，把三种模型放在同一批数据上对比，看看 Beta 回归到底买到了什么，又有哪些地方它同样无能为力。

## 一批带真实边界的回收率数据

先说数据怎么造。宏观状态按 AR(1) 过程生成，企业特征是一个标准正态变量。真实的条件均值用 logit 链接写成 −0.70 + 0.90×宏观 + (−0.35)×企业特征，真实精度（Beta 分布里控制集中程度的参数）随宏观状态按 exp(2.40 − 0.55×宏观) 变化，宏观越差精度越低、分布越散。为了模拟真实台账里的边界堆积，另有约 7.7% 的样本被直接置为 0、约 2.8% 被置为 1，其余来自连续 Beta 分布。

![平静与压力状态下的 LGD 分布](/images/beta-regression-lgd-recovery/fig1_lgd_distribution.png)

第一张图把宏观状态低于 −0.5 和高于 0.5 两组的直方图叠在一起，再画出各自拟合的 Beta 密度。平静组的 centroid 在 0.2 附近，分布紧凑；压力组的峰明显右移，而且拖出一条更长、更厚的右尾。两条拟合曲线都贴住了连续主体，但都没有描述 0 和 1 两根柱子——这是 Beta 分布的固有边界，不是拟合失败。处理办法有两个：一是把这两类样本当成独立的点质量单独建模，二是像本文这样把它们变换进开区间，只让 Beta 回归描述内部形状，再用训练期实测的点质量比例把预测均值还原到原始口径。后一个做法简单，代价是点质量概率被当成常数，危机时也会变化的话就会带来偏差。

## 均值与离散度要分开看

Beta 回归把条件均值写成 logit 形式，把精度写成对数线性形式。前者保证预测落在 0 到 1，后者保证精度为正。我们在训练集上同时拟合两个版本：一个把精度当常数，一个让精度随宏观状态变化；再拟合一个直接预测原始 LGD 的 OLS 作为对照。估计用最大似然，参数由 L-BFGS-B 优化得到。

![三种模型的条件均值曲线](/images/beta-regression-lgd-recovery/fig2_mean_vs_macro.png)

第二张图画宏观状态从 −2 到 2 时三种模型的条件均值。Beta 拟合的 logit 系数是 −0.695、0.899、−0.345，和埋进去的真值 −0.70、0.90、−0.35 几乎一致。OLS 的系数是 0.334、0.181、−0.060，注意斜率被压到 0.181——这不是因为宏观影响小，而是边界截断把线性斜率摊平了：真均值在低位接近 0.10、高位接近 0.70，中间一段最陡，线性模型只能用一条平缓直线去迁就两端。外推到宏观状态 −2 时，OLS 给出 −0.027，越过下界；Beta 回归给 0.095，和真值 0.095 对齐。有意思的是在宏观状态 2 处，OLS 报 0.695、真值 0.699，两者几乎重合——所以「高违约期 OLS 一定越界」并不成立，样本覆盖区里的越界风险反而来自另一端。测试集 900 条里只有 1 条 OLS 预测越界，这个数字本身也说明：只看均值，三个模型的差别没有想象中大。

![离散度随宏观状态放大](/images/beta-regression-lgd-recovery/fig3_dispersion_vs_macro.png)

第三张图才露出真正的差异。按宏观状态分箱算出的经验方差，在低状态约 0.01、高状态接近 0.05；常数精度模型只能给一条水平线，拟合出的精度 8.286；让精度随宏观变化时，斜率估计 −0.611，真值是 −0.55，宏观状态 2 处的精度从 8.286 降到 3.288。似然比统计量 164.24，p 值约 1.3e−37，强烈支持宏观进入离散度。这里的直觉是：危机中违约变多不只是「平均回收更少」，更是同一宏观状态下的回收结果变得不可预测，同一家企业可能拿到完全不同的清偿率。把这块变化塞进均值，只会得到一个折中的斜率；放进精度，模型才能同时描述中心和尾部。

## 均方根误差接近，校准与尾部却不是一回事

![测试集十分位校准](/images/beta-regression-lgd-recovery/fig4_calibration_decile.png)

第四张图把测试集按预测值分成十档，画预测均值与实现均值。Beta 回归的最大偏差是 0.041，OLS 是 0.077，前者在两端尤其贴线；后者在低档把损失高估、在高档把损失低估，正是斜率被压平后的典型形态。但要看清一件事：两者的样本外均方根误差分别是 0.1828 和 0.1843，只差 0.0015。如果 KPI 只看 RMSE，很容易得出「两者差不多」的结论，然后继续用 OLS。校准误差和 RMSE 讲的是两个故事——前者关心预测均值是否系统性偏离，后者被单个样本的随机波动主导，在 LGD 这种方差很大的变量上区分度有限。

![压力状态下的尾部概率](/images/beta-regression-lgd-recovery/fig5_stress_tail.png)

第五张图是整篇文章最要紧的地方。它画宏观状态从 −2 到 2 时，LGD 超过 80% 的概率：黑线是真值，蓝线是 Beta 回归，红线是 OLS 加常数残差正态。在宏观状态 2 处，真值 0.472，Beta 报 0.482，误差只有 0.010；OLS 加高斯残差只报 0.314，低估约三分之一。这不是随机误差，而是结构性错误：LGD 在靠近 1 的地方有边界堆积与厚尾，用对称正态残差去套，必然把极端值概率压扁。对经济资本的计量的后果很直接——尾部概率低估三分之一，意味着同等置信水平下的资本计提也会明显偏低。

把这个概率差换成组合语言会更直观。假设某档敞口一亿元、违约概率 2%，那么在宏观状态 2 的同一批情景里，单单超过 80% 损失率这一档，Beta 模型给出的预期暴露是 0.02×1亿元×0.482≈96.4 万元，OLS 加正态残差只给出约 62.7 万元，差了 33.7 万元。这还只是单笔、单档的算术。组合层面违约概率本身会随宏观上升，客户之间的损失率也会共振，两个效应叠加后，尾部缺口远不止按这个比例线性放大。信用风险里常见的保守做法，是在均值上再加一层压力乘数，可如果基础模型已经把分布形状压平，乘数只能整体挪动曲线，补不回真正错掉的那一块尾部。把宏观状态同时放进均值与精度，等于让模型自己学会在坏年份变宽，这比事后拍一个乘数更有结构。

还要交代模型的边界。点质量被当成固定概率，现实中违约潮里全额核销的比例可能上升；Beta 分布只在开区间内有密度，无法给 0 和 1 正概率，需要额外的一阶段模型；宏观状态本身有估计误差，把它当成已知变量会高估精度斜率的显著性。若要做生产级模型，可以把点质量扩成 hurdle 或零一膨胀 Beta，再把违约概率模型与 LGD 模型联合估计。本文保留这些简化，是为了让每一步都能被读者复算。

工程上有三个坑：第一，想把 0 和 1 送进 Beta 似然必须先做 (y×(N−1)+0.5)/N 变换，直接取对数会得到无穷；第二，似然比统计量要乘以内部样本数，用平均对数似然之差直接算会得到 0.1 这种荒谬的小值；第三，评价时点质量比例要用训练期估计、再作用到测试期，不能用测试期自己的 0 和 1 比例偷看答案。下面给出完整可运行代码，它生成数据、拟合三种模型、画五张图，并把文中全部数字写入 results.json。

```python
#!/usr/bin/env python3
"""Beta regression for LGD: bounded mean, macro-dependent dispersion,
out-of-range OLS predictions, calibration and stress tail probabilities."""
import json
import os

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logit
from scipy.stats import beta as beta_dist, chi2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 20261217
N_TRAIN, N_TEST = 1800, 900
B_TRUE = np.array([-0.70, 0.90, -0.35])
C0_TRUE, C1_TRUE = 2.40, -0.55
P0_TRUE, P1_TRUE = 0.08, 0.03
N_TRANS = 200
IMG = "public/images/beta-regression-lgd-recovery"


def simulate(rng, n, start_q):
    m = np.zeros(n)
    state = 0.0
    for i in range(n):
        if i % 60 == 0:
            state = 0.6 * state + 0.55 * rng.normal()
        m[i] = state
    z = rng.normal(size=n)
    X = np.column_stack([np.ones(n), m, z])
    eta = X @ B_TRUE
    mu = expit(eta)
    phi = np.exp(C0_TRUE + C1_TRUE * m)
    interior = beta_dist.rvs(mu * phi, (1.0 - mu) * phi, random_state=rng)
    u = rng.random(n)
    y = interior.copy()
    y[u < P0_TRUE] = 0.0
    y[u > 1.0 - P1_TRUE] = 1.0
    return X, m, z, y, mu, phi


def transform(y):
    return (y * (N_TRANS - 1) + 0.5) / N_TRANS


def beta_nll(par, X, yt, m, varying):
    a = X @ par[:3]
    mu = np.clip(expit(a), 1e-7, 1 - 1e-7)
    logphi = par[3] + (par[4] * m if varying else 0.0)
    phi = np.exp(np.clip(logphi, -4.0, 8.0))
    ll = (gammaln(phi) - gammaln(mu * phi) - gammaln((1.0 - mu) * phi)
          + (mu * phi - 1.0) * np.log(yt)
          + ((1.0 - mu) * phi - 1.0) * np.log(1.0 - yt))
    return -float(np.mean(ll))


def fit_beta(X, yt, m, varying):
    start = np.array([0.0, 0.0, 0.0, 2.40] + ([-0.50] if varying else []))
    res = minimize(beta_nll, start, args=(X, yt, m, varying),
                   method="L-BFGS-B", options={"maxiter": 4000, "ftol": 1e-12})
    assert res.success or res.nit < 4000, res.message
    return res.x


def intercept_of(par, m, z):
    return expit(par[0] + par[1] * m + par[2] * z)


def raw_mean(mu_interior, p0, p1):
    return (1.0 - p0 - p1) * mu_interior + p1


def draw_hist(m, y, mu_fit, phi_fit):
    calm, stress = m < -0.5, m > 0.5
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    bins = np.linspace(0, 1, 41)
    ax.hist(y[calm], bins=bins, density=True, alpha=0.55, label="calm: M < -0.5")
    ax.hist(y[stress], bins=bins, density=True, alpha=0.55, label="stress: M > 0.5")
    grid = np.linspace(0.002, 0.998, 400)
    for sel, color, label in [(calm, "#4C78A8", "beta fit, calm"),
                              (stress, "#E45756", "beta fit, stress")]:
        mm = m[sel].mean()
        mu = expit(mu_fit[0] + mu_fit[1] * mm)
        phi = np.exp(mu_fit[3] + mu_fit[4] * mm)
        ax.plot(grid, beta_dist.pdf(grid, mu * phi, (1 - mu) * phi),
                color=color, lw=2, label=f"{label}, mu={mu:.3f}, phi={phi:.2f}")
    ax.set_xlabel("LGD")
    ax.set_ylabel("density")
    ax.set_title("LGD distribution: calm vs stressed macro state")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{IMG}/fig1_lgd_distribution.png", dpi=130)
    plt.close(fig)


def draw_mean_curve(m_grid, mu_true, mu_beta, mu_ols, p0, p1):
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(m_grid, raw_mean(mu_true, p0, p1), "-k", lw=2, label="true raw mean")
    ax.plot(m_grid, raw_mean(mu_beta, p0, p1), "--", color="#4C78A8", lw=2,
            label="beta regression")
    ax.plot(m_grid, mu_ols, ":", color="#E45756", lw=2, label="OLS (unbounded)")
    ax.axhline(1.0, color="gray", ls="-.", lw=1, label="valid LGD upper bound")
    ax.set_xlabel("macro state M")
    ax.set_ylabel("expected LGD")
    ax.set_title("OLS leaves the valid band at calm states; the bigger miss is tail shape")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(f"{IMG}/fig2_mean_vs_macro.png", dpi=130)
    plt.close(fig)


def draw_dispersion(m, y, mu_true, phi_true, par_c, par_v):
    edges = np.quantile(m, np.linspace(0, 1, 9))
    centers, empirical = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (m >= a) & (m <= b) & (y > 0) & (y < 1)
        if sel.sum() > 20:
            centers.append(m[sel].mean())
            empirical.append(np.var(y[sel]))
    centers = np.array(centers)
    empirical = np.array(empirical)
    grid = np.linspace(centers.min(), centers.max(), 100)
    mu_g = expit(B_TRUE[0] + B_TRUE[1] * grid)
    true_var = mu_g * (1 - mu_g) / (1 + np.exp(C0_TRUE + C1_TRUE * grid))
    mu_c = expit(par_c[0] + par_c[1] * grid)
    var_c = mu_c * (1 - mu_c) / (1 + np.exp(par_c[3]))
    mu_v = expit(par_v[0] + par_v[1] * grid)
    phi_v = np.exp(par_v[3] + par_v[4] * grid)
    var_v = mu_v * (1 - mu_v) / (1 + phi_v)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(centers, empirical, "o", color="#333333", label="binned empirical variance")
    ax.plot(grid, true_var, "-k", lw=2, label="true variance")
    ax.plot(grid, var_c, "--", color="#F58518", lw=2, label="constant-precision fit")
    ax.plot(grid, var_v, "-", color="#4C78A8", lw=2, label="macro-precision fit")
    ax.set_xlabel("macro state M")
    ax.set_ylabel("variance of interior LGD")
    ax.set_title("Dispersion widens when macro state deteriorates")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(f"{IMG}/fig3_dispersion_vs_macro.png", dpi=130)
    plt.close(fig)


def draw_calibration(pred_b, pred_o, y, p0, p1):
    def binmeans(pred):
        edges = np.quantile(pred, np.linspace(0, 1, 11))
        px, py = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            sel = (pred >= a) & (pred <= b)
            if sel.sum() > 5:
                px.append(pred[sel].mean())
                py.append(y[sel].mean())
        return np.array(px), np.array(py)
    xb, yb = binmeans(pred_b)
    xo, yo = binmeans(pred_o)
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    ax.plot([0, 1], [0, 1], color="gray", ls="--", lw=1)
    ax.plot(xb, yb, "-o", color="#4C78A8", label="beta regression")
    ax.plot(xo, yo, "-s", color="#E45756", label="OLS")
    ax.set_xlabel("mean predicted raw LGD by decile")
    ax.set_ylabel("realized mean LGD by decile")
    ax.set_title("Test-set calibration: beta fits boundaries, OLS drifts")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(f"{IMG}/fig4_calibration_decile.png", dpi=130)
    plt.close(fig)


def draw_tail(m_grid, p0, p1, par_v, par_o, y_sd):
    mu_true = expit(B_TRUE[0] + B_TRUE[1] * m_grid)
    phi_true = np.exp(C0_TRUE + C1_TRUE * m_grid)
    tail_true = (1 - p0 - p1) * beta_dist.sf(0.8, mu_true * phi_true,
                                             (1 - mu_true) * phi_true) + p1
    mu_v = expit(par_v[0] + par_v[1] * m_grid)
    phi_v = np.exp(np.clip(par_v[3] + par_v[4] * m_grid, -4, 8))
    tail_b = (1 - p0 - p1) * beta_dist.sf(0.8, mu_v * phi_v, (1 - mu_v) * phi_v) + p1
    pred_o = par_o[0] + par_o[1] * m_grid
    from scipy.stats import norm
    tail_o = norm.sf((0.8 - pred_o) / y_sd)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(m_grid, tail_true, "-k", lw=2, label="true P(LGD > 0.8)")
    ax.plot(m_grid, tail_b, "--", color="#4C78A8", lw=2, label="beta regression")
    ax.plot(m_grid, tail_o, ":", color="#E45756", lw=2, label="OLS + residual normal")
    ax.set_xlabel("macro state M")
    ax.set_ylabel("probability LGD > 0.8")
    ax.set_title("Stress tail: shape matters as much as the mean")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(f"{IMG}/fig5_stress_tail.png", dpi=130)
    plt.close(fig)


def main():
    os.makedirs(IMG, exist_ok=True)
    rng = np.random.default_rng(SEED)
    Xtr, mtr, ztr, ytr, mutr, phitr = simulate(rng, N_TRAIN, 0)
    Xte, mte, zte, yte, mute, phite = simulate(rng, N_TEST, N_TRAIN // 60)
    p0 = float(np.mean(ytr == 0.0))
    p1 = float(np.mean(ytr == 1.0))
    interior_tr = (ytr > 0) & (ytr < 1)
    yt = transform(ytr[interior_tr])
    par_c = fit_beta(Xtr[interior_tr], yt, mtr[interior_tr], False)
    par_v = fit_beta(Xtr[interior_tr], yt, mtr[interior_tr], True)
    ll_c = -beta_nll(par_c, Xtr[interior_tr], yt, mtr[interior_tr], False)
    ll_v = -beta_nll(par_v, Xtr[interior_tr], yt, mtr[interior_tr], True)
    lr = float(2.0 * len(yt) * (ll_v - ll_c))
    lr_p = float(chi2.sf(lr, 1))

    par_o = np.linalg.lstsq(Xtr, ytr, rcond=None)[0]
    mu_b_te = intercept_of(par_v, mte, zte)
    pred_b = raw_mean(mu_b_te, p0, p1)
    pred_o = Xte @ par_o
    oos_oob = int(np.sum((pred_o < 0) | (pred_o > 1)))
    rmse_b = float(np.sqrt(np.mean((pred_b - yte) ** 2)))
    rmse_o = float(np.sqrt(np.mean((pred_o - yte) ** 2)))
    resid_sd = float(np.std(ytr - Xtr @ par_o))

    def calib_err(pred):
        edges = np.quantile(pred, np.linspace(0, 1, 11))
        diffs = []
        for a, b in zip(edges[:-1], edges[1:]):
            sel = (pred >= a) & (pred <= b)
            if sel.sum() > 5:
                diffs.append(abs(pred[sel].mean() - yte[sel].mean()))
        return float(np.max(diffs))
    cal_b, cal_o = calib_err(pred_b), calib_err(pred_o)

    mg = np.linspace(-2.0, 2.0, 120)
    Xg = np.column_stack([np.ones_like(mg), mg, np.zeros_like(mg)])
    mu_true_g = expit(Xg @ B_TRUE)
    mu_beta_g = expit(Xg @ par_v[:3])
    mu_ols_g = Xg @ par_o

    draw_hist(mtr, ytr, par_v, None)
    draw_mean_curve(mg, mu_true_g, mu_beta_g, mu_ols_g, p0, p1)
    draw_dispersion(mtr, ytr, mutr, phitr, par_c, par_v)
    draw_calibration(pred_b, pred_o, yte, p0, p1)
    draw_tail(mg, p0, p1, par_v, par_o, resid_sd)

    stress_m = 2.0
    true_mu_s = expit(B_TRUE[0] + B_TRUE[1] * stress_m)
    fit_mu_s = expit(par_v[0] + par_v[1] * stress_m)
    true_tail_s = (1 - p0 - p1) * beta_dist.sf(
        0.8, true_mu_s * np.exp(C0_TRUE + C1_TRUE * stress_m),
        (1 - true_mu_s) * np.exp(C0_TRUE + C1_TRUE * stress_m)) + p1
    fit_tail_s = (1 - p0 - p1) * beta_dist.sf(
        0.8, fit_mu_s * np.exp(par_v[3] + par_v[4] * stress_m),
        (1 - fit_mu_s) * np.exp(par_v[3] + par_v[4] * stress_m)) + p1
    from scipy.stats import norm
    ols_tail_s = norm.sf((0.8 - (par_o[0] + par_o[1] * stress_m)) / resid_sd)

    out = {
        "n_train": N_TRAIN,
        "n_test": N_TEST,
        "p0_empirical": round(p0, 6),
        "p1_empirical": round(p1, 6),
        "beta_coef": [round(float(v), 6) for v in par_v],
        "beta_coef_true": [round(float(v), 6) for v in B_TRUE],
        "precision_slope_true": C1_TRUE,
        "precision_slope_fit": round(float(par_v[4]), 6),
        "constant_precision_fit": round(float(np.exp(par_c[3])), 6),
        "precision_stress_fit": round(float(np.exp(par_v[3] + par_v[4] * 2.0)), 6),
        "ll_constant": round(float(ll_c), 6),
        "ll_varying": round(float(ll_v), 6),
        "lr_stat": round(lr, 6),
        "lr_pvalue": lr_p,
        "ols_coef": [round(float(v), 6) for v in par_o],
        "ols_oob_predictions": oos_oob,
        "rmse_beta": round(rmse_b, 6),
        "rmse_ols": round(rmse_o, 6),
        "calib_max_err_beta": round(cal_b, 6),
        "calib_max_err_ols": round(cal_o, 6),
        "stress_macro": stress_m,
        "stress_true_mean": round(float(raw_mean(true_mu_s, p0, p1)), 6),
        "stress_beta_mean": round(float(raw_mean(fit_mu_s, p0, p1)), 6),
        "stress_ols_mean": round(float(par_o[0] + par_o[1] * stress_m), 6),
        "stress_true_tail": round(float(true_tail_s), 6),
        "stress_beta_tail": round(float(fit_tail_s), 6),
        "stress_ols_tail": round(float(ols_tail_s), 6),
    }
    with open(f"{IMG}/results.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

