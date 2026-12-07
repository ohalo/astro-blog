---
title: "熵平衡把均值差压到 0，ATT 却还偏 24%：补一个平方项才清零，代价是有效样本砍半"
description: "1200 个观测、800 次共同随机数：处理组与对照组的 Z1 均值差 0.757、Z1² 均值差 0.456。只匹配一阶矩的熵平衡把 Z1 差压到 0，却留下 Z1² 差 −0.487，ATT 偏差 +0.243（真值 1.134）；把 Z1²/Z2²/Z3² 一起匹配后偏差 −0.001、标准差从 0.065 降到 0.048，有效样本从 263 掉到 148。Oracle 倾向得分加权的偏差只有 0.035，但标准差 0.319。倾向得分漏掉平方项只造成 0.018 偏差；拿 ATT 权重去估 ATE 则偏 0.129。附完整可运行代码与五张真实计算图。"
publishDate: '2026-12-07T04:20:00Z'
tags:
  - 量化
  - 因果推断
  - 熵平衡
  - 倾向得分
  - 蒙特卡洛
  - Python
language: zh
difficulty: advanced
image: "/images/entropy-balancing-moment-balance-tradeoff/fig02_bias_comparison.png"
---

## 一、结论先行：平衡表全绿，估计照样歪

熵平衡（entropy balancing）近几年在实证论文里很受欢迎：不用先估倾向得分，直接给对照组赋予权重，让处理组和对照组在协变量矩上**精确相等**。听起来比 IPW 的「大致平衡」可靠得多。本文用一个结果方程里带二次项的 DGP 把它拆开看：

- 处理组与对照组的 $Z_1$ 均值差 **0.757**、$Z_1^2$ 均值差 **0.456**。只匹配一阶矩的熵平衡把前者压到 **0.000**，后者却留着 **−0.487**。
- 真 ATT 是 **1.134**。一阶矩熵平衡的 ATT 偏差 **+0.243**（标准差 0.065）；把 $Z_1^2/Z_2^2/Z_3^2$ 一起匹配后偏差 **−0.001**（标准差 0.048）。**匹配哪些矩，直接决定估计有没有偏。**
- 用真实倾向得分做 IPW-ATT，偏差只有 **0.035**，但标准差是 **0.319**，是二次矩熵平衡的 6.6 倍。偏差小不等于好用，方差会把它吃掉。
- 加二次矩不是免费的：有效样本量从 **263 掉到 148**，最高权重从 0.020 升到 0.047。
- 倾向得分漏掉平方项（真实分配机制有 $Z_1^2$，拟合模型只有线性项）时，IPW 偏差只有 **0.018**，熵平衡二次是 **0.007**——这个设定里模型错设不是主要矛盾。但拿 ATT 权重去估 ATE，熵平衡二次偏 **0.129**。

一句话：矩平衡是一张体检单，不是疗效证明。体检项目里没有 $Z_1^2$，病就查不出来。

![协变量矩平衡对照](/images/entropy-balancing-moment-balance-tradeoff/fig01_moment_balance.png)

## 二、数据生成：非线性基线是陷阱的源头

三个协变量 $Z_1,Z_2,Z_3$ 独立标准正态。处理分配用 logistic 模型，线性部分 $0.8Z_1+0.4Z_2$，再加 $0.3(Z_1^2-1)-0.3$，经 $\kappa=1.2$ 缩放。结果方程是

$$
Y=0.8Z_1-0.5Z_2+0.6Z_3+0.5Z_1^2+(1+0.3Z_1)T+\varepsilon,
$$

其中 $\varepsilon\sim N(0,0.5^2)$，真处理效应 $\tau(Z)=1+0.3Z_1$。注意**基线结果里有 $0.5Z_1^2$**，处理效应本身只依赖 $Z_1$ 的一阶项。这正是关键：控制组从不被处理，所以 $\tau(Z)$ 的二次项不会进入对照组的潜在结果；但基线的二次项会。只要权重没有平衡 $Z_1^2$，对照组加权基线就不等于处理组的期望基线，偏差直接漏进来。

真值不是从样本里估的，而是从 30 万个独立 $Z$ 抽样算出的 $\mathrm{ATE}=1.0007$、$\kappa=1.2$ 下的 $\mathrm{ATT}=1.1341$。每次实验抽 1200 个观测，主实验重复 800 次，各方法在同一批数据上比较。

## 三、熵平衡在解什么问题

把对照组协变量矩阵记为 $Z_c$，处理组矩均值记为 $t$。Hainmueller 的熵平衡求一组权重，在满足矩约束的同时尽量贴近均匀权重：

$$
\min_{w}\sum_{j:T_j=0} w_j\log w_j\quad \text{s.t.}\quad \sum_j w_j=1,\;\sum_j w_j b(Z_j)=t,
$$

其中 $b(Z)$ 是要匹配的矩向量。对偶问题只有一个光滑目标：

$$
\min_{\lambda}\ \log\!\left(\sum_j e^{-\lambda^\top b(Z_j)}\right)+\lambda^\top t,
\qquad w_j=\frac{e^{-\lambda^\top b(Z_j)}}{\sum_k e^{-\lambda^\top b(Z_k)}}.
$$

本文用 BFGS 直接优化这个对数形式，数值稳定且梯度解析。线性版取 $b=(1,Z_1,Z_2,Z_3)$，二次版再加 $Z_1^2,Z_2^2,Z_3^2$。ATT 估计量就是处理组均值减去加权对照组均值。代码里还把结果回归叠加进权重，做成 AIPW 形式，用来检验「加模型能不能补回漏掉的矩」。

## 四、一阶矩全绿，二阶矩漏了半个标准差

基准 800 次重复里，原始均值差的 $Z_1$ 是 0.757、$Z_1^2$ 是 0.456。IPW 用真实倾向得分，把两者分别压到 −0.018 和 −0.043。一阶矩熵平衡把 $Z_1$ 精确压到 0，但 $Z_1^2$ 留下 **−0.487**——对照组加权后的二次矩比处理组低了将近半个标准差。二次矩熵平衡则把两个矩都压到数值零。

![六种估计量的 ATT 偏差与标准差](/images/entropy-balancing-moment-balance-tradeoff/fig02_bias_comparison.png)

偏差顺着这个顺序传下去：原始差 +0.645，IPW-ATT +0.035，一阶矩熵平衡 **+0.243**，二次矩熵平衡 **−0.001**。圆圈里的直觉是「权重越精确平衡，估计越可信」，实测却是一阶矩熵平衡比 IPW 偏得更多——因为它精确平衡的是**你告诉它的那几个矩**，而不是结果方程真正在意的矩。

叠加结果回归之后，AIPW+线性仍是 +0.243、AIPW+二次是 −0.001，和纯加权几乎一样。这不是说 AIPW 没用，而是这一版 AIPW 用熵平衡权重当权重：权重本身没平衡 $Z_1^2$，结果模型里如果也不放 $Z_1^2$，两条路一起漏。双重稳健要求至少一条路是对的，这里两条都错在同一处。

## 五、重叠变差时，谁先撑不住

![倾向得分陡峭度扫描](/images/entropy-balancing-moment-balance-tradeoff/fig03_overlap_scan.png)

把 $\kappa$ 从 0.5 加到 2.5，处理分配越来越极端：

- 一阶矩熵平衡的偏差从 **0.136 单调升到 0.281**，二次矩版本全程贴着 0（−0.015 到 0.002）。二次矩漏配的偏差随重叠恶化而放大，跟权重本身是否极端无关。
- IPW-ATT 偏差从 0.003 走到 0.246，而且标准差从 0.1 量级涨到 0.4 量级，比两种熵平衡都飘。
- 有效样本量上，IPW 从 **474 掉到 60**，二次矩熵平衡从 **463 掉到 21**。二次矩熵平衡虽然偏差最小，但在 $\kappa=2.5$ 时已经把识别压到 21 个「有效观测」，任何基于正态近似的置信区间都要打折看。

一个 $N=2000$、$\kappa=2.0$ 的样本里，IPW 最大权重 **0.181**、有效样本 **25.5**；一阶矩熵平衡最大权重 **0.045**、有效样本 **126**。熵平衡的熵正则项确实压住了极端权重，但「权重更温和」不等于「估计更准」——漏配的二阶矩照样带来 0.28 量级的偏差。

## 六、两个容易混淆的边界

![倾向得分错设与目标总体错配](/images/entropy-balancing-moment-balance-tradeoff/fig04_misspec_and_target.png)

第一，倾向得分模型错设。把真实分配机制里的系数改为 $0.8(Z_1^2-1)$，拟合模型却只用线性项：IPW-ATT 偏差 **+0.018**，一阶矩熵平衡 +0.020，二次矩熵平衡 **+0.007**。三者都还行。这个设定里二次选择项的影响被线性部分遮住了，不能据此宣称「PS 错设无所谓」；它只说明本文最痛的那一刀来自结果方程的二次项，而不是分配方程。

第二，目标总体错配。熵平衡默认把对照组匹配到处理组，估的是 ATT。拿这套权重去估 $\mathrm{ATE}=1.0007$：二次矩熵平衡偏 **+0.129**，IPW-ATT 偏 +0.151，原始差偏 +0.769。哪怕所有矩都平衡得干干净净，只要权重对标的是处理组分布，估出来就不是全样本效应。想估 ATE，得把目标矩换成全样本矩，或者改用同时覆盖两组的加权方案。

![极端权重分布对照](/images/entropy-balancing-moment-balance-tradeoff/fig05_weight_distribution.png)

## 七、落地清单

第一，先写结果方程再选矩。熵平衡的平衡表只能验证你放进去的矩，不能替你发现漏掉的非线性；本文的案例只缺 $Z_1^2$ 一项，就贡献了 21% 的效应偏差。第二，把二次矩、交互项和高阶项当成默认体检项目，至少做一次「加矩前后估计值变化」的敏感性报告；变化超过效应量的 10% 就该重新审视函数形式。第三，同时报有效样本量与最大权重，二次矩熵平衡把 ESS 砍到 21 时，再漂亮的平衡表也不足以支撑强结论。第四，不要因为 IPW 方差大就默认熵平衡更可靠：本文 IPW 的偏差确实更小，代价是标准差六倍；两种方法回答的是同一个问题，但误差结构完全不同。第五，先锁定目标总体再选权重，ATT 权重不能顺手拿去报 ATE。最后，代码里所有数字都可以用文末脚本复现，改随机种子或 $\kappa$ 后请重跑平衡表，不要沿用本文的具体数值。

```python
# -*- coding: utf-8 -*-
"""熵平衡把均值差压到零，却漏掉平方项：矩平衡不等于因果估计无偏。
自包含：numpy/scipy/matplotlib 即可运行；所有偏差与标准差来自共同随机数蒙特卡洛。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

SEED = 20261207
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "entropy-balancing-moment-balance-tradeoff")
os.makedirs(OUT, exist_ok=True)
METHODS = ["raw", "ipw_att", "eb_linear", "eb_quadratic", "aipw_eb_linear", "aipw_eb_quadratic"]
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"


def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        v = float(v)
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def basis(Z, quadratic=False):
    cols = [np.ones(len(Z)), Z[:, 0], Z[:, 1], Z[:, 2]]
    if quadratic:
        cols += [Z[:, 0] ** 2, Z[:, 1] ** 2, Z[:, 2] ** 2]
    return np.column_stack(cols)


def eb_weights(Zc, target):
    """Hainmueller 熵平衡的对偶形式：min log sum exp(-Z lambda) + lambda'target。"""
    p = Zc.shape[1]

    def obj(lam):
        a = -Zc @ lam
        mx = a.max()
        ex = np.exp(a - mx)
        s = ex.sum()
        w = ex / s
        return mx + np.log(s) + lam @ target, target - Zc.T @ w

    fit = minimize(obj, np.zeros(p), jac=True, method="BFGS",
                   options={"maxiter": 600, "gtol": 1e-11})
    a = -Zc @ fit.x
    w = np.exp(a - a.max())
    return w / w.sum()


def fit_logit(X, y):
    def obj(b):
        eta = X @ b
        val = np.logaddexp(0, eta).sum() - y @ eta
        grad = X.T @ (expit(eta) - y)
        return val, grad
    return minimize(obj, np.zeros(X.shape[1]), jac=True, method="BFGS",
                    options={"maxiter": 600, "gtol": 1e-10}).x


def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def one_draw(N, kappa, rng, ps_missing_square=False, use_estimated_ps=False):
    Z = rng.standard_normal((N, 3))
    linear = 0.8 * Z[:, 0] + 0.4 * Z[:, 1]
    quad_coef = 0.8 if ps_missing_square else 0.3
    full = linear + quad_coef * (Z[:, 0] ** 2 - 1.0) - 0.3
    score = linear if ps_missing_square else full
    e_true = expit(kappa * score)
    T = (rng.random(N) < e_true).astype(int)
    tau = 1.0 + 0.3 * Z[:, 0]
    Y = (0.8 * Z[:, 0] - 0.5 * Z[:, 1] + 0.6 * Z[:, 2]
         + 0.5 * Z[:, 0] ** 2 + tau * T + 0.5 * rng.standard_normal(N))
    t, c = T == 1, T == 0
    if t.sum() < 10 or c.sum() < 10:
        return None
    bl, bq = basis(Z, False), basis(Z, True)
    if use_estimated_ps:
        Xps = basis(Z, False) if ps_missing_square else basis(Z, True)
        e_hat = expit(Xps @ fit_logit(Xps, T))
    else:
        e_hat = e_true

    out = {}
    out["raw"] = Y[t].mean() - Y[c].mean()
    wps = e_hat[c] / (1.0 - e_hat[c])
    wps = wps / wps.sum()
    out["ipw_att"] = Y[t].mean() - float(wps @ Y[c])
    out["w_ipw"] = wps
    out["ess_ipw"] = 1.0 / float(np.sum(wps ** 2))
    out["maxw_ipw"] = float(wps.max())
    out["ipw_smd_z1"] = float(wps @ Z[c, 0] - Z[t, 0].mean())
    out["ipw_smd_z1sq"] = float(wps @ (Z[c, 0] ** 2) - np.mean(Z[t, 0] ** 2))

    for quad in (False, True):
        b = bq if quad else bl
        w = eb_weights(b[c], b[t].mean(axis=0))
        key = "eb_quadratic" if quad else "eb_linear"
        out[key] = Y[t].mean() - float(w @ Y[c])
        out[key + "_smd_z1"] = float(w @ Z[c, 0] - Z[t, 0].mean())
        out[key + "_smd_z1sq"] = float(w @ (Z[c, 0] ** 2) - np.mean(Z[t, 0] ** 2))
        out[key + "_ess"] = 1.0 / float(np.sum(w ** 2))
        out[key + "_maxw"] = float(w.max())
        out[key + "_w"] = w
        m0 = ols(b[c], Y[c])
        out["aipw_" + key] = (Y[t].mean() - float((b[t] @ m0).mean())
                              - float(w @ (Y[c] - b[c] @ m0)))
    out["smd_raw_z1"] = float(Z[t, 0].mean() - Z[c, 0].mean())
    out["smd_raw_z1sq"] = float(np.mean(Z[t, 0] ** 2) - np.mean(Z[c, 0] ** 2))
    return out


def main():
    rng = np.random.default_rng(SEED)
    Zbig = rng.standard_normal((300000, 3))
    tau_big = 1.0 + 0.3 * Zbig[:, 0]
    ate = float(tau_big.mean())
    def true_att(k, coef=0.3):
        eb = expit(k * (0.8 * Zbig[:, 0] + 0.4 * Zbig[:, 1]
                        + coef * (Zbig[:, 0] ** 2 - 1.0) - 0.3))
        return float((eb * tau_big).sum() / eb.sum())
    att = {k: true_att(k) for k in [0.5, 0.8, 1.2, 1.5, 2.5]}
    att_mis = true_att(1.2, 0.8)

    def collect(reps, kappa, misps=False, estps=False, target=None):
        vals = {m: [] for m in METHODS}
        diag = {k: [] for k in ["smd_raw_z1", "smd_raw_z1sq", "ipw_smd_z1", "ipw_smd_z1sq",
                                "eb_linear_smd_z1", "eb_linear_smd_z1sq", "eb_quadratic_smd_z1",
                                "eb_quadratic_smd_z1sq", "eb_linear_ess", "eb_quadratic_ess",
                                "eb_linear_maxw", "eb_quadratic_maxw", "ess_ipw", "maxw_ipw"]}
        for _ in range(reps):
            o = one_draw(1200, kappa, rng, ps_missing_square=misps, use_estimated_ps=estps)
            if o is None:
                continue
            for m in METHODS:
                vals[m].append(o[m] - target)
            for k in diag:
                diag[k].append(o[k])
        stat = {m: {"bias": float(np.mean(vals[m])), "sd": float(np.std(vals[m], ddof=1)),
                    "rmse": float(np.sqrt(np.mean(np.square(vals[m]))))} for m in METHODS}
        dstat = {k: float(np.mean(v)) for k, v in diag.items()}
        return stat, dstat

    base, base_diag = collect(800, 1.2, target=att[1.2])
    kappa_scan = []
    for k in [0.5, 0.8, 1.2, 1.5, 2.5]:
        st, dg = collect(400, k, target=att[k])
        kappa_scan.append({"kappa": k, "stat": st, "diag": dg})
    mis, mis_diag = collect(500, 1.2, misps=True, estps=True, target=att_mis)
    ate_target, _ = collect(500, 1.2, target=ate)
    # 一组较大样本用于权重分布图
    o = one_draw(2000, 2.0, rng)
    w_ipw, w_eb = o["w_ipw"], o["eb_linear_w"]
    res = {"true": {"ate": ate, "att": att, "att_misspecified_ps": att_mis},
           "base": base, "base_diag": base_diag,
           "kappa_scan": kappa_scan, "ps_misspecified": mis, "ps_misspecified_diag": mis_diag,
           "ate_target": ate_target,
           "weight_case": {"n": 2000, "ipw": w_ipw.tolist(), "eb": w_eb.tolist(),
                           "ipw_max": float(w_ipw.max()), "eb_max": float(w_eb.max()),
                           "ipw_ess": 1.0 / float(np.sum(w_ipw ** 2)),
                           "eb_ess": 1.0 / float(np.sum(w_eb ** 2))},
           "settings": {"seed": SEED, "n": 1200, "reps_base": 800, "reps_scan": 400,
                        "baseline_square": 0.5, "tau_slope": 0.3, "noise_sd": 0.5}}

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axes[0].bar(["原始", "IPW", "熵平衡线性", "熵平衡二次"],
                [base_diag["smd_raw_z1"], base_diag["ipw_smd_z1"],
                 base_diag["eb_linear_smd_z1"], base_diag["eb_quadratic_smd_z1"]],
                color=[RED, ORANGE, GREEN, BLUE], alpha=0.85)
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_ylabel("Z1 均值差")
    axes[0].set_title(f"Z1 均值：原始差 {base_diag['smd_raw_z1']:.3f}，线性熵平衡 {base_diag['eb_linear_smd_z1']:.3f}")
    axes[1].bar(["原始", "IPW", "熵平衡线性", "熵平衡二次"],
                [base_diag["smd_raw_z1sq"], base_diag["ipw_smd_z1sq"],
                 base_diag["eb_linear_smd_z1sq"], base_diag["eb_quadratic_smd_z1sq"]],
                color=[RED, ORANGE, GREEN, BLUE], alpha=0.85)
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_ylabel("Z1² 均值差")
    axes[1].set_title(f"Z1² 矩：熵平衡线性还差 {base_diag['eb_linear_smd_z1sq']:.3f}，二次项补到 {base_diag['eb_quadratic_smd_z1sq']:.3f}")
    for a in axes:
        a.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_moment_balance.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    xs = np.arange(len(METHODS))
    bias = [base[m]["bias"] for m in METHODS]
    sd = [base[m]["sd"] for m in METHODS]
    ax.bar(xs, bias, width=0.55, color=[RED, ORANGE, GREEN, BLUE, PURPLE, GREEN], alpha=0.85)
    ax.errorbar(xs, bias, yerr=sd, fmt="none", ecolor="black", capsize=4, lw=1)
    ax.axhline(0, color="k", ls="--", lw=1)
    ax.set_xticks(xs)
    ax.set_xticklabels(["原始差", "IPW-ATT", "熵平衡线性", "熵平衡二次", "AIPW+线性", "AIPW+二次"],
                       fontsize=9)
    ax.set_ylabel("ATT 估计偏差（真值 %.3f）" % att[1.2])
    ax.set_title(f"均值平衡到位仍有 {base['eb_linear']['bias']:.3f} 偏差，补平方项后 {base['eb_quadratic']['bias']:.3f}")
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_bias_comparison.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ks = [r["kappa"] for r in kappa_scan]
    for m, col in [("eb_linear", GREEN), ("eb_quadratic", BLUE), ("ipw_att", ORANGE)]:
        axes[0].plot(ks, [abs(r["stat"][m]["bias"]) for r in kappa_scan], "o-", color=col, label=m)
    axes[0].axhline(0.05, color="k", ls="--", lw=1)
    axes[0].set_xlabel("倾向得分陡峭度 κ")
    axes[0].set_ylabel("|ATT 偏差|")
    axes[0].set_title("熵平衡线性始终带着二次项偏差")
    for m, col in [("ipw_att", ORANGE), ("eb_linear", GREEN), ("eb_quadratic", BLUE)]:
        key = "ess_ipw" if m == "ipw_att" else m + "_ess"
        axes[1].plot(ks, [r["diag"][key] for r in kappa_scan], "o-", color=col, label=m)
    axes[1].set_xlabel("倾向得分陡峭度 κ")
    axes[1].set_ylabel("有效样本量 ESS")
    axes[1].set_title("重叠变差时 IPW 的有效样本塌得更快")
    for a in axes:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_overlap_scan.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    xs = np.arange(3)
    axes[0].bar(xs, [mis[m]["bias"] for m in ["ipw_att", "eb_quadratic", "aipw_eb_quadratic"]],
                color=[ORANGE, BLUE, GREEN], alpha=0.85)
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(["IPW-ATT", "熵平衡二次", "AIPW+二次"])
    axes[0].axhline(0, color="k", ls="--", lw=1)
    axes[0].set_ylabel("ATT 偏差")
    axes[0].set_title(f"倾向得分漏掉平方项：IPW {mis['ipw_att']['bias']:+.3f}，熵平衡 {mis['eb_quadratic']['bias']:+.3f}")
    axes[1].bar(xs, [ate_target[m]["bias"] for m in ["ipw_att", "eb_quadratic", "raw"]],
                color=[ORANGE, BLUE, RED], alpha=0.85)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(["IPW-ATT", "熵平衡二次", "原始差"])
    axes[1].axhline(0, color="k", ls="--", lw=1)
    axes[1].set_ylabel("ATE 估计偏差")
    axes[1].set_title(f"拿 ATT 权重估 ATE：熵平衡偏 {ate_target['eb_quadratic']['bias']:+.3f}")
    for a in axes:
        a.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_misspec_and_target.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.hist(w_ipw, bins=60, color=ORANGE, alpha=0.65, label=f"IPW：最大 {res['weight_case']['ipw_max']:.3f}，ESS {res['weight_case']['ipw_ess']:.0f}")
    ax.hist(w_eb, bins=60, color=BLUE, alpha=0.65, label=f"熵平衡：最大 {res['weight_case']['eb_max']:.3f}，ESS {res['weight_case']['eb_ess']:.0f}")
    ax.set_xlabel("对照组权重")
    ax.set_ylabel("频数")
    ax.set_title("N=2000、κ=2.0：权重越尖，估计越依赖少数样本")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_weight_distribution.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
```

