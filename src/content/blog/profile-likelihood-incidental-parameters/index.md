---
title: "T=2 时把 σ² 估成真值一半，n 加到 1000 也救不回：伴随参数偏差让 Wald 覆盖率归零，让 T 随 n 增长反而更糟"
description: "Neyman-Scott 面板 400 次重复：σ² 的剖面 MLE 在 T=2/3/5 时是真值的 0.4985/0.6641/0.8010，n 从 50 加到 1000 偏差纹丝不动；按 T/(T−1) 修正后回到 1.00。朴素 Wald 区间在 n=200、T≤3 时覆盖率 0，T=40 也只有 63.25%，精确 χ² 区间稳定在 95% 附近。含时变回归元的固定效应模型里 β 偏差小于 0.002，但 T=2 时朴素标准误让 β 的 95% 覆盖掉到 82.25%、虚警 17.75%。logit 固定效应上非条件 MLE 的 β 偏差从 T=4 的 0.4468 降到 T=12 的 0.1119，条件 logit 在本设定下连 RMSE 都更低。让 T≈√n 随 n 增长，点偏差从 0.8996 收窄到 0.9749，Wald 覆盖率却从 31% 掉到 0。附完整代码与五张真实计算图。"
publishDate: '2026-12-06T10:20:00Z'
tags:
  - 量化
  - 面板数据
  - 极大似然
  - 伴随参数
  - Python
language: zh
difficulty: advanced
image: "/images/profile-likelihood-incidental-parameters/fig01_neyman_scott_bias.png"
---

## 一、结论先行：个体越多，偏差越顽固

面板数据里每个个体都有一个自己的截距 $\alpha_i$，做极大似然时通常会把它当作 nuisance 直接剖面掉。问题在于这些 $\alpha_i$ 的个数随样本量 $n$ 一起增长——它们是**伴随参数**（incidental parameters），每个只靠 $T$ 期观测来估。$T$ 固定时，无论 $n$ 多大，每个 $\alpha_i$ 的信息量都不增加，误差就被传播到我们真正关心的参数上。

400 次重复给出四条结论：

- 经典 Neyman-Scott 模型里 $T=2$ 时 $\hat\sigma^2_{\rm MLE}$ 只有真值的 0.4985，$T=3$ 是 0.6641，$T=5$ 是 0.8010；把 $n$ 从 50 加到 1000，三个数字分别变成 0.5007、0.6691、0.7992——**几乎不动**。
- 按 $T/(T-1)$ 修正后，同三组数据给出 1.0014、0.9961、1.0012，偏差被完全消掉。
- 更危险的是推断：区间宽度看起来很合理，中心却错了一倍。$n=200$、$T\le3$ 时朴素 Wald 区间的覆盖率实测是 **0**，$T=40$ 也只有 63.25%；精确 $\chi^2$ 区间全程贴着 95%。
- 最反直觉的一点：让 $T$ 随 $n$ 增长（$T\approx\sqrt n$）看似是解药，点估计从 0.8996 收窄到 0.9749，朴素 Wald 覆盖率却从 31.0% **跌到 0**。

![样本量救不了伴随参数偏差](/images/profile-likelihood-incidental-parameters/fig01_neyman_scott_bias.png)

## 二、偏差从哪里来：剖面掉的是参数，不是误差

先写最简单的模型：$y_{it}=\alpha_i+\varepsilon_{it}$，$\varepsilon_{it}\sim N(0,\sigma^2)$。对每个个体，$\alpha_i$ 的 MLE 就是组内均值 $\bar y_i$；把它代回似然，剩下的平方和是

$$
SS=\sum_{i=1}^n\sum_{t=1}^T (y_{it}-\bar y_i)^2,\qquad
\hat\sigma^2_{\rm MLE}=\frac{SS}{nT}.
$$

关键在自由度：每个个体估掉一个 $\alpha_i$，组内残差只剩 $T-1$ 个自由度，所以 $\mathbb{E}[SS]=n(T-1)\sigma^2$，而分母写的是 $nT$。于是

$$
\mathbb{E}[\hat\sigma^2_{\rm MLE}]=\frac{T-1}{T}\sigma^2.
$$

这不是有限样本的小修正：$T=2$ 时丢一半，$T=5$ 时丢两成，而且**与 $n$ 完全无关**。正确的修正分母是 $n(T-1)$，此时 $SS/\sigma^2\sim\chi^2_{n(T-1)}$，精确区间可以直接取 $[SS/\chi^2_{0.975,\,df},\,SS/\chi^2_{0.025,\,df}]$。

实验用固定随机流，对每个 $(n,T)$ 组合做 400 次重复；下表是真值 $\sigma^2=1$ 时的实测比值。

| T | n=50 | n=200 | n=1000 | 理论 (T−1)/T |
|---:|---:|---:|---:|---:|
| 2 | 0.5007 | 0.4985 | 0.5012 | 0.5000 |
| 3 | 0.6633 | 0.6641 | 0.6691 | 0.6667 |
| 5 | 0.8007 | 0.8010 | 0.7992 | 0.8000 |
| 10 | 0.9009 | 0.8994 | 0.8990 | 0.9000 |
| 20 | 0.9499 | 0.9500 | 0.9504 | 0.9500 |
| 40 | 0.9736 | 0.9748 | 0.9744 | 0.9750 |

这张表还给了个实用的旁证：同一 $T$ 下三个 $n$ 的比值差异不超过 0.005，而不同 $T$ 档位的差异高达 0.47。也就是说，**决定偏差的是时间维度，不是截面维度**；做资产面板时把股票池从 200 只扩到 1000 只，不会让月度频率下的估计偏差变小半分。真要动，得改采样频率、拉长历史，或者干脆换一个不把 $\alpha_i$ 当待估参数的识别策略。

## 三、曲率没错，中心错了

最容易被忽略的是**标准误看起来是好的**。在 MLE 处对剖面对数似然求二阶导，得到的观测信息是 $nT/(2\hat\sigma^4)$，于是朴素 Wald 会给出

$$
\widehat{\rm SE}(\hat\sigma^2_{\rm MLE})=\hat\sigma^2_{\rm MLE}\sqrt{\frac{2}{nT}}.
$$

$n$ 越大这个标准误越小，看起来越来越精密；但估计量的中心偏离真值 $\sigma^2/T$ 并不缩小，$n=1000$ 时区间窄到 0.062 而偏差仍是 0.5。结果是覆盖率从 $n=200$、$T=2$ 的 0，到 $T=10$ 的 7.75%，再到 $T=40$ 的 63.25%；同样的数据用 $T/(T-1)$ 修正后，六个 $T$ 档位的覆盖率落在 93.0%–96.0%，精确 $\chi^2$ 区间是 92.5%–95.75%。

![朴素 Wald 区间与修正后区间的覆盖率](/images/profile-likelihood-incidental-parameters/fig02_profile_wald_coverage.png)

一句话：**剖面似然的曲率只告诉你「围绕自己的中心有多紧」，不告诉你「中心离真值多远」。** 诊断伴随参数偏差要看自由度账本，不是看海塞矩阵漂不漂亮。

## 四、系数无偏，不代表 t 检验可信

加入时变回归元：$y_{it}=\alpha_i+\beta x_{it}+\varepsilon_{it}$，$x_{it}\sim N(0,1)$，真值 $\beta=0$。组内去均值后 $\hat\beta$ 的偏差实测在 −0.0013 到 +0.0033 之间，的确不受 $\alpha_i$ 的伴随参数问题污染；这是线性模型对称性的礼物，不要外推到非线性模型。

但 $\beta$ 的标准误用的是 $\hat\sigma^2$。残差平方和要再估一个 $\beta$，自由度变成 $n(T-1)-1$；朴素口径仍除以 $nT$，方差被低估。$n=400$ 时 $\hat\sigma^2/\sigma^2$ 在 $T=2$ 是 0.5011，$\beta$ 的 95% 区间覆盖率只有 82.25%，检验真值 $\beta=0$ 的虚警率 17.75%；换成按自由度修正的 $\hat\sigma^2$，覆盖率回到 96.25%、虚警回到名义附近。$T=20$ 时两种口径都收敛到 95% 左右。

![方差低估如何传导到系数推断](/images/profile-likelihood-incidental-parameters/fig03_fe_regression_inference.png)

这也给量化研究提个醒：面板回归里报告系数显著性之前，先看误差方差用的是哪个分母。系数点估计漂亮、t 值也漂亮，可能只是同一个自由度错误同时传染了两处。

## 五、非线性模型：偏差更明显，但修正不是免费的

把模型换成 logit 固定效应：$\Pr(y_{it}=1)=\operatorname{expit}(\alpha_i+\beta x_{it})$，真值 $\beta=1$。非条件 MLE 同时估 $\beta$ 和 $n$ 个 $\alpha_i$，条件 logit 则把每个个体只有 $y_{it}=1$ 的那些期数固定住，从条件似然里消掉 $\alpha_i$。

$n=150$、60 次重复下，非条件 MLE 的 $\beta$ 偏差从 $T=4$ 的 0.4468 降到 $T=6$ 的 0.2104、$T=8$ 的 0.1879、$T=12$ 的 0.1119；条件 logit 对应偏差是 0.0245、−0.0221、0.0173、0.0069。把 $n$ 从 150 加到 600（$T=6$），非条件偏差仍是 0.2500，条件偏差 0.0100——**又是 $n$ 救不了 $T$**。

条件似然的代价在别处：本文对每个个体枚举「哪几期 $y_{it}=1$」的全部组合，再在这些组合上做归一化。$T=12$、成功期数居中时要算 924 个候选集合；$T=24$ 就会跳到 270 万以上，精确枚举直接不可行。实务中要么限制 $T$、要么用只依赖充分统计量的近似条件似然，不能把小 $T$ 的干净结论无脑搬到大 $T$ 面板上。

这里必须如实报告一个与教科书直觉相反的结果：本设定下条件 logit 的 RMSE 在所有档位都更低（$T=6$ 是 0.1080 对非条件 0.2517；$T=12$ 是 0.0625 对 0.1321）。也就是说，「条件估计无偏但丢信息」这句常见提醒并不意味着它一定输——当非条件估计量的偏差达到 0.2 以上时，条件化丢掉的那点信息远小于它避开的偏差。换到 $T$ 很大、$\alpha_i$ 分散很小的场景，结论可能反转，这里不做外推。

![logit 固定效应的偏差与 RMSE](/images/profile-likelihood-incidental-parameters/fig04_logit_incidental_bias.png)

## 六、让 T 随 n 增长：点估计变好，区间更坏

既然偏差是 $1/T$ 量级，一个自然的想法是让 $T$ 跟着 $n$ 长。实验取 $(n,T)=(100,10),(400,20),(900,30),(1600,40)$，即 $T\approx\sqrt n$。点估计比值确实从 0.8996 一路收窄到 0.9749，但朴素 Wald 覆盖率从 31.0% 掉到 12.0%、2.33%，最后到 **0**。

原因可以算出来：偏差量级是 $\sigma^2/T=\sigma^2/\sqrt n$，而标准误量级是 $\sigma^2\sqrt{2/(nT)}=\sigma^2\sqrt2/n^{3/4}$，两者之比约为 $n^{1/4}/\sqrt2$，随 $n$ 发散。**区间收缩得比偏差更快**，于是「越来越自信地错下去」。这条结论只对朴素 Wald 成立；按自由度修正或用精确 $\chi^2$ 区间，同样的数据仍回到名义覆盖。

![T≈√n 时的反直觉覆盖率](/images/profile-likelihood-incidental-parameters/fig05_growing_t_escape.png)

## 七、落地清单

第一，看到「每个实体一个固定效应 + 极大似然」就先问 $T$ 有多大；$T<20$ 时把所有方差和标准误按剩余自由度重算，不要用软件默认的 $nT$ 分母。第二，报告置信区间优先用基于 $\chi^2$ 的精确区间或修正后 Wald，不要只信剖面似然的曲率。第三，非线性固定效应优先用条件似然，并同时报告偏差与 RMSE——本文实测条件估计在本设定下反而全程更准，别机械套用「无必有方差代价」。第四，别指望「多收点数据」解决固定 $T$ 的结构性偏差：加个体不加期数，只会把错误的区间做得更窄。

和本站已有的[面板固定效应与 CCE](/blog/common-correlated-effects-panel/)那篇合起来看会更清楚：那篇处理的是共同因子下截面均值代理能修什么、不能修什么，属于识别结构问题；本篇处理的是即使模型完全设定正确，只要每个个体都要估自己的 $\alpha_i$，似然本身就会留下的系统性偏差。两者可以同时出现，修好一个不会自动修好另一个。

```python
# -*- coding: utf-8 -*-
"""伴随参数偏差：剖面似然把每个个体的 α_i 当参数估计，固定 T 下 n→∞ 也消不掉。
自包含：numpy/scipy/matplotlib 即可运行；固定随机流；输出 5 张真实图与 results.json。
"""
import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from scipy import stats
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logsumexp

SEED = 20261206
SIGMA2 = 1.0
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "profile-likelihood-incidental-parameters")
os.makedirs(OUT, exist_ok=True)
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


def neyman_scott(reps, n, T, rng):
    """y_it = a_i + eps_it；α_i 剖面掉之后 σ² 的 MLE = SS/(nT)，期望 SS/nT = (T-1)/T σ²。"""
    e = rng.standard_normal((reps, n, T)) * np.sqrt(SIGMA2)
    ss = np.sum((e - e.mean(axis=2, keepdims=True)) ** 2, axis=(1, 2))
    mle = ss / (n * T)
    corr = ss / (n * (T - 1))
    se_mle = np.sqrt(2.0 / (n * T)) * mle
    se_corr = np.sqrt(2.0 / (n * (T - 1))) * corr
    df = n * (T - 1)
    lo = ss / stats.chi2.ppf(0.975, df)
    hi = ss / stats.chi2.ppf(0.025, df)
    return {
        "T": T, "n": n, "reps": reps,
        "mle_over_true": float(np.mean(mle) / SIGMA2),
        "mle_bias_sd": float(np.std(mle - SIGMA2)),
        "corrected_over_true": float(np.mean(corr) / SIGMA2),
        "corrected_bias_sd": float(np.std(corr - SIGMA2)),
        "naive_wald_coverage": float(np.mean(np.abs(mle - SIGMA2) <= 1.96 * se_mle)),
        "corrected_wald_coverage": float(np.mean(np.abs(corr - SIGMA2) <= 1.96 * se_corr)),
        "exact_chi2_coverage": float(np.mean((lo <= SIGMA2) & (SIGMA2 <= hi))),
        "mean_naive_ci_width": float(np.mean(2.0 * 1.96 * se_mle)),
    }


def fe_regression(reps, n, T, rng, beta_true):
    """含时变回归元 y_it = α_i + β x_it + eps；β 的 within 估计无偏，σ² 的剖面 MLE 有偏。"""
    x = rng.standard_normal((reps, n, T))
    e = rng.standard_normal((reps, n, T))
    y = beta_true * x + e
    xw = x - x.mean(axis=2, keepdims=True)
    yw = y - y.mean(axis=2, keepdims=True)
    sxx = np.sum(xw * xw, axis=(1, 2))
    bh = np.sum(xw * yw, axis=(1, 2)) / sxx
    rss = np.sum((yw - bh[:, None, None] * xw) ** 2, axis=(1, 2))
    df = n * (T - 1) - 1
    s2_mle = rss / (n * T)
    s2_corr = rss / df
    se_naive = np.sqrt(s2_mle / sxx)
    se_corr = np.sqrt(s2_corr / sxx)
    t_naive = (bh - beta_true) / se_naive
    t_corr = (bh - beta_true) / se_corr
    return {
        "T": T, "n": n, "reps": reps, "beta_true": beta_true,
        "beta_bias": float(np.mean(bh - beta_true)),
        "beta_sd": float(np.std(bh)),
        "sigma2_mle_over_true": float(np.mean(s2_mle)),
        "naive_beta_coverage": float(np.mean(np.abs(t_naive) <= 1.96)),
        "corrected_beta_coverage": float(np.mean(np.abs(t_corr) <= 1.96)),
        "naive_reject_beta_zero": float(np.mean(np.abs(bh / se_naive) > 1.96)),
    }


def sigmoid(z):
    return expit(z)


def neg_loglik_grad(theta, x, y, n, T):
    beta = theta[0]
    a = theta[1:].reshape(n, 1)
    eta = a + beta * x
    p = sigmoid(eta)
    ll = np.sum(y * eta - np.logaddexp(0.0, eta))
    r = y - p
    grad = np.concatenate([[np.sum(r * x)], r.sum(axis=1)])
    return -ll, -grad


def fit_unconditional(x, y, n, T):
    a0 = np.log((y.sum(axis=1) + 0.5) / (T - y.sum(axis=1) + 0.5))
    theta0 = np.concatenate([[0.0], a0])
    out = minimize(neg_loglik_grad, theta0, args=(x, y, n, T), jac=True,
                   method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-12, "gtol": 1e-8})
    return float(out.x[0])


def conditional_loglik(beta, x, y, combos_by_s):
    ll = 0.0
    for i in range(x.shape[0]):
        s = int(y[i].sum())
        combos = combos_by_s[s]
        scores = x[i][combos].sum(axis=1) if len(combos) else np.zeros(1)
        ll += beta * x[i][y[i] == 1].sum() - logsumexp(beta * scores)
    return -ll


def fit_conditional(x, y, combos_by_s):
    out = minimize_scalar(conditional_loglik, bounds=(-5.0, 5.0), method="bounded",
                          args=(x, y, combos_by_s), options={"xatol": 1e-7})
    return float(out.x)


def logit_fe(reps, n, T, rng, beta_true):
    combos_by_s = {s: np.asarray(list(itertools.combinations(range(T), s)), dtype=int)
                   for s in range(T + 1)}
    ub, cb = [], []
    for _ in range(reps):
        x = rng.standard_normal((n, T))
        a = rng.standard_normal(n)[:, None]
        p = sigmoid(a + beta_true * x)
        y = (rng.random((n, T)) < p).astype(float)
        ub.append(fit_unconditional(x, y, n, T))
        cb.append(fit_conditional(x, y, combos_by_s))
    ub = np.asarray(ub)
    cb = np.asarray(cb)
    return {
        "T": T, "n": n, "reps": reps, "beta_true": beta_true,
        "unconditional_bias": float(np.mean(ub - beta_true)),
        "unconditional_sd": float(np.std(ub)),
        "unconditional_rmse": float(np.sqrt(np.mean((ub - beta_true) ** 2))),
        "conditional_bias": float(np.mean(cb - beta_true)),
        "conditional_sd": float(np.std(cb)),
        "conditional_rmse": float(np.sqrt(np.mean((cb - beta_true) ** 2))),
    }


def main():
    res = {"meta": {"seed": SEED, "sigma2": SIGMA2, "model": "Neyman-Scott incidental parameters"}}
    rng = np.random.default_rng(SEED)

    print(">> Neyman-Scott T scan")
    ns_rows = []
    for n in (50, 200, 1000):
        for T in (2, 3, 5, 10, 20, 40):
            row = neyman_scott(400, n, T, rng)
            ns_rows.append(row)
            print(f"  n={n} T={T}: MLE/σ²={row['mle_over_true']:.4f} "
                  f"cov={row['naive_wald_coverage']:.4f}/{row['corrected_wald_coverage']:.4f}")
    res["neyman_scott"] = ns_rows

    print(">> FE regression size")
    fe_rows = []
    for n in (100, 400):
        for T in (2, 3, 5, 10, 20):
            row = fe_regression(400, n, T, rng, 0.0)
            fe_rows.append(row)
            print(f"  n={n} T={T}: beta cover {row['naive_beta_coverage']:.4f}/"
                  f"{row['corrected_beta_coverage']:.4f}")
    res["fe_regression"] = fe_rows

    print(">> growing T")
    grow = []
    for n, T in ((100, 10), (400, 20), (900, 30), (1600, 40)):
        row = neyman_scott(300, n, T, rng)
        grow.append({"n": n, "T": T, "mle_over_true": row["mle_over_true"],
                     "naive_wald_coverage": row["naive_wald_coverage"]})
        print(f"  grow n={n} T={T}: {row['mle_over_true']:.4f} cov={row['naive_wald_coverage']:.4f}")
    res["growing_t"] = grow

    print(">> logit FE")
    lg = []
    for n, T in ((150, 4), (150, 6), (150, 8), (150, 12), (600, 6)):
        row = logit_fe(60, n, T, rng, 1.0)
        lg.append(row)
        print(f"  logit n={n} T={T}: ub_bias={row['unconditional_bias']:.4f} "
              f"cb_bias={row['conditional_bias']:.4f} ub_sd={row['unconditional_sd']:.3f}")
    res["logit_fe"] = lg

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    Ts = [2, 3, 5, 10, 20, 40]
    for n, color in ((50, BLUE), (200, RED), (1000, GREEN)):
        rows = [r for r in ns_rows if r["n"] == n]
        axes[0].plot(Ts, [r["mle_over_true"] for r in rows], "o-", color=color, label=f"n={n}")
    axes[0].plot(Ts, [(T - 1.0) / T for T in Ts], "--", color="k", label="理论 (T−1)/T")
    axes[0].axhline(1.0, color="k", ls=":", lw=1.0)
    axes[0].set_xlabel("每期长度 T")
    axes[0].set_ylabel("σ² MLE / 真值")
    axes[0].set_title("样本量 n 从 50 涨到 1000，偏差纹丝不动")
    axes[0].legend(fontsize=8)
    axes[1].plot(Ts, [r["mle_over_true"] for r in ns_rows if r["n"] == 200], "o-",
                 color=BLUE, label="剖面 MLE")
    axes[1].plot(Ts, [r["corrected_over_true"] for r in ns_rows if r["n"] == 200], "s-",
                 color=GREEN, label="T/(T−1) 修正")
    axes[1].axhline(1.0, color="k", ls=":", lw=1.1)
    axes[1].set_xlabel("每期长度 T")
    axes[1].set_ylabel("估计值 / 真值")
    axes[1].set_title("修掉自由度就修掉中心偏差")
    axes[1].legend(fontsize=8)
    for a in axes:
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_neyman_scott_bias.png"), dpi=140)
    plt.close(fig)

    rows = [r for r in ns_rows if r["n"] == 200]
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.plot(Ts, [r["naive_wald_coverage"] for r in rows], "o-", color=RED, label="朴素 Wald（剖面 MLE）")
    ax.plot(Ts, [r["corrected_wald_coverage"] for r in rows], "s-", color=GREEN, label="修正后 Wald")
    ax.plot(Ts, [r["exact_chi2_coverage"] for r in rows], "^--", color=BLUE, label="精确 χ² 区间")
    ax.axhline(0.95, color="k", ls=":", lw=1.2, label="名义 95%")
    ax.set_xlabel("每期长度 T")
    ax.set_ylabel("95% 区间覆盖率")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("曲率没问题，中心错了：朴素区间在 T=2 时覆盖率接近 0")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_profile_wald_coverage.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for n, color in ((100, BLUE), (400, RED)):
        rows = [r for r in fe_rows if r["n"] == n]
        axes[0].plot([r["T"] for r in rows], [r["naive_beta_coverage"] for r in rows],
                     "o-", color=color, label=f"朴素 σ² · n={n}")
        axes[0].plot([r["T"] for r in rows], [r["corrected_beta_coverage"] for r in rows],
                     "s--", color=color, alpha=0.6, label=f"修正 σ² · n={n}")
    axes[0].axhline(0.95, color="k", ls=":", lw=1.1)
    axes[0].set_xlabel("每期长度 T")
    axes[0].set_ylabel("β 的 95% 区间覆盖率")
    axes[0].set_title("回归系数本身无偏，标准误却跟着 σ² 一起缩水")
    axes[0].legend(fontsize=8)
    r2 = [r for r in fe_rows if r["n"] == 400]
    axes[1].plot([r["T"] for r in r2], [r["sigma2_mle_over_true"] for r in r2], "o-",
                 color=ORANGE, label="σ² MLE / 真值")
    axes[1].plot([r["T"] for r in r2], [r["naive_reject_beta_zero"] for r in r2], "s-",
                 color=RED, label="H0: β=0 虚警率")
    axes[1].axhline(1.0, color="k", ls=":", lw=1.0)
    axes[1].axhline(0.05, color="k", ls=":", lw=1.0)
    axes[1].set_xlabel("每期长度 T")
    axes[1].set_ylabel("比值 / 拒绝率")
    axes[1].set_title("σ² 低估直接把 t 检验虚警抬上去")
    axes[1].legend(fontsize=8)
    for a in axes:
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_fe_regression_inference.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    fixed = [r for r in lg if r["n"] == 150]
    xx = np.arange(len(fixed))
    axes[0].errorbar(xx, [r["unconditional_bias"] for r in fixed],
                     yerr=[r["unconditional_sd"] / np.sqrt(r["reps"]) for r in fixed],
                     fmt="o-", color=RED, capsize=4, label="非条件 MLE")
    axes[0].errorbar(xx, [r["conditional_bias"] for r in fixed],
                     yerr=[r["conditional_sd"] / np.sqrt(r["reps"]) for r in fixed],
                     fmt="s-", color=GREEN, capsize=4, label="条件 logit")
    axes[0].axhline(0.0, color="k", ls=":", lw=1.1)
    axes[0].set_xticks(xx)
    axes[0].set_xticklabels([str(r["T"]) for r in fixed])
    axes[0].set_xlabel("每期长度 T")
    axes[0].set_ylabel("β 偏差（±1 标准误）")
    axes[0].set_title("非线性模型里偏差同样随 T 衰减")
    axes[0].legend(fontsize=8)
    axes[1].bar(xx - 0.18, [r["unconditional_rmse"] for r in fixed], 0.36,
                color=RED, label="非条件 MLE RMSE")
    axes[1].bar(xx + 0.18, [r["conditional_rmse"] for r in fixed], 0.36,
                color=GREEN, label="条件 logit RMSE")
    axes[1].set_xticks(xx)
    axes[1].set_xticklabels([str(r["T"]) for r in fixed])
    axes[1].set_xlabel("每期长度 T")
    axes[1].set_ylabel("β 的 RMSE")
    axes[1].set_title("本设定下条件 logit 连 RMSE 都更低")
    axes[1].legend(fontsize=8)
    for a in axes:
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_logit_incidental_bias.png"), dpi=140)
    plt.close(fig)

    g = res["growing_t"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    xx = np.arange(len(g))
    axes[0].plot(xx, [r["mle_over_true"] for r in g], "o-", color=PURPLE, label="σ² MLE / 真值")
    axes[0].axhline(1.0, color="k", ls=":", lw=1.1)
    axes[0].set_xticks(xx)
    axes[0].set_xticklabels([f"{r['n']}/{r['T']}" for r in g])
    axes[0].set_xlabel("n / T")
    axes[0].set_ylabel("σ² MLE / 真值")
    ax_cov = axes[0].twinx()
    ax_cov.plot(xx, [r["naive_wald_coverage"] for r in g], "s--", color=RED, label="Wald 覆盖率")
    ax_cov.set_ylabel("95% Wald 覆盖率", color=RED)
    ax_cov.set_ylim(-0.02, 0.45)
    axes[0].set_title("T≈√n：点偏差收窄，Wald 覆盖率却掉到 0")
    lg6 = [r for r in lg if r["T"] == 6]
    axes[1].bar([0, 1], [abs(r["unconditional_bias"]) for r in lg6], 0.5,
                color=RED, label="非条件 logit |偏差|")
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels([f"n={r['n']}" for r in lg6])
    axes[1].set_ylabel("|β 偏差|")
    axes[1].set_title("固定 T=6，把 n 翻 4 倍：偏差不降")
    axes[1].legend(fontsize=8)
    for a in axes:
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_growing_t_escape.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
```

