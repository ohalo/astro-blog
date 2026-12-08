---
title: "同一批相关面板，工作可交换把斜率标准差从 0.0607 压到 0.0356，工作独立却报出 0.0395：GEE 的效率和假精度"
description: "80 个公司×8 期、800 次共同随机数：可交换误差 α=0.5 时，工作独立的斜率标准差 0.0607、模型基标准误只有 0.0395，95% 覆盖 77.6%；工作可交换把标准差压到 0.0356、方差效率 2.91 倍，估计相关 α̂=0.4919。回归元簇间占比升到 1 时增益归零，标准差反而回到 0.0828。误把 AR(1) 当独立，β=0.08 的功效从 0.638 掉到 0.217。附完整代码与五张真实计算图。"
publishDate: '2026-12-08T02:10:00Z'
tags:
  - 量化
  - 面板数据
  - GEE
  - 稳健标准误
  - 蒙特卡洛
  - Python
language: zh
difficulty: advanced
image: "/images/gee-working-correlation-efficiency/fig02_efficiency_icc.png"
---

## 一、结论先行：一致性和有效性是两笔账

做公司面板回归时，很多人默认「只要系数一致，标准误用稳健的就行」。这个做法能救覆盖率，却把本来能拿到的效率白白丢掉。广义估计方程（GEE）把两件事拆得很清楚：工作相关阵决定估计量的方差， sandwich 稳健方差决定推断是否可信。

80 个公司、每公司 8 期、800 次共同随机数的实验（真误差为可交换相关，α=0.5，真斜率 0.5）给出这组数字：

- 工作独立与工作可交换的斜率偏误分别是 **−0.0009** 和 **−0.0005**，都一致；但标准差是 **0.0607 对 0.0356**，后者方差效率 **2.91 倍**，已经贴近 Oracle GLS 的 2.91 倍。
- 工作独立给出的模型基标准误只有 **0.0395**，实际标准差却是 **0.0607**，比值 0.65，95% 覆盖率塌到 **77.6%**——名义 5% 的检验实际虚警 22.4%。
- 换成 sandwich 标准误后，工作独立的平均标准误 **0.0594**、与真实标准差之比 **0.9794**、覆盖率回到 **93.87%**。稳健性修好了，效率仍然是原来的。
- 工作可交换的模型基标准误 **0.0367** 反而略高于实际标准差 **0.0356**，覆盖率 **95.5%**；α 从残差估出来是 **0.4919**，离真值 0.5 只差 0.0081。
- 但增益不是白拿的：真结构若是 AR(1)、却按可交换去加权，β=0.08 的功效从 **0.638** 掉到 **0.427**，β=0.15 从 **0.983** 掉到 **0.917**。

一句话：工作相关阵选对，估计更准；模型基标准误只有在选对时才可信；选错了，sandwich 能把覆盖率拉回来，却补不回丢掉的方差。

![残差估出的相关结构与斜率估计分布](/images/gee-working-correlation-efficiency/fig01_correlation_and_distribution.png)

## 二、实验设计：误差的相关与回归元的相关是两回事

每个公司 $i$ 有 $T=8$ 期观测，回归元写成 $x_{it}=\sqrt{c}\,a_i+\sqrt{1-c}\,\eta_{it}$，其中 $a_i$ 是公司层面的固定成分，$\eta_{it}$ 是逐期创新，$c$ 就是回归元的簇内方差占比。真实斜率固定为 0.5。误差分三种：独立、可交换 $u_{it}=b_i+\varepsilon_{it}$，以及 AR(1) $u_{it}=\rho u_{i,t-1}+\sqrt{1-\rho^2}\varepsilon_{it}$。

四种估计量吃完全相同的数据：工作独立的 GEE（等价于逐期 OLS）、工作可交换、工作 AR(1)，以及拿真相关阵的 Oracle GLS。工作相关参数每轮从残差用矩估计重算，迭代到系数变化小于 $10^{-11}$。

sandwich 方差按簇求和，具体是

$$
\widehat V=\Bigl(\sum_i X_i'V_i^{-1}X_i\Bigr)^{-1}
\Bigl(\sum_i X_i'V_i^{-1}\hat u_i\hat u_i'V_i^{-1}X_i\Bigr)
\Bigl(\sum_i X_i'V_i^{-1}X_i\Bigr)^{-1},
$$

模型基方差则只取第一项再乘一个残差尺度 $\hat\sigma^2$。两者在相关阵正确时相近，错设时分开——这就是本次实验要量化的差距。

## 三、效率来自簇内变异，不是来自簇间变异

可交换相关阵的逆矩阵可以写成

$$
V^{-1}=\frac{1}{1-\alpha}\Bigl[I-\frac{\alpha}{1-\alpha+T\alpha}J\Bigr],
$$

它把簇内离差和簇均值按不同权重使用。所以真正决定 GEE 能不能提效的，是 $x$ 在簇内有没有变化，而不是公司之间差多少。

把 $c$ 从 0 扫到 1（400 次重复）后，工作可交换相对 OLS 的方差效率依次是 **1.81、2.72、2.73、2.30、1.00**。峰值在 $c=0.25$ 到 $0.5$ 之间；当 $x$ 完全没有簇内变异（$c=1$），效率精确回到 **1.00**，斜率标准差从峰值附近的 0.033 涨到 **0.0828**。这不是数值意外：簇内离差为零时，加权最小二乘和普通最小二乘对同一个簇均值做同样的事。

同一个扫描里，工作可交换的偏误始终在 **−0.0017 到 0.0017** 之间。相关阵错设不会制造偏误，只会改变方差——这条性质在后面所有场景都成立，也是 GEE 与「改了权重就可能改结论」的直觉最不一样的地方。

![回归元簇间占比与方差效率](/images/gee-working-correlation-efficiency/fig02_efficiency_icc.png)

## 四、模型基标准误只在相关阵正确时才可信

基准场景里，工作独立的斜率标准差是 0.0607，模型基标准误却给 0.0395。为什么会小？因为独立工作阵把 8 期当成 8 个独立信息，忽略了公司内误差的正相关；点估计仍然一致，但「信息量」被高估了。

sandwich 方差用残差的实际交叉乘积替代了模型假设。工作独立下它的均值是 **0.0594**，与实际标准差之比 **0.9794**，覆盖率 **93.87%**。这说明稳健推断修的是标准误，不是系数，也不会把 0.0607 变成 0.0356。

换到正确的工作可交换，模型基标准误 **0.0367**、覆盖率 **95.5%**，sandwich 覆盖率 **94.37%**，两者都过关。工作 AR(1) 在这个可交换真结构下是错设：模型基覆盖率 **92.5%**，sandwich 回到 **94.13%**，效率则只剩 **2.18 倍**——介于独立和可交换之间。

真 AR(1)、$\rho=0.7$ 的场景把这种错配放得更大：工作独立的模型基覆盖率只有 **81.8%**，工作可交换是 **96.0%**，工作 AR(1) 是 **96.3%**。注意工作可交换的模型基覆盖率在这种设定下并不差，别把它读成「只要上稳健就够了」；它恰好是可交换近似碰巧接近 AR(1) 的结果，不是一般规律。

![三种真结构下模型基与稳健标准误的覆盖](/images/gee-working-correlation-efficiency/fig03_coverage_se.png)

## 五、错配的代价落在功效上

真 AR(1)、每公司 8 期、60 个公司，真斜率从 0 扫到 0.25（600 次重复）。零假设下用稳健标准误检验，工作独立的拒绝率是 **7.7%**，工作 AR(1) 是 **5.8%**；这个差距来自估计方差，不是显著性水平被改了。

真斜率 0.08 时，工作独立的功效 **21.7%**，工作可交换 **42.7%**，工作 AR(1) **63.8%**。到 0.15 时是 **61.0% / 91.7% / 98.3%**。对应方差效率分别是 1、约 2 和约 3.5 到 4。也就是说，把误差结构写对，等于在同样样本量下把有效样本翻了两到四倍。

这里没有「稳健标准误更保守所以功效更低」的说法。三种方法用的都是同一个 sandwich 标准误，差异纯粹来自 $\hat\beta$ 的散布。稳健只保证不错判，不负责让你更容易判对。

![真 AR(1) 下的功效与效率曲线](/images/gee-working-correlation-efficiency/fig05_power_misspecification.png)

## 六、簇数少时，稳健标准误也要打补丁

把公司数从 10 加到 200（真 AR(1)、工作 AR(1)），未修正 sandwich 的覆盖率是 **88.4%、91.2%、93.8%、95.0%、93.4%**。10 个簇时明显不够，40 个簇以上才稳定贴近 95%。

乘上常用的小样本因子 $\sqrt{G/(G-1)}$ 后，10 个簇的覆盖率从 **88.4% 提到 90.2%**，20 个簇从 **91.2% 提到 91.8%**，簇数多时几乎不动。补丁方向对，但补不满——簇数太少时，再好的渐近方差也救不回有限样本分布本身的偏斜。

![簇数对稳健标准误覆盖率的影响](/images/gee-working-correlation-efficiency/fig04_cluster_count.png)

## 七、落地清单

1. **先画残差相关，再选工作阵。** 同公司残差的 lag-1 相关与跨期均值相关能直接区分 AR(1) 和可交换结构；本实验里矩估计给出的 $\hat\alpha=0.4919$ 对真值 0.5。
2. **看回归元的簇内变异。** $c=1$ 时任何工作阵都不提效；时间固定效应其实就是在人为提高 $c$，和 GEE 的增益此消彼长。
3. **报告两种标准误。** 模型基与 sandwich 差距大，就是相关阵错设的警报；不要只挑好看的那个。
4. **功效按尺寸校正后再比。** 工作独立的 7.7% 零假设拒绝率不是 5%，直接比较原始功效会高估它。
5. **簇数少于 30 要标注。** 加 $\sqrt{G/(G-1)}$ 因子，同时说明覆盖率仍可能低于名义水平。
6. **GEE 不修复内生性。** 误差与 $x$ 相关时，所有工作阵给出的系数都会偏，那是工具变量的问题，不是相关阵的问题。

## 八、完整代码

```python
# -*- coding: utf-8 -*-
"""GEE 工作相关阵：选对了提效率，选错了一致但不省方差；模型基标准误在错设下失真。
自包含：numpy/scipy/matplotlib 即可运行；所有统计量来自共同随机数蒙特卡洛。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np

SEED = 20261208
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "gee-working-correlation-efficiency")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"
Z95 = 1.959963984540054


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


def make_panel(G, T, truth, alpha, icc_x, beta, rng):
    """平衡面板：x 含簇内/簇间两重变异；误差为独立、可交换或 AR(1)。"""
    a = rng.standard_normal(G)
    eta = rng.standard_normal((G, T))
    x = np.sqrt(icc_x) * a[:, None] + np.sqrt(1.0 - icc_x) * eta
    if truth == "exch":
        b = np.sqrt(alpha) * rng.standard_normal(G)
        u = b[:, None] + np.sqrt(1.0 - alpha) * rng.standard_normal((G, T))
    elif truth == "ar1":
        u = np.empty((G, T))
        u[:, 0] = rng.standard_normal(G)
        for t in range(1, T):
            u[:, t] = alpha * u[:, t - 1] + np.sqrt(1.0 - alpha ** 2) * rng.standard_normal(G)
    else:
        u = rng.standard_normal((G, T))
    y = 1.0 + beta * x + u
    X = np.stack([np.ones((G, T)), x], axis=-1)
    return y, X, u


def vinv(work, alpha, T):
    """工作相关阵的逆；相关阵量纲，尺度 σ² 另估。"""
    if work == "indep" or abs(alpha) < 1e-12:
        return np.eye(T)
    if work == "exch":
        a = np.clip(alpha, -0.9 / (T - 1), 0.95)
        return (np.eye(T) - a / (1.0 - a + T * a) * np.ones((T, T))) / (1.0 - a)
    a = np.clip(alpha, -0.95, 0.95)
    lag = np.abs(np.arange(T)[:, None] - np.arange(T)[None, :])
    R = a ** lag
    return np.linalg.inv(R)


def estimate_alpha(work, resid):
    G, T = resid.shape
    if work == "exch":
        num = 0.0
        cnt = 0
        for i in range(G):
            for s in range(T):
                for t in range(s + 1, T):
                    num += resid[i, s] * resid[i, t]
                    cnt += 1
        a = num / cnt / max(np.mean(resid ** 2), 1e-12)
        return np.clip(a, -0.9 / (T - 1) + 1e-6, 0.95)
    if work == "ar1":
        a = np.sum(resid[:, 1:] * resid[:, :-1]) / max(np.sum(resid[:, :-1] ** 2), 1e-12)
        return np.clip(a, -0.95, 0.95)
    return 0.0


def fit(y, X, work, oracle_alpha=None):
    """迭代 GEE；返回斜率估计、两种标准误、估计到的相关参数。"""
    G, T, p = X.shape
    beta = np.linalg.lstsq(X.reshape(-1, p), y.reshape(-1), rcond=None)[0]
    alpha = 0.0 if oracle_alpha is None else oracle_alpha
    for _ in range(40):
        resid = y - X @ beta
        if oracle_alpha is None:
            alpha = estimate_alpha(work, resid)
        Vi = vinv(work, alpha, T)
        A = np.einsum("gti,ts,gsj->ij", X, Vi, X)
        b = np.einsum("gti,ts,gs->i", X, Vi, y)
        new = np.linalg.solve(A, b)
        if np.max(np.abs(new - beta)) < 1e-11:
            beta = new
            break
        beta = new
    resid = y - X @ beta
    if oracle_alpha is None:
        alpha = estimate_alpha(work, resid)
    Vi = vvin = vinv(work, alpha, T)
    A = np.einsum("gti,ts,gsj->ij", X, Vi, X)
    Ainv = np.linalg.inv(A)
    score = np.einsum("gti,ts,gs->gi", X, Vi, resid)
    B = score.T @ score
    cov = Ainv @ B @ Ainv
    sigma2 = np.mean(resid ** 2)
    model_se = np.sqrt(sigma2 * Ainv[1, 1])
    sand_se = np.sqrt(max(cov[1, 1], 1e-15))
    return beta[1], model_se, sand_se, alpha


def batch(G, T, truth, alpha, icc_x, beta, nrep, seed0):
    rows = []
    for k in range(nrep):
        y, X, _ = make_panel(G, T, truth, alpha, icc_x, beta,
                             np.random.default_rng(seed0 + 1000 * k + 7))
        out = {"ols": fit(y, X, "indep"),
               "indep": fit(y, X, "indep"),
               "exch": fit(y, X, "exch"),
               "ar1": fit(y, X, "ar1"),
               "oracle": fit(y, X, truth, oracle_alpha=alpha)}
        rows.append(out)
    res = {}
    for m in ("ols", "indep", "exch", "ar1", "oracle"):
        est = np.array([r[m][0] for r in rows])
        mse = np.array([r[m][1] for r in rows])
        sse = np.array([r[m][2] for r in rows])
        alp = np.array([r[m][3] for r in rows])
        res[m] = {
            "bias": float(np.mean(est) - beta),
            "sd": float(np.std(est, ddof=1)),
            "rmse": float(np.sqrt(np.mean((est - beta) ** 2))),
            "model_se": float(np.mean(mse)),
            "sand_se": float(np.mean(sse)),
            "se_sd_ratio": float(np.mean(sse) / np.std(est, ddof=1)),
            "cov_model": float(np.mean(np.abs(est - beta) <= Z95 * mse)),
            "cov_sand": float(np.mean(np.abs(est - beta) <= Z95 * sse)),
            "cov_sand_c": float(np.mean(np.abs(est - beta) <= Z95 * sse * np.sqrt(G / (G - 1.0)))),
            "alpha_hat": float(np.mean(alp)),
            "power": float(np.mean(np.abs(est) > Z95 * sse)),
        }
    base_sd2 = res["ols"]["sd"] ** 2
    for m in res:
        res[m]["eff_vs_ols"] = float(base_sd2 / res[m]["sd"] ** 2)
    return res


def hist(vals, lo, hi, bins=45):
    edges = np.linspace(lo, hi, bins + 1)
    return {
        "x": ((edges[:-1] + edges[1:]) / 2).tolist(),
        "y": np.histogram(vals, bins=edges, density=True)[0].tolist(),
    }


def main():
    G, T, beta = 80, 8, 0.5
    # A. 可交换误差基准：比较四种工作相关阵
    base = batch(G, T, "exch", 0.5, 0.4, beta, 800, SEED)
    # B. 回归元簇间占比扫描：增益什么时候消失甚至反转
    icc_list = [0.0, 0.25, 0.5, 0.75, 1.0]
    icc_scan = [batch(G, T, "exch", 0.5, c, beta, 400, SEED + 10000 + j)
                for j, c in enumerate(icc_list)]
    # C. 真结构 × 工作结构：模型基 SE 与稳健 SE 的覆盖
    truth_list = ["indep", "exch", "ar1"]
    truth_alpha = {"indep": 0.0, "exch": 0.5, "ar1": 0.7}
    cov_scan = [batch(G, T, tr, truth_alpha[tr], 0.4, beta, 400, SEED + 20000 + j)
                for j, tr in enumerate(truth_list)]
    # D. 簇数扫描：稳健 SE 的小样本修正
    g_list = [10, 20, 40, 80, 200]
    gscan = [batch(g, T, "ar1", 0.7, 0.4, beta, 500, SEED + 30000 + j)
             for j, g in enumerate(g_list)]
    # E. 功效扫描：正确工作相关阵把效率换成检出率
    beta_list = [0.0, 0.08, 0.15, 0.25]
    power_scan = [batch(60, T, "ar1", 0.7, 0.4, b, 600, SEED + 40000 + j)
                  for j, b in enumerate(beta_list)]

    res = {
        "design": dict(seed=SEED, G=G, T=T, beta=beta, alpha_exch=0.5, alpha_ar1=0.7,
                       icc_x=0.4, nrep_base=800, nrep_scan=400, z95=Z95),
        "baseline": base,
        "icc_scan": [dict(icc_x=c, **r) for c, r in zip(icc_list, icc_scan)],
        "cov_scan": [dict(truth=tr, true_alpha=truth_alpha[tr], **r)
                     for tr, r in zip(truth_list, cov_scan)],
        "cluster_scan": [dict(G=g, **r) for g, r in zip(g_list, gscan)],
        "power_scan": [dict(true_beta=b, **r) for b, r in zip(beta_list, power_scan)],
    }

    # 图 1：一次实现里估出的相关结构，以及斜率估计分布
    y0, X0, u0 = make_panel(G, T, "exch", 0.5, 0.4, beta, np.random.default_rng(SEED + 777))
    a0 = estimate_alpha("exch", y0 - X0 @ np.linalg.lstsq(X0.reshape(-1, 2), y0.reshape(-1), rcond=None)[0])
    true_corr = np.full((T, T), 0.5)
    np.fill_diagonal(true_corr, 1.0)
    est_corr = np.full((T, T), a0)
    np.fill_diagonal(est_corr, 1.0)
    vals = {}
    for m in ("ols", "indep", "exch", "oracle"):
        v = []
        for k in range(800):
            yy, XX, _ = make_panel(G, T, "exch", 0.5, 0.4, beta,
                                   np.random.default_rng(SEED + 1000 * k + 7))
            v.append(fit(yy, XX, m if m != "ols" else "indep",
                         oracle_alpha=0.5 if m == "oracle" else None)[0])
        vals[m] = np.array(v)
    res["case"] = {"alpha_hat": float(a0), "alpha_true": 0.5,
                   "hist": {m: hist(v, -0.1, 1.1) for m, v in vals.items()}}

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))
    im = axes[0].imshow(est_corr, cmap="YlGnBu", vmin=0, vmax=1)
    axes[0].set_title(f"残差估出的可交换相关 α={a0:.3f}（真值 0.5）")
    axes[0].set_xlabel("时期 t")
    axes[0].set_ylabel("时期 s")
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    for m, color in [("ols", GREEN), ("exch", RED), ("oracle", BLUE)]:
        axes[1].plot(res["case"]["hist"][m]["x"], res["case"]["hist"][m]["y"],
                     color=color, lw=1.6, label=m)
    axes[1].axvline(beta, color="k", ls="--", lw=1.6, label="真值 0.5")
    axes[1].set_xlabel("斜率估计")
    axes[1].set_ylabel("密度")
    axes[1].set_title("同一批数据：工作相关阵越准，散布越窄")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_correlation_and_distribution.png"), dpi=140)
    plt.close(fig)

    # 图 2：回归元簇间占比与效率
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))
    for m, color, lab in [("indep", GREEN, "工作独立"), ("exch", RED, "工作可交换"),
                          ("oracle", BLUE, "Oracle GLS")]:
        axes[0].plot(icc_list, [r[m]["eff_vs_ols"] for r in icc_scan], "o-",
                     color=color, label=lab)
    axes[0].axhline(1.0, color="k", ls=":", lw=1.2)
    axes[0].set_xlabel("x 的簇间方差占比 ICC_x")
    axes[0].set_ylabel("相对 OLS 的方差效率（>1 更准）")
    axes[0].set_title("增益来自簇内变异，不来自簇间变异")
    axes[1].plot(icc_list, [r["exch"]["bias"] for r in icc_scan], "o-", color=RED, label="工作可交换")
    axes[1].plot(icc_list, [r["exch"]["sd"] for r in icc_scan], "s--", color=BLUE, label="估计标准差")
    axes[1].axhline(0, color="k", ls="--", lw=1)
    axes[1].set_xlabel("x 的簇间方差占比 ICC_x")
    axes[1].set_title("所有相关阵都不产生偏误，只改方差")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.2)
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_efficiency_icc.png"), dpi=140)
    plt.close(fig)

    # 图 3：真结构 × 工作结构的覆盖率
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    xs = np.arange(3)
    w = 0.26
    for off, key, color, lab in [(-w, "cov_model", RED, "模型基 SE"),
                                 (0, "cov_sand", BLUE, "稳健 SE")]:
        vals_ = [r["indep"][key] for r in cov_scan]
        axes[0].bar(xs + off, vals_, w, color=color, label=lab)
    axes[0].set_xticks(xs, ["真独立", "真可交换", "真 AR(1)"])
    axes[0].axhline(0.95, color="k", ls=":", lw=1.2)
    axes[0].set_ylabel("95% 覆盖率")
    axes[0].set_title("工作独立下：错设真结构会打歪模型基 SE")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.2, axis="y")
    se_ratio = [[r[m]["se_sd_ratio"] for m in ("indep", "exch", "ar1")] for r in cov_scan]
    for j, color in enumerate((GREEN, ORANGE, PURPLE)):
        axes[1].plot(xs, [x[j] for x in se_ratio], "o-", color=color,
                     label=["工作独立", "工作可交换", "工作 AR(1)"][j])
    axes[1].axhline(1.0, color="k", ls=":", lw=1.2)
    axes[1].set_xticks(xs, ["真独立", "真可交换", "真 AR(1)"])
    axes[1].set_ylabel("稳健 SE / 实际标准差")
    axes[1].set_title("稳健 SE 比值接近 1")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_coverage_se.png"), dpi=140)
    plt.close(fig)

    # 图 4：簇数小样本修正
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))
    gs = g_list
    axes[0].plot(gs, [r["ar1"]["cov_sand"] for r in gscan], "o-", color=RED, label="稳健 SE")
    axes[0].plot(gs, [r["ar1"]["cov_sand_c"] for r in gscan], "s--", color=BLUE, label="稳健 SE + G/(G−1)")
    axes[0].plot(gs, [r["ar1"]["cov_model"] for r in gscan], "^-", color=GREEN, label="模型基 SE")
    axes[0].axhline(0.95, color="k", ls=":", lw=1.2)
    axes[0].set_xlabel("簇数 G")
    axes[0].set_ylabel("95% 覆盖率")
    axes[0].set_title("工作 AR(1) 正确时：簇数少则稳健 SE 偏小")
    axes[0].legend(fontsize=9)
    axes[1].plot(gs, [r["ar1"]["se_sd_ratio"] for r in gscan], "o-", color=BLUE)
    axes[1].axhline(1.0, color="k", ls=":", lw=1.2)
    axes[1].set_xlabel("簇数 G")
    axes[1].set_ylabel("稳健 SE / 实际标准差")
    axes[1].set_title("稳健 SE 随 G 增长回到名义尺度")
    for a in axes:
        a.grid(alpha=0.2)
        a.set_xscale("log")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_cluster_count.png"), dpi=140)
    plt.close(fig)

    # 图 5：误设工作相关阵的代价与功效
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))
    bs = beta_list
    # 功效 = 斜率估计落在 0 的 95% 稳健置信区间之外（真 β>0）
    for m, color, lab in [("indep", GREEN, "工作独立"), ("exch", ORANGE, "工作可交换"),
                          ("ar1", RED, "工作 AR(1)")]:
        axes[0].plot(bs, [r[m]["power"] for r in power_scan], "o-", color=color, label=lab)
    axes[0].axhline(0.05, color="k", ls=":", lw=1.2)
    axes[0].set_xlabel("真实斜率 β")
    axes[0].set_ylabel("拒绝 H0: β=0 的比例")
    axes[0].set_title("真 AR(1)：正确工作相关阵换到更高功效")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.2)
    for j, (m, color, lab) in enumerate([("indep", GREEN, "工作独立"),
                                         ("exch", ORANGE, "工作可交换"),
                                         ("ar1", RED, "工作 AR(1)")]):
        vals_ = [np.log(r[m]["eff_vs_ols"]) for r in power_scan]
        axes[1].plot(bs, vals_, "o-", color=color, label=lab)
    axes[1].axhline(0, color="k", ls=":", lw=1.2)
    axes[1].set_xlabel("真实斜率 β")
    axes[1].set_ylabel("log(相对 OLS 方差效率)")
    axes[1].set_title("效率增益不随信号强度消失")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_power_misspecification.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
```

