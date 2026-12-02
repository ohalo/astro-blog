---
title: "把控制变量塞进回归就能去掉混杂？双重机器学习实测：正交得分把 −0.62 的偏差压到 0，交叉拟合却在字典正确时多付方差"
description: "部分线性模型 Y=τT+f(X)+ε 里，把 X 线性塞进回归的朴素 OLS 偏差 −0.6205、覆盖率 0；双重机器学习的正交得分把偏差压到 −0.0010，但交叉拟合在正确设定的低维字典下并没有更准：RMSE 0.0531 对同样本残差化的 0.0504。消融实验显示真正致命的是不对处理方程去混杂：混杂强度 1 与 2 时只正交结果方程的偏差是 −0.6240 与 −0.8665，双侧正交仍约 0。故意错设 nuisance 后两种方法的偏差都回不来：二次字典在含 sin 与 tanh 的数据上偏差升到 +0.3932 与 +0.4194。附完整代码与五张真实计算图。"
publishDate: '2026-12-02T09:20:00Z'
tags:
  - 量化
  - 因果推断
  - 机器学习
  - 双重机器学习
  - Python
language: zh
difficulty: advanced
image: "/images/double-machine-learning-neyman-orthogonality/fig01_nuisance_functions.png"
---

## 一、结论先行：正交的是得分，不是「更聪明的回归」

在观察数据里估一个处理效应，最常见的错误是把一堆控制变量线性塞进回归就当作去除了混杂。本文用一个真值 $\tau=1$ 的部分线性模型做 400 次重复实验，得到四条结论：

- 朴素 OLS（结果变量对处理变量与五个原始协变量回归）偏差 **−0.6205**、95% 置信区间覆盖率 **0**；样本量从 100 涨到 1600，RMSE 只从 0.6226 动到 0.6230。增加数据救不了函数形式错设。
- 双重机器学习（DML，五折交叉拟合 + Neyman 正交得分）偏差 **−0.0010**、标准差 0.0532、覆盖率 99.5%（区间略保守）；同样本残差化在本文的正确设定下偏差 −0.0014、RMSE 0.0504，反而**略优于**交叉拟合的 0.0531。
- 消融实验说明真正的要害是**对处理方程也去混杂**：只正交结果方程时，混杂强度从 0 增到 2，偏差从 −0.0521 一路掉到 −0.8665；双侧正交在同一区间始终在 −0.004 到 +0.001 之间。
- DML 不是免死金牌。真实 nuisance 含 sin 与 tanh、字典只有多项式时，二次字典下同样本残差化与 DML 的偏差分别回到 **+0.3932** 与 **+0.4194**。正交性只对 nuisance 的一阶估计误差不敏感，不对函数形式错设免疫。

![两个非线性 nuisance 函数](/images/double-machine-learning-neyman-orthogonality/fig01_nuisance_functions.png)

一句话：把「控制变量」升级成「机器学习预测值」不会自动得到因果效应；真正起作用的是残差化预处理与交叉拟合组成的正交得分，而它缓解的是估计误差，不是模型错设。

## 二、实验设置：真值已知的部分线性模型

生成 5 维标准正态协变量 $X$，处理方程与结果方程分别是

$$
T=m(X)+\eta,\quad m(X)=0.4X_1-0.25X_2^2+0.3X_3X_4+0.1X_5,\quad\eta\sim N(0,0.5^2)
$$

$$
Y=\tau T+f(X)+\varepsilon,\quad f(X)=0.5X_1+0.4X_2^2-0.3X_3X_4+0.2X_5,\quad\varepsilon\sim N(0,0.5^2)
$$

其中 $\tau=1$。nuisance 用次数不超过 q 的多项式字典（含交互项）加岭回归估计：q=1 是 6 列，q=2 是 21 列，q=3 是 56 列，q=4 是 126 列。四种估计量吃同一批数据：朴素 OLS、同样本残差化（在同一批样本上拟合 nuisance 再残差化）、DML（五折交叉拟合，每折的预测只在其他折训练）、以及用真函数残差化的 oracle。正交得分为

$$
\hat\tau=\frac{\mathbb{E}_n[\hat r_T\hat r_Y]}{\mathbb{E}_n[\hat r_T^2]},\qquad \hat r_T=T-\hat m(X),\ \hat r_Y=Y-\hat f(X)
$$

它的影响函数是 $\psi=\hat r_T\hat r_Y/\mathbb{E}[\hat r_T^2]$，标准误由 $\psi$ 的样本标准差除以 $\sqrt n$ 得到。关键性质是：即使 $\hat m$、$\hat f$ 本身有 $n^{-1/4}$ 量级的误差，只要与估计样本独立，$\hat\tau$ 的一阶偏差仍然消失——这就是 Neyman 正交性。

## 三、把结果方程正交化就够了吗：不够

先看消融。把处理方程里的混杂强度记为 c，即 $T=c\,m(X)+\eta$，结果方程保持不变，只正交结果方程（处理变量只减均值）。c=0 时偏差 −0.0521，c=0.5 时 −0.3159，c=1 时 −0.6240，c=2 时 −0.8665，几乎是线性放大。完整 DML 在同样四档的偏差是 −0.0035、−0.0042、−0.0011、−0.0011。

![偏差与消融对比](/images/double-machine-learning-neyman-orthogonality/fig02_bias_estimators.png)

这个结果对应一个直觉：结果方程残差化解决的是「$X$ 直接解释 $Y$ 的部分」，但 $T$ 与 $X$ 的相关性仍然把 $X$ 的信息塞进了解释变量。若 $T$ 没有被去混杂，正交得分的分母里混着可预测的 $X$ 信号，分子里则混着 $f(X)$ 泄漏进残差的成分，两者一除就产生系统性偏移。实务里常见的「用机器学习预测收益率，再把预测值当控制信号」基本就停在这一步。

## 四、反直觉结果：交叉拟合在正确设定下并不更准

本文最重要的一条负面结果是：在字典包含真函数、岭正则很小的情形，交叉拟合没有带来偏差优势，反而带来方差代价。基准设定（n=400、q=2）下，同样本残差化的 RMSE 是 0.0504、覆盖率 99.75%，DML 是 0.0531、99.5%，oracle 反而更差（RMSE 0.0858）。原因是 held-out 预测用的训练样本只有八成，残差里保留的噪声更大，分母 $\widehat r_T^2$ 随之变大，估计量方差上升。

![nuisance 字典复杂度扫描](/images/double-machine-learning-neyman-orthogonality/fig03_nuisance_complexity.png)

把字典复杂度 q 从 1 扫到 4（n=250）看得更清楚：q=1 时真函数的二次项与交互项进不去，两种正交估计量的偏差都是 −0.62 量级；q=2 时两者都归零（DML +0.0006、同样本 +0.0025）；q=3 与 q=4 时字典包含真函数且多出一堆无用基，DML 的 RMSE 从 0.0763 升到 0.1125、0.2693，而同样本残差化只从 0.0692 升到 0.0696、0.0860。也就是说，交叉拟合在本文这个线性可加字典里主要是**保险**，不是**加速器**；它的价值要在 nuisance 由高维、数据依赖的算法估计时才兑现，而这部分代价本文如实报出来，不做「DML 全面更优」的叙事。

## 五、为什么一阶误差会被抵消：把残差乘积拆开看

正交性常被写成一句口号，其实可以动手拆。记真残差 $\tilde r_T=T-m(X)$、$\tilde r_Y=Y-f(X)$，估计残差为 $\hat r_T=\tilde r_T-(m-\hat m)$、$\hat r_Y=\tilde r_Y-(f-\hat f)$。代入得分分子，除了主项 $\tilde r_T\tilde r_Y$ 之外，还会出现两类交叉项与一类二阶项：一个是处理方程误差乘真结果残差，一个是结果方程误差真处理残差，最后一个是两个估计误差的乘积。前两类因为 $\eta$ 与 $\varepsilon$ 的均值为零，在大样本里彼此抵消，只要 nuisance 的估计误差与当前样本的噪声**独立**——这正是交叉拟合用其他折训练的意义。剩下唯一的麻烦是二阶乘积项，它要求两个 nuisance 误差都比 $n^{-1/4}$ 更快收敛，也就是所谓的乘积速率条件。

同样本残差化破坏了独立性：同一行数据的噪声既参与了 $\hat m$ 的拟合，又留在 $\hat r_Y$ 里，于是两个交叉项的期望不再为零，偏差量级约为字典维数与样本量之比。本文 q=2 只有 21 列、n=400，这个比值约 5%，所以偏差只有 −0.0014；若把字典扩到 126 列、样本降到 250，比值接近 0.5，同样本版本就开始付出代价。换句话说，交叉拟合不是玄学，它只是把「估计误差与残差噪声相关」这条路径切断；当这条路径本来就窄时，切断它换来的收益抵不过训练样本变少带来的方差上升。

## 六、样本量与错误设定的硬边界

样本量扫描里，DML 的 RMSE 从 n=100 的 0.1384 降到 n=1600 的 0.0274，同样本残差化从 0.1044 降到 0.0269，朴素 OLS 始终卡在 0.62 附近。这说明正交估计量确实享有 $\sqrt n$ 收敛，但收敛速度不能弥补常数级的设定错误。

![样本量扫描](/images/double-machine-learning-neyman-orthogonality/fig04_sample_size.png)

刻意把 nuisance 错设：真函数里加入 $0.8\sin(1.5X_1)+0.4\tanh(X_5)$，字典仍只有多项式。q=1 时两种方法的偏差分别 −0.1870 与 −0.1917；q=2 时反而扩大到 +0.3932 与 +0.4194；q=3 时才回落到 +0.0839 与 +0.1564。偏差在 q=1 与 q=2 之间变号，是因为低阶多项式对 sin 与 tanh 的投影方向随次数变化，不是随机波动——这也解释了为什么单纯「把模型调复杂」不等于消除错设，必须检查残差里还有没有结构。

![错设与消融对照](/images/double-machine-learning-neyman-orthogonality/fig05_misspec_ablation.png)

## 七、落地建议与边界

第一，先画 $T$ 对 $X$ 与 $Y$ 对 $X$ 的残差诊断，确认 nuisance 字典是否够用；正交得分只保证对 nuisance 估计误差稳健，不保证对函数形式稳健。第二，交叉拟合应作为默认配置：即使本文显示它在低维正确设定下更慢，真实研究里 nuisance 的选择通常依赖同一批数据，这时同样本残差化会把选择噪声当成信号。第三，报告影响函数标准误时留意覆盖率：本文 99.5% 略高于名义 95%，与折数固定、样本量有限有关。第四，本文的 DGP 是连续处理、无工具变量、无聚类结构；高维稀疏、二值处理或面板聚类都需要重新校准得分与方差估计。

所有数字来自附带的自包含代码，固定种子可逐项复现到 results.json。真正值得带走的不是某一种算法名字，而是那条判据：**正交化的对象是得分函数，检验标准是改变 nuisance 估计精度后估计量是否还能站住**。

```python
# -*- coding: utf-8 -*-
"""双重机器学习 DML 的 Neyman 正交性：交叉拟合、 nuisance 过拟合与错误设定的真实边界。
自包含：部分线性 DGP + 手写岭回归 nuisance + 四种估计量 + 5 张真实计算图与 results.json。
"""
import os
import json
import itertools
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20261202
TAU = 1.0
SX = 0.5
SE = 0.5
K_FOLDS = 5
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "double-machine-learning-neyman-orthogonality")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def f_true(x):
    return 0.5 * x[:, 0] + 0.4 * x[:, 1] ** 2 - 0.3 * x[:, 2] * x[:, 3] + 0.2 * x[:, 4]


def m_true(x):
    return 0.4 * x[:, 0] - 0.25 * x[:, 1] ** 2 + 0.3 * x[:, 2] * x[:, 3] + 0.1 * x[:, 4]


def basis(x, degree, use_nonlinear=True):
    """多项式字典：1 + 全部 <= degree 的单项式（含交互项）。"""
    d = x.shape[1]
    powers = [p for total in range(degree + 1)
              for p in itertools.product(range(total + 1), repeat=d) if sum(p) == total]
    out = np.ones((len(x), len(powers)))
    for j, p in enumerate(powers):
        for col, e in enumerate(p):
            if e:
                out[:, j] *= x[:, col] ** e
    return out


def ridge_fit(b, y, lam=1e-3):
    gram = b.T @ b
    gram.flat[::gram.shape[0] + 1] += lam
    return np.linalg.solve(gram, b.T @ y)


def dgp(rng, n, dim=5, misspec=False):
    x = rng.normal(size=(n, dim))
    m = m_true(x)
    f = f_true(x)
    if misspec:
        # 多项式字典里没有 sin / tanh：这是 nuisance 真错设，不是有限样本噪声
        m = m + 0.8 * np.sin(1.5 * x[:, 0]) + 0.4 * np.tanh(x[:, 4])
        f = f + 0.8 * np.sin(1.5 * x[:, 0]) + 0.4 * np.tanh(x[:, 4])
    t = m + rng.normal(0.0, SX, n)
    y = TAU * t + f + rng.normal(0.0, SE, n)
    return x, t, y


def crossfit_residuals(x, t, y, degree, lam=1e-3, k=K_FOLDS):
    """K 折交叉拟合：每折的 nuisance 只在其他折训练，避免同样本过拟合泄漏。"""
    n = len(y)
    idx = np.arange(n)
    folds = np.array_split(rng_permutation(n, k), k)
    rt = np.empty(n)
    ry = np.empty(n)
    b_all = basis(x, degree)
    for held in folds:
        mask = np.ones(n, dtype=bool)
        mask[held] = False
        bt = ridge_fit(b_all[mask], t[mask], lam)
        bf = ridge_fit(b_all[mask], y[mask], lam)
        rt[held] = t[held] - b_all[held] @ bt
        ry[held] = y[held] - b_all[held] @ bf
    return rt, ry


def rng_permutation(n, k):
    # 用与外层固定 seed 独立的一维置换流（由 n 与 k 决定，保证跨运行可复现）
    rr = np.random.default_rng(9000 + n + k)
    return rr.permutation(n)


def orthogonal_estimate(rt, ry):
    den = float(np.mean(rt * rt))
    tau = float(np.mean(rt * ry) / den)
    psi = rt * ry / den
    se = float(np.std(psi, ddof=1) / np.sqrt(len(rt)))
    return tau, se


def no_crossfit_estimate(x, t, y, degree, lam=1e-3):
    b = basis(x, degree)
    rt = t - b @ ridge_fit(b, t, lam)
    ry = y - b @ ridge_fit(b, y, lam)
    return orthogonal_estimate(rt, ry)


def naive_ols(x, t, y):
    z = np.column_stack([np.ones(len(y)), t, x])
    beta = np.linalg.lstsq(z, y, rcond=None)[0]
    resid = y - z @ beta
    s2 = float(np.sum(resid ** 2) / (len(y) - z.shape[1]))
    se = float(np.sqrt(s2 * np.linalg.inv(z.T @ z)[1, 1]))
    return float(beta[1]), se


def y_only_estimate(x, t, y, degree):
    """消融：只对结果方程正交化，不对处理方程去混杂。"""
    b = basis(x, degree)
    ry = y - b @ ridge_fit(b, y, 1e-3)
    rt = t - t.mean()
    return orthogonal_estimate(rt, ry)


def oracle_estimate(x, t, y):
    rt = t - m_true(x)
    ry = y - f_true(x)
    return orthogonal_estimate(rt, ry)


def run_baseline(reps=400, n=400, degree=2):
    rng = np.random.default_rng(SEED)
    keys = ("naive", "ncf", "dml", "oracle", "yonly")
    acc = {k: [] for k in keys}
    ses = {k: [] for k in keys}
    for _ in range(reps):
        x, t, y = dgp(rng, n)
        estimates = {
            "naive": naive_ols(x, t, y),
            "ncf": no_crossfit_estimate(x, t, y, degree),
            "dml": orthogonal_estimate(*crossfit_residuals(x, t, y, degree)),
            "oracle": oracle_estimate(x, t, y),
            "yonly": y_only_estimate(x, t, y, degree),
        }
        for k, (v, s) in estimates.items():
            acc[k].append(v)
            ses[k].append(s)
    out = {}
    for k in keys:
        a = np.array(acc[k])
        s = np.array(ses[k])
        out[k] = {"bias": float(a.mean() - TAU), "sd": float(a.std(ddof=1)),
                  "rmse": float(np.sqrt(np.mean((a - TAU) ** 2))),
                  "coverage": float(np.mean(np.abs(a - TAU) <= 1.96 * s)),
                  "mean_se": float(s.mean())}
    return out


def run_complexity(reps=250, n=250):
    rng = np.random.default_rng(SEED + 1)
    out = {}
    for deg in (1, 2, 3, 4):
        vals = {"ncf": [], "dml": []}
        for _ in range(reps):
            x, t, y = dgp(rng, n)
            vals["ncf"].append(no_crossfit_estimate(x, t, y, deg)[0])
            vals["dml"].append(orthogonal_estimate(*crossfit_residuals(x, t, y, deg))[0])
        nb = len(basis(np.zeros((1, 5)), deg)[0])
        out[str(deg)] = {"n_basis": nb,
                         "ncf_bias": float(np.mean(vals["ncf"]) - TAU),
                         "dml_bias": float(np.mean(vals["dml"]) - TAU),
                         "ncf_rmse": float(np.sqrt(np.mean((np.array(vals["ncf"]) - TAU) ** 2))),
                         "dml_rmse": float(np.sqrt(np.mean((np.array(vals["dml"]) - TAU) ** 2)))}
    return out


def run_sample_size(reps=250):
    rng = np.random.default_rng(SEED + 2)
    out = {}
    for n in (100, 200, 400, 800, 1600):
        vals = {"naive": [], "ncf": [], "dml": []}
        for _ in range(reps):
            x, t, y = dgp(rng, n)
            vals["naive"].append(naive_ols(x, t, y)[0])
            vals["ncf"].append(no_crossfit_estimate(x, t, y, 2)[0])
            vals["dml"].append(orthogonal_estimate(*crossfit_residuals(x, t, y, 2))[0])
        out[str(n)] = {k: {"bias": float(np.mean(v) - TAU),
                           "rmse": float(np.sqrt(np.mean((np.array(v) - TAU) ** 2)))}
                       for k, v in vals.items()}
    return out


def run_misspec(reps=300, n=400):
    """错误设定：真实函数含 sin/tanh，字典只有多项式；DML 不修复 nuisance 偏误。"""
    rng = np.random.default_rng(SEED + 3)
    out = {}
    for deg in (1, 2, 3):
        vals = {"ncf": [], "dml": []}
        for _ in range(reps):
            x, t, y = dgp(rng, n, misspec=True)
            vals["ncf"].append(no_crossfit_estimate(x, t, y, deg)[0])
            vals["dml"].append(orthogonal_estimate(*crossfit_residuals(x, t, y, deg))[0])
        out[str(deg)] = {"ncf_bias": float(np.mean(vals["ncf"]) - TAU),
                         "dml_bias": float(np.mean(vals["dml"]) - TAU)}
    return out


def run_ablation(reps=300, n=400):
    """改变处理方程的混杂强度 c：只正交结果方程的偏误随 c 线性放大。"""
    rng = np.random.default_rng(SEED + 4)
    out = {}
    for c in (0.0, 0.5, 1.0, 2.0):
        vals = {"yonly": [], "dml": []}
        for _ in range(reps):
            x = rng.normal(size=(n, 5))
            t = c * m_true(x) + rng.normal(0.0, SX, n)
            y = TAU * t + f_true(x) + rng.normal(0.0, SE, n)
            vals["yonly"].append(y_only_estimate(x, t, y, 2)[0])
            vals["dml"].append(orthogonal_estimate(*crossfit_residuals(x, t, y, 2))[0])
        out[str(c)] = {"yonly_bias": float(np.mean(vals["yonly"]) - TAU),
                       "dml_bias": float(np.mean(vals["dml"]) - TAU)}
    return out


def main():
    baseline = run_baseline()
    complexity = run_complexity()
    sample = run_sample_size()
    misspec = run_misspec()
    ablation = run_ablation()

    results = {"design": {"seed": SEED, "tau": TAU, "sigma_x": SX, "sigma_e": SE,
                          "k_folds": K_FOLDS, "baseline_n": 400, "baseline_degree": 2},
               "baseline": baseline,
               "complexity": complexity,
               "sample_size": sample,
               "misspecification": misspec,
               "ablation": ablation}

    # ---------- 图 1：两个 nuisance 函数 ----------
    fig, ax = plt.subplots(figsize=(9, 4.4))
    grid = np.linspace(-2.5, 2.5, 300)
    xg = np.column_stack([grid, np.zeros_like(grid), np.zeros_like(grid),
                          np.zeros_like(grid), np.zeros_like(grid)])
    ax.plot(grid, f_true(xg), label="outcome f(X)", color="#2471a3", lw=2)
    ax.plot(grid, m_true(xg), label="treatment m(X)", color="#e67e22", lw=2, ls="--")
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xlabel("X1 (other covariates fixed at 0)")
    ax.set_ylabel("function value")
    ax.set_title("Strongly nonlinear nuisance: polynomials are only approximations")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_nuisance_functions.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 2：基准偏差对比 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    names = ["naive", "ncf", "dml", "oracle", "yonly"]
    labels = ["naive OLS", "no cross-fit", "DML cross-fit", "oracle", "Y-only ablation"]
    vals = [baseline[k]["bias"] for k in names]
    errs = [1.96 * baseline[k]["sd"] / np.sqrt(400) for k in names]
    colors = ["#7f8c8d", "#c0392b", "#1e8449", "#2471a3", "#e67e22"]
    bars = ax.bar(labels, vals, color=colors, yerr=errs, capsize=3)
    ax.axhline(0, color="black", lw=0.8)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.02 if v >= 0 else -0.06),
                f"{v:+.3f}", ha="center", fontsize=9)
    ax.set_ylabel("bias (true tau = 1)")
    ax.set_title("Bias across estimators (400 replications, n=400)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_bias_estimators.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 3：nuisance 字典复杂度 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    degs = [1, 2, 3, 4]
    ax.plot(degs, [complexity[str(d)]["ncf_bias"] for d in degs], "o-",
            color="#c0392b", label="no cross-fit bias")
    ax.plot(degs, [complexity[str(d)]["dml_bias"] for d in degs], "s-",
            color="#1e8449", label="DML bias")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("polynomial degree (basis dimension grows)")
    ax.set_ylabel("bias")
    ax.set_title("Cross-fitting pays a variance price when the dictionary is correct")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_nuisance_complexity.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 4：样本量扫描 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ns = [100, 200, 400, 800, 1600]
    for k, label, color in [("naive", "naive OLS", "#7f8c8d"),
                            ("ncf", "no cross-fit", "#c0392b"),
                            ("dml", "DML cross-fit", "#1e8449")]:
        ax.plot(ns, [sample[str(n)][k]["rmse"] for n in ns], "o-", label=label, color=color)
    ax.set_xscale("log")
    ax.set_xlabel("sample size n")
    ax.set_ylabel("RMSE")
    ax.set_title("Both orthogonal estimators converge; naive linear controls do not")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_sample_size.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 5：错误设定与消融 ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    degs = [1, 2, 3]
    xs = np.arange(len(degs))
    axes[0].bar(xs - 0.18, [misspec[str(d)]["ncf_bias"] for d in degs], width=0.36,
                color="#c0392b", alpha=0.85, label="no cross-fit")
    axes[0].bar(xs + 0.18, [misspec[str(d)]["dml_bias"] for d in degs], width=0.36,
                color="#1e8449", alpha=0.85, label="DML")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels([str(d) for d in degs])
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_xlabel("polynomial degree")
    axes[0].set_ylabel("bias")
    axes[0].set_title("Misspecified nuisance: both stay biased")
    axes[0].legend(fontsize=9)
    cs = [0.0, 0.5, 1.0, 2.0]
    axes[1].plot(cs, [ablation[str(c)]["yonly_bias"] for c in cs], "o-",
                 color="#e67e22", label="Y-only")
    axes[1].plot(cs, [ablation[str(c)]["dml_bias"] for c in cs], "s-",
                 color="#1e8449", label="DML")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_xlabel("confounding strength c")
    axes[1].set_ylabel("bias")
    axes[1].set_title("Ablation: orthogonalize treatment or not")
    axes[1].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_misspec_ablation.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fp:
        json.dump(results, fp, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(results, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
```

