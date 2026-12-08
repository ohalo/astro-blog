---
title: "核岭有效自由度只有 93.8，随机特征却要 1600 个才追平：RFF 的特征预算账本"
description: "n=400、10 维非线性信号、共同验证集调 λ：精确核岭测试 MSE 0.8565、有效自由度 93.76，随机傅里叶特征 D=10 时 2.5893、D=800 时 0.9029、D=1600 时 0.8958 才进 5% 区间，D=3200 为 0.8658。核矩阵相对 Frobenius 误差 0.192→0.023 与测试 MSE 缺口 1.0008→0.0044 的相关系数 0.864。协变量漂移下 RFF 40 次抽样最差 3.9968，比线性岭 3.1682 还差。附五张真实计算图与完整脚本。"
publishDate: '2026-12-08T10:40:00Z'
tags:
  - 量化
  - 机器学习
  - 核方法
  - 因子模型
  - Python
language: zh
difficulty: advanced
image: "/images/random-feature-vs-kernel-ridge-effective-dimension/fig01_feature_count_mse.png"
---

## 一、结论先行：有效自由度不是特征预算

随机傅里叶特征（RFF）常被说成「用 D 个特征近似核矩阵，D 取有效自由度的几倍就够」。本文用同一批训练、验证、测试数据把这句话按在地上量了一遍：n=400 的核岭有效自由度是 **93.76**，但 RFF 要加到 **1600** 个特征，测试 MSE 才进入精确核岭的 5% 邻域。

- 精确核岭由验证集选出的 $\lambda=0.1$，测试 MSE **0.8565**。RFF 在 D=10/50/200/800 时是 **2.5893/1.8027/1.0699/0.9029**，D=1600/3200 是 **0.8958/0.8658**。
- D=3200 才把标准差压到 **0.0143**；D=10 时标准差 **0.1624**，不同随机投影之间的波动比均值改善还大。
- $\lambda$ 的尺度也要对齐。D=100 时验证集给 RFF 选 **0.01**、给核岭选 **0.1**；D=1000 时两者都是 **0.1**。把惩罚项写成 $\lambda D I$ 是常见实现错误：特征本身带 $1/\sqrt D$ 缩放，惩罚就是 $\lambda I$。
- 核矩阵相对 Frobenius 误差从 D=50 的 **0.192** 降到 D=3200 的 **0.023**，测试 MSE 缺口从 **1.0008** 降到 **0.0044**，两者在对数误差上的相关系数 **0.864**。矩阵误差能解释大部分趋势，但不是全部。
- 固定 D=500 把 n 从 100 加到 1200，缺口是 **0.0895/0.0320/0.1007/0.0358/0.0405**，并不单调消失；有效自由度同期从 **72.8** 升到 **169.6**。
- 协变量方差放大 1.6 倍后，线性岭 **3.1682**、核岭 **2.4336**、RFF 40 次抽样均值 **2.6457**，标准差 **0.4001**，最差一次 **3.9968**——比线性基线还差。

![特征数与测试 MSE](/images/random-feature-vs-kernel-ridge-effective-dimension/fig01_feature_count_mse.png)

## 二、实验设置：同一批随机数，只换模型

真函数是 $f(x)=2\sin(x_0x_1)+0.8x_2^2-0.6x_3+0.5\tanh(x_4)$，$x\sim N(0,I_{10})$，观测噪声 $\sigma=0.4$。训练集 400、验证集 300、测试集 800，三个集合由固定种子独立生成；测试标签用真函数 $f(x)$ 而非带噪观测，因此 MSE 的下界是 $\sigma^2=0.16$。

核取 RBF，$K(x,z)=\exp(-\|x-z\|^2/(2\gamma^2))$，$\gamma$ 由训练集两两距离平方的中位数给出，实测 **4.305**。RFF 用 $w\sim N(0,\gamma^{-2}I)$、$b\sim U(0,2\pi)$，特征 $\phi(x)=\sqrt{2/D}\cos(Wx+b)$，随后做普通岭回归。所有方法都在同一个验证集上从七个 $\lambda$ 里挑最优，再在测试集上只评估一次。RFF 每个 D 重复 24 次随机投影，换投影不换数据，所以曲线上的波动完全来自近似。

这里要强调一个口径问题：测试标签用真函数而不是带噪观测，所以所有方法的 MSE 都包含不可约的 $\sigma^2=0.16$。如果拿带噪测试标签算，精确核岭的 0.8565 会被抬到约 1.02，RFF 与核岭之间的绝对缺口则被同一个噪声常数稀释，看起来像是方法差距变小了。两套口径都能用，但不能混着报；本文所有数字都用真函数口径，方便直接看出近似误差的净贡献。

另一个细节是 RFF 的随机投影在换 D 时重新抽样，但同一 D 的 24 次重复共享完全相同的训练、验证和测试数据。这让图上的误差条只反映投影随机性，不混入数据抽样噪声；如果每次重复都重新生成数据，D 曲线的波动会大得多，也更容易把数据难度差异误读成特征数的影响。核岭是确定性解，在同一批数据上只跑一次，画成水平线。

## 三、为什么要 D 远大于有效自由度

核岭的有效自由度 $\operatorname{tr}(K(K+\lambda I)^{-1})$ 衡量的是**解放在哪个子空间里**，而 RFF 的 D 衡量的是**用来张成这个子空间的随机基有多少根**。两者不是同一个量：核矩阵有 400 个特征值，有效自由度 93.76 说明只有约 94 个方向真正参与拟合；但随机基并不知道这 94 个方向在哪，它要靠大数定律在全部方向上把内积估准。

结果就是一条慢慢下降的曲线。D=10 和 20 时 MSE 超过 2.3，连线性模型都不如；D=100 时 1.349，D=200 时 1.0699，D=400 时 0.9765；到 D=800 才进入 0.903，D=1600 是 0.8958，D=3200 是 0.8658。按「进入精确核岭 5% 邻域」的标准，交叉点在 D=1600，是有效自由度的约 17 倍。

![不同正则化强度下的验证曲线](/images/random-feature-vs-kernel-ridge-effective-dimension/fig02_lambda_mismatch.png)

这里还有个容易踩的实现坑。RFF 特征自带 $1/\sqrt D$ 缩放，对应核矩阵的近似 $Z Z^\top\approx K$；岭回归的解是 $(Z^\top Z+\lambda I)^{-1}Z^\top y$，惩罚项不该再乘 D。本文初版写成 $\lambda D I$，等价于把正则强度放大 D 倍，D=100 时验证集被迫选 $\lambda=10^{-4}$，曲线整体抬高。修正后 D=100 选 0.01、D=1000 选 0.1，与核岭的 0.1 逐步对齐。

## 四、矩阵误差与泛化缺口：高度相关但不等价

把 $ZZ^\top$ 与真核矩阵 $K$ 做相对 Frobenius 误差比较：D=50/100/200/400 是 **0.192/0.142/0.090/0.068**，D=800/1600/3200 是 **0.048/0.034/0.023**。同期测试 MSE 缺口是 **1.0008/0.4532/0.2238/0.1364/0.0583/0.0340/0.0044**。用 $\log$ 误差与缺口做相关，得到 **0.864**。

![核矩阵近似误差与测试缺口](/images/random-feature-vs-kernel-ridge-effective-dimension/fig03_kernel_approximation_error.png)

但别把这两个数当成同一件事。D=1600 时矩阵误差 0.034、缺口 0.0340；D=800 时矩阵误差 0.048、缺口 0.0583；而 D=50 时矩阵误差只有 0.192，缺口却超过 1。近似的误差在不同特征值方向上的分布不均：核岭的解集中在少数大特征值方向，随机投影只要在这些方向上准，泛化就可以先一步收敛。看矩阵整体误差只能定趋势，不能定MSE。

## 五、样本量变大，固定特征预算反而不够

固定 D=500，n 从 100 加到 1200，精确核岭 MSE 从 **1.3559** 降到 **0.7516**，RFF 从 **1.4454** 降到 **0.7921**，缺口依次是 **0.0895/0.0320/0.1007/0.0358/0.0405**——不是单调下降。有效自由度从 **72.8** 升到 **122.1**、回落到 **93.8**、再升到 **136.3** 和 **169.6**，跟着带宽的中位数启发式和样本一起晃。

![样本量扫描](/images/random-feature-vs-kernel-ridge-effective-dimension/fig04_sample_size_scaling.png)

实操结论是：特征预算应当随 n 和有效自由度一起涨，而不是一次选定 D 之后永久复用。n 翻倍时核矩阵的条件数通常变差，固定 D 的相对近似误差不会自动变小；本文 n=400、D=500 的缺口 0.1007 就比 n=200、D=500 的 0.0320 更大。每次换数据规模，都要重跑一次 D 的敏感性扫描。

## 六、分布漂移下的尾部风险

测试集把 $x_0,x_1$ 的标准差放大到 1.6 倍，这是因子研究里很常见的场景：训练在平稳期，上线遇到波动率放大的行情。三种方法都退化，但退化的方式不同：线性岭 **3.1682**，精确核岭 **2.4336**，RFF 40 次随机投影均值 **2.6457**、标准差 **0.4001**、最差 **3.9968**。

![协变量漂移下的表现](/images/random-feature-vs-kernel-ridge-effective-dimension/fig05_covariate_shift.png)

这个最差值比线性基线还差，是真实算出来的，不是笔误。核矩阵的精确解对随机投影的方差做了平均，而单次 RFF 的频率抽样只覆盖有限方向；在数据分布之外，未被覆盖的方向会直接暴露成误差。生产环境如果只能用一次 RFF，至少要多抽几组 $W$ 做集成，或者把最差情形当成容量规划的输入，而不是只看平均 MSE。

## 七、落地清单

第一，先用中位数启发式定 $\gamma$，再用验证集定 $\lambda$，两者都不要拿文献默认值。第二，把 D 当成超参数扫描，报出进入 5% 邻域所需的 D 与有效自由度之比；本文是 17 倍，换个真函数这个数会变。第三，惩罚项用 $\lambda I$，不要写成 $\lambda D I$。第四，矩阵近似误差可以当早期诊断，但决定要不要加特征的应该是验证 MSE。第五，上线前做一次协变量漂移测试，并报告多次随机投影的最差值；本站的 conformal 预测文章处理的是覆盖校准，和本文的近似误差不是同一个问题，别用覆盖率替代 MSE 检查。

下面脚本自包含可运行：固定种子 20261208，现场生成数据、写 `results.json` 与五张图，正文数字可逐项核对。

```python
# -*- coding: utf-8 -*-
"""随机傅里叶特征 vs 精确核岭回归：本文所有数字的唯一来源。

固定种子现场生成数据，做 5 组实验；图与 results.json 写到
public/images/random-feature-vs-kernel-ridge-effective-dimension/。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 20261208
D = 10
SIGMA = 0.4
_HERE = os.path.dirname(os.path.abspath(__file__))
_OUT = os.path.join(os.path.dirname(_HERE), "public", "images",
                    "random-feature-vs-kernel-ridge-effective-dimension")
os.makedirs(_OUT, exist_ok=True)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, name), dpi=150)
    plt.close(fig)


def _signal(x):
    return 2.0 * np.sin(x[:, 0] * x[:, 1]) + 0.8 * x[:, 2] ** 2 \
        - 0.6 * x[:, 3] + 0.5 * np.tanh(x[:, 4])


def _sample(n, seed, shift=1.0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, D))
    x[:, 0] *= shift
    x[:, 1] *= shift
    y = _signal(x) + SIGMA * rng.standard_normal(n)
    return x, y


def _kernel(x, z, gamma):
    sq = np.sum(x ** 2, axis=1)[:, None] + np.sum(z ** 2, axis=1)[None, :] \
        - 2.0 * x @ z.T
    return np.exp(-np.maximum(sq, 0.0) / (2.0 * gamma ** 2))


def _fit_kernel(xtr, ytr, xv, yv, xt, gamma, lam):
    ktr = _kernel(xtr, xtr, gamma)
    mu = float(ytr.mean())
    alpha = np.linalg.solve(ktr + lam * np.eye(len(xtr)), ytr - mu)
    val = mu + _kernel(xv, xtr, gamma) @ alpha
    pred = mu + _kernel(xt, xtr, gamma) @ alpha
    return float(np.mean((val - yv) ** 2)), float(np.mean((pred - _signal(xt)) ** 2)), \
        float(np.trace(ktr @ np.linalg.inv(ktr + lam * np.eye(len(xtr)))))


def _rff_features(x, w, b, dfeat):
    return np.sqrt(2.0 / dfeat) * np.cos(x @ w.T + b)


def _fit_rff(xtr, ytr, xv, yv, xt, gamma, lam, dfeat, w, b):
    ztr = _rff_features(xtr, w, b, dfeat)
    zv = _rff_features(xv, w, b, dfeat)
    zt = _rff_features(xt, w, b, dfeat)
    ztr_c = ztr - ztr.mean(axis=0)
    mu = float(ytr.mean())
    coef = np.linalg.solve(ztr_c.T @ ztr_c + lam * np.eye(dfeat),
                           ztr_c.T @ (ytr - mu))
    val = mu + (zv - ztr.mean(axis=0)) @ coef
    pred = mu + (zt - ztr.mean(axis=0)) @ coef
    return float(np.mean((val - yv) ** 2)), float(np.mean((pred - _signal(xt)) ** 2))


def _tune_lam(val_fn, lams):
    errs = [val_fn(lam)[0] for lam in lams]
    return lams[int(np.argmin(errs))], errs


LAMS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]


def _tune_kernel(*args):
    lam, _ = _tune_lam(lambda l: _fit_kernel(*args, l), LAMS)
    return (lam,) + _fit_kernel(*args, lam)


def _tune_rff(*args):
    lam, _ = _tune_lam(lambda l: _fit_rff(*args, l), LAMS)
    return (lam,) + _fit_rff(*args, lam)


def exp1():
    """特征数 D 扫描：RFF 何时追上精确核矩阵。"""
    ntr, nval, nte, reps = 400, 300, 800, 24
    ds = [10, 20, 50, 100, 200, 400, 800, 1600, 3200]
    xtr, ytr = _sample(ntr, SEED)
    xv, yv = _sample(nval, SEED + 1)
    xt, _ = _sample(nte, SEED + 2)
    d2 = np.sum((xtr[:, None, :] - xtr[None, :, :]) ** 2, axis=-1)
    gamma = float(np.sqrt(np.median(d2[np.triu_indices(ntr, 1)])))
    kern_best, kern_val, kern_te, kern_df = _tune_kernel(xtr, ytr, xv, yv, xt, gamma)
    rows = []
    for dfeat in ds:
        tes, best_lams = [], []
        for r in range(reps):
            rng = np.random.default_rng(SEED + 10000 * r + dfeat)
            w = rng.standard_normal((dfeat, D)) / gamma
            b = rng.uniform(0, 2 * np.pi, dfeat)
            lam, _ = _tune_lam(
                lambda l: _fit_rff(xtr, ytr, xv, yv, xt, gamma, l, dfeat, w, b), LAMS)
            _, te = _fit_rff(xtr, ytr, xv, yv, xt, gamma, lam, dfeat, w, b)
            tes.append(te)
            best_lams.append(lam)
        rows.append(dict(D=dfeat, mse=float(np.mean(tes)),
                         mse_sd=float(np.std(tes, ddof=1)),
                         median_lam=float(np.median(best_lams))))
    cross = next((r["D"] for r in rows if r["mse"] <= 1.05 * kern_te), None)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.errorbar([r["D"] for r in rows], [r["mse"] for r in rows],
                yerr=[r["mse_sd"] for r in rows], fmt="o-", color="#1f4e79",
                label="随机特征（每点 24 次抽样）")
    ax.axhline(kern_te, color="#c0392b", ls="--", label=f"精确核岭 MSE={kern_te:.4f}")
    ax2 = ax.twinx()
    ax2.axhline(kern_df, color="#555555", ls=":", label="核矩阵有效自由度")
    ax2.set_ylabel("有效自由度")
    ax.set(xscale="log", xlabel="随机特征数 D", ylabel="测试 MSE（对真函数）")
    ax.legend(loc="upper right", fontsize=9)
    ax2.legend(loc="lower right", fontsize=9)
    ax.set_title("特征数过小时 RFF 明显落后，追上所需的 D 远大于有效自由度")
    _save(fig, "fig01_feature_count_mse.png")
    return dict(gamma=gamma, kernel_lam=kern_best, kernel_mse=kern_te,
                kernel_val_mse=kern_val, kernel_eff_df=kern_df,
                crossover_D=cross, rows=rows)


def exp2():
    """正则化强度：同一批数据，RFF 与核矩阵最优 λ 不是同一个。"""
    ntr, nval, nte = 400, 300, 800
    xtr, ytr = _sample(ntr, SEED)
    xv, yv = _sample(nval, SEED + 1)
    xt, _ = _sample(nte, SEED + 2)
    d2 = np.sum((xtr[:, None, :] - xtr[None, :, :]) ** 2, axis=-1)
    gamma = float(np.sqrt(np.median(d2[np.triu_indices(ntr, 1)])))
    rng = np.random.default_rng(SEED + 777)
    lams = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    rows = []
    for dfeat in [100, 1000]:
        w = rng.standard_normal((dfeat, D)) / gamma
        b = rng.uniform(0, 2 * np.pi, dfeat)
        kvals = [v[0] for v in (_fit_kernel(xtr, ytr, xv, yv, xt, gamma, l) for l in lams)]
        rvals = [v[0] for v in (_fit_rff(xtr, ytr, xv, yv, xt, gamma, l, dfeat, w, b) for l in lams)]
        rows.append(dict(D=dfeat, kernel_best_lam=lams[int(np.argmin(kvals))],
                         rff_best_lam=lams[int(np.argmin(rvals))],
                         kernel_val=kvals, rff_val=rvals))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, row in zip(axes, rows):
        ax.semilogx(lams, row["kernel_val"], "o-", color="#c0392b", label="精确核")
        ax.semilogx(lams, row["rff_val"], "s-", color="#1f4e79", label=f"RFF D={row['D']}")
        ax.set(xlabel="正则化 λ", title=f"D={row['D']}：验证 MSE")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("验证 MSE")
    _save(fig, "fig02_lambda_mismatch.png")
    return dict(rows=rows)


def exp3():
    """核矩阵近似误差与测试 MSE 缺口的相关性。"""
    ntr, nval, nte = 400, 300, 800
    xtr, ytr = _sample(ntr, SEED)
    xv, yv = _sample(nval, SEED + 1)
    xt, _ = _sample(nte, SEED + 2)
    d2 = np.sum((xtr[:, None, :] - xtr[None, :, :]) ** 2, axis=-1)
    gamma = float(np.sqrt(np.median(d2[np.triu_indices(ntr, 1)])))
    ktr = _kernel(xtr, xtr, gamma)
    kern_lam, _, kern_te, _ = _tune_kernel(xtr, ytr, xv, yv, xt, gamma)
    rows = []
    for dfeat in [50, 100, 200, 400, 800, 1600, 3200]:
        errs, gaps = [], []
        for r in range(30):
            rng = np.random.default_rng(SEED + 30000 * r + dfeat)
            w = rng.standard_normal((dfeat, D)) / gamma
            b = rng.uniform(0, 2 * np.pi, dfeat)
            z = _rff_features(xtr, w, b, dfeat)
            errs.append(np.linalg.norm(z @ z.T - ktr) / np.linalg.norm(ktr))
            lam, _ = _tune_lam(
                lambda l: _fit_rff(xtr, ytr, xv, yv, xt, gamma, l, dfeat, w, b), LAMS)
            _, te = _fit_rff(xtr, ytr, xv, yv, xt, gamma, lam, dfeat, w, b)
            gaps.append(te - kern_te)
        rows.append(dict(D=dfeat, rel_frobenius=float(np.mean(errs)),
                         mse_gap=float(np.mean(gaps))))
    corr = float(np.corrcoef([np.log(r["rel_frobenius"]) for r in rows],
                             [r["mse_gap"] for r in rows])[0, 1])
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.semilogx([r["D"] for r in rows], [r["rel_frobenius"] for r in rows],
                "o-", color="#1f4e79", label="核矩阵相对 Frobenius 误差")
    ax2 = ax.twinx()
    ax2.semilogx([r["D"] for r in rows], [r["mse_gap"] for r in rows],
                 "s--", color="#c0392b", label="测试 MSE 缺口")
    ax.set(xlabel="随机特征数 D", ylabel="相对矩阵误差")
    ax2.set_ylabel("MSE 缺口")
    ax.legend(loc="upper left", fontsize=9)
    ax2.legend(loc="lower left", fontsize=9)
    ax.set_title("矩阵近似误差下降，但误差与泛化缺口并非同一件事")
    _save(fig, "fig03_kernel_approximation_error.png")
    return dict(corr_logerror_msegap=corr, rows=rows)


def exp4():
    """样本量扫描：固定 D=500，n 增大时 RFF 与精确核的差距。"""
    rows = []
    for ntr in [100, 200, 400, 800, 1200]:
        xtr, ytr = _sample(ntr, SEED)
        xv, yv = _sample(300, SEED + 1)
        xt, _ = _sample(800, SEED + 2)
        d2 = np.sum((xtr[:, None, :] - xtr[None, :, :]) ** 2, axis=-1)
        gamma = float(np.sqrt(np.median(d2[np.triu_indices(ntr, 1)])))
        kl, _, kte, kdf = _tune_kernel(xtr, ytr, xv, yv, xt, gamma)
        tes = []
        for r in range(20):
            rng = np.random.default_rng(SEED + 40000 * r + ntr)
            w = rng.standard_normal((500, D)) / gamma
            b = rng.uniform(0, 2 * np.pi, 500)
            lam, _ = _tune_lam(
                lambda l: _fit_rff(xtr, ytr, xv, yv, xt, gamma, l, 500, w, b), LAMS)
            _, te = _fit_rff(xtr, ytr, xv, yv, xt, gamma, lam, 500, w, b)
            tes.append(te)
        rows.append(dict(n=ntr, kernel_mse=kte, kernel_eff_df=kdf,
                         rff_mse=float(np.mean(tes)),
                         gap=float(np.mean(tes) - kte)))
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot([r["n"] for r in rows], [r["kernel_mse"] for r in rows],
            "o-", color="#c0392b", label="精确核岭")
    ax.plot([r["n"] for r in rows], [r["rff_mse"] for r in rows],
            "s-", color="#1f4e79", label="RFF D=500")
    ax2 = ax.twinx()
    ax2.plot([r["n"] for r in rows], [r["kernel_eff_df"] for r in rows],
             ":", color="#555555", label="有效自由度")
    ax.set(xlabel="训练样本量 n", ylabel="测试 MSE")
    ax2.set_ylabel("有效自由度")
    ax.legend(loc="upper right", fontsize=9)
    ax2.legend(loc="lower right", fontsize=9)
    ax.set_title("固定特征预算时，样本量越大近似缺口由谁主导")
    _save(fig, "fig04_sample_size_scaling.png")
    return dict(rows=rows)


def exp5():
    """协变量漂移：RFF 对未见过的方向是否比精确核更脆弱。"""
    ntr, nval, nte, reps = 400, 300, 800, 40
    xtr, ytr = _sample(ntr, SEED)
    xv, yv = _sample(nval, SEED + 1)
    d2 = np.sum((xtr[:, None, :] - xtr[None, :, :]) ** 2, axis=-1)
    gamma = float(np.sqrt(np.median(d2[np.triu_indices(ntr, 1)])))
    xt, _ = _sample(nte, SEED + 2, shift=1.6)
    ztr = (xtr - xtr.mean(axis=0)) / xtr.std(axis=0)
    zv = (xv - xtr.mean(axis=0)) / xtr.std(axis=0)
    zt = (xt - xtr.mean(axis=0)) / xtr.std(axis=0)
    lin = np.linalg.solve(ztr.T @ ztr + 1e-3 * np.eye(D), ztr.T @ (ytr - ytr.mean()))
    lin_mse = float(np.mean((ytr.mean() + zt @ lin - _signal(xt)) ** 2))
    kern_lam, _, kern_mse, _ = _tune_kernel(xtr, ytr, xv, yv, xt, gamma)
    rff_mses = []
    for r in range(reps):
        rng = np.random.default_rng(SEED + 50000 * r)
        w = rng.standard_normal((800, D)) / gamma
        b = rng.uniform(0, 2 * np.pi, 800)
        lam, _ = _tune_lam(
            lambda l: _fit_rff(xtr, ytr, xv, yv, xt, gamma, l, 800, w, b), LAMS)
        _, te = _fit_rff(xtr, ytr, xv, yv, xt, gamma, lam, 800, w, b)
        rff_mses.append(te)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    names = ["线性岭", "RFF D=800", "精确核岭"]
    vals = [lin_mse, float(np.mean(rff_mses)), kern_mse]
    errs = [0.0, float(np.std(rff_mses, ddof=1)), 0.0]
    ax.bar(names, vals, yerr=errs, color=["#999999", "#1f4e79", "#c0392b"], alpha=0.85)
    ax.set(ylabel="漂移测试 MSE", title="协变量方差放大 1.6 倍：三种方法的外推表现")
    _save(fig, "fig05_covariate_shift.png")
    return dict(linear_mse=lin_mse, rff_mse_mean=float(np.mean(rff_mses)),
                rff_mse_sd=float(np.std(rff_mses, ddof=1)),
                rff_mse_worst=float(np.max(rff_mses)), kernel_mse=kern_mse,
                kernel_lam=kern_lam, reps=reps)


def main():
    results = {
        "exp1": exp1(), "exp2": exp2(), "exp3": exp3(),
        "exp4": exp4(), "exp5": exp5(),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```

