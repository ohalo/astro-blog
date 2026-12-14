---
title: "Spike-and-slab 贝叶斯因子筛选：干净信号上入选概率接近 1、误报为零，但两个高度相关的孪生因子会把功劳判给噪声那个"
description: "240 样本 / 40 候选因子 / 6 个真信号的受控实验：离散包含指示变量的 Gibbs 采样把最弱真信号的后验包含概率顶到 0.966，最强噪声因子只有 0.090，0.5 阈值下真阳 100%、假阳 0%；样本外 R^2 0.7155 高于 LASSO 0.6978、岭回归 0.6894，接近 Oracle 0.7222。先验包含概率从 0.01 抬到 0.03 时最弱真信号概率从 0 跳到 0.667，抬到 0.5 时最强噪声升到 0.384。把一个真因子和一个纯噪声因子做成相关系数 0.95 的孪生对，真因子的入选概率掉到 0.462、噪声反而升到 0.568。噪声标准差超过 2 之后样本外优势转负。"
publishDate: '2026-12-14T20:40:00Z'
tags:
  - 量化
  - 因子筛选
  - 贝叶斯
  - Python
language: zh
difficulty: advanced
image: /images/spike-slab-factor-selection/fig1_pip.png
---

因子筛选最常见的输出是一张排名表：按 t 值排、按 IC 排、按 LASSO 系数排，然后拍一个阈值说前几个入选。这类方法给的是一个顺序，不是把握。你问它某个因子到底是不是真的，它只能回答排第几。Spike-and-slab 换了个问法：给每个因子一个二值开关，开关打开时系数来自一条宽的高斯尖峰以外的分布，关闭时系数被压到零附近，然后用贝叶斯采样直接算出开关打开的后验概率。这个数可以直接读成「这个因子是真信号的可信度」，比系数大小更容易做风险沟通。本文用一个真值完全已知的受控面板把这套方法的边界量出来，所有数值由文末代码现场生成。

## 一、把「入不入选」变成一个后验概率

实验设定是 240 个观测、40 个候选因子，其中只有 6 个真信号，系数分别是 1.00、−0.80、0.60、−0.50、0.40、−0.35，噪声标准差为 1。训练样本和 360 个测试样本分开抽，测试集只用来算样本外表现，不参与任何筛选。先验上给每个开关一个独立的伯努利概率，基准设为 0.15；开关关闭时系数服从方差极小的尖峰分布，打开时服从方差为 1 的宽分布。这样的先验意味着：绝大多数系数应该贴着零，少数系数可以自由地大。

![图1 各因子的后验包含概率](/images/spike-slab-factor-selection/fig1_pip.png)

采样结束后，六个真信号的后验包含概率分别是 1.000、1.000、1.000、1.000、1.000 和 0.966，最弱那个也接近确定。34 个噪声因子里概率最高的只有 0.090，第二名掉到 0.041，其余都在 0.04 以下。把阈值定在 0.5，真阳性率是 100%，假阳性率是 0%。这个分离度不是因为信号特别强：最弱真系数的绝对值只有 0.35，比噪声标准差还小，靠单个 t 检验未必稳定。它来自先验结构本身——尖峰把大量微小系数主动吸收到零，宽分布则给真信号留出了空间。

## 二、概率是怎么算出来的，以及一个反直觉的符号坑

采样分三步循环。第一步，固定系数向量更新每个开关：开关取 1 的对数几率等于先验对数几率，加上宽分布与尖峰分布的密度比，再减去系数平方乘以两者精度差的一半。第二步，固定开关更新系数：被关掉的因子精度来自尖峰，被打开的来自宽分布，加上似然的二次项后，系数服从一个多元正态，直接做 Cholesky 分解采样。第三步，固定系数更新噪声方差，用残差平方和加上一个弱先验做逆伽马抽样。 烧入两千轮后每隔两轮留一个样本，用一千个样本估计概率。

![图2 样本外决定系数与系数估计误差](/images/spike-slab-factor-selection/fig2_prediction.png)

这里藏着一个极易写反的符号。宽分布在零点附近的密度其实比尖峰低，所以密度比对数应该是负的；如果把宽窄比的倒数写进去，零点附近的系数反而会被推向「打开」，结果就是噪声因子的入选概率全部飘到 0.4 以上、模型规模从真值 6 膨胀到 19 左右。本文第一版就踩了这个坑，修正后才得到上面那张干净的图。判断方法很简单：把所有系数设为零，开关的后验概率应当接近先验包含概率而不是接近 1；如果不接近，密度比的符号写反了。这类错误不会报错，只会安静地给出一套看似合理的概率。

修正后的预测表现也站得住：spike-and-slab 后验均值预测值的样本外决定系数是 0.7155，LASSO 是 0.6978，岭回归 0.6894，全变量最小二乘 0.6814，而知道真系数的 Oracle 是 0.7222。系数均方误差上差距更明显，spike-and-slab 是 0.000685，LASSO 是 0.002365，最小二乘是 0.003915。模型的后验平均规模是 6.64 个因子，标准差 0.82，相邻留存样本的相关系数是 0.60——链还在缓慢混合，所以报告概率时要留一位小数的余量，不能拿第三位小数当真。

## 三、先验概率不是摆设，它决定你漏掉多少弱信号

先验包含概率是最容易被随手设定的参数，实测却直接决定了筛选口径。把它从 0.01 扫到 0.50：0.01 时最弱真信号的入选概率是 0，召回率只有 16.7%，模型平均规模 1.21 个，明显漏信号；0.03 时召回率回到 66.7%，规模 4.20 个；到 0.08 时最弱真信号跳到 1.000、召回率满分、规模 6.24 个，已经贴近真值 6。继续往上抬，召回率保持满分，但最强噪声因子的概率从 0.020 一路升到 0.096、0.170，最后在 0.50 时达到 0.384，模型规模也涨到 9.62 个。

![图3 先验包含概率的敏感性](/images/spike-slab-factor-selection/fig3_prior.png)

这条曲线说明先验概率控制的是漏报与误报之间的取舍，而不是一个可以忽略的技术细节。在真信号稀疏且强度中等的场景，0.08 到 0.15 是合理的区间；当候选池扩大到几百个因子时，继续用 0.15 会把大量噪声塞进模型，这时应该按候选数反比设定先验，而不是照搬默认参数。值得注意的是，0.50 时最强噪声的概率 0.384 仍没过 0.5 阈值，所以假阳性率在所有档位都是 0——先验失配首先侵蚀的是概率的可信度，其次才是最终名单。

## 四、两个孪生因子让后验无法分辨谁是真的

真正棘手的不是弱信号，而是两个几乎一模一样的因子。本节的实验只放两个候选：一个是真信号，系数 0.45，另一个是纯噪声，两者相关系数从 0 扫到 0.95，样本量降到 120，让问题变得更难。相关系数为 0 时，真因子概率 1.000、噪声因子 0.050，分辨干净；0.30 时是 1.000 对 0.096；0.60 时真因子降到 0.810、噪声升到 0.132。到这里还算合理—— posterior 把大部分功劳给了真因子。

![图4 相关孪生因子的概率分裂](/images/spike-slab-factor-selection/fig4_twins.png)

相关系数推到 0.95 时，结果翻转：真因子的后验包含概率只有 0.462，噪声因子反而拿到 0.568。两者之和是 1.030，几乎恒定，说明后验正确地识别出这对因子里大概有一个是真的，却完全没有能力判断是哪一个。同时被纳入的概率只有 0.030，模型并没有把两个都选进去。这是后验不确定性的真实表达，不是采样失败。如果此时按 0.5 阈值硬选，你会选错；正确做法是把这对因子当成一个整体报告，承认方向不可辨识，再用经济含义或外部数据去打破平局。任何声称能在高度共线时稳定挑出唯一真因子的筛选器，都要先检查它是不是把先验或数值顺序当成了信息。

## 五、信噪比决定优势，链诊断决定可信度

最后看噪声扫描。把噪声标准差从 0.5 提到 3.0，保持同一批真信号：0.5 时真阳率 100%、假阳率 0%、样本外决定系数 0.9081，比 LASSO 的 0.8704 高 0.0377；噪声为 1 时优势降到 0.0171；1.5 时只剩 0.0032；到 2.0 时变成 −0.0038，3.0 时扩大到 −0.0212。真阳率也从 100% 掉到 83.3% 和 50%。也就是说，spike-and-slab 的优势集中在中高信噪比区间；噪声大到把弱信号淹没之后，它的稀疏先验开始变成负担，反而不如 LASSO 的连续收缩稳健。

![图5 噪声水平对筛选门槛的影响](/images/spike-slab-factor-selection/fig5_noise.png)

加上前面提到的链自相关 0.60，这篇的结论应当这样读：离散开关最适合回答「在信号可分辨时，我有几成把握认为这个因子是真的」，它给出的概率比系数排序更有决策价值；但它不能替代对共线性的诊断，也不能在极低信噪比下创造信息。实践中建议同时报告后验包含概率、模型规模的后验分布和链的混合诊断，三者缺一都可能把采样噪声误读成因子发现。代码里的密度比符号、先验量级和留存步长都写死了，换数据后第一步就该用全零系数检查符号，用已知真值的小面板检查先验。

```python
# -*- coding: utf-8 -*-
"""Spike-and-slab Bayesian factor selection: deterministic controlled study.

The script regenerates five figures and results.json under
public/images/spike-slab-factor-selection/. It uses only numpy/matplotlib.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "spike-slab-factor-selection")
os.makedirs(_OUT, exist_ok=True)

BASE_SEED = 20261214
TRUE_IDX = np.array([2, 7, 13, 21, 29, 35])
TRUE_BETA = np.array([1.00, -0.80, 0.60, -0.50, 0.40, -0.35])
N, P = 240, 40


def sigmoid(z):
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def gibbs_spike_slab(X, y, pi=0.15, v0=1e-4, v1=1.0,
                     n_iter=4000, burn=2000, thin=2, seed=0):
    """Collapsed-ish Gibbs: gamma | beta, beta | gamma/sigma2, sigma2 | beta."""
    rng = np.random.default_rng(seed)
    n, p = X.shape
    xtx, xty = X.T @ X, X.T @ y
    gamma = rng.random(p) < pi
    if not gamma.any():
        gamma[int(rng.integers(p))] = True
    beta = np.zeros(p)
    sigma2 = float(np.var(y))
    keep_g, keep_b = [], []
    log_odds_prior = np.log(pi / (1.0 - pi)) - 0.5 * np.log(v1 / v0)
    shrink_gap = 1.0 / v0 - 1.0 / v1
    for it in range(n_iter):
        logodds = log_odds_prior + 0.5 * beta * beta * shrink_gap
        gamma = rng.random(p) < sigmoid(logodds)
        if not gamma.any():
            gamma[int(rng.integers(p))] = True
        d = np.where(gamma, 1.0 / v1, 1.0 / v0)
        V = np.linalg.inv(xtx / sigma2 + np.diag(d))
        m = V @ (xty / sigma2)
        beta = m + np.linalg.cholesky(V) @ rng.standard_normal(p)
        rss = float(np.sum((y - X @ beta) ** 2))
        sigma2 = 1.0 / rng.gamma((n + 2.0) / 2.0, 1.0 / (rss + 1.0))
        if it >= burn and (it - burn) % thin == 0:
            keep_g.append(gamma.astype(float))
            keep_b.append(beta.copy())
    G = np.asarray(keep_g)
    B = np.asarray(keep_b)
    sizes = G.sum(axis=1)
    acf1 = float(np.corrcoef(sizes[:-1], sizes[1:])[0, 1]) if len(sizes) > 2 else 0.0
    return {
        "pip": G.mean(axis=0),
        "beta_mean": B.mean(axis=0),
        "G": G,
        "sizes": sizes,
        "size_mean": float(sizes.mean()),
        "size_sd": float(sizes.std(ddof=1)),
        "acf1": acf1,
        "sigma2": float(sigma2),
    }


def lasso_cd(X, y, lam=0.14, n_iter=700):
    rng = np.random.default_rng(7)
    b = np.zeros(X.shape[1])
    denom = np.sum(X * X, axis=0) / len(y)
    for _ in range(n_iter):
        order = rng.permutation(X.shape[1])
        for j in order:
            r = y - X @ b + X[:, j] * b[j]
            rho = float(X[:, j] @ r) / len(y)
            b[j] = np.sign(rho) * max(abs(rho) - lam, 0.0) / denom[j]
    return b


def r2_score(y, pred):
    return float(1.0 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def make_base(seed=BASE_SEED, noise=1.0):
    rng = np.random.default_rng(seed)
    b = np.zeros(P)
    b[TRUE_IDX] = TRUE_BETA
    Xtr = rng.standard_normal((N, P))
    ytr = Xtr @ b + noise * rng.standard_normal(N)
    Xte = rng.standard_normal((360, P))
    yte = Xte @ b + noise * rng.standard_normal(360)
    return Xtr, ytr, Xte, yte, b


def main():
    Xtr, ytr, Xte, yte, b_true = make_base()
    fit = gibbs_spike_slab(Xtr, ytr, seed=11)
    pip = fit["pip"]
    b_ss = fit["beta_mean"]
    b_lasso = lasso_cd(Xtr, ytr)
    b_ridge = np.linalg.solve(Xtr.T @ Xtr + 20.0 * np.eye(P), Xtr.T @ ytr)
    b_ols = np.linalg.lstsq(Xtr, ytr, rcond=None)[0]
    preds = {
        "spikeslab": Xte @ b_ss,
        "lasso": Xte @ b_lasso,
        "ridge": Xte @ b_ridge,
        "ols": Xte @ b_ols,
        "oracle": Xte @ b_true,
    }
    oos = {k: r2_score(yte, v) for k, v in preds.items()}
    b_mse = {
        "spikeslab": float(np.mean((b_ss - b_true) ** 2)),
        "lasso": float(np.mean((b_lasso - b_true) ** 2)),
        "ridge": float(np.mean((b_ridge - b_true) ** 2)),
        "ols": float(np.mean((b_ols - b_true) ** 2)),
    }
    tpr = float(np.mean(pip[TRUE_IDX] >= 0.5))
    fpr = float(np.mean(pip[np.setdiff1d(np.arange(P), TRUE_IDX)] >= 0.5))
    base = {
        "pip_true_min": float(pip[TRUE_IDX].min()),
        "pip_true_max": float(pip[TRUE_IDX].max()),
        "pip_null_max": float(np.delete(pip, TRUE_IDX).max()),
        "pip_null_mean": float(np.delete(pip, TRUE_IDX).mean()),
        "tpr": tpr,
        "fpr": fpr,
        "model_size_mean": fit["size_mean"],
        "model_size_sd": fit["size_sd"],
        "model_size_acf1": fit["acf1"],
        "sigma2_post": fit["sigma2"],
        "oos_r2": oos,
        "beta_mse": b_mse,
        "pip": [float(x) for x in pip],
    }

    # ---- figure 1: posterior inclusion probabilities ----
    fig, ax = plt.subplots(figsize=(9, 4.2))
    colors = ["#c0392b" if j in TRUE_IDX else "#7f8c8d" for j in range(P)]
    ax.bar(np.arange(P), pip, color=colors)
    ax.axhline(0.5, color="black", lw=1, ls="--", label="PIP = 0.5")
    ax.set_xlabel("candidate factor index")
    ax.set_ylabel("posterior inclusion probability")
    ax.set_ylim(0, 1.02)
    ax.set_title("Spike-and-slab PIP: red bars are the six true signals")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_pip.png"), dpi=140)
    plt.close(fig)

    # ---- figure 2: prediction and coefficient recovery ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    names = ["spikeslab", "lasso", "ridge", "ols", "oracle"]
    axes[0].bar(names, [oos[k] for k in names], color=["#c0392b", "#2980b9", "#27ae60", "#8e44ad", "#f39c12"])
    axes[0].set_title("Out-of-sample R^2")
    axes[0].tick_params(axis="x", rotation=25)
    axes[1].bar(names[:4], [b_mse[k] for k in names[:4]], color=["#c0392b", "#2980b9", "#27ae60", "#8e44ad"])
    axes[1].set_title("Coefficient MSE (mean squared error)")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_prediction.png"), dpi=140)
    plt.close(fig)

    # ---- figure 3: prior inclusion probability sensitivity ----
    pi_grid = [0.01, 0.03, 0.08, 0.15, 0.30, 0.50]
    prior_rows = []
    for pi in pi_grid:
        f = gibbs_spike_slab(Xtr, ytr, pi=pi, n_iter=2200, burn=1200, thin=2, seed=23)
        p = f["pip"]
        row = {
            "pi": pi,
            "pip_true_min": float(p[TRUE_IDX].min()),
            "pip_null_max": float(np.delete(p, TRUE_IDX).max()),
            "tpr": float(np.mean(p[TRUE_IDX] >= 0.5)),
            "fpr": float(np.mean(np.delete(p, TRUE_IDX) >= 0.5)),
            "model_size": f["size_mean"],
        }
        prior_rows.append(row)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(pi_grid, [r["pip_true_min"] for r in prior_rows], "o-", color="#c0392b", label="weakest true signal PIP")
    ax.plot(pi_grid, [r["pip_null_max"] for r in prior_rows], "s-", color="#2980b9", label="strongest null PIP")
    ax.axhline(0.5, color="black", lw=1, ls="--")
    ax.set_xlabel("prior inclusion probability pi")
    ax.set_ylabel("PIP")
    ax.set_title("Prior sensitivity: where nulls start to look real")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_prior.png"), dpi=140)
    plt.close(fig)

    # ---- figure 4: correlated twin factors ----
    rho_grid = [0.0, 0.3, 0.6, 0.85, 0.95]
    twin_rows = []
    for rho in rho_grid:
        rng = np.random.default_rng(440 + int(rho * 1000))
        z0 = rng.standard_normal(120)
        z1 = rng.standard_normal(120)
        Xt = rng.standard_normal((120, 8))
        Xt[:, 0] = z0
        Xt[:, 1] = rho * z0 + np.sqrt(1.0 - rho * rho) * z1
        bb = np.zeros(8)
        bb[0] = 0.45
        yy = Xt @ bb + rng.standard_normal(120)
        f = gibbs_spike_slab(Xt, yy, n_iter=2400, burn=1400, thin=2, seed=11)
        g = f["pip"]
        joint = float(np.mean(f["G"][:, 0] * f["G"][:, 1]))
        twin_rows.append({
            "rho": rho,
            "pip_true": float(g[0]),
            "pip_twin": float(g[1]),
            "pip_sum": float(g[0] + g[1]),
            "joint_inclusion": joint,
        })
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(rho_grid, [r["pip_true"] for r in twin_rows], "o-", color="#c0392b", label="true factor PIP")
    ax.plot(rho_grid, [r["pip_twin"] for r in twin_rows], "s-", color="#2980b9", label="correlated null PIP")
    ax.plot(rho_grid, [r["joint_inclusion"] for r in twin_rows], "^--", color="#27ae60", label="joint inclusion freq")
    ax.axhline(0.5, color="black", lw=1, ls=":")
    ax.set_xlabel("correlation rho with a null twin")
    ax.set_ylabel("posterior probability")
    ax.set_title("Identifiability: probability splits between twins")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_twins.png"), dpi=140)
    plt.close(fig)

    # ---- figure 5: noise level scan ----
    sigma_grid = [0.5, 1.0, 1.5, 2.0, 3.0]
    noise_rows = []
    for s in sigma_grid:
        Xs, ys, Xz, yz, bt = make_base(noise=s)
        f = gibbs_spike_slab(Xs, ys, n_iter=2400, burn=1400, thin=2, seed=57)
        p = f["pip"]
        b = f["beta_mean"]
        r2s = r2_score(yz, Xz @ b)
        bl = lasso_cd(Xs, ys)
        r2l = r2_score(yz, Xz @ bl)
        noise_rows.append({
            "sigma": s,
            "tpr": float(np.mean(p[TRUE_IDX] >= 0.5)),
            "fpr": float(np.mean(np.delete(p, TRUE_IDX) >= 0.5)),
            "oos_r2_spikeslab": r2s,
            "oos_r2_lasso": r2l,
            "oos_gap": r2s - r2l,
        })
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(sigma_grid, [r["tpr"] for r in noise_rows], "o-", color="#c0392b", label="true positive rate")
    ax.plot(sigma_grid, [r["fpr"] for r in noise_rows], "s-", color="#2980b9", label="false positive rate")
    ax.set_xlabel("noise standard deviation")
    ax.set_ylabel("rate at PIP >= 0.5")
    ax.set_ylim(0, 1.02)
    ax.set_title("Signal-to-noise boundary for a 0.5 PIP cutoff")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_noise.png"), dpi=140)
    plt.close(fig)

    results = {
        "base": base,
        "prior_scan": prior_rows,
        "twin_scan": twin_rows,
        "noise_scan": noise_rows,
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

