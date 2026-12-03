---
title: "CCE 与双向固定效应其实是同一个估计量：当因子载荷异质时，截面均值代理只能修好一半，交互固定效应把剩下 0.1385 的偏差清掉"
description: "400 次共同随机数面板实验：单因子、60 个体 120 期下，混合 OLS 与个体固定效应偏差 +0.4570/+0.4590，双向 FE 与 CCE 的数值差最大只有 3.2e-15——标量回归元配一个截面均值代理时两者代数等价。让 y 与 x 的载荷相关度从 0 升到 1，CCE 偏差从 0.0004 涨到 0.1385，双向 FE 同样涨到 0.1385；正确设定因子个数的交互固定效应始终在 0.0010 以内。附完整代码与五张真实计算图。"
publishDate: '2026-12-03T01:20:00Z'
tags:
  - 量化
  - 计量经济学
  - 面板数据
  - 共同因子
  - Python
language: zh
difficulty: advanced
image: "/images/common-correlated-effects-panel/fig01_bias_comparison.png"
---

## 一、结论先行：别把 CCE 当成万能去因子工具

做因子暴露估计时，横截面相关最常见的处理是 Pesaran 的共同相关效应（CCE）：把每个变量的截面均值塞回回归，当作不可观测因子的代理。本文用 400 次共同随机数面板实验给出三条可逐项核对的结论：

- 单因子、标量回归元、60 个体 120 期的基准设定下，混合 OLS 偏差 +0.4570，个体固定效应 +0.4590；双向固定效应与 CCE 都是 +0.0005，两者 400 次估计的最大差值只有 3.22e-15。它们不是「表现接近」，而是同一个估计量。
- 当 $y$ 的因子载荷与 $x$ 的因子载荷同步偏离均值时，CCE 只消掉共同部分：相关度从 0 升到 1，偏差从 0.0004 涨到 0.1385，双向 FE 一模一样涨到 0.1385。
- 正确设定因子个数的交互固定效应（IFE）在全部场景偏差都不超过 0.0011，基准 RMSE 0.0117，约为 CCE 的 0.0222 的一半。代价是必须先知道因子个数。

![基准面板下五种估计量的偏差](/images/common-correlated-effects-panel/fig01_bias_comparison.png)

一句话：截面均值能代理的是「大家共同看到的那部分因子」，不是每个个体各自的载荷；把载荷异质性误当成共同因子，就会得到一个看起来很稳、实际偏了 0.14 的暴露估计。

## 二、数据生成：把共同成分与载荷异质性拆开

面板生成式是：

$$
y_{it}=\beta x_{it}+\alpha_i+\delta_i^{\top}f_t+\varepsilon_{it},\qquad
x_{it}=\gamma_i^{\top}f_t+\eta_{it}
$$

真值 $\beta=1$，$\alpha_i$ 与 $\gamma_{i1}$ 相关，用来让混合 OLS 也带上遗漏变量偏误。关键是 $\delta_i$ 的写法：

$$
\delta_i=\bar\delta+\lambda(\gamma_i-\bar\gamma)+\text{individual noise}
$$

$\lambda=0$ 时，$y$ 与 $x$ 的载荷互相独立，差异只是个体噪声；$\lambda>0$ 时，载荷高的个体在两边都高，异质部分与回归元相关，这是截面均值代理最难处理的情形。所有场景共用固定种子，估计量在同一批数据上对比。

个体效应 $\alpha_i$ 故意与 $\gamma_{i1}$ 相关，这样混合 OLS 不能靠「个体效应与回归元无关」蒙混过关；但个体 FE 会把它消掉，于是 FE 与 pooled 的差距纯粹来自共同因子。理解偏差量级有个简单的投影公式：个体 FE 的概率极限偏误约为 $E[\gamma_i\delta_i]\operatorname{Var}(f)/[E(\gamma_i^2)\operatorname{Var}(f)+1]$。代入 $\bar\delta=1$、$\lambda=0.8$、$\gamma$ 标准差 0.4，$\gamma$ 均值依次为 0、0.5、1.0、1.5 时，分子是 $\bar\gamma+0.8\times0.16$、分母是 $\bar\gamma^2+0.16+1$，给出 0.110、0.445、0.522、0.477——与后面实测的 0.1103、0.4418、0.5215、0.4743 基本对上。这也解释了为什么偏差随平均载荷先升后降：分母的平方项长得更快，不是什么模拟噪声。

CCE 的做法是个体内去均值后，把截面均值的去均值项 $\bar x_t-\overline{\bar x}$ 作为额外回归元；必要时再加 $\bar y_t$ 的去均值项。IFE 则先对 $y$ 与 $x$ 做双向去均值，再用残差矩阵的前 $K$ 个奇异分量迭代更新 $\beta$。

## 三、基准结果：双向 FE 与 CCE 的代数等价

在 $\lambda=0$ 的基准面板里，个体固定效应的偏差 +0.4590、RMSE 0.4608；双向 FE 偏差 +0.0005、RMSE 0.0222；CCE 也是 +0.0005、0.0222。400 次重复中两者系数差的最大值 3.22e-15，纯粹是浮点误差。

这不是巧合。记 $\tilde y_{it}=y_{it}-\bar y_{i\cdot}$ 为个体内去均值，双向去均值残差是 $\tilde y_{it}-(\overline{\tilde y}_{\cdot t}-\overline{\tilde y})$；而 $\overline{\tilde y}_{\cdot t}-\overline{\tilde y}$ 正是 $\tilde y$ 的截面均值。于是「个体内去均值 + 把截面均值当回归元 partial out」与「同时去掉个体均值和时间均值」在标量回归元、单个截面代理下是同一个投影。很多人把两者当成两种独立方法比较，其实只是核函数的不同写法。

IFE 在同一批数据上偏差 −0.0002、RMSE 0.0117，比 CCE 更准。原因是它直接估计因子与载荷的乘积结构，而不是只保留一个截面平均方向。

## 四、载荷一异质，CCE 就停在中途

把 $\lambda$ 从 0 扫到 1，$y$ 与 $x$ 的载荷开始同步变化。个体 FE 偏差从 +0.4647 涨到 +0.5357；双向 FE 与 CCE 完全同步地从 +0.0004 涨到 +0.1385；IFE 则在 −0.0004 到 +0.0001 之间，几乎不动。

![载荷相关度扫描下 CCE 的残余偏差](/images/common-correlated-effects-panel/fig03_loading_correlation.png)

原因很清楚：截面均值 $\bar x_t\approx\bar\gamma^{\top}f_t+\bar\eta_t$，它只覆盖了载荷的平均值。残差项里还剩 $(\delta_i-\bar\delta)^{\top}f_t$，当 $\delta_i$ 与 $\gamma_i$ 同步时，这块残留与 $x_{it}$ 里 $(\gamma_i-\bar\gamma)^{\top}f_t$ 的部分相关，OLS 自然把它算进 $\beta$。$\lambda=1$ 时留下 0.1385 的偏差，相当于真值的 13.85%——在因子暴露这种需要签署风控文件的场景里，这个量级足以改变对冲比率。

平均值本身也不是保险。固定 $\lambda=0.8$、把 $\gamma$ 的均值从 0 扫到 1.5，个体 FE 偏差依次是 0.1103、0.4418、0.5215、0.4743，非单调；CCE 却始终在 0.1082–0.1104。平均载荷为零时，截面均值里没有因子，CCE 与个体 FE 的偏差几乎相等（0.1104 对 0.1103）；平均载荷变大后，CCE 修掉了随均值增长的那部分，但异质性那 0.11 怎么也去不掉。

![平均载荷趋零时截面均值代理失灵](/images/common-correlated-effects-panel/fig04_weak_loading.png)

## 五、多加一个截面均值也没救回来

常见的补救是：既然一个代理不够，就多放几个——把 $\bar y_t$ 的去均值项也加进回归。最后一组实验做了四组设定：因子个数 1、2、3，代理个数 1 或 2，IFE 始终使用正确因子个数。

| 因子 K | CCE 代理数 | 个体 FE 偏差 | CCE 偏差 | IFE 偏差 |
|---|---|---|---|---|
| 1 | 1 | 0.5195 | 0.1100 | 0.0002 |
| 2 | 1 | 0.6767 | 0.1941 | 0.0007 |
| 2 | 2 | 0.6749 | 0.1927 | 0.0010 |
| 3 | 2 | 0.7535 | 0.2559 | 0.0011 |

![因子个数与代理个数对照](/images/common-correlated-effects-panel/fig05_factor_proxies.png)

K=2 时把代理从 1 个加到 2 个，偏差只从 0.1941 挪到 0.1927，改善 0.0014；K=3 时 CCE 偏差继续涨到 0.2559。这不是代理数量不够，而是 $\bar y_t$ 里装的仍是载荷均值方向，它无法重建每个个体的载荷差异。IFE 用低秩结构同时估出因子与载荷，所以 K=3 时偏差仍只有 0.0011。

样本量扫描给出了另一个方向的边界：个体 FE 偏差在 N=20/40/80/160 时稳定在 0.46 上下，CCE 的 RMSE 从 0.0391 降到 0.0133，IFE 从 0.0229 降到 0.0074。扩大截面能压低估计噪声，但不能把有偏的估计量变无偏。

需要特别说明的是，本文在这里只比较点估计的偏差与 RMSE，没有检验 t 统计量的尺寸。截面相关存在时，常规 OLS 或个体聚类的标准误也需要按因子结构修正；一个无偏的 $\hat\beta$ 并不自动带来可靠的置信区间，把两者混为一谈是面板回归里最常见的越界。

![截面规模扫描下的 RMSE](/images/common-correlated-effects-panel/fig02_n_scan_rmse.png)

## 六、怎么选：先问载荷，再选工具

实务判断可以压缩成三步。第一，画出估计残差的截面相关矩阵：如果均值方向解释了大头且载荷大致同质，CCE 够用；如果异质性明显，CCE 只是半个修复。第二，如果必须用 CCE，至少报告 $\bar x_t$ 与因子的相关性，以及加入 $\bar y_t$ 前后系数变化多大——变化很小说明代理方向根本没有新增信息。第三，当截面足够宽、且能通过信息准则确定因子个数时，直接上 IFE；本实验中它的 RMSE 约为 CCE 的一半。

边界也要写清楚：本文的 IFE 实验全部使用正确因子个数，没有检验 K 错设、弱因子或因子序列相关，不能据此宣称 IFE 在所有面板里都占优。CCE 的代理有效性依赖平均载荷非零，这一点在 $\bar\gamma=0$ 那一档已经被直接证伪。两种方法解决的都是「遗漏共同成分」，谁都没有承诺修复遗漏变量、测量误差或动态面板偏误。

```python
# -*- coding: utf-8 -*-
"""面板共同相关效应 CCE：载荷异质下的偏误边界、与双向 FE 的代数等价、IFE 修复。
自包含：面板 DGP + pooled/FE/双向 FE/CCE/交互固定效应 + 5 张真实计算图与 results.json。
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20261203
BETA = 1.0
N_REP_BASE = 400
N_REP_SCAN = 250
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "common-correlated-effects-panel")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
METHODS = ["pooled", "fe", "twfe", "cce", "ife"]


def make_panel(rng, n, t, k, gamma_mean, gamma_sd, link=0.0,
               delta_mean=1.0, delta_sd=0.4, beta=BETA):
    """y_it = beta*x_it + a_i + delta_i'f_t + e_it, x_it = gamma_i'f_t + eta_it。

    link 控制 y 的因子载荷偏离均值的部分与 x 载荷的相关程度；link=0 时两者独立。
    """
    f = rng.standard_normal((t, k))
    gamma = gamma_mean + gamma_sd * rng.standard_normal((n, k))
    delta = delta_mean + link * (gamma - gamma_mean) + delta_sd * rng.standard_normal((n, k))
    eta = rng.standard_normal((t, n))
    eps = rng.standard_normal((t, n))
    alpha = 0.5 * gamma[:, 0] + 0.5 * rng.standard_normal(n)
    x = f @ gamma.T + eta
    y = beta * x + alpha[None, :] + f @ delta.T + eps
    return x, y


def ols(y, cols):
    """对已去均值的 y 与回归元列矩阵做最小二乘，返回第一个系数。"""
    z = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(z, y, rcond=None)
    return float(coef[0])


def within_time(a):
    return a - np.mean(a, axis=0, keepdims=True)


def two_way(a):
    return a - np.mean(a, axis=0, keepdims=True) - np.mean(a, axis=1, keepdims=True) + np.mean(a)


def estimate(x, y, k, proxy_count=1):
    """五种估计量；CCE 用截面均值代理不可观测因子，IFE 用 SVD 迭代提取因子。"""
    out = {}
    out["pooled"] = ols(y.ravel(), [x.ravel(), np.ones(x.size)])
    xt = within_time(x)
    yt = within_time(y)
    out["fe"] = ols(yt.ravel(), [xt.ravel()])
    out["twfe"] = ols(two_way(y).ravel(), [two_way(x).ravel()])
    xbar = within_time(np.mean(x, axis=1, keepdims=True))
    ybar = within_time(np.mean(y, axis=1, keepdims=True))
    proxies = [np.repeat(xbar, x.shape[1], axis=1).ravel()]
    if proxy_count >= 2:
        proxies.append(np.repeat(ybar, y.shape[1], axis=1).ravel())
    out["cce"] = ols(yt.ravel(), [xt.ravel()] + proxies)

    # 交互固定效应：双向去均值后用前 k 个奇异分量迭代逼近因子与载荷
    X, Y = two_way(x), two_way(y)
    beta = 0.0
    for _ in range(20):
        u, s, vt = np.linalg.svd(Y - beta * X, full_matrices=False)
        fac = u[:, :k] * s[:k]
        load = vt[:k, :].T
        new_beta = float(np.sum(X * (Y - fac @ load.T)) / np.sum(X * X))
        if abs(new_beta - beta) < 1e-8:
            beta = new_beta
            break
        beta = new_beta
    out["ife"] = beta
    return out


def run_reps(rng, reps, n, t, k, gamma_mean, gamma_sd, link=0.0,
             proxy_count=1, beta=BETA):
    vals = {m: np.empty(reps) for m in METHODS}
    for r in range(reps):
        x, y = make_panel(rng, n, t, k, gamma_mean, gamma_sd, link, beta=beta)
        est = estimate(x, y, k, proxy_count)
        for m in METHODS:
            vals[m][r] = est[m]
    return vals


def summarize(vals, beta=BETA):
    out = {}
    for m in METHODS:
        d = vals[m] - beta
        out["bias_" + m] = float(np.mean(d))
        out["rmse_" + m] = float(np.sqrt(np.mean(d * d)))
        out["sd_" + m] = float(np.std(vals[m], ddof=1))
        out["q05_" + m] = float(np.quantile(d, 0.05))
        out["q95_" + m] = float(np.quantile(d, 0.95))
    return out


def main():
    rng = np.random.default_rng(SEED)
    results = {"seed": SEED, "beta": BETA, "n_rep_base": N_REP_BASE,
               "n_rep_scan": N_REP_SCAN, "methods": METHODS}

    # 实验一：载荷独立时的基准面板
    base = run_reps(rng, N_REP_BASE, 60, 120, 1, 1.0, 0.4, link=0.0)
    b = summarize(base)
    b["max_abs_twfe_minus_cce"] = float(np.max(np.abs(base["twfe"] - base["cce"])))
    results["exp1_base"] = b

    # 实验二：截面规模 N 扫描（载荷独立）
    n_rows = []
    for n in [20, 40, 80, 160]:
        s = summarize(run_reps(rng, N_REP_SCAN, n, 120, 1, 1.0, 0.4))
        s["n"] = n
        n_rows.append(s)
    results["exp2_n_scan"] = n_rows

    # 实验三：y 与 x 的载荷相关度扫描 --- CCE 的边界
    link_rows = []
    for link in [0.0, 0.3, 0.6, 1.0]:
        s = summarize(run_reps(rng, N_REP_SCAN, 100, 150, 1, 1.0, 0.4, link))
        s["link"] = link
        link_rows.append(s)
    results["exp3_link_scan"] = link_rows

    # 实验四：平均载荷趋近零（载荷相关度固定 0.8）
    gm_rows = []
    for gm in [0.0, 0.5, 1.0, 1.5]:
        s = summarize(run_reps(rng, N_REP_SCAN, 160, 150, 1, gm, 0.4, 0.8))
        s["gamma_mean"] = gm
        gm_rows.append(s)
    results["exp4_weak_loading"] = gm_rows

    # 实验五：因子个数与代理个数，IFE 使用正确 K
    k_rows = []
    for k, pc in [(1, 1), (2, 1), (2, 2), (3, 2)]:
        s = summarize(run_reps(rng, N_REP_SCAN, 100, 150, k, 1.0, 0.4, 0.8, pc))
        s["k"] = k
        s["proxy_count"] = pc
        k_rows.append(s)
    results["exp5_factor_number"] = k_rows

    # ---------- 图 1：基准偏差 ----------
    fig, ax = plt.subplots(figsize=(9, 4.8))
    vals = [b["bias_" + m] for m in METHODS]
    errs = [b["sd_" + m] / np.sqrt(N_REP_BASE) for m in METHODS]
    ax.bar(METHODS, vals, yerr=errs,
           color=["#7f8c8d", "#e67e22", "#95a5a6", "#2471a3", "#c0392b"])
    ax.axhline(0, color="black", lw=1)
    ax.set_ylabel("bias in beta")
    ax.set_title("Twoway FE and CCE coincide exactly in the one-factor baseline")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_bias_comparison.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 2：N 扫描 RMSE ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ns = [r["n"] for r in n_rows]
    for m, color, marker in [("fe", "#e67e22", "o"), ("cce", "#2471a3", "s"),
                             ("ife", "#c0392b", "^")]:
        ax.plot(ns, [r["rmse_" + m] for r in n_rows], marker + "-", color=color, label=m)
    ax.set_xlabel("cross-sectional size N")
    ax.set_ylabel("RMSE of beta")
    ax.set_title("Both CCE and IFE improve with N; FE bias stays put")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_n_scan_rmse.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 3：载荷相关度扫描 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ls = [r["link"] for r in link_rows]
    for m, color, marker in [("fe", "#e67e22", "o"), ("cce", "#2471a3", "s"),
                             ("ife", "#c0392b", "^")]:
        ax.plot(ls, [r["bias_" + m] for r in link_rows], marker + "-", color=color, label=m)
    ax.axhline(0, color="black", lw=1)
    ax.set_xlabel("loading correlation link")
    ax.set_ylabel("bias in beta")
    ax.set_title("CCE removes only the common part of the factor loading")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_loading_correlation.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 4：平均载荷 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    gs = [r["gamma_mean"] for r in gm_rows]
    ax.plot(gs, [r["bias_fe"] for r in gm_rows], "o-", color="#e67e22", label="FE")
    ax.plot(gs, [r["bias_cce"] for r in gm_rows], "s-", color="#2471a3", label="CCE")
    ax.plot(gs, [r["bias_ife"] for r in gm_rows], "^-", color="#c0392b", label="IFE")
    ax.axhline(0, color="black", lw=1)
    ax.set_xlabel("mean loading of x on factor")
    ax.set_ylabel("bias in beta")
    ax.set_title("Vanishing average loading removes the proxy, not the factor")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_weak_loading.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 5：因子个数与代理个数 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    labels = [f"K={r['k']},P={r['proxy_count']}" for r in k_rows]
    idx = np.arange(len(labels)); w = 0.27
    for off, (m, color) in zip([-w, 0.0, w],
                               [("cce", "#2471a3"), ("ife", "#c0392b"), ("fe", "#e67e22")]):
        ax.bar(idx + off, [r["bias_" + m] for r in k_rows], w, color=color, label=m)
    ax.set_xticks(idx)
    ax.set_xticklabels(labels)
    ax.axhline(0, color="black", lw=1)
    ax.set_ylabel("bias in beta")
    ax.set_title("More proxies do not cure heterogeneous loadings")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_factor_proxies.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(results, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
```

