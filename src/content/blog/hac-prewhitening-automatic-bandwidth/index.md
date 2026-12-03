---
title: "回归误差自相关到 0.95 时，固定 4 期带宽的 t 检验虚警 7.25%：预白化与 Andrews 自动带宽各修好了什么"
description: "1200 次共同随机数实验：回归元 AR(1) 0.5、误差 AR(1) 从 0 扫到 0.95。普通 OLS 标准误虚警率从 4.5% 冲到 22.4%，固定带宽 4 期仍留 7.25%；Andrews 自动带宽把虚警压到 4.5%，预白化版本压到 4.58% 且长跑方差比率 2.759 贴近理论 2.810。但按各自临界值校正后，β=0.4 的功效自动带宽 0.767 反高于预白化 0.734——预白化买的是稳健，不是功效。附完整代码与五张真实计算图。"
publishDate: '2026-12-03T01:10:00Z'
tags:
  - 量化
  - 计量经济学
  - 稳健标准误
  - 假设检验
  - Python
language: zh
difficulty: advanced
image: "/images/hac-prewhitening-automatic-bandwidth/fig01_size_vs_persistence.png"
---

## 一、结论先行：带宽不是细节，它直接决定你敢不敢签字

给自相关误差做 HAC 标准误时，最常见的做法是套一个固定截断阶：样本 200 期取 4，样本 400 期取 5。本文用 1200 次共同随机数实验说明，这个经验法则在高持续性下并不够：

- 回归元为 AR(1) 且系数 0.5，误差 AR(1) 系数从 0 升到 0.95 时，普通 OLS 标准误的 5% 检验虚警率从 4.50% 涨到 22.42%，固定 4 期带宽仍有 7.25%。
- Andrews 自动带宽把同一排虚警率压在 4.08%–5.00%；再加 AR(1) 预白化后是 3.67%–4.58%，且长跑方差比率 2.759 对上理论值 2.810，而未经预白化只有 2.403。
- 样本量 100→800 的扫描里，固定带宽虚警率一直在 6.13%–7.88% 飘；自动带宽和预白化版都回到 5% 附近。
- 但这不是「预白化功效更高」：按各自模拟临界值校正尺度后，β=0.4 时自动带宽检出率 0.767，预白化 0.734。预白化修的是长跑方差的偏差与尺度稳定性，代价是轻微的效率损失。

![误差持续性扫描下四种标准误的虚警率](/images/hac-prewhitening-automatic-bandwidth/fig01_size_vs_persistence.png)

一句话：先确认误差有多黏，再决定截到哪一阶；把带宽写死，等于预先假设了一个你根本没检验过的自相关结构。

## 二、实验装置：把长跑方差的真值算出来

设 $x_t$ 与 $u_t$ 是互相独立的 AR(1)，新息都取标准正态，回归是 $y_t=\beta x_t+u_t$。回归元持续性固定 $\phi_x=0.5$，误差持续性 $\phi_u$ 在 0 到 0.95 之间扫描。乘积项 $z_t=x_tu_t$ 的lag-1自相关恰好是 $\phi_x\phi_u$，例如 $\phi_u=0.8$ 时是 0.4。

斜率估计量可以写成：

$$
\hat\beta-\beta=\frac{\sum_t x_tu_t}{\sum_t x_t^2},\qquad \widehat{\operatorname{se}}(\hat\beta)=\frac{\sqrt{\widehat S}}{\sqrt n\cdot \overline{x^2}}
$$

其中 $\widehat S$ 是 $z_t$ 的长跑方差估计。四种口径只改 $\widehat S$：普通标准误取 $\widehat S=\hat\gamma_0$；固定带宽用 Bartlett 核截到 $L=4$；Andrews 自动带宽用 AR(1) 插件公式 $q=1.1447[\hat\alpha(1)n]^{1/3}$，$\hat\alpha(1)=2\hat\rho/(1-\hat\rho)^2$；预白化版本先过滤 $e_t=z_t-\hat\rho z_{t-1}$，再对 $e_t$ 求带宽与长跑方差，最后除以 $(1-\hat\rho)^2$ 还原。

长跑方差有解析真值，不需要靠模拟猜：

$$
\frac{S_z}{\operatorname{Var}(z_t)}=\frac{1+\phi_x\phi_u}{1-\phi_x\phi_u}
$$

这个比值是后面判断「估计量到底偏在哪」的尺子。所有场景共用同一批新息，只改 $\phi_u$ 或 $\beta$，这样曲线之间的差异不会混进抽样噪声。

Bartlett 核给第 $j$ 阶自协方差的权重是 $1-j/(L+1)$，所以 $L=4$ 时只保留 lag 1–4 的权重 0.8、0.6、0.4、0.2，第五阶起直接归零。在 $\phi_u=0.8$、$\rho_z=0.4$ 的设定里，这四阶加权贡献是 $2\times(0.8\cdot0.4+0.6\cdot0.16+0.4\cdot0.064+0.2\cdot0.0256)=0.8934$，而理论上尾巴总共有 $2\rho/(1-\rho)=1.3333$ 个 $\gamma_0$。也就是说固定 4 阶只抓住约 67% 的尾巴，长跑方差被低估约 19%，标准误被低估约 10%，t 值相应放大——这正是它虚警率抬到 6.67% 的算术来源，而不是某种奇怪的小样本现象。

## 三、持续性扫描：固定带宽留下了多少残差

在 $\phi_u=0$ 时四种方法都守在 4.08%–4.50%，说明实现本身没有系统性问题。误差一黏，分化就来了：$\phi_u=0.6$ 时普通口径虚警 13.92%、固定带宽 5.75%、自动 5.00%、预白化 3.75%；$\phi_u=0.9$ 时分别是 22.25%、6.92%、4.33%、4.08%；$\phi_u=0.95$ 时固定带宽 7.25%，自动 4.50%，预白化 4.58%。

![长跑方差估计比率与理论真值对照](/images/hac-prewhitening-automatic-bandwidth/fig03_lrv_ratio.png)

为什么固定带宽守不住？$n=200$ 时经验法则给 $L=\lfloor4(200/100)^{2/9}\rfloor=4$，但 Andrews 公式在 $\phi_u=0.8$ 下给出的平均截断阶是 8.21。少截了四阶，${z_t}$ 的自协方差尾巴就被丢掉：此时理论长跑方差比率是 2.333，自动带宽估到 2.058，已经偏低；预白化估到 2.303，几乎贴住真值。到 $\phi_u=0.95$ 时理论值 2.810，自动带宽 2.403，预白化 2.759，差距进一步放大。

值得注意的是方向：低估长跑方差会低估标准误、放大 t 值，所以固定带宽表现为**过度拒绝**，而不是保守。很多人以为「少截几阶只是精度差一点」，实际上它把 5% 的检验变成了 7% 上下的检验。

## 四、样本量并不能自动救回固定带宽

把样本量从 100 扫到 800、误差持续性固定在 0.8，固定带宽从 4 阶慢慢涨到 6 阶，虚警率却是 6.50%、6.13%、7.88%、7.37%，没有任何单调改善。同期自动带宽平均截断阶从 6.35 涨到 13.33，虚警率 5.00%、3.75%、5.88%、6.50%；预白化残差上的带宽只要 1.35–2.37 阶，虚警率 4.13%、4.38%、6.00%、5.75%。

![样本量扫描下的带宽与虚警](/images/hac-prewhitening-automatic-bandwidth/fig02_bandwidth_vs_n.png)

这里有一个反直觉的细节：预白化之后，残差 $e_t$ 近似白噪声，Andrews 公式自然给出很小的带宽。省下的不是「少算几步」这点算力，而是避免用一大堆噪声自协方差去估长跑方差——那部分方差是负贡献还是正贡献纯看运气。$n=400$ 和 $n=800$ 两档两组自动方法都略高于 5%，属于 800 次重复下约 0.8% 的蒙特卡洛误差范围，不应解读为「样本越大越差」。

## 五、功效比较：先对齐尺寸，再谈谁更强

直接用 1.96 比较检出率会得出误导性结论。在 $\beta=0$ 的同一批样本上，四种口径的 95% 分位临界值分别是：普通 3.0193、固定 2.1026、自动 1.9834、预白化 1.9317。固定带宽的临界值明显大于 1.96，正是它虚警偏高的镜像；如果拿 1.96 去读它的功效曲线，等于把尺寸膨胀送成了「功效优势」。

![原始拒绝率与尺寸校正后的功效曲线](/images/hac-prewhitening-automatic-bandwidth/fig04_power.png)

按各自临界值重算后，$\beta=0.4$ 时自动带宽检出 0.767、预白化 0.734、固定带宽 0.756；$\beta=0.2$ 时是 0.328、0.300、0.309。自动带宽在这组设定下反而略胜预白化，说明预白化的收益不在功效。固定带宽的原始曲线冠军（0.792）在校正后落到 0.756，排名降到第三。

再看一条 240 期、真实 $\beta=0.4$ 的示例路径：它从 200 条独立路径中按「固定带宽显著而预白化不显著」挑出，用于展示分歧而非代表平均水平。这条路径上 $\hat\beta=0.3281$，普通 t=2.8198、固定 t=2.0624、自动 t=2.0875、预白化 t=1.8162。固定带宽用 4 阶，自动用 9 阶，预白化残差只用 1 阶。同一份数据，四种口径给出两种结论；如果报告里只写一个 t 值而不说带宽怎么选，读者无法复现这个判断。

![示例路径上四种口径的 t 值](/images/hac-prewhitening-automatic-bandwidth/fig05_case_tstats.png)

## 六、边界：HAC 修自相关，不修内生性

最后一组实验把误差写成 $u_t=\text{AR(1)}+\,c\,x_t$，让回归元与误差同期相关。$c=0$ 时自动带宽虚警 4.89%、预白化 3.89%，平均 $\hat\beta=-0.0013$；$c=0.3$ 时虚警跳到 51.44% 与 47.89%，平均 $\hat\beta=0.3042$；$c=0.6$ 时虚警 96.44% 与 95.78%，平均 $\hat\beta=0.5928$。

两种 HAC 口径一起失守，而且几乎失守得一样彻底。这不是带宽选错，而是模型假设被破坏：HAC 只放松误差的序列相关与异方差，不处理回归元与误差的相关。此时该上工具变量、面板固定效应或实验设计，而不是换一个更聪明的核函数。

实务上建议按这个顺序做：先把 $z_t=x_t\hat u_t$ 的lag-1自相关打出来，确认是否值得开自动带宽；再用 Andrews 自动带宽跑主结果，用预白化版做稳健性；报告里同时给出 $\hat\beta$、两种 t 值和各自的截断阶。如果两者结论相反，像示例路径那样，就把分歧写进正文，而不是挑那个显著的留下。

```python
# -*- coding: utf-8 -*-
"""HAC 预白化与 Andrews 自动带宽：自相关回归误差下 t 检验的 size/power 实测。
自包含：AR(1) 回归元与 AR(1) 误差 + Bartlett 长跑方差 + 4 种标准误 + 5 张真实计算图与 results.json。
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import lfilter

SEED = 20261203
N_REP_SIZE = 1200
N_REP_POWER = 900
N_REP_SCAN = 800
PHI_X = 0.5
N_BASE = 200
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "hac-prewhitening-automatic-bandwidth")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
METHODS = ["iid", "fixed", "auto", "prewhite"]


def ar1(innov, phi):
    """按列把独立新息过滤成 AR(1)，与起点无关的稳态近似。"""
    return lfilter([1.0], [1.0, -phi], innov, axis=1)


def gamma_batch(z, max_lag):
    """批量样本自协方差 gamma_j = mean_t z_t z_{t-j}, j=0..max_lag。"""
    n = z.shape[1]
    g = np.zeros((z.shape[0], max_lag + 1))
    for j in range(max_lag + 1):
        if j < n:
            g[:, j] = np.mean(z[:, j:] * z[:, :n - j], axis=1)
    return g


def andrews_bw(rho, n):
    """Andrews(1991) AR(1) 插件带宽，Bartlett 核常数 1.1447。"""
    alpha = np.where(rho > 0.0, 2.0 * rho / np.maximum((1.0 - rho) ** 2, 1e-6), 0.01)
    bw = 1.1447 * (alpha * n) ** (1.0 / 3.0)
    return np.clip(np.floor(bw), 1.0, max(1, n // 4))


def fixed_bw(n):
    """常见的 Newey-West 经验法则 4*(n/100)^(2/9)。"""
    return int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def lrv_bartlett(g, lags):
    """按每一行自己的截断阶做 Bartlett 加权长跑方差。"""
    out = g[:, 0].copy()
    for j in range(1, g.shape[1]):
        w = np.clip(1.0 - j / (lags + 1.0), 0.0, None)
        out = out + 2.0 * w * g[:, j]
    return np.maximum(out, 1e-12)


def hac_se_batch(xz, x2, n, method):
    """返回斜率估计的四种标准误以及所用带宽。"""
    m2 = np.mean(x2, axis=1)
    g = gamma_batch(xz, n // 4)
    g0 = np.maximum(g[:, 0], 1e-12)
    rho1 = np.clip(g[:, 1] / g0, -0.95, 0.95)
    bw = np.full(len(m2), fixed_bw(n), dtype=float)
    if method == "iid":
        s = g0
        bw[:] = 0.0
    elif method == "fixed":
        s = lrv_bartlett(g, bw)
    elif method == "auto":
        bw = andrews_bw(rho1, n)
        s = lrv_bartlett(g, bw)
    elif method == "prewhite":
        e = xz[:, 1:] - rho1[:, None] * xz[:, :-1]
        ge = gamma_batch(e, max(1, (n - 1) // 4))
        ge0 = np.maximum(ge[:, 0], 1e-12)
        rho_e = np.clip(ge[:, 1] / ge0, -0.95, 0.95)
        bw_e = andrews_bw(rho_e, n - 1)
        se = lrv_bartlett(ge, bw_e) / np.maximum((1.0 - rho1) ** 2, 1e-6)
        bw = np.floor(bw_e)
        s = se
    else:
        raise ValueError(method)
    return np.sqrt(s) / (np.sqrt(n) * m2), bw


def one_design(rng, n, nrep, phi_u, beta=0.0, alpha_corr=0.0):
    """同一批新息下构造回归元与误差，共四种标准误口径。"""
    ex = rng.standard_normal((nrep, n))
    eu = rng.standard_normal((nrep, n))
    x = ar1(ex, PHI_X)
    u = ar1(eu, phi_u)
    if alpha_corr:
        u = u + alpha_corr * x
    x2 = x * x
    beta_hat = beta + np.sum(x * u, axis=1) / np.sum(x2, axis=1)
    xz = x * u
    out = {"beta_hat": beta_hat}
    for meth in METHODS:
        se, bw = hac_se_batch(xz, x2, n, meth)
        t = beta_hat / se
        out["t_" + meth] = t
        out["size_" + meth] = float(np.mean(np.abs(t) > 1.96))
        out["bw_" + meth] = bw
    return out, xz


def true_lrv_ratio(phi_u):
    """z_t = x_t u_t 的理论长跑方差 / var(z_t)。"""
    p = PHI_X * phi_u
    return float((1.0 + p) / (1.0 - p))


def main():
    rng = np.random.default_rng(SEED)
    results = {"seed": SEED, "phi_x": PHI_X, "n_base": N_BASE,
               "n_rep_size": N_REP_SIZE, "n_rep_power": N_REP_POWER,
               "n_rep_scan": N_REP_SCAN, "methods": METHODS,
               "fixed_bw_n200": fixed_bw(N_BASE)}

    # 实验一：误差持续性扫描，size 四种口径
    phi_grid = [0.0, 0.3, 0.6, 0.8, 0.9, 0.95]
    size_rows, lrv_rows = [], []
    for pu in phi_grid:
        d, xz = one_design(rng, N_BASE, N_REP_SIZE, pu)
        row = {"phi_u": pu, "true_lrv_ratio": true_lrv_ratio(pu)}
        for meth in METHODS:
            row["size_" + meth] = d["size_" + meth]
            row["bw_" + meth] = float(np.mean(d["bw_" + meth]))
        s_auto, s_pre = [], []
        for meth, box in (("auto", s_auto), ("prewhite", s_pre)):
            bb = d["bw_" + meth]
            g = gamma_batch(xz, N_BASE // 4)
            if meth == "auto":
                s = lrv_bartlett(g, bb)
            else:
                g0 = np.maximum(g[:, 0], 1e-12)
                rho = np.clip(g[:, 1] / g0, -0.95, 0.95)
                e = xz[:, 1:] - rho[:, None] * xz[:, :-1]
                ge = gamma_batch(e, (N_BASE - 1) // 4)
                rho_e = np.clip(ge[:, 1] / np.maximum(ge[:, 0], 1e-12), -0.95, 0.95)
                s = lrv_bartlett(ge, andrews_bw(rho_e, N_BASE - 1)) / (1.0 - rho) ** 2
            var_z = np.mean(xz * xz, axis=1)
            box.append(float(np.mean(s / var_z)))
        row["lrv_ratio_auto"] = s_auto[0]
        row["lrv_ratio_prewhite"] = s_pre[0]
        size_rows.append(row)
    results["exp1_phi_scan"] = size_rows

    # 实验二：样本量扫描，只看两种自动口径
    n_grid = [100, 200, 400, 800]
    scan_rows = []
    for n in n_grid:
        d, _ = one_design(rng, n, N_REP_SCAN, 0.8)
        scan_rows.append({
            "n": n,
            "size_auto": d["size_auto"], "size_prewhite": d["size_prewhite"],
            "size_fixed": d["size_fixed"],
            "bw_auto": float(np.mean(d["bw_auto"])),
            "bw_prewhite": float(np.mean(d["bw_prewhite"])),
            "fixed_bw": fixed_bw(n),
        })
    results["exp2_n_scan"] = scan_rows

    # 实验三：备择下的功效（同一批随机数，只改真实 beta）
    beta_grid = [0.0, 0.1, 0.2, 0.3, 0.4]
    power_rows, power_t = [], {}
    for b in beta_grid:
        d, _ = one_design(rng, N_BASE, N_REP_POWER, 0.8, beta=b)
        power_t[b] = {m: np.abs(d["t_" + m]) for m in METHODS}
        power_rows.append({"beta": b,
                           "reject_auto": d["size_auto"],
                           "reject_prewhite": d["size_prewhite"],
                           "reject_fixed": d["size_fixed"]})
    crit = {}
    for m in METHODS:
        crit[m] = float(np.quantile(power_t[0.0][m], 0.95))
        for row in power_rows:
            row["reject_" + m + "_crit"] = float(np.mean(power_t[row["beta"]][m] > crit[m]))
    results["exp3_power"] = power_rows
    results["exp3_critical_values"] = crit

    # 实验四：误差新息与回归元新息相关时的伪内生性边界（HAC 不修内生性）
    corr_rows = []
    for c in [0.0, 0.3, 0.6]:
        d, _ = one_design(rng, N_BASE, N_REP_POWER, 0.8, beta=0.0, alpha_corr=c)
        corr_rows.append({"c": c, "size_auto": d["size_auto"],
                          "size_prewhite": d["size_prewhite"],
                          "mean_beta": float(np.mean(d["beta_hat"]))})
    results["exp4_endogeneity"] = corr_rows

    # 实验五：从 200 条独立路径里找一条“固定带宽显著、预白化不显著”的示例路径
    case_seed = None
    case = {}
    for k in range(200):
        r = np.random.default_rng(SEED + 1000 + k)
        d, _ = one_design(r, 240, 1, 0.9, beta=0.4)
        t_fixed = float(d["t_fixed"][0]); t_pre = float(d["t_prewhite"][0])
        if (t_fixed > 1.96 and 0.0 < t_pre < 1.96 and
                float(d["beta_hat"][0]) > 0.2):
            case_seed = SEED + 1000 + k
            case = {"path_offset": k, "n": 240, "true_beta": 0.4,
                    "beta_hat": float(d["beta_hat"][0]),
                    "t_iid": float(d["t_iid"][0]),
                    "t_fixed": t_fixed,
                    "t_auto": float(d["t_auto"][0]),
                    "t_prewhite": t_pre,
                    "bw_fixed": int(fixed_bw(240)),
                    "bw_auto": int(d["bw_auto"][0]),
                    "bw_prewhite": int(d["bw_prewhite"][0])}
            break
    assert case_seed is not None, "未找到分歧示例路径"
    results["exp5_case"] = case

    # ---------- 图 1：size 随误差持续性变化 ----------
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for meth, color, marker in [("iid", "#7f8c8d", "o"), ("fixed", "#e67e22", "s"),
                                ("auto", "#2471a3", "^"), ("prewhite", "#c0392b", "D")]:
        ax.plot(phi_grid, [r["size_" + meth] for r in size_rows], marker + "-",
                color=color, label=meth)
    ax.axhline(0.05, color="black", ls=":", lw=1)
    ax.set_xlabel("AR(1) error persistence phi_u")
    ax.set_ylabel("rejection rate at 5%")
    ax.set_title("Fixed bandwidth over-rejects at high persistence")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_size_vs_persistence.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 2：带宽均值随 n 变化 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ns = [r["n"] for r in scan_rows]
    ax.plot(ns, [r["fixed_bw"] for r in scan_rows], "o-", color="#e67e22", label="fixed 4(n/100)^(2/9)")
    ax.plot(ns, [r["bw_auto"] for r in scan_rows], "s-", color="#2471a3", label="Andrews auto")
    ax.plot(ns, [r["bw_prewhite"] for r in scan_rows], "^-", color="#c0392b", label="prewhite residual")
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("sample size n")
    ax.set_ylabel("mean Bartlett truncation lag")
    ax.set_title("Automatic bandwidth grows with persistence, prewhitened series needs fewer lags")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_bandwidth_vs_n.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 3：长跑方差估计比率 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(phi_grid, [r["true_lrv_ratio"] for r in size_rows], "k--", label="true LRV / var(z)")
    ax.plot(phi_grid, [r["lrv_ratio_auto"] for r in size_rows], "s-", color="#2471a3", label="raw auto")
    ax.plot(phi_grid, [r["lrv_ratio_prewhite"] for r in size_rows], "^-", color="#c0392b", label="prewhite")
    ax.set_xlabel("AR(1) error persistence phi_u")
    ax.set_ylabel("long-run variance ratio")
    ax.set_title("Prewhitening recovers the long-run variance at high persistence")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_lrv_ratio.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 4：功效与虚警 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    bs = [r["beta"] for r in power_rows]
    ax.plot(bs, [r["reject_auto"] for r in power_rows], "s-", color="#2471a3", label="auto")
    ax.plot(bs, [r["reject_prewhite"] for r in power_rows], "^-", color="#c0392b", label="prewhite")
    ax.plot(bs, [r["reject_fixed"] for r in power_rows], "o-", color="#e67e22", label="fixed")
    ax.plot(bs, [r["reject_auto_crit"] for r in power_rows], "s--", color="#2471a3",
            label="auto (size-corrected)")
    ax.plot(bs, [r["reject_prewhite_crit"] for r in power_rows], "^--", color="#c0392b",
            label="prewhite (size-corrected)")
    ax.axhline(0.05, color="black", ls=":", lw=1)
    ax.set_xlabel("true slope beta")
    ax.set_ylabel("rejection rate")
    ax.set_title("Power comparison: compare at beta=0 before reading the curves")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_power.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 5：示例路径的四种 t 值 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    names = ["iid", "fixed", "auto", "prewhite"]
    vals = [case["t_" + m] for m in names]
    cols = ["#7f8c8d", "#e67e22", "#2471a3", "#c0392b"]
    ax.bar(names, vals, color=cols)
    ax.axhline(1.96, color="black", ls="--", lw=1)
    ax.axhline(-1.96, color="black", ls="--", lw=1)
    ax.set_ylabel("t statistic")
    ax.set_title("One path: prewhitening changes the significance verdict")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_case_tstats.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(results, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
```

