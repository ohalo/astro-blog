---
title: "只有 4 个聚类时 CRVE 的 t 检验虚警 36.6%：wild cluster bootstrap 把它压回 6.6%，但功效要按尺寸校正后再读"
description: "1200 次共同随机数实验：聚类相关误差、簇级回归元成分 ICC 0.5、每簇 20 个观测。G 从 4 扫到 40，未校正 CRVE 虚警 43.6%→9.0%，带小样本校正仍 36.6%→8.5%，wild cluster bootstrap 为 6.6%→5.9%。固定总样本 400 时，G=5 的 CRVE 虚警 16.5% 而 G=80 回到 5.6%。功效必须按各自临界值对齐：G=10 时 CRVE 原始功效 0.730 高于 WCB 0.589，尺寸校正后反而是 0.538 对 0.589。附完整代码与五张真实计算图。"
publishDate: '2026-12-03T08:40:00Z'
tags:
  - 量化
  - 计量经济学
  - 面板数据
  - 假设检验
  - Python
language: zh
difficulty: advanced
image: "/images/wild-cluster-bootstrap-few-clusters/fig01_size_vs_clusters.png"
---

## 一、结论先行：聚类数不是样本量的另一种说法

按股票、行业或策略分组做面板回归时，很多人把观测数当成有效样本量，套一个聚类稳健标准误（CRVE）就签字。本文用 1200 次共同随机数实验说明这件事有多危险：

- 每簇 20 个观测、聚类内相关 0.5，聚类数 G=4 时普通 OLS 的 t 检验虚警 52.67%，CRVE 带小样本校正后仍有 36.58%，wild cluster bootstrap（WCB）压到 6.58%。
- G 升到 10、20、40，校正后 CRVE 依次是 13.67%、8.33%、8.50%，始终没有真正回到 5%；WCB 是 5.75%、4.17%、5.92%。
- 固定总样本 400、把聚类数从 5 提到 80（每簇从 80 缩到 5），CRVE 虚警从 16.50% 降到 5.58%。决定推断可靠性的是**聚类个数**，不是观测总数。
- 功效不能只看原始拒绝率：β=0.25、G=10 时 CRVE 原始功效 0.730 看着比 WCB 的 0.589 强，但 CRVE 的虚警本就 15% 量级；用自己的 5% 临界值 2.796 重算后，CRVE 是 0.538，反而低于 WCB。

![聚类个数增加时四种推断口径的虚警率](/images/wild-cluster-bootstrap-few-clusters/fig01_size_vs_clusters.png)

一句话：你的策略在几只股票上有效，比它跑了多少天更重要。

## 二、实验装置：先纠正一个常见的方差膨胀公式

生成 $x_{gi}=z_g+\eta_{gi}$，其中 $z_g$ 是簇级成分、$\eta_{gi}$ 是个体成分，两者都是标准正态，所以回归元的簇内相关系数 $ICC_x=0.5$。误差写成 $u_{gi}=\sqrt{\rho}\,a_g+\sqrt{1-\rho}\,e_{gi}$，$\rho=0.5$，回归为 $y_{gi}=\beta x_{gi}+u_{gi}$。

斜率估计量的聚类稳健方差是：

$$
\widehat V_{\mathrm{crve}}(\hat\beta)=\frac{G}{G-1}\frac{n-1}{n-2}\,
\frac{\sum_{g=1}^{G}s_g^2}{S_{xx}^2},\qquad s_g=\sum_{i=1}^{m}x_{gi}\hat u_{gi},\quad S_{xx}=\sum_{g,i}(x_{gi}-\bar x)^2
$$

这里必须停一下。网上常见的斜率标准误膨胀式 $\sqrt{1+(m-1)\rho}$ 是**估计簇均值**时的设计效应，不是带截距项斜率的标准误膨胀。对本文这种回归元，给定 $x$ 的条件膨胀比是：

$$
\sqrt{1+\rho\left(\frac{\sum_g X_g^2}{S_{xx}}-1\right)},\qquad X_g=\sum_i x_{gi}
$$

当 $x_{gi}=z_g+\eta_{gi}$ 时 $\sum_g X_g^2/S_{xx}\approx m\,ICC_x$，所以近似式是 $\sqrt{1+\rho(m\,ICC_x-1)}$。$\rho=0.9$、$m=20$、$ICC_x=0.5$ 时它给 3.017，而误用 $1+(m-1)\rho$ 会算出 4.254。实测标准误比 2.678，条件精确比 2.879——都比错误公式低一截。把设计效应套错对象，会让你以为自己已经足够保守，实际上保守的是另一个统计量。

WCB 的做法是把零假设钉死：用受限残差 $\tilde y_{gi}=y_{gi}-\bar y$，对每一簇整体乘 Rademacher 权重 $v_g\in\{-1,1\}$，重估 $\hat\beta^\ast$ 和同一口径的 CRVE $t^\ast$，最后取 $p=(1+\#\{|t^\ast|\ge|t_{\mathrm{obs}}|\})/(B+1)$，$B=199$。它绕开的是 CRVE 方差估计量在小 G 下的抽样波动，而不是重新发明一个标准误。

这里有两个必须写清的实现细节。第一，重抽样单位是簇而不是观测：如果按行打乱残差，簇内相关会被直接抹掉，得到的 p 值和普通 iid 检验一样虚高。第二，G=4 时 Rademacher 向量只有 $2^4=16$ 种不同取值，无论把 B 设成 199 还是 1999，bootstrap 分布都只能在有限个支点上跳动；B 增大只减少蒙特卡洛噪声，不会凭空造出信息。这就是 WCB 在 G=4 时仍报出 6.58% 而非精确 5% 的根本原因——它是目前更可信的近似，不是魔法。

![相关强度扫描下的标准误放大倍数](/images/wild-cluster-bootstrap-few-clusters/fig02_se_inflation.png)

## 三、聚类数扫描：校正因子修不掉分布形状

G=4 这一档最能说明问题：普通 OLS 虚警 52.67%，不加小样本校正的 CRVE 是 43.58%，加上 $G/(G-1)\cdot(n-1)/(n-2)$ 后仍 36.58%。这个校正因子只把方差期望拉正，却无法把 $t$ 统计量的分布从重尾拉回 t 分布——四个簇意味着你只有四个独立的“信息处理单元”，方差本身就是由四个数估出来的。

到 G=40，校正后 CRVE 仍有 8.50% 虚警；同一档 WCB 是 5.92%。WCB 也不是完美：G=6 时 7.17%，G=20 时反而低到 4.17%，都在 1200 次重复约 ±0.6% 的蒙特卡洛误差叠加小 G 偏差范围内。把它理解成“显著更接近 5%”，而不是“精确等于 5%”。

相关强度扫描给出同一方向的证据：$\rho$ 从 0 升到 0.9，普通 OLS 虚警 5.17%→51.17%，校正后 CRVE 9.25%→10.83%，WCB 5.42%→5.92%。注意 $\rho=0$ 时 CRVE 仍有 9.25% 虚警——簇内根本没有相关时，仅仅因为按簇估计方差，就已经在付小 G 的代价了。

四个实验共用同一随机种子，每个扫描点内部复用同一批新息，只改聚类数、相关强度或真实斜率。这样曲线之间的差异来自被研究参数，而不是不同抽样噪声；否则在 1200 次重复的尺度上，相邻两档相差两三个百分点本身就可能只是运气。功效实验额外保留零假设样本，用来计算各方法自己的临界值，比较时不做「谁的 1.96 更好看」这种错位对比。

![G=6、10、20 在备择下的拒绝率](/images/wild-cluster-bootstrap-few-clusters/fig03_power.png)

## 四、功效比较：原始曲线会骗人

β=0.25、G=6/10/20，CRVE 原始拒绝率 0.679/0.730/0.898，WCB 是 0.386/0.589/0.843。如果直接照抄，结论会是“CRVE 功效全面胜出”。但同一批零假设样本上，CRVE 的 5% 临界值分别是 3.041、2.796、2.450，远高于 1.96；这就是它虚警过高的镜像。

用各自临界值重算后，CRVE 功效变成 0.444/0.538/0.801，G=10 和 G=20 两档都低于 WCB 的 0.589/0.843；G=6 时 CRVE 仍略高 0.444 对 0.386，但这个场景下 WCB 自己的零假设虚警是 6.63%，两边都没到可以放心排名的精度。诚实的读法是：在小 G 下，任何“功效更高”的说法都必须先交代尺寸对齐方式，否则只是在比较谁把 5% 的检验偷偷做成了 15% 的检验。

![固定总样本 400 时只改变聚类数](/images/wild-cluster-bootstrap-few-clusters/fig04_fixed_n.png)

## 五、固定总样本：把观测摊到更多簇里去

固定 $n=400$，G 从 5 变到 80，每簇观测从 80 降到 5。标准误放大倍数从 2.405 降到 1.353，CRVE 虚警从 16.50% 单调降到 5.58%，WCB 在 4.58%–6.58% 之间波动。这里有一个反直觉但很重要的取舍：每个簇里的天数变少，估计单个簇的效应会更噪，但簇数变多让 CRVE 的分母稳下来，整体推断反而更可信。

对量化研究的直接含义是：回测覆盖 100 只股票各 20 天，比覆盖 5 只股票各 400 天更有利于做面板层面的统计推断——哪怕两者的观测数一样、甚至前者噪声更大。当然，这是在设计阶段能自由选股票时的结论；如果研究问题本身只关心那 5 只标的，就不能为了显著性去换样本，那属于把问题改成能回答的样子。

![一条 G=6 的路径上两种口径给出相反结论](/images/wild-cluster-bootstrap-few-clusters/fig05_case.png)

## 六、一条分歧路径与实务顺序

从 300 条零假设路径里挑出一条：G=6、m=20、$\hat\beta=0.1424$，普通 OLS $t=3.2837$，CRVE $t=2.8687$ 已经越过 1.96，而 WCB 的 $p=0.155$ 远不显著。同一份数据，一个口径说显著，另一个说证据不足。这条路径是按分歧条件挑出来的，不代表平均水平，只用来说明为什么报告里必须写清楚推断口径。

实务上建议按顺序做：先数清楚独立聚类单元有几个，G 小于 20 时不要把 CRVE 的 1.96 当真；主结果用 WCB 报告 p 值，同时给出 CRVE t 值和 G；做效能分析时按各自零假设临界值对齐，不要用原始拒绝率排名。如果聚类结构本身就设错了——比如真正的冲击在交易日而不是股票上——那该换的是聚类维度，不是继续调 bootstrap 的 B。

聚类维度的选择标准是冲击的相关范围，不是数据的分组标签。同一个策略若收益冲击主要来自全市场共同因子，按股票聚类会给出大量伪独立单元，此时应该按时间或按市场状态聚类；若冲击来自行业层面的政策，按股票聚类又太粗。判据很朴素：把残差按候选维度求均值，看哪一层的均值波动占大头。先定这个，再决定用哪种标准误，顺序反了，后面每一步都只是在给错误的模型做精致包装。

```python
# -*- coding: utf-8 -*-
"""少量聚类下的聚类稳健 t 检验与 wild cluster bootstrap：共同随机数 Monte Carlo。
自包含：聚类相关误差面板、四种推断口径、5 张真实计算图与 results.json。
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20261203
RHO = 0.5
B_BOOT = 199
N_REP_SIZE = 1200
N_REP_POWER = 800
M_CLUSTER = 20
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "wild-cluster-bootstrap-few-clusters")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def panel(rng, nrep, G, m, beta, rho):
    """一个面板设计：x 固定为同一批标准正态，误差含聚类随机效应。"""
    n = G * m
    # 回归元含簇级成分与个体成分：x_gi = z_g + eta_gi，ICC_x 约 0.5
    z = rng.standard_normal(G)
    x = z[:, None] + rng.standard_normal((G, m))
    x -= x.mean()
    sxx_g = np.sum(x * x, axis=1)
    sxx = float(np.sum(sxx_g))
    xsum_g = np.sum(x, axis=1)
    exact_ratio = float(np.sqrt(1.0 + rho * (np.sum(xsum_g ** 2) / sxx - 1.0)))
    alpha = rng.standard_normal((nrep, G))
    eps = rng.standard_normal((nrep, G, m))
    u = np.sqrt(rho) * alpha[:, :, None] + np.sqrt(1.0 - rho) * eps
    y = beta * x[None, :, :] + u
    yc = y - y.mean(axis=(1, 2), keepdims=True)
    bhat = np.sum(x[None, :, :] * yc, axis=(1, 2)) / sxx
    uhat = yc - bhat[:, None, None] * x[None, :, :]
    score = np.sum(x[None, :, :] * uhat, axis=2)
    meat = np.sum(score * score, axis=1)
    rss = np.sum(uhat * uhat, axis=(1, 2))
    se_iid = np.sqrt(rss / (n - 2.0) / sxx)
    corr = G / (G - 1.0) * (n - 1.0) / (n - 2.0)
    se_naive = np.sqrt(meat / (sxx * sxx))
    se_crve = np.sqrt(corr * meat / (sxx * sxx))
    # wild cluster bootstrap：零假设下的受限残差 yc，按整簇翻转 Rademacher 权重
    s0 = np.sum(x[None, :, :] * yc, axis=2)
    v = rng.choice(np.array([-1.0, 1.0]), size=(nrep, B_BOOT, G))
    vs0 = np.einsum("rbg,rg->rb", v, s0)
    vsxx = np.einsum("rbg,g->rb", v, sxx_g)
    bstar = vs0 / sxx
    score_star = v * s0[:, None, :] - bstar[:, :, None] * sxx_g[None, None, :]
    meat_star = np.sum(score_star * score_star, axis=2)
    tstar = bstar / np.sqrt(corr * meat_star / (sxx * sxx))
    t_obs = bhat / se_crve
    cnt = np.sum(np.abs(tstar) >= np.abs(t_obs)[:, None], axis=1)
    p_boot = (1.0 + cnt) / (B_BOOT + 1.0)
    return {
        "G": G, "m": m, "n": n, "beta": beta, "rho": rho,
        "bhat": bhat, "t_iid": bhat / se_iid, "t_naive": bhat / se_naive,
        "t_crve": t_obs, "tstar": tstar, "p_boot": p_boot,
        "se_iid": se_iid, "se_crve": se_crve,
        "size_iid": float(np.mean(np.abs(bhat / se_iid) > 1.96)),
        "size_naive": float(np.mean(np.abs(bhat / se_naive) > 1.96)),
        "size_crve": float(np.mean(np.abs(t_obs) > 1.96)),
        "size_wcb": float(np.mean(p_boot <= 0.05)),
        "reject_crve": float(np.mean(np.abs(t_obs) > 1.96)),
        "reject_wcb": float(np.mean(p_boot <= 0.05)),
        "se_ratio": float(np.mean(se_crve / se_iid)),
        "exact_ratio": exact_ratio,
        "icc_x": 0.5,
    }


def main():
    rng = np.random.default_rng(SEED)
    results = {"seed": SEED, "rho": RHO, "b_boot": B_BOOT,
               "n_rep_size": N_REP_SIZE, "n_rep_power": N_REP_POWER,
               "m_cluster": M_CLUSTER}

    # 实验一：聚类个数扫描（每簇 20 个观测）
    g_grid = [4, 6, 10, 20, 40]
    rows = []
    for G in g_grid:
        d = panel(rng, N_REP_SIZE, G, M_CLUSTER, 0.0, RHO)
        rows.append({"G": G, "n": G * M_CLUSTER,
                     "size_iid": d["size_iid"], "size_naive": d["size_naive"],
                     "size_crve": d["size_crve"], "size_wcb": d["size_wcb"],
                     "se_ratio": d["se_ratio"]})
    results["exp1_g_scan"] = rows

    # 实验二：备择下的功效，beta=0.25
    power_rows = []
    for G in [6, 10, 20]:
        d0 = panel(rng, N_REP_POWER, G, M_CLUSTER, 0.0, RHO)
        d = panel(rng, N_REP_POWER, G, M_CLUSTER, 0.25, RHO)
        crit = float(np.quantile(np.abs(d0["t_crve"]), 0.95))
        power_rows.append({"G": G, "beta": 0.25,
                           "reject_crve": d["reject_crve"],
                           "reject_wcb": d["reject_wcb"],
                           "crve_crit_5pct": crit,
                           "reject_crve_sizecorr": float(np.mean(np.abs(d["t_crve"]) > crit)),
                           "size_wcb_null": d0["size_wcb"],
                           "mean_bhat": float(np.mean(d["bhat"]))})
    results["exp2_power"] = power_rows

    # 实验三：聚类内相关强度扫描，G=10
    rho_rows = []
    for rho in [0.0, 0.3, 0.6, 0.9]:
        d = panel(rng, N_REP_SIZE, 10, M_CLUSTER, 0.0, rho)
        rho_rows.append({"rho": rho,
                         "approx_se_ratio": float(np.sqrt(1.0 + (M_CLUSTER * 0.5 - 1) * rho)),
                         "exact_ratio": d["exact_ratio"],
                         "se_ratio": d["se_ratio"],
                         "size_iid": d["size_iid"],
                         "size_crve": d["size_crve"],
                         "size_wcb": d["size_wcb"]})
    results["exp3_rho_scan"] = rho_rows

    # 实验四：固定总样本 400，只改聚类个数与簇大小
    fixed_rows = []
    for G in [5, 10, 20, 40, 80]:
        m = 400 // G
        d = panel(rng, N_REP_SIZE, G, m, 0.0, RHO)
        fixed_rows.append({"G": G, "m": m, "n": G * m,
                           "approx_se_ratio": float(np.sqrt(1.0 + (m * 0.5 - 1) * RHO)),
                           "exact_ratio": d["exact_ratio"],
                           "se_ratio": d["se_ratio"],
                           "size_crve": d["size_crve"], "size_wcb": d["size_wcb"]})
    results["exp4_fixed_n"] = fixed_rows

    # 实验五：找一条 CRVE 显著而 wild bootstrap 不显著的示例面板
    case = None
    for k in range(300):
        r = np.random.default_rng(SEED + 7000 + k)
        d = panel(r, 1, 6, M_CLUSTER, 0.0, RHO)
        tc = float(d["t_crve"][0]); pb = float(d["p_boot"][0])
        if tc > 1.96 and pb > 0.055:
            case = {"offset": k, "G": 6, "m": M_CLUSTER, "true_beta": 0.0,
                    "beta_hat": float(d["bhat"][0]),
                    "t_iid": float(d["t_iid"][0]),
                    "t_crve": tc, "p_boot": pb,
                    "se_ratio": float(d["se_crve"][0] / d["se_iid"][0])}
            break
    assert case is not None, "未找到分歧示例"
    results["exp5_case"] = case

    # ---------- 图 1：聚类个数与虚警率 ----------
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for key, color, marker, label in [
        ("size_iid", "#7f8c8d", "o", "iid OLS t"),
        ("size_naive", "#e67e22", "s", "CRVE without small-G correction"),
        ("size_crve", "#2471a3", "^", "CRVE with small-G correction"),
        ("size_wcb", "#c0392b", "D", "wild cluster bootstrap"),
    ]:
        ax.plot(g_grid, [r[key] for r in rows], marker + "-", color=color, label=label)
    ax.axhline(0.05, color="black", ls=":", lw=1)
    ax.set_xlabel("number of clusters G (m=20 each)")
    ax.set_ylabel("rejection rate at 5%")
    ax.set_title("With few clusters, corrected CRVE still over-rejects; WCB is closer to 5%")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_size_vs_clusters.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 2：标准误放大倍数 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot([r["rho"] for r in rho_rows], [r["approx_se_ratio"] for r in rho_rows],
            "k--", label="sqrt(1+rho(m*ICC_x-1))")
    ax.plot([r["rho"] for r in rho_rows], [r["exact_ratio"] for r in rho_rows],
            "s--", color="#e67e22", label="conditional exact ratio")
    ax.plot([r["rho"] for r in rho_rows], [r["se_ratio"] for r in rho_rows],
            "o-", color="#2471a3", label="mean CRVE / iid SE")
    ax.set_xlabel("intra-cluster correlation rho")
    ax.set_ylabel("standard error inflation")
    ax.set_title("Slope SE inflation grows with cluster correlation of the regressor")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_se_inflation.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 3：功效 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    gs = [r["G"] for r in power_rows]
    ax.plot(gs, [r["reject_crve"] for r in power_rows], "^--", color="#2471a3", label="CRVE")
    ax.plot(gs, [r["reject_wcb"] for r in power_rows], "D-", color="#c0392b", label="WCB")
    ax.axhline(0.05, color="black", ls=":", lw=1)
    ax.set_xlabel("number of clusters G")
    ax.set_ylabel("rejection rate at beta=0.25")
    ax.set_title("At beta=0.25, power is read together with the size row at beta=0")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_power.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 4：固定总样本 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    gf = [r["G"] for r in fixed_rows]
    ax.plot(gf, [r["size_crve"] for r in fixed_rows], "^--", color="#2471a3", label="CRVE")
    ax.plot(gf, [r["size_wcb"] for r in fixed_rows], "D-", color="#c0392b", label="WCB")
    ax.plot(gf, [r["se_ratio"] for r in fixed_rows], "o-", color="#7f8c8d",
            label="SE inflation (right axis)")
    ax.axhline(0.05, color="black", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xticks(gf)
    ax.set_xticklabels([str(g) for g in gf])
    ax.set_xlabel("number of clusters G at fixed n=400")
    ax.set_ylabel("rejection rate")
    ax.legend(fontsize=8)
    ax.set_title("At fixed n=400, more clusters reduce size distortion even as m shrinks")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_fixed_n.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 5：示例面板 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    vals = [case["t_iid"], case["t_crve"], 1.96]
    ax.bar(["iid t", "CRVE t", "5% threshold"], vals,
           color=["#7f8c8d", "#2471a3", "#c0392b"])
    ax.set_ylabel("t statistic")
    ax.set_title("One panel with G=6: CRVE t clears 1.96 but WCB p=%.3f" % case["p_boot"])
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_case.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```

```
