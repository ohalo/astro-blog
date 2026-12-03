---
title: "600 个观测该怎么分配？Fisher 信息给出的斜率最优采样是 1% 下跌 / 33% 平静 / 66% 上涨，等权分配多付 16.7% 方差"
description: "三种行情状态下的异方差线性模型，噪声标准差 2.0/0.5/1.0。在单纯形网格上求 D、A、c 最优设计：c 最优把 66% 预算给上涨状态、33% 给平静状态，斜率方差 0.0009375，等权是 0.0010938；代价是截距方差涨到 A 最优的 1.594 倍。2000 次 Monte Carlo 显示已知异方差的 WLS 覆盖率 94.35%–94.90%，忽略异方差的 OLS 只有 90.35%–94.60%。误设噪声结构会让设计多付 11.1% 的斜率方差。附完整代码与五张真实计算图。"
publishDate: '2026-12-03T08:50:00Z'
tags:
  - 量化
  - 试验设计
  - 信息矩阵
  - 统计推断
  - Python
language: zh
difficulty: advanced
image: "/images/fisher-information-optimal-design/fig01_weights.png"
---

## 一、结论先行：观测数相同，信息量可以差很多

回测或实验预算固定时，常见做法是按自然出现频率采样，或者干脆三种行情各占三分之一。本文用一个异方差线性模型说明：在已知各状态噪声水平的前提下，分配方式确实能改变斜率估计的精度，但收益没有想象中那么大，而且一定会从别处付账。

- 三种状态 $x=-2,0,2$（下跌、平静、上涨），噪声标准差 $2.0,0.5,1.0$，预算 600 个观测。等权分配时斜率方差 0.0010938；c 最优分配（1%、33%、66%）降到 0.0009375，等权相对效率只有 0.857。
- 代价是截距：c 最优的截距方差是 A 最优设计的 1.594 倍。同一份预算不可能同时把斜率和截距都压到最低。
- 2000 次重复里，按已知异方差做 WLS 的名义 95% 区间覆盖率 94.35%–94.90%；忽略异方差用 OLS 的覆盖率只有 90.35%–94.60%，且随设计变化。
- 如果连噪声结构都估错——按同方差假设挑出 50%/0%/50% 的设计——真实斜率方差比按真结构挑的设计高 11.1%。

![五种设计在三种行情状态下的预算分配](/images/fisher-information-optimal-design/fig01_weights.png)

一句话：先明确你要估计的是斜率还是预测水平，再谈采样分配。

## 二、实验装置：信息矩阵怎么写

模型是 $y=\alpha+\beta x+\varepsilon$，$\varepsilon$ 在三个 $x$ 取值上的标准差分别为 2.0、0.5、1.0。给定分配权重 $w=(w_{-2},w_0,w_2)$，参数 $\theta=(\alpha,\beta)$ 的 Fisher 信息矩阵为：

$$
I(w)=n\sum_{j=1}^{3}\frac{w_j}{\sigma_j^2}
\begin{pmatrix}1 & x_j\\ x_j & x_j^2\end{pmatrix}
$$

由 Cramér–Rao 下界，斜率估计的方差下界是 $(I^{-1})_{22}$。把信息矩阵按定义展开，这个量可以写成 $n\sum_j w_j(x_j-\mu_w)^2/\sigma_j^2$，其中 $\mu_w=\sum_j w_jx_j$ 是加权设计中心。这就是斜率的“有效杠杆”：一个点的贡献既看它离中心多远，也看它自己有多吵。三种准则各有取向：D 最优最大化 $\det I$，A 最优最小化 $\operatorname{tr}(I^{-1})$，c 最优只最小化 $(I^{-1})_{22}$。本文在步长 0.01 的单纯形网格上穷举求解，避免解析一阶条件在两个约束边界上漏解。

网格法还有一个好处：它把约束边界直接暴露出来。D 最优解落在 $(0,0.50,0.50)$，A 最优落在 $(0,0.53,0.47)$，两个解都不给高噪声的下跌状态任何预算；c 最优则给下跌状态留了 1% 的细小额，把剩余部分压向上涨状态。如果只解无约束一阶条件，很可能得到负权重这种无法执行的答案，然后再手工截断——那已经不是最优解，只是可行解。

直觉上，$x=0$ 这个点对斜率没有直接杠杆，因为它的 $(x-\bar x)^2$ 贡献为零；但它噪声极小，能把加权后的 $\bar x$ 拉低，从而放大 $x=2$ 一侧的杠杆。最终 c 最优解给 $x=0$ 留了 33% 预算，只给 $x=-2$ 留 1%——高噪声的下跌状态几乎被放弃，不是因为它不重要，而是因为它对斜率的单位信息太贵。

![各设计的斜率方差与截距方差](/images/fisher-information-optimal-design/fig02_variances.png)

## 三、方差对比：最优只比朴素方案好一点

五种设计里，c 最优斜率标准误 0.03062，朴素 40%/20%/40% 是 0.03110，D 最优 0.03227，A 最优 0.03291，等权 0.03307。换成方差，c 最优 0.0009375 对等权 0.0010938——相对效率 0.857，也就是等权多付 16.7% 的方差，标准差只多 8.0%。

另一边，截距方差从 A 最优的 0.0007862 升到 c 最优的 0.0012532，涨了 59.4%。如果你的研究问题是「市场整体漂移有多大」，c 最优设计等于主动把预算挪走。D 最优在两者间折中：斜率方差 0.0010417（效率 0.900），截距方差 0.0008333（只比 A 最优高 6%）。

这组数字要点醒一个常见误解：最优设计不是一个设计，而是一族设计，目标函数换了，答案就换了。把 c 最优权重当成普适配方，等于把「我要估斜率」这个前提偷偷推广到所有问题。

![名义 95% 区间的实际覆盖率](/images/fisher-information-optimal-design/fig03_coverage.png)

## 四、覆盖率检验：设计对了，估计口径也不能错

蒙特卡洛用真实噪声生成 2000 次样本，同一批数据分别按已知异方差做 WLS、按普通同方差做 OLS。WLS 的覆盖率是 94.80%（等权）、94.60%（朴素）、94.90%（D）、94.90%（A）、94.35%（c 最优），围绕 95% 的波动符合 2000 次重复的蒙特卡洛误差；对应估计量标准差 0.03291 与理论 0.03307、0.03067 与 0.03062 逐项吻合，说明信息矩阵算出来的下界在这里确实可达。

OLS 就没这么整齐：等权设计只有 90.35%，朴素 91.75%，c 最优 93.10%。尤其 c 最优下 OLS 平均标准误 0.03628 比 WLS 的 0.03062 还大，覆盖率却更低——因为 OLS 把高噪声的下跌状态与低噪声的平静状态当成同等可靠，估计量本身的方差被抬上去了，标准误公式却没能如实反映这一点。设计阶段选得再好，估计阶段用错权重照样把优势吐回去。

![预算从 75 增到 1200 时的标准误](/images/fisher-information-optimal-design/fig04_budget.png)

## 五、误设代价与预算速率

按同方差假设做 D 最优，网格搜索给出 50%/0%/50%——把预算平均分给两个端点、彻底跳过平静状态。把真实噪声结构代回去，这个设计的斜率方差是 0.0010417，而按真结构挑的 c 最优是 0.0009375，比值 1.111。这是 11.1% 的精度损失，不算灾难，但足以吃掉「加一点样本」带来的改善。

固定 c 最优比例，把预算从 75 扫到 1200：理论标准误从 0.08660 降到 0.02165，蒙特卡洛标准差从 0.08913 降到 0.02215，覆盖率始终在 94.58%–95.83%。这条 $1/\sqrt n$ 曲线验证了信息矩阵的尺度性质；它也说明小样本下的偏差不是设计比例错了，而是 75 个观测只够在上涨状态放 51 个、平静状态 24 个、下跌状态 0 个，端点信息本身不稳定。

![一条样本上斜率与截距置信区间的取舍](/images/fisher-information-optimal-design/fig05_ci_tradeoff.png)

## 六、一条样本的取舍与适用边界

固定随机种子生成一组样本，真斜率 0.15。c 最优设计的 $\hat\beta=0.1338$、斜率置信区间宽 0.1200，是最窄的；A 最优设计 $\hat\beta=0.1221$、区间宽 0.1290，但它的截距区间宽只有 0.1099，明显优于 c 最优的 0.1388。这一条样本不代表平均表现，只是把同一批预算下的取舍具体化。

方法有三个硬前提：噪声水平已知或能可靠估计、模型形式正确、采样权重可以实际执行。实盘里「上涨状态多采一点」往往意味着主动挑日子，样本不再代表未来分布；这时最优设计改善的是参数估计精度，不是策略收益。更稳妥的用法是把它当敏感性工具：先按等权报告，再用 c 最优和 D 最优各跑一遍，如果结论翻转，就说明样本分配本身是结论的一部分，必须写进报告。

还有一层取舍值得单独说：D 最优最大化的是参数联合置信椭球的体积倒数，$\det I$ 随预算按 $n^2$ 增长；A 最优最小化的是参数方差之和，它按 $1/n$ 收缩。两者优化的不是一个尺度，因此排名会随参数化方式变化——把 $x$ 整体放大或缩小、把截距换成另一种基准，A 准则的结果可能变，D 准则相对更稳健。本文固定三类行情的编码为 $-2,0,2$，所有数字都绑定在这个编码上；换编码后要重新跑网格搜索，不能照抄权重。

```python
# -*- coding: utf-8 -*-
"""Fisher 信息下的最优试验设计：异方差行情状态下的斜率采样分配。
自包含：D/A/c 最优权重网格搜索、Monte Carlo 覆盖、误设代价、5 张真实图与 results.json。
"""
import os
import json
import itertools
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20261203
N_BUDGET = 600
N_REP = 2000
ALPHA = 0.0
BETA = 0.15
XS = np.array([-2.0, 0.0, 2.0])
SIG = np.array([2.0, 0.5, 1.0])
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "fisher-information-optimal-design")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def info_matrix(w, sig, n=N_BUDGET):
    """三个设计点的 Fisher 信息矩阵，参数顺序 (alpha, beta)。"""
    w = np.asarray(w, dtype=float)
    mat = np.zeros((2, 2))
    for wi, x, s in zip(w, XS, sig):
        a = np.array([1.0, x])
        mat += (wi / s ** 2) * np.outer(a, a)
    return n * mat


def measures(w, sig, n=N_BUDGET):
    mat = info_matrix(w, sig, n)
    det = float(np.linalg.det(mat))
    inv = np.linalg.inv(mat) if det > 1e-12 else np.full((2, 2), np.inf)
    return {"det": det, "var_alpha": float(inv[0, 0]),
            "var_beta": float(inv[1, 1])}


def grid_optimal(sig, step=0.01):
    """在单纯形网格上找 D / A / c 最优权重。"""
    best = {"D": (-1.0, None), "A": (np.inf, None), "C": (np.inf, None)}
    k = int(round(1.0 / step))
    for i in range(k + 1):
        for j in range(k + 1 - i):
            w = np.array([i / k, j / k, (k - i - j) / k])
            m = measures(w, sig)
            if m["det"] <= 0:
                continue
            if m["det"] > best["D"][0]:
                best["D"] = (m["det"], w)
            tr = m["var_alpha"] + m["var_beta"]
            if tr < best["A"][0]:
                best["A"] = (tr, w)
            if m["var_beta"] < best["C"][0]:
                best["C"] = (m["var_beta"], w)
    return {key: val[1] for key, val in best.items()}


def mc_design(rng, w, n, nrep, beta=BETA, sig=SIG):
    """已知异方差结构下的 WLS 与忽略异方差的 OLS：估计量标准差与覆盖率。"""
    counts = np.floor(n * np.asarray(w)).astype(int)
    counts[-1] = n - counts[:2].sum()
    s2 = sig ** 2
    s0 = float(np.sum(counts / s2))
    s1 = float(np.sum(counts * XS / s2))
    s2sum = float(np.sum(counts * XS ** 2 / s2))
    o0 = float(n)
    o1 = float(np.sum(counts * XS))
    o2 = float(np.sum(counts * XS ** 2))
    det_w = s0 * s2sum - s1 ** 2
    det_o = o0 * o2 - o1 ** 2
    se_wls = float(np.sqrt(s0 / det_w))
    y = []
    for ni, x, s in zip(counts, XS, sig):
        y.append(ALPHA + beta * x + s * rng.standard_normal((nrep, ni)))
    t0 = sum(np.sum(yi, axis=1) / si2 for yi, si2 in zip(y, s2))
    t1 = sum(np.sum(yi * x, axis=1) / si2 for yi, x, si2 in zip(y, XS, s2))
    t0_o = sum(np.sum(yi, axis=1) for yi in y)
    t1_o = sum(np.sum(yi * x, axis=1) for yi, x in zip(y, XS))
    bhat_w = (s0 * t1 - s1 * t0) / det_w
    bhat_o = (o0 * t1_o - o1 * t0_o) / det_o
    resid = []
    for yi, x in zip(y, XS):
        resid.append(yi - ALPHA - bhat_o[:, None] * x)
    rss = sum(np.sum(ri ** 2, axis=1) for ri in resid)
    se_ols = np.sqrt(rss / (n - 2.0) * o0 / det_o)
    return {"counts": counts.tolist(),
            "sd_wls": float(np.std(bhat_w)), "se_wls": se_wls,
            "mean_bhat": float(np.mean(bhat_w)),
            "cover_wls": float(np.mean(np.abs(bhat_w - beta) <= 1.96 * se_wls)),
            "cover_ols": float(np.mean(np.abs(bhat_o - beta) <= 1.96 * se_ols)),
            "se_ols_mean": float(np.mean(se_ols))}


def main():
    rng = np.random.default_rng(SEED)
    opt = grid_optimal(SIG)
    designs = {
        "equal": np.array([1 / 3, 1 / 3, 1 / 3]),
        "naive": np.array([0.4, 0.2, 0.4]),
        "D": opt["D"], "A": opt["A"], "C": opt["C"],
    }
    labels = list(designs)
    results = {"seed": SEED, "n_budget": N_BUDGET, "n_rep": N_REP,
               "x_points": XS.tolist(), "sigma_true": SIG.tolist(),
               "alpha": ALPHA, "beta": BETA,
               "designs": {k: v.tolist() for k, v in designs.items()}}

    # 实验一：各设计的信息量与方差
    rows = []
    for name, w in designs.items():
        m = measures(w, SIG)
        rows.append({"design": name, "det": m["det"],
                     "var_alpha": m["var_alpha"], "var_beta": m["var_beta"],
                     "se_beta": float(np.sqrt(m["var_beta"]))})
    ref = next(r["var_beta"] for r in rows if r["design"] == "C")
    for r in rows:
        r["c_efficiency"] = ref / r["var_beta"]
        r["var_alpha_ratio"] = r["var_alpha"] / next(x["var_alpha"] for x in rows if x["design"] == "A")
    results["exp1_information"] = rows

    # 实验二：已知异方差与忽略异方差的 Monte Carlo 覆盖
    mc_rows = []
    for name, w in designs.items():
        d = mc_design(rng, w, N_BUDGET, N_REP)
        d["design"] = name
        d["theory_se"] = float(np.sqrt(next(x["var_beta"] for x in rows if x["design"] == name)))
        mc_rows.append(d)
    results["exp2_montecarlo"] = mc_rows

    # 实验三：用同方差假设选设计的代价
    wrong_opt = grid_optimal(np.ones(3))
    wrong_w = wrong_opt["D"]
    wrong_true = measures(wrong_w, SIG)
    right_true = measures(designs["C"], SIG)
    results["exp3_misspec"] = {
        "wrong_assumed_sigma": [1.0, 1.0, 1.0],
        "wrong_design": wrong_w.tolist(),
        "wrong_true_var_beta": wrong_true["var_beta"],
        "right_design": designs["C"].tolist(),
        "right_true_var_beta": right_true["var_beta"],
        "var_ratio": wrong_true["var_beta"] / right_true["var_beta"],
        "wrong_true_det": wrong_true["det"],
    }

    # 实验四：预算扫描，c 最优设计的标准误是否按 1/sqrt(n) 下降
    scan_rows = []
    for n in [75, 150, 300, 600, 1200]:
        d = mc_design(rng, designs["C"], n, 1200)
        theory = float(np.sqrt(measures(designs["C"], SIG, n)["var_beta"]))
        scan_rows.append({"n": n, "theory_se": theory,
                          "sd_wls": d["sd_wls"], "cover_wls": d["cover_wls"],
                          "counts": d["counts"]})
    results["exp4_budget"] = scan_rows

    # 实验五：同一批预算下一条样本的斜率与截距置信区间
    r = np.random.default_rng(SEED + 99)
    case_rows = []
    for name, w in designs.items():
        d = mc_design(r, w, N_BUDGET, 1, beta=BETA)
        m = measures(w, SIG)
        se_b = float(np.sqrt(m["var_beta"]))
        se_a = float(np.sqrt(m["var_alpha"]))
        bb = float(np.mean(d["sd_wls"]) * 0 + d["mean_bhat"])
        case_rows.append({"design": name, "beta_hat": bb, "se_beta": se_b,
                          "beta_ci_width": 2 * 1.96 * se_b,
                          "se_alpha": se_a, "alpha_ci_width": 2 * 1.96 * se_a})
    results["exp5_case"] = case_rows

    # ---------- 图 1：设计权重 ----------
    fig, ax = plt.subplots(figsize=(9, 4.8))
    width = 0.15
    colors = ["#7f8c8d", "#e67e22", "#2471a3", "#8e44ad", "#c0392b"]
    for k, (name, color) in enumerate(zip(labels, colors)):
        pos = np.arange(3) + (k - 2) * width
        ax.bar(pos, designs[name], width, color=color, label=name)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(["x=-2 stress", "x=0 calm", "x=2 up"])
    ax.set_ylabel("share of budget")
    ax.set_title("Slope-optimal design sends most budget to the low-noise up state")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_weights.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 2：信息量与方差 ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    axes[0].bar(labels, [r["var_beta"] for r in rows], color=colors)
    axes[0].set_ylabel("Var(beta hat)")
    axes[0].set_title("Slope variance: c-optimal is the floor")
    axes[1].bar(labels, [r["var_alpha"] for r in rows], color=colors)
    axes[1].set_ylabel("Var(alpha hat)")
    axes[1].set_title("Intercept variance: c-optimal pays for it")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=20)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_variances.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 3：覆盖率 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    xp = np.arange(len(labels))
    ax.plot(xp, [r["cover_wls"] for r in mc_rows], "o-", color="#2471a3", label="WLS, known variance")
    ax.plot(xp, [r["cover_ols"] for r in mc_rows], "s--", color="#c0392b", label="OLS, ignores heteroskedasticity")
    ax.axhline(0.95, color="black", ls=":", lw=1)
    ax.set_xticks(xp)
    ax.set_xticklabels(labels)
    ax.set_ylabel("coverage of nominal 95% CI")
    ax.set_title("WLS keeps nominal coverage; OLS coverage is lower and design-dependent")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_coverage.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 4：预算扫描 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ns = [r["n"] for r in scan_rows]
    ax.plot(ns, [r["theory_se"] for r in scan_rows], "k--", label="theory 1/sqrt(I)")
    ax.plot(ns, [r["sd_wls"] for r in scan_rows], "o-", color="#2471a3", label="Monte Carlo SD")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("observation budget n")
    ax.set_ylabel("slope standard error")
    ax.set_title("The c-optimal design follows the 1/sqrt(n) rate")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_budget.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 5：一条样本上的置信区间 ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=False)
    for ax, key, true, title in [
        (axes[0], "beta", BETA, "Slope CI width"),
        (axes[1], "alpha", ALPHA, "Intercept CI width"),
    ]:
        vals = [(r[key + "_hat"], r[key + "_ci_width"]) if key == "beta"
                else (None, r["alpha_ci_width"]) for r in case_rows]
        for k, r in enumerate(case_rows):
            est = r["beta_hat"] if key == "beta" else ALPHA
            w = r[key + "_ci_width"]
            ax.errorbar(est, k, xerr=w / 2, fmt="o", color=colors[k], capsize=4)
        ax.axvline(true, color="black", ls=":", lw=1)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_ci_tradeoff.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```

```
