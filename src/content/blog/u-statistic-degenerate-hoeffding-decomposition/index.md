---
title: "核改成 (x−c)(y−c)，c 一旦归零普通自助拒绝率从 5% 掉到 0：退化 U 统计量的 Hoeffding 分解账本"
description: "n=200、500 次共同随机数、B=199：退化 U 统计量下 chi2 极限拒绝率 4.4%、符号翻转 4.8%，普通自助与一阶 t 近似都是 0%；样本量 50 到 800 全部如此。均值平移 0.3 时 chi2 功效 98.8%，自助只有 55.0%；换成非退化 c=-1 后两者回到 5.2% 与 4.8%。附五张真实计算图与完整脚本。"
publishDate: '2026-12-08T10:20:00Z'
tags:
  - 量化
  - U统计量
  - Hoeffding分解
  - 自助法
  - 假设检验
  - Python
language: zh
difficulty: advanced
image: "/images/u-statistic-degenerate-hoeffding-decomposition/fig02_null_distribution.png"
---

## 一、结论先行：退化点前后是两套统计

二阶 U 统计量的渐近分布由 Hoeffding 分解的一阶投影方差 $\zeta_1$ 决定。一阶项存在时，$\sqrt n(U-\theta)$ 收敛到正态；一阶项消失时，极限变成加权 $\chi^2$  mixture。很多实现把普通自助当通用校准器，在退化点上就会静默失效。

本文固定核 $h(x,y)=(x-c)(y-c)$、$x\sim N(\mu,1)$，检验 $H_0:\mu=0$。此时 $\theta=(\mu-c)^2=c^2$，一阶投影方差 $\zeta_1=c^2$，所以 c=0 是唯一的退化点。500 次共同随机数、B=199 的结论是：

- 退化零假设下 n=50/100/200/400/800，$\chi^2$ 极限检验拒绝率 **5.6%/3.8%/4.4%/3.4%/4.8%**，符号翻转 **5.6%/4.8%/4.8%/3.6%/6.0%**；普通自助和一阶 t 近似**全部 0%**。
- 自助不是「虚警高」，而是几乎从不拒绝。均值平移 0.2 时 $\chi^2$ 功效 **79.8%**、自助只有 **12.8%**；平移 0.3 时是 **98.8% 对 55.0%**。
- c 改成 −1 后一阶项回来：两者在零假设下拒绝率 **5.2% 与 4.8%**，平移 0.3 的功效 **99.6% 与 99.2%**。同一个实现，只是核不同，命运完全不同。
- 失效原因看得见：退化下 $nU+1$ 的分布是 $\chi^2_1$，n=200 时实测均值 **−0.0015**、方差 **1.9437**、95 分位 **2.8101**，理论临界值 2.841；而同一批样本的自助分布 95 分位 **5.05**、标准差 **2.03**，真值只有 **2.905** 和 **1.451**。

一句话：Hoeffding 分解不是理论摆设，它直接告诉你该用哪种临界值。

![一阶投影方差随 c 变化，c=0 时归零](/images/u-statistic-degenerate-hoeffding-decomposition/fig01_hoeffding_projection.png)

## 二、实验设置：四种校准吃同一批数据

核取 $h(x,y)=(x-c)(y-c)$，其 U 统计量有闭式

$$
U=\frac{\bigl(\sum_i(x_i-c)\bigr)^2-\sum_i(x_i-c)^2}{n(n-1)}.
$$

Hoeffding 分解把 $U-\theta$ 写成一阶和二阶两部分：一阶投影 $h_1(x)=-cx$（在 $\mu=0$ 时），方差 $\zeta_1=c^2$；二阶核 $h_2(x,y)=xy$，方差 $\zeta_2=1$。U 的渐近方差是 $4\zeta_1/n+2\zeta_2/(n(n-1))$。c=0 时第一项消失，$nU$ 收敛到 $Z^2-1$，不再是正态。

四种校准分别是：退化点用 $nU+1>\chi^2_{1,0.95}=3.841$ 的极限检验；普通自助重抽 n 个观测、用 $U^*-U$ 的 95 分位做临界值；一阶 t 近似只估一阶投影方差；符号翻转在对称零假设下随机给每个观测加正负号，用 $\pm x_i$ 重算统计量。所有方法在每个重复里共享同一批 x、同一组重抽样索引，只换校准规则。

## 三、退化点长什么样

第一张图用 60 次重复估一阶投影方差：c=0/0.1/0.25/0.5/0.75/1 时经验值 **0.0027/0.0120/0.0606/0.2466/0.5599/0.9977**，对应理论 $c^2$ 的 **0/0.01/0.0625/0.25/0.5625/1**。除了退化为零的那一点，分解账本对得很齐。

零分布图更直观：1200 次重复，n=50 时 nU 的均值 **−0.0674**、方差 **1.6908**、95 分位 **2.5508**；n=200 时均值 **−0.0015**、方差 **1.9437**、95 分位 **2.8101**。两条直方都明显右偏，和 $\chi^2_1-1$ 的密度曲线贴合，临界值 2.841 给出的拒绝率是 **4.17% 与 4.83%**。这不是正态近似能用两阶矩修好的形状问题。

![退化零分布与卡方极限对照](/images/u-statistic-degenerate-hoeffding-decomposition/fig02_null_distribution.png)

## 四、失效的是校准，不是统计量

样本量从 50 扫到 800，$\chi^2$ 与符号翻转的拒绝率始终在 3.4%–6.0% 之间，自助与一阶 t 近似则是清一色 0%。一阶 t 近似失灵很好理解：c=0 时一阶投影本身量级只有 $O(1/n)$，估出的标准误极小，而 U 的有限样本中心在 −1/n 附近，统计量长期落在负半轴，右尾检验永远不会响。

自助失灵的原因更隐蔽。重抽样从经验分布抽出的样本均值 $\hat\mu$ 不为零，于是 $U^*$ 自带一个 $\hat\mu^2/(n-1)$ 的正向抬升；把 $U^*-U$ 的 95 分位当临界值，就把观测值推到了分布左尾。实测自助自己估出的 $n\operatorname{Var}(U^*-U)$ 中位数在 **3.60–4.15**，而退化极限的真实方差是 **2**，自助把尺度也放大了。

![四种校准在零假设下的拒绝率](/images/u-statistic-degenerate-hoeffding-decomposition/fig03_null_rejection.png)

同一批数据上的形状对比更清楚：某次 n=200 的抽样里观测 $nU=-0.624$，自助 95 分位是 **5.05**、标准差 **2.03**；真实零分布 95 分位只有 **2.905**、标准差 **1.451**。自助把临界值抬到了真值要求的两倍左右，拒绝率归零就不奇怪了。

![自助分布与真实零分布的形状对比](/images/u-statistic-degenerate-hoeffding-decomposition/fig04_bootstrap_shape.png)

## 五、功效与非退化对照

把真实均值从 0 推到 0.3，n=200：$\chi^2$ 检验功效依次 **4.6%/12.8%/27.0%/79.8%/98.8%**（对应平移 0/0.05/0.1/0.2/0.3），符号翻转 **4.6%/13.6%/26.8%/79.0%/98.6%**，两者几乎重合。自助从 0% 慢慢爬到 **55.0%**，在中等信号下明显缺席。这里符号翻转之所以有效，是因为正态零假设关于 0 对称；这一步是额外假设，不是白拿的。

换成 c=−1：零假设下 $\chi^2$ 极限（此时用一阶正态近似）与自助拒绝率 **5.2%/4.8%**，平移 0.3 时功效 **99.6%/99.2%**。非退化情形下普通自助完全称职。注意此时符号翻转不适用——核 $(x+1)(y+1)$ 在变号后不是同一个检验，文中没有把它画进这张图。

![功效曲线与非退化对照](/images/u-statistic-degenerate-hoeffding-decomposition/fig05_power_and_nondegenerate.png)

## 六、落地清单

先算一阶投影方差，再决定校准方式。这一步成本很低：一阶投影是对每个 i 求其余 n−1 个核值的均值，再用闭式 U 减去即可，复杂度仍是 O(n²)，对几千个观测的日内样本完全可以接受。真正要盯的不是它的绝对值，而是它随样本量翻倍的走向：稳定说明一阶项活着，持续缩小说明你已经站在退化点上。实战中可以先用 $h_{1i}=\frac{1}{n-1}\sum_{j\ne i}h(x_i,x_j)-U$ 的样本方差估 $\zeta_1$：如果它随 n 增大稳定在正量级，用正态近似和普通自助都合理；如果它随 n 收缩到零附近，就按退化情形处理，用 $\chi^2$ 极限或对称假设下的符号翻转。第二，退化情形下别拿「自助没报」当作没信号，本文里它对 0.3 的平移仍有 45% 漏检。第三，$\chi^2$ 检验是右尾检验，因为 $U$ 估的是 $\mu^2$，方向信息本来就不在统计量里；要方向就回到一阶统计量。第四，所有临界值都应在自己的 n 下实测一次拒绝率，不要假定 5% 自动成立。

临界值里的「+1」不能省。退化展开给出 $nU\Rightarrow Z^2-1$，所以右尾 5% 的规则是 $nU+1>3.841$，等价于 $nU>2.841$，而不是把 $U$ 直接除以自己的标准误。n=50 时实测 95 分位只有 **2.5508**，低于渐近临界值，拒绝率 **4.17%** 偏保守；n=200 时 95 分位 **2.8101**，拒绝率回到 **4.83%**。这种「样本量越大越接近名义水平」的走向，本身就是极限分布正确的旁证。

还要说清边界：本文的二阶投影方差 $\zeta_2=\operatorname{Var}(XY)=1$，依赖 x 独立同分布且方差为 1。若观测厚尾、相关或异方差，$\zeta_2$ 不再是 1，极限会变成加权卡方 $\sum_k\lambda_k(Z_k^2-1)$，权重由核的积分算子特征值决定，本文的临界值 2.841 不能直接借用。本站那篇 AUC 比较讲的是一阶项存在的 U 统计量，DeLong 方差正是按那套结构算的；另一篇能量距离检验走置换路线，绕开了极限分布的选择。本篇补的是中间那一块：一阶项恰好消失时，哪些熟悉的校准会失灵。

下面脚本自包含可运行：固定种子 20261208，输出 `results.json` 与五张图，正文数字逐项可核对。

```python
# -*- coding: utf-8 -*-
"""退化 U 统计量：Hoeffding 分解决定极限分布，普通自助在 c=0 处不再一致。
自包含：numpy/scipy/matplotlib，所有拒绝率与分布数字来自共同随机数蒙特卡洛。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from scipy import stats

SEED = 20261208
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "u-statistic-degenerate-hoeffding-decomposition")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"
CHI95 = stats.chi2.ppf(0.95, 1)
B = 199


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


def ustat(x, c):
    """h(x,y)=(x-c)(y-c) 的 U 统计量闭式；对 (B,n) 数组按行计算。"""
    z = x - c
    s = np.sum(z, axis=-1)
    q = np.sum(z ** 2, axis=-1)
    n = x.shape[-1]
    return (s ** 2 - q) / (n * (n - 1))


def first_projection(x, c):
    """一阶 Hoeffding 投影的经验版本 h1_i = E[h(x_i,Y)|x_i] - U。"""
    n = len(x)
    z = x - c
    s = z.sum()
    return z * (s - z) / (n - 1) - ustat(x, c)


def naive_t_stat(x, c):
    """常见的 U 统计量 t 近似：只估一阶投影方差。"""
    n = len(x)
    h1 = first_projection(x, c)
    var = 4.0 * (n - 1.0) / n ** 2 * np.var(h1, ddof=1)
    if var <= 1e-18:
        return float("inf")
    return ustat(x, c) / np.sqrt(var)


def one_rep(x, c, rng):
    """返回四种校准的 nU 拒绝标记与自助尺度诊断。"""
    n = len(x)
    u = ustat(x, c)
    # H0: mu=0 时 theta=(mu-c)^2=c^2；检验的是 U-c^2 是否显著为正
    u_center = float(u - c ** 2)
    if c == 0.0:
        chi_rej = float(n * u + 1.0 > CHI95)  # nU -> chi2_1 - 1，右尾
    else:
        se = np.sqrt(4.0 * c ** 2 / n + 2.0 / (n * (n - 1)))
        chi_rej = float(u_center / se > 1.6448536269514722)  # 非退化用一阶渐近正态
    naive_rej = float(naive_t_stat(x, c) > 1.6448536269514722)
    idx = rng.integers(0, n, size=(B, n))
    xs = x[idx]
    ub = ustat(xs, c)
    boot_crit = float(np.quantile(ub - u, 0.95))
    boot_rej = float(u_center > boot_crit)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(B, n))
    us = ustat(signs * x, c)
    sign_rej = float(n * u > np.quantile(n * us, 0.95))
    diag = {"n_var_boot": float(np.var(n * (ub - u))), "n_u": float(n * u),
            "boot_crit": boot_crit}
    return {"chi": chi_rej, "boot": boot_rej, "naive": naive_rej,
            "sign": sign_rej}, diag


def exp1(res):
    """一阶投影方差 zeta1=c^2：只有 c=0 时退化。"""
    n, reps = 400, 60
    cs = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    rows = []
    for c in cs:
        rng = np.random.default_rng(SEED + 7 + int(c * 100))
        z1 = []
        for _ in range(reps):
            x = rng.standard_normal(n)
            z1.append(np.var(first_projection(x, c), ddof=1))
        rows.append({"c": c, "zeta1_theory": c ** 2, "zeta1_emp": float(np.mean(z1))})
    res["exp1"] = {"n": n, "reps": reps, "rows": rows}
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.plot([r["c"] for r in rows], [r["zeta1_theory"] for r in rows], "s--", color=BLUE, label="理论 c²")
    ax.plot([r["c"] for r in rows], [r["zeta1_emp"] for r in rows], "o-", color=RED, label="经验一阶投影方差")
    ax.set_xlabel("核 h(x,y)=(x-c)(y-c) 的偏移 c")
    ax.set_ylabel("一阶投影方差 zeta1")
    ax.set_title("只有 c=0 是退化点：一阶项消失，二阶项说话")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_hoeffding_projection.png"), dpi=140)
    plt.close(fig)


def exp2(res):
    """退化情形 nU 的零分布：与 chi2_1-1 对照。"""
    reps = 1200
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, n in zip(axes, [50, 200]):
        rng = np.random.default_rng(SEED + 13 + n)
        vals = []
        for _ in range(reps):
            x = rng.standard_normal(n)
            vals.append(n * ustat(x, 0.0))
        vals = np.array(vals)
        grid = np.linspace(-3, 12, 300)
        dens = stats.chi2.pdf(grid + 1.0, 1)
        ax.hist(vals, bins=45, density=True, alpha=0.55, color=BLUE, label="nU 蒙特卡洛")
        ax.plot(grid, dens, color=RED, lw=2, label="chi2(1)-1 理论密度")
        ax.axvline(CHI95 - 1.0, color=GREEN, ls="--", lw=2, label="95% 临界值 2.841")
        ax.set_xlim(-3, 12)
        ax.set_title(f"n={n}：nU 明显右偏，不是正态")
        ax.set_xlabel("nU")
        ax.set_ylabel("密度")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
        rows.append({"n": n, "mean": float(np.mean(vals)), "var": float(np.var(vals)),
                     "p95": float(np.quantile(vals, 0.95)), "rej_chi": float(np.mean(vals > CHI95 - 1.0))})
    res["exp2"] = {"reps": reps, "rows": rows}
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_null_distribution.png"), dpi=140)
    plt.close(fig)


def exp3(res):
    """退化零假设下四种校准的拒绝率 + 自助尺度诊断。"""
    reps = 500
    ns = [50, 100, 200, 400, 800]
    rows = []
    boot_ratios = []
    for n in ns:
        rng = np.random.default_rng(SEED + 29 + n)
        rej = {"chi": [], "boot": [], "naive": [], "sign": []}
        scales = []
        for _ in range(reps):
            x = rng.standard_normal(n)
            d, diag = one_rep(x, 0.0, rng)
            for k in rej:
                rej[k].append(d[k])
            scales.append(diag["n_var_boot"])
        boot_ratios.append({"n": n, "vals": scales})
        rows.append({"n": n, **{k: float(np.mean(v)) for k, v in rej.items()},
                     "boot_scale_median": float(np.median(scales))})
    res["exp3"] = {"reps": reps, "B": B, "rows": rows}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for k, c, lab in [("chi", RED, "chi2 极限"), ("boot", BLUE, "普通自助"),
                      ("naive", ORANGE, "一阶 t 近似"), ("sign", GREEN, "符号翻转")]:
        axes[0].plot(ns, [r[k] for r in rows], "o-", color=c, label=lab)
    axes[0].axhline(0.05, color="k", ls=":", lw=1.2)
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("样本量 n")
    axes[0].set_ylabel("零假设拒绝率")
    axes[0].set_title("退化 U 检验：只有 chi2 与符号翻转守住 5%")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25, which="both")
    axes[1].plot(ns, [r["boot_scale_median"] for r in rows], "o-", color=BLUE, label="自助 n·Var(U*-U) 中位数")
    axes[1].axhline(2.0, color=RED, ls="--", lw=2, label="退化极限方差 2")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel("样本量 n")
    axes[1].set_ylabel("自助尺度")
    axes[1].set_title("自助自己估出的尺度随机漂移")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_null_rejection.png"), dpi=140)
    plt.close(fig)


def exp4(res):
    """自助分布 vs 真实零分布：同一批样本上的形状对比。"""
    rng = np.random.default_rng(SEED + 41)
    n = 200
    x = rng.standard_normal(n)
    idx = rng.integers(0, n, size=(3000, n))
    ub = ustat(x[idx], 0.0)
    u = ustat(x, 0.0)
    bd = n * (ub - u)
    truth = []
    rng2 = np.random.default_rng(SEED + 42)
    for _ in range(3000):
        truth.append(n * ustat(rng2.standard_normal(n), 0.0))
    truth = np.array(truth)
    res["exp4"] = {"n": n, "obs_nu": float(n * u),
                   "boot_p95": float(np.quantile(bd, 0.95)),
                   "boot_sd": float(np.std(bd)),
                   "truth_p95": float(np.quantile(truth, 0.95)),
                   "truth_sd": float(np.std(truth))}
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.hist(truth, bins=60, density=True, alpha=0.5, color=RED, label="真实零分布 nU")
    ax.hist(bd, bins=60, density=True, alpha=0.5, color=BLUE, label="自助 n(U*-U)")
    ax.axvline(CHI95 - 1.0, color=GREEN, ls="--", lw=2, label="chi2 临界 2.841")
    ax.set_xlim(-12, 18)
    ax.set_xlabel("统计量取值")
    ax.set_ylabel("密度")
    ax.set_title("同一批数据上的自助分布与真实零分布（n=200）")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_bootstrap_shape.png"), dpi=140)
    plt.close(fig)


def exp5(res):
    """功效与对照：退化下 chi2 有效；非退化 c=1 时自助同样有效。"""
    reps, n = 500, 200
    deltas = [0.0, 0.05, 0.1, 0.2, 0.3]
    rows = []
    for c in [0.0, -1.0]:
        for d in deltas:
            rng = np.random.default_rng(SEED + 61 + int(c * 10) + int(d * 100))
            rej = {"chi": [], "boot": [], "sign": []}
            for _ in range(reps):
                x = d + rng.standard_normal(n)
                dd, _ = one_rep(x, c, rng)
                for k in rej:
                    rej[k].append(dd[k])
            rows.append({"c": c, "delta": d,
                         **{k: float(np.mean(v)) for k, v in rej.items()}})
    res["exp5"] = {"reps": reps, "n": n, "B": B, "rows": rows}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax, c, title in zip(axes, [0.0, -1.0], ["退化 c=0：chi2 检验有功效，自助越来越保守", "非退化 c=-1：两种校准都回到 5%"]):
        sub = [r for r in rows if r["c"] == c]
        methods = [("chi", RED, "chi2 极限 / 非退化正态近似"), ("boot", BLUE, "普通自助")]
        if c == 0.0:
            methods.append(("sign", GREEN, "符号翻转（对称零假设）"))
        for k, col, lab in methods:
            ax.plot([r["delta"] for r in sub], [r[k] for r in sub], "o-", color=col, label=lab)
        ax.axhline(0.05, color="k", ls=":", lw=1.2)
        ax.set_xlabel("真实均值平移 delta")
        ax.set_ylabel("拒绝率")
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_power_and_nondegenerate.png"), dpi=140)
    plt.close(fig)


def main():
    res = {"meta": {"seed": SEED, "B": B, "chi2_95_1df": CHI95}}
    exp1(res)
    exp2(res)
    exp3(res)
    exp4(res)
    exp5(res)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
```

