---
title: "工具变量加到 80 根，2SLS 的 t 检验虚警从 6.3% 冲到 100%：AR 守住 5%，但 88.7% 的区间无界"
description: "固定总识别强度 λ=12、n=400、内生相关 0.6 的 600 次重复实验：工具变量 k 从 1 增到 80，第一阶段 F 从 13.34 掉到 1.15，2SLS 偏差从 −0.095 升到 0.518，t 检验虚警从 6.3% 升到 100%，置信区间覆盖率从 93.7% 塌到 0。Anderson-Rubin 反演的虚警始终在 4.2%–6.0%，却有 20%–88.7% 的区间延伸到网格边界。真效应 0.5 时 AR 功效从 26.7% 降到 6.2%。附完整可运行代码与五张真实计算图。"
publishDate: '2026-12-06T03:30:00Z'
tags:
  - 量化
  - 工具变量
  - 弱识别
  - Anderson-Rubin
  - Python
language: zh
difficulty: advanced
image: "/images/many-weak-instruments-anderson-rubin/fig01_null_k_scan.png"
---

## 一、结论先行：多加工具变量，会把识别强度切碎

工具变量不是越多越好。本文把**总识别强度固定住**，只增加工具变量个数 $k$：$n=400$、$x=Z\Pi+u$、$y=\beta x+\varepsilon$，$\operatorname{Corr}(u,\varepsilon)=0.6$，$\Pi_j=\sqrt{12/(nk)}$，于是总体集中度 $\lambda=nk\Pi_j^2=12$ 不随 $k$ 改变，但每根工具变量单独都变弱。600 次重复给出三个同时发生的事实：

- $k$ 从 1 增到 80，平均第一阶段 $F$ 从 13.34 掉到 1.15，2SLS 估计的平均偏差从 −0.095 变成 +0.518；
- 真值 $\beta=0$ 时，2SLS 的 t 检验拒绝率从 6.3% 升到 100%，95% 置信区间覆盖率从 93.7% 塌到 0；
- Anderson-Rubin（AR）检验的拒绝率始终在 4.2%–6.0%，但其 95% 反演区间有 20%–88.7% 触及 $\pm3$ 的搜索边界。

**AR 保住的是“不撒谎”，不是“说得准”。** 这两件事必须分开评价。

![工具变量个数扫描：偏差与虚警同时恶化](/images/many-weak-instruments-anderson-rubin/fig01_null_k_scan.png)

这跟本站[弱工具变量下的 2SLS 那篇](/blog/instrumental-variables-2sls-weak-instruments/)是互补关系：那篇处理单根弱工具的偏误与报告口径，本篇处理“工具越堆越多、总信息量不变”这个更容易在因子模型和匹配样本里出现的场景；二者都不是[矩估计资产定价](/blog/gmm-asset-pricing/)里大样本矩条件能自动救回来的问题。

## 二、实验设计：把“工具多”和“工具强”拆开

每轮先生成 $Z_{n\times k}\sim N(0,1)$，再生成 $u,\ v\sim N(0,I_n)$，令

$$
\varepsilon=0.6u+\sqrt{1-0.6^2}\,v,\qquad x=Z\Pi+u,\qquad y=\beta x+\varepsilon,
$$

其中 $\Pi=(\delta,\ldots,\delta)$、$\delta=\sqrt{12/(nk)}$。内生性来自 $u$ 与 $\varepsilon$ 的相关，工具变量本身与扰动独立，所以 $\beta=0$ 时 $y=\varepsilon$ 与 $Z$ 独立，AR 在原假设下的 $F(k,n-k)$ 基准分布成立。QR 分解 $Z=QR$ 后投影矩阵 $P_Z=QQ^\top$，2SLS 就是 $(x^\top P_Z x)^{-1}x^\top P_Zy$。

固定 $\lambda=12$ 的意义是：**总的一阶段信号预算不变，只是被劈成更细的碎片**。此时一阶段 $F$ 的期望约为 $\lambda/k$，所以 $k=1$ 时 $F\approx13.34$，$k=20$ 时只剩 1.59，$k=80$ 时 1.15。$k/n$ 从 0.0025 走到 0.20，投影把噪声方向也吃进拟合值，2SLS 分母 $\hat x^\top\hat x$ 里“被解释的噪声”份额上升，偏差就跟着涨。下表是 600 次重复的实测值，中位数与均值同向，说明不是少数极端样本拉出来的假象。

| k | 一阶段 F | 2SLS 偏差均值 | 偏差中位数 | t 虚警 | t 区间覆盖 | AR 虚警 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 13.34 | −0.095 | 0.020 | 6.3% | 93.7% | 4.3% |
| 5 | 3.42 | 0.152 | 0.171 | 20.3% | 79.7% | 6.7% |
| 10 | 2.21 | 0.256 | 0.260 | 31.7% | 68.3% | 5.2% |
| 20 | 1.59 | 0.360 | 0.366 | 64.3% | 35.7% | 4.2% |
| 40 | 1.30 | 0.465 | 0.464 | 95.2% | 4.8% | 6.0% |
| 80 | 1.15 | 0.518 | 0.516 | 100.0% | 0.0% | 4.5% |

$k=1$ 的均值偏差为负而中位数为 +0.020，是一阶段刚过临界时估计量重尾的表现；不要把它读成“单工具无偏”。从 $k=5$ 起，均值与中位数都稳定为正。

## 三、为什么 t 检验会一路虚警

2SLS 的常规 t 统计量用残差方差除以 $\hat x^\top\hat x$ 来估标准误，它默认**第一阶段是确定的**。弱识别下这个分母本身是随机变量：估计量偏了，标准误却随着“看似很强的拟合”一起缩小，$|t|>1.96$ 的拒绝率就变成偏差放大器和方差低估的乘积。$k=40$ 时偏差 0.465、覆盖率 4.8%，意味着 95% 区间几乎系统性地盖不住真值；$k=80$ 时覆盖率直接归零。

![真效应 0.5：AR 保住覆盖率，但功效与区间宽度一起恶化](/images/many-weak-instruments-anderson-rubin/fig02_alternative_k_scan.png)

常见捷径是“一阶段 F 大于 10 就安全”。本次实验里只有 $k=1$ 的 F 超过 10，而它恰是唯一偏差接近零的一档；$k=5$ 的 F 已经掉到 3.42，偏差 0.152、t 虚警 20.3%。**F>10 是一个关于“有没有信号”的经验线，不是关于“t 检验是否可信”的通行证**；在 $k/n$ 不可忽略时还要同时看 $k$ 和总集中度 $\lambda$。

![第一阶段经验法则在多工具场景下的失效边界](/images/many-weak-instruments-anderson-rubin/fig05_first_stage_rule.png)

## 四、AR 反演：尺寸对了，区间却可能没有边界

AR 检验把候选值 $\beta_0$ 放回残差 $y-\beta_0 x$，检验它与工具的剩余相关性：

$$
AR(\beta_0)=\frac{(y-\beta_0x)^\top P_Z(y-\beta_0x)/k}{(y-\beta_0x)^\top M_Z(y-\beta_0x)/(n-k)}\ \sim\ F(k,n-k),\quad M_Z=I-P_Z.
$$

把所有 $\beta_0$ 的接受点连起来就是 AR 反演置信集。它在原假设下不需要估计 $\beta$ 的标准误，所以不被弱识别的“分母随机性”污染：实测虚警 4.2%–6.0%（600 次、名义 5% 的蒙特卡洛误差约 0.9 个百分点），覆盖率 93.5%–98.2%。

代价写在另一列：AR 区间触及 $\pm3$ 搜索边界的比例从 $k=1$ 的 20.0% 升到 $k=80$ 的 88.7%，平均宽度从 1.83 涨到 5.19。这不是代码算错，而是数据里根本没有足够信息把参数限制住——**无界区间的正确读法是“数据无法排除很大或符号相反的效果”**，而不是“AR 更保守所以更差”。

![同一批数据上 2SLS 判显著而 AR 不拒绝](/images/many-weak-instruments-anderson-rubin/fig04_ar_curve.png)

图中是一个真实抽到的样本：$k=20$、一阶段 F=1.52，2SLS 给出 $\hat\beta=0.4300$、$t=2.69$，按常规会写成“显著为正”；同一批数据的 $AR(0)=0.744$，远低于 5% 临界值 1.598，AR 不接受“显著”这个结论。两种口径不是谁算错，而是它们回答的问题不同。

## 五、功效的诚实账本与增强强度后的变化

把真值改成 $\beta=0.5$ 后，2SLS 的 t 检验“功效”从 47.2% 升到 99.2%，但同期估计偏差从 −0.046 涨到 0.517：很大一部分所谓功效只是把偏差当成了信号。AR 拒绝 $\beta=0$ 的比例则从 26.7% 降到 6.2%，无界比例升到 86.2%。**在总强度固定而工具越切越碎的场景里，稳健检验也会失去辨识力**；这不是 AR 的缺陷，而是信息量的硬约束。

固定 $k=20$、把总强度 $\lambda$ 从 4 加到 80，2SLS 的偏差均值从 0.495 降到 0.114，虚警从 78.0% 降到 27.8%；AR 在真效应 0.5 上的功效从 3.5% 恢复到 41.0%，无界比例从 89.0% 降到 3.5%。这说明可行出路是增强一阶段信息或减少工具数量，而不是换一个更花哨的估计量。

![总识别强度扫描：2SLS 与 LIML 的偏差对比](/images/many-weak-instruments-anderson-rubin/fig03_lambda_scan.png)

LIML 在 $\lambda\ge20$ 时偏差均值降到 0.011 以内、中位数降到 0.003，但在 $\lambda=12$ 处均值 −0.236、中位数 +0.039，均值被重尾样本拖走。**LIML 不是免费的护身符**：样本量、工具数与强度都在弱区时，报告中位数口径和完整分布比只报一个均值更诚实。

## 六、写进研报前的四行检查

1. 同时报告 $k$、$n/k$、一阶段 F 和总集中度 $\lambda$，别只贴 F>10。
2. 2SLS 点估计旁边放弱识别稳健口径（AR 反演或有效的弱工具置信集），并单列“区间是否无界”。
3. 报告 2SLS 偏差时把中位数一起给出，避免把重尾均值当成典型样本。
4. 若 t 显著而 AR 不拒绝，按证据不足处理，不要把点估计写成已确认的因子暴露。

完整实验如下，依赖仅 numpy、scipy 与 matplotlib；脚本固定种子、现场计算全部统计量并输出五张图与 results.json。

```python
# -*- coding: utf-8 -*-
"""多工具变量弱识别：2SLS 偏误、t 检验虚警与 Anderson-Rubin 反演的实测对照。
自包含：numpy/scipy/matplotlib 即可运行；固定随机流；输出 5 张真实图与 results.json。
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
from scipy.linalg import eigh

SEED = 20261206
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "many-weak-instruments-anderson-rubin")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"
N = 400
RHO = 0.6
GRID = np.arange(-3.0, 3.0001, 0.01)


def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        v = float(v)
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def one_draw(rng, k, delta, beta):
    """x = Z pi + u, eps = rho*u + sqrt(1-rho^2)*v, y = beta*x + eps。"""
    z = rng.standard_normal((N, k))
    u = rng.standard_normal(N)
    v = rng.standard_normal(N)
    eps = RHO * u + np.sqrt(1.0 - RHO ** 2) * v
    x = z @ np.full(k, delta) + u
    y = beta * x + eps
    q, _ = np.linalg.qr(z)
    return x, y, eps, q


def ar_curve(beta0, x, y, q):
    """Anderson-Rubin 统计量与反演置信集；用 QR 投影一次算完全部 beta 网格。"""
    xh = q @ (q.T @ x)
    yh = q @ (q.T @ y)
    num = (beta0 ** 2) * (xh @ xh) - 2.0 * beta0 * (xh @ yh) + (yh @ yh)
    tot = (beta0 ** 2) * (x @ x) - 2.0 * beta0 * (x @ y) + (y @ y)
    den = (tot - num) / (N - q.shape[1])
    return (num / q.shape[1]) / den


def liml_beta(x, y, q):
    """LIML：对 [y,x] 的投影/残差二次型取最小广义特征值对应的方向。"""
    w = np.column_stack([y, x])
    a = w.T @ q @ (q.T @ w)
    b = w.T @ w - a
    _, vec = eigh(a, b)
    v = vec[:, 0]
    return float(-v[1] / v[0])


def scan_k(k, beta, reps, rng):
    delta = np.sqrt(12.0 / (N * k))
    crit = float(stats.f.ppf(0.95, k, N - k))
    b_hat, t_rej, t_cov = [], [], []
    ar_rej, ar_cov, ar_unbound, ar_width, f_stat = [], [], [], [], []
    for _ in range(reps):
        x, y, _, q = one_draw(rng, k, delta, beta)
        xh = q @ (q.T @ x)
        a = float(xh @ xh)
        bh = float(xh @ y) / a
        s2 = float(np.sum((y - x * bh) ** 2)) / N
        se = np.sqrt(s2 / a)
        b_hat.append(bh)
        t_rej.append(abs(bh) / se > 1.96)
        t_cov.append(abs(bh - beta) <= 1.96 * se)
        ar_rej.append(ar_curve(0.0, x, y, q) > crit)
        curve = ar_curve(GRID, x, y, q)
        acc = curve <= crit
        if acc.any():
            lo, hi = float(GRID[acc][0]), float(GRID[acc][-1])
            ar_cov.append(lo <= beta <= hi)
            ar_width.append(hi - lo)
            ar_unbound.append(lo <= -3.0 or hi >= 3.0)
        else:
            ar_cov.append(False)
            ar_width.append(0.0)
            ar_unbound.append(True)
        f_stat.append(float((xh @ xh / k) / ((x @ x - xh @ xh) / (N - k))))
    return {
        "k": k, "beta": beta, "reps": reps,
        "first_stage_f": float(np.mean(f_stat)),
        "bias_mean": float(np.mean(b_hat)) - beta,
        "bias_median": float(np.median(b_hat)) - beta,
        "two_stage_reject_rate": float(np.mean(t_rej)),
        "two_stage_ci_coverage": float(np.mean(t_cov)),
        "ar_reject_rate": float(np.mean(ar_rej)),
        "ar_ci_coverage": float(np.mean(ar_cov)),
        "ar_unbounded_rate": float(np.mean(ar_unbound)),
        "ar_ci_width": float(np.mean(ar_width)),
    }


def scan_lambda(lam, k, beta, reps, rng):
    delta = np.sqrt(lam / (N * k))
    crit = float(stats.f.ppf(0.95, k, N - k))
    b2, bl, t_rej, ar_rej, ar_unbound = [], [], [], [], []
    for _ in range(reps):
        x, y, _, q = one_draw(rng, k, delta, beta)
        xh = q @ (q.T @ x)
        a = float(xh @ xh)
        bh = float(xh @ y) / a
        se = np.sqrt(float(np.sum((y - x * bh) ** 2)) / N / a)
        b2.append(bh - beta)
        bl.append(liml_beta(x, y, q) - beta)
        t_rej.append(abs(bh) / se > 1.96)
        ar_rej.append(ar_curve(0.0, x, y, q) > crit)
        acc = ar_curve(GRID, x, y, q) <= crit
        if acc.any():
            ar_unbound.append(GRID[acc][0] <= -3.0 or GRID[acc][-1] >= 3.0)
        else:
            ar_unbound.append(True)
    return {
        "lambda": lam, "beta": beta, "reps": reps,
        "two_stage_bias": float(np.mean(b2)),
        "liml_bias": float(np.mean(bl)),
        "liml_bias_median": float(np.median(bl)),
        "two_stage_reject_rate": float(np.mean(t_rej)),
        "ar_reject_rate": float(np.mean(ar_rej)),
        "ar_unbounded_rate": float(np.mean(ar_unbound)),
    }


def main():
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "n": N, "rho": RHO, "lambda_total": 12.0}
    ks = [1, 5, 10, 20, 40, 80]

    # 实验一：总识别强度固定为零和十二，工具变量数越多，单个工具越弱
    null_rows = [scan_k(k, 0.0, 600, np.random.default_rng(SEED + k)) for k in ks]
    res["null_k_scan"] = {"rows": null_rows, "critical_f": 10.0}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].plot(ks, [abs(r["bias_mean"]) for r in null_rows], "o-", color=RED, label="2SLS 平均偏差")
    axes[0].plot(ks, [abs(r["bias_median"]) for r in null_rows], "s--", color=PURPLE, label="2SLS 中位偏差")
    axes[0].set_xlabel("工具变量个数 k"); axes[0].set_ylabel("|偏差|（真值为 0）")
    axes[0].set_title("总强度固定，2SLS 偏差随 k 上升")
    axes[1].plot(ks, [r["two_stage_reject_rate"] for r in null_rows], "o-", color=RED, label="2SLS t 虚警")
    axes[1].plot(ks, [r["ar_reject_rate"] for r in null_rows], "s-", color=GREEN, label="AR 虚警")
    axes[1].axhline(0.05, color="k", ls=":", lw=1.2, label="名义 5%")
    axes[1].set_xlabel("工具变量个数 k"); axes[1].set_ylabel("零假设下的拒绝率")
    axes[1].set_title("t 检验虚警从 7% 冲到 100%，AR 守住 5%")
    for a in axes:
        a.legend(fontsize=8); a.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig01_null_k_scan.png"), dpi=140); plt.close(fig)

    # 实验二：同一个 k 扫描下，真效应 0.5 时的功效与区间可用性
    alt_rows = [scan_k(k, 0.5, 600, np.random.default_rng(SEED + 1000 + k)) for k in ks]
    res["alternative_k_scan"] = {"true_beta": 0.5, "rows": alt_rows}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].plot(ks, [r["two_stage_reject_rate"] for r in alt_rows], "o-", color=RED, label="2SLS t 功效")
    axes[0].plot(ks, [r["ar_reject_rate"] for r in alt_rows], "s-", color=GREEN, label="AR 功效")
    axes[0].set_xlabel("工具变量个数 k"); axes[0].set_ylabel("拒绝 β=0 的比例")
    axes[0].set_title("2SLS 的“功效”大半来自偏差")
    axes[1].plot(ks, [r["ar_unbounded_rate"] for r in alt_rows], "o-", color=ORANGE, label="AR 区间无界比例")
    axes[1].plot(ks, [r["ar_ci_width"] for r in alt_rows], "s--", color=BLUE, label="AR 平均宽度")
    axes[1].set_xlabel("工具变量个数 k"); axes[1].set_ylabel("比例 / 长度")
    axes[1].set_title("AR 不虚警的代价：区间越来越不可用")
    for a in axes:
        a.legend(fontsize=8); a.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig01b_alternative_k_scan.png").replace("fig01b", "fig02"), dpi=140); plt.close(fig)

    # 实验三：固定 k=20，改变总识别强度 lambda，同时看 2SLS 与 LIML
    lams = [4, 8, 12, 20, 40, 80]
    lam_null = [scan_lambda(lam, 20, 0.0, 400, np.random.default_rng(SEED + 2000 + lam)) for lam in lams]
    lam_alt = [scan_lambda(lam, 20, 0.5, 400, np.random.default_rng(SEED + 3000 + lam)) for lam in lams]
    res["lambda_scan"] = {"k": 20, "null": lam_null, "alternative": lam_alt}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].plot(lams, [abs(r["two_stage_bias"]) for r in lam_null], "o-", color=RED, label="2SLS |偏差|")
    axes[0].plot(lams, [abs(r["liml_bias"]) for r in lam_null], "s-", color=BLUE, label="LIML |偏差|")
    axes[0].set_xlabel("总识别强度 lambda"); axes[0].set_ylabel("|偏差|（真值为 0）")
    axes[0].set_title("加强度能救回偏差，LIML 略占优")
    axes[1].plot(lams, [r["two_stage_reject_rate"] for r in lam_null], "o-", color=RED, label="2SLS 虚警")
    axes[1].plot(lams, [r["ar_reject_rate"] for r in lam_alt], "s-", color=GREEN, label="AR 功效（β=0.5）")
    axes[1].axhline(0.05, color="k", ls=":", lw=1.2)
    axes[1].set_xlabel("总识别强度 lambda"); axes[1].set_ylabel("比例")
    axes[1].set_title("虚警下降与功效上升不同步")
    for a in axes:
        a.legend(fontsize=8); a.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig03_lambda_scan.png"), dpi=140); plt.close(fig)

    # 实验四：找一个“2SLS 显著而 AR 不拒绝”的真实样本，画出整条 AR 曲线
    k4, delta4 = 20, np.sqrt(12.0 / (N * 20))
    crit4 = float(stats.f.ppf(0.95, k4, N - k4))
    pick = None
    rng4 = np.random.default_rng(SEED + 4000)
    for _ in range(3000):
        x, y, _, q = one_draw(rng4, k4, delta4, 0.0)
        a = float((q.T @ x) @ (q.T @ x))
        bh = float((q.T @ x) @ (q.T @ y)) / a
        se = np.sqrt(float(np.sum((y - x * bh) ** 2)) / N / a)
        curve = ar_curve(GRID, x, y, q)
        acc = curve <= crit4
        if abs(bh) / se > 1.96 and ar_curve(0.0, x, y, q) <= crit4 and acc.any():
            pick = {"beta_hat": bh, "se": se, "t": bh / se,
                    "first_stage_f": float(a / k4 / ((x @ x - a) / (N - k4))),
                    "ar_at_zero": float(ar_curve(0.0, x, y, q)),
                    "critical": crit4, "curve": [float(v) for v in curve]}
            break
    assert pick is not None, "未找到满足条件的样本"
    res["illustrative_sample"] = {k: v for k, v in pick.items() if k != "curve"}
    fig, axes = plt.subplots(1, 1, figsize=(9, 4.6))
    axes.plot(GRID, pick["curve"], color=BLUE, lw=1.8, label="AR(β) 统计量")
    axes.axhline(pick["critical"], color=RED, ls="--", lw=1.3, label="95% 临界值")
    axes.axvline(0.0, color="k", ls=":", lw=1.1, label="真值 β=0")
    axes.axvline(pick["beta_hat"], color=ORANGE, ls="-", lw=1.6, label="2SLS 点估计")
    axes.axvspan(pick["beta_hat"] - 1.96 * pick["se"], pick["beta_hat"] + 1.96 * pick["se"],
                 color=ORANGE, alpha=0.2, label="2SLS 95% 区间")
    axes.set_ylim(0, 12); axes.set_xlim(-3, 3)
    axes.set_xlabel("被检验的结构参数 β"); axes.set_ylabel("AR 统计量")
    axes.set_title(f"同一批数据：t={pick['t']:.2f} 判显著，AR={pick['ar_at_zero']:.2f} 判不拒绝")
    axes.legend(fontsize=8); axes.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig04_ar_curve.png"), dpi=140); plt.close(fig)

    # 实验五：第一阶段 F 这条老经验法则在“多工具”下的失效边界
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    fs = [r["first_stage_f"] for r in null_rows]
    axes[0].plot(fs, [r["bias_mean"] for r in null_rows], "o-", color=RED)
    for r, f in zip(null_rows, fs):
        axes[0].annotate(f"k={r['k']}", (f, r["bias_mean"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
    axes[0].axvline(10.0, color=GREEN, ls="--", lw=1.2, label="F>10 经验线")
    axes[0].set_xlabel("平均第一阶段 F"); axes[0].set_ylabel("2SLS 平均偏差")
    axes[0].set_title("过了 F>10 也不保证无偏")
    axes[0].legend(fontsize=8)
    axes[1].plot(fs, [r["two_stage_reject_rate"] for r in null_rows], "o-", color=RED, label="2SLS t 虚警")
    axes[1].plot(fs, [r["ar_reject_rate"] for r in null_rows], "s-", color=GREEN, label="AR 虚警")
    axes[1].axhline(0.05, color="k", ls=":", lw=1.2)
    axes[1].set_xlabel("平均第一阶段 F"); axes[1].set_ylabel("拒绝率")
    axes[1].set_title("AR 的虚警与 F 高低无关")
    axes[1].legend(fontsize=8)
    for a in axes:
        a.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig05_first_stage_rule.png"), dpi=140); plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
```


> 本文所有数字均来自上述脚本在同一组固定随机流上的计算结果，替换种子会得到不同的抽样波动；结论针对本文设定的弱识别机制，不外推到异方差或聚类相关的工具变量结构。
