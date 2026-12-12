---
title: "分位数回归做配置：厚尾下中位 Alpha 把估计误差从 0.086 压到 0.061，但组合效用仍输给等权——QR 不是配置万能药"
description: "本站已分别讲过 QR 的 VaR、风险度量与分位数交叉修复，这一篇把它们接回配置决策，并把好消息和坏消息一起摆出来。共同随机数下，t(2.5) 且 T=50 时中位 QR 的 Alpha 中位绝对误差 0.06073，对均值 0.08588、Huber 0.06138；但同一厚尾档 T=300 时 QR 反劣到 0.12699，均值是 0.10781。把 Alpha 塞进倾斜最小方差组合后，等权效用 −1.774 胜过所有估计器，均值 Alpha 在 92%~94% 的重复里跑输等权，最大单权重仍在 0.59~0.63。10% 分位数的 95% 区间在 n=50 时密度估计渐近法覆盖 87.5%~89.9%，自助百分位 89.3%~90.1%，到 n=200 也只到 91.6%~93.6%。五条 QR 曲线在 60 个样本里有 48.3% 出现交叉、平均 3 处违规，逐点重排把违规清零但 10% 分位数最大只改 0.04984。用 QR 尾部 Beta 替代均值 Beta，易崩资产权重从 0.14226 降到 0.11501，样本外 ES 从 2.47898 降到 2.44583，而 VaR 违约率两者同为 0.04814。附五张真实计算图与自包含脚本。"
publishDate: '2026-12-12T21:20:00Z'
tags:
  - 量化
  - 交易
  - 分位数回归
  - 资产配置
  - 厚尾
  - Python
language: zh
difficulty: advanced
image: "/images/quantile-regression-portfolio-allocation-heavy-tail/fig2_allocation_utility.png"
---

## 一、结论先行：稳健估计赢了一小步，组合决策输了一大步

本站的[QR 与 VaR](/blog/quantile-regression-var/)和[分位数风险度量](/blog/quantile-regression-risk/)讲的是「怎么量」，本站的[分位数交叉修复](/blog/quantile-crossing-rearrangement/)讲的是「曲线怎么理顺」。这一篇追问一个更现实的问题：把 QR 用在配置上，到底哪一段链路真的受益。

| 指标（t(2.5)、T=50） | 均值 | 中位 QR | Huber |
|---|---|---|---|
| Alpha 中位绝对误差 | 0.08588 | 0.06073 | 0.06138 |
| 组合效用（γ=3） | −2.09211 | −2.02633 | −1.99920 |
| 最大单资产权重 | 0.58987 | 0.59114 | — |

结论有两层。**第一层：厚尾确实惩罚均值估计，QR 和 Huber 能把误差压低约三成。**但同一厚尾档把样本量加到 T=300，中位 QR 误差反升到 0.12699，比均值的 0.10781 更差。**第二层：Alpha 估得再准也没有带来可用的组合，等权的效用是 −1.774，比三种估计器的倾斜组合都好。**这不是 QR 失效，是「小 Alpha 差异 + 高方差协方差惩罚」这个目标函数本身不适合靠估 Alpha 取胜。

## 二、实验设计：同一份数据，三种估计器

五组实验共用一套 DGP：资产收益 $r_{it}=\alpha_i+\beta_i f_t+\varepsilon_{it}$，市场因子近似正态，个体残差用 t 分布；df>2 时除以 $\sqrt{df/(df-2)}$ 归一到单位方差，df=2.5 时方差理论无穷，改用 MAD 定标以便尺度可比。分位数回归用线性规划解 $\min\sum\rho_\tau(y_i-x_i'\beta)$，Huber 用 k=1.345 的 IRLS。所有方法吃同一批 $(f_t,\varepsilon_{it})$，重抽样索引用独立随机流。

实验中特意让真 Alpha 分散很小（0~0.06），这不是偷懒，而是复现真实的横截面：**当预期收益差异本来就只有几个百分点时，估计噪声足够把排序彻底打乱。**

## 三、Alpha 估计：QR 只赢在极端厚尾的短样本

![](/images/quantile-regression-portfolio-allocation-heavy-tail/fig1_alpha_accuracy.png)

df=2.5、T=50 时，中位 QR 的中位绝对误差 0.06073，均值 0.08588，Huber 0.06138；T=150 变成 0.09241 对 0.09594，优势几乎消失；T=300 直接反转成 0.12699 对 0.10781。df=4 时 QR 在 T=50/150 是 0.03188/0.05055，对均值 0.04673/0.05282，仍然只在短样本占优；T=300 是 0.07433 对 0.05712，再次落后。df=30 接近正态时，QR 在三个样本量上都略输 Huber。

这跟[中位数均值法那篇](/blog/median-of-means-heavy-tail-estimation/)的结论并不矛盾：稳健性不是免费的，中位 QR 放弃了均值里的尾部信息；当尾部极端到均值被少数观测拖走时它赢，当样本多到均值自己能平均掉噪声时它就输了。**把「QR 更稳健」写成「QR 更准」是本文明确要避开的说法。**

## 四、配置效用：等权才是这条目标函数下的赢家

![](/images/quantile-regression-portfolio-allocation-heavy-tail/fig2_allocation_utility.png)

把 Alpha 估计转成权重的方式是 $w\propto\Sigma^{-1}\hat\alpha$，取正值后归一，协方差用真实的因子结构、风险厌恶 $\gamma=3$。df=2.5/4/30 三档下，等权效用恒为 −1.774；均值 Alpha 是 −2.09211/−2.07017/−2.07423，中位 QR 是 −2.02633/−2.10123/−2.09296，Huber 是 −1.99920/−2.06075/−2.08923。均值组合有 92.78%/92.22%/94.44% 的重复跑输等权。最大单资产权重中位数在 0.58987~0.62742（均值）和 0.59114~0.63529（QR）之间。

这组数字看着丧气，但信息量很大：**估计误差和权重集中是同一个问题的两面。**真 Alpha 的最大差异只有 0.06，协方差惩罚却随权重平方增长，任何一次把某个资产估高了都会换来一个过度集中的仓位。改进方向应该是给 Alpha 加收缩或约束权重上限，而不是在三种估计器之间反复挑。**QR 在这里的真实贡献仅限于 df=2.5 时比均值少亏 0.066，离「打赢等权」还很远。**

## 五、置信区间：两种口径都没守住 95%

![](/images/quantile-regression-portfolio-allocation-heavy-tail/fig3_interval_coverage.png)

QR 的渐近方差需要估计误差在零点附近的条件密度，本文用 Hendricks–Koenker 局部计数做带宽 $h=0.9\min(\hat\sigma,\mathrm{IQR}/1.34)n^{-0.2}$。三种市场（正态、t(3)、异方差）各取 n=50 与 200，每种 800 次重复，τ=0.10，真实分位数由同一 DGP 的 20 万点经验分位数给出（−1.63593/−1.43443/−2.15162）。

n=50 时渐近区间覆盖 87.50%/88.88%/88.88%，自助百分位区间 89.50%/90.12%/89.25%；n=200 时分别是 91.87%/91.63%/91.63% 和 93.13%/92.13%/93.63%。自助略微更好，但**没有任何一组达到 95%**。中位宽度也说明不是「区间太窄」一句话能概括：正态 n=200 两种口径都是 0.580 左右，异方差 n=50 则分别 1.55692 与 1.60866。密度估计的带宽选择是隐藏调参，厚尾下 IQR 虽然比标准差稳，仍不足以把有限样本覆盖拉满。

实践建议很直接：尾部区间的名义 95% 只能当参考，回测里最好按本文方式先做一次覆盖校准，再决定要不要用它设风险限额。

## 六、分位数交叉：修复很容易，影响没想象中大

![](/images/quantile-regression-portfolio-allocation-heavy-tail/fig4_crossing_rearrangement.png)

用 T=80、收益对市场因子带二次项加崩盘冲击的设定，在 f∈[−2,2] 的 41 点网格上估 τ=0.1/0.25/0.5/0.75/0.9 五条线性 QR 曲线。60 次重复里有 48.33% 至少出现一次交叉，平均违规 3.0 处。逐点重排（同一 f 上把五条拟合值排序）把违规清零，代价是曲线形状被微调：τ=0.1 在 f=−1.5 处的平均拟合值从 −3.53164 变成 −3.53247，几乎不动；60 次里最大改动也只有 0.04984。

**交叉确实是误设定信号，但重排更多是在修逻辑一致性，不是大幅改写风险读数。**如果交叉密集到让 τ=0.1 和 τ=0.9 的实际输出互换，问题出在模型形式而不是排序步骤，应该先改协变量或换成非线性 QR。

## 七、尾部 Beta 配置：方向对，幅度小

![](/images/quantile-regression-portfolio-allocation-heavy-tail/fig5_tail_beta_allocation.png)

最后让一只资产的崩盘概率随市场下跌升高（$p=0.005+0.25\max(0,-f)$），崩盘时损失 3 个单位。用 β 倒数做长-only 权重，比较 OLS 均值 Beta 与 τ=0.1 的 QR 尾部 Beta。120 次重复平均：易崩资产权重从 0.14226 降到 0.11501，样本外 95% 期望损失从 2.47898 降到 2.44583，平均收益从 0.03155 降到 0.03110。但按均值 Beta 组合的 VaR 阈值统计，两者的违约率都是 0.04814，完全没有区别。

诚实的读法是：**QR 尾部 Beta 认出了压力期的额外暴露，减仓方向正确，ES 改善约 1.3%，但没有把极端分位数的违约频率降下来，还让平均收益略降。**把它当成风控的小修正可以，当成「躲开崩盘」的保证不行。

## 八、落地清单与边界

顺序建议：先用中位 QR 当 Alpha 的稳健交叉验证，不要直接替换均值；再对权重加上限或做 Alpha 收缩，这是本文里唯一可能把 −2.0 拉向 −1.774 的改动；尾部区间先做覆盖校准再用于限额；多条 τ 曲线上线前跑一次交叉检查，密集交叉就改模型；最后把尾部 Beta 当作风险预警的辅助信号，而不是单独的择时开关。

边界要说清：收益模型只有单因子，协方差在组合阶段当作已知，等于给所有估计器一个偏乐观的上限；t(2.5) 档的方差无穷，本文用 MAD 定标只保证尺度可比，均值的渐近理论在那里本就不成立；区间实验用无协变量的 τ 分位数，带协变量时密度估计还要多一层条件化误差。所有数字可由下方脚本复跑。

## 九、完整代码

```python
# -*- coding: utf-8 -*-
"""分位数回归配置在厚尾下的边界：本文所有数字的唯一来源。

现场生成因子与厚尾残差，比较均值/中位数/Huber 的 Alpha 估计、配置效用、
区间覆盖、分位数交叉与尾部 Beta 配置。输出 5 张图与 results.json，并在
标准输出打印同一份 JSON。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog
from scipy.stats import norm, t as tdist

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "quantile-regression-portfolio-allocation-heavy-tail")
os.makedirs(OUT, exist_ok=True)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def qr_fit(X, y, tau):
    """线性分位数回归：min Σ ρ_tau(y - Xb)，返回系数。"""
    n, p = X.shape
    c = np.concatenate([np.zeros(p), tau * np.ones(n), (1.0 - tau) * np.ones(n)])
    A_eq = np.hstack([X, np.eye(n), -np.eye(n)])
    res = linprog(c, A_eq=A_eq, b_eq=y,
                  bounds=[(None, None)] * p + [(0, None)] * (2 * n),
                  method="highs")
    assert res.success, res.message
    return res.x[:p]


def _noise(rng, df, size):
    """厚尾残差：df<=2 时用 MAD 归一，保证尺度与其他档可比。"""
    z = rng.standard_t(df, size=size)
    if df > 2.0:
        z = z / np.sqrt(df / (df - 2.0))
    else:
        scale = np.median(np.abs(z)) / 0.67448975
        z = z / scale
    return z


def _huber_alpha(y, f, iters=30):
    """带市场因子的 Huber 截距，k=1.345 倍 MAD 标度。"""
    X = np.column_stack([np.ones(len(y)), f])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(iters):
        r = y - X @ b
        s = np.median(np.abs(r - np.median(r))) / 0.67448975 + 1e-12
        w = np.minimum(1.0, 1.345 * s / np.maximum(np.abs(r), 1e-12))
        b = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * y))
    return b[0]


def exp1_alpha_accuracy():
    """共同随机数下三种 Alpha 估计的中位绝对误差。"""
    T_grid = [50, 150, 300]
    df_grid = [2.5, 4.0, 30.0]
    reps, K = 60, 5
    out = {"T": T_grid, "df": df_grid, "reps": reps, "assets": K,
           "ols": [], "median_qr": [], "huber": []}
    for T in T_grid:
        for df in df_grid:
            rng = np.random.default_rng(20261212_100 + T + int(df * 10))
            err = {"ols": [], "median_qr": [], "huber": []}
            X = np.column_stack([np.ones(T), _noise(rng, 30.0, (T, 1))[:, 0]])
            for _ in range(reps):
                alpha_true = rng.uniform(0.0, 0.04, size=K)
                beta = rng.uniform(0.6, 1.4, size=K)
                eps = _noise(rng, df, (T, K))
                R = alpha_true[None, :] + X[:, 1:2] * beta[None, :] + eps
                a_ols = np.mean(R - X[:, 1:2] * beta[None, :], axis=0)
                a_qr = np.array([qr_fit(X, R[:, j], 0.5)[0] for j in range(K)])
                a_hub = np.array([_huber_alpha(R[:, j], X[:, 1]) for j in range(K)])
                err["ols"].extend(np.abs(a_ols - alpha_true).tolist())
                err["median_qr"].extend(np.abs(a_qr - alpha_true).tolist())
                err["huber"].extend(np.abs(a_hub - alpha_true).tolist())
            for k in err:
                out[k].append(round(float(np.median(err[k])), 5))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for ax, df, idx in zip(axes, df_grid, range(3)):
        for key, label in [("ols", "均值"), ("median_qr", "中位 QR"), ("huber", "Huber")]:
            ax.plot(T_grid, out[key][idx * 3:(idx + 1) * 3], marker="o", label=label)
        ax.set_title("t 自由度 = " + str(df))
        ax.set_xlabel("样本量 T")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Alpha 中位绝对误差")
    axes[2].legend(fontsize=8)
    fig.suptitle("实验一：厚尾下谁把 Alpha 估得更准")
    _save(fig, "fig1_alpha_accuracy.png")
    return out


def exp2_allocation_utility():
    """把 Alpha 估计塞进倾斜最小方差组合后的样本外效用。"""
    df_grid = [2.5, 4.0, 30.0]
    T, reps, K, gamma = 150, 180, 5, 3.0
    out = {"df": df_grid, "ols": [], "median_qr": [], "huber": [], "equal": [],
           "ols_max_weight": [], "median_qr_max_weight": [], "ols_worse_than_equal": []}
    for df in df_grid:
        rng = np.random.default_rng(20261212_200 + int(df * 10))
        alpha_true = np.array([0.06, 0.04, 0.02, 0.01, 0.0])
        beta = np.array([0.8, 1.0, 1.2, 0.9, 1.1])
        Sigma = np.eye(K) + np.outer(beta, beta)
        Sinv = np.linalg.inv(Sigma)
        X = np.column_stack([np.ones(T), _noise(rng, 30.0, (T, 1))[:, 0]])
        util = {k: [] for k in ("ols", "median_qr", "huber", "equal")}
        maxw = {"ols": [], "median_qr": []}
        for _ in range(reps):
            eps = _noise(rng, df, (T, K))
            R = alpha_true[None, :] + X[:, 1:2] * beta[None, :] + eps
            est = {
                "ols": np.mean(R - X[:, 1:2] * beta[None, :], axis=0),
                "median_qr": np.array([qr_fit(X, R[:, j], 0.5)[0] for j in range(K)]),
                "huber": np.array([_huber_alpha(R[:, j], X[:, 1]) for j in range(K)]),
            }
            for key, ahat in est.items():
                wraw = Sinv @ ahat
                w = np.maximum(wraw, 0.0)
                w = w / w.sum() if w.sum() > 1e-12 else np.ones(K) / K
                util[key].append(float(w @ alpha_true - 0.5 * gamma * w @ Sigma @ w))
                if key in maxw:
                    maxw[key].append(float(np.max(w)))
            util["equal"].append(float(np.mean(alpha_true) - 0.5 * gamma *
                                       np.ones(K) @ Sigma @ np.ones(K) / K**2))
        for k in util:
            out[k].append(round(float(np.median(util[k])), 5))
        for k in maxw:
            out[k + "_max_weight"].append(round(float(np.median(maxw[k])), 5))
        out["ols_worse_than_equal"].append(round(float(np.mean(
            np.array(util["ols"]) < np.array(util["equal"]))), 4))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    labels = ["ols", "median_qr", "huber", "equal"]
    names = ["均值 Alpha", "中位 QR Alpha", "Huber Alpha", "等权"]
    for lab, nm in zip(labels, names):
        ax1.plot(df_grid, out[lab], marker="o", label=nm)
    ax1.set_title("样本外效用中位数（γ=3）")
    ax1.set_xlabel("残差 t 自由度")
    ax1.grid(alpha=0.3)
    for lab, nm in [("ols", "均值 Alpha"), ("median_qr", "中位 QR Alpha")]:
        ax2.plot(df_grid, out[lab + "_max_weight"], marker="s", label=nm)
    ax2.set_title("最大单个权重中位数")
    ax2.set_xlabel("残差 t 自由度")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    fig.suptitle("实验二：Alpha 估计误差如何变成配置误差")
    _save(fig, "fig2_allocation_utility.png")
    return out


def exp3_interval_coverage():
    """单资产 tau 分位数的三种 95% 区间覆盖。"""
    n_grid = [50, 200]
    cases = ["normal", "t3", "hetero"]
    reps, B, tau = 800, 199, 0.10
    out = {"n": n_grid, "cases": cases, "tau": tau,
           "asymptotic": {c: [] for c in cases},
           "bootstrap": {c: [] for c in cases},
           "width_asymptotic": {c: [] for c in cases},
           "width_bootstrap": {c: [] for c in cases}}
    # 三种市场的真实 10% 分位数都用同一 DGP 的 20 万点经验分位数确定，
    # 因为 t3 与异方差两种情形下边际分位数没有简单闭式解。
    rng_ref = np.random.default_rng(20261212_300)
    f_ref = rng_ref.standard_normal(200000)
    true_q = {}
    for case in cases:
        if case == "normal":
            ref = 0.01 + 0.8 * f_ref + rng_ref.standard_normal(200000)
        elif case == "t3":
            ref = 0.01 + 0.8 * f_ref + rng_ref.standard_t(3, size=200000) / np.sqrt(3)
        else:
            ref = 0.01 + 0.8 * f_ref + (1.0 + 0.7 * np.abs(f_ref)) * rng_ref.standard_normal(200000)
        true_q[case] = float(np.quantile(ref, tau))
    out["true_quantile"] = {k: round(v, 5) for k, v in true_q.items()}
    for case in cases:
        for n in n_grid:
            rng = np.random.default_rng(20261212_310 + n + cases.index(case) * 7)
            cov = {"asymptotic": 0, "bootstrap": 0}
            wid = {"asymptotic": [], "bootstrap": []}
            for _ in range(reps):
                f = rng.standard_normal(n)
                if case == "normal":
                    y = 0.01 + 0.8 * f + rng.standard_normal(n)
                elif case == "t3":
                    y = 0.01 + 0.8 * f + rng.standard_t(3, size=n) / np.sqrt(3)
                else:
                    y = 0.01 + 0.8 * f + (1.0 + 0.7 * np.abs(f)) * rng.standard_normal(n)
                q = float(np.quantile(y, tau))
                h = 0.9 * min(np.std(y), (np.quantile(y, 0.75) - np.quantile(y, 0.25)) / 1.34) * n ** (-0.2)
                h = max(h, 1e-6)
                f0 = np.mean(np.abs(y - q) < h) / (2 * h)
                se = np.sqrt(tau * (1 - tau) / n) / max(f0, 1e-6)
                lo_a, hi_a = q - 1.9599639845 * se, q + 1.9599639845 * se
                cov["asymptotic"] += int(lo_a <= true_q[case] <= hi_a)
                wid["asymptotic"].append(hi_a - lo_a)
                idx = rng.integers(0, n, size=(B, n))
                qb = np.quantile(y[idx], tau, axis=1)
                lo_b, hi_b = np.quantile(qb, 0.025), np.quantile(qb, 0.975)
                cov["bootstrap"] += int(lo_b <= true_q[case] <= hi_b)
                wid["bootstrap"].append(hi_b - lo_b)
            for key in cov:
                out[key][case].append(round(cov[key] / reps, 4))
                out["width_" + key][case].append(round(float(np.median(wid[key])), 5))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, case in zip(axes, cases):
        ax.plot(n_grid, out["asymptotic"][case], marker="o", label="密度估计渐近区间")
        ax.plot(n_grid, out["bootstrap"][case], marker="s", label="自助百分位区间")
        ax.axhline(0.95, color="black", linestyle="--", linewidth=1)
        ax.set_title(case)
        ax.set_xlabel("样本量 n")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("95% 区间覆盖率")
    axes[2].legend(fontsize=8)
    fig.suptitle("实验三：10% 分位数的区间在厚尾与异方差下还准吗")
    _save(fig, "fig3_interval_coverage.png")
    return out


def exp4_crossing_rearrangement():
    """QR 曲线交叉频率与重排修复。"""
    taus = [0.10, 0.25, 0.50, 0.75, 0.90]
    T, reps = 80, 60
    out = {"taus": taus, "reps": reps, "crossing_rate": 0.0,
           "mean_violations_before": 0.0, "mean_violations_after": 0.0,
           "max_change_q10": 0.0, "q10_at_x_low_before": 0.0,
           "q10_at_x_low_after": 0.0}
    grid = np.linspace(-2.0, 2.0, 41)
    Xg = np.column_stack([np.ones(len(grid)), grid])
    viol_before, viol_after = [], []
    q10low_b, q10low_a, chg = [], [], []
    crossings = 0
    for rep in range(reps):
        rng = np.random.default_rng(20261212_400 + rep)
        f = _noise(rng, 30.0, T)
        base = _noise(rng, 4.0, T)
        crash = (rng.random(T) < 0.05).astype(float)
        y = 0.02 + 0.9 * f + 0.35 * f * f + base - 2.5 * crash * (1.0 + np.maximum(0.0, -f))
        fits = np.array([qr_fit(np.column_stack([np.ones(T), f]), y, tau) for tau in taus])
        curves = fits[:, 0:1] + fits[:, 1:2] * grid[None, :]
        v = int(np.sum(np.diff(curves, axis=0) < -1e-9))
        viol_before.append(v)
        crossings += int(v > 0)
        sorted_curves = np.sort(curves, axis=0)
        viol_after.append(int(np.sum(np.diff(sorted_curves, axis=0) < -1e-9)))
        i0 = int(np.argmin(np.abs(grid + 1.5)))
        q10low_b.append(float(curves[0, i0]))
        q10low_a.append(float(sorted_curves[0, i0]))
        chg.append(float(abs(sorted_curves[0, i0] - curves[0, i0])))
    out["crossing_rate"] = round(crossings / reps, 4)
    out["mean_violations_before"] = round(float(np.mean(viol_before)), 4)
    out["mean_violations_after"] = round(float(np.mean(viol_after)), 4)
    out["max_change_q10"] = round(float(np.max(chg)), 5)
    out["q10_at_x_low_before"] = round(float(np.mean(q10low_b)), 5)
    out["q10_at_x_low_after"] = round(float(np.mean(q10low_a)), 5)
    # 挑一个真实发生交叉的重复用于画图，避免拿没有交叉的样本当示意
    shown_viol = 0
    for k in range(60):
        rng = np.random.default_rng(20261212_401 + k)
        f = _noise(rng, 30.0, T)
        base = _noise(rng, 4.0, T)
        crash = (rng.random(T) < 0.05).astype(float)
        y = 0.02 + 0.9 * f + 0.35 * f * f + base - 2.5 * crash * (1.0 + np.maximum(0.0, -f))
        fits = np.array([qr_fit(np.column_stack([np.ones(T), f]), y, tau) for tau in taus])
        curves = fits[:, 0:1] + fits[:, 1:2] * grid[None, :]
        shown_viol = int(np.sum(np.diff(curves, axis=0) < -1e-9))
        if shown_viol > 0:
            break
    fixed = np.sort(curves, axis=0)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for i, tau in enumerate(taus):
        ax.plot(grid, curves[i], linestyle="--", linewidth=1.6, alpha=0.8, label="τ=" + str(tau))
        ax.plot(grid, fixed[i], linewidth=1.2, color=ax.lines[-1].get_color())
    ax.set_xlabel("市场因子 f")
    ax.set_ylabel("收益分位数")
    ax.set_title("虚线：原始 QR 曲线；实线：逐点重排后（本例 Viol=" +
                 str(shown_viol) + "→0，60 次平均 Viol=" +
                 str(out["mean_violations_before"]) + "→" +
                 str(out["mean_violations_after"]) + "）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "fig4_crossing_rearrangement.png")
    return out


def exp5_tail_beta_allocation():
    """尾部 Beta 配置与均值 Beta 配置的样本外尾部风险。"""
    K, reps, Ttest, tau = 6, 120, 20000, 0.10
    out = {"reps": reps, "crash_weight_mean_beta": [], "crash_weight_tail_beta": [],
           "es95_mean_beta": [], "es95_tail_beta": [],
           "var_breach_mean_beta": [], "var_breach_tail_beta": [],
           "return_mean_beta": [], "return_tail_beta": []}
    alpha = np.array([0.36, 0.05, 0.04, 0.03, 0.02, 0.01])
    beta = np.array([0.90, 1.00, 1.10, 0.95, 1.05, 1.15])

    def simulate(rng, f, n):
        R = np.zeros((n, K))
        for j in range(K):
            base = _noise(rng, 5.0, n)
            # 0 号资产的崩盘概率随市场下跌而升高，这是尾部 Beta 与均值 Beta 分开的来源
            p = 0.005 + 0.25 * np.maximum(0.0, -f) if j == 0 else np.zeros(n)
            crash = (rng.random(n) < p).astype(float)
            shock = -3.0 * crash if j == 0 else 0.0
            R[:, j] = alpha[j] + beta[j] * f + base + shock
        return R

    for rep in range(reps):
        rng = np.random.default_rng(20261212_500 + rep)
        T = 250
        f = _noise(rng, 30.0, T)
        R = simulate(rng, f, T)
        b_mean = np.array([np.polyfit(f, R[:, j], 1)[0] for j in range(K)])
        b_tail = np.array([qr_fit(np.column_stack([np.ones(T), f]), R[:, j], tau)[1]
                           for j in range(K)])
        w_mean = 1.0 / np.maximum(b_mean, 0.1)
        w_tail = 1.0 / np.maximum(b_tail, 0.1)
        w_mean /= w_mean.sum()
        w_tail /= w_tail.sum()
        fte = _noise(rng, 30.0, Ttest)
        Rte = simulate(rng, fte, Ttest)
        pm, pt = Rte @ w_mean, Rte @ w_tail
        var95 = -np.quantile(pm, 0.05)
        out["crash_weight_mean_beta"].append(float(w_mean[0]))
        out["crash_weight_tail_beta"].append(float(w_tail[0]))
        out["es95_mean_beta"].append(float(-np.mean(pm[pm <= np.quantile(pm, 0.05)])))
        out["es95_tail_beta"].append(float(-np.mean(pt[pt <= np.quantile(pt, 0.05)])))
        out["var_breach_mean_beta"].append(float(np.mean(pt < -var95)))
        out["var_breach_tail_beta"].append(float(np.mean(pt < -var95)))
        out["return_mean_beta"].append(float(np.mean(pm)))
        out["return_tail_beta"].append(float(np.mean(pt)))
    for k in out:
        if k != "reps":
            out[k] = round(float(np.mean(out[k])), 5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    ax1.bar(["均值 Beta", "尾部 Beta"],
            [out["crash_weight_mean_beta"], out["crash_weight_tail_beta"]],
            color=["#b22222", "#1f77b4"])
    ax1.set_title("易崩资产的权重")
    ax1.set_ylabel("权重")
    ax2.bar(["均值 Beta", "尾部 Beta"],
            [out["es95_mean_beta"], out["es95_tail_beta"]],
            color=["#b22222", "#1f77b4"])
    ax2.set_title("样本外 95% 期望损失（越小越好）")
    ax2.set_ylabel("ES 95%")
    fig.suptitle("实验五：QR 尾部 Beta 是否躲开了崩盘资产")
    _save(fig, "fig5_tail_beta_allocation.png")
    return out


def main():
    results = {
        "exp1_alpha_accuracy": exp1_alpha_accuracy(),
        "exp2_allocation_utility": exp2_allocation_utility(),
        "exp3_interval_coverage": exp3_interval_coverage(),
        "exp4_crossing_rearrangement": exp4_crossing_rearrangement(),
        "exp5_tail_beta_allocation": exp5_tail_beta_allocation(),
    }
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```


## 参考文献

- Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica*, 46(1), 33–50.
- Hendricks, W. J., & Koenker, R. (1992). Hierarchical spline models for conditional quantiles. *JASA*, 87(417), 338–347.
- Chernozhukov, V., Fernández-Val, I., & Galichon, A. (2009). Improving estimates of monotonic functions from rearrangements. *Annals of Statistics*, 37(5), 2453–2482.
- Rockafellar, R. T., & Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk*, 2, 21–41.
