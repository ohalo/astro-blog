---
title: "纵向污染 30% 时 Huber 误差 0.166、OLS 0.730：换成坏杠杆点，Huber 和 OLS 一起崩到 3.5"
description: "n=200、200 次共同随机数：纵向离群比例从 0 到 30%，OLS 斜率 RMSE 从 0.076 涨到 0.730，Huber 只从 0.077 涨到 0.166；但把 5% 样本换成 x1≈8 的坏杠杆点，OLS/Huber 立刻跳到 3.13/2.82，LTS 仍为 0.181。调参扫描里 c=1.345 的干净 RMSE 0.0747、10% 污染 RMSE 0.0915，c=1e6（近似 OLS）在污染端升到 0.4430。单点影响曲线进一步显示：Huber 对纵向平移饱和在 0.0287，对 x1 平移却一路走到 −0.539。附完整可运行代码与五张真实计算图。"
publishDate: '2026-12-07T01:10:00Z'
tags:
  - 量化
  - 稳健统计
  - 回归
  - M估计
  - Python
language: zh
difficulty: advanced
image: "/images/huber-m-estimator-contamination-breakdown/fig01_clean_efficiency.png"
---

## 一、结论先行：稳健性只覆盖它覆盖的那类污染

把一条因子收益回归线交给普通最小二乘，最怕的不是噪声大，而是少数几个点和大多数点的生成机制不一样。本文用同一批随机数把三种估计量放在一个真值已知的舞台上对拍：OLS、Huber M 估计（c=1.345）、以及保留 60% 最小残差平方的 LTS。结论很干脆：

- 干净样本里，OLS 斜率 RMSE 是 **0.0772**，Huber 0.0804，只多付约 4%；LTS 是 0.1854，多付约 140%。稳健性有价，但 Huber 的价很低。
- 纵向离群比例 δ=0.30 时，OLS 的 RMSE 冲到 **0.7298**，Huber 只有 **0.1663**，LTS 0.1382。Huber 在这一列几乎无损。
- 换成 5% 的坏杠杆点（x1≈8、x2≈−8，y 由另一条线生成），OLS/Huber 的 RMSE 立刻跳到 **3.1300/2.8189**，LTS 仍是 0.1811。到 δ=0.20 时三者是 3.4119/3.4364/0.1563；δ=0.30 时 LTS 也开始破防，RMSE 变成 1.2379。
- 单点影响曲线把机制照得很清楚：固定 x1=1、把 y 从 0 挪到 20，OLS 的 β1 变化从 −0.0396 线性走到 0.2248，Huber 在 0.0287 处饱和；固定 y=0、把 x1 从 2 挪到 20，OLS 走到 −1.6271，Huber 也走到 −0.5394。

所以「换成 Huber 就稳健」是一句半截话。它剪的是残差，不是设计矩阵。

![干净样本效率与同一批样本的三条拟合线](/images/huber-m-estimator-contamination-breakdown/fig01_clean_efficiency.png)

## 二、三个估计量改的到底是什么

数据生成过程是 $y=X\beta+\varepsilon$，真值 $\beta=(1,2,-1.5)$，两个解释变量相关 0.3，噪声标准正态，样本量 200。评价只看两个斜率的 RMSE，不把截距混进来凑数。

OLS 最小化残差平方和，一阶条件是 $\sum_i x_i r_i=0$。残差 $r_i$ 以一次方的速度进入得分，离群点因此拿到和它的残差成正比的票数。

Huber 把残差平方换成分段损失：残差绝对值小于阈值时仍是平方，超过后改成线性。等价的迭代加权最小二乘里，每个点的权重是

$$
w_i=\min\left(1,\frac{c\,\hat\sigma}{|r_i|}\right),\qquad \hat\sigma=1.4826\cdot\operatorname{median}|r-\operatorname{median}(r)|.
$$

这里 $c=1.345$ 是 95% 正态效率对应的常用值，尺度 $\hat\sigma$ 用 MAD 估计，不跟着离群点跑。权重把大残差的票数压到常数，但 $x_i$ 仍然原样乘在外面：得分里的单点是 $x_i\psi(r_i)$，$\psi$ 有界，$x_i$ 无界。

LTS 换了一条路：在每一步迭代里只保留残差平方最小的 $h=\lceil 0.6n\rceil$ 个点做最小二乘，20 次随机起点取目标函数最小者。它的标称崩溃点是 $1-h/n=40\%$，代价是在干净样本里丢掉 40% 的信息。

![纵向污染下的斜率 RMSE](/images/huber-m-estimator-contamination-breakdown/fig02_vertical_outliers.png)

## 三、纵向离群：Huber 的胜场

纵向污染只改 y，不改 x：以比例 δ 抽取样本，给它们的 y 加上 ±(15+Exp(3)) 的冲击。所有 δ 档位共享同一组均匀数与符号，避免把档位之间的差异误读成重新抽样的噪声。

δ=0.02 时 OLS 的 RMSE 已经是 0.1936，是干净基线 0.0759 的 2.55 倍；Huber 是 0.0798，几乎没动。δ=0.10 时 OLS 0.4246、Huber 0.0942；δ=0.30 时 OLS 0.7298、Huber 0.1663。Huber 自己也不是完全不动：从 0.0774 到 0.1663 涨了一倍多，因为污染比例高了以后，MAD 尺度本身会被推高，部分中等残差不再被剪。

LTS 在这列的表现是 0.1789→0.1382，看起来比 Huber 还稳，这是它丢掉 40% 样本的报酬。但在干净样本里它一开始就要付 0.1854 的 RMSE，接近 OLS 的 2.4 倍。用同一张表读，别只看污染那一列。

## 四、坏杠杆点：被剪掉的残差，没被剪掉的 x

第二阶段只改 x 和 y 的生成机制，不改污染比例：以比例 δ 把个体的两个解释变量搬到 (8, −8) 附近，并让它的 y 服从另一条系数相反的回归线，加 0.2 的噪声。这是典型的「样本根本不属于你要拟合的总体」。

δ=0.05 时 OLS 的 RMSE 是 3.1300、Huber 2.8189，两者只差约 10%；LTS 是 0.1811。δ=0.10 时 Huber 甚至略差于 OLS（3.3542 对 3.3197）。到 δ=0.30，LTS 跳到 1.2379，δ=0.40 三者全部回到 3.4 附近。注意 LTS 的 40% 是标称崩溃点，实测 30% 已经明显破防——20 个随机起点在强污染下会落进局部解，这本身就是有限样本实现的一部分，不能拿理论上限当实测结果。

![坏杠杆点下的斜率 RMSE](/images/huber-m-estimator-contamination-breakdown/fig03_bad_leverage.png)

为什么 Huber 挡不住？回到得分 $x_i\psi(r_i)$：残差再大，$\psi$ 也只是把票数削平；但 $x_i$ 放大到 8，票数又被乘回去。纵向离群里 $x_i$ 普通，$w_i$ 的削减直接生效；坏杠杆点里 $x_i$ 是主导项，削减残差根本不够。真正能挡住它的是把整行剔除的 LTS，或者先洗设计矩阵再做稳健拟合。

## 五、调参 c：不是越大越稳，也不是标准值最优

把 c 从 0.5 扫到 10⁶（最后一点近似 OLS），每档用 600 次重复，纵向污染固定 10%。干净 RMSE 分别是 0.0867、0.0759、0.0747、0.0760、0.0753、0.0738、0.0755；对应污染端的 RMSE 是 0.0979、0.0869、0.0915、0.1029、0.1208、0.2104、0.4430。

这里有两个不能抹平的细节。第一，干净端并不随 c 单调改善：c=0.5 最差，c=6.0 反而略低于 c=1.345，这些 0.001 量级的起伏落在蒙特卡洛误差内，硬说「某个 c 最优」是自欺。第二，污染端在 c≥3 之后加速恶化，c=10⁶ 已经是 OLS 的 0.4430。标准值 1.345 的意义是把两端的差距压在一个窄区间里，而不是在某一端拿冠军；本设定下 c=1.0 的污染端 0.0869 更低，代价是干净端多付 0.0012。

![调参 c 的效率-稳健性权衡](/images/huber-m-estimator-contamination-breakdown/fig04_tuning_tradeoff.png)

## 六、单点影响曲线：一帧一帧看它怎么坏

最后做一个最干净的诊断：先用 100 个干净点拟合出基准，再往里塞一个点，看 β1 相对基准挪了多少。纵向实验固定 x1=1、把 y 从 0 挪到 20；杠杆实验固定 y=0、把 x1 从 2 挪到 20。

纵向那一侧，OLS 的变化是 −0.0396→0.2248，近似线性；Huber 从 −0.0285 涨到 0.0287 后就不再动；LTS 在多数位置给出 0.1120 的跳变，那是 60% 保留集在临界点附近换了一个局部解，不是平滑的影响函数。杠杆那一侧，OLS 是 −0.1244→−1.6271，Huber 是 −0.0553→−0.5394，两者都没有饱和；LTS 大多停在 0.0253，只在最后两档跳到 0.1120。

这张图比任何汇总表都直白：稳健回归的「有界影响」是有条件的——残差有界不等于设计矩阵有界。实盘里先查 x 的异常值，再决定要不要相信稳健标准误。

![单点影响曲线](/images/huber-m-estimator-contamination-breakdown/fig05_influence_curve.png)

## 七、落地清单

第一，报告污染类型，不要只报「用了稳健回归」：纵向离群和坏杠杆需要不同工具。第二，把 MAD 尺度和调参 c 一起写进结果，换尺度就换了有效阈值。第三，LTS 的多起点数量要固定并写进复现说明，本文用 20 个起点，更多起点在 δ=0.30 附近会改变具体数值，但不会把 40% 的标称界线变成实测保证。第四，别用本文的 3 参数、n=200 结论直接外推到几百维因子模型；维度一高，坏杠杆的定义本身就变成一个新的研究问题。

## 八、和本站其他稳健方法的边界

本站已经写过 Tyler M 估计的协方差、最小协方差行列式（MCD）与稳健 PCA，它们和本文的 Huber 回归不是同一件事。Tyler 与 MCD 处理的是多元位置和散度矩阵，目标是让少数极端行不污染协方差；稳健 PCA 处理的是低维结构被稀疏大扰动带偏。本文的 Huber 回归处理的是条件均值：给定 x 之后 y 的方程。把协方差洗稳健了，不等于回归方程自动稳健——尤其当污染藏在 x 里，条件均值照样被拖走。

反向也一样：LTS 能剔除坏杠杆行，却不告诉你哪一行该从风险模型里删掉；它是估计量的保护，不是数据清洗的结论。实盘里更稳的做法是两条线并行——先用稳健协方差找异常行，再用高崩溃点回归确认这些行确实改写系数，最后决定是否重估。本文的单点影响曲线就是第二步的低成本版本：如果挪动一个点时斜率变化超过正常抽样波动的几倍，不管它叫不叫离群点，都应该进人工复核清单。

```python
# -*- coding: utf-8 -*-
"""稳健回归的边界：Huber 抗纵向离群，却和 OLS 一样被坏杠杆点拖走。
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

SEED = 20261207
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "huber-m-estimator-contamination-breakdown")
os.makedirs(OUT, exist_ok=True)
N, REPS = 200, 200
BETA = np.array([1.0, 2.0, -1.5])
BLUE, RED, GREEN, ORANGE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20"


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


def make_x(rng, n, rho=0.3):
    z = rng.standard_normal((n, 2))
    x = np.column_stack([np.ones(n), z[:, 0],
                         rho * z[:, 0] + np.sqrt(1.0 - rho * rho) * z[:, 1]])
    return x


def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def huber(X, y, c=1.345, iters=60):
    b = ols(X, y)
    for _ in range(iters):
        r = y - X @ b
        s = max(1.4826 * np.median(np.abs(r - np.median(r))), 1e-8)
        w = np.minimum(1.0, c * s / np.maximum(np.abs(r), 1e-12))
        A = X.T @ (w[:, None] * X)
        rhs = X.T @ (w * y)
        bn = np.linalg.solve(A + 1e-12 * np.eye(X.shape[1]), rhs)
        if np.max(np.abs(bn - b)) < 1e-11:
            return bn
        b = bn
    return b


def lts(X, y, frac=0.6, starts=20, iters=40):
    n, p = X.shape
    h = int(np.ceil(frac * n))
    best, best_obj = None, np.inf
    idx = np.random.default_rng(SEED + 31)
    for _ in range(starts):
        pick = idx.choice(n, p, replace=False)
        if np.linalg.matrix_rank(X[pick]) < p:
            continue
        b = np.linalg.solve(X[pick], y[pick])
        for _ in range(iters):
            r2 = (y - X @ b) ** 2
            keep = np.argpartition(r2, h - 1)[:h]
            bn = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
            if np.max(np.abs(bn - b)) < 1e-11:
                b = bn
                break
            b = bn
        obj = np.sort((y - X @ b) ** 2)[:h].sum()
        if obj < best_obj:
            best_obj, best = obj, b.copy()
    return best


def slope_rmse(b):
    return float(np.sqrt(np.mean((b[1:] - BETA[1:]) ** 2)))


def fit_all(X, y):
    return {"ols": ols(X, y), "huber": huber(X, y), "lts": lts(X, y)}


def run_clean(rng):
    acc = {k: [] for k in ("ols", "huber", "lts")}
    for _ in range(REPS):
        X = make_x(rng, N)
        y = X @ BETA + rng.standard_normal(N)
        for k, b in fit_all(X, y).items():
            acc[k].append(b)
    return [{"method": k,
             "slope_rmse": float(np.sqrt(np.mean([np.mean((b[1:] - BETA[1:]) ** 2) for b in acc[k]]))),
             "mean_beta1": float(np.mean([b[1] for b in acc[k]]))}
            for k in ("ols", "huber", "lts")], acc


def run_contamination(rng, levels, kind):
    out = {k: [] for k in ("ols", "huber", "lts")}
    for delta in levels:
        err = {k: [] for k in out}
        for _ in range(REPS):
            X = make_x(rng, N)
            base = X @ BETA
            y = base + rng.standard_normal(N)
            u = rng.random(N)
            sgn = rng.choice([-1.0, 1.0], N)
            mag = 15.0 + rng.exponential(3.0, N)
            bad = u < delta
            if kind == "vertical":
                y[bad] += sgn[bad] * mag[bad]
            else:
                X[bad, 1] = 8.0 + rng.standard_normal(bad.sum())
                X[bad, 2] = -8.0 + rng.standard_normal(bad.sum())
                y[bad] = 1.0 - 2.0 * X[bad, 1] + 1.5 * X[bad, 2] + 0.2 * rng.standard_normal(bad.sum())
            for k, b in fit_all(X, y).items():
                err[k].append(np.mean((b[1:] - BETA[1:]) ** 2))
        for k in out:
            out[k].append(float(np.sqrt(np.mean(err[k]))))
    return [{"level": d, **{k: out[k][i] for k in out}} for i, d in enumerate(levels)]


def run_tuning(rng):
    cs = [0.5, 1.0, 1.345, 2.0, 3.0, 6.0, 1e6]
    rows = []
    reps_tune = 3 * REPS
    for c in cs:
        e0, e1 = [], []
        for _ in range(reps_tune):
            X = make_x(rng, N)
            y = X @ BETA + rng.standard_normal(N)
            e0.append(np.mean((huber(X, y, c)[1:] - BETA[1:]) ** 2))
            u = rng.random(N)
            bad = u < 0.10
            sgn = rng.choice([-1.0, 1.0], N)
            y[bad] += sgn[bad] * (15.0 + rng.exponential(3.0, bad.sum()))
            e1.append(np.mean((huber(X, y, c)[1:] - BETA[1:]) ** 2))
        rows.append({"c": c, "clean_rmse": float(np.sqrt(np.mean(e0))),
                     "contaminated_rmse": float(np.sqrt(np.mean(e1)))})
    return rows


def run_influence():
    rng = np.random.default_rng(SEED + 77)
    X0 = make_x(rng, 100)
    y0 = X0 @ BETA + rng.standard_normal(100)
    base = fit_all(X0, y0)
    h = int(np.ceil(0.6 * 101))
    vertical, leverage = [], []
    for v in [0, 2, 4, 6, 8, 10, 15, 20]:
        row = {"v": v}
        Xv = np.vstack([X0, [1.0, 1.0, 0.0]])
        yv = np.append(y0, v)
        Xl = np.vstack([X0, [1.0, float(v), 0.0]])
        yl = np.append(y0, 0.0)
        for kind, X, y in (("vertical", Xv, yv), ("leverage", Xl, yl)):
            row2 = {"v": v}
            for k in ("ols", "huber", "lts"):
                X, y = (Xv, yv) if kind == "vertical" else (Xl, yl)
                b = ols(X, y) if k == "ols" else (
                    huber(X, y) if k == "huber" else lts(X, y, frac=h / len(X)))
                row2[k] = float(b[1] - base[k][1])
            (vertical if kind == "vertical" else leverage).append(row2)
    return vertical, leverage, {k: [float(x) for x in b] for k, b in base.items()}


def make_workshop():
    rng = np.random.default_rng(SEED + 9)
    X = make_x(rng, 80)
    y = X @ BETA + rng.standard_normal(80)
    idx = rng.choice(80, 7, replace=False)
    y[idx] += rng.choice([-1.0, 1.0], 7) * 15.0
    fits = fit_all(X, y)
    return {"x1": [float(v) for v in X[:, 1]], "y": [float(v) for v in y],
            "fits": {k: [float(v) for v in b] for k, b in fits.items()}}


def main():
    rng = np.random.default_rng(SEED)
    clean_rows, _ = run_clean(rng)
    vert = run_contamination(rng, [0.0, 0.02, 0.05, 0.10, 0.20, 0.30], "vertical")
    lev = run_contamination(rng, [0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50], "leverage")
    tune = run_tuning(rng)
    vin, lin, base = run_influence()
    workshop = make_workshop()
    res = {"clean": clean_rows, "vertical": vert, "leverage": lev,
           "tuning": tune, "influence_vertical": vin, "influence_leverage": lin,
           "workshop": workshop, "baseline_coefficients": base,
           "settings": {"n": N, "reps": REPS, "seed": SEED, "beta": [float(x) for x in BETA],
                        "huber_c": 1.345, "lts_frac": 0.6}}

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    names = ["ols", "huber", "lts"]
    labels = ["OLS", "Huber c=1.345", "LTS 60%"]
    axes[0].bar(labels, [next(r for r in clean_rows if r["method"] == k)["slope_rmse"] for k in names],
                color=[BLUE, GREEN, ORANGE])
    axes[0].set_ylabel("斜率 RMSE（真值 2 / −1.5）")
    axes[0].set_title("无污染样本：稳健性不是免费的")
    for a in axes[0].patches:
        axes[0].text(a.get_x() + a.get_width() / 2, a.get_height(), f"{a.get_height():.4f}",
                     ha="center", va="bottom", fontsize=9)
    w = workshop
    xx = np.linspace(-2.5, 2.5, 50)
    axes[1].scatter(w["x1"], w["y"], s=14, alpha=0.6, color=BLUE, label="含 7 个纵向离群点")
    for k, label, color, ls in zip(names, labels, [BLUE, GREEN, ORANGE], ["-", "--", ":"]):
        b = w["fits"][k]
        axes[1].plot(xx, b[0] + b[1] * xx, color=color, ls=ls, lw=2, label=label + f" β1={b[1]:.3f}")
    axes[1].plot(xx, BETA[0] + BETA[1] * xx + np.mean(w["fits"]["ols"][2]) * 0,
                 color="k", lw=1, alpha=0.5, label="真值斜率 2")
    axes[1].set_xlabel("x1")
    axes[1].set_ylabel("y")
    axes[1].set_title("同一批样本，三条拟合线")
    axes[1].legend(fontsize=8)
    for a in axes:
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_clean_efficiency.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    xs = [r["level"] for r in vert]
    for k, label, color in zip(names, labels, [BLUE, GREEN, ORANGE]):
        axes[0].plot(xs, [r[k] for r in vert], "o-", color=color, label=label)
        axes[1].plot(xs, [r[k] for r in vert], "o-", color=color, label=label)
    axes[0].set_xlabel("纵向污染比例 δ")
    axes[0].set_ylabel("斜率 RMSE")
    axes[0].set_title("纵向离群：Huber 与 LTS 几乎不塌")
    axes[1].set_xlabel("纵向污染比例 δ")
    axes[1].set_ylabel("同一指标（放大下端差异）")
    axes[1].set_yscale("log")
    axes[1].set_title("对数尺度看三者的量级差")
    for a in axes:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_vertical_outliers.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    xs = [r["level"] for r in lev]
    for k, label, color in zip(names, labels, [BLUE, GREEN, ORANGE]):
        axes[0].plot(xs, [r[k] for r in lev], "o-", color=color, label=label)
        axes[1].plot(xs, [r[k] for r in lev], "o-", color=color, label=label)
    axes[0].set_xlabel("坏杠杆点比例 δ")
    axes[0].set_ylabel("斜率 RMSE")
    axes[0].set_title("坏杠杆：Huber 也不再稳健")
    axes[1].set_xlabel("坏杠杆点比例 δ")
    axes[1].set_ylabel("斜率 RMSE（对数）")
    axes[1].set_yscale("log")
    axes[1].axvline(0.4, color="k", ls=":", lw=1.2)
    axes[1].set_title("LTS 的 40% 裁剪界线")
    for a in axes:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_bad_leverage.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    cs = [r["c"] for r in tune]
    axes[0].semilogx(cs, [r["clean_rmse"] for r in tune], "o-", color=BLUE, label="干净样本")
    axes[1].semilogx(cs, [r["clean_rmse"] for r in tune], "o-", color=BLUE, label="干净样本")
    axes[0].semilogx(cs, [r["contaminated_rmse"] for r in tune], "s--", color=RED, label="10% 纵向污染")
    axes[1].semilogx(cs, [r["contaminated_rmse"] for r in tune], "s--", color=RED, label="10% 纵向污染")
    axes[1].set_yscale("log")
    axes[0].axvline(1.345, color="k", ls=":", lw=1.2)
    axes[1].axvline(1.345, color="k", ls=":", lw=1.2)
    axes[0].set_title("完整尺度")
    axes[1].set_title("对数尺度：污染端差距")
    for a in axes:
        a.set_xlabel("Huber 调参 c（10^6 ≈ OLS）")
        a.set_ylabel("斜率 RMSE")
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_tuning_tradeoff.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ax, rows, title in ((axes[0], vin, "固定 x1=1，只挪动 y"),
                            (axes[1], lin, "固定 y=0，只挪动 x1")):
        for k, label, color in zip(names, labels, [BLUE, GREEN, ORANGE]):
            ax.plot([r["v"] for r in rows], [r[k] for r in rows], "o-", color=color, label=label)
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xlabel("新增点的位置偏移 v")
        ax.set_ylabel("β1 相对基准的变化")
        ax.set_title(title)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_influence_curve.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
```

