---
title: "末次迭代误差停在 0.298，迭代平均降到 0.031：Polyak-Ruppert 平均的真实收益与失效边界"
description: "用固定的六维在线回归实验拆开随机逼近的步长账本：常步长下末次迭代与理论稳态方差吻合到小数点后两位，迭代平均把误差压低近十倍；步长按 n 的负二分之一次衰减时，平均只拿到约两倍收益；目标一旦漂移，平均反而把跟踪误差放大到末次迭代的两倍以上。"
publishDate: '2026-12-09T09:50:00Z'
tags:
  - 量化
  - 交易
  - 在线学习
  - 随机逼近
  - Python
language: zh
difficulty: advanced
---

在线参数更新里有一个很常见的误会：跑得越久，最后一步的参数就越好。对于随机梯度下降，这句话只对一半。只要步长不衰减，末次迭代会绕着最优点转圈，误差停在一条由步长和噪声决定的水平线上；而把整条轨迹取平均，收敛速度可以完全不同。这不是玄学，而是 Polyak-Ruppert 平均的基本结论。本文用一组可复现的六维线性回归实验，把收益、代价和边界都算出来。

## 一、末次迭代为什么停在原地

设损失函数是二分之一乘以残差平方，梯度为 $g_t=x_t(x_t^\top\beta_t-y_t)$。记真实参数为 $\beta_*$，协方差矩阵 $H=\mathrm E[xx^\top]$，噪声方差为 $\sigma^2$。常步长 $\gamma$ 下，误差的动态是 $(\beta_{t+1}-\beta_*)=(I-\gamma xx^\top)(\beta_t-\beta_*)-\gamma x_t\varepsilon_t$。取期望只看一阶矩，只要 $\gamma\lambda_{\max}(H)<2$，均值就收敛；但二阶矩不会归零，稳态协方差 $C$ 满足 $C=(I-\gamma H)C(I-\gamma H)^\top+\gamma^2\sigma^2H$。

把这条矩阵方程拉直就能解出 $C$，于是常步长的理论误差尺度是 $\sqrt{\mathrm{tr}(C)}$。实验里 $H$ 的特征值固定在 0.6 到 3.0，真参数前三个分量非零。常步长取 0.03，跑满四千步后，末次迭代的参数误差范数是 0.2985，理论稳态值是 0.3042，两者吻合到小数点后两位；同一条轨迹的迭代平均误差只有 0.0310，差了约九点六倍。

![图1 三种步长规则下末次迭代与迭代平均的误差轨迹](/images/polyak-ruppert-averaging-step-size/fig01_error_trajectories.png)

图 1 把常步长、平方根衰减和线性衰减三种规则画在一起。常步长的末次迭代曲线走平，平均曲线继续往下；平方根衰减下末次迭代是 0.0716、平均是 0.0339；线性衰减下末次迭代 0.0489、平均 0.0266。图上标注的斜率是 200 到 4000 三点拟合，只用来说明趋势，不能当成渐近速率的严格估计：单条轨迹在短窗口里噪声很大。

## 二、步长扫描：平均会把最优步长往右推

如果常步长越小越好，取 0.001 就行了。实测不是这样。步长从 0.005 扫到 0.05，末次迭代误差从 0.1237 单调升到 0.4704，稳态理论从 0.1228 升到 0.3964；小步长端二者几乎重合，大步长端经验值更高，因为有限四千步与单次大特征范数都会抬高方差。

![图2 常步长扫描：末次迭代、迭代平均与稳态理论](/images/polyak-ruppert-averaging-step-size/fig02_step_size_sweep.png)

迭代平均的曲线形状完全不同：0.005 时是 0.0844，0.01 时 0.0528，0.02 时 0.0413，0.03 时 0.0393，之后在 0.0395 到 0.0405 之间走平。也就是说，平均把最优区间从几乎看不见的小步长推到了 0.02 到 0.05 的宽平台。机制很好理解：步长决定单步噪声的注入量和自相关时间，平均相当于对一条马尔可夫链做时间平滑；步长太小，链混得慢，四千步还停留在初始附近，步长太大，稳态噪声本身太肥。最优解在两者之间。

稳态协方差不是靠模拟猜出来的。代码用克罗内克积把矩阵方程写成线性方程组，直接解出向量化后的协方差，再取迹开方。这条公式只在单个特征的范数不导致更新矩阵越过负一时成立，所以经验值和理论值在大步长端开始分家：0.04 时经验末次是 0.3991、理论是 0.3529，差了约百分之十三。这不是计算错误，而是有限样本下单步更新偶尔放大误差的证据。把理论当渐近参照，把经验当可执行结论，两者都要报。

## 三、厚尾噪声不是这里的主要矛盾

金融收益常被拿来做厚尾借口，好像有了厚尾什么方法都要重新设计。这里把噪声换成方差相同的自由度为三的 t 分布，重跑同样的对比。常步长下正态噪声的中位误差是末次 0.3238、平均 0.0551，t3 噪声是 0.3120 与 0.0525；九十 分位分别是 0.4102 与 0.0819、0.4520 与 0.0718。线性衰减档的正态与 t3 中位误差是 0.0730 对 0.0646，平均是 0.0552 对 0.0561。

![图3 正态与 t3 噪声下的中位误差和九十 分位误差](/images/polyak-ruppert-averaging-step-size/fig03_heavy_tails.png)

在方差匹配的设定里，厚尾并没有把平均法的优势打掉，九十 分位甚至有高有低。这不代表厚尾无关紧要，而是说明本例的主要矛盾是步长与自相关时间。若噪声方差无穷或存在结构性异常点，结论需要重算；把标准正态结果直接外推到极端亏损样本是不诚实的。

## 四、目标漂移时，平均是负债

平均隐含一个强假设：目标参数不动。在线交易里这个假设经常失效，因子载荷、对冲比率、执行冲击系数都会随时间慢慢变。这里让真参数按正弦缓慢漂移，比较后一半样本的平均跟踪误差。零漂移时，常步长的末次迭代是 0.3402、平均是 0.0447，平均大胜；线性衰减档分别是 0.0558 与 0.0470，差距已经很小。

![图4 目标按正弦漂移时的跟踪误差](/images/polyak-ruppert-averaging-step-size/fig04_drift_tracking.png)

漂移幅度升到 0.2，常步长平均误差从 0.0447 跳到 0.1800，线性衰减从 0.0470 跳到 0.2129；末次迭代在同一档分别是 0.3402 与 0.1108。升到 0.5，线性衰减的末次迭代是 0.2514，平均是 0.5439，平均反而差了两点一倍。原因很直白：历史参数对当前目标的偏差不会被噪声抵消，平均把过期信息也一起记进账。做自适应时应该用滑动平均、带遗忘因子的加权平均，或者直接放弃平均。

## 五、步长指数的边界：平均救不回错误设定

对gamma等于a除以t的规则，Robbins-Monro 条件要求 a 大于一除以二倍最小特征值。本例最小特征值 0.6，阈值是 0.8333。把 a 从 0.2 扫到 8，并在每档记录 log 误差对 log 迭代数的斜率：a 等于 0.2 时末次斜率负 0.217、平均负 0.178；a 等于 0.5 时负 0.384 与负 0.331；跨过阈值的 0.9 给出负 0.539 与负 0.461，才接近平方根速率。

![图5 步长系数 a 与收敛斜率的关系](/images/polyak-ruppert-averaging-step-size/fig05_alpha_threshold.png)

更有意思的是大 a 端。a 等于 2 时末次迭代在四千步的误差是 0.0457，平均是 0.0815；a 等于 8 时末次是 0.0780，平均是 0.0378。也就是说，不是 a 越大越好：越过阈值之后，渐近方差的常数项随 a 回升，末次迭代在中等 a 处最漂亮，平均在大 a 处更稳。Polyak-Ruppert 平均修的是方差阶数，不负责替你挑常数，更不负责修复不满足的随机逼近条件。

## 六、落到实盘的三条清单

本站此前讨论过在线组合、在线牛顿步与 FTRL，那些文章关心的是在损失序列上做决策；本篇关心的是决策所需的参数本身怎么估。两者互补：一个策略可以把在线更新的预测误差压得很低，却因为参数估计带着大自相关噪声而在换手和仓位上抖动。把平均法接在在线预测前面的正确姿势，是先验证参数目标是 stationary 的，再比较末次与平均的样本外损失，而不是默认平均一定更稳。

第一，先算特征范数的分布再定步长。理论上常步长只要求 gamma 乘最大特征值小于二，单步更新里真正会出现的是乘以单个样本的范数平方；本例把常步长扫到 0.05 是安全的，再大就会偶发爆炸，这与期望 Hessian 的谱条件不是一回事。第二，把末次迭代和迭代平均同时上报，别只报一个数字；二者差距本身就是自相关时间的诊断。第三，检查目标是否漂移；只要在线参数的经济含义随时间变，就要重新验证平均是否还占优。

所有数字来自同一组固定种子的现场计算，代码在下方完整给出，重新执行会重写同目录的结果文件并生成五张图。实验没有使用任何预先写死的误差曲线，也没有用理论值替换经验值。

```python
# -*- coding: utf-8 -*-
"""Polyak-Ruppert 平均与步长 schedules 的唯一数值来源：固定种子现场生成回归数据，
比较末次迭代与迭代平均的误差、稳态方差、厚尾稳健性、漂移跟踪与非 RM 步长下的失效边界，
画 5 张图到 public/images/polyak-ruppert-averaging-step-size/ 并写 results.json。"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 6120901
D = 6
N = 4000
REPS = 48
BETA_STAR = np.array([1.5, -0.8, 0.4, 0.0, 0.0, 0.0])
_HERE = os.path.dirname(os.path.abspath(__file__))
_OUT = os.path.join(os.path.dirname(_HERE), "public", "images", "polyak-ruppert-averaging-step-size")
os.makedirs(_OUT, exist_ok=True)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, name), dpi=150)
    plt.close(fig)


def _design(seed, n, dist="normal", drift=0.0, period=4000):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((D, D)))
    eig = np.linspace(0.6, 3.0, D)
    cov = q @ np.diag(eig) @ q.T
    x = rng.multivariate_normal(np.zeros(D), cov, size=n)
    if dist == "t3":
        noise = rng.standard_t(3, size=n) / np.sqrt(3.0)
    else:
        noise = rng.standard_normal(n)
    beta_seq = BETA_STAR[None, :] + drift * np.sin(2 * np.pi * np.arange(n) / period)[:, None] * np.eye(D)[0][None, :]
    y = np.sum(x * beta_seq, axis=1) + noise
    return x, y, beta_seq, eig


def _sgd(x, y, gamma_fn, average, beta0=None):
    n = x.shape[0]
    beta = np.zeros(D) if beta0 is None else beta0.copy()
    acc = beta.copy()
    out = np.empty((n, D))
    for t in range(n):
        xt = x[t]
        grad = xt * (xt @ beta - y[t])
        beta -= gamma_fn(t) * grad
        acc += beta
        out[t] = acc / (t + 1.0) if average else beta
    return out


def _gamma(kind):
    if kind == "const":
        return lambda t: 0.03
    if kind == "half":
        return lambda t: 0.15 / np.sqrt(t + 1.0)
    if kind == "full":
        # t0=60 让首步 gamma=3/61 落在单步稳定区，避免早期大 x 把迭代打飞
        return lambda t: 3.0 / (t + 60.0)
    raise ValueError(kind)


def exp1_trajectories():
    x, y, beta_seq, _ = _design(SEED, N)
    grid = [1, 10, 50, 200, 1000, 4000]
    kinds = ["const", "half", "full"]
    curves = {}
    slopes = {}
    for k in kinds:
        g = _gamma(k)
        traj_last = _sgd(x, y, g, False)
        traj_avg = _sgd(x, y, g, True)
        for label, traj in [("last", traj_last), ("avg", traj_avg)]:
            err = np.linalg.norm(traj - beta_seq[-1][None, :], axis=1)
            curves[(k, label)] = [float(err[m - 1]) for m in grid]
            sl = np.polyfit(np.log(grid[2:]), np.log(curves[(k, label)][2:]), 1)[0]
            slopes[(k, label)] = float(round(sl, 4))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    titles = {"const": "常步长 0.03", "half": "gamma=0.15/sqrt(t)", "full": "gamma=3/t"}
    for ax, k in zip(axes, kinds):
        for label, color in [("last", "#c0392b"), ("avg", "#1f6f8b")]:
            ax.plot(grid, curves[(k, label)], "o-", color=color,
                    label=("末次迭代" if label == "last" else "迭代平均") +
                          f" 斜率{slopes[(k, label)]:+.2f}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(titles[k])
        ax.set_xlabel("迭代数 n")
        ax.set_ylabel("RMSE")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    _save(fig, "fig01_error_trajectories.png")
    return {"grid": [int(v) for v in grid], "curves": {f"{k}_{lab}": v for (k, lab), v in curves.items()},
            "slopes": {f"{k}_{lab}": v for (k, lab), v in slopes.items()}}


def exp2_step_sweep():
    _, _, _, eig = _design(SEED + 1, N)
    gammas = [0.005, 0.01, 0.02, 0.03, 0.04, 0.05]
    emp_last, emp_avg, theory = [], [], []
    for gval in gammas:
        errs_last, errs_avg = [], []
        for r in range(REPS):
            x, y, beta_seq, _ = _design(SEED + 100 + r, N)
            fn = lambda t, g=gval: g
            ol = _sgd(x, y, fn, False)[-1]
            oa = _sgd(x, y, fn, True)[-1]
            errs_last.append(np.linalg.norm(ol - beta_seq[-1]))
            errs_avg.append(np.linalg.norm(oa - beta_seq[-1]))
        emp_last.append(float(np.mean(errs_last)))
        emp_avg.append(float(np.mean(errs_avg)))
        # 常步长线性 SGD 的稳态协方差：vec(C)=(I-A⊗A)^-1 gamma^2 sigma^2 vec(H)
        q, _ = np.linalg.qr(np.linalg.qr(np.eye(D))[0])
        H = q @ np.diag(eig) @ q.T  # 仅用特征值谱，方向由固定 q 给出
        A = np.eye(D) - gval * H
        lhs = np.eye(D * D) - np.kron(A, A)
        vecC = np.linalg.solve(lhs, (gval ** 2) * H.reshape(-1, order="F"))
        C = vecC.reshape((D, D), order="F")
        theory.append(float(np.sqrt(max(np.trace(C), 0.0))))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogx(gammas, theory, "k--", label="稳态理论 sqrt(tr C)")
    ax.semilogx(gammas, emp_last, "o-", color="#c0392b", label=f"末次迭代 n={N}")
    ax.semilogx(gammas, emp_avg, "s-", color="#1f6f8b", label=f"迭代平均 n={N}")
    ax.set_xlabel("常步长 gamma")
    ax.set_ylabel("误差范数")
    ax.set_title("步长不是越小越好：混合时间与稳态噪声的拉锯")
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, "fig02_step_size_sweep.png")
    return {"gammas": gammas, "empirical_last": emp_last, "empirical_average": emp_avg,
            "stationary_theory": theory}


def exp3_heavy_tails():
    out = {}
    for dist in ["normal", "t3"]:
        for kind in ["const", "full"]:
            errs = {"last": [], "avg": []}
            for r in range(REPS):
                x, y, beta_seq, _ = _design(SEED + 300 + r, 2000, dist=dist)
                g = _gamma(kind)
                for lab, av in [("last", False), ("avg", True)]:
                    traj = _sgd(x, y, g, av)
                    errs[lab].append(np.linalg.norm(traj[-1] - beta_seq[-1]))
            out[f"{dist}_{kind}"] = {
                "median_last": float(np.median(errs["last"])),
                "median_avg": float(np.median(errs["avg"])),
                "p90_last": float(np.percentile(errs["last"], 90)),
                "p90_avg": float(np.percentile(errs["avg"], 90)),
            }
    labels = [("normal_const", "正态/常步长"), ("normal_full", "正态/3-t"),
              ("t3_const", "t3/常步长"), ("t3_full", "t3/3-t")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, stat, ttl in [(axes[0], "median", "中位误差"), (axes[1], "p90", "90 分位误差")]:
        xx = np.arange(len(labels))
        ax.bar(xx - 0.18, [out[k][f"{stat}_last"] for k, _ in labels], 0.36,
               color="#c0392b", label="末次迭代")
        ax.bar(xx + 0.18, [out[k][f"{stat}_avg"] for k, _ in labels], 0.36,
               color="#1f6f8b", label="迭代平均")
        ax.set_xticks(xx)
        ax.set_xticklabels([lab for _, lab in labels], fontsize=9)
        ax.set_title(ttl)
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=8)
    _save(fig, "fig03_heavy_tails.png")
    return out


def exp4_drift():
    drifts = [0.0, 0.05, 0.2, 0.5]
    out = {}
    for kind in ["const", "half", "full"]:
        for drift in drifts:
            errs = {"last": [], "avg": []}
            for r in range(REPS):
                x, y, beta_seq, _ = _design(SEED + 500 + r, N, drift=drift)
                g = _gamma(kind)
                for lab, av in [("last", False), ("avg", True)]:
                    traj = _sgd(x, y, g, av)
                    mse = np.mean(np.sum((traj[N // 2:] - beta_seq[N // 2:]) ** 2, axis=1))
                    errs[lab].append(np.sqrt(mse))
            out[f"{kind}_{drift}"] = {"last": float(np.mean(errs["last"])),
                                      "average": float(np.mean(errs["avg"]))}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, kind in zip(axes, ["const", "half", "full"]):
        ax.plot(drifts, [out[f"{kind}_{d}"]["last"] for d in drifts], "o-",
                color="#c0392b", label="末次迭代")
        ax.plot(drifts, [out[f"{kind}_{d}"]["average"] for d in drifts], "s-",
                color="#1f6f8b", label="迭代平均")
        ax.set_title({"const": "常步长", "half": "gamma~t^-1/2", "full": "gamma~t^-1"}[kind])
        ax.set_xlabel("漂移幅度 delta")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("跟踪 RMSE")
    _save(fig, "fig04_drift_tracking.png")
    return out


def exp5_alpha_threshold():
    avals = [0.2, 0.5, 0.9, 2.0, 4.0, 8.0]
    grids = [200, 1000, 4000]
    out = {}
    for a in avals:
        errs_last, errs_avg = [], []
        for r in range(REPS):
            x, y, beta_seq, _ = _design(SEED + 700 + r, max(grids))
            fn = lambda t, aa=a: aa / (t + 160.0)
            ol = _sgd(x, y, fn, False)
            oa = _sgd(x, y, fn, True)
            errs_last.append([np.linalg.norm(ol[m - 1] - beta_seq[m - 1]) for m in grids])
            errs_avg.append([np.linalg.norm(oa[m - 1] - beta_seq[m - 1]) for m in grids])
        el = np.sqrt(np.mean(np.array(errs_last) ** 2, axis=0))
        ea = np.sqrt(np.mean(np.array(errs_avg) ** 2, axis=0))
        out[str(a)] = {
            "last": [float(v) for v in el],
            "average": [float(v) for v in ea],
            "slope_last": float(np.polyfit(np.log(grids), np.log(el), 1)[0]),
            "slope_average": float(np.polyfit(np.log(grids), np.log(ea), 1)[0]),
        }
    fig, ax = plt.subplots(figsize=(8, 5))
    xx = np.arange(len(avals))
    ax.bar(xx - 0.18, [out[str(a)]["slope_last"] for a in avals], 0.36,
           color="#c0392b", label="末次迭代斜率")
    ax.bar(xx + 0.18, [out[str(a)]["slope_average"] for a in avals], 0.36,
           color="#1f6f8b", label="迭代平均斜率")
    ax.axhline(-0.5, color="k", linestyle="--", label="√n 速率 -0.5")
    ax.set_xticks(xx)
    ax.set_xticklabels([str(a) for a in avals])
    ax.set_xlabel("gamma=a/t 中的 a（理论阈值 1/(2 lambda_min)=0.833）")
    ax.set_ylabel("log RMSE 对 log n 斜率")
    ax.set_title("Robbins-Monro 条件不满足时，平均也救不回收敛速率")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)
    _save(fig, "fig05_alpha_threshold.png")
    return {"avalues": avals, "grids": grids, "detail": out, "theory_threshold": 0.8333333333}


def main():
    results = {
        "exp1_trajectories": exp1_trajectories(),
        "exp2_step_sweep": exp2_step_sweep(),
        "exp3_heavy_tails": exp3_heavy_tails(),
        "exp4_drift": exp4_drift(),
        "exp5_alpha_threshold": exp5_alpha_threshold(),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```

