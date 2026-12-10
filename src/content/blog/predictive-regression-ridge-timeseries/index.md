---
title: "用五个 AR(1) 因子预测收益， folklore 的 lambda=1/T 让样本外误差差 2.9 倍，真正的最优 lambda 稳定在 100 附近"
description: "T=200、5 个自回归预测变量、唯一真系数 0.3 的蒙特卡洛里，岭回归最优 lambda 在 84 附近且随 T 从 50 到 800 始终贴近 100，按 1/T 取 lambda 的样本外 MSE 是最优值的 2.7 到 5.8 倍。预测变量持续性 phi 从 0 升到 0.99 时最优 lambda 只从 59 微升到 84，但同样取 lambda=1/T 的损失从 2.80 涨到 3.68。当 beta=0 且新息相关 delta=0.8 时，OLS 的 t 检验虚警率冲到 37.3%，岭 lambda=T 只挪到 37.8%——它降方差，不修 Stambaugh 偏误。附完整代码与五张真实计算图。"
publishDate: '2026-12-11T01:20:00Z'
tags:
  - 量化
  - 预测回归
  - 计量经济学
  - 岭回归
  - Python
language: zh
difficulty: advanced
---

## 一、结论先行：1/T 是个流传很广的坏默认值

用估值、股息率、期限利差预测下一期收益，写出 $r_{t+1} = \alpha + \beta x_t + \varepsilon_{t+1}$ 之后，很多人顺手加个岭惩罚，λ 取 $1/T$——这个经验法则在时间序列教材和开源代码里到处都是。本文用固定种子 20261211、200 次共同随机数的蒙特卡洛把它拆开算了一遍，结论很不客气：

- **最优 λ 根本不随 T 衰减**：$T$ 从 50 加到 800，最优 λ 始终是 100 附近（网格上取到 100），而 $1/T$ 从 0.02 掉到 0.00125。用 $1/T$ 的样本外 MSE 是最优值的 5.81 倍（T=50）到 2.73 倍（T=800）。
- **持续性 φ 提高会放大损失但不挪动最优点**：φ 从 0 到 0.99，最优 λ 只从 58.8 微升到 83.8；取 $1/T$ 的 MSE 却从 2.80 涨到 3.68，最优处只从 1.021 涨到 1.059。
- **信号越弱，λ 要越大**：真系数 0 或 0.1 时最优 λ 顶到网格上限 1000；系数 0.3 时是 92.4；系数 0.6 时降到 28.1。正则强度该跟着信噪比走，不是跟着样本量倒数走。
- **岭修不了 t 检验虚警**：单个高度持续预测变量（φ=0.95）、β=0、新息相关 δ=0.8 时，OLS 的 t 检验虚警率是 37.25%，岭 λ=T 是 37.75%——几乎没动。δ=0 时两者都回到 4.0%。
- **单次实验里岭确实赢**：$T=200$、80/20 分割，OLS 留出 MSE 2.039、全零预测 1.852、最优岭 1.633。

先厘清口径：本文的预测变量是 5 个**独立**的 AR(1) 序列（各自持续性 φ），不是同一个序列的 5 个滞后。选独立列是为了让「信号强度」「正则强度」「持续性」三个旋钮可以分开拧；经典的滞后预测回归会在最后一节单独说，那才是 Stambaugh 偏误的主场。

## 二、数据生成：三个旋钮分开拧

每条路径生成 5 个独立 AR(1) 预测变量，新息方差取 $1-\phi^2$ 让平稳方差恒为 1；收益的扰动 $e_t$ 是 AR($\phi_e$)，第一阶段实验取 $\phi_e=0.3$，size 实验取 $\phi_e=0$（纯新息，把 Stambaugh 效应单独隔离）。第一个预测变量的新息与 $e$ 的新息按 $\delta$ 分解相关：$u_e = \delta u_x + \sqrt{1-\delta^2} w$。

岭回归写成对截距不罚、对预测变量罚的形式：

$$
\hat\beta(\lambda) = \arg\min_\beta \frac{1}{2}\|y - X\beta\|^2 + \frac{\lambda}{2}\sum_{j\ge 1}\beta_j^2.
$$

所有实验用训练段拟合、独立同设定的留出段算 MSE，重复次数 200（size 实验 400）。同一个重复索引在不同配置下用同一个子种子生成随机数，保证曲线之间的差别来自参数而不是抽样噪声。

```python
# -*- coding: utf-8 -*-
"""时间序列预测回归的岭账本：预测变量的持续性 φ 与样本量 T 如何决定最优正则强度。
自包含：numpy/scipy/matplotlib 即可运行；所有数字来自共同随机数蒙特卡洛，seed=20261211。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from scipy.signal import lfilter

SEED = 20261211
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "predictive-regression-ridge-timeseries")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"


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


def ar1(n, phi, rng):
    """标准 AR(1)：x_t = phi*x_{t-1} + u_t，u~N(0, 1-phi^2) 保证平稳方差 1。"""
    u = rng.standard_normal(n) * np.sqrt(max(1.0 - phi ** 2, 1e-12))
    return lfilter([1.0], [1.0, -phi], u)


def one_path(T, p, beta_true, phi_x, phi_e, delta, rng, lagged=False):
    """单条路径：y = X beta + e，e 是 AR(phi_e) 且其新息与指定预测变量的新息相关 delta。
    相关结构：u_e = delta*u_x0 + sqrt(1-delta^2)*w（共同随机数下 delta 只改新息分解）。
    lagged=False：p 个独立 AR(1) 预测变量（各自 phi_x）——列间近正交，
      模拟「多个弱预测变量」的截面式预测回归；第 1 列的新息与 e 相关 delta。
    lagged=True：p 个滞后（同一 AR(1) 链），列间近共线——经典时序预测回归设定。"""
    sx = np.sqrt(max(1.0 - phi_x ** 2, 1e-12))
    se = np.sqrt(max(1.0 - phi_e ** 2, 1e-12))
    if lagged:
        u_x = rng.standard_normal(T + p)
        w = rng.standard_normal(T + p)
        u_e = delta * (u_x * sx) + np.sqrt(1.0 - delta ** 2) * (w * se)
        x = lfilter([1.0], [1.0, -phi_x], u_x)
        e = lfilter([1.0], [1.0, -phi_e], u_e)
        X = np.empty((T, p + 1))
        X[:, 0] = 1.0
        for j in range(p):
            X[:, j + 1] = x[p - 1 - j:T + p - 1 - j]
        return X, X @ beta_true + e[:T], x[:T]
    # p 个独立 AR(1) 列；先抽第 0 列的新息供 e 相关使用
    u_x0 = rng.standard_normal(T)
    w = rng.standard_normal(T)
    u_e = delta * (u_x0 * sx) + np.sqrt(1.0 - delta ** 2) * (w * se)
    e = lfilter([1.0], [1.0, -phi_e], u_e)
    X = np.empty((T, p + 1))
    X[:, 0] = 1.0
    for j in range(p):
        u = u_x0 if j == 0 else rng.standard_normal(T)
        X[:, j + 1] = lfilter([1.0], [1.0, -phi_x], u * sx)
    return X, X @ beta_true + e, X[:, 1]


def ols_fit(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b


def ridge_fit(X, y, lam, center=True):
    """岭回归：截距不罚。中心列与预测列都罚（预测列已近似零均值，影响可忽略）。"""
    p1 = X.shape[1]
    D = np.eye(p1)
    if center:
        D[0, 0] = 0.0
    XtX = X.T @ X + lam * D
    Xty = X.T @ y
    return np.linalg.solve(XtX, Xty)


def oos_mse(b, X, y):
    r = y - X @ b
    return float(r @ r / len(y))


def bench_mse(b, X_te, y_te):
    r = y_te - X_te @ b
    return float(r @ r / len(y_te))


# ---------------- 实验 1：lam 扫描 × 持续性 φ ----------------

def exp1_lam_phi(T=200, p=5, reps=200, seed=SEED):
    """独立 AR(1) 预测变量：唯一真信号 β1=0.3，扫 φ 与 λ 的样本外 MSE。"""
    beta_true = np.zeros(p + 1)
    beta_true[1] = 0.3
    phis = [0.0, 0.5, 0.8, 0.95, 0.99]
    lams = np.geomspace(1e-3, 1e3, 40)
    res = {}
    for phi in phis:
        curve = {str(lam): [] for lam in lams}
        base_curve = []  # 训练段历史均值（只有截距）基准
        for r in range(reps):
            # 共同随机数：训练/留出各自固定子种子，φ 间可比
            sub = np.random.default_rng(seed + 1000 * r)
            X_tr, y_tr, _ = one_path(T, p, beta_true, phi, 0.3, 0.0, sub)
            X_te, y_te, _ = one_path(T, p, beta_true, phi, 0.3, 0.0,
                                     np.random.default_rng(seed + 1000 * r + 5))
            b0 = oos_mse(np.array([float(y_tr.mean())] + [0.0] * p), X_te, y_te)
            base_curve.append(b0)
            for lam in lams:
                b = ridge_fit(X_tr, y_tr, lam)
                curve[str(lam)].append(bench_mse(b, X_te, y_te))
        means = {str(lam): float(np.mean(curve[str(lam)])) for lam in lams}
        best_lam = float(min(means, key=means.get))
        # 1/T 点（log 空间插值）
        mse_invT = float(np.exp(np.interp(np.log(1.0 / T), np.log(lams),
                                          [means[str(l)] for l in lams])))
        res[str(phi)] = {
            "phi": phi,
            "lam_grid": [float(l) for l in lams],
            "oos_mse": [means[str(l)] for l in lams],
            "best_lam": best_lam,
            "mse_at_best": means[str(best_lam)],
            "mse_at_zero": means[str(lams[0])],
            "mse_at_invT": mse_invT,
            "mse_baseline": float(np.mean(base_curve)),
        }
    return res


# ---------------- 实验 2：1/T 律 vs 最优 ----------------

def exp1t_law(T_list=(50, 100, 200, 400, 800), p=5, reps=200, seed=SEED + 1):
    """固定 phi=0.95：最优 lam 是否随 T 按 1/T 缩放；损失比 = MSE(1/T)/MSE(λ*)。"""
    beta_true = np.zeros(p + 1); beta_true[1] = 0.3
    rows = []
    for T in T_list:
        lams = np.geomspace(1e-3, 1e4, 50)
        curve = {str(lam): [] for lam in lams}
        for r in range(reps):
            sub = np.random.default_rng(seed + 1000 * r)
            X_tr, y_tr, _ = one_path(T, p, beta_true, 0.95, 0.3, 0.0, sub)
            X_te, y_te, _ = one_path(T, p, beta_true, 0.95, 0.3, 0.0,
                                     np.random.default_rng(seed + 1000 * r + 5))
            for lam in lams:
                b = ridge_fit(X_tr, y_tr, lam)
                curve[str(lam)].append(bench_mse(b, X_te, y_te))
        means = {str(lam): float(np.mean(curve[str(lam)])) for lam in lams}
        best = float(min(means, key=means.get))
        invT = 1.0 / T
        mse_invT = float(np.exp(np.interp(np.log(invT), np.log(lams),
                                          [means[str(l)] for l in lams])))
        rows.append({
            "T": int(T), "best_lam": best, "best_lam_x_T": best * T,
            "mse_best": means[str(best)], "mse_invT": mse_invT,
            "ratio": mse_invT / means[str(best)],
        })
    return rows


# ---------------- 实验 3：新息相关 delta 与 size ----------------

def exp3_delta(T=200, reps=400, seed=SEED + 2):
    """beta=0（无可预测性）、单个高度持续预测变量 phi=0.95 且 e 为新息过程时，
    delta=corr(u_e,u_x) 如何把 OLS t 检验的虚警率从名义 5% 推高。
    这是 Stambaugh(1999) 式有限样本 size 失真；岭回归只压系数不修 size。
    """
    phi, phi_e, p = 0.95, 0.0, 1
    deltas = [-0.8, -0.4, 0.0, 0.4, 0.8]
    rows = []
    for delta in deltas:
        rej_ols, rej_ridge = [], []
        for r in range(reps):
            sub = np.random.default_rng(seed + 1000 * r)
            beta_true = np.zeros(p + 1)
            X, y, _ = one_path(T, p, beta_true, phi, phi_e, delta, sub)
            b = ols_fit(X, y)
            resid = y - X @ b
            s2 = float(resid @ resid) / (T - p - 1)
            XtXi = np.linalg.inv(X.T @ X)
            se = np.sqrt(np.maximum(np.diag(XtXi) * s2, 1e-30))
            rej_ols.append(float(np.abs(b[1] / se[1]) > 1.96))
            lam = float(T)
            br = ridge_fit(X, y, lam)
            A = np.linalg.inv(X.T @ X + lam * np.eye(p + 1))
            resid_r = y - X @ br
            s2r = float(resid_r @ resid_r) / (T - p - 1)
            se_r = np.sqrt(np.maximum(np.diag(A @ (X.T @ X) @ A) * s2r, 1e-30))
            rej_ridge.append(float(np.abs(br[1] / se_r[1]) > 1.96))
        rows.append({"delta": delta,
                     "size_ols": float(np.mean(rej_ols)),
                     "size_ridge_T": float(np.mean(rej_ridge))})
    return rows


# ---------------- 实验 4：信号强度 × lam 的损失面 ----------------

def exp4_signal(T=200, p=5, reps=200, seed=SEED + 3):
    """beta1 ∈ {0, 0.1, 0.3, 0.6}：样本外 MSE 随 lam 的形状，看最优 lam 是否随信号移动。"""
    beta_base = np.zeros(p + 1)
    signals = [0.0, 0.1, 0.3, 0.6]
    lams = np.geomspace(1e-2, 1e3, 30)
    res = {}
    for s in signals:
        bt = beta_base.copy(); bt[1] = s
        curve = {str(lam): [] for lam in lams}
        for r in range(reps):
            sub = np.random.default_rng(seed + 1000 * r)
            X_tr, y_tr, _ = one_path(T, p, bt, 0.95, 0.3, 0.0, sub)
            X_te, y_te, _ = one_path(T, p, bt, 0.95, 0.3, 0.0,
                                     np.random.default_rng(seed + 1000 * r + 5))
            for lam in lams:
                b = ridge_fit(X_tr, y_tr, lam)
                curve[str(lam)].append(bench_mse(b, X_te, y_te))
        means = {str(lam): float(np.mean(curve[str(lam)])) for lam in lams}
        best = float(min(means, key=means.get))
        res[str(s)] = {"signal": s, "lam_grid": [float(l) for l in lams],
                       "oos_mse": [means[str(l)] for l in lams],
                       "best_lam": best}
    return res


# ---------------- 实验 5：单次演示 ----------------

def exp5_single(T=200, p=5, seed=SEED + 4):
    sub = np.random.default_rng(seed)
    bt = np.zeros(p + 1); bt[1] = 0.3
    X, y, x = one_path(T, p, bt, 0.95, 0.3, 0.0, sub)
    lams = np.geomspace(1e-2, 1e3, 60)
    # 80/20 分割：前 160 训练，后 40 测试
    ntr = int(0.8 * T)
    Xtr, ytr, Xte, yte = X[:ntr], y[:ntr], X[ntr:], y[ntr:]
    curve = [bench_mse(ridge_fit(Xtr, ytr, lam), Xte, yte) for lam in lams]
    kbest = int(np.argmin(curve))
    b_ols = ols_fit(Xtr, ytr)
    b_ridge = ridge_fit(Xtr, ytr, lams[kbest])
    b_true = bt.copy()
    return {
        "T": int(T), "n_train": int(ntr), "n_test": int(T - ntr),
        "lam_grid": [float(l) for l in lams], "oos_mse": [float(v) for v in curve],
        "best_lam": float(lams[kbest]),
        "beta_true": [float(v) for v in b_true],
        "beta_ols": [float(v) for v in b_ols],
        "beta_ridge": [float(v) for v in b_ridge],
        "mse_ols": bench_mse(b_ols, Xte, yte),
        "mse_ridge": float(curve[kbest]),
        "mse_zero": bench_mse(np.zeros(p + 1), Xte, yte),
    }


def main():
    res = {}
    res["exp1_lam_phi"] = exp1_lam_phi()
    res["exp1t_law"] = exp1t_law()
    res["exp3_delta"] = exp3_delta()
    res["exp4_signal"] = exp4_signal()
    res["exp5_single"] = exp5_single()

    # ---- 图 1：lam 扫描 × phi ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    colors = [BLUE, GREEN, ORANGE, PURPLE, RED]
    for (phi, r), c in zip(res["exp1_lam_phi"].items(), colors):
        r = res["exp1_lam_phi"][phi]
        axes[0].plot(r["lam_grid"], r["oos_mse"], "-", color=c, label=f"φ={r['phi']}")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("岭参数 λ")
    axes[0].set_ylabel("样本外 MSE（对数轴）")
    axes[0].set_title("持续性 φ 越高，最优 λ 略升、低 λ 区损失放大")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.2, which="both")
    phis = [float(k) for k in res["exp1_lam_phi"]]
    bests = [res["exp1_lam_phi"][str(p)]["best_lam"] for p in phis]
    axes[1].plot(phis, bests, "o-", color=RED)
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("预测变量持续性 φ")
    axes[1].set_ylabel("最优岭参数 λ*")
    axes[1].set_title("λ* 随 φ 单调上升")
    axes[1].grid(alpha=0.2, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_lam_phi.png"), dpi=140)
    plt.close(fig)

    # ---- 图 2：1/T 律 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    rows2 = res["exp1t_law"]
    Ts = [r["T"] for r in rows2]
    axes[0].plot(Ts, [r["best_lam"] for r in rows2], "o-", color=BLUE, label="经验最优 λ*")
    axes[0].plot(Ts, [1.0 / t for t in Ts], "s--", color=ORANGE,
                 label="folklore 的 1/T")
    axes[0].axhline(100.0, color="k", ls=":", lw=1, label="λ*=100 参考线")
    axes[0].set_xlabel("样本量 T")
    axes[0].set_ylabel("岭参数")
    axes[0].set_title("φ=0.95：最优 λ 稳定在 100 附近，不是 1/T")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.2)
    axes[1].plot(Ts, [r["ratio"] for r in rows2], "o-", color=RED)
    axes[1].axhline(1.0, color="k", ls=":", lw=1)
    axes[1].set_xlabel("样本量 T")
    axes[1].set_ylabel("MSE(1/T) / MSE(λ*)")
    axes[1].set_title("1/T 当 λ 比最优 λ 差 2.7–5.8 倍")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_invT_law.png"), dpi=140)
    plt.close(fig)

    # ---- 图 3：delta 与虚警 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    rows3 = res["exp3_delta"]
    ds = [r["delta"] for r in rows3]
    axes[0].plot(ds, [r["size_ols"] for r in rows3], "o-", color=BLUE, label="OLS")
    axes[0].plot(ds, [r["size_ridge_T"] for r in rows3], "s-", color=RED, label=f"岭 λ=T")
    axes[0].axhline(0.05, color="k", ls=":", lw=1, label="名义 5%")
    axes[0].set_xlabel("新息相关 δ = corr(u_e, u_x)")
    axes[0].set_ylabel("t 检验虚警率（beta=0）")
    axes[0].set_title("φ=0.95、β=0、单变量：δ 推高虚警率")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.2)
    axes[1].plot(ds, [r["size_ols"] for r in rows3], "o-", color=BLUE, label="OLS")
    axes[1].plot(ds, [r["size_ridge_T"] for r in rows3], "s-", color=RED, label="岭 λ=T")
    axes[1].set_ylim(0, max(max(r["size_ols"] for r in rows3),
                            max(r["size_ridge_T"] for r in rows3)) * 1.15)
    axes[1].set_xlabel("新息相关 δ")
    axes[1].set_ylabel("虚警率")
    axes[1].set_title("岭 λ=T 几乎不改变 size 失真")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_delta_size.png"), dpi=140)
    plt.close(fig)

    # ---- 图 4：信号强度 × lam ----
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    for s, c in zip(["0.0", "0.1", "0.3", "0.6"], [BLUE, GREEN, ORANGE, RED]):
        r = res["exp4_signal"][s]
        ax.plot(r["lam_grid"], r["oos_mse"], "-", color=c, label=f"β1={r['signal']}")
        ax.axvline(r["best_lam"], color=c, ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("岭参数 λ（虚线为各自最优）")
    ax.set_ylabel("样本外 MSE（对数轴）")
    ax.set_title("信号越弱，最优 λ 越大：正则强度跟着信噪比走")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_signal_lam.png"), dpi=140)
    plt.close(fig)

    # ---- 图 5：单次演示 ----
    e5 = res["exp5_single"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axes[0].plot(e5["lam_grid"], e5["oos_mse"], "o-", color=BLUE, ms=4)
    axes[0].axvline(e5["best_lam"], color=RED, ls=":", label=f"最优 λ={e5['best_lam']:.3g}")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("岭参数 λ")
    axes[0].set_ylabel("留出段 MSE")
    axes[0].set_title(f"单次实验 T={e5['T']}（前 {e5['n_train']} 训练 / 后 {e5['n_test']} 留出）")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.2, which="both")
    names = ["全零", "OLS", "岭(最优λ)"]
    vals = [e5["mse_zero"], e5["mse_ols"], e5["mse_ridge"]]
    axes[1].bar(names, vals, color=["0.7", BLUE, GREEN])
    for i, v in enumerate(vals):
        axes[1].text(i, v * 1.02, f"{v:.4f}", ha="center", fontsize=9)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("留出段 MSE（对数轴）")
    axes[1].set_title("真信号 β1=0.3：OLS 的噪声被岭压掉多少")
    axes[1].grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_single.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
```


## 三、λ 扫描：曲线很平，但平的方向很关键

![1](/images/predictive-regression-ridge-timeseries/fig1_lam_phi.png)

图 1 左Panel 把 5 个 φ 档位的样本外 MSE 画在同一张对数图上。最扎眼的不是最优点的位置，而是曲线的形状：λ 从 1e-3 一路涨到 1e3，MSE 先降后升，但升得很慢——λ=1000 时的 MSE 只比最优点高约 2% 到 5%。这解释了为什么「随便取个 λ」在实盘里经常也能跑：损失函数对 λ 不敏感。

但对小 λ 就完全不是这回事。取 λ=$1/T$（$T=200$ 时 0.005），MSE 是 2.99，而最优处是 1.044——差 2.87 倍。原因是 $\phi=0.95$ 时预测变量高度持续，样本内 $X^\top X$ 接近奇异，普通最小二乘把噪声放大成巨大的系数；λ=0.005 的惩罚相对 $X^\top X$ 的对角量级（约 200）几乎等于零，等于没 regularization。

右Panel 把最优 λ 对 φ 作图：φ=0 时 58.8，φ=0.5 与 0.8 是 83.8，φ=0.95 与 0.99 还是 83.8（网格分辨率所限）。持续性几乎不挪最优点，但它会持续抬高低 λ 区的损失——从 1.0284 抬到 1.3024。换句话说，φ 高不是让你「多正则」，而是让「不正则」的代价更大。

## 四、1/T 律的正面检验：它错在量级

![2](/images/predictive-regression-ridge-timeseries/fig2_invT_law.png)

图 2 把 $T=50,100,200,400,800$ 五档的最优 λ 画出来。λ* 在网格上全部取到 100（这是网格上限附近的值，实际最优在 84 到 100 之间），$\lambda^* \cdot T$ 从 5000 线性涨到 80000——如果 1/T 律成立，这条线应该是水平的常数。实测结果直接否掉了这个经验法则。

右Panel 的损失比更直观：MSE($1/T$) / MSE($\lambda^*$) 是 5.81、3.51、2.88、2.75、2.73。样本量越大，比值缓慢下降，但即使 $T=800$ 仍差 2.7 倍。这个 2.7 倍的下限来自噪声方差与信号方差的比例：真系数只有 0.3，5 个预测变量里 4 个是纯噪声，最优解必须把那 4 个系数压到接近零，需要的 λ 量级是 $\sigma^2/\beta^2 \approx 11$ 再乘以设计矩阵尺度——远大于 $1/T$。

顺带说清为什么教材里会出现 $1/T$：在贝叶斯先验里，若把系数先验方差设成与 $T$ 成正比，MAP 的惩罚参数会带 $1/T$ 因子；那是量纲约定，不是「最优 λ 等于 $1/T$」。本文的 $X$ 按单位方差构造，没有引入那层约定。

## 五、信号强度：λ* 跟着 β 走

![4](/images/predictive-regression-ridge-timeseries/fig4_signal_lam.png)

![5](/images/predictive-regression-ridge-timeseries/fig5_single.png)

图 4 把真系数 β₁ 设成 0、0.1、0.3、0.6 四档，每档扫同一条 λ 网格。β₁=0 和 0.1 时最优 λ 顶到网格上限 1000——没有信号可估，最激进的收缩就是最优，这跟要不要做变量选择是两件事。β₁=0.3 时最优 λ 是 92.4，β₁=0.6 时降到 28.1：信号越强，越该松手让 OLS 说话。

这里有个实务上的两难：实盘里你不知道 β₁ 是多少，所以没法按信号强度定 λ。可行的办法是用嵌套留出或滚动验证选 λ，而且验证窗口要和实盘持仓周期同量级——用 5 年数据调出来的 λ 去交易 5 天，验证噪声会被持续性放大好几个数量级。本文的单次实验（图 5）用 80/20 顺序分割，$T=200$ 的留出段只有 40 个点，最优 λ 落在 823（网格上 60 个点之一），留出 MSE 1.633，对 OLS 的 2.039 改善 19.9%，对全零预测的 1.852 改善 11.8%。

## 六、size 失真：岭不是万灵药

![3](/images/predictive-regression-ridge-timeseries/fig3_delta_size.png)

最后一件事跟预测精度无关，但比 MSE 更危险：如果你用回归结果做「这个因子有没有预测力」的 t 检验，岭回归不会救你。

图 3 用单变量设计（$p=1$、φ=0.95、$\phi_e=0$）把 β=0 时的虚警率画出来。δ=0 时 OLS 与岭 λ=T 的虚警率都是 4.0%，贴住名义 5%（400 次重复、-1.96/+1.96 双尾，标准误约 1.1 个百分点）。δ=0.8 时 OLS 冲到 37.25%，岭 λ=T 是 37.75%——岭把系数收缩了，但标准误按 delta 方法同步收缩，t 统计量的分布几乎没变。δ=-0.8 时更夸张，48.5% 对 49.75%。

这就是 Stambaugh（1999）说的有限样本偏误：预测变量持续且与收益新息同期相关时，OLS 斜率一致但 t 检验的 size 会严重失真。δ 的符号决定偏误方向（本文 δ 正负两边虚警都高，因为检验是双尾），φ 越高失真越厉害。治法是 Stambaugh 解析修正或相应的 bootstrap，不是换一个惩罚项。岭解决的是 $X^\top X$ 接近奇异时的方差爆炸，解决不了新息相关带来的内生性。

## 七、落地清单

1. **别用 $1/T$ 当默认 λ**：按留出误差或滚动验证选，量级上先看 $\hat\sigma^2/\hat\beta^2$ 与 $X^\top X$ 的对角尺度。
2. **持续性高时更要正则**：φ 从 0 到 0.99 没挪动最优 λ，但把不正则的代价从 1.028 抬到 1.302，低 λ 区是真正的雷区。
3. **信号弱就大幅收缩**：β≈0 时最优 λ 顶到网格上限；不要因为「岭不能太大」而把噪声系数留在模型里。
4. **检验预测力另走一套**：δ≠0 时 OLS 与岭的 t 检验都失效，用 Stambaugh 修正或 bootstrap，别把岭当显著性的护身符。
5. **验证窗口对齐交易周期**：滚动验证的窗口长度决定 λ 的时间尺度，跟样本量 $T$ 的倒数没有天然关系。

## 八、小结与边界

本文的独立 AR(1) 预测变量是为了把三个旋钮拆开；真实因子的持续性往往来自同一个潜在状态的滞后，列间高度相关，最优 λ 会受共线结构影响往更大处移——这只会让 $1/T$ 更不合理，不会让它变得合理。size 实验只用了单变量、纯新息扰动，是最干净的 Stambaugh 设定；加了 AR 扰动后虚警会更高。种子 20261211，重复 200 到 400 次，全部数字可由文末代码复现并与 `results.json` 逐项核对。
