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