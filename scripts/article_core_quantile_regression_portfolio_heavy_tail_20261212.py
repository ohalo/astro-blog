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
