# -*- coding: utf-8 -*-
"""空间滞后模型：OLS 偏误、Moran's I 的误报与功效、W 错设和 SAR/SEM 混淆。
自包含：numpy/scipy/matplotlib 即可运行；所有统计量来自共同随机数蒙特卡洛。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import t as student_t

SEED = 20261208
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "spatial-lag-model-moran-robustness")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"
Z95 = 1.959963984540054
Z90 = 1.6448536269514722


def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        v = float(v)
    if isinstance(v, complex):
        return float(np.real(v))
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def grid_W(m, kind="rook", seed=0):
    """m×m 规则格网；rook 四邻、queen 八邻、random 随机四邻，均按行标准化。"""
    n = m * m
    W = np.zeros((n, n))
    rng = np.random.default_rng(seed)
    shifts = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if kind == "queen":
        shifts += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    for i in range(n):
        r, c = divmod(i, m)
        if kind == "random":
            cand = rng.choice(n, size=4, replace=False)
            for j in cand:
                if j != i:
                    W[i, j] = 1.0
        else:
            for dr, dc in shifts:
                rr, cc = r + dr, c + dc
                if 0 <= rr < m and 0 <= cc < m:
                    W[i, rr * m + cc] = 1.0
    W /= np.maximum(W.sum(1, keepdims=True), 1e-12)
    return W


def simulate(W, rho, beta, err="normal", hetero=0.0, strength=1.0, rng=None):
    n = W.shape[0]
    x1 = rng.standard_normal(n)
    x2 = np.linalg.solve(np.eye(n) - 0.6 * W, rng.standard_normal(n))
    X = np.column_stack([np.ones(n), x1, x2])
    if err == "t3":
        eps = student_t.rvs(3, size=n, random_state=rng) / np.sqrt(3.0)
    else:
        eps = rng.standard_normal(n)
    if hetero:
        eps = eps * np.exp(hetero * x1)
    eps = eps * strength
    if rho == 0.0:
        y = X @ beta + eps
    else:
        y = np.linalg.solve(np.eye(n) - rho * W, X @ beta + eps)
    return y, X, eps


def logdet_vals(W):
    lam = np.linalg.eigvals(W)
    return lam


def ml_sar(y, X, W, lam):
    n = len(y)
    Wy = W @ y
    XtX_inv = np.linalg.inv(X.T @ X)
    XtX_inv_Xt = XtX_inv @ X.T

    def negll(r):
        z = y - r * Wy
        b = XtX_inv_Xt @ z
        e = z - X @ b
        s2 = max(e @ e / n, 1e-12)
        ld = float(np.real(np.sum(np.log(1.0 - r * lam))))
        return 0.5 * n * np.log(s2) - ld

    opt = minimize_scalar(negll, bounds=(-0.92, 0.92), method="bounded",
                          options={"xatol": 1e-6})
    r = float(opt.x)
    z = y - r * Wy
    b = XtX_inv_Xt @ z
    h = 1e-3
    curv = (negll(min(r + h, 0.919)) - 2 * negll(r) + negll(max(r - h, -0.919))) / h ** 2
    se = float(np.sqrt(max(1.0 / max(curv, 1e-9), 1e-12)))
    return np.r_[r, b], se


def ml_sem(y, X, W, lam):
    n = len(y)
    WX = W @ X
    Wy = W @ y

    def negll(r):
        Xs = X - r * WX
        ys = y - r * Wy
        b = np.linalg.lstsq(Xs, ys, rcond=None)[0]
        e = ys - Xs @ b
        s2 = max(e @ e / n, 1e-12)
        ld = float(np.real(np.sum(np.log(1.0 - r * lam))))
        return 0.5 * n * np.log(s2) - ld

    opt = minimize_scalar(negll, bounds=(-0.92, 0.92), method="bounded",
                          options={"xatol": 1e-6})
    r = float(opt.x)
    Xs = X - r * WX
    ys = y - r * Wy
    b = np.linalg.lstsq(Xs, ys, rcond=None)[0]
    return np.r_[r, b]


def moran(resid, W):
    n = len(resid)
    e = resid - resid.mean()
    S0 = W.sum()
    I = (n / S0) * (e @ W @ e) / max(e @ e, 1e-12)
    EI = -1.0 / (n - 1.0)
    S1 = 0.5 * np.sum((W + W.T) ** 2)
    rs = W.sum(0) + W.sum(1)
    S2 = np.sum(rs ** 2)
    var = ((n ** 2 * S1 - n * S2 + 3 * S0 ** 2) / (S0 ** 2 * (n - 1) * (n + 1))) - EI ** 2
    z = (I - EI) / np.sqrt(max(var, 1e-12))
    return I, z


def batch(W, rho, beta, nrep, seed0, err="normal", hetero=0.0, fit_W=None, true_model="sar", sem_lambda=0.0):
    Wf = W if fit_W is None else fit_W
    lam = logdet_vals(Wf)
    n = W.shape[0]
    rows = []
    for k in range(nrep):
        y, X, eps = simulate(W, rho if true_model == "sar" else 0.0, beta,
                             err=err, hetero=hetero,
                             rng=np.random.default_rng(seed0 + 7919 * k + 11))
        if true_model == "sem":
            y = y + np.linalg.solve(np.eye(n) - sem_lambda * W, eps) - eps
        ols_b = np.linalg.lstsq(X, y, rcond=None)[0]
        e_ols = y - X @ ols_b
        I, z = moran(e_ols, Wf)
        sar, se_r = ml_sar(y, X, Wf, lam)
        sem = ml_sem(y, X, Wf, lam)
        rows.append((ols_b, sar, sem, I, z, se_r))
    ols = np.array([r[0] for r in rows])
    sar = np.array([r[1] for r in rows])
    sem = np.array([r[2] for r in rows])
    I = np.array([r[3] for r in rows])
    z = np.array([r[4] for r in rows])
    se_r = np.array([r[5] for r in rows])
    rr = sar[:, 0]
    return {
        "n": int(n), "rho": float(rho), "beta": list(map(float, beta)), "nrep": int(nrep),
        "err": err, "hetero": float(hetero), "true_model": true_model,
        "ols_bias": list(map(float, ols.mean(0) - np.array(beta))),
        "ols_rmse": list(map(float, np.sqrt(np.mean((ols - np.array(beta)) ** 2, 0)))),
        "sar_bias": list(map(float, sar[:, 1:].mean(0) - np.array(beta))),
        "sar_rmse": list(map(float, np.sqrt(np.mean((sar[:, 1:] - np.array(beta)) ** 2, 0)))),
        "sem_bias": list(map(float, sem[:, 1:].mean(0) - np.array(beta))),
        "rho_hat": float(np.mean(rr)), "rho_sd": float(np.std(rr, ddof=1)),
        "rho_rmse": float(np.sqrt(np.mean((rr - rho) ** 2))),
        "rho_se": float(np.mean(se_r)),
        "rho_cover": float(np.mean(np.abs(rr - rho) <= Z95 * se_r)),
        "rho_vals": rr.tolist(),
        "moran_mean": float(np.mean(I)), "moran_sd": float(np.std(I, ddof=1)),
        "moran_rej": float(np.mean(z > Z90)),
        "sar_rej": float(np.mean(np.abs(rr) > Z95 * se_r)),
        "I_vals": I.tolist(),
    }


def hist(v, lo, hi, bins=40):
    edges = np.linspace(lo, hi, bins + 1)
    return {"x": ((edges[:-1] + edges[1:]) / 2).tolist(),
            "y": np.histogram(v, bins=edges, density=True)[0].tolist()}


def main():
    beta = [0.5, 1.0, -0.4]
    W7 = grid_W(7, "rook", SEED)
    lam7 = logdet_vals(W7)
    rho_list = [0.0, 0.2, 0.4, 0.6, 0.8]
    rho_scan = [batch(W7, r, beta, 400, SEED + 1000 + j) for j, r in enumerate(rho_list)]
    # 尺度/分布稳健性：真 ρ=0 下的虚警
    err_cases = [("normal", 0.0), ("t3", 0.0), ("normal", 1.0), ("normal", -1.0)]
    err_scan = [batch(W7, 0.0, beta, 500, SEED + 2000 + j, err=e, hetero=h)
                for j, (e, h) in enumerate(err_cases)]
    # W 错设：真 rook，拟合 queen / 随机四邻
    Wq = grid_W(7, "queen", SEED)
    Wr = grid_W(7, "random", SEED + 3)
    w_cases = [("真 rook", W7), ("queen 八邻", Wq), ("随机四邻", Wr)]
    wscan = [batch(W7, 0.6, beta, 400, SEED + 3000 + j, fit_W=w)
             for j, (_, w) in enumerate(w_cases)]
    # 样本量扫描
    m_list = [4, 6, 8]
    nscan = [batch(grid_W(m, "rook", SEED + m), 0.6, beta, 400, SEED + 4000 + m)
             for m in m_list]
    # SAR / SEM 混淆
    sem_cases = [
        batch(W7, 0.6, beta, 400, SEED + 5000),
        batch(W7, 0.0, beta, 400, SEED + 5100, true_model="sem", sem_lambda=0.6),
    ]

    res = {
        "design": dict(seed=SEED, grid=7, n=49, beta=beta, z90=Z90, z95=Z95,
                       nrep_scan=400, nrep_err=500),
        "rho_scan": rho_scan,
        "err_scan": [dict(r, err=e, hetero=h) for (e, h), r in zip(err_cases, err_scan)],
        "w_scan": [dict(fit=lab, **r) for (lab, _), r in zip(w_cases, wscan)],
        "n_scan": [dict(m=m, **r) for m, r in zip(m_list, nscan)],
        "model_scan": [dict(truth="sar", **sem_cases[0]),
                       dict(truth="sem", **sem_cases[1])],
    }

    # 图 1：网络、实现值与 Moran 散点
    y0, X0, _ = simulate(W7, 0.6, beta, rng=np.random.default_rng(SEED + 777))
    b0 = np.linalg.lstsq(X0, y0, rcond=None)[0]
    e0 = y0 - X0 @ b0
    I0, z0 = moran(e0, W7)
    res["case"] = {"y": y0.tolist(), "e": e0.tolist(), "I": float(I0), "z": float(z0),
                   "W_row_sum": float(W7.sum(1).mean()),
                   "W_edges": int(np.sum(W7 > 0))}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    im = axes[0].imshow(W7, cmap="Blues")
    axes[0].set_title("7×7 rook 空间权重 W（行标准化）")
    axes[0].set_xlabel("节点 j")
    axes[0].set_ylabel("节点 i")
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    im2 = axes[1].imshow(y0.reshape(7, 7), cmap="RdYlBu_r")
    axes[1].set_title("ρ=0.6 的一条实现：y 呈空间聚集")
    fig.colorbar(im2, ax=axes[1], fraction=0.046)
    axes[2].scatter(W7 @ e0, e0, s=18, color=BLUE, alpha=0.75)
    axes[2].plot([-2, 2], [-2 * I0, 2 * I0], color=RED, lw=1.6,
                 label=f"Moran 斜率 I={I0:.3f}")
    axes[2].set_xlabel("W·残差")
    axes[2].set_ylabel("OLS 残差")
    axes[2].set_title(f"Moran z={z0:.2f}（单尾 5% 临界 1.645）")
    axes[2].legend(fontsize=9)
    axes[2].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_network_moran_scatter.png"), dpi=140)
    plt.close(fig)

    # 图 2：真 ρ 扫描
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))
    axes[0].plot(rho_list, [-abs(x["ols_bias"][2]) for x in rho_scan], "o-",
                 color=RED, label="OLS 斜率偏差（绝对值）")
    axes[0].plot(rho_list, [-abs(x["sar_bias"][2]) for x in rho_scan], "s--",
                 color=BLUE, label="SAR-ML 斜率偏差（绝对值）")
    axes[0].set_xlabel("真实空间自回归系数 ρ")
    axes[0].set_ylabel("斜率偏误（负值越大越差）")
    axes[0].set_title("遗漏 Wy 让 OLS 斜率系统性扭曲")
    axes[0].legend(fontsize=9)
    axes[1].plot(rho_list, [x["moran_rej"] for x in rho_scan], "o-", color=ORANGE, label="Moran's I 功效")
    axes[1].plot(rho_list, [x["sar_rej"] for x in rho_scan], "s--", color=BLUE, label="ML 的 ρ 显著性")
    axes[1].axhline(0.05, color="k", ls=":", lw=1.2)
    axes[1].set_xlabel("真实空间自回归系数 ρ")
    axes[1].set_ylabel("拒绝比例")
    axes[1].set_title("检验都随 ρ 增长，但口径不同")
    axes[1].legend(fontsize=9)
    for a in axes:
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_rho_scan.png"), dpi=140)
    plt.close(fig)

    # 图 3：ρ=0 下的尺寸
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))
    labs = ["正态", "t3", "异方差 exp(x1)", "异方差 exp(−x1)"]
    vals_ = [x["moran_rej"] for x in err_scan]
    axes[0].bar(labs, vals_, color=[BLUE, ORANGE, RED, GREEN], alpha=0.85)
    axes[0].axhline(0.05, color="k", ls=":", lw=1.2)
    axes[0].set_ylabel("Moran 单尾 5% 拒绝率")
    axes[0].set_title("ρ=0：本设定下尺寸偏保守，异方差未推高虚警")
    axes[1].plot([x["moran_mean"] for x in err_scan], "o-", color=PURPLE)
    axes[1].axhline(-1.0 / 48, color="k", ls="--", lw=1.2, label="理论 E[I]=−1/(n−1)")
    axes[1].set_xticks(range(4), labs, rotation=15)
    axes[1].set_ylabel("Moran's I 均值")
    axes[1].set_title("均值接近理论值不等于尺寸正确")
    axes[1].legend(fontsize=9)
    for a in axes:
        a.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_size_robustness.png"), dpi=140)
    plt.close(fig)

    # 图 4：W 错设与样本量
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7))
    wl = [lab for lab, _ in w_cases]
    axes[0].bar(wl, [x["rho_hat"] for x in wscan], color=[BLUE, ORANGE, RED], alpha=0.85)
    axes[0].axhline(0.6, color="k", ls="--", lw=1.2, label="真 ρ=0.6")
    axes[0].set_ylabel("ρ̂ 均值")
    axes[0].set_title("W 错设：ρ̂ 不再回到真值")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.2, axis="y")
    ms = m_list
    axes[1].plot(ms, [x["rho_cover"] for x in nscan], "o-", color=GREEN, label="ρ 的 95% 覆盖率")
    axes[1].plot(ms, [abs(x["ols_bias"][2]) for x in nscan], "s--", color=RED, label="|OLS 斜率偏差|")
    axes[1].axhline(0.95, color="k", ls=":", lw=1.2)
    axes[1].set_xlabel("格网边长 m（n=m²）")
    axes[1].set_title("ρ̂ 随 n 收敛，OLS 斜率偏误却没有变小")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_weight_and_sample.png"), dpi=140)
    plt.close(fig)

    # 图 5：SAR / SEM 混淆
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))
    labs = ["真 SAR", "真 SEM"]
    axes[0].bar(labs, [abs(sem_cases[0]["ols_bias"][2]), abs(sem_cases[1]["ols_bias"][2])],
                color=[RED, GREEN], alpha=0.85)
    axes[0].set_ylabel("|OLS 斜率偏差|")
    axes[0].set_title("空间误差下 OLS 无偏、空间滞后下有偏")
    axes[1].bar(labs, [sem_cases[0]["moran_rej"], sem_cases[1]["moran_rej"]],
                color=[RED, GREEN], alpha=0.85)
    axes[1].axhline(0.05, color="k", ls=":", lw=1.2)
    axes[1].set_ylabel("Moran 拒绝率")
    axes[1].set_title("Moran 只报「有空间依赖」，不区分 SAR / SEM")
    res["case"]["dist_sar"] = hist(np.array(sem_cases[0]["rho_vals"]), 0.2, 0.95, 36)
    for a in axes:
        a.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_sar_vs_sem.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
