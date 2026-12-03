# -*- coding: utf-8 -*-
"""面板共同相关效应 CCE：载荷异质下的偏误边界、与双向 FE 的代数等价、IFE 修复。
自包含：面板 DGP + pooled/FE/双向 FE/CCE/交互固定效应 + 5 张真实计算图与 results.json。
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20261203
BETA = 1.0
N_REP_BASE = 400
N_REP_SCAN = 250
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "common-correlated-effects-panel")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
METHODS = ["pooled", "fe", "twfe", "cce", "ife"]


def make_panel(rng, n, t, k, gamma_mean, gamma_sd, link=0.0,
               delta_mean=1.0, delta_sd=0.4, beta=BETA):
    """y_it = beta*x_it + a_i + delta_i'f_t + e_it, x_it = gamma_i'f_t + eta_it。

    link 控制 y 的因子载荷偏离均值的部分与 x 载荷的相关程度；link=0 时两者独立。
    """
    f = rng.standard_normal((t, k))
    gamma = gamma_mean + gamma_sd * rng.standard_normal((n, k))
    delta = delta_mean + link * (gamma - gamma_mean) + delta_sd * rng.standard_normal((n, k))
    eta = rng.standard_normal((t, n))
    eps = rng.standard_normal((t, n))
    alpha = 0.5 * gamma[:, 0] + 0.5 * rng.standard_normal(n)
    x = f @ gamma.T + eta
    y = beta * x + alpha[None, :] + f @ delta.T + eps
    return x, y


def ols(y, cols):
    """对已去均值的 y 与回归元列矩阵做最小二乘，返回第一个系数。"""
    z = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(z, y, rcond=None)
    return float(coef[0])


def within_time(a):
    return a - np.mean(a, axis=0, keepdims=True)


def two_way(a):
    return a - np.mean(a, axis=0, keepdims=True) - np.mean(a, axis=1, keepdims=True) + np.mean(a)


def estimate(x, y, k, proxy_count=1):
    """五种估计量；CCE 用截面均值代理不可观测因子，IFE 用 SVD 迭代提取因子。"""
    out = {}
    out["pooled"] = ols(y.ravel(), [x.ravel(), np.ones(x.size)])
    xt = within_time(x)
    yt = within_time(y)
    out["fe"] = ols(yt.ravel(), [xt.ravel()])
    out["twfe"] = ols(two_way(y).ravel(), [two_way(x).ravel()])
    xbar = within_time(np.mean(x, axis=1, keepdims=True))
    ybar = within_time(np.mean(y, axis=1, keepdims=True))
    proxies = [np.repeat(xbar, x.shape[1], axis=1).ravel()]
    if proxy_count >= 2:
        proxies.append(np.repeat(ybar, y.shape[1], axis=1).ravel())
    out["cce"] = ols(yt.ravel(), [xt.ravel()] + proxies)

    # 交互固定效应：双向去均值后用前 k 个奇异分量迭代逼近因子与载荷
    X, Y = two_way(x), two_way(y)
    beta = 0.0
    for _ in range(20):
        u, s, vt = np.linalg.svd(Y - beta * X, full_matrices=False)
        fac = u[:, :k] * s[:k]
        load = vt[:k, :].T
        new_beta = float(np.sum(X * (Y - fac @ load.T)) / np.sum(X * X))
        if abs(new_beta - beta) < 1e-8:
            beta = new_beta
            break
        beta = new_beta
    out["ife"] = beta
    return out


def run_reps(rng, reps, n, t, k, gamma_mean, gamma_sd, link=0.0,
             proxy_count=1, beta=BETA):
    vals = {m: np.empty(reps) for m in METHODS}
    for r in range(reps):
        x, y = make_panel(rng, n, t, k, gamma_mean, gamma_sd, link, beta=beta)
        est = estimate(x, y, k, proxy_count)
        for m in METHODS:
            vals[m][r] = est[m]
    return vals


def summarize(vals, beta=BETA):
    out = {}
    for m in METHODS:
        d = vals[m] - beta
        out["bias_" + m] = float(np.mean(d))
        out["rmse_" + m] = float(np.sqrt(np.mean(d * d)))
        out["sd_" + m] = float(np.std(vals[m], ddof=1))
        out["q05_" + m] = float(np.quantile(d, 0.05))
        out["q95_" + m] = float(np.quantile(d, 0.95))
    return out


def main():
    rng = np.random.default_rng(SEED)
    results = {"seed": SEED, "beta": BETA, "n_rep_base": N_REP_BASE,
               "n_rep_scan": N_REP_SCAN, "methods": METHODS}

    # 实验一：载荷独立时的基准面板
    base = run_reps(rng, N_REP_BASE, 60, 120, 1, 1.0, 0.4, link=0.0)
    b = summarize(base)
    b["max_abs_twfe_minus_cce"] = float(np.max(np.abs(base["twfe"] - base["cce"])))
    results["exp1_base"] = b

    # 实验二：截面规模 N 扫描（载荷独立）
    n_rows = []
    for n in [20, 40, 80, 160]:
        s = summarize(run_reps(rng, N_REP_SCAN, n, 120, 1, 1.0, 0.4))
        s["n"] = n
        n_rows.append(s)
    results["exp2_n_scan"] = n_rows

    # 实验三：y 与 x 的载荷相关度扫描 --- CCE 的边界
    link_rows = []
    for link in [0.0, 0.3, 0.6, 1.0]:
        s = summarize(run_reps(rng, N_REP_SCAN, 100, 150, 1, 1.0, 0.4, link))
        s["link"] = link
        link_rows.append(s)
    results["exp3_link_scan"] = link_rows

    # 实验四：平均载荷趋近零（载荷相关度固定 0.8）
    gm_rows = []
    for gm in [0.0, 0.5, 1.0, 1.5]:
        s = summarize(run_reps(rng, N_REP_SCAN, 160, 150, 1, gm, 0.4, 0.8))
        s["gamma_mean"] = gm
        gm_rows.append(s)
    results["exp4_weak_loading"] = gm_rows

    # 实验五：因子个数与代理个数，IFE 使用正确 K
    k_rows = []
    for k, pc in [(1, 1), (2, 1), (2, 2), (3, 2)]:
        s = summarize(run_reps(rng, N_REP_SCAN, 100, 150, k, 1.0, 0.4, 0.8, pc))
        s["k"] = k
        s["proxy_count"] = pc
        k_rows.append(s)
    results["exp5_factor_number"] = k_rows

    # ---------- 图 1：基准偏差 ----------
    fig, ax = plt.subplots(figsize=(9, 4.8))
    vals = [b["bias_" + m] for m in METHODS]
    errs = [b["sd_" + m] / np.sqrt(N_REP_BASE) for m in METHODS]
    ax.bar(METHODS, vals, yerr=errs,
           color=["#7f8c8d", "#e67e22", "#95a5a6", "#2471a3", "#c0392b"])
    ax.axhline(0, color="black", lw=1)
    ax.set_ylabel("bias in beta")
    ax.set_title("Twoway FE and CCE coincide exactly in the one-factor baseline")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_bias_comparison.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 2：N 扫描 RMSE ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ns = [r["n"] for r in n_rows]
    for m, color, marker in [("fe", "#e67e22", "o"), ("cce", "#2471a3", "s"),
                             ("ife", "#c0392b", "^")]:
        ax.plot(ns, [r["rmse_" + m] for r in n_rows], marker + "-", color=color, label=m)
    ax.set_xlabel("cross-sectional size N")
    ax.set_ylabel("RMSE of beta")
    ax.set_title("Both CCE and IFE improve with N; FE bias stays put")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_n_scan_rmse.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 3：载荷相关度扫描 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ls = [r["link"] for r in link_rows]
    for m, color, marker in [("fe", "#e67e22", "o"), ("cce", "#2471a3", "s"),
                             ("ife", "#c0392b", "^")]:
        ax.plot(ls, [r["bias_" + m] for r in link_rows], marker + "-", color=color, label=m)
    ax.axhline(0, color="black", lw=1)
    ax.set_xlabel("loading correlation link")
    ax.set_ylabel("bias in beta")
    ax.set_title("CCE removes only the common part of the factor loading")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_loading_correlation.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 4：平均载荷 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    gs = [r["gamma_mean"] for r in gm_rows]
    ax.plot(gs, [r["bias_fe"] for r in gm_rows], "o-", color="#e67e22", label="FE")
    ax.plot(gs, [r["bias_cce"] for r in gm_rows], "s-", color="#2471a3", label="CCE")
    ax.plot(gs, [r["bias_ife"] for r in gm_rows], "^-", color="#c0392b", label="IFE")
    ax.axhline(0, color="black", lw=1)
    ax.set_xlabel("mean loading of x on factor")
    ax.set_ylabel("bias in beta")
    ax.set_title("Vanishing average loading removes the proxy, not the factor")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_weak_loading.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 5：因子个数与代理个数 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    labels = [f"K={r['k']},P={r['proxy_count']}" for r in k_rows]
    idx = np.arange(len(labels)); w = 0.27
    for off, (m, color) in zip([-w, 0.0, w],
                               [("cce", "#2471a3"), ("ife", "#c0392b"), ("fe", "#e67e22")]):
        ax.bar(idx + off, [r["bias_" + m] for r in k_rows], w, color=color, label=m)
    ax.set_xticks(idx)
    ax.set_xticklabels(labels)
    ax.axhline(0, color="black", lw=1)
    ax.set_ylabel("bias in beta")
    ax.set_title("More proxies do not cure heterogeneous loadings")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_factor_proxies.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(results, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
