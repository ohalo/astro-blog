# -*- coding: utf-8 -*-
"""PSIS-LOO 的诊断边界：Pareto k 全绿也可能把坏杠杆点算错三十个 log 点。
自包含：numpy/scipy/matplotlib 即可运行；正态-正态共轭后验给出精确 LOO 真值。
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

SEED = 20261207
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "psis-loo-pareto-k-diagnostic")
os.makedirs(OUT, exist_ok=True)
N, P, S = 100, 3, 4000
BETA = np.array([1.0, 2.0, -1.5])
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


def fit_gpd(excess):
    """对对数重要性权重的上尾拟合广义帕累托；MLE 失败时退回矩估计。"""
    if np.all(excess <= 0):
        return 0.0, 1e-8
    try:
        xi, loc, sigma = stats.genpareto.fit(excess, floc=0)
        if np.isfinite(xi) and np.isfinite(sigma) and sigma > 0:
            return float(xi), float(sigma)
    except Exception:
        pass
    mu, var = excess.mean(), max(excess.var(), 1e-12)
    xi = 0.5 * (1.0 - mu ** 2 / var)
    sigma = 0.5 * mu * (1.0 + mu ** 2 / var)
    return float(xi), max(float(sigma), 1e-8)


def psis_log_weights(ll_row):
    """重要性比 p(theta|y_-i)/p(theta|y) = 1/p(y_i|theta)，故权重是 -log_lik 的上尾。"""
    lw = -np.asarray(ll_row)
    L = lw.max()
    shifted = lw - L
    M = int(min(len(lw) / 5.0, 3.0 * np.sqrt(len(lw))))
    order = np.argsort(shifted)[::-1][:M]
    tail = shifted[order]
    u = tail[-1]
    xi, sigma = fit_gpd(tail - u)
    smoothed = shifted.copy()
    if xi < 0.7:
        pr = (np.arange(1, M + 1) - 0.5) / M
        if abs(xi) > 1e-8:
            q = u + sigma / xi * (pr ** (-xi) - 1.0)
        else:
            q = u - sigma * np.log(pr)
        smoothed[order] = np.minimum(q, 0.0)
    return xi, smoothed, lw, order, u, sigma


def elpd_from_lw(smoothed, ll_row):
    den = np.log(np.exp(smoothed).sum())
    num = np.log(np.exp(smoothed + ll_row).sum())
    return float(num - den)


def exact_loo(X, y, V, m, i):
    """Sherman-Morrison 解析 LOO：有真实 predictive density 作为裁判。"""
    xi = X[i]
    h = float(xi @ V @ xi)
    Vm = V + np.outer(V @ xi, xi @ V) / (1.0 - h)
    mm = m - V @ xi * (y[i] - xi @ m) / (1.0 - h)
    mean = float(xi @ mm)
    var = 1.0 + float(xi @ Vm @ xi)
    return float(stats.norm.logpdf(y[i], mean, np.sqrt(var))), mean, var, h, mm


def posterior(X, y, tau2):
    V = np.linalg.inv(X.T @ X + np.eye(X.shape[1]) / tau2)
    m = V @ (X.T @ y)
    return V, m


def log_lik_matrix(X, y, draws):
    return np.array([stats.norm.logpdf(y[i], X[i] @ draws.T, 1.0) for i in range(len(y))])


def make_data(leverage=None, rng=None):
    X = np.column_stack([np.ones(N), rng.standard_normal((N, 2))])
    y = X @ BETA + rng.standard_normal(N)
    if leverage is not None:
        X[0] = [1.0, float(leverage), 0.0]
        y[0] = 0.0
    return X, y


def run_well_specified(rng):
    ks, err_psis, err_raw = [], [], []
    for _ in range(30):
        X, y = make_data(rng=rng)
        V, m = posterior(X, y, 100.0)
        draws = rng.multivariate_normal(m, V, S)
        LL = log_lik_matrix(X, y, draws)
        for i in range(N):
            k, sm, lw, _, _, _ = psis_log_weights(LL[i])
            ep = elpd_from_lw(sm, LL[i]) - exact_loo(X, y, V, m, i)[0]
            er = float(-np.log(np.mean(np.exp(lw)))) - exact_loo(X, y, V, m, i)[0]
            ks.append(k)
            err_psis.append(ep)
            err_raw.append(er)
    return {"ks": ks, "err_psis": err_psis, "err_raw": err_raw,
            "k_max": max(ks), "k_median": float(np.median(ks)),
            "k_above_0_7": sum(k > 0.7 for k in ks),
            "mean_abs_err_psis": float(np.mean(np.abs(err_psis))),
            "max_abs_err_psis": float(np.max(np.abs(err_psis))),
            "mean_abs_err_raw": float(np.mean(np.abs(err_raw)))}


def point_case(X, y, tau2, draws):
    V, m = posterior(X, y, tau2)
    LL = log_lik_matrix(X, y, draws)
    k, sm, lw, order, u, sigma = psis_log_weights(LL[0])
    ep = elpd_from_lw(sm, LL[0])
    er = float(-np.log(np.mean(np.exp(lw))))
    exact, mean_loo, var_loo, h, mm_loo = exact_loo(X, y, V, m, 0)
    return {"k": k, "elpd_psis": ep, "elpd_raw": er, "elpd_exact": exact,
            "err_psis": ep - exact, "err_raw": er - exact,
            "h": h, "mean_full": float(X[0] @ m), "var_full": 1.0 + float(X[0] @ V @ X[0]),
            "mean_loo": mean_loo, "var_loo": var_loo, "beta1_full": float(m[1]),
            "beta1_loo": float(mm_loo[1]),
            "log_weights": [float(v) for v in lw], "smoothed_tail": [float(v) for v in sm[order]]}


def scan_leverage(base_X, base_y, rng):
    rows = []
    for lev in [4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0]:
        X, y = base_X.copy(), base_y.copy()
        X[0] = [1.0, lev, 0.0]
        y[0] = 0.0
        V, m = posterior(X, y, 100.0)
        draws = rng.multivariate_normal(m, V, S)
        c = point_case(X, y, 100.0, draws)
        rows.append({"leverage": lev, "k": c["k"], "err_psis": c["err_psis"],
                     "err_raw": c["err_raw"], "elpd_exact": c["elpd_exact"],
                     "h": c["h"], "beta1_full": c["beta1_full"], "beta1_loo": c["beta1_loo"]})
    return rows


def scan_prior(base_X, base_y, rng, lev=12.0):
    rows = []
    for tau2 in [0.01, 0.1, 1.0, 10.0, 100.0]:
        X, y = base_X.copy(), base_y.copy()
        X[0] = [1.0, lev, 0.0]
        y[0] = 0.0
        V, m = posterior(X, y, tau2)
        draws = rng.multivariate_normal(m, V, S)
        c = point_case(X, y, tau2, draws)
        rows.append({"tau2": tau2, "k": c["k"], "err_psis": c["err_psis"],
                     "err_raw": c["err_raw"], "elpd_exact": c["elpd_exact"], "h": c["h"],
                     "beta1_full": c["beta1_full"], "beta1_loo": c["beta1_loo"]})
    return rows


def scan_draws(base_X, base_y, rng, lev=12.0):
    rows = []
    for ndraws in [500, 1000, 2000, 4000, 8000, 16000]:
        X, y = base_X.copy(), base_y.copy()
        X[0] = [1.0, lev, 0.0]
        y[0] = 0.0
        V, m = posterior(X, y, 100.0)
        draws = rng.multivariate_normal(m, V, ndraws)
        c = point_case(X, y, 100.0, draws)
        rows.append({"S": ndraws, "k": c["k"], "err_psis": c["err_psis"],
                     "err_raw": c["err_raw"], "elpd_psis": c["elpd_psis"],
                     "elpd_exact": c["elpd_exact"]})
    return rows


def main():
    rng = np.random.default_rng(SEED)
    well = run_well_specified(rng)
    base_X, base_y = make_data(rng=rng)
    Xb, yb = base_X.copy(), base_y.copy()
    Xb[0] = [1.0, 12.0, 0.0]
    yb[0] = 0.0
    Vb, mb = posterior(Xb, yb, 100.0)
    db = rng.multivariate_normal(mb, Vb, S)
    case = point_case(Xb, yb, 100.0, db)
    LLb = log_lik_matrix(Xb, yb, db)
    all_k = [psis_log_weights(LLb[i])[0] for i in range(N)]
    case["all_k"] = all_k
    res = {"well_specified": well, "leverage_case": case,
           "leverage_scan": scan_leverage(base_X, base_y, rng),
           "prior_scan": scan_prior(base_X, base_y, rng),
           "draws_scan": scan_draws(base_X, base_y, rng),
           "settings": {"n": N, "p": P, "S": S, "sigma": 1.0, "prior_tau2": 100.0,
                        "beta": [float(v) for v in BETA], "seed": SEED,
                        "leverage_x1": 12.0, "bad_y": 0.0}}

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axes[0].hist(well["ks"], bins=40, color=BLUE, alpha=0.8)
    axes[0].axvline(0.7, color=RED, ls="--", lw=1.4)
    axes[0].set_xlabel("Pareto k 形状参数")
    axes[0].set_ylabel("观测点数")
    axes[0].set_title(f"无污染：最大 k={well['k_max']:.3f}，无一超过 0.7")
    axes[1].scatter(well["err_psis"], well["err_raw"], s=8, alpha=0.4, color=GREEN)
    lim = max(np.max(np.abs(well["err_psis"])), np.max(np.abs(well["err_raw"]))) * 1.1
    axes[1].plot([-lim, lim], [-lim, lim], color="k", ls=":", lw=1)
    axes[1].set_xlabel("PSIS-LOO 逐点误差")
    axes[1].set_ylabel("原始重要性采样误差")
    axes[1].set_title("正常场景：平滑几乎不添乱")
    for a in axes:
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_well_specified.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axes[0].hist(case["all_k"], bins=30, color=BLUE, alpha=0.7)
    axes[0].axvline(0.7, color=RED, ls="--", lw=1.4)
    axes[0].axvline(case["k"], color=ORANGE, ls=":", lw=1.6)
    axes[0].set_xlabel("100 个点的 Pareto k")
    axes[0].set_ylabel("频数")
    axes[0].set_title(f"坏点 k={case['k']:.3f}，远低于 0.7")
    lw = np.array(case["log_weights"])
    axes[1].hist(lw, bins=60, color=ORANGE, alpha=0.7)
    axes[1].axvline(lw.max(), color=RED, ls="--", lw=1.4)
    axes[1].set_xlabel("-log p(y_0|θ)")
    axes[1].set_ylabel("后验抽样频数")
    axes[1].set_title(f"最大权重 {lw.max():.1f}，尾部样本稀少")
    for a in axes:
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_bad_leverage_weights.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    lev = res["leverage_scan"]
    xs = [r["leverage"] for r in lev]
    axes[0].plot(xs, [r["k"] for r in lev], "o-", color=BLUE, label="Pareto k")
    axes[0].axhline(0.7, color=RED, ls="--", lw=1.4)
    axes[0].set_xlabel("坏点 x1")
    axes[0].set_ylabel("k")
    axes[0].set_title("k 一直贴着 0，从不报警")
    axes[1].plot(xs, [abs(r["err_psis"]) for r in lev], "o-", color=RED, label="|PSIS 误差|")
    axes[1].plot(xs, [abs(r["err_raw"]) for r in lev], "s--", color=ORANGE, label="|原始 IS 误差|")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("坏点 x1")
    axes[1].set_ylabel("|elpd 误差|（对数轴）")
    axes[1].set_title("误差随杠杆平方级放大")
    for a in axes:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_leverage_scan.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    pr = res["prior_scan"]
    xs = [str(r["tau2"]) for r in pr]
    axes[0].plot(xs, [abs(r["err_psis"]) for r in pr], "o-", color=GREEN, label="|PSIS 误差|")
    axes[0].plot(xs, [r["h"] for r in pr], "s--", color=BLUE, label="杠杆 h")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("先验方差 τ²")
    axes[0].set_title("强先验收缩住坏点")
    dr = res["draws_scan"]
    axes[1].plot([r["S"] for r in dr], [abs(r["err_psis"]) for r in dr], "o-", color=PURPLE, label="PSIS")
    axes[1].plot([r["S"] for r in dr], [abs(r["err_raw"]) for r in dr], "s--", color=ORANGE, label="原始 IS")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("后验抽样数 S")
    axes[1].set_title("加抽样数救不了错")
    for a in axes:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_prior_and_draws.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 5))
    yy = np.linspace(-30, 30, 400)
    ax.plot(yy, stats.norm.pdf(yy, case["mean_full"], np.sqrt(case["var_full"])),
            color=BLUE, lw=2, label=f"全后验预测（均值 {case['mean_full']:.2f}）")
    ax.plot(yy, stats.norm.pdf(yy, case["mean_loo"], np.sqrt(case["var_loo"])),
            color=GREEN, lw=2, label=f"精确 LOO 预测（均值 {case['mean_loo']:.2f}）")
    ax.axvline(0.0, color=RED, ls="--", lw=1.6, label="实际观测 y0=0")
    ax.set_xlabel("y0 的预测值")
    ax.set_ylabel("密度")
    ax.set_title("留下的那一个点，把预测分布整体拖走")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_exact_loo_refit.png"), dpi=140)
    plt.close(fig)

    keep = {k: v for k, v in case.items() if k not in ("log_weights", "smoothed_tail", "all_k")}
    keep["all_k_max"] = float(np.max(case["all_k"]))
    keep["tail_max"] = float(np.max(case["log_weights"]))
    keep["tail_min"] = float(np.min(case["log_weights"]))
    res["leverage_case"] = keep
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
