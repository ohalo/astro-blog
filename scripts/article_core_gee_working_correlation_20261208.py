# -*- coding: utf-8 -*-
"""GEE 工作相关阵：选对了提效率，选错了一致但不省方差；模型基标准误在错设下失真。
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

SEED = 20261208
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "gee-working-correlation-efficiency")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"
Z95 = 1.959963984540054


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


def make_panel(G, T, truth, alpha, icc_x, beta, rng):
    """平衡面板：x 含簇内/簇间两重变异；误差为独立、可交换或 AR(1)。"""
    a = rng.standard_normal(G)
    eta = rng.standard_normal((G, T))
    x = np.sqrt(icc_x) * a[:, None] + np.sqrt(1.0 - icc_x) * eta
    if truth == "exch":
        b = np.sqrt(alpha) * rng.standard_normal(G)
        u = b[:, None] + np.sqrt(1.0 - alpha) * rng.standard_normal((G, T))
    elif truth == "ar1":
        u = np.empty((G, T))
        u[:, 0] = rng.standard_normal(G)
        for t in range(1, T):
            u[:, t] = alpha * u[:, t - 1] + np.sqrt(1.0 - alpha ** 2) * rng.standard_normal(G)
    else:
        u = rng.standard_normal((G, T))
    y = 1.0 + beta * x + u
    X = np.stack([np.ones((G, T)), x], axis=-1)
    return y, X, u


def vinv(work, alpha, T):
    """工作相关阵的逆；相关阵量纲，尺度 σ² 另估。"""
    if work == "indep" or abs(alpha) < 1e-12:
        return np.eye(T)
    if work == "exch":
        a = np.clip(alpha, -0.9 / (T - 1), 0.95)
        return (np.eye(T) - a / (1.0 - a + T * a) * np.ones((T, T))) / (1.0 - a)
    a = np.clip(alpha, -0.95, 0.95)
    lag = np.abs(np.arange(T)[:, None] - np.arange(T)[None, :])
    R = a ** lag
    return np.linalg.inv(R)


def estimate_alpha(work, resid):
    G, T = resid.shape
    if work == "exch":
        num = 0.0
        cnt = 0
        for i in range(G):
            for s in range(T):
                for t in range(s + 1, T):
                    num += resid[i, s] * resid[i, t]
                    cnt += 1
        a = num / cnt / max(np.mean(resid ** 2), 1e-12)
        return np.clip(a, -0.9 / (T - 1) + 1e-6, 0.95)
    if work == "ar1":
        a = np.sum(resid[:, 1:] * resid[:, :-1]) / max(np.sum(resid[:, :-1] ** 2), 1e-12)
        return np.clip(a, -0.95, 0.95)
    return 0.0


def fit(y, X, work, oracle_alpha=None):
    """迭代 GEE；返回斜率估计、两种标准误、估计到的相关参数。"""
    G, T, p = X.shape
    beta = np.linalg.lstsq(X.reshape(-1, p), y.reshape(-1), rcond=None)[0]
    alpha = 0.0 if oracle_alpha is None else oracle_alpha
    for _ in range(40):
        resid = y - X @ beta
        if oracle_alpha is None:
            alpha = estimate_alpha(work, resid)
        Vi = vinv(work, alpha, T)
        A = np.einsum("gti,ts,gsj->ij", X, Vi, X)
        b = np.einsum("gti,ts,gs->i", X, Vi, y)
        new = np.linalg.solve(A, b)
        if np.max(np.abs(new - beta)) < 1e-11:
            beta = new
            break
        beta = new
    resid = y - X @ beta
    if oracle_alpha is None:
        alpha = estimate_alpha(work, resid)
    Vi = vvin = vinv(work, alpha, T)
    A = np.einsum("gti,ts,gsj->ij", X, Vi, X)
    Ainv = np.linalg.inv(A)
    score = np.einsum("gti,ts,gs->gi", X, Vi, resid)
    B = score.T @ score
    cov = Ainv @ B @ Ainv
    sigma2 = np.mean(resid ** 2)
    model_se = np.sqrt(sigma2 * Ainv[1, 1])
    sand_se = np.sqrt(max(cov[1, 1], 1e-15))
    return beta[1], model_se, sand_se, alpha


def batch(G, T, truth, alpha, icc_x, beta, nrep, seed0):
    rows = []
    for k in range(nrep):
        y, X, _ = make_panel(G, T, truth, alpha, icc_x, beta,
                             np.random.default_rng(seed0 + 1000 * k + 7))
        out = {"ols": fit(y, X, "indep"),
               "indep": fit(y, X, "indep"),
               "exch": fit(y, X, "exch"),
               "ar1": fit(y, X, "ar1"),
               "oracle": fit(y, X, truth, oracle_alpha=alpha)}
        rows.append(out)
    res = {}
    for m in ("ols", "indep", "exch", "ar1", "oracle"):
        est = np.array([r[m][0] for r in rows])
        mse = np.array([r[m][1] for r in rows])
        sse = np.array([r[m][2] for r in rows])
        alp = np.array([r[m][3] for r in rows])
        res[m] = {
            "bias": float(np.mean(est) - beta),
            "sd": float(np.std(est, ddof=1)),
            "rmse": float(np.sqrt(np.mean((est - beta) ** 2))),
            "model_se": float(np.mean(mse)),
            "sand_se": float(np.mean(sse)),
            "se_sd_ratio": float(np.mean(sse) / np.std(est, ddof=1)),
            "cov_model": float(np.mean(np.abs(est - beta) <= Z95 * mse)),
            "cov_sand": float(np.mean(np.abs(est - beta) <= Z95 * sse)),
            "cov_sand_c": float(np.mean(np.abs(est - beta) <= Z95 * sse * np.sqrt(G / (G - 1.0)))),
            "alpha_hat": float(np.mean(alp)),
            "power": float(np.mean(np.abs(est) > Z95 * sse)),
        }
    base_sd2 = res["ols"]["sd"] ** 2
    for m in res:
        res[m]["eff_vs_ols"] = float(base_sd2 / res[m]["sd"] ** 2)
    return res


def hist(vals, lo, hi, bins=45):
    edges = np.linspace(lo, hi, bins + 1)
    return {
        "x": ((edges[:-1] + edges[1:]) / 2).tolist(),
        "y": np.histogram(vals, bins=edges, density=True)[0].tolist(),
    }


def main():
    G, T, beta = 80, 8, 0.5
    # A. 可交换误差基准：比较四种工作相关阵
    base = batch(G, T, "exch", 0.5, 0.4, beta, 800, SEED)
    # B. 回归元簇间占比扫描：增益什么时候消失甚至反转
    icc_list = [0.0, 0.25, 0.5, 0.75, 1.0]
    icc_scan = [batch(G, T, "exch", 0.5, c, beta, 400, SEED + 10000 + j)
                for j, c in enumerate(icc_list)]
    # C. 真结构 × 工作结构：模型基 SE 与稳健 SE 的覆盖
    truth_list = ["indep", "exch", "ar1"]
    truth_alpha = {"indep": 0.0, "exch": 0.5, "ar1": 0.7}
    cov_scan = [batch(G, T, tr, truth_alpha[tr], 0.4, beta, 400, SEED + 20000 + j)
                for j, tr in enumerate(truth_list)]
    # D. 簇数扫描：稳健 SE 的小样本修正
    g_list = [10, 20, 40, 80, 200]
    gscan = [batch(g, T, "ar1", 0.7, 0.4, beta, 500, SEED + 30000 + j)
             for j, g in enumerate(g_list)]
    # E. 功效扫描：正确工作相关阵把效率换成检出率
    beta_list = [0.0, 0.08, 0.15, 0.25]
    power_scan = [batch(60, T, "ar1", 0.7, 0.4, b, 600, SEED + 40000 + j)
                  for j, b in enumerate(beta_list)]

    res = {
        "design": dict(seed=SEED, G=G, T=T, beta=beta, alpha_exch=0.5, alpha_ar1=0.7,
                       icc_x=0.4, nrep_base=800, nrep_scan=400, z95=Z95),
        "baseline": base,
        "icc_scan": [dict(icc_x=c, **r) for c, r in zip(icc_list, icc_scan)],
        "cov_scan": [dict(truth=tr, true_alpha=truth_alpha[tr], **r)
                     for tr, r in zip(truth_list, cov_scan)],
        "cluster_scan": [dict(G=g, **r) for g, r in zip(g_list, gscan)],
        "power_scan": [dict(true_beta=b, **r) for b, r in zip(beta_list, power_scan)],
    }

    # 图 1：一次实现里估出的相关结构，以及斜率估计分布
    y0, X0, u0 = make_panel(G, T, "exch", 0.5, 0.4, beta, np.random.default_rng(SEED + 777))
    a0 = estimate_alpha("exch", y0 - X0 @ np.linalg.lstsq(X0.reshape(-1, 2), y0.reshape(-1), rcond=None)[0])
    true_corr = np.full((T, T), 0.5)
    np.fill_diagonal(true_corr, 1.0)
    est_corr = np.full((T, T), a0)
    np.fill_diagonal(est_corr, 1.0)
    vals = {}
    for m in ("ols", "indep", "exch", "oracle"):
        v = []
        for k in range(800):
            yy, XX, _ = make_panel(G, T, "exch", 0.5, 0.4, beta,
                                   np.random.default_rng(SEED + 1000 * k + 7))
            v.append(fit(yy, XX, m if m != "ols" else "indep",
                         oracle_alpha=0.5 if m == "oracle" else None)[0])
        vals[m] = np.array(v)
    res["case"] = {"alpha_hat": float(a0), "alpha_true": 0.5,
                   "hist": {m: hist(v, -0.1, 1.1) for m, v in vals.items()}}

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))
    im = axes[0].imshow(est_corr, cmap="YlGnBu", vmin=0, vmax=1)
    axes[0].set_title(f"残差估出的可交换相关 α={a0:.3f}（真值 0.5）")
    axes[0].set_xlabel("时期 t")
    axes[0].set_ylabel("时期 s")
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    for m, color in [("ols", GREEN), ("exch", RED), ("oracle", BLUE)]:
        axes[1].plot(res["case"]["hist"][m]["x"], res["case"]["hist"][m]["y"],
                     color=color, lw=1.6, label=m)
    axes[1].axvline(beta, color="k", ls="--", lw=1.6, label="真值 0.5")
    axes[1].set_xlabel("斜率估计")
    axes[1].set_ylabel("密度")
    axes[1].set_title("同一批数据：工作相关阵越准，散布越窄")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_correlation_and_distribution.png"), dpi=140)
    plt.close(fig)

    # 图 2：回归元簇间占比与效率
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))
    for m, color, lab in [("indep", GREEN, "工作独立"), ("exch", RED, "工作可交换"),
                          ("oracle", BLUE, "Oracle GLS")]:
        axes[0].plot(icc_list, [r[m]["eff_vs_ols"] for r in icc_scan], "o-",
                     color=color, label=lab)
    axes[0].axhline(1.0, color="k", ls=":", lw=1.2)
    axes[0].set_xlabel("x 的簇间方差占比 ICC_x")
    axes[0].set_ylabel("相对 OLS 的方差效率（>1 更准）")
    axes[0].set_title("增益来自簇内变异，不来自簇间变异")
    axes[1].plot(icc_list, [r["exch"]["bias"] for r in icc_scan], "o-", color=RED, label="工作可交换")
    axes[1].plot(icc_list, [r["exch"]["sd"] for r in icc_scan], "s--", color=BLUE, label="估计标准差")
    axes[1].axhline(0, color="k", ls="--", lw=1)
    axes[1].set_xlabel("x 的簇间方差占比 ICC_x")
    axes[1].set_title("所有相关阵都不产生偏误，只改方差")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.2)
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_efficiency_icc.png"), dpi=140)
    plt.close(fig)

    # 图 3：真结构 × 工作结构的覆盖率
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    xs = np.arange(3)
    w = 0.26
    for off, key, color, lab in [(-w, "cov_model", RED, "模型基 SE"),
                                 (0, "cov_sand", BLUE, "稳健 SE")]:
        vals_ = [r["indep"][key] for r in cov_scan]
        axes[0].bar(xs + off, vals_, w, color=color, label=lab)
    axes[0].set_xticks(xs, ["真独立", "真可交换", "真 AR(1)"])
    axes[0].axhline(0.95, color="k", ls=":", lw=1.2)
    axes[0].set_ylabel("95% 覆盖率")
    axes[0].set_title("工作独立下：错设真结构会打歪模型基 SE")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.2, axis="y")
    se_ratio = [[r[m]["se_sd_ratio"] for m in ("indep", "exch", "ar1")] for r in cov_scan]
    for j, color in enumerate((GREEN, ORANGE, PURPLE)):
        axes[1].plot(xs, [x[j] for x in se_ratio], "o-", color=color,
                     label=["工作独立", "工作可交换", "工作 AR(1)"][j])
    axes[1].axhline(1.0, color="k", ls=":", lw=1.2)
    axes[1].set_xticks(xs, ["真独立", "真可交换", "真 AR(1)"])
    axes[1].set_ylabel("稳健 SE / 实际标准差")
    axes[1].set_title("稳健 SE 比值接近 1")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_coverage_se.png"), dpi=140)
    plt.close(fig)

    # 图 4：簇数小样本修正
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))
    gs = g_list
    axes[0].plot(gs, [r["ar1"]["cov_sand"] for r in gscan], "o-", color=RED, label="稳健 SE")
    axes[0].plot(gs, [r["ar1"]["cov_sand_c"] for r in gscan], "s--", color=BLUE, label="稳健 SE + G/(G−1)")
    axes[0].plot(gs, [r["ar1"]["cov_model"] for r in gscan], "^-", color=GREEN, label="模型基 SE")
    axes[0].axhline(0.95, color="k", ls=":", lw=1.2)
    axes[0].set_xlabel("簇数 G")
    axes[0].set_ylabel("95% 覆盖率")
    axes[0].set_title("工作 AR(1) 正确时：簇数少则稳健 SE 偏小")
    axes[0].legend(fontsize=9)
    axes[1].plot(gs, [r["ar1"]["se_sd_ratio"] for r in gscan], "o-", color=BLUE)
    axes[1].axhline(1.0, color="k", ls=":", lw=1.2)
    axes[1].set_xlabel("簇数 G")
    axes[1].set_ylabel("稳健 SE / 实际标准差")
    axes[1].set_title("稳健 SE 随 G 增长回到名义尺度")
    for a in axes:
        a.grid(alpha=0.2)
        a.set_xscale("log")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_cluster_count.png"), dpi=140)
    plt.close(fig)

    # 图 5：误设工作相关阵的代价与功效
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))
    bs = beta_list
    # 功效 = 斜率估计落在 0 的 95% 稳健置信区间之外（真 β>0）
    for m, color, lab in [("indep", GREEN, "工作独立"), ("exch", ORANGE, "工作可交换"),
                          ("ar1", RED, "工作 AR(1)")]:
        axes[0].plot(bs, [r[m]["power"] for r in power_scan], "o-", color=color, label=lab)
    axes[0].axhline(0.05, color="k", ls=":", lw=1.2)
    axes[0].set_xlabel("真实斜率 β")
    axes[0].set_ylabel("拒绝 H0: β=0 的比例")
    axes[0].set_title("真 AR(1)：正确工作相关阵换到更高功效")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.2)
    for j, (m, color, lab) in enumerate([("indep", GREEN, "工作独立"),
                                         ("exch", ORANGE, "工作可交换"),
                                         ("ar1", RED, "工作 AR(1)")]):
        vals_ = [np.log(r[m]["eff_vs_ols"]) for r in power_scan]
        axes[1].plot(bs, vals_, "o-", color=color, label=lab)
    axes[1].axhline(0, color="k", ls=":", lw=1.2)
    axes[1].set_xlabel("真实斜率 β")
    axes[1].set_ylabel("log(相对 OLS 方差效率)")
    axes[1].set_title("效率增益不随信号强度消失")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_power_misspecification.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
