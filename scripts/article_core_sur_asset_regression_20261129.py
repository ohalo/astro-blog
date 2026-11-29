# -*- coding: utf-8 -*-
"""似不相关回归 SUR：跨资产残差相关下的效率增益、同回归元退化和小样本失效。
自包含：DGP + OLS/GLS/FGLS 估计 + 蒙特卡洛 + 5 张真实计算图 + results.json。
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

SEED = 20261129
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "seemingly-unrelated-regression-sur")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

K = 4
B1 = np.array([0.80, 0.50, 1.20, 0.30])
B2 = np.array([0.40, -0.60, 0.20, 0.90])
ALPHA = 0.05
P = 3


def sigma_eq(rho):
    """等相关跨资产扰动协方差，rho in [0,1)。"""
    return (1.0 - rho) * np.eye(K) + rho * np.ones((K, K))


def make_data(rng, T, rho, identical=False, heavy=False):
    """生成 T×K 收益与每资产独立的回归元矩阵。"""
    m = rng.normal(size=T)
    xs, es = [], []
    for k in range(K):
        u = rng.normal(size=T)
        v = rng.normal(size=T)
        if identical:
            x1 = 0.8 * m + u
            x2 = v
            # 强制所有方程共用同一组回归元
            if k == 0:
                x1_shared, x2_shared = x1, v
            x1, x2 = x1_shared, x2_shared
        else:
            x1 = 0.8 * m + u
            x2 = v
        xs.append(np.column_stack([np.ones(T), x1, x2]))
    S = sigma_eq(rho)
    L = np.linalg.cholesky(S)
    z = rng.normal(size=(K, T))
    if heavy:
        mix = rng.chisquare(5, size=T) / 5.0
        z = z / np.sqrt(mix)
    eps = L @ z
    ys = []
    for k in range(K):
        ys.append(ALPHA + B1[k] * xs[k][:, 1] + B2[k] * xs[k][:, 2] + eps[k])
    return xs, ys, S


def ols_fit(xs, ys):
    return np.array([np.linalg.solve(x.T @ x, x.T @ y) for x, y in zip(xs, ys)])


def gls_fit(xs, ys, S, max_iter=0):
    """SUR/GLS：块对角设计下 X'Ω^-1X 的 (k,l) 块为 X_k' S^-1_kl X_l。"""
    Sinv = np.linalg.inv(S)
    xtx = np.zeros((K * P, K * P))
    xty = np.zeros(K * P)
    for k in range(K):
        for l in range(K):
            xtx[k * P:(k + 1) * P, l * P:(l + 1) * P] = xs[k].T @ xs[l] * Sinv[k, l]
        xty[k * P:(k + 1) * P] = sum(Sinv[k, l] * (xs[k].T @ ys[l]) for l in range(K))
    return np.linalg.solve(xtx, xty).reshape(K, P)


def fgls_fit(xs, ys, max_iter=2):
    """可行 GLS：OLS 残差估 Σ，迭代 max_iter 次。"""
    b_ols = ols_fit(xs, ys)
    Sig = np.zeros((K, K))
    for k in range(K):
        ek = ys[k] - xs[k] @ b_ols[k]
        for l in range(K):
            el = ys[l] - xs[l] @ b_ols[l]
            Sig[k, l] = np.mean(ek * el)
    b = b_ols
    for _ in range(max_iter):
        b = gls_fit(xs, ys, Sig)
        Sig = np.zeros((K, K))
        for k in range(K):
            ek = ys[k] - xs[k] @ b[k]
            for l in range(K):
                el = ys[l] - xs[l] @ b[l]
                Sig[k, l] = np.mean(ek * el)
    return b, Sig


def slope_mse(bhat):
    true = np.column_stack([np.full(K, ALPHA), B1, B2])
    return float(np.mean((bhat[:, 1:] - true[:, 1:]) ** 2))


def mc_mse(rng, T, rho, nrep, identical=False, heavy=False):
    acc = {"ols": 0.0, "gls": 0.0, "fgls": 0.0}
    for _ in range(nrep):
        xs, ys, S = make_data(rng, T, rho, identical, heavy)
        acc["ols"] += slope_mse(ols_fit(xs, ys))
        acc["gls"] += slope_mse(gls_fit(xs, ys, S))
        acc["fgls"] += slope_mse(fgls_fit(xs, ys)[0])
    return {k: v / nrep for k, v in acc.items()}


def main():
    res = {"seed": SEED, "K": K, "params": {"b1": B1.tolist(), "b2": B2.tolist(), "alpha": ALPHA}}

    # exp1: rho 扫描，不同回归元，T=240
    rhos = [0.0, 0.2, 0.4, 0.6, 0.8, 0.95]
    nrep = 600
    e1 = []
    r1 = np.random.default_rng(SEED + 1)
    for rho in rhos:
        m = mc_mse(r1, 240, rho, nrep)
        e1.append({"rho": rho, **m,
                   "gain_gls_pct": 100 * (1 - m["gls"] / m["ols"]),
                   "gain_fgls_pct": 100 * (1 - m["fgls"] / m["ols"])})
    res["exp1_rho_scan"] = e1

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    for key, color, label in [("ols", "#c0392b", "OLS"), ("gls", "#2c7fb8", "GLS (known Sigma)"),
                              ("fgls", "#27ae60", "FGLS (estimated)")]:
        ax[0].plot(rhos, [float(np.log10(e[key])) for e in e1], "o-", color=color, label=label)
    ax[0].set_xlabel("cross-equation rho"); ax[0].set_ylabel("log10 slope MSE")
    ax[0].set_title("Efficiency vs residual correlation"); ax[0].legend(fontsize=9)
    ax[1].plot(rhos, [e["gain_gls_pct"] for e in e1], "o-", color="#2c7fb8", label="GLS")
    ax[1].plot(rhos, [e["gain_fgls_pct"] for e in e1], "s--", color="#27ae60", label="FGLS")
    ax[1].axhline(0, color="#333", lw=0.8)
    ax[1].set_xlabel("cross-equation rho"); ax[1].set_ylabel("MSE reduction vs OLS (%)")
    ax[1].set_title("How much SUR actually buys"); ax[1].legend(fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig01_rho_efficiency.png"), dpi=130); plt.close()

    # exp2: 小样本，rho=0.7
    Ts = [30, 60, 120, 240, 480]
    e2 = []
    r2 = np.random.default_rng(SEED + 2)
    for T in Ts:
        m = mc_mse(r2, T, 0.7, nrep)
        e2.append({"T": T, **m, "gain_fgls_pct": 100 * (1 - m["fgls"] / m["ols"])})
    res["exp2_sample_scan"] = e2
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    x = np.arange(len(Ts)); w = 0.26
    ax.bar(x - w, [e["ols"] for e in e2], w, color="#c0392b", label="OLS")
    ax.bar(x, [e["fgls"] for e in e2], w, color="#27ae60", label="FGLS")
    ax.bar(x + w, [e["gls"] for e in e2], w, color="#2c7fb8", label="GLS")
    ax.set_xticks(x); ax.set_xticklabels([str(t) for t in Ts])
    ax.set_xlabel("T (per equation)"); ax.set_ylabel("slope MSE"); ax.legend(fontsize=9)
    ax.set_title("Small T costs some gain, not all")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig02_sample_size.png"), dpi=130); plt.close()

    # exp3: 同回归元退化
    r3 = np.random.default_rng(SEED + 3)
    e3 = []
    for rho in rhos:
        diffs, cors = [], []
        for _ in range(200):
            xs, ys, S = make_data(r3, 240, rho, identical=True)
            bo, bg = ols_fit(xs, ys), gls_fit(xs, ys, S)
            diffs.append(float(np.max(np.abs(bo - bg))))
            er = np.array([ys[k] - xs[k] @ bo[k] for k in range(K)])
            cors.append(float(np.mean([np.corrcoef(er[i], er[j])[0, 1]
                                       for i in range(K) for j in range(i + 1, K)])))
        e3.append({"rho": rho, "max_abs_diff": max(diffs), "mean_resid_corr": float(np.mean(cors))})
    res["exp3_identical_regressors"] = e3
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.plot(rhos, [e["mean_resid_corr"] for e in e3], "o-", color="#2c7fb8", label="mean residual corr")
    ax2 = ax.twinx()
    ax2.plot(rhos, [e["max_abs_diff"] for e in e3], "s--", color="#c0392b", label="max |OLS-GLS|")
    ax.set_xlabel("cross-equation rho"); ax.set_ylabel("residual correlation", color="#2c7fb8")
    ax2.set_ylabel("max |beta_OLS - beta_GLS|", color="#c0392b")
    ax.set_title("Same regressors: strong correlation, zero SUR gain")
    ax.legend(loc="upper left", fontsize=9); ax2.legend(loc="center right", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig03_identical.png"), dpi=130); plt.close()

    # exp4: 覆盖率与 SE 口径，rho=0.7 T=240
    r4 = np.random.default_rng(SEED + 4)
    n4 = 1500
    TRUE = np.column_stack([np.full(K, ALPHA), B1, B2])
    hit = {"ols": 0.0, "gls": 0.0, "gls_wrong": 0.0}
    se_ratios = []
    for _ in range(n4):
        xs, ys, S = make_data(r4, 240, 0.7)
        bo, bg = ols_fit(xs, ys), gls_fit(xs, ys, S)
        vo = np.array([S[k, k] * np.linalg.inv(xs[k].T @ xs[k]) for k in range(K)])
        Sinv = np.linalg.inv(S)
        xtx = np.zeros((K * P, K * P))
        for k in range(K):
            for l in range(K):
                xtx[k * P:(k + 1) * P, l * P:(l + 1) * P] = xs[k].T @ xs[l] * Sinv[k, l]
        vg_full = np.linalg.inv(xtx).reshape(K, P, K, P)
        vg = np.array([vg_full[k, :, k, :] for k in range(K)])
        se_o = np.sqrt(np.diagonal(vo, axis1=1, axis2=2)[:, 1:])
        se_g = np.sqrt(np.diagonal(vg, axis1=1, axis2=2)[:, 1:])
        zo = np.abs(bo - TRUE)[:, 1:] / se_o
        zg = np.abs(bg - TRUE)[:, 1:] / se_g
        zwrong = np.abs(bg - TRUE)[:, 1:] / se_o
        hit["ols"] += float(np.mean(zo < 1.96))
        hit["gls"] += float(np.mean(zg < 1.96))
        hit["gls_wrong"] += float(np.mean(zwrong < 1.96))
        se_ratios.append(float(np.mean(se_g / se_o)))
    res["exp4_coverage"] = {k: v / n4 for k, v in hit.items()}
    res["exp4_mean_se_ratio"] = float(np.mean(se_ratios))
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    names = ["OLS+OLS SE", "GLS+GLS SE", "GLS+OLS SE"]
    vals = [hit["ols"] / n4, hit["gls"] / n4, hit["gls_wrong"] / n4]
    ax.bar(names, vals, color=["#c0392b", "#2c7fb8", "#7f8c8d"])
    ax.axhline(0.95, ls="--", color="#333")
    ax.set_ylim(0.85, 1.01); ax.set_ylabel("joint 95% coverage")
    ax.set_title(f"Right estimator + right SE: mean GLS/OLS SE = {np.mean(se_ratios):.3f}")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig04_coverage.png"), dpi=130); plt.close()

    # exp5: 厚尾新息
    r5 = np.random.default_rng(SEED + 5)
    e5 = []
    for heavy in [False, True]:
        m = mc_mse(r5, 120, 0.7, nrep, heavy=heavy)
        e5.append({"distribution": "t5" if heavy else "normal", **m,
                   "gain_fgls_pct": 100 * (1 - m["fgls"] / m["ols"])})
    res["exp5_heavy_tails"] = e5
    # 厚尾结果只在正文与 results.json 中呈现，不额外占图位。

    # 一张单样本示意：残差相关热图 + 真值/估计散点
    rs = np.random.default_rng(SEED + 9)
    xs, ys, S = make_data(rs, 240, 0.7)
    bo, bf = ols_fit(xs, ys), fgls_fit(xs, ys)[0]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    im = ax[0].imshow(np.corrcoef(np.array([ys[k] - xs[k] @ bo[k] for k in range(K)])),
                      vmin=-1, vmax=1, cmap="RdBu_r")
    ax[0].set_xticks(range(K)); ax[0].set_yticks(range(K))
    ax[0].set_title("OLS residual correlation (one sample, rho=0.7)"); fig.colorbar(im, ax=ax[0], shrink=0.8)
    true = np.concatenate([B1, B2])
    ax[1].scatter(true, np.concatenate([bo[:, 1], bo[:, 2]]), color="#c0392b", label="OLS", s=38)
    ax[1].scatter(true, np.concatenate([bf[:, 1], bf[:, 2]]), color="#2c7fb8", label="FGLS", s=38, marker="s")
    ax[1].plot([-1, 1.5], [-1, 1.5], "--", color="#555")
    ax[1].set_xlabel("true slope"); ax[1].set_ylabel("estimated slope"); ax[1].legend(fontsize=9)
    ax[1].set_title("One realization")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig00_sample.png"), dpi=130); plt.close()

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
