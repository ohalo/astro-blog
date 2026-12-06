# -*- coding: utf-8 -*-
"""伴随参数偏差：剖面似然把每个个体的 α_i 当参数估计，固定 T 下 n→∞ 也消不掉。
自包含：numpy/scipy/matplotlib 即可运行；固定随机流；输出 5 张真实图与 results.json。
"""
import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from scipy import stats
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logsumexp

SEED = 20261206
SIGMA2 = 1.0
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "profile-likelihood-incidental-parameters")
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


def neyman_scott(reps, n, T, rng):
    """y_it = a_i + eps_it；α_i 剖面掉之后 σ² 的 MLE = SS/(nT)，期望 SS/nT = (T-1)/T σ²。"""
    e = rng.standard_normal((reps, n, T)) * np.sqrt(SIGMA2)
    ss = np.sum((e - e.mean(axis=2, keepdims=True)) ** 2, axis=(1, 2))
    mle = ss / (n * T)
    corr = ss / (n * (T - 1))
    se_mle = np.sqrt(2.0 / (n * T)) * mle
    se_corr = np.sqrt(2.0 / (n * (T - 1))) * corr
    df = n * (T - 1)
    lo = ss / stats.chi2.ppf(0.975, df)
    hi = ss / stats.chi2.ppf(0.025, df)
    return {
        "T": T, "n": n, "reps": reps,
        "mle_over_true": float(np.mean(mle) / SIGMA2),
        "mle_bias_sd": float(np.std(mle - SIGMA2)),
        "corrected_over_true": float(np.mean(corr) / SIGMA2),
        "corrected_bias_sd": float(np.std(corr - SIGMA2)),
        "naive_wald_coverage": float(np.mean(np.abs(mle - SIGMA2) <= 1.96 * se_mle)),
        "corrected_wald_coverage": float(np.mean(np.abs(corr - SIGMA2) <= 1.96 * se_corr)),
        "exact_chi2_coverage": float(np.mean((lo <= SIGMA2) & (SIGMA2 <= hi))),
        "mean_naive_ci_width": float(np.mean(2.0 * 1.96 * se_mle)),
    }


def fe_regression(reps, n, T, rng, beta_true):
    """含时变回归元 y_it = α_i + β x_it + eps；β 的 within 估计无偏，σ² 的剖面 MLE 有偏。"""
    x = rng.standard_normal((reps, n, T))
    e = rng.standard_normal((reps, n, T))
    y = beta_true * x + e
    xw = x - x.mean(axis=2, keepdims=True)
    yw = y - y.mean(axis=2, keepdims=True)
    sxx = np.sum(xw * xw, axis=(1, 2))
    bh = np.sum(xw * yw, axis=(1, 2)) / sxx
    rss = np.sum((yw - bh[:, None, None] * xw) ** 2, axis=(1, 2))
    df = n * (T - 1) - 1
    s2_mle = rss / (n * T)
    s2_corr = rss / df
    se_naive = np.sqrt(s2_mle / sxx)
    se_corr = np.sqrt(s2_corr / sxx)
    t_naive = (bh - beta_true) / se_naive
    t_corr = (bh - beta_true) / se_corr
    return {
        "T": T, "n": n, "reps": reps, "beta_true": beta_true,
        "beta_bias": float(np.mean(bh - beta_true)),
        "beta_sd": float(np.std(bh)),
        "sigma2_mle_over_true": float(np.mean(s2_mle)),
        "naive_beta_coverage": float(np.mean(np.abs(t_naive) <= 1.96)),
        "corrected_beta_coverage": float(np.mean(np.abs(t_corr) <= 1.96)),
        "naive_reject_beta_zero": float(np.mean(np.abs(bh / se_naive) > 1.96)),
    }


def sigmoid(z):
    return expit(z)


def neg_loglik_grad(theta, x, y, n, T):
    beta = theta[0]
    a = theta[1:].reshape(n, 1)
    eta = a + beta * x
    p = sigmoid(eta)
    ll = np.sum(y * eta - np.logaddexp(0.0, eta))
    r = y - p
    grad = np.concatenate([[np.sum(r * x)], r.sum(axis=1)])
    return -ll, -grad


def fit_unconditional(x, y, n, T):
    a0 = np.log((y.sum(axis=1) + 0.5) / (T - y.sum(axis=1) + 0.5))
    theta0 = np.concatenate([[0.0], a0])
    out = minimize(neg_loglik_grad, theta0, args=(x, y, n, T), jac=True,
                   method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-12, "gtol": 1e-8})
    return float(out.x[0])


def conditional_loglik(beta, x, y, combos_by_s):
    ll = 0.0
    for i in range(x.shape[0]):
        s = int(y[i].sum())
        combos = combos_by_s[s]
        scores = x[i][combos].sum(axis=1) if len(combos) else np.zeros(1)
        ll += beta * x[i][y[i] == 1].sum() - logsumexp(beta * scores)
    return -ll


def fit_conditional(x, y, combos_by_s):
    out = minimize_scalar(conditional_loglik, bounds=(-5.0, 5.0), method="bounded",
                          args=(x, y, combos_by_s), options={"xatol": 1e-7})
    return float(out.x)


def logit_fe(reps, n, T, rng, beta_true):
    combos_by_s = {s: np.asarray(list(itertools.combinations(range(T), s)), dtype=int)
                   for s in range(T + 1)}
    ub, cb = [], []
    for _ in range(reps):
        x = rng.standard_normal((n, T))
        a = rng.standard_normal(n)[:, None]
        p = sigmoid(a + beta_true * x)
        y = (rng.random((n, T)) < p).astype(float)
        ub.append(fit_unconditional(x, y, n, T))
        cb.append(fit_conditional(x, y, combos_by_s))
    ub = np.asarray(ub)
    cb = np.asarray(cb)
    return {
        "T": T, "n": n, "reps": reps, "beta_true": beta_true,
        "unconditional_bias": float(np.mean(ub - beta_true)),
        "unconditional_sd": float(np.std(ub)),
        "unconditional_rmse": float(np.sqrt(np.mean((ub - beta_true) ** 2))),
        "conditional_bias": float(np.mean(cb - beta_true)),
        "conditional_sd": float(np.std(cb)),
        "conditional_rmse": float(np.sqrt(np.mean((cb - beta_true) ** 2))),
    }


def main():
    res = {"meta": {"seed": SEED, "sigma2": SIGMA2, "model": "Neyman-Scott incidental parameters"}}
    rng = np.random.default_rng(SEED)

    print(">> Neyman-Scott T scan")
    ns_rows = []
    for n in (50, 200, 1000):
        for T in (2, 3, 5, 10, 20, 40):
            row = neyman_scott(400, n, T, rng)
            ns_rows.append(row)
            print(f"  n={n} T={T}: MLE/σ²={row['mle_over_true']:.4f} "
                  f"cov={row['naive_wald_coverage']:.4f}/{row['corrected_wald_coverage']:.4f}")
    res["neyman_scott"] = ns_rows

    print(">> FE regression size")
    fe_rows = []
    for n in (100, 400):
        for T in (2, 3, 5, 10, 20):
            row = fe_regression(400, n, T, rng, 0.0)
            fe_rows.append(row)
            print(f"  n={n} T={T}: beta cover {row['naive_beta_coverage']:.4f}/"
                  f"{row['corrected_beta_coverage']:.4f}")
    res["fe_regression"] = fe_rows

    print(">> growing T")
    grow = []
    for n, T in ((100, 10), (400, 20), (900, 30), (1600, 40)):
        row = neyman_scott(300, n, T, rng)
        grow.append({"n": n, "T": T, "mle_over_true": row["mle_over_true"],
                     "naive_wald_coverage": row["naive_wald_coverage"]})
        print(f"  grow n={n} T={T}: {row['mle_over_true']:.4f} cov={row['naive_wald_coverage']:.4f}")
    res["growing_t"] = grow

    print(">> logit FE")
    lg = []
    for n, T in ((150, 4), (150, 6), (150, 8), (150, 12), (600, 6)):
        row = logit_fe(60, n, T, rng, 1.0)
        lg.append(row)
        print(f"  logit n={n} T={T}: ub_bias={row['unconditional_bias']:.4f} "
              f"cb_bias={row['conditional_bias']:.4f} ub_sd={row['unconditional_sd']:.3f}")
    res["logit_fe"] = lg

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    Ts = [2, 3, 5, 10, 20, 40]
    for n, color in ((50, BLUE), (200, RED), (1000, GREEN)):
        rows = [r for r in ns_rows if r["n"] == n]
        axes[0].plot(Ts, [r["mle_over_true"] for r in rows], "o-", color=color, label=f"n={n}")
    axes[0].plot(Ts, [(T - 1.0) / T for T in Ts], "--", color="k", label="理论 (T−1)/T")
    axes[0].axhline(1.0, color="k", ls=":", lw=1.0)
    axes[0].set_xlabel("每期长度 T")
    axes[0].set_ylabel("σ² MLE / 真值")
    axes[0].set_title("样本量 n 从 50 涨到 1000，偏差纹丝不动")
    axes[0].legend(fontsize=8)
    axes[1].plot(Ts, [r["mle_over_true"] for r in ns_rows if r["n"] == 200], "o-",
                 color=BLUE, label="剖面 MLE")
    axes[1].plot(Ts, [r["corrected_over_true"] for r in ns_rows if r["n"] == 200], "s-",
                 color=GREEN, label="T/(T−1) 修正")
    axes[1].axhline(1.0, color="k", ls=":", lw=1.1)
    axes[1].set_xlabel("每期长度 T")
    axes[1].set_ylabel("估计值 / 真值")
    axes[1].set_title("修掉自由度就修掉中心偏差")
    axes[1].legend(fontsize=8)
    for a in axes:
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_neyman_scott_bias.png"), dpi=140)
    plt.close(fig)

    rows = [r for r in ns_rows if r["n"] == 200]
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.plot(Ts, [r["naive_wald_coverage"] for r in rows], "o-", color=RED, label="朴素 Wald（剖面 MLE）")
    ax.plot(Ts, [r["corrected_wald_coverage"] for r in rows], "s-", color=GREEN, label="修正后 Wald")
    ax.plot(Ts, [r["exact_chi2_coverage"] for r in rows], "^--", color=BLUE, label="精确 χ² 区间")
    ax.axhline(0.95, color="k", ls=":", lw=1.2, label="名义 95%")
    ax.set_xlabel("每期长度 T")
    ax.set_ylabel("95% 区间覆盖率")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("曲率没问题，中心错了：朴素区间在 T=2 时覆盖率接近 0")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_profile_wald_coverage.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for n, color in ((100, BLUE), (400, RED)):
        rows = [r for r in fe_rows if r["n"] == n]
        axes[0].plot([r["T"] for r in rows], [r["naive_beta_coverage"] for r in rows],
                     "o-", color=color, label=f"朴素 σ² · n={n}")
        axes[0].plot([r["T"] for r in rows], [r["corrected_beta_coverage"] for r in rows],
                     "s--", color=color, alpha=0.6, label=f"修正 σ² · n={n}")
    axes[0].axhline(0.95, color="k", ls=":", lw=1.1)
    axes[0].set_xlabel("每期长度 T")
    axes[0].set_ylabel("β 的 95% 区间覆盖率")
    axes[0].set_title("回归系数本身无偏，标准误却跟着 σ² 一起缩水")
    axes[0].legend(fontsize=8)
    r2 = [r for r in fe_rows if r["n"] == 400]
    axes[1].plot([r["T"] for r in r2], [r["sigma2_mle_over_true"] for r in r2], "o-",
                 color=ORANGE, label="σ² MLE / 真值")
    axes[1].plot([r["T"] for r in r2], [r["naive_reject_beta_zero"] for r in r2], "s-",
                 color=RED, label="H0: β=0 虚警率")
    axes[1].axhline(1.0, color="k", ls=":", lw=1.0)
    axes[1].axhline(0.05, color="k", ls=":", lw=1.0)
    axes[1].set_xlabel("每期长度 T")
    axes[1].set_ylabel("比值 / 拒绝率")
    axes[1].set_title("σ² 低估直接把 t 检验虚警抬上去")
    axes[1].legend(fontsize=8)
    for a in axes:
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_fe_regression_inference.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    fixed = [r for r in lg if r["n"] == 150]
    xx = np.arange(len(fixed))
    axes[0].errorbar(xx, [r["unconditional_bias"] for r in fixed],
                     yerr=[r["unconditional_sd"] / np.sqrt(r["reps"]) for r in fixed],
                     fmt="o-", color=RED, capsize=4, label="非条件 MLE")
    axes[0].errorbar(xx, [r["conditional_bias"] for r in fixed],
                     yerr=[r["conditional_sd"] / np.sqrt(r["reps"]) for r in fixed],
                     fmt="s-", color=GREEN, capsize=4, label="条件 logit")
    axes[0].axhline(0.0, color="k", ls=":", lw=1.1)
    axes[0].set_xticks(xx)
    axes[0].set_xticklabels([str(r["T"]) for r in fixed])
    axes[0].set_xlabel("每期长度 T")
    axes[0].set_ylabel("β 偏差（±1 标准误）")
    axes[0].set_title("非线性模型里偏差同样随 T 衰减")
    axes[0].legend(fontsize=8)
    axes[1].bar(xx - 0.18, [r["unconditional_rmse"] for r in fixed], 0.36,
                color=RED, label="非条件 MLE RMSE")
    axes[1].bar(xx + 0.18, [r["conditional_rmse"] for r in fixed], 0.36,
                color=GREEN, label="条件 logit RMSE")
    axes[1].set_xticks(xx)
    axes[1].set_xticklabels([str(r["T"]) for r in fixed])
    axes[1].set_xlabel("每期长度 T")
    axes[1].set_ylabel("β 的 RMSE")
    axes[1].set_title("本设定下条件 logit 连 RMSE 都更低")
    axes[1].legend(fontsize=8)
    for a in axes:
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_logit_incidental_bias.png"), dpi=140)
    plt.close(fig)

    g = res["growing_t"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    xx = np.arange(len(g))
    axes[0].plot(xx, [r["mle_over_true"] for r in g], "o-", color=PURPLE, label="σ² MLE / 真值")
    axes[0].axhline(1.0, color="k", ls=":", lw=1.1)
    axes[0].set_xticks(xx)
    axes[0].set_xticklabels([f"{r['n']}/{r['T']}" for r in g])
    axes[0].set_xlabel("n / T")
    axes[0].set_ylabel("σ² MLE / 真值")
    ax_cov = axes[0].twinx()
    ax_cov.plot(xx, [r["naive_wald_coverage"] for r in g], "s--", color=RED, label="Wald 覆盖率")
    ax_cov.set_ylabel("95% Wald 覆盖率", color=RED)
    ax_cov.set_ylim(-0.02, 0.45)
    axes[0].set_title("T≈√n：点偏差收窄，Wald 覆盖率却掉到 0")
    lg6 = [r for r in lg if r["T"] == 6]
    axes[1].bar([0, 1], [abs(r["unconditional_bias"]) for r in lg6], 0.5,
                color=RED, label="非条件 logit |偏差|")
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels([f"n={r['n']}" for r in lg6])
    axes[1].set_ylabel("|β 偏差|")
    axes[1].set_title("固定 T=6，把 n 翻 4 倍：偏差不降")
    axes[1].legend(fontsize=8)
    for a in axes:
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_growing_t_escape.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
