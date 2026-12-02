# -*- coding: utf-8 -*-
"""双重机器学习 DML 的 Neyman 正交性：交叉拟合、 nuisance 过拟合与错误设定的真实边界。
自包含：部分线性 DGP + 手写岭回归 nuisance + 四种估计量 + 5 张真实计算图与 results.json。
"""
import os
import json
import itertools
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20261202
TAU = 1.0
SX = 0.5
SE = 0.5
K_FOLDS = 5
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "double-machine-learning-neyman-orthogonality")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def f_true(x):
    return 0.5 * x[:, 0] + 0.4 * x[:, 1] ** 2 - 0.3 * x[:, 2] * x[:, 3] + 0.2 * x[:, 4]


def m_true(x):
    return 0.4 * x[:, 0] - 0.25 * x[:, 1] ** 2 + 0.3 * x[:, 2] * x[:, 3] + 0.1 * x[:, 4]


def basis(x, degree, use_nonlinear=True):
    """多项式字典：1 + 全部 <= degree 的单项式（含交互项）。"""
    d = x.shape[1]
    powers = [p for total in range(degree + 1)
              for p in itertools.product(range(total + 1), repeat=d) if sum(p) == total]
    out = np.ones((len(x), len(powers)))
    for j, p in enumerate(powers):
        for col, e in enumerate(p):
            if e:
                out[:, j] *= x[:, col] ** e
    return out


def ridge_fit(b, y, lam=1e-3):
    gram = b.T @ b
    gram.flat[::gram.shape[0] + 1] += lam
    return np.linalg.solve(gram, b.T @ y)


def dgp(rng, n, dim=5, misspec=False):
    x = rng.normal(size=(n, dim))
    m = m_true(x)
    f = f_true(x)
    if misspec:
        # 多项式字典里没有 sin / tanh：这是 nuisance 真错设，不是有限样本噪声
        m = m + 0.8 * np.sin(1.5 * x[:, 0]) + 0.4 * np.tanh(x[:, 4])
        f = f + 0.8 * np.sin(1.5 * x[:, 0]) + 0.4 * np.tanh(x[:, 4])
    t = m + rng.normal(0.0, SX, n)
    y = TAU * t + f + rng.normal(0.0, SE, n)
    return x, t, y


def crossfit_residuals(x, t, y, degree, lam=1e-3, k=K_FOLDS):
    """K 折交叉拟合：每折的 nuisance 只在其他折训练，避免同样本过拟合泄漏。"""
    n = len(y)
    idx = np.arange(n)
    folds = np.array_split(rng_permutation(n, k), k)
    rt = np.empty(n)
    ry = np.empty(n)
    b_all = basis(x, degree)
    for held in folds:
        mask = np.ones(n, dtype=bool)
        mask[held] = False
        bt = ridge_fit(b_all[mask], t[mask], lam)
        bf = ridge_fit(b_all[mask], y[mask], lam)
        rt[held] = t[held] - b_all[held] @ bt
        ry[held] = y[held] - b_all[held] @ bf
    return rt, ry


def rng_permutation(n, k):
    # 用与外层固定 seed 独立的一维置换流（由 n 与 k 决定，保证跨运行可复现）
    rr = np.random.default_rng(9000 + n + k)
    return rr.permutation(n)


def orthogonal_estimate(rt, ry):
    den = float(np.mean(rt * rt))
    tau = float(np.mean(rt * ry) / den)
    psi = rt * ry / den
    se = float(np.std(psi, ddof=1) / np.sqrt(len(rt)))
    return tau, se


def no_crossfit_estimate(x, t, y, degree, lam=1e-3):
    b = basis(x, degree)
    rt = t - b @ ridge_fit(b, t, lam)
    ry = y - b @ ridge_fit(b, y, lam)
    return orthogonal_estimate(rt, ry)


def naive_ols(x, t, y):
    z = np.column_stack([np.ones(len(y)), t, x])
    beta = np.linalg.lstsq(z, y, rcond=None)[0]
    resid = y - z @ beta
    s2 = float(np.sum(resid ** 2) / (len(y) - z.shape[1]))
    se = float(np.sqrt(s2 * np.linalg.inv(z.T @ z)[1, 1]))
    return float(beta[1]), se


def y_only_estimate(x, t, y, degree):
    """消融：只对结果方程正交化，不对处理方程去混杂。"""
    b = basis(x, degree)
    ry = y - b @ ridge_fit(b, y, 1e-3)
    rt = t - t.mean()
    return orthogonal_estimate(rt, ry)


def oracle_estimate(x, t, y):
    rt = t - m_true(x)
    ry = y - f_true(x)
    return orthogonal_estimate(rt, ry)


def run_baseline(reps=400, n=400, degree=2):
    rng = np.random.default_rng(SEED)
    keys = ("naive", "ncf", "dml", "oracle", "yonly")
    acc = {k: [] for k in keys}
    ses = {k: [] for k in keys}
    for _ in range(reps):
        x, t, y = dgp(rng, n)
        estimates = {
            "naive": naive_ols(x, t, y),
            "ncf": no_crossfit_estimate(x, t, y, degree),
            "dml": orthogonal_estimate(*crossfit_residuals(x, t, y, degree)),
            "oracle": oracle_estimate(x, t, y),
            "yonly": y_only_estimate(x, t, y, degree),
        }
        for k, (v, s) in estimates.items():
            acc[k].append(v)
            ses[k].append(s)
    out = {}
    for k in keys:
        a = np.array(acc[k])
        s = np.array(ses[k])
        out[k] = {"bias": float(a.mean() - TAU), "sd": float(a.std(ddof=1)),
                  "rmse": float(np.sqrt(np.mean((a - TAU) ** 2))),
                  "coverage": float(np.mean(np.abs(a - TAU) <= 1.96 * s)),
                  "mean_se": float(s.mean())}
    return out


def run_complexity(reps=250, n=250):
    rng = np.random.default_rng(SEED + 1)
    out = {}
    for deg in (1, 2, 3, 4):
        vals = {"ncf": [], "dml": []}
        for _ in range(reps):
            x, t, y = dgp(rng, n)
            vals["ncf"].append(no_crossfit_estimate(x, t, y, deg)[0])
            vals["dml"].append(orthogonal_estimate(*crossfit_residuals(x, t, y, deg))[0])
        nb = len(basis(np.zeros((1, 5)), deg)[0])
        out[str(deg)] = {"n_basis": nb,
                         "ncf_bias": float(np.mean(vals["ncf"]) - TAU),
                         "dml_bias": float(np.mean(vals["dml"]) - TAU),
                         "ncf_rmse": float(np.sqrt(np.mean((np.array(vals["ncf"]) - TAU) ** 2))),
                         "dml_rmse": float(np.sqrt(np.mean((np.array(vals["dml"]) - TAU) ** 2)))}
    return out


def run_sample_size(reps=250):
    rng = np.random.default_rng(SEED + 2)
    out = {}
    for n in (100, 200, 400, 800, 1600):
        vals = {"naive": [], "ncf": [], "dml": []}
        for _ in range(reps):
            x, t, y = dgp(rng, n)
            vals["naive"].append(naive_ols(x, t, y)[0])
            vals["ncf"].append(no_crossfit_estimate(x, t, y, 2)[0])
            vals["dml"].append(orthogonal_estimate(*crossfit_residuals(x, t, y, 2))[0])
        out[str(n)] = {k: {"bias": float(np.mean(v) - TAU),
                           "rmse": float(np.sqrt(np.mean((np.array(v) - TAU) ** 2)))}
                       for k, v in vals.items()}
    return out


def run_misspec(reps=300, n=400):
    """错误设定：真实函数含 sin/tanh，字典只有多项式；DML 不修复 nuisance 偏误。"""
    rng = np.random.default_rng(SEED + 3)
    out = {}
    for deg in (1, 2, 3):
        vals = {"ncf": [], "dml": []}
        for _ in range(reps):
            x, t, y = dgp(rng, n, misspec=True)
            vals["ncf"].append(no_crossfit_estimate(x, t, y, deg)[0])
            vals["dml"].append(orthogonal_estimate(*crossfit_residuals(x, t, y, deg))[0])
        out[str(deg)] = {"ncf_bias": float(np.mean(vals["ncf"]) - TAU),
                         "dml_bias": float(np.mean(vals["dml"]) - TAU)}
    return out


def run_ablation(reps=300, n=400):
    """改变处理方程的混杂强度 c：只正交结果方程的偏误随 c 线性放大。"""
    rng = np.random.default_rng(SEED + 4)
    out = {}
    for c in (0.0, 0.5, 1.0, 2.0):
        vals = {"yonly": [], "dml": []}
        for _ in range(reps):
            x = rng.normal(size=(n, 5))
            t = c * m_true(x) + rng.normal(0.0, SX, n)
            y = TAU * t + f_true(x) + rng.normal(0.0, SE, n)
            vals["yonly"].append(y_only_estimate(x, t, y, 2)[0])
            vals["dml"].append(orthogonal_estimate(*crossfit_residuals(x, t, y, 2))[0])
        out[str(c)] = {"yonly_bias": float(np.mean(vals["yonly"]) - TAU),
                       "dml_bias": float(np.mean(vals["dml"]) - TAU)}
    return out


def main():
    baseline = run_baseline()
    complexity = run_complexity()
    sample = run_sample_size()
    misspec = run_misspec()
    ablation = run_ablation()

    results = {"design": {"seed": SEED, "tau": TAU, "sigma_x": SX, "sigma_e": SE,
                          "k_folds": K_FOLDS, "baseline_n": 400, "baseline_degree": 2},
               "baseline": baseline,
               "complexity": complexity,
               "sample_size": sample,
               "misspecification": misspec,
               "ablation": ablation}

    # ---------- 图 1：两个 nuisance 函数 ----------
    fig, ax = plt.subplots(figsize=(9, 4.4))
    grid = np.linspace(-2.5, 2.5, 300)
    xg = np.column_stack([grid, np.zeros_like(grid), np.zeros_like(grid),
                          np.zeros_like(grid), np.zeros_like(grid)])
    ax.plot(grid, f_true(xg), label="outcome f(X)", color="#2471a3", lw=2)
    ax.plot(grid, m_true(xg), label="treatment m(X)", color="#e67e22", lw=2, ls="--")
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xlabel("X1 (other covariates fixed at 0)")
    ax.set_ylabel("function value")
    ax.set_title("Strongly nonlinear nuisance: polynomials are only approximations")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_nuisance_functions.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 2：基准偏差对比 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    names = ["naive", "ncf", "dml", "oracle", "yonly"]
    labels = ["naive OLS", "no cross-fit", "DML cross-fit", "oracle", "Y-only ablation"]
    vals = [baseline[k]["bias"] for k in names]
    errs = [1.96 * baseline[k]["sd"] / np.sqrt(400) for k in names]
    colors = ["#7f8c8d", "#c0392b", "#1e8449", "#2471a3", "#e67e22"]
    bars = ax.bar(labels, vals, color=colors, yerr=errs, capsize=3)
    ax.axhline(0, color="black", lw=0.8)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.02 if v >= 0 else -0.06),
                f"{v:+.3f}", ha="center", fontsize=9)
    ax.set_ylabel("bias (true tau = 1)")
    ax.set_title("Bias across estimators (400 replications, n=400)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_bias_estimators.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 3：nuisance 字典复杂度 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    degs = [1, 2, 3, 4]
    ax.plot(degs, [complexity[str(d)]["ncf_bias"] for d in degs], "o-",
            color="#c0392b", label="no cross-fit bias")
    ax.plot(degs, [complexity[str(d)]["dml_bias"] for d in degs], "s-",
            color="#1e8449", label="DML bias")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("polynomial degree (basis dimension grows)")
    ax.set_ylabel("bias")
    ax.set_title("Cross-fitting pays a variance price when the dictionary is correct")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_nuisance_complexity.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 4：样本量扫描 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ns = [100, 200, 400, 800, 1600]
    for k, label, color in [("naive", "naive OLS", "#7f8c8d"),
                            ("ncf", "no cross-fit", "#c0392b"),
                            ("dml", "DML cross-fit", "#1e8449")]:
        ax.plot(ns, [sample[str(n)][k]["rmse"] for n in ns], "o-", label=label, color=color)
    ax.set_xscale("log")
    ax.set_xlabel("sample size n")
    ax.set_ylabel("RMSE")
    ax.set_title("Both orthogonal estimators converge; naive linear controls do not")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_sample_size.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 5：错误设定与消融 ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    degs = [1, 2, 3]
    xs = np.arange(len(degs))
    axes[0].bar(xs - 0.18, [misspec[str(d)]["ncf_bias"] for d in degs], width=0.36,
                color="#c0392b", alpha=0.85, label="no cross-fit")
    axes[0].bar(xs + 0.18, [misspec[str(d)]["dml_bias"] for d in degs], width=0.36,
                color="#1e8449", alpha=0.85, label="DML")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels([str(d) for d in degs])
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_xlabel("polynomial degree")
    axes[0].set_ylabel("bias")
    axes[0].set_title("Misspecified nuisance: both stay biased")
    axes[0].legend(fontsize=9)
    cs = [0.0, 0.5, 1.0, 2.0]
    axes[1].plot(cs, [ablation[str(c)]["yonly_bias"] for c in cs], "o-",
                 color="#e67e22", label="Y-only")
    axes[1].plot(cs, [ablation[str(c)]["dml_bias"] for c in cs], "s-",
                 color="#1e8449", label="DML")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_xlabel("confounding strength c")
    axes[1].set_ylabel("bias")
    axes[1].set_title("Ablation: orthogonalize treatment or not")
    axes[1].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_misspec_ablation.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fp:
        json.dump(results, fp, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(results, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
