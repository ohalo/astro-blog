# -*- coding: utf-8 -*-
"""随机傅里叶特征 vs 精确核岭回归：本文所有数字的唯一来源。

固定种子现场生成数据，做 5 组实验；图与 results.json 写到
public/images/random-feature-vs-kernel-ridge-effective-dimension/。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 20261208
D = 10
SIGMA = 0.4
_HERE = os.path.dirname(os.path.abspath(__file__))
_OUT = os.path.join(os.path.dirname(_HERE), "public", "images",
                    "random-feature-vs-kernel-ridge-effective-dimension")
os.makedirs(_OUT, exist_ok=True)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, name), dpi=150)
    plt.close(fig)


def _signal(x):
    return 2.0 * np.sin(x[:, 0] * x[:, 1]) + 0.8 * x[:, 2] ** 2 \
        - 0.6 * x[:, 3] + 0.5 * np.tanh(x[:, 4])


def _sample(n, seed, shift=1.0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, D))
    x[:, 0] *= shift
    x[:, 1] *= shift
    y = _signal(x) + SIGMA * rng.standard_normal(n)
    return x, y


def _kernel(x, z, gamma):
    sq = np.sum(x ** 2, axis=1)[:, None] + np.sum(z ** 2, axis=1)[None, :] \
        - 2.0 * x @ z.T
    return np.exp(-np.maximum(sq, 0.0) / (2.0 * gamma ** 2))


def _fit_kernel(xtr, ytr, xv, yv, xt, gamma, lam):
    ktr = _kernel(xtr, xtr, gamma)
    mu = float(ytr.mean())
    alpha = np.linalg.solve(ktr + lam * np.eye(len(xtr)), ytr - mu)
    val = mu + _kernel(xv, xtr, gamma) @ alpha
    pred = mu + _kernel(xt, xtr, gamma) @ alpha
    return float(np.mean((val - yv) ** 2)), float(np.mean((pred - _signal(xt)) ** 2)), \
        float(np.trace(ktr @ np.linalg.inv(ktr + lam * np.eye(len(xtr)))))


def _rff_features(x, w, b, dfeat):
    return np.sqrt(2.0 / dfeat) * np.cos(x @ w.T + b)


def _fit_rff(xtr, ytr, xv, yv, xt, gamma, lam, dfeat, w, b):
    ztr = _rff_features(xtr, w, b, dfeat)
    zv = _rff_features(xv, w, b, dfeat)
    zt = _rff_features(xt, w, b, dfeat)
    ztr_c = ztr - ztr.mean(axis=0)
    mu = float(ytr.mean())
    coef = np.linalg.solve(ztr_c.T @ ztr_c + lam * np.eye(dfeat),
                           ztr_c.T @ (ytr - mu))
    val = mu + (zv - ztr.mean(axis=0)) @ coef
    pred = mu + (zt - ztr.mean(axis=0)) @ coef
    return float(np.mean((val - yv) ** 2)), float(np.mean((pred - _signal(xt)) ** 2))


def _tune_lam(val_fn, lams):
    errs = [val_fn(lam)[0] for lam in lams]
    return lams[int(np.argmin(errs))], errs


LAMS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]


def _tune_kernel(*args):
    lam, _ = _tune_lam(lambda l: _fit_kernel(*args, l), LAMS)
    return (lam,) + _fit_kernel(*args, lam)


def _tune_rff(*args):
    lam, _ = _tune_lam(lambda l: _fit_rff(*args, l), LAMS)
    return (lam,) + _fit_rff(*args, lam)


def exp1():
    """特征数 D 扫描：RFF 何时追上精确核矩阵。"""
    ntr, nval, nte, reps = 400, 300, 800, 24
    ds = [10, 20, 50, 100, 200, 400, 800, 1600, 3200]
    xtr, ytr = _sample(ntr, SEED)
    xv, yv = _sample(nval, SEED + 1)
    xt, _ = _sample(nte, SEED + 2)
    d2 = np.sum((xtr[:, None, :] - xtr[None, :, :]) ** 2, axis=-1)
    gamma = float(np.sqrt(np.median(d2[np.triu_indices(ntr, 1)])))
    kern_best, kern_val, kern_te, kern_df = _tune_kernel(xtr, ytr, xv, yv, xt, gamma)
    rows = []
    for dfeat in ds:
        tes, best_lams = [], []
        for r in range(reps):
            rng = np.random.default_rng(SEED + 10000 * r + dfeat)
            w = rng.standard_normal((dfeat, D)) / gamma
            b = rng.uniform(0, 2 * np.pi, dfeat)
            lam, _ = _tune_lam(
                lambda l: _fit_rff(xtr, ytr, xv, yv, xt, gamma, l, dfeat, w, b), LAMS)
            _, te = _fit_rff(xtr, ytr, xv, yv, xt, gamma, lam, dfeat, w, b)
            tes.append(te)
            best_lams.append(lam)
        rows.append(dict(D=dfeat, mse=float(np.mean(tes)),
                         mse_sd=float(np.std(tes, ddof=1)),
                         median_lam=float(np.median(best_lams))))
    cross = next((r["D"] for r in rows if r["mse"] <= 1.05 * kern_te), None)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.errorbar([r["D"] for r in rows], [r["mse"] for r in rows],
                yerr=[r["mse_sd"] for r in rows], fmt="o-", color="#1f4e79",
                label="随机特征（每点 24 次抽样）")
    ax.axhline(kern_te, color="#c0392b", ls="--", label=f"精确核岭 MSE={kern_te:.4f}")
    ax2 = ax.twinx()
    ax2.axhline(kern_df, color="#555555", ls=":", label="核矩阵有效自由度")
    ax2.set_ylabel("有效自由度")
    ax.set(xscale="log", xlabel="随机特征数 D", ylabel="测试 MSE（对真函数）")
    ax.legend(loc="upper right", fontsize=9)
    ax2.legend(loc="lower right", fontsize=9)
    ax.set_title("特征数过小时 RFF 明显落后，追上所需的 D 远大于有效自由度")
    _save(fig, "fig01_feature_count_mse.png")
    return dict(gamma=gamma, kernel_lam=kern_best, kernel_mse=kern_te,
                kernel_val_mse=kern_val, kernel_eff_df=kern_df,
                crossover_D=cross, rows=rows)


def exp2():
    """正则化强度：同一批数据，RFF 与核矩阵最优 λ 不是同一个。"""
    ntr, nval, nte = 400, 300, 800
    xtr, ytr = _sample(ntr, SEED)
    xv, yv = _sample(nval, SEED + 1)
    xt, _ = _sample(nte, SEED + 2)
    d2 = np.sum((xtr[:, None, :] - xtr[None, :, :]) ** 2, axis=-1)
    gamma = float(np.sqrt(np.median(d2[np.triu_indices(ntr, 1)])))
    rng = np.random.default_rng(SEED + 777)
    lams = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    rows = []
    for dfeat in [100, 1000]:
        w = rng.standard_normal((dfeat, D)) / gamma
        b = rng.uniform(0, 2 * np.pi, dfeat)
        kvals = [v[0] for v in (_fit_kernel(xtr, ytr, xv, yv, xt, gamma, l) for l in lams)]
        rvals = [v[0] for v in (_fit_rff(xtr, ytr, xv, yv, xt, gamma, l, dfeat, w, b) for l in lams)]
        rows.append(dict(D=dfeat, kernel_best_lam=lams[int(np.argmin(kvals))],
                         rff_best_lam=lams[int(np.argmin(rvals))],
                         kernel_val=kvals, rff_val=rvals))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, row in zip(axes, rows):
        ax.semilogx(lams, row["kernel_val"], "o-", color="#c0392b", label="精确核")
        ax.semilogx(lams, row["rff_val"], "s-", color="#1f4e79", label=f"RFF D={row['D']}")
        ax.set(xlabel="正则化 λ", title=f"D={row['D']}：验证 MSE")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("验证 MSE")
    _save(fig, "fig02_lambda_mismatch.png")
    return dict(rows=rows)


def exp3():
    """核矩阵近似误差与测试 MSE 缺口的相关性。"""
    ntr, nval, nte = 400, 300, 800
    xtr, ytr = _sample(ntr, SEED)
    xv, yv = _sample(nval, SEED + 1)
    xt, _ = _sample(nte, SEED + 2)
    d2 = np.sum((xtr[:, None, :] - xtr[None, :, :]) ** 2, axis=-1)
    gamma = float(np.sqrt(np.median(d2[np.triu_indices(ntr, 1)])))
    ktr = _kernel(xtr, xtr, gamma)
    kern_lam, _, kern_te, _ = _tune_kernel(xtr, ytr, xv, yv, xt, gamma)
    rows = []
    for dfeat in [50, 100, 200, 400, 800, 1600, 3200]:
        errs, gaps = [], []
        for r in range(30):
            rng = np.random.default_rng(SEED + 30000 * r + dfeat)
            w = rng.standard_normal((dfeat, D)) / gamma
            b = rng.uniform(0, 2 * np.pi, dfeat)
            z = _rff_features(xtr, w, b, dfeat)
            errs.append(np.linalg.norm(z @ z.T - ktr) / np.linalg.norm(ktr))
            lam, _ = _tune_lam(
                lambda l: _fit_rff(xtr, ytr, xv, yv, xt, gamma, l, dfeat, w, b), LAMS)
            _, te = _fit_rff(xtr, ytr, xv, yv, xt, gamma, lam, dfeat, w, b)
            gaps.append(te - kern_te)
        rows.append(dict(D=dfeat, rel_frobenius=float(np.mean(errs)),
                         mse_gap=float(np.mean(gaps))))
    corr = float(np.corrcoef([np.log(r["rel_frobenius"]) for r in rows],
                             [r["mse_gap"] for r in rows])[0, 1])
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.semilogx([r["D"] for r in rows], [r["rel_frobenius"] for r in rows],
                "o-", color="#1f4e79", label="核矩阵相对 Frobenius 误差")
    ax2 = ax.twinx()
    ax2.semilogx([r["D"] for r in rows], [r["mse_gap"] for r in rows],
                 "s--", color="#c0392b", label="测试 MSE 缺口")
    ax.set(xlabel="随机特征数 D", ylabel="相对矩阵误差")
    ax2.set_ylabel("MSE 缺口")
    ax.legend(loc="upper left", fontsize=9)
    ax2.legend(loc="lower left", fontsize=9)
    ax.set_title("矩阵近似误差下降，但误差与泛化缺口并非同一件事")
    _save(fig, "fig03_kernel_approximation_error.png")
    return dict(corr_logerror_msegap=corr, rows=rows)


def exp4():
    """样本量扫描：固定 D=500，n 增大时 RFF 与精确核的差距。"""
    rows = []
    for ntr in [100, 200, 400, 800, 1200]:
        xtr, ytr = _sample(ntr, SEED)
        xv, yv = _sample(300, SEED + 1)
        xt, _ = _sample(800, SEED + 2)
        d2 = np.sum((xtr[:, None, :] - xtr[None, :, :]) ** 2, axis=-1)
        gamma = float(np.sqrt(np.median(d2[np.triu_indices(ntr, 1)])))
        kl, _, kte, kdf = _tune_kernel(xtr, ytr, xv, yv, xt, gamma)
        tes = []
        for r in range(20):
            rng = np.random.default_rng(SEED + 40000 * r + ntr)
            w = rng.standard_normal((500, D)) / gamma
            b = rng.uniform(0, 2 * np.pi, 500)
            lam, _ = _tune_lam(
                lambda l: _fit_rff(xtr, ytr, xv, yv, xt, gamma, l, 500, w, b), LAMS)
            _, te = _fit_rff(xtr, ytr, xv, yv, xt, gamma, lam, 500, w, b)
            tes.append(te)
        rows.append(dict(n=ntr, kernel_mse=kte, kernel_eff_df=kdf,
                         rff_mse=float(np.mean(tes)),
                         gap=float(np.mean(tes) - kte)))
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot([r["n"] for r in rows], [r["kernel_mse"] for r in rows],
            "o-", color="#c0392b", label="精确核岭")
    ax.plot([r["n"] for r in rows], [r["rff_mse"] for r in rows],
            "s-", color="#1f4e79", label="RFF D=500")
    ax2 = ax.twinx()
    ax2.plot([r["n"] for r in rows], [r["kernel_eff_df"] for r in rows],
             ":", color="#555555", label="有效自由度")
    ax.set(xlabel="训练样本量 n", ylabel="测试 MSE")
    ax2.set_ylabel("有效自由度")
    ax.legend(loc="upper right", fontsize=9)
    ax2.legend(loc="lower right", fontsize=9)
    ax.set_title("固定特征预算时，样本量越大近似缺口由谁主导")
    _save(fig, "fig04_sample_size_scaling.png")
    return dict(rows=rows)


def exp5():
    """协变量漂移：RFF 对未见过的方向是否比精确核更脆弱。"""
    ntr, nval, nte, reps = 400, 300, 800, 40
    xtr, ytr = _sample(ntr, SEED)
    xv, yv = _sample(nval, SEED + 1)
    d2 = np.sum((xtr[:, None, :] - xtr[None, :, :]) ** 2, axis=-1)
    gamma = float(np.sqrt(np.median(d2[np.triu_indices(ntr, 1)])))
    xt, _ = _sample(nte, SEED + 2, shift=1.6)
    ztr = (xtr - xtr.mean(axis=0)) / xtr.std(axis=0)
    zv = (xv - xtr.mean(axis=0)) / xtr.std(axis=0)
    zt = (xt - xtr.mean(axis=0)) / xtr.std(axis=0)
    lin = np.linalg.solve(ztr.T @ ztr + 1e-3 * np.eye(D), ztr.T @ (ytr - ytr.mean()))
    lin_mse = float(np.mean((ytr.mean() + zt @ lin - _signal(xt)) ** 2))
    kern_lam, _, kern_mse, _ = _tune_kernel(xtr, ytr, xv, yv, xt, gamma)
    rff_mses = []
    for r in range(reps):
        rng = np.random.default_rng(SEED + 50000 * r)
        w = rng.standard_normal((800, D)) / gamma
        b = rng.uniform(0, 2 * np.pi, 800)
        lam, _ = _tune_lam(
            lambda l: _fit_rff(xtr, ytr, xv, yv, xt, gamma, l, 800, w, b), LAMS)
        _, te = _fit_rff(xtr, ytr, xv, yv, xt, gamma, lam, 800, w, b)
        rff_mses.append(te)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    names = ["线性岭", "RFF D=800", "精确核岭"]
    vals = [lin_mse, float(np.mean(rff_mses)), kern_mse]
    errs = [0.0, float(np.std(rff_mses, ddof=1)), 0.0]
    ax.bar(names, vals, yerr=errs, color=["#999999", "#1f4e79", "#c0392b"], alpha=0.85)
    ax.set(ylabel="漂移测试 MSE", title="协变量方差放大 1.6 倍：三种方法的外推表现")
    _save(fig, "fig05_covariate_shift.png")
    return dict(linear_mse=lin_mse, rff_mse_mean=float(np.mean(rff_mses)),
                rff_mse_sd=float(np.std(rff_mses, ddof=1)),
                rff_mse_worst=float(np.max(rff_mses)), kernel_mse=kern_mse,
                kernel_lam=kern_lam, reps=reps)


def main():
    results = {
        "exp1": exp1(), "exp2": exp2(), "exp3": exp3(),
        "exp4": exp4(), "exp5": exp5(),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
