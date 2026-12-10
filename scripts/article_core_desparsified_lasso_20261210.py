# -*- coding: utf-8 -*-
"""Deterministic data source for the desparsified-lasso inference article.

All numbers and five figures are produced here. The article code block is
generated from this exact file, and results.json is the single source of truth.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Lasso

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "desparsified-lasso-confidence-interval")
os.makedirs(_OUT, exist_ok=True)

SEED = 20261210
ACTIVE = [0, 17, 43, 88, 121, 155, 190, 230]
BETA = np.array([1.0, -0.8, 0.6, -0.5, 0.45, -0.7, 0.55, 0.4])
TARGETS = [0, 17, 43, 121, 7, 61]  # first four active, last two null
Z95 = 1.959963984540054


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, name), dpi=150)
    plt.close(fig)


def design(n, p, load, rng):
    """Correlated columns: three latent factors plus idiosyncratic noise."""
    f = rng.standard_normal((n, 3))
    lam = rng.standard_normal((p, 3)) * load
    x = f @ lam.T + rng.standard_normal((n, p))
    x -= x.mean(axis=0, keepdims=True)
    x /= np.linalg.norm(x, axis=0, keepdims=True)
    return x


def sample(n, p, load, rng):
    x = design(n, p, load, rng)
    beta = np.zeros(p)
    beta[ACTIVE] = BETA
    y = x @ beta + rng.standard_normal(n)
    return x, y


def lasso_fit(x, y, alpha):
    model = Lasso(alpha=alpha, fit_intercept=False, max_iter=4000, tol=1e-4)
    model.fit(x, y)
    return model.coef_


def desparsify(x, y, bh, targets, sigma, node_factor=1.0):
    """Nodewise lasso correction: z_j = x_j - X_-j gamma_hat."""
    n, p = x.shape
    # Columns have unit norm, so max_j |X_j'eps| ~ sigma*sqrt(2 log p).
    # sklearn divides the squared loss by n: alpha = lambda / n.
    alpha = node_factor * sigma * np.sqrt(np.log(p)) / n
    resid = y - x @ bh
    out = {}
    for j in targets:
        others = [k for k in range(p) if k != j]
        gamma = lasso_fit(x[:, others], x[:, j], alpha)
        z = x[:, j] - x[:, others] @ gamma
        denom = float(z @ x[:, j])
        correction = float(z @ resid) / denom
        out[j] = {
            "beta_hat": float(bh[j]),
            "beta_debias": float(bh[j] + correction),
            "se": float(sigma * np.linalg.norm(z) / denom),
            "denom": denom,
        }
    return out


def one_rep(n, p, load, rng):
    x, y = sample(n, p, load, rng)
    alpha = np.sqrt(np.log(p)) / n
    bh = lasso_fit(x, y, alpha)
    sel = np.where(np.abs(bh) > 1e-8)[0]
    nz = max(len(sel), 1)
    # Refit on the selected support before estimating sigma: the lasso
    # residual keeps shrinkage bias and inflates the noise scale.
    if nz < n:
        coef_refit, *_ = np.linalg.lstsq(x[:, sel], y, rcond=None)
        resid_refit = y - x[:, sel] @ coef_refit
        sigma = float(np.sqrt(np.sum(resid_refit ** 2) / max(n - nz, 1)))
    else:
        sigma = float(np.sqrt(np.sum((y - x @ bh) ** 2) / n))
    d = desparsify(x, y, bh, TARGETS, sigma, node_factor=0.25)
    true = dict(zip(ACTIVE, BETA))
    for j in TARGETS:
        b0 = float(true.get(j, 0.0))
        na_lo, na_hi = d[j]["beta_hat"] - Z95 / np.sqrt(n), d[j]["beta_hat"] + Z95 / np.sqrt(n)
        db_lo = d[j]["beta_debias"] - Z95 * d[j]["se"]
        db_hi = d[j]["beta_debias"] + Z95 * d[j]["se"]
        d[j].update({
            "true": b0,
            "naive_lo": float(na_lo), "naive_hi": float(na_hi),
            "de_lo": float(db_lo), "de_hi": float(db_hi),
            "naive_cover": bool(na_lo <= b0 <= na_hi),
            "de_cover": bool(db_lo <= b0 <= db_hi),
            "selected": bool(abs(bh[j]) > 1e-8),
        })
    return d, sigma, nz


def summarize(rows, reps):
    out = {}
    for j in TARGETS:
        r = [d[j] for d in rows]
        b0 = r[0]["true"]
        out[str(j)] = {
            "true": b0,
            "lasso_mean": float(np.mean([v["beta_hat"] for v in r])),
            "debias_mean": float(np.mean([v["beta_debias"] for v in r])),
            "lasso_bias": float(np.mean([v["beta_hat"] - b0 for v in r])),
            "debias_bias": float(np.mean([v["beta_debias"] - b0 for v in r])),
            "naive_coverage": float(np.mean([v["naive_cover"] for v in r])),
            "debias_coverage": float(np.mean([v["de_cover"] for v in r])),
            "naive_width": float(np.mean([v["naive_hi"] - v["naive_lo"] for v in r])),
            "debias_width": float(np.mean([v["de_hi"] - v["de_lo"] for v in r])),
            "selection_rate": float(np.mean([v["selected"] for v in r])),
            "median_denom": float(np.median([v["denom"] for v in r])),
        }
    out["reps"] = reps
    out["joint_naive_coverage"] = float(np.mean([all(d[j]["naive_cover"] for j in TARGETS) for d in rows]))
    out["joint_debias_coverage"] = float(np.mean([all(d[j]["de_cover"] for j in TARGETS) for d in rows]))
    out["joint_debias_bonf_coverage"] = float(np.mean([
        all(d[j]["true"] >= d[j]["beta_debias"] - Z95 * np.sqrt(len(TARGETS)) * d[j]["se"] and
            d[j]["true"] <= d[j]["beta_debias"] + Z95 * np.sqrt(len(TARGETS)) * d[j]["se"]
            for j in TARGETS) for d in rows]))
    return out


def exp1_baseline():
    rng = np.random.default_rng(SEED)
    rows = []
    for _ in range(220):
        d, _, _ = one_rep(180, 250, 0.55, rng)
        rows.append(d)
    res = summarize(rows, 220)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    xs = np.arange(len(TARGETS))
    ax[0].bar(xs - 0.18, [res[str(j)]["naive_coverage"] for j in TARGETS], 0.36, label="朴素 t 区间")
    ax[0].bar(xs + 0.18, [res[str(j)]["debias_coverage"] for j in TARGETS], 0.36, label="去偏区间")
    ax[0].axhline(0.95, color="k", ls="--", lw=1)
    ax[0].set_xticks(xs, [str(j) for j in TARGETS])
    ax[0].set_ylabel("95% 区间覆盖率")
    ax[0].set_ylim(0, 1.02)
    ax[0].set_title("六个目标系数的覆盖率（220 次）")
    ax[0].legend()
    ax[1].bar(xs - 0.18, [res[str(j)]["lasso_bias"] for j in TARGETS], 0.36, label="LASSO 偏差")
    ax[1].bar(xs + 0.18, [res[str(j)]["debias_bias"] for j in TARGETS], 0.36, label="去偏后偏差")
    ax[1].axhline(0, color="k", lw=1)
    ax[1].set_xticks(xs, [str(j) for j in TARGETS])
    ax[1].set_ylabel("估计偏差")
    ax[1].set_title("收缩偏差被纠正了多少")
    ax[1].legend()
    _save(fig, "fig1_coverage_bias.png")
    return res


def exp2_sample_size():
    scan = []
    for n in (120, 180, 300, 500):
        rng = np.random.default_rng(SEED + n)
        rows = [one_rep(n, 250, 0.55, rng)[0] for _ in range(140)]
        r = summarize(rows, 140)
        scan.append({
            "n": n,
            "naive_coverage": float(np.mean([r[str(j)]["naive_coverage"] for j in TARGETS])),
            "debias_coverage": float(np.mean([r[str(j)]["debias_coverage"] for j in TARGETS])),
            "debias_width": float(np.mean([r[str(j)]["debias_width"] for j in TARGETS])),
            "debias_bias_abs": float(np.mean([abs(r[str(j)]["debias_bias"]) for j in TARGETS])),
        })
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    ns = [v["n"] for v in scan]
    ax[0].plot(ns, [v["naive_coverage"] for v in scan], "o-", label="朴素 t 区间")
    ax[0].plot(ns, [v["debias_coverage"] for v in scan], "s-", label="去偏区间")
    ax[0].axhline(0.95, color="k", ls="--", lw=1)
    ax[0].set_xlabel("样本量 n（p=250 固定）")
    ax[0].set_ylabel("平均覆盖率")
    ax[0].legend()
    ax1 = ax[1]
    ax1.plot(ns, [v["debias_width"] for v in scan], "s-", color="tab:blue", label="区间宽度")
    ax1.set_xlabel("样本量 n")
    ax1.set_ylabel("去偏区间平均宽度", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(ns, [v["debias_bias_abs"] for v in scan], "^-", color="tab:red", label="偏差绝对值")
    ax2.set_ylabel("平均偏差绝对值", color="tab:red")
    ax1.set_title("宽度与偏差同时下降")
    _save(fig, "fig2_sample_size_scan.png")
    return {"scan": scan}


def exp3_collinearity():
    scan = []
    for load in (0.0, 0.35, 0.55, 0.85):
        rng = np.random.default_rng(SEED + int(load * 100))
        rows = []
        for _ in range(130):
            d, _, _ = one_rep(180, 250, load, rng)
            rows.append(d)
        r = summarize(rows, 130)
        scan.append({
            "loading": load,
            "naive_coverage": float(np.mean([r[str(j)]["naive_coverage"] for j in TARGETS])),
            "debias_coverage": float(np.mean([r[str(j)]["debias_coverage"] for j in TARGETS])),
            "debias_width": float(np.mean([r[str(j)]["debias_width"] for j in TARGETS])),
            "median_denom": float(np.median([r[str(j)]["median_denom"] for j in TARGETS])),
        })
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    xs = [v["loading"] for v in scan]
    ax[0].plot(xs, [v["naive_coverage"] for v in scan], "o-", label="朴素")
    ax[0].plot(xs, [v["debias_coverage"] for v in scan], "s-", label="去偏")
    ax[0].axhline(0.95, color="k", ls="--", lw=1)
    ax[0].set_xlabel("因子载荷（越大列相关越强）")
    ax[0].set_ylabel("平均覆盖率")
    ax[0].legend()
    ax[1].plot(xs, [v["debias_width"] for v in scan], "s-", label="区间宽度")
    ax[1].set_xlabel("因子载荷")
    ax[1].set_ylabel("去偏区间宽度")
    axb = ax[1].twinx()
    axb.plot(xs, [v["median_denom"] for v in scan], "^--", color="tab:red", label="分母中位数")
    axb.set_ylabel("节点回归分母", color="tab:red")
    ax[1].set_title("共线让区间变宽而不是失效")
    _save(fig, "fig3_collinearity_scan.png")
    return {"scan": scan}


def exp4_distribution():
    rng = np.random.default_rng(SEED + 7)
    est = {j: {"lasso": [], "debias": []} for j in TARGETS}
    for _ in range(260):
        d, _, _ = one_rep(180, 250, 0.55, rng)
        for j in TARGETS:
            est[j]["lasso"].append(d[j]["beta_hat"])
            est[j]["debias"].append(d[j]["beta_debias"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for k, j in enumerate((0, 7)):
        ax[k].hist(est[j]["lasso"], bins=28, alpha=0.65, label="LASSO")
        ax[k].hist(est[j]["debias"], bins=28, alpha=0.65, label="去偏")
        ax[k].axvline(BETA[k], color="k", ls="--", lw=2, label="真值")
        ax[k].set_title(f"目标系数 j={j}，真值 {BETA[k]:.2f}")
        ax[k].set_xlabel("估计值")
        ax[k].legend()
    _save(fig, "fig4_estimate_distribution.png")
    stats = {}
    for j in TARGETS:
        stats[str(j)] = {
            "lasso_sd": float(np.std(est[j]["lasso"])),
            "debias_sd": float(np.std(est[j]["debias"])),
        }
    return {"sd": stats}


def exp5_joint_inference():
    rng = np.random.default_rng(SEED + 11)
    rows = [one_rep(180, 250, 0.55, rng)[0] for _ in range(220)]
    r = summarize(rows, 220)
    vals = [r["joint_naive_coverage"], r["joint_debias_coverage"], r["joint_debias_bonf_coverage"]]
    widths = [float(np.mean([r[str(j)]["naive_width"] for j in TARGETS])),
              float(np.mean([r[str(j)]["debias_width"] for j in TARGETS])),
              float(np.mean([r[str(j)]["debias_width"] * np.sqrt(len(TARGETS)) for j in TARGETS]))]
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    xs = np.arange(3)
    ax.bar(xs - 0.18, vals, 0.36, label="六系数同时覆盖")
    ax.bar(xs + 0.18, widths, 0.36, label="平均区间宽度")
    ax.axhline(0.95, color="k", ls="--", lw=1)
    ax.set_xticks(xs, ["朴素", "去偏", "去偏+Bonferroni"])
    ax.set_title("同时推断：联合覆盖率与宽度代价")
    ax.legend()
    _save(fig, "fig5_joint_coverage.png")
    return {
        "joint_naive_coverage": r["joint_naive_coverage"],
        "joint_debias_coverage": r["joint_debias_coverage"],
        "joint_debias_bonf_coverage": r["joint_debias_bonf_coverage"],
        "mean_widths": widths,
    }


def main():
    results = {
        "baseline": exp1_baseline(),
        "sample_size_scan": exp2_sample_size(),
        "collinearity_scan": exp3_collinearity(),
        "estimate_distribution": exp4_distribution(),
        "joint_inference": exp5_joint_inference(),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
