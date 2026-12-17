#!/usr/bin/env python3
"""Mutual-information factor screening: KSG estimator, permutation test,
mRMR redundancy control and out-of-sample selection comparison."""
import json
import os

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import digamma

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 20261217
N_TRAIN, N_TEST = 1500, 1200
NPERM = 24
KNN = 5
NAMES = ["F0 linear", "F1 square", "F2 abs", "F3 sine", "F4 redundant",
         "F5 noise", "F6 binary", "F7 noise", "F8 cubic-noise", "F9 noise"]
IMG = "public/images/mutual-information-factor-screening"


def mi_ksg(x, y, k=KNN):
    """Kraskov-Stogbauer-Grassberger first estimator (z-scored axes, max norm)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    x = (x - x.mean()) / (x.std() + 1e-12)
    y = (y - y.mean()) / (y.std() + 1e-12)
    pts = np.column_stack([x, y])
    tree = cKDTree(pts)
    dist, _ = tree.query(pts, k=k + 1)
    rad = np.maximum(dist[:, k], 1e-10)
    sx, sy = np.sort(x), np.sort(y)
    nx = np.searchsorted(sx, x + rad, "right") - np.searchsorted(sx, x - rad, "left") - 1
    ny = np.searchsorted(sy, y + rad, "right") - np.searchsorted(sy, y - rad, "left") - 1
    return float(digamma(n) + digamma(k) - np.mean(digamma(nx + 1) + digamma(ny + 1)))


def make_data(rng, n):
    z = rng.normal(size=(n, 10))
    f = np.empty((n, 10))
    f[:, 0] = z[:, 0]
    f[:, 1] = z[:, 1]
    f[:, 2] = z[:, 2]
    f[:, 3] = z[:, 3]
    f[:, 4] = 0.96 * z[:, 0] + 0.28 * rng.normal(size=n)
    f[:, 5] = z[:, 5]
    f[:, 6] = (z[:, 6] > 0.40).astype(float) + 0.01 * rng.normal(size=n)
    f[:, 7] = z[:, 7]
    f[:, 8] = z[:, 8] ** 3
    f[:, 9] = z[:, 9]
    y = (0.38 * z[:, 0] + 0.34 * (z[:, 1] ** 2 - 1.0)
         + 0.38 * (np.abs(z[:, 2]) - 0.798)
         + 0.35 * np.sin(2.0 * z[:, 3]) + 0.25 * (f[:, 6] - 0.3446)
         + 0.65 * rng.normal(size=n))
    return f, y


def basis(f, mu, sd):
    x = (f - mu) / sd
    return np.column_stack([np.ones(len(x)), x, x ** 2, x ** 3])


def ridge_fit(B, y, lam=1.0):
    A = B.T @ B + lam * np.eye(B.shape[1])
    return np.linalg.solve(A, B.T @ y)


def metrics(f_tr, y_tr, f_te, y_te, sel):
    mus = f_tr.mean(axis=0)
    sds = f_tr.std(axis=0) + 1e-12
    Btr = np.hstack([basis(f_tr[:, j], mus[j], sds[j]) for j in sel])
    Bte = np.hstack([basis(f_te[:, j], mus[j], sds[j]) for j in sel])
    beta = ridge_fit(Btr, y_tr)
    pred = Bte @ beta
    r2 = float(1.0 - np.mean((y_te - pred) ** 2) / np.var(y_te))
    ic = float(np.corrcoef(pred, y_te)[0, 1])
    order = np.argsort(pred)
    q = max(1, len(pred) // 5)
    spread = float(y_te[order[-q:]].mean() - y_te[order[:q]].mean())
    return r2, ic, spread


def draw_scatter(f, y, mi, corr):
    pick = [0, 1, 5, 6]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    for ax, j in zip(axes.flat, pick):
        xs = f[:, j]
        ax.scatter(xs[::4], y[::4], s=7, alpha=0.25, color="#4C78A8")
        edges = np.quantile(xs, np.linspace(0, 1, 9))
        ctr, avg = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (xs >= a) & (xs <= b)
            if m.sum() > 5:
                ctr.append(0.5 * (a + b))
                avg.append(y[m].mean())
        ax.plot(ctr, avg, "-o", color="#E45756", lw=2, ms=4)
        ax.set_title(f"{NAMES[j]}  MI={mi[j]:.3f}  r={corr[j]:.3f}", fontsize=10)
        ax.set_xlabel("factor value")
        ax.set_ylabel("forward return y")
    fig.tight_layout()
    fig.savefig(f"{IMG}/fig1_dependence_scatter.png", dpi=130)
    plt.close(fig)


def draw_mi_bars(mi, null_lo, null_hi, corr):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    idx = np.arange(10)
    lower = np.maximum(mi - null_lo, 0)
    upper = np.maximum(null_hi - mi, 0)
    ax.bar(idx - 0.18, mi, width=0.36, color="#4C78A8", label="MI estimate")
    ax.errorbar(idx - 0.18, mi, yerr=[lower, upper], fmt="none", ecolor="#333333", capsize=3)
    ax.bar(idx + 0.18, np.abs(corr), width=0.36, color="#F58518", label="|Pearson r|")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(idx)
    ax.set_xticklabels([n.split()[0] for n in NAMES], rotation=30, ha="right")
    ax.set_ylabel("value")
    ax.set_title("MI with permutation 95% band vs linear correlation")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{IMG}/fig2_mi_vs_pearson.png", dpi=130)
    plt.close(fig)


def draw_null(nulls, observed, baseline):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, j in zip(axes, [1, 5]):
        ax.hist(nulls[j] - baseline, bins=16, color="#9C9C9C", edgecolor="white")
        ax.axvline(observed[j], color="#E45756", lw=2, label="observed MI")
        ax.axvline(np.quantile(nulls[j], 0.95) - baseline, color="#4C78A8", ls="--", label="95% null")
        ax.set_title(NAMES[j])
        ax.set_xlabel("permuted MI")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{IMG}/fig3_permutation_null.png", dpi=130)
    plt.close(fig)


def draw_redundancy(matrix, order_mi, order_mrmr):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6),
                             gridspec_kw={"width_ratios": [1.35, 1]})
    im = axes[0].imshow(matrix, cmap="viridis")
    axes[0].set_xticks(range(10))
    axes[0].set_xticklabels([n.split()[0] for n in NAMES], rotation=60, ha="right", fontsize=8)
    axes[0].set_yticks(range(10))
    axes[0].set_yticklabels([n.split()[0] for n in NAMES], fontsize=8)
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    axes[0].set_title("Pairwise MI matrix")
    axes[1].axis("off")
    axes[1].text(0.0, 0.92, "top-MI order:", fontweight="bold")
    axes[1].text(0.0, 0.82, " -> ".join(NAMES[j].split()[0] for j in order_mi), fontsize=9)
    axes[1].text(0.0, 0.60, "mRMR order:", fontweight="bold")
    axes[1].text(0.0, 0.50, " -> ".join(NAMES[j].split()[0] for j in order_mrmr), fontsize=9)
    axes[1].set_title("Greedy selection")
    fig.tight_layout()
    fig.savefig(f"{IMG}/fig4_redundancy_mrmr.png", dpi=130)
    plt.close(fig)


def draw_oos(ks, methods, r2s, spreads):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    styles = {"MI": "-o", "Pearson": "-s", "mRMR": "-^", "Random": "-d"}
    for name in methods:
        axes[0].plot(ks, r2s[name], styles[name], label=name)
        axes[1].plot(ks, spreads[name], styles[name], label=name)
    axes[0].set_xlabel("number of selected factors")
    axes[0].set_ylabel("out-of-sample R^2")
    axes[0].set_title("Ridge on cubic basis, fixed for all methods")
    axes[1].set_xlabel("number of selected factors")
    axes[1].set_ylabel("top-quintile minus bottom-quintile y")
    axes[1].set_title("Long-short spread by predicted return")
    for ax in axes:
        ax.set_xticks(ks)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{IMG}/fig5_oos_selection.png", dpi=130)
    plt.close(fig)


def main():
    os.makedirs(IMG, exist_ok=True)
    rng = np.random.default_rng(SEED)
    f_tr, y_tr = make_data(rng, N_TRAIN)
    f_te, y_te = make_data(rng, N_TEST)
    mi = np.array([mi_ksg(f_tr[:, j], y_tr) for j in range(10)])
    corr = np.array([np.corrcoef(f_tr[:, j], y_tr)[0, 1] for j in range(10)])
    nulls = []
    for j in range(10):
        nulls.append([mi_ksg(f_tr[:, j], rng.permutation(y_tr)) for _ in range(NPERM)])
    nulls = np.array(nulls)
    # KSG 在有限样本下有显著的负偏，用置换零分布的中位基线做偏差校正后再排序
    baseline = float(np.median(nulls.mean(axis=1)))
    mi_adj = mi - baseline
    null_lo = np.quantile(nulls, 0.025, axis=1) - baseline
    null_hi = np.quantile(nulls, 0.975, axis=1) - baseline
    zscore = (mi - nulls.mean(axis=1)) / (nulls.std(axis=1, ddof=1) + 1e-12)

    pair = np.zeros((10, 10))
    for i in range(10):
        for j in range(i + 1, 10):
            pair[i, j] = pair[j, i] = max(mi_ksg(f_tr[:, i], f_tr[:, j]) - baseline, 0.0)

    order_mi = list(np.argsort(-mi_adj))
    order_corr = list(np.argsort(-np.abs(corr)))
    order_mrmr = []
    candidates = list(range(10))
    while candidates:
        if not order_mrmr:
            scores = mi_adj[candidates]
        else:
            red = np.array([pair[j, order_mrmr].mean() for j in candidates])
            scores = mi_adj[candidates] - red
        best = candidates[int(np.argmax(scores))]
        order_mrmr.append(best)
        candidates.remove(best)
    rng_sel = np.random.default_rng(987)
    order_rand = list(rng_sel.permutation(10))

    ks = [2, 4, 6]
    methods = ["MI", "Pearson", "mRMR", "Random"]
    orders = {"MI": order_mi, "Pearson": order_corr,
              "mRMR": order_mrmr, "Random": order_rand}
    r2s, ic4, spreads = {}, {}, {}
    for name in methods:
        r2s[name] = []
        spreads[name] = []
        for k in ks:
            r2, ic, sp = metrics(f_tr, y_tr, f_te, y_te, orders[name][:k])
            r2s[name].append(round(r2, 6))
            spreads[name].append(round(sp, 6))
            if k == 4:
                ic4[name] = round(ic, 6)

    draw_scatter(f_tr, y_tr, mi_adj, corr)
    draw_mi_bars(mi_adj, null_lo, null_hi, corr)
    draw_null(nulls, mi_adj, baseline)
    draw_redundancy(pair, order_mi, order_mrmr)
    draw_oos(ks, methods, r2s, spreads)

    out = {
        "n_train": N_TRAIN,
        "n_test": N_TEST,
        "n_permutations": NPERM,
        "mi": [round(float(v), 6) for v in mi_adj],
        "pearson": [round(float(v), 6) for v in corr],
        "null_95": [round(float(v), 6) for v in null_hi],
        "perm_z": [round(float(v), 3) for v in zscore],
        "mi_pair_F0_F4": round(float(pair[0, 4]), 6),
        "order_mi": [NAMES[j] for j in order_mi],
        "order_mrmr": [NAMES[j] for j in order_mrmr],
        "ks": ks,
        "oos_r2": r2s,
        "oos_ic_k4": ic4,
        "oos_spread": spreads,
    }
    with open(f"{IMG}/results.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
