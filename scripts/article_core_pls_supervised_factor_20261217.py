# -*- coding: utf-8 -*-
"""Partial least squares (PLS1 / NIPALS) for supervised factor dimensionality reduction.

Five deterministic experiments on synthetic factor panels:
  1) direction: PLS weight follows the predictive factor, PCA follows the largest variance;
  2) component count: PLS vs PCA+OLS vs top-correlation OLS out-of-sample R^2 sweep;
  3) nuisance scale: widening a pure-noise factor cripples PCA but not PLS;
  4) collinear twin: a spurious factor correlated with the true one steals PLS weight;
  5) overfitting: small sample / wide panel, in-sample R^2 rises while OOS falls.

Only numpy is used. All seeds are fixed; no wall-clock fields in results.json.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "pls-supervised-factor")
os.makedirs(_OUT, exist_ok=True)
SEED = 20261217


def pls1_fit(X, yc, ncomp):
    """NIPALS PLS1 on centered X (n,p) and centered y (n,)."""
    X = np.asarray(X, dtype=float).copy()
    yc = np.asarray(yc, dtype=float).ravel().copy()
    n, p = X.shape
    W = np.zeros((p, ncomp))
    P = np.zeros((p, ncomp))
    Q = np.zeros(ncomp)
    Xr, yr = X.copy(), yc.copy()
    for h in range(ncomp):
        raw = Xr.T @ yr
        nrm = np.linalg.norm(raw)
        if nrm < 1e-12:
            break
        w = raw / nrm
        t = Xr @ w
        tt = float(t @ t)
        ph = (Xr.T @ t) / tt
        qh = float(yr @ t) / tt
        W[:, h], P[:, h], Q[h] = w, ph, qh
        Xr = Xr - np.outer(t, ph)
        yr = yr - qh * t
    return {"W": W, "P": P, "Q": Q}


def pls1_predict(model, X, ymean, ncomp):
    Xt = np.asarray(X, dtype=float).copy()
    pred = np.full(Xt.shape[0], float(ymean))
    for h in range(ncomp):
        if np.linalg.norm(model["W"][:, h]) < 1e-12:
            continue
        th = Xt @ model["W"][:, h]
        pred += model["Q"][h] * th
        Xt = Xt - np.outer(th, model["P"][:, h])
    return pred


def pca_ols_predict(Xtr, ytr, Xte, k):
    Vt = np.linalg.svd(Xtr, full_matrices=False)[2]
    V = Vt[:k].T
    A = np.column_stack([np.ones(len(Xtr)), Xtr @ V])
    B = np.column_stack([np.ones(len(Xte)), Xte @ V])
    coef = np.linalg.lstsq(A, ytr, rcond=None)[0]
    return B @ coef


def corr_ols_predict(Xtr, ytr, Xte, k):
    yc = ytr - ytr.mean()
    corr = np.abs(Xtr.T @ yc) / (np.linalg.norm(yc) + 1e-12)
    idx = np.argsort(-corr)[:k]
    A = np.column_stack([np.ones(len(Xtr)), Xtr[:, idx]])
    B = np.column_stack([np.ones(len(Xte)), Xte[:, idx]])
    coef = np.linalg.lstsq(A, ytr, rcond=None)[0]
    return B @ coef


def r2(y, pred):
    y = np.asarray(y, dtype=float)
    return 1.0 - float(np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def standardize_fit(Xtr):
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
    sd[sd < 1e-9] = 1.0
    return mu, sd


def apply_std(X, mu, sd):
    return (np.asarray(X, dtype=float) - mu) / sd


def make_panel(n, p, n_true, seed, beta=(2.0, 1.0, 0.7), noise_idx=None,
               noise_scale=1.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    if noise_idx is not None:
        X[:, noise_idx] *= noise_scale
    b = np.zeros(p)
    for j in range(n_true):
        b[j] = beta[j]
    y = X @ b + rng.normal(0.0, 0.8, size=n)
    return X, y


def exp1_direction():
    n, p = 600, 6
    rng = np.random.default_rng(SEED + 1)
    X = rng.normal(size=(n, p))
    X[:, 5] *= 3.0                       # high-variance, zero-signal factor
    beta = np.zeros(p)
    beta[0], beta[1] = 2.0, 0.5
    y = X @ beta + rng.normal(0.0, 0.5, size=n)
    w = pls1_fit(X, y - y.mean(), 1)["W"][:, 0]
    w = w / np.linalg.norm(w)
    pv = np.linalg.svd(X, full_matrices=False)[2][0]
    pv = pv / np.linalg.norm(pv)
    true_dir = np.zeros(p)
    true_dir[0] = 1.0
    cos_pls, cos_pca = float(w @ true_dir), float(pv @ true_dir)
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    idx = np.arange(1, p + 1)
    ax.bar(idx - 0.2, np.abs(w), 0.4, label="PLS weight", color="#c0392b")
    ax.bar(idx + 0.2, np.abs(pv), 0.4, label="PC1 loading", color="#2166ac")
    ax.set_xlabel("factor index")
    ax.set_ylabel("absolute loading")
    ax.set_xticks(idx)
    ax.set_title("PLS follows the predictive factor; PC1 follows variance (F6 = noise)")
    ax.legend()
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_direction.png"), dpi=130)
    plt.close(fig)
    return {"pls_top_factor": int(np.argmax(np.abs(w)) + 1),
            "pca_top_factor": int(np.argmax(np.abs(pv)) + 1),
            "pls_cos_true": cos_pls, "pca_cos_true": cos_pca}


def exp2_components():
    ntr, nte, p = 600, 400, 20
    Xtr, ytr = make_panel(ntr, p, 3, SEED + 10, noise_idx=10, noise_scale=2.5)
    Xte, yte = make_panel(nte, p, 3, SEED + 11, noise_idx=10, noise_scale=2.5)
    mu, sd = standardize_fit(Xtr)
    A, B = apply_std(Xtr, mu, sd), apply_std(Xte, mu, sd)
    yc = ytr - ytr.mean()
    ks = list(range(1, 11))
    pls, pca, cor = [], [], []
    for k in ks:
        m = pls1_fit(A, yc, k)
        pls.append(r2(yte, pls1_predict(m, B, ytr.mean(), k)))
        pca.append(r2(yte, pca_ols_predict(A, ytr, B, k)))
        cor.append(r2(yte, corr_ols_predict(A, ytr, B, k)))
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.plot(ks, pls, "o-", color="#c0392b", label="PLS1")
    ax.plot(ks, pca, "s--", color="#2166ac", label="PCA + OLS")
    ax.plot(ks, cor, "^:", color="#1b7837", label="top-|corr| OLS")
    ax.set_xlabel("number of components")
    ax.set_ylabel("out-of-sample R^2")
    ax.set_title("Experiment 2: components sweep (3 true signals in 20 factors)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_components.png"), dpi=130)
    plt.close(fig)
    return {"components": ks,
            "pls_r2": [float(x) for x in pls],
            "pca_r2": [float(x) for x in pca],
            "corr_r2": [float(x) for x in cor],
            "pls_best_k": int(ks[int(np.argmax(pls))]),
            "pca_best_k": int(ks[int(np.argmax(pca))])}


def exp3_nuisance_scale():
    ntr, nte, p = 500, 400, 8
    scales = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
    pls, pca = [], []
    for s in scales:
        Xtr, ytr = make_panel(ntr, p, 2, SEED + 20, beta=(1.0, 0.8))
        Xte, yte = make_panel(nte, p, 2, SEED + 21, beta=(1.0, 0.8))
        # true factors carry larger intrinsic variance; one nuisance factor's
        # variance is swept upward until PCA's top-2 directions get hijacked.
        for X in (Xtr, Xte):
            X[:, 0] *= 2.0
            X[:, 1] *= 1.5
            X[:, 7] *= s
        m = pls1_fit(Xtr, ytr - ytr.mean(), 2)
        pls.append(r2(yte, pls1_predict(m, Xte, ytr.mean(), 2)))
        pca.append(r2(yte, pca_ols_predict(Xtr, ytr, Xte, 2)))
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.plot(scales, pls, "o-", color="#c0392b", label="PLS1 (2 comps)")
    ax.plot(scales, pca, "s--", color="#2166ac", label="PCA + OLS (2 PCs)")
    ax.set_xlabel("std of a pure-noise nuisance factor")
    ax.set_ylabel("out-of-sample R^2")
    ax.set_title("Experiment 3: a louder noise factor hijacks PCA, not PLS")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_nuisance.png"), dpi=130)
    plt.close(fig)
    return {"noise_scales": scales,
            "pls_r2": [float(x) for x in pls],
            "pca_r2": [float(x) for x in pca],
            "pls_drop": float(pls[0] - pls[-1]),
            "pca_drop": float(pca[0] - pca[-1])}


def make_twin(n, rho, seed):
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n)
    x1 = rho * x0 + np.sqrt(max(0.0, 1.0 - rho ** 2)) * rng.normal(size=n)
    other = rng.normal(size=(n, 4))
    X = np.column_stack([x0, x1, other])
    y = 2.0 * x0 + rng.normal(0.0, 0.7, size=n)
    return X, y


def exp4_collinearity():
    ntr, nte = 300, 400
    rhos = [0.0, 0.5, 0.8, 0.95, 0.99]
    wfrac, pls, ridge, oracle = [], [], [], []
    lam = 10.0
    for rho in rhos:
        Xtr, ytr = make_twin(ntr, rho, SEED + 30)
        Xte, yte = make_twin(nte, rho, SEED + 31)
        mu, sd = standardize_fit(Xtr)
        A, B = apply_std(Xtr, mu, sd), apply_std(Xte, mu, sd)
        yc = ytr - ytr.mean()
        m = pls1_fit(A, yc, 1)
        w = m["W"][:, 0]
        wfrac.append(float(w[0] ** 2 / (w[0] ** 2 + w[1] ** 2 + 1e-15)))
        pls.append(r2(yte, pls1_predict(m, B, ytr.mean(), 1)))
        coef = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ yc)
        ridge.append(r2(yte, B @ coef + ytr.mean()))
        b0 = float((A[:, 0] @ yc) / (A[:, 0] @ A[:, 0]))
        oracle.append(r2(yte, B[:, 0] * b0 + ytr.mean()))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    axes[0].plot(rhos, wfrac, "o-", color="#c0392b")
    axes[0].axhline(1.0, ls="--", lw=1, color="grey")
    axes[0].set_xlabel("corr(true factor, spurious twin)")
    axes[0].set_ylabel("share of PLS weight on true factor")
    axes[0].set_title("collinearity steals PLS weight")
    axes[0].grid(alpha=0.3)
    axes[1].plot(rhos, pls, "o-", color="#c0392b", label="PLS1")
    axes[1].plot(rhos, ridge, "s--", color="#2166ac", label="ridge OLS")
    axes[1].plot(rhos, oracle, "^:", color="#1b7837", label="oracle: true factor only")
    axes[1].set_xlabel("corr(true factor, spurious twin)")
    axes[1].set_ylabel("out-of-sample R^2")
    axes[1].set_title("prediction degrades as twin blends in")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_collinear.png"), dpi=130)
    plt.close(fig)
    return {"rhos": rhos,
            "true_weight_share": [float(x) for x in wfrac],
            "pls_r2": [float(x) for x in pls],
            "ridge_r2": [float(x) for x in ridge],
            "oracle_r2": [float(x) for x in oracle]}


def exp5_overfit():
    ntr, nte, p = 120, 400, 200
    Xtr, ytr = make_panel(ntr, p, 2, SEED + 40, beta=(0.9, 0.6))
    Xte, yte = make_panel(nte, p, 2, SEED + 41, beta=(0.9, 0.6))
    mu, sd = standardize_fit(Xtr)
    A, B = apply_std(Xtr, mu, sd), apply_std(Xte, mu, sd)
    yc = ytr - ytr.mean()
    rng = np.random.default_rng(SEED + 42)
    yno_tr = rng.normal(size=ntr)
    yno_te = rng.normal(size=nte)
    ks = list(range(1, 13))
    ins, oos, oos_noise = [], [], []
    for k in ks:
        m = pls1_fit(A, yc, k)
        ins.append(r2(ytr, pls1_predict(m, A, ytr.mean(), k)))
        oos.append(r2(yte, pls1_predict(m, B, ytr.mean(), k)))
        mn = pls1_fit(A, yno_tr - yno_tr.mean(), k)
        oos_noise.append(r2(yno_te, pls1_predict(mn, B, yno_tr.mean(), k)))
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.plot(ks, ins, "s--", color="#7f8c8d", label="in-sample R^2 (signal)")
    ax.plot(ks, oos, "o-", color="#c0392b", label="OOS R^2 (signal)")
    ax.plot(ks, oos_noise, "^:", color="#2166ac", label="OOS R^2 (pure noise target)")
    ax.axhline(0.0, lw=1, color="black")
    ax.set_xlabel("number of PLS components")
    ax.set_ylabel("R^2")
    ax.set_title("Experiment 5: small sample, wide panel - more components overfit")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_overfit.png"), dpi=130)
    plt.close(fig)
    return {"components": ks,
            "insample_r2": [float(x) for x in ins],
            "oos_r2": [float(x) for x in oos],
            "oos_noise_r2": [float(x) for x in oos_noise],
            "oos_best_k": int(ks[int(np.argmax(oos))])}


def main():
    results = {"exp1": exp1_direction(), "exp2": exp2_components(),
               "exp3": exp3_nuisance_scale(), "exp4": exp4_collinearity(),
               "exp5": exp5_overfit()}
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
