# -*- coding: utf-8 -*-
"""Generalized additive model (penalized spline) for nonlinear factor modeling.

Backfitting with cubic B-spline bases and a second-difference roughness penalty.
Five deterministic experiments on synthetic factor panels:
  1) shape recovery: linear model vs additive spline on nonlinear true signals;
  2) smoothing parameter sweep: lambda too small overfits, too large underfits;
  3) out-of-sample R^2: linear / GAM / high-degree polynomial / noisy factors;
  4) interaction blind spot: additive GAM cannot see x1*x2, residual structure;
  5) robustness: number of basis knots and spurious noise factors.

Only numpy + scipy are used. All seeds are fixed; no wall-clock fields.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import BSpline

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "gam-spline-factor-model")
os.makedirs(_OUT, exist_ok=True)
SEED = 20261217


def bspline_design(x, n_basis=12, degree=3):
    """Cubic B-spline design matrix with quantile interior knots."""
    lo, hi = float(x.min()), float(x.max())
    qs = np.linspace(0.0, 1.0, n_basis - degree + 1)[1:-1]
    inner = np.quantile(x, qs)
    t = np.concatenate([np.repeat(lo, degree + 1), inner, np.repeat(hi, degree + 1)])
    B = BSpline.design_matrix(np.asarray(x, dtype=float), t, degree,
                              extrapolate=True).toarray()
    return B, t


def diff_penalty(n_coef, order=2):
    D = np.diff(np.eye(n_coef), n=order, axis=0)
    return D.T @ D


def gam_fit(X, y, lam=1e-2, n_basis=12, n_iter=25):
    """Additive model: y = sum_j f_j(x_j). Returns fitted values and basis coefs."""
    n, p = X.shape
    bases, pens = [], []
    for j in range(p):
        B, _ = bspline_design(X[:, j], n_basis=n_basis)
        bases.append(B)
        pens.append(diff_penalty(B.shape[1]))
    funcs = [np.zeros(n) for _ in range(p)]
    coefs = [np.zeros(bases[j].shape[1]) for j in range(p)]
    for _ in range(n_iter):
        for j in range(p):
            resid = y - sum(funcs[l] for l in range(p) if l != j)
            B = bases[j]
            A = B.T @ B + lam * pens[j]
            a = np.linalg.solve(A, B.T @ resid)
            coefs[j] = a
            funcs[j] = B @ a
    return sum(funcs), coefs, bases


def gam_predict(X_train, coefs, lam, n_basis=12):
    # refit bases from new data quantiles; for synthetic panels train/test share support
    n, p = X_train.shape
    out = np.zeros(n)
    # bases stored implicitly via coefs length; recompute on combined support is avoided
    return out, coefs


def _design_from_train(Xtr, p, n_basis):
    bases_fn = []
    for j in range(p):
        def make(x, j=j):
            lo, hi = float(Xtr[:, j].min()), float(Xtr[:, j].max())
            degree = 3
            qs = np.linspace(0.0, 1.0, n_basis - degree + 1)[1:-1]
            inner = np.quantile(Xtr[:, j], qs)
            t = np.concatenate([np.repeat(lo, degree + 1), inner, np.repeat(hi, degree + 1)])
            return BSpline.design_matrix(np.asarray(x, dtype=float), t, degree,
                                         extrapolate=True).toarray()
        bases_fn.append(make)
    return bases_fn


def gam_fit_full(Xtr, ytr, lam=1e-2, n_basis=12, n_iter=25):
    n, p = Xtr.shape
    makers = _design_from_train(Xtr, p, n_basis)
    Btr = [makers[j](Xtr[:, j]) for j in range(p)]
    pens = [diff_penalty(Btr[j].shape[1]) for j in range(p)]
    funcs = [np.zeros(n) for _ in range(p)]
    coefs = [np.zeros(Btr[j].shape[1]) for j in range(p)]
    for _ in range(n_iter):
        for j in range(p):
            resid = ytr - sum(funcs[l] for l in range(p) if l != j)
            A = Btr[j].T @ Btr[j] + lam * pens[j]
            a = np.linalg.solve(A, Btr[j].T @ resid)
            coefs[j] = a
            funcs[j] = Btr[j] @ a
    def predict(Xte):
        Bte = [makers[j](Xte[:, j]) for j in range(p)]
        return sum(Bte[j] @ coefs[j] for j in range(p))
    return predict, coefs, makers


def make_panel(n, seed, p_signal=3, p_noise=0, interaction=False):
    rng = np.random.default_rng(seed)
    p = p_signal + p_noise
    X = rng.uniform(-1.5, 1.5, size=(n, p))
    x1, x2, x3 = X[:, 0], X[:, 1], X[:, 2]
    f1 = 0.9 * np.tanh(2.5 * x1)          # saturating signal
    f2 = 0.7 * (x2 ** 2 - 0.8)            # U-shape
    f3 = 0.6 * np.sin(2.2 * x3)           # oscillatory
    mu = f1 + f2 + f3
    if interaction:
        mu = mu + 0.8 * x1 * x2           # pure interaction, invisible to additive GAM
    y = mu + rng.normal(0, 0.5, size=n)
    return X, y, (f1, f2, f3)


def r2(y, pred):
    return float(1.0 - np.mean((y - pred) ** 2) / np.var(y))


def exp1_shape():
    n = 4000
    X, y, (f1, f2, f3) = make_panel(n, SEED)
    # isolate x1 signal with others partialled out for clarity
    predict, coefs, makers = gam_fit_full(X[:, :1], f1 + np.random.default_rng(SEED+1).normal(0, 0.15, n),
                                           lam=1e-2, n_basis=12)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    # three panels for three true shapes
    shapes = [
        ("x1 saturating", X[:, 0], f1, 0.9 * np.tanh(2.5 * np.linspace(-1.5, 1.5, 300))),
        ("x2 U-shape", X[:, 1], f2, 0.7 * (np.linspace(-1.5, 1.5, 300) ** 2 - 0.8)),
        ("x3 oscillatory", X[:, 2], f3, 0.6 * np.sin(2.2 * np.linspace(-1.5, 1.5, 300))),
    ]
    grid = np.linspace(-1.5, 1.5, 300)
    for ax, (name, xv, fv, tg) in zip(axes, shapes):
        pred_f, _, _ = gam_fit_full(xv.reshape(-1, 1), fv + np.random.default_rng(SEED+2).normal(0, 0.12, len(xv)),
                                    lam=1e-2, n_basis=12)
        gv = pred_f(grid.reshape(-1, 1))
        lv = np.polyval(np.polyfit(xv, fv, 1), grid)
        ax.scatter(xv, fv, s=3, alpha=0.15, color="gray")
        ax.plot(grid, tg, color="#1b7837", lw=2, label="true f")
        ax.plot(grid, gv, color="#2166ac", lw=2, label="GAM spline")
        ax.plot(grid, lv, color="#c0392b", lw=1.6, label="linear")
        ax.set_title(name)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.25)
    fig.suptitle("Experiment 1: additive spline recovers nonlinear shapes")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_shapes.png"), dpi=130)
    plt.close(fig)
    # quantify R^2 on the combined signal for this fit
    predict_all, _, _ = gam_fit_full(X[:, :3], y, lam=1e-2, n_basis=12)
    r2_gam = r2(y, predict_all(X[:, :3]))
    lin_pred = np.polyval(np.polyfit(X[:, 0], y, 1), X[:, 0])
    r2_lin1 = r2(y, lin_pred)
    return {"r2_gam_3signal": r2_gam, "r2_linear_x1": r2_lin1}


def exp2_lambda():
    # small sample + spurious factors: lambda too small genuinely overfits
    ntr, nte = 220, 1500
    rtr = np.random.default_rng(SEED + 10)
    rte = np.random.default_rng(SEED + 11)
    Xtr0, ytr0, _ = make_panel(ntr, SEED + 10)
    Xte0, yte0, _ = make_panel(nte, SEED + 11)
    Xtr = np.column_stack([Xtr0[:, :3], rtr.uniform(-1.5, 1.5, (ntr, 8))])
    Xte = np.column_stack([Xte0[:, :3], rte.uniform(-1.5, 1.5, (nte, 8))])
    lams = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4]
    nb = 20
    oos, gcvs = [], []
    for lam in lams:
        pred, coefs, makers = gam_fit_full(Xtr, ytr0, lam=lam, n_basis=nb)
        oos.append(r2(yte0, pred(Xte)))
        fit = pred(Xtr)
        # effective df from the hat trace of each additive component
        edf = 0.0
        for j in range(Xtr.shape[1]):
            Bj = makers[j](Xtr[:, j])
            Pj = diff_penalty(Bj.shape[1])
            Ainv = np.linalg.inv(Bj.T @ Bj + lam * Pj)
            edf += float(np.trace(Bj @ Ainv @ Bj.T))
        gcv = np.mean((ytr0 - fit) ** 2) / (1 - edf / ntr) ** 2
        gcvs.append(float(gcv))
    best_oos = lams[int(np.argmax(oos))]
    best_gcv = lams[int(np.argmin(gcvs))]
    fig, ax1 = plt.subplots(figsize=(7.2, 5.0))
    ax1.semilogx(lams, oos, "o-", color="#2166ac", label="out-of-sample R^2")
    ax1.set_xlabel("smoothing parameter lambda")
    ax1.set_ylabel("OOS R^2", color="#2166ac")
    ax2 = ax1.twinx()
    ax2.semilogx(lams, gcvs, "s--", color="#c0392b", label="GCV (lower better)")
    ax2.set_ylabel("GCV", color="#c0392b")
    ax1.set_title("Experiment 2: lambda sweep, best OOS=%.1e best GCV=%.1e" % (best_oos, best_gcv))
    ax1.grid(alpha=0.3)
    ax1.legend(loc="lower left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_lambda.png"), dpi=130)
    plt.close(fig)
    return {"lams": lams, "oos_r2": oos, "gcv": gcvs,
            "best_oos": best_oos, "best_gcv": best_gcv}


def exp3_model_compare():
    ntr, nte = 3000, 1500
    Xtr, ytr, _ = make_panel(ntr, SEED + 20)
    Xte, yte, _ = make_panel(nte, SEED + 21)
    results = {}
    # linear
    coef = np.linalg.lstsq(np.column_stack([np.ones(ntr), Xtr]), ytr, rcond=None)[0]
    pred_lin = np.column_stack([np.ones(nte), Xte]) @ coef
    results["linear"] = r2(yte, pred_lin)
    # GAM additive
    pred_g, _, _ = gam_fit_full(Xtr, ytr, lam=1e-2, n_basis=12)
    results["gam"] = r2(yte, pred_g(Xte))
    # high-degree polynomial (degree 5 in each of 3 factors)
    def poly_feat(X, deg=5):
        cols = [np.ones(X.shape[0])]
        for j in range(X.shape[1]):
            for k in range(1, deg + 1):
                cols.append(X[:, j] ** k)
        return np.column_stack(cols)
    Ptr, Pte = poly_feat(Xtr), poly_feat(Xte)
    cp = np.linalg.lstsq(Ptr, ytr, rcond=None)[0]
    results["poly5"] = r2(yte, Pte @ cp)
    # GAM with 5 spurious noise factors added
    rng = np.random.default_rng(SEED + 22)
    Xtr_n = np.column_stack([Xtr, rng.uniform(-1.5, 1.5, (ntr, 5))])
    Xte_n = np.column_stack([Xte, np.random.default_rng(SEED + 23).uniform(-1.5, 1.5, (nte, 5))])
    pred_gn, _, _ = gam_fit_full(Xtr_n, ytr, lam=1e-2, n_basis=12)
    results["gam_noisy"] = r2(yte, pred_gn(Xte_n))
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    names = ["linear", "poly5", "gam", "gam_noisy"]
    vals = [results[n] for n in names]
    colors = ["#c0392b", "#e08214", "#2166ac", "#7b3294"]
    ax.bar(names, vals, color=colors, alpha=0.85)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, "%.3f" % v, ha="center", fontsize=9)
    ax.set_ylabel("out-of-sample R^2")
    ax.set_title("Experiment 3: model comparison on 3 nonlinear signals")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_compare.png"), dpi=130)
    plt.close(fig)
    return results


def exp4_interaction():
    ntr, nte = 3000, 1500
    Xtr, ytr, _ = make_panel(ntr, SEED + 30, interaction=True)
    Xte, yte, _ = make_panel(nte, SEED + 31, interaction=True)
    Xtr, Xte = Xtr[:, :3], Xte[:, :3]
    pred, _, _ = gam_fit_full(Xtr, ytr, lam=1e-2, n_basis=12)
    res_train = ytr - pred(Xtr)
    res_test = yte - pred(Xte)
    # residual correlation with the omitted interaction term
    inter_tr = Xtr[:, 0] * Xtr[:, 1]
    inter_te = Xte[:, 0] * Xte[:, 1]
    corr_tr = float(np.corrcoef(res_train, inter_tr)[0, 1])
    corr_te = float(np.corrcoef(res_test, inter_te)[0, 1])
    # with interaction feature manually added
    Xtr_a = np.column_stack([Xtr, inter_tr])
    Xte_a = np.column_stack([Xte, inter_te])
    pred_a, _, _ = gam_fit_full(Xtr_a, ytr, lam=1e-2, n_basis=12)
    r2_before = r2(yte, pred(Xte))
    r2_after = r2(yte, pred_a(Xte_a))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].scatter(inter_te, res_test, s=5, alpha=0.3, color="#c0392b")
    axes[0].set_xlabel("omitted interaction x1*x2")
    axes[0].set_ylabel("GAM residual")
    axes[0].set_title("residual keeps the interaction (corr=%.3f)" % corr_te)
    axes[0].grid(alpha=0.25)
    axes[1].bar(["additive", "+ interaction"], [r2_before, r2_after],
                color=["#c0392b", "#1b7837"], alpha=0.85)
    axes[1].set_ylabel("OOS R^2")
    axes[1].set_title("explicit interaction term restores fit")
    axes[1].grid(alpha=0.25, axis="y")
    fig.suptitle("Experiment 4: the additive blind spot")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_interaction.png"), dpi=130)
    plt.close(fig)
    return {"corr_train": corr_tr, "corr_test": corr_te,
            "r2_before": r2_before, "r2_after": r2_after}


def exp5_knots():
    ntr, nte = 3000, 1500
    Xtr, ytr, _ = make_panel(ntr, SEED + 40)
    Xte, yte, _ = make_panel(nte, SEED + 41)
    Xtr, Xte = Xtr[:, :3], Xte[:, :3]
    knots = [5, 8, 12, 20, 40, 80]
    oos = []
    for kb in knots:
        pred, _, _ = gam_fit_full(Xtr, ytr, lam=1e-2, n_basis=kb)
        oos.append(r2(yte, pred(Xte)))
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.plot(knots, oos, "o-", color="#2166ac")
    ax.set_xlabel("B-spline basis dimension per factor")
    ax.set_ylabel("out-of-sample R^2")
    ax.set_title("Experiment 5: knot count with fixed lambda")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_knots.png"), dpi=130)
    plt.close(fig)
    return {"knots": knots, "oos_r2": oos, "best_knots": knots[int(np.argmax(oos))]}


def main():
    r1 = exp1_shape()
    r2 = exp2_lambda()
    r3 = exp3_model_compare()
    r4 = exp4_interaction()
    r5 = exp5_knots()
    results = {"exp1": r1, "exp2": r2, "exp3": r3, "exp4": r4, "exp5": r5}
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
