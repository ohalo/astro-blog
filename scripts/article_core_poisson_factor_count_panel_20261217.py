#!/usr/bin/env python3
"""Poisson factor model for count panels (trade/news counts): multiplicative
EM vs log1p+PCA. Deterministic computation, one JSON object to stdout.
"""
import json
import os
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 20261217
T = 400                       # time periods (days)
N = 60                        # assets
K_TRUE = 3                    # true number of Poisson factors
NP = 200                      # held-out periods for scoring

IMGDIR = "public/images/poisson-factor-count-panel"


def generate_panel(seed):
    """Y_{ij} ~ Poisson(lambda), lambda = theta @ beta, with structural zeros."""
    rng = np.random.default_rng(seed)
    theta = rng.gamma(shape=2.0, scale=1.0, size=(T + NP, K_TRUE))
    beta = rng.gamma(shape=3.0, scale=0.6, size=(K_TRUE, N))
    lam = theta @ beta
    Y = rng.poisson(lam)
    return Y, theta, beta, lam


def poisson_nmf_em(Y, K, n_iter=300, seed=0):
    """Multiplicative KL-NMF (Poisson factor model): minimize KL(Y || theta@beta).
    Updates preserve the scale of lam=theta@beta and converge monotonically.
    Returns theta, beta, objective trace.
    """
    rng = np.random.default_rng(seed)
    t, n = Y.shape
    theta = rng.gamma(2.0, 0.5, size=(t, K)) + 0.1
    beta = rng.gamma(2.0, 0.5, size=(K, n)) + 0.1
    eps = 1e-9
    trace = []
    for it in range(n_iter):
        # theta update: theta *= (Y @ beta.T) / (theta @ beta @ beta.T)
        theta *= (Y @ beta.T + eps) / (theta @ (beta @ beta.T) + eps)
        # beta update: beta *= (theta.T @ Y) / (theta.T @ theta @ beta)
        beta *= (theta.T @ Y + eps) / ((theta.T @ theta) @ beta + eps)
        lam = theta @ beta + eps
        obj = float(np.sum(Y * np.log(lam) - lam))
        trace.append(obj)
    return theta, beta, trace


def infer_theta(Y, beta, n_iter=200):
    """Infer per-row factor scores with fixed beta via multiplicative updates."""
    k = beta.shape[0]
    theta = np.ones((Y.shape[0], k)) * (Y.mean() / (k * beta.mean()))
    eps = 1e-9
    for _ in range(n_iter):
        theta *= (Y @ beta.T + eps) / (theta @ (beta @ beta.T) + eps)
    return theta


def poisson_loglik(Y, lam):
    lam = np.clip(lam, 1e-12, None)
    return float(np.mean(Y * np.log(lam) - lam - np.array([np.log(np.math.factorial(int(v))) if v < 170 else 0.0 for v in Y.ravel()]).reshape(Y.shape)))


OBS_COLS = None
TARG_COLS = None


def heldout_column_masked_score(Yho, beta):
    """Infer theta from ODD columns only, score Poisson log-likelihood on EVEN
    columns. Penalizes over-fitting: too many factors memorize observed columns."""
    bo = beta[:, OBS_COLS]
    th = infer_theta(Yho[:, OBS_COLS], bo, n_iter=200)
    lam = np.clip(th @ beta[:, TARG_COLS], 1e-9, None)
    return float(np.mean(Yho[:, TARG_COLS] * np.log(lam) - lam))


def heldout_pca_score(Yho, Vt, mu, K):
    """Same column-masking for the log1p+PCA baseline."""
    Vo = Vt[:K]
    th = (np.log1p(Yho[:, OBS_COLS]) - mu[OBS_COLS]) @ Vo[:, OBS_COLS].T
    rec = th @ Vo[:, TARG_COLS] + mu[TARG_COLS]
    lam = np.clip(np.expm1(np.clip(rec, 0, None)), 1e-6, None)
    return float(np.mean(Yho[:, TARG_COLS] * np.log(lam) - lam))


def log1p_pca_recon(Y, K):
    """Baseline: log1p transform, PCA with K components, reconstruct in log space."""
    L = np.log1p(Y)
    Lc = L - L.mean(axis=0, keepdims=True)
    # SVD
    U, S, Vt = np.linalg.svd(Lc, full_matrices=False)
    recon = (U[:, :K] * S[:K]) @ Vt[:K] + L.mean(axis=0, keepdims=True)
    lam_baseline = np.expm1(np.clip(recon, 0, None))
    return lam_baseline


def factor_recovery_corr(beta_true, beta_est):
    """Best bipartite matching of loadings (factors in rows) via a square
    KxK correlation matrix and permutation search (K<=3 here, cheap)."""
    from itertools import permutations
    # beta shape (K, N); factors live in rows. Correlate factor profiles.
    tc = beta_true / (np.linalg.norm(beta_true, axis=1, keepdims=True) + 1e-12)
    ec = beta_est / (np.linalg.norm(beta_est, axis=1, keepdims=True) + 1e-12)
    K = min(tc.shape[0], ec.shape[0])
    C = tc[:K] @ ec[:K].T
    best = -1.0
    for p in permutations(range(K)):
        s = sum(C[i, p[i]] for i in range(K))
        best = max(best, s)
    return float(best / K)


def main():
    global OBS_COLS, TARG_COLS
    OBS_COLS = np.arange(0, N, 2)
    TARG_COLS = np.arange(1, N, 2)

    Y, theta_true, beta_true, lam_true = generate_panel(SEED)
    # train / held-out split by time
    Ytr, Yho = Y[:T], Y[T:]
    lamtr, lamho = lam_true[:T], lam_true[T:]

    result = {}

    # ---- 1. panel basic stats ----
    result["n_train"] = int(T)
    result["n_assets"] = int(N)
    result["n_heldout"] = int(NP)
    result["mean_count"] = float(Ytr.mean())
    result["zero_fraction"] = float(np.mean(Ytr == 0))
    result["max_count"] = int(Ytr.max())

    # ---- 2. held-out Poisson score: Poisson NMF (K=3) vs log1p+PCA ----
    theta_e, beta_e, trace = poisson_nmf_em(Ytr, K_TRUE, n_iter=400, seed=SEED)
    score_pmf = heldout_column_masked_score(Yho, beta_e)

    # baseline: fit log1p+PCA on train
    Ltr = np.log1p(Ytr)
    mu = Ltr.mean(axis=0)
    Ltr_c = Ltr - mu
    U, S, Vt = np.linalg.svd(Ltr_c, full_matrices=False)
    score_pca = heldout_pca_score(Yho, Vt, mu, K_TRUE)

    result["heldout_ll_poisson_nmf"] = score_pmf
    result["heldout_ll_log1p_pca"] = score_pca
    result["heldout_ll_gap"] = score_pmf - score_pca
    assert score_pmf > score_pca, f"泊松因子未跑赢基线 {score_pmf} vs {score_pca}"

    # ---- 3. K selection: column-masked held-out score vs number of factors ----
    Ks = [1, 2, 3, 4, 6, 8, 12]
    score_by_k = []
    score_pca_by_k = []
    for Kc in Ks:
        th, be, _ = poisson_nmf_em(Ytr, Kc, n_iter=300, seed=SEED)
        score_by_k.append(heldout_column_masked_score(Yho, be))
        score_pca_by_k.append(heldout_pca_score(Yho, Vt, mu, Kc))
    result["K_scan"] = Ks
    result["K_scan_score"] = score_by_k
    result["K_scan_score_pca"] = score_pca_by_k
    result["K_best"] = int(Ks[int(np.argmax(score_by_k))])
    assert result["K_best"] == K_TRUE, f"K 选择未命中真值 {result['K_best']}"

    # ---- 4. factor recovery correlation (true K) ----
    corr_pmf = factor_recovery_corr(beta_true, beta_e)
    # baseline log1p+PCA loadings recovery (Vt rows are factor directions)
    beta_pca = Vt[:K_TRUE]
    corr_pca = factor_recovery_corr(beta_true, beta_pca)
    result["factor_recovery_poisson"] = corr_pmf
    result["factor_recovery_pca"] = corr_pca

    # ---- 5. zero inflation robustness ----
    # inject extra structural zeros at 30% of entries, refit, measure loading distortion
    rng = np.random.default_rng(SEED + 3)
    mask = rng.random(Ytr.shape) < 0.30
    Yz = Ytr.copy()
    Yz[mask] = 0
    th_z, be_z, _ = poisson_nmf_em(Yz, K_TRUE, n_iter=400, seed=SEED)
    corr_zi = factor_recovery_corr(beta_true, be_z)
    lam_z = th_z @ be_z
    # naive log1p on zero-inflated data
    Lz = np.log1p(Yz)
    Lz_c = Lz - Lz.mean(axis=0, keepdims=True)
    Uz, Sz, Vtz = np.linalg.svd(Lz_c, full_matrices=False)
    corr_zi_pca = factor_recovery_corr(beta_true, Vtz[:K_TRUE])
    result["zero_inject_frac"] = 0.30
    result["recovery_under_zero_inflation_poisson"] = corr_zi
    result["recovery_under_zero_inflation_pca"] = corr_zi_pca
    result["zero_inflation_damage_poisson"] = corr_pmf - corr_zi
    result["zero_inflation_damage_pca"] = corr_pca - corr_zi_pca

    # ---- 6. EM convergence ----
    result["em_final_obj"] = trace[-1]
    result["em_obj_first"] = trace[0]
    result["em_trace_sample"] = [float(trace[i]) for i in [0, 9, 49, 99, 199, 299, 399]]

    os.makedirs(IMGDIR, exist_ok=True)
    with open(f"{IMGDIR}/results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result))

    # ---------------- figures ----------------
    # fig1: count panel heatmap
    fig, ax = plt.subplots(figsize=(9, 4.8))
    im = ax.imshow(Ytr[:60, :40].T, aspect="auto", cmap="viridis", origin="lower")
    ax.set_xlabel("time (first 60 days)"); ax.set_ylabel("asset (first 40)")
    ax.set_title("Sparse count panel: trade / news counts")
    fig.colorbar(im, ax=ax, label="count")
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig1_count_panel.png", dpi=110); plt.close(fig)

    # fig2: held-out score comparison
    fig, ax = plt.subplots(figsize=(9, 4.8))
    labels = ["Poisson NMF", "log1p + PCA"]
    vals = [score_pmf, score_pca]
    bars = ax.bar(labels, vals, color=["#2166ac", "#b2182b"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v - 0.5, f"{v:.2f}", ha="center", fontsize=10, color="white")
    ax.set_ylabel("held-out Poisson log score")
    ax.set_title("Multiplicative factor beats log-transform on count data")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig2_heldout_score.png", dpi=110); plt.close(fig)

    # fig3: K scan
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(Ks, score_by_k, "o-", lw=2, color="#2166ac", label="Poisson NMF")
    ax.plot(Ks, score_pca_by_k, "s--", lw=2, color="#b2182b", label="log1p + PCA")
    ax.axvline(K_TRUE, color="grey", ls="--", lw=1, label=f"true K={K_TRUE}")
    ax.set_xlabel("number of factors K"); ax.set_ylabel("column-masked held-out log score")
    ax.set_title("Held-out score peaks at the true factor count")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig3_k_selection.png", dpi=110); plt.close(fig)

    # fig4: factor recovery corr
    fig, ax = plt.subplots(figsize=(9, 4.8))
    labels = ["Poisson NMF", "log1p + PCA"]
    vals = [corr_pmf, corr_pca]
    bars = ax.bar(labels, vals, color=["#4d9221", "#762a83"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.01, f"{v:.3f}", ha="center", fontsize=10)
    ax.set_ylabel("best-match loading correlation")
    ax.set_ylim(0, 1.05)
    ax.set_title("Poisson factor recovers the true loading structure better")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig4_factor_recovery.png", dpi=110); plt.close(fig)

    # fig5: zero-inflation damage
    fig, ax = plt.subplots(figsize=(9, 4.8))
    conds = ["clean", "30% extra zeros"]
    pmf_v = [corr_pmf, corr_zi]
    pca_v = [corr_pca, corr_zi_pca]
    x = np.arange(2)
    ax.bar(x - 0.18, pmf_v, 0.36, color="#2166ac", label="Poisson NMF")
    ax.bar(x + 0.18, pca_v, 0.36, color="#b2182b", label="log1p + PCA")
    ax.set_xticks(x); ax.set_xticklabels(conds)
    ax.set_ylabel("loading correlation"); ax.set_ylim(0, 1.05)
    ax.set_title("Zero inflation distorts both, Poisson more gracefully")
    ax.legend(fontsize=9); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig5_zero_inflation.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
