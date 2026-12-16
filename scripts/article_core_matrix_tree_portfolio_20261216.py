# -*- coding: utf-8 -*-
"""Matrix-tree theorem portfolio: spanning-tree degree weights from a correlation graph.

All randomness is seeded so that an exec replay reproduces results.json byte-for-byte.
"""
import json
import os

import numpy as np
from scipy.linalg import pinv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "public", "images", "matrix-tree-portfolio")
os.makedirs(IMG, exist_ok=True)

SEED = 20261216
N = 12                      # 12 assets, 3 sectors x 4 names
NPER = 4
RHO_IN = 0.60
RHO_OUT = 0.10
RHO_HUB = 0.45
VOL = np.array([0.010] * 4 + [0.013] * 4 + [0.018] * 4)
N_OOS = 504                 # 2 years of daily out-of-sample returns


def sector_corr(hub=0):
    """Block correlation with one hub asset linked to everyone; hub index sets the graph."""
    C = np.full((N, N), RHO_OUT)
    np.fill_diagonal(C, 1.0)
    for s in range(3):
        idx = np.arange(s * NPER, (s + 1) * NPER)
        for i in idx:
            for j in idx:
                if i != j:
                    C[i, j] = RHO_IN
    for j in range(N):
        if j != hub:
            C[hub, j] = C[j, hub] = RHO_HUB
    return C


def graph_laplacian(C):
    """Weighted adjacency A_ij=|corr|^2 (fully connected), then Laplacian L=D-A."""
    A = np.abs(C) ** 2
    np.fill_diagonal(A, 0.0)
    deg = A.sum(axis=1)
    L = np.diag(deg) - A
    return A, L


def spanning_tree_weights(C):
    """Return edge inclusion probabilities and node degree weights.

    Kirchhoff: prob edge (i,j) in a uniformly weighted spanning tree = A_ij * R_ij,
    where R_ij = L+_ii + L+_jj - 2 L+_ij is the effective resistance. Sum of all
    edge probabilities equals N-1 (a tree has N-1 edges).
    """
    A, L = graph_laplacian(C)
    Lp = pinv(L)
    d = np.diag(Lp)
    R = d[:, None] + d[None, :] - 2.0 * Lp
    P = A * R
    P = 0.5 * (P + P.T)
    node_deg = P.sum(axis=1)
    w = node_deg / node_deg.sum()
    return A, L, Lp, R, P, w


def minvar_long_only(Sigma, iters=4000, step=0.05):
    """Long-only minimum-variance weights by projected gradient descent (deterministic)."""
    n = Sigma.shape[0]
    w = np.ones(n) / n
    for _ in range(iters):
        g = 2.0 * Sigma @ w
        w = w - step * g
        # Euclidean projection onto the simplex
        u = np.sort(w)[::-1]
        css = np.cumsum(u) - 1.0
        k = np.arange(1, n + 1)
        rho = np.max(np.where(u > css / k, k - 1, 0))
        theta = css[rho] / (rho + 1.0)
        w = np.maximum(w - theta, 0.0)
    return w / w.sum()


def sim_returns(C, vol, n, rng):
    D = np.diag(vol)
    Sigma = D @ C @ D
    # eigen-clipped factor keeps sampling valid even for near-singular sweep cases
    evals, evecs = np.linalg.eigh(Sigma)
    evals = np.clip(evals, 1e-10, None)
    Lc = evecs @ np.diag(np.sqrt(evals))
    return rng.standard_normal((n, N)) @ Lc.T, Sigma


def main():
    res = {}
    rng = np.random.default_rng(SEED)

    C_true = sector_corr()
    D = np.diag(VOL)
    Sigma_true = D @ C_true @ D

    # --- Experiment 1: matrix-tree theorem verification ---
    A, L, Lp, R, P, w_tree = spanning_tree_weights(C_true)
    logcof = []
    for i in range(N):
        idx = [j for j in range(N) if j != i]
        sign, ld = np.linalg.slogdet(L[np.ix_(idx, idx)])
        logcof.append(ld)
    logcof = np.array(logcof)
    edge_sum = P[np.triu_indices(N, 1)].sum()
    res["mt_logdet_cofactor_spread"] = float(logcof.max() - logcof.min())
    res["mt_log10_spanning_trees"] = float(logcof.mean() / np.log(10.0))
    res["mt_edge_prob_sum"] = float(edge_sum)
    res["mt_tree_edge_count"] = float(N - 1)

    # --- Experiment 2: weight comparison (correct graph) ---
    w_eq = np.ones(N) / N
    w_mv = minvar_long_only(Sigma_true)
    res["ess_equal"] = float(1.0 / np.sum(w_eq ** 2))
    res["ess_minvar"] = float(1.0 / np.sum(w_mv ** 2))
    res["ess_tree"] = float(1.0 / np.sum(w_tree ** 2))
    res["tree_w_max"] = float(w_tree.max())
    res["minvar_w_max"] = float(w_mv.max())

    # --- Experiment 3: out-of-sample risk, correct vs mis-specified graph ---
    Rets, _ = sim_returns(C_true, VOL, N_OOS, rng)
    ann = np.sqrt(252.0)
    ret_eq = Rets @ w_eq
    ret_mv = Rets @ w_mv

    # A stale graph: hub moved to asset 8 (the highest-vol name) with an older
    # sector partition (swap two members across sectors). Topology mis-specified.
    C_wrong = sector_corr(hub=8)
    C_wrong[1, 8] = C_wrong[8, 1] = RHO_IN
    C_wrong[1, 4] = C_wrong[4, 1] = RHO_OUT
    _, _, _, _, _, w_tree_wrong = spanning_tree_weights(C_wrong)
    ret_tw = Rets @ w_tree
    ret_tw_wrong = Rets @ w_tree_wrong

    vol_eq = float(ret_eq.std() * ann)
    vol_mv = float(ret_mv.std() * ann)
    vol_tw = float(ret_tw.std() * ann)
    vol_tw_wrong = float(ret_tw_wrong.std() * ann)
    res["oos_vol_equal"] = vol_eq
    res["oos_vol_minvar"] = vol_mv
    res["oos_vol_tree_correct"] = vol_tw
    res["oos_vol_tree_wrong"] = vol_tw_wrong
    res["tree_over_minvar_correct"] = vol_tw / vol_mv
    res["tree_over_minvar_wrong"] = vol_tw_wrong / vol_mv

    cum_eq = np.cumsum(ret_eq)
    cum_mv = np.cumsum(ret_mv)
    cum_tw = np.cumsum(ret_tw)
    cum_tw_wrong = np.cumsum(ret_tw_wrong)
    res["oos_cum_tree_correct"] = float(cum_tw[-1])
    res["oos_cum_tree_wrong"] = float(cum_tw_wrong[-1])

    # --- Experiment 4: effective-resistance spread by sector ---
    sect = np.arange(N) // NPER
    r_in, r_out = [], []
    for i in range(N):
        for j in range(i + 1, N):
            (r_in if sect[i] == sect[j] else r_out).append(R[i, j])
    res["resistance_within_sector"] = float(np.mean(r_in))
    res["resistance_cross_sector"] = float(np.mean(r_out))

    # ---------- Figures ----------
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

    # fig1: correlation matrix and weighted graph adjacency
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    im0 = ax[0].imshow(C_true, cmap="coolwarm", vmin=-1, vmax=1)
    ax[0].set_title("True sector correlation matrix")
    fig.colorbar(im0, ax=ax[0], fraction=0.046)
    im1 = ax[1].imshow(A, cmap="viridis")
    ax[1].set_title("Weighted adjacency A_ij = |corr|^2")
    fig.colorbar(im1, ax=ax[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig1_correlation_graph.png"), dpi=130)
    plt.close(fig)

    # fig2: matrix-tree theorem verification
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    ax[0].plot(range(N), logcof, "o-", color="#2980b9")
    ax[0].axhline(logcof.mean(), color="grey", ls="--")
    ax[0].set_title("log-det of principal cofactors (all equal)")
    ax[0].set_xlabel("deleted row/column index")
    ax[0].set_ylabel("log determinant")
    ax[1].bar(["edge prob sum", "tree edges N-1"], [edge_sum, N - 1], color=["#27ae60", "#8e44ad"])
    ax[1].set_title("Kirchhoff edge-probability identity")
    ax[1].set_ylabel("count")
    for i, v in enumerate([edge_sum, N - 1]):
        ax[1].text(i, v, "%.6f" % v, ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig2_matrix_tree_check.png"), dpi=130)
    plt.close(fig)

    # fig3: three weight vectors
    fig, ax = plt.subplots(figsize=(10, 4.3))
    x = np.arange(N)
    ax.bar(x - 0.27, w_eq, width=0.26, label="equal weight", color="#7f8c8d")
    ax.bar(x, w_mv, width=0.26, label="min variance", color="#c0392b")
    ax.bar(x + 0.27, w_tree, width=0.26, label="spanning tree", color="#2980b9")
    ax.axhline(1.0 / N, color="black", ls=":", lw=1)
    ax.set_title("Portfolio weights (correct correlation graph)")
    ax.set_xlabel("asset index (sectors: 0-3, 4-7, 8-11)")
    ax.set_ylabel("weight")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig3_weights_compare.png"), dpi=130)
    plt.close(fig)

    # fig4: out-of-sample cumulative PnL
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    t = np.arange(N_OOS)
    ax.plot(t, cum_eq, label="equal vol=%.3f" % vol_eq, color="#7f8c8d")
    ax.plot(t, cum_mv, label="minvar vol=%.3f" % vol_mv, color="#c0392b")
    ax.plot(t, cum_tw, label="tree(correct) vol=%.3f" % vol_tw, color="#2980b9")
    ax.plot(t, cum_tw_wrong, label="tree(wrong graph) vol=%.3f" % vol_tw_wrong, color="#f39c12", ls="--")
    ax.set_title("Out-of-sample cumulative log PnL (2 years)")
    ax.set_xlabel("trading day")
    ax.set_ylabel("cumulative log return")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig4_oos_pnl.png"), dpi=130)
    plt.close(fig)

    # fig5: rho_in sweep -> ESS and risk ratio
    grid = np.linspace(0.10, 0.85, 16)
    ess_tree_curve, ess_mv_curve, ratio_curve = [], [], []
    for ri in grid:
        Ct = sector_corr(hub=0)
        np.fill_diagonal(Ct, 1.0)
        for s in range(3):
            idx = np.arange(s * NPER, (s + 1) * NPER)
            for i in idx:
                for j in idx:
                    if i != j:
                        Ct[i, j] = ri
        St = D @ Ct @ D
        # shrink correlation to keep SPD across the whole rho_in sweep
        Ct_spd = 0.98 * Ct + 0.02 * np.eye(N)
        St_spd = D @ Ct_spd @ D
        _, _, _, _, _, wt = spanning_tree_weights(Ct)
        mvt = minvar_long_only(St_spd, iters=1500)
        ess_tree_curve.append(1.0 / np.sum(wt ** 2))
        ess_mv_curve.append(1.0 / np.sum(mvt ** 2))
        Rt, _ = sim_returns(Ct_spd, VOL, N_OOS, rng)
        vt = Rt @ wt
        vm = Rt @ mvt
        ratio_curve.append(float(vt.std() / vm.std()))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    ax[0].plot(grid, ess_tree_curve, "o-", color="#2980b9", label="spanning tree")
    ax[0].plot(grid, ess_mv_curve, "s-", color="#c0392b", label="min variance")
    ax[0].set_title("Effective number of names vs sector correlation")
    ax[0].set_xlabel("rho_in")
    ax[0].set_ylabel("ESS = 1/sum(w^2)")
    ax[0].legend(fontsize=8)
    ax[1].plot(grid, ratio_curve, "d-", color="#8e44ad")
    ax[1].axhline(1.0, color="grey", ls="--")
    ax[1].set_title("Tree OOS vol / MinVar OOS vol")
    ax[1].set_xlabel("rho_in")
    ax[1].set_ylabel("vol ratio")
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig5_rho_sweep.png"), dpi=130)
    plt.close(fig)

    with open(os.path.join(IMG, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(res, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
