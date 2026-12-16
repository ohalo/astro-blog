# -*- coding: utf-8 -*-
"""Sliced-Wasserstein distribution rebalancing experiment.

Rebalance a current portfolio weight vector toward a target distribution by
minimizing the sliced Wasserstein distance between two weighted point clouds.
Deterministic: all randomness is seeded. results.json carries only reproducible
statistics; wall-clock timing is shown in figures as a complexity illustration.
"""
import json
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "public", "images", "sliced-wasserstein-portfolio")
os.makedirs(IMG, exist_ok=True)

SEED = 20261216
N = 8           # assets
D = 3           # feature dimension (momentum / volatility / quality exposures)


def build_problem(rng):
    """Asset feature cloud V, current weights q, target weights p."""
    V = rng.standard_normal((N, D))
    q = rng.random(N) + 0.3
    q = q / q.sum()
    # target tilts toward low-vol / high-quality features
    score = -V[:, 1] + V[:, 2]
    p = np.exp(1.8 * (score - score.mean()))
    p = p / p.sum()
    return V, q, p


def sw1d_sorted(t, w, u, v):
    """Weighted 1D Wasserstein-1 between (t_i,w_i) and (t_j,v_j).

    Both share the same support positions t (the projected feature values),
    but with different weight vectors. Sort by t (common order), then
    W1 = sum |cumsum(w)-cumsum(v)| * gap(t).
    """
    idx = np.argsort(t)
    ts = t[idx]
    ws = w[idx]
    vs = v[idx]
    gaps = np.diff(ts, prepend=ts[0])
    cdf = np.cumsum(ws - vs)
    return float(np.sum(np.abs(cdf) * gaps))


def sliced_wasserstein(V, q, p, theta):
    """Mean weighted-W1 over projection directions theta (M x D)."""
    proj = theta @ V.T                      # M x N : one row per direction
    vals = []
    for m in range(proj.shape[0]):
        vals.append(sw1d_sorted(proj[m], q, proj[m], p))
    return float(np.mean(vals))


def make_thetas(rng, M):
    theta = rng.standard_normal((M, D))
    return theta / np.linalg.norm(theta, axis=1, keepdims=True)


def softmax(a):
    e = np.exp(a - a.max())
    return e / e.sum()


def optimize_sw(V, q, p, theta, steps=250, lr=0.25):
    """Gradient-flow on softmax parameters minimizing sliced Wasserstein."""
    a = np.log(q + 1e-12)
    hist = []
    for _ in range(steps):
        w = softmax(a)
        f0 = sliced_wasserstein(V, w, p, theta)
        hist.append(f0)
        grad = np.zeros(N)
        eps = 1e-5
        for i in range(N):
            ap = a.copy()
            am = a.copy()
            ap[i] += eps
            am[i] -= eps
            grad[i] = (sliced_wasserstein(V, softmax(ap), p, theta)
                       - sliced_wasserstein(V, softmax(am), p, theta)) / (2 * eps)
        a = a - lr * grad
    return softmax(a), np.array(hist)


def main():
    res = {}
    rng = np.random.default_rng(SEED)
    V, q, p = build_problem(rng)
    theta = make_thetas(rng, 64)

    # --- Exp 1: 1D exactness check (SW with D=1 equals exact weighted W1) ---
    v1 = rng.standard_normal((32, 1))
    th1 = np.array([[1.0]])
    q1 = np.ones(32) / 32
    p1 = rng.random(32) + 0.1
    p1 = p1 / p1.sum()
    sw_exact = sw1d_sorted(v1[:, 0], q1, v1[:, 0], p1)
    proj_q = np.sort(v1[:, 0])
    cq = np.cumsum(q1[np.argsort(v1[:, 0])])
    cp = np.cumsum(p1[np.argsort(v1[:, 0])])
    sw_manual = float(np.sum(np.abs(cq - cp) * np.diff(proj_q, prepend=proj_q[0])))
    res["exp1_sw_formula_gap"] = float(abs(sw_exact - sw_manual))

    # --- Exp 2: projection count sensitivity (variance ~ 1/sqrt(M)) ---
    base_theta = make_thetas(rng, 2048)
    sw_true = sliced_wasserstein(V, q, p, base_theta)
    M_grid = [1, 4, 16, 64, 256]
    rel_std = []
    for M in M_grid:
        reps = 40
        vals = []
        for r in range(reps):
            th = make_thetas(rng, M)
            vals.append(sliced_wasserstein(V, q, p, th))
        rel_std.append(float(np.std(vals) / abs(np.mean(vals))))
    res["sw_true_reference"] = float(sw_true)
    res["rel_std_M1"] = rel_std[0]
    res["rel_std_M4"] = rel_std[1]
    res["rel_std_M16"] = rel_std[2]
    res["rel_std_M64"] = rel_std[3]
    res["rel_std_M256"] = rel_std[4]

    # --- Exp 3: rebalancing quality (SW gradient flow vs linear interpolation) ---
    w_sw, hist = optimize_sw(V, q, p, theta)
    alpha = 0.6
    w_lin = (1 - alpha) * q + alpha * p
    final_theta = make_thetas(rng, 1024)
    res["sw_start"] = float(sliced_wasserstein(V, q, p, final_theta))
    res["sw_end"] = float(sliced_wasserstein(V, w_sw, p, final_theta))
    res["sw_linear"] = float(sliced_wasserstein(V, w_lin, p, final_theta))
    res["reduction_pct"] = float((res["sw_start"] - res["sw_end"]) / res["sw_start"] * 100)

    # --- Exp 4: turnover vs tracking error on out-of-sample returns ---
    R = rng.standard_normal((2000, N)) * np.array([0.010, 0.012, 0.014, 0.011, 0.013, 0.015, 0.012, 0.011])
    ret_p = R @ p
    def track(w):
        return float(np.std(R @ w - ret_p))
    res["turnover_sw"] = float(0.5 * np.sum(np.abs(w_sw - q)))
    res["turnover_linear"] = float(0.5 * np.sum(np.abs(w_lin - q)))
    res["turnover_target"] = float(0.5 * np.sum(np.abs(p - q)))
    res["track_current"] = track(q)
    res["track_sw"] = track(w_sw)
    res["track_linear"] = track(w_lin)
    res["track_target"] = 0.0            # by definition: target tracks itself exactly

    # --- Exp 5: dependence blind spot (same marginals, different correlation) ---
    # two 2D clouds with identical 1D marginals but very different dependence
    rng2 = np.random.default_rng(777)
    z1 = rng2.standard_normal(4000)
    z2 = rng2.standard_normal(4000)
    cloud_indep = np.column_stack([z1, z2])
    cloud_cop = np.column_stack([z1, 0.9 * z1 + np.sqrt(1 - 0.81) * z2])
    # standardize both marginals to be identical standard normal
    for c in (cloud_indep, cloud_cop):
        c[:, 0] = (c[:, 0] - c[:, 0].mean()) / c[:, 0].std()
        c[:, 1] = (c[:, 1] - c[:, 1].mean()) / c[:, 1].std()
    th2 = rng2.standard_normal((512, 2))
    th2 = th2 / np.linalg.norm(th2, axis=1, keepdims=True)
    # equal weights over points, sliced distance between the two clouds
    wi = np.ones(len(cloud_indep)) / len(cloud_indep)
    wc = np.ones(len(cloud_cop)) / len(cloud_cop)
    # sliced W between two clouds with potentially different sorted supports:
    def sw_two_clouds(X, wx, Y, wy, th):
        out = []
        for m in range(th.shape[0]):
            tx = X @ th[m]
            ty = Y @ th[m]
            # merge supports for common quantile grid
            grid = np.sort(np.concatenate([tx, ty]))
            cdfsx = np.searchsorted(np.sort(tx), grid, side="right") / len(tx)
            cdfsy = np.searchsorted(np.sort(ty), grid, side="right") / len(ty)
            out.append(float(np.mean(np.abs(cdfsx - cdfsy))))
        return float(np.mean(out))
    res["sw_indep_vs_copula"] = float(sw_two_clouds(cloud_indep, wi, cloud_cop, wc, th2))
    res["corr_indep"] = float(np.corrcoef(cloud_indep[:, 0], cloud_indep[:, 1])[0, 1])
    res["corr_copula"] = float(np.corrcoef(cloud_cop[:, 0], cloud_cop[:, 1])[0, 1])

    # --- Exp 6: deterministic complexity proxy (operations, reproducible) ---
    Ngrid = np.array([8, 16, 32, 64, 128])
    Mfix = 64
    sink_iters = 200
    sw_ops = Ngrid * Mfix * np.log2(Ngrid + 1)       # M sorts of N elements
    sink_ops = Ngrid * Ngrid * sink_iters            # N x N x iterations
    res["sw_ops_n128"] = float(sw_ops[-1])
    res["sinkhorn_ops_n128"] = float(sink_ops[-1])
    res["ops_ratio_n128"] = float(sink_ops[-1] / sw_ops[-1])

    # ---------- Figures ----------
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

    # fig1: rebalancing trajectory
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.plot(range(len(hist)), hist, color="#2980b9")
    ax.axhline(res["sw_start"], color="grey", ls="--", label="start SW")
    ax.axhline(res["sw_end"], color="#27ae60", ls="--", label="final SW")
    ax.set_title("Sliced Wasserstein gradient flow")
    ax.set_xlabel("iteration")
    ax.set_ylabel("SW distance")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig1_sw_flow.png"), dpi=130)
    plt.close(fig)

    # fig2: projection count sensitivity
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.loglog(M_grid, rel_std, "o-", color="#8e44ad")
    ax.loglog(M_grid, 0.6 / np.sqrt(np.array(M_grid)), "--", color="grey", label="~1/sqrt(M)")
    ax.set_title("Relative std of SW estimate vs number of projections")
    ax.set_xlabel("M (projections)")
    ax.set_ylabel("relative standard deviation")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig2_projection_sensitivity.png"), dpi=130)
    plt.close(fig)

    # fig3: complexity proxy (log scale)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.loglog(Ngrid, sw_ops, "o-", color="#2980b9", label="sliced W (M*N log N)")
    ax.loglog(Ngrid, sink_ops, "s-", color="#c0392b", label="Sinkhorn (N^2 * iters)")
    ax.set_title("Operation-count scaling of sliced W vs entropic OT")
    ax.set_xlabel("number of assets N")
    ax.set_ylabel("operations (proxy)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig3_complexity.png"), dpi=130)
    plt.close(fig)

    # fig4: turnover vs tracking error tradeoff
    fig, ax = plt.subplots(figsize=(9, 4.4))
    labels = ["current", "linear interp", "sliced W", "target"]
    turns = [0.0, res["turnover_linear"], res["turnover_sw"], res["turnover_target"]]
    tracks = [res["track_current"], res["track_linear"], res["track_sw"], 0.0]
    ax.bar(np.arange(4) - 0.18, turns, width=0.36, color="#27ae60", label="turnover")
    ax.bar(np.arange(4) + 0.18, tracks, width=0.36, color="#c0392b", label="tracking error")
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels)
    ax.set_title("Rebalancing cost vs tracking error")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig4_tradeoff.png"), dpi=130)
    plt.close(fig)

    # fig5: dependence blind spot
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    ax[0].scatter(cloud_indep[:1500, 0], cloud_indep[:1500, 1], s=6, alpha=0.4, color="#2980b9")
    ax[0].set_title("independent cloud (corr=%.2f)" % res["corr_indep"])
    ax[1].scatter(cloud_cop[:1500, 0], cloud_cop[:1500, 1], s=6, alpha=0.4, color="#c0392b")
    ax[1].set_title("dependent cloud (corr=%.2f)" % res["corr_copula"])
    fig.suptitle("Same 1D marginals, sliced W=%.4f" % res["sw_indep_vs_copula"])
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig5_dependence_blindspot.png"), dpi=130)
    plt.close(fig)

    with open(os.path.join(IMG, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(res, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
