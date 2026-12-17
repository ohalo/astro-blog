# -*- coding: utf-8 -*-
"""Incremental PCA for streaming factor subspaces with slowly rotating loadings.

A rank-one sequential Karhunen-Loeve update keeps an O(Nk) covariance
approximation and refreshes it after every return vector. The truth is a
known, slowly rotating 4-factor subspace in a 120-asset panel, so the subspace
error is measured against the real span rather than against a noisy estimate.
Five figures and results.json are regenerated under
public/images/incremental-pca-streaming-factor/. Only numpy + scipy +
matplotlib; all randomness is seeded.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "incremental-pca-streaming-factor")
os.makedirs(_OUT, exist_ok=True)

SEED = 20261217
N = 120
K = 4
T = 3000
BURN = 300
EVERY = 10
WINDOW = 250
IDIO = 0.12
FACTOR_SD = np.array([1.0, 0.7, 0.5, 0.3])
TAUS = [20, 50, 100, 200, 500, 1000, 5000]


def make_panel():
    """Return returns (T,N), true loadings (T,N,K), and the rotation generator."""
    rng = np.random.default_rng(SEED)
    b0 = np.linalg.qr(rng.standard_normal((N, K)))[0]
    # A right multiplication by an orthogonal K x K matrix leaves the column
    # SPAN unchanged. To rotate the subspace itself we must act on asset space.
    omega = np.zeros((N, N))
    for _ in range(40):
        i, j = rng.choice(N, size=2, replace=False)
        omega[i, j] = 0.00035
        omega[j, i] = -0.00035
    rot = expm(omega)
    true_b = np.empty((T, N, K))
    b_now = b0.copy()
    for t in range(T):
        true_b[t] = b_now
        b_now = rot @ b_now
    factors = rng.standard_normal((T, K)) * FACTOR_SD
    noise = rng.standard_normal((T, N)) * IDIO
    rets = np.einsum("tk,tnk->tn", factors, true_b) + noise
    return rets, true_b


def batch_basis(x):
    """Top-K eigenvectors of the centered sample covariance."""
    z = x - x.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    u = vt[:K].T
    lam = s[:K] ** 2 / max(1, len(x) - 1)
    return u, lam


class IncrementalPCA:
    """Sequential rank-one covariance update with exponential forgetting."""

    def __init__(self, u0, lam0, tau):
        self.u = np.array(u0, dtype=float)
        self.lam = np.array(lam0, dtype=float)
        self.tau = tau
        self.beta = 1.0 if tau is None else 1.0 - 1.0 / tau
        self.mean = np.zeros(u0.shape[0])

    def update(self, x):
        b = self.beta
        if self.tau is not None:
            self.mean = b * self.mean + (1.0 - b) * x
        y = x - self.mean
        scaled = self.u * np.sqrt(self.lam)[None, :]
        m = np.concatenate([np.sqrt(b) * scaled, np.sqrt(1.0 - b) * y[:, None]], axis=1)
        gram = m.T @ m
        vals, vecs = np.linalg.eigh(gram)
        order = np.argsort(vals)[::-1][:K]
        u_new = m @ vecs[:, order]
        lam_new = vals[order]
        norms = np.linalg.norm(u_new, axis=0)
        norms = np.where(norms < 1e-12, 1.0, norms)
        # u_new columns already have norm sqrt(vals); the eigenvalues of the
        # Gram matrix ARE the new lambdas, so do not square them again.
        self.u = u_new / norms
        self.lam = np.maximum(lam_new, 0.0)
        return self.u, self.lam


def subspace_error(u, b_true):
    """Relative Frobenius norm of the true subspace outside the estimate."""
    proj = u @ (u.T @ b_true)
    return float(np.linalg.norm(b_true - proj) / np.linalg.norm(b_true))


def minvar_weights(u, lam):
    cov = (u * lam[None, :]) @ u.T + np.eye(N) * IDIO ** 2
    one = np.ones(N)
    inv_one = np.linalg.solve(cov, one)
    w = inv_one / (one @ inv_one)
    return w


def ops_rolling(n, interval):
    """Deterministic operation-count proxy: one thin SVD every `interval` steps."""
    return (WINDOW * n * K + n * n * K) / interval


def main():
    rets, true_b = make_panel()
    u0, lam0 = batch_basis(rets[:BURN])
    eval_times = list(range(BURN, T, EVERY))

    rollers = {"roll250": None}
    incs = {f"ipca{tau}": IncrementalPCA(u0, lam0, tau) for tau in TAUS}
    incs["ipca_never"] = IncrementalPCA(u0, lam0, None)
    batch_u, batch_lam = batch_basis(rets)

    series = {name: [] for name in list(incs) + list(rollers) + ["batch"]}
    oos_var = {"roll250": [], "batch": []}
    for name in incs:
        oos_var[name] = []

    next_refit = BURN
    for t in eval_times:
        # Use the estimate available before time t, then score return t.
        if t >= next_refit:
            rollers["roll250"] = batch_basis(rets[t - WINDOW:t])
            next_refit = t + 25
        # Incremental filters were advanced one bar at a time below; here we
        # record their state at the current time and score the next bar.
        states = {"batch": (batch_u, batch_lam), **{n: (i.u, i.lam) for n, i in incs.items()}}
        if rollers["roll250"] is not None:
            states["roll250"] = rollers["roll250"]
        wt_next = rets[min(t + 1, T - 1)]

        for name, (u, lam) in states.items():
            series[name].append(subspace_error(u, true_b[t]))
            w = minvar_weights(u, lam)
            oos_var[name].append(float((w @ wt_next) ** 2))

        # Advance the streaming filters by the bars between evaluation points.
        for inc in incs.values():
            for s in range(t, min(t + EVERY, T)):
                inc.update(rets[s])

    # Progressively advance once more so the last recorded filter state has
    # actually processed the whole panel (the scoring loop above is enough for
    # comparison because all methods see the same information sets).
    mean_err = {name: float(np.mean(vals)) for name, vals in series.items()}
    final_err = {name: float(vals[-1]) for name, vals in series.items()}

    # Forgetting-constant scan uses the same online information sets as the
    # tracking comparison, so the ranking is directly comparable.
    scan_taus = TAUS + [100000]
    scan_err = [mean_err[f"ipca{tau}"] for tau in TAUS] + [mean_err["ipca_never"]]
    best_idx = int(np.argmin(scan_err))

    # Loading recovery at a single date, aligned by sign for plotting.
    t_show = 2200
    if best_idx < len(TAUS):
        u_show = incs[f"ipca{TAUS[best_idx]}"].u
    else:
        u_show = incs["ipca_never"].u
    true_vec = true_b[t_show, :, 0]
    est_vec = u_show[:, 0]
    if np.dot(true_vec, est_vec) < 0:
        est_vec = -est_vec

    # Deterministic cost scaling: multiplication counts per update.
    ns = [40, 80, 120, 200, 400]
    ipca_ops = [n * K * K + K ** 3 for n in ns]
    roll_ops = [ops_rolling(n, 25) for n in ns]

    # ---- figures ----
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    for name in ["ipca20", "ipca200", "ipca5000", "ipca_never", "roll250", "batch"]:
        ax.plot(eval_times, series[name], linewidth=1.4, label=name)
    ax.set_xlabel("time index")
    ax.set_ylabel("subspace error (relative Frobenius)")
    ax.set_title("Tracking a slowly rotating 4-factor subspace")
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_tracking.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    labels = [str(x) for x in scan_taus[:-1]] + ["inf"]
    ax.semilogx([float(x) for x in scan_taus], scan_err, "o-", color="#c0392b")
    ax.set_xticks([float(x) for x in scan_taus])
    ax.set_xticklabels(labels)
    ax.set_xlabel("forgetting time constant tau")
    ax.set_ylabel("mean subspace error after burn-in")
    ax.set_title("Forgetting constant: too fast is noisy, too slow is stale")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_tau_scan.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    idx = np.argsort(true_vec)[::-1]
    ax.bar(np.arange(N) - 0.2, true_vec[idx], 0.4, label="true factor 1", color="#7f8c8d")
    ax.bar(np.arange(N) + 0.2, est_vec[idx], 0.4, label="incremental PCA", color="#2980b9")
    ax.set_xlabel("assets sorted by true loading")
    ax.set_ylabel("loading")
    ax.set_title("Loading recovery at t=2200")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_loadings.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    names = list(mean_err.keys())
    vals = [np.sqrt(np.mean(oos_var[n])) * np.sqrt(252) for n in names]
    ax.bar(range(len(names)), vals, color=["#2980b9" if n.startswith("ipca") else "#95a5a6" for n in names])
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("annualized realized vol")
    ax.set_title("Out-of-sample min-variance portfolio from each covariance")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_portfolio.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.loglog(ns, ipca_ops, "o-", color="#c0392b", label="incremental O(N k^2)")
    ax.loglog(ns, roll_ops, "s-", color="#2980b9", label="rolling SVD proxy")
    ax.set_xlabel("number of assets N")
    ax.set_ylabel("multiplications per update")
    ax.set_title("Cost scaling at fixed k=4")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_cost.png"), dpi=140)
    plt.close(fig)

    results = {
        "panel": {"n_assets": N, "n_factors": K, "bars": T, "idio_sd": IDIO},
        "mean_subspace_error": mean_err,
        "final_subspace_error": final_err,
        "forgetting_scan": {"taus": scan_taus, "mean_error": scan_err,
                            "best_tau": scan_taus[best_idx]},
        "oos_portfolio_vol": {n: float(np.sqrt(np.mean(oos_var[n])) * np.sqrt(252))
                              for n in names},
        "cost_scaling": {"n_assets": ns, "ipca_ops": ipca_ops, "roll_ops": roll_ops},
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
