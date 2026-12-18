# -*- coding: utf-8 -*-
"""Schrodinger bridge / entropic path interpolation - five deterministic experiments.

Only numpy + scipy are used. All seeds fixed, no wall-clock fields in results.json.
  exp1: Gaussian 1D Sinkhorn coupling, cost & monotone map vs exact Brenier map;
  exp2: bimodal marginals, entropic mixing vs exact monotone rearrangement;
  exp3: discrete-time Brownian reference over T steps, multi-marginal bridge
        densities vs naive linear density interpolation (variance identity check);
  exp4: Schrodinger potentials f = exp(phi), g = exp(psi) and the dual objective;
  exp5: lognormal marginals, entropic pull-back of extreme quantiles.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "schrodinger-bridge-path-interpolation")
os.makedirs(_OUT, exist_ok=True)
SEED = 20261218


def gauss_pdf(x, mu, sd):
    return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))


def log_sinkhorn(rho0, rho1, C, eps, iters=6000, tol=1e-13, log_kernel=None):
    """Stabilized Sinkhorn in log domain. pi = diag(exp(f)) K diag(exp(g)),
    K = exp(-C/eps) up to a constant (scaling cancels in marginals & cost).
    log_kernel, when given, overrides logK with an arbitrary reference kernel
    (used for the discrete-time Brownian reference in exp3)."""
    logK = np.array(log_kernel) if log_kernel is not None else -C / eps
    logK = logK - logK.max()
    lf = np.zeros_like(rho0)
    lg = np.zeros_like(rho1)
    errs, costs = [], []
    for it in range(iters):
        lg = np.log(np.maximum(rho1, 1e-300)) - logsumexp(logK + lf[:, None], axis=0)
        lf_new = np.log(np.maximum(rho0, 1e-300)) - logsumexp(logK + lg[None, :], axis=1)
        lf = lf_new
        if it % 100 == 0 or it == iters - 1:
            pi = np.exp(lf[:, None] + logK + lg[None, :])
            e0 = np.abs(pi.sum(axis=1) - rho0).sum()
            e1 = np.abs(pi.sum(axis=0) - rho1).sum()
            errs.append(float(max(e0, e1)))
            costs.append(float((C * pi).sum() / pi.sum()))
            if max(e0, e1) < tol and it > 500:
                break
    pi = np.exp(lf[:, None] + logK + lg[None, :])
    pi /= pi.sum()
    cost = float((C * pi).sum())
    return {"pi": pi, "f": lf, "g": lg, "logK": logK,
            "cost": cost, "errs": errs, "costs": costs,
            "iters": len(errs)}


def exact_w2_sq(rho, x):
    """Exact 1D W2^2 between the two discrete laws rho0, rho1 (monotone quantile)."""
    cdf0 = np.cumsum(rho[0])
    cdf1 = np.cumsum(rho[1])
    u = (np.arange(1, len(x) + 1) - 0.5) / len(x)
    q0 = x[np.searchsorted(cdf0, u)]
    q1 = x[np.searchsorted(cdf1, u)]
    return float(np.mean((q0 - q1) ** 2))


def disc_density(x, mu, sd):
    p = gauss_pdf(x, mu, sd)
    return p / p.sum()


def exp1_gaussian_sinkhorn():
    x = np.linspace(-5.0, 5.0, 401)
    dx = x[1] - x[0]
    r0 = disc_density(x, -0.8, 0.7)
    r1 = disc_density(x, 1.2, 1.1)
    C = (x[:, None] - x[None, :]) ** 2
    rho = np.vstack([r0, r1])
    w2 = exact_w2_sq(rho, x)
    epss = [0.10, 0.25, 0.50, 1.00, 2.00, 4.00]
    costs, errs, map_rmse = [], [], []
    sols = []
    for eps in epss:
        s = log_sinkhorn(r0, r1, C, eps)
        costs.append(s["cost"])
        errs.append(s["errs"][-1])
        ybar = (s["pi"] @ x) / s["pi"].sum(axis=1)
        m = r0 > 0.3 * r0.max()
        exact_map = 1.2 + (1.1 / 0.7) * (x - (-0.8))
        map_rmse.append(float(np.sqrt(np.mean((ybar[m] - exact_map[m]) ** 2))))
        sols.append(s)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax[0].plot(x, r0, color="#2166ac", label="rho0 N(-0.8,0.7)")
    ax[0].plot(x, r1, color="#b2182b", label="rho1 N(1.2,1.1)")
    ax[0].set_xlabel("x"); ax[0].set_ylabel("mass"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].set_title("Input marginals")
    ax[1].semilogx(epss, costs, "o-", color="#c0392b", label="entropic coupling cost")
    ax[1].axhline(w2, ls="--", color="black", label="exact W2^2 = %.5f" % w2)
    ax[1].set_xlabel("entropy level eps"); ax[1].set_ylabel("E[(X-Y)^2]")
    ax[1].legend(); ax[1].grid(alpha=0.3); ax[1].set_title("Cost approaches W2^2 as eps -> 0")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_gaussian_sinkhorn.png"), dpi=130)
    plt.close(fig)
    return {"grid_dx": float(dx), "exact_w2_sq": w2,
            "eps": epss, "coupling_cost": costs,
            "marginal_error": errs, "mean_map_rmse_vs_brenier": map_rmse,
            "cost_gap_at_smallest_eps": float(costs[0] - w2)}


def exp2_bimodal_mixing():
    x = np.linspace(-4.5, 4.5, 401)
    r0 = 0.5 * gauss_pdf(x, -1.7, 0.32) + 0.5 * gauss_pdf(x, 1.7, 0.32)
    r1 = 0.5 * gauss_pdf(x, -1.3, 0.32) + 0.5 * gauss_pdf(x, 2.1, 0.32)
    r0 /= r0.sum(); r1 /= r1.sum()
    C = (x[:, None] - x[None, :]) ** 2
    w2 = exact_w2_sq(np.vstack([r0, r1]), x)
    epss = [0.05, 0.15, 0.50, 2.00, 8.00]
    costs, off_mass = [], []
    chosen = {}
    for eps in epss:
        s = log_sinkhorn(r0, r1, C, eps)
        pi = s["pi"]
        costs.append(s["cost"])
        off_mass.append(float(pi[np.outer(x, x) < 0].sum()))
        chosen[eps] = pi
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    im = ax[0].imshow(chosen[2.00], extent=[x[0], x[-1], x[-1], x[0]],
                      origin="upper", cmap="magma")
    ax[0].set_xlabel("Y (final)"); ax[0].set_ylabel("X (initial)")
    ax[0].set_title("eps=2.0: cross-mode mixing")
    fig.colorbar(im, ax=ax[0], fraction=0.046)
    ax[1].semilogx(epss, off_mass, "s-", color="#2166ac", label="mass crossing modes")
    ax[1].semilogx(epss, [c / w2 for c in costs], "o--", color="#b2182b",
                   label="cost / exact W2^2")
    ax[1].axhline(1.0, color="black", ls=":")
    ax[1].set_xlabel("eps"); ax[1].set_ylabel("fraction")
    ax[1].legend(); ax[1].grid(alpha=0.3)
    ax[1].set_title("Entropy blurs the monotone assignment")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_bimodal_mixing.png"), dpi=130)
    plt.close(fig)
    return {"exact_w2_sq": w2, "eps": epss, "coupling_cost": costs,
            "cross_mode_mass": off_mass,
            "cost_ratio_at_largest_eps": float(costs[-1] / w2),
            "cross_mass_small_to_large": [off_mass[0], off_mass[-1]]}


def exp3_discrete_bridge_density():
    """T-step Gaussian random-walk reference; static SB via Sinkhorn on the
    T-step kernel; intermediate density from bridge-conditioned sampling."""
    rng = np.random.default_rng(SEED)
    T = 8
    h2 = 0.04  # variance of one reference step
    x = np.linspace(-4.0, 4.0, 161)
    dz = x[None, :] - x[:, None]
    K1 = np.exp(-0.5 * dz ** 2 / h2)
    K1 /= K1.sum(axis=1, keepdims=True)
    KT = np.linalg.matrix_power(K1, T)
    C = (x[:, None] - x[None, :]) ** 2
    r0 = disc_density(x, -1.0, 0.40)
    r1 = disc_density(x, 1.30, 0.35)
    s = log_sinkhorn(r0, r1, C, 0.45, iters=8000, log_kernel=np.log(np.maximum(KT, 1e-300)))
    pi = s["pi"]
    marg_err = float(max(np.abs(pi.sum(axis=1) - r0).sum(),
                         np.abs(pi.sum(axis=0) - r1).sum()))
    indep_cost = float(((x[:, None] - x[None, :]) ** 2 * np.outer(r0, r1)).sum())
    cov_01 = float((x[:, None] * x[None, :] * pi).sum()
                   - (x @ pi.sum(axis=1)) * (x @ pi.sum(axis=0)))
    # sample (X0,XT) from the SB coupling, then Brownian-bridge interior
    flat = pi.ravel()
    idx = rng.choice(flat.size, size=120000, p=flat)
    i0, iT = np.divmod(idx, len(x))
    X0, XT = x[i0], x[iT]
    ts = np.array([0, 2, 4, 6, 8])
    emp_var, ana_var, lin_var, emp_mean = [], [], [], []
    dens = {}
    for t in ts:
        lam = t / T
        bridge_sd = np.sqrt(h2 * t * (T - t) / T) if 0 < t < T else 0.0
        Xt = (1 - lam) * X0 + lam * XT + rng.normal(size=len(X0)) * bridge_sd
        emp_var.append(float(Xt.var()))
        emp_mean.append(float(Xt.mean()))
        ana_var.append(float((1 - lam) ** 2 * 0.40 ** 2 + lam ** 2 * 0.35 ** 2
                             + 2 * lam * (1 - lam) * cov_01 + h2 * t * (T - t) / T))
        lin_var.append(float((1 - lam) * 0.40 ** 2 + lam * 0.35 ** 2
                             + lam * (1 - lam) * (1.30 - (-1.0)) ** 2))
        if t in (0, 4, 8):
            h, _ = np.histogram(Xt, bins=np.linspace(-4, 4, 81), density=True)
            dens[t] = h
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    centers = np.linspace(-4, 4, 80)
    for t, col in [(0, "#2166ac"), (4, "#7b3294"), (8, "#b2182b")]:
        ax[0].plot(centers, dens[t], color=col, label="SB density t=%d" % t, lw=2)
    ax[0].plot(x, (1 - 0.5) * r0 / (x[1] - x[0]) + 0.5 * r1 / (x[1] - x[0]),
               "k:", lw=1.5, label="linear density interpolation (t=4)")
    ax[0].set_xlabel("x"); ax[0].set_ylabel("density"); ax[0].legend(fontsize=8)
    ax[0].set_title("Intermediate marginals are not density averages")
    ax[1].plot(ts, emp_var, "o-", color="#c0392b", label="bridge-sample variance")
    ax[1].plot(ts, ana_var, "s--", color="#2166ac", label="analytic variance identity")
    ax[1].plot(ts, lin_var, "^:", color="#7f8c8d", label="naive linear-density variance")
    ax[1].set_xlabel("step t"); ax[1].set_ylabel("Var(X_t)")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    ax[1].set_title("Bridge noise widens the middle")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_bridge_density.png"), dpi=130)
    plt.close(fig)
    return {"T": T, "step_variance": h2, "total_reference_variance": T * h2,
            "marginal_error": marg_err, "coupling_cost": s["cost"],
            "independent_coupling_cost": indep_cost,
            "cost_reduction_pct": float(100 * (1 - s["cost"] / indep_cost)),
            "cov_x0_x1": cov_01, "steps": ts.tolist(),
            "empirical_variance": emp_var, "analytic_variance": ana_var,
            "linear_density_variance": lin_var,
            "sampled_mean_by_step": emp_mean,
            "max_var_identity_error": float(np.max(np.abs(np.array(emp_var) - np.array(ana_var))))}


def exp4_dual_potentials():
    x = np.linspace(-4, 4, 321)
    r0 = disc_density(x, -0.6, 0.8)
    r1 = disc_density(x, 0.9, 0.6)
    C = (x[:, None] - x[None, :]) ** 2
    for eps in (0.8,):
        s = log_sinkhorn(r0, r1, C, eps, iters=5000, tol=1e-15)
    f, g = s["f"], s["g"]
    fg_mean = float(f.mean() + g.mean())
    # gauge fix: shift f by c, g by -c leaves pi unchanged; check invariance
    c = 1.37
    pi2 = np.exp((f + c)[:, None] + s["logK"] + (g - c)[None, :])
    gauge_err = float(np.abs(pi2 - s["pi"]).max())
    # dual objective (up to the constant absorbed into logK) via cost + eps*KL
    pi = s["pi"]
    kl = float((pi * np.log(np.maximum(pi, 1e-300) / np.outer(r0, r1))).sum())
    primal = s["cost"] + eps * kl
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax[0].plot(x, f, color="#2166ac", label="phi (potential of rho0)")
    ax[0].plot(x, g, color="#b2182b", label="psi (potential of rho1)")
    ax[0].set_xlabel("x"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].set_title("Schrodinger potentials (eps=0.8)")
    ax[1].semilogy([(i + 1) * 100 for i in range(len(s["errs"]))], s["errs"],
                   "o-", color="#c0392b")
    ax[1].set_xlabel("Sinkhorn iterations"); ax[1].set_ylabel("marginal L1 error")
    ax[1].grid(alpha=0.3); ax[1].set_title("Convergence of the potentials")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_potentials.png"), dpi=130)
    plt.close(fig)
    return {"eps": eps, "potential_phi_mean": float(f.mean()),
            "potential_psi_mean": float(g.mean()), "sum_of_means": fg_mean,
            "gauge_shift_invariance_error": gauge_err,
            "coupling_cost": s["cost"], "kl_to_product": kl,
            "primal_objective": primal,
            "final_marginal_error": s["errs"][-1],
            "cost_iterations": s["costs"][:6]}


def exp5_lognormal_pullback():
    x = np.linspace(0.05, 12.0, 500)
    # lognormal marginals with different medians
    r0 = np.exp(-0.5 * (np.log(x / 1.0) / 0.55) ** 2) / x
    r1 = np.exp(-0.5 * (np.log(x / 1.8) / 0.50) ** 2) / x
    r0 /= r0.sum(); r1 /= r1.sum()
    C = (x[:, None] - x[None, :]) ** 2
    w2 = exact_w2_sq(np.vstack([r0, r1]), x)
    eps = 1.5
    s = log_sinkhorn(r0, r1, C, eps)
    pi = s["pi"]
    cond_mean = (pi @ x) / pi.sum(axis=1)
    c0 = np.cumsum(r0)
    hi = x[c0 > 0.90][0]
    jhi = int(np.argmin(np.abs(x - hi)))
    q_hi = float(cond_mean[jhi])
    lo = x[c0 < 0.10][-1]
    jlo = int(np.argmin(np.abs(x - lo)))
    q_lo = float(cond_mean[jlo])
    # monotone map for comparison (same quantile ranks)
    c1 = np.cumsum(r1)
    u_hi = float(c0[jhi]); u_lo = float(c0[jlo])
    map_hi = float(x[np.searchsorted(c1, u_hi)])
    map_lo = float(x[np.searchsorted(c1, u_lo)])
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax[0].plot(x, r0, color="#2166ac", label="rho0 lognormal(1.0,0.55)")
    ax[0].plot(x, r1, color="#b2182b", label="rho1 lognormal(1.8,0.50)")
    ax[0].legend(); ax[0].set_xlabel("x"); ax[0].grid(alpha=0.3)
    ax[0].set_title("Positive, skewed marginals")
    idx = np.linspace(0, len(x) - 1, 130).astype(int)
    im = ax[1].imshow(pi[:, idx], extent=[x[0], x[-1], x[-1], x[0]],
                      origin="upper", cmap="viridis")
    ax[1].plot([map_lo, map_hi], [lo, hi], "w--", lw=1.5, label="exact monotone map")
    ax[1].scatter([q_lo, q_hi], [lo, hi], c="yellow", s=45, label="entropic conditional mean")
    ax[1].set_xlabel("Y"); ax[1].set_ylabel("X"); ax[1].legend(fontsize=8)
    ax[1].set_title("Entropy pulls extreme quantiles inward")
    fig.colorbar(im, ax=ax[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_lognormal_pullback.png"), dpi=130)
    plt.close(fig)
    return {"eps": eps, "exact_w2_sq": w2, "coupling_cost": s["cost"],
            "top_decile_x": hi, "top_decile_monotone": map_hi,
            "top_decile_conditional_mean": q_hi,
            "bottom_decile_x": lo, "bottom_decile_monotone": map_lo,
            "bottom_decile_conditional_mean": q_lo,
            "inward_pull_top": float(map_hi - q_hi),
            "inward_pull_bottom": float(q_lo - map_lo),
            "marginal_error": s["errs"][-1]}


def main():
    results = {"exp1": exp1_gaussian_sinkhorn(),
               "exp2": exp2_bimodal_mixing(),
               "exp3": exp3_discrete_bridge_density(),
               "exp4": exp4_dual_potentials(),
               "exp5": exp5_lognormal_pullback()}
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
