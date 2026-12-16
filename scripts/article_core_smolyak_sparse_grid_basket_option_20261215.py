# -*- coding: utf-8 -*-
"""Smolyak sparse-grid Gauss-Hermite quadrature for basket option pricing.

Compares full tensor grid vs Smolyak sparse grid across dimensions, checks
convergence against a Sobol reference, measures the payoff-kink penalty, and
probes where quasi-Monte Carlo overtakes the sparse grid.
"""
import os
import json
import math
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import comb
from scipy.stats import qmc, norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "smolyak-sparse-grid-basket-option")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.unicode_minus": False, "figure.dpi": 110})

R = 0.05
SIGMA = 0.20
T = 1.0
K = 100.0
S0 = 100.0
RHO = 0.30
SEED = 20261215


def gh_rule(n):
    """Gauss-Hermite rule for E[f(Z)], Z~N(0,1)."""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return x, w / np.sqrt(2.0 * np.pi)


def rule_nodes(level):
    """1D node count for nested-style level: 1,3,5,7,..."""
    return 2 * level - 1


def smolyak_index_set(d, q):
    """Smolyak multi-indices: q-d+1 <= |i| <= q, i_j >= 1."""
    out = []
    for total in range(max(d, q - d + 1), q + 1):
        coef = (-1) ** (q - total) * int(comb(d - 1, q - total, exact=True))
        # compositions of total into d positive integers
        def comps(t, k):
            if k == 1:
                yield (t,)
            else:
                for first in range(1, t - k + 2):
                    for rest in comps(t - first, k - 1):
                        yield (first,) + rest
        for idx in comps(total, d):
            out.append((idx, coef))
    return out


def smolyak_nodes_weights(d, q):
    """Return flattened nodes (M,d) and weights (M,) for independent N(0,1)."""
    rules = {}
    max_level = q
    for lev in range(1, max_level + 1):
        rules[lev] = gh_rule(rule_nodes(lev))
    nodes, weights = [], []
    for idx, coef in smolyak_index_set(d, q):
        one = [rules[i] for i in idx]
        sizes = [rule_nodes(i) for i in idx]
        # meshgrid(indexing="ij") flattens with dimension 0 varying slowest and
        # the last dimension varying fastest; build matching weight product.
        w1d = [r[1] for r in one]
        grid_w = np.ones(tuple(sizes))
        for j in range(d):
            shape = [1] * d
            shape[j] = sizes[j]
            grid_w = grid_w * w1d[j].reshape(shape)
        mesh = np.meshgrid(*[r[0] for r in one], indexing="ij")
        pts = np.stack([m.ravel() for m in mesh], axis=1)
        nodes.append(pts)
        weights.append(coef * grid_w.ravel())
    return np.vstack(nodes), np.concatenate(weights)


def chol_equicorr(d, rho):
    return np.linalg.cholesky((1 - rho) * np.eye(d) + rho * np.ones((d, d)))


def basket_payoff(z, L, sigma=SIGMA):
    """z: (M,d) independent standard normals -> discounted basket call price."""
    eps = z @ L.T
    mu = (R - 0.5 * sigma ** 2) * T
    ST = S0 * np.exp(mu + sigma * np.sqrt(T) * eps)
    disc = np.exp(-R * T)
    return disc * np.maximum(ST.mean(axis=1) - K, 0.0)


def sobol_reference(d, n=2 ** 20, batch=2 ** 17, smooth_width=0.0, rho=RHO):
    L = chol_equicorr(d, rho)
    engine = qmc.Sobol(d=d, scramble=True, seed=SEED)
    total, cnt = 0.0, 0
    while cnt < n:
        u = engine.random(batch)
        z = norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))
        if smooth_width > 0:
            eps_vec = z @ L.T
            ST = S0 * np.exp((R - 0.5 * SIGMA ** 2) * T + SIGMA * np.sqrt(T) * eps_vec)
            vals = np.exp(-R * T) * smooth_width * np.logaddexp(
                0.0, (ST.mean(axis=1) - K) / smooth_width)
        else:
            vals = basket_payoff(z, L)
        total += vals.sum()
        cnt += batch
    return total / cnt


# ---- Experiment 1: node counts full tensor vs Smolyak ----
dims = [2, 3, 5, 8, 10]
q_by_d = {2: 7, 3: 7, 5: 9, 8: 11, 10: 13}
MAX_LEVEL = 7     # common finest 1D level -> per-dim nodes = 13
node_counts = []
for d in dims:
    q = q_by_d[d]
    ns, _ = smolyak_nodes_weights(d, q)
    per_dim = rule_nodes(MAX_LEVEL)
    node_counts.append({"d": d, "q": q, "smolyak": int(len(ns)),
                        "full_tensor": int(per_dim ** d)})

# ---- Experiment 2: convergence vs reference for d=3 and d=5 ----
refs = {3: sobol_reference(3), 5: sobol_reference(5)}
convergence = []
for d in [3, 5]:
    L = chol_equicorr(d, RHO)
    for q in range(d, q_by_d[d] + 1):
        ns, ws = smolyak_nodes_weights(d, q)
        price = float(np.sum(ws * basket_payoff(ns, L)))
        convergence.append({"d": d, "q": q, "nodes": int(len(ns)),
                            "price": round(price, 6),
                            "abs_error": round(abs(price - refs[d]), 6)})

# ---- Experiment 3: payoff kink vs smooth payoff (d=3) ----
d = 3
L3 = chol_equicorr(d, RHO)
kink_smooth = []
for q in range(3, 9):
    ns, ws = smolyak_nodes_weights(d, q)
    eps_vec = ns @ L3.T
    ST = S0 * np.exp((R - 0.5 * SIGMA ** 2) * T + SIGMA * np.sqrt(T) * eps_vec)
    disc = np.exp(-R * T)
    price_kink = float(np.sum(ws * disc * np.maximum(ST.mean(axis=1) - K, 0.0)))
    # smooth surrogate: softplus with width 5 currency units
    width = 5.0
    smooth = width * np.logaddexp(0.0, (ST.mean(axis=1) - K) / width)
    price_smooth = float(np.sum(ws * disc * smooth))
    kink_smooth.append({"q": q, "nodes": int(len(ns)),
                        "kink_price": round(price_kink, 6),
                        "smooth_price": round(price_smooth, 6)})

# ---- Experiment 4: dimension scaling at matched node budget ----
dim_scaling = []
for d in [2, 3, 5, 8, 10]:
    L = chol_equicorr(d, RHO)
    ref = refs.get(d, sobol_reference(d))
    q = q_by_d[d]
    ns, ws = smolyak_nodes_weights(d, q)
    sp_price = float(np.sum(ws * basket_payoff(ns, L)))
    # quasi-MC with similar node budget
    m = len(ns)
    engine = qmc.Sobol(d=d, scramble=True, seed=SEED + d)
    m_sobol = 2 ** int(np.ceil(np.log2(max(m, 2))))
    zq = norm.ppf(np.clip(engine.random(m_sobol), 1e-12, 1 - 1e-12))[:m]
    qmc_price = float(basket_payoff(zq, L).mean())
    rng = np.random.default_rng(SEED + d)
    zr = rng.standard_normal((m, d))
    mc_price = float(basket_payoff(zr, L).mean())
    dim_scaling.append({"d": d, "nodes": int(m),
                        "sparse_error": round(abs(sp_price - ref), 6),
                        "qmc_error": round(abs(qmc_price - ref), 6),
                        "mc_error": round(abs(mc_price - ref), 6)})

# ---- Experiment 5: correlation changes effective dimension ----
corr_scan = []
for rho in [0.0, 0.3, 0.6, 0.9]:
    LL = chol_equicorr(5, rho)
    ref5_rho = sobol_reference(5, n=2 ** 18)
    # rebuild reference for this rho
    engine = qmc.Sobol(d=5, scramble=True, seed=SEED + 7)
    zz = norm.ppf(np.clip(engine.random(2 ** 18), 1e-12, 1 - 1e-12))
    ref_rho = float(basket_payoff(zz, LL).mean())
    q = 7
    ns, ws = smolyak_nodes_weights(5, q)
    price = float(np.sum(ws * basket_payoff(ns, LL)))
    corr_scan.append({"rho": rho, "price": round(price, 6),
                      "reference": round(ref_rho, 6),
                      "abs_error": round(abs(price - ref_rho), 6)})

# ---- Figures ----
fig, ax = plt.subplots(figsize=(7, 5))
for rec in node_counts:
    ax.plot(rec["d"], rec["full_tensor"], "o-", color="tab:red", alpha=0.25)
    ax.plot(rec["d"], rec["smolyak"], "s-", color="tab:blue", alpha=0.25)
ax.plot([r["d"] for r in node_counts], [r["full_tensor"] for r in node_counts], "o--", color="tab:red", label="full tensor grid")
ax.plot([r["d"] for r in node_counts], [r["smolyak"] for r in node_counts], "s-", color="tab:blue", label="Smolyak sparse grid")
ax.set_yscale("log")
ax.set_xlabel("dimension d")
ax.set_ylabel("number of quadrature nodes")
ax.set_title("Node count explosion: tensor vs sparse")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_node_counts.png"))
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 5))
for d in [3, 5]:
    recs = [r for r in convergence if r["d"] == d]
    ax.semilogy([r["nodes"] for r in recs], [max(r["abs_error"], 1e-8) for r in recs], "o-", label=f"d={d}")
ax.set_xlabel("number of nodes")
ax.set_ylabel("absolute price error vs Sobol reference")
ax.set_title("Sparse-grid convergence against Sobol reference")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_convergence.png"))
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.semilogy([r["nodes"] for r in kink_smooth], [abs(r["kink_price"] - refs[3]) for r in kink_smooth], "o-", label="kinked payoff")
smooth_ref = sobol_reference(3, n=2 ** 20, smooth_width=5.0)
ax.semilogy([r["nodes"] for r in kink_smooth], [max(abs(r["smooth_price"] - smooth_ref), 1e-8) for r in kink_smooth], "s--", label="smoothed payoff")
ax.set_xlabel("number of nodes")
ax.set_ylabel("absolute error")
ax.set_title("Payoff kink slows sparse-grid convergence")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_kink.png"))
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.5))
x = np.arange(len(dim_scaling))
w = 0.26
ax.bar(x - w, [r["sparse_error"] for r in dim_scaling], w, label="sparse")
ax.bar(x, [r["qmc_error"] for r in dim_scaling], w, label="QMC")
ax.bar(x + w, [r["mc_error"] for r in dim_scaling], w, label="MC")
ax.set_xticks(x)
ax.set_xticklabels([f"d={r['d']}" for r in dim_scaling])
ax.set_ylabel("absolute error at matched nodes")
ax.set_title("Who wins as dimension grows?")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_dimension.png"))
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.semilogy([r["rho"] for r in corr_scan], [r["abs_error"] for r in corr_scan], "o-")
ax.set_xlabel("equicorrelation rho")
ax.set_ylabel("absolute error (d=5, q=7)")
ax.set_title("Higher correlation lowers effective dimension")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig5_correlation.png"))
plt.close(fig)

results = {
    "sobol_reference_d3": round(refs[3], 8),
    "sobol_reference_d5": round(refs[5], 8),
    "smooth_reference_d3": round(smooth_ref, 8),
    "node_counts": node_counts,
    "convergence": convergence,
    "kink_smooth": kink_smooth,
    "dimension_scaling": dim_scaling,
    "correlation_scan": corr_scan,
}
if __name__ == "__main__":
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))
