# -*- coding: utf-8 -*-
"""Stratified sampling and Latin hypercube sampling for Monte Carlo option pricing.

Five deterministic experiments:
  1) smooth integral error convergence: plain MC vs stratified (rate -1/2 vs ~-1);
  2) dimension sweep: LHS variance-reduction ratio decays as dimension grows;
  3) strata-count sweep: error saturates once layers exceed samples (wasted work);
  4) arithmetic Asian option: MC vs LHS vs scrambled Sobol against a QMC reference;
  5) effective dimension: PCA/Brownian-bridge ordering makes LHS effective in high d.

Only numpy + scipy are used. All seeds are fixed; no wall-clock fields.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import cholesky, eigh
from scipy.stats import norm, qmc

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "stratified-sampling-option")
os.makedirs(_OUT, exist_ok=True)
SEED = 20261217


def strat_u1(rng, n, m):
    """n uniforms stratified over m layers (effective layers capped at n)."""
    m = min(m, n)
    idx = np.arange(n) % m
    u = (idx + rng.random(n)) / m
    rng.shuffle(u)
    return u


def lhs_u(rng, n, d):
    u = np.empty((n, d), dtype=float)
    for j in range(d):
        perm = rng.permutation(n)
        u[:, j] = (perm + rng.random(n)) / n
    return u


def rmse(x, truth):
    return float(np.sqrt(np.mean((np.asarray(x) - truth) ** 2)))


def exp1_convergence():
    a = 0.7
    truth = float(np.exp(a * a / 2.0))
    ns = [64, 128, 256, 512, 1024, 2048]
    reps = 160
    mc_rmse, st_rmse = [], []
    for n in ns:
        rng = np.random.default_rng(SEED + n)
        errs_mc, errs_st = [], []
        for _ in range(reps):
            z_mc = norm.ppf(rng.random(n))
            z_st = norm.ppf(strat_u1(rng, n, n))
            errs_mc.append(np.mean(np.exp(a * z_mc)) - truth)
            errs_st.append(np.mean(np.exp(a * z_st)) - truth)
        mc_rmse.append(rmse(errs_mc, 0.0))
        st_rmse.append(rmse(errs_st, 0.0))
    # empirical convergence slopes
    lx = np.log(np.asarray(ns, dtype=float))
    slope_mc = float(np.polyfit(lx, np.log(mc_rmse), 1)[0])
    slope_st = float(np.polyfit(lx, np.log(st_rmse), 1)[0])
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.loglog(ns, mc_rmse, "o-", color="#c0392b", label="Plain MC")
    ax.loglog(ns, st_rmse, "s-", color="#2166ac", label="Stratified")
    ax.loglog(ns, 0.9 / np.sqrt(np.asarray(ns)), "--", color="#c0392b", alpha=0.6,
              label="~-1/2 reference")
    ax.loglog(ns, 1.0 / np.asarray(ns), "--", color="#2166ac", alpha=0.6,
              label="~-1 reference")
    ax.set_xlabel("samples N")
    ax.set_ylabel("RMSE of mean estimator")
    ax.set_title("Experiment 1: smooth integral E[exp(0.7 Z)]")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_convergence.png"), dpi=130)
    plt.close(fig)
    return {"ns": ns, "mc_rmse": mc_rmse, "strat_rmse": st_rmse,
            "slope_mc": slope_mc, "slope_strat": slope_st, "truth": truth}


def exp2_dimension():
    ds = [1, 2, 4, 8, 16, 32]
    n = 2048
    reps = 60
    truth = float(np.exp(0.245))
    ratios, mc_sd, lhs_sd = [], [], []
    for d in ds:
        c = 0.7 * np.sqrt(d)
        rng = np.random.default_rng(SEED + 1000 + d)
        e_mc, e_lh = [], []
        for _ in range(reps):
            z_mc = rng.standard_normal((n, d))
            z_lh = norm.ppf(lhs_u(rng, n, d))
            e_mc.append(np.mean(np.exp(c * z_mc.mean(axis=1))) - truth)
            e_lh.append(np.mean(np.exp(c * z_lh.mean(axis=1))) - truth)
        s_mc, s_lh = float(np.std(e_mc)), float(np.std(e_lh))
        mc_sd.append(s_mc)
        lhs_sd.append(s_lh)
        ratios.append(s_mc / s_lh)
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.semilogx(ds, ratios, "o-", color="#1b7837", label="MC sd / LHS sd")
    ax.axhline(1.0, color="gray", ls=":", label="no gain")
    ax.set_xlabel("dimension d")
    ax.set_ylabel("variance-reduction ratio (std)")
    ax.set_title("Experiment 2: LHS advantage fades as dimension grows")
    ax.set_xticks(ds)
    ax.set_xticklabels([str(x) for x in ds])
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_dimension.png"), dpi=130)
    plt.close(fig)
    return {"ds": ds, "mc_sd": mc_sd, "lhs_sd": lhs_sd, "ratio": ratios}


def exp3_strata_count():
    n = 4096
    a = 0.7
    truth = float(np.exp(a * a / 2.0))
    ms = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
    reps = 60
    errs, eff_layers = [], []
    for m in ms:
        rng = np.random.default_rng(SEED + 2000 + int(np.log2(max(m, 1))))
        e = []
        for _ in range(reps):
            z = norm.ppf(strat_u1(rng, n, m))
            e.append(np.mean(np.exp(a * z)) - truth)
        errs.append(rmse(e, 0.0))
        eff_layers.append(min(m, n))
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.semilogx(ms, errs, "o-", color="#762a83", label="stratified RMSE")
    ax.axvline(n, color="red", ls="--", label="layers = samples")
    ax.axhline(errs[-1], color="gray", ls=":", label="saturation floor")
    ax.set_xlabel("requested layers M")
    ax.set_ylabel("RMSE (n fixed = 4096)")
    ax.set_title("Experiment 3: extra layers beyond n buy nothing")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_strata_count.png"), dpi=130)
    plt.close(fig)
    return {"ms": ms, "rmse": errs, "eff_layers": eff_layers, "n": n}


def _asian_price(z, A, s0, r, sig, T, dt_index, K):
    # z @ A.T gives Brownian path W(t_i) directly (A encodes time scaling)
    S = s0 * np.exp((r - 0.5 * sig * sig) * dt_index * T + sig * (z @ A.T))
    payoff = np.maximum(S.mean(axis=1) - K, 0.0)
    return float(np.exp(-r * T) * payoff.mean())


def exp4_asian():
    d = 16
    s0, r, sig, T, K = 100.0, 0.05, 0.2, 1.0, 100.0
    dt_index = np.arange(1, d + 1, dtype=float) / d
    C = np.minimum.outer(dt_index, dt_index)
    A = cholesky(C, lower=True)  # natural (increments) ordering
    # high-precision scrambled Sobol reference
    sobol = qmc.Sobol(d=d, scramble=True, seed=SEED)
    z_ref = norm.ppf(sobol.random_base2(19))
    S_ref = s0 * np.exp((r - 0.5 * sig * sig) * dt_index * T + sig * (z_ref @ A.T))
    ref = float(np.exp(-r * T) * np.maximum(S_ref.mean(axis=1) - K, 0.0).mean())
    ns = [256, 512, 1024, 2048, 4096]
    reps = 48
    mc_err, lh_err = [], []
    for n in ns:
        rng = np.random.default_rng(SEED + 3000 + n)
        emc, elh = [], []
        for _ in range(reps):
            z_mc = rng.standard_normal((n, d))
            z_lh = norm.ppf(lhs_u(rng, n, d))
            emc.append(_asian_price(z_mc, A, s0, r, sig, T, dt_index, K) - ref)
            elh.append(_asian_price(z_lh, A, s0, r, sig, T, dt_index, K) - ref)
        mc_err.append(rmse(emc, 0.0))
        lh_err.append(rmse(elh, 0.0))
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.loglog(ns, mc_err, "o-", color="#c0392b", label="Plain MC")
    ax.loglog(ns, lh_err, "s-", color="#2166ac", label="LHS")
    ax.set_xlabel("samples N")
    ax.set_ylabel("RMSE of Asian call price")
    ax.set_title("Experiment 4: arithmetic Asian call (d=16), ref=%.5f" % ref)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_asian.png"), dpi=130)
    plt.close(fig)
    vr = [float(a / b) for a, b in zip(mc_err, lh_err)]
    return {"ns": ns, "mc_err": mc_err, "lhs_err": lh_err, "ref": ref,
            "vr": vr, "mean_vr": float(np.mean(vr))}


def exp5_effective_dimension():
    d = 64
    s0, r, sig, T, K = 100.0, 0.05, 0.2, 1.0, 100.0
    dt_index = np.arange(1, d + 1, dtype=float) / d
    C = np.minimum.outer(dt_index, dt_index)
    A_nat = cholesky(C, lower=True)
    w, V = eigh(C)
    order = np.argsort(w)[::-1]
    V, w = V[:, order], w[order]
    A_pca = V * np.sqrt(w)[None, :]
    n = 2048
    reps = 48
    sobol = qmc.Sobol(d=d, scramble=True, seed=SEED + 77)
    z_ref = norm.ppf(sobol.random_base2(18))
    ref = float(np.exp(-r * T) * np.maximum(
        (s0 * np.exp((r - 0.5 * sig * sig) * dt_index * T + sig * (z_ref @ A_pca.T))).mean(axis=1) - K,
        0.0).mean())
    rng = np.random.default_rng(SEED + 5000)
    e_nat, e_pca = [], []
    for _ in range(reps):
        z_lh = norm.ppf(lhs_u(rng, n, d))
        p_nat = float(np.exp(-r * T) * np.maximum(
            (s0 * np.exp((r - 0.5 * sig * sig) * dt_index * T + sig * (z_lh @ A_nat.T))).mean(axis=1) - K, 0.0).mean())
        p_pca = float(np.exp(-r * T) * np.maximum(
            (s0 * np.exp((r - 0.5 * sig * sig) * dt_index * T + sig * (z_lh @ A_pca.T))).mean(axis=1) - K, 0.0).mean())
        e_nat.append(p_nat - ref)
        e_pca.append(p_pca - ref)
    sd_nat, sd_pca = float(np.std(e_nat)), float(np.std(e_pca))
    # share of top eigenvalue
    top1 = float(w[0] / w.sum())
    top3 = float(w[:3].sum() / w.sum())
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    xs = ["LHS + natural", "LHS + PCA/bridge"]
    ax.bar(xs, [sd_nat, sd_pca], color=["#c0392b", "#1b7837"], alpha=0.85)
    ax.set_ylabel("std of price estimator (n=2048, d=64)")
    ax.set_title("Experiment 5: ordering matters (top-1 eig share %.3f)" % top1)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_ordering.png"), dpi=130)
    plt.close(fig)
    return {"sd_nat": sd_nat, "sd_pca": sd_pca, "ratio": sd_nat / sd_pca,
            "top1_share": top1, "top3_share": top3, "ref": ref, "d": d, "n": n}


def main():
    r1 = exp1_convergence()
    r2 = exp2_dimension()
    r3 = exp3_strata_count()
    r4 = exp4_asian()
    r5 = exp5_effective_dimension()
    results = {"exp1": r1, "exp2": r2, "exp3": r3, "exp4": r4, "exp5": r5}
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
