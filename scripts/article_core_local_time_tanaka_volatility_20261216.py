# -*- coding: utf-8 -*-
"""Local time, Tanaka formula, and Dupire local volatility experiment."""
import json
import math
import os

import numpy as np
from scipy.stats import norm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "public", "images", "local-time-tanaka-volatility")
os.makedirs(IMG, exist_ok=True)

R, SIG, T, S0 = 0.05, 0.20, 1.0, 100.0


def theory_expected_local_time(a, t=1.0):
    """E[L_t^a] for a standard Brownian motion (local time w.r.t. quadratic variation)."""
    return math.sqrt(2.0 * t / math.pi) * math.exp(-a * a / (2.0 * t)) \
        - 2.0 * abs(a) * norm.cdf(-abs(a) / math.sqrt(t))


def simulate_bm_paths(n_paths, n_steps, t=1.0, seed=20261216):
    rng = np.random.default_rng(seed)
    dt = t / n_steps
    dW = rng.standard_normal((n_paths, n_steps)) * math.sqrt(dt)
    W = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(dW, axis=1)], axis=1)
    return W, dt


def occupation_local_time(W, dt, a, eps):
    """Estimate L_T^a via (1/2eps) * integral of indicator(|W_s-a|<eps) ds."""
    return (np.abs(W - a) < eps).sum(axis=1) * dt / (2.0 * eps)


def bs_call(K, t=T, sig=SIG):
    d1 = (math.log(S0 / K) + (R + 0.5 * sig * sig) * t) / (sig * math.sqrt(t))
    d2 = d1 - sig * math.sqrt(t)
    return S0 * norm.cdf(d1) - K * math.exp(-R * t) * norm.cdf(d2)


def main():
    res = {}

    # Experiment 1: occupation-time estimate of Brownian local time across levels
    W, dt = simulate_bm_paths(3000, 2000)
    levels = [0.0, 0.25, 0.5, 0.75, 1.0]
    eps = 0.05
    est_means, theory = [], []
    for a in levels:
        lt = occupation_local_time(W, dt, a, eps)
        est_means.append(float(lt.mean()))
        theory.append(theory_expected_local_time(a))
    res["lt_est_a0"] = est_means[0]
    res["lt_theory_a0"] = theory[0]
    res["lt_est_a05"] = est_means[2]
    res["lt_theory_a05"] = theory[2]
    res["lt_max_rel_err"] = max(
        abs(e - t) / t for e, t in zip(est_means, theory) if t > 1e-3
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(levels, theory, "o-", color="#c0392b", label="theory E[L_1^a]")
    ax.plot(levels, est_means, "s--", color="#2980b9", label="occupation estimate")
    ax.set_xlabel("level a")
    ax.set_ylabel("local time L_1^a")
    ax.set_title("Brownian local time across levels")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig1_local_time_levels.png"), dpi=130)
    plt.close(fig)

    # Experiment 2: Tanaka identity pathwise verification
    a = 0.3
    W2, dt2 = simulate_bm_paths(2000, 2000, seed=777)
    sgn = np.sign(W2[:, :-1] - a)
    stochastic_int = (sgn * np.diff(W2, axis=1)).sum(axis=1)
    lt_occ = occupation_local_time(W2, dt2, a, eps)
    tanaka_residual = np.abs(W2[:, -1] - a) - abs(a) - stochastic_int
    res["tanaka_mean_residual"] = float(tanaka_residual.mean())
    res["tanaka_mean_local_time"] = float(lt_occ.mean())
    res["tanaka_mean_abs_gap"] = float(np.mean(np.abs(tanaka_residual - lt_occ)))
    res["tanaka_corr"] = float(np.corrcoef(tanaka_residual, lt_occ)[0, 1])

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.scatter(lt_occ[::6], tanaka_residual[::6], s=12, alpha=0.5, color="#2980b9")
    lim = max(lt_occ.max(), tanaka_residual.max()) * 1.1
    ax.plot([0, lim], [0, lim], "k--", lw=1.5)
    ax.set_xlabel("occupation-time L_1^a")
    ax.set_ylabel("Tanaka residual |W-a|-|a|-integral")
    ax.set_title("Tanaka identity: residual = local time")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig2_tanaka_identity.png"), dpi=130)
    plt.close(fig)

    # Experiment 3: bandwidth eps controls the occupation-time bias (fixed fine grid)
    W3, dt3 = simulate_bm_paths(2500, 4000, seed=321)
    eps_grid = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32]
    bias = []
    for e in eps_grid:
        est = occupation_local_time(W3, dt3, 0.0, e).mean()
        bias.append(abs(est - theory[0]))
    res["lt_bias_eps001"] = float(bias[0])
    res["lt_bias_eps032"] = float(bias[-1])

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.loglog(eps_grid, bias, "o-", color="#c0392b", label="|estimate - theory|")
    ax.loglog(eps_grid, [bias[0] * (e / eps_grid[0]) for e in eps_grid],
              ":", color="grey", label="linear in eps guide")
    ax.set_xlabel("occupation bandwidth eps")
    ax.set_ylabel("absolute bias")
    ax.set_title("Local time bias is set by bandwidth, not grid")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig3_discretization_bias.png"), dpi=130)
    plt.close(fig)

    # Experiment 4: Breeden-Litzenberger risk-neutral density from call prices
    Ks = np.linspace(70.0, 130.0, 200)
    h = 0.5
    c_up = np.array([bs_call(k + h) for k in Ks])
    c_dn = np.array([bs_call(k - h) for k in Ks])
    c_mid = np.array([bs_call(k) for k in Ks])
    second = (c_up - 2.0 * c_mid + c_dn) / (h * h)
    density = math.exp(R * T) * second
    true_dens = norm.pdf(np.log(Ks / S0), (R - 0.5 * SIG * SIG) * T, SIG * math.sqrt(T)) / Ks

    # add quote noise to show how second derivative amplifies it
    rng = np.random.default_rng(2026)
    noisy = c_mid + rng.normal(0.0, 0.02, size=Ks.size)
    noise_second = (np.array([bs_call(k + h) for k in Ks])
                    - 2.0 * noisy
                    + np.array([bs_call(k - h) for k in Ks])) / (h * h)
    noisy_dens = math.exp(R * T) * noise_second
    res["bl_max_abs_err_clean"] = float(np.max(np.abs(density - true_dens)))
    res["bl_noise_std"] = float(noisy_dens.std())

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(Ks, true_dens, color="black", lw=2, label="true lognormal density")
    ax.plot(Ks, density, "--", color="#c0392b", label="2nd diff of clean price")
    ax.plot(Ks, noisy_dens, color="#2980b9", alpha=0.6, label="2nd diff + quote noise")
    ax.set_xlabel("strike K")
    ax.set_ylabel("risk-neutral density")
    ax.set_title("Breeden-Litzenberger: second derivative amplifies noise")
    ax.set_ylim(0, max(0.06, true_dens.max() * 1.5))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig4_breeden_litzenberger.png"), dpi=130)
    plt.close(fig)

    # Experiment 5: Dupire local volatility from a BS surface, and noise sensitivity
    # sigma_loc^2 = 2( dC/dT + r K dC/dK ) / ( K^2 d2C/d2K )   (q=0)
    K0, hK, hT = 100.0, 0.75, 0.02
    cT = (bs_call(K0, T + hT) - bs_call(K0, T - hT)) / (2.0 * hT)
    cK = (bs_call(K0 + hK) - bs_call(K0 - hK)) / (2.0 * hK)
    cKK = (bs_call(K0 + hK) - 2.0 * bs_call(K0) + bs_call(K0 - hK)) / (hK * hK)
    sigma_loc_sq = 2.0 * (cT + R * K0 * cK) / (K0 * K0 * cKK)
    sigma_loc = math.sqrt(sigma_loc_sq)
    res["dupire_sigma_loc"] = float(sigma_loc)
    res["dupire_true_sigma"] = SIG
    res["dupire_abs_err"] = float(abs(sigma_loc - SIG))

    # noise sweep: perturb the three strikes used in the second derivative
    noise_levels = [0.0, 0.0002, 0.0005, 0.001, 0.002]
    rr = np.random.default_rng(42)
    z = rr.standard_normal(3)
    lv_noise = []
    for nl in noise_levels:
        cp = bs_call(K0 + hK) + z[0] * nl
        cm = bs_call(K0 - hK) + z[1] * nl
        c0p = bs_call(K0) + z[2] * nl
        cKKn = (cp - 2.0 * c0p + cm) / (hK * hK)
        sq = 2.0 * (cT + R * K0 * cK) / (K0 * K0 * cKKn)
        lv_noise.append(math.sqrt(sq) if sq > 0 else 0.0)
    res["dupire_sigma_noise_0002"] = float(lv_noise[1])
    res["dupire_sigma_noise_0005"] = float(lv_noise[2])

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(noise_levels, lv_noise, "o-", color="#c0392b")
    ax.axhline(SIG, color="grey", ls="--", label="true sigma")
    ax.set_xlabel("quote noise (price units)")
    ax.set_ylabel("Dupire implied local vol")
    ax.set_title("Dupire inversion is fragile to quote noise")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig5_dupire_noise.png"), dpi=130)
    plt.close(fig)

    with open(os.path.join(IMG, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
