#!/usr/bin/env python3
"""LIBOR Market Model (BGM): terminal-measure simulation, caplets and swaption.
All numbers are computed deterministically and dumped as one JSON object.
"""
import json
import numpy as np
from scipy.stats import norm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ---------------- model parameters ----------------
SEED = 20261217
N = 5                       # number of forward LIBOR rates
TENOR = 0.5                 # 6-month tenor
M = 8                       # sub-steps per tenor
DT = TENOR / M
NSTEPS = N * M
F0 = np.array([0.0450, 0.0460, 0.0470, 0.0475, 0.0480])   # initial forward curve
SIG = np.array([0.20, 0.20, 0.20, 0.20, 0.20])              # flat vol
RHO_TRUE = 0.60
R_SHORT = 0.045
K_CAP = 0.05
NP_MAIN = 120000
NP_SCAN = 120000
SCAN_RHOS = [0.0, 0.2, 0.4, 0.6, 0.8, 0.95]
IMGDIR = "public/images/libor-market-model-bgm"


def corr_mat(rho):
    """Decaying correlation rho^|i-j| (valid PSD for rho in [0,1])."""
    idx = np.arange(N)
    return rho ** np.abs(idx[:, None] - idx[None, :])


def discount_factors():
    """P(0,T_1) from flat short rate, then bootstrap forwards."""
    p = np.empty(N + 2)
    p[0] = 1.0                       # P(0,T_0)=P(0,0)
    p[1] = np.exp(-R_SHORT * TENOR)  # P(0,T_1)
    for i in range(N):
        p[i + 2] = p[i + 1] / (1.0 + TENOR * F0[i])
    return p


DF = discount_factors()   # DF[k] = P(0,T_k), k=0..N+1

# forward swap rate for swap [T_1, T_{N+1}], used as ATM swaption strike
ANNUITY = TENOR * sum(DF[k + 2] for k in range(N))
S0 = (DF[1] - DF[N + 1]) / ANNUITY
K_SWAP = S0


def black_caplet(i):
    """Black price of caplet on forward i, paid at T_{i+1}."""
    Ti = (i + 1) * TENOR
    f = F0[i]
    s = SIG[i] * np.sqrt(Ti)
    d1 = (np.log(f / K_CAP) + 0.5 * s * s) / s
    d2 = d1 - s
    return DF[i + 2] * TENOR * (f * norm.cdf(d1) - K_CAP * norm.cdf(d2))


BLACK = np.array([black_caplet(i) for i in range(N)])


def simulate(rho, npaths, use_drift, seed, record_curve_at_first=False):
    """Simulate forwards under terminal measure with exp-Euler scheme.

    Returns:
        reset  : (npaths, N) L_i at its own reset T_{i+1}
        curve1 : (npaths, N) full curve L_m(T_1) if requested else None
    """
    rng = np.random.default_rng(seed)
    R = corr_mat(rho)
    chol = np.linalg.cholesky(R)
    Umat = np.triu(R, 1)              # Umat[i,j]=rho_ij for j>i
    sig = SIG[None, :]
    L = np.tile(F0, (npaths, 1))
    reset = np.empty((npaths, N))
    curve1 = None
    if record_curve_at_first:
        curve1 = L.copy()             # t=0; overwrite at first reset below
    for step in range(1, NSTEPS + 1):
        eps = rng.standard_normal((npaths, N))
        Z = eps @ chol.T
        if use_drift:
            u = TENOR * sig * L / (1.0 + TENOR * L)
            drift = -sig * (u @ Umat.T)
        else:
            drift = np.zeros_like(L)
        L = L * np.exp((drift - 0.5 * sig * sig) * DT + sig * np.sqrt(DT) * Z)
        if step % M == 0:
            i = step // M - 1
            reset[:, i] = L[:, i]
            if i == 0 and record_curve_at_first:
                curve1 = L.copy()
    return reset, curve1


def caplet_mc(reset):
    """Correct caplet MC: E[(L_i-K)^+ * prod_{k>i}(1+tenor L_k)]."""
    out = np.empty(N)
    for i in range(N):
        w = np.ones(len(reset))
        for k in range(i + 1, N):
            w *= (1.0 + TENOR * reset[:, k])
        out[i] = DF[N + 1] * TENOR * np.mean(np.maximum(reset[:, i] - K_CAP, 0.0) * w)
    return out


def caplet_mc_wrong(reset):
    """Wrong: driftless forwards but still using terminal numeraire ratio."""
    return caplet_mc(reset)   # same functional; caller passes driftless 'reset'


def swaption_from_curve(curve1):
    """Payer swaption expiring T_1 on swap [T_1,T_{N+1}], strike K_SWAP."""
    disc1 = 1.0 + TENOR * curve1
    pT = np.cumprod(disc1, axis=1)          # pT[:,k]=prod_{m=0..k}(1+tenor L_m)
    P_T_end = pT[:, -1]                     # 1/P(T_1,T_{N+1})
    P_next = np.concatenate([np.ones((len(curve1), 1)), pT[:, :-1]], axis=1)
    # P(T_1,T_{k+1})=1/prod_{m=0..k}(1+tenor L_m)=1/pT[:,k]
    Pk = 1.0 / pT                            # P(T_1,T_{k+1}), k=0..N-1
    annuity1 = TENOR * Pk.sum(axis=1)
    S = (1.0 - 1.0 / P_T_end) / annuity1
    payoff = np.maximum((1.0 - 1.0 / P_T_end) - K_SWAP * annuity1, 0.0)
    price = DF[1] * np.mean(payoff)          # under T_1 measure: P(0,T_1) E^{T1}[payoff]
    return price, S


def mc_se(x):
    return x.std(ddof=1) / np.sqrt(len(x))


def main():
    # ---- main run: correct drift ----
    reset, curve1 = simulate(RHO_TRUE, NP_MAIN, True, SEED, record_curve_at_first=True)
    cap_correct = caplet_mc(reset)

    # ---- wrong run: no drift ----
    reset_nd, _ = simulate(RHO_TRUE, NP_MAIN, False, SEED + 1, record_curve_at_first=False)
    cap_nodrift = caplet_mc(reset_nd)

    # ---- caplet standard errors (correct run) ----
    cap_se = np.empty(N)
    for i in range(N):
        w = np.ones(NP_MAIN)
        for k in range(i + 1, N):
            w *= (1.0 + TENOR * reset[:, k])
        cap_se[i] = DF[N + 1] * TENOR * mc_se(np.maximum(reset[:, i] - K_CAP, 0.0) * w)

    # ---- lognormal check on last forward (martingale under terminal measure) ----
    # L_N is a martingale under the terminal measure, so log(L_T/L_0) has mean
    # -0.5 sigma^2 T. Standardizing by that mean and sigma*sqrt(T) gives N(0,1).
    T_last = N * TENOR
    mu_log = -0.5 * SIG[-1] ** 2 * T_last
    xlast = (np.log(reset[:, -1] / F0[-1]) - mu_log) / (SIG[-1] * np.sqrt(T_last))
    mean_x = float(xlast.mean())
    std_x = float(xlast.std(ddof=1))
    skew_x = float(((xlast - xlast.mean()) ** 3).mean() / xlast.std() ** 3)
    kurt_x = float(((xlast - xlast.mean()) ** 4).mean() / xlast.std() ** 4)
    mean_last = float(reset[:, -1].mean())

    # ---- correlation scan (common random numbers) ----
    cap_scan = []
    swpt_scan = []
    for rho in SCAN_RHOS:
        rs, cv = simulate(rho, NP_SCAN, True, SEED + 100, record_curve_at_first=True)
        cap_scan.append(float(caplet_mc(rs).sum()))
        swpt_scan.append(float(swaption_from_curve(cv)[0]))

    # ---- convergence of first caplet vs path count ----
    ridx = np.random.default_rng(SEED + 7).permutation(NP_MAIN)
    conv_paths = [5000, 10000, 20000, 50000, 100000, 120000]
    conv_err = []
    w0 = np.ones(NP_MAIN)
    for k in range(1, N):
        w0 *= (1.0 + TENOR * reset[:, k])
    payoff0 = DF[N + 1] * TENOR * np.maximum(reset[:, 0] - K_CAP, 0.0) * w0
    for npth in conv_paths:
        est = payoff0[ridx[:npth]].mean()
        conv_err.append(float(est - BLACK[0]))

    result = {
        "black_caplets": [float(v) for v in BLACK],
        "caplet_correct": [float(v) for v in cap_correct],
        "caplet_nodrift": [float(v) for v in cap_nodrift],
        "caplet_mc_se": [float(v) for v in cap_se],
        "caplet_rel_err_pct": [float(100.0 * (c - b) / b) for c, b in zip(cap_correct, BLACK)],
        "nodrift_bias_pct": [float(100.0 * (c - b) / b) for c, b in zip(cap_nodrift, BLACK)],
        "last_forward_mean": mean_last,
        "last_forward_initial": float(F0[-1]),
        "lognormal_mean": mean_x,
        "lognormal_std": std_x,
        "lognormal_skew": skew_x,
        "lognormal_kurt": kurt_x,
        "scan_rhos": SCAN_RHOS,
        "scan_cap": cap_scan,
        "scan_swaption": swpt_scan,
        "forward_swap_rate_s0": float(S0),
        "conv_paths": conv_paths,
        "conv_err": conv_err,
    }

    # ---------------- figures ----------------
    # fig1: forward curve and sample paths
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(np.arange(1, N + 1), F0 * 100, "o-", color="#b2182b", lw=2)
    ax[0].set_title("Initial forward curve")
    ax[0].set_xlabel("Forward index i"); ax[0].set_ylabel("Forward rate (%)")
    ax[0].grid(alpha=0.3)
    for p in range(3):
        rs, _ = simulate(RHO_TRUE, 1, True, SEED + 200 + p)
        times = np.arange(1, N + 1) * TENOR
        ax[1].plot(np.concatenate([[0.0], times]), np.concatenate([[F0[0]], rs[0]]) * 100,
                   marker="o", ms=3, lw=1, label=f"path {p+1}")
    ax[1].plot(np.arange(1, N + 1) * TENOR, F0 * 100, "ks", ms=7, label="initial")
    ax[1].set_title("Reset values along sample paths")
    ax[1].set_xlabel("Time (years)"); ax[1].set_ylabel("Rate (%)")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig1_forward_paths.png", dpi=110); plt.close(fig)

    # fig2: caplet prices correct / Black / no-drift
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(N); w = 0.27
    ax.bar(x - w, BLACK, w, label="Black (exact)", color="#2166ac")
    ax.bar(x, cap_correct, w, yerr=cap_se, capsize=3, label="BGM MC (correct drift)", color="#4d9221")
    ax.bar(x + w, cap_nodrift, w, label="BGM MC (no drift)", color="#b2182b")
    ax.set_xticks(x); ax.set_xticklabels([f"caplet {i+1}" for i in range(N)])
    ax.set_ylabel("Price"); ax.set_title("Caplet prices: correct drift matches Black, dropping drift overprices")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig2_caplet_prices.png", dpi=110); plt.close(fig)

    # fig3: correlation scan - cap invariant, swaption sensitive
    fig, ax1 = plt.subplots(figsize=(9, 4.6))
    ax1.plot(SCAN_RHOS, cap_scan, "o-", color="#2166ac", lw=2, label="Cap price (sum caplets)")
    ax1.set_xlabel("Assumed correlation rho"); ax1.set_ylabel("Cap price", color="#2166ac")
    ax1.tick_params(axis="y", labelcolor="#2166ac"); ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(SCAN_RHOS, swpt_scan, "s-", color="#b2182b", lw=2, label="Payer swaption")
    ax2.set_ylabel("Swaption price", color="#b2182b")
    ax2.tick_params(axis="y", labelcolor="#b2182b")
    ax1.axvline(RHO_TRUE, color="grey", ls="--", lw=1)
    ax1.set_title("Cap is correlation-free; swaption is not (true rho marked)")
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig3_correlation.png", dpi=110); plt.close(fig)

    # fig4: lognormal verification of last forward
    fig, ax = plt.subplots(figsize=(9, 4.6))
    xs = np.linspace(-4, 4, 200)
    ax.hist(xlast, bins=60, density=True, alpha=0.6, color="#4d9221", label="simulated")
    ax.plot(xs, norm.pdf(xs), "k-", lw=1.8, label="standard normal")
    ax.set_xlabel("standardized log forward"); ax.set_ylabel("density")
    ax.set_title(f"Last forward is lognormal: mean={mean_x:.3f}, std={std_x:.3f}, skew={skew_x:.3f}, kurt={kurt_x:.3f}")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig4_lognormal.png", dpi=110); plt.close(fig)

    # fig5: convergence of first caplet error vs paths
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(conv_paths, np.abs(conv_err), "o-", color="#762a83", lw=2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("number of paths"); ax.set_ylabel("|MC price - Black|")
    ax.set_title("First caplet converges to Black as paths grow")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig5_convergence.png", dpi=110); plt.close(fig)

    import os
    os.makedirs(IMGDIR, exist_ok=True)
    with open(f"{IMGDIR}/results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
