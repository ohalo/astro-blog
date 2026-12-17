#!/usr/bin/env python3
"""Quantile hedging (Folmer-Leukert): maximize success probability under capital
constraint. Deterministic computation, one JSON object to stdout.
"""
import json
import numpy as np
from scipy.stats import norm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ---------------- market parameters ----------------
SEED = 20261217
S0 = 100.0
R = 0.05
SIG = 0.25
T = 1.0
K = 100.0                     # ATM call
NP = 400000                   # Monte Carlo paths
MU_REAL = 0.08                # real-world drift

IMGDIR = "public/images/quantile-hedging-contingent-claim"


def simulate(seed, mu):
    """Simulate ST under a measure with log-return drift mu."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(NP)
    ST = S0 * np.exp((mu - 0.5 * SIG ** 2) * T + SIG * np.sqrt(T) * Z)
    return ST, Z


def bs_call_price(S, K, r, sig, T):
    s = sig * np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sig ** 2) * T) / s
    d2 = d1 - s
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def delta0_call():
    s = SIG * np.sqrt(T)
    d1 = (np.log(S0 / K) + (R + 0.5 * SIG ** 2) * T) / s
    return float(norm.cdf(d1))


def quantile_success(ST_real, ST_q, capital, d0):
    """Folmer-Leukert: max P(A) s.t. cost of H*1_A <= capital.

    Optimal set A = {H <= c}. Choose threshold c from the risk-neutral paths:
    rank H ascending, cumulate risk-neutral cost e^{-rT}*H/N until it exhausts
    capital. Then evaluate success P(A) on the physical paths (H_real <= c),
    and report the realized risk-neutral cost on the selected RN paths.
    """
    Hq = np.maximum(ST_q - K, 0.0)
    df = np.exp(-R * T)
    order = np.argsort(Hq, kind="stable")
    Hs = Hq[order]
    cost_cum = df * np.cumsum(Hs) / NP
    n_sel = int(np.searchsorted(cost_cum, capital))
    n_sel = min(max(n_sel, 0), NP)
    c = float(Hs[n_sel - 1]) if n_sel > 0 else 0.0
    realized_cost = df * Hs[:n_sel].sum() / NP
    # physical success: fraction of real paths whose payoff <= c
    Hp = np.maximum(ST_real - K, 0.0)
    success_prob = float(np.mean(Hp <= c + 1e-12))
    # naive static delta hedge: wealth = capital + d0*(ST - S0)
    W = capital + d0 * (ST_real - S0)
    prob_naive = float(np.mean(W >= Hp))
    return success_prob, prob_naive, c, float(realized_cost)


def main():
    ST_q, _ = simulate(SEED, R)
    ST_p, _ = simulate(SEED + 1, MU_REAL)

    bs_price = bs_call_price(S0, K, R, SIG, T)
    super_price = bs_price
    d0 = delta0_call()

    caps_frac = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00]
    prob_q = []
    prob_naive = []
    realized_costs = []
    thresholds = []

    for frac in caps_frac:
        capital = frac * super_price
        p, pn, c, cost = quantile_success(ST_p, ST_q, capital, d0)
        prob_q.append(p)
        prob_naive.append(pn)
        realized_costs.append(cost)
        thresholds.append(c)

    idx05 = caps_frac.index(0.50)
    c05 = thresholds[idx05]
    H_q = np.maximum(ST_q - K, 0.0)
    H_p = np.maximum(ST_p - K, 0.0)
    p_rn05 = float(np.mean(H_q <= c05 + 1e-12))
    p_phys05 = float(np.mean(H_p <= c05 + 1e-12))

    result = {
        "bs_price": float(bs_price),
        "superhedge_price": float(super_price),
        "delta0": d0,
        "mu_real": MU_REAL,
        "caps_frac": caps_frac,
        "prob_quantile": prob_q,
        "prob_naive": prob_naive,
        "realized_cost": realized_costs,
        "threshold_H": thresholds,
        "p_phys_05": p_phys05,
        "p_rn_05": p_rn05,
        "n_paths": NP,
    }

    import os
    os.makedirs(IMGDIR, exist_ok=True)
    with open(f"{IMGDIR}/results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result))

    # ---------------- figures ----------------
    # fig1: payoff and success set at 50% capital
    fig, ax = plt.subplots(figsize=(9, 4.6))
    xs = np.linspace(60, 170, 300)
    ax.plot(xs, np.maximum(xs - K, 0), color="#2166ac", lw=2, label="payoff H")
    c_st = K + c05
    ax.axvspan(60, c_st, color="#4d9221", alpha=0.2, label=f"success ST<={c_st:.1f}")
    ax.axvline(c_st, color="#b2182b", ls="--", lw=1.5, label=f"c-ST={c_st:.1f}")
    ax.set_xlabel("ST"); ax.set_ylabel("payoff")
    ax.set_title("Quantile hedge: success set at 50% of superhedging cost")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig1_success_set.png", dpi=110); plt.close(fig)

    # fig2: success probability vs capital
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(caps_frac, prob_q, "o-", color="#4d9221", lw=2, label="quantile hedge (physical)")
    ax.plot(caps_frac, prob_naive, "s--", color="#b2182b", lw=2, label="static delta hedge")
    ax.plot([0, 1], [0, 1], "k:", lw=1, label="y=x reference")
    ax.set_xlabel("capital / superhedging price"); ax.set_ylabel("success probability")
    ax.set_title("Quantile hedge maximizes success at every capital level")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig2_success_vs_capital.png", dpi=110); plt.close(fig)

    # fig3: realized cost matches capital
    fig, ax = plt.subplots(figsize=(9, 4.6))
    target = [f*super_price for f in caps_frac]
    ax.plot(target, realized_costs, "o", color="#2166ac", label="realized cost")
    ax.plot(target, target, "k--", lw=1, label="target capital")
    ax.set_xlabel("target capital"); ax.set_ylabel("realized claim cost")
    ax.set_title("Cost of modified claim matches the capital budget")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig3_cost.png", dpi=110); plt.close(fig)

    # fig4: threshold H vs capital
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(caps_frac, thresholds, "o-", color="#762a83", lw=2)
    ax.set_xlabel("capital / superhedging price"); ax.set_ylabel("success threshold on H")
    ax.set_title("More capital admits higher-payoff states into success set")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig4_threshold.png", dpi=110); plt.close(fig)

    # fig5: physical vs risk-neutral success at 50% capital
    fig, ax = plt.subplots(figsize=(9, 4.6))
    labels = ["risk-neutral", "physical (mu=8%)"]
    vals = [p_rn05, p_phys05]
    bars = ax.bar(labels, vals, color=["#2166ac", "#4d9221"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylabel("P(success)"); ax.set_title("Physical success differs from risk-neutral at 50% capital")
    ax.set_ylim(0, 1.05); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig5_rn_vs_physical.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
