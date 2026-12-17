#!/usr/bin/env python3
"""Constant-product AMM & impermanent loss: LP vs HODL, fee break-even,
concentrated-liquidity range risk. Deterministic computation, one JSON to stdout.
"""
import json
import os
import numpy as np
from scipy.stats import norm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 20261217
P0 = 1.0                      # initial pool price (token_y per token_x)
X0 = 1000.0                   # initial token_x reserve
Y0 = 1000.0                   # initial token_y reserve (k = X0*Y0)
K = X0 * Y0
MU = 0.10                     # real-world drift of price
T = 1.0                       # one year horizon
NPATH = 300000                # Monte Carlo paths
FEE_TIER = 0.003              # 0.30% swap fee

IMGDIR = "public/images/constant-product-amm-impermanent-loss"


def reserves_at_price(P):
    """Constant-product invariant x*y=k, price P=y/x -> x=sqrt(k/P), y=sqrt(kP)."""
    x = np.sqrt(K / P)
    y = np.sqrt(K * P)
    return x, y


def il_closed_form(r):
    """Impermanent loss (relative to HODL) for terminal price ratio r=P1/P0."""
    return 2.0 * np.sqrt(r) / (1.0 + r) - 1.0


def simulate_terminal_prices(sig, n, seed):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n)
    return P0 * np.exp((MU - 0.5 * sig ** 2) * T + sig * np.sqrt(T) * Z)


def lp_value(P):
    """LP mark-to-market in token_y units at price P."""
    x, y = reserves_at_price(P)
    return P * x + y


def hodl_value(P):
    return P * X0 + Y0


def main():
    result = {}

    # ---- 1. closed-form IL at representative price ratios ----
    ratios = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 3.00, 4.00]
    il_cf = [il_closed_form(r) for r in ratios]
    result["il_price_ratios"] = ratios
    result["il_closed_form"] = [float(v) for v in il_cf]
    result["il_at_2x"] = float(il_closed_form(2.0))
    result["il_at_4x"] = float(il_closed_form(4.0))
    result["il_at_half"] = float(il_closed_form(0.5))

    # ---- 2. Monte Carlo verify IL formula: LP/HODL ratio equals 2 sqrt(r)/(1+r) ----
    sig_mc = 0.60
    PT = simulate_terminal_prices(sig_mc, NPATH, SEED)
    rT = PT / P0
    vlp = lp_value(PT)
    vhodl = hodl_value(PT)
    realized_rel = vlp / vhodl - 1.0
    pred_rel = il_closed_form(rT)
    max_gap = float(np.max(np.abs(realized_rel - pred_rel)))
    result["mc_il_max_gap"] = max_gap
    result["mc_sig"] = sig_mc
    result["mc_mean_il"] = float(np.mean(realized_rel))
    assert max_gap < 1e-10, f"IL 公式与模拟不符 {max_gap}"

    # ---- 3. expected IL grows with variance  sigma^2*T/8 ----
    # E[IL] over GBM: integral of IL(r) phi(.). Approx -sigma^2 T /8 for small sigma.
    sig_grid = [0.2, 0.4, 0.6, 0.8, 1.0]
    mean_il_mc = []
    approx_il = []
    for s in sig_grid:
        PTs = simulate_terminal_prices(s, 120000, SEED + 1)
        rs = PTs / P0
        mean_il_mc.append(float(np.mean(il_closed_form(rs))))
        approx_il.append(float(-s ** 2 * T / 8.0))
    result["sig_grid"] = sig_grid
    result["mean_il_mc"] = mean_il_mc
    result["il_var_approx"] = approx_il

    # ---- 4. fee break-even: fee income (linear in sigma via turnover) vs IL (quadratic) ----
    # gross fee yield per year = FEE_TIER * turnover, turnover = kappa*sigma (volume/TVL)
    kappa = 20.0
    sig_fe = np.linspace(0.05, 1.20, 100)
    fee_yield = FEE_TIER * kappa * sig_fe
    il_var = sig_fe ** 2 * T / 8.0
    be_sig = 8.0 * FEE_TIER * kappa / T   # analytic break-even sigma
    result["fee_tier"] = FEE_TIER
    result["turnover_kappa"] = kappa
    result["breakeven_sig"] = float(be_sig)
    result["fee_curve_sig"] = [float(v) for v in sig_fe[::10]]
    result["fee_curve_yield"] = [float(v) for v in fee_yield[::10]]
    result["fee_curve_il"] = [float(v) for v in il_var[::10]]

    # ---- 5. concentrated liquidity: capital efficiency vs range-out probability ----
    # symmetric range [P0(1-c), P0(1+c)]; efficiency = 1/(1-(sqrt(1-c)+1/sqrt(1+c))/2)
    cs = [0.05, 0.10, 0.20, 0.30, 0.50, 0.70]
    eff = []
    p_out = []
    sig_c = 0.60
    for c in cs:
        e = 1.0 / (1.0 - (np.sqrt(1.0 - c) + 1.0 / np.sqrt(1.0 + c)) / 2.0)
        eff.append(float(e))
        lo, hi = P0 * (1.0 - c), P0 * (1.0 + c)
        zlo = (np.log(lo / P0) + 0.5 * sig_c ** 2 * T) / (sig_c * np.sqrt(T))
        zhi = (np.log(hi / P0) + 0.5 * sig_c ** 2 * T) / (sig_c * np.sqrt(T))
        p_out.append(float(norm.cdf(zlo) + 1.0 - norm.cdf(zhi)))
    result["conc_range_c"] = cs
    result["conc_efficiency"] = eff
    result["conc_sig"] = sig_c
    result["conc_p_out"] = p_out
    result["eff_at_10pct"] = eff[1]
    result["p_out_at_10pct"] = p_out[1]
    result["eff_at_20pct"] = eff[2]
    result["p_out_at_20pct"] = p_out[2]

    os.makedirs(IMGDIR, exist_ok=True)
    with open(f"{IMGDIR}/results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result))

    # ---------------- figures ----------------
    # fig1: IL curve
    fig, ax = plt.subplots(figsize=(9, 4.8))
    rr = np.linspace(0.25, 4.0, 400)
    ax.plot(rr, il_closed_form(rr) * 100, lw=2.2, color="#2166ac")
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(1, color="grey", ls="--", lw=0.8)
    for r0 in [0.5, 2.0, 4.0]:
        ax.plot(r0, il_closed_form(r0) * 100, "o", color="#b2182b")
        ax.annotate(f"r={r0:g}: {il_closed_form(r0)*100:.1f}%",
                    (r0, il_closed_form(r0) * 100), textcoords="offset points",
                    xytext=(6, 6), fontsize=9)
    ax.set_xlabel("terminal price ratio  r = P1/P0")
    ax.set_ylabel("impermanent loss vs HODL (%)")
    ax.set_title("Divergence loss depends only on terminal price ratio")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig1_il_curve.png", dpi=110); plt.close(fig)

    # fig2: expected IL vs sigma, MC vs variance approximation
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(sig_grid, np.array(mean_il_mc) * 100, "o-", lw=2, color="#2166ac", label="Monte Carlo E[IL]")
    ax.plot(sig_grid, np.array(approx_il) * 100, "s--", lw=2, color="#b2182b", label="-sigma^2 T / 8")
    ax.set_xlabel("annual volatility sigma"); ax.set_ylabel("expected IL (%)")
    ax.set_title("Divergence loss grows with realized variance")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig2_variance_growth.png", dpi=110); plt.close(fig)

    # fig3: fee break-even
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(sig_fe, fee_yield, lw=2.2, color="#4d9221", label="fee yield = 0.3% x 20 sigma")
    ax.plot(sig_fe, il_var, lw=2.2, color="#b2182b", label="IL = sigma^2 / 8")
    ax.axvline(be_sig, color="k", ls="--", lw=1)
    ax.annotate(f"break-even sigma={be_sig:.2f}", (be_sig, 0.05),
                textcoords="offset points", xytext=(6, 0), fontsize=9)
    ax.set_xlabel("annual volatility sigma"); ax.set_ylabel("annual rate")
    ax.set_title("Fee income is linear in volatility, IL is quadratic")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig3_fee_breakeven.png", dpi=110); plt.close(fig)

    # fig4: concentrated liquidity efficiency vs out probability
    fig, ax1 = plt.subplots(figsize=(9, 4.8))
    ax1.plot(cs, eff, "o-", lw=2, color="#2166ac", label="capital efficiency")
    ax1.set_xlabel("range half-width c (range = P0[1-c, 1+c])")
    ax1.set_ylabel("capital efficiency (x)", color="#2166ac")
    ax2 = ax1.twinx()
    ax2.plot(cs, p_out, "s--", lw=2, color="#b2182b", label="P(exit range)")
    ax2.set_ylabel("P(price exits range)", color="#b2182b")
    ax1.set_title("Narrower range = more efficiency, more exit risk (sigma=0.6)")
    ax1.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig4_concentrated_range.png", dpi=110); plt.close(fig)

    # fig5: one sample path, LP vs HODL
    rng = np.random.default_rng(SEED + 7)
    nstep = 252
    dt = T / nstep
    sig_path = 0.60
    Z = rng.standard_normal(nstep)
    logP = np.log(P0) + np.cumsum((MU - 0.5 * sig_path ** 2) * dt + sig_path * np.sqrt(dt) * Z)
    Ppath = np.exp(logP)
    lp = lp_value(Ppath) / lp_value(P0)
    hodl = hodl_value(Ppath) / hodl_value(P0)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(Ppath, lp, lw=2, color="#2166ac", label="LP value (relative)")
    ax.plot(Ppath, hodl, lw=2, color="#b2182b", label="HODL value (relative)")
    ax.axhline(1, color="grey", lw=0.8)
    ax.set_xlabel("simulated price P"); ax.set_ylabel("value / initial")
    ax.set_title("LP always trails HODL when price diverges")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig5_path_lp_vs_hodl.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
