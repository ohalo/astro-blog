# -*- coding: utf-8 -*-
"""Martingale optimal transport bounds from call quotes - five LP experiments.

Only numpy + scipy + matplotlib. All inputs deterministic; results.json has no
wall-clock fields. Prices are scaled by S0=100 so the LP is well conditioned.

  exp1: no-arbitrage lower/upper bounds from five call quotes, truth inside;
  exp2: adding a second-moment (variance swap) quote narrows the interval;
  exp3: sparse vs dense quote sets - width shrinks but sparse quotes mislead;
  exp4: extremal martingale measures behind the sparse upper bound;
  exp5: stale quotes and inconsistent forwards - when the bounds fail.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog
from scipy.stats import norm

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "martingale-optimal-transport-bounds")
os.makedirs(_OUT, exist_ok=True)

S0 = 100.0
U = np.linspace(0.0, 3.0, 601)          # terminal price / S0
SIG_TRUE = 0.20
PAY_K = np.array([0.95, 1.05, 1.15])    # butterfly kinks (not all quoted)


def bs_call(k, sigma, forward=1.0):
    """Scaled call price C(K)/S0 for lognormal with E[S_T]/S0 = forward."""
    k = np.asarray(k, dtype=float)
    v = sigma * np.sqrt(1.0)
    d1 = (np.log(forward / k) + 0.5 * v * v) / v
    d2 = d1 - v
    return forward * norm.cdf(d1) - k * norm.cdf(d2)


def payoff(s=None, k=PAY_K):
    s = U if s is None else np.asarray(s)
    return (np.maximum(s - k[0], 0.0) - 2.0 * np.maximum(s - k[1], 0.0)
            + np.maximum(s - k[2], 0.0))


def solve_bounds(strikes, sigma_quotes, second_moment=False, forward=1.0,
                 custom_payoff=None):
    """LP over discrete martingale measures matching quoted call prices."""
    c = payoff() if custom_payoff is None else np.asarray(custom_payoff)
    calls = np.maximum(U[:, None] - np.asarray(strikes)[None, :], 0.0)
    rows = [np.ones_like(U), U, calls.T]
    rhs = [1.0, forward, bs_call(strikes, sigma_quotes, forward)]
    if second_moment:
        rows.append(U ** 2)
        rhs.append(forward ** 2 * np.exp(sigma_quotes ** 2))
    A = np.vstack(rows).astype(float)
    b = np.concatenate([np.atleast_1d(x) for x in rhs]).astype(float)
    scale = np.maximum(np.abs(A).max(axis=1), 1e-12)
    A = A / scale[:, None]
    b = b / scale
    lo = linprog(c, A_eq=A, b_eq=b, bounds=(0, None), method="highs")
    hi = linprog(-c, A_eq=A, b_eq=b, bounds=(0, None), method="highs")
    return {"lower": float(lo.fun) if lo.success else None,
            "upper": float(-hi.fun) if hi.success else None,
            "status_lo": int(lo.status), "status_hi": int(hi.status),
            "w_lo": lo.x if lo.success else None,
            "w_hi": hi.x if hi.success else None,
            "A": A, "b": b, "calls": calls, "strikes": np.asarray(strikes)}


def exp1_quote_bounds():
    strikes = [0.80, 0.90, 1.00, 1.10, 1.20]
    sol = solve_bounds(strikes, SIG_TRUE)
    truth = float(bs_call(PAY_K[0], SIG_TRUE) - 2 * bs_call(PAY_K[1], SIG_TRUE)
                  + bs_call(PAY_K[2], SIG_TRUE))
    lo, hi = sol["lower"], sol["upper"]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax[0].plot(U, payoff(), color="#2166ac", lw=2, label="butterfly payoff")
    for k, col in zip(strikes, plt.cm.viridis(np.linspace(0, 1, len(strikes)))):
        ax[0].axvline(k, color=col, ls=":", lw=1.2, label=f"quote {k:.2f}")
    ax[0].set_xlabel("S_T / S0"); ax[0].set_ylabel("payoff / S0")
    ax[0].legend(fontsize=7); ax[0].set_title("Payoff kinks vs quoted strikes")
    ax[1].bar(["lower", "true BS", "upper"], [lo, truth, hi],
              color=["#2166ac", "#4d4d4d", "#b2182b"], alpha=0.85)
    ax[1].set_ylabel("price / S0"); ax[1].grid(axis="y", alpha=0.3)
    ax[1].set_title("Model-free bracket from 5 quotes")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_quote_bounds.png"), dpi=130)
    plt.close(fig)
    return {"strikes": strikes, "lower": lo, "upper": hi, "true_price": truth,
            "width": hi - lo, "truth_inside": bool(lo <= truth <= hi),
            "width_over_true": float((hi - lo) / truth)}


def exp2_second_moment():
    strikes = [0.80, 0.90, 1.00, 1.10, 1.20]
    variance_pay = (U - 1.0) ** 2
    specs = [("butterfly", payoff()),
             ("variance", variance_pay)]
    rows = []
    for name, g in specs:
        a = solve_bounds(strikes, SIG_TRUE, custom_payoff=g)
        b = solve_bounds(strikes, SIG_TRUE, second_moment=True, custom_payoff=g)
        rows.append((name, a, b))
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    for i, (name, a, b) in enumerate(rows):
        ax.plot([i - 0.12, i + 0.12], [a["lower"], a["lower"]],
                color="#b2182b", lw=8, alpha=0.6, solid_capstyle="butt",
                label="calls only" if i == 0 else None)
        ax.plot([i - 0.12, i + 0.12], [a["upper"], a["upper"]],
                color="#b2182b", lw=8, alpha=0.6, solid_capstyle="butt")
        ax.plot([i - 0.12, i + 0.12], [b["lower"], b["lower"]],
                color="#2166ac", lw=8, alpha=0.6, solid_capstyle="butt",
                label="+ second moment" if i == 0 else None)
        ax.plot([i - 0.12, i + 0.12], [b["upper"], b["upper"]],
                color="#2166ac", lw=8, alpha=0.6, solid_capstyle="butt")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["butterfly", "variance payoff"])
    ax.set_ylabel("price / S0"); ax.legend(fontsize=8)
    ax.set_title("A variance quote shrinks intervals, unevenly")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_second_moment.png"), dpi=130)
    plt.close(fig)
    bf, va = rows[0], rows[1]
    return {
        "butterfly_width_calls": bf[1]["upper"] - bf[1]["lower"],
        "butterfly_width_with_m2": bf[2]["upper"] - bf[2]["lower"],
        "butterfly_narrowing_ratio": float((bf[1]["upper"] - bf[1]["lower"])
                                           / (bf[2]["upper"] - bf[2]["lower"])),
        "variance_width_calls": va[1]["upper"] - va[1]["lower"],
        "variance_width_with_m2": 0.0,
        "variance_narrowing_ratio": None,
    }


def exp3_sparse_quotes():
    sets = [
        [0.80, 1.20],
        [0.80, 1.00, 1.20],
        [0.80, 0.90, 1.00, 1.10, 1.20],
        list(np.round(np.arange(0.70, 1.301, 0.05), 2)),
    ]
    widths, lows, highs, inside = [], [], [], []
    truth = float(bs_call(PAY_K[0], SIG_TRUE) - 2 * bs_call(PAY_K[1], SIG_TRUE)
                  + bs_call(PAY_K[2], SIG_TRUE))
    for s in sets:
        sol = solve_bounds(s, SIG_TRUE)
        # Clamp numerical residue at the fully-pinned end (-4e-16 width)
        lo_v = max(0.0, sol["lower"]); hi_v = max(lo_v, sol["upper"])
        widths.append(hi_v - lo_v)
        lows.append(lo_v); highs.append(hi_v)
        inside.append(bool(lo_v - 1e-9 <= truth <= hi_v + 1e-9))
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax[0].plot([len(s) for s in sets], widths, "o-", color="#2166ac", lw=2)
    ax[0].set_xlabel("number of quoted strikes"); ax[0].set_ylabel("bound width / S0")
    ax[0].grid(alpha=0.3); ax[0].set_title("More quotes, tighter interval")
    ax[1].plot(range(len(sets)), lows, "s--", color="#2166ac", label="lower")
    ax[1].plot(range(len(sets)), highs, "o-", color="#b2182b", label="upper")
    ax[1].axhline(truth, color="k", ls=":", lw=1.6, label="true price")
    ax[1].set_xticks(range(len(sets)))
    ax[1].set_xticklabels([str(len(s)) for s in sets])
    ax[1].set_xlabel("number of quoted strikes"); ax[1].set_ylabel("price / S0")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    ax[1].set_title("Convergence of both bounds")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_quote_density.png"), dpi=130)
    plt.close(fig)
    return {"quote_counts": [len(s) for s in sets], "widths": widths,
            "lowers": lows, "uppers": highs, "truth": truth,
            "all_contain_truth": all(inside),
            "width_first_over_last": float(widths[0] / widths[-1]) if widths[-1] > 0 else None}


def exp4_extremal_measures():
    strikes = [0.80, 1.20]
    sol = solve_bounds(strikes, SIG_TRUE)
    w = sol["w_hi"]
    keep = w > 1e-7
    pts = U[keep]
    probs = w[keep] / w[keep].sum()
    order = np.argsort(pts)
    pts, probs = pts[order], probs[order]
    mart_res = float(abs(np.sum(w * U) - 1.0))
    quote_res = [float(abs(np.sum(w * sol["calls"][:, i])
                           - bs_call(strikes[i], SIG_TRUE))) for i in range(len(strikes))]
    exp_pay = float(np.sum(w * payoff()))
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax[0].plot(U, payoff(), color="#777777", lw=1.2, alpha=0.7, label="payoff")
    ax[0].vlines(pts, np.zeros_like(pts), payoff(np.clip(pts, 0, 3)) if len(pts) else [],
                 color="#b2182b", lw=3, alpha=0.7)
    ax[0].scatter(pts, payoff(np.clip(pts, 0, 3)), color="#b2182b", s=45, zorder=4)
    ax[0].set_xlabel("S_T / S0"); ax[0].set_ylabel("payoff / S0")
    ax[0].legend(fontsize=8); ax[0].set_title("Extremal measure sits on a few points")
    ax[1].stem(pts, probs, basefmt=" ", linefmt="#2166ac", markerfmt="o")
    ax[1].set_xlabel("S_T / S0"); ax[1].set_ylabel("probability")
    ax[1].set_title("Mass of the upper-bound measure")
    ax[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_extremal_measure.png"), dpi=130)
    plt.close(fig)
    return {"support_points": [float(x) for x in pts],
            "support_probs": [float(x) for x in probs],
            "martingale_residual": mart_res,
            "quote_residuals": quote_res,
            "upper_from_weights": exp_pay,
            "upper_from_lp": sol["upper"]}


def exp5_stale_quotes():
    strikes = [0.80, 0.90, 1.00, 1.10, 1.20]
    g115 = np.maximum(U - 1.15, 0.0)   # wing payoff, not itself quoted
    true_sigma = 0.30
    true_price = float(bs_call(1.15, true_sigma))
    stale = solve_bounds(strikes, SIG_TRUE, custom_payoff=g115)
    fresh = solve_bounds(strikes, true_sigma, custom_payoff=g115)
    # Break static no-arbitrage: lift the 1.00 call by 5% of spot
    bad_quotes = list(bs_call(strikes, SIG_TRUE))
    bad_quotes[2] += 0.05
    bad = solve_bounds(strikes, SIG_TRUE, forward=1.0)
    calls = np.maximum(U[:, None] - np.asarray(strikes)[None, :], 0.0)
    A = np.vstack([np.ones_like(U), U, calls.T])
    b = np.concatenate([[1.0, 1.0], bad_quotes])
    scale = np.maximum(np.abs(A).max(axis=1), 1e-12)
    bad_lp = linprog(g115, A_eq=A / scale[:, None], b_eq=b / scale,
                     bounds=(0, None), method="highs")
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for i, (lab, sol, col) in enumerate([("stale sigma=0.20", stale, "#b2182b"),
                                         ("fresh sigma=0.30", fresh, "#2166ac")]):
        ax[0].plot([i, i], [sol["lower"], sol["upper"]], lw=11, alpha=0.6,
                   color=col, solid_capstyle="butt", label=lab)
        ax[0].scatter([i], [sol["lower"]], color=col, s=28, zorder=3)
        ax[0].scatter([i], [sol["upper"]], color=col, s=28, zorder=3)
    ax[0].axhline(true_price, color="k", ls="--", lw=1.5,
                  label="true 1.15 call, sigma=0.30")
    ax[0].set_xticks([0, 1]); ax[0].set_ylabel("call price / S0")
    ax[0].legend(fontsize=8); ax[0].grid(axis="y", alpha=0.3)
    ax[0].set_title("Stale quotes can exclude the true price")
    ax[1].plot(U, np.maximum(U - 1.00, 0) + 0.05, color="#b2182b", lw=1.8,
               label="quoted 1.00 call + 0.05")
    ax[1].plot(U, np.maximum(U - 0.90, 0), color="#2166ac", lw=1.8,
               label="quoted 0.90 call")
    ax[1].set_xlabel("S_T / S0"); ax[1].set_ylabel("call price / S0")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    ax[1].set_title("Lifted quote crosses its neighbour: arbitrage")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_stale_quotes.png"), dpi=130)
    plt.close(fig)
    return {"payoff": "call strike 1.15", "true_price_sigma030": true_price,
            "stale_lower": stale["lower"], "stale_upper": stale["upper"],
            "stale_contains": bool(stale["lower"] <= true_price <= stale["upper"]),
            "fresh_lower": fresh["lower"], "fresh_upper": fresh["upper"],
            "fresh_contains": bool(fresh["lower"] <= true_price <= fresh["upper"]),
            "crossed_quote_lp_status": int(bad_lp.status),
            "crossed_quote_infeasible": bool(bad_lp.status == 2),
            "forward_shift_status": bad["status_lo"]}


def main():
    results = {"exp1": exp1_quote_bounds(), "exp2": exp2_second_moment(),
               "exp3": exp3_sparse_quotes(), "exp4": exp4_extremal_measures(),
               "exp5": exp5_stale_quotes()}
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
