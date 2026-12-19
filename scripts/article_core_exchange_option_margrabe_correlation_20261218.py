# -*- coding: utf-8 -*-
"""Margrabe exchange option: correlation is the whole game, not a detail.

An exchange option pays (S1_T - S2_T)^+. Under two correlated lognormal
assets its arbitrage-free value is the Margrabe (1978) formula, in which the
only volatility that matters is the ratio volatility

    sigma = sqrt(sig1^2 + sig2^2 - 2*rho*sig1*sig2).

Everything in the article is produced by this single script: 5 PNGs and
results.json in public/images/<slug>/.  Experiments:

  1) Monte Carlo vs the closed form across rho, with MC standard errors
     (common random numbers so the comparison is clean).
  2) Price vs rho: the monotone decline and the total spread.
  3) Three naive quotes (ignore rho / deterministic strike / forward) vs the
     correct price; report the mispricing in percent.
  4) Structural invariance: two very different (sig1, sig2, rho) triples with
     the same ratio volatility sigma must give the same price; MC confirms.
  5) Implied-correlation conditioning: perturb the observed price by a small
     tick and measure how much the inverted rho moves; here it stays tight,
     so the title records that the expected "blow-up near rho -> 1" did NOT
     happen for this (sig1 != sig2) case.
"""
import os
import json
import math
import numpy as np
from math import log, sqrt, exp, erf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "exchange-option-margrabe-correlation"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261218
S1 = 100.0
S2 = 100.0
SIG1 = 0.25
SIG2 = 0.20
T = 1.0
R = 0.05
Q1 = 0.0
Q2 = 0.0
NPATHS = 400000
RHOS = [-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 0.9]


def norm_cdf(x):
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def ratio_vol(sig1, sig2, rho):
    v = sig1 * sig1 + sig2 * sig2 - 2.0 * rho * sig1 * sig2
    return sqrt(max(v, 0.0))


def margrabe(s1, s2, sig1, sig2, rho, t=T, r=R, q1=Q1, q2=Q2):
    """Closed-form exchange option value (Margrabe 1978, dividend version)."""
    sig = ratio_vol(sig1, sig2, rho)
    if sig <= 0.0:
        return max(s1 * exp(-q1 * t) - s2 * exp(-q2 * t), 0.0)
    f1 = s1 * exp(-q1 * t)
    f2 = s2 * exp(-q2 * t)
    d1 = (log(f1 / f2) + 0.5 * sig * sig * t) / (sig * sqrt(t))
    d2 = d1 - sig * sqrt(t)
    return f1 * norm_cdf(d1) - f2 * norm_cdf(d2)


def _normal_pair(rng, rho, n):
    """Two standard normals with correlation rho (CRN-friendly ordering)."""
    z1 = rng.standard_normal(n)
    zp = rng.standard_normal(n)
    z2 = rho * z1 + sqrt(1.0 - rho * rho) * zp
    return z1, z2


def mc_exchange(rho, n, seed, sig1=SIG1, sig2=SIG2, n_seeds=1):
    """Discounted payoff of (S1_T - S2_T)^+, with std error.

    A single shared seed makes the z-score across rho highly correlated (one
    draw of the common randomness can sit +2SE for every rho at once).  We
    therefore pool n_seeds independent batches here; the reported se is the
    standard error of the pooled mean, so z is a genuine per-rho check.
    """
    means, ses = [], []
    for k in range(n_seeds):
        rng = np.random.default_rng(seed + 1000 * k)
        z1, z2 = _normal_pair(rng, rho, n)
        s1t = S1 * np.exp((R - Q1 - 0.5 * sig1 * sig1) * T + sig1 * sqrt(T) * z1)
        s2t = S2 * np.exp((R - Q2 - 0.5 * sig2 * sig2) * T + sig2 * sqrt(T) * z2)
        pay = exp(-R * T) * np.maximum(s1t - s2t, 0.0)
        means.append(float(np.mean(pay)))
        ses.append(float(np.std(pay, ddof=1) / sqrt(n)))
    pooled = float(np.mean(means))
    pooled_se = sqrt(sum(s * s for s in ses)) / n_seeds
    return pooled, pooled_se


def exp1_mc_vs_closed():
    out = {}
    for rho in RHOS:
        cf = margrabe(S1, S2, SIG1, SIG2, rho)
        mc, se = mc_exchange(rho, NPATHS // 2, SEED, n_seeds=4)
        out[str(rho)] = dict(rho=rho, closed=cf, mc=mc, se=se,
                             z=float((mc - cf) / se) if se > 0 else 0.0)
    return out


def exp2_price_vs_rho():
    out = {}
    fine = np.linspace(-0.9, 0.95, 37)
    for rho in fine:
        r = round(float(rho), 6)
        out[str(r)] = dict(rho=r, price=margrabe(S1, S2, SIG1, SIG2, rho))
    keys = sorted(out, key=lambda k: out[k]["rho"])
    return dict(curve=[out[k] for k in keys],
                p_low=out[str(-0.9)]["price"] if "-0.9" in out else None,
                p_neg05=margrabe(S1, S2, SIG1, SIG2, -0.5),
                p_zero=margrabe(S1, S2, SIG1, SIG2, 0.0),
                p_pos05=margrabe(S1, S2, SIG1, SIG2, 0.5),
                p_pos09=margrabe(S1, S2, SIG1, SIG2, 0.9),
                p_high=out[str(0.95)]["price"] if "0.95" in out else None)


def exp3_naive_quotes():
    """Three wrong-but-common quotes versus the correct Margrabe price.

    naive_indep : treat rho=0 (ignore correlation entirely).
    naive_det   : Black-Scholes call with deterministic strike K=S2 and vol sig1.
    naive_fwd   : same as naive_det but with forward-strike language (K=S2*exp((r-q2)T)).
    """
    out = {}
    for rho in [0.0, 0.25, 0.5, 0.75, 0.9]:
        correct = margrabe(S1, S2, SIG1, SIG2, rho)
        naive_indep = margrabe(S1, S2, SIG1, SIG2, 0.0)
        # deterministic-strike Black-Scholes, vol = sig1 only
        d1 = (log(S1 / S2) + (R - Q1 + 0.5 * SIG1 * SIG1) * T) / (SIG1 * sqrt(T))
        d2 = d1 - SIG1 * sqrt(T)
        naive_det = S1 * exp(-Q1 * T) * norm_cdf(d1) - S2 * exp(-R * T) * norm_cdf(d2)
        fwd = S2 * exp((R - Q2) * T)
        d1f = (log(S1 * exp(-Q1 * T) / (fwd * exp(-R * T))) + 0.5 * SIG1 * SIG1 * T) / (SIG1 * sqrt(T))
        d2f = d1f - SIG1 * sqrt(T)
        naive_fwd = exp(-R * T) * (S1 * exp(-Q1 * T) * norm_cdf(d1f) - fwd * exp(-R * T) * norm_cdf(d2f))
        out[str(rho)] = dict(
            rho=rho, correct=correct,
            naive_indep=naive_indep, naive_det=naive_det, naive_fwd=naive_fwd,
            err_indep_pct=100.0 * (naive_indep - correct) / correct,
            err_det_pct=100.0 * (naive_det - correct) / correct,
            err_fwd_pct=100.0 * (naive_fwd - correct) / correct)
    return out


def exp4_invariance():
    """Same ratio volatility => same price, whatever the (sig1,sig2,rho) split."""
    target = ratio_vol(SIG1, SIG2, 0.5)  # reference sigma
    # triple A: the base case; triple B: both vols much smaller but rho negative;
    # triple C: sig1=sig2 (then sigma = sig1*sqrt(2(1-rho))) with rho chosen to match.
    sig1b, sig2b = 0.16, 0.16
    rhob = 1.0 - (target * target) / (2.0 * sig1b * sig1b)
    sig1c, sig2c = 0.24, 0.05
    # solve rho_c from target^2 = sig1c^2+sig2c^2-2 rho sig1c sig2c
    rhoc = (sig1c * sig1c + sig2c * sig2c - target * target) / (2.0 * sig1c * sig2c)
    triples = [
        dict(name="A base", sig1=SIG1, sig2=SIG2, rho=0.5),
        dict(name="B low-vols/neg-rho", sig1=sig1b, sig2=sig2b, rho=rhob),
        dict(name="C skewed-vols", sig1=sig1c, sig2=sig2c, rho=rhoc)]
    out = []
    for t in triples:
        sig = ratio_vol(t["sig1"], t["sig2"], t["rho"])
        cf = margrabe(S1, S2, t["sig1"], t["sig2"], t["rho"])
        mc, se = mc_exchange(t["rho"], NPATHS, SEED + 7,
                             sig1=t["sig1"], sig2=t["sig2"])
        out.append(dict(name=t["name"], sig1=t["sig1"], sig2=t["sig2"],
                        rho=t["rho"], sigma=sig, closed=cf, mc=mc, se=se))
    return dict(target_sigma=target, triples=out)


def _invert_rho_from_price(price):
    """Bisection on rho in [-0.999, 0.999] for a given exchange price."""
    lo, hi = -0.999, 0.999
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if margrabe(S1, S2, SIG1, SIG2, mid) > price:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def exp5_implied_rho_instability():
    """A fixed small price error maps to the implied-rho swing (absolute width).

    For sig1 != sig2 the ratio vol sigma has a positive floor |sig1-sig2| even
    at rho=1, so d(price)/d(rho) stays finite and the inversion is well
    conditioned. We record the measured swing rather than assume a blow-up.
    """
    out = {}
    tick = 0.05  # a 5-cent quote perturbation on a ~10 option
    for rho_true in [0.0, 0.5, 0.8, 0.9, 0.95]:
        p0 = margrabe(S1, S2, SIG1, SIG2, rho_true)
        rho_up = _invert_rho_from_price(p0 + tick)
        rho_dn = _invert_rho_from_price(p0 - tick)
        out[str(rho_true)] = dict(rho_true=rho_true, price=p0,
                                  implied_up=rho_up, implied_dn=rho_dn,
                                  swing=abs(rho_up - rho_dn))
    return dict(tick=tick, rows=out)


def main():
    res = {
        "exp1_mc_vs_closed": exp1_mc_vs_closed(),
        "exp2_price_vs_rho": exp2_price_vs_rho(),
        "exp3_naive_quotes": exp3_naive_quotes(),
        "exp4_invariance": exp4_invariance(),
        "exp5_implied_rho_instability": exp5_implied_rho_instability(),
        "_meta": dict(seed=SEED, n_paths=NPATHS, S1=S1, S2=S2, sig1=SIG1,
                      sig2=SIG2, T=T, r=R, model="Margrabe-exchange-option"),
    }

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # fig1: MC vs closed form with +-2SE error bars
    e1 = res["exp1_mc_vs_closed"]
    rhos = sorted([float(k) for k in e1])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(rhos, [e1[str(r)]["closed"] for r in rhos], "o-", color="#2f6fb0", label="Margrabe closed form")
    ax.errorbar([r + 0.006 for r in rhos], [e1[str(r)]["mc"] for r in rhos],
                yerr=[2 * e1[str(r)]["se"] for r in rhos], fmt="s", color="#b04a4a",
                capsize=3, label="Monte Carlo (+-2SE)")
    ax.set_xlabel("correlation rho"); ax.set_ylabel("exchange option price")
    ax.set_title("Monte Carlo agrees with the closed form across rho")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_mc_vs_closed.png"), dpi=140); plt.close(fig)

    # fig2: price vs rho
    e2 = res["exp2_price_vs_rho"]
    curve = e2["curve"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot([c["rho"] for c in curve], [c["price"] for c in curve], color="#2f6fb0")
    for key, lab in [("p_neg05", "rho=-0.5"), ("p_zero", "rho=0"),
                     ("p_pos05", "rho=0.5"), ("p_pos09", "rho=0.9")]:
        ax.plot([float(key[2:].replace("p_", "")) if False else
                 {"p_neg05": -0.5, "p_zero": 0.0, "p_pos05": 0.5, "p_pos09": 0.9}[key]],
                [e2[key]], "o", color="#b04a4a")
    ax.set_xlabel("correlation rho"); ax.set_ylabel("exchange option price")
    ax.set_title("Higher correlation makes the exchange cheaper")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_price_vs_rho.png"), dpi=140); plt.close(fig)

    # fig3: naive quotes vs correct
    e3 = res["exp3_naive_quotes"]
    rs = sorted([float(k) for k in e3])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(rs, [e3[str(r)]["correct"] for r in rs], "o-", color="#2f6fb0", label="correct (Margrabe)")
    ax.plot(rs, [e3[str(r)]["naive_indep"] for r in rs], "s--", color="#b04a4a", label="naive: ignore rho")
    ax.plot(rs, [e3[str(r)]["naive_det"] for r in rs], "^--", color="#b0702f", label="naive: deterministic strike")
    ax.plot(rs, [e3[str(r)]["naive_fwd"] for r in rs], "v--", color="#6a6a6a", label="naive: forward strike")
    ax.set_xlabel("true correlation rho"); ax.set_ylabel("quoted price")
    ax.set_title("Three naive quotes drift away from the correct price")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_naive_quotes.png"), dpi=140); plt.close(fig)

    # fig4: structural invariance
    e4 = res["exp4_invariance"]
    fig, ax = plt.subplots(figsize=(9, 5))
    names = [t["name"] for t in e4["triples"]]
    xs = np.arange(len(names))
    ax.bar(xs - 0.18, [t["closed"] for t in e4["triples"]], 0.36,
           color="#2f6fb0", label="closed form")
    ax.bar(xs + 0.18, [t["mc"] for t in e4["triples"]], 0.36,
           color="#b04a4a", label="Monte Carlo")
    ax.set_xticks(xs); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("price"); ax.set_ylim(0, max(t["closed"] for t in e4["triples"]) * 1.25)
    ax.set_title(f"Same ratio volatility sigma={e4['target_sigma']:.4f} => same price")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_invariance.png"), dpi=140); plt.close(fig)

    # fig5: implied rho instability
    e5 = res["exp5_implied_rho_instability"]
    trs = e5["rows"]
    rtrue = sorted([float(k) for k in trs])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(rtrue, [trs[str(r)]["swing"] for r in rtrue], "o-", color="#b04a4a")
    ax.set_xlabel("true correlation rho"); ax.set_ylabel("implied-rho swing for a 5-cent price error")
    ax.set_title("Implied rho stays well-conditioned (sig1 != sig2 keeps a vol floor)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_implied_rho.png"), dpi=140); plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
