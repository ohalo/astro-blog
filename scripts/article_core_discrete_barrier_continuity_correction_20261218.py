# -*- coding: utf-8 -*-
"""Discrete barrier options and the Broadie-Glasserman-Kou (1997) continuity correction.

All numbers come from this script. Running it:
  1) computes the continuous down-and-out call by reflection-principle closed form;
  2) prices the same option under discrete monitoring by Monte Carlo with common
     random numbers across monitoring frequencies (quarterly -> daily);
  3) shows the discrete-minus-continuous bias scales like sqrt(dt);
  4) applies the BGK shifted barrier H*exp(-beta*sigma*sqrt(dt), beta=0.5826) and
     measures the error reduction;
  5) sweeps beta (confirming the optimum near 0.5826) and the barrier distance.

Writes 5 PNGs and results.json into public/images/<slug>/.
"""
import os
import json
import math
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "discrete-barrier-continuity-correction"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261218
S0 = 100.0
K = 100.0
H = 90.0
R = 0.05
SIGMA = 0.20
T = 1.0
STEPS = 2520          # fine grid; monitoring subsets are drawn from this path
NPATHS = 100000
BLOCK = 10000
MONITORS = [4, 12, 21, 63, 126, 252]   # points per year (all < STEPS)

try:
    from scipy.special import zeta as _zeta
    BETA_BGK = float(-_zeta(0.5) / math.sqrt(2.0 * math.pi))   # = 0.582597...
except Exception:
    BETA_BGK = 0.582597


def bigN(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def down_out_closed(strike=K, barrier=H, s0=S0):
    """Continuous down-and-out call, H<min(s0,strike), no dividend (Haug)."""
    sig2 = SIGMA ** 2
    lam = (R + 0.5 * sig2) / sig2
    sT = SIGMA * math.sqrt(T)
    d1 = (math.log(s0 / strike) + (R + 0.5 * sig2) * T) / sT
    d2 = d1 - sT
    d3 = (math.log(barrier ** 2 / (s0 * strike)) + (R + 0.5 * sig2) * T) / sT
    d4 = d3 - sT
    disc = math.exp(-R * T)
    vanilla = s0 * bigN(d1) - strike * disc * bigN(d2)
    h_s = barrier / s0
    do = vanilla - s0 * (h_s ** (2 * lam)) * bigN(d3) + strike * disc * (h_s ** (2 * lam - 2)) * bigN(d4)
    di = s0 * (h_s ** (2 * lam)) * bigN(d3) - strike * disc * (h_s ** (2 * lam - 2)) * bigN(d4)
    return do, di, vanilla


def _simulate_discrete(barrier=H, strike=K, s0=S0, monitors=MONITORS, beta=None):
    """Shared fine-grid paths; price down-and-out under discrete monitoring.

    Returns dict m -> (mc_price, corrected_price). CRN across all m.
    """
    rng = np.random.default_rng(SEED)
    dt = T / STEPS
    drift = (R - 0.5 * SIGMA ** 2) * dt
    vol = SIGMA * math.sqrt(dt)
    disc = math.exp(-R * T)
    idx_map = {}
    for m in monitors:
        idx = np.unique(np.round(np.linspace(0, STEPS, m + 1)).astype(int))
        idx_map[m] = idx
    acc = {m: [0.0, 0.0] for m in monitors}
    n_done = 0
    while n_done < NPATHS:
        nb = min(BLOCK, NPATHS - n_done)
        z = rng.standard_normal((nb, STEPS))
        logpath = math.log(s0) + np.cumsum(drift + vol * z, axis=1)
        logpath = np.concatenate([np.full((nb, 1), math.log(s0)), logpath], axis=1)  # (nb, STEPS+1)
        ST = np.exp(logpath[:, -1])
        payoff = disc * np.maximum(ST - strike, 0.0)
        for m in monitors:
            mn = logpath[:, idx_map[m]].min(axis=1)
            alive = mn > math.log(barrier)
            mc = float(np.mean(payoff * alive))
            # BGK corrected price from closed form with shifted barrier
            if beta is None:
                corr = float("nan")
            else:
                heff = barrier * math.exp(-beta * SIGMA * math.sqrt(T / m))
                corr = down_out_closed(strike=strike, barrier=heff, s0=s0)[0]
            acc[m][0] += mc * nb
            acc[m][1] += corr * nb
        n_done += nb
    return {m: dict(mc=acc[m][0] / NPATHS, corrected=acc[m][1] / NPATHS) for m in monitors}


def exp1_closed_form():
    do, di, vanilla = down_out_closed()
    # parity: down-in + down-out == vanilla (algebraic identity of the two closed forms)
    return dict(down_out=do, down_in=di, vanilla=vanilla,
                parity_gap=float(di + do - vanilla),
                H=H, S0=S0, K=K, beta_bgk=BETA_BGK)


def exp2_discrete_bias():
    sim = _simulate_discrete(beta=None)
    do_c, _, _ = down_out_closed()
    out = {}
    for m in MONITORS:
        mc = sim[m]["mc"]
        out[str(m)] = dict(mc=mc, continuous=do_c, bias=mc - do_c,
                           rel_bias=(mc - do_c) / do_c,
                           sqrt_dt=math.sqrt(T / m))
    # Richardson-style regression: price = a + b*sqrt(dt), intercept ~ continuous
    xs = np.array([out[str(m)]["sqrt_dt"] for m in MONITORS])
    ys = np.array([out[str(m)]["mc"] for m in MONITORS])
    slope, intercept = np.polyfit(xs, ys, 1)
    return dict(curve=out, fit_slope=float(slope), fit_intercept=float(intercept),
                continuous=do_c, intercept_gap=float(intercept - do_c))


def exp3_beta_sensitivity():
    """At monthly monitoring, find beta minimizing |closed(heff) - discrete MC|."""
    target = _simulate_discrete(monitors=[12], beta=None)[12]["mc"]
    betas = [0.0, 0.2, 0.4, 0.5826, 0.7, 1.0, 1.3]
    out = {}
    for b in betas:
        heff = H * math.exp(-b * SIGMA * math.sqrt(T / 12))
        price = down_out_closed(barrier=heff)[0]
        out[str(b)] = dict(beta=b, heff=heff, price=price, abs_err=abs(price - target))
    best = min(out.items(), key=lambda kv: kv[1]["abs_err"])
    return dict(m=12, discrete_mc=target, curve=out,
                best_beta=float(best[1]["beta"]), bgk_beta=BETA_BGK)


def exp4_barrier_sweep():
    """BGK correction across barrier distances at monthly monitoring."""
    out = {}
    target_sim = {h: _simulate_discrete(barrier=h, monitors=[12], beta=None)[12]["mc"]
                  for h in (80.0, 85.0, 90.0, 95.0, 97.0)}
    for h in (80.0, 85.0, 90.0, 95.0, 97.0):
        do_c = down_out_closed(barrier=h)[0]
        heff = h * math.exp(-BETA_BGK * SIGMA * math.sqrt(T / 12))
        corr = down_out_closed(barrier=heff)[0]
        mc = target_sim[h]
        out[str(int(h))] = dict(H=h, mc=mc, continuous=do_c, corrected=corr,
                                err_raw=abs(do_c - mc), err_corrected=abs(corr - mc))
    return out


def main():
    res = dict(
        config=dict(SEED=SEED, S0=S0, K=K, H=H, R=R, SIGMA=SIGMA, T=T,
                    STEPS=STEPS, NPATHS=NPATHS, BLOCK=BLOCK,
                    MONITORS=MONITORS, beta_bgk=BETA_BGK),
        closed_form=exp1_closed_form(),
        discrete_bias=exp2_discrete_bias(),
        beta_sensitivity=exp3_beta_sensitivity(),
        barrier_sweep=exp4_barrier_sweep(),
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    cf = res["closed_form"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(["down-in", "down-out"], [cf["down_in"], cf["down_out"]],
           color=["#2f8f5b", "#b0702f"])
    ax.axhline(cf["vanilla"], color="black", ls=":", label=f"vanilla {cf['vanilla']:.4f}")
    ax.set_ylabel("call price"); ax.set_title(f"Split of vanilla call (parity gap {cf['parity_gap']:.2e})")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_closed_form.png"), dpi=140); plt.close(fig)

    db = res["discrete_bias"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ms = MONITORS
    ax.plot(ms, [db["curve"][str(m)]["mc"] for m in ms], "o-", color="#b04a4a", label="discrete MC")
    ax.axhline(db["continuous"], color="black", ls="--", label=f"continuous {db['continuous']:.4f}")
    ax.plot(ms, [db["fit_intercept"] + db["fit_slope"] * math.sqrt(T / m) for m in ms],
            "s--", color="#2f6fb0", label="fit a+b*sqrt(dt)")
    ax.set_xscale("log"); ax.set_xlabel("monitorings per year"); ax.set_ylabel("down-out price")
    ax.set_title("Discrete monitoring prices the knock-out higher"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_discrete_bias.png"), dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(ms)); w = 0.38
    ax.bar(x - w / 2, [db["curve"][str(m)]["bias"] for m in ms], w, color="#b04a4a", label="raw bias (MC - continuous)")
    heff_prices = {m: down_out_closed(barrier=H * math.exp(-BETA_BGK * SIGMA * math.sqrt(T / m)))[0] for m in ms}
    ax.bar(x + w / 2, [heff_prices[m] - db["curve"][str(m)]["mc"] for m in ms], w,
           color="#2f8f5b", label="BGK-corrected error")
    ax.set_xticks(x); ax.set_xticklabels([str(m) for m in ms]); ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("monitorings per year"); ax.set_ylabel("price error")
    ax.set_title("BGK shift removes most of the discrete-monitoring bias"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_correction.png"), dpi=140); plt.close(fig)

    bs = res["beta_sensitivity"]
    betas = [0.0, 0.2, 0.4, 0.5826, 0.7, 1.0, 1.3]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(betas, [bs["curve"][str(b)]["abs_err"] for b in betas], "o-", color="#2f6fb0")
    ax.axvline(BETA_BGK, color="black", ls=":", label=f"BGK beta={BETA_BGK:.4f}")
    ax.axvline(bs["best_beta"], color="#b04a4a", ls="--", label=f"MC optimum {bs['best_beta']:.2f}")
    ax.set_xlabel("beta (shift coefficient)"); ax.set_ylabel("|corrected - discrete MC|")
    ax.set_title("Error is minimized near the theoretical beta"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_beta_sensitivity.png"), dpi=140); plt.close(fig)

    sw = res["barrier_sweep"]
    hs = [80, 85, 90, 95, 97]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(hs, [sw[str(h)]["err_raw"] for h in hs], "s--", color="#b04a4a", label="raw error")
    ax.plot(hs, [sw[str(h)]["err_corrected"] for h in hs], "o-", color="#2f8f5b", label="BGK-corrected error")
    ax.set_xlabel("barrier H"); ax.set_ylabel("absolute price error")
    ax.set_title("Correction stays effective across barrier distances"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_barrier_sweep.png"), dpi=140); plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
