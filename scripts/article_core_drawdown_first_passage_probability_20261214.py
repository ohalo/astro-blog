# -*- coding: utf-8 -*-
"""Drawdown probability vs reflection lower bound, bridge conditioning,
regime-switching volatility and first-passage time. Regenerates five figures
and results.json in public/images/drawdown-first-passage-probability/.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "drawdown-first-passage-probability")
os.makedirs(_OUT, exist_ok=True)

SEED = 20261214
SIG = 0.20
T = 1.0
DLEVELS = [0.10, 0.20, 0.30]
BARRIERS = [-np.log(1.0 - d) for d in DLEVELS]


def reflection_lower(b, sig=SIG, horizon=T):
    return float(2.0 * (1.0 - norm.cdf(b / (sig * np.sqrt(horizon)))))


def paths(npath, nstep, mu, sig, horizon, seed):
    rng = np.random.default_rng(seed)
    dt = horizon / nstep
    inc = rng.normal(mu * dt, sig * np.sqrt(dt), size=(npath, nstep))
    x = np.concatenate([np.zeros((npath, 1)), np.cumsum(inc, axis=1)], axis=1)
    peak = np.maximum.accumulate(x, axis=1)
    return x, peak, peak - x


def run_barriers():
    _, _, dd = paths(40000, 252, 0.0, SIG, T, SEED + 1)
    rows = []
    for d, b in zip(DLEVELS, BARRIERS):
        rows.append({
            "drawdown": d, "barrier_log": b,
            "reflection_lower": reflection_lower(b),
            "monte_carlo_max": float(np.mean(dd.max(axis=1) >= b)),
            "monte_carlo_terminal": float(np.mean(dd[:, -1] >= b)),
        })
    return rows


def run_drift():
    b = BARRIERS[1]
    rows = []
    for i, mu in enumerate([0.08, 0.04, 0.0, -0.04, -0.08]):
        _, _, dd = paths(40000, 252, mu, SIG, T, SEED + 10 + i)
        rows.append({"mu": mu, "mc_max": float(np.mean(dd.max(axis=1) >= b)),
                     "mc_terminal": float(np.mean(dd[:, -1] >= b))})
    return rows


def run_bridge():
    b = BARRIERS[1]
    x, peak, dd = paths(30000, 1008, 0.0, SIG, T, SEED + 20)
    xT = x[:, -1]
    rows = []
    for lo, hi in [(-0.25, -0.15), (-0.15, -0.05), (-0.05, 0.05),
                   (0.05, 0.15), (0.15, 0.25)]:
        sel = (xT >= lo) & (xT < hi)
        w0 = 0.5 * (lo + hi)
        a = w0 + b
        formula = 1.0 if a <= 0.0 else float(np.exp(-2.0 * a * b / (SIG ** 2 * T)))
        rows.append({
            "w0": w0, "n": int(sel.sum()), "formula": formula,
            "mc_terminal": float(np.mean(dd[sel, -1] >= b)),
            "mc_max": float(np.mean(dd[sel].max(axis=1) >= b)),
        })
    return rows, float(np.mean(dd[:, -1] >= b)), float(np.mean(dd.max(axis=1) >= b))


def run_regime():
    b = BARRIERS[1]
    npath, nstep = 40000, 252
    rng = np.random.default_rng(SEED + 30)
    state = np.zeros(npath, dtype=int)
    vol = np.zeros((npath, nstep))
    for i in range(nstep):
        vol[:, i] = np.where(state == 0, 0.12, 0.45)
        u = rng.random(npath)
        # low -> high with p=0.02; high -> high with p=0.95
        state = np.where(state == 0, (u < 0.02).astype(int), (u >= 0.05).astype(int))
    dt = T / nstep
    inc = rng.normal(0.0, 1.0, size=(npath, nstep)) * vol * np.sqrt(dt)
    x = np.concatenate([np.zeros((npath, 1)), np.cumsum(inc, axis=1)], axis=1)
    peak = np.maximum.accumulate(x, axis=1)
    drawdown = peak - x
    dd = drawdown.max(axis=1)
    avg = float(np.mean(vol))
    rms = float(np.sqrt(np.mean(vol ** 2)))
    p_low, p_high = 0.02, 0.05
    f_high = p_low / (p_low + p_high)
    stat_rms = float(np.sqrt(f_high * 0.45 ** 2 + (1 - f_high) * 0.12 ** 2))
    return {
        "mc_max": float(np.mean(dd >= b)),
        "avg_vol": avg, "rms_vol": rms, "stationary_rms": stat_rms,
        "lower_avg": reflection_lower(b, avg),
        "lower_rms": reflection_lower(b, rms),
        "lower_stationary": reflection_lower(b, stat_rms),
        "lower_high": reflection_lower(b, 0.45),
        "high_state_fraction": float(np.mean(vol == 0.45)),
    }


def run_first_passage():
    b = BARRIERS[1]
    horizon, nstep, npath = 5.0, 1260, 30000
    rng = np.random.default_rng(SEED + 40)
    dt = horizon / nstep
    inc = rng.normal(0.0, SIG * np.sqrt(dt), size=(npath, nstep))
    x = np.concatenate([np.zeros((npath, 1)), np.cumsum(inc, axis=1)], axis=1)
    hit = x <= -b
    idx = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, 0)
    times = idx * dt
    cdf = []
    for t in [0.25, 0.5, 1.0, 2.0, 3.0, 5.0]:
        cdf.append({"t": t,
                    "empirical": float(np.mean((times > 0) & (times <= t))),
                    "theory": reflection_lower(b, SIG, t)})
    hit5 = times[(times > 0) & (times <= 5.0)]
    hit2 = times[(times > 0) & (times <= 2.0)]
    p5 = reflection_lower(b, SIG, 5.0)
    # conditional median: solve 2(1-Phi(b/(sig*sqrt(t)))) = 0.5 * p5
    z = norm.ppf(1.0 - 0.25 * p5)
    median_theory = (b / (SIG * z)) ** 2
    return {
        "cdf": cdf,
        "median_empirical": float(np.median(hit5)),
        "median_theory_conditional": float(median_theory),
        "mean_hit_by_2": float(np.mean(hit2)),
        "mean_hit_by_5": float(np.mean(hit5)),
        "hit_fraction_5": float(len(hit5) / npath),
    }


def main():
    barriers = run_barriers()
    drift = run_drift()
    bridge, bridge_term, bridge_max = run_bridge()
    regime = run_regime()
    fp = run_first_passage()
    res = {
        "barriers": barriers,
        "drift": drift,
        "bridge": bridge,
        "bridge_overall_terminal": bridge_term,
        "bridge_overall_max": bridge_max,
        "regime": regime,
        "first_passage": fp,
    }

    # fig1: lower bound vs actual max drawdown
    fig, ax = plt.subplots(figsize=(8, 4.6))
    xs = np.arange(len(barriers))
    w = 0.26
    ax.bar(xs - w, [r["reflection_lower"] for r in barriers], w, color="#2980b9", label="reflection lower bound")
    ax.bar(xs, [r["monte_carlo_terminal"] for r in barriers], w, color="#f39c12", label="terminal DD (MC)")
    ax.bar(xs + w, [r["monte_carlo_max"] for r in barriers], w, color="#c0392b", label="max DD (MC)")
    ax.set_xticks(xs)
    ax.set_xticklabels(["10%", "20%", "30%"])
    ax.set_xlabel("drawdown level")
    ax.set_ylabel("probability over 1 year")
    ax.set_title("Reflection formula is a lower bound, not the max-drawdown probability")
    ax.legend()
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_lower_bound.png"), dpi=140)
    plt.close(fig)

    # fig2: drift
    fig, ax = plt.subplots(figsize=(8, 4.6))
    mus = [r["mu"] for r in drift]
    ax.plot(mus, [r["mc_max"] for r in drift], "o-", color="#c0392b", label="max DD (MC)")
    ax.plot(mus, [r["mc_terminal"] for r in drift], "s--", color="#f39c12", label="terminal DD (MC)")
    ax.axhline(barriers[1]["reflection_lower"], color="#2980b9", ls=":", label="zero-drift lower bound")
    ax.set_xlabel("log-price drift mu")
    ax.set_ylabel("probability of 20% drawdown")
    ax.set_title("Drift moves the drawdown probability; the bound does not")
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_drift.png"), dpi=140)
    plt.close(fig)

    # fig3: bridge conditioning
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ws = np.linspace(-0.3, 0.3, 121)
    curve = [1.0 if w + BARRIERS[1] <= 0 else float(np.exp(-2 * (w + BARRIERS[1]) * BARRIERS[1] / SIG ** 2)) for w in ws]
    ax.plot(ws, curve, color="#2980b9", lw=2, label="bridge formula (terminal DD)")
    ax.plot([r["w0"] for r in bridge], [r["mc_terminal"] for r in bridge], "o", color="#f39c12", ms=7, label="MC terminal DD")
    ax.plot([r["w0"] for r in bridge], [r["mc_max"] for r in bridge], "s", color="#c0392b", ms=7, label="MC max DD")
    ax.set_xlabel("terminal log return w")
    ax.set_ylabel("P(drawdown >= 20% | terminal w)")
    ax.set_title("Brownian bridge: knowing the endpoint fixes terminal DD, not max DD")
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_bridge.png"), dpi=140)
    plt.close(fig)

    # fig4: regime switching
    fig, ax = plt.subplots(figsize=(8, 4.6))
    labels = ["true\nMC", "avg vol\n%.3f" % regime["avg_vol"], "RMS vol\n%.3f" % regime["rms_vol"],
              "stationary\n%.3f" % regime["stationary_rms"], "high vol\n0.450"]
    vals = [regime["mc_max"], regime["lower_avg"], regime["lower_rms"],
            regime["lower_stationary"], regime["lower_high"]]
    ax.bar(range(5), vals, color=["#c0392b", "#95a5a6", "#95a5a6", "#95a5a6", "#2980b9"])
    for i, v in enumerate(vals):
        ax.text(i, v + .015, "%.3f" % v, ha="center", fontsize=9)
    ax.set_xticks(range(5))
    ax.set_xticklabels(labels)
    ax.set_ylabel("probability of 20% max drawdown")
    ax.set_title("Regime switching: clustered high volatility dominates drawdown")
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_regime.png"), dpi=140)
    plt.close(fig)

    # fig5: first passage CDF
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ts = [r["t"] for r in fp["cdf"]]
    ax.plot(ts, [r["theory"] for r in fp["cdf"]], "o-", color="#2980b9", label="reflection theory")
    ax.plot(ts, [r["empirical"] for r in fp["cdf"]], "s--", color="#c0392b", label="Monte Carlo (daily grid)")
    ax.axvline(fp["median_theory_conditional"], color="#2980b9", ls=":", alpha=.7)
    ax.axvline(fp["median_empirical"], color="#c0392b", ls=":", alpha=.7)
    ax.set_xlabel("horizon t (years)")
    ax.set_ylabel("P(first touch of -20% by t)")
    ax.set_title("First passage: P=%.3f over 5y, conditional median %.2f vs %.2f years"
                 % (fp["hit_fraction_5"], fp["median_theory_conditional"], fp["median_empirical"]))
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_first_passage.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
