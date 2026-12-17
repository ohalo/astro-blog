# -*- coding: utf-8 -*-
"""Randomized quasi-Monte Carlo with scrambled Sobol nets.

Compares plain MC, unscrambled Sobol, and Owen-scrambled Sobol on integration
tasks drawn from option pricing. Regenerates five figures and results.json
under public/images/randomized-quasi-monte-carlo/. numpy + scipy only.
All numbers are deterministic given the fixed seeds.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, qmc

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "randomized-quasi-monte-carlo")
os.makedirs(_OUT, exist_ok=True)

SEED = 20261217


def price_estimates(d, n_point, method, seed, payoff="asian", scramble_r=1):
    """Return array of price estimates from independent replicates.

    method: 'mc' plain, 'sobol' digital net (one deterministic point set),
            'scrambled' Owen-scrambled Sobol with `scramble_r` replicates.
    """
    S0, K, r, sig, T = 100.0, 100.0, 0.05, 0.2, 1.0
    disc = np.exp(-r * T)
    out = []
    if method == "mc":
        rng = np.random.default_rng(seed)
        reps = scramble_r
        for _ in range(reps):
            z = rng.standard_normal((n_point, d))
            out.append(_price_from_z(z, S0, K, r, sig, T, disc, payoff))
    elif method == "sobol":
        u = qmc.Sobol(d=d, scramble=False, seed=seed).random_base2(
            int(np.log2(n_point)))
        z = norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))
        out.append(_price_from_z(z, S0, K, r, sig, T, disc, payoff))
    else:  # scrambled
        for j in range(scramble_r):
            u = qmc.Sobol(d=d, scramble=True, seed=seed + j).random_base2(
                int(np.log2(n_point)))
            z = norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))
            out.append(_price_from_z(z, S0, K, r, sig, T, disc, payoff))
    return np.array(out)


def _price_from_z(z, S0, K, r, sig, T, disc, payoff):
    dt = T / z.shape[1]
    increments = (r - 0.5 * sig ** 2) * dt + sig * np.sqrt(dt) * z
    logpath = np.log(S0) + np.cumsum(increments, axis=1)
    S = np.exp(logpath)
    if payoff == "asian":
        payoff_v = np.maximum(S.mean(axis=1) - K, 0.0)
    elif payoff == "digital":
        payoff_v = (S[:, -1] > K).astype(float)  # discontinuous
    else:
        raise ValueError(payoff)
    return disc * payoff_v.mean()


def main():
    d = 8
    # analytic-ish reference: very large scrambled sample, fixed seed
    ref = float(np.mean(price_estimates(d, 2 ** 18, "scrambled", SEED + 99,
                                        payoff="asian", scramble_r=8)))

    # ---- experiment 1: convergence RMSE vs N ----
    ns = [2 ** k for k in range(6, 15)]  # 64 .. 16384
    reps = 16
    rmse_mc, rmse_sb, rmse_rq = [], [], []
    for n in ns:
        m = price_estimates(d, n, "mc", SEED + 1, "asian", scramble_r=reps)
        s = price_estimates(d, n, "scrambled", SEED + 2, "asian", scramble_r=reps)
        rmse_mc.append(float(np.sqrt(np.mean((m - ref) ** 2))))
        rmse_rq.append(float(np.sqrt(np.mean((s - ref) ** 2))))
        sb = price_estimates(d, n, "sobol", SEED + 3, "asian")
        rmse_sb.append(float(abs(sb[0] - ref)))

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.loglog(ns, rmse_mc, "o-", color="#D95319", label="plain MC")
    ax.loglog(ns, rmse_sb, "s--", color="#7E7E7E", label="Sobol (no error bar)")
    ax.loglog(ns, rmse_rq, "^-", color="#2878B5", label="scrambled QMC")
    ax.set_xlabel("sample size N"); ax.set_ylabel("RMSE vs reference")
    ax.set_title("Smooth Asian payoff: randomized QMC converges faster")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_convergence.png"), dpi=140)
    plt.close(fig)

    rate_mc = float(np.polyfit(np.log(ns), np.log(rmse_mc), 1)[0])
    rate_rq = float(np.polyfit(np.log(ns[-6:]), np.log(rmse_rq[-6:]), 1)[0])
    speedup = rmse_mc[-1] / rmse_rq[-1]

    # ---- experiment 2: unbiasedness & error bars from scrambling ----
    n2 = 2 ** 12
    estimates = price_estimates(d, n2, "scrambled", SEED + 4, "asian",
                                scramble_r=reps)
    mean_est = float(estimates.mean())
    se_est = float(estimates.std(ddof=1) / np.sqrt(reps))
    ci_lo, ci_hi = mean_est - 1.96 * se_est, mean_est + 1.96 * se_est
    cover = bool(ci_lo <= ref <= ci_hi)
    mc_est = price_estimates(d, n2, "mc", SEED + 5, "asian", scramble_r=reps)
    mc_se = float(mc_est.std(ddof=1) / np.sqrt(reps))

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.scatter(np.arange(1, reps + 1), estimates, color="#2878B5", s=28,
               label="scrambled replicates")
    ax.axhline(ref, color="#D95319", lw=1.6, label="reference = %.4f" % ref)
    ax.axhline(mean_est, color="black", lw=1.0, ls=":", label="mean of replicates")
    ax.fill_between([0, reps + 1], ci_lo, ci_hi, color="#2878B5", alpha=0.12,
                    label="95% CI from scrambling")
    ax.set_xlabel("scramble index"); ax.set_ylabel("price estimate")
    ax.set_title("Randomization gives an unbiased estimate + valid error bar")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_errorbars.png"), dpi=140)
    plt.close(fig)

    # ---- experiment 3: discontinuous payoff erodes the advantage ----
    ref_dig = float(np.mean(price_estimates(d, 2 ** 18, "scrambled", SEED + 99,
                                            payoff="digital", scramble_r=8)))
    ns3 = [2 ** k for k in range(6, 15)]
    dig_mc, dig_rq = [], []
    for n in ns3:
        m = price_estimates(d, n, "mc", SEED + 6, "digital", scramble_r=reps)
        s = price_estimates(d, n, "scrambled", SEED + 7, "digital", scramble_r=reps)
        dig_mc.append(float(np.sqrt(np.mean((m - ref_dig) ** 2))))
        dig_rq.append(float(np.sqrt(np.mean((s - ref_dig) ** 2))))
    speedup_dig = dig_mc[-1] / dig_rq[-1]

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.loglog(ns3, dig_mc, "o-", color="#D95319", label="plain MC")
    ax.loglog(ns3, dig_rq, "^-", color="#2878B5", label="scrambled QMC")
    ax.set_xlabel("sample size N"); ax.set_ylabel("RMSE vs reference")
    ax.set_title("Discontinuous digital payoff: QMC edge shrinks")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_discontinuous.png"), dpi=140)
    plt.close(fig)

    # ---- experiment 4: error bar stabilizes as scrambles accumulate ----
    # The whole point of randomization is a trustworthy standard error. Here
    # we watch the running mean +/- 1.96*SE narrow as replicates pile up, for
    # both scrambled QMC and plain MC at the same N.
    n4 = 2 ** 12
    rmax = 64
    scr64 = price_estimates(d, n4, "scrambled", SEED + 8, "asian",
                            scramble_r=rmax)
    mc64 = price_estimates(d, n4, "mc", SEED + 9, "asian", scramble_r=rmax)
    rs = np.arange(2, rmax + 1)
    def running(x):
        mu = np.array([x[:r].mean() for r in rs])
        se = np.array([x[:r].std(ddof=1) / np.sqrt(r) for r in rs])
        return mu, se
    mu_s, se_s = running(scr64)
    mu_m, se_m = running(mc64)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, mu, se, color, title in [
        (axes[0], mu_s, se_s, "#2878B5", "scrambled QMC"),
        (axes[1], mu_m, se_m, "#D95319", "plain MC"),
    ]:
        ax.plot(rs, mu, color=color, lw=1.3)
        ax.fill_between(rs, mu - 1.96 * se, mu + 1.96 * se,
                        color=color, alpha=0.18)
        ax.axhline(ref, color="grey", ls="--", lw=1)
        ax.set_xlabel("number of replicates"); ax.set_ylabel("running mean +/- 1.96 SE")
        ax.set_title(title + ": error bar narrows")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_errorbar_stability.png"), dpi=140)
    plt.close(fig)
    se_s_last, se_m_last = float(se_s[-1]), float(se_m[-1])

    # ---- experiment 5: convergence rate across dimensions ----
    dims = [4, 8, 16, 32]
    rate_by_dim = []
    for dd in dims:
        rr = []
        for n in [2 ** k for k in range(7, 13)]:
            s = price_estimates(dd, n, "scrambled", SEED + 10 + dd, "asian",
                                scramble_r=reps)
            # reference per dim from large sample
            rf = float(np.mean(price_estimates(dd, 2 ** 17, "scrambled",
                                               SEED + 90 + dd, "asian",
                                               scramble_r=6)))
            rr.append(np.sqrt(np.mean((s - rf) ** 2)))
        rate_by_dim.append(float(np.polyfit(np.log([2 ** k for k in range(7, 13)]),
                                            np.log(rr), 1)[0]))

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.plot(dims, rate_by_dim, "o-", color="#2878B5")
    ax.axhline(-0.5, color="#D95319", ls="--", lw=1, label="MC rate -0.5")
    ax.set_xlabel("dimension d"); ax.set_ylabel("fitted convergence exponent")
    ax.set_title("Higher dimension slows the QMC convergence rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_dimension_rate.png"), dpi=140)
    plt.close(fig)

    results = {
        "reference_asian": ref,
        "convergence": {
            "ns": ns,
            "rmse_mc": rmse_mc,
            "rmse_sobol": rmse_sb,
            "rmse_scrambled": rmse_rq,
            "rate_mc": rate_mc,
            "rate_scrambled": rate_rq,
            "speedup_last": speedup,
        },
        "errorbars": {
            "mean_estimate": mean_est,
            "reference": ref,
            "se_scrambled": se_est,
            "se_mc": mc_se,
            "se_ratio": mc_se / se_est,
            "ci_covers": cover,
            "replicates": reps,
        },
        "discontinuous": {
            "reference_digital": ref_dig,
            "rmse_mc_last": dig_mc[-1],
            "rmse_scrambled_last": dig_rq[-1],
            "speedup_last": speedup_dig,
        },
        "errorbar_stability": {
            "se_scrambled_last": se_s_last,
            "se_mc_last": se_m_last,
            "ratio": se_m_last / se_s_last,
        },
        "dimension_rate": {
            "dims": dims,
            "rates": rate_by_dim,
        },
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
