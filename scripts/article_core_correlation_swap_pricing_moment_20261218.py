# -*- coding: utf-8 -*-
"""Correlation swap pricing is a moment problem, not a point estimate.

A correlation swap pays N*(rho_realized - K) where rho_realized is the
Pearson correlation of two return series sampled over the contract period.
The naive strike K = rho_true is NOT fair: the sample correlation is a
biased estimator, E[r] ~ rho - rho(1-rho^2)/(2n) for bivariate normal data,
so a swap struck at rho_true has a systematically negative expected payoff
to the receiver. Everything here is produced by this single script: 5 PNGs
and results.json in public/images/<slug>/.  Experiments:

  1) Finite-sample bias E[r] - rho vs n, against the 1/(2n) analytic approximation.
  2) Sampling distribution of r: skew and the Fisher-z normalisation.
  3) Expected correlation-swap payoff when struck at the true rho (the bias).
  4) Heavy tails (Student-t) inflate the bias versus the Gaussian case.
  5) A moment-corrected strike K = analytic E[r] removes the bias: check E[payoff]~0.
"""
import os
import json
import math
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "correlation-swap-pricing-moment"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261218
NS = [5, 10, 20, 40, 60, 120, 250]
RHO = 0.6
N_MC = 200000  # Monte Carlo draws of the correlation estimator per setting


def pearson_rows(rng, n, rho, n_paths, df=None):
    """Simulate n-paths samples of n pairs with correlation rho; return Pearson r.

    For df=None the innovations are standard normal. For a finite df the
    common/independent shocks are drawn from a Student-t with that df and
    rescaled to unit variance, so the linear correlation is still rho but the
    marginals are heavy-tailed.
    """
    out = np.empty(n_paths, dtype=float)
    # chunk to bound memory: n_paths x n arrays
    done = 0
    while done < n_paths:
        m = min(20000, n_paths - done)
        z1 = rng.standard_normal((m, n))
        zp = rng.standard_normal((m, n))
        if df is not None:
            # t with unit variance: t_df / sqrt(df/(df-2))
            scale = math.sqrt(df / (df - 2.0))
            z1 = rng.standard_t(df, size=(m, n)) / scale
            zp = rng.standard_t(df, size=(m, n)) / scale
        z2 = rho * z1 + math.sqrt(1.0 - rho * rho) * zp
        # Pearson correlation along axis=1
        c1 = z1 - z1.mean(axis=1, keepdims=True)
        c2 = z2 - z2.mean(axis=1, keepdims=True)
        num = (c1 * c2).sum(axis=1)
        den = np.sqrt((c1 * c1).sum(axis=1) * (c2 * c2).sum(axis=1))
        out[done:done + m] = num / den
        done += m
    return out


def analytic_mean_r(rho, n):
    """E[r] ~ rho - rho(1-rho^2)/(2n) for bivariate normal Pearson r."""
    return rho - rho * (1.0 - rho * rho) / (2.0 * n)


def exp1_bias_vs_n():
    rng = np.random.default_rng(SEED)
    out = {}
    for n in NS:
        r = pearson_rows(rng, n, RHO, N_MC)
        out[str(n)] = dict(n=n, rho=RHO, mean_r=float(np.mean(r)),
                           bias=float(np.mean(r) - RHO),
                           analytic=float(analytic_mean_r(RHO, n)),
                           sd=float(np.std(r, ddof=1)))
    return out


def exp2_distribution():
    """Skew of r and the Fisher-z normalisation at n=20, rho=0.6."""
    rng = np.random.default_rng(SEED + 1)
    n = 20
    r = pearson_rows(rng, n, RHO, N_MC)
    z = 0.5 * np.log((1.0 + r) / (1.0 - r))
    # skew = E[(x-mean)^3]/sd^3
    def skew(x):
        c = x - x.mean()
        return float(np.mean(c ** 3) / np.mean(c ** 2) ** 1.5)
    # theoretical Fisher-z mean and sd
    z_mean_theory = 0.5 * math.log((1 + RHO) / (1 - RHO)) + RHO / (2 * (n - 1))
    z_sd_theory = 1.0 / math.sqrt(n - 3)
    return dict(n=n, rho=RHO,
                r_mean=float(np.mean(r)), r_sd=float(np.std(r, ddof=1)),
                r_skew=skew(r),
                z_mean=float(np.mean(z)), z_sd=float(np.std(z, ddof=1)),
                z_mean_theory=z_mean_theory, z_sd_theory=z_sd_theory,
                z_skew=skew(z))


def exp3_swap_payoff_bias():
    """Expected payoff to the receiver of a correlation swap struck at rho_true."""
    rng = np.random.default_rng(SEED + 2)
    out = {}
    notional = 1.0
    for n in NS:
        r = pearson_rows(rng, n, RHO, N_MC)
        payoff = notional * (r - RHO)  # K = rho_true
        se = float(np.std(payoff, ddof=1) / math.sqrt(N_MC))
        out[str(n)] = dict(n=n, expected_payoff=float(np.mean(payoff)),
                           se=se, t=float(np.mean(payoff) / se))
    return out


def exp4_heavy_tails():
    """Compare E[r]-rho at n=20 under normal vs Student-t(5), rho=0.6."""
    out = {}
    n = 20
    for df in [None, 10, 5, 3]:
        rng = np.random.default_rng(SEED + int(df or 0))
        r = pearson_rows(rng, n, RHO, N_MC, df=df)
        key = "normal" if df is None else f"t{df}"
        out[key] = dict(df=df, mean_r=float(np.mean(r)),
                        bias=float(np.mean(r) - RHO),
                        sd=float(np.std(r, ddof=1)))
    return out


def exp5_corrected_strike():
    """Set K = analytic E[r]; verify E[payoff] ~ 0 for several n and rho."""
    rng = np.random.default_rng(SEED + 3)
    out = {}
    for rho in [0.3, 0.6, 0.9]:
        for n in [10, 20, 60]:
            r = pearson_rows(rng, n, rho, N_MC)
            k_naive = rho
            k_corr = analytic_mean_r(rho, n)
            pay_naive = r - k_naive
            pay_corr = r - k_corr
            out[f"rho{rho}_n{n}"] = dict(rho=rho, n=n, k_naive=k_naive,
                k_corrected=k_corr,
                e_pay_naive=float(np.mean(pay_naive)),
                e_pay_corrected=float(np.mean(pay_corr)),
                se=float(np.std(pay_corr, ddof=1) / math.sqrt(N_MC)))
    return out


def main():
    res = {
        "exp1_bias_vs_n": exp1_bias_vs_n(),
        "exp2_distribution": exp2_distribution(),
        "exp3_swap_payoff_bias": exp3_swap_payoff_bias(),
        "exp4_heavy_tails": exp4_heavy_tails(),
        "exp5_corrected_strike": exp5_corrected_strike(),
        "_meta": dict(seed=SEED, rho=RHO, n_mc=N_MC, ns=NS,
                      model="correlation-swap-moment"),
    }

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # fig1: bias vs n, MC vs analytic
    e1 = res["exp1_bias_vs_n"]
    ns = sorted([int(k) for k in e1])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ns, [e1[str(n)]["bias"] for n in ns], "o-", color="#b04a4a", label="MC E[r]-rho")
    ax.plot(ns, [e1[str(n)]["analytic"] for n in ns], "s--", color="#2f6fb0", label="analytic -rho(1-rho^2)/(2n)")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("sample size n"); ax.set_ylabel("E[r] - rho")
    ax.set_title("Sample correlation is biased low (rho=0.6)")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_bias_vs_n.png"), dpi=140); plt.close(fig)

    # fig2: distribution of r vs Fisher z
    e2 = res["exp2_distribution"]
    rng = np.random.default_rng(SEED + 1)
    r = pearson_rows(rng, 20, RHO, 50000)
    z = 0.5 * np.log((1 + r) / (1 - r))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].hist(r, bins=60, color="#b04a4a", alpha=0.8)
    axes[0].axvline(RHO, color="black", ls="--", label=f"rho={RHO}")
    axes[0].set_title(f"raw r: skew={e2['r_skew']:.3f}")
    axes[0].legend()
    axes[1].hist(z, bins=60, color="#2f6fb0", alpha=0.8)
    axes[1].axvline(e2["z_mean_theory"], color="black", ls="--", label="Fisher-z theory")
    axes[1].set_title(f"Fisher z: skew={e2['z_skew']:.3f}")
    axes[1].legend()
    fig.suptitle("Fisher-z removes the skew of the correlation estimator (n=20)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_fisher_z.png"), dpi=140); plt.close(fig)

    # fig3: expected swap payoff struck at true rho
    e3 = res["exp3_swap_payoff_bias"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar([str(n) for n in ns], [e3[str(n)]["expected_payoff"] for n in ns],
           color="#b04a4a")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("sample size n"); ax.set_ylabel("E[payoff] to receiver")
    ax.set_title("Swap struck at rho_true has negative expected payoff")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_swap_payoff_bias.png"), dpi=140); plt.close(fig)

    # fig4: heavy tails inflate the bias
    e4 = res["exp4_heavy_tails"]
    keys = ["normal", "t10", "t5", "t3"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(keys, [e4[k]["bias"] for k in keys], color="#b0702f")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("innovation distribution"); ax.set_ylabel("E[r] - rho")
    ax.set_title("Heavy tails make the correlation bias more negative (n=20)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_heavy_tails.png"), dpi=140); plt.close(fig)

    # fig5: corrected strike removes bias
    e5 = res["exp5_corrected_strike"]
    labels = sorted(e5)
    xs = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(xs - 0.2, [e5[k]["e_pay_naive"] for k in labels], 0.4,
           color="#b04a4a", label="strike = rho (naive)")
    ax.bar(xs + 0.2, [e5[k]["e_pay_corrected"] for k in labels], 0.4,
           color="#2f8f5b", label="strike = analytic E[r] (corrected)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("E[payoff]"); ax.set_title("Moment-corrected strike zeroes the expected payoff")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_corrected_strike.png"), dpi=140); plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
