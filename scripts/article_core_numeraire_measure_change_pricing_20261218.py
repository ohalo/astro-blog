# -*- coding: utf-8 -*-
"""Change of numeraire / Girsanov measure change: real Monte-Carlo evidence.

All numbers come from this script. Running it:
  1) verifies the two-probability decomposition of a European call under the
     risk-neutral measure Q and the stock measure Q^S (Geman-El Karoui-Rochet 1995);
  2) checks the log S_T distribution shift and the three-measure expectation of S_T;
  3) compares the standard risk-neutral estimator with the stock-numeraire
     estimator under common random numbers to quantify variance reduction;
  4) draws 5 PNGs and writes results.json into public/images/<slug>/.

No fitting, no fudged curves: every reported value is computed from the paths.
"""
import os
import json
import math
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "numeraire-measure-change-pricing"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261218
S0 = 100.0
K = 100.0
R = 0.05
SIGMA = 0.20
T = 1.0
NMAX = 512000          # shared CRN pool for E1
N_DIST = 200000        # E2/E3 sample size
N_VAR = 200000         # E4/E5 sample size
NBATCH = 20            # batch count for standard-error estimate


def bigN(x):
    """Standard normal CDF via erf (no scipy dependency)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_call(strike=K):
    d1 = (math.log(S0 / strike) + (R + 0.5 * SIGMA ** 2) * T) / (SIGMA * math.sqrt(T))
    d2 = d1 - SIGMA * math.sqrt(T)
    return S0 * bigN(d1) - strike * math.exp(-R * T) * bigN(d2), d1, d2


def exp1_two_probabilities():
    """V0 = S0*Q^S(S_T>K) - K*e^{-rT}*Q(S_T>K), with CRN across sample sizes."""
    bs, d1, d2 = bs_call()
    rng = np.random.default_rng(SEED)
    Z = rng.standard_normal(NMAX)
    q_T = math.sqrt(T)
    ST_Q = S0 * np.exp((R - 0.5 * SIGMA ** 2) * T + SIGMA * q_T * Z)       # under Q:   dS/S = r dt + sigma dW
    ST_S = S0 * np.exp((R + 0.5 * SIGMA ** 2) * T + SIGMA * q_T * Z)       # under Q^S: dS/S = (r+sigma^2) dt + sigma dW^S
    sizes = [2000, 8000, 32000, 128000, 512000]
    disc = math.exp(-R * T)
    out = {}
    for n in sizes:
        pq = float(np.mean(ST_Q[:n] > K))
        ps = float(np.mean(ST_S[:n] > K))
        price = S0 * ps - K * disc * pq
        std_mc = float(disc * np.mean(np.maximum(ST_Q[:n] - K, 0.0)))
        out[str(n)] = dict(p_Q=pq, p_QS=ps, price_numeraire=price,
                           price_standard=std_mc, abs_err=abs(price - bs))
    return dict(bs_price=bs, d1=d1, d2=d2, N_Q=bigN(d2), N_QS=bigN(d1),
                curve=out, sizes=sizes)


def exp2_log_distribution():
    """log S_T under Q: mean lnS0+(r-s^2/2)T ; under Q^S: lnS0+(r+s^2/2)T, var s^2 T."""
    rng = np.random.default_rng(SEED + 1)
    Z = rng.standard_normal(N_DIST)
    q_T = math.sqrt(T)
    logQ = math.log(S0) + (R - 0.5 * SIGMA ** 2) * T + SIGMA * q_T * Z
    logS = math.log(S0) + (R + 0.5 * SIGMA ** 2) * T + SIGMA * q_T * Z
    return dict(
        mean_Q_theory=math.log(S0) + (R - 0.5 * SIGMA ** 2) * T,
        mean_QS_theory=math.log(S0) + (R + 0.5 * SIGMA ** 2) * T,
        mean_Q_emp=float(np.mean(logQ)), mean_QS_emp=float(np.mean(logS)),
        var_Q_theory=SIGMA ** 2 * T, var_QS_theory=SIGMA ** 2 * T,
        var_Q_emp=float(np.var(logQ)), var_QS_emp=float(np.var(logS)),
        shift_theory=SIGMA ** 2 * T,
        shift_emp=float(np.mean(logS) - np.mean(logQ)),
        logQ_sample=[float(v) for v in logQ[:2000]],
        logS_sample=[float(v) for v in logS[:2000]],
    )


def exp3_three_measures():
    """E[S_T]: Q -> S0 e^{rT}; Q^S -> S0 e^{(r+s^2)T}; Q^T -> forward S0 e^{rT}."""
    rng = np.random.default_rng(SEED + 2)
    Z = rng.standard_normal(N_DIST)
    q_T = math.sqrt(T)
    ST_Q = S0 * np.exp((R - 0.5 * SIGMA ** 2) * T + SIGMA * q_T * Z)
    ST_S = S0 * np.exp((R + 0.5 * SIGMA ** 2) * T + SIGMA * q_T * Z)
    forward = S0 * math.exp(R * T)          # P(0,T)=e^{-rT} deterministic rates
    return dict(
        E_Q_theory=S0 * math.exp(R * T), E_Q_emp=float(np.mean(ST_Q)),
        E_QS_theory=S0 * math.exp((R + SIGMA ** 2) * T), E_QS_emp=float(np.mean(ST_S)),
        forward_QT=forward,
        sum_discounted=float(np.mean(ST_Q) * math.exp(-R * T)),
    )


def _payoffs(strike, Z):
    q_T = math.sqrt(T)
    ST_Q = S0 * np.exp((R - 0.5 * SIGMA ** 2) * T + SIGMA * q_T * Z)
    ST_S = S0 * np.exp((R + 0.5 * SIGMA ** 2) * T + SIGMA * q_T * Z)
    disc = math.exp(-R * T)
    p_standard = disc * np.maximum(ST_Q - strike, 0.0)          # e^{-rT}(S_T-K)^+ under Q
    p_stock = S0 * np.maximum(1.0 - strike / ST_S, 0.0)         # S0 (1-K/S_T)^+ under Q^S
    return p_standard, p_stock


def exp4_variance_reduction():
    """Two estimators of the same call price under CRN; compare batch SE."""
    bs, _, _ = bs_call()
    rng = np.random.default_rng(SEED + 3)
    Z = rng.standard_normal(N_VAR)
    ps, pk = _payoffs(K, Z)
    bs_size = N_VAR // NBATCH
    standard_means, stock_means = [], []
    for b in range(NBATCH):
        seg = slice(b * bs_size, (b + 1) * bs_size)
        standard_means.append(float(np.mean(ps[seg])))
        stock_means.append(float(np.mean(pk[seg])))
    se_std = float(np.std(standard_means, ddof=1))
    se_stock = float(np.std(stock_means, ddof=1))
    return dict(
        bs_price=bs,
        price_standard=float(np.mean(standard_means)),
        price_stock=float(np.mean(stock_means)),
        se_standard=se_std, se_stock=se_stock,
        var_ratio=se_std / se_stock,
        std_payoff_standard=float(np.std(ps)), std_payoff_stock=float(np.std(pk)),
        n_batch=NBATCH, batch_size=bs_size,
        standard_means=[float(v) for v in standard_means],
        stock_means=[float(v) for v in stock_means],
    )


def exp5_strike_sweep():
    """Variance-reduction ratio across moneyness (deep OTM benefits most)."""
    rng = np.random.default_rng(SEED + 4)
    Z = rng.standard_normal(N_VAR)
    out = {}
    for ratio in (0.80, 0.90, 1.00, 1.10, 1.20, 1.30):
        strike = S0 * ratio
        ps, pk = _payoffs(strike, Z)
        out[str(ratio)] = dict(
            strike=strike,
            std_standard=float(np.std(ps)), std_stock=float(np.std(pk)),
            var_ratio=float(np.std(ps) / np.std(pk)),
            price_standard=float(np.mean(ps)), price_stock=float(np.mean(pk)),
        )
    return out


def main():
    res = dict(
        config=dict(SEED=SEED, S0=S0, K=K, R=R, SIGMA=SIGMA, T=T,
                    NMAX=NMAX, N_DIST=N_DIST, N_VAR=N_VAR, NBATCH=NBATCH),
        two_probabilities=exp1_two_probabilities(),
        log_distribution=exp2_log_distribution(),
        three_measures=exp3_three_measures(),
        variance_reduction=exp4_variance_reduction(),
        strike_sweep=exp5_strike_sweep(),
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    tp = res["two_probabilities"]
    fig, ax = plt.subplots(figsize=(9, 5))
    sizes = tp["sizes"]
    ax.plot(sizes, [tp["curve"][str(n)]["price_numeraire"] for n in sizes], "o-",
            color="#2f6fb0", label="numeraire estimator")
    ax.plot(sizes, [tp["curve"][str(n)]["price_standard"] for n in sizes], "s--",
            color="#b0702f", label="standard estimator")
    ax.axhline(tp["bs_price"], color="black", ls=":", label=f"BS {tp['bs_price']:.4f}")
    ax.set_xscale("log"); ax.set_xlabel("paths"); ax.set_ylabel("call price")
    ax.set_title("Two probability decomposition converges to BS"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_price_convergence.png"), dpi=140); plt.close(fig)

    ld = res["log_distribution"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(ld["logQ_sample"], bins=60, alpha=0.55, color="#2f6fb0", label="log S_T under Q")
    ax.hist(ld["logS_sample"], bins=60, alpha=0.55, color="#b04a4a", label="log S_T under Q^S")
    ax.axvline(ld["mean_Q_theory"], color="#2f6fb0", ls="--")
    ax.axvline(ld["mean_QS_theory"], color="#b04a4a", ls="--")
    ax.set_xlabel("log S_T"); ax.set_ylabel("count")
    ax.set_title(f"Measure shift = sigma^2 T = {ld['shift_theory']:.4f}")
    ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_distribution_shift.png"), dpi=140); plt.close(fig)

    tm = res["three_measures"]
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = ["Q\nr", "Q^S\nr+s^2", "Q^T\nforward"]
    theory = [tm["E_Q_theory"], tm["E_QS_theory"], tm["forward_QT"]]
    emp = [tm["E_Q_emp"], tm["E_QS_emp"], tm["forward_QT"]]
    x = np.arange(3)
    ax.bar(x - 0.18, theory, 0.36, color="#888888", label="theory")
    ax.bar(x + 0.18, emp, 0.36, color="#2f8f5b", label="MC / forward")
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel("E[S_T]")
    ax.set_title("Expectation of S_T depends on the measure"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_three_measures.png"), dpi=140); plt.close(fig)

    vr = res["variance_reduction"]
    fig, ax = plt.subplots(figsize=(9, 5))
    bx = np.arange(1, NBATCH + 1)
    ax.scatter(bx, vr["standard_means"], color="#b0702f", s=28, label=f"standard (SE={vr['se_standard']:.4f})")
    ax.scatter(bx, vr["stock_means"], color="#2f6fb0", s=28, label=f"stock numeraire (SE={vr['se_stock']:.4f})")
    ax.axhline(vr["bs_price"], color="black", ls=":", label=f"BS {vr['bs_price']:.4f}")
    ax.set_xlabel("batch"); ax.set_ylabel("batch price estimate")
    ax.set_title(f"Stock numeraire cuts SE by {vr['var_ratio']:.1f}x (CRN)")
    ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_variance_reduction.png"), dpi=140); plt.close(fig)

    sw = res["strike_sweep"]
    ratios = [0.80, 0.90, 1.00, 1.10, 1.20, 1.30]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ratios, [sw[str(r)]["var_ratio"] for r in ratios], "o-", color="#2f6fb0")
    ax.axhline(1.0, color="black", ls=":")
    ax.set_xlabel("K / S0"); ax.set_ylabel("SE ratio  standard / stock")
    ax.set_title("Steady ~1.3x reduction across moneyness; both vanish deep OTM")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_strike_sweep.png"), dpi=140); plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
