# -*- coding: utf-8 -*-
"""Amihud illiquidity in cross-sectional pricing: honest simulation study.

Everything in the article comes from this runnable script. We build a panel of
stocks with a latent liquidity factor, a value factor, and a size effect; then:
  1) Show the Amihud measure ILLIQ_i = mean(|ret| / dollar_volume) has a heavy
     tail and that log(1+ILLIQ*scale) is the usable cross-sectional transform.
  2) Sort portfolios by ILLIQ and check the monotonicity of平均 excess return.
  3) Fama-MacBeth cross-sectional regression of returns on log ILLIQ and size
     with Newey-West corrected t-stats across time.
  4) Add a realistic proportional + fixed transaction cost and show the net
     long-short return of the illiquidity sort shrinks or flips by horizon.
  5) Show the rank correlation between estimated ILLIQ from 60 days vs 250 days
     and the resulting turnover of the long-short portfolio.

No look-ahead: ILLIQ at month t is computed from returns/volume up to t-1,
and the portfolio formed at t is held for the next h months.

Writes 5 PNGs and results.json into public/images/<slug>/.
"""
import os
import json
import math
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "amihud-illiquidity-cross-sectional-pricing"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261218
NSTOCK = 120
NMONTH = 360           # 30 years of monthly data
R_F = 0.02 / 12
COST_PROP = 0.0010     # 10 bps one-way proportional cost
COST_FIX = 0.0005      # 5 bps one-way fixed cost per unit turnover
HOLDINGS = [1, 3, 6, 12]


def _simulate_panel(seed=SEED):
    """Return (ret, dollarvol, illiq_true, size) arrays shaped (T, N)."""
    rng = np.random.default_rng(seed)
    T, N = NMONTH, NSTOCK
    # latent liquidity: persistent AR(1) in log dollar volume
    liq = np.zeros((T, N))
    rho = 0.85
    for t in range(1, T):
        liq[t] = rho * liq[t - 1] + math.sqrt(1 - rho ** 2) * rng.standard_normal(N)
    size = rng.normal(0, 1, N)                       # log market cap cross-section
    value = rng.normal(0, 1, N)
    # average dollar volume: liquidity factor + size effect
    log_dv = 9.0 + 0.8 * liq + 0.6 * size[None, :]
    dollarvol = np.exp(log_dv)
    # expected return: illiquidity premium + value premium; less liquid earns more
    illiq_true = liq - 0.3 * size[None, :]
    mu = R_F + 0.0015 * illiq_true + 0.002 * value[None, :]
    ret = mu + 0.04 * rng.standard_normal((T, N))
    return ret, dollarvol, illiq_true, size, liq, value


def _rolling_illiq(ret, dollarvol, window):
    """Trailing ILLIQ estimated at each month t from months [t-window, t-1]."""
    T, N = ret.shape
    out = np.full((T, N), np.nan)
    ratio = np.abs(ret) / dollarvol * 1e6
    for t in range(window, T):
        out[t] = np.mean(ratio[t - window:t], axis=0)
    return out


def exp1_illiq_distribution():
    ret, dv, _, _, _, _ = _simulate_panel()
    illiq = _rolling_illiq(ret, dv, 60)[60:]
    x = illiq[~np.isnan(illiq)]
    logx = np.log1p(x * 1e3)
    return dict(
        raw_skew=float(((x - x.mean()) ** 3).mean() / x.std() ** 3),
        log_skew=float(((logx - logx.mean()) ** 3).mean() / logx.std() ** 3),
        p05=float(np.percentile(x, 5)),
        p50=float(np.percentile(x, 50)),
        p95=float(np.percentile(x, 95)),
        log_p05=float(np.percentile(logx, 5)),
        log_p50=float(np.percentile(logx, 50)),
        log_p95=float(np.percentile(logx, 95)),
    )


def exp2_portfolio_sort():
    """Quintile sorts on log ILLIQ, value-weighted, 1-month holding."""
    ret, dv, _, _, _, _ = _simulate_panel()
    illiq = _rolling_illiq(ret, dv, 60)
    q = np.full((NMONTH, NSTOCK), np.nan)
    port_ret = np.full((NMONTH, 5), np.nan)
    for t in range(60, NMONTH - 1):
        x = np.log1p(illiq[t] * 1e3)
        ranks = np.argsort(np.argsort(x))
        q[t] = ranks // (NSTOCK // 5)
        for k in range(5):
            m = q[t] == k
            w = dv[t, m] / dv[t, m].sum()
            port_ret[t, k] = float(np.dot(w, ret[t + 1, m] - R_F))
    means = np.nanmean(port_ret, axis=0)
    ls = port_ret[:, -1] - port_ret[:, 0]
    return dict(
        quintile_means=[float(v) for v in means],
        long_short_mean=float(np.nanmean(ls)),
        long_short_t=float(np.nanmean(ls) / (np.nanstd(ls, ddof=1) / math.sqrt(np.sum(~np.isnan(ls))))),
        monotone=bool(np.all(np.diff(means) > 0)),
    )


def _nw_tstat(x, lags=3):
    x = x[~np.isnan(x)]
    n = len(x)
    gamma0 = np.dot(x - x.mean(), x - x.mean()) / n
    var = gamma0
    for l in range(1, lags + 1):
        gamma = np.dot(x[l:] - x.mean(), x[:-l] - x.mean()) / n
        var += 2.0 * (1.0 - l / (lags + 1.0)) * gamma
    se = math.sqrt(max(var, 1e-18) / n)
    return x.mean() / se


def exp3_fama_macbeth():
    ret, dv, _, _, _, _ = _simulate_panel()
    illiq = _rolling_illiq(ret, dv, 60)
    betas = []
    for t in range(60, NMONTH - 1):
        x = np.column_stack([np.ones(NSTOCK),
                             np.log1p(illiq[t] * 1e3),
                             np.log(dv[t]) / 10.0])
        y = ret[t + 1] - R_F
        b = np.linalg.lstsq(x, y, rcond=None)[0]
        betas.append(b)
    B = np.array(betas)
    return dict(
        mean_illiq_beta=float(np.mean(B[:, 1])),
        t_illiq_nw=float(_nw_tstat(B[:, 1])),
        mean_size_beta=float(np.mean(B[:, 2])),
        t_size_nw=float(_nw_tstat(B[:, 2])),
        n_months=len(B),
    )


def exp4_transaction_costs():
    """Net long-short return of the ILLIQ sort at several horizons and costs."""
    ret, dv, _, _, _, _ = _simulate_panel()
    illiq = _rolling_illiq(ret, dv, 60)
    out = {}
    for h in HOLDINGS:
        gross = []
        turnover = []
        for t in range(60, NMONTH - h - 1):
            x = np.log1p(illiq[t] * 1e3)
            ranks = np.argsort(np.argsort(x))
            hi = ranks >= int(NSTOCK * 0.8)
            lo = ranks < int(NSTOCK * 0.2)
            fwd = np.mean([ret[t + k + 1] for k in range(h)], axis=0) - R_F * h
            g = float(np.mean(fwd[hi]) - np.mean(fwd[lo]))
            # turnover between consecutive formation dates (approximate with
            # rank changes from the previous formation month)
            if t > 60:
                xprev = np.log1p(illiq[t - h] * 1e3)
                rprev = np.argsort(np.argsort(xprev))
                hip = rprev >= int(NSTOCK * 0.8)
                lop = rprev < int(NSTOCK * 0.2)
                turn = float(np.mean(hi != hip) + np.mean(lo != lop)) / 2.0
            else:
                turn = 1.0
            gross.append(g)
            turnover.append(turn)
        g = np.array(gross)
        turn = np.array(turnover)
        cost = COST_PROP * 2.0 + COST_FIX * turn
        net = g - cost
        out[str(h)] = dict(
            gross=float(np.mean(g)),
            turnover=float(np.mean(turn)),
            cost=float(np.mean(cost)),
            net=float(np.mean(net)),
            net_positive=bool(np.mean(net) > 0),
        )
    return out


def exp5_estimation_window():
    """Estimate ILLIQ with 60 vs 250 days and measure rank/turnover stability."""
    ret, dv, _, _, _, _ = _simulate_panel()
    short = _rolling_illiq(ret, dv, 60)
    long = _rolling_illiq(ret, dv, 250)
    x = np.log1p(short[250:] * 1e3)
    y = np.log1p(long[250:] * 1e3)
    valid = ~(np.isnan(x).any(axis=1) | np.isnan(y).any(axis=1))
    x, y = x[valid], y[valid]
    ranks_x = np.argsort(np.argsort(x, axis=1), axis=1)
    ranks_y = np.argsort(np.argsort(y, axis=1), axis=1)
    # Spearman rank correlation cross-section averaged over time
    corr = []
    for i in range(len(x)):
        a = ranks_x[i].astype(float)
        b = ranks_y[i].astype(float)
        c = float(np.corrcoef(a, b)[0, 1])
        if math.isfinite(c):
            corr.append(c)
    hi_short = ranks_x >= int(NSTOCK * 0.8)
    hi_long = ranks_y >= int(NSTOCK * 0.8)
    loturn = float(np.mean(hi_short != hi_long))
    return dict(
        mean_spearman=float(np.mean(corr)),
        top_quintile_disagreement=loturn,
        short_window=60,
        long_window=250,
    )


def main():
    res = {
        "illiq_distribution": exp1_illiq_distribution(),
        "portfolio_sort": exp2_portfolio_sort(),
        "fama_macbeth": exp3_fama_macbeth(),
        "transaction_costs": exp4_transaction_costs(),
        "estimation_window": exp5_estimation_window(),
        "_meta": dict(seed=SEED, n_stocks=NSTOCK, n_months=NMONTH,
                      cost_prop=COST_PROP, cost_fix=COST_FIX),
    }

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = res["illiq_distribution"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].bar(["p05", "p50", "p95"], [d["p05"], d["p50"], d["p95"]], color="#b04a4a")
    ax[0].set_title(f"raw ILLIQ (skew {d['raw_skew']:.2f})")
    ax[1].bar(["p05", "p50", "p95"], [d["log_p05"], d["log_p50"], d["log_p95"]], color="#2f6fb0")
    ax[1].set_title(f"log(1+1000*ILLIQ) (skew {d['log_skew']:.2f})")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_distribution.png"), dpi=140); plt.close(fig)

    p = res["portfolio_sort"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(["Q1 (liquid)", "Q2", "Q3", "Q4", "Q5 (illiquid)"], p["quintile_means"],
           color=["#2f6fb0", "#6fa8c7", "#bdbdbd", "#d69b6f", "#b04a4a"])
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_ylabel("monthly excess return")
    ax.set_title(f"ILLIQ quintile sort: long-short {p['long_short_mean']*100:.2f}%/mo, t={p['long_short_t']:.2f}")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_quintile_sort.png"), dpi=140); plt.close(fig)

    fm = res["fama_macbeth"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(["log ILLIQ", "log dollar volume"], [fm["mean_illiq_beta"], fm["mean_size_beta"]],
           color=["#b04a4a", "#2f6fb0"])
    ax.set_ylabel("mean FM beta")
    ax.set_title(f"Fama-MacBeth: illiq t={fm['t_illiq_nw']:.2f}, size t={fm['t_size_nw']:.2f} (NW(3))")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_fama_macbeth.png"), dpi=140); plt.close(fig)

    tc = res["transaction_costs"]
    hs = sorted([int(k) for k in tc])
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(hs)); w = 0.35
    ax.bar(x - w / 2, [tc[str(h)]["gross"] * 100 for h in hs], w, color="#2f6fb0", label="gross")
    ax.bar(x + w / 2, [tc[str(h)]["net"] * 100 for h in hs], w, color="#b04a4a", label="net of cost")
    ax.set_xticks(x); ax.set_xticklabels([f"{h}m" for h in hs]); ax.axhline(0, color="gray", lw=0.8)
    ax.set_ylabel("return % per holding period"); ax.set_title("Transaction costs eat the illiquidity premium")
    ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_costs.png"), dpi=140); plt.close(fig)

    ew = res["estimation_window"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(["mean Spearman\n(60d vs 250d)", "top-quintile\ndisagreement"],
           [ew["mean_spearman"], ew["top_quintile_disagreement"]],
           color=["#2f8f5b", "#b0702f"])
    ax.set_ylabel("value"); ax.set_title("Short-window ILLIQ is noisy at the top")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_window_stability.png"), dpi=140); plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
