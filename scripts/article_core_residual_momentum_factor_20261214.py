# -*- coding: utf-8 -*-
"""Residual momentum vs raw momentum: controlled simulation with and without industry rotation.

Outputs five PNG figures and one results.json under public/images/residual-momentum-factor/.
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "residual-momentum-factor")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.unicode_minus": False, "figure.dpi": 110})

N, J, T = 300, 12, 2400
TRAIN, H, L = 1200, 21, 126
TOP_FRAC = 0.10


def simulate(phi_ind, seed, alpha_sd=0.0006, ind_sd=0.008, idio_sd=0.006, mkt_sd=0.008):
    rng = np.random.default_rng(seed)
    ind_of = np.repeat(np.arange(J), N // J)
    beta_m = rng.normal(1.0, 0.25, N)
    # persistent idiosyncratic alpha
    phi_a = 0.99
    sig_a = alpha_sd * np.sqrt(1.0 - phi_a ** 2)
    alpha = np.zeros((T, N))
    a = np.zeros(N)
    for t in range(T):
        a = phi_a * a + rng.normal(0.0, sig_a, N)
        alpha[t] = a
    mkt = rng.normal(0.0, mkt_sd, T)
    phi = phi_ind
    sig_f = ind_sd * np.sqrt(1.0 - phi ** 2) if phi > 0 else ind_sd
    fac = np.zeros((T, J))
    f = np.zeros(J)
    for t in range(T):
        f = phi * f + rng.normal(0.0, sig_f, J)
        fac[t] = f
    noise = rng.normal(0.0, idio_sd, (T, N))
    ind_fac = fac[:, ind_of]
    ret = beta_m[None, :] * mkt[:, None] + ind_fac + alpha + noise
    return ret, mkt, fac, alpha, ind_of, beta_m


def make_signals(ret, mkt, fac, ind_of, t, lookback=L):
    sl = slice(t - lookback, t)
    R = ret[sl]
    raw = R.mean(axis=0)
    # No intercept: an intercept forces residual sums to zero and destroys the signal.
    X = np.column_stack([mkt[sl], fac[sl]])
    coef, *_ = np.linalg.lstsq(X, R, rcond=None)
    resid = R - X @ coef
    res = resid.mean(axis=0)
    # industry-demeaned residual signal
    neu = res.copy()
    for j in range(J):
        idx = np.where(ind_of == j)[0]
        neu[idx] -= neu[idx].mean()
    return raw, res, neu


def rank_weights(sig, k):
    order = np.argsort(sig)
    n_long = int(round(len(sig) * TOP_FRAC))
    w = np.zeros(len(sig))
    w[order[-n_long:]] = 1.0 / n_long
    w[order[:n_long]] = -1.0 / n_long
    return w


def backtest(ret, signals, start, end, horizon=H, cost=0.0):
    """Signals[start], signals[start+H], ...; hold from t to t+H."""
    w_prev = None
    pnl = []
    turnover = []
    ts = []
    for t in range(start, end - horizon, horizon):
        w = rank_weights(signals[t], t)
        if w_prev is not None:
            to = 0.5 * np.abs(w - w_prev).sum()
            turnover.append(to)
        else:
            turnover.append(0.0)
        w_prev = w
        for k in range(1, horizon + 1):
            pnl.append(float(w @ ret[t + k]))
            ts.append(t + k)
        # apply cost to first day of the holding period
        pnl[-horizon] -= cost * turnover[-1]
    pnl = np.array(pnl)
    sharpe = float(pnl.mean() / pnl.std(ddof=1) * np.sqrt(252)) if pnl.std() > 0 else 0.0
    return {
        "sharpe": sharpe,
        "cum": float(np.cumsum(pnl)[-1]),
        "turnover": float(np.mean(turnover[1:])),
        "pnl": pnl,
        "ts": np.array(ts),
    }


def mean_ic(ret, sig_func, start, end, horizons):
    out = {}
    for hh in horizons:
        vals = []
        for t in range(start, end - hh, H):
            try:
                s = sig_func(t)
            except KeyError:
                continue
            fwd = ret[t + hh] - ret[t] if hh == 1 else ret[t + 1:t + hh + 1].sum(axis=0)
            vals.append(spearmanr(s, fwd).statistic)
        out[hh] = float(np.mean(vals))
    return out


def run():
    res = {}
    figs = []

    # ---- scenario A: no industry rotation ----
    retA, mktA, facA, alphaA, ind, beta = simulate(0.0, 20261214, alpha_sd=0.0003, ind_sd=0.008)
    sigA = {}
    for t in range(L, T - H, H):
        raw, r, neu = make_signals(retA, mktA, facA, ind, t)
        sigA[t] = (raw, r, neu)
    raw_arr = {t: v[0] for t, v in sigA.items()}
    res_arr = {t: v[1] for t, v in sigA.items()}
    neu_arr = {t: v[2] for t, v in sigA.items()}

    # ---- scenario B: strong industry rotation ----
    retB, mktB, facB, alphaB, _, _ = simulate(0.99, 20261215, alpha_sd=0.0003, ind_sd=0.0002)
    sigB = {}
    for t in range(L, T - H, H):
        raw, r, neu = make_signals(retB, mktB, facB, ind, t)
        sigB[t] = (raw, r, neu)
    raw_arrB = {t: v[0] for t, v in sigB.items()}
    res_arrB = {t: v[1] for t, v in sigB.items()}
    neu_arrB = {t: v[2] for t, v in sigB.items()}

    start = min(t for t in sigA if t >= TRAIN)
    res["oos_start"] = int(start)
    btA = {k: backtest(retA, v, start, T, cost=0.001) for k, v in
           (("raw", raw_arr), ("res", res_arr), ("neu", neu_arr))}
    btB = {k: backtest(retB, v, start, T, cost=0.001) for k, v in
           (("raw", raw_arrB), ("res", res_arrB), ("neu", neu_arrB))}

    for s, d in (("A", btA), ("B", btB)):
        for k, v in d.items():
            res[f"sharpe_{s}_{k}"] = round(v["sharpe"], 6)
            res[f"cum_{s}_{k}"] = round(v["cum"], 6)
            res[f"turnover_{s}_{k}"] = round(v["turnover"], 6)

    # figure 1: signal scatter, scenario A
    t0 = min(t for t in sigA if t >= start + 400)
    r0, e0, _ = sigA[t0]
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    sc = ax.scatter(r0, e0, c=ind, cmap="tab20", s=18, alpha=0.8)
    ax.axhline(0, color="0.4", lw=0.8)
    ax.axvline(0, color="0.4", lw=0.8)
    ax.set_xlabel("Raw momentum (mean past 126d return)")
    ax.set_ylabel("Residual momentum (mean OLS residual)")
    ax.set_title("Scenario A: industry beta is noise")
    fig.colorbar(sc, ax=ax, label="Industry id")
    fig.tight_layout()
    p = os.path.join(OUT, "fig1_signal_scatter.png")
    fig.savefig(p)
    plt.close(fig)
    figs.append(p)
    res["signal_corr_A"] = round(float(np.corrcoef(r0, e0)[0, 1]), 6)

    # figure 2: cumulative pnl
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, d, title in ((axes[0], btA, "A: no industry rotation"),
                         (axes[1], btB, "B: persistent industry trends")):
        for name, color in (("raw", "#c0392b"), ("res", "#2166ac"), ("neu", "#2e8b57")):
            ax.plot(d[name]["ts"], np.cumsum(d[name]["pnl"]), label=name, color=color, lw=1.2)
        ax.axhline(0, color="0.5", lw=0.7)
        ax.set_title(title)
        ax.set_xlabel("Trading day")
        ax.set_ylabel("Cumulative daily PnL")
        ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    p = os.path.join(OUT, "fig2_cumulative_pnl.png")
    fig.savefig(p)
    plt.close(fig)
    figs.append(p)

    # figure 3: Sharpe and IC comparison
    icA = mean_ic(retA, lambda t: raw_arr[t], start, T, [1, 5, 21])
    icAe = mean_ic(retA, lambda t: res_arr[t], start, T, [1, 5, 21])
    icB = mean_ic(retB, lambda t: raw_arrB[t], start, T, [1, 5, 21])
    icBe = mean_ic(retB, lambda t: res_arrB[t], start, T, [1, 5, 21])
    for k, d in (("A", (icA, icAe)), ("B", (icB, icBe))):
        for h in (1, 5, 21):
            res[f"ic_{k}_raw_{h}"] = round(d[0][h], 6)
            res[f"ic_{k}_res_{h}"] = round(d[1][h], 6)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, d, icr, ice, title in (
            (axes[0], btA, icA, icAe, "A: no rotation"),
            (axes[1], btB, icB, icBe, "B: industry rotation")):
        names = ["raw", "res", "neu"]
        vals = [d[n]["sharpe"] for n in names]
        ax.bar(names, vals, color=["#c0392b", "#2166ac", "#2e8b57"])
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
        ax.set_ylabel("Net Sharpe (10bp unit turnover)")
        ax.set_title(f"{title}   IC21 raw {icr[21]:.3f} / res {ice[21]:.3f}")
        ax.set_ylim(0, max(1.0, max(vals) * 1.2))
    fig.tight_layout()
    p = os.path.join(OUT, "fig3_sharpe_ic.png")
    fig.savefig(p)
    plt.close(fig)
    figs.append(p)

    # figure 4: cost and lookback sensitivity, scenario A
    costs = np.array([0.0, 0.0005, 0.001, 0.002, 0.004])
    looks = [63, 126, 252]
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for lb, color in zip(looks, ["#762a83", "#2166ac", "#1b7837"]):
        sig = {}
        for t in range(lb, T - H, H):
            _, e, _ = make_signals(retA, mktA, facA, ind, t, lookback=lb)
            sig[t] = e
        vals = [backtest(retA, sig, start, T, cost=float(c))["sharpe"] for c in costs]
        ax.plot(costs * 10000, vals, marker="o", color=color, label=f"lookback {lb}d")
        res[f"cost_curve_A_{lb}"] = [round(float(v), 6) for v in vals]
    ax.set_xlabel("Cost per unit one-way turnover (bp)")
    ax.set_ylabel("Net Sharpe")
    ax.set_title("Residual momentum cost sensitivity (scenario A)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = os.path.join(OUT, "fig4_cost_sensitivity.png")
    fig.savefig(p)
    plt.close(fig)
    figs.append(p)

    # figure 5: IC decay across horizons
    hz = [1, 5, 10, 21, 42]
    icA_raw = mean_ic(retA, lambda t: raw_arr[t], start, T, hz)
    icA_res = mean_ic(retA, lambda t: res_arr[t], start, T, hz)
    icB_raw = mean_ic(retB, lambda t: raw_arrB[t], start, T, hz)
    icB_res = mean_ic(retB, lambda t: res_arrB[t], start, T, hz)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, ir, ie, title in ((axes[0], icA_raw, icA_res, "A: no rotation"),
                              (axes[1], icB_raw, icB_res, "B: industry rotation")):
        ax.plot(hz, [ir[h] for h in hz], marker="o", color="#c0392b", label="raw")
        ax.plot(hz, [ie[h] for h in hz], marker="s", color="#2166ac", label="residual")
        ax.axhline(0, color="0.5", lw=0.7)
        ax.set_xlabel("Forward horizon (days)")
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Mean cross-sectional rank IC")
    fig.tight_layout()
    p = os.path.join(OUT, "fig5_ic_decay.png")
    fig.savefig(p)
    plt.close(fig)
    figs.append(p)

    for k in hz:
        res[f"icdecay_A_raw_{k}"] = round(icA_raw[k], 6)
        res[f"icdecay_A_res_{k}"] = round(icA_res[k], 6)
        res[f"icdecay_B_raw_{k}"] = round(icB_raw[k], 6)
        res[f"icdecay_B_res_{k}"] = round(icB_res[k], 6)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, sort_keys=True, indent=1)
    print(json.dumps(res, sort_keys=True))
    return res, figs


if __name__ == "__main__":
    run()
