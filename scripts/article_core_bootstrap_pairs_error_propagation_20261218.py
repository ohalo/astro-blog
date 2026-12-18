# -*- coding: utf-8 -*-
"""Error propagation in pairs-trading bootstrap.

A pairs trade is a pipeline: (1) estimate beta on train; (2) build the fitted
spread e = y - beta_hat*x and calibrate an entry threshold by resampling e;
(3) trade on test and SETTLE profit on the true residual u (honest accounting).
This script asks how the beta estimation error in stage 1 propagates through
stages 2 and 3. Ground truth is known: x is a random walk, u is an AR(1) with
fixed stationary variance, y = beta*x + u. Every reported number is computed
here; results -> public/images/<slug>/results.json.
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "bootstrap-pairs-trading-error-propagation"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261218
N_PATHS = 240
BETA = 1.3
SIG_X = 1.0
SIG_U = 0.8
PHI = 0.8
T_TEST = 240
B = 199
BLOCK = 8
ENTRY, EXIT, STOP = 1.0, 0.2, 2.5
MAX_HOLD = 10
COST = 0.01


def _gen(seed, phi, t_train, n=N_PATHS, t_test=T_TEST):
    """Pre-generate paths so every method consumes identical data."""
    rng = np.random.default_rng(seed)
    T = t_train + t_test
    innov = SIG_U * np.sqrt(max(1.0 - phi ** 2, 0.0))
    paths = []
    for _ in range(n):
        x = np.cumsum(rng.normal(0, SIG_X, T))
        u = np.empty(T)
        u[0] = rng.normal(0, SIG_U)
        e = rng.normal(0, 1, T)
        for t in range(1, T):
            u[t] = phi * u[t - 1] + innov * e[t]
        y = BETA * x + u
        bh = float(np.dot(x[:t_train], y[:t_train]) / np.dot(x[:t_train], x[:t_train]))
        paths.append(dict(x=x, u=u, y=y, bh=bh))
    return paths


def _threshold(spread_tr, method, seed, block=BLOCK):
    n = len(spread_tr)
    if method == "fixed":
        return 2.0 * float(np.std(spread_tr))
    r = np.random.default_rng(seed)
    if method == "iid":
        idx = r.integers(0, n, (B, n))
        return float(np.percentile(np.max(np.abs(spread_tr[idx]), axis=1), 95))
    nb = int(np.ceil(n / block))
    starts = r.integers(0, n, (B, nb))
    off = np.arange(block)
    bidx = (starts[:, :, None] + off[None, None, :]) % n
    pool = spread_tr[bidx].reshape(B, -1)[:, :n]
    return float(np.percentile(np.max(np.abs(pool), axis=1), 95))


def _trade(sig, pay, thr, max_hold=MAX_HOLD):
    z = sig / thr
    m = len(z)
    pos, held, gross, turn, entries = 0, 0, 0.0, 0.0, 0
    for t in range(1, m):
        prev = pos
        if pos == 0:
            if z[t - 1] >= ENTRY:
                pos, entries = -1, entries + 1
            elif z[t - 1] <= -ENTRY:
                pos, entries = 1, entries + 1
        else:
            held += 1
            if abs(z[t - 1]) <= EXIT or abs(z[t - 1]) >= STOP or held >= max_hold:
                pos, held = 0, 0
        gross += prev * (pay[t] - pay[t - 1])
        turn += abs(pos - prev)
    return gross - COST * turn, entries


def _mean(a):
    v = np.asarray(a, dtype=float)
    v = v[~np.isnan(v)]
    return float(v.mean()) if v.size else 0.0


def exp1_beta_error_vs_train():
    """Stage-1 error: beta RMSE and the nonstationary leakage it creates."""
    out = {}
    for T in (20, 40, 80, 160, 320):
        paths = _gen(SEED + 1000, PHI, T)
        errs = [p["bh"] - BETA for p in paths]
        leak = [abs(p["bh"] - BETA) * float(np.std(p["x"][T:])) for p in paths]
        out[str(T)] = dict(
            rmse=_mean([e * e for e in errs]) ** 0.5,
            abs_err=_mean([abs(e) for e in errs]),
            leak_scale=_mean(leak),
        )
    return out


def exp2_threshold_inflation():
    """Stage-2 error: OLS shrink makes the fitted-spread threshold sit below oracle."""
    out = {}
    for T in (40, 120, 320):
        paths = _gen(SEED + 2000, PHI, T)
        ratios = []
        for p in paths:
            u_tr = p["u"][:T]
            e_tr = p["y"][:T] - p["bh"] * p["x"][:T]
            thr_u = _threshold(u_tr, "block", SEED + 7)
            thr_e = _threshold(e_tr, "block", SEED + 7)
            ratios.append(thr_e / thr_u)
        out[str(T)] = dict(
            thr_ratio=_mean(ratios),
            frac_below_oracle=float(np.mean([r < 1 for r in ratios])),
        )
    return out


def exp3_four_paths():
    """Two layers at once: oracle/fitted beta x fixed/block threshold."""
    T = 120
    paths = _gen(SEED + 3000, PHI, T)
    out = {}
    for sig_kind in ("oracle", "fitted"):
        for meth in ("fixed", "block"):
            pnls, ents = [], []
            for i, p in enumerate(paths):
                if sig_kind == "oracle":
                    sig = p["u"][T:]
                    scale_tr = p["u"][:T]
                else:
                    sig = p["y"][T:] - p["bh"] * p["x"][T:]
                    scale_tr = p["y"][:T] - p["bh"] * p["x"][:T]
                thr = _threshold(scale_tr, meth, SEED + i)
                g, nn = _trade(sig, p["u"][T:], thr)
                pnls.append(g)
                ents.append(nn)
            out[f"{sig_kind}_{meth}"] = dict(pnl=_mean(pnls), entries=_mean(ents))
    return out


def exp4_decompose():
    """Separate signal pollution from threshold pollution (block threshold)."""
    T = 120
    paths = _gen(SEED + 4000, PHI, T)
    out = {}
    for sig_kind in ("oracle", "fitted"):
        for thr_kind in ("oracle", "fitted"):
            pnls = []
            for i, p in enumerate(paths):
                if sig_kind == "oracle":
                    sig = p["u"][T:]
                else:
                    sig = p["y"][T:] - p["bh"] * p["x"][T:]
                tr = p["u"][:T] if thr_kind == "oracle" else p["y"][:T] - p["bh"] * p["x"][:T]
                thr = _threshold(tr, "block", SEED + i)
                g, _ = _trade(sig, p["u"][T:], thr)
                pnls.append(g)
            out[f"sig_{sig_kind}_thr_{thr_kind}"] = _mean(pnls)
    return out


def exp5_delta_sweep():
    """Inject a known beta shift delta and trace the settled PnL response."""
    T = 120
    paths = _gen(SEED + 5000, PHI, T)
    out = {}
    for delta in (-0.4, -0.2, -0.1, 0.0, 0.1, 0.2, 0.4):
        pnls = []
        for i, p in enumerate(paths):
            bh = p["bh"] + delta
            e_tr = p["y"][:T] - bh * p["x"][:T]
            e_te = p["y"][T:] - bh * p["x"][T:]
            thr = _threshold(e_tr, "block", SEED + i)
            g, _ = _trade(e_te, p["u"][T:], thr)
            pnls.append(g)
        out[f"{delta:.1f}"] = _mean(pnls)
    return out


def exp6_seed_robustness():
    """Re-run the key fitted-vs-oracle gap across independent path batches."""
    gaps_fixed, gaps_block = [], []
    for k in range(6):
        paths = _gen(SEED + 6000 + 101 * k, PHI, 120, n=120)
        for meth in ("fixed", "block"):
            means = {}
            for kind in ("oracle", "fitted"):
                pnls = []
                for i, p in enumerate(paths):
                    if kind == "oracle":
                        sig, tr = p["u"][120:], p["u"][:120]
                    else:
                        sig = p["y"][120:] - p["bh"] * p["x"][120:]
                        tr = p["y"][:120] - p["bh"] * p["x"][:120]
                    thr = _threshold(tr, meth, SEED + i)
                    g, _ = _trade(sig, p["u"][120:], thr)
                    pnls.append(g)
                means[kind] = _mean(pnls)
            gap = means["fitted"] - means["oracle"]
            (gaps_fixed if meth == "fixed" else gaps_block).append(gap)
    return dict(fixed_gaps=[round(x, 4) for x in gaps_fixed],
                block_gaps=[round(x, 4) for x in gaps_block],
                fixed_positive=sum(1 for x in gaps_fixed if x > 0),
                block_positive=sum(1 for x in gaps_block if x > 0))


def main():
    res = dict(
        config=dict(SEED=SEED, N_PATHS=N_PATHS, BETA=BETA, SIG_X=SIG_X,
                    SIG_U=SIG_U, PHI=PHI, T_TEST=T_TEST, B=B, BLOCK=BLOCK,
                    ENTRY=ENTRY, EXIT=EXIT, STOP=STOP, MAX_HOLD=MAX_HOLD,
                    COST=COST),
        beta_error=exp1_beta_error_vs_train(),
        threshold_ratio=exp2_threshold_inflation(),
        four_paths=exp3_four_paths(),
        decompose=exp4_decompose(),
        delta_sweep=exp5_delta_sweep(),
        seed_robustness=exp6_seed_robustness(),
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    be = res["beta_error"]
    Ts = [20, 40, 80, 160, 320]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(Ts, [be[str(t)]["rmse"] for t in Ts], "o-", color="#2f8f5b", label="beta RMSE")
    ax2 = ax.twinx()
    ax2.plot(Ts, [be[str(t)]["leak_scale"] for t in Ts], "s--",
             color="#b04a4a", label="leak scale |err|*sd(x_test)")
    ax.set_xlabel("training window length T (days)")
    ax.set_ylabel("beta RMSE")
    ax2.set_ylabel("nonstationary leakage scale")
    ax.set_title("beta error decays with T but leaks into the spread via x")
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_beta_error.png"), dpi=140)
    plt.close(fig)

    ti = res["threshold_ratio"]
    Ts2 = [40, 120, 320]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(Ts2, [ti[str(t)]["thr_ratio"] for t in Ts2], "o-", color="#b04a4a")
    ax.axhline(1.0, ls="--", color="black", lw=1)
    ax.set_xlabel("training window length T (days)")
    ax.set_ylabel("bootstrap threshold ratio: fitted / oracle (<1 = fitted lower)")
    ax.set_title("OLS shrinks the fitted spread, so resampled threshold sits BELOW oracle")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_threshold_inflation.png"), dpi=140)
    plt.close(fig)

    fp = res["four_paths"]
    keys = [("oracle_fixed", "#3b6ea8", "oracle beta / fixed"),
            ("oracle_block", "#2f8f5b", "oracle beta / block"),
            ("fitted_fixed", "#e08a3c", "fitted beta / fixed"),
            ("fitted_block", "#b04a4a", "fitted beta / block")]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    vals = [fp[k]["pnl"] for k, _, _ in keys]
    bars = ax.bar(range(len(keys)), vals,
                  color=[c for _, c, _ in keys])
    ax.axhline(0, ls="--", color="black", lw=1)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([lab for _, _, lab in keys], rotation=15)
    ax.set_ylabel("settled net PnL over test window")
    ax.set_title("Threshold method, not beta error, opens the PnL gap")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_four_paths.png"), dpi=140)
    plt.close(fig)

    dc = res["decompose"]
    dkeys = [("sig_oracle_thr_oracle", "#2f8f5b", "clean sig / clean thr"),
             ("sig_oracle_thr_fitted", "#7b5ea7", "clean sig / dirty thr"),
             ("sig_fitted_thr_oracle", "#e08a3c", "dirty sig / clean thr"),
             ("sig_fitted_thr_fitted", "#b04a4a", "dirty sig / dirty thr")]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    dvals = [dc[k] for k, _, _ in dkeys]
    bars = ax.bar(range(len(dkeys)), dvals, color=[c for _, c, _ in dkeys])
    ax.axhline(0, ls="--", color="black", lw=1)
    ax.set_xticks(range(len(dkeys)))
    ax.set_xticklabels([lab for _, _, lab in dkeys], rotation=15)
    ax.set_ylabel("settled net PnL")
    ax.set_title("Both contaminations RAISE settled PnL (more entries, honest settlement)")
    for b, v in zip(bars, dvals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_decompose.png"), dpi=140)
    plt.close(fig)

    ds = res["delta_sweep"]
    deltas = [-0.4, -0.2, -0.1, 0.0, 0.1, 0.2, 0.4]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(deltas, [ds[f"{d:.1f}"] for d in deltas], "o-", color="#3b6ea8")
    ax.axvline(0, ls="--", color="black", lw=1)
    ax.axhline(0, ls=":", color="grey", lw=1)
    ax.set_xlabel("injected beta shift delta (0 = OLS beta_hat)")
    ax.set_ylabel("settled net PnL")
    ax.set_title("Injected beta bias: peak near OLS fit, large bias hurts")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_delta_sweep.png"), dpi=140)
    plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
