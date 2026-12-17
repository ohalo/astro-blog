"""Pairs-trading bootstrap thresholds: where does the seemingly universal method break?

Controlled experiment with a KNOWN ground truth. Two cointegrated series:
  x_t = random walk;  u_t = AR(1) residual with coefficient phi and stationary
  variance sigma_u^2 (innovation scaled by sqrt(1-phi^2));  y_t = beta*x_t + u_t.
Only phi changes: the stationary variance is held fixed, so the threshold scale
is comparable and the single thing that varies is the mean-reversion speed.

We estimate beta on train, calibrate the entry threshold from the fitted spread
by three resamplers (fixed 2-sigma, iid bootstrap, block bootstrap), trade on
test, and SETTLE profit on the TRUE residual u (honest accounting: a wrong beta
or a non-reverting spread cannot manufacture profit). Five experiments map two
failure layers: (1) iid bootstrap breaks at exchangeability when phi is large;
(2) every method breaks when the half-life exceeds the trading horizon.

All numbers come from this script. Results -> public/images/<slug>/results.json.
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "bootstrap-pairs-trading-applicability-boundary"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261217
N_PATHS = 120
T_TRAIN = 240
T_TEST = 240
SIG_X = 1.0
SIG_U = 0.8
BETA = 1.3
B = 199
BLOCK = 8
ENTRY, EXIT, STOP = 1.0, 0.2, 2.5
MAX_HOLD = 10
COST = 0.01


def _paths(seed, phi, n=N_PATHS):
    """Pre-generate price paths once so every method consumes the same data."""
    rng = np.random.default_rng(seed)
    T = T_TRAIN + T_TEST
    paths = []
    innov = SIG_U * np.sqrt(max(1.0 - phi ** 2, 0.0))
    for _ in range(n):
        x = np.cumsum(rng.normal(0, SIG_X, T))
        u = np.empty(T)
        u[0] = rng.normal(0, SIG_U)
        e = rng.normal(0, 1, T)
        for t in range(1, T):
            u[t] = phi * u[t - 1] + innov * e[t]
        y = BETA * x + u
        bh = float(np.dot(x[:T_TRAIN], y[:T_TRAIN]) / np.dot(x[:T_TRAIN], x[:T_TRAIN]))
        e_tr = y[:T_TRAIN] - bh * x[:T_TRAIN]
        e_te = y[T_TRAIN:] - bh * x[T_TRAIN:]
        paths.append(dict(x=x, y=y, u=u, bh=bh, e_tr=e_tr, e_te=e_te))
    return paths


def _threshold(e_tr, method, rng, block=BLOCK, seed=0):
    """Calibrate entry threshold from the fitted spread on the training window."""
    n = len(e_tr)
    if method == "fixed":
        return 2.0 * float(np.std(e_tr))
    r = np.random.default_rng(seed)
    if method == "iid":
        idx = r.integers(0, n, (B, n))
        return float(np.percentile(np.max(np.abs(e_tr[idx]), axis=1), 95))
    # block bootstrap: draw block starts, tile offsets, resample N blocks
    nb = int(np.ceil(n / block))
    starts = r.integers(0, n, (B, nb))
    off = np.arange(block)
    bidx = (starts[:, :, None] + off[None, None, :]) % n      # (B, nb, block)
    pool = e_tr[bidx].reshape(B, -1)[:, :n]                   # (B, n)
    return float(np.percentile(np.max(np.abs(pool), axis=1), 95))


def _trade(sig, pay, thr, max_hold=MAX_HOLD):
    """Enter on |sig|>thr, exit near zero / at stop / at horizon; settle on pay."""
    z = sig / thr
    m = len(z)
    pos = 0
    held = 0
    gross = 0.0
    turn = 0.0
    entries = 0
    for t in range(1, m):
        prev = pos
        if pos == 0:
            if z[t - 1] >= ENTRY:
                pos = -1
                entries += 1
            elif z[t - 1] <= -ENTRY:
                pos = 1
                entries += 1
        else:
            held += 1
            if abs(z[t - 1]) <= EXIT or abs(z[t - 1]) >= STOP or held >= max_hold:
                pos = 0
                held = 0
        gross += prev * (pay[t] - pay[t - 1])
        turn += abs(pos - prev)
    return gross - COST * turn, entries


def _mean(a):
    v = np.asarray(a, dtype=float)
    v = v[~np.isnan(v)]
    return float(v.mean()) if v.size else 0.0


def _lag1(e):
    c = e - e.mean()
    d = float(np.dot(c, c))
    return float(np.dot(c[1:], c[:-1]) / d) if d > 0 else 0.0


def _halflife(phi):
    if phi <= 0:
        return 0.0
    if phi >= 1:
        return float("inf")
    return float(-np.log(2) / np.log(phi))


def exp1_persistence_sweep():
    """Main boundary: settled PnL vs mean-reversion speed for each threshold."""
    out = {}
    for phi in (0.0, 0.3, 0.5, 0.7, 0.85, 0.95, 0.99):
        paths = _paths(SEED + 1000, phi)
        rec = {"halflife": _halflife(phi), "lag1": _mean([_lag1(p["e_te"]) for p in paths])}
        for method in ("fixed", "iid", "block"):
            pnl, ent = [], []
            for p in paths:
                thr = _threshold(p["e_tr"], method, None)
                g, n = _trade(p["e_te"], p["u"][T_TRAIN:], thr)
                pnl.append(g)
                ent.append(n)
            rec[method] = dict(pnl=_mean(pnl), entries=_mean(ent))
        hl = _halflife(phi)
        rec["halflife"] = hl if np.isfinite(hl) else -1.0
        out[str(phi)] = rec
    return out


def exp2_threshold_scale():
    """How far each resampler's threshold drifts from the true excursion scale."""
    out = {}
    for phi in (0.0, 0.5, 0.85, 0.95, 0.99):
        paths = _paths(SEED + 2000, phi)
        ratios = {m: [] for m in ("fixed", "iid", "block")}
        realized = []
        beta_err = []
        for p in paths:
            u_te = p["u"][T_TRAIN:]
            realized.append(float(np.max(np.abs(u_te))))
            beta_err.append(abs(p["bh"] - BETA))
            for m in ratios:
                ratios[m].append(_threshold(p["e_tr"], m, None) / SIG_U)
        row = {m: _mean(v) for m, v in ratios.items()}
        row["realized_max_over_sigma"] = _mean(realized)
        row["beta_abs_err"] = _mean(beta_err)
        out[str(phi)] = row
    return out


def exp3_holding_horizon():
    """Does a longer holding period rescue a slow-reverting spread?"""
    out = {}
    for phi in (0.85, 0.95, 0.99):
        paths = _paths(SEED + 3000, phi)
        rec = {}
        for H in (2, 4, 8, 16, 32):
            pnl = []
            for p in paths:
                thr = _threshold(p["e_tr"], "block", None)
                g, _ = _trade(p["e_te"], p["u"][T_TRAIN:], thr, max_hold=H)
                pnl.append(g)
            rec[str(H)] = _mean(pnl)
        rec["halflife"] = _halflife(phi)
        out[str(phi)] = rec
    return out


def exp4_two_layers():
    """Attribute the failure to beta error vs resampling vs absent signal."""
    out = {}
    for phi in (0.7, 0.9, 0.97, 0.99):
        paths = _paths(SEED + 4000, phi)
        rec = {}
        for beta_kind in ("est", "oracle"):
            for method in ("iid", "block"):
                pnl = []
                for p in paths:
                    if beta_kind == "est":
                        sig = p["e_te"]
                    else:
                        sig = p["u"][T_TRAIN:]          # oracle beta => true spread
                    thr = _threshold(p["e_tr"], method, None)
                    g, _ = _trade(sig, p["u"][T_TRAIN:], thr)
                    pnl.append(g)
                rec[f"{beta_kind}_{method}"] = _mean(pnl)
        out[str(phi)] = rec
    return out


def exp5_block_length():
    """How much blocking does persistence require? block=1 collapses to iid."""
    out = {}
    phi = 0.9
    paths = _paths(SEED + 5000, phi)
    for blk in (1, 2, 4, 8, 16, 32):
        pnl, thr = [], []
        for p in paths:
            th = _threshold(p["e_tr"], "block", None, block=blk)
            g, _ = _trade(p["e_te"], p["u"][T_TRAIN:], th)
            pnl.append(g)
            thr.append(th / SIG_U)
        out[str(blk)] = dict(pnl=_mean(pnl), threshold=_mean(thr))
    return out


def main():
    res = dict(
        config=dict(SEED=SEED, N_PATHS=N_PATHS, T_TRAIN=T_TRAIN, T_TEST=T_TEST,
                    SIG_X=SIG_X, SIG_U=SIG_U, BETA=BETA, B=B, BLOCK=BLOCK,
                    ENTRY=ENTRY, EXIT=EXIT, STOP=STOP, MAX_HOLD=MAX_HOLD,
                    COST=COST),
        persistence=exp1_persistence_sweep(),
        threshold_scale=exp2_threshold_scale(),
        holding_horizon=exp3_holding_horizon(),
        two_layers=exp4_two_layers(),
        block_length=exp5_block_length(),
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    pe = res["persistence"]
    phis = [0.0, 0.3, 0.5, 0.7, 0.85, 0.95, 0.99]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for m, c in (("fixed", "#888888"), ("iid", "#b04a4a"), ("block", "#2f8f5b")):
        ax.plot(phis, [pe[str(p)][m]["pnl"] for p in phis], "o-", color=c, label=m)
    ax.axhline(0, ls="--", color="black", lw=1)
    ax.set_xlabel("residual persistence phi  (half-life grows ->)")
    ax.set_ylabel("settled net PnL over test window")
    ax.set_title("Bootstrap stays conservative; all methods fade as phi -> 1")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_persistence.png"), dpi=140)
    plt.close(fig)

    ts = res["threshold_scale"]
    ps = [0.0, 0.5, 0.85, 0.95, 0.99]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for m, c in (("fixed", "#888888"), ("iid", "#b04a4a"), ("block", "#2f8f5b")):
        ax.plot(ps, [ts[str(p)][m] for p in ps], "o-", color=c, label=m + " threshold")
    ax.plot(ps, [ts[str(p)]["realized_max_over_sigma"] for p in ps], "s--",
            color="#3b6ea8", label="realized max|u| / sigma")
    ax.set_xlabel("residual persistence phi")
    ax.set_ylabel("threshold / sigma_u")
    ax.set_title("Bootstrap threshold sits above realized excursions at every phi")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_threshold_scale.png"), dpi=140)
    plt.close(fig)

    hh = res["holding_horizon"]
    Hs = [2, 4, 8, 16, 32]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for phi, c in ((0.85, "#2f8f5b"), (0.95, "#3b6ea8"), (0.99, "#b04a4a")):
        ax.plot(Hs, [hh[str(phi)][str(H)] for H in Hs], "o-", color=c,
                label="phi=%.2f (hl=%.1f)" % (phi, hh[str(phi)]["halflife"]))
    ax.axhline(0, ls="--", color="black", lw=1)
    ax.set_xlabel("max holding period (days)")
    ax.set_ylabel("settled net PnL (block threshold)")
    ax.set_title("A longer hold lifts phi=0.99 slightly, never back to fast-reversion PnL")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_holding.png"), dpi=140)
    plt.close(fig)

    tl = res["two_layers"]
    phis4 = [0.7, 0.9, 0.97, 0.99]
    keys = [("est_iid", "#b04a4a", "est beta + iid"),
            ("est_block", "#e08a3c", "est beta + block"),
            ("oracle_iid", "#7b5ea7", "oracle beta + iid"),
            ("oracle_block", "#2f8f5b", "oracle beta + block")]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for k, c, lab in keys:
        ax.plot(phis4, [tl[str(p)][k] for p in phis4], "o-", color=c, label=lab)
    ax.axhline(0, ls="--", color="black", lw=1)
    ax.set_xlabel("residual persistence phi")
    ax.set_ylabel("settled net PnL")
    ax.set_title("iid ≈ block at every phi; the collapse comes from the signal")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_two_layers.png"), dpi=140)
    plt.close(fig)

    bl = res["block_length"]
    blks = [1, 2, 4, 8, 16, 32]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(blks, [bl[str(b)]["pnl"] for b in blks], "o-", color="#2f8f5b",
            label="settled PnL")
    ax.axhline(0, ls="--", color="black", lw=1)
    ax2 = ax.twinx()
    ax2.plot(blks, [bl[str(b)]["threshold"] for b in blks], "s--",
             color="#b04a4a", label="threshold / sigma")
    ax.set_xlabel("block length")
    ax.set_ylabel("settled net PnL")
    ax2.set_ylabel("threshold / sigma_u")
    ax.set_title("phi=0.9: block length never moves a max-excursion threshold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_block_length.png"), dpi=140)
    plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
