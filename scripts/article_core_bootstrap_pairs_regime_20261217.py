"""Regime-dependent pairs trading: bootstrap thresholds when cointegration drifts.

A rolling beta is estimated online from a short window; the true cointegration
slope jumps between a bull and a bear value. We quantify: (1) how a full-sample
beta turns a stationary spread into a near random walk; (2) whether any fixed
threshold method can rescue a wrong beta; (3) what a volatility regime switch
does to one pooled threshold; (4) how the best rolling window scales with the
regime duration; (5) how the bootstrap block length behaves under switching.

All methods consume the same price paths and the same bootstrap index tables.
Numbers are written to public/images/<slug>/results.json and printed to stdout.
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "bootstrap-pairs-trading-regime-dependence"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261217
N_PATHS = 160
T_TRAIN = 240
T_TEST = 240
SIG_X = 1.0
PHI = 0.75
SIG_U = 0.8
BETA_BULL = 1.3
BETA_BEAR = 0.6
DUR = 80
B = 399
BLOCK = 8
NEAR = 60
ENTRY, EXIT, STOP, MAX_HOLD = 1.0, 0.2, 2.5, 10
COST = 0.01


def _gen(rng, delta, dur, vol_ratio):
    T = T_TRAIN + T_TEST
    p = 1.0 / dur
    s = np.zeros(T, dtype=int)
    for t in range(1, T):
        s[t] = 1 - s[t - 1] if rng.random() < p else s[t - 1]
    x = np.cumsum(rng.normal(0, SIG_X, T))
    betat = np.where(s == 0, BETA_BULL, BETA_BULL - delta)
    sig = np.where(s == 0, SIG_U, SIG_U * vol_ratio)
    u = np.zeros(T)
    e = rng.normal(0, 1, T)
    for t in range(1, T):
        u[t] = PHI * u[t - 1] + sig[t] * np.sqrt(1 - PHI ** 2) * e[t]
    y = betat * x + u
    return x, y, betat, s, u


def _roll_beta(x, y, W):
    T = len(x)
    k = np.ones(W)
    sxy = np.convolve(x * y, k, mode="valid")
    sxx = np.convolve(x * x, k, mode="valid")
    beta = np.empty(T)
    b0 = float(sxy[0] / sxx[0]) if sxx[0] > 1e-12 else 0.0
    beta[:W - 1] = b0
    beta[W - 1:] = np.divide(sxy, sxx, out=np.zeros_like(sxy), where=np.abs(sxx) > 1e-12)
    return beta


def _beta_methods(x, y, betat, W):
    full = float(np.dot(x[:T_TRAIN], y[:T_TRAIN]) / np.dot(x[:T_TRAIN], x[:T_TRAIN]))
    return {"full": np.full(len(x), full), "roll": _roll_beta(x, y, W),
            "oracle": betat.copy()}


def _threshold(e_train, rng, method, near_e=None, block=BLOCK):
    n = len(e_train)
    sd = float(e_train.std())
    if method == "fixed":
        return 2.0 * sd
    if method == "iid":
        idx = rng.integers(0, n, (B, n))
        mx = np.max(np.abs(e_train[idx]), axis=1)
        return float(np.percentile(mx, 95))
    src = near_e if (method == "nearblock" and near_e is not None) else e_train
    m = len(src)
    nb = int(np.ceil(m / block))
    starts = rng.integers(0, m - block + 1, (nb,))
    bidx = (starts[:, None] + np.arange(block)) % m
    blks = src[bidx].reshape(-1)
    mx = np.empty(B)
    for b in range(B):
        draw = rng.choice(blks, size=m, replace=True)
        mx[b] = np.max(np.abs(draw))
    return float(np.percentile(mx, 95))


def _trade(e, thr, state, cost=COST):
    z = e / thr
    n = len(z)
    pos = 0
    held = 0
    gross = 0.0
    turn = 0.0
    entries = 0
    pstate = np.zeros(2)
    for t in range(1, n):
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
            if abs(z[t - 1]) <= EXIT or abs(z[t - 1]) >= STOP or held >= MAX_HOLD:
                pos = 0
                held = 0
        g = prev * (e[t] - e[t - 1])
        gross += g
        turn += abs(pos - prev)
        pstate[state[t]] += g
    return gross - cost * turn, entries, pstate


def _trade_settle(e_sig, e_pay, thr, cost=COST):
    """Same entry logic driven by e_sig, but pnl settled on e_pay (true innovation)."""
    z = e_sig / thr
    n = len(z)
    pos = 0
    held = 0
    gross = 0.0
    turn = 0.0
    for t in range(1, n):
        prev = pos
        if pos == 0:
            if z[t - 1] >= ENTRY:
                pos = -1
            elif z[t - 1] <= -ENTRY:
                pos = 1
        else:
            held += 1
            if abs(z[t - 1]) <= EXIT or abs(z[t - 1]) >= STOP or held >= MAX_HOLD:
                pos = 0
                held = 0
        gross += prev * (e_pay[t] - e_pay[t - 1])
        turn += abs(pos - prev)
    return gross - cost * turn


def _lag1(e):
    c = e - e.mean()
    den = float(np.dot(c, c))
    return float(np.dot(c[1:], c[:-1]) / den) if den > 0 else 0.0


def _mean(arr):
    a = np.asarray(arr, dtype=float)
    return float(a[~np.isnan(a)].mean()) if np.any(~np.isnan(a)) else 0.0


def _paths(seed, delta, dur, vol_ratio, W):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(N_PATHS):
        x, y, betat, s, u = _gen(rng, delta, dur, vol_ratio)
        betas = _beta_methods(x, y, betat, W)
        out.append((x, y, betat, s, u, betas))
    return out


def exp1_drift_scan():
    out = {}
    for delta in (0.0, 0.2, 0.4, 0.6, 0.9):
        paths = _paths(SEED + 1000 + int(delta * 10), delta, DUR, 1.0, 60)
        rec = {}
        for bm in ("full", "roll", "oracle"):
            lag1, nets, tracks, settled = [], [], [], []
            for x, y, betat, s, u, betas in paths:
                bh = betas[bm]
                e_te = y[T_TRAIN:] - bh[T_TRAIN:] * x[T_TRAIN:]
                lag1.append(_lag1(e_te))
                tr = _threshold(y[:T_TRAIN] - bh[:T_TRAIN] * x[:T_TRAIN],
                                np.random.default_rng(0), "block")
                net, _, _ = _trade(e_te, tr, s[T_TRAIN:])
                nets.append(net)
                settled.append(_trade_settle(e_te, u[T_TRAIN:], tr))
                tracks.append(float(np.mean(np.abs(bh[T_TRAIN:] - betat[T_TRAIN:]))))
            rec[bm] = dict(lag1=float(np.mean(lag1)), net=float(np.mean(nets)),
                           settled=float(np.mean(settled)),
                           track=float(np.mean(tracks)))
        out[str(delta)] = rec
    return out


def exp2_threshold_rescue():
    out = {}
    for bm in ("full", "roll"):
        paths = _paths(SEED + 2000, 0.7, DUR, 1.0, 60)
        rec = {}
        for th in ("fixed", "iid", "block", "nearblock"):
            nets, settled, bull, bear, ent = [], [], [], [], []
            for x, y, betat, s, u, betas in paths:
                bh = betas[bm]
                e_tr = y[:T_TRAIN] - bh[:T_TRAIN] * x[:T_TRAIN]
                near = e_tr[-NEAR:]
                tr = _threshold(e_tr, np.random.default_rng(7), th, near_e=near)
                e_te = y[T_TRAIN:] - bh[T_TRAIN:] * x[T_TRAIN:]
                net, e, ps = _trade(e_te, tr, s[T_TRAIN:])
                nets.append(net)
                settled.append(_trade_settle(e_te, u[T_TRAIN:], tr))
                bull.append(ps[0])
                bear.append(ps[1])
                ent.append(e)
            rec[th] = dict(net=float(np.mean(nets)), settled=float(np.mean(settled)),
                           entries=float(np.mean(ent)),
                           bull=float(np.mean(bull)), bear=float(np.mean(bear)))
        out[bm] = rec
    return out


def exp3_vol_regime():
    out = {}
    for th in ("block", "nearblock"):
        rec = {}
        for vr in (1.0, 2.0, 3.0, 4.0):
            paths = _paths(SEED + 3000 + int(vr * 10), 0.0, DUR, vr, 60)
            exc_bull, exc_bear, nets = [], [], []
            for x, y, betat, s, u, betas in paths:
                bh = betas["oracle"]
                e_tr = y[:T_TRAIN] - bh[:T_TRAIN] * x[:T_TRAIN]
                near = e_tr[-NEAR:]
                tr = _threshold(e_tr, np.random.default_rng(11), th, near_e=near)
                e_te = y[T_TRAIN:] - bh[T_TRAIN:] * x[T_TRAIN:]
                st = s[T_TRAIN:]
                z = np.abs(e_te) / tr
                if np.any(st == 0):
                    exc_bull.append(float(np.mean(z[st == 0] > 1.0)))
                if np.any(st == 1):
                    exc_bear.append(float(np.mean(z[st == 1] > 1.0)))
                net, _, _ = _trade(e_te, tr, st)
                nets.append(net)
            rec[str(vr)] = dict(exc_bull=_mean(exc_bull),
                                exc_bear=_mean(exc_bear),
                                net=_mean(nets))
        out[th] = rec
    return out


def exp4_window_vs_duration():
    out = {}
    for dur in (20, 40, 80, 160, 320):
        rec = {}
        for W in (20, 40, 60, 120, 240):
            paths = _paths(SEED + 4000 + dur, 0.7, dur, 1.0, W)
            nets = []
            for x, y, betat, s, u, betas in paths:
                bh = betas["roll"]
                e_tr = y[:T_TRAIN] - bh[:T_TRAIN] * x[:T_TRAIN]
                tr = _threshold(e_tr, np.random.default_rng(13), "block")
                e_te = y[T_TRAIN:] - bh[T_TRAIN:] * x[T_TRAIN:]
                net, _, _ = _trade(e_te, tr, s[T_TRAIN:])
                nets.append(net)
            rec[str(W)] = float(np.mean(nets))
        out[str(dur)] = rec
    return out


def exp5_block_length():
    out = {}
    for blk in (1, 4, 8, 16, 32):
        paths = _paths(SEED + 5000, 0.6, DUR, 1.0, 60)
        nets, thresholds = [], []
        for x, y, betat, s, u, betas in paths:
            bh = betas["roll"]
            e_tr = y[:T_TRAIN] - bh[:T_TRAIN] * x[:T_TRAIN]
            tr = _threshold(e_tr, np.random.default_rng(17), "block", block=blk)
            e_te = y[T_TRAIN:] - bh[T_TRAIN:] * x[T_TRAIN:]
            net, _, _ = _trade(e_te, tr, s[T_TRAIN:])
            nets.append(net)
            thresholds.append(tr)
        out[str(blk)] = dict(net=float(np.mean(nets)),
                             threshold=float(np.mean(thresholds)))
    return out


def main():
    res = dict(config=dict(SEED=SEED, N_PATHS=N_PATHS, T_TRAIN=T_TRAIN,
                           T_TEST=T_TEST, SIG_X=SIG_X, PHI=PHI, SIG_U=SIG_U,
                           BETA_BULL=BETA_BULL, BETA_BEAR=BETA_BEAR, DUR=DUR,
                           B=B, BLOCK=BLOCK, NEAR=NEAR, COST=COST),
               drift_scan=exp1_drift_scan(),
               threshold_rescue=exp2_threshold_rescue(),
               vol_regime=exp3_vol_regime(),
               window_vs_duration=exp4_window_vs_duration(),
               block_length=exp5_block_length())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    ds = res["drift_scan"]
    deltas = [0.0, 0.2, 0.4, 0.6, 0.9]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for bm, color in (("full", "#b04a4a"), ("roll", "#3b6ea8"), ("oracle", "#2f8f5b")):
        axes[0].plot(deltas, [ds[str(d)][bm]["lag1"] for d in deltas], "o-",
                     color=color, label=bm)
    axes[0].axhline(PHI, ls="--", color="gray", lw=0.8)
    axes[0].set_ylabel("spread lag-1 autocorr")
    axes[0].set_title("Wrong beta turns spread into a random walk")
    axes[1].plot(deltas, [ds[str(d)]["full"]["net"] for d in deltas], "o-",
                 color="#b04a4a", label="full beta, book pnl")
    axes[1].plot(deltas, [ds[str(d)]["full"]["settled"] for d in deltas], "s--",
                 color="#7a3b3b", label="full beta, settled on true u")
    axes[1].plot(deltas, [ds[str(d)]["oracle"]["settled"] for d in deltas], "^:",
                 color="#2f8f5b", label="oracle, settled")
    axes[1].axhline(0, ls="--", color="gray", lw=0.8)
    axes[1].set_ylabel("OOS net pnl")
    axes[1].set_title("Book pnl soars but true edge stays flat")
    for ax in axes:
        ax.set_xlabel("beta jump Delta")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_drift_scan.png"), dpi=140)
    plt.close(fig)

    tr = res["threshold_rescue"]
    methods = ("fixed", "iid", "block", "nearblock")
    x = np.arange(len(methods))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for bm, ax, ttl in (("full", axes[0], "full-sample beta (wrong)"),
                        ("roll", axes[1], "rolling beta (tracking)")):
        ax.bar(x - 0.18, [tr[bm][m]["net"] for m in methods], 0.36,
               label="book pnl", color="#b04a4a", alpha=0.85)
        ax.bar(x + 0.18, [tr[bm][m]["settled"] for m in methods], 0.36,
               label="settled on true u", color="#3b6ea8", alpha=0.85)
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_xticks(x, methods)
        ax.set_title(ttl)
        ax.set_ylabel("OOS net pnl")
        ax.legend(fontsize=8)
    fig.suptitle("Threshold choice cannot rescue a wrong beta (settled view)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_threshold_rescue.png"), dpi=140)
    plt.close(fig)

    vr = res["vol_regime"]
    ratios = [1.0, 2.0, 3.0, 4.0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for th, color in (("block", "#b04a4a"), ("nearblock", "#2f8f5b")):
        axes[0].plot(ratios, [vr[th][str(r)]["exc_bull"] for r in ratios], "o-",
                     color=color, label=th)
        axes[1].plot(ratios, [vr[th][str(r)]["exc_bear"] for r in ratios], "o-",
                     color=color, label=th)
    for ax, ttl in ((axes[0], "low-vol bull state"), (axes[1], "high-vol bear state")):
        ax.axhline(0.05, ls="--", color="gray", lw=0.8)
        ax.set_xlabel("bear/bull residual vol ratio")
        ax.set_ylabel("P(|z|>1)")
        ax.set_title(ttl)
        ax.legend()
    fig.suptitle("A pooled threshold mis-sizes both states; near-window adapts")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_vol_regime.png"), dpi=140)
    plt.close(fig)

    wd = res["window_vs_duration"]
    durs = [20, 40, 80, 160, 320]
    ws = [20, 40, 60, 120, 240]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for dur in durs:
        ax.plot(ws, [wd[str(dur)][str(w)] for w in ws], "o-", label="dur=%d" % dur)
    ax.axhline(0, ls="--", color="gray", lw=0.8)
    ax.set_xlabel("rolling window W")
    ax.set_ylabel("OOS net pnl")
    ax.set_title("Shortest window wins at every regime duration")
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_window_vs_duration.png"), dpi=140)
    plt.close(fig)

    bl = res["block_length"]
    blocks = [1, 4, 8, 16, 32]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(blocks, [bl[str(b)]["net"] for b in blocks], "o-", color="#3b6ea8",
            label="net pnl")
    ax2 = ax.twinx()
    ax2.plot(blocks, [bl[str(b)]["threshold"] for b in blocks], "s--",
             color="#b04a4a", label="threshold")
    ax.axhline(0, ls="--", color="gray", lw=0.8)
    ax.set_xlabel("bootstrap block length")
    ax.set_ylabel("OOS net pnl")
    ax2.set_ylabel("threshold")
    ax.set_title("Block length tradeoff under a drifting beta")
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")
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
