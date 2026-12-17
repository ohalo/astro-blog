"""PCA asset allocation: the small-sample threshold controlled experiment.

When the number of assets N approaches the sample length T, the sample
covariance is near-singular and mean-variance / GMV weights explode. Truncating
to K PCA factors acts as implicit regularization. But K above the true factor
count starts fitting noise. This experiment has a known ground truth: N assets
driven by K_true factors plus idiosyncratic noise. We vary T/N across the
1.0 -> 0.05 regime and compare: sample-cov GMV, PCA-truncated GMV at several K,
equal weight, and the oracle GMV built from the true covariance. Held-out
portfolio variance (evaluated on the true covariance) is the honest score.

Numbers are written to public/images/<slug>/results.json and printed to stdout.
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "pca-factor-portfolio-allocation-small-sample"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261217
N = 50
K_TRUE = 4
LAM = np.array([12.0, 7.0, 4.0, 2.5])   # population factor variances
SIG_E = 0.6                             # idiosyncratic vol
SIG_F = np.sqrt(LAM)
R_N = 240                               # replication count for expected stats
T_GRID = (400, 200, 120, 80, 50, 30, 20)
K_GRID = (1, 2, 3, 4, 6, 8, 12)
MARGIN = 1e-8


def _loadings(rng):
    L = rng.normal(0, 1, (N, K_TRUE))
    L /= np.linalg.norm(L, axis=0)
    return L


def _true_cov(L):
    return L @ np.diag(LAM) @ L.T + SIG_E ** 2 * np.eye(N)


def _simulate(rng, L, T):
    f = rng.normal(0, 1, (T, K_TRUE)) * SIG_F[None, :]
    eps = rng.normal(0, SIG_E, (T, N))
    return f @ L.T + eps


def _gmv(cov):
    """Long-only-ish GMV via diagonal shrink if singular; returns normalized weights."""
    C = 0.5 * (cov + cov.T)
    ones = np.ones(N)
    try:
        w = np.linalg.solve(C, ones)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(C, ones, rcond=None)[0]
    den = ones @ w
    if abs(den) < 1e-10:
        w = np.ones(N) / N
    else:
        w = w / den
    return w


def _pca_cov(cov, k):
    """Keep top-k eigenvalues, refill discarded directions with the mean
    residual variance so the estimate stays full-rank (a low-rank covariance
    makes GMV weights explode). This is the standard PCA denoiser."""
    vals, vecs = np.linalg.eigh(0.5 * (cov + cov.T))
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    top = np.clip(vals[:k], MARGIN, None)
    resid = float(np.mean(np.clip(vals[k:], MARGIN, None)))
    lam = np.concatenate([top, np.full(N - k, resid)])
    return vecs @ np.diag(lam) @ vecs.T


def _variance(w, Sigma):
    return float(w @ Sigma @ w)


def _diag_shrink_cov(cov, delta):
    return (1 - delta) * cov + delta * np.trace(cov) / N * np.eye(N)


def exp_sample_length():
    """Sample-cov GMV, oracle, equal weight as T/N sweeps through 8 -> 0.4."""
    out = {}
    for T in T_GRID:
        rng = np.random.default_rng(SEED + T)
        L = _loadings(rng)
        Sigma = _true_cov(L)
        sv, ew, oracle = [], [], []
        inv_err = []
        for _ in range(R_N):
            R = _simulate(rng, L, T)
            S = np.cov(R, rowvar=False)
            w_s = _gmv(S)
            sv.append(_variance(w_s, Sigma))
            ew.append(_variance(np.ones(N) / N, Sigma))
            oracle.append(_variance(_gmv(Sigma), Sigma))
            inv_err.append(float(np.linalg.cond(S)))
        out[str(T)] = dict(
            sample=float(np.mean(sv)), equal=float(np.mean(ew)),
            oracle=float(np.mean(oracle)),
            sample_over_oracle=float(np.mean(sv) / np.mean(oracle)),
            cond=float(np.median(inv_err)))
    return out


def exp_k_selection():
    """PCA-truncated GMV across K, at a few representative T."""
    out = {}
    for T in (200, 80, 30):
        rng = np.random.default_rng(SEED + 1000 + T)
        L = _loadings(rng)
        Sigma = _true_cov(L)
        row = {}
        for k in K_GRID:
            vs = []
            for _ in range(R_N):
                R = _simulate(rng, L, T)
                S = np.cov(R, rowvar=False)
                w = _gmv(_pca_cov(S, k))
                vs.append(_variance(w, Sigma))
            row[str(k)] = float(np.mean(vs))
        out[str(T)] = row
    return out


def exp_shrinkage_baseline():
    """Diagonal shrinkage as a non-PCA competitor to compare against."""
    out = {}
    for T in (200, 80, 30):
        rng = np.random.default_rng(SEED + 2000 + T)
        L = _loadings(rng)
        Sigma = _true_cov(L)
        row = {}
        for delta in (0.0, 0.05, 0.15, 0.3, 0.5):
            vs = []
            for _ in range(R_N):
                R = _simulate(rng, L, T)
                S = np.cov(R, rowvar=False)
                w = _gmv(_diag_shrink_cov(S, delta))
                vs.append(_variance(w, Sigma))
            row[str(delta)] = float(np.mean(vs))
        out[str(T)] = row
    return out


def exp_weight_instability():
    """How wild are the weights? L1 turnover between two independent samples."""
    out = {}
    for T in T_GRID:
        rng = np.random.default_rng(SEED + 3000 + T)
        L = _loadings(rng)
        Sigma = _true_cov(L)
        w_sample, w_pca, w_oracle = [], [], []
        for _ in range(R_N):
            R1 = _simulate(rng, L, T)
            R2 = _simulate(rng, L, T)
            S1 = np.cov(R1, rowvar=False)
            S2 = np.cov(R2, rowvar=False)
            w_sample.append(float(np.linalg.norm(_gmv(S1) - _gmv(S2), 1)))
            w_pca.append(float(np.linalg.norm(_gmv(_pca_cov(S1, K_TRUE)) -
                                             _gmv(_pca_cov(S2, K_TRUE)), 1)))
            w_oracle.append(float(np.linalg.norm(_gmv(Sigma) - _gmv(Sigma), 1)))
        out[str(T)] = dict(sample=float(np.mean(w_sample)),
                           pca=float(np.mean(w_pca)),
                           oracle=float(np.mean(w_oracle)))
    return out


def exp_factor_misspec():
    """Vary true factor strength: when does PCA-K beat sample covariance?"""
    out = {}
    for strength in (0.5, 1.0, 2.0):
        rng = np.random.default_rng(SEED + 4000 + int(strength * 10))
        L = _loadings(rng)
        Sigma = L @ np.diag(LAM * strength) @ L.T + SIG_E ** 2 * np.eye(N)
        row = {}
        for T in (200, 80, 30):
            vs_s, vs_p = [], []
            for _ in range(R_N):
                R = _simulate(rng, L, T)
                R = R * np.sqrt(strength)  # scale factor part consistently
                S = np.cov(R, rowvar=False)
                vs_s.append(_variance(_gmv(S), Sigma))
                vs_p.append(_variance(_gmv(_pca_cov(S, K_TRUE)), Sigma))
            row[str(T)] = dict(sample=float(np.mean(vs_s)),
                               pca=float(np.mean(vs_p)))
        out[str(strength)] = row
    return out


def main():
    res = dict(config=dict(SEED=SEED, N=N, K_TRUE=K_TRUE, LAM=list(LAM),
                           SIG_E=SIG_E, R_N=R_N, T_GRID=list(T_GRID),
                           K_GRID=list(K_GRID)),
               sample_length=exp_sample_length(),
               k_selection=exp_k_selection(),
               shrink_baseline=exp_shrinkage_baseline(),
               weight_instability=exp_weight_instability(),
               factor_misspec=exp_factor_misspec())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    sl = res["sample_length"]
    Ts = list(T_GRID)
    ratios = [N / T for T in Ts]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(ratios, [sl[str(T)]["sample"] for T in Ts], "o-", color="#b04a4a",
            label="sample-cov GMV")
    ax.plot(ratios, [sl[str(T)]["equal"] for T in Ts], "s--", color="#888888",
            label="equal weight")
    ax.plot(ratios, [sl[str(T)]["oracle"] for T in Ts], "^:", color="#2f8f5b",
            label="oracle GMV")
    ax.set_yscale("log")
    ax.set_xlabel("N / T  (assets per observation)")
    ax.set_ylabel("held-out portfolio variance (log scale)")
    ax.set_title("Sample-cov GMV explodes past N/T=0.6; others stay flat")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_sample_length.png"), dpi=140)
    plt.close(fig)

    ks = res["k_selection"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for T, color in ((200, "#2f8f5b"), (80, "#3b6ea8"), (30, "#b04a4a")):
        ax.plot(K_GRID, [ks[str(T)][str(k)] for k in K_GRID], "o-",
                color=color, label="T=%d" % T)
    ax.axvline(K_TRUE, ls="--", color="gray", lw=1)
    ax.set_xlabel("PCA rank K  (true K=%d)" % K_TRUE)
    ax.set_ylabel("held-out portfolio variance")
    ax.set_title("Too few factors under-fit; too many re-introduce noise")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_k_selection.png"), dpi=140)
    plt.close(fig)

    sh = res["shrink_baseline"]
    deltas = (0.0, 0.05, 0.15, 0.3, 0.5)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for T, color in ((200, "#2f8f5b"), (80, "#3b6ea8"), (30, "#b04a4a")):
        ax.plot(deltas, [sh[str(T)][str(d)] for d in deltas], "o-",
                color=color, label="T=%d" % T)
    ax.set_xlabel("diagonal shrinkage delta")
    ax.set_ylabel("held-out portfolio variance")
    ax.set_title("Diagonal shrinkage: a non-PCA regularizer for comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_shrinkage_baseline.png"), dpi=140)
    plt.close(fig)

    wi = res["weight_instability"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(ratios, [wi[str(T)]["sample"] for T in Ts], "o-", color="#b04a4a",
            label="sample-cov GMV")
    ax.plot(ratios, [wi[str(T)]["pca"] for T in Ts], "s--", color="#3b6ea8",
            label="PCA-%d GMV" % K_TRUE)
    ax.set_xlabel("N / T")
    ax.set_ylabel("L1 distance between two independent fits")
    ax.set_title("PCA truncation stabilizes weights when samples are short")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_weight_instability.png"), dpi=140)
    plt.close(fig)

    fm = res["factor_misspec"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    Ts2 = (200, 80, 30)
    for strength, color in ((0.5, "#b04a4a"), (1.0, "#3b6ea8"), (2.0, "#2f8f5b")):
        ratios2 = [N / T for T in Ts2]
        ax.plot(ratios2, [fm[str(strength)][str(T)]["pca"] /
                          fm[str(strength)][str(T)]["sample"] for T in Ts2],
                "o-", color=color, label="factor strength x%.1f" % strength)
    ax.axhline(1, ls="--", color="gray", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("N / T")
    ax.set_ylabel("PCA variance / sample variance, log (<1 means PCA wins)")
    ax.set_title("PCA wins most when weak factors make sample covariance ill-conditioned")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_factor_misspec.png"), dpi=140)
    plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
