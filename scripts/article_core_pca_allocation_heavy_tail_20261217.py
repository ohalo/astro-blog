"""PCA allocation under heavy tails: the POINT estimate survives, the CONFIDENCE
interval does not — a controlled experiment with known ground truth.

N assets are driven by K Gaussian-or-t factors plus idiosyncratic noise. The
population covariance Sigma is known exactly, so we can score both the PCA
subspace (principal angle) and the coverage of nominal 95% confidence intervals.

Five experiments:
  1. eigenvalue CI: Gaussian asymptotic interval vs iid bootstrap, across df.
  2. risk CI:   the textbook 2*sigma^4/T variance interval vs bootstrap.
  3. subspace:  principal angle of the top-K PCA subspace vs df (point estimate).
  4. sample size: does a longer T repair coverage when the 4th moment is infinite?
  5. winsorize: does truncating extreme returns repair coverage? (a remedy)

All numbers come from this script. Results -> public/images/<slug>/results.json.
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "pca-factor-portfolio-allocation-heavy-tail"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261217
N = 30
K = 3
LAM = np.array([12.0, 5.0, 2.5])
SIG_E = 0.6
REPS = 320
B = 199
T_DEFAULT = 240
DF_GRID = [float("inf"), 12.0, 6.0, 4.0, 3.0]


def _std_t(rng, df, shape):
    """t with unit variance (df>2); df=inf -> standard normal."""
    if np.isinf(df):
        return rng.normal(0, 1, shape)
    z = rng.standard_t(df, shape)
    return z * np.sqrt((df - 2.0) / df)


def _setup(rng, df, T, n=N):
    L = rng.normal(0, 1, (n, K))
    L /= np.linalg.norm(L, axis=0)                 # columns orthonormal-ish
    Sigma = L @ np.diag(LAM) @ L.T + SIG_E ** 2 * np.eye(n)
    F = _std_t(rng, df, (T, K)) * np.sqrt(LAM)[None, :]
    E = _std_t(rng, df, (T, n)) * SIG_E
    X = F @ L.T + E
    return L, Sigma, X


def _top_eig(S, k=1):
    w = np.linalg.eigvalsh(S)
    return float(w[-k:].mean()) if k > 1 else float(w[-1])


def _gaussian_eig_ci(S, T):
    lam = _top_eig(S)
    se = np.sqrt(2.0 * lam ** 2 / T)
    return lam - 1.96 * se, lam + 1.96 * se


def _boot_eig_ci(X, T):
    # fixed seed: reproducible across runs, and common random numbers across reps
    rng = np.random.default_rng(SEED + 7777)
    vals = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, T, T)
        Xb = X[idx]
        vals[b] = _top_eig((Xb.T @ Xb) / (T - 1))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _cover(lo, hi, truth):
    return 1.0 if lo <= truth <= hi else 0.0


def exp_eigenvalue_ci():
    out = {}
    for df in DF_GRID:
        rng = np.random.default_rng(SEED + 1000 + int(df if np.isfinite(df) else 0))
        # ground truth lambda_1 fixed by LAM design (largest population eigenvalue)
        covers_g, covers_b = [], []
        widths_g, widths_b = [], []
        for _ in range(REPS):
            L, Sigma, X = _setup(rng, df, T_DEFAULT)
            true_lam = float(np.linalg.eigvalsh(Sigma)[-1])
            S = (X.T @ X) / (T_DEFAULT - 1)
            glo, ghi = _gaussian_eig_ci(S, T_DEFAULT)
            blo, bhi = _boot_eig_ci(X, T_DEFAULT)
            covers_g.append(_cover(glo, ghi, true_lam))
            covers_b.append(_cover(blo, bhi, true_lam))
            widths_g.append(ghi - glo)
            widths_b.append(bhi - blo)
        key = "gauss" if np.isinf(df) else "t" + str(int(df))
        out[key] = dict(gauss_cov=float(np.mean(covers_g)),
                        boot_cov=float(np.mean(covers_b)),
                        gauss_width=float(np.mean(widths_g)),
                        boot_width=float(np.mean(widths_b)))
    return out


def exp_risk_ci():
    """CI for the variance of the equal-weight portfolio return."""
    out = {}
    brng = np.random.default_rng(SEED + 8888)   # fixed-seed bootstrap resamples
    for df in DF_GRID:
        rng = np.random.default_rng(SEED + 2000 + int(df if np.isfinite(df) else 0))
        # true variance of equal-weight portfolio, averaged over loadings draw
        cg, cb = [], []
        wg, wb = [], []
        for _ in range(REPS):
            L, Sigma, X = _setup(rng, df, T_DEFAULT)
            w = np.ones(N) / N
            true_var = float(w @ Sigma @ w)
            p = X @ w
            s2 = float(np.var(p, ddof=1))
            se = np.sqrt(2.0 * s2 ** 2 / T_DEFAULT)
            cg.append(_cover(s2 - 1.96 * se, s2 + 1.96 * se, true_var))
            wg.append(2 * 1.96 * se)
            vals = np.array([np.var(p[brng.integers(0, T_DEFAULT, T_DEFAULT)], ddof=1)
                             for _ in range(B)])
            cb.append(_cover(float(np.percentile(vals, 2.5)),
                             float(np.percentile(vals, 97.5)), true_var))
            wb.append(float(np.percentile(vals, 97.5) - np.percentile(vals, 2.5)))
        key = "gauss" if np.isinf(df) else "t" + str(int(df))
        out[key] = dict(gauss_cov=float(np.mean(cg)), boot_cov=float(np.mean(cb)),
                        gauss_width=float(np.mean(wg)), boot_width=float(np.mean(wb)))
    return out


def _principal_angle(S, Sigma, k=K):
    vals, vecs = np.linalg.eigh(S)
    U = vecs[:, -k:]
    tv, tvecs = np.linalg.eigh(Sigma)
    V = tvecs[:, -k:]
    M = U.T @ V
    s = np.linalg.svd(M, compute_uv=False)
    s = np.clip(s, -1, 1)
    return float(np.arccos(min(s.min(), 1.0)))   # largest principal angle (rad)


def exp_subspace():
    out = {}
    for df in DF_GRID:
        rng = np.random.default_rng(SEED + 3000 + int(df if np.isfinite(df) else 0))
        ang = []
        for _ in range(REPS):
            L, Sigma, X = _setup(rng, df, T_DEFAULT)
            S = (X.T @ X) / (T_DEFAULT - 1)
            ang.append(_principal_angle(S, Sigma))
        key = "gauss" if np.isinf(df) else "t" + str(int(df))
        out[key] = dict(angle_rad=float(np.mean(ang)),
                        angle_deg=float(np.degrees(np.mean(ang))))
    return out


def exp_sample_size():
    """Gaussian CI coverage for lambda1 at df=3 vs Gaussian, as T grows."""
    out = {}
    for T in (60, 120, 240, 480, 960):
        rec = {}
        for df in (float("inf"), 3.0):
            rng = np.random.default_rng(SEED + 4000 + T)
            cg = []
            for _ in range(REPS):
                L, Sigma, X = _setup(rng, df, T)
                true_lam = float(np.linalg.eigvalsh(Sigma)[-1])
                S = (X.T @ X) / (T - 1)
                lo, hi = _gaussian_eig_ci(S, T)
                cg.append(_cover(lo, hi, true_lam))
            key = "gauss" if np.isinf(df) else "t3"
            rec[key] = float(np.mean(cg))
        out[str(T)] = rec
    return out


def exp_winsorize():
    """Clip returns to a quantile band, then compare two rescales: restore the
    TRUE marginal scale vs restore the PRE-CLIP sample scale. Trimming alone
    shrinks variance, so the scale you restore decides whether the CI recovers."""
    out = {}
    for q in (0.0, 0.02, 0.05, 0.10):
        rng = np.random.default_rng(SEED + 6000 + int(q * 1000))
        cg_true, cg_sample, ang = [], [], []
        for _ in range(REPS):
            L, Sigma, X = _setup(rng, 3.0, T_DEFAULT)
            true_lam = float(np.linalg.eigvalsh(Sigma)[-1])
            if q > 0:
                pre = np.sqrt(X.var(axis=0))          # sample scale before trim
                lo = np.quantile(X, q, axis=0)
                hi = np.quantile(X, 1 - q, axis=0)
                Xc = np.clip(X, lo, hi)
                sd = np.sqrt(Xc.var(axis=0))
                X_true = Xc * (np.sqrt(np.diag(Sigma)) / np.maximum(sd, 1e-9))
                X_samp = Xc * (pre / np.maximum(sd, 1e-9))
            else:
                X_true = X_samp = X
            for Xv, bucket in ((X_true, cg_true), (X_samp, cg_sample)):
                S = (Xv.T @ Xv) / (T_DEFAULT - 1)
                gl, gh = _gaussian_eig_ci(S, T_DEFAULT)
                bucket.append(_cover(gl, gh, true_lam))
            ang.append(_principal_angle((X_true.T @ X_true) / (T_DEFAULT - 1), Sigma))
        out[str(q)] = dict(gauss_cov=float(np.mean(cg_true)),
                           gauss_cov_sample_scale=float(np.mean(cg_sample)),
                           angle_rad=float(np.mean(ang)))
    return out


def main():
    res = dict(
        config=dict(SEED=SEED, N=N, K=K, LAM=list(LAM), SIG_E=SIG_E,
                    REPS=REPS, B=B, T_DEFAULT=T_DEFAULT,
                    DF_GRID=["inf" if np.isinf(d) else d for d in DF_GRID]),
        eigenvalue_ci=exp_eigenvalue_ci(),
        risk_ci=exp_risk_ci(),
        subspace=exp_subspace(),
        sample_size=exp_sample_size(),
        winsorize=exp_winsorize(),
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    dfl = ["gauss", "t12", "t6", "t4", "t3"]
    xt = ["inf", "12", "6", "4", "3"]
    ec = res["eigenvalue_ci"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(range(5), [ec[d]["gauss_cov"] for d in dfl], "o-",
            color="#b04a4a", label="Gaussian asymptotic 95% CI")
    ax.plot(range(5), [ec[d]["boot_cov"] for d in dfl], "s--",
            color="#2f8f5b", label="iid bootstrap 95% CI")
    ax.axhline(0.95, ls="--", color="black", lw=1, label="nominal 0.95")
    ax.set_xticks(range(5))
    ax.set_xticklabels(xt)
    ax.set_xlabel("innovation degrees of freedom (smaller = heavier tail)")
    ax.set_ylabel("empirical coverage of lambda_1")
    ax.set_title("Gaussian CI holds at df=inf and collapses under heavy tails")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_eigenvalue_ci.png"), dpi=140)
    plt.close(fig)

    rc = res["risk_ci"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(range(5), [rc[d]["gauss_cov"] for d in dfl], "o-",
            color="#b04a4a", label="Gaussian variance CI")
    ax.plot(range(5), [rc[d]["boot_cov"] for d in dfl], "s--",
            color="#2f8f5b", label="bootstrap variance CI")
    ax.axhline(0.95, ls="--", color="black", lw=1, label="nominal 0.95")
    ax.set_xticks(range(5))
    ax.set_xticklabels(xt)
    ax.set_xlabel("innovation degrees of freedom")
    ax.set_ylabel("empirical coverage of portfolio variance")
    ax.set_title("The textbook 2*sigma^4/T interval under-covers when tails are fat")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_risk_ci.png"), dpi=140)
    plt.close(fig)

    sc = res["subspace"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(range(5), [sc[d]["angle_deg"] for d in dfl], "o-", color="#3b6ea8")
    ax.set_xticks(range(5))
    ax.set_xticklabels(xt)
    ax.set_xlabel("innovation degrees of freedom")
    ax.set_ylabel("top-K principal angle (degrees)")
    ax.set_title("Point estimate degrades gracefully even at df=3")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_subspace.png"), dpi=140)
    plt.close(fig)

    ss = res["sample_size"]
    Ts = [60, 120, 240, 480, 960]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(Ts, [ss[str(t)]["gauss"] for t in Ts], "o-",
            color="#3b6ea8", label="Gaussian data")
    ax.plot(Ts, [ss[str(t)]["t3"] for t in Ts], "s--",
            color="#b04a4a", label="t(3) data")
    ax.axhline(0.95, ls="--", color="black", lw=1, label="nominal 0.95")
    ax.set_xlabel("sample length T")
    ax.set_ylabel("Gaussian-CI coverage of lambda_1")
    ax.set_title("At df=3 a longer sample does not repair the interval")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_sample_size.png"), dpi=140)
    plt.close(fig)

    wz = res["winsorize"]
    qs = ["0.0", "0.02", "0.05", "0.1"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(qs, [wz[q]["gauss_cov"] for q in qs], "o-",
            color="#2f8f5b", label="restore true scale")
    ax.plot(qs, [wz[q]["gauss_cov_sample_scale"] for q in qs], "s--",
            color="#b04a4a", label="restore sample scale")
    ax.axhline(0.95, ls="--", color="black", lw=1)
    ax.set_xlabel("two-sided winsorization quantile (0 = raw)")
    ax.set_ylabel("Gaussian-CI coverage of lambda_1 at t(3)")
    ax.set_title("Trimming helps only when the correct scale is restored")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_winsorize.png"), dpi=140)
    plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
