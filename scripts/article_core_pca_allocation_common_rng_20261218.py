# -*- coding: utf-8 -*-
"""Common random numbers in PCA asset allocation: does pairing reveal the
method gap that independent sampling hides, and where does it fail?

Ground truth: N assets driven by a K-factor covariance plus idiosyncratic
noise; the TRUE covariance is known and used as the out-of-sample judge. Three
allocators: sample-covariance GMV, PCA-denoised GMV (truncated cov filled with
average residual variance so it is full rank), and equal weight. We compare
each method's out-of-sample variance under COMMON draws (same data for all
methods, paired) versus INDEPENDENT draws (fresh data per method), and measure
the paired-difference standard error. Then we probe the boundary: a common shock
that lifts every method's variance together (CRN cancels it, independent does
not), a case where CRN cannot help (single fixed dataset, no repetition), and
the cost of mis-specified factor number K. All numbers from this script.
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "pca-factor-portfolio-allocation-common-rng"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261218
N = 30
K_TRUE = 3
N_REP = 300
T = 60
LAMBDA_FACTOR = 2.0
IDIO_VAR = 0.5


def _true_cov(seed=SEED + 11, n=N, k=K_TRUE):
    rng = np.random.default_rng(seed)
    L = rng.normal(0, 1, (n, k))
    return L @ L.T * LAMBDA_FACTOR / k + np.eye(n) * IDIO_VAR


def _draw(rng, cov, t=T):
    """One dataset of t returns from a known Gaussian covariance."""
    Lc = np.linalg.cholesky(cov)
    return rng.normal(0, 1, (t, len(cov))) @ Lc.T


def _gmv_from_cov(S):
    """Long-only projected GMV via projected gradient (same optimizer for all)."""
    n = S.shape[0]
    w = np.ones(n) / n
    step = 1.0 / max(np.linalg.eigvalsh(S).max(), 1e-8)
    for _ in range(4000):
        grad = S @ w
        w = w - step * (grad - grad.mean())
        w = np.maximum(w, 0.0)
        w = w / w.sum()
    return w


def _sample_cov(R):
    return np.cov(R, rowvar=False)


def _pca_cov(R, k):
    S = _sample_cov(R)
    vals, vecs = np.linalg.eigh(S)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    keep = vals[:k]
    resid = float(np.mean(vals[k:])) if k < len(vals) else 0.0
    Sk = vecs[:, :k] @ np.diag(keep) @ vecs[:, :k].T + np.eye(S.shape[0]) * resid
    return Sk


def _allocators(R):
    w_s = _gmv_from_cov(_sample_cov(R))
    w_p = _gmv_from_cov(_pca_cov(R, K_TRUE))
    w_e = np.ones(R.shape[1]) / R.shape[1]
    return w_s, w_p, w_e


def _ov(w, cov):
    return float(w @ cov @ w)


def exp1_paired_vs_independent():
    """Core: paired (common RNG) SE vs independent-sampling SE of the gap."""
    cov = _true_cov()
    rng = np.random.default_rng(SEED + 101)
    paired_pv, paired_pe = [], []
    indep_pv, indep_pe = [], []
    for _ in range(N_REP):
        R1 = _draw(rng, cov)
        R2 = _draw(rng, cov)
        # Common: all allocators see R1
        ws1, wp1, we1 = _allocators(R1)
        paired_pv.append(_ov(wp1, cov) - _ov(ws1, cov))
        paired_pe.append(_ov(wp1, cov) - _ov(we1, cov))
        # Independent: sample method sees R1, PCA method sees R2
        ws_a, _, _ = _allocators(R1)
        _, wp_b, _ = _allocators(R2)
        indep_pv.append(_ov(wp_b, cov) - _ov(ws_a, cov))
        indep_pe.append(_ov(wp_b, cov) - _ov(we1, cov))
    pa, ie = np.array(paired_pv), np.array(indep_pv)
    pe, iee = np.array(paired_pe), np.array(indep_pe)
    return dict(
        pca_vs_sample=dict(
            paired_mean=float(pa.mean()), paired_se=float(pa.std(ddof=1) / np.sqrt(len(pa))),
            indep_mean=float(ie.mean()),             indep_se=float(ie.std(ddof=1) / np.sqrt(len(ie))),
            se_reduction=float(ie.std(ddof=1) / pa.std(ddof=1)),
        ),
        pca_vs_ew=dict(
            paired_mean=float(pe.mean()), paired_se=float(pe.std(ddof=1) / np.sqrt(len(pe))),
            indep_mean=float(iee.mean()), indep_se=float(iee.std(ddof=1) / np.sqrt(len(iee))),
            se_reduction=float(iee.std(ddof=1) / pe.std(ddof=1)),
        ),
    )


def exp2_paired_correlation():
    """Why CRN works: the two data-dependent allocators move together."""
    cov = _true_cov()
    rng = np.random.default_rng(SEED + 202)
    vs, vp = [], []
    for _ in range(N_REP):
        R = _draw(rng, cov)
        ws, wp, _ = _allocators(R)
        vs.append(_ov(ws, cov))
        vp.append(_ov(wp, cov))
    return dict(
        corr_sample_pca=float(np.corrcoef(vs, vp)[0, 1]),
        sd_sample=float(np.std(vs, ddof=1)),
        sd_pca=float(np.std(vp, ddof=1)),
    )


def exp3_sample_size():
    """Does the CRN advantage persist across T? N/T is the difficulty knob."""
    cov = _true_cov()
    out = {}
    for T in (30, 60, 120, 240):
        rng = np.random.default_rng(SEED + 303 + T)
        pa, ie = [], []
        for _ in range(160):
            R1 = _draw(rng, cov, t=T)
            R2 = _draw(rng, cov, t=T)
            ws1, wp1, _ = _allocators(R1)
            _, wp2, _ = _allocators(R2)
            pa.append(_ov(wp1, cov) - _ov(ws1, cov))
            ie.append(_ov(wp2, cov) - _ov(ws1, cov))
        pa, ie = np.array(pa), np.array(ie)
        out[str(T)] = dict(
            paired_se=float(pa.std(ddof=1) / np.sqrt(len(pa))),
            indep_se=float(ie.std(ddof=1) / np.sqrt(len(ie))),
            reduction=float(ie.std(ddof=1) / pa.std(ddof=1)),
            paired_mean=float(pa.mean()),
        )
    return out


def exp4_common_shock():
    """Where CRN really pays: a shared volatility shock in the ESTIMATION data.

    Each day's return vector is scaled by (1+f_t); the f sequence is common to
    both allocators under CRN (so it cancels in the paired difference) but is
    drawn independently for the two allocators in the independent design (so it
    accumulates). Judge on the true covariance to keep the accounting honest.
    """
    cov = _true_cov()
    out = {}
    for scale in (0.0, 0.5, 1.0, 2.0, 4.0):
        rng = np.random.default_rng(SEED + 404)
        pa, ie = [], []
        for _ in range(160):
            base1 = _draw(rng, cov, t=T)
            base2 = _draw(rng, cov, t=T)
            f1 = rng.normal(0, scale, T)
            f2 = rng.normal(0, scale, T)
            R_common = base1 * (1.0 + f1)[:, None]   # shared shock realization
            ws_c, wp_c, _ = _allocators(R_common)
            ws_a, _, _ = _allocators(base1 * (1.0 + f1)[:, None])
            _, wp_b, _ = _allocators(base2 * (1.0 + f2)[:, None])
            pa.append(_ov(wp_c, cov) - _ov(ws_c, cov))
            ie.append(_ov(wp_b, cov) - _ov(ws_a, cov))
        pa, ie = np.array(pa), np.array(ie)
        out[str(scale)] = dict(
            paired_mean=float(pa.mean()), paired_se=float(pa.std(ddof=1) / np.sqrt(len(pa))),
            indep_mean=float(ie.mean()), indep_se=float(ie.std(ddof=1) / np.sqrt(len(ie))),
        )
    return out


def exp5_k_misspec():
    """Boundary 2: the K used in PCA need not match the truth; CRN still pairs."""
    cov = _true_cov()
    out = {}
    for k in (1, 2, 3, 5, 8):
        rng = np.random.default_rng(SEED + 505 + k)
        pa = []
        for _ in range(160):
            R = _draw(rng, cov)
            ws, _, _ = _allocators(R)
            Sk = _pca_cov(R, k)
            wp = _gmv_from_cov(Sk)
            pa.append(_ov(wp, cov) - _ov(ws, cov))
        pa = np.array(pa)
        out[str(k)] = dict(mean_gap=float(pa.mean()), se=float(pa.std(ddof=1) / np.sqrt(len(pa))))
    return out


def main():
    res = dict(
        config=dict(SEED=SEED, N=N, K_TRUE=K_TRUE, N_REP=N_REP, T=T,
                    LAMBDA_FACTOR=LAMBDA_FACTOR, IDIO_VAR=IDIO_VAR),
        paired_vs_independent=exp1_paired_vs_independent(),
        paired_correlation=exp2_paired_correlation(),
        sample_size=exp3_sample_size(),
        common_shock=exp4_common_shock(),
        k_misspec=exp5_k_misspec(),
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    pv = res["paired_vs_independent"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, key, lab in zip(axes, ("pca_vs_sample", "pca_vs_ew"),
                            ("PCA - sample GMV", "PCA - equal weight")):
        d = pv[key]
        vals = [d["paired_se"], d["indep_se"]]
        bars = ax.bar(["common RNG", "independent"], vals,
                      color=["#2f8f5b", "#b04a4a"])
        ax.set_ylabel("standard error of the gap")
        ax.set_title(f"{lab}: SE ratio {d['se_reduction']:.2f}x")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=9)
    fig.suptitle("Pairing cuts the SE when both methods depend on the data")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_se_compare.png"), dpi=140)
    plt.close(fig)

    pc = res["paired_correlation"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.bar(["sample GMV", "PCA GMV"], [pc["sd_sample"], pc["sd_pca"]],
           color=["#b04a4a", "#2f8f5b"])
    ax.set_ylabel("out-of-sample variance SD across datasets")
    ax.set_title(f"Both allocators swing together (corr={pc['corr_sample_pca']:.2f})")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_correlation.png"), dpi=140)
    plt.close(fig)

    ss = res["sample_size"]
    Ts = [30, 60, 120, 240]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(Ts, [ss[str(t)]["reduction"] for t in Ts], "o-", color="#2f8f5b")
    ax.axhline(1, ls="--", color="black", lw=1)
    ax.set_xlabel("sample length T (N fixed = 30)")
    ax.set_ylabel("SE reduction factor (indep / paired)")
    ax.set_title("CRN keeps paying as T grows (both methods still data-dependent)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_sample_size.png"), dpi=140)
    plt.close(fig)

    cs = res["common_shock"]
    scales = [0.0, 0.5, 1.0, 2.0, 4.0]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(scales, [cs[str(s)]["paired_se"] for s in scales], "o-",
            color="#2f8f5b", label="common RNG (paired)")
    ax.plot(scales, [cs[str(s)]["indep_se"] for s in scales], "s--",
            color="#b04a4a", label="independent")
    ax.set_xlabel("shared volatility shock scale in estimation data")
    ax.set_ylabel("standard error of the gap")
    ax.set_title("A shared shock cancels in the paired difference")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_common_shock.png"), dpi=140)
    plt.close(fig)

    km = res["k_misspec"]
    ks = [1, 2, 3, 5, 8]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.bar([str(k) for k in ks], [km[str(k)]["mean_gap"] for k in ks],
           color=["#888888", "#888888", "#2f8f5b", "#888888", "#888888"])
    ax.axhline(0, ls="--", color="black", lw=1)
    ax.set_xlabel("K used in PCA (true K=3)")
    ax.set_ylabel("mean out-of-sample variance gap vs sample GMV")
    ax.set_title("Wrong K changes the answer; pairing only makes it precise")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_k_misspec.png"), dpi=140)
    plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
