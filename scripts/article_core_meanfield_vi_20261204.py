# -*- coding: utf-8 -*-
"""均值场变分推断：CAVI、ELBO 与精确后验对拍、方差低估、双峰塌缩、ELBO 与预测误差反转。
自包含：5 组实验、5 张真实计算图与 results.json。系统 python3 + numpy/scipy/matplotlib 即可运行。
"""
import os
import json
import numpy as np
from scipy.optimize import minimize

SEED = 20261204
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "mean-field-variational-inference-elbo")
os.makedirs(OUT, exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def exact_posterior(x, y, tau2, sig2):
    n, p = x.shape
    prec = x.T @ x / sig2 + np.eye(p) / tau2
    s = np.linalg.inv(prec)
    m = s @ (x.T @ y) / sig2
    sign, logdet = np.linalg.slogdet(prec)
    kmat = sig2 * np.eye(n) + tau2 * (x @ x.T)
    lchol = np.linalg.cholesky(kmat)
    alpha = np.linalg.solve(kmat, y)
    logml = (-0.5 * n * np.log(2 * np.pi) - np.sum(np.log(np.diag(lchol)))
             - 0.5 * y @ alpha)
    return {"m": m, "S": s, "logml": float(logml), "logdet_prec": float(logdet)}


def elbo_full(x, y, m, s, tau2, sig2):
    n, p = x.shape
    tr_sx = np.trace(s @ (x.T @ x))
    term = float(np.sum((y - x @ m) ** 2)) + tr_sx
    prior = float(m @ m) + float(np.trace(s))
    sign, logdet_s = np.linalg.slogdet(s)
    return (-0.5 * n * np.log(2 * np.pi * sig2) - term / (2 * sig2)
            - 0.5 * p * np.log(2 * np.pi * tau2) - prior / (2 * tau2)
            + 0.5 * logdet_s + 0.5 * p * (1.0 + np.log(2 * np.pi)))


def cavi(x, y, tau2, sig2, tol=1e-11, maxit=3000, m0=None):
    n, p = x.shape
    colnorm = np.sum(x * x, axis=0)
    denom = colnorm + sig2 / tau2
    s2 = sig2 / denom
    m = np.zeros(p) if m0 is None else np.array(m0, dtype=float)
    trace = []
    elbo = -np.inf
    for it in range(1, maxit + 1):
        old = m.copy()
        for j in range(p):
            resid = y - x @ m + x[:, j] * m[j]
            m[j] = float(x[:, j] @ resid) / denom[j]
        elbo = elbo_full(x, y, m, np.diag(s2), tau2, sig2)
        trace.append(elbo)
        if np.max(np.abs(m - old)) < tol:
            break
    return {"m": m, "s2": s2, "elbo": float(elbo), "iters": it, "trace": trace}


def kl_diag_to_gauss(mq, s2q, exact):
    m, s = exact["m"], exact["S"]
    sinv = np.linalg.inv(s)
    d = mq - m
    sign, ld_s = np.linalg.slogdet(s)
    p = len(mq)
    return float(0.5 * (np.sum(np.diag(sinv) * s2q) + d @ sinv @ d - p
                        + ld_s - np.sum(np.log(s2q))))


def corr_design(rng, n, p, rho):
    a = np.linalg.cholesky((1 - rho) * np.eye(p) + rho * np.ones((p, p)))
    return rng.standard_normal((n, p)) @ a.T


def exp_convergence():
    rng = np.random.default_rng(SEED)
    n, p, tau2, sig2 = 200, 3, 1.0, 1.0
    x = corr_design(rng, n, p, 0.6)
    beta = np.array([1.0, -0.5, 0.3])
    y = x @ beta + rng.standard_normal(n) * np.sqrt(sig2)
    ex = exact_posterior(x, y, tau2, sig2)
    fit = cavi(x, y, tau2, sig2)
    kl = kl_diag_to_gauss(fit["m"], fit["s2"], ex)
    return {"n": n, "p": p, "iters": fit["iters"],
            "mean_err": float(np.max(np.abs(fit["m"] - ex["m"]))),
            "var_ratio": float(np.mean(fit["s2"] / np.diag(ex["S"]))),
            "var_ratios": (fit["s2"] / np.diag(ex["S"])).tolist(),
            "kl": kl, "elbo_gap": ex["logml"] - fit["elbo"],
            "logml": ex["logml"], "elbo": fit["elbo"],
            "monotone_violations": int(np.sum(np.diff(fit["trace"]) < -1e-10)),
            "trace": fit["trace"]}


def exp_corr_scan():
    out = {}
    rhos = (0.0, 0.3, 0.6, 0.9)
    for j, rho in enumerate(rhos):
        rng = np.random.default_rng(SEED + 100 + j)
        n, p, tau2, sig2 = 40, 8, 1.0, 1.0
        x = corr_design(rng, n, p, rho)
        beta = np.array([0.8, -0.6, 0.4, 0.2, 0.0, 0.0, 0.0, 0.0])
        y = x @ beta + rng.standard_normal(n) * np.sqrt(sig2)
        ex = exact_posterior(x, y, tau2, sig2)
        fit = cavi(x, y, tau2, sig2)
        # 系数 95% 可信区间的重复抽样覆盖：beta 从先验抽取，使精确后验的覆盖有基准
        reps = 400
        hit_mf = hit_ex = 0
        for _ in range(reps):
            xr = corr_design(rng, n, p, rho)
            br = rng.standard_normal(p) * np.sqrt(tau2)
            yr = xr @ br + rng.standard_normal(n) * np.sqrt(sig2)
            er = exact_posterior(xr, yr, tau2, sig2)
            fr = cavi(xr, yr, tau2, sig2)
            z = 1.96
            hit_mf += int(np.sum(np.abs(fr["m"] - br) <= z * np.sqrt(fr["s2"])))
            hit_ex += int(np.sum(np.abs(er["m"] - br) <= z * np.sqrt(np.diag(er["S"]))))
        total = reps * p
        out[str(rho)] = {
            "var_ratio": float(np.mean(fit["s2"] / np.diag(ex["S"]))),
            "kl": kl_diag_to_gauss(fit["m"], fit["s2"], ex),
            "cover_mf": hit_mf / total, "cover_exact": hit_ex / total,
            "reps": reps, "total_intervals": total}
    return {"rhos": list(rhos), "by_rho": out}


def exp_poly_reversal():
    rng = np.random.default_rng(SEED + 200)
    n, sig2, tau2 = 80, 0.25, 10.0
    xx = rng.uniform(-1.5, 1.5, n)
    y = 1.0 + 0.8 * xx - 0.6 * xx ** 2 + rng.standard_normal(n) * np.sqrt(sig2)
    xt = rng.uniform(-1.5, 1.5, 600)
    yt = 1.0 + 0.8 * xt - 0.6 * xt ** 2 + rng.standard_normal(600) * np.sqrt(sig2)
    rows = []
    for deg in range(1, 13):
        xp = np.column_stack([xx ** k for k in range(1, deg + 1)])
        xpt = np.column_stack([xt ** k for k in range(1, deg + 1)])
        fit = cavi(xp, y, tau2, sig2)
        mse = float(np.mean((yt - xpt @ fit["m"]) ** 2))
        rows.append({"degree": deg, "elbo": fit["elbo"], "test_mse": mse})
    return {"n": n, "rows": rows,
            "best_elbo_degree": max(rows, key=lambda r: r["elbo"])["degree"],
            "best_mse_degree": min(rows, key=lambda r: r["test_mse"])["degree"]}


def bimodal_logp(g):
    z = np.linspace(-10, 10, 6001)
    logp = -(z * z - 16.0) ** 2 / 8.0
    logp -= logp.max()
    dens = np.exp(logp)
    p = dens / np.trapezoid(dens, z)
    return z, p, np.log(np.maximum(p, 1e-300))


def kl_forward(params, z, logp):
    m, ls = params
    s = np.exp(ls)
    logq = -0.5 * np.log(2 * np.pi * s * s) - (z - m) ** 2 / (2 * s * s)
    q = np.exp(logq)
    return float(np.trapezoid(q * (logq - logp), z))


def exp_projection():
    z, p, logp = bimodal_logp(None)
    best = None
    for m0 in (-2.5, -1.0, 0.0, 1.0, 2.5):
        for s0 in (0.3, 1.0, 2.5):
            r = minimize(kl_forward, [m0, np.log(s0)], args=(z, logp),
                         method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 2000})
            if best is None or r.fun < best.fun:
                best = r
    mf_m, mf_s = float(best.x[0]), float(np.exp(best.x[1]))
    mm_m = float(np.trapezoid(z * p, z))
    mm_s = float(np.sqrt(np.trapezoid((z - mm_m) ** 2 * p, z)))
    def normal(mean, sd):
        return np.exp(-0.5 * ((z - mean) / sd) ** 2) / (np.sqrt(2 * np.pi) * sd)
    q_fwd = normal(mf_m, mf_s)
    q_rev = normal(mm_m, mm_s)
    kl_fwd = kl_forward([mf_m, np.log(mf_s)], z, logp)
    kl_rev = float(np.trapezoid(p * (np.log(np.maximum(p, 1e-300)) -
                                     np.log(np.maximum(q_rev, 1e-300))), z))
    return {"z": z.tolist(), "p": p.tolist(), "q_forward": q_fwd.tolist(),
            "q_reverse": q_rev.tolist(),
            "forward_m": mf_m, "forward_s": mf_s, "reverse_m": mm_m, "reverse_s": mm_s,
            "kl_forward": kl_fwd, "kl_reverse": kl_rev}


def exp_init_sensitivity():
    rng = np.random.default_rng(SEED + 300)
    n, p, tau2, sig2 = 100, 6, 1.0, 1.0
    x = corr_design(rng, n, p, 0.5)
    beta = np.arange(1, p + 1) * 0.15
    y = x @ beta + rng.standard_normal(n) * np.sqrt(sig2)
    rows = []
    for k in range(12):
        m0 = rng.standard_normal(p) * (0.2 + 0.2 * k)
        f = cavi(x, y, tau2, sig2, m0=m0)
        rows.append({"init_norm": float(np.linalg.norm(m0)), "iters": f["iters"],
                     "elbo": f["elbo"],
                     "monotone_violations": int(np.sum(np.diff(f["trace"]) < -1e-10))})
    return {"rows": rows,
            "elbo_spread": max(r["elbo"] for r in rows) - min(r["elbo"] for r in rows),
            "iters_mean": float(np.mean([r["iters"] for r in rows])),
            "violations_total": sum(r["monotone_violations"] for r in rows)}


def main():
    conv = exp_convergence()
    corr = exp_corr_scan()
    poly = exp_poly_reversal()
    proj = exp_projection()
    init = exp_init_sensitivity()

    # fig01: ELBO trace + variance comparison
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(range(1, len(conv["trace"]) + 1), conv["trace"], color="tab:blue")
    axes[0].set_xlabel("CAVI iteration")
    axes[0].set_ylabel("ELBO")
    axes[0].set_title(f"Monotone ELBO ({conv['iters']} iterations)")
    axes[1].bar(range(1, len(conv["var_ratios"]) + 1), conv["var_ratios"], color="tab:orange")
    axes[1].axhline(1.0, color="black", ls="--", lw=1)
    axes[1].set_title("Mean-field variance / exact variance")
    axes[1].set_xlabel("coefficient")
    axes[1].set_ylabel("ratio (exact = 1)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_convergence.png"), dpi=150)
    plt.close(fig)

    # fig02: correlation scan variance + KL
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    rs = corr["rhos"]
    axes[0].plot(rs, [corr["by_rho"][str(r)]["var_ratio"] for r in rs], marker="o")
    axes[0].axhline(1.0, color="black", ls="--")
    axes[0].set_xlabel("design column correlation")
    axes[0].set_ylabel("MF variance / exact variance")
    axes[0].set_title("Variance collapse grows with correlation")
    axes[1].plot(rs, [corr["by_rho"][str(r)]["kl"] for r in rs], marker="s", color="tab:red")
    axes[1].set_xlabel("design column correlation")
    axes[1].set_ylabel("KL(q || posterior)")
    axes[1].set_title("The ELBO gap is exactly this KL")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_variance_gap.png"), dpi=150)
    plt.close(fig)

    # fig03: predictive coverage
    fig, ax = plt.subplots(figsize=(7, 4.2))
    w = 0.32
    idx = np.arange(len(rs))
    ax.bar(idx - w / 2, [corr["by_rho"][str(r)]["cover_mf"] for r in rs], w,
           label="mean-field", color="tab:orange")
    ax.bar(idx + w / 2, [corr["by_rho"][str(r)]["cover_exact"] for r in rs], w,
           label="full posterior", color="tab:blue")
    ax.axhline(0.95, color="black", ls="--", lw=1, label="nominal 95%")
    ax.set_xticks(idx)
    ax.set_xticklabels([str(r) for r in rs])
    ax.set_xlabel("design column correlation")
    ax.set_ylabel("interval coverage")
    ax.set_title("Coefficient credible-interval coverage (400 replicates)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_coverage.png"), dpi=150)
    plt.close(fig)

    # fig04: forward vs reverse KL on bimodal target
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(proj["z"], proj["p"], color="black", lw=2, label="target")
    ax.plot(proj["z"], proj["q_forward"], color="tab:red", lw=1.8,
            label=f"KL(q||p), m={proj['forward_m']:.2f}")
    ax.plot(proj["z"], proj["q_reverse"], color="tab:blue", lw=1.8,
            label=f"KL(p||q), sd={proj['reverse_s']:.2f}")
    ax.set_xlabel("x")
    ax.set_ylabel("density")
    ax.set_title("Forward KL picks one mode; reverse KL covers both")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_mode_collapse.png"), dpi=150)
    plt.close(fig)

    # fig05: ELBO vs test MSE reversal
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    degs = [r["degree"] for r in poly["rows"]]
    ax.plot(degs, [r["elbo"] for r in poly["rows"]], marker="o", color="tab:blue", label="ELBO")
    ax.set_xlabel("polynomial degree")
    ax.set_ylabel("ELBO", color="tab:blue")
    ax2 = ax.twinx()
    ax2.plot(degs, [r["test_mse"] for r in poly["rows"]], marker="s", color="tab:red", label="test MSE")
    ax2.set_ylabel("test MSE", color="tab:red")
    ax.set_title("Model selection by ELBO != model selection by prediction")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_elbo_vs_mse.png"), dpi=150)
    plt.close(fig)

    results = {"seed": SEED, "convergence": conv, "corr_scan": corr,
               "poly_reversal": poly, "projection": proj, "init_sensitivity": init}
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
