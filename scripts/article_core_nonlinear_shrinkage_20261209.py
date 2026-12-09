# -*- coding: utf-8 -*-
"""Nonlinear covariance shrinkage: all numbers and five figures in the article.

Self-contained: fixed seed, synthetic factor covariance, five experiments.
Writes public/images/nonlinear-shrinkage-spectrum-portfolio/results.json and
five PNG files, then prints the same JSON for the verifier to replay.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 20261209
SLUG = "nonlinear-shrinkage-spectrum-portfolio"
OUT = os.path.join("public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)


def population(p=120, strength=1.0, seed=SEED):
    """Rank-5 factor covariance plus heteroskedastic idiosyncratic variance."""
    rng = np.random.default_rng(seed)
    loads = np.array([1.50, 1.10, 0.80, 0.60, 0.45]) * strength
    b = rng.standard_normal((p, 5)) * loads
    d = rng.uniform(0.5, 1.5, p)
    return b @ b.T + np.diag(d)


def sample_cov(x):
    z = x - x.mean(axis=0)
    return z.T @ z / len(z)


def lw_identity(x):
    """Ledoit-Wolf linear shrinkage toward scaled identity (analytic alpha)."""
    z = x - x.mean(axis=0)
    n, p = z.shape
    s = z.T @ z / n
    mu = np.trace(s) / p
    z2 = z * z
    delta = (z2.T @ z2) / n - s @ s
    pi = float(np.sum(delta) / n)
    rho = float(np.sum((s - mu * np.eye(p)) ** 2))
    alpha = float(min(1.0, max(0.0, pi / rho)))
    return alpha * mu * np.eye(p) + (1.0 - alpha) * s, alpha


def nls(x):
    """Analytical nonlinear shrinkage (Ledoit-Wolf 2018 kernel formula)."""
    n, p = x.shape
    s = sample_cov(x)
    lam, u = np.linalg.eigh(s)  # ascending
    c = p / n
    h = n ** (-1.0 / 3.0)
    lm = np.tile(lam, (p, 1))
    hm = h * lm
    z = (lm.T - lm) / hm
    k = np.sqrt(5.0)
    ft = np.mean((3.0 / (4.0 * k)) * np.maximum(1.0 - z ** 2 / 5.0, 0.0) / hm, axis=1)
    hf = (-3.0 / (10.0 * np.pi)) * z + (3.0 / (4.0 * k * np.pi)) * (
        1.0 - z ** 2 / 5.0
    ) * np.log(np.abs((k - z) / (k + z)))
    hf = np.where(np.abs(z) == k, (-3.0 / (10.0 * np.pi)) * z, hf)
    hft = np.mean(hf / hm, axis=1)
    shrink = lam / ((np.pi * c * lam * ft) ** 2 + (1.0 - c - np.pi * c * lam * hft) ** 2)
    return (u * shrink) @ u.T, np.column_stack([lam, shrink])


def gmv(m):
    one = np.ones(m.shape[0])
    try:
        iv = np.linalg.solve(m, one)
    except np.linalg.LinAlgError:
        iv = np.linalg.pinv(m) @ one
    w = iv / (one @ iv)
    return w


def metrics(sig, est, xt):
    one = np.ones(sig.shape[0])
    wo = np.linalg.solve(sig, one)
    wo = wo / (one @ wo)
    w = gmv(est)
    realized = float(np.std(xt @ w, ddof=1))
    return {
        "fro": float(np.linalg.norm(est - sig) / np.linalg.norm(sig)),
        "vol": realized,
        "oracle_vol": float(np.std(xt @ wo, ddof=1)),
        "turnover": float(0.5 * np.sum(np.abs(w - wo))),
        "ratio": float(w @ est @ w / (w @ sig @ w)),
    }


def one_rep(n=240, p=120, strength=1.0, seed=SEED, spectrum=False):
    rng = np.random.default_rng(seed)
    sig = population(p=p, strength=strength, seed=seed + 7)
    x = rng.multivariate_normal(np.zeros(p), sig, size=n)
    xt = rng.multivariate_normal(np.zeros(p), sig, size=600)
    s = sample_cov(x)
    lw_cov, alpha = lw_identity(x)
    nls_cov, curve = nls(x)
    diag_cov = np.diag(np.diag(s))
    out = {
        k: metrics(sig, m, xt)
        for k, m in (("sample", s), ("linear", lw_cov), ("nonlinear", nls_cov), ("diagonal", diag_cov))
    }
    out["alpha"] = alpha
    if spectrum:
        ev = np.linalg.eigvalsh(sig)
        out["spectrum"] = {
            "sample_eig": [float(v) for v in curve[:, 0]],
            "nls_eig": [float(v) for v in curve[:, 1]],
            "linear_eig": [float(alpha * np.trace(s) / p + (1 - alpha) * v) for v in curve[:, 0]],
            "true_eig": [float(v) for v in ev],
        }
    return out


def exp_main(reps=80):
    rows = {k: [] for k in ("sample", "linear", "nonlinear", "diagonal")}
    for r in range(reps):
        o = one_rep(seed=SEED + 1000 * r)
        for k in rows:
            rows[k].append(o[k])
    return {
        k: {
            "fro_mean": float(np.mean([v["fro"] for v in vs])),
            "fro_med": float(np.median([v["fro"] for v in vs])),
            "vol_mean": float(np.mean([v["vol"] for v in vs])),
            "vol_med": float(np.median([v["vol"] for v in vs])),
            "turnover": float(np.mean([v["turnover"] for v in vs])),
            "ratio": float(np.mean([v["ratio"] for v in vs])),
            "fro_all": [float(v["fro"]) for v in vs],
        }
        for k, vs in rows.items()
    } | {
        "oracle_vol": float(np.mean([v["oracle_vol"] for v in rows["nonlinear"]]))
    }, float(np.mean([one_rep(seed=SEED + 1000 * r)["alpha"] for r in range(10)]))


def exp_nscan():
    res = {}
    for n in (160, 240, 480, 960):
        acc = {k: [] for k in ("sample", "linear", "nonlinear", "diagonal")}
        for r in range(30):
            o = one_rep(n=n, seed=SEED + 3000 * r + n)
            for k in acc:
                acc[k].append(o[k]["fro"])
        res[str(n)] = {k: float(np.mean(v)) for k, v in acc.items()}
    return res


def exp_dispersion():
    res = {}
    for st in (0.5, 1.0, 2.0, 4.0):
        acc = {k: [] for k in ("sample", "linear", "nonlinear")}
        vol = {k: [] for k in ("sample", "linear", "nonlinear", "oracle")}
        for r in range(30):
            o = one_rep(strength=st, seed=SEED + 5000 * r)
            for k in acc:
                acc[k].append(o[k]["fro"])
                vol[k].append(o[k]["vol"])
            vol["oracle"].append(o["nonlinear"]["oracle_vol"])
        res[str(st)] = {
            "fro_" + k: float(np.mean(v)) for k, v in acc.items()
        }
        res[str(st)].update({
            "vol_" + k: float(np.mean(v)) for k, v in vol.items()
        })
        res[str(st)]["fro_gain"] = float(
            np.mean(acc["linear"]) / np.mean(acc["nonlinear"]) - 1.0
        )
    return res


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), dpi=130)
    plt.close()


def main():
    main_res, alpha_mean = exp_main()
    scan = exp_nscan()
    disp = exp_dispersion()
    ex = one_rep(spectrum=True)

    # fig 01: eigenvalue shrink curve
    sp = ex["spectrum"]
    xs = np.arange(1, len(sp["sample_eig"]) + 1)
    plt.figure(figsize=(9, 5))
    plt.plot(xs, sp["sample_eig"], "o-", ms=3, label="sample eigenvalue")
    plt.plot(xs, sp["nls_eig"], "s-", ms=3, label="nonlinear shrink")
    plt.plot(xs, sp["linear_eig"], "^--", ms=3, label="linear shrink")
    plt.yscale("log")
    plt.xlabel("eigenvalue rank (ascending)")
    plt.ylabel("variance (log scale)")
    plt.title("One covariance estimate: linear shrink is one line, nonlinear is a curve")
    plt.legend()
    save("fig01_shrink_curve.png")

    # fig 02: Frobenius error distribution
    plt.figure(figsize=(8, 5))
    data = [main_res[k]["fro_all"] for k in ("sample", "linear", "nonlinear", "diagonal")]
    plt.boxplot(data, tick_labels=["sample", "linear", "nonlinear", "diagonal"], showmeans=True)
    plt.ylabel("relative Frobenius error")
    plt.title("80 common-random-number repetitions, p=120, n=240")
    save("fig02_frobenius_error.png")

    # fig 03: dimension scan
    plt.figure(figsize=(9, 5))
    ns = [int(k) for k in scan]
    for k, lab in (("sample", "sample"), ("linear", "linear LW"), ("nonlinear", "nonlinear NLS"), ("diagonal", "diagonal")):
        plt.plot(ns, [scan[str(n)][k] for n in ns], "o-", label=lab)
    plt.xscale("log")
    plt.xlabel("training sample size n")
    plt.ylabel("mean relative Frobenius error")
    plt.title("Same population, 30 repetitions per point")
    plt.legend()
    save("fig03_sample_size_scan.png")

    # fig 04: GMV realized risk and turnover
    plt.figure(figsize=(9, 5))
    names = ["sample", "linear", "nonlinear", "diagonal"]
    vals = [main_res[k]["vol_mean"] for k in names]
    err = [main_res[k]["vol_med"] for k in names]
    xpos = np.arange(len(names))
    plt.bar(xpos, vals, color=["#b0b0b0", "#5b8db8", "#c0392b", "#7f8c8d"])
    plt.axhline(main_res["oracle_vol"], color="k", ls="--", label="oracle GMV")
    plt.xticks(xpos, names)
    plt.ylabel("out-of-sample daily std")
    plt.title("GMV weights built from each covariance estimate")
    plt.legend()
    save("fig04_gmv_risk.png")

    # fig 05: dispersion scan
    plt.figure(figsize=(9, 5))
    ss = [float(k) for k in disp]
    for k, lab in (("linear", "linear"), ("nonlinear", "nonlinear"), ("sample", "sample")):
        plt.plot(ss, [disp[str(s)]["vol_" + k] for s in ss], "o-", label=lab)
    plt.plot(ss, [disp[str(s)]["vol_oracle"] for s in ss], "k--", label="oracle")
    plt.xlabel("factor loading scale")
    plt.ylabel("GMV out-of-sample daily std")
    plt.title("Portfolio risk gap widens with spectral dispersion")
    plt.legend()
    save("fig05_dispersion_scan.png")

    res = {
        "setup": {"p": 120, "n": 240, "reps": 80, "seed": SEED, "alpha_mean": alpha_mean},
        "main": main_res,
        "n_scan": scan,
        "dispersion": disp,
        "example": {
            "lambda_top": sp["sample_eig"][-1],
            "nls_top": sp["nls_eig"][-1],
            "linear_top": sp["linear_eig"][-1],
            "lambda_med": sp["sample_eig"][60],
            "nls_med": sp["nls_eig"][60],
        },
    }
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(res, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
