# -*- coding: utf-8 -*-
"""Euler-Maruyama vs Milstein: strong/weak order and the 2D Levy-area trap.

Deterministic controlled study; regenerates five figures and results.json in
public/images/euler-maruyama-milstein-levy-area/. Uses only numpy/matplotlib.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "euler-maruyama-milstein-levy-area")
os.makedirs(_OUT, exist_ok=True)

SEED = 20261214
R0, SIGMA, MU, T = 100.0, 0.30, 0.05, 1.0
NFINE = 1024
NPATH = 20000
KS = [3, 4, 5, 6, 7, 8, 9, 10]


def slope(x, y):
    return float(np.polyfit(np.log(np.asarray(x, float)),
                            np.log(np.asarray(y, float)), 1)[0])


def coarse_from_fine(dw, n):
    m = dw.shape[1] // n
    return dw.reshape(dw.shape[0], n, m).sum(axis=2)


def gbm_schemes(dw, x0=R0, r=MU, sig=SIGMA, dt=None):
    if dt is None:
        dt = T / dw.shape[1]
    """Return EM and Milstein terminal values on the same Brownian increments."""
    x_em = np.full(dw.shape[0], x0)
    x_mil = np.full(dw.shape[0], x0)
    for j in range(dw.shape[1]):
        d = dw[:, j]
        x_em *= 1.0 + r * dt + sig * d
        x_mil *= 1.0 + r * dt + sig * d + 0.5 * sig * sig * (d * d - dt)
    return x_em, x_mil


def exact_terminal(w, x0=R0, r=MU, sig=SIGMA):
    return x0 * np.exp((r - 0.5 * sig * sig) * T + sig * w)


def run_1d(rng):
    dw = rng.normal(0.0, np.sqrt(T / NFINE), size=(NPATH, NFINE))
    exact = exact_terminal(dw.sum(axis=1))
    strong = []
    for k in KS:
        n = 2 ** k
        d = coarse_from_fine(dw, n)
        dt = T / n
        x_em, x_mil = gbm_schemes(d, dt=dt)
        e_em = float(np.sqrt(np.mean((x_em - exact) ** 2)))
        e_mil = float(np.sqrt(np.mean((x_mil - exact) ** 2)))
        strong.append({"k": k, "n": n, "dt": dt, "em": e_em, "milstein": e_mil})
    return strong, dw


def run_weak(rng, npath=100000, nfine=256, ks=(3, 4, 5, 6, 7)):
    """Paired weak error; the pathwise exact moment removes lognormal noise."""
    dw = rng.normal(0.0, np.sqrt(T / nfine), size=(npath, nfine))
    exact = exact_terminal(dw.sum(axis=1))
    weak2, weak3 = [], []
    for k in ks:
        n = 2 ** k
        d = coarse_from_fine(dw, n)
        dt = T / n
        x_em, x_mil = gbm_schemes(d, dt=dt)
        for p, bucket in ((2, weak2), (3, weak3)):
            exact_moment = R0 ** p * np.exp(p * (MU - 0.5 * SIGMA ** 2) * T
                                             + 0.5 * p * p * SIGMA ** 2 * T)
            b_em = float(np.mean(x_em ** p - exact ** p))
            b_mil = float(np.mean(x_mil ** p - exact ** p))
            bucket.append({"k": k, "dt": dt, "em": b_em, "milstein": b_mil,
                           "exact_moment": exact_moment})
    return weak2, weak3


def run_sigma_scan(rng):
    dw = rng.normal(0.0, np.sqrt(T / 64), size=(NPATH, 64))
    rows = []
    for sig in [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]:
        w = dw.sum(axis=1)
        exact = exact_terminal(w, sig=sig)
        d = coarse_from_fine(dw, 64)
        # exact_terminal uses MU as drift; rebuild GBM with sig-specific vol
        for s in [sig]:
            x_em = np.full(NPATH, R0)
            x_mil = np.full(NPATH, R0)
            dt = T / 64
            for j in range(64):
                z = dw[:, j]
                x_em *= 1.0 + MU * dt + s * z
                x_mil *= 1.0 + MU * dt + s * z + 0.5 * s * s * (z * z - dt)
            e_em = float(np.sqrt(np.mean((x_em - exact) ** 2)))
            e_mil = float(np.sqrt(np.mean((x_mil - exact) ** 2)))
            rows.append({"sigma": s, "em": e_em, "milstein": e_mil,
                         "ratio": e_em / e_mil})
    return rows


def levy_step(sub1, sub2, groups):
    """Return (dW1, dW2, I12) with I12 = int_0^h (W1(s)-W1(0)) dW2(s).

    Stratonovich midpoint on `groups` aggregated sub-increments; for this SDE
    [W1,W2]=0 so Stratonovich and Ito coincide.
    """
    d1, d2 = sub1.sum(), sub2.sum()
    if groups != sub1.shape[0]:
        sub1 = sub1.reshape(groups, -1).sum(axis=1)
        sub2 = sub2.reshape(groups, -1).sum(axis=1)
    prev = np.concatenate(([0.0], np.cumsum(sub1)[:-1]))
    mid = prev + 0.5 * sub1
    i12 = float(np.sum(mid * sub2))
    return float(d1), float(d2), i12


def run_2d(rng, npath=2000, nsub=512):
    steps = [8, 16, 32, 64, 128]
    rows = []
    paths = None
    for n in steps:
        h = T / n
        # area quadrature must refine as dt shrinks: groups ~ 2/h keeps the
        # bridge error O(h) instead of O(sqrt(h)).
        groups = min(nsub // 2, max(8, int(round(2.0 / h))))
        sh = np.sqrt(h / nsub)
        x1 = np.zeros(npath)
        em = np.zeros(npath)
        naive = np.zeros(npath)
        full = np.zeros(npath)
        ref = np.zeros(npath)
        traj = np.zeros((4, n + 1))
        for i in range(n):
            s1 = rng.normal(0.0, sh, size=(npath, nsub))
            s2 = rng.normal(0.0, sh, size=(npath, nsub))
            d1 = s1.sum(axis=1)
            d2 = s2.sum(axis=1)
            # reference: fine midpoint on all nsub substeps
            prev_f = np.concatenate((np.zeros((npath, 1)), np.cumsum(s1, axis=1)[:, :-1]), axis=1)
            i12_ref = np.sum((prev_f + 0.5 * s1) * s2, axis=1)
            # coarse area: midpoint on `groups` aggregated substeps
            c1 = s1.reshape(npath, groups, -1).sum(axis=2)
            c2 = s2.reshape(npath, groups, -1).sum(axis=2)
            prev_c = np.concatenate((np.zeros((npath, 1)), np.cumsum(c1, axis=1)[:, :-1]), axis=1)
            i12 = np.sum((prev_c + 0.5 * c1) * c2, axis=1)
            em += x1 * d2
            naive += x1 * d2 + 0.5 * d1 * d2
            full += x1 * d2 + i12
            ref += x1 * d2 + i12_ref
            x1 += d1
            traj[:, i + 1] = [x1[0], em[0], naive[0], full[0]]
        dt = h
        rows.append({
            "n": n, "dt": dt,
            "em": float(np.sqrt(np.mean((em - ref) ** 2))),
            "naive": float(np.sqrt(np.mean((naive - ref) ** 2))),
            "full": float(np.sqrt(np.mean((full - ref) ** 2))),
            "ref_variance": float(np.var(ref)),
        })
        if n == 32:
            paths = traj
    return rows, paths


def main():
    rng = np.random.default_rng(SEED)
    strong, _ = run_1d(rng)
    weak2, weak3 = run_weak(rng)
    sig_rows = run_sigma_scan(rng)
    rows2d, traj = run_2d(rng)

    res = {
        "strong_1d": strong,
        "slope_em_1d": slope([r["dt"] for r in strong], [r["em"] for r in strong]),
        "slope_mil_1d": slope([r["dt"] for r in strong], [r["milstein"] for r in strong]),
        "weak2": weak2,
        "weak3": weak3,
        "slope_weak2_em": slope([r["dt"] for r in weak2], [abs(r["em"]) for r in weak2]),
        "slope_weak2_mil": slope([r["dt"] for r in weak2], [abs(r["milstein"]) for r in weak2]),
        "sigma_scan": sig_rows,
        "strong_2d": rows2d,
        "slope_2d_em": slope([r["dt"] for r in rows2d], [r["em"] for r in rows2d]),
        "slope_2d_naive": slope([r["dt"] for r in rows2d], [r["naive"] for r in rows2d]),
        "slope_2d_full": slope([r["dt"] for r in rows2d], [r["full"] for r in rows2d]),
    }

    # fig1: 1D strong convergence
    fig, ax = plt.subplots(figsize=(8, 4.6))
    dt = [r["dt"] for r in strong]
    ax.loglog(dt, [r["em"] for r in strong], "o-", color="#c0392b", label="Euler-Maruyama")
    ax.loglog(dt, [r["milstein"] for r in strong], "s-", color="#2980b9", label="Milstein")
    ax.loglog(dt, [strong[0]["em"] * (d / dt[0]) ** 0.5 for d in dt], "--", color="#c0392b", alpha=.5)
    ax.loglog(dt, [strong[0]["milstein"] * (d / dt[0]) for d in dt], "--", color="#2980b9", alpha=.5)
    ax.set_xlabel("step size dt (log scale)")
    ax.set_ylabel("strong RMSE at T=1 (log scale)")
    ax.set_title("1D GBM: fitted slopes EM %.3f, Milstein %.3f"
                 % (res["slope_em_1d"], res["slope_mil_1d"]))
    ax.legend()
    ax.grid(True, which="both", alpha=.25)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_strong_1d.png"), dpi=140)
    plt.close(fig)

    # fig2: paired weak error
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, rows, p in ((axes[0], weak2, 2), (axes[1], weak3, 3)):
        d = [r["dt"] for r in rows]
        ax.loglog(d, [abs(r["em"]) for r in rows], "o-", color="#c0392b", label="EM |bias|")
        ax.loglog(d, [abs(r["milstein"]) for r in rows], "s-", color="#2980b9", label="Milstein |bias|")
        ax.loglog(d, [abs(rows[0]["em"]) * (x / d[0]) for x in d], "--", color="#888", alpha=.6)
        ax.set_title("E[X_T^%d] paired bias" % p)
        ax.set_xlabel("dt")
        ax.grid(True, which="both", alpha=.25)
        ax.legend()
    fig.suptitle("Weak order: both schemes approach 1, paired control variate removes MC noise")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_weak_1d.png"), dpi=140)
    plt.close(fig)

    # fig3: sample 2D paths
    fig, ax = plt.subplots(figsize=(8, 4.6))
    idx = np.arange(traj.shape[1])
    ax.plot(idx, traj[3], color="#2980b9", lw=2, label="Milstein + Levy area")
    ax.plot(idx, traj[2], color="#e67e22", lw=1.6, label="naive Milstein")
    ax.plot(idx, traj[1], color="#c0392b", lw=1.4, label="Euler-Maruyama")
    ax.set_xlabel("coarse step (dt = 1/32)")
    ax.set_ylabel("X2 = integral of X1 dW2")
    ax.set_title("Same Brownian path, three schemes: missing area accumulates")
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_levy_paths.png"), dpi=140)
    plt.close(fig)

    # fig4: 2D strong convergence
    fig, ax = plt.subplots(figsize=(8, 4.6))
    d = [r["dt"] for r in rows2d]
    ax.loglog(d, [r["em"] for r in rows2d], "o-", color="#c0392b", label="EM")
    ax.loglog(d, [r["naive"] for r in rows2d], "^--", color="#e67e22", label="Milstein, area=0")
    ax.loglog(d, [r["full"] for r in rows2d], "s-", color="#2980b9", label="Milstein + area")
    ax.loglog(d, [rows2d[0]["full"] * (x / d[0]) for x in d], "--", color="#888", alpha=.5)
    ax.set_xlabel("step size dt")
    ax.set_ylabel("strong RMSE of X2 (log scale)")
    ax.set_title("2D non-commuting noise: slopes %.3f / %.3f / %.3f"
                 % (res["slope_2d_em"], res["slope_2d_naive"], res["slope_2d_full"]))
    ax.legend()
    ax.grid(True, which="both", alpha=.25)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_strong_2d.png"), dpi=140)
    plt.close(fig)

    # fig5: volatility scan
    fig, ax = plt.subplots(figsize=(8, 4.4))
    s = [r["sigma"] for r in sig_rows]
    ax.plot(s, [r["em"] for r in sig_rows], "o-", color="#c0392b", label="EM RMSE (right axis small)")
    ax.plot(s, [r["milstein"] for r in sig_rows], "s-", color="#2980b9", label="Milstein RMSE")
    ax.set_xlabel("volatility sigma")
    ax.set_ylabel("strong RMSE at dt = 1/64")
    ax.set_title("Error advantage grows with volatility; EM/Milstein ratio %.1fx at sigma=%.1f"
                 % (sig_rows[-1]["ratio"], sig_rows[-1]["sigma"]))
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_sigma_scan.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
