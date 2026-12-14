# -*- coding: utf-8 -*-
"""ABC for a two-state volatility HMM: rejection threshold, summary curse, regression adjustment.

Outputs five PNG figures and results.json under public/images/abc-approximate-bayesian-computation/.
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "abc-approximate-bayesian-computation")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.unicode_minus": False, "figure.dpi": 110})

T = 600
TRUE = np.array([0.006, 0.022, 0.96, 0.92])  # sig0, sig1, p00, p11
NAMES = ["sigma_low", "sigma_high", "p00", "p11"]
LO = np.array([0.003, 0.012, 0.90, 0.85])
HI = np.array([0.012, 0.035, 0.99, 0.98])
NPART = 120000
BATCH = 8000
EPS_LIST = [0.05, 0.02, 0.01, 0.005]


def simulate(theta, n, rng):
    """theta: (n,4) sig0 sig1 p00 p11 -> returns (n,T)."""
    s0, s1, p00, p11 = (theta[:, i][:, None] for i in range(4))
    u = rng.random((n, T))
    states = np.zeros((n, T), dtype=np.int8)
    cur = np.zeros(n, dtype=np.int8)
    for t in range(T):
        if t > 0:
            flip = u[:, t] < np.where(cur == 0, 1.0 - p00[:, 0], 1.0 - p11[:, 0])
            cur = np.where(flip, 1 - cur, cur)
        states[:, t] = cur
    scale = np.where(states == 0, s0, s1)
    return rng.standard_normal((n, T)) * scale


def summaries(R):
    sd = R.std(axis=1)
    z = R / sd[:, None]
    kurt = (z ** 4).mean(axis=1) - 3.0
    r2 = R ** 2
    r2c = r2 - r2.mean(axis=1)[:, None]
    var = (r2c ** 2).mean(axis=1)
    lr2 = np.log(r2 + 1e-12)
    lc = lr2 - lr2.mean(axis=1)[:, None]
    lvar = (lc ** 2).mean(axis=1)

    def acf(x, xc, vv, lag):
        return (xc[:, :-lag] * xc[:, lag:]).mean(axis=1) / vv

    acf1 = acf(r2, r2c, var, 1)
    acf2 = acf(r2, r2c, var, 2)
    acf5 = acf(r2, r2c, var, 5)
    lacf1 = acf(lr2, lc, lvar, 1)
    q95 = np.quantile(np.abs(R), 0.95, axis=1) / sd
    frac = (np.abs(z) > 2.5).mean(axis=1)
    # Time-permuted autocorrelations: data-order-only quantities that carry no
    # information about the volatility parameters. They act as noise dimensions.
    idx = np.random.default_rng(1234).permutation(T)
    Rp = R[:, idx]
    rp2 = Rp ** 2
    rp2c = rp2 - rp2.mean(axis=1)[:, None]
    rpvar = (rp2c ** 2).mean(axis=1)
    lrp = np.log(rp2 + 1e-12)
    lrpc = lrp - lrp.mean(axis=1)[:, None]
    lrpvar = (lrpc ** 2).mean(axis=1)
    perm1 = acf(rp2, rp2c, rpvar, 1)
    perm2 = acf(rp2, rp2c, rpvar, 2)
    perm5 = acf(rp2, rp2c, rpvar, 5)
    perml1 = acf(lrp, lrpc, lrpvar, 1)
    return np.column_stack([sd, kurt, acf1, acf2, acf5, q95, frac, lacf1,
                            perm1, perm2, perm5, perml1])


def exact_reference(r_obs):
    """Grid forward algorithm: exact likelihood on a 9^4 grid, used to grade ABC."""
    grid_axes = [np.linspace(LO[i], HI[i], 9) for i in range(4)]
    G = np.array(np.meshgrid(*grid_axes, indexing="ij")).reshape(4, -1).T
    s0, s1, p00, p11 = (G[:, i][:, None] for i in range(4))
    ll = np.zeros(len(G))
    alpha = np.full((len(G), 2), 0.5)
    norm_c = 1.0 / np.sqrt(2 * np.pi)
    for t in range(T):
        x = r_obs[t]
        l0 = norm_c / s0 * np.exp(-0.5 * (x / s0) ** 2)
        l1 = norm_c / s1 * np.exp(-0.5 * (x / s1) ** 2)
        pred0 = alpha[:, 0] * p00[:, 0] + alpha[:, 1] * (1.0 - p11[:, 0])
        pred1 = alpha[:, 0] * (1.0 - p00[:, 0]) + alpha[:, 1] * p11[:, 0]
        w0, w1 = pred0 * l0[:, 0], pred1 * l1[:, 0]
        zz = w0 + w1
        ll += np.log(zz)
        alpha = np.column_stack([w0 / zz, w1 / zz])
    w = np.exp(ll - ll.max())
    w /= w.sum()
    mean = (w[:, None] * G).sum(axis=0)

    def qtile(col, q):
        order = np.argsort(G[:, col])
        cum = np.cumsum(w[order])
        return float(np.interp(q, cum, G[order, col]))

    ci = np.array([[qtile(k, 0.05), qtile(k, 0.95)] for k in range(4)])
    return mean, ci, float(ll.max())


def dist_for(S, obs, scale, idx):
    return np.sqrt(np.mean(((S[:, idx] - obs[idx]) / scale[idx]) ** 2, axis=1))


def abc_stats(theta, dist, eps):
    thr = float(np.quantile(dist, eps))
    sel = dist <= thr
    th = theta[sel]
    mean = th.mean(axis=0)
    bias = mean - TRUE
    rmse = np.sqrt(((th - TRUE) ** 2).mean(axis=0))
    lo = np.quantile(th, 0.05, axis=0)
    hi = np.quantile(th, 0.95, axis=0)
    cov = ((TRUE >= lo) & (TRUE <= hi)).astype(float)
    return {"threshold": thr, "n": int(sel.sum()), "mean": mean, "bias": bias,
            "rmse": rmse, "cov": cov, "width": hi - lo,
            "sel": sel, "theta": th, "dist": dist[sel]}


def run():
    res = {}
    files = []
    obs_r = simulate(TRUE[None, :], 1, np.random.default_rng(2026))[0]
    Sob = summaries(obs_r[None, :])[0]
    ref_mean, ref_ci, ref_ll = exact_reference(obs_r)
    res["ref_loglik"] = round(ref_ll, 6)
    for k, n in enumerate(NAMES):
        res[f"ref_mean_{n}"] = round(float(ref_mean[k]), 6)
        res[f"ref_ci_{n}"] = [round(float(v), 6) for v in ref_ci[k]]
    res["obs_summaries"] = [round(float(v), 6) for v in Sob]

    rng = np.random.default_rng(20261214)
    TH = np.empty((NPART, 4))
    S = np.empty((NPART, 12))
    for st in range(0, NPART, BATCH):
        th = LO[None, :] + rng.random((BATCH, 4)) * (HI - LO)[None, :]
        R = simulate(th, BATCH, rng)
        TH[st:st + BATCH] = th
        S[st:st + BATCH] = summaries(R)
    scale = 1.4826 * np.median(np.abs(S - np.median(S, axis=0)), axis=0)
    scale = np.where(scale > 1e-10, scale, S.std(axis=0))
    res["summary_scales"] = [round(float(v), 6) for v in scale]

    clean6 = [0, 1, 2, 5, 6, 7]
    d6 = dist_for(S, Sob, scale, clean6)

    # --- figure 1: prior / accepted / exact posterior for sigma_high ---
    stats = {e: abc_stats(TH, d6, e) for e in EPS_LIST}
    for e, s in stats.items():
        tag = str(e).replace("0.", "p")
        for k, n in enumerate(NAMES):
            res[f"eps{e}_mean_{n}"] = round(float(s["mean"][k]), 6)
            res[f"eps{e}_bias_{n}"] = round(float(s["bias"][k]), 6)
            res[f"eps{e}_rmse_{n}"] = round(float(s["rmse"][k]), 6)
            res[f"eps{e}_cov_{n}"] = float(s["cov"][k])
            res[f"eps{e}_width_{n}"] = round(float(s["width"][k]), 6)
        res[f"eps{e}_n"] = s["n"]
        res[f"eps{e}_thr"] = round(s["threshold"], 6)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.hist(TH[:, 1], bins=60, density=True, histtype="step", color="0.5", label="prior")
    ax.hist(stats[0.05]["theta"][:, 1], bins=60, density=True, alpha=0.35, color="#2166ac", label="ABC eps=0.05")
    ax.hist(stats[0.01]["theta"][:, 1], bins=60, density=True, histtype="step", lw=2, color="#c0392b", label="ABC eps=0.01")
    ax.axvline(TRUE[1], color="black", ls="--", label="true sigma_high")
    ax.axvline(ref_mean[1], color="#2e8b57", ls=":", lw=2, label="exact posterior mean")
    ax.set_xlabel("sigma_high (day vol of high state)")
    ax.set_ylabel("Density")
    ax.set_title("ABC acceptance concentrates as threshold shrinks")
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(OUT, "fig1_posterior.png")
    fig.savefig(p)
    plt.close(fig)
    files.append(p)

    # --- figure 2: epsilon tradeoff, bias and rmse ---
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, metric, title in ((axes[0], "bias", "Bias vs true"), (axes[1], "rmse", "RMSE vs true")):
        for k, (col, name) in enumerate(((1, "sigma_high"), (3, "p11"))):
            ax.plot(EPS_LIST, [abs(stats[e][metric][k]) for e in EPS_LIST],
                    marker="o", label=name, color=["#c0392b", "#2166ac"][k])
        ax.set_xlabel("Acceptance quantile eps")
        ax.set_ylabel("Absolute " + metric)
        ax.set_title(title)
        ax.set_xscale("log")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    p = os.path.join(OUT, "fig2_epsilon_tradeoff.png")
    fig.savefig(p)
    plt.close(fig)
    files.append(p)

    # --- figure 3: summary dimension curse (informative + noise dims) ---
    sets = {
        "2 clean": [0, 1],
        "4 clean": [0, 1, 2, 5],
        "6 clean": clean6,
        "8 (+2 noise)": clean6 + [8, 9],
        "10 (+4 noise)": clean6 + [8, 9, 10, 11],
    }
    dim_res = {}
    for label, idx in sets.items():
        d = dist_for(S, Sob, scale, idx)
        s = abc_stats(TH, d, 0.01)
        small = float(np.mean(d < 0.25))  # fixed absolute tolerance
        dim_res[label] = {"n": s["n"], "thr": s["threshold"],
                          "rmse_s1": float(s["rmse"][1]), "frac025": small,
                          "bias_s1": float(s["bias"][1])}
        res[f"dim_{label}_rmse_s1"] = round(s["rmse"][1], 6)
        res[f"dim_{label}_frac025"] = round(small, 6)
        res[f"dim_{label}_thr"] = round(s["threshold"], 6)
        res[f"dim_{label}_bias_s1"] = round(s["bias"][1], 6)
    labels = list(sets)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))
    axes[0].bar(labels, [dim_res[k]["frac025"] for k in labels], color="#2166ac")
    axes[0].set_ylabel("Fraction within fixed tolerance 0.25")
    axes[0].set_title("Acceptance collapses with noisy summaries")
    axes[1].bar(labels, [dim_res[k]["rmse_s1"] for k in labels], color="#c0392b")
    axes[1].set_ylabel("RMSE of sigma_high at eps=0.01")
    axes[1].set_title("Estimates degrade when noise dims dominate")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=20)
    fig.tight_layout()
    p = os.path.join(OUT, "fig3_dimension_curse.png")
    fig.savefig(p)
    plt.close(fig)
    files.append(p)

    # --- figure 4: regression adjustment ---
    base = stats[0.02]
    th = base["theta"]
    dd = base["dist"]
    obs6 = Sob[clean6]
    Delta = (S[base["sel"]][:, clean6] - obs6) / scale[clean6]
    wts = np.exp(-0.5 * (dd / base["threshold"]) ** 2)
    X = np.column_stack([np.ones(len(th)), Delta])
    W = np.sqrt(wts)[:, None]
    beta, *_ = np.linalg.lstsq(X * W, th * W, rcond=None)
    adj = th - Delta @ beta[1:]
    rmse_pre = np.sqrt(((th - TRUE) ** 2).mean(axis=0))
    rmse_post = np.sqrt(((adj - TRUE) ** 2).mean(axis=0))
    res["regadj_rmse_before"] = [round(float(v), 6) for v in rmse_pre]
    res["regadj_rmse_after"] = [round(float(v), 6) for v in rmse_post]
    res["regadj_bias_before"] = [round(float(v), 6) for v in (th.mean(axis=0) - TRUE)]
    res["regadj_bias_after"] = [round(float(v), 6) for v in (adj.mean(axis=0) - TRUE)]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].hist(th[:, 1], bins=50, density=True, alpha=0.6, color="#c0392b", label="raw accepted")
    axes[0].hist(adj[:, 1], bins=50, density=True, histtype="step", lw=2, color="#2166ac", label="regression adjusted")
    axes[0].axvline(TRUE[1], color="black", ls="--", label="true")
    axes[0].set_xlabel("sigma_high")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Distribution of accepted particles")
    axes[1].bar(np.arange(4) - 0.18, rmse_pre, width=0.36, color="#c0392b", label="before")
    axes[1].bar(np.arange(4) + 0.18, rmse_post, width=0.36, color="#2166ac", label="after")
    axes[1].set_xticks(np.arange(4))
    axes[1].set_xticklabels(NAMES, rotation=20, fontsize=8)
    axes[1].set_ylabel("RMSE")
    axes[1].set_title("Local linear adjustment")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(OUT, "fig4_regression_adjustment.png")
    fig.savefig(p)
    plt.close(fig)
    files.append(p)

    # --- figure 5: interval coverage vs epsilon ---
    covmat = np.array([[stats[e]["cov"][k] for e in EPS_LIST] for k in range(4)])
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for k, name in enumerate(NAMES):
        ax.plot(EPS_LIST, covmat[k], marker="o", label=name)
    ax.axhline(0.9, color="0.4", ls="--", label="nominal 90%")
    ax.set_xscale("log")
    ax.set_xlabel("Acceptance quantile eps")
    ax.set_ylabel("Coverage of true parameter")
    ax.set_title("ABC central 90% intervals: coverage by threshold")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = os.path.join(OUT, "fig5_coverage.png")
    fig.savefig(p)
    plt.close(fig)
    files.append(p)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, sort_keys=True, indent=1)
    print(json.dumps(res, sort_keys=True))
    return res, files


if __name__ == "__main__":
    run()
