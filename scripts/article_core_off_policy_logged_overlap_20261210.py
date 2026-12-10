# -*- coding: utf-8 -*-
"""Deterministic data source for the logged-policy evaluation article.

Simulates contextual bandit logs, computes IPS / SNIPS / direct method /
doubly robust estimates against exact context-integrated values, and writes
five figures plus results.json under public/images/off-policy-evaluation-logged-strategy-overlap.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "off-policy-evaluation-logged-strategy-overlap")
os.makedirs(_OUT, exist_ok=True)

SEED = 20261210
K = 3
THETA = np.array([[0.35, -0.15], [0.05, 0.25], [-0.25, 0.40]])
Q = 0.60
NOISE = 0.50
N_EVAL = 120000
EVAL_X = np.random.default_rng(SEED + 900).normal(size=(N_EVAL, 2))


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, name), dpi=150)
    plt.close(fig)


def _mu(x, quad=True):
    m = x @ THETA.T
    if quad:
        m[:, 2] += Q * x[:, 0] * x[:, 1]
    return m


def _design(x, actions, correct=True):
    n = len(x)
    p = 10 if correct else 9
    f = np.zeros((n, p))
    f[:, 0] = 1.0
    f[:, 1:3] = x
    for j in range(1, K):
        col = 3 + 3 * (j - 1)
        mask = actions == j
        f[mask, col] = 1.0
        f[mask, col + 1] = x[mask, 0]
        f[mask, col + 2] = x[mask, 1]
    if correct:
        f[actions == 2, 9] = x[actions == 2, 0] * x[actions == 2, 1]
    return f


def _eval_design(x, correct=True):
    out = []
    p = 10 if correct else 9
    for j in range(K):
        f = np.zeros((len(x), p))
        f[:, 0] = 1.0
        f[:, 1:3] = x
        if j > 0:
            col = 3 + 3 * (j - 1)
            f[:, col] = 1.0
            f[:, col + 1] = x[:, 0]
            f[:, col + 2] = x[:, 1]
        if correct and j == 2:
            f[:, 9] = x[:, 0] * x[:, 1]
        out.append(f)
    return out


def _fit(f, r):
    return np.linalg.solve(f.T @ f + 1e-6 * np.eye(f.shape[1]), f.T @ r)


def _target_probs(x, temp):
    if temp == 0.0:
        return np.full((len(x), K), 1.0 / K)
    m = _mu(x)
    z = temp * (m - m.max(axis=1, keepdims=True)) / 0.35
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _one_rep(n, eps, seed, temp=1.0, correct=True, clip=None, quad=True):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    mu = _mu(x, quad=quad)
    pi1 = _target_probs(x, temp)
    target = np.argmax(pi1, axis=1)
    base = (target + 1) % K
    pi0 = np.full((n, K), eps / 3.0)
    pi0[np.arange(n), base] = 1.0 - 2.0 * eps / 3.0
    u = rng.random(n)
    cum = np.cumsum(pi0, axis=1)
    action = (u[:, None] > cum).sum(axis=1)
    action = np.minimum(action, K - 1)
    p_log = pi0[np.arange(n), action]
    reward = mu[np.arange(n), action] + NOISE * rng.normal(size=n)

    f_log = _design(x, action, correct=correct)
    beta = _fit(f_log, reward)
    muhat_log = f_log @ beta
    f_eval = _eval_design(EVAL_X, correct=correct)
    muhat_eval = np.array([f @ beta for f in f_eval])
    w = pi1[np.arange(n), action] / p_log
    w_clip = np.minimum(w, clip) if clip is not None else w
    ratio_sum = w.sum()

    pi1_eval = _target_probs(EVAL_X, temp)
    mu_eval = _mu(EVAL_X, quad=quad)
    v_true = float(np.mean(np.sum(pi1_eval * mu_eval, axis=1)))
    dm = float(np.mean(np.sum(pi1_eval * muhat_eval.T, axis=1)))
    ips = float(np.mean(w * reward))
    snips = float(np.sum(w * reward) / ratio_sum) if ratio_sum > 0 else float("nan")
    dr = dm + float(np.mean(w * (reward - muhat_log)))
    ips_c = float(np.mean(w_clip * reward))
    dr_c = dm + float(np.mean(w_clip * (reward - muhat_log)))
    overlap = float(np.mean(np.sum(pi1 ** 2 / pi0, axis=1)))
    return {
        "v_true": v_true, "dm": dm, "ips": ips, "snips": snips, "dr": dr,
        "ips_clip": ips_c, "dr_clip": dr_c, "overlap": overlap,
        "min_prop": float(np.min(pi0[np.arange(n), target])),
        "target_share": float(np.mean(action == target)),
    }


def _summarize(rows, keys, true_key="v_true"):
    true_vals = np.array([row[true_key] for row in rows])
    out = {}
    for key in keys:
        vals = np.array([row[key] for row in rows])
        bias = float(np.mean(vals - true_vals))
        sd = float(np.std(vals - true_vals, ddof=1))
        out[key] = {"bias": bias, "sd": sd, "rmse": float(np.sqrt(bias ** 2 + sd ** 2))}
    return {"v_true": float(np.mean(true_vals)), "by_method": out}


def exp1_overlap_scan():
    eps_list = [0.90, 0.45, 0.24, 0.09]
    reps = 150
    keys = ["dm", "ips", "snips", "dr"]
    summaries = []
    for eps in eps_list:
        rows = [_one_rep(20000, eps, SEED + 1000 + rep) for rep in range(reps)]
        s = _summarize(rows, keys)
        s["eps"] = eps
        s["nominal_min_propensity"] = eps / 3.0
        s["observed_min_propensity"] = float(np.mean([r["min_prop"] for r in rows]))
        s["target_action_share"] = float(np.mean([r["target_share"] for r in rows]))
        summaries.append(s)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    xs = [s["nominal_min_propensity"] for s in summaries]
    for key, lab, col in [("dm", "DM", "#2b6cb0"), ("ips", "IPS", "#c05621"),
                          ("snips", "SNIPS", "#4c9f70"), ("dr", "DR", "#805ad5")]:
        axes[0].plot(xs, [s["by_method"][key]["rmse"] for s in summaries], "o-", label=lab, color=col)
        axes[1].plot(xs, [s["by_method"][key]["bias"] for s in summaries], "s-", label=lab, color=col)
    axes[0].set_xlabel("propensity of the target action")
    axes[0].set_ylabel("RMSE for V(pi1)")
    axes[0].set_title("Overlap collapse inflates IPS")
    axes[1].set_xlabel("propensity of the target action")
    axes[1].set_ylabel("bias")
    axes[1].set_title("SNIPS trades bias for variance")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=9)
    _save(fig, "fig1_overlap_scan.png")
    return {"reps": reps, "n_log": 20000, "by_propensity": summaries}


def exp2_sample_size():
    sizes = [500, 2000, 10000, 50000]
    reps = 150
    keys = ["dm", "ips", "snips", "dr"]
    summaries = []
    for n in sizes:
        rows = [_one_rep(n, 0.24, SEED + 2000 + rep) for rep in range(reps)]
        s = _summarize(rows, keys)
        s["n_log"] = n
        summaries.append(s)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    for key, lab, col in [("ips", "IPS", "#c05621"), ("snips", "SNIPS", "#4c9f70"),
                          ("dr", "DR", "#805ad5"), ("dm", "DM", "#2b6cb0")]:
        axes[0].plot(sizes, [s["by_method"][key]["rmse"] for s in summaries], "o-", label=lab, color=col)
        axes[1].plot(sizes, [s["by_method"][key]["sd"] for s in summaries], "s-", label=lab, color=col)
    axes[0].set_xscale("log")
    axes[1].set_xscale("log")
    axes[0].set_xlabel("logged sample size n")
    axes[0].set_ylabel("RMSE")
    axes[0].set_title("More logs do not fix weak overlap")
    axes[1].set_xlabel("logged sample size n")
    axes[1].set_ylabel("sampling standard deviation")
    axes[1].set_title("Where the error comes from")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=9)
    _save(fig, "fig2_sample_size.png")
    return {"eps": 0.24, "reps": reps, "by_n": summaries}


def exp3_clipping():
    caps = [5.0, 20.0, 100.0, float("inf")]
    reps = 150
    summaries = []
    for cap in caps:
        rows = [_one_rep(20000, 0.09, SEED + 3000 + rep, clip=None if np.isinf(cap) else cap)
                for rep in range(reps)]
        s = _summarize(rows, ["ips_clip", "dr_clip"])
        s["cap"] = None if np.isinf(cap) else cap
        summaries.append(s)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    labx = ["5", "20", "100", "none"]
    for key, lab, col in [("ips_clip", "clipped IPS", "#c05621"), ("dr_clip", "clipped DR", "#805ad5")]:
        axes[0].plot(labx, [s["by_method"][key]["bias"] for s in summaries], "o-", label=lab, color=col)
        axes[1].plot(labx, [s["by_method"][key]["sd"] for s in summaries], "s-", label=lab, color=col)
    axes[0].set_xlabel("importance-weight cap")
    axes[0].set_ylabel("bias")
    axes[1].set_xlabel("importance-weight cap")
    axes[1].set_ylabel("sampling standard deviation")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=9)
    _save(fig, "fig3_weight_clipping.png")
    return {"eps": 0.09, "n_log": 20000, "reps": reps, "by_cap": summaries}


def exp4_outcome_misspecification():
    reps = 150
    summaries = []
    for correct in (True, False):
        rows = [_one_rep(20000, 0.24, SEED + 4000 + rep, correct=correct) for rep in range(reps)]
        s = _summarize(rows, ["dm", "ips", "dr"])
        s["outcome_model"] = "with quadratic term" if correct else "without quadratic term"
        summaries.append(s)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    x = np.arange(2)
    for key, lab, col in [("dm", "DM", "#2b6cb0"), ("ips", "IPS", "#c05621"), ("dr", "DR", "#805ad5")]:
        axes[0].plot(x, [s["by_method"][key]["bias"] for s in summaries], "o-", label=lab, color=col)
        axes[1].plot(x, [s["by_method"][key]["rmse"] for s in summaries], "s-", label=lab, color=col)
    axes[0].set_xticks(x, ["correct", "missing x0*x1"])
    axes[1].set_xticks(x, ["correct", "missing x0*x1"])
    axes[0].set_ylabel("bias")
    axes[1].set_ylabel("RMSE")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=9)
    _save(fig, "fig4_outcome_misspecification.png")
    return {"eps": 0.24, "n_log": 20000, "reps": reps, "by_model": summaries}


def exp5_policy_distance():
    temps = [0.0, 0.25, 0.5, 1.0]
    reps = 120
    summaries = []
    for temp in temps:
        rows = [_one_rep(20000, 0.24, SEED + 5000 + rep, temp=temp) for rep in range(reps)]
        s = _summarize(rows, ["dm", "ips", "dr"])
        s["target_temperature"] = temp
        s["overlap_statistic"] = float(np.mean([r["overlap"] for r in rows]))
        summaries.append(s)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    xs = [s["overlap_statistic"] for s in summaries]
    for key, lab, col in [("dm", "DM", "#2b6cb0"), ("ips", "IPS", "#c05621"), ("dr", "DR", "#805ad5")]:
        axes[0].plot(xs, [s["by_method"][key]["rmse"] for s in summaries], "o-", label=lab, color=col)
        axes[1].plot(xs, [s["by_method"][key]["bias"] for s in summaries], "s-", label=lab, color=col)
    axes[0].set_xlabel("overlap statistic E[sum pi1^2/pi0]")
    axes[0].set_ylabel("RMSE")
    axes[1].set_xlabel("overlap statistic E[sum pi1^2/pi0]")
    axes[1].set_ylabel("bias")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=9)
    _save(fig, "fig5_policy_distance.png")
    return {"eps": 0.24, "n_log": 20000, "reps": reps, "by_temperature": summaries}


def main():
    results = {
        "overlap_scan": exp1_overlap_scan(),
        "sample_size": exp2_sample_size(),
        "weight_clipping": exp3_clipping(),
        "outcome_misspecification": exp4_outcome_misspecification(),
        "policy_distance": exp5_policy_distance(),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
