# -*- coding: utf-8 -*-
"""熵平衡把均值差压到零，却漏掉平方项：矩平衡不等于因果估计无偏。
自包含：numpy/scipy/matplotlib 即可运行；所有偏差与标准差来自共同随机数蒙特卡洛。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

SEED = 20261207
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "entropy-balancing-moment-balance-tradeoff")
os.makedirs(OUT, exist_ok=True)
METHODS = ["raw", "ipw_att", "eb_linear", "eb_quadratic", "aipw_eb_linear", "aipw_eb_quadratic"]
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"


def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        v = float(v)
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def basis(Z, quadratic=False):
    cols = [np.ones(len(Z)), Z[:, 0], Z[:, 1], Z[:, 2]]
    if quadratic:
        cols += [Z[:, 0] ** 2, Z[:, 1] ** 2, Z[:, 2] ** 2]
    return np.column_stack(cols)


def eb_weights(Zc, target):
    """Hainmueller 熵平衡的对偶形式：min log sum exp(-Z lambda) + lambda'target。"""
    p = Zc.shape[1]

    def obj(lam):
        a = -Zc @ lam
        mx = a.max()
        ex = np.exp(a - mx)
        s = ex.sum()
        w = ex / s
        return mx + np.log(s) + lam @ target, target - Zc.T @ w

    fit = minimize(obj, np.zeros(p), jac=True, method="BFGS",
                   options={"maxiter": 600, "gtol": 1e-11})
    a = -Zc @ fit.x
    w = np.exp(a - a.max())
    return w / w.sum()


def fit_logit(X, y):
    def obj(b):
        eta = X @ b
        val = np.logaddexp(0, eta).sum() - y @ eta
        grad = X.T @ (expit(eta) - y)
        return val, grad
    return minimize(obj, np.zeros(X.shape[1]), jac=True, method="BFGS",
                    options={"maxiter": 600, "gtol": 1e-10}).x


def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def one_draw(N, kappa, rng, ps_missing_square=False, use_estimated_ps=False):
    Z = rng.standard_normal((N, 3))
    linear = 0.8 * Z[:, 0] + 0.4 * Z[:, 1]
    quad_coef = 0.8 if ps_missing_square else 0.3
    full = linear + quad_coef * (Z[:, 0] ** 2 - 1.0) - 0.3
    score = linear if ps_missing_square else full
    e_true = expit(kappa * score)
    T = (rng.random(N) < e_true).astype(int)
    tau = 1.0 + 0.3 * Z[:, 0]
    Y = (0.8 * Z[:, 0] - 0.5 * Z[:, 1] + 0.6 * Z[:, 2]
         + 0.5 * Z[:, 0] ** 2 + tau * T + 0.5 * rng.standard_normal(N))
    t, c = T == 1, T == 0
    if t.sum() < 10 or c.sum() < 10:
        return None
    bl, bq = basis(Z, False), basis(Z, True)
    if use_estimated_ps:
        Xps = basis(Z, False) if ps_missing_square else basis(Z, True)
        e_hat = expit(Xps @ fit_logit(Xps, T))
    else:
        e_hat = e_true

    out = {}
    out["raw"] = Y[t].mean() - Y[c].mean()
    wps = e_hat[c] / (1.0 - e_hat[c])
    wps = wps / wps.sum()
    out["ipw_att"] = Y[t].mean() - float(wps @ Y[c])
    out["w_ipw"] = wps
    out["ess_ipw"] = 1.0 / float(np.sum(wps ** 2))
    out["maxw_ipw"] = float(wps.max())
    out["ipw_smd_z1"] = float(wps @ Z[c, 0] - Z[t, 0].mean())
    out["ipw_smd_z1sq"] = float(wps @ (Z[c, 0] ** 2) - np.mean(Z[t, 0] ** 2))

    for quad in (False, True):
        b = bq if quad else bl
        w = eb_weights(b[c], b[t].mean(axis=0))
        key = "eb_quadratic" if quad else "eb_linear"
        out[key] = Y[t].mean() - float(w @ Y[c])
        out[key + "_smd_z1"] = float(w @ Z[c, 0] - Z[t, 0].mean())
        out[key + "_smd_z1sq"] = float(w @ (Z[c, 0] ** 2) - np.mean(Z[t, 0] ** 2))
        out[key + "_ess"] = 1.0 / float(np.sum(w ** 2))
        out[key + "_maxw"] = float(w.max())
        out[key + "_w"] = w
        m0 = ols(b[c], Y[c])
        out["aipw_" + key] = (Y[t].mean() - float((b[t] @ m0).mean())
                              - float(w @ (Y[c] - b[c] @ m0)))
    out["smd_raw_z1"] = float(Z[t, 0].mean() - Z[c, 0].mean())
    out["smd_raw_z1sq"] = float(np.mean(Z[t, 0] ** 2) - np.mean(Z[c, 0] ** 2))
    return out


def main():
    rng = np.random.default_rng(SEED)
    Zbig = rng.standard_normal((300000, 3))
    tau_big = 1.0 + 0.3 * Zbig[:, 0]
    ate = float(tau_big.mean())
    def true_att(k, coef=0.3):
        eb = expit(k * (0.8 * Zbig[:, 0] + 0.4 * Zbig[:, 1]
                        + coef * (Zbig[:, 0] ** 2 - 1.0) - 0.3))
        return float((eb * tau_big).sum() / eb.sum())
    att = {k: true_att(k) for k in [0.5, 0.8, 1.2, 1.5, 2.5]}
    att_mis = true_att(1.2, 0.8)

    def collect(reps, kappa, misps=False, estps=False, target=None):
        vals = {m: [] for m in METHODS}
        diag = {k: [] for k in ["smd_raw_z1", "smd_raw_z1sq", "ipw_smd_z1", "ipw_smd_z1sq",
                                "eb_linear_smd_z1", "eb_linear_smd_z1sq", "eb_quadratic_smd_z1",
                                "eb_quadratic_smd_z1sq", "eb_linear_ess", "eb_quadratic_ess",
                                "eb_linear_maxw", "eb_quadratic_maxw", "ess_ipw", "maxw_ipw"]}
        for _ in range(reps):
            o = one_draw(1200, kappa, rng, ps_missing_square=misps, use_estimated_ps=estps)
            if o is None:
                continue
            for m in METHODS:
                vals[m].append(o[m] - target)
            for k in diag:
                diag[k].append(o[k])
        stat = {m: {"bias": float(np.mean(vals[m])), "sd": float(np.std(vals[m], ddof=1)),
                    "rmse": float(np.sqrt(np.mean(np.square(vals[m]))))} for m in METHODS}
        dstat = {k: float(np.mean(v)) for k, v in diag.items()}
        return stat, dstat

    base, base_diag = collect(800, 1.2, target=att[1.2])
    kappa_scan = []
    for k in [0.5, 0.8, 1.2, 1.5, 2.5]:
        st, dg = collect(400, k, target=att[k])
        kappa_scan.append({"kappa": k, "stat": st, "diag": dg})
    mis, mis_diag = collect(500, 1.2, misps=True, estps=True, target=att_mis)
    ate_target, _ = collect(500, 1.2, target=ate)
    # 一组较大样本用于权重分布图
    o = one_draw(2000, 2.0, rng)
    w_ipw, w_eb = o["w_ipw"], o["eb_linear_w"]
    res = {"true": {"ate": ate, "att": att, "att_misspecified_ps": att_mis},
           "base": base, "base_diag": base_diag,
           "kappa_scan": kappa_scan, "ps_misspecified": mis, "ps_misspecified_diag": mis_diag,
           "ate_target": ate_target,
           "weight_case": {"n": 2000, "ipw": w_ipw.tolist(), "eb": w_eb.tolist(),
                           "ipw_max": float(w_ipw.max()), "eb_max": float(w_eb.max()),
                           "ipw_ess": 1.0 / float(np.sum(w_ipw ** 2)),
                           "eb_ess": 1.0 / float(np.sum(w_eb ** 2))},
           "settings": {"seed": SEED, "n": 1200, "reps_base": 800, "reps_scan": 400,
                        "baseline_square": 0.5, "tau_slope": 0.3, "noise_sd": 0.5}}

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axes[0].bar(["原始", "IPW", "熵平衡线性", "熵平衡二次"],
                [base_diag["smd_raw_z1"], base_diag["ipw_smd_z1"],
                 base_diag["eb_linear_smd_z1"], base_diag["eb_quadratic_smd_z1"]],
                color=[RED, ORANGE, GREEN, BLUE], alpha=0.85)
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_ylabel("Z1 均值差")
    axes[0].set_title(f"Z1 均值：原始差 {base_diag['smd_raw_z1']:.3f}，线性熵平衡 {base_diag['eb_linear_smd_z1']:.3f}")
    axes[1].bar(["原始", "IPW", "熵平衡线性", "熵平衡二次"],
                [base_diag["smd_raw_z1sq"], base_diag["ipw_smd_z1sq"],
                 base_diag["eb_linear_smd_z1sq"], base_diag["eb_quadratic_smd_z1sq"]],
                color=[RED, ORANGE, GREEN, BLUE], alpha=0.85)
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_ylabel("Z1² 均值差")
    axes[1].set_title(f"Z1² 矩：熵平衡线性还差 {base_diag['eb_linear_smd_z1sq']:.3f}，二次项补到 {base_diag['eb_quadratic_smd_z1sq']:.3f}")
    for a in axes:
        a.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_moment_balance.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    xs = np.arange(len(METHODS))
    bias = [base[m]["bias"] for m in METHODS]
    sd = [base[m]["sd"] for m in METHODS]
    ax.bar(xs, bias, width=0.55, color=[RED, ORANGE, GREEN, BLUE, PURPLE, GREEN], alpha=0.85)
    ax.errorbar(xs, bias, yerr=sd, fmt="none", ecolor="black", capsize=4, lw=1)
    ax.axhline(0, color="k", ls="--", lw=1)
    ax.set_xticks(xs)
    ax.set_xticklabels(["原始差", "IPW-ATT", "熵平衡线性", "熵平衡二次", "AIPW+线性", "AIPW+二次"],
                       fontsize=9)
    ax.set_ylabel("ATT 估计偏差（真值 %.3f）" % att[1.2])
    ax.set_title(f"均值平衡到位仍有 {base['eb_linear']['bias']:.3f} 偏差，补平方项后 {base['eb_quadratic']['bias']:.3f}")
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_bias_comparison.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ks = [r["kappa"] for r in kappa_scan]
    for m, col in [("eb_linear", GREEN), ("eb_quadratic", BLUE), ("ipw_att", ORANGE)]:
        axes[0].plot(ks, [abs(r["stat"][m]["bias"]) for r in kappa_scan], "o-", color=col, label=m)
    axes[0].axhline(0.05, color="k", ls="--", lw=1)
    axes[0].set_xlabel("倾向得分陡峭度 κ")
    axes[0].set_ylabel("|ATT 偏差|")
    axes[0].set_title("熵平衡线性始终带着二次项偏差")
    for m, col in [("ipw_att", ORANGE), ("eb_linear", GREEN), ("eb_quadratic", BLUE)]:
        key = "ess_ipw" if m == "ipw_att" else m + "_ess"
        axes[1].plot(ks, [r["diag"][key] for r in kappa_scan], "o-", color=col, label=m)
    axes[1].set_xlabel("倾向得分陡峭度 κ")
    axes[1].set_ylabel("有效样本量 ESS")
    axes[1].set_title("重叠变差时 IPW 的有效样本塌得更快")
    for a in axes:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_overlap_scan.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    xs = np.arange(3)
    axes[0].bar(xs, [mis[m]["bias"] for m in ["ipw_att", "eb_quadratic", "aipw_eb_quadratic"]],
                color=[ORANGE, BLUE, GREEN], alpha=0.85)
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(["IPW-ATT", "熵平衡二次", "AIPW+二次"])
    axes[0].axhline(0, color="k", ls="--", lw=1)
    axes[0].set_ylabel("ATT 偏差")
    axes[0].set_title(f"倾向得分漏掉平方项：IPW {mis['ipw_att']['bias']:+.3f}，熵平衡 {mis['eb_quadratic']['bias']:+.3f}")
    axes[1].bar(xs, [ate_target[m]["bias"] for m in ["ipw_att", "eb_quadratic", "raw"]],
                color=[ORANGE, BLUE, RED], alpha=0.85)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(["IPW-ATT", "熵平衡二次", "原始差"])
    axes[1].axhline(0, color="k", ls="--", lw=1)
    axes[1].set_ylabel("ATE 估计偏差")
    axes[1].set_title(f"拿 ATT 权重估 ATE：熵平衡偏 {ate_target['eb_quadratic']['bias']:+.3f}")
    for a in axes:
        a.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_misspec_and_target.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.hist(w_ipw, bins=60, color=ORANGE, alpha=0.65, label=f"IPW：最大 {res['weight_case']['ipw_max']:.3f}，ESS {res['weight_case']['ipw_ess']:.0f}")
    ax.hist(w_eb, bins=60, color=BLUE, alpha=0.65, label=f"熵平衡：最大 {res['weight_case']['eb_max']:.3f}，ESS {res['weight_case']['eb_ess']:.0f}")
    ax.set_xlabel("对照组权重")
    ax.set_ylabel("频数")
    ax.set_title("N=2000、κ=2.0：权重越尖，估计越依赖少数样本")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_weight_distribution.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
