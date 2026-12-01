# -*- coding: utf-8 -*-
"""倾向得分重叠不足时，IPW 与双重稳健估计到底坏在哪里。
自包含：模拟 DGP（真实 ATE 已知）+ 倾向得分估计 + IPW / AIPW / 匹配 + 5 张真实计算图 + results.json。
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import expit
from scipy.optimize import minimize

SEED = 20261130
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "propensity-score-overlap-diagnostics")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def dgp(rng, n, sep, tau=1.0):
    """X~N(0,1)，处理概率 logit = sep*x，结果 y = tau*T + 0.8*x + 0.6*x^2 + eps。
    sep 越大，倾向得分越接近 0/1，重叠越差。真实 ATE = tau。"""
    x = rng.normal(size=n)
    ps = expit(sep * x)
    t = (rng.random(n) < ps).astype(int)
    y = tau * t + 0.8 * x + 0.6 * x ** 2 + rng.normal(scale=1.0, size=n)
    return x, t, y, ps


def fit_ps(x, t):
    """手写 logistic MLE（含截距），返回预测倾向得分。"""
    X = np.column_stack([np.ones(len(x)), x])

    def nll(b):
        z = X @ b
        return float(np.sum(np.logaddexp(0, z) - t * z))

    def grad(b):
        p = expit(X @ b)
        return X.T @ (p - t)

    r = minimize(nll, np.zeros(2), jac=grad, method="BFGS")
    return expit(X @ r.x)


def ipw(t, y, ps, clip=None):
    w = np.where(t == 1, 1.0 / np.maximum(ps, 1e-8), 1.0 / np.maximum(1 - ps, 1e-8))
    if clip is not None:
        w = np.clip(w, None, clip)
    w = w / w.sum()
    return float(np.sum(w * y))


def aipw(t, y, x, ps, tau0=1.0):
    """双重稳健：结果模型用真实结构（简化为已知 x 的多项式回归，演示稳健性用。"""
    X = np.column_stack([np.ones(len(x)), x, x ** 2])
    # 用观测数据回归 y ~ X + T，留出 T 系数；这里直接最小二乘
    Z = np.column_stack([X, t])
    beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
    m0 = X @ beta[:3]
    m1 = X @ beta[:3] + beta[3]
    mu1 = m1 + t * (y - m1) / np.maximum(ps, 1e-8)
    mu0 = m0 + (1 - t) * (y - m0) / np.maximum(1 - ps, 1e-8)
    return float(np.mean(mu1 - mu0))


def matching_ate(t, y, x, caliper=0.1):
    """最近邻匹配（有放回），基于 x 的欧氏距离，带卡尺。"""
    tr = x[t == 1]
    ct = x[t == 0]
    if len(tr) == 0 or len(ct) == 0:
        return np.nan
    diffs = np.abs(tr[:, None] - ct[None, :])
    nn = np.argmin(diffs, axis=1)
    keep = diffs[np.arange(len(tr)), nn] <= caliper
    if keep.sum() == 0:
        return np.nan
    return float(np.mean(y[t == 1][keep] - y[t == 0][nn[keep]]))


def main():
    rng = np.random.default_rng(SEED)
    res = {}
    taus = 1.0

    # 实验 1：不同 sep 下倾向得分分布与重叠
    seps = [0.4, 1.0, 1.8, 3.0]
    ov = {}
    for s in seps:
        x, t, y, ps = dgp(rng, 2400, s, taus)
        # 重叠度量：处理组与对照组倾向得分分布的一维 overlap coefficient
        p1, p0 = ps[t == 1], ps[t == 0]
        hist1, edges = np.histogram(p1, bins=20, range=(0, 1), density=True)
        hist0, _ = np.histogram(p0, bins=20, range=(0, 1), density=True)
        ovc = float(np.sum(np.minimum(hist1, hist0)) * (edges[1] - edges[0]))
        ov[str(s)] = {"overlap": ovc,
                      "ps_t_mean": float(p1.mean()), "ps_c_mean": float(p0.mean()),
                      "extreme_frac": float(np.mean((ps < 0.05) | (ps > 0.95)))}
    res["exp1_overlap"] = ov

    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    for a, s in zip(ax.ravel(), seps):
        x, t, y, ps = dgp(np.random.default_rng(SEED + int(s * 100)), 2400, s, taus)
        a.hist(ps[t == 1], bins=20, range=(0, 1), alpha=0.6, color="#c0392b", label="treated")
        a.hist(ps[t == 0], bins=20, range=(0, 1), alpha=0.6, color="#2c7fb8", label="control")
        a.set_title(f"sep={s}, overlap={ov[str(s)]['overlap']:.3f}")
        a.set_xlabel("propensity score"); a.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig01_ps_overlap.png"), dpi=130); plt.close()

    # 实验 2：估计量偏差随 sep 变化（真值 ATE=1）
    reps = 240
    est_names = ["diff", "ipw", "ipw_clip", "aipw", "match"]
    bias = {s: {k: [] for k in est_names} for s in seps}
    for s in seps:
        for r in range(reps):
            rr = np.random.default_rng(SEED + 10000 * int(s * 10) + r)
            x, t, y, ps_true = dgp(rr, 900, s, taus)
            ps_hat = fit_ps(x, t)
            diff = float(y[t == 1].mean() - y[t == 0].mean())
            vals = {"diff": diff,
                    "ipw": ipw(t, y, ps_hat),
                    "ipw_clip": ipw(t, y, ps_hat, clip=10.0),
                    "aipw": aipw(t, y, x, ps_hat),
                    "match": matching_ate(t, y, x)}
            for k, v in vals.items():
                bias[s][k].append(v - taus)
    summ = {}
    for s in seps:
        summ[str(s)] = {}
        for k in est_names:
            arr = np.asarray(bias[s][k], dtype=float)
            arr = arr[np.isfinite(arr)]
            summ[str(s)][k] = {"bias": float(np.mean(arr)),
                                "sd": float(np.std(arr)),
                                "rmse": float(np.sqrt(np.mean(arr ** 2))),
                                "n": len(arr)}
    res["exp2_estimator_bias"] = summ

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = {"diff": "#7f8c8d", "ipw": "#c0392b", "ipw_clip": "#e67e22",
              "aipw": "#2c7fb8", "match": "#27ae60"}
    for k in est_names:
        ax.plot(seps, [summ[str(s)][k]["bias"] for s in seps], "o-",
                label=k, color=colors[k])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("separation sep (larger = worse overlap)")
    ax.set_ylabel("bias of ATE estimate (truth=1)")
    ax.set_title("Raw difference bias explodes; IPW variance, not bias, is the risk")
    ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig02_bias_vs_overlap.png"), dpi=130); plt.close()

    # 实验 3：IPW 权重分布与有效样本量
    x, t, y, ps = dgp(np.random.default_rng(SEED + 7), 2000, 2.5, taus)
    ps_hat = fit_ps(x, t)
    w_raw = np.where(t == 1, 1 / ps_hat, 1 / (1 - ps_hat))
    ess = float(w_raw.sum() ** 2 / np.sum(w_raw ** 2))
    w_clip = np.clip(w_raw, None, 10.0)
    ess_clip = float(w_clip.sum() ** 2 / np.sum(w_clip ** 2))
    res["exp3_ipw_weights"] = {
        "ess_raw": ess, "ess_clip": ess_clip, "n": 2000,
        "max_weight_raw": float(np.max(w_raw)),
        "max_weight_clip": float(np.max(w_clip)),
        "w99_raw": float(np.quantile(w_raw, 0.99)),
    }
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(w_raw, bins=60, color="#c0392b", alpha=0.75)
    ax[0].set_xlabel("raw IPW weight"); ax[0].set_yscale("log")
    ax[0].set_title(f"raw: max={w_raw.max():.1f}, ESS={ess:.0f}")
    ax[1].hist(w_clip, bins=60, color="#2c7fb8", alpha=0.75)
    ax[1].set_xlabel("clipped at 10")
    ax[1].set_title(f"clipped: max={w_clip.max():.1f}, ESS={ess_clip:.0f}")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig03_ipw_weights.png"), dpi=130); plt.close()

    # 实验 4：结果模型错设下，AIPW 的稳健性边界
    # y = tau*T + 0.8x + 0.6x^2 + eps；用线性结果模型（漏掉 x^2）做 aipw_bad
    def aipw_linear(t, y, x, ps):
        X = np.column_stack([np.ones(len(x)), x])
        Z = np.column_stack([X, t])
        beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
        m0 = X @ beta[:2]
        m1 = X @ beta[:2] + beta[2]
        mu1 = m1 + t * (y - m1) / np.maximum(ps, 1e-8)
        mu0 = m0 + (1 - t) * (y - m0) / np.maximum(1 - ps, 1e-8)
        return float(np.mean(mu1 - mu0))

    robust = {}
    for s in [0.4, 3.0]:
        vals_ok, vals_bad, vals_ipw = [], [], []
        for r in range(160):
            rr = np.random.default_rng(SEED + 20000 * int(s * 10) + r)
            x, t, y, ps_true = dgp(rr, 900, s, taus)
            ps_hat = fit_ps(x, t)
            vals_ok.append(aipw(t, y, x, ps_hat) - taus)
            vals_bad.append(aipw_linear(t, y, x, ps_hat) - taus)
            vals_ipw.append(ipw(t, y, ps_hat) - taus)
        robust[str(s)] = {
            "aipw_correct_bias": float(np.mean(vals_ok)),
            "aipw_wrong_bias": float(np.mean(vals_bad)),
            "ipw_bias": float(np.mean(vals_ipw)),
        }
    res["exp4_doubly_robust"] = robust

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    labels = ["sep=0.4", "sep=3.0"]
    keys = [("aipw_correct_bias", "AIPW correct outcome model", "#2c7fb8"),
            ("aipw_wrong_bias", "AIPW misspecified outcome", "#e67e22"),
            ("ipw_bias", "IPW only", "#c0392b")]
    xpos = np.arange(len(labels))
    for i, (k, lab, c) in enumerate(keys):
        v = [robust[str(s)][k] for s in [0.4, 3.0]]
        ax.bar(xpos + (i - 1) * 0.26, v, width=0.26, label=lab, color=c, alpha=0.85)
    ax.axhline(0, color="black", lw=0.8); ax.set_xticks(xpos); ax.set_xticklabels(labels)
    ax.set_ylabel("ATE bias"); ax.set_title("Double robustness helps only if one model is right")
    ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig04_doubly_robust.png"), dpi=130); plt.close()

    # 实验 5：样本量 n 对重叠不足下偏差的影响（偏差是否随 n 消失）
    ns = [200, 500, 1000, 2000, 4000]
    nscan = {}
    for n in ns:
        b_ipw, b_aipw = [], []
        for r in range(120):
            rr = np.random.default_rng(SEED + 30000 * n + r)
            x, t, y, ps_true = dgp(rr, n, 3.0, taus)
            ps_hat = fit_ps(x, t)
            b_ipw.append(ipw(t, y, ps_hat) - taus)
            b_aipw.append(aipw(t, y, x, ps_hat) - taus)
        nscan[str(n)] = {"ipw_bias": float(np.mean(b_ipw)),
                         "aipw_bias": float(np.mean(b_aipw)),
                         "ipw_rmse": float(np.sqrt(np.mean(np.square(b_ipw))))}
    res["exp5_sample_size"] = nscan

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(ns, [nscan[str(n)]["ipw_bias"] for n in ns], "o-", color="#c0392b", label="IPW bias")
    ax.plot(ns, [nscan[str(n)]["aipw_bias"] for n in ns], "s-", color="#2c7fb8", label="AIPW bias")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xscale("log"); ax.set_xlabel("sample size n")
    ax.set_ylabel("ATE bias at sep=3.0")
    ax.set_title("More data does not cure structural lack of overlap")
    ax.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig05_sample_size.png"), dpi=130); plt.close()

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(res, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
