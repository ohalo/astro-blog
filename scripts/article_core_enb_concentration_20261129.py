# -*- coding: utf-8 -*-
"""有效下注数不是持仓个数：权重分散不等于风险分散，样本协方差还会把集中度估错。
自包含：因子协方差 + Ledoit-Wolf 收缩 + 组合优化 + 5 张真实计算图 + results.json。
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

SEED = 20261129
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "effective-number-of-bets-risk-concentration")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def equal_weights(p):
    return np.ones(p) / p


def enb_weights(w):
    """权重参与比：1 / sum(w_i^2)，等于权重平方和的倒数。"""
    return float(1.0 / np.sum(np.asarray(w) ** 2))


def risk_contrib(w, cov):
    v = float(w @ cov @ w)
    return np.asarray(w) * (cov @ w) / v


def enb_risk(w, cov):
    """风险参与比：1 / sum(风险贡献份额^2)。"""
    rc = risk_contrib(w, cov)
    return float(1.0 / np.sum(rc ** 2))


def factor_cov(beta, idio, sigma_f=1.0):
    return np.diag(idio ** 2) + sigma_f ** 2 * np.outer(beta, beta)


def shrink_cov(X):
    """Ledoit-Wolf 向常相关矩阵的解析收缩，返回 (收缩后协方差, 强度)。"""
    n, p = X.shape
    Xc = X - X.mean(axis=0)
    S = Xc.T @ Xc / n
    sd = np.sqrt(np.diag(S))
    C = S / np.outer(sd, sd)
    rbar = float((C.sum() - p) / (p * (p - 1)))
    F = rbar * np.outer(sd, sd)
    np.fill_diagonal(F, np.diag(S))
    diff = S - F
    gamma = float(np.sum(diff ** 2))
    piece = Xc[:, :, None] * Xc[:, None, :] - S[None, :, :]
    pi = float(np.mean(np.sum(piece ** 2, axis=(1, 2))) / n)
    delta = float(np.clip(pi / gamma, 0.0, 1.0)) if gamma > 0 else 1.0
    return (1 - delta) * S + delta * F, delta


def mv_weights(cov):
    """长仓最小方差权重，单纯形约束；失败时返回 None。"""
    p = len(cov)
    fun = lambda w: float(w @ cov @ w)
    jac = lambda w: 2.0 * cov @ w
    cons = [{"type": "eq", "fun": lambda w: float(w.sum() - 1),
             "jac": lambda w: np.ones(p)}]
    r = minimize(fun, np.ones(p) / p, jac=jac, bounds=[(0.0, 1.0)] * p,
                 constraints=cons, method="SLSQP",
                 options={"maxiter": 300, "ftol": 1e-11})
    if not r.success or not np.all(np.isfinite(r.x)):
        return None
    w = np.maximum(r.x, 0.0)
    return w / w.sum()


def risk_parity_weights(cov, iters=1500):
    p = len(cov)
    w = np.ones(p) / p
    for _ in range(iters):
        rc = risk_contrib(w, cov)
        w = w * (1.0 / p) / np.maximum(rc, 1e-14)
        w /= w.sum()
    return w


def make_factor_data(rng, n, p=40):
    """共同因子 + 个股特质风险；beta 决定风险参与比的异质性。"""
    beta = rng.uniform(0.2, 1.6, size=p)
    idio = rng.uniform(0.4, 0.9, size=p)
    Sigma = factor_cov(beta, idio)
    f = rng.normal(size=n)
    Z = rng.normal(size=(n, p))
    X = f[:, None] * beta[None, :] + Z * idio[None, :]
    return X, Sigma


def main():
    rng = np.random.default_rng(SEED)
    res = {}

    # 实验 1：共同因子下 beta 越参差，风险有效数比权重有效数掉得越快。
    p = 25
    equal = equal_weights(p)
    spreads = np.linspace(0.0, 1.5, 16)
    enb_w, enb_r, top_share = [], [], []
    for s in spreads:
        beta = 1.0 + s * np.linspace(-1, 1, p)
        Sigma = factor_cov(beta, np.full(p, 0.6))
        rc = risk_contrib(equal, Sigma)
        enb_w.append(enb_weights(equal))
        enb_r.append(enb_risk(equal, Sigma))
        top_share.append(float(np.max(rc)))
    res["exp1_spreads"] = [float(v) for v in spreads]
    res["exp1_enb_weights"] = enb_w
    res["exp1_enb_risk"] = enb_r
    res["exp1_top_risk_share"] = top_share
    res["exp1_enb_weight_equal"] = enb_w[0]
    res["exp1_enb_risk_uniform_beta"] = enb_r[0]
    res["exp1_enb_risk_wide_beta"] = enb_r[-1]
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax[0].plot(spreads, enb_w, "s--", color="#2c7fb8", label="weight ENB")
    ax[0].plot(spreads, enb_r, "o-", color="#c0392b", label="risk ENB")
    ax[0].set_xlabel("beta spread"); ax[0].set_ylabel("effective number")
    ax[0].set_title("Equal weights do not imply equal risk")
    ax[0].legend(fontsize=9)
    ax[1].plot(spreads, top_share, "o-", color="#c0392b")
    ax[1].set_xlabel("beta spread"); ax[1].set_ylabel("largest risk share")
    ax[1].set_title("One name can dominate the risk budget")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig01_weight_vs_risk.png"), dpi=130); plt.close()

    # 实验 2：用样本协方差挑出的权重，其风险集中度在样本内被系统性看错。
    sizes = [30, 60, 100, 200, 500, 1000]
    reps = 80
    bias = {"ratio_s": [], "ratio_lw": [], "delta": [], "fail_s": 0, "fail_lw": 0}
    for n in sizes:
        vals = {"ratio_s": [], "ratio_lw": [], "delta": []}
        for rep in range(reps):
            r = np.random.default_rng(SEED + 1000 * n + rep)
            X, Sigma = make_factor_data(r, n)
            S = X.T @ X / n
            Slw, delta = shrink_cov(X)
            for tag, cov in (("s", S), ("lw", Slw)):
                w = mv_weights(cov)
                if w is None:
                    bias["fail_" + tag] += 1
                    continue
                ratio = enb_risk(w, cov) / enb_risk(w, Sigma)
                vals["ratio_" + tag].append(ratio)
            vals["delta"].append(delta)
        for k in vals:
            bias[k].append(float(np.mean(vals[k])) if vals[k] else float("nan"))
    res["exp2_sizes"] = sizes
    res["exp2_ratio_sample"] = bias["ratio_s"]
    res["exp2_ratio_shrunk"] = bias["ratio_lw"]
    res["exp2_shrink_delta"] = bias["delta"]
    res["exp2_solver_failures"] = {"sample": bias["fail_s"], "shrunk": bias["fail_lw"]}
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax[0].plot(sizes, bias["ratio_s"], "o-", color="#c0392b", label="weights from S")
    ax[0].plot(sizes, bias["ratio_lw"], "s-", color="#2c7fb8", label="weights from shrunk S")
    ax[0].axhline(1.0, ls="--", color="#333")
    ax[0].set_xscale("log"); ax[0].set_xlabel("sample length n")
    ax[0].set_ylabel("in-sample ENB / true ENB")
    ax[0].set_title("Sample-optimal weights look safer than they are")
    ax[0].legend(fontsize=9)
    ax[1].plot(sizes, bias["delta"], "^-", color="#27ae60")
    ax[1].set_xscale("log"); ax[1].set_xlabel("sample length n")
    ax[1].set_ylabel("shrinkage intensity")
    ax[1].set_title("Constant-correlation shrinkage fades with n")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig02_estimation_bias.png"), dpi=130); plt.close()

    # 实验 3：给定真协方差，四种权重方案的权重 ENB / 风险 ENB / 真实波动。
    r = np.random.default_rng(SEED + 3000)
    X0, Sigma = make_factor_data(r, 2000)
    equal = equal_weights(len(Sigma))
    iv = 1.0 / np.sqrt(np.diag(Sigma))
    iv = iv / iv.sum()
    rp = risk_parity_weights(Sigma)
    mv = mv_weights(Sigma)
    assert mv is not None, "oracle minimum-variance solver failed"
    schemes = {"equal": equal, "inverse-vol": iv, "risk-parity": rp, "min-variance": mv}
    strat = {}
    for name, w in schemes.items():
        rc = risk_contrib(w, Sigma)
        strat[name] = {
            "enb_weights": enb_weights(w),
            "enb_risk": enb_risk(w, Sigma),
            "volatility": float(np.sqrt(w @ Sigma @ w)),
            "top_weight": float(np.max(w)),
            "top_risk_share": float(np.max(rc)),
            "rp_max_dev": float(np.max(np.abs(rc - 1.0 / len(w)))),
        }
    res["exp3_strategies"] = strat
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    names = list(strat)
    wv = [strat[k]["enb_weights"] for k in names]
    rv = [strat[k]["enb_risk"] for k in names]
    x = np.arange(len(names))
    ax[0].bar(x - 0.18, wv, width=0.36, color="#2c7fb8", label="weight ENB")
    ax[0].bar(x + 0.18, rv, width=0.36, color="#c0392b", label="risk ENB")
    ax[0].set_xticks(x); ax[0].set_xticklabels(names, rotation=15)
    ax[0].set_ylabel("effective number"); ax[0].legend(fontsize=9)
    ax[0].set_title("Where diversification actually lands")
    ax[1].bar(x, [strat[k]["volatility"] for k in names], color="#7f8c8d")
    ax[1].set_xticks(x); ax[1].set_xticklabels(names, rotation=15)
    ax[1].set_ylabel("true portfolio volatility")
    ax[1].set_title("Fewer effective bets can still lower risk")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig03_strategy_compare.png"), dpi=130); plt.close()

    # 实验 4：风险平价的重心随样本量漂移；权重看似均匀，风险份额却不均。
    train_sizes = [60, 120, 250, 500, 1000, 2000]
    rp_scan = []
    for n in train_sizes:
        r = np.random.default_rng(SEED + 4000 + n)
        X, Sigma = make_factor_data(r, n)
        S = X.T @ X / n
        Slw, _ = shrink_cov(X)
        w_s = risk_parity_weights(S)
        w_l = risk_parity_weights(Slw)
        rp_scan.append({
            "n": n,
            "true_enb_s": enb_risk(w_s, Sigma),
            "true_enb_lw": enb_risk(w_l, Sigma),
            "est_enb_s": enb_risk(w_s, S),
            "est_enb_lw": enb_risk(w_l, Slw),
            "vol_s": float(np.sqrt(w_s @ Sigma @ w_s)),
            "vol_lw": float(np.sqrt(w_l @ Sigma @ w_l)),
        })
    res["exp4_rp_scan"] = rp_scan
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ns = [v["n"] for v in rp_scan]
    ax[0].plot(ns, [v["est_enb_s"] for v in rp_scan], "o--", color="#c0392b", label="in-sample S")
    ax[0].plot(ns, [v["true_enb_s"] for v in rp_scan], "o-", color="#c0392b", label="true, weights from S")
    ax[0].plot(ns, [v["true_enb_lw"] for v in rp_scan], "s-", color="#2c7fb8", label="true, weights from LW")
    ax[0].set_xscale("log"); ax[0].set_xlabel("training length n")
    ax[0].set_ylabel("risk ENB"); ax[0].legend(fontsize=8)
    ax[0].set_title("In-sample risk ENB is optimistic")
    ax[1].plot(ns, [v["vol_s"] for v in rp_scan], "o-", color="#c0392b", label="weights from S")
    ax[1].plot(ns, [v["vol_lw"] for v in rp_scan], "s-", color="#2c7fb8", label="weights from LW")
    ax[1].plot(ns, [strat["equal"]["volatility"]] * len(ns), "--", color="#7f8c8d", label="equal weight oracle")
    ax[1].set_xscale("log"); ax[1].set_xlabel("training length n")
    ax[1].set_ylabel("realized true volatility"); ax[1].legend(fontsize=8)
    ax[1].set_title("Risk parity sits between equal and min-variance")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig04_rp_scan.png"), dpi=130); plt.close()

    # 实验 5：样本最小方差在 n 接近 p 时大失血，收缩版把损失压住。
    sizes = [60, 100, 200, 500, 1000]
    reps = 60
    oos = {n: {"equal": [], "mv_s": [], "mv_lw": [], "fail": 0} for n in sizes}
    for n in sizes:
        for rep in range(reps):
            r = np.random.default_rng(SEED + 7000 * n + rep)
            Xtr, Sigma = make_factor_data(r, n)
            Xte = r.normal(size=(500, len(Sigma))) @ np.linalg.cholesky(Sigma).T
            S = Xtr.T @ Xtr / n
            Slw, _ = shrink_cov(Xtr)
            equal_vol = float(np.sqrt(np.mean((Xte @ equal) ** 2)))
            oos[n]["equal"].append(equal_vol)
            for tag, cov in (("mv_s", S), ("mv_lw", Slw)):
                w = mv_weights(cov)
                if w is None:
                    oos[n]["fail"] += 1
                    continue
                oos[n][tag].append(float(np.sqrt(np.mean((Xte @ w) ** 2))))
    series = {}
    for n in sizes:
        series[str(n)] = {k: float(np.mean(v)) for k, v in oos[n].items() if isinstance(v, list)}
        series[str(n)]["n"] = n
    res["exp5_oos_vol"] = series
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.plot(sizes, [series[str(n)]["equal"] for n in sizes], "s--", color="#7f8c8d", label="equal weight")
    ax.plot(sizes, [series[str(n)]["mv_s"] for n in sizes], "o-", color="#c0392b", label="min-var from S")
    ax.plot(sizes, [series[str(n)]["mv_lw"] for n in sizes], "^-", color="#2c7fb8", label="min-var from LW")
    ax.set_xscale("log"); ax.set_xlabel("training length n (p=40)")
    ax.set_ylabel("out-of-sample volatility")
    ax.set_title("Min-variance already cuts risk at n=60; shrinkage adds little here")
    ax.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig05_oos_minvar.png"), dpi=130); plt.close()

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(res, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
