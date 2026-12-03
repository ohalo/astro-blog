# -*- coding: utf-8 -*-
"""HAC 预白化与 Andrews 自动带宽：自相关回归误差下 t 检验的 size/power 实测。
自包含：AR(1) 回归元与 AR(1) 误差 + Bartlett 长跑方差 + 4 种标准误 + 5 张真实计算图与 results.json。
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import lfilter

SEED = 20261203
N_REP_SIZE = 1200
N_REP_POWER = 900
N_REP_SCAN = 800
PHI_X = 0.5
N_BASE = 200
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "hac-prewhitening-automatic-bandwidth")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
METHODS = ["iid", "fixed", "auto", "prewhite"]


def ar1(innov, phi):
    """按列把独立新息过滤成 AR(1)，与起点无关的稳态近似。"""
    return lfilter([1.0], [1.0, -phi], innov, axis=1)


def gamma_batch(z, max_lag):
    """批量样本自协方差 gamma_j = mean_t z_t z_{t-j}, j=0..max_lag。"""
    n = z.shape[1]
    g = np.zeros((z.shape[0], max_lag + 1))
    for j in range(max_lag + 1):
        if j < n:
            g[:, j] = np.mean(z[:, j:] * z[:, :n - j], axis=1)
    return g


def andrews_bw(rho, n):
    """Andrews(1991) AR(1) 插件带宽，Bartlett 核常数 1.1447。"""
    alpha = np.where(rho > 0.0, 2.0 * rho / np.maximum((1.0 - rho) ** 2, 1e-6), 0.01)
    bw = 1.1447 * (alpha * n) ** (1.0 / 3.0)
    return np.clip(np.floor(bw), 1.0, max(1, n // 4))


def fixed_bw(n):
    """常见的 Newey-West 经验法则 4*(n/100)^(2/9)。"""
    return int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def lrv_bartlett(g, lags):
    """按每一行自己的截断阶做 Bartlett 加权长跑方差。"""
    out = g[:, 0].copy()
    for j in range(1, g.shape[1]):
        w = np.clip(1.0 - j / (lags + 1.0), 0.0, None)
        out = out + 2.0 * w * g[:, j]
    return np.maximum(out, 1e-12)


def hac_se_batch(xz, x2, n, method):
    """返回斜率估计的四种标准误以及所用带宽。"""
    m2 = np.mean(x2, axis=1)
    g = gamma_batch(xz, n // 4)
    g0 = np.maximum(g[:, 0], 1e-12)
    rho1 = np.clip(g[:, 1] / g0, -0.95, 0.95)
    bw = np.full(len(m2), fixed_bw(n), dtype=float)
    if method == "iid":
        s = g0
        bw[:] = 0.0
    elif method == "fixed":
        s = lrv_bartlett(g, bw)
    elif method == "auto":
        bw = andrews_bw(rho1, n)
        s = lrv_bartlett(g, bw)
    elif method == "prewhite":
        e = xz[:, 1:] - rho1[:, None] * xz[:, :-1]
        ge = gamma_batch(e, max(1, (n - 1) // 4))
        ge0 = np.maximum(ge[:, 0], 1e-12)
        rho_e = np.clip(ge[:, 1] / ge0, -0.95, 0.95)
        bw_e = andrews_bw(rho_e, n - 1)
        se = lrv_bartlett(ge, bw_e) / np.maximum((1.0 - rho1) ** 2, 1e-6)
        bw = np.floor(bw_e)
        s = se
    else:
        raise ValueError(method)
    return np.sqrt(s) / (np.sqrt(n) * m2), bw


def one_design(rng, n, nrep, phi_u, beta=0.0, alpha_corr=0.0):
    """同一批新息下构造回归元与误差，共四种标准误口径。"""
    ex = rng.standard_normal((nrep, n))
    eu = rng.standard_normal((nrep, n))
    x = ar1(ex, PHI_X)
    u = ar1(eu, phi_u)
    if alpha_corr:
        u = u + alpha_corr * x
    x2 = x * x
    beta_hat = beta + np.sum(x * u, axis=1) / np.sum(x2, axis=1)
    xz = x * u
    out = {"beta_hat": beta_hat}
    for meth in METHODS:
        se, bw = hac_se_batch(xz, x2, n, meth)
        t = beta_hat / se
        out["t_" + meth] = t
        out["size_" + meth] = float(np.mean(np.abs(t) > 1.96))
        out["bw_" + meth] = bw
    return out, xz


def true_lrv_ratio(phi_u):
    """z_t = x_t u_t 的理论长跑方差 / var(z_t)。"""
    p = PHI_X * phi_u
    return float((1.0 + p) / (1.0 - p))


def main():
    rng = np.random.default_rng(SEED)
    results = {"seed": SEED, "phi_x": PHI_X, "n_base": N_BASE,
               "n_rep_size": N_REP_SIZE, "n_rep_power": N_REP_POWER,
               "n_rep_scan": N_REP_SCAN, "methods": METHODS,
               "fixed_bw_n200": fixed_bw(N_BASE)}

    # 实验一：误差持续性扫描，size 四种口径
    phi_grid = [0.0, 0.3, 0.6, 0.8, 0.9, 0.95]
    size_rows, lrv_rows = [], []
    for pu in phi_grid:
        d, xz = one_design(rng, N_BASE, N_REP_SIZE, pu)
        row = {"phi_u": pu, "true_lrv_ratio": true_lrv_ratio(pu)}
        for meth in METHODS:
            row["size_" + meth] = d["size_" + meth]
            row["bw_" + meth] = float(np.mean(d["bw_" + meth]))
        s_auto, s_pre = [], []
        for meth, box in (("auto", s_auto), ("prewhite", s_pre)):
            bb = d["bw_" + meth]
            g = gamma_batch(xz, N_BASE // 4)
            if meth == "auto":
                s = lrv_bartlett(g, bb)
            else:
                g0 = np.maximum(g[:, 0], 1e-12)
                rho = np.clip(g[:, 1] / g0, -0.95, 0.95)
                e = xz[:, 1:] - rho[:, None] * xz[:, :-1]
                ge = gamma_batch(e, (N_BASE - 1) // 4)
                rho_e = np.clip(ge[:, 1] / np.maximum(ge[:, 0], 1e-12), -0.95, 0.95)
                s = lrv_bartlett(ge, andrews_bw(rho_e, N_BASE - 1)) / (1.0 - rho) ** 2
            var_z = np.mean(xz * xz, axis=1)
            box.append(float(np.mean(s / var_z)))
        row["lrv_ratio_auto"] = s_auto[0]
        row["lrv_ratio_prewhite"] = s_pre[0]
        size_rows.append(row)
    results["exp1_phi_scan"] = size_rows

    # 实验二：样本量扫描，只看两种自动口径
    n_grid = [100, 200, 400, 800]
    scan_rows = []
    for n in n_grid:
        d, _ = one_design(rng, n, N_REP_SCAN, 0.8)
        scan_rows.append({
            "n": n,
            "size_auto": d["size_auto"], "size_prewhite": d["size_prewhite"],
            "size_fixed": d["size_fixed"],
            "bw_auto": float(np.mean(d["bw_auto"])),
            "bw_prewhite": float(np.mean(d["bw_prewhite"])),
            "fixed_bw": fixed_bw(n),
        })
    results["exp2_n_scan"] = scan_rows

    # 实验三：备择下的功效（同一批随机数，只改真实 beta）
    beta_grid = [0.0, 0.1, 0.2, 0.3, 0.4]
    power_rows, power_t = [], {}
    for b in beta_grid:
        d, _ = one_design(rng, N_BASE, N_REP_POWER, 0.8, beta=b)
        power_t[b] = {m: np.abs(d["t_" + m]) for m in METHODS}
        power_rows.append({"beta": b,
                           "reject_auto": d["size_auto"],
                           "reject_prewhite": d["size_prewhite"],
                           "reject_fixed": d["size_fixed"]})
    crit = {}
    for m in METHODS:
        crit[m] = float(np.quantile(power_t[0.0][m], 0.95))
        for row in power_rows:
            row["reject_" + m + "_crit"] = float(np.mean(power_t[row["beta"]][m] > crit[m]))
    results["exp3_power"] = power_rows
    results["exp3_critical_values"] = crit

    # 实验四：误差新息与回归元新息相关时的伪内生性边界（HAC 不修内生性）
    corr_rows = []
    for c in [0.0, 0.3, 0.6]:
        d, _ = one_design(rng, N_BASE, N_REP_POWER, 0.8, beta=0.0, alpha_corr=c)
        corr_rows.append({"c": c, "size_auto": d["size_auto"],
                          "size_prewhite": d["size_prewhite"],
                          "mean_beta": float(np.mean(d["beta_hat"]))})
    results["exp4_endogeneity"] = corr_rows

    # 实验五：从 200 条独立路径里找一条“固定带宽显著、预白化不显著”的示例路径
    case_seed = None
    case = {}
    for k in range(200):
        r = np.random.default_rng(SEED + 1000 + k)
        d, _ = one_design(r, 240, 1, 0.9, beta=0.4)
        t_fixed = float(d["t_fixed"][0]); t_pre = float(d["t_prewhite"][0])
        if (t_fixed > 1.96 and 0.0 < t_pre < 1.96 and
                float(d["beta_hat"][0]) > 0.2):
            case_seed = SEED + 1000 + k
            case = {"path_offset": k, "n": 240, "true_beta": 0.4,
                    "beta_hat": float(d["beta_hat"][0]),
                    "t_iid": float(d["t_iid"][0]),
                    "t_fixed": t_fixed,
                    "t_auto": float(d["t_auto"][0]),
                    "t_prewhite": t_pre,
                    "bw_fixed": int(fixed_bw(240)),
                    "bw_auto": int(d["bw_auto"][0]),
                    "bw_prewhite": int(d["bw_prewhite"][0])}
            break
    assert case_seed is not None, "未找到分歧示例路径"
    results["exp5_case"] = case

    # ---------- 图 1：size 随误差持续性变化 ----------
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for meth, color, marker in [("iid", "#7f8c8d", "o"), ("fixed", "#e67e22", "s"),
                                ("auto", "#2471a3", "^"), ("prewhite", "#c0392b", "D")]:
        ax.plot(phi_grid, [r["size_" + meth] for r in size_rows], marker + "-",
                color=color, label=meth)
    ax.axhline(0.05, color="black", ls=":", lw=1)
    ax.set_xlabel("AR(1) error persistence phi_u")
    ax.set_ylabel("rejection rate at 5%")
    ax.set_title("Fixed bandwidth over-rejects at high persistence")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_size_vs_persistence.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 2：带宽均值随 n 变化 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ns = [r["n"] for r in scan_rows]
    ax.plot(ns, [r["fixed_bw"] for r in scan_rows], "o-", color="#e67e22", label="fixed 4(n/100)^(2/9)")
    ax.plot(ns, [r["bw_auto"] for r in scan_rows], "s-", color="#2471a3", label="Andrews auto")
    ax.plot(ns, [r["bw_prewhite"] for r in scan_rows], "^-", color="#c0392b", label="prewhite residual")
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("sample size n")
    ax.set_ylabel("mean Bartlett truncation lag")
    ax.set_title("Automatic bandwidth grows with persistence, prewhitened series needs fewer lags")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_bandwidth_vs_n.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 3：长跑方差估计比率 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(phi_grid, [r["true_lrv_ratio"] for r in size_rows], "k--", label="true LRV / var(z)")
    ax.plot(phi_grid, [r["lrv_ratio_auto"] for r in size_rows], "s-", color="#2471a3", label="raw auto")
    ax.plot(phi_grid, [r["lrv_ratio_prewhite"] for r in size_rows], "^-", color="#c0392b", label="prewhite")
    ax.set_xlabel("AR(1) error persistence phi_u")
    ax.set_ylabel("long-run variance ratio")
    ax.set_title("Prewhitening recovers the long-run variance at high persistence")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_lrv_ratio.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 4：功效与虚警 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    bs = [r["beta"] for r in power_rows]
    ax.plot(bs, [r["reject_auto"] for r in power_rows], "s-", color="#2471a3", label="auto")
    ax.plot(bs, [r["reject_prewhite"] for r in power_rows], "^-", color="#c0392b", label="prewhite")
    ax.plot(bs, [r["reject_fixed"] for r in power_rows], "o-", color="#e67e22", label="fixed")
    ax.plot(bs, [r["reject_auto_crit"] for r in power_rows], "s--", color="#2471a3",
            label="auto (size-corrected)")
    ax.plot(bs, [r["reject_prewhite_crit"] for r in power_rows], "^--", color="#c0392b",
            label="prewhite (size-corrected)")
    ax.axhline(0.05, color="black", ls=":", lw=1)
    ax.set_xlabel("true slope beta")
    ax.set_ylabel("rejection rate")
    ax.set_title("Power comparison: compare at beta=0 before reading the curves")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_power.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 5：示例路径的四种 t 值 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    names = ["iid", "fixed", "auto", "prewhite"]
    vals = [case["t_" + m] for m in names]
    cols = ["#7f8c8d", "#e67e22", "#2471a3", "#c0392b"]
    ax.bar(names, vals, color=cols)
    ax.axhline(1.96, color="black", ls="--", lw=1)
    ax.axhline(-1.96, color="black", ls="--", lw=1)
    ax.set_ylabel("t statistic")
    ax.set_title("One path: prewhitening changes the significance verdict")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_case_tstats.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(results, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
