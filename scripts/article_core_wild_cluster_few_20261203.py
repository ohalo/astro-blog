# -*- coding: utf-8 -*-
"""少量聚类下的聚类稳健 t 检验与 wild cluster bootstrap：共同随机数 Monte Carlo。
自包含：聚类相关误差面板、四种推断口径、5 张真实计算图与 results.json。
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20261203
RHO = 0.5
B_BOOT = 199
N_REP_SIZE = 1200
N_REP_POWER = 800
M_CLUSTER = 20
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "wild-cluster-bootstrap-few-clusters")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def panel(rng, nrep, G, m, beta, rho):
    """一个面板设计：x 固定为同一批标准正态，误差含聚类随机效应。"""
    n = G * m
    # 回归元含簇级成分与个体成分：x_gi = z_g + eta_gi，ICC_x 约 0.5
    z = rng.standard_normal(G)
    x = z[:, None] + rng.standard_normal((G, m))
    x -= x.mean()
    sxx_g = np.sum(x * x, axis=1)
    sxx = float(np.sum(sxx_g))
    xsum_g = np.sum(x, axis=1)
    exact_ratio = float(np.sqrt(1.0 + rho * (np.sum(xsum_g ** 2) / sxx - 1.0)))
    alpha = rng.standard_normal((nrep, G))
    eps = rng.standard_normal((nrep, G, m))
    u = np.sqrt(rho) * alpha[:, :, None] + np.sqrt(1.0 - rho) * eps
    y = beta * x[None, :, :] + u
    yc = y - y.mean(axis=(1, 2), keepdims=True)
    bhat = np.sum(x[None, :, :] * yc, axis=(1, 2)) / sxx
    uhat = yc - bhat[:, None, None] * x[None, :, :]
    score = np.sum(x[None, :, :] * uhat, axis=2)
    meat = np.sum(score * score, axis=1)
    rss = np.sum(uhat * uhat, axis=(1, 2))
    se_iid = np.sqrt(rss / (n - 2.0) / sxx)
    corr = G / (G - 1.0) * (n - 1.0) / (n - 2.0)
    se_naive = np.sqrt(meat / (sxx * sxx))
    se_crve = np.sqrt(corr * meat / (sxx * sxx))
    # wild cluster bootstrap：零假设下的受限残差 yc，按整簇翻转 Rademacher 权重
    s0 = np.sum(x[None, :, :] * yc, axis=2)
    v = rng.choice(np.array([-1.0, 1.0]), size=(nrep, B_BOOT, G))
    vs0 = np.einsum("rbg,rg->rb", v, s0)
    vsxx = np.einsum("rbg,g->rb", v, sxx_g)
    bstar = vs0 / sxx
    score_star = v * s0[:, None, :] - bstar[:, :, None] * sxx_g[None, None, :]
    meat_star = np.sum(score_star * score_star, axis=2)
    tstar = bstar / np.sqrt(corr * meat_star / (sxx * sxx))
    t_obs = bhat / se_crve
    cnt = np.sum(np.abs(tstar) >= np.abs(t_obs)[:, None], axis=1)
    p_boot = (1.0 + cnt) / (B_BOOT + 1.0)
    return {
        "G": G, "m": m, "n": n, "beta": beta, "rho": rho,
        "bhat": bhat, "t_iid": bhat / se_iid, "t_naive": bhat / se_naive,
        "t_crve": t_obs, "tstar": tstar, "p_boot": p_boot,
        "se_iid": se_iid, "se_crve": se_crve,
        "size_iid": float(np.mean(np.abs(bhat / se_iid) > 1.96)),
        "size_naive": float(np.mean(np.abs(bhat / se_naive) > 1.96)),
        "size_crve": float(np.mean(np.abs(t_obs) > 1.96)),
        "size_wcb": float(np.mean(p_boot <= 0.05)),
        "reject_crve": float(np.mean(np.abs(t_obs) > 1.96)),
        "reject_wcb": float(np.mean(p_boot <= 0.05)),
        "se_ratio": float(np.mean(se_crve / se_iid)),
        "exact_ratio": exact_ratio,
        "icc_x": 0.5,
    }


def main():
    rng = np.random.default_rng(SEED)
    results = {"seed": SEED, "rho": RHO, "b_boot": B_BOOT,
               "n_rep_size": N_REP_SIZE, "n_rep_power": N_REP_POWER,
               "m_cluster": M_CLUSTER}

    # 实验一：聚类个数扫描（每簇 20 个观测）
    g_grid = [4, 6, 10, 20, 40]
    rows = []
    for G in g_grid:
        d = panel(rng, N_REP_SIZE, G, M_CLUSTER, 0.0, RHO)
        rows.append({"G": G, "n": G * M_CLUSTER,
                     "size_iid": d["size_iid"], "size_naive": d["size_naive"],
                     "size_crve": d["size_crve"], "size_wcb": d["size_wcb"],
                     "se_ratio": d["se_ratio"]})
    results["exp1_g_scan"] = rows

    # 实验二：备择下的功效，beta=0.25
    power_rows = []
    for G in [6, 10, 20]:
        d0 = panel(rng, N_REP_POWER, G, M_CLUSTER, 0.0, RHO)
        d = panel(rng, N_REP_POWER, G, M_CLUSTER, 0.25, RHO)
        crit = float(np.quantile(np.abs(d0["t_crve"]), 0.95))
        power_rows.append({"G": G, "beta": 0.25,
                           "reject_crve": d["reject_crve"],
                           "reject_wcb": d["reject_wcb"],
                           "crve_crit_5pct": crit,
                           "reject_crve_sizecorr": float(np.mean(np.abs(d["t_crve"]) > crit)),
                           "size_wcb_null": d0["size_wcb"],
                           "mean_bhat": float(np.mean(d["bhat"]))})
    results["exp2_power"] = power_rows

    # 实验三：聚类内相关强度扫描，G=10
    rho_rows = []
    for rho in [0.0, 0.3, 0.6, 0.9]:
        d = panel(rng, N_REP_SIZE, 10, M_CLUSTER, 0.0, rho)
        rho_rows.append({"rho": rho,
                         "approx_se_ratio": float(np.sqrt(1.0 + (M_CLUSTER * 0.5 - 1) * rho)),
                         "exact_ratio": d["exact_ratio"],
                         "se_ratio": d["se_ratio"],
                         "size_iid": d["size_iid"],
                         "size_crve": d["size_crve"],
                         "size_wcb": d["size_wcb"]})
    results["exp3_rho_scan"] = rho_rows

    # 实验四：固定总样本 400，只改聚类个数与簇大小
    fixed_rows = []
    for G in [5, 10, 20, 40, 80]:
        m = 400 // G
        d = panel(rng, N_REP_SIZE, G, m, 0.0, RHO)
        fixed_rows.append({"G": G, "m": m, "n": G * m,
                           "approx_se_ratio": float(np.sqrt(1.0 + (m * 0.5 - 1) * RHO)),
                           "exact_ratio": d["exact_ratio"],
                           "se_ratio": d["se_ratio"],
                           "size_crve": d["size_crve"], "size_wcb": d["size_wcb"]})
    results["exp4_fixed_n"] = fixed_rows

    # 实验五：找一条 CRVE 显著而 wild bootstrap 不显著的示例面板
    case = None
    for k in range(300):
        r = np.random.default_rng(SEED + 7000 + k)
        d = panel(r, 1, 6, M_CLUSTER, 0.0, RHO)
        tc = float(d["t_crve"][0]); pb = float(d["p_boot"][0])
        if tc > 1.96 and pb > 0.055:
            case = {"offset": k, "G": 6, "m": M_CLUSTER, "true_beta": 0.0,
                    "beta_hat": float(d["bhat"][0]),
                    "t_iid": float(d["t_iid"][0]),
                    "t_crve": tc, "p_boot": pb,
                    "se_ratio": float(d["se_crve"][0] / d["se_iid"][0])}
            break
    assert case is not None, "未找到分歧示例"
    results["exp5_case"] = case

    # ---------- 图 1：聚类个数与虚警率 ----------
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for key, color, marker, label in [
        ("size_iid", "#7f8c8d", "o", "iid OLS t"),
        ("size_naive", "#e67e22", "s", "CRVE without small-G correction"),
        ("size_crve", "#2471a3", "^", "CRVE with small-G correction"),
        ("size_wcb", "#c0392b", "D", "wild cluster bootstrap"),
    ]:
        ax.plot(g_grid, [r[key] for r in rows], marker + "-", color=color, label=label)
    ax.axhline(0.05, color="black", ls=":", lw=1)
    ax.set_xlabel("number of clusters G (m=20 each)")
    ax.set_ylabel("rejection rate at 5%")
    ax.set_title("With few clusters, corrected CRVE still over-rejects; WCB is closer to 5%")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_size_vs_clusters.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 2：标准误放大倍数 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot([r["rho"] for r in rho_rows], [r["approx_se_ratio"] for r in rho_rows],
            "k--", label="sqrt(1+rho(m*ICC_x-1))")
    ax.plot([r["rho"] for r in rho_rows], [r["exact_ratio"] for r in rho_rows],
            "s--", color="#e67e22", label="conditional exact ratio")
    ax.plot([r["rho"] for r in rho_rows], [r["se_ratio"] for r in rho_rows],
            "o-", color="#2471a3", label="mean CRVE / iid SE")
    ax.set_xlabel("intra-cluster correlation rho")
    ax.set_ylabel("standard error inflation")
    ax.set_title("Slope SE inflation grows with cluster correlation of the regressor")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_se_inflation.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 3：功效 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    gs = [r["G"] for r in power_rows]
    ax.plot(gs, [r["reject_crve"] for r in power_rows], "^--", color="#2471a3", label="CRVE")
    ax.plot(gs, [r["reject_wcb"] for r in power_rows], "D-", color="#c0392b", label="WCB")
    ax.axhline(0.05, color="black", ls=":", lw=1)
    ax.set_xlabel("number of clusters G")
    ax.set_ylabel("rejection rate at beta=0.25")
    ax.set_title("At beta=0.25, power is read together with the size row at beta=0")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_power.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 4：固定总样本 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    gf = [r["G"] for r in fixed_rows]
    ax.plot(gf, [r["size_crve"] for r in fixed_rows], "^--", color="#2471a3", label="CRVE")
    ax.plot(gf, [r["size_wcb"] for r in fixed_rows], "D-", color="#c0392b", label="WCB")
    ax.plot(gf, [r["se_ratio"] for r in fixed_rows], "o-", color="#7f8c8d",
            label="SE inflation (right axis)")
    ax.axhline(0.05, color="black", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xticks(gf)
    ax.set_xticklabels([str(g) for g in gf])
    ax.set_xlabel("number of clusters G at fixed n=400")
    ax.set_ylabel("rejection rate")
    ax.legend(fontsize=8)
    ax.set_title("At fixed n=400, more clusters reduce size distortion even as m shrinks")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_fixed_n.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 5：示例面板 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    vals = [case["t_iid"], case["t_crve"], 1.96]
    ax.bar(["iid t", "CRVE t", "5% threshold"], vals,
           color=["#7f8c8d", "#2471a3", "#c0392b"])
    ax.set_ylabel("t statistic")
    ax.set_title("One panel with G=6: CRVE t clears 1.96 but WCB p=%.3f" % case["p_boot"])
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_case.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
