# -*- coding: utf-8 -*-
"""波动率面静态无套利：蝶式凸性 + 日历单调性的违反检测与最近无套利投影。

自包含：numpy / scipy / matplotlib 即可运行。所有数字来自固定种子 20261211 的真实计算。
总方差 w(T,k)=sigma^2*T，k=ln(K/F)。r=q=0，故日历无套利=w 随 T 非减；
蝶式无套利=w 对 k 凸（Gatheral SVI 静态无套利条件），并以 BS 看涨价二阶差分交叉核对。
投影用 SLSQP 解二次规划：min ||w_hat-w||^2 s.t. 二阶差分>=0 且跨 T 差分>=0。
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
from scipy.stats import norm

SEED = 20261211
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "static-arbitrage-volatility-surface")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"

F = 1.0
TS = np.array([0.25, 0.50, 1.00])
KGRID = np.linspace(-0.35, 0.35, 21)
# 干净的 SVI 总方差参数：a/b/sigma 随 T 递增，天然满足日历单调
PARAMS = [
    (0.020, 0.100, -0.35, 0.00, 0.15),
    (0.045, 0.130, -0.30, 0.02, 0.18),
    (0.075, 0.160, -0.25, 0.03, 0.20),
]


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


def svi_w(k, a, b, rho, m, sig):
    z = k - m
    return a + b * (rho * z + np.sqrt(z * z + sig * sig))


def bs_call(k, w):
    """r=q=0、总方差 w 的 BS 看涨价（以 F 为单位）。"""
    w = np.maximum(w, 1e-12)
    sq = np.sqrt(w)
    d1 = -k / sq + 0.5 * sq
    d2 = d1 - sq
    return F * norm.cdf(d1) - F * np.exp(k) * norm.cdf(d2)


def violation_counts(W, tol=1e-10):
    """W: (nT,nK) 总方差网格。返回蝶式/日历违反数、最大违反幅度、二阶差分最小值。"""
    nT, nK = W.shape
    d2 = W[:, :-2] - 2 * W[:, 1:-1] + W[:, 2:]          # 蝶式：应 >=0
    dt = W[1:, :] - W[:-1, :]                            # 日历：应 >=0
    fly_n = int(np.sum(d2 < -tol))
    cal_n = int(np.sum(dt < -tol))
    fly_max = float(max(0.0, -d2.min())) if d2.size else 0.0
    cal_max = float(max(0.0, -dt.min())) if dt.size else 0.0
    return {"fly_n": fly_n, "cal_n": cal_n,
            "fly_max": fly_max, "cal_max": cal_max,
            "d2_min": float(d2.min()), "dt_min": float(dt.min())}


def build_constraints(nT, nK):
    """线性约束 A @ x >= 0：蝶式二阶差分 + 日历跨 T 差分。"""
    N = nT * nK
    rows = []
    def idx(i, j):
        return i * nK + j
    for i in range(nT):
        for j in range(nK - 2):
            r = np.zeros(N)
            r[idx(i, j)] = 1.0
            r[idx(i, j + 1)] = -2.0
            r[idx(i, j + 2)] = 1.0
            rows.append(r)
    for i in range(nT - 1):
        for j in range(nK):
            r = np.zeros(N)
            r[idx(i + 1, j)] = 1.0
            r[idx(i, j)] = -1.0
            rows.append(r)
    return np.array(rows)


def project_naf(W, with_call=False):
    """投影到最近的无套利总方差面（FM 距离）。

    with_call=False 只约束「w 对 k 凸 + 跨 T 单调」；True 再加 BS 看涨价二阶差分>=0
    （隐含密度非负），因为 w 凸只是蝶式无套利的必要条件而非充分条件。
    """
    nT, nK = W.shape
    A = build_constraints(nT, nK)
    w0 = W.ravel().copy()
    kg = np.broadcast_to(KGRID, (nT, nK))

    def fun(x):
        d = x - w0
        return 0.5 * float(d @ d)

    def jac(x):
        return x - w0

    cons = [{"type": "ineq", "fun": lambda x: A @ x, "jac": lambda x: A}]
    if with_call:
        def call_d2(x):
            X = x.reshape(nT, nK)
            C = bs_call(kg, X)
            return (C[:, :-2] - 2 * C[:, 1:-1] + C[:, 2:]).ravel()

        def call_d2_jac(x):
            X = x.reshape(nT, nK)
            sq = np.sqrt(np.maximum(X, 1e-12))
            d1 = -KGRID / sq + 0.5 * sq
            d2 = d1 - sq
            dc_dw = F * norm.pdf(d1) / (2 * sq)          # dC/dw
            J = np.zeros((nT * (nK - 2), nT * nK))
            for i in range(nT):
                for j in range(nK - 2):
                    row = i * (nK - 2) + j
                    J[row, i * nK + j] = dc_dw[i, j]
                    J[row, i * nK + j + 1] = -2 * dc_dw[i, j + 1]
                    J[row, i * nK + j + 2] = dc_dw[i, j + 2]
            return J

        cons.append({"type": "ineq", "fun": call_d2, "jac": call_d2_jac})

    res = minimize(fun, w0, jac=jac, constraints=cons, method="SLSQP",
                   options={"maxiter": 800, "ftol": 1e-11})
    return res.x.reshape(nT, nK), bool(res.success), int(res.nit)


def call_convex_violations(W, tol=1e-9):
    """BS 看涨价对 K 的二阶差分<0 即为精确蝶式套利。返回违反数。"""
    nT, nK = W.shape
    C = bs_call(np.broadcast_to(KGRID, (nT, nK)), W)
    d2c = C[:, :-2] - 2 * C[:, 1:-1] + C[:, 2:]
    return int(np.sum(d2c < -tol)), float(max(0.0, -d2c.min()))


def run_core(noise=0.010, seed=SEED):
    rng = np.random.default_rng(seed)
    W_clean = np.array([svi_w(KGRID, *p) for p in PARAMS])
    W_noisy = W_clean + noise * rng.standard_normal(W_clean.shape)
    W_noisy = np.maximum(W_noisy, 1e-4)
    W_hat, ok, nit = project_naf(W_noisy)
    W_full, ok2, nit2 = project_naf(W_noisy, with_call=True)
    return {
        "W_clean": W_clean, "W_noisy": W_noisy, "W_hat": W_hat, "W_full": W_full,
        "clean_v": violation_counts(W_clean),
        "noisy_v": violation_counts(W_noisy),
        "hat_v": violation_counts(W_hat),
        "full_v": violation_counts(W_full),
        "clean_call": call_convex_violations(W_clean),
        "noisy_call": call_convex_violations(W_noisy),
        "hat_call": call_convex_violations(W_hat),
        "full_call": call_convex_violations(W_full),
        "proj_rmse": float(np.sqrt(np.mean((W_hat - W_noisy) ** 2))),
        "proj_rel": float(np.linalg.norm(W_hat - W_noisy) / np.linalg.norm(W_noisy)),
        "full_rmse": float(np.sqrt(np.mean((W_full - W_noisy) ** 2))),
        "full_rel": float(np.linalg.norm(W_full - W_noisy) / np.linalg.norm(W_noisy)),
        "solver_ok": ok, "solver_nit": nit,
        "full_ok": ok2, "full_nit": nit2,
    }


def main():
    rng = np.random.default_rng(SEED)
    res = {}

    # ---- 实验 1：基准噪声下的违反与投影 ----
    core = run_core()
    res["exp1"] = {k: core[k] for k in ("clean_v", "noisy_v", "hat_v", "full_v",
                                        "clean_call", "noisy_call", "hat_call", "full_call",
                                        "proj_rmse", "proj_rel", "full_rmse", "full_rel",
                                        "solver_ok", "solver_nit", "full_ok", "full_nit")}
    W_clean, W_noisy, W_hat, W_full = (core["W_clean"], core["W_noisy"],
                                       core["W_hat"], core["W_full"])

    # ---- 实验 2：噪声强度扫描 ----
    rows2 = []
    for noise in [0.000, 0.003, 0.006, 0.010, 0.020, 0.035, 0.050]:
        c = run_core(noise=noise)
        vn, vh = c["noisy_v"], c["hat_v"]
        rows2.append({"noise": noise, "fly_n": vn["fly_n"], "cal_n": vn["cal_n"],
                      "fly_max": vn["fly_max"], "proj_rmse": c["proj_rmse"],
                      "hat_fly_n": vh["fly_n"], "hat_cal_n": vh["cal_n"],
                      "call_n": c["noisy_call"][0], "hat_call_n": c["hat_call"][0]})
    res["exp2_noise"] = rows2

    # ---- 实验 3：报价网格密度对违反检出率的影响（同一底层噪声） ----
    rows3 = []
    for nK in [9, 15, 21, 31, 41]:
        kg = np.linspace(-0.35, 0.35, nK)
        Wc = np.array([svi_w(kg, *p) for p in PARAMS])
        r = np.random.default_rng(SEED)
        Wn = np.maximum(Wc + 0.010 * r.standard_normal(Wc.shape), 1e-4)
        d2 = Wn[:, :-2] - 2 * Wn[:, 1:-1] + Wn[:, 2:]
        dt = Wn[1:, :] - Wn[:-1, :]
        rows3.append({"nK": nK, "fly_rate": float(np.mean(d2 < 0)),
                      "cal_rate": float(np.mean(dt < 0)),
                      "fly_max": float(max(0.0, -d2.min()))})
    res["exp3_grid"] = rows3

    # ---- 实验 4：蝶式套利的名义利润（注入违反后未修复直接交易） ----
    rows4 = []
    for noise in [0.003, 0.010, 0.020, 0.050]:
        c = run_core(noise=noise)
        Wn = c["W_noisy"]
        C = bs_call(np.broadcast_to(KGRID, Wn.shape), Wn)
        d2c = C[:, :-2] - 2 * C[:, 1:-1] + C[:, 2:]
        neg = np.sum(d2c < 0)
        worst = float(-d2c.min()) if d2c.size else 0.0
        Ch = bs_call(np.broadcast_to(KGRID, c["W_hat"].shape), c["W_hat"])
        d2h = Ch[:, :-2] - 2 * Ch[:, 1:-1] + Ch[:, 2:]
        rows4.append({"noise": noise, "neg_butterfly": int(neg),
                      "worst_arb": worst, "worst_arb_bp": worst * 10000,
                      "after_neg": int(np.sum(d2h < -1e-9)),
                      "after_worst": float(max(0.0, -d2h.min()))})
    res["exp4_arb"] = rows4

    # ---- 实验 5：投影是否改变平值总方差与期限结构 ----
    atm = np.argmin(np.abs(KGRID))
    rows5 = []
    for i, T in enumerate(TS):
        rows5.append({"T": float(T), "w_clean_atm": float(W_clean[i, atm]),
                      "w_noisy_atm": float(W_noisy[i, atm]),
                      "w_hat_atm": float(W_hat[i, atm]),
                      "atm_shift_bp": float((W_hat[i, atm] - W_noisy[i, atm]) * 10000)})
    res["exp5_atm"] = rows5

    # ---- 图 1：干净 SVI 面 ----
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, T in enumerate(TS):
        ax.plot(KGRID, W_clean[i], "o-", color=[BLUE, GREEN, PURPLE][i],
                label=f"T={T:.2f}")
    ax.set_xlabel("对数执行价 k=ln(K/F)")
    ax.set_ylabel("总方差 w=σ²T")
    ax.set_title("图1 干净的 SVI 总方差面（r=q=0，无蝶式/日历违反）")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_clean_surface.png"), dpi=140)
    plt.close(fig)

    # ---- 图 2：注入噪声后的违反点 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for i, T in enumerate(TS):
        axes[0].plot(KGRID, W_noisy[i], "o-", ms=4, color=[BLUE, GREEN, PURPLE][i],
                     label=f"T={T:.2f}（报价中价）")
        axes[0].plot(KGRID, W_clean[i], "--", color=[BLUE, GREEN, PURPLE][i], alpha=0.5)
    axes[0].set_xlabel("对数执行价 k")
    axes[0].set_ylabel("总方差 w")
    axes[0].set_title("图2a 注入 1% 报价噪声：中价与真值")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.2)
    d2n = W_noisy[:, :-2] - 2 * W_noisy[:, 1:-1] + W_noisy[:, 2:]
    axes[1].imshow(d2n, aspect="auto", cmap="RdYlGn", vmin=-0.01, vmax=0.01,
                   extent=[KGRID[1], KGRID[-2], len(TS) - 0.5, -0.5])
    axes[1].set_xlabel("对数执行价 k（蝶式中心）")
    axes[1].set_ylabel("到期序号")
    axes[1].set_title(f"图2b 蝶式二阶差分：{core['noisy_v']['fly_n']} 处为负（红=违反）")
    fig.colorbar(axes[1].images[0], ax=axes[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_violations.png"), dpi=140)
    plt.close(fig)

    # ---- 图 3：投影修复前后 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    i = len(TS) - 1
    axes[0].plot(KGRID, W_noisy[i], "o-", color=RED, label="报价中价（含违反）")
    axes[0].plot(KGRID, W_hat[i], "s-", color=GREEN, label="最近无套利投影")
    axes[0].plot(KGRID, W_clean[i], "--", color=BLUE, label="真值 SVI")
    axes[0].set_xlabel("对数执行价 k")
    axes[0].set_ylabel("总方差 w")
    axes[0].set_title(f"图3a T={TS[i]:.2f} 的投影修复")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.2)
    labels = ["w蝶式违反", "w日历违反", "BS蝶式套利"]
    before = [core["noisy_v"]["fly_n"], core["noisy_v"]["cal_n"], core["noisy_call"][0]]
    after = [core["hat_v"]["fly_n"], core["hat_v"]["cal_n"], core["hat_call"][0]]
    after_full = [core["full_v"]["fly_n"], core["full_v"]["cal_n"], core["full_call"][0]]
    x = np.arange(3)
    w = 0.26
    axes[1].bar(x - w, before, w, color=RED, label="报价中价")
    axes[1].bar(x, after, w, color=ORANGE, label="仅 w 凸+日历投影")
    axes[1].bar(x + w, after_full, w, color=GREEN, label="再加 BS 密度非负")
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("违反/套利点个数")
    axes[1].set_title("图3b w 凸归零后，BS 蝶式套利仍有残留")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_projection.png"), dpi=140)
    plt.close(fig)

    # ---- 图 4：噪声强度扫描 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ns = [r["noise"] for r in rows2]
    axes[0].plot(ns, [r["fly_n"] for r in rows2], "o-", color=RED, label="蝶式违反")
    axes[0].plot(ns, [r["cal_n"] for r in rows2], "s-", color=ORANGE, label="日历违反")
    axes[0].plot(ns, [r["call_n"] for r in rows2], "^--", color=PURPLE, label="BS蝶式套利")
    axes[0].set_xlabel("报价噪声 σ_noise")
    axes[0].set_ylabel("违反点个数")
    axes[0].set_title("图4a 噪声越大，违反越多")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.2)
    axes[1].plot(ns, [r["proj_rmse"] for r in rows2], "o-", color=BLUE)
    axes[1].set_xlabel("报价噪声 σ_noise")
    axes[1].set_ylabel("投影改动 RMSE（总方差单位）")
    axes[1].set_title("图4b 修复代价随噪声近似线性")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_noise_scan.png"), dpi=140)
    plt.close(fig)

    # ---- 图 5：蝶式套利名义利润与网格密度 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ns4 = [r["noise"] for r in rows4]
    axes[0].bar([str(n) for n in ns4], [r["worst_arb_bp"] for r in rows4], color=RED)
    axes[0].set_xlabel("报价噪声 σ_noise")
    axes[0].set_ylabel("最坏蝶式负价（×1e-4，F=1）")
    axes[0].set_title("图5a 未修复时可直接套取的负蝶式价")
    axes[0].grid(alpha=0.2, axis="y")
    axes[1].plot([r["nK"] for r in rows3], [r["fly_rate"] for r in rows3],
                 "o-", color=BLUE, label="蝶式违反比例")
    axes[1].plot([r["nK"] for r in rows3], [r["cal_rate"] for r in rows3],
                 "s-", color=ORANGE, label="日历违反比例")
    axes[1].set_xlabel("每条期限的执行价网格点数")
    axes[1].set_ylabel("违反点对占比")
    axes[1].set_title("图5b 网格越密，检出违反越多")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_arb_and_grid.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
