---
title: "把有套利的波动率中价投影到无套利面，蝶式违反从 29 处归零——但 BS 看涨价里还藏着 13 处负蝶式：w 凸只是必要条件"
description: "固定种子 20261211 的三期限 SVI 总方差网格：注入 1% 报价噪声后，w 对 k 的蝶式二阶差分有 29 处为负、最坏 -0.062；解二次规划把 w 投影到凸且跨期单调的面，29 处全归零、改动 RMSE 0.00836。可 BS 看涨价对 k 的二阶差分仍有 13 处为负——w 凸挡不住负隐含密度。再加密度非负约束重新投影，13 处归零，改动只多 3.3%。附完整可运行代码与五张真实计算图。"
publishDate: '2026-12-11T04:10:00Z'
tags:
  - 量化
  - 期权
  - 隐含波动率
  - 无套利
  - Python
language: zh
difficulty: advanced
---

## 一、结论先行：修好了表面的凸性，底下还在套利

期权交易台上最常见的一类事故，是拿 Broker 的隐含波动率中价直接喂给定价或对冲模型。这些中价是从零散报价插值出来的，逐点看都对，合在一起却可能违反静态无套利：同一到期上蝶式价差是负的，或者不同到期的总方差倒挂。拿这种面去计价，等于凭空送钱。

本文用一个真值已知的 SVI 面做受控实验，把「检测违反—投影修复—再检测」整条链路的账算清楚。五个结论都来自固定种子 20261211 的真实计算，不是示意：

- **噪声很便宜地制造违反**：给三期限总方差网格注入 σ=0.01 的高斯报价噪声，$w$ 对 $k$ 的蝶式二阶差分有 29 处为负，最坏值 −0.06196；跨期限单调性这次没被破坏（0 处），因为干净面的期限间隔 0.033 远大于噪声。
- **二次规划能把 $w$ 层违反全修掉**：把 $w$ 投影到「对 $k$ 凸且跨 $T$ 非减」的最近点，29 处蝶式违反归零，改动 RMSE 0.00836、相对改动 9.13%。
- **但 $w$ 凸不是免套利证书**：同一个投影面上，BS 看涨价对 $k$ 的二阶差分仍有 13 处为负——隐含密度为负，蝶式套利还在。$w$ 凸只是必要条件，不是充分条件。
- **补上密度约束才真正干净**：再加「看涨价二阶差分≥0」重新投影，13 处归零，改动 RMSE 只从 0.00836 涨到 0.00864（多 3.3%）。这点额外代价，换的是真正的无套利。
- **最坏情形的套利幅度随噪声线性放大**：σ=0.003 时最坏负蝶式价 90.4 个基点（以 F=1 计），σ=0.05 时涨到 1427.8 个基点。

先划边界：这里做的是**静态**无套利——同一时刻横截面上的蝶式与日历约束。它不涉及随时间的动态对冲、随机波动率模型一致性或跳跃风险。满足静态无套利是定价面能被接受的最低门槛，不是它能准确预测未来波动的证明。

## 二、方法：两种凸性，别混为一谈

设总方差 $w(T,k)=\sigma^2 T$，$k=\ln(K/F)$，无股息无利率（$r=q=0$）时。静态无套利有两组常用条件：

蝶式条件要求看涨价对执行价凸，等价于风险中性密度非负：$\partial_{kk}C(K)\ge 0$。日历条件要求同一 $k$ 上总方差随 $T$ 非减：$\partial_T w\ge 0$。

一个广泛流传的简化是把蝶式条件写成「$w$ 对 $k$ 凸」——离散化就是 $w_{j-1}-2w_j+w_{j+1}\ge 0$。这个条件好用（线性、好投影），但它是**必要非充分**的：看涨价是 $w$ 的非线性函数，$w$ 的二阶差分非负并不能推出 $C$ 的二阶差分非负，尤其在高负偏的尾部。本文的干净 SVI 面就是活证据——它满足 $w$ 凸（0 处违反），却有 10 处 BS 蝶式套利。

投影写成二次规划：求离报价中价最近的 $w^*$，$\min\|w-w_{\text{mid}}\|^2$，约束是 $w$ 的二阶差分≥0、跨期限差分≥0，以及可选的看涨价二阶差分≥0。最后一条对 $w$ 是非线性的，用 SLSQP 加解析雅可比求解。下图展示完整实现：

```python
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
```

## 三、干净面自己就不干净：SVI 参数的隐藏门槛

第一张图是三条期限的干净 SVI 总方差曲线，肉眼看光滑、单调、凸，$w$ 层的蝶式与日历违反都是 0。可一旦用 BS 公式把它转成看涨价，对 $k$ 取二阶差分，10 个点已经是负的，最坏幅度 4.7 个基点。

这不是噪声，是参数选择的结果。SVI 参数 $a,b,\rho,m,\sigma$ 要满足一组不等式（Gatheral–Jacquier 条件）才能保证隐含密度非负；随便取一组「看起来合理」的参数，密度在远离平值的尾部很容易翻负。这提醒一件事：拿到任何波动率面，先分别在 $w$ 层和 $C$ 层各查一遍蝶式，只查一层会漏。

![1](/images/static-arbitrage-volatility-surface/fig1_clean_surface.png)

## 四、报价噪声与两类违反的差别待遇

注入 σ=0.01 噪声后，29 处蝶式违反冒出来，最坏 −0.06196；日历违反却是 0。这个不对称不是偶然：干净面的相邻期限总方差间隔平均 0.033，而噪声标准差只有 0.01，三 sigma 也打不穿这个间隔。把噪声加到 σ=0.02 才出现 3 处日历违反，σ=0.05 时涨到 14 处。

换句话说，**蝶式违反对噪声远比日历违反敏感**——同一到期上相邻执行价的 $w$ 间隔通常只有千分之几，噪声轻易就能把凸性打凹；跨期限的间隔则大一个量级。做实时报价清洗时，蝶式检查应该比日历检查更频繁、阈值更严。

![2](/images/static-arbitrage-volatility-surface/fig2_violations.png)

## 五、投影修复：修好了 A，B 还在

把报价中价投影到「$w$ 凸 + 日历单调」的面，29 处蝶式违反干净归零，改动 RMSE 0.00836。这是最朴素的一层修复。可第三张图的柱状图揭示真相：BS 蝶式套利从 27 处只降到 13 处，没有归零。$w$ 层的凸性修好了，密度层的一半问题还在。

这不是投影精度不够——求解器正常收敛（2 次迭代）。是约束本身就少了一条。$w$ 凸保证不了看涨价凸，尤其在负偏尾部。只有把「看涨价二阶差分≥0」这条非线性约束也加进二次规划（同样收敛，4 次迭代），13 处才真正归零。此时改动 RMSE 0.00864，比只修 $w$ 层多 3.3%——为了这点额外代价，换来的是定价面真正可用。

![3](/images/static-arbitrage-volatility-surface/fig3_projection.png)

## 六、代价扫描：噪声越大，修复越贵、套利越肥

第四、五张图把代价和风险的量纲摊开。噪声从 0 扫到 0.05，违反点数从 0 迅速爬到 29（蝶式）和 14（日历），投影改动 RMSE 从 0 近似线性涨到 0.0416。修复成本与噪声同阶，这是最小二乘投影的预期行为。

更值得盯的是套利幅度：σ=0.003 时最坏负蝶式价 90.4 个基点，σ=0.01 时 357.4 个基点，σ=0.05 时 1427.8 个基点。这些是真金白银——如果有人按这份中价挂单，一个蝶式组合就能锁定价差。网格密度实验还显示，违反点的比例在 9 到 41 个执行价网格下都稳定在 0.48–0.51 附近，说明这不是插值网格造成的假象，是报价噪声的固有产物。

![4](/images/static-arbitrage-volatility-surface/fig4_noise_scan.png)

![5](/images/static-arbitrage-volatility-surface/fig5_arb_and_grid.png)

## 七、落地清单与边界

把这套流程用到实盘报价清洗，四条建议：

1. **两层都查**——$w$ 凸和看涨价凸各查一遍，只查前者会漏掉负密度（本文漏 13 处）。
2. **蝶式优先**——同期限凸性对噪声最敏感，检查频率和阈值都要比日历严格。
3. **直接上四约束投影**——多花 3.3% 的改动代价，一次修到真正无套利；只修 $w$ 层是假干净。
4. **盯住幅度不只是数量**——违反点个位数时，最坏负蝶式价可能已经上百个基点。

边界要讲清楚：静态无套利不保证动态对冲可行，也不保证模型对未来波动的预测准确。SLSQP 在高维网格（每条期限上百个点）上可能收敛慢，实盘更稳的做法是用混合整数规划或专门的凸优化库。另外，本文假设 $r=q=0$，真实品种的远期和贴现会改变日历条件的写法，但蝶式与密度的两层检查逻辑不变。

## 八、小结

波动率面清洗有个反直觉的陷阱：把 $w$ 投影到凸面，看起来把蝶式违反全修好了，看涨价里却还留着 13 处负密度。凸性分层——$w$ 凸是必要非充分条件，看涨价凸（密度非负）才是蝶式无套利的充分条件。把这两层分开查、一次投影都满足，代价只多 3.3%，换来的是一份真正能拿去定价的面。
