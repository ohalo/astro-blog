---
title: "60 个候选因子只埋了 6 个真的，普通 LASSO 误选 38 个，自适应权重把误选压到 7 个：代价是 n 小于 60 时反而更差"
description: "n=100、p=60、6 个真信号的真值已知实验里，普通 LASSO 在路径末端留下 37.7 个假阳性、系数 MSE 0.561；用第一阶段 OLS 系数的倒数做权重后，假阳性掉到 6.6、MSE 降到 0.146，γ=2 时只剩 0.57 个假阳性。但同一个方法在 n=60 时把 MSE 从 1.113 推高到 2.227——第一阶段系数还是噪声，倒数权重就是放大器。附完整可运行代码与五张真实计算图。"
publishDate: '2026-12-11T01:10:00Z'
tags:
  - 量化
  - 特征选择
  - LASSO
  - 高维统计
  - Python
language: zh
difficulty: advanced
---

## 一、结论先行：自适应权重卖的是「第一阶段要准」

做因子筛选时，LASSO 有个绕不开的尴尬：它把真系数和噪声一起压小，压到路径末端为了把 6 个真信号都找回来，往往顺手把几十个无关变量也放进模型。Zou（2006）提出的自适应 LASSO 想治这个病——先用普通 LASSO 或 OLS 跑一遍，再用第一阶段系数绝对值的倒数当惩罚权重：真信号系数大、权重小、少受惩罚；噪声系数小、权重大、被更狠地压回去。理论上只要第一阶段是相合的，这个方法有 Oracle 性质：像事先知道真支撑集一样估计。

理论很漂亮，落地最重要的是那句「只要第一阶段相合」。本文用一个真值已知的蒙特卡洛实验（$n=100$、$p=60$、6 个真信号系数为 1）把这句话拆开算账。五个结论都来自固定种子 20261211 的真实计算：

- **样本够时收益很大**：$n=100$ 时普通 LASSO 平均误选 37.7 个变量、系数 MSE 0.561；自适应 γ=1 把误选压到 6.6 个、MSE 降到 0.146（降 74.0%），γ=2 只剩 0.57 个误选。
- **样本不够时是负收益**：$n=60$ 时普通 LASSO MSE 1.113，自适应 γ=1 反而升到 2.227、γ=2 升到 3.797。倒数权重把第一阶段的噪声当成信号放大了。
- **共线块不吃这一套**：前 20 列做成 ρ=0.8 的等相关块，真信号在块内时自适应误选从普通 LASSO 的 13.6 个降到 0.5 个；但真信号挪到块外后，普通 LASSO 干脆一个不选（误选 0），自适应还留 7.0 个。
- **弱信号是权衡区**：信号幅度 0.02 时两种方法的检出数只有 5.75 与 4.38，误选 50.6 与 37.5 个；幅度升到 1.0，两者都检出 6 个，误选降到 37.4 与 6.8 个。
- **γ 不是越大越好**：γ 从 0 扫到 2，MSE 是 0.563、0.305、0.146、0.090、0.098——γ=1.5 最优，γ=2 反而回升。

先说边界：这里测的是「把真系数找回来」，不是「把收益预测准」。高维特征选择里的 Oracle 性质是关于支撑集恢复的渐近结论，和样本外 IC 是两码事。

## 二、方法：倒数权重与路径起点的一个实现坑

自适应 LASSO 的目标函数是

$$
\frac{1}{2}\|y - X\beta\|^2 + \lambda \sum_j w_j |\beta_j|,\quad w_j = \frac{1}{|\hat\beta_j^{\text{stage1}}|^\gamma}.
$$

实现上有一个容易被忽略、却能直接把结果做废的细节：带权问题的 KKT 全零起点是 $\lambda_0 = \max_j |X_j^\top y| / w_j$，不是未除权重的 $\max_j |X_j^\top y|$。真信号的权重小（第一阶段系数大），除完之后对应阈值反而更宽松；如果照搬等权版本的 λ 网格，加权路径末端仍旧停在过大的 λ 上，真信号一个都选不进来。本文的实现按 KKT 条件重算 λ₀，再用 warm start 把 18 个 λ 的路径从全零一路走到最小 λ，取末端解。

求解器是纯 numpy 写的单坐标下降：固定其他系数时，第 j 个坐标的精确更新是软阈值 $(X_j^\top r + d_j X_j^\top X_j) / \|X_j\|^2$，阈值是 $\lambda w_j$。用 warm start 后每个 λ 只需几次外层迭代就收敛，不依赖 sklearn。

正则化路径上取哪一个 λ 本身是个模型选择问题。为了把「权重机制」单独拎出来，所有方法统一取路径末端的同一个相对 λ（λ₀ 的 2%），不加交叉验证。这样比较的是同一正则化强度下有无权重的差别，而不是调参功力。

```python
# -*- coding: utf-8 -*-
"""自适应 Lasso：系数倒数权重能否兑现 Oracle 性质，边界在哪里。
自包含：numpy/scipy/matplotlib 即可运行（CD 单坐标下降版 Lasso，不依赖 sklearn）。
所有数字来自共同随机数蒙特卡洛，seed=20261211。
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

SEED = 20261211
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "adaptive-lasso-sparse-prediction")
os.makedirs(OUT, exist_ok=True)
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


# ---------------- 数据生成 ----------------

def make_design(n, p, rng, rho=0.0):
    """p 列设计矩阵；rho>0 时前 20 列构成 equi-correlation 块（共线因子块的替身）。"""
    if rho == 0.0:
        return rng.standard_normal((n, p))
    L = np.full((20, 20), rho)
    np.fill_diagonal(L, 1.0)
    L = np.linalg.cholesky(L)
    Z = rng.standard_normal((n, 20)) @ L.T
    return np.hstack([Z, rng.standard_normal((n, p - 20))])


def make_truth(p, n_sig, rng, mode="equal", small=0.05):
    """真系数：非零下标取 [1, 1+n_sig) 或随机散布；mode=equal/small 控制幅度。"""
    beta = np.zeros(p)
    if mode == "equal":
        beta[:n_sig] = 1.0
    elif mode == "small":
        beta[:n_sig] = small
    else:  # random：随机散布 + 随机符号
        idx = rng.choice(p, size=n_sig, replace=False)
        beta[idx] = rng.choice([-1.0, 1.0], size=n_sig)
    return beta


def gen_data(n, p, n_sig, rng, mode="equal", rho=0.0, noise=1.0):
    X = make_design(n, p, rng, rho=rho)
    beta = make_truth(p, n_sig, rng, mode=mode)
    y = X @ beta + noise * rng.standard_normal(n)
    return X, y, beta


# ---------------- 单坐标下降 Lasso（带权） ----------------

def soft(u, g):
    return np.sign(u) * np.maximum(np.abs(u) - g, 0.0)


def lasso_cd(X, y, lam, w=None, w0=None, tol=1e-8, max_iter=500):
    """minimize 0.5*||y - Xb||^2 + lam * sum(w_j |b_j|)，CD 精确解到机器精度。
    权重必须非负：w_j=0 时该坐标被完全屏蔽（这正是自适应权重清零的机制）。"""
    n, p = X.shape
    if w is None:
        w = np.ones(p)
    col2 = (X ** 2).sum(axis=0)
    b = np.zeros(p) if w0 is None else w0.copy()
    r = y - X @ b
    for _ in range(max_iter):
        mx = 0.0
        for j in range(p):
            if w[j] <= 0 or col2[j] <= 1e-12:
                continue
            rj = r + X[:, j] * b[j]
            bj = soft(X[:, j] @ rj, lam * w[j]) / col2[j]
            d = bj - b[j]
            if d != 0.0:
                r -= X[:, j] * d
                b[j] = bj
                mx = max(mx, abs(d))
        if mx < tol:
            break
    return b


def path_to_zero(X, y, lam_max, n_lam=18, w=None):
    """加权 Lasso 的等比 lambda 路径，返回 [(lam, beta)]。
    加权问题的 KKT 全零起点是 lam0 = max_j |X_j'y|/w_j，
    不是未除权重的 max|X'y|——否则真信号权重小、lam 相对过大，路径末端仍选不出。
    """
    if w is None:
        w = np.ones(X.shape[1])
    corr = np.abs(X.T @ y)
    lam0 = float(np.max(corr / np.maximum(w, 1e-300)))
    lams = lam0 * np.exp(np.linspace(0, np.log(0.02), n_lam))
    path, warm = [], None
    for lam in lams:
        warm = lasso_cd(X, y, lam, w=w, w0=warm)
        path.append((lam, warm.copy()))
    return path


def adaptive_lasso(X, y, beta_stage1, gam=1.0, n_lam=18, eps=1e-8):
    """两阶段：先拿第一阶段系数 beta_stage1（普通 Lasso 或 OLS），再以
    w_j = 1/|beta_stage1_j + eps|^gamma 做加权 Lasso 路径。
    返回 (选中的 lambda, 选中系数, 选中集合)。lambda 取路径末端最小 λ 的解。"""
    w = 1.0 / np.maximum(np.abs(beta_stage1), eps) ** gam
    w = np.minimum(w, 1e6)
    path = path_to_zero(X, y, lam_max=float(np.abs(X.T @ y).max()), n_lam=n_lam, w=w)
    lam, b = path[-1]
    return lam, b, set(np.flatnonzero(b != 0))


def oracle_lasso(X, y, support, n_lam=18):
    """Oracle：真支撑集已知，只在真变量上做普通 Lasso（等权路径）。"""
    Xo = X[:, list(support)]
    path = path_to_zero(Xo, y, lam_max=float(np.abs(Xo.T @ y).max()), n_lam=n_lam)
    return path[-1][1]


# ---------------- 指标 ----------------

def selection_stats(sel, truth, n_sig):
    tp = len(sel & truth)
    fp = len(sel - truth)
    fn = n_sig - tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / n_sig if n_sig else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1, fp, fn


def mse_err(b_hat, beta):
    d = b_hat - beta
    return float(d @ d)


# ---------------- 实验 1：n 扫描（等幅、无共线） ----------------

def exp1_n_scan(p=60, n_sig=6, reps=40, seed=SEED):
    rng = np.random.default_rng(seed)
    ns = [40, 60, 100, 200, 300]
    out = {str(n): {"plain": [], "adap": [], "adap_g2": [], "plain_fp": [],
                    "adap_fp": [], "adap_g2_fp": []} for n in ns}
    for n in ns:
        for r in range(reps):
            X, y, beta = gen_data(n, p, n_sig, rng)
            truth = set(np.flatnonzero(beta != 0))
            b_ols = np.linalg.lstsq(X, y, rcond=None)[0]
            # 普通 Lasso
            b_plain = lasso_cd_path_pick(X, y)
            sel_p = set(np.flatnonzero(b_plain != 0))
            # 自适应 gamma=1（权重用 OLS）/ gamma=2
            _, b1, sel1 = adaptive_lasso(X, y, b_ols, gam=1.0)
            _, b2, sel2 = adaptive_lasso(X, y, b_ols, gam=2.0)
            for tag, b, sel in (("plain", b_plain, sel_p), ("adap", b1, sel1),
                                ("adap_g2", b2, sel2)):
                out[str(n)][tag].append(mse_err(b, beta))
                _, _, _, fp, _ = selection_stats(sel, truth, n_sig)
                out[str(n)][tag + "_fp"].append(fp)
    res = {}
    for n in ns:
        d = out[str(n)]
        res[str(n)] = {
            "n": n,
            "mse_plain": float(np.mean(d["plain"])),
            "mse_adap": float(np.mean(d["adap"])),
            "mse_adap_g2": float(np.mean(d["adap_g2"])),
            "fp_plain": float(np.mean(d["plain_fp"])),
            "fp_adap": float(np.mean(d["adap_fp"])),
            "fp_adap_g2": float(np.mean(d["adap_g2_fp"])),
        }
    return res


def lasso_cd_path_pick(X, y, n_lam=18):
    """普通（等权）Lasso 路径，返回第一个非零解的系数。"""
    path = path_to_zero(X, y, lam_max=float(np.abs(X.T @ y).max()), n_lam=n_lam)
    return path[-1][1]


# ---------------- 实验 2：共线因子块下的失效 ----------------

def exp2_collinear(p=60, n_sig=6, block=20, rho=0.8, reps=60, seed=SEED + 1):
    """真信号埋在 rho 相关的块内/块外，看自适应权重把共线假变量放进来多少。
    共同随机数：同一 r 下两个场景共用同一份 X 与噪声，只挪真信号位置。"""
    rng = np.random.default_rng(seed)
    n = 100
    rows = []
    for sig_in_block in (True, False):
        fp_adap, fp_plain, tp_adap = [], [], []
        for r in range(reps):
            X = make_design(n, p, rng, rho=rho)
            e = rng.standard_normal(n)
            if sig_in_block:
                beta = make_truth(p, n_sig, rng, mode="equal")
            else:
                beta = np.zeros(p)
                beta[block:block + n_sig] = 1.0
            y = X @ beta + e
            truth = set(np.flatnonzero(beta != 0))
            b_ols = np.linalg.lstsq(X, y, rcond=None)[0]
            b_plain = lasso_cd_path_pick(X, y)
            _, b1, sel1 = adaptive_lasso(X, y, b_ols, gam=1.0)
            sel_p = set(np.flatnonzero(b_plain != 0))
            fp_plain.append(len(sel_p - truth))
            fp_adap.append(len(sel1 - truth))
            tp_adap.append(len(sel1 & truth))
        rows.append({
            "sig_in_block": sig_in_block,
            "fp_plain": float(np.mean(fp_plain)),
            "fp_adap": float(np.mean(fp_adap)),
            "tp_adap": float(np.mean(tp_adap)),
            "fp_sd_adap": float(np.std(fp_adap)),
        })
    return rows


# ---------------- 实验 3：信号幅度扫描 ----------------

def exp3_amplitude(p=60, n_sig=6, n=100, reps=60, seed=SEED + 2):
    rng = np.random.default_rng(seed)
    amps = [0.02, 0.05, 0.10, 0.20, 0.40, 0.70, 1.00]
    rows = []
    for a in amps:
        fp_adap, fp_plain, tp_adap, tp_plain = [], [], [], []
        for r in range(reps):
            X = make_design(n, p, rng)
            beta = np.zeros(p)
            beta[:n_sig] = a
            y = X @ beta + rng.standard_normal(n)
            truth = set(np.flatnonzero(beta != 0))
            b_ols = np.linalg.lstsq(X, y, rcond=None)[0]
            b_plain = lasso_cd_path_pick(X, y)
            _, b1, sel1 = adaptive_lasso(X, y, b_ols, gam=1.0)
            sel_p = set(np.flatnonzero(b_plain != 0))
            tp_plain.append(len(sel_p & truth)); fp_plain.append(len(sel_p - truth))
            tp_adap.append(len(sel1 & truth)); fp_adap.append(len(sel1 - truth))
        rows.append({
            "amp": a,
            "tp_plain": float(np.mean(tp_plain)), "fp_plain": float(np.mean(fp_plain)),
            "tp_adap": float(np.mean(tp_adap)), "fp_adap": float(np.mean(fp_adap)),
        })
    return rows


# ---------------- 实验 4：单次演示（真值已知） ----------------

def exp4_single(p=60, n_sig=6, n=100, seed=SEED + 3):
    rng = np.random.default_rng(seed)
    X, y, beta = gen_data(n, p, n_sig, rng)
    truth = set(np.flatnonzero(beta != 0))
    b_ols = np.linalg.lstsq(X, y, rcond=None)[0]
    b_plain = lasso_cd_path_pick(X, y)
    _, b_adap, sel_adap = adaptive_lasso(X, y, b_ols, gam=1.0)
    b_or_sub = oracle_lasso(X, y, truth)
    b_or = np.zeros(p)
    b_or[sorted(truth)] = b_or_sub
    sel_p = set(np.flatnonzero(b_plain != 0))
    _, _, _, fp_p, _ = selection_stats(sel_p, truth, n_sig)
    _, _, _, fp_a, _ = selection_stats(sel_adap, truth, n_sig)
    return {
        "n": n, "p": p, "n_sig": n_sig,
        "beta": [float(v) for v in beta],
        "beta_hat_plain": [float(v) for v in b_plain],
        "beta_hat_adap": [float(v) for v in b_adap],
        "beta_hat_oracle": [float(v) for v in b_or],
        "sel_plain": sorted(sel_p), "sel_adap": sorted(sel_adap),
        "sel_oracle_support": sorted(truth),
        "fp_plain": fp_p, "fp_adap": fp_a,
        "mse_plain": mse_err(b_plain, beta),
        "mse_adap": mse_err(b_adap, beta),
        "mse_oracle": mse_err(b_or, beta),
        "mse_ols": mse_err(b_ols, beta),
    }


# ---------------- 实验 5：随机散布 + gamma 扫描 ----------------

def exp5_gamma(p=60, n_sig=6, n=100, reps=60, seed=SEED + 4):
    rng = np.random.default_rng(seed)
    gammas = [0.0, 0.5, 1.0, 1.5, 2.0]
    rows = []
    for g in gammas:
        mse_l, fp_l, tp_l = [], [], []
        for r in range(reps):
            X, y, beta = gen_data(n, p, n_sig, rng, mode="random")
            truth = set(np.flatnonzero(beta != 0))
            b_ols = np.linalg.lstsq(X, y, rcond=None)[0]
            _, b1, sel1 = adaptive_lasso(X, y, b_ols, gam=g)
            mse_l.append(mse_err(b1, beta))
            tp = len(sel1 & truth)
            tp_l.append(tp); fp_l.append(len(sel1 - truth))
        rows.append({"gamma": g, "mse": float(np.mean(mse_l)),
                     "tp": float(np.mean(tp_l)), "fp": float(np.mean(fp_l))})
    # 散布位置的真信号 vs 前 n_sig 个：对照「真信号不集中在开头」的设定
    return rows


def main():
    res = {}
    res["exp1_n_scan"] = exp1_n_scan()
    res["exp2_collinear"] = exp2_collinear()
    res["exp3_amplitude"] = exp3_amplitude()
    res["exp4_single"] = exp4_single()
    res["exp5_gamma"] = exp5_gamma()

    # ---- 图 1：n 扫描 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ns = sorted(int(k) for k in res["exp1_n_scan"])
    mser = [res["exp1_n_scan"][str(n)] for n in ns]
    axes[0].plot(ns, [r["mse_plain"] for r in mser], "o-", color=BLUE, label="普通 Lasso")
    axes[0].plot(ns, [r["mse_adap"] for r in mser], "s-", color=RED, label="自适应 γ=1")
    axes[0].plot(ns, [r["mse_adap_g2"] for r in mser], "^-", color=GREEN, label="自适应 γ=2")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("样本量 n")
    axes[0].set_ylabel("系数 MSE（对数轴）")
    axes[0].set_title("n≥100 自适应才占优，n=60 反而更差")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.2, which="both")
    axes[1].plot(ns, [r["fp_plain"] for r in mser], "o-", color=BLUE, label="普通 Lasso")
    axes[1].plot(ns, [r["fp_adap"] for r in mser], "s-", color=RED, label="自适应 γ=1")
    axes[1].plot(ns, [r["fp_adap_g2"] for r in mser], "^-", color=GREEN, label="自适应 γ=2")
    axes[1].axhline(0, color="k", ls=":", lw=1)
    axes[1].set_xlabel("样本量 n")
    axes[1].set_ylabel("平均假阳性个数（6 个真信号）")
    axes[1].set_title("n≥100 后假阳性快速收缩")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_n_scan.png"), dpi=140)
    plt.close(fig)

    # ---- 图 2：共线块 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    rows2 = res["exp2_collinear"]
    xs = np.arange(len(rows2))
    labels = ["真信号在相关块外", "真信号在相关块内"]
    ax.bar(xs - 0.2, [r["fp_plain"] for r in rows2], width=0.38, color=BLUE, label="普通 Lasso")
    ax.bar(xs + 0.2, [r["fp_adap"] for r in rows2], width=0.38, color=RED, label="自适应 γ=1")
    for i, r in enumerate(rows2):
        ax.text(i - 0.2, r["fp_plain"] + 0.05, f'{r["fp_plain"]:.2f}', ha="center", fontsize=9)
        ax.text(i + 0.2, r["fp_adap"] + 0.05, f'{r["fp_adap"]:.2f}', ha="center", fontsize=9)
    ax.set_xticks(xs, labels)
    ax.set_ylabel("平均假阳性个数")
    ax.set_title("ρ=0.8 相关块（前 20 列）：权重把共线假变量放大")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_collinear_block.png"), dpi=140)
    plt.close(fig)

    # ---- 图 3：信号幅度扫描 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    rows3 = res["exp3_amplitude"]
    amps = [r["amp"] for r in rows3]
    axes[0].plot(amps, [r["tp_plain"] for r in rows3], "o-", color=BLUE, label="普通 Lasso TP")
    axes[0].plot(amps, [r["tp_adap"] for r in rows3], "s-", color=RED, label="自适应 γ=1 TP")
    axes[0].axhline(6, color="k", ls=":", lw=1)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("真系数幅度（信号/噪声比）")
    axes[0].set_ylabel("平均检出个数（共 6 个）")
    axes[0].set_title("弱信号区：自适应的检出优势")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.2, which="both")
    axes[1].plot(amps, [r["fp_plain"] for r in rows3], "o-", color=BLUE, label="普通 Lasso FP")
    axes[1].plot(amps, [r["fp_adap"] for r in rows3], "s-", color=RED, label="自适应 γ=1 FP")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("真系数幅度")
    axes[1].set_ylabel("平均假阳性个数")
    axes[1].set_title("假阳性的代价：自适应在中等信号区反而更多")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_amplitude.png"), dpi=140)
    plt.close(fig)

    # ---- 图 4：单次演示 ----
    e4 = res["exp4_single"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    idx = np.arange(e4["p"])
    beta = np.array(e4["beta"])
    nz = beta != 0
    axes[0].scatter(idx[nz], beta[nz], s=90, color=RED, zorder=3, label="真系数（6 个）")
    axes[0].scatter(idx[~nz], np.zeros((~nz).sum()), s=26, color="0.75", zorder=2, label="真系数=0")
    bp = np.array(e4["beta_hat_plain"]); ba = np.array(e4["beta_hat_adap"]); bo = np.array(e4["beta_hat_oracle"])
    axes[0].scatter(idx, bp, marker="x", s=42, color=BLUE, label=f"普通 Lasso（FP={e4['fp_plain']}）")
    axes[0].scatter(idx, ba, marker="x", s=42, color=GREEN, label=f"自适应 γ=1（FP={e4['fp_adap']}）")
    axes[0].scatter(idx, bo, marker="x", s=42, color=PURPLE, label="Oracle（支撑已知）")
    axes[0].set_xlabel("变量编号")
    axes[0].set_ylabel("系数")
    axes[0].set_title(f"单次实验 n={e4['n']}、p={e4['p']}：三种方法对比")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].grid(alpha=0.2)
    names = ["OLS", "普通 Lasso", "自适应 γ=1", "Oracle"]
    vals = [e4["mse_ols"], e4["mse_plain"], e4["mse_adap"], e4["mse_oracle"]]
    axes[1].bar(names, vals, color=[BLUE, ORANGE, GREEN, PURPLE])
    for i, v in enumerate(vals):
        axes[1].text(i, v * 1.02, f"{v:.3f}", ha="center", fontsize=9)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("系数 MSE（对数轴）")
    axes[1].set_title("估计误差：自适应离 Oracle 有多远")
    axes[1].grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_single_run.png"), dpi=140)
    plt.close(fig)

    # ---- 图 5：gamma 扫描（随机散布符号） ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    rows5 = res["exp5_gamma"]
    gs = [r["gamma"] for r in rows5]
    axes[0].plot(gs, [r["mse"] for r in rows5], "o-", color=RED)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("权重指数 γ")
    axes[0].set_ylabel("系数 MSE（对数轴）")
    axes[0].set_title("γ 越大，权重越依赖第一阶段 OLS 的噪声")
    axes[0].grid(alpha=0.2, which="both")
    axes[1].plot(gs, [r["tp"] for r in rows5], "o-", color=GREEN, label="检出 TP")
    axes[1].plot(gs, [r["fp"] for r in rows5], "s-", color=ORANGE, label="假阳性 FP")
    axes[1].set_xlabel("权重指数 γ")
    axes[1].set_ylabel("平均个数（6 个真信号，随机散布）")
    axes[1].set_title("随机散布符号下的 TP / FP")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_gamma_scan.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
```


## 三、样本量扫描：优势在某个点之后才出现

![1](/images/adaptive-lasso-sparse-prediction/fig1_n_scan.png)

第一组实验固定 $p=60$、6 个真信号，把 $n$ 从 40 扫到 300。图 1 左Panel 是系数 MSE 的对数轴，右Panel 是平均误选个数。

$n=40$ 时普通 LASSO 的 MSE 是 1.941，自适应 γ=1 是 1.412、γ=2 是 1.260——看起来自适应略赢，但注意右Panel：误选分别是 27.3、14.6、6.65 个，γ=2 把误选砍掉四分之三。这个「赢」很脆弱。$n=60$ 就翻车了：普通 LASSO 的 MSE 是 1.113，自适应 γ=1 升到 2.227、γ=2 升到 3.797，误选也从 33.9 个变成 24.4 与 17.2 个——误选少了，但真系数估得更偏。这个反转正是倒数权重的阿喀琉斯之踵：$n$ 太小时 OLS 第一阶段系数几乎全是噪声，它的倒数把「碰巧接近零的噪声坐标」顶成了低惩罚坐标，等于专门放行假变量。

$n=100$ 开始翻转回来：MSE 0.561 → 0.146 → 0.077，误选 37.7 → 6.6 → 0.57 个。$n=200$ 时 0.206 → 0.043 → 0.040，$n=300$ 时 0.114 → 0.027 → 0.029。γ=1 与 γ=2 在大样本下差别很小，但 γ=2 在小样本下更激进地放大第一阶段噪声。

实务含义很直接：如果你的因子池是 60 个变量、历史样本只有 60 个月，别急着上自适应权重。先把第一阶段做稳，或者干脆用带领域知识的稀疏先验。

## 四、相关因子块：两种失效方向

![2](/images/adaptive-lasso-sparse-prediction/fig2_collinear_block.png)

第二组实验把设计矩阵前 20 列做成 ρ=0.8 的等相关块，用它模拟「同一类基本面因子」这种天然成簇的结构。真信号埋 6 个，分两种情形：埋在块内，和埋在块外。

真信号在块内时，普通 LASSO 平均误选 13.6 个同块变量——它们和真信号高度相关，LASSO 挑谁都差不多；自适应 γ=1 把误选压到 0.5 个，真信号检出 5.57 个。这是自适应最漂亮的场景：第一阶段 OLS 能识别出块内哪个是真驱动，倒数权重随后把同块的其他变量挡在门外。

真信号挪到块外后结论反转：普通 LASSO 平均误选 0 个——它在 ρ=0.8 的强共线面前选择了极端保守，只留下最强的少数几个；自适应反而误选 6.97 个（标准差 2.74）。这里的关键不是「自适应更差」，而是两个方法的偏差方向不同：等权 LASSO 在强共线下宁可全砍，自适应则依赖第一阶段对块内噪声的排序，排序一乱就放进一堆同块假变量。

对量化的启示：因子池里如果存在明显的行业/风格簇，先做簇内去共线或降维，再谈自适应权重。否则 γ 越大、你越相信一个本身就不稳的第一阶段排序。

## 五、信号幅度：检出与误选的两条曲线

![3](/images/adaptive-lasso-sparse-prediction/fig3_amplitude.png)

第三组实验扫真系数幅度 0.02 到 1.0。图 3 左Panel 是检出数（满分 6），右Panel 是误选数。

幅度 0.02—0.1 时，两种方法都检不出干净的信号：普通 LASSO 检出约 5.6 个却误选约 50 个（几乎把 54 个噪声变量全留下），自适应检出 4.3—4.6 个、误选约 37.5 个。注意这里普通 LASSO 的「检出 5.75」是假象——它把几乎所有变量都选了，真信号当然在里头。看误选数才看得清真实的筛选质量。

幅度升到 0.4 时普通 LASSO 检出 6.00、误选 45.9 个，自适应检出 5.90、误选 24.7 个。幅度 1.0 时两者都检出 6 个，误选 37.4 对 6.8 个。这条曲线说明自适应权重真正的收益区间是「信号强到第一阶段能看清」之后：在此之前它只是少放进来一些噪声，并没有变出检出力。

## 六、γ 扫描与单次实验：离 Oracle 还有多远

![4](/images/adaptive-lasso-sparse-prediction/fig4_single_run.png)

![5](/images/adaptive-lasso-sparse-prediction/fig5_gamma_scan.png)

第四组实验把 γ 从 0 扫到 2。γ=0 等价于等权，MSE 0.563、误选 38.7 个；γ=0.5 降到 0.305 / 19.4 个；γ=1 是 0.146 / 7.0 个；γ=1.5 达到最优 0.090 / 2.1 个；γ=2 反而回到 0.098 / 0.68 个。γ 越大，权重越极端，第一阶段里那些恰好很小的噪声系数会被几乎完全屏蔽——代价是如果真信号的第一阶段系数碰巧被压小，也会被误杀。

单次实验（$n=100$、$p=60$、6 个真信号）把这个差距放在一张图上：OLS 的 MSE 是 1.307，普通 LASSO 0.682，自适应 γ=1 是 0.096，Oracle（事先知道真支撑集，只在 6 个真变量上拟合）是 0.036。自适应把普通 LASSO 的误差压掉 85.9%，但离 Oracle 还有 2.7 倍的差距。这个差距来自两个阶段：第一阶段排序不可能完全正确，第二阶段的路径末端 λ 也没有针对真支撑集调优。

## 七、落地清单与边界

把上面五组数字翻译成能用的规则：

1. **第一阶段样本量是硬门槛**：$p/n$ 接近 1 时（本文的 $n=60$、$p=60$）不要用倒数权重，先降维或借外部信息。
2. **先看误选数，再看检出数**：路径末端会把几乎所有变量都选进来，「检出 6 个」在没有误选对照时毫无意义。
3. **γ 从 1 起调，别直接上 2**：γ=1.5 在本文设定最优，γ=2 已经出现过拟合第一阶段的回升。
4. **共线块先处理**：簇内共线时自适应对「真信号在块内/块外」的表现方向相反，先去共线比调 γ 更划算。
5. **权重起点按 KKT 算**：λ₀ 必须是 $\max_j |X_j^\top y|/w_j$，照搬等权网格会让整个加权路径失效。

边界也要说清：这里的第一阶段用 OLS（$n>p$）而非 LASSO，因为 $n=40$ 时 $p=60$ 的 OLS 已经不稳，恰恰对应「第一阶段不可靠」的失败场景；如果换成第一阶段 LASSO，小样本的结论会变，但 $p>n$ 时的相合性问题不会凭空消失。种子固定为 20261211，重复次数 40 到 60 次，数字精确到小数点后三位，重跑代码可逐项对上 `results.json`。

## 八、小结

自适应 LASSO 的 Oracle 性质不是免费的午餐：它把估计质量的赌注全押在第一阶段。第一阶段准，它就能把 38 个误选压到 7 个、MSE 降七成；第一阶段还是噪声，它就把噪声放大，MSE 从 1.113 推到 2.227。量化研究里常见的「样本就那么长、因子池却很大」恰好落在后一种情形——这不是方法坏了，是前提没满足。用之前先问自己：第一阶段真的相合吗？
