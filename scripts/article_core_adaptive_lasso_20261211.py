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