# -*- coding: utf-8 -*-
"""固定设计 knockoff filter：FDR 控制、相关性失配、样本量与 BH 对照。
自包含：numpy/scipy/matplotlib 即可运行；固定随机流；输出 5 张真实图与 results.json。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from scipy.stats import t as tdist

SEED = 20261205
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "knockoff-filter-fdr-factor-selection")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"


def soft(x, lam):
    return np.sign(x) * np.maximum(np.abs(x) - lam, 0.0)


def lasso(Z, y, lam, max_iter=180, tol=1e-8):
    """目标 (1/(2n))||y-Zb||^2 + lam*||b||_1；列已标准化为平方和 n。"""
    n, d = Z.shape
    beta = np.zeros(d)
    r = y.copy()
    zty = Z.T @ y
    for _ in range(max_iter):
        change = 0.0
        for j in range(d):
            rho = Z[:, j] @ r + n * beta[j]
            new = soft(rho, n * lam) / n
            delta = new - beta[j]
            if delta != 0.0:
                r -= delta * Z[:, j]
                beta[j] = new
                change = max(change, abs(delta))
        if change < tol:
            break
    return beta


def corr_block(n, p, rho, rng, block=5):
    """块内等相关、块间独立的相关矩阵，返回标准化设计（列零均值、平方和 n）。"""
    Sigma = np.eye(p)
    for start in range(0, p, block):
        idx = np.arange(start, min(start + block, p))
        Sigma[np.ix_(idx, idx)] = (1 - rho) * np.eye(len(idx)) + rho * np.ones((len(idx), len(idx)))
    L = np.linalg.cholesky(Sigma)
    X = rng.standard_normal((n, p)) @ L.T
    X -= X.mean(axis=0)
    X /= np.sqrt((X ** 2).sum(axis=0) / n)
    return X


def knockoffs(X, E, S=None):
    """Xi ~ N(0,1) 设计下：联合协方差 [[Sigma,Sigma-S],[Sigma-S,Sigma]]。"""
    n, p = X.shape
    Sig = X.T @ X / n
    if S is None:
        s = min(1.0, 2.0 * float(np.linalg.eigvalsh(Sig).min()))
        S = np.eye(p) * s
    inv = np.linalg.inv(Sig)
    center = X - X @ inv @ S
    cov = 2.0 * S - S @ inv @ S
    w, V = np.linalg.eigh((cov + cov.T) / 2.0)
    w = np.clip(w, 0.0, None)
    noise = (E * np.sqrt(w)) @ V.T
    return center + noise, S


def swap_error(X, Xk):
    Z = np.column_stack([X, Xk])
    p = X.shape[1]
    Zc = Z - Z.mean(axis=0)
    C = Zc.T @ Zc / len(Z)
    worst = 0.0
    for j in (0, 1, 7, 12, 23, 31, 47):
        Zs = Zc.copy()
        Zs[:, [j, p + j]] = Zs[:, [p + j, j]]
        Cs = Zs.T @ Zs / len(Z)
        off = ~np.eye(len(C), dtype=bool)
        worst = max(worst, float(np.abs((Cs - C)[off]).mean()))
    return worst


def threshold(W, q):
    pos = np.sort(np.abs(W[W > 0]))[::-1]
    for t in pos:
        fdp = (1.0 + (W <= -t).sum()) / max(1, (W >= t).sum())
        if fdp <= q:
            return float(t)
    return np.inf


def bh_select(pvals, q):
    m = len(pvals)
    order = np.argsort(pvals)
    thresh = q * (np.arange(1, m + 1) / m)
    passed = pvals[order] <= thresh
    if not passed.any():
        return np.zeros(m, dtype=bool)
    k = np.where(passed)[0].max()
    sel = np.zeros(m, dtype=bool)
    sel[order[:k + 1]] = True
    return sel


def one_rep(n, p, rho, amp, rng, lam):
    X = corr_block(n, p, rho, rng)
    true = np.zeros(p, dtype=bool)
    true[:20] = True
    beta = np.zeros(p)
    idx = np.arange(p)[true]
    strength = 0.30 + 1.40 * (idx % 7) / 6.0
    beta[true] = amp * strength * np.where(idx % 2 == 0, 1.0, -1.0)
    y = X @ beta + rng.standard_normal(n)
    E = rng.standard_normal((n, p))
    Xk, S = knockoffs(X, E)
    Xn, _ = knockoffs(X, E, S=np.eye(p))
    Sw = swap_error(X, Xk)
    Sn = swap_error(X, Xn)
    Z = np.column_stack([X, Xk])
    b = lasso(Z, y, lam)
    W = np.abs(b[:p]) - np.abs(b[p:])
    Zn = np.column_stack([X, Xn])
    bn = lasso(Zn, y, lam)
    Wn = np.abs(bn[:p]) - np.abs(bn[p:])
    # 边际 OLS t 检验 + BH
    bh = np.zeros(p)
    dof = n - 1
    for j in range(p):
        x = X[:, j]
        bj = x @ y / (x @ x)
        r = y - x * bj
        se = np.sqrt((r @ r) / dof / (x @ x))
        bh[j] = 2.0 * tdist.sf(abs(bj) / se, dof)
    return W, Wn, true, bh, Sw, Sn, float(np.linalg.eigvalsh(X.T @ X / n).min()), np.abs(b[:p])


def summarise(W, Wn, true, pvals, q, lam_pvals, absbeta=None):
    out = {}
    for name, w in (("knockoff", W), ("naive", Wn)):
        if w is None:
            continue
        T = threshold(w, q)
        sel = w >= T
        out[name] = (float((sel & ~true).sum() / max(1, sel.sum())),
                     float((sel & true).sum() / true.sum()),
                     int(sel.sum()), float(T))
    if absbeta is not None:
        sel = absbeta >= 0.10
        out["raw"] = (float((sel & ~true).sum() / max(1, sel.sum())),
                      float((sel & true).sum() / true.sum()), int(sel.sum()), 0.10)
    if pvals is not None:
        sel = bh_select(pvals, lam_pvals)
        out["bh"] = (float((sel & ~true).sum() / max(1, sel.sum())),
                     float((sel & true).sum() / true.sum()), int(sel.sum()), 0.0)
    return out


def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def main():
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "design": {"n": 300, "p": 80, "signals": 20, "lam": 0.02}}

    # 1) 单次实现的 W 统计与阈值
    n, p, rho, amp, q, lam = 300, 80, 0.4, 0.60, 0.10, 0.02
    W, Wn, true, pvals, Sw, Sn, lmin, ab = one_rep(n, p, rho, amp, rng, lam)
    T = threshold(W, q)
    sel = W >= T
    res["example"] = {
        "n": n, "p": p, "rho": rho, "amp": amp, "q": q, "signals": 20,
        "lambda_min_sigma": lmin, "s_equicorr": min(1.0, 2 * lmin),
        "swap_error_valid": Sw, "swap_error_naive": Sn,
        "threshold": float(T), "n_selected": int(sel.sum()),
        "n_false": int((sel & ~true).sum()), "n_true": int((sel & true).sum()),
        "W_signal_max": float(W[true].max()), "W_signal_min": float(W[true].min()),
        "W_null_abs_max": float(np.abs(W[~true]).max()),
        "W_mean_signal": float(W[true].mean()), "W_mean_null": float(W[~true].mean()),
        "Wn_mean_signal": float(Wn[true].mean()), "Wn_mean_null": float(Wn[~true].mean()),
    }
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.scatter(np.where(true)[0], W[true], color=RED, s=34, label="真信号", zorder=3)
    ax.scatter(np.where(~true)[0], W[~true], color=BLUE, s=20, alpha=0.7, label="零系数")
    ax.axhline(T, color=GREEN, ls="--", lw=2, label=f"数据驱动阈值 T={T:.3f}")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("因子编号（前 20 个为真信号）")
    ax.set_ylabel("knockoff 统计量 W = |β_j| − |β̃_j|")
    ax.set_title("一次实现：正的大 W 才是候选因子，负尾用来估计假发现比例")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_w_statistics.png"), dpi=135)
    plt.close(fig)

    # 2) 名义 FDR 水平扫描
    qs = [0.05, 0.10, 0.20, 0.30, 0.40]
    reps = 220
    rows = {name: [] for name in ("knockoff", "naive", "bh", "raw")}
    for _ in range(reps):
        W, Wn, true, pvals, _, _, _, ab = one_rep(n, p, rho, amp, rng, lam)
        for q in qs:
            s = summarise(W, Wn, true, pvals, q, q, ab)
            for name in rows:
                rows[name].append((s[name][0], s[name][1]))
    fdr_scan = {}
    for i, q in enumerate(qs):
        fdr_scan[str(q)] = {name: {"fdr": float(np.mean([rows[name][k * len(qs) + i][0] for k in range(reps)])),
                                   "power": float(np.mean([rows[name][k * len(qs) + i][1] for k in range(reps)]))}
                            for name in rows}
    res["q_scan"] = {"reps": reps, "q": qs, "data": fdr_scan}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, color, lab in (("knockoff", GREEN, "有效 knockoff"), ("naive", ORANGE, "忽略相关的 knockoff"), ("bh", BLUE, "边际 t 检验 + BH"), ("raw", PURPLE, "固定阈值 LASSO 不控 FDR")):
        xs = qs
        axes[0].plot(xs, [fdr_scan[str(qq)][name]["fdr"] for qq in xs], "o-", color=color, label=lab, ms=4)
        axes[1].plot(xs, [fdr_scan[str(qq)][name]["power"] for qq in xs], "o-", color=color, label=lab, ms=4)
    axes[0].plot(qs, qs, "k--", lw=1, label="名义 FDR")
    axes[0].set_xlabel("名义 q")
    axes[0].set_ylabel("实测 FDR")
    axes[0].set_title("FDR 是否守住名义水平")
    axes[1].set_xlabel("名义 q")
    axes[1].set_ylabel("功效")
    axes[1].set_title("守住的代价：功效")
    for a in axes:
        a.legend(fontsize=8)
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_fdr_power_vs_q.png"), dpi=135)
    plt.close(fig)

    # 3) 相关结构失配
    rhos = [0.0, 0.2, 0.4, 0.6, 0.8]
    r3 = 180
    corr_rows = {name: [] for name in ("knockoff", "naive")}
    swaps = {name: [] for name in ("knockoff", "naive")}
    for rho0 in rhos:
        for _ in range(r3):
            W, Wn, true, _, Sw, Sn, _, _ = one_rep(n, p, rho0, amp, rng, lam)
            s = summarise(W, Wn, true, None, 0.10, 0.10)
            corr_rows["knockoff"].append((s["knockoff"][0], s["knockoff"][1]))
            corr_rows["naive"].append((s["naive"][0], s["naive"][1]))
            swaps["knockoff"].append((rho0, Sw))
            swaps["naive"].append((rho0, Sn))
    corr_data = {}
    for i, r0 in enumerate(rhos):
        corr_data[str(r0)] = {
            "swap_valid": float(np.mean([v for r0b, v in swaps["knockoff"] if r0b == r0])),
            "swap_naive": float(np.mean([v for r0b, v in swaps["naive"] if r0b == r0])),
            "fdr_valid": float(np.mean([corr_rows["knockoff"][k * len(rhos) + i][0] for k in range(r3)])),
            "fdr_naive": float(np.mean([corr_rows["naive"][k * len(rhos) + i][0] for k in range(r3)])),
            "power_valid": float(np.mean([corr_rows["knockoff"][k * len(rhos) + i][1] for k in range(r3)])),
            "power_naive": float(np.mean([corr_rows["naive"][k * len(rhos) + i][1] for k in range(r3)])),
        }
    res["correlation_scan"] = {"reps": r3, "rho": rhos, "data": corr_data}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, color, lab in (("valid", GREEN, "按相关矩阵构造"), ("naive", ORANGE, "S=I 忽略相关")):
        axes[0].plot(rhos, [corr_data[str(r0)]["fdr_" + name] for r0 in rhos], "o-", color=color, label=lab, ms=4)
        axes[1].plot(rhos, [corr_data[str(r0)]["power_" + name] for r0 in rhos], "s-", color=color, label=lab, ms=4)
    axes[0].axhline(0.10, color="k", ls="--", lw=1, label="名义 q=0.10")
    axes[0].set_xlabel("块内相关 ρ")
    axes[0].set_ylabel("实测 FDR")
    axes[0].set_title("相关越强，错误 knockoff 越危险")
    axes[1].set_xlabel("块内相关 ρ")
    axes[1].set_ylabel("功效")
    axes[1].set_title("错误 knockoff 在高相关下直接失去功效")
    for a in axes:
        a.legend(fontsize=8)
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_correlation_failure.png"), dpi=135)
    plt.close(fig)

    # 4) 样本量扫描
    ns = [150, 250, 400, 700]
    r4 = 160
    nrows = []
    for nn in ns:
        vals = []
        for _ in range(r4):
            W, _, true, _, _, _, _, _ = one_rep(nn, p, rho, amp, rng, lam)
            s = summarise(W, None, true, None, 0.10, 0.10)
            vals.append((s["knockoff"][0], s["knockoff"][1]))
        nrows.append((float(np.mean([v[0] for v in vals])), float(np.mean([v[1] for v in vals]))))
    res["n_scan"] = {"reps": r4, "n": ns, "data": [{"n": nn, "fdr": v[0], "power": v[1]} for nn, v in zip(ns, nrows)]}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(ns, [v[1] for v in nrows], "o-", color=BLUE, label="功效")
    ax.plot(ns, [v[0] for v in nrows], "s-", color=RED, label="实测 FDR")
    ax.axhline(0.10, color=RED, ls=":", lw=1)
    ax.set_xlabel("样本量 n")
    ax.set_ylabel("比例")
    ax.set_title("样本量增加提质不放量：FDR 守线，功效上升")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_sample_size.png"), dpi=135)
    plt.close(fig)

    # 5) 信号强度 × 方法对照（q=0.10）
    amps = [0.30, 0.45, 0.60, 0.75, 0.95]
    r5 = 160
    arows = {name: [] for name in ("knockoff", "bh", "raw")}
    for a0 in amps:
        vals = {name: [] for name in arows}
        for _ in range(r5):
            W, _, true, pvals, _, _, _, ab = one_rep(n, p, rho, a0, rng, lam)
            s = summarise(W, None, true, pvals, 0.10, 0.10, ab)
            for name in vals:
                vals[name].append((s[name][0], s[name][1]))
        for name in arows:
            arows[name].append((float(np.mean([v[0] for v in vals[name]])),
                                float(np.mean([v[1] for v in vals[name]]))))
    res["amplitude_scan"] = {"reps": r5, "amp": amps,
                             "data": {name: [{"fdr": v[0], "power": v[1]} for v in arows[name]] for name in arows}}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, color, lab in (("knockoff", GREEN, "knockoff"), ("bh", BLUE, "边际 t + BH"), ("raw", PURPLE, "固定阈值 LASSO")):
        axes[0].plot(amps, [v[0] for v in arows[name]], "o-", color=color, label=lab, ms=4)
        axes[1].plot(amps, [v[1] for v in arows[name]], "o-", color=color, label=lab, ms=4)
    axes[0].axhline(0.10, color="k", ls="--", lw=1)
    axes[0].set_xlabel("真信号幅度 β")
    axes[0].set_ylabel("实测 FDR")
    axes[0].set_title("弱信号下两类方法都守线")
    axes[1].set_xlabel("真信号幅度 β")
    axes[1].set_ylabel("功效")
    axes[1].set_title("守线是否换来功效")
    for a in axes:
        a.legend(fontsize=9)
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_amplitude_compare.png"), dpi=135)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
