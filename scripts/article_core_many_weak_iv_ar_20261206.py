# -*- coding: utf-8 -*-
"""多工具变量弱识别：2SLS 偏误、t 检验虚警与 Anderson-Rubin 反演的实测对照。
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
from scipy import stats
from scipy.linalg import eigh

SEED = 20261206
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "many-weak-instruments-anderson-rubin")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"
N = 400
RHO = 0.6
GRID = np.arange(-3.0, 3.0001, 0.01)


def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        v = float(v)
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def one_draw(rng, k, delta, beta):
    """x = Z pi + u, eps = rho*u + sqrt(1-rho^2)*v, y = beta*x + eps。"""
    z = rng.standard_normal((N, k))
    u = rng.standard_normal(N)
    v = rng.standard_normal(N)
    eps = RHO * u + np.sqrt(1.0 - RHO ** 2) * v
    x = z @ np.full(k, delta) + u
    y = beta * x + eps
    q, _ = np.linalg.qr(z)
    return x, y, eps, q


def ar_curve(beta0, x, y, q):
    """Anderson-Rubin 统计量与反演置信集；用 QR 投影一次算完全部 beta 网格。"""
    xh = q @ (q.T @ x)
    yh = q @ (q.T @ y)
    num = (beta0 ** 2) * (xh @ xh) - 2.0 * beta0 * (xh @ yh) + (yh @ yh)
    tot = (beta0 ** 2) * (x @ x) - 2.0 * beta0 * (x @ y) + (y @ y)
    den = (tot - num) / (N - q.shape[1])
    return (num / q.shape[1]) / den


def liml_beta(x, y, q):
    """LIML：对 [y,x] 的投影/残差二次型取最小广义特征值对应的方向。"""
    w = np.column_stack([y, x])
    a = w.T @ q @ (q.T @ w)
    b = w.T @ w - a
    _, vec = eigh(a, b)
    v = vec[:, 0]
    return float(-v[1] / v[0])


def scan_k(k, beta, reps, rng):
    delta = np.sqrt(12.0 / (N * k))
    crit = float(stats.f.ppf(0.95, k, N - k))
    b_hat, t_rej, t_cov = [], [], []
    ar_rej, ar_cov, ar_unbound, ar_width, f_stat = [], [], [], [], []
    for _ in range(reps):
        x, y, _, q = one_draw(rng, k, delta, beta)
        xh = q @ (q.T @ x)
        a = float(xh @ xh)
        bh = float(xh @ y) / a
        s2 = float(np.sum((y - x * bh) ** 2)) / N
        se = np.sqrt(s2 / a)
        b_hat.append(bh)
        t_rej.append(abs(bh) / se > 1.96)
        t_cov.append(abs(bh - beta) <= 1.96 * se)
        ar_rej.append(ar_curve(0.0, x, y, q) > crit)
        curve = ar_curve(GRID, x, y, q)
        acc = curve <= crit
        if acc.any():
            lo, hi = float(GRID[acc][0]), float(GRID[acc][-1])
            ar_cov.append(lo <= beta <= hi)
            ar_width.append(hi - lo)
            ar_unbound.append(lo <= -3.0 or hi >= 3.0)
        else:
            ar_cov.append(False)
            ar_width.append(0.0)
            ar_unbound.append(True)
        f_stat.append(float((xh @ xh / k) / ((x @ x - xh @ xh) / (N - k))))
    return {
        "k": k, "beta": beta, "reps": reps,
        "first_stage_f": float(np.mean(f_stat)),
        "bias_mean": float(np.mean(b_hat)) - beta,
        "bias_median": float(np.median(b_hat)) - beta,
        "two_stage_reject_rate": float(np.mean(t_rej)),
        "two_stage_ci_coverage": float(np.mean(t_cov)),
        "ar_reject_rate": float(np.mean(ar_rej)),
        "ar_ci_coverage": float(np.mean(ar_cov)),
        "ar_unbounded_rate": float(np.mean(ar_unbound)),
        "ar_ci_width": float(np.mean(ar_width)),
    }


def scan_lambda(lam, k, beta, reps, rng):
    delta = np.sqrt(lam / (N * k))
    crit = float(stats.f.ppf(0.95, k, N - k))
    b2, bl, t_rej, ar_rej, ar_unbound = [], [], [], [], []
    for _ in range(reps):
        x, y, _, q = one_draw(rng, k, delta, beta)
        xh = q @ (q.T @ x)
        a = float(xh @ xh)
        bh = float(xh @ y) / a
        se = np.sqrt(float(np.sum((y - x * bh) ** 2)) / N / a)
        b2.append(bh - beta)
        bl.append(liml_beta(x, y, q) - beta)
        t_rej.append(abs(bh) / se > 1.96)
        ar_rej.append(ar_curve(0.0, x, y, q) > crit)
        acc = ar_curve(GRID, x, y, q) <= crit
        if acc.any():
            ar_unbound.append(GRID[acc][0] <= -3.0 or GRID[acc][-1] >= 3.0)
        else:
            ar_unbound.append(True)
    return {
        "lambda": lam, "beta": beta, "reps": reps,
        "two_stage_bias": float(np.mean(b2)),
        "liml_bias": float(np.mean(bl)),
        "liml_bias_median": float(np.median(bl)),
        "two_stage_reject_rate": float(np.mean(t_rej)),
        "ar_reject_rate": float(np.mean(ar_rej)),
        "ar_unbounded_rate": float(np.mean(ar_unbound)),
    }


def main():
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "n": N, "rho": RHO, "lambda_total": 12.0}
    ks = [1, 5, 10, 20, 40, 80]

    # 实验一：总识别强度固定为零和十二，工具变量数越多，单个工具越弱
    null_rows = [scan_k(k, 0.0, 600, np.random.default_rng(SEED + k)) for k in ks]
    res["null_k_scan"] = {"rows": null_rows, "critical_f": 10.0}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].plot(ks, [abs(r["bias_mean"]) for r in null_rows], "o-", color=RED, label="2SLS 平均偏差")
    axes[0].plot(ks, [abs(r["bias_median"]) for r in null_rows], "s--", color=PURPLE, label="2SLS 中位偏差")
    axes[0].set_xlabel("工具变量个数 k"); axes[0].set_ylabel("|偏差|（真值为 0）")
    axes[0].set_title("总强度固定，2SLS 偏差随 k 上升")
    axes[1].plot(ks, [r["two_stage_reject_rate"] for r in null_rows], "o-", color=RED, label="2SLS t 虚警")
    axes[1].plot(ks, [r["ar_reject_rate"] for r in null_rows], "s-", color=GREEN, label="AR 虚警")
    axes[1].axhline(0.05, color="k", ls=":", lw=1.2, label="名义 5%")
    axes[1].set_xlabel("工具变量个数 k"); axes[1].set_ylabel("零假设下的拒绝率")
    axes[1].set_title("t 检验虚警从 7% 冲到 100%，AR 守住 5%")
    for a in axes:
        a.legend(fontsize=8); a.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig01_null_k_scan.png"), dpi=140); plt.close(fig)

    # 实验二：同一个 k 扫描下，真效应 0.5 时的功效与区间可用性
    alt_rows = [scan_k(k, 0.5, 600, np.random.default_rng(SEED + 1000 + k)) for k in ks]
    res["alternative_k_scan"] = {"true_beta": 0.5, "rows": alt_rows}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].plot(ks, [r["two_stage_reject_rate"] for r in alt_rows], "o-", color=RED, label="2SLS t 功效")
    axes[0].plot(ks, [r["ar_reject_rate"] for r in alt_rows], "s-", color=GREEN, label="AR 功效")
    axes[0].set_xlabel("工具变量个数 k"); axes[0].set_ylabel("拒绝 β=0 的比例")
    axes[0].set_title("2SLS 的“功效”大半来自偏差")
    axes[1].plot(ks, [r["ar_unbounded_rate"] for r in alt_rows], "o-", color=ORANGE, label="AR 区间无界比例")
    axes[1].plot(ks, [r["ar_ci_width"] for r in alt_rows], "s--", color=BLUE, label="AR 平均宽度")
    axes[1].set_xlabel("工具变量个数 k"); axes[1].set_ylabel("比例 / 长度")
    axes[1].set_title("AR 不虚警的代价：区间越来越不可用")
    for a in axes:
        a.legend(fontsize=8); a.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig01b_alternative_k_scan.png").replace("fig01b", "fig02"), dpi=140); plt.close(fig)

    # 实验三：固定 k=20，改变总识别强度 lambda，同时看 2SLS 与 LIML
    lams = [4, 8, 12, 20, 40, 80]
    lam_null = [scan_lambda(lam, 20, 0.0, 400, np.random.default_rng(SEED + 2000 + lam)) for lam in lams]
    lam_alt = [scan_lambda(lam, 20, 0.5, 400, np.random.default_rng(SEED + 3000 + lam)) for lam in lams]
    res["lambda_scan"] = {"k": 20, "null": lam_null, "alternative": lam_alt}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].plot(lams, [abs(r["two_stage_bias"]) for r in lam_null], "o-", color=RED, label="2SLS |偏差|")
    axes[0].plot(lams, [abs(r["liml_bias"]) for r in lam_null], "s-", color=BLUE, label="LIML |偏差|")
    axes[0].set_xlabel("总识别强度 lambda"); axes[0].set_ylabel("|偏差|（真值为 0）")
    axes[0].set_title("加强度能救回偏差，LIML 略占优")
    axes[1].plot(lams, [r["two_stage_reject_rate"] for r in lam_null], "o-", color=RED, label="2SLS 虚警")
    axes[1].plot(lams, [r["ar_reject_rate"] for r in lam_alt], "s-", color=GREEN, label="AR 功效（β=0.5）")
    axes[1].axhline(0.05, color="k", ls=":", lw=1.2)
    axes[1].set_xlabel("总识别强度 lambda"); axes[1].set_ylabel("比例")
    axes[1].set_title("虚警下降与功效上升不同步")
    for a in axes:
        a.legend(fontsize=8); a.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig03_lambda_scan.png"), dpi=140); plt.close(fig)

    # 实验四：找一个“2SLS 显著而 AR 不拒绝”的真实样本，画出整条 AR 曲线
    k4, delta4 = 20, np.sqrt(12.0 / (N * 20))
    crit4 = float(stats.f.ppf(0.95, k4, N - k4))
    pick = None
    rng4 = np.random.default_rng(SEED + 4000)
    for _ in range(3000):
        x, y, _, q = one_draw(rng4, k4, delta4, 0.0)
        a = float((q.T @ x) @ (q.T @ x))
        bh = float((q.T @ x) @ (q.T @ y)) / a
        se = np.sqrt(float(np.sum((y - x * bh) ** 2)) / N / a)
        curve = ar_curve(GRID, x, y, q)
        acc = curve <= crit4
        if abs(bh) / se > 1.96 and ar_curve(0.0, x, y, q) <= crit4 and acc.any():
            pick = {"beta_hat": bh, "se": se, "t": bh / se,
                    "first_stage_f": float(a / k4 / ((x @ x - a) / (N - k4))),
                    "ar_at_zero": float(ar_curve(0.0, x, y, q)),
                    "critical": crit4, "curve": [float(v) for v in curve]}
            break
    assert pick is not None, "未找到满足条件的样本"
    res["illustrative_sample"] = {k: v for k, v in pick.items() if k != "curve"}
    fig, axes = plt.subplots(1, 1, figsize=(9, 4.6))
    axes.plot(GRID, pick["curve"], color=BLUE, lw=1.8, label="AR(β) 统计量")
    axes.axhline(pick["critical"], color=RED, ls="--", lw=1.3, label="95% 临界值")
    axes.axvline(0.0, color="k", ls=":", lw=1.1, label="真值 β=0")
    axes.axvline(pick["beta_hat"], color=ORANGE, ls="-", lw=1.6, label="2SLS 点估计")
    axes.axvspan(pick["beta_hat"] - 1.96 * pick["se"], pick["beta_hat"] + 1.96 * pick["se"],
                 color=ORANGE, alpha=0.2, label="2SLS 95% 区间")
    axes.set_ylim(0, 12); axes.set_xlim(-3, 3)
    axes.set_xlabel("被检验的结构参数 β"); axes.set_ylabel("AR 统计量")
    axes.set_title(f"同一批数据：t={pick['t']:.2f} 判显著，AR={pick['ar_at_zero']:.2f} 判不拒绝")
    axes.legend(fontsize=8); axes.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig04_ar_curve.png"), dpi=140); plt.close(fig)

    # 实验五：第一阶段 F 这条老经验法则在“多工具”下的失效边界
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    fs = [r["first_stage_f"] for r in null_rows]
    axes[0].plot(fs, [r["bias_mean"] for r in null_rows], "o-", color=RED)
    for r, f in zip(null_rows, fs):
        axes[0].annotate(f"k={r['k']}", (f, r["bias_mean"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
    axes[0].axvline(10.0, color=GREEN, ls="--", lw=1.2, label="F>10 经验线")
    axes[0].set_xlabel("平均第一阶段 F"); axes[0].set_ylabel("2SLS 平均偏差")
    axes[0].set_title("过了 F>10 也不保证无偏")
    axes[0].legend(fontsize=8)
    axes[1].plot(fs, [r["two_stage_reject_rate"] for r in null_rows], "o-", color=RED, label="2SLS t 虚警")
    axes[1].plot(fs, [r["ar_reject_rate"] for r in null_rows], "s-", color=GREEN, label="AR 虚警")
    axes[1].axhline(0.05, color="k", ls=":", lw=1.2)
    axes[1].set_xlabel("平均第一阶段 F"); axes[1].set_ylabel("拒绝率")
    axes[1].set_title("AR 的虚警与 F 高低无关")
    axes[1].legend(fontsize=8)
    for a in axes:
        a.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig05_first_stage_rule.png"), dpi=140); plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
