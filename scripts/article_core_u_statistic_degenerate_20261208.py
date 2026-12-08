# -*- coding: utf-8 -*-
"""退化 U 统计量：Hoeffding 分解决定极限分布，普通自助在 c=0 处不再一致。
自包含：numpy/scipy/matplotlib，所有拒绝率与分布数字来自共同随机数蒙特卡洛。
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

SEED = 20261208
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "u-statistic-degenerate-hoeffding-decomposition")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"
CHI95 = stats.chi2.ppf(0.95, 1)
B = 199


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


def ustat(x, c):
    """h(x,y)=(x-c)(y-c) 的 U 统计量闭式；对 (B,n) 数组按行计算。"""
    z = x - c
    s = np.sum(z, axis=-1)
    q = np.sum(z ** 2, axis=-1)
    n = x.shape[-1]
    return (s ** 2 - q) / (n * (n - 1))


def first_projection(x, c):
    """一阶 Hoeffding 投影的经验版本 h1_i = E[h(x_i,Y)|x_i] - U。"""
    n = len(x)
    z = x - c
    s = z.sum()
    return z * (s - z) / (n - 1) - ustat(x, c)


def naive_t_stat(x, c):
    """常见的 U 统计量 t 近似：只估一阶投影方差。"""
    n = len(x)
    h1 = first_projection(x, c)
    var = 4.0 * (n - 1.0) / n ** 2 * np.var(h1, ddof=1)
    if var <= 1e-18:
        return float("inf")
    return ustat(x, c) / np.sqrt(var)


def one_rep(x, c, rng):
    """返回四种校准的 nU 拒绝标记与自助尺度诊断。"""
    n = len(x)
    u = ustat(x, c)
    # H0: mu=0 时 theta=(mu-c)^2=c^2；检验的是 U-c^2 是否显著为正
    u_center = float(u - c ** 2)
    if c == 0.0:
        chi_rej = float(n * u + 1.0 > CHI95)  # nU -> chi2_1 - 1，右尾
    else:
        se = np.sqrt(4.0 * c ** 2 / n + 2.0 / (n * (n - 1)))
        chi_rej = float(u_center / se > 1.6448536269514722)  # 非退化用一阶渐近正态
    naive_rej = float(naive_t_stat(x, c) > 1.6448536269514722)
    idx = rng.integers(0, n, size=(B, n))
    xs = x[idx]
    ub = ustat(xs, c)
    boot_crit = float(np.quantile(ub - u, 0.95))
    boot_rej = float(u_center > boot_crit)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(B, n))
    us = ustat(signs * x, c)
    sign_rej = float(n * u > np.quantile(n * us, 0.95))
    diag = {"n_var_boot": float(np.var(n * (ub - u))), "n_u": float(n * u),
            "boot_crit": boot_crit}
    return {"chi": chi_rej, "boot": boot_rej, "naive": naive_rej,
            "sign": sign_rej}, diag


def exp1(res):
    """一阶投影方差 zeta1=c^2：只有 c=0 时退化。"""
    n, reps = 400, 60
    cs = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    rows = []
    for c in cs:
        rng = np.random.default_rng(SEED + 7 + int(c * 100))
        z1 = []
        for _ in range(reps):
            x = rng.standard_normal(n)
            z1.append(np.var(first_projection(x, c), ddof=1))
        rows.append({"c": c, "zeta1_theory": c ** 2, "zeta1_emp": float(np.mean(z1))})
    res["exp1"] = {"n": n, "reps": reps, "rows": rows}
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.plot([r["c"] for r in rows], [r["zeta1_theory"] for r in rows], "s--", color=BLUE, label="理论 c²")
    ax.plot([r["c"] for r in rows], [r["zeta1_emp"] for r in rows], "o-", color=RED, label="经验一阶投影方差")
    ax.set_xlabel("核 h(x,y)=(x-c)(y-c) 的偏移 c")
    ax.set_ylabel("一阶投影方差 zeta1")
    ax.set_title("只有 c=0 是退化点：一阶项消失，二阶项说话")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_hoeffding_projection.png"), dpi=140)
    plt.close(fig)


def exp2(res):
    """退化情形 nU 的零分布：与 chi2_1-1 对照。"""
    reps = 1200
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, n in zip(axes, [50, 200]):
        rng = np.random.default_rng(SEED + 13 + n)
        vals = []
        for _ in range(reps):
            x = rng.standard_normal(n)
            vals.append(n * ustat(x, 0.0))
        vals = np.array(vals)
        grid = np.linspace(-3, 12, 300)
        dens = stats.chi2.pdf(grid + 1.0, 1)
        ax.hist(vals, bins=45, density=True, alpha=0.55, color=BLUE, label="nU 蒙特卡洛")
        ax.plot(grid, dens, color=RED, lw=2, label="chi2(1)-1 理论密度")
        ax.axvline(CHI95 - 1.0, color=GREEN, ls="--", lw=2, label="95% 临界值 2.841")
        ax.set_xlim(-3, 12)
        ax.set_title(f"n={n}：nU 明显右偏，不是正态")
        ax.set_xlabel("nU")
        ax.set_ylabel("密度")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
        rows.append({"n": n, "mean": float(np.mean(vals)), "var": float(np.var(vals)),
                     "p95": float(np.quantile(vals, 0.95)), "rej_chi": float(np.mean(vals > CHI95 - 1.0))})
    res["exp2"] = {"reps": reps, "rows": rows}
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_null_distribution.png"), dpi=140)
    plt.close(fig)


def exp3(res):
    """退化零假设下四种校准的拒绝率 + 自助尺度诊断。"""
    reps = 500
    ns = [50, 100, 200, 400, 800]
    rows = []
    boot_ratios = []
    for n in ns:
        rng = np.random.default_rng(SEED + 29 + n)
        rej = {"chi": [], "boot": [], "naive": [], "sign": []}
        scales = []
        for _ in range(reps):
            x = rng.standard_normal(n)
            d, diag = one_rep(x, 0.0, rng)
            for k in rej:
                rej[k].append(d[k])
            scales.append(diag["n_var_boot"])
        boot_ratios.append({"n": n, "vals": scales})
        rows.append({"n": n, **{k: float(np.mean(v)) for k, v in rej.items()},
                     "boot_scale_median": float(np.median(scales))})
    res["exp3"] = {"reps": reps, "B": B, "rows": rows}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for k, c, lab in [("chi", RED, "chi2 极限"), ("boot", BLUE, "普通自助"),
                      ("naive", ORANGE, "一阶 t 近似"), ("sign", GREEN, "符号翻转")]:
        axes[0].plot(ns, [r[k] for r in rows], "o-", color=c, label=lab)
    axes[0].axhline(0.05, color="k", ls=":", lw=1.2)
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("样本量 n")
    axes[0].set_ylabel("零假设拒绝率")
    axes[0].set_title("退化 U 检验：只有 chi2 与符号翻转守住 5%")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25, which="both")
    axes[1].plot(ns, [r["boot_scale_median"] for r in rows], "o-", color=BLUE, label="自助 n·Var(U*-U) 中位数")
    axes[1].axhline(2.0, color=RED, ls="--", lw=2, label="退化极限方差 2")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel("样本量 n")
    axes[1].set_ylabel("自助尺度")
    axes[1].set_title("自助自己估出的尺度随机漂移")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_null_rejection.png"), dpi=140)
    plt.close(fig)


def exp4(res):
    """自助分布 vs 真实零分布：同一批样本上的形状对比。"""
    rng = np.random.default_rng(SEED + 41)
    n = 200
    x = rng.standard_normal(n)
    idx = rng.integers(0, n, size=(3000, n))
    ub = ustat(x[idx], 0.0)
    u = ustat(x, 0.0)
    bd = n * (ub - u)
    truth = []
    rng2 = np.random.default_rng(SEED + 42)
    for _ in range(3000):
        truth.append(n * ustat(rng2.standard_normal(n), 0.0))
    truth = np.array(truth)
    res["exp4"] = {"n": n, "obs_nu": float(n * u),
                   "boot_p95": float(np.quantile(bd, 0.95)),
                   "boot_sd": float(np.std(bd)),
                   "truth_p95": float(np.quantile(truth, 0.95)),
                   "truth_sd": float(np.std(truth))}
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.hist(truth, bins=60, density=True, alpha=0.5, color=RED, label="真实零分布 nU")
    ax.hist(bd, bins=60, density=True, alpha=0.5, color=BLUE, label="自助 n(U*-U)")
    ax.axvline(CHI95 - 1.0, color=GREEN, ls="--", lw=2, label="chi2 临界 2.841")
    ax.set_xlim(-12, 18)
    ax.set_xlabel("统计量取值")
    ax.set_ylabel("密度")
    ax.set_title("同一批数据上的自助分布与真实零分布（n=200）")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_bootstrap_shape.png"), dpi=140)
    plt.close(fig)


def exp5(res):
    """功效与对照：退化下 chi2 有效；非退化 c=1 时自助同样有效。"""
    reps, n = 500, 200
    deltas = [0.0, 0.05, 0.1, 0.2, 0.3]
    rows = []
    for c in [0.0, -1.0]:
        for d in deltas:
            rng = np.random.default_rng(SEED + 61 + int(c * 10) + int(d * 100))
            rej = {"chi": [], "boot": [], "sign": []}
            for _ in range(reps):
                x = d + rng.standard_normal(n)
                dd, _ = one_rep(x, c, rng)
                for k in rej:
                    rej[k].append(dd[k])
            rows.append({"c": c, "delta": d,
                         **{k: float(np.mean(v)) for k, v in rej.items()}})
    res["exp5"] = {"reps": reps, "n": n, "B": B, "rows": rows}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax, c, title in zip(axes, [0.0, -1.0], ["退化 c=0：chi2 检验有功效，自助越来越保守", "非退化 c=-1：两种校准都回到 5%"]):
        sub = [r for r in rows if r["c"] == c]
        methods = [("chi", RED, "chi2 极限 / 非退化正态近似"), ("boot", BLUE, "普通自助")]
        if c == 0.0:
            methods.append(("sign", GREEN, "符号翻转（对称零假设）"))
        for k, col, lab in methods:
            ax.plot([r["delta"] for r in sub], [r[k] for r in sub], "o-", color=col, label=lab)
        ax.axhline(0.05, color="k", ls=":", lw=1.2)
        ax.set_xlabel("真实均值平移 delta")
        ax.set_ylabel("拒绝率")
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_power_and_nondegenerate.png"), dpi=140)
    plt.close(fig)


def main():
    res = {"meta": {"seed": SEED, "B": B, "chi2_95_1df": CHI95}}
    exp1(res)
    exp2(res)
    exp3(res)
    exp4(res)
    exp5(res)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
