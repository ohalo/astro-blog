# -*- coding: utf-8 -*-
"""五种已实现波动率估计器在同一条含噪价格上的选择图.

DGP：有效对数价格是布朗运动（当日积分波动 IV 固定），叠加 iid 微观结构噪声，
可选跳跃层与 MA(1) 相关噪声。五种估计：RV、稀疏 RV、TSRV、Parzen 已实现核、
三角预平均。全部估计只用当日观测价格，噪声二阶矩由收益率一阶自协方差估计。

五组实验：采样密度 n 扫描、噪声量级 η 扫描、跳跃污染、相关噪声与核带宽、
共同随机数下的配对 RMSE。图与 results.json 写到
public/images/realized-volatility-noise-bias-sampling/。
"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "realized-volatility-noise-bias-sampling")
os.makedirs(OUT, exist_ok=True)

SEED = 20261212
IV = 0.0004
DAYS = 300
BLUE, RED, GREEN, ORANGE, PURPLE, GRAY = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1", "#4a5568"


def generate(n, eta, seed, n_jump=0, jump_size=0.01, ma_rho=0.0):
    """生成一条日内观测价格。有效价格 IV 固定；返回 (价格, 有效价格)。"""
    rng = np.random.default_rng(seed)
    inc = rng.standard_normal(n) * math.sqrt(IV / n)
    eff = np.concatenate([[0.0], np.cumsum(inc)])
    if n_jump > 0:
        idx = rng.choice(np.arange(1, n + 1), size=n_jump, replace=False)
        signs = rng.choice([-1.0, 1.0], size=n_jump)
        for at, sg in zip(idx, signs):
            eff[at:] += jump_size * sg
    w = rng.standard_normal(n + 1)
    if abs(ma_rho) > 1e-12:
        eps = np.empty(n + 1)
        eps[0] = w[0]
        eps[1:] = ma_rho * w[:-1] + math.sqrt(1.0 - ma_rho**2) * w[1:]
        eps *= eta
    else:
        eps = w * eta
    return eff + eps, eff


def eta2_from_r(r):
    """微观结构噪声方差：收益一阶自协方差为 −η²。"""
    return max(0.0, -float(np.mean(r[1:] * r[:-1])))


def rv(p):
    r = np.diff(p)
    return float(r @ r)


def rv_sparse(p):
    """单尺度稀疏 RV：步长 K 的非重叠收益平方和，期望 IV + 2nη²/K。"""
    n = len(p) - 1
    K = max(2, int(round(math.sqrt(n))))
    d = np.diff(p[::K])
    return float(d @ d)


def tsrv(p):
    """两尺度：子采样稀疏和乘 K²/n，减 K 倍全样本 RV/n 的噪声平台。"""
    n = len(p) - 1
    K = max(2, min(int(round(n ** (2.0 / 3.0))), n // 4))
    r = np.diff(p)
    sparse = 0.0
    used = 0
    for k in range(K):
        q = p[k::K]
        cnt = len(q) - 1
        if cnt < 2:
            continue
        d = np.diff(q)
        sparse += float(d @ d) * (n / (K * cnt))
        used += 1
    if used == 0:
        return float(r @ r)
    sparse /= used
    return (K / (K - 1.0)) * (sparse - float(r @ r) / K)


def realized_kernel(p, H=2):
    """归一化三角核：γ0 + 2Σ w_h γ_h，w_h = (H+1−h)/H 保证 w_1=1。"""
    r = np.diff(p)
    out = float(r @ r)
    for h in range(1, min(H, len(r) - 1) + 1):
        w = (H + 1.0 - h) / H
        out += 2.0 * w * float(r[h:] @ r[:-h])
    return out


def preaverage(p):
    """三角预平均：减去由噪声一阶差分估计出的偏差项。"""
    r = np.diff(p)
    n = len(r)
    K = max(4, min(int(round(math.sqrt(n))), n // 3))
    if K < 4:
        return float(r @ r)
    j = np.arange(1, K)
    g = np.minimum(j / K, 1.0 - j / K)
    psi = float(g @ g) / K
    dg = np.concatenate([[g[0]], np.diff(g), [-g[-1]]])
    phi = float(dg @ dg) / K
    if psi <= 1e-12:
        return float(r @ r)
    s = np.convolve(r, g[::-1], mode="valid")
    m = len(s)
    if m == 0:
        return float(r @ r)
    return n * (float(s @ s) / (m * K * psi) - eta2_from_r(r) * phi / psi)


def truncated_rv(p, c=4.0):
    r = np.diff(p)
    scale = 1.4826 * np.median(np.abs(r - np.median(r)))
    if scale <= 0:
        return float(r @ r)
    keep = np.abs(r) < c * scale
    return float(r[keep] @ r[keep])


def all_estimates(p, H=2):
    return {
        "rv": rv(p),
        "sparse": rv_sparse(p),
        "tsrv": tsrv(p),
        "kernel": realized_kernel(p, H),
        "preavg": preaverage(p),
        "rv_trunc": truncated_rv(p),
    }


def stats(vals):
    a = np.asarray(vals)
    return {
        "bias": round(float(np.mean(a) / IV - 1.0), 6),
        "rmse": round(float(np.sqrt(np.mean((a - IV) ** 2)) / IV), 6),
        "median": round(float(np.median(a) / IV), 6),
    }


def exp1():
    ns = [20, 50, 100, 200, 500, 1000, 2000, 4000]
    eta = 0.0004
    out = {"ns_grid": ns, "eta_grid": eta}
    for name in ("rv", "sparse", "tsrv", "kernel", "preavg"):
        out[name] = []
    for n in ns:
        acc = {k: [] for k in ("rv", "sparse", "tsrv", "kernel", "preavg")}
        for d in range(DAYS):
            p, _ = generate(n, eta, SEED + 7919 * d)
            e = all_estimates(p)
            for k in acc:
                acc[k].append(e[k])
        for k in acc:
            out[k].append(stats(acc[k])["bias"])
    return out


def exp2():
    etas = [0.0, 0.0001, 0.0002, 0.0004, 0.0008, 0.0016, 0.0032]
    n = 1000
    out = {"eta_levels": etas, "n_fixed": n}
    for name in ("rv", "sparse", "tsrv", "kernel", "preavg"):
        out[name] = []
    for eta in etas:
        acc = {k: [] for k in ("rv", "sparse", "tsrv", "kernel", "preavg")}
        for d in range(DAYS):
            p, _ = generate(n, eta, SEED + 100000 + 7919 * d)
            e = all_estimates(p)
            for k in acc:
                acc[k].append(e[k])
        for k in acc:
            out[k].append(stats(acc[k])["bias"])
    return out


def exp3():
    out = {"jumps_per_day": [0, 1, 2, 4], "rv": [], "rv_trunc": [], "tsrv": [], "preavg": [], "kernel": []}
    n, eta, js = 1000, 0.0004, 0.012
    for nj in out["jumps_per_day"]:
        acc = {k: [] for k in ("rv", "rv_trunc", "tsrv", "preavg", "kernel")}
        for d in range(DAYS):
            p, _ = generate(n, eta, SEED + 200000 + 7919 * d, n_jump=nj, jump_size=js)
            e = all_estimates(p)
            for k in acc:
                acc[k].append(e[k])
        for k in acc:
            out[k].append(stats(acc[k])["median"])
    return out


def exp4():
    """相关噪声下核带宽的作用：MA(1) 噪声的 lag2 交叉项不再为零。"""
    out = {"rho": [-0.6, -0.3, 0.0, 0.3, 0.6], "kernel_h1": [], "kernel_h2": [], "kernel_h5": [], "kernel_h10": [], "tsrv": [], "preavg": []}
    n, eta = 1000, 0.0004
    for rho in out["rho"]:
        acc = {k: [] for k in ("kernel_h1", "kernel_h2", "kernel_h5", "kernel_h10", "tsrv", "preavg")}
        for d in range(DAYS):
            p, _ = generate(n, eta, SEED + 300000 + 7919 * d, ma_rho=rho)
            e = all_estimates(p, H=2)
            acc["kernel_h1"].append(realized_kernel(p, 1))
            acc["kernel_h2"].append(e["kernel"])
            acc["kernel_h5"].append(realized_kernel(p, 5))
            acc["kernel_h10"].append(realized_kernel(p, 10))
            acc["tsrv"].append(e["tsrv"])
            acc["preavg"].append(e["preavg"])
        for k in acc:
            out[k].append(stats(acc[k])["bias"])
    return out


def exp5():
    """共同随机数配对：同一批日内价格上逐日比较，给出差值均值与标准误。"""
    n, eta = 1000, 0.0004
    names = ("rv", "sparse", "tsrv", "kernel", "preavg")
    acc = {k: [] for k in names}
    for d in range(DAYS):
        p, _ = generate(n, eta, SEED + 400000 + 7919 * d)
        e = all_estimates(p)
        for k in names:
            acc[k].append(e[k])
    out = {"n_main": n, "eta_main": eta, "iv_main": IV, "summary": {}, "paired": {}}
    for k in names:
        out["summary"][k] = stats(acc[k])
    for k in names:
        if k == "rv":
            continue
        diff = np.asarray(acc[k]) - np.asarray(acc["rv"])
        out["paired"][f"{k}_minus_rv"] = {
            "mean": round(float(np.mean(diff)), 9),
            "se": round(float(np.std(diff, ddof=1) / math.sqrt(len(diff))), 9),
            "t": round(float(np.mean(diff) / (np.std(diff, ddof=1) / math.sqrt(len(diff)))), 4),
            "win_rate": round(float(np.mean(np.abs(np.asarray(acc[k]) - IV) < np.abs(np.asarray(acc["rv"]) - IV))), 6),
        }
    return out


def fig1(res):
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    x = res["ns_grid"]
    for k, c, lb in (("rv", RED, "RV 全采样"), ("sparse", ORANGE, "稀疏 RV"), ("tsrv", BLUE, "TSRV"), ("kernel", GREEN, "已实现核 H=2"), ("preavg", PURPLE, "预平均")):
        ax.plot(x, res[k], marker="o", ms=4, label=lb, color=c, lw=1.7)
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_xscale("log"); ax.set_xticks(x); ax.set_xticklabels([str(v) for v in x], fontsize=8)
    ax.set_xlabel("每日采样点数 n（对数轴）")
    ax.set_ylabel("相对偏差")
    ax.set_title("采样越密，RV 越爆炸；抗噪估计器各自稳住", fontsize=11)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "fig1_sampling_grid.png")
    fig.savefig(p); plt.close(fig); return p


def fig2(res):
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    x = res["eta_levels"]
    for k, c, lb in (("rv", RED, "RV"), ("sparse", ORANGE, "稀疏 RV"), ("tsrv", BLUE, "TSRV"), ("kernel", GREEN, "已实现核"), ("preavg", PURPLE, "预平均")):
        ax.plot(x, res[k], marker="o", ms=4, label=lb, color=c, lw=1.7)
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_xlabel("微观结构噪声标准差 η")
    ax.set_ylabel("相对偏差")
    ax.set_title("固定 n=1000：噪声抬升时哪些估计器先崩", fontsize=11)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "fig2_noise_level.png")
    fig.savefig(p); plt.close(fig); return p


def fig3(res):
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    x = res["jumps_per_day"]
    for k, c, lb in (("rv", RED, "RV"), ("rv_trunc", ORANGE, "截尾 RV"), ("tsrv", BLUE, "TSRV"), ("kernel", GREEN, "已实现核"), ("preavg", PURPLE, "预平均")):
        ax.plot(x, res[k], marker="o", ms=4, label=lb, color=c, lw=1.7)
    ax.axhline(1.0, color=GRAY, lw=1, ls="--")
    ax.set_xlabel("每日跳跃次数")
    ax.set_ylabel("IV 估计 / 真值（中位数）")
    ax.set_title("跳跃不是噪声：五种估计器一起被抬高", fontsize=11)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "fig3_jump_contamination.png")
    fig.savefig(p); plt.close(fig); return p


def fig4(res):
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    x = res["rho"]
    for k, c, lb in (("kernel_h1", GRAY, "核 H=1"), ("kernel_h2", BLUE, "核 H=2"), ("kernel_h5", GREEN, "核 H=5"), ("kernel_h10", ORANGE, "核 H=10"), ("preavg", PURPLE, "预平均")):
        ax.plot(x, res[k], marker="o", ms=4, label=lb, color=c, lw=1.7)
    ax.axhline(0, color=GRAY, lw=0.8, ls="--")
    ax.set_xlabel("微观结构噪声 MA(1) 系数 ρ")
    ax.set_ylabel("相对偏差")
    ax.set_title("噪声相关时带宽才真正起作用", fontsize=11)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "fig4_kernel_bandwidth.png")
    fig.savefig(p); plt.close(fig); return p


def fig5(res):
    names = ("rv", "sparse", "tsrv", "kernel", "preavg")
    xs = [res["summary"][k]["bias"] * 100 for k in names]
    ys = [res["summary"][k]["rmse"] * 100 for k in names]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for x, y, k in zip(xs, ys, names):
        ax.scatter(x, y, s=70)
        ax.annotate(k, (x, y), textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xlabel("相对偏差（%）")
    ax.set_ylabel("相对 RMSE（%）")
    ax.set_title("同一批 300 天：偏差与方差的取舍位置", fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "fig5_bias_variance_map.png")
    fig.savefig(p); plt.close(fig); return p


def main():
    e1, e2, e3, e4, e5 = exp1(), exp2(), exp3(), exp4(), exp5()
    res = {"exp1": e1, "exp2": e2, "exp3": e3, "exp4": e4, "exp5": e5}
    figs = [fig1(e1), fig2(e2), fig3(e3), fig4(e4), fig5(e5)]
    print("figs:", *figs, sep="\n  ")
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
