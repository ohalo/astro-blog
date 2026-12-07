# -*- coding: utf-8 -*-
"""面板截面相关下 t 检验的假象：实体聚类无能为力，Driscoll-Kraay 也要 T 够长才生效。
自包含：numpy + matplotlib 即可运行；所有拒绝率来自共同随机数蒙特卡洛。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np

SEED = 20261207
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "driscoll-kraay-panel-hac-standard-errors")
os.makedirs(OUT, exist_ok=True)
METHODS = ["iid", "white", "cluster_entity", "cluster_time", "driscoll_kraay"]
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


def bandwidth(T):
    """Hansen-Hodrick 规则 L=floor(4*(T/100)^(2/9))。"""
    return max(1, int(np.floor(4.0 * (T / 100.0) ** (2.0 / 9.0))))


def ar1(T, rho, rng):
    out = np.empty(T)
    out[0] = rng.standard_normal()
    for t in range(1, T):
        out[t] = rho * out[t - 1] + np.sqrt(1.0 - rho_f_safe(rho) ** 2) * rng.standard_normal()
    return out


def rho_f_safe(rho):
    return min(max(rho, -0.999), 0.999)


def one_panel(N, T, rho_f, beta, endog, rng, L=None):
    """生成一帧面板并返回五种标准误下的 t 值（H0: beta=0）与点估计。"""
    f = ar1(T, rho_f, rng)
    g = ar1(T, 0.6, rng)                       # 回归元里的共同时间成分，与 f 独立
    gamma = 1.0 + 0.5 * rng.standard_normal(N)  # 因子载荷异质
    lam = 0.7 + 0.3 * rng.standard_normal(N)
    x = np.empty((N, T))
    x[:, 0] = rng.standard_normal(N)
    for t in range(1, T):
        x[:, t] = 0.5 * x[:, t - 1] + lam * g[t] + rng.standard_normal(N)
    if endog:
        x = x + endog * gamma[:, None] * f[None, :]
    alpha = rng.standard_normal(N)
    eps = gamma[:, None] * f[None, :] + 0.5 * rng.standard_normal((N, T))
    y = beta * x + alpha[:, None] + eps

    xd = x - x.mean(axis=1, keepdims=True)
    yd = y - y.mean(axis=1, keepdims=True)
    xtx = float(np.sum(xd ** 2))
    bh = float(np.sum(xd * yd) / xtx)
    e = yd - bh * xd
    s = xd * e                      # (N,T) 个体-时点得分
    St = s.sum(axis=0)              # (T,) 截面汇总得分
    n, k = N * T, N + 1
    c_ent = (N / (N - 1.0)) * ((n - 1.0) / (n - k))
    c_tim = (T / (T - 1.0)) * ((n - 1.0) / (n - k))

    v = {}
    v["iid"] = float(np.sum(e ** 2)) / (n - k) / xtx
    v["white"] = float(np.sum(xd ** 2 * e ** 2)) / xtx ** 2
    v["cluster_entity"] = c_ent * float(np.sum(s.sum(axis=1) ** 2)) / xtx ** 2
    v["cluster_time"] = c_tim * float(np.sum(St ** 2)) / xtx ** 2
    if L is None:
        L = bandwidth(T)
    lr = float(np.sum(St ** 2))
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        lr += 2.0 * w * float(np.sum(St[lag:] * St[:-lag]))
    v["driscoll_kraay"] = c_tim * lr / xtx ** 2
    return {m: bh / np.sqrt(v[m]) for m in METHODS}, bh


def monte(N, T, rho_f, beta, endog, reps, rng, L=None, crit=None):
    tvals = {m: np.empty(reps) for m in METHODS}
    betas = np.empty(reps)
    for r in range(reps):
        ts, bh = one_panel(N, T, rho_f, beta, endog, rng, L)
        betas[r] = bh
        for m in METHODS:
            tvals[m][r] = ts[m]
    out = {"size": {m: float(np.mean(np.abs(tvals[m]) > 1.96)) for m in METHODS},
           "crit95": {m: float(np.quantile(np.abs(tvals[m]), 0.95)) for m in METHODS},
           "beta_mean": float(betas.mean()), "beta_sd": float(betas.std(ddof=1))}
    if crit is not None:
        out["size_adj"] = {m: float(np.mean(np.abs(tvals[m]) > crit[m])) for m in METHODS}
    return out


def main():
    rng = np.random.default_rng(SEED)
    base = monte(50, 100, 0.6, 0.0, 0.0, 1000, rng)
    n_scan = [{**{"N": N}, **monte(N, 50, 0.6, 0.0, 0.0, 600, rng)}
              for N in [10, 20, 50, 100, 200]]
    rho_scan = [{**{"rho": r}, **monte(50, 100, r, 0.0, 0.0, 600, rng)}
                for r in [0.0, 0.3, 0.6, 0.9]]
    t_scan = [{**{"T": T, "L": bandwidth(T)}, **monte(50, T, 0.6, 0.0, 0.0, 600, rng)}
              for T in [20, 50, 100, 200, 400]]
    bw_scan = [{**{"L": L}, **monte(50, 100, 0.6, 0.0, 0.0, 600, rng, L=L)}
               for L in [0, 1, 2, 4, 8, 16, 24]]
    power = monte(50, 100, 0.6, 0.05, 0.0, 600, rng, crit=base["crit95"])
    endog = monte(50, 100, 0.6, 0.0, 0.5, 600, rng, crit=base["crit95"])
    res = {"base": base, "n_scan": n_scan, "rho_scan": rho_scan, "t_scan": t_scan,
           "bw_scan": bw_scan, "power": power, "endog": endog,
           "settings": {"seed": SEED, "reps_base": 1000, "reps_scan": 600,
                        "nominal": 0.05, "crit": 1.96, "L_T100": bandwidth(100),
                        "rho_g": 0.6, "phi_x": 0.5, "gam_mean": 1.0, "idio_sd": 0.5}}

    f = ar1(300, 0.6, rng)
    g = ar1(300, 0.6, rng)
    gamma = 1.0 + 0.5 * rng.standard_normal(60)
    lam = 0.7 + 0.3 * rng.standard_normal(60)
    panel = gamma[:, None] * f[None, :] + 0.5 * rng.standard_normal((60, 300))
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(f, color=RED, lw=1.2, label="误差共同因子 f_t")
    ax.plot(g, color=GREEN, lw=1.2, label="回归元共同因子 g_t")
    ax.plot(panel.mean(axis=0), color=BLUE, lw=1.2, label="60 个个体的误差截面均值")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("时间 t")
    ax.set_ylabel("冲击")
    ax.set_title(f"两个独立的 AR(1) 共同因子：截面均值标准差 {panel.mean(axis=0).std():.3f}")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_common_factors.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    xs = np.arange(len(METHODS))
    vals = [base["size"][m] for m in METHODS]
    bars = ax.bar(xs, vals, color=[RED, ORANGE, RED, GREEN, BLUE], alpha=0.85)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)
    ax.axhline(0.05, color="k", ls="--", lw=1.2, label="名义 5%")
    ax.set_xticks(xs)
    ax.set_xticklabels(["iid", "White", "实体聚类", "时间聚类", "DK"], fontsize=9)
    ax.set_ylabel("实际虚警率")
    ax.set_ylim(0, max(vals) * 1.2)
    ax.set_title(f"N=50、T=100、ρ=0.6：iid 虚警 {base['size']['iid']:.3f}，DK {base['size']['driscoll_kraay']:.3f}")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_size_comparison.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for m, col in [("cluster_entity", RED), ("driscoll_kraay", BLUE), ("cluster_time", GREEN)]:
        axes[0].plot([r["N"] for r in n_scan], [r["size"][m] for r in n_scan], "o-", color=col, label=m)
    axes[0].axhline(0.05, color="k", ls="--", lw=1)
    axes[0].set_xlabel("个体数 N（T=50 固定）")
    axes[0].set_ylabel("虚警率")
    axes[0].set_title(f"N 从 10 到 200：实体聚类 {n_scan[0]['size']['cluster_entity']:.3f}→{n_scan[-1]['size']['cluster_entity']:.3f}")
    for m, col in [("cluster_entity", RED), ("cluster_time", GREEN), ("driscoll_kraay", BLUE)]:
        axes[1].plot([r["rho"] for r in rho_scan], [r["size"][m] for r in rho_scan], "o-", color=col, label=m)
    axes[1].axhline(0.05, color="k", ls="--", lw=1)
    axes[1].set_xlabel("误差共同因子 AR(1) 持续性 ρ")
    axes[1].set_ylabel("虚警率")
    axes[1].set_title(f"时间聚类随 ρ 升到 {rho_scan[-1]['size']['cluster_time']:.3f}")
    for a in axes:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_n_and_rho_scan.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axes[0].plot([r["T"] for r in t_scan], [r["size"]["driscoll_kraay"] for r in t_scan],
                 "o-", color=BLUE, label="DK")
    axes[0].plot([r["T"] for r in t_scan], [r["size"]["cluster_time"] for r in t_scan],
                 "s--", color=GREEN, label="时间聚类")
    axes[0].axhline(0.05, color="k", ls="--", lw=1)
    axes[0].set_xlabel("时间长度 T（N=50 固定）")
    axes[0].set_ylabel("虚警率")
    axes[0].set_title(f"DK 随 T 从 {t_scan[0]['size']['driscoll_kraay']:.3f} 降到 {t_scan[-1]['size']['driscoll_kraay']:.3f}")
    axes[1].plot([r["L"] for r in bw_scan], [r["size"]["driscoll_kraay"] for r in bw_scan],
                 "o-", color=PURPLE, label="DK 虚警")
    axes[1].axhline(0.05, color="k", ls="--", lw=1)
    axes[1].set_xlabel("Bartlett 截断 L（T=100）")
    axes[1].set_ylabel("虚警率")
    axes[1].set_title(f"带宽扫描最低点 L={min(bw_scan, key=lambda r: r['size']['driscoll_kraay'])['L']}")
    for a in axes:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_t_and_bandwidth.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    xs = np.arange(len(METHODS))
    ax.bar(xs - 0.18, [power["size"][m] for m in METHODS], width=0.36,
           color=BLUE, alpha=0.85, label="β=0.05，1.96 临界值")
    ax.bar(xs + 0.18, [endog["size"][m] for m in METHODS], width=0.36,
           color=RED, alpha=0.85, label="β=0，共同因子同时进入 x")
    ax.axhline(0.05, color="k", ls="--", lw=1)
    ax.set_xticks(xs)
    ax.set_xticklabels(["iid", "White", "实体聚类", "时间聚类", "DK"], fontsize=9)
    ax.set_ylabel("拒绝率")
    ax.set_ylim(0, 1.05)
    ax.text(0.01, 0.95,
            f"β=0.05 的尺寸校正功效：DK {power['size_adj']['driscoll_kraay']:.3f}，"
            f"时间聚类 {power['size_adj']['cluster_time']:.3f}，"
            f"实体聚类 {power['size_adj']['cluster_entity']:.3f}",
            transform=ax.transAxes, fontsize=9, va="top")
    ax.set_title(f"内生时 β̂ 均值 {endog['beta_mean']:.3f}（真值 0）：没有一种标准误能修偏差")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_power_and_endogeneity.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
