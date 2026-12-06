# -*- coding: utf-8 -*-
"""核 Stein  discrepancy 拟合优度检验：无归一化常数、带宽、功效与得分错设。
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
from scipy.stats import kstest

SEED = 20261206
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "kernel-stein-discrepancy-goodness-of-fit")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"
N = 200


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


def ks_u_v(x, score, h):
    """一维 IMQ 核的 Stein 核 U/V 统计量；U 排除对角，H0 下期望为 0。"""
    s = score(x)
    d = x[:, None] - x[None, :]
    b = 1.0 + d * d / h
    k = 1.0 / b
    dk = -2.0 * d / (h * b * b)
    ddk = -2.0 / (h * b * b) + 8.0 * d * d / (h * h * b ** 3)
    mat = s[:, None] * s[None, :] * k - s[:, None] * dk + s[None, :] * dk - ddk
    n = x.size
    u = (mat.sum() - np.trace(mat)) / (n * (n - 1))
    v = mat.sum() / (n * n)
    return float(u), float(v)


def normal_score(x):
    return -x


def quartic_score(x):
    return -(x ** 3)


def sample_quartic(rng, n, burn=800, thin=8, scale=1.4):
    """Metropolis 采样 p(x) ∝ exp(-x^4/4)，无需归一化常数。"""
    x = 0.0
    out = []
    lp = -(x ** 4) / 4.0
    for i in range(burn + n * thin):
        prop = x + scale * rng.standard_normal()
        lq = -(prop ** 4) / 4.0
        if np.log(rng.random()) < lq - lp:
            x, lp = prop, lq
        if i >= burn and (i - burn) % thin == 0:
            out.append(x)
    return np.asarray(out)


def draw_alternatives(rng):
    z = rng.standard_normal(N)
    mix = np.where(rng.random(N) < 0.5, -1.2, 1.2) + 0.6 * rng.standard_normal(N)
    mix /= np.sqrt(1.44 + 0.36)
    return {
        "null": z,
        "shift": z + 0.30,
        "scale": 1.30 * z,
        "t3": rng.standard_t(3, N) / np.sqrt(3.0),
        "mixture": mix,
    }


def main():
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "n": N}

    # 实验一：U 统计无偏、V 统计有正偏（对角线自相关）
    reps1 = 450
    us, vs = [], []
    for _ in range(reps1):
        x = rng.standard_normal(N)
        u, v = ks_u_v(x, normal_score, 0.5)
        us.append(u)
        vs.append(v)
    us, vs = np.asarray(us), np.asarray(vs)
    res["unbiasedness"] = {
        "reps": reps1, "h": 0.5,
        "u_mean": float(us.mean()), "u_sd": float(us.std(ddof=1)),
        "v_mean": float(vs.mean()), "v_sd": float(vs.std(ddof=1)),
        "u_95": float(np.quantile(us, 0.95)), "v_95": float(np.quantile(vs, 0.95)),
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].hist(us, bins=30, color=BLUE, alpha=0.8)
    axes[0].axvline(0, color="k", ls="--", lw=1.3)
    axes[0].axvline(us.mean(), color=RED, lw=1.5, label=f"均值 {us.mean():.5f}")
    axes[0].set_title("U 统计：H0 下围绕 0")
    axes[1].hist(vs, bins=30, color=ORANGE, alpha=0.8)
    axes[1].axvline(0, color="k", ls="--", lw=1.3)
    axes[1].axvline(vs.mean(), color=RED, lw=1.5, label=f"均值 {vs.mean():.5f}")
    axes[1].set_title("V 统计：对角项带来正偏")
    for a in axes:
        a.set_xlabel("统计量取值")
        a.set_ylabel("重复次数")
        a.legend(fontsize=9)
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_u_stat_null.png"), dpi=140)
    plt.close(fig)

    # 实验二：同一批随机数上比较 KSD、KS 与均值/方差 z 检验的功效
    h0 = 0.5
    reps2 = 500
    null_stats = []
    for _ in range(reps2):
        x = rng.standard_normal(N)
        null_stats.append(ks_u_v(x, normal_score, h0)[0])
    crit = float(np.quantile(null_stats, 0.95))
    names = ["null", "shift", "scale", "t3", "mixture"]
    hits = {k: {"ksd": 0, "ks": 0, "zmean": 0, "zvar": 0} for k in names}
    ks_crit = 1.3581 / np.sqrt(N)
    for _ in range(reps2):
        data = draw_alternatives(rng)
        for name, x in data.items():
            if ks_u_v(x, normal_score, h0)[0] > crit:
                hits[name]["ksd"] += 1
            if kstest(x, "norm").statistic > ks_crit:
                hits[name]["ks"] += 1
            if abs(x.mean()) * np.sqrt(N) > 1.96:
                hits[name]["zmean"] += 1
            if abs(np.var(x, ddof=1) - 1.0) * np.sqrt(N / 2.0) > 1.96:
                hits[name]["zvar"] += 1
    power = {k: {m: v[m] / reps2 for m in v} for k, v in hits.items()}
    res["power"] = {"h": h0, "reps": reps2, "critical_95": crit,
                    "ks_critical": float(ks_crit), "rates": power}
    fig, ax = plt.subplots(figsize=(11, 4.6))
    xpos = np.arange(len(names))
    width = 0.2
    for i, (m, color) in enumerate((("ksd", BLUE), ("ks", RED), ("zmean", GREEN), ("zvar", ORANGE))):
        ax.bar(xpos + (i - 1.5) * width, [power[n][m] for n in names], width,
               color=color, label=m)
    ax.axhline(0.05, color="k", ls=":", lw=1)
    ax.set_xticks(xpos, ["正态(H0)", "均值+0.3", "尺度×1.3", "t3 同方差", "双峰同方差"])
    ax.set_ylabel("5% 水平下拒绝率")
    ax.set_title("同一批样本上四种检验的功效：KSD 不靠均值或方差取胜")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_power_compare.png"), dpi=140)
    plt.close(fig)

    # 实验三：IMQ 带宽扫描——带宽决定检验能看见多远的偏离
    hs = [0.05, 0.2, 0.5, 1.5, 5.0, 20.0]
    reps3 = 320
    bw = {}
    for h in hs:
        nulls = np.array([ks_u_v(rng.standard_normal(N), normal_score, h)[0]
                          for _ in range(reps3)])
        c3 = float(np.quantile(nulls, 0.95))
        row = {"critical": c3}
        for name in ["shift", "scale", "t3", "mixture"]:
            cnt = 0
            for _ in range(reps3):
                data = draw_alternatives(rng)
                if ks_u_v(data[name], normal_score, h)[0] > c3:
                    cnt += 1
            row[name] = cnt / reps3
        bw[str(h)] = row
    res["bandwidth_scan"] = {"reps": reps3, "rows": bw}
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for name, color in (("shift", GREEN), ("scale", RED), ("t3", ORANGE), ("mixture", PURPLE)):
        ax.plot(hs, [bw[str(h)][name] for h in hs], "o-", color=color, label=name)
    ax.axhline(0.05, color="k", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("IMQ 带宽 h")
    ax.set_ylabel("拒绝率")
    ax.set_title("带宽扫描：太小看不见尾部，太大方差失控")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_bandwidth.png"), dpi=140)
    plt.close(fig)

    # 实验四： quartic 目标只有得分，没有归一化常数；KSD 依然可做检验
    reps4 = 260
    quartic_null = []
    quartic_sd = []
    for _ in range(reps4):
        x = sample_quartic(rng, N)
        quartic_sd.append(float(np.std(x, ddof=1)))
        quartic_null.append(ks_u_v(x, quartic_score, 0.5)[0])
    c4 = float(np.quantile(quartic_null, 0.95))
    q_sd = float(np.mean(quartic_sd))
    q_alt, normal_wrong = [], []
    for _ in range(reps4):
        x = q_sd * rng.standard_normal(N)
        q_alt.append(ks_u_v(x, quartic_score, 0.5)[0])
        y = sample_quartic(rng, N)
        normal_wrong.append(ks_u_v(y, normal_score, 0.5)[0])
    res["quartic_unnormalized"] = {
        "reps": reps4, "h": 0.5, "target_sd": q_sd, "critical": c4,
        "null_reject": float(np.mean(np.asarray(quartic_null) > c4)),
        "power_vs_matched_normal": float(np.mean(np.asarray(q_alt) > c4)),
        "normal_score_reject_on_quartic": float(np.mean(np.asarray(normal_wrong) > c4)),
        "mean_stat_null": float(np.mean(quartic_null)),
        "mean_stat_alt": float(np.mean(q_alt)),
    }
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.hist(quartic_null, bins=25, color=BLUE, alpha=0.75, label="quartic H0")
    ax.hist(q_alt, bins=25, color=RED, alpha=0.65, label="等方差正态")
    ax.axvline(c4, color="k", ls="--", lw=1.4, label=f"95% 阈值 {c4:.4f}")
    ax.set_xlabel("KSD U 统计量（得分 -x³，无需归一化常数）")
    ax.set_ylabel("重复次数")
    ax.set_title("只用得分也能检验未归一化密度")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_unnormalized_target.png"), dpi=140)
    plt.close(fig)

    # 实验五：得分模型错设——把 N(0,sigma^2) 当成标准正态去检验
    sigmas = [1.0, 1.05, 1.10, 1.20, 1.30, 1.50]
    reps5 = 320
    rows5 = []
    for sg in sigmas:
        cnt = 0
        vals = []
        for _ in range(reps5):
            x = sg * rng.standard_normal(N)
            stat = ks_u_v(x, normal_score, 0.5)[0]
            vals.append(stat)
            cnt += stat > crit
        rows5.append({"sigma": sg, "reject_rate": cnt / reps5,
                      "mean_stat": float(np.mean(vals))})
    res["score_misspecification"] = {"reps": reps5, "null_critical_from_normal": crit,
                                     "rows": rows5}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].plot(sigmas, [r["reject_rate"] for r in rows5], "o-", color=RED)
    axes[0].axhline(0.05, color="k", ls=":", lw=1)
    axes[0].set_xlabel(r"真实标准差 $\sigma$（假设仍写 -x）")
    axes[0].set_ylabel("拒绝率")
    axes[0].set_title("得分错设：虚警迅速失控")
    axes[1].plot(sigmas, [r["mean_stat"] for r in rows5], "o-", color=PURPLE)
    axes[1].axhline(0, color="k", ls=":", lw=1)
    axes[1].set_xlabel(r"真实标准差 $\sigma$")
    axes[1].set_ylabel("KSD 统计量均值")
    axes[1].set_title("错设让 H0 下的期望不再为零")
    for a in axes:
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_score_misspecification.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
