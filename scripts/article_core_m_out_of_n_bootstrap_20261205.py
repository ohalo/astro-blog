# -*- coding: utf-8 -*-
"""m-out-of-n 自助在重尾分位数上的一致性、区间口径、指数 b 与尾参数边界。
自包含：numpy/matplotlib 即可运行；固定随机流；输出 5 张真实图与 results.json。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np

SEED = 20261205
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "m-out-of-n-bootstrap-tail-quantile")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"


def true_q(p, alpha):
    return float((1.0 - p) ** (-1.0 / alpha))


def draw(rng, n, alpha):
    """Pareto(alpha, xm=1)：P(X<=x)=1-x^-alpha，x>=1。"""
    return rng.random(n) ** (-1.0 / alpha)


def boot_quantiles(xs, m, p, B, rng):
    """从经验分布抽 B 个容量 m 的样本，返回其 p 分位数。
    用多项计数 + 搜索第 ceil(pm) 个次序统计量，避免真正复制 m*B 个样本。"""
    n = len(xs)
    counts = rng.multinomial(m, np.full(n, 1.0 / n), size=B)
    k = int(np.ceil(p * m))
    idx = np.argmax(np.cumsum(counts, axis=1) >= k, axis=1)
    return xs[idx]


def one_sample(x, p, B, specs, rng, theta):
    xs = np.sort(x)
    n = len(xs)
    kn = int(np.ceil(p * n))
    that = float(xs[kn - 1])
    out = {}
    for label, m in specs:
        qb = boot_quantiles(xs, m, p, B, rng)
        lo_b = 2.0 * that - float(np.quantile(qb, 0.975))
        hi_b = 2.0 * that - float(np.quantile(qb, 0.025))
        lo_p = float(np.quantile(qb, 0.025))
        hi_p = float(np.quantile(qb, 0.975))
        out[label] = {
            "cover_basic": bool(lo_b <= theta <= hi_b),
            "cover_percentile": bool(lo_p <= theta <= hi_p),
            "width_basic": hi_b - lo_b,
            "width_percentile": hi_p - lo_p,
            "theta_hat": that,
            "boot_mean": float(qb.mean()),
            "boot_sd": float(qb.std(ddof=1)),
            "center_basic": (lo_b + hi_b) / 2.0,
            "lo_basic": lo_b,
            "hi_basic": hi_b,
            "below_basic": bool(theta < lo_b),
            "above_basic": bool(theta > hi_b),
        }
    return out


def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    if isinstance(obj, (float, np.floating)) and not np.isfinite(obj):
        return None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


def main():
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "design": {"B": 180, "reps": 150, "n": 1600}}
    B, reps, n = 180, 150, 1600
    p = 0.99
    alpha = 2.5
    theta = true_q(p, alpha)

    # 1) 自助分布的尺度：重尾下 n-out-of-n 的 SD 明显低于真实抽样 SD
    m07 = int(n ** 0.70)
    m85 = int(n ** 0.85)
    specs_scale = [("full", n), ("m070", m07), ("m085", m85)]
    draws = []
    centers = {k: [] for k in ("full", "m070", "m085")}
    widths = {k: [] for k in ("full", "m070", "m085")}
    for _ in range(reps):
        x = draw(rng, n, alpha)
        o = one_sample(x, p, B, specs_scale, rng, theta)
        draws.append(o["full"]["theta_hat"])
        for k in centers:
            centers[k].append(o[k]["center_basic"] - theta)
            widths[k].append(o[k]["width_basic"])
    theta_sd = float(np.std(draws, ddof=1))
    sd_stat = {name: float(np.mean([one_sample(draw(rng, n, alpha), p, B, specs_scale, rng, theta)[name]["boot_sd"]
                                    for _ in range(40)])) for name in ("full", "m070", "m085")}
    center_bias = {k: float(np.mean(v)) for k, v in centers.items()}
    mean_width = {k: float(np.mean(v)) for k, v in widths.items()}
    res["scale"] = {"theta": theta, "theta_sd": theta_sd, "boot_sd": sd_stat,
                    "m070": m07, "m085": m85,
                    "center_bias": center_bias, "mean_width": mean_width,
                    "ratio_full": sd_stat["full"] / theta_sd,
                    "ratio_m085": sd_stat["m085"] / theta_sd}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    labels = ["n-out-of-n", f"m=n^0.70 ({m07})", f"m=n^0.85 ({m85})"]
    vals = [sd_stat[k] for k in ("full", "m070", "m085")]
    axes[0].bar(labels, vals, color=[RED, ORANGE, GREEN], width=0.55)
    axes[0].axhline(theta_sd, color="k", ls="--", lw=1.5, label=f"真实抽样 SD={theta_sd:.3f}")
    for i, v in enumerate(vals):
        axes[0].text(i, v * 1.02, f"{v:.3f}", ha="center", fontsize=9)
    axes[0].set_ylabel("自助分布 SD")
    axes[0].set_title("m 越小自助分布越宽")
    axes[0].legend(fontsize=9)
    wvals = [mean_width[k] for k in ("full", "m070", "m085")]
    axes[1].bar(labels, wvals, color=[RED, ORANGE, GREEN], width=0.55)
    axes[1].axhline(3.92 * theta_sd, color="k", ls="--", lw=1.2,
                    label=f"正态宽度 3.92×SD={3.92 * theta_sd:.3f}")
    for i, v in enumerate(wvals):
        axes[1].text(i, v * 1.02, f"{v:.3f}", ha="center", fontsize=9)
    axes[1].set_ylabel("基本型区间平均宽度")
    axes[1].set_title("m 变小靠更宽区间补回覆盖")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_bootstrap_scale.png"), dpi=135)
    plt.close(fig)

    # 2) 指数 b 扫描：覆盖与区间口径
    bs = [0.55, 0.65, 0.75, 0.85, 0.95, 1.00]
    bdata = {}
    for b in bs:
        m = n if b >= 1.0 else int(n ** b)
        specs = [("full", n), ("m", m)]
        cov = {"full_basic": [], "full_pct": [], "m_basic": [], "m_pct": []}
        tails = {"full_below": [], "full_above": [], "m_below": [], "m_above": []}
        wpct = []
        widths = []
        for _ in range(reps):
            o = one_sample(draw(rng, n, alpha), p, B, specs, rng, theta)
            cov["full_basic"].append(o["full"]["cover_basic"])
            cov["full_pct"].append(o["full"]["cover_percentile"])
            cov["m_basic"].append(o["m"]["cover_basic"])
            cov["m_pct"].append(o["m"]["cover_percentile"])
            widths.append(o["m"]["width_basic"])
            wpct.append(o["m"]["width_percentile"])
            tails["full_below"].append(o["full"]["below_basic"])
            tails["full_above"].append(o["full"]["above_basic"])
            tails["m_below"].append(o["m"]["below_basic"])
            tails["m_above"].append(o["m"]["above_basic"])
        bdata[str(b)] = {"m": m, "tail_count": m * (1 - p),
                         **{k: float(np.mean(v)) for k, v in cov.items()},
                         **{k: float(np.mean(v)) for k, v in tails.items()},
                         "mean_width_basic": float(np.mean(widths)),
                         "mean_width_percentile": float(np.mean(wpct))}
    res["b_scan"] = {"n": n, "p": p, "alpha": alpha, "reps": reps, "data": bdata}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    axes[0].plot(bs, [bdata[str(b)]["m_basic"] for b in bs], "o-", color=GREEN, label="m-out-of-n 基本型")
    axes[0].plot(bs, [bdata[str(b)]["m_pct"] for b in bs], "s-", color=ORANGE, label="m-out-of-n percentile")
    axes[0].plot(bs, [bdata[str(b)]["full_basic"] for b in bs], "d--", color=RED, lw=1.2, label="完整样本基本型")
    axes[0].axhline(0.95, color="k", ls=":", lw=1.2, label="名义 95%")
    axes[0].set_xlabel("指数 b（m=n^b）")
    axes[0].set_ylabel("覆盖率")
    axes[0].set_title("覆盖率：区间口径与 m 共同决定")
    axes[1].plot(bs, [bdata[str(b)]["mean_width_basic"] for b in bs], "o-", color=BLUE)
    axes[1].set_xlabel("指数 b（m=n^b）")
    axes[1].set_ylabel("基本型区间平均宽度")
    axes[1].set_title("m 越小区间越宽：精度付出代价")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_exponent_coverage.png"), dpi=135)
    plt.close(fig)

    # 3) b 与尾部样本数：覆盖对 m 的 U 形依赖
    fig, ax = plt.subplots(figsize=(8, 4.5))
    tc = [bdata[str(b)]["tail_count"] for b in bs]
    ax.plot(tc, [bdata[str(b)]["m_basic"] for b in bs], "o-", color=GREEN)
    ax.axhline(0.95, color="k", ls=":", lw=1.2)
    for b, x, y in zip(bs, tc, [bdata[str(b)]["m_basic"] for b in bs]):
        ax.annotate(f"b={b:.2f}", (x, y), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set_xlabel("重抽样本中期望尾样本数 m(1−p)")
    ax.set_ylabel("基本型覆盖率")
    ax.set_title("基本型覆盖：m 太小过宽保守、m 太大欠覆盖")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_tail_count.png"), dpi=135)
    plt.close(fig)

    # 4) 尾指数边界
    alphas = [1.8, 2.2, 2.5, 3.0, 4.0, 8.0]
    adata = {}
    bfix = 0.85
    mfix = int(n ** bfix)
    for a0 in alphas:
        th0 = true_q(p, a0)
        cov = {"full": [], "m": []}
        for _ in range(reps):
            o = one_sample(draw(rng, n, a0), p, B, [("full", n), ("m", mfix)], rng, th0)
            cov["full"].append(o["full"]["cover_basic"])
            cov["m"].append(o["m"]["cover_basic"])
        adata[str(a0)] = {"theta": th0, "full": float(np.mean(cov["full"])), "m": float(np.mean(cov["m"]))}
    res["alpha_scan"] = {"b": bfix, "m": mfix, "reps": reps, "data": adata}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(alphas, [adata[str(a0)]["full"] for a0 in alphas], "o-", color=RED, label="完整样本基本型")
    ax.plot(alphas, [adata[str(a0)]["m"] for a0 in alphas], "s-", color=GREEN, label="m-out-of-n 基本型")
    ax.axhline(0.95, color="k", ls=":", lw=1.2, label="名义 95%")
    ax.set_xlabel("Pareto 尾指数 α（越小尾越重）")
    ax.set_ylabel("覆盖率")
    ax.set_title("各尾指数下 m-out-of-n 基本型都更接近名义覆盖")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_tail_index.png"), dpi=135)
    plt.close(fig)

    # 5) 分位水平 p 与 b 的交互
    ps = [0.90, 0.95, 0.99, 0.995]
    pdata = {}
    for p0 in ps:
        th0 = true_q(p0, alpha)
        cov = {"full": [], "m85": [], "m75": []}
        m75 = int(n ** 0.75)
        for _ in range(reps):
            o = one_sample(draw(rng, n, alpha), p, B,
                           [("full", n), ("m85", mfix), ("m75", m75)], rng, th0) if p0 == p else None
            if o is None:
                # 同一批样本需按目标 p 重新计算分位数，故显式重画
                o = one_sample(draw(rng, n, alpha), p0, B,
                               [("full", n), ("m85", mfix), ("m75", m75)], rng, th0)
            for k in cov:
                cov[k].append(o[k]["cover_basic"])
        pdata[str(p0)] = {k: float(np.mean(v)) for k, v in cov.items()}
    res["p_scan"] = {"alpha": alpha, "n": n, "reps": reps, "m85": mfix, "m75": m75, "data": pdata}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(ps))
    ax.bar(x - 0.25, [pdata[str(p0)]["full"] for p0 in ps], 0.25, color=RED, label="完整样本")
    ax.bar(x, [pdata[str(p0)]["m85"] for p0 in ps], 0.25, color=GREEN, label="m=n^0.85")
    ax.bar(x + 0.25, [pdata[str(p0)]["m75"] for p0 in ps], 0.25, color=BLUE, label="m=n^0.75")
    ax.axhline(0.95, color="k", ls=":", lw=1.2)
    ax.set_xticks(x, [str(v) for v in ps])
    ax.set_xlabel("目标分位 p")
    ax.set_ylabel("基本型覆盖率")
    ax.set_title("p 越靠近 1，越需要更小的 m（本 DGP 下 0.75 优于 0.85）")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_quantile_level.png"), dpi=135)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
