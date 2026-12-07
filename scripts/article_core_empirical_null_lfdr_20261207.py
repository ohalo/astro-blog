# -*- coding: utf-8 -*-
"""经验零假设与局部 FDR：把理论 N(0,1) 当成真零分布，大规模检验会系统性错。
自包含：numpy/scipy/matplotlib 即可运行；所有密度估计与错误发现率来自真实模拟。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from scipy.stats import norm
from scipy.ndimage import gaussian_filter1d

SEED = 20261207
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "empirical-null-local-fdr-calibration")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"
M = 12000
Q = 0.10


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


def central_matching(z, halfwidth=1.5, nbins=90, lo=-4.5, hi=4.5):
    """Efron 中心匹配：在中央区对 log 直方图做加权二次拟合。
    log f(z) = c + (delta/sigma^2) z - z^2/(2 sigma^2)。
    """
    counts, edges = np.histogram(z, bins=nbins, range=(lo, hi))
    centers = (edges[:-1] + edges[1:]) / 2
    sel = (np.abs(centers) <= halfwidth) & (counts > 3)
    if sel.sum() < 8:
        return 0.0, 1.0
    a, b, _ = np.polyfit(centers[sel], np.log(counts[sel]), 2,
                         w=np.sqrt(counts[sel]))
    if a >= 0:
        return 0.0, 1.0
    sigma = np.sqrt(-1.0 / (2.0 * a))
    delta = b * sigma ** 2
    return float(delta), float(sigma)


def storey_pi0(p, lam=0.5):
    return float(np.clip(np.mean(p > lam) / (1.0 - lam), 0.01, 1.0))


def bh_index(p, q):
    order = np.argsort(p)
    m = len(p)
    hits = np.where(p[order] <= q * np.arange(1, m + 1) / m)[0]
    return order[:hits[-1] + 1] if len(hits) else np.array([], dtype=int)


def local_fdr_curve(z, delta, sigma, pi0, grid, bw_bins=3.0, nbins=120):
    f0 = norm.pdf(grid, delta, sigma)
    counts, edges = np.histogram(z, bins=nbins, range=(-5.0, 6.0), density=True)
    centers = (edges[:-1] + edges[1:]) / 2
    step = centers[1] - centers[0]
    smooth = gaussian_filter1d(counts, sigma=bw_bins * step / step, mode="nearest")
    f = np.interp(grid, centers, smooth, left=smooth[0], right=smooth[-1])
    return pi0 * f0 / np.maximum(f, 1e-8), f, f0


def lfdr_index(lf, grid, q):
    ok = lf <= q
    if not ok[-1]:
        return None
    k = len(grid) - 1
    while k > 0 and ok[k - 1]:
        k -= 1
    return float(grid[k])


def one_run(delta, sigma, pi0, alt_mu, alt_sd, rng, halfwidth=1.5):
    nul = rng.random(M) < pi0
    z = np.empty(M)
    z[nul] = delta + sigma * rng.standard_normal(int(nul.sum()))
    z[~nul] = rng.normal(alt_mu, alt_sd, int((~nul).sum()))

    p_th = 1.0 - norm.cdf(z)
    dhat, shat = central_matching(z, halfwidth=halfwidth)
    p_em = 1.0 - norm.cdf((z - dhat) / shat)
    pi_th = storey_pi0(p_th)
    pi_em = storey_pi0(p_em)

    grid = np.linspace(-3.5, 5.5, 451)
    lf, fmix, f0hat = local_fdr_curve(z, dhat, shat, pi_em, grid)
    thr = lfdr_index(lf, grid, Q)

    out = {}
    for name, mask in [
        ("bh_theory", np.isin(np.arange(M), bh_index(p_th, Q))),
        ("bh_empirical", np.isin(np.arange(M), bh_index(p_em, Q))),
        ("lfdr", np.zeros(M, dtype=bool) if thr is None else (z >= thr)),
    ]:
        found = int(mask.sum())
        false = int((mask & nul).sum())
        true = int((mask & ~nul).sum())
        out[name] = dict(found=found, false=false,
                         fdr=false / found if found else 0.0,
                         power=true / int((~nul).sum()))
    out.update(dict(dhat=dhat, shat=shat, pi_th=pi_th, pi_em=pi_em,
                    thr=thr if thr is not None else float(grid[-1]),
                    z=z, nul=nul, grid=grid, lf=lf, fmix=fmix, f0hat=f0hat,
                    pi0=pi0, delta=delta, sigma=sigma))
    return out


def summarize(delta, sigma, pi0, nrep, seed0, halfwidth=1.5):
    rows = []
    for k in range(nrep):
        r = one_run(delta, sigma, pi0, 3.8, 1.0,
                    np.random.default_rng(seed0 + k), halfwidth)
        rows.append(r)
    g = lambda key, sub=None: np.array([r[key] if sub is None else r[key][sub] for r in rows])
    return dict(
        delta=delta, sigma=sigma, pi0=pi0, nrep=nrep,
        dhat=g("dhat").mean(), dhat_sd=g("dhat").std(ddof=1),
        shat=g("shat").mean(), shat_sd=g("shat").std(ddof=1),
        pi_th=g("pi_th").mean(), pi_em=g("pi_em").mean(),
        thr=g("thr").mean(),
        bh_theory_fdr=g("bh_theory", "fdr").mean(),
        bh_theory_power=g("bh_theory", "power").mean(),
        bh_empirical_fdr=g("bh_empirical", "fdr").mean(),
        bh_empirical_power=g("bh_empirical", "power").mean(),
        lfdr_fdr=g("lfdr", "fdr").mean(),
        lfdr_power=g("lfdr", "power").mean(),
        bh_theory_found=g("bh_theory", "found").mean(),
        bh_empirical_found=g("bh_empirical", "found").mean(),
        lfdr_found=g("lfdr", "found").mean(),
    )


def main():
    base = one_run(0.4, 1.3, 0.9, 3.8, 1.0, np.random.default_rng(SEED))
    # 零分布中心漂移扫描：理论 p 值失效的主战场
    d_list = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    dscan = [summarize(d, 1.3, 0.9, 90, SEED + 1000 * (i + 1)) for i, d in enumerate(d_list)]
    # 尺度错设扫描
    s_list = [1.0, 1.15, 1.3, 1.5]
    sscan = [summarize(0.4, s, 0.9, 90, SEED + 5000 * (i + 1)) for i, s in enumerate(s_list)]
    # 稀疏度扫描
    p_list = [0.7, 0.8, 0.9, 0.95]
    pscan = [summarize(0.4, 1.3, p, 90, SEED + 7000 * (i + 1)) for i, p in enumerate(p_list)]
    # 中心匹配窗口敏感性：窗口越宽，备择泄漏越多
    w_list = [0.8, 1.2, 1.5, 2.0, 2.5]
    wscan = [summarize(0.4, 1.3, 0.9, 60, SEED + 11000 * (i + 1), hw)
             for i, hw in enumerate(w_list)]

    res = {
        "design": dict(seed=SEED, m=M, q=Q, alt_mu=3.8, alt_sd=1.0, nrep=90,
                       central_halfwidth=1.5),
        "baseline": dict(
            delta=0.4, sigma=1.3, pi0=0.9,
            dhat=base["dhat"], shat=base["shat"],
            pi_th=base["pi_th"], pi_em=base["pi_em"], thr=base["thr"],
            **{f"{k}_{s}": base[k][s] for k in
               ("bh_theory", "bh_empirical", "lfdr") for s in ("found", "false", "fdr", "power")},
        ),
        "delta_scan": dscan, "sigma_scan": sscan,
        "pi0_scan": pscan, "window_scan": [{**r, "halfwidth": w} for r, w in zip(wscan, w_list)],
    }
    # 图 4 需要的曲线
    res["curve"] = dict(grid=base["grid"].tolist(),
                        lfdr=base["lf"].tolist(),
                        fmix=base["fmix"].tolist(),
                        f0hat=base["f0hat"].tolist(),
                        thr=base["thr"])
    # 图 1 需要的单次样本 z
    res["sample"] = dict(z=base["z"].tolist(), nul=base["nul"].astype(int).tolist(),
                         dhat=base["dhat"], shat=base["shat"])

    # 图 1：理论零与真实零错位
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    zz = np.linspace(-3.5, 5.0, 500)
    ax.hist(base["z"], bins=90, range=(-4, 5), density=True, color="#cbd5e0", label="12000 个 z 统计量")
    ax.plot(zz, norm.pdf(zz), color=RED, lw=2, label="理论零 N(0,1)")
    ax.plot(zz, 0.9 * norm.pdf(zz, 0.4, 1.3) + 0.1 * norm.pdf(zz, 3.8, 1.0),
            color=BLUE, lw=2, label="真实混合分布")
    ax.plot(zz, 0.9 * norm.pdf(zz, base["dhat"], base["shat"]), color=GREEN, ls="--",
            lw=2, label=f"中心匹配：delta={base['dhat']:.2f}, sigma={base['shat']:.2f}")
    ax.axvline(1.645, color=ORANGE, ls=":", label="理论 p<0.05 阈值")
    ax.set_xlabel("z 统计量")
    ax.set_ylabel("密度")
    ax.set_title("零分布右移 0.4、放大 1.3 倍：理论阈值放进太多真零")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_null_mismatch.png"), dpi=140)
    plt.close(fig)

    # 图 2：FDR 控制
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ds = [r["delta"] for r in dscan]
    for key, col, lab in [("bh_theory_fdr", RED, "理论零 + BH"),
                          ("bh_empirical_fdr", BLUE, "经验零 + BH"),
                          ("lfdr_fdr", GREEN, "局部 FDR")]:
        axes[0].plot(ds, [r[key] for r in dscan], "o-", color=col, label=lab)
    axes[0].axhline(Q, color="k", ls="--", label="名义 q=0.10")
    axes[0].set_xlabel("真实零分布中心 delta")
    axes[0].set_ylabel("实际 FDR")
    axes[0].set_title("错用理论零：FDR 随中心漂移失控")
    for key, col, lab in [("bh_theory_power", RED, "理论零 + BH"),
                          ("bh_empirical_power", BLUE, "经验零 + BH"),
                          ("lfdr_power", GREEN, "局部 FDR")]:
        axes[1].plot(ds, [r[key] for r in dscan], "o-", color=col, label=lab)
    axes[1].set_xlabel("真实零分布中心 delta")
    axes[1].set_ylabel("功效")
    axes[1].set_title("控制住 FDR 的代价：功效曲线")
    for a in axes:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_fdr_control.png"), dpi=140)
    plt.close(fig)

    # 图 3：参数与 pi0 估计
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axes[0].plot(ds, [r["dhat"] for r in dscan], "o-", color=BLUE, label="估计 delta")
    axes[0].plot(ds, ds, color="k", ls="--", label="真值")
    axes[0].set_xlabel("真实 delta")
    axes[0].set_ylabel("中心匹配 delta")
    axes[0].set_title("中心漂移能被估出来")
    axes[1].plot(ds, [r["shat"] for r in dscan], "o-", color=ORANGE, label="估计 sigma")
    axes[1].axhline(1.3, color="k", ls="--", label="真值 1.3")
    axes[1].set_xlabel("真实 delta")
    axes[1].set_ylabel("中心匹配 sigma")
    axes[1].set_title("尺度被备择尾部轻微抬高")
    for a in axes:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_parameter_estimation.png"), dpi=140)
    plt.close(fig)

    # 图 4：局部 FDR 曲线
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    grid = np.array(res["curve"]["grid"])
    ax.plot(grid, res["curve"]["lfdr"], color=PURPLE, lw=2, label="local FDR")
    ax.axhline(Q, color="k", ls="--", label="q=0.10")
    ax.axvline(base["thr"], color=GREEN, ls=":", label=f"拒绝阈值 z={base['thr']:.2f}")
    ax.set_xlim(-1.5, 5.0)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("z 统计量")
    ax.set_ylabel("局部假发现概率")
    ax.set_title("局部 FDR 随 z 连续下降：不是一刀切阈值")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_local_fdr_curve.png"), dpi=140)
    plt.close(fig)

    # 图 5：pi0 估计与中心窗口敏感性
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ps = [r["pi0"] for r in pscan]
    axes[0].plot(ps, [r["pi_th"] for r in pscan], "o-", color=RED, label="理论 p 的 Storey 估计")
    axes[0].plot(ps, [r["pi_em"] for r in pscan], "o-", color=BLUE, label="经验 p 的 Storey 估计")
    axes[0].plot(ps, ps, color="k", ls="--", label="真值")
    axes[0].set_xlabel("真实 pi0")
    axes[0].set_ylabel("估计 pi0")
    axes[0].set_title("零分布错位时 pi0 估计跟着歪")
    ws = [r["halfwidth"] for r in res["window_scan"]]
    axes[1].plot(ws, [r["dhat"] for r in wscan], "o-", color=BLUE, label="估计 delta")
    axes[1].plot(ws, [r["shat"] for r in wscan], "o-", color=ORANGE, label="估计 sigma")
    axes[1].axhline(0.4, color=BLUE, ls=":", lw=1)
    axes[1].axhline(1.3, color=ORANGE, ls=":", lw=1)
    axes[1].set_xlabel("中心匹配窗口半宽")
    axes[1].set_ylabel("估计值")
    axes[1].set_title("窗口放宽：备择泄漏进来")
    for a in axes:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_pi0_and_window.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
