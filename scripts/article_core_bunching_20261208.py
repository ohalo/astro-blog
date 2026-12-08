# -*- coding: utf-8 -*-
"""Bunching 在税收弯折处的弹性识别：本文所有数字的唯一来源。

脚本现场生成模拟数据（固定种子），做 5 组实验，把 5 张图画到
public/images/bunching-kink-elasticity-identification/，并把全部统计量写进
同目录 results.json，最后打印同一份 JSON 供校验器 exec 复跑比对。
"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 20261208
_MU = math.log(50000.0)
_SIGMA = 0.45
_T0 = 0.20
_HERE = os.path.dirname(os.path.abspath(__file__))
_OUT = os.path.join(os.path.dirname(_HERE), "public", "images",
                    "bunching-kink-elasticity-identification")
os.makedirs(_OUT, exist_ok=True)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, name), dpi=150)
    plt.close(fig)


def _draw(z, n, delta, elast, seed):
    """按弯折预算约束生成申报额；无弯折意愿落在 [zk, zU] 的人集中在 zk。"""
    rng = np.random.default_rng(seed)
    desired = np.exp(_MU + _SIGMA * rng.standard_normal(n))
    zk = math.exp(_MU)
    z_upper = zk / (1.0 - delta) ** elast
    out = desired.copy()
    mask = (desired >= zk) & (desired <= z_upper)
    out[mask] = zk
    return out, zk, z_upper


def _estimate(z, zk, z_upper, delta, bin_w=500.0):
    """反事实密度 + 弯折点超额质量，返回估计弹性与诊断量。

    关键点：聚集只是把 (zk, zU) 内的人搬到 zk，整段窗口人数守恒，
    因此超额质量只能算弯折点所在的那个 bin；把弹性反推回来时，
    密度要用整段 [zk, zU] 的平均反事实密度，而不是 zk 处的局部密度。
    """
    lo = zk - 8.0 * bin_w
    hi = z_upper + 12.0 * bin_w
    edges = np.arange(lo, hi + bin_w, bin_w)
    counts, _ = np.histogram(z, bins=edges)
    centers = (edges[:-1] + edges[1:]) / 2.0
    inside = (centers >= zk - 7.0 * bin_w) & (centers <= zk - 1.5 * bin_w)
    inside |= (centers >= z_upper + 2.5 * bin_w) & (centers <= z_upper + 10.0 * bin_w)
    # 无弯折时的申报额是对数正态：log 计数对 z 近似二次多项式。
    # 三次及以上会在 [zk, zU] 这段没有拟合点的区间里剧烈外推（实测把密度低估两个量级）。
    x = (centers[inside] - zk) / 1000.0
    y = np.log(np.maximum(counts[inside].astype(float), 1.0))
    coef = np.polyfit(x, y, 2)
    xx = (centers - zk) / 1000.0
    cf = np.exp(np.polyval(coef, xx))
    bunch = (centers >= zk) & (centers < zk + bin_w)
    window = (centers >= zk) & (centers < z_upper)
    excess = float((counts[bunch] - cf[bunch]).sum())
    expected = float(cf[bunch].sum())
    mean_dens = float(cf[window].mean()) / len(z) / bin_w
    width_hat = excess / (len(z) * mean_dens)
    elast_hat = -math.log(1.0 + width_hat / zk) / math.log(1.0 - delta)
    return dict(elast_hat=elast_hat, excess=excess, expected=expected,
                width_hat=width_hat, mean_dens=mean_dens, share=excess / len(z))


def exp1():
    """尖峰与反事实密度：估计出来的超额质量到底有多大。"""
    delta, elast, n = 0.25, 0.60, 160000
    z, zk, z_upper = _draw(np.empty(0), n, delta, elast, SEED)
    est = _estimate(z, zk, z_upper, delta)
    bin_w = 500.0
    edges = np.arange(zk - 15 * bin_w, zk + 45 * bin_w, bin_w)
    counts, _ = np.histogram(z, bins=edges)
    centers = (edges[:-1] + edges[1:]) / 2.0
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(centers / 1000.0, counts, color="#1f4e79", lw=1.2, label="申报额直方图")
    ax.axvline(zk / 1000.0, color="#c0392b", ls="--", lw=1.4, label="弯折点 zk")
    ax.axvline(z_upper / 1000.0, color="#c0392b", ls=":", lw=1.4, label="上边界 zU")
    ax.set(xlabel="年申报收入（千元）", ylabel="人数",
           title="弯折后 zk 处出现尖峰，尖峰宽度由弹性决定")
    ax.legend(fontsize=9)
    _save(fig, "fig01_spike_counterfactual.png")
    return dict(delta=delta, true_elast=elast, n=n,
                z_upper=z_upper, excess=est["excess"],
                expected=est["expected"], excess_share=est["share"],
                elast_hat=est["elast_hat"])


def exp2():
    """税率跳变幅度扫描：真弹性固定，估计量能否跟上。"""
    deltas = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
    elast, n, reps = 0.60, 60000, 60
    rows = []
    for d in deltas:
        hats = []
        shares = []
        for r in range(reps):
            z, zk, z_upper = _draw(None, n, d, elast, SEED + 1000 * r + int(d * 100))
            e = _estimate(z, zk, z_upper, d)
            hats.append(e["elast_hat"])
            shares.append(e["share"])
        rows.append(dict(delta=d, elast_hat_mean=float(np.mean(hats)),
                         elast_hat_sd=float(np.std(hats, ddof=1)),
                         bunch_share=float(np.mean(shares))))
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(deltas, [r["elast_hat_mean"] for r in rows], "o-", color="#1f4e79",
            label="估计弹性（正确上边界）")
    ax.axhline(elast, color="#555555", ls="--", label="真弹性 0.60")
    ax2 = ax.twinx()
    ax2.plot(deltas, [r["bunch_share"] for r in rows], "s--", color="#c0392b",
             label="聚集人口占比")
    ax.set(xlabel="边际净税率下降 δ", ylabel="估计弹性")
    ax2.set_ylabel("聚集人口占比")
    ax.legend(loc="upper left", fontsize=9)
    ax2.legend(loc="lower right", fontsize=9)
    ax.set_title("税率跳变越大，聚集越多；上边界正确时弹性基本可识别")
    _save(fig, "fig02_delta_scan.png")
    return dict(true_elast=elast, reps=reps, rows=rows)


def exp3():
    """直方图 bin 宽敏感性：同一个样本，换个粒度弹性就会变。"""
    widths = [250.0, 500.0, 1000.0, 2000.0, 4000.0]
    delta, elast, n, reps = 0.25, 0.60, 80000, 80
    rows = []
    for bw in widths:
        hats = []
        for r in range(reps):
            z, zk, z_upper = _draw(None, n, delta, elast, SEED + 2000 * r)
            e = _estimate(z, zk, z_upper, delta, bin_w=bw)
            hats.append(e["elast_hat"])
        rows.append(dict(bin_width=bw, elast_hat_mean=float(np.mean(hats)),
                         elast_hat_sd=float(np.std(hats, ddof=1))))
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.errorbar([r["bin_width"] for r in rows],
                [r["elast_hat_mean"] for r in rows],
                yerr=[r["elast_hat_sd"] for r in rows], fmt="o-", color="#1f4e79")
    ax.axhline(elast, color="#555555", ls="--", label="真弹性 0.60")
    ax.set(xlabel="直方图 bin 宽（元）", ylabel="估计弹性",
           title="bin 太宽会把整段空洞算进尖峰")
    ax.legend(fontsize=9)
    _save(fig, "fig03_window_misspecification.png")
    return dict(true_elast=elast, delta=delta, reps=reps, rows=rows)


def exp4():
    """安慰剂：没有弯折，但存在奖金季导致的局部密度隆起，会不会假阳性。"""
    n, reps = 40000, 300
    kinks = np.linspace(44000.0, 56000.0, 25)
    zk = 50000.0
    counts = np.zeros(len(kinks))
    tstats = []
    for r in range(reps):
        rng = np.random.default_rng(SEED + 5000 * r)
        z = np.exp(_MU + _SIGMA * rng.standard_normal(n))
        bonus = rng.random(n) < 0.08
        z[bonus] = 52000.0  # 没有政策弯折，但奖金按 5.2 万元整数目标发放，制造假尖峰
        for j, k in enumerate(kinks):
            e = _estimate(z, k, k * 1.12, 0.25)
            t = e["excess"] / math.sqrt(max(e["expected"], 1.0))
            tstats.append(t)
            if t > 2.0:
                counts[j] += 1
    tstats = np.asarray(tstats)
    share = float((tstats > 2.0).mean())
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.hist(tstats, bins=np.linspace(-4, 8, 50), color="#1f4e79", alpha=0.8)
    ax.axvline(2.0, color="#c0392b", ls="--", label="t=2 阈值")
    ax.set(xlabel="超额质量 / √期望计数", ylabel="次数",
           title="无政策弯折时，奖金季隆起仍会制造假阳性")
    ax.legend(fontsize=9)
    _save(fig, "fig04_placeboness.png")
    return dict(n=n, reps=reps, kink_grid=len(kinks), false_positive_share=share,
                t_mean=float(tstats.mean()), t_p95=float(np.percentile(tstats, 95)),
                kink_fp_counts=counts.astype(int).tolist())


def exp5():
    """异质弹性：混合人群用单一弹性回推，政策成本会被高估还是低估。"""
    n, reps = 120000, 100
    delta = 0.25
    rows = []
    for plow in [0.0, 0.25, 0.50, 0.75, 1.0]:
        hats, truths = [], []
        for r in range(reps):
            rng = np.random.default_rng(SEED + 7000 * r)
            e_i = np.where(rng.random(n) < plow, 0.45, 0.75)
            desired = np.exp(_MU + _SIGMA * rng.standard_normal(n))
            zk = math.exp(_MU)
            upper_i = zk / (1.0 - delta) ** e_i
            z = desired.copy()
            mask = (desired >= zk) & (desired <= upper_i)
            z[mask] = zk
            z_upper_mean = zk / (1.0 - delta) ** float(e_i.mean())
            est = _estimate(z, zk, z_upper_mean, delta)
            hats.append(est["elast_hat"])
            truths.append(float(e_i.mean()))
        rows.append(dict(low_share=plow, true_mean_elast=float(np.mean(truths)),
                         elast_hat=float(np.mean(hats)),
                         bias=float(np.mean(hats) - np.mean(truths))))
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot([r["low_share"] for r in rows], [r["true_mean_elast"] for r in rows],
            "s--", color="#555555", label="真实平均弹性")
    ax.plot([r["low_share"] for r in rows], [r["elast_hat"] for r in rows],
            "o-", color="#1f4e79", label="单一弹性 bunching 估计")
    ax.set(xlabel="低弹性人群占比", ylabel="弹性",
           title="弹性异质时，平均弹性不再是尖峰宽度能唯一决定的量")
    ax.legend(fontsize=9)
    _save(fig, "fig05_heterogeneous_elasticity.png")
    return dict(delta=delta, reps=reps, rows=rows)


def main():
    results = {
        "exp1": exp1(),
        "exp2": exp2(),
        "exp3": exp3(),
        "exp4": exp4(),
        "exp5": exp5(),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
