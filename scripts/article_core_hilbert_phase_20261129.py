# -*- coding: utf-8 -*-
"""Hilbert 瞬时相位与 PLV：相位锁定不等于直接耦合，共同趋势与有限样本都会造出高同步。
自包含：解析信号 + 蒙特卡洛 + 5 张真实计算图 + results.json。
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

SEED = 20261129
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "hilbert-phase-locking-spurious-sync")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def phase(x):
    """解析信号的瞬时相位；两端各截掉 10% 避开 hilbert 的边界效应。"""
    z = signal.hilbert(x)
    ph = np.angle(z)
    k = len(x) // 10
    return ph[k:len(x) - k]


def plv(ph_x, ph_y):
    """相位锁定值：相位差的单位向量均值长度，取值 [0,1]。"""
    return float(abs(np.mean(np.exp(1j * (ph_x - ph_y)))))


def plv_series(x, y):
    return plv(phase(x), phase(y))


def pearson(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def bandpass(x, lo, hi):
    b, a = signal.butter(3, [lo, hi], btype="bandpass", fs=1.0)
    return signal.filtfilt(b, a, x)


def highpass(x, cut=0.15):
    b, a = signal.butter(4, cut, btype="highpass", fs=1.0)
    return signal.filtfilt(b, a, x)


def ar1(rng, n, phi, sd_innov, x0=0.0):
    out = np.empty(n)
    out[0] = x0
    eps = rng.normal(0.0, sd_innov, n)
    for t in range(1, n):
        out[t] = phi * out[t - 1] + eps[t]
    return out


def main():
    rng = np.random.default_rng(SEED)
    res = {}

    # 实验 1：相位差决定 PLV，线性相关只看同相/反相。
    n = 900
    t = np.arange(n)
    f0 = 0.08
    deltas = np.linspace(0.0, np.pi, 13)
    plvs, cors = [], []
    for d in deltas:
        vals_p, vals_c = [], []
        for _ in range(40):
            noise_x = rng.normal(0, 0.35, n)
            noise_y = rng.normal(0, 0.35, n)
            x = np.cos(2 * np.pi * f0 * t) + noise_x
            y = np.cos(2 * np.pi * f0 * t + d) + noise_y
            vals_p.append(plv_series(x, y))
            vals_c.append(pearson(x, y))
        plvs.append(float(np.mean(vals_p)))
        cors.append(float(np.mean(vals_c)))
    res["exp1_deltas"] = [float(v) for v in deltas]
    res["exp1_plv"] = plvs
    res["exp1_pearson"] = cors
    res["exp1_plv_orthogonal"] = plvs[6]
    res["exp1_corr_orthogonal"] = cors[6]
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.plot(deltas, plvs, "o-", color="#c0392b", label="PLV (phase locking)")
    ax.plot(deltas, cors, "s-", color="#2c7fb8", label="Pearson (amplitude)")
    ax.axvline(np.pi / 2, ls="--", color="#666")
    ax.set_xlabel("true phase difference (rad)")
    ax.set_ylabel("mean statistic")
    ax.set_title("PLV peaks at any fixed lag; correlation vanishes at pi/2")
    ax.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig01_phase_vs_corr.png"), dpi=130); plt.close()

    # 实验 2：共同慢趋势制造高 PLV；高通后只剩真正的创新相关。
    n = 800
    reps = 120
    shared = {"raw_plv": [], "hp_plv": [], "raw_corr": [], "hp_corr": []}
    coupled = {"raw_plv": [], "hp_plv": [], "raw_corr": [], "hp_corr": []}
    for rep in range(reps):
        r = np.random.default_rng(SEED + 100 + rep)
        trend = ar1(r, n, 0.995, 0.20)
        ex = r.normal(0, 0.5, n)
        rho = 0.0 if rep % 2 == 0 else 0.6
        ey = rho * ex + np.sqrt(1 - rho ** 2) * r.normal(0, 0.5, n)
        x = trend + ex
        y = trend + ey
        bucket = shared if rho == 0.0 else coupled
        bucket["raw_plv"].append(plv_series(x, y))
        bucket["hp_plv"].append(plv_series(highpass(x), highpass(y)))
        bucket["raw_corr"].append(pearson(x, y))
        bucket["hp_corr"].append(pearson(highpass(x), highpass(y)))
    res["exp2_common_trend_only"] = {k: float(np.mean(v)) for k, v in shared.items()}
    res["exp2_common_trend_coupled"] = {k: float(np.mean(v)) for k, v in coupled.items()}
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    xpos = np.arange(2)
    series = [("trend only", shared, "#c0392b"),
              ("trend + coupling", coupled, "#2c7fb8")]
    for j, (name, data, color) in enumerate(series):
        ax[0].bar(xpos + (j - 0.5) * 0.36,
                  [np.mean(data[k]) for k in ["raw_plv", "hp_plv"]],
                  width=0.34, label=name, color=color)
        ax[1].bar(xpos + (j - 0.5) * 0.36,
                  [np.mean(data[k]) for k in ["raw_corr", "hp_corr"]],
                  width=0.34, label=name, color=color)
    ax[0].set_xticks(xpos); ax[0].set_xticklabels(["raw PLV", "high-pass PLV"])
    ax[0].set_ylim(0, 1.0); ax[0].set_ylabel("mean PLV")
    ax[0].set_title("Common trend alone looks synchronized")
    ax[1].set_xticks(xpos); ax[1].set_xticklabels(["raw corr", "high-pass corr"])
    ax[1].set_ylim(0, 1.0); ax[1].set_title("Correlation tells the same story")
    for a in ax:
        a.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig02_common_trend.png"), dpi=130); plt.close()

    # 实验 3：共享 0.08 周期的振荡，扫频段看 PLV 的带内/带外落差。
    n = 1000
    t = np.arange(n)
    centers = np.arange(0.02, 0.31, 0.02)
    band_plv, band_corr = [], []
    r = np.random.default_rng(SEED + 300)
    z = r.normal(0, 1, n)
    w = r.normal(0, 1, n)
    x = np.cos(2 * np.pi * 0.08 * t) + 0.8 * z
    y = np.cos(2 * np.pi * 0.08 * t) + 0.8 * (0.7 * z + np.sqrt(1 - 0.7 ** 2) * w)
    for c in centers:
        lo = max(0.01, c - 0.025)
        hi = min(0.49, c + 0.025)
        xb, yb = bandpass(x, lo, hi), bandpass(y, lo, hi)
        band_plv.append(plv_series(xb, yb))
        band_corr.append(pearson(xb, yb))
    res["exp3_centers"] = [float(v) for v in centers]
    res["exp3_plv"] = band_plv
    res["exp3_corr"] = band_corr
    best = int(np.argmax(band_plv))
    res["exp3_best_center"] = float(centers[best])
    res["exp3_plv_best"] = float(band_plv[best])
    res["exp3_plv_outside"] = float(band_plv[-1])
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.plot(centers, band_plv, "o-", color="#c0392b", label="PLV")
    ax.plot(centers, band_corr, "s-", color="#2c7fb8", label="Pearson")
    ax.axvline(0.08, ls="--", color="#333", label="true shared frequency")
    ax.set_xlabel("band center (cycles/sample)")
    ax.set_ylabel("band-filtered statistic")
    ax.set_title("Only the band carrying the shared oscillation locks")
    ax.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig03_band_scan.png"), dpi=130); plt.close()

    # 实验 4：独立序列的 PLV 有有限样本正偏，短窗会把噪声读成同步。
    sizes = [32, 64, 128, 256, 512, 1024]
    reps = 600
    means, qs95, fixed_far = [], [], []
    for n in sizes:
        r = np.random.default_rng(SEED + 500 + n)
        vals = np.array([plv_series(r.normal(size=n), r.normal(size=n)) for _ in range(reps)])
        means.append(float(vals.mean()))
        qs95.append(float(np.quantile(vals, 0.95)))
        fixed_far.append(float(np.mean(vals > 0.20)))
    res["exp4_sizes"] = sizes
    res["exp4_mean_plv"] = means
    res["exp4_q95"] = qs95
    res["exp4_false_alarm_at_0.2"] = fixed_far
    theory = [float(np.sqrt(np.pi) / (2 * np.sqrt(n))) for n in sizes]
    res["exp4_theory_mean"] = theory
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax[0].plot(sizes, means, "o-", color="#c0392b", label="MC mean")
    ax[0].plot(sizes, theory, "s--", color="#2c7fb8", label="sqrt(pi)/(2 sqrt(n))")
    ax[0].plot(sizes, qs95, "^:", color="#7f8c8d", label="MC 95th pct")
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("window length n"); ax[0].set_ylabel("PLV under independence")
    ax[0].set_title("Independent series still show positive PLV")
    ax[0].legend(fontsize=9)
    ax[1].plot(sizes, fixed_far, "o-", color="#c0392b")
    ax[1].axhline(0.05, ls="--", color="#333")
    ax[1].set_xscale("log"); ax[1].set_xlabel("window length n")
    ax[1].set_ylabel("P(PLV>0.2)"); ax[1].set_title("A fixed threshold is not a test")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig04_finite_sample.png"), dpi=130); plt.close()

    # 实验 5：相位随机化替代数据给出正确的尺寸；它检验的是依赖，不是直接耦合。
    n = 600
    reps = 150
    B = 199
    outcome = {
        "trend_only": {"raw_reject": [], "hp_reject": [], "raw_plv": [], "hp_plv": []},
        "coupled": {"raw_reject": [], "hp_reject": [], "raw_plv": [], "hp_plv": []},
    }
    for rep in range(reps):
        r = np.random.default_rng(SEED + 900 + rep)
        trend = ar1(r, n, 0.995, 0.20)
        ex = r.normal(0, 0.5, n)
        rho = 0.0 if rep % 2 == 0 else 0.6
        ey = rho * ex + np.sqrt(1 - rho ** 2) * r.normal(0, 0.5, n)
        x = trend + ex
        y = trend + ey
        bucket = outcome["trend_only" if rho == 0.0 else "coupled"]
        for tag, use_hp in (("raw", False), ("hp", True)):
            xa, ya = (highpass(x), highpass(y)) if use_hp else (x, y)
            ph_x, ph_y = phase(xa), phase(ya)
            obs = plv(ph_x, ph_y)
            fy = np.fft.rfft(ya)
            amp = np.abs(fy)
            sur = np.empty(B)
            for b in range(B):
                ang = np.angle(fy) + r.uniform(0, 2 * np.pi, len(fy))
                ang[0] = 0.0
                ysur = np.fft.irfft(amp * np.exp(1j * ang), n=len(ya))
                sur[b] = plv(ph_x, phase(ysur))
            p = (1 + int(np.sum(sur >= obs))) / (B + 1)
            bucket[tag + "_reject"].append(1 if p <= 0.05 else 0)
            bucket[tag + "_plv"].append(obs)
    summary = {}
    for key, d in outcome.items():
        summary[key] = {
            "reject_raw": float(np.mean(d["raw_reject"])),
            "reject_highpass": float(np.mean(d["hp_reject"])),
            "plv_raw": float(np.mean(d["raw_plv"])),
            "plv_highpass": float(np.mean(d["hp_plv"])),
        }
    res["exp5_surrogate"] = summary
    fig, ax = plt.subplots(figsize=(7.8, 4.5))
    labels = ["common trend only", "trend + coupling"]
    ax.bar([labels[0] + " raw", labels[0] + " HP"],
           [summary["trend_only"]["reject_raw"], summary["trend_only"]["reject_highpass"]],
           color="#c0392b")
    ax.bar([labels[1] + " raw", labels[1] + " HP"],
           [summary["coupled"]["reject_raw"], summary["coupled"]["reject_highpass"]],
           color="#2c7fb8")
    ax.axhline(0.05, ls="--", color="#333", label="nominal 5%")
    ax.set_ylabel("surrogate rejection rate"); ax.set_title("Surrogates test dependence; filtering targets coupling")
    ax.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig05_surrogate_test.png"), dpi=130); plt.close()

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(res, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
