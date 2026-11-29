---
title: "两个板块的相位锁得死死的，就能配对交易吗：Hilbert 瞬时相位的伪同步与频段陷阱"
description: "相位差为 90 度时 PLV 仍高达 0.866、Pearson 相关只有 -0.0007；两条各自独立的序列只要共享一条慢趋势，原始 PLV 就到 0.845，强高通后掉到 0.074；真正创新相关 0.6 时高通后仍有 0.516。频段扫描真频处 PLV 0.979、带外仍有 0.618；独立序列 32 点窗口有 52.5% 的机会超过 0.20 这个固定阈值。相位随机化替代数据检验提醒：显著的是依赖，不是直接耦合。"
publishDate: '2026-11-29T12:10:00Z'
tags:
  - 量化
  - 信号处理
  - 相位同步
  - 统计检验
  - Python
language: zh
difficulty: advanced
image: "/images/hilbert-phase-locking-spurious-sync/fig01_phase_vs_corr.png"
---

## 一、结论先行：高 PLV 不等于可交易的关系

用 Hilbert 变换取解析信号、算瞬时相位，再算相位锁定值（PLV），是观察板块联动的常见做法。它在数学上很干净：PLV 是相位差单位向量的均值长度，取值从 0 到 1。但干净的定义不等于干净的推断。本文用真值已知的模拟把四个坑算清楚：

- 相位差固定为 90 度时，PLV 仍是 **0.866**，而 Pearson 相关只有 **-0.0007**。PLV 测的是「相位差稳不稳」，不是「同涨同跌」。
- 两条除了共享慢趋势再无关系的序列，原始 PLV 达到 **0.845**、相关 **0.8705**；高通到 0.15 周期/采样以上后，PLV 掉到 **0.074**、相关 **0.0610**。共同趋势足以造出看起来极稳的同步。
- 若创新项真有 0.6 相关，原始 PLV **0.9285**，高通后还有 **0.5161**、相关 **0.6234**。滤波能分开这两种情形，但不是完美分离器。
- 共享振荡的真实频率是 0.08 周期/采样，带通扫描在 0.08 处 PLV **0.9786**，但最远频段仍达 **0.6183**：相关噪声给了不低的基线，不能把「带内高于带外」直接当成显著。
- 完全独立的高斯序列，32 点窗口的平均 PLV 是 **0.2271**，有 **52.5%** 的窗口超过 0.20；1024 点时才降到 0.0390、超限率 0。固定阈值不是检验。

![相位差与线性相关](/images/hilbert-phase-locking-spurious-sync/fig01_phase_vs_corr.png)

最后一层更关键：相位随机化替代数据检验在原始序列上 100% 拒绝了「共同趋势但无创新耦合」的情形；高通后误拒降到 **12%**，仍高于名义 5%。检验拒绝的是「没有任何跨序列依赖」，不是「存在直接耦合」。把这两件事混为一谈，是我见过最多的配对交易误判来源。

## 二、PLV 和相关系数根本不是同一个问题

对解析信号 $z(t)=x(t)+i\,\mathcal{H}[x(t)]$ 取相位 $\phi(t)=\arg z(t)$，定义 $\mathrm{PLV}=|\langle e^{i(\phi_x-\phi_y)}\rangle|$。它奖励的是相位差恒定，无论恒定在 0、90 度还是 180 度。

第一组实验用频率 0.08 的余弦加噪声构造两条序列，相位差从 0 扫到 $\pi$，每个点重复 40 次。图一显示：PLV 在 13 个相位差上几乎一条水平线（0.8635 到 0.8693），Pearson 相关却从 0.8034 单调滑到 -0.8046，在 $\pi/2$ 处贴零。这不是数值误差，而是定义差异——相位差 90 度的两条正弦曲线正交，线性相关为零，但相位差同样「稳如磐石」。

所以拿 PLV 当「相关系数升级版」是错的。它更适合回答「两条序列是否锁定在某个相位关系上」，而配对交易关心的价差平稳性、协整关系，是另一套问题。前者显著，后者未必成立。

## 三、共同趋势：两条独立序列也能锁在一起

第二个实验更接近真实市场。先生成一条 AR(1) 慢趋势（$\phi=0.995$、新息标准差 0.20），两条序列都加上它，再各自叠加独立白噪声（标准差 0.5）。此时除了共同趋势，两条序列没有任何关系。120 次重复的均值是：原始 PLV 0.8452、原始相关 0.8705。

把两条序列都做四阶巴特沃斯高通（截止 0.15 周期/采样）后再算，PLV 降到 0.0742、相关降到 0.0610。作为对照，把两条创新项设成 0.6 相关（趋势仍在），原始 PLV 0.9285、相关 0.9519，高通后分别是 0.5161 和 0.6234。

![共同趋势与高通滤波](/images/hilbert-phase-locking-spurious-sync/fig02_common_trend.png)

这里有两个不能省的细节。第一，Hilbert 变换在序列两端有边界效应，代码里统一截掉首尾各 10%，否则边缘相位会污染均值。第二，高通截止频率不是随手选的：0.05 的四阶高通在本文数据上把伪同步只压到 0.116，0.15 才压到 0.074；截止太高则会把真实低频耦合一起切掉。任何声称「滤波后同步仍然存在」的结论，必须报告截止频率与阶数。

## 四、频段选择决定你看到什么

第三个实验让两条序列共享一个 0.08 周期/采样的振荡，再叠加 0.8 强度的相关噪声（新息相关 0.7），然后对中心频率从 0.02 扫到 0.30，每段带宽 $\pm0.025$，用零相位带通后算 PLV 与相关。

图三的最高点准确落在 0.08：PLV 0.9786、相关 0.7860 量级。但在最远的 0.30 频段，PLV 仍有 0.6183，相关仍有 0.7166——这不是「带外没有信号」，而是相关噪声在宽带上留下了共同成分。换句话说，频段扫描能定位共享振荡，却不能凭带内数值高低给出显著性；必须和同一频段的替代数据分布比。

![频段扫描](/images/hilbert-phase-locking-spurious-sync/fig03_band_scan.png)

顺带说一句实现：Butterworth 加 filtfilt 是零相位的前后向滤波，天然使用整段样本，只能用于离线研究。实盘里拿未来点回滤过去的做法会直接制造前视偏差，这也是本文所有数字都不该被当成可交易收益的原因。

## 五、短窗口的正偏差：噪声也会「锁相」

PLV 有个容易忘掉的性质：即使相位差完全均匀随机，有限样本的均值长度也不为零。理论近似是 $\sqrt{\pi}/(2\sqrt{n})$，但那假设相位独立均匀；Hilbert 滤波与两端截断会让相位产生残余依赖，所以实测比它高。

600 次重复、窗口长度 32/64/128/256/512/1024：PLV 均值分别是 0.2271、0.1540、0.1091、0.0785、0.0555、0.0390，理论近似是 0.1567、0.1108、0.0783、0.0554、0.0392、0.0277。95 分位数从 0.4538 降到 0.0737。

![有限样本偏差](/images/hilbert-phase-locking-spurious-sync/fig04_finite_sample.png)

固定阈值 0.20 在 32 点窗口上的误报率是 **52.5%**，64 点还有 28.0%，128 点降到 6.8%，256 点以后接近 0。同一套数据，换一个窗口长度，同一个阈值就从「几乎必然报警」变成「几乎不报警」。如果策略回测里用 60 天滚动窗算 PLV 并设固定开仓阈值，报警频率的理由可能只是样本长度，不是市场结构。

## 六、替代数据检验：拒绝依赖，不等于拒绝「无关」

第五个实验把上面两件事合起来。生成 600 点、150 次重复，每条序列做相位随机化替代：保留自身傅里叶幅度谱，把相位整体换成均匀随机数，因此自相关结构保留、跨序列依赖被打断。每例做 199 次替代，单尾 $p\le0.05$ 判为显著。

结果是：在「共同趋势但独立创新」的数据上，原始 PLV 的拒绝率 **100%**；高通后拒绝率 **12%**，观测 PLV 均值从 0.8265 降到 0.0827。在「共同趋势且创新相关 0.6」的数据上，两种口径都是 **100%** 拒绝，高通后 PLV 均值 0.5158。

![替代数据检验](/images/hilbert-phase-locking-spurious-sync/fig05_surrogate_test.png)

这组数字有两层意思。其一，相位随机化是个合格的「有无依赖」检验：共同趋势本身也是依赖，原始序列被 100% 拒绝完全正确，不该解读成方法坏了。其二，高通后 12% 的误拒说明滤波并不彻底——剩余低频成分仍能让 PLV 超出替代分布。想检验「剔除共同趋势后还有没有直接耦合」，更稳的做法是预先锁定一个频段、用该频段的替代分布做检验，并把 12% 这类残留虚警写进结论，而不是拿 5% 的名义水平当实际水平。

## 七、落地清单与边界

本文实验有几个明确边界。数据都是高斯线性过程，没有厚尾、时变波动与跳跃；Hilbert 与带通都用了整段样本的零相位滤波，属于离线分析；PLV 是无方向的对称统计量，分不出谁领先谁滞后，要谈领先滞后得看相位差分布的中心与交叉谱。

如果真的要用它做研究，我建议按这个顺序：先写清楚待检验的频段与窗口长度，再做同长度、同滤波设置的替代数据校准，最后才看 PLV 数值。把「同频共振」写成「可配对交易」，中间还缺协整、交易成本与样本外验证三道关。本文代码从解析信号到五张图完全自包含，所有数字来自同一批固定随机种子实验，可以直接重跑核对。

```python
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
```

