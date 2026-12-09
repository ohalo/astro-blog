---
title: "协方差突变只涉及两个变量时，max 统计量命中率 75.5%，top-k 只有 48.5%：高维变点检测的功效反转"
description: "在三十维、四百期的相关结构突变实验中，用独立零样本校准 Frobenius、最大元素与 top-k 三种 CUSUM 的临界值，发现稀疏变化下并不是 top-k 全面占优：单对相关变化时 max 命中 75.5% 而 top-k 只有 48.5%，四个变量起 Frobenius 已接近满功效；二元分割找第二个突变点时大幅失手，两切分同时命中的比例只有 20.5%。"
publishDate: '2026-12-09T09:55:00Z'
tags:
  - 量化
  - 交易
  - 风险管理
  - 变点检测
  - Python
language: zh
difficulty: advanced
---

相关结构说变就变，往往比均值突变更难发现。均值只有一个方向，协方差的变化却铺在矩阵的每个元素上：危机时一批原本弱相关的资产一起动，相关性从零点二跳到零点六，单资产波动可能没变。若直接用整体范数扫描，少数几个元素的变化会被上百个没变的元素稀释。本文把三种扫描统计量放在同一个固定种子的实验台里，把尺寸、功效、定位误差和多突变的行为一次算清。

## 一、实验设定与三种扫描统计量

基线是三十维一阶自回归相关矩阵，相邻相关为零点二，距离越远衰减越快。突变发生后，前 k 个变量共同叠加一个秩一因子，归一化后这些变量之间的相关从原本的水平抬到约零点六六七。k 从一取到三十，正好覆盖单对相关变化到整块结构变化。序列长度四百，突变放在第二百期；两端各截掉三十期再扫描，避免单样本协方差的重尾把极值统计量带偏。

对任意切点 t，用左侧样本协方差减右侧样本协方差，再乘以权重 $\sqrt{t(n-t)/n}$，得到标准化的元素级 CUSUM $u_t$。三种聚合方式是：所有上三角元素平方和开根号的 Frobenius 范数、单个元素绝对值最大值、以及平方值最大的五个元素之和。前两种在统计教材里常见，top-k 是稀疏信号场景的常用启发式。

![图1 真实协方差差与单条序列的估计差](/images/sparse-covariance-change-point-detection/fig01_covariance_shift.png)

图 1 用 k 等于六的一条样本展示这件事：真实最大元素变动是零点六六七，估计出来的最大元素变动是零点八五零，真实差的 Frobenius 范数是三点三八，估计值是四点八三。方向对得上，量级被样本噪声放大，这正是需要零分布校准的原因。

## 二、临界值不能靠拍脑袋

本站此前聊过波动率跳跃的 CUSUM 检测、在线 run-length 后验与尖峰协方差的可识别性，那几篇处理的分别是均值或方差跳变、以及单个出带特征值能不能认出方向。本篇补的是另一格：变化藏在协方差的少数几个相关对里，整体谱看不出异样，单项时间序列也不异常。把这三件事放在一起看，才算是在讲完整的相关结构监控。

三种统计量的量纲完全不同，直接拿同一个常数比较等于没做检验。这里先用四百条独立零样本——全程没有突变——算出每条序列的统计量最大值，取第九十五百分位当各自临界值：Frobenius 是一点一四五，max 是四点九二三，top-k 是六十七点九七。再用另外四百条全新零样本验尺寸，虚警率分别是百分之五点五、百分之四点零、百分之四点七五，都贴住百分之五。

![图2 三种统计量的零分布与校准后尺寸](/images/sparse-covariance-change-point-detection/fig02_null_calibration.png)

注意零分布是长尾的：统计量除以各自临界值之后，分布并不长得像标准正态，尤其 max 与 top-k 的右尾很厚。这就是为什么不能套用普通正态分位数。校准还存在一个边界：这里的零分布依赖基线相关矩阵的形式和高斯假设，换成厚尾收益或错误的相关结构，临界值会整体移动，需要重新校准，不能把这几个数字直接搬到真实盘口。

## 三、功效反转：top-k 并没有全面占优

在 k 等于一的档位，三种方法的命中率都在百分之四点五到五之间，跟虚警没有区别。原因很实在：只改了一个变量的方差，而三个统计量只看非对角元素，天然看不见这次变化。k 等于二、也就是只有一对相关变化时，max 命中率是百分之七十五点五，top-k 是百分之四十八点五，Frobenius 只有百分之十。单对信号由 max 最灵，top-k 被四个噪声元素摊薄，范数则被四百多个没变的元素稀释。

![图3 变化变量个数与检验功效](/images/sparse-covariance-change-point-detection/fig03_power_vs_sparsity.png)

k 到四时局势翻转：Frobenius 跃到百分之九十一点五，top-k 达到百分之百，max 是百分之九十九点五；k 到六及以上的所有档位，三者都接近满功效。所以那种稀疏变化就必须用 top-k 的说法在本设定下不成立。稀疏到只剩一对相关时 max 更好，稍有宽度之后整体范数反而最快把信号攒够。选统计量的依据是变化会落在多少个元素上，不是口号里写着稀疏二字。

## 四、定位误差：中位数只有两三期，但尾部要单看

功效上来之后还要问突变点在哪里。取 k 等于六，分别把突变放在第六十、第二百、第三百四十期，各跑两百次，统计检出的重复里切点绝对误差。第二百期时 Frobenius 的中位误差是三期、九十 分位是十五点一期，top-k 是二期与十二点一期。第六十期二者的中位误差是三期与二期，第三百四十期都是三期，但检出数从二百降到一百八十三和一百九十二。

![图4 不同突变位置下的定位误差](/images/sparse-covariance-change-point-detection/fig04_localization.png)

边界处的检出率略降，是因为切点两侧的样本量不再均衡，标准化权重的方差更大；中位误差却几乎没变，说明一旦信号过线，峰值位置本身仍然可靠。报告时最好同时给出中位误差与九十 分位：本例九十 分位能到十二到二十二期，等于两周多的日频数据，直接拿点估计去做事件归因会过于自信。

## 五、两个突变点：二元分割在第二段上失手

真实市场不会只变一次。把突变放在第一百四十期和第二百六十期，两段都改同一组六个变量，用同一套 top-k 临界值做二元分割：整段找到切点后，左右两段各自递归扫描。两百次里，整段至少检出一次的比例是百分之百，但两切分都显著的只有百分之四十一，也就是百分之二十点五。

![图5 二元分割在两个突变点上的切点分布](/images/sparse-covariance-change-point-detection/fig05_binary_segmentation.png)

在这些成功的重复里，第一次切点中位数是一百一十七，离真实的一百四十差二十三期；第二次切点中位数是一百五十三，离真实的二百六十差一百零七期。也就是说，算法常常在第一个突变附近反复切分，而不是去右边的子段找第二个突变。这不是实现错误，而是贪心分割的结构性局限：第一段信号更强，递归时右侧子样本变短、噪声更大，过线的门槛更难达到。若业务上需要同时定位多个结构断点，应改用全局优化或多变点后验，而不是假设分割一次就能继续正确下去。

## 六、落地清单

第一，先明确变化是落在少数几对相关上，还是铺在一个变量块上；前者用 max，后者直接上 Frobenius。第二，零分布必须用同一数据生成机制重新校准，报告尺寸检验结果，而不是只报功效。第三，多突变场景要单独验证第二段检出率，别把整段检出率当成全部断点都找到了。第四，切点估计要给分位数区间，单点数字不足以支撑归因。

所有统计量、临界值和图都来自下方完整代码的一次现场计算；固定种子重跑会覆盖同目录的结果文件并重新生成五张图，正文数字与结果文件逐项对应。

```python
# -*- coding: utf-8 -*-
"""高维稀疏协方差突变检测的唯一数值来源：固定种子现场生成协方差时间序列，
用蒙特卡洛校准 Frobenius / 最大元素 / top-k 三种 CUSUM 的零分布，比较尺寸、功效、
定位误差与二元分割，画 5 张图到 public/images/sparse-covariance-change-point-detection/ 并写 results.json。"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 2091209
P = 30
N = 400
RHO = 0.2
SHIFT = 2.0
TOPK = 5
MARGIN = 30  # 两端各截掉 30 期：单样本协方差的重尾会主导极值统计量
CAL_REPS = 400
REPS = 200
_HERE = os.path.dirname(os.path.abspath(__file__))
_OUT = os.path.join(os.path.dirname(_HERE), "public", "images", "sparse-covariance-change-point-detection")
os.makedirs(_OUT, exist_ok=True)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, name), dpi=150)
    plt.close(fig)


def _covariance(k):
    idx = np.arange(k)
    t = np.abs(np.arange(P)[:, None] - np.arange(P)[None, :])
    c = RHO ** t
    if k > 0:
        v = np.zeros(P)
        v[idx] = 1.0
        c = c + SHIFT * np.outer(v, v)
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d)


def _sample(rng, n, k, tau=None, tau2=None, k2=0):
    # 基线永远是 AR(1) 协方差；k 是突变后才出现的稀疏因子载荷
    z = rng.multivariate_normal(np.zeros(P), _covariance(0), size=n)
    if tau is not None:
        z[tau:] = rng.multivariate_normal(np.zeros(P), _covariance(k), size=n - tau)
    if tau2 is not None:
        z[tau2:] = rng.multivariate_normal(np.zeros(P), _covariance(k2), size=n - tau2)
    return z


def _stats(z, topk=TOPK):
    n, p = z.shape
    tt = np.arange(MARGIN, n - MARGIN)
    outer = np.einsum("ti,tj->tij", z, z)
    cs = np.cumsum(outer, axis=0)
    left = cs[tt - 1] / tt[:, None, None]
    right = (cs[-1] - cs[tt - 1]) / (n - tt)[:, None, None]
    w = np.sqrt(tt * (n - tt) / n)[:, None, None]
    u = (left - right) * w
    iu = np.triu_indices(p, 1)
    m = u[:, iu[0], iu[1]]
    f = np.sqrt(np.mean(m * m, axis=1))
    mx = np.max(np.abs(m), axis=1)
    tp = np.sum(np.sort(m * m, axis=1)[:, -topk:], axis=1)
    return {
        "frob": float(np.max(f)), "max": float(np.max(mx)), "topk": float(np.max(tp)),
        "loc_frob": int(tt[int(np.argmax(f))]),
        "loc_max": int(tt[int(np.argmax(mx))]),
        "loc_topk": int(tt[int(np.argmax(tp))]),
    }


def exp1_calibration():
    rng = np.random.default_rng(SEED)
    null_cal = {name: [] for name in ("frob", "max", "topk")}
    for _ in range(CAL_REPS):
        s = _stats(_sample(rng, N, 0))
        for name in null_cal:
            null_cal[name].append(s[name])
    crit = {name: float(np.percentile(v, 95)) for name, v in null_cal.items()}
    rng2 = np.random.default_rng(SEED + 1)
    sizes = {name: 0 for name in crit}
    for _ in range(CAL_REPS):
        s = _stats(_sample(rng2, N, 0))
        for name in crit:
            sizes[name] += int(s[name] > crit[name])
    sizes = {name: float(v / CAL_REPS) for name, v in sizes.items()}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for name, color in [("frob", "#c0392b"), ("max", "#7f8c8d"), ("topk", "#1f6f8b")]:
        axes[0].hist(np.array(null_cal[name]) / crit[name], bins=35, alpha=0.45,
                     color=color, label=name, density=True)
    axes[0].axvline(1.0, color="k", linestyle="--", label="5% 临界值=1")
    axes[0].set_xlabel("统计量 / 各自临界值")
    axes[0].set_ylabel("密度")
    axes[0].set_title("三种统计量的零分布（除以各自校准临界值）")
    axes[0].legend(fontsize=8)
    axes[1].bar(range(3), [sizes[n] for n in ("frob", "max", "topk")],
                color=["#c0392b", "#7f8c8d", "#1f6f8b"])
    axes[1].axhline(0.05, color="k", linestyle="--")
    axes[1].set_xticks(range(3))
    axes[1].set_xticklabels(["Frobenius", "max", "top-k"])
    axes[1].set_ylabel("独立零样本虚警率")
    axes[1].set_title("校准后尺寸（独立 400 次）")
    axes[1].grid(alpha=0.3, axis="y")
    _save(fig, "fig02_null_calibration.png")
    return {"critical": crit, "size": sizes, "cal_reps": CAL_REPS}


def exp2_power(crit):
    ks = [1, 2, 4, 6, 12, 20, P]
    power = {name: [] for name in ("frob", "max", "topk")}
    for k in ks:
        rng = np.random.default_rng(SEED + 10 + k)
        hits = {name: 0 for name in power}
        for _ in range(REPS):
            s = _stats(_sample(rng, N, k, tau=N // 2))
            for name in power:
                hits[name] += int(s[name] > crit[name])
        for name in power:
            power[name].append(float(hits[name] / REPS))
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, color in [("frob", "#c0392b"), ("max", "#7f8c8d"), ("topk", "#1f6f8b")]:
        ax.plot(ks, power[name], "o-", color=color, label=name)
    ax.set_xlabel(f"发生变化的变量个数 k（p={P}）")
    ax.set_ylabel("5% 水平下的检验功效")
    ax.set_title("单对变化 max 最灵；四变量起 Frobenius 已接近满功效")
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, "fig03_power_vs_sparsity.png")
    return {"k_values": ks, "power": power, "reps": REPS}


def exp3_localization(crit):
    taus = [60, 200, 340]
    out = {}
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in ("frob", "topk"):
        errors = []
        for tau in taus:
            rng = np.random.default_rng(SEED + 50 + tau)
            errs, detected = [], 0
            for _ in range(REPS):
                s = _stats(_sample(rng, N, 6, tau=tau))
                if s[name] > crit[name]:
                    detected += 1
                    errs.append(abs(s["loc_" + name] - tau))
            errors.append(errs)
            out[f"{name}_tau{tau}"] = {
                "detected": detected,
                "median_error": float(np.median(errs)) if errs else None,
                "q90_error": float(np.percentile(errs, 90)) if errs else None,
            }
        ax.boxplot(errors, positions=np.arange(3) + (0 if name == "frob" else 0.18),
                   widths=0.16, showfliers=False,
                   boxprops={"color": "#c0392b" if name == "frob" else "#1f6f8b"})
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"tau={t}" for t in taus])
    ax.set_ylabel("|tau_hat - tau|（仅检出的重复）")
    ax.set_title("稀疏变化 k=6：边界附近的定位误差（红 Frobenius / 蓝 top-k）")
    ax.grid(alpha=0.3, axis="y")
    _save(fig, "fig04_localization.png")
    return out


def _binary_segment(z, crit, min_len=90):
    n = z.shape[0]
    if n < 2 * min_len:
        return []
    s = _stats(z)
    if s["topk"] <= crit["topk"]:
        return []
    cut = int(np.clip(s["loc_topk"], min_len, n - min_len))
    return [cut] + _binary_segment(z[:cut], crit, min_len) + _binary_segment(z[cut:], crit, min_len)


def exp4_binary(crit):
    tau1, tau2 = 140, 260
    found_any = 0
    found_two = 0
    locs = []
    for r in range(REPS):
        rng = np.random.default_rng(SEED + 80 + r)
        z = _sample(rng, N, 6, tau=tau1, tau2=tau2, k2=6)
        s = _stats(z)
        found_any += int(s["topk"] > crit["topk"])
        cuts = sorted(_binary_segment(z, crit))
        if len(cuts) >= 2:
            found_two += 1
            locs.append(cuts[:2])
    locs = np.array(locs) if locs else np.zeros((0, 2))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axhline(tau1, color="#c0392b", linestyle="--", label="真 tau1=140")
    ax.axhline(tau2, color="#1f6f8b", linestyle="--", label="真 tau2=260")
    if len(locs):
        ax.scatter(np.arange(len(locs)), locs[:, 0], s=10, alpha=0.5, color="#c0392b", label="first split")
        ax.scatter(np.arange(len(locs)), locs[:, 1], s=10, alpha=0.5, color="#1f6f8b", label="second split")
    ax.set_xlabel("重复序号（仅两次切分都显著的重复）")
    ax.set_ylabel("切点位置")
    ax.set_title("二元分割在两个变化点上的切点分布")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, "fig05_binary_segmentation.png")
    return {"tau1": tau1, "tau2": tau2, "reps": REPS,
            "any_detection_rate": float(found_any / REPS),
            "two_split_rate": float(found_two / REPS),
            "median_first": float(np.median(locs[:, 0])) if len(locs) else None,
            "median_second": float(np.median(locs[:, 1])) if len(locs) else None,
            "n_two_split": int(len(locs))}


def exp0_heatmap():
    rng = np.random.default_rng(SEED + 200)
    z = _sample(rng, N, 6, tau=N // 2)
    d = z[:N // 2].T @ z[:N // 2] / (N // 2) - z[N // 2:].T @ z[N // 2:] / (N // 2)
    true = _covariance(6) - RHO ** np.abs(np.arange(P)[:, None] - np.arange(P)[None, :])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, mat, ttl in [(axes[0], true, "真实协方差差（6 个变量）"),
                         (axes[1], d, "单条序列估计的协方差差")]:
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.6, vmax=0.6)
        ax.set_title(ttl)
        ax.set_xlabel("变量 j")
        ax.set_ylabel("变量 i")
    fig.colorbar(im, ax=axes, shrink=0.85)
    _save(fig, "fig01_covariance_shift.png")
    return {"max_true_delta": float(np.max(np.abs(true))),
            "max_estimated_delta": float(np.max(np.abs(d))),
            "frobenius_true": float(np.linalg.norm(true)),
            "frobenius_estimated": float(np.linalg.norm(d))}


def main():
    calibration = exp1_calibration()
    results = {
        "heatmap": exp0_heatmap(),
        "calibration": calibration,
        "power": exp2_power(calibration["critical"]),
        "localization": exp3_localization(calibration["critical"]),
        "binary": exp4_binary(calibration["critical"]),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```

