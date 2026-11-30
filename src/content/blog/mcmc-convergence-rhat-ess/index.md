---
title: "R-hat 亮绿灯也可能全错：四条链都卡在同一座峰时，1.009 的诊断值配上 4.997 的错误均值"
description: "MCMC 收敛诊断最容易误用的地方，是把 R-hat 接近 1 当成「采对了」。在真均值 0 的双峰目标上，四条链全卡在 +5 峰，R-hat 只有 1.009、ESS 501，样本均值却是 4.997；而能跨峰的对照链 R-hat 高达 1.621、均值 -0.242。逐项拆开经典 R-hat、rank-normalized split R-hat、folded R-hat 与 ESS：步长 2.5 时 ESS 3771 见顶、接受率 0.44，步长 0.15 接受率 0.95 却只剩 ESS 71；方差漂移链经典 R-hat 稳在 1.000、folded 报警 1.068。"
publishDate: '2026-11-30T13:10:00Z'
tags:
  - 量化
  - MCMC
  - 收敛诊断
  - Python
language: zh
difficulty: advanced
image: /images/mcmc-convergence-rhat-ess/fig03_multimodal_trap.png
---

贝叶斯定价和随机波动率模型跑完 MCMC 之后，多数人只看一个数：R-hat 是不是小于 1.01。是，就认为链收敛了、均值可信了。这是本文要拆穿的核心误解——**R-hat 绿灯只说明几条链彼此一致，不说明它们一起待在了正确的地方**。当四条链被初始化到同一个局部峰值、又没有能力跨过谷底时，它们会高度一致地给出一个错得离谱的均值，而 R-hat 漂亮得让人放心。

先把结论摆出来。在真均值为 0 的对称双峰目标 $0.5N(-5,1)+0.5N(5,1)$ 上，四条链全部从 +5 峰出发、用偏小的步长采样：R-hat 只有 1.009，ESS 高达 501，看起来完美收敛；样本均值却是 4.997，左侧峰的访问比例是 0——四条链从头到尾没碰过 -5 那座峰。作为对照，让链从两峰交替出发并放大步长，样本均值回到 -0.242（接近真值 0），但 R-hat 变成 1.621，因为跨峰的链在早期确实不一致。**两个案例把「诊断值好」和「估计值对」的分离摆到了极致。**

## 一、R-hat 量的是链间方差与链内方差之比

经典 Gelman-Rubin 诊断的做法是：跑 $m$ 条链、每条 $n$ 步，比较链均值的方差 $B$ 和链内方差的均值 $W$。若链已混合，两者应当接近：

$$
\hat{R}=\sqrt{\frac{\frac{n-1}{n}W+\frac{1}{n}B}{W}}
$$

直观地说，$W$ 是「同一条链内部波动多大」，$B/n$ 是「不同链的均值散得多开」。链没收敛时，各条链还停在各自的起点附近，$B$ 远大于 $W$，比值就大于 1。这套逻辑有个前提：**只要链真正探索了目标分布，多链一致就是收敛的证据**。它无法察觉所有链被同一个局部模式集体困住的情形——因为那种情况下 $B$ 很小，$W$ 也不大，比值照样接近 1。

## 二、从过度离散的起点出发，R-hat 会自己降下来

先做一个正常场景的对照。四条链从标准差 5 的初值出发，远离标准正态的众数 0，用随机游走 Metropolis（步长 1.2）各跑 4000 步。初值分别在 -1.67、-5.26、-8.98、0.33。按迭代窗口统计 rank-normalized split R-hat：前 100 步是 1.088，300 步降到 1.009，800 步 1.003，2000 步 1.004，全部 4000 步是 1.001。接受率 0.6605，全样本 ESS 3240。

![图1 四条链从过度离散初值出发的轨迹与R-hat随窗口收敛](/images/mcmc-convergence-rhat-ess/fig01_trace_rhat.png)

这条曲线是教科书式的：起点分散→R-hat 偏高→链混合→R-hat 贴着 1。很多人就靠这条下降曲线判断「烧掉前 1000 步就够了」。但请记住它成立的前提——目标是单峰的。下一节的双峰实验会证明，同样漂亮的下降曲线可以和正确的均值毫无关系。

## 三、步长决定 ESS：接受率高不等于采样效率高

调 MCMC 时最常见的直觉是「接受率越高越好」。这个直觉在随机游走 Metropolis 里是错的。在标准正态上扫 8 档步长，每档 3 条链各 3000 步，接受率、ESS 和积分自相关时间 IAT 的关系如下。

![图2 步长与接受率、ESS的关系呈倒U形](/images/mcmc-convergence-rhat-ess/fig02_step_ess.png)

步长 0.15 时接受率高达 0.953，但 ESS 只有 71、IAT 高达 126——链每一步只挪一点点，相邻样本几乎一样，9000 个抽样等效不到 71 个独立样本。步长 2.5 时接受率降到 0.438，ESS 却冲到 3712（9.3×），IAT 只有 2.42。步长继续放大到 12.0，接受率塌到 0.108，ESS 又掉回 737。ESS 对步长是倒 U 形，峰值在中间某处，而不是在接受率最高处。

这里要强调一个口径问题：接受率衡量「提议被接受的比例」，ESS 衡量「样本里有多少独立信息」。前者高只说明链很少拒绝，不说明它走得远。把调参目标从接受率换成 ESS，是这一步最重要的实操转变。

## 四、致命盲点：R-hat 绿灯配上完全错误的均值

现在做核心实验。目标换成对称双峰 $0.5N(-5,1)+0.5N(5,1)$，真均值 0。四条第卡在 +5 峰的链，步长 0.30——小到不足以跨过两峰之间的低谷。各跑 6000 步后：样本均值 4.997，偏差 4.997；左侧峰访问比例 0，也就是说 24000 个样本没有一个落到 -5 那座峰；R-hat 1.009，ESS 501。**诊断全绿，估计全错。**

![图3 四条链困在+5峰时R-hat绿灯但均值完全错](/images/mcmc-convergence-rhat-ess/fig03_multimodal_trap.png)

对照组让四条链从 -5 和 +5 交替出发、步长放大到 1.6：样本均值 -0.242，接近真值；左侧峰访问比例 0.523，两峰探索均衡；但 R-hat 是 1.621，经典 R-hat 甚至到 3.286——因为跨峰过程中链的均值差异巨大，诊断正确地报告了「早期不一致」。讽刺的是，这个 R-hat 报警的案例反而给出了正确的均值。

这件事的实操含义很硬：**R-hat 只能检测「链间不一致」，检测不了「集体卡在同一个模式」**。要防后者，必须主动做多起点、检查后验的峰结构、看迹线有没有覆盖到预期的区域，而不是只盯一个标量诊断。R-hat 通过是必要条件，不是充分条件。

## 五、方差漂移：经典 R-hat 看不出，folded 能报警

再补一个诊断分工的例子。四条链里三条稳定在标准正态，第四条前半段标准差 0.94、后半段漂到 2.49（链内方差随时间变化、均值却没变）。这时四种诊断的读数分化了：经典 R-hat 1.0000，split R-hat 1.0002，rank-normalized split R-hat 1.0003，全都绿灯；只有 folded R-hat 报 1.068。

![图4 方差漂移链上四种R-hat的对比](/images/mcmc-convergence-rhat-ess/fig04_scale_drift.png)

原因是 folded R-hat 先把样本按中位数折叠成绝对值 $x-\text{median}(x)$，把尺度差异转成位置差异再算 R-hat，所以对「均值一样、方差不一样」这类漂移敏感。rank-normalized 版本对位置偏移和厚尾稳健，但对纯尺度漂移的这次案例几乎没反应。**结论不是「某个 R-hat 最好」，而是报告时应取 rank-normalized 与 folded 的较大者**（本脚本的最终 R-hat 就是这么算的），让两类失效都进得了警报。

## 六、链长、MCSE 与一个反直觉的尾部结果

最后一件事：多跑样本到底买到什么。在自由度 3 的厚尾目标上扫链长 500 到 8000，每档 4 条链。整体 ESS 从 351 涨到 2751，MCSE（均值估计的标准误）从 0.079 降到 0.030。用 $MCSE=sd/\sqrt{ESS}$ 反推，把 MCSE 乘回 $\sqrt{ESS}$ 得到的量在 1.48 到 2.00 之间、极差 0.52，大体稳定——这正是标度律该有的样子。

![图5 链长增加时整体ESS与尾部指示ESS的对比](/images/mcmc-convergence-rhat-ess/fig05_chain_length.png)

反直觉的是尾部：把样本转成「是否低于 5% 分位」的二值指示后再算 ESS，8000 步时尾部 ESS 是 6009，反而是整体 ESS 2751 的 2.18 倍。原因不在尾部更好采，而在二值化抹掉了数值的波动幅度——一个 0/1 指示序列的自相关结构比原始厚尾序列简单得多，IAT 更短。这是把 ESS 用在二值泛函上时的口径陷阱：**同一个 ESS 公式套在不同泛函上，数值不可横向比较**，别拿"尾部 ESS 更高"去论证分位数估计更准。

## 七、边界与实操清单

本文全部是 1 维目标，高维下模式数量随维度爆炸，多起点的重要性只增不减；随机游走 Metropolis 是效率最低的采样器之一，换成 HMC 或自适应Proposal会改变步长的具体数值，但「集体困在局部模式时 R-hat 失效」的结论与采样器无关。另外，folded R-hat 在极度偏斜的后验上可能过于灵敏，不能单凭一次报警就判定没收敛。

落到日常：报告 R-hat 时同时给出 rank-normalized 与 folded 的较大者；至少跑 4 条链并从分散初值起步；把目标均值、峰结构这些先验知道的真值拿来核对样本均值，别只信诊断标量；调参看 ESS 而不是看接受率；对尾部量单独评估 MCSE，别把整体 ESS 直接套用。做完这些，R-hat 绿灯才真正有点意义。

```python
# -*- coding: utf-8 -*-
"""MCMC 收敛诊断：R-hat 与 ESS 到底能保证什么。
自包含：随机游走 Metropolis + 经典/split/rank-normalized/folded R-hat + Geyer ESS
+ 四类实验（过度离散收敛、步长与 ESS、多峰卡住的 R-hat 盲点、链长与 MCSE）
+ 5 张真实计算图 + results.json。固定 seed，全部确定性。
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata, norm

SEED = 20261130
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "mcmc-convergence-rhat-ess")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


# ---------- 采样器 ----------
def rw_metropolis(logp, x0, step, n, rng):
    """一维随机游走 Metropolis，返回样本与接受率。"""
    x = float(x0)
    lp = logp(x)
    out = np.empty(n)
    acc = 0
    for i in range(n):
        y = x + step * rng.normal()
        lpy = logp(y)
        if np.log(rng.random()) < lpy - lp:
            x, lp = y, lpy
            acc += 1
        out[i] = x
    return out, acc / float(n)


def logp_normal(x):
    return -0.5 * x * x


def logp_bimodal(x):
    # 0.5*N(-5,1) + 0.5*N(5,1) 的 log 密度（忽略常数）
    a = -0.5 * (x + 5.0) ** 2
    b = -0.5 * (x - 5.0) ** 2
    m = max(a, b)
    return m + np.log(np.exp(a - m) + np.exp(b - m)) - np.log(2.0)


def logp_t3(x):
    # 自由度 3 的 Student-t log 密度（忽略常数）：-(nu+1)/2 * log(1+x^2/nu)
    return -2.0 * np.log(1.0 + x * x / 3.0)


# ---------- 诊断量 ----------
def split_chains(chains):
    m, n = chains.shape
    half = n // 2
    return np.vstack([chains[:, :half], chains[:, -half:]])


def rhat_basic(chains):
    chains = np.asarray(chains, float)
    m, n = chains.shape
    means = chains.mean(axis=1)
    W = chains.var(axis=1, ddof=1).mean()
    B = n * means.var(ddof=1)
    if W <= 1e-14:
        return float("inf")
    var_plus = (n - 1.0) / n * W + B / n
    return float(np.sqrt(var_plus / W))


def rank_normalize(x):
    r = rankdata(x)
    return norm.ppf((r - 0.375) / (len(x) + 0.25))


def rhat_rank(chains):
    sc = split_chains(chains)
    z = rank_normalize(sc.ravel()).reshape(sc.shape)
    return rhat_basic(z)


def rhat_folded(chains):
    sc = split_chains(chains)
    med = float(np.median(sc.ravel()))
    folded = np.abs(sc - med)
    z = rank_normalize(folded.ravel()).reshape(folded.shape)
    return rhat_basic(z)


def rhat_all(chains):
    classic = rhat_basic(chains)
    split = rhat_basic(split_chains(chains))
    rank = rhat_rank(chains)
    folded = rhat_folded(chains)
    return {"classic": classic, "split": split, "rank": rank,
            "folded": folded, "rhat": max(rank, folded)}


def iat_single(x):
    """Geyer initial-positive-monotone 自相关和的积分自相关时间。"""
    x = np.asarray(x, float)
    x = x - x.mean()
    n = len(x)
    nfft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(x, nfft)
    acov = np.fft.irfft(f * np.conj(f), nfft)[:n] / n
    if acov[0] <= 1e-14:
        return 1.0
    rho = acov / acov[0]
    # Geyer initial positive sequence：相邻偶数/奇数滞后成对求和，长度须对齐
    odd = rho[1:2 * ((n - 1) // 2):2]
    even = rho[2:2 * ((n - 1) // 2) + 1:2]
    pairs = odd + even
    pos = []
    for p in pairs:
        if p <= 0:
            break
        pos.append(p)
    if not pos:
        return 1.0
    mono = np.minimum.accumulate(np.asarray(pos))
    tau = -1.0 + 2.0 * float(mono.sum())
    return max(tau, 1.0)


def ess_of_chains(chains):
    """多链 ESS：合并自相关时间，按链长缩放。"""
    m, n = chains.shape
    taus = [iat_single(chains[k]) for k in range(m)]
    tau_bar = float(np.mean(taus))
    return float(m * n / tau_bar), tau_bar


def main():
    res = {}
    rng = np.random.default_rng(SEED)

    # ---- 实验1：过度离散初始化 → 收敛过程（trace + 各窗口 R-hat）----
    inits = rng.normal(0.0, 5.0, 4)
    chains1 = np.empty((4, 4000))
    acc1 = []
    for k in range(4):
        chains1[k], a = rw_metropolis(logp_normal, inits[k], 1.2, 4000,
                                      np.random.default_rng(SEED + 100 + k))
        acc1.append(a)
    windows = [100, 300, 800, 2000, 4000]
    rhat_curve = [rhat_all(chains1[:, :w])["rhat"] for w in windows]
    res["exp1"] = {
        "init": inits.tolist(),
        "accept_rate": float(np.mean(acc1)),
        "windows": windows,
        "rhat_curve": rhat_curve,
        "full": rhat_all(chains1),
        "ess_full": ess_of_chains(chains1)[0],
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for k in range(4):
        axes[0].plot(chains1[k], lw=0.6, alpha=0.8, label="chain %d" % (k + 1))
    axes[0].axhline(0.0, color="k", ls="--", lw=1)
    axes[0].set_xlabel("iteration"); axes[0].set_ylabel("x")
    axes[0].set_title("4 chains start far from the mode")
    axes[0].legend(fontsize=8)
    axes[1].plot(windows, rhat_curve, "o-")
    axes[1].axhline(1.01, color="r", ls="--", lw=1, label="1.01 threshold")
    axes[1].set_xscale("log"); axes[1].set_xlabel("iterations used")
    axes[1].set_ylabel("rank-normalized split R-hat")
    axes[1].set_title("R-hat falls as chains mix")
    axes[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig01_trace_rhat.png"), dpi=130); plt.close()

    # ---- 实验2：步长 → 接受率 → ESS（倒 U）----
    steps = [0.15, 0.4, 0.8, 1.5, 2.5, 4.0, 7.0, 12.0]
    acc_s, ess_s, iat_s = [], [], []
    for idx, st in enumerate(steps):
        ch = np.empty((3, 3000))
        ac = []
        for k in range(3):
            ch[k], a = rw_metropolis(logp_normal, 0.0, st, 3000,
                                     np.random.default_rng(SEED + 200 + 10 * idx + k))
            ac.append(a)
        e, tau = ess_of_chains(ch)
        acc_s.append(float(np.mean(ac)))
        ess_s.append(e)
        iat_s.append(tau)
    best = int(np.argmax(ess_s))
    res["exp2"] = {
        "steps": steps, "accept": acc_s, "ess": ess_s, "iat": iat_s,
        "best_step": steps[best], "best_ess": ess_s[best],
    }

    fig, ax1 = plt.subplots(figsize=(8.5, 4.4))
    ax1.plot(steps, acc_s, "o-", color="#1f77b4", label="acceptance rate")
    ax1.set_xlabel("proposal step size"); ax1.set_ylabel("acceptance rate", color="#1f77b4")
    ax2 = ax1.twinx()
    ax2.plot(steps, ess_s, "s--", color="#d62728", label="ESS")
    ax2.set_ylabel("ESS (of 9000 draws)", color="#d62728")
    ax1.axvline(steps[best], color="gray", ls=":")
    ax1.set_title("ESS peaks at an intermediate step size")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig02_step_ess.png"), dpi=130); plt.close()

    # ---- 实验3：多峰卡住 —— R-hat 绿灯但均值完全错 ----
    # 4 条链都从 +5 峰出发，步长小到跨不过中间的谷
    ch_green = np.empty((4, 6000))
    for k in range(4):
        ch_green[k], _ = rw_metropolis(logp_bimodal, 5.0, 0.30, 6000,
                                       np.random.default_rng(SEED + 300 + k))
    rg = rhat_all(ch_green)
    eg, _ = ess_of_chains(ch_green)
    mean_green = float(ch_green.mean())
    frac_left_green = float((ch_green < 0).mean())
    # 对照：从 -5/+5 混合出发 + 更大步长，能跨峰
    ch_mix = np.empty((4, 6000))
    for k in range(4):
        x0 = -5.0 if k % 2 == 0 else 5.0
        ch_mix[k], _ = rw_metropolis(logp_bimodal, x0, 1.6, 6000,
                                     np.random.default_rng(SEED + 320 + k))
    rm = rhat_all(ch_mix)
    mean_mix = float(ch_mix.mean())
    frac_left_mix = float((ch_mix < 0).mean())
    res["exp3"] = {
        "true_mean": 0.0,
        "stuck": {"rhat": rg, "ess": eg, "mean": mean_green,
                  "frac_left": frac_left_green, "bias": abs(mean_green)},
        "mixing": {"rhat": rm, "ess": ess_of_chains(ch_mix)[0], "mean": mean_mix,
                   "frac_left": frac_left_mix, "bias": abs(mean_mix)},
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].hist(ch_green.ravel(), bins=70, density=True, color="#d62728", alpha=0.75)
    axes[0].axvline(0.0, color="k", ls="--", label="true mean = 0")
    axes[0].axvline(mean_green, color="blue", lw=2, label="sample mean = %.2f" % mean_green)
    axes[0].set_title("All 4 chains trapped in +5 mode\nR-hat=%.3f (green)" % rg["rhat"])
    axes[0].legend(fontsize=8)
    axes[1].hist(ch_mix.ravel(), bins=70, density=True, color="#2ca02c", alpha=0.75)
    axes[1].axvline(0.0, color="k", ls="--", label="true mean = 0")
    axes[1].axvline(mean_mix, color="blue", lw=2, label="sample mean = %.2f" % mean_mix)
    axes[1].set_title("Chains cross both modes\nR-hat=%.3f" % rm["rhat"])
    axes[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig03_multimodal_trap.png"), dpi=130); plt.close()

    # ---- 实验4：非平稳方差链 —— 经典 R-hat 失灵，folded/rank 报警 ----
    # 链1-3 稳定 N(0,1)；链4 前半 N(0,1)、后半 N(0,2.5)（方差漂移）
    rng4 = np.random.default_rng(SEED + 400)
    ch_scale = np.empty((4, 4000))
    for k in range(3):
        ch_scale[k], _ = rw_metropolis(logp_normal, 0.0, 1.2, 4000,
                                       np.random.default_rng(SEED + 410 + k))
    half, _ = rw_metropolis(logp_normal, 0.0, 1.2, 2000, np.random.default_rng(SEED + 415))
    wide, _ = rw_metropolis(lambda x: -0.5 * x * x / (2.5 ** 2), 0.0, 3.0, 2000,
                            np.random.default_rng(SEED + 416))
    ch_scale[3] = np.concatenate([half, wide])
    r_scale = rhat_all(ch_scale)
    res["exp4"] = {"rhat": r_scale,
                   "chain4_sd_first": float(ch_scale[3, :2000].std()),
                   "chain4_sd_second": float(ch_scale[3, 2000:].std())}

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    labels = ["classic", "split", "rank", "folded"]
    vals = [r_scale[k] for k in labels]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    bars = ax.bar(labels, vals, color=colors, alpha=0.85)
    ax.axhline(1.01, color="k", ls="--", lw=1)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, "%.3f" % v, ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("R-hat"); ax.set_title("A chain with drifting scale: which diagnostic reacts?")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig04_scale_drift.png"), dpi=130); plt.close()

    # ---- 实验5：厚尾目标下，链长 → ESS / MCSE；尾部二值指示的 ESS 反转 ----
    lengths = [500, 1000, 2000, 4000, 8000]
    ess_v, mcse_v, tail_ess_v = [], [], []
    for L in lengths:
        ch = np.empty((4, L))
        for k in range(4):
            ch[k], _ = rw_metropolis(logp_t3, 0.0, 1.8, L,
                                     np.random.default_rng(SEED + 500 + 7 * L + k))
        e, tau = ess_of_chains(ch)
        sd = float(ch.std())
        ess_v.append(e)
        mcse_v.append(sd / np.sqrt(e))
        # 尾部指示：低于该样本 5% 分位（t3 尾部事件），ESS 通常显著低于整体
        thr = float(np.quantile(ch, 0.05))
        ind = (ch <= thr).astype(float)
        te, _ = ess_of_chains(ind)
        tail_ess_v.append(te)
    # MCSE 的标度律检验：MCSE ~ sd/sqrt(ESS)，故 mcse*sqrt(ess) 应≈常数 sd
    mcse_scaled = [m * np.sqrt(e) for m, e in zip(mcse_v, ess_v)]
    res["exp5"] = {
        "lengths": lengths, "ess": ess_v, "mcse": mcse_v, "tail_ess": tail_ess_v,
        "tail_ratio_last": tail_ess_v[-1] / ess_v[-1],
        "mcse_scaled": mcse_scaled,
        "mcse_scaled_spread": float(max(mcse_scaled) - min(mcse_scaled)),
    }

    fig, ax1 = plt.subplots(figsize=(8.5, 4.4))
    ax1.plot(lengths, ess_v, "o-", color="#1f77b4", label="bulk ESS")
    ax1.set_xlabel("draws per chain (x4 chains)"); ax1.set_ylabel("bulk ESS", color="#1f77b4")
    ax1.legend(loc="upper left", fontsize=8)
    ax2 = ax1.twinx()
    ax2.plot(lengths, tail_ess_v, "s--", color="#d62728", label="tail-flag ESS (x<q05)")
    ax2.set_ylabel("tail-flag ESS", color="#d62728")
    ax2.legend(loc="lower right", fontsize=8)
    ax1.set_title("Longer chains raise both; a rare tail flag mixes faster")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig05_chain_length.png"), dpi=130); plt.close()

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(res, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
```

