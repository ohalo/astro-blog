---
title: "99% 分位数的完整样本自助区间只有 84.7% 覆盖：把 m 降到 n^0.85 才补到 92.7%，但区间宽度要多付 78%"
description: "Pareto 尾指数 2.5、n=1600 的已知真值实验：99% 分位数真值 6.3096，完整样本自助的基本型区间覆盖 84.7%，漏掉的上侧占 12%，m=n^0.85 基本型覆盖 92.7%、宽度从 2.4579 涨到 4.3716。m 指数从 0.55 扫到 1.00，基本型覆盖先 100% 过宽再降到 84.7%，呈两头不讨好的形态；百分位型同宽但中心不同，小 m 下覆盖率 100% 是区间过宽而非更准。尾指数 1.8 到 8.0 的扫描里 m-out-of-n 覆盖 93.3%–97.3%，完整样本只有 81.3%–86.7%。附完整可运行代码与五张真实计算图。"
publishDate: '2026-12-05T10:05:00Z'
tags:
  - 量化
  - 风险管理
  - 自助法
  - Python
language: zh
difficulty: advanced
image: "/images/m-out-of-n-bootstrap-tail-quantile/fig02_exponent_coverage.png"
---

## 一、结论先行：分位数越靠尾部，自助越不能直接抽 n 个

风险部门要 99% 分位的损失阈值，并附上置信区间。最顺手的办法是 bootstrap：从历史样本里有放回抽 $n$ 个，重算分位数，取 2.5% 和 97.5% 分位当端点。这个方法对均值、回归系数都很好用，但对极端分位数会出问题——重抽样本的尾部完全由原样本最靠外的那十几个观测决定，自助分布离散、偏斜，且不对称。

本文在已知真值的 Pareto 分布上把问题量化（尾指数 $\alpha=2.5$、$n=1600$、$p=0.99$、真值 6.3096、180 个自助重复、每档 150 次独立实验）：

- 完整样本自助的**基本型**区间覆盖 84.7%，远低于名义 95%；漏掉的部分严重偏向上侧（上侧 12.0%，下侧只有 3.3%）。
- 把重抽样本量降到 $m=n^{0.85}=529$，基本型覆盖升到 92.7%，代价是平均宽度从 2.4579 涨到 4.3716，多付 78%。
- 指数 $b$ 从 0.55 扫到 1.00，基本型覆盖从 100% 一路滑到 84.7%；小 $m$ 那端的 100% 不是更准，而是区间宽到 22.2712 的保守覆盖。
- 尾指数从 1.8 扫到 8.0，$m=n^{0.85}$ 的覆盖始终在 93.3%–97.3%，完整样本自助只有 81.3%–86.7%。

![自助分布尺度与区间宽度](/images/m-out-of-n-bootstrap-tail-quantile/fig01_bootstrap_scale.png)

## 二、为什么不一致性发生在尾部

对样本分位数 $\widehat q_p$，只要密度在真值处为正且 $p$ 固定，$\sqrt n(\widehat q_p-q_p)$ 依分布收敛到正态，完整样本 bootstrap 就有一致性。这个条件在尾部会破：$p=0.99$、$n=1600$ 时，原样本里只有约 16 个观测落在尾上，分位数由第 $\lceil pn\rceil=1584$ 个次序统计量决定。重抽一次，这个位置上的观测可能来自那 16 个里的任意一个；自助分布的离散度由极少数次序统计量支配，而不是由平滑的密度决定。

m-out-of-n bootstrap 的修法是把重抽样本量改成 $m$，满足 $m\to\infty$ 且 $m/n\to0$。直觉是：只要 $m$ 相对 $n$ 足够小，重抽样本里的分位数位置离真正极端区更远，局部密度近似更成立；同时 $m$ 还要足够大，让 $m(1-p)$ 不至于接近零。本文 $m=n^{0.85}=529$ 时期望尾样本数 5.29，$n^{0.75}=252$ 时只有 2.52——后面会看到这个差别怎样决定极端分位的覆盖。

实现上用多项计数代替真正复制样本：对容量 $m$ 的重抽，生成每个原始观测被抽中的次数，累加找到第 $\lceil pm\rceil$ 个次序统计量的位置即可。这个技巧让 150 次实验 × 6 个 $b$ 档 × 180 个自助重复在单机几十秒内跑完，且和直接重抽的结果同分布。

### 尺度不是全部问题

一个常见的解释是「完整样本自助把不确定性估小了」，但本文的数据不支持这个说法。150 次独立实验给出的样本分位数标准差是 0.6102，完整样本自助分布的平均标准差是 0.6865，反而略大 12.5%；$m=n^{0.85}$ 的是 1.1881，$m=n^{0.70}$ 的更是 3.0278。也就是说，完整样本自助并没有把尺度压扁，它的区间宽度 2.4279 和正态近似下的 3.92×0.6102=2.3920 几乎一致。这里的 2.4279 来自尺度诊断那一组随机流，第四节 $b=1.00$ 档报的 2.4579 来自指数扫描，两档数字略有差异是重复抽样噪声，不应混用为同一估计。

那为什么只有 84.7% 覆盖？看漏报方向就明白了：完整样本基本型有 12.0% 的实验真值高于区间上界，只有 3.3% 低于下界。基本型用自助分布做镜像，等于假设抽样分布左右对称；重尾分位数的抽样分布右偏，镜像之后上侧被切掉一块。m-out-of-n 的改进并非把尺度估得更准，而是把区间加宽到足以容纳这块偏斜——这是「买稳健」，不是「估得更精细」。

## 三、区间口径：同样宽，中心不同

基本型区间把自助分布关于点估计镜像过来：

$$
[\,2\widehat q_p-q^*_{0.975},\ 2\widehat q_p-q^*_{0.025}\,],
$$

百分位型区间直接取自助分位数 $[q^*_{0.025},q^*_{0.975}]$。两者宽度完全相同，差的只是中心——这解释了本文一个反直觉的结果：小 $m$ 时百分位型覆盖 100%，基本型也能到 100%，但两者都宽得离谱；$m=n$ 时百分位型覆盖 96.0%，基本型只有 84.7%。

![指数 b 对覆盖率与区间宽度的影响](/images/m-out-of-n-bootstrap-tail-quantile/fig02_exponent_coverage.png)

原因在于中心偏移的方向。$m<n$ 时，容量 $m$ 的重抽分位数系统性低于 $n$ 样本分位数，百分位区间整体下移；但它的宽度同时膨胀到足以盖住真值，于是表现为过度保守。基本型把这段下移镜像成上移，宽度没变，却把区间推向真值——在 $m=n^{0.85}$ 时正好把覆盖补到接近名义。$m=n$ 时没有下移可镜像，重尾分布右偏，基本型把偏斜也镜像过去，上侧漏掉 12% 就来自这里。这和[BCa 区间](/blog/bca-bootstrap-confidence-interval/)处理的是同一类偏斜问题，只是 BCa 靠 $z_0$ 和加速因子修正分位数位置，本文靠改变重抽尺度。

## 四、m 的选择是两头不讨好的折中

![期望尾样本数与覆盖率](/images/m-out-of-n-bootstrap-tail-quantile/fig03_tail_count.png)

指数扫描给出一条清晰的曲线：$b=0.55$（$m=57$，期望尾样本 0.57）时基本型覆盖 100%、宽度 22.2712；$b=0.75$（$m=252$，尾样本 2.52）时覆盖 98.7%、宽度 7.0280；$b=0.85$（$m=529$，尾样本 5.29）时覆盖 92.7%、宽度 4.3716；$b=0.95$（$m=1106$，尾样本 11.06）时掉到 88.7%、宽度 2.9000；$b=1.00$ 时 84.7%、宽度 2.4579。

这里不能读出「$b$ 越小越好」。小 $m$ 的 100% 覆盖是用 9 倍于完整样本的区间换来的，对风控来说等于没有给出可用的阈值；$b=0.85$ 附近的 92.7% 才是在覆盖和精度之间较划算的点。还要注意这个点是本文 DGP 下调出来的：$m$ 的选择本身是隐藏调参，换个尾指数或分位水平就得重看，不能把 0.85 当成通用常数。

### 与极值理论的接口

极值理论给极端分位数提供另一条路：先估计广义极值分布的形状参数 $\xi=1/\alpha$，再用极值分位数公式外推。它的样本效率更高，但强依赖「超过阈值的观测近似服从广义帕累托分布」这个假设，阈值选择本身就是调参。m-out-of-n bootstrap 不对尾部形状做参数假设，代价是只用到了重抽样本里的少数尾部次序统计量，区间偏宽。实务里可以两者并跑：极值理论给点估计，自助给覆盖诊断；若两者在尾部给出差异很大的区间，说明尾指数估计或阈值选择不稳，比单一方法给出的漂亮数字更值得警惕。

## 五、尾变轻与分位更极端时的边界

![尾指数对两种区间覆盖率的影响](/images/m-out-of-n-bootstrap-tail-quantile/fig04_tail_index.png)

把 Pareto 尾指数 $\alpha$ 从 1.8 扫到 8.0（越小尾越重），$m=n^{0.85}$ 的基本型覆盖在 93.3%–97.3% 之间，完整样本基本型在 81.3%–86.7% 之间。有意思的是，即使 $\alpha=8.0$ 已经属于轻得多的尾，完整样本仍没有恢复到名义水平——这说明本实验里的问题不只是「方差无穷导致 bootstrap 不一致」，**偏斜下的镜像区间本身就把上侧尾部切掉了一块**。反过来，m-out-of-n 的优势也不只存在于极重尾区，它更像是用更宽的区间买稳健。

![目标分位水平与指数的交互](/images/m-out-of-n-bootstrap-tail-quantile/fig05_quantile_level.png)

分位水平 $p$ 从 0.90 扫到 0.995，完整样本覆盖从 90.0% 一路掉到 72.7%；$m=n^{0.85}$ 从 99.3% 掉到 90.0%；$m=n^{0.75}$ 始终在 98.7%–100%。也就是说 $p$ 越靠近 1，越需要更小的 $m$ 来避开极端次序统计量的离散性——这和理论条件 $m(1-p)\to\infty$ 并不矛盾，因为有限样本里还要同时控制离散度。做 99.5% VaR 时直接套用 99% 调出来的 $b$，覆盖率会掉到 90%。

## 六、适用边界与校验清单

本文所有数字来自单变量 Pareto 样本，没有加入波动率聚集、序列相关和多资产依赖；真实收益的极值指数还要先估计，而估计本身有误差。若尾部被截断（比如涨跌停或风控熔断），Pareto 近似也不成立。另一条思路是用[重要性采样](/blog/importance-sampling-tail-var/)直接把尾部事件搬到采样中心，它解决的是「尾部样本太少」，m-out-of-n 解决的是「自助分布不一致」，两者不是替代关系。

最后提醒一个工程细节：本文的重抽用多项计数定位第 $\lceil pm\rceil$ 个次序统计量，因此区间端点是经验分布的某个实际观测值，不会插值出样本里不存在损失水平。这对风险报告是优点——端点可追溯到历史日期；但也意味着样本量越小，端点越可能在少数几个历史极值之间跳动。若报告要求端点平滑，应改用插值分位数并重新校准覆盖，不能把本文的 $b=0.85$ 直接搬过去。

上线前建议按这个顺序核对：报告 $\alpha$ 或极值指数的估计及其不确定性；同时给出 $m$、$b$ 和期望尾样本数 $m(1-p)$；基本型与百分位型的覆盖和宽度一起看，别把过度保守当成更准；分位水平变化时重新校准 $b$；最后用本文代码在自有数据上重跑，确认上侧漏报比例没有偏到名义水平之外。

```python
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
```

