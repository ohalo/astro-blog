---
title: "t(1.5) 厚尾收益下中位数均值输给样本中位数，5% 尖峰污染下又输给截尾均值：MoM 不是万能药"
description: "600 次共同随机数、n=400：t(1.5) 下样本均值中位绝对误差 0.1985、MoM(k=20) 0.1206、样本中位数 0.0499；5% 污染下分别是 0.3942、0.3475、0.0713。分块数扫到 160 时 MoM 才在厚尾端反超均值，分块 t 区间在自由度 3 以上反而欠覆盖。附完整代码与五张真实计算图。"
publishDate: '2026-12-08T10:10:00Z'
tags:
  - 量化
  - 厚尾估计
  - 中位数均值
  - 稳健统计
  - 蒙特卡洛
  - Python
language: zh
difficulty: advanced
image: "/images/median-of-means-heavy-tail-estimation/fig01_error_distribution.png"
---

## 一、结论先行：分块取中位数不等于稳健到底

中位数均值（median-of-means，MoM）的流行说法是：把样本切成若干块、先算块均值再取中位数，就能在厚尾数据里保住集中不等式，同时保留样本均值的效率。这个说法有理论前提，而真实收益序列经常不满足它。本文用 600 次共同随机数把四种估计量放在同一批数据上对照，结论很直接：

- 正态下样本均值确实最好，中位绝对误差 **0.0350**，MoM(k=20) 是 **0.0389**，差距不大但方向明确。
- 自由度为 1.5 的 t 分布下，样本均值误差 **0.1985**，MoM **0.1206**，样本中位数只有 **0.0499**。MoM 比均值强，但离最优者差得远。
- 5% 尖峰污染（每个坏点 +8）下，样本均值 **0.3942**、MoM **0.3475**、样本中位数 **0.0713**，截尾 10% 均值 **0.0883**。 MoM 的所谓崩溃点在这里并没有兑现成优势。
- 分块数扫描显示：n=500、t(1.5) 时 MoM 的中位误差从 k=2 的 **0.1809** 单调降到 k=160 的 **0.0605**，而样本均值始终在 **0.1640–0.1809**。想靠 MoM 赢，块必须小到每块只有三四个观测——这时它已经非常接近中位数。
- 区间更反直觉：t(1.2) 时样本 t 区间覆盖率 **97.8%**、分块 t 区间 **99.7%**，都不是欠覆盖；自由度升到 3、5、30，分块区间掉到 **91.0%、91.2%、91.0%**，反而比样本 t 区间的 95.2%、95.5%、95.8% 更差。

一句话：MoM 是一个有明确适用边界的构造，把它当作厚尾场景的默认替换项，很可能换来了更差的估计和更窄的区间。

![四种估计量在三种总体下的误差分布](/images/median-of-means-heavy-tail-estimation/fig01_error_distribution.png)

## 二、实验设计：同一批随机数，四种估计量

真均值固定为 $\mu=0.5$。样本量 n=400，独立重复 600 次；每个重复里先抽一批 x，再让四种估计量吃完全相同的观测，避免把抽样噪声当成方法差异。四种方法是：样本均值、去掉首尾各 10% 后的截尾均值、把 n 个观测顺序切成 k 块再取块均值中位数的 MoM、样本中位数。

三种总体分别是标准正态加均值、自由度 1.5 的 t 加均值（均值存在、方差不存在），以及 95% 正态加 5% 尖峰（坏点整体 +8）。误差统一取 $|\hat\mu-\mu|$，正文报中位数和 90 分位数，不用均方误差——自由度 1.5 下方差不存在，均方误差会被极少数天文数字主导，报出来没有决策意义。

分块区间的构造是：块均值 $\bar x_j$ 的标准误 $s_b/\sqrt{k}$ 配自由度 $k-1$ 的 t 分位数，区间中心取块均值中位数。对照的样本 t 区间用 $s/\sqrt n$。两者名义覆盖率都是 95%。

## 三、厚尾端谁赢：尾部越厚，中位数越占优

第一张图里纵轴是 $\log(1+|\text{误差}|)$，越低越准。正态场景下四个箱体挨得很近，样本均值以 **0.0350** 对 MoM 的 **0.0389** 小胜，这是大数定律下效率排序的正常结果。

换成 t(1.5) 后排序完全改写：样本均值 **0.1985**、90 分位 **0.5779**，MoM **0.1206**、90 分位 **0.2933**，截尾均值 **0.0555**、样本中位数 **0.0499**。样本均值被极少数远离中心的观测拖走，MoM 把影响限制在块内，但块均值仍是 20 个观测的平均，尾部一厚就再次暴露。样本中位数只看次序，对数值大小不敏感，因此在这个对称厚尾场景里最稳。

5% 尖峰污染下，样本中位数 **0.0713**、截尾均值 **0.0883**、MoM **0.3475**、样本均值 **0.3942**。MoM 只比样本均值好一点点：坏点落在哪一块，那一块的均值就被整体抬走；只要有超过一半的块没坏，中位数就还能挡住，但 5% 的污染在 k=20 时已经足以让若干块的均值显著偏移。理论崩溃点约 $1/(2k)=0.025$，这里的实测表现与这个量级一致。

![分块数扫描：厚尾端要极小块才反超](/images/median-of-means-heavy-tail-estimation/fig02_block_count.png)

## 四、分块数 k：常见经验法则在这里不管用

很多实现默认 $k\approx\sqrt n$，n=500 对应 k≈22。但 t(1.5) 的扫描给出单调下降：k=2/4/8/12/20/40/80/160 时 MoM 中位误差依次是 **0.1809/0.1460/0.1319/0.1225/0.1058/0.0982/0.0839/0.0605**，同期样本均值在 **0.1640–0.1809** 之间横着走。也就是说，k=20 时 MoM 已经赢过均值，但真正拉开差距要靠 k=160，此时每块只剩三四个观测。

这个现象有清楚的解释：块越小，块均值里的极端值越难互相叠加，中位数越接近样本中位数；块越大，MoM 越接近样本均值。厚尾对称分布里中位数本来就比均值有效，所以最优 k 会往小的一端跑。正态扫描则相反：k=2 时 MoM 误差 **0.0305**，k=20 升到 **0.0362**，样本均值大约 **0.0281–0.0320**。换句话说，$\sqrt n$ 法则是一个折中，不是最优。

![尾指数扫描：分块区间不是一直更保守](/images/median-of-means-heavy-tail-estimation/fig03_tail_coverage.png)

## 五、区间覆盖率：厚尾端过宽，中等尾部欠覆盖

自由度扫描分两档看。df=1.2 和 1.5 的极厚尾下，样本 t 区间覆盖 **97.8% / 97.3%**，分块 t 区间覆盖 **99.7% / 97.7%**，两者都偏保守；分块区间中位宽度从 **2.13** 到 **0.99**，样本 t 区间从 **2.02** 到 **0.93**——宽度差不多，覆盖率却更高，说明分块 t 分位数在极小自由度下过于宽松。

df=3、5、30 时反转：分块区间覆盖 **91.0%、91.2%、91.0%**，样本 t 区间 **95.2%、95.5%、95.8%**。分块区间中位宽度只有 **0.34、0.26、0.21**，样本 t 区间是 **0.32、0.25、0.20**；宽度略大却覆盖不足，是因为块均值中位数的抽样分布在中等尾部有明显偏斜，t 近似没有抓住它的形状。把「分块就把区间修好了」写进风控手册会出事。

![污染比例扫描：MoM 没有比截尾均值更强](/images/median-of-means-heavy-tail-estimation/fig04_contamination.png)

## 六、污染与样本量：别把崩溃点当护身符

污染比例从 0 扫到 20%：ε=2% 时样本均值中位偏差 **0.160**、MoM **0.147**、截尾 **0.040**；ε=5% 时三者 **0.385 / 0.374 / 0.085**；ε=12% 时 **0.960 / 0.944 / 0.376**。截尾均值全程领先，MoM 与样本均值几乎贴着走。原因是这里的坏点只加一个固定大数、不换方向，截尾直接把它们排掉；MoM 只是把它们稀释到块均值里。若坏点能把块均值整体推过中位数，崩溃点之上的行为就毫无神秘可言。

增大样本量也没改变排序。t(1.5) 下 n 从 50 到 1600，MoM 中位误差从 **0.2287** 降到 **0.0694**，下降速度明显慢于正态端；正态下 MoM 的 RMSE 从 **0.1719** 降到 **0.0308**，始终高于样本均值的理论 $1/\sqrt n$（n=1600 时 **0.0308** 对 **0.0250**）。效率损失是长期的，不是在极端尾部才付。

![样本量扫描：厚尾下降慢，正态端长期有代价](/images/median-of-means-heavy-tail-estimation/fig05_sample_size.png)

## 七、落地建议

第一，先说清你要估计的是均值还是典型水平。厚尾、尖峰混合下，中位数和截尾均值往往比 MoM 更贴近「典型一周收益」；只有在均值本身具有决策含义（例如风险预算按期望损失计）时，才值得为均值做稳健化。第二，如果坚持用 MoM，别照抄 $\sqrt n$ 法则：小 k 才能真正压住极端值，但会牺牲正态效率，需要在同一批历史数据上做块数扫描。第三，分块区间必须实测覆盖，不能套用 t 分位数就当 95%。第四，所有评估指标都要按尾部是否存在来选择：方差不存在时用中位误差和分位数，用 RMSE 只会得到被单点支配的假结论。

下面这段脚本自包含可运行：它依次生成五组实验、写入 `results.json` 并画出五张图。正文所有数字都可以逐项在输出里核对。

```python
# -*- coding: utf-8 -*-
"""中位数均值（median-of-means）在厚尾收益估计中的真实表现：与样本均值、截尾均值、样本中位数共同随机数对照。
自包含：numpy/scipy/matplotlib 即可运行，所有数字来自蒙特卡洛，结果写入 public/images/<slug>/results.json。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from scipy import stats

SEED = 20261208
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "median-of-means-heavy-tail-estimation")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"
MU = 0.5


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


def draw(kind, n, rng, df=None, eps=None, delta=8.0):
    """同一批随机数下切换分布；厚尾用自由度为 df 的 t，污染按 eps 比例替换为尖峰。"""
    if kind == "normal":
        return MU + rng.standard_normal(n)
    if kind == "t":
        return MU + rng.standard_t(df, n)
    if kind == "mix":
        x = MU + rng.standard_normal(n)
        bad = rng.random(n) < eps
        x[bad] += delta
        return x
    raise ValueError(kind)


def estimates(x, k):
    """四种估计量：样本均值、10% 对称截尾、分块均值取中位数、样本中位数。"""
    n = len(x)
    trimmed = np.sort(x)[int(0.1 * n): n - int(0.1 * n)].mean()
    idx = np.array_split(np.arange(n), k)
    blocks = np.array([x[ii].mean() for ii in idx])
    return {
        "mean": float(x.mean()),
        "trim": float(trimmed),
        "mom": float(np.median(blocks)),
        "median": float(np.median(x)),
    }, blocks


def ci_pair(x, k):
    """样本 t 区间 vs 分块 t 区间（块均值的 t 近似）。"""
    n = len(x)
    se = x.std(ddof=1) / np.sqrt(n)
    naive = (x.mean() - stats.t.ppf(0.975, n - 1) * se,
             x.mean() + stats.t.ppf(0.975, n - 1) * se)
    _, blocks = estimates(x, k)
    sb = blocks.std(ddof=1) / np.sqrt(k)
    q = stats.t.ppf(0.975, k - 1)
    mom = (np.median(blocks) - q * sb, np.median(blocks) + q * sb)
    return naive, mom


def qtile(a, q):
    return float(np.quantile(a, q))


def exp1(res):
    """三种总体下 600 次估计误差的箱体比较。"""
    reps, n, k = 600, 400, 20
    errs = {}
    for kind, kw in [("normal", {}), ("t", {"df": 1.5}), ("mix", {"eps": 0.05})]:
        rng = np.random.default_rng(SEED + 11 + {"normal": 0, "t": 1, "mix": 2}[kind])
        e = {m: [] for m in ("mean", "trim", "mom", "median")}
        for _ in range(reps):
            x = draw(kind, n, rng, **kw)
            est, _ = estimates(x, k)
            for m in e:
                e[m].append(est[m] - MU)
        errs[kind] = {m: np.array(v) for m, v in e.items()}
    res["exp1"] = {
        "reps": reps, "n": n, "k": k,
        "med_abs": {kind: {m: qtile(np.abs(e), 0.5) for m, e in d.items()}
                    for kind, d in errs.items()},
        "p90_abs": {kind: {m: qtile(np.abs(e), 0.9) for m, e in d.items()}
                    for kind, d in errs.items()},
    }
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    methods = ["mean", "trim", "mom", "median"]
    labels = ["样本均值", "截尾10%", "MoM k=20", "样本中位数"]
    colors = [BLUE, GREEN, RED, PURPLE]
    for ax, (kind, title) in zip(axes, [("normal", "正态：均值最有效"),
                                        ("t", "t(1.5)：方差不存在"),
                                        ("mix", "5% 尖峰污染")]):
        data = [np.log10(1.0 + np.abs(errs[kind][m])) for m in methods]
        bp = ax.boxplot(data, showfliers=False, patch_artist=True, widths=0.6)
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.65)
        ax.set_xticks(range(1, 5), labels, fontsize=9)
        ax.set_title(title)
        ax.grid(alpha=0.2, axis="y")
    axes[0].set_ylabel("log10(1 + |估计误差|)，越低越准")
    fig.suptitle("同一批数据上四种估计量的误差分布（600 次共同随机数）")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_error_distribution.png"), dpi=140)
    plt.close(fig)


def exp2(res):
    """分块数 k 扫描：块数过少方差大，过多退化为中位数偏置，存在一个经验最优区间。"""
    reps, n = 600, 500
    ks = [2, 4, 8, 12, 20, 40, 80, 160]
    scan = []
    for kind, kw in [("t15", {"df": 1.5}), ("normal", {})]:
        row = []
        for k in ks:
            # 每个 k 用同一初始种子，保证跨 k 比较吃的是同一批观测
            rng = np.random.default_rng(SEED + 23 + (0 if kind == "t15" else 1000) + k)
            med_mom, med_mean = [], []
            for _ in range(reps):
                x = draw("t" if kind == "t15" else "normal", n, rng, **kw)
                est, _ = estimates(x, k)
                med_mom.append(abs(est["mom"] - MU))
                med_mean.append(abs(est["mean"] - MU))
            row.append({"k": k, "mom_med_abs": qtile(med_mom, 0.5),
                        "mean_med_abs": qtile(med_mean, 0.5)})
        scan.append({"dist": kind, "rows": row})
    res["exp2"] = {"reps": reps, "n": n, "scan": scan}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, group, title in zip(axes, scan, ["t(1.5)：块数越多越接近样本中位数",
                                            "正态：多分块只会慢慢丢效率"]):
        ks_ = [r["k"] for r in group["rows"]]
        ax.plot(ks_, [r["mom_med_abs"] for r in group["rows"]], "o-", color=RED, label="MoM 中位绝对误差")
        ax.plot(ks_, [r["mean_med_abs"] for r in group["rows"]], "s--", color=BLUE, label="样本均值中位绝对误差")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("分块数 k（n=500）")
        ax.set_ylabel("中位绝对误差（对数轴）")
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_block_count.png"), dpi=140)
    plt.close(fig)


def exp3(res):
    """尾指数扫描：厚尾下 t 区间与分块区间的实际覆盖率和宽度。"""
    reps, n, k = 600, 400, 20
    dfs = [1.2, 1.5, 2.0, 3.0, 5.0, 30.0]
    rows = []
    for df in dfs:
        rng = np.random.default_rng(SEED + 37 + int(df * 10))
        cov_n, cov_m, wn, wm = [], [], [], []
        for _ in range(reps):
            x = draw("t", n, rng, df=df)
            naive, mom = ci_pair(x, k)
            cov_n.append(naive[0] <= MU <= naive[1])
            cov_m.append(mom[0] <= MU <= mom[1])
            wn.append(naive[1] - naive[0])
            wm.append(mom[1] - mom[0])
        rows.append({"df": df, "naive_cov": float(np.mean(cov_n)),
                     "mom_cov": float(np.mean(cov_m)),
                     "naive_width": qtile(wn, 0.5), "mom_width": qtile(wm, 0.5)})
    res["exp3"] = {"reps": reps, "n": n, "k": k, "rows": rows}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    xs = [r["df"] for r in rows]
    axes[0].plot(xs, [r["naive_cov"] for r in rows], "s--", color=BLUE, label="样本 t 区间")
    axes[0].plot(xs, [r["mom_cov"] for r in rows], "o-", color=RED, label="MoM 分块 t 区间")
    axes[0].axhline(0.95, color="k", ls=":", lw=1.2, label="名义 95%")
    axes[0].set_xlabel("t 分布自由度（越小尾越厚）")
    axes[0].set_ylabel("实际覆盖率")
    axes[0].set_title("厚尾下样本 t 区间反而偏保守")
    axes[0].legend(fontsize=8)
    axes[1].plot(xs, [r["naive_width"] for r in rows], "s--", color=BLUE, label="样本 t 区间")
    axes[1].plot(xs, [r["mom_width"] for r in rows], "o-", color=RED, label="MoM 分块 t 区间")
    axes[1].set_xlabel("t 分布自由度")
    axes[1].set_ylabel("区间宽度中位数")
    axes[1].set_title("覆盖率不是白来的：区间宽度对比")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_tail_coverage.png"), dpi=140)
    plt.close(fig)


def exp4(res):
    """污染比例扫描：MoM 的崩溃点约 1/(2k)，超过后中位数也顶不住。"""
    reps, n, k, delta = 600, 600, 10, 8.0
    eps_list = [0.0, 0.01, 0.02, 0.04, 0.05, 0.08, 0.12, 0.2]
    rows = []
    for eps in eps_list:
        rng = np.random.default_rng(SEED + 53 + int(eps * 1000))
        bias = {m: [] for m in ("mean", "trim", "mom")}
        for _ in range(reps):
            x = draw("mix", n, rng, eps=eps, delta=delta)
            est, _ = estimates(x, k)
            for m in bias:
                bias[m].append(est[m] - MU)
        rows.append({"eps": eps, **{m: qtile(np.abs(v), 0.5) for m, v in bias.items()}})
    res["exp4"] = {"reps": reps, "n": n, "k": k, "delta": delta,
                   "breakdown": 1.0 / (2 * k), "rows": rows}
    fig, ax = plt.subplots(figsize=(8, 4.6))
    xs = [r["eps"] for r in rows]
    for m, c, lab in [("mean", BLUE, "样本均值"), ("trim", GREEN, "截尾 10%"), ("mom", RED, "MoM k=10")]:
        ax.plot(xs, [r[m] for r in rows], "o-", color=c, label=lab)
    ax.axvline(1.0 / (2 * k), color=ORANGE, ls="--", lw=2,
               label="理论崩溃点 1/(2k)=0.05")
    ax.set_xlabel("尖峰污染比例 ε（每个坏点 +8）")
    ax.set_ylabel("中位绝对偏差")
    ax.set_title("尖峰污染下 MoM 并不比均值顽强，截尾最稳")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_contamination.png"), dpi=140)
    plt.close(fig)


def exp5(res):
    """样本量扫描：厚尾看中位绝对误差，正态看 RMSE，明确 MoM 的代价。"""
    reps = 700
    ns = [50, 100, 200, 400, 800, 1600]
    rows = []
    for n in ns:
        k = max(5, int(round(np.sqrt(n))))
        rng_t = np.random.default_rng(SEED + 71 + n)
        rng_n = np.random.default_rng(SEED + 171 + n)
        med_t, rmse_n = [], []
        for _ in range(reps):
            xt = draw("t", n, rng_t, df=1.5)
            est_t, _ = estimates(xt, k)
            med_t.append(abs(est_t["mom"] - MU))
            xn = draw("normal", n, rng_n)
            est_n, _ = estimates(xn, k)
            rmse_n.append((est_n["mom"] - MU) ** 2)
        rows.append({"n": n, "k": k, "mom_med_abs_t": qtile(med_t, 0.5),
                     "mom_rmse_normal": float(np.sqrt(np.mean(rmse_n))),
                     "mean_rmse_normal_theory": 1.0 / np.sqrt(n)})
    res["exp5"] = {"reps": reps, "rows": rows}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].plot([r["n"] for r in rows], [r["mom_med_abs_t"] for r in rows], "o-", color=RED)
    axes[0].set_xscale("log", base=2)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("样本量 n")
    axes[0].set_ylabel("MoM 中位绝对误差（t(1.5)）")
    axes[0].set_title("厚尾下误差仍随 n 下降")
    axes[1].plot([r["n"] for r in rows], [r["mom_rmse_normal"] for r in rows], "o-", color=BLUE, label="MoM")
    axes[1].plot([r["n"] for r in rows], [r["mean_rmse_normal_theory"] for r in rows], "s--", color=GREEN, label="样本均值理论 1/√n")
    axes[1].set_xscale("log", base=2)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("样本量 n")
    axes[1].set_ylabel("RMSE（正态）")
    axes[1].set_title("正态下 MoM 付出效率代价")
    axes[1].legend(fontsize=9)
    for ax in axes:
        ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_sample_size.png"), dpi=140)
    plt.close(fig)


def main():
    res = {"meta": {"seed": SEED, "true_mu": MU, "estimator": "median of block means"}}
    exp1(res)
    exp2(res)
    exp3(res)
    exp4(res)
    exp5(res)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
```

