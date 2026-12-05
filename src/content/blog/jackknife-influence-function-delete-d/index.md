---
title: "删一个观测重算 200 次：均值与斜率的 jackknife SE 比值 1.003 / 0.985，中位数却只有 2 个伪值、SE 离散度和均值一样大"
description: "n=200、800 次重复下，均值、方差、回归斜率的 delete-1 jackknife 平均 SE 与经验标准差之比分别是 1.0029、0.9904、0.9855，覆盖率 94.9%、93.8%、94.6%。中位数在 n=60 的一个样本里只有 2 个不同的 jackknife 伪值（均值与斜率各 60 个），伪值与观测的相关系数 0.739；n=1000 时 600 次重复的 jackknife SE 均值 0.0435、跨重复离散度 0.0437，而经验标准差稳定在 0.0419。delete-d 把中位数的 SE 比值从 1.104 收到 1.018，离散度从 0.0956 降到 0.0103。95% VaR 分位数上三种标准误在 n≥200 后都贴近 1。附完整代码与五张真实计算图。"
publishDate: '2026-12-05T04:20:00Z'
tags:
  - 量化
  - 统计推断
  - 重抽样
  - Python
language: zh
difficulty: advanced
image: "/images/jackknife-influence-function-delete-d/fig01_smooth_jackknife.png"
---

## 一、结论先行：一把刀切不动所有统计量

jackknife 的操作简单到近乎粗暴：每次删掉一个观测，重算统计量，用 n 个「删后估计」的离散程度估计标准误。它比 bootstrap 早二十年，也不需要重抽样随机数。

但它的适用范围比看上去窄。本文用固定随机流把边界算出来：

- 均值、样本方差、回归斜率这三个光滑统计量，n=200、800 次重复下 jackknife 平均标准误与跨重复经验标准差之比分别是 1.0029、0.9904、0.9855，95% 区间覆盖率 94.9%、93.8%、94.6%。这一档 jackknife 完全够用。
- 中位数在 n=60 的一个样本里，60 个 jackknife 伪值只有 2 个不同取值；同样本下均值与斜率的伪值各有 60 个。伪值与观测值的相关系数：均值 1.000，中位数 0.739。
- n=1000 时，600 次重复的中位数 jackknife SE 均值 0.04346，跨重复离散度 0.04374——离散度和均值一样大；而经验标准差稳定在 0.04193。平均对了不等于每次都对。
- 把删除个数从 1 提到 180（n=200），中位数的 SE 比值从 1.104 收到 1.018，SE 的跨重复离散度从 0.0956 降到 0.0103，缩小 9.3 倍。
- 95% VaR 分位数上，delete-1、delete-d 与 bootstrap 的 SE / 经验 SD 在 n=1000 时分别是 0.986、1.026、1.038，三者都进入可用区间。

![光滑统计量的 jackknife 对拍](/images/jackknife-influence-function-delete-d/fig01_smooth_jackknife.png)

一句话：jackknife 估计的是影响函数的方差，统计量没有线性影响函数时，公式还在跑，数字已经不可信。

## 二、delete-1 公式与影响函数的一阶等价

设 $\widehat\theta=g(X_1,\dots,X_n)$，删掉第 $i$ 个观测后得到 $\widehat\theta_{(i)}$。delete-1 jackknife 方差估计是

$$
\widehat V_{\mathrm{jack}}=\frac{n-1}{n}\sum_{i=1}^n\big(\widehat\theta_{(i)}-\overline{\theta}_{(\cdot)}\big)^2
$$

对光滑统计量做一阶展开：$\widehat\theta_{(i)}-\widehat\theta\approx-(1/n)\,\mathrm{IF}(X_i)$，代入后 $\widehat V_{\mathrm{jack}}\approx n^{-1}\sum_i \mathrm{IF}(X_i)^2/n$，正是影响函数方差的样本估计。这就是 jackknife 不需要分布假设也能工作的原因：它用「删掉一个观测的变化量」当影响函数的代理。

伪值 $P_i=n\widehat\theta-(n-1)\widehat\theta_{(i)}$ 是这套逻辑的另一种写法，$\widehat\theta=\overline P$。若 $P_i$ 近似线性于 $X_i$，jackknife 就近似有效；若 $P_i$ 只有几档取值，代理就失效了——第四节会看到这个诊断比任何假设检验都直观。

## 三、光滑统计量：三位数以内都对上

第一组实验用 n=200、800 次独立重复，分别算样本均值、无偏样本方差和简单线性回归斜率（真斜率 1.5）的 jackknife SE，再与 800 次估计本身的经验标准差对拍。

均值：经验 SD 0.07035，jackknife SE 均值 0.07055，比值 1.0029，覆盖率 94.9%。方差：经验 SD 0.10038，jackknife SE 0.09941，比值 0.9904，覆盖率 93.8%。斜率：经验 SD 0.07245，jackknife SE 0.07139，比值 0.9855，覆盖率 94.6%。三档都落在名义 95% 附近，偏差来自有限重复的 Monte Carlo 误差而非系统性失真。

注意回归斜率的实现：删掉第 i 个观测时，x 和 y 必须同时删，重新回归得到 $\widehat\beta_{(i)}$。只删 x 不删 y 会在矩阵乘法处直接报维度错；更隐蔽的错误是把 y 固定成原来那组，得到的伪值不再对应任何真实子样本。这三个统计量的共同点是影响函数存在且平滑，一阶展开成立，所以 delete-1 的自相关结构不影响结论。

## 四、中位数：伪值只有两档，SE 自己就在跳

第二组实验扫描 n=50 到 1000 的标准正态样本中位数，理论渐近标准误用 $1/(2f(0)\sqrt n)=\sqrt{\pi/(2n)}$。600 次重复下，经验 SD 与理论值的比值在 0.977 到 1.058 之间，说明理论上没跑偏；但 jackknife SE 的跨重复离散度几乎是它自己的均值：n=100 时均值 0.11324、离散度 0.11308，n=1000 时均值 0.04346、离散度 0.04374。

![中位数 delete-1 jackknife 的比值与离散度](/images/jackknife-influence-function-delete-d/fig02_median_delete1.png)

这意味着某一次抽样给出的 jackknife SE 可能只有理论值的一半，也可能是两倍——平均值看起来在 0.90 到 1.10 之间晃，实用上却是掷骰子。经典文献把这种现象称为 jackknife 对中位数不一致：删一个观测只让中位数在相邻两个次序统计量之间跳，伪值序列无法线性逼近影响函数。

![均值、中位数与斜率的 jackknife 伪值](/images/jackknife-influence-function-delete-d/fig04_pseudo_values.png)

在 n=60 的具体样本里，均值和斜率的 60 个伪值各不相同，均值伪值与观测 x 的相关系数是 1.0000（代数上 $P_i=x_i$）；中位数伪值只有 2 个取值，范围 −0.2369 到 0.4104，与 x 的相关系数 0.739。把这两个图并排看，问题就不抽象了：jackknife 在中位数上估计的不是「删掉一个点的影响」，而是「删掉左侧还是右侧」这个二值事件。

## 五、delete-d：删得更多反而更稳

delete-d 的做法是每次删掉 d 个观测，用 $\sqrt{(n-d)/d}$ 乘子标度子样本统计量的离散度。d=1 就是标准 delete-1。理论上需要 d→∞ 且 d/n→0 才同时压住偏差与不稳定性；有限样本里两者只能折中。

![中位数 delete-d 的 SE 比值随 d 变化](/images/jackknife-influence-function-delete-d/fig03_delete_d.png)

本文在 n=200 下用随机抽 180 个 d-子集近似组合平均，d 取 1、5、20、50、100、150、180，每组 300 次重复，以 300 次中位数的经验 SD 0.08427 为基准。SE 比值从 1.104、1.113、1.093 逐步降到 1.048、1.050、1.041、1.018；SE 本身的离散度从 0.0956 单调降到 0.0103。d=180 时每次只留 20 个观测，中位数本身很粗，但多次子样本平均后的标准误反而最稳。抽样 180 个子集带来额外 Monte Carlo 噪声，这部分误差随 d 增大没有消失，只是被标度因子压小。

标度因子 $(n-d)/d$ 不是随手凑的：把 $\widehat\theta_{(S)}$ 看成删去 d 个观测后的估计，其子样本方差与全样本方差相差 $n/(n-d)$ 量级，再乘以删除比例 d/n 的倒数，才得到与原统计量同尺度的方差。d=1 时它退回 $(n-1)/n$，与第二节公式完全一致。真正的门槛在计算量：n=200、d=100 的组合数是 C(200,100)，约 9.05 乘 10 的 58 次方，穷举不可能，随机抽 180 个子集是唯一可行的近似；这也意味着 delete-d 的结果带着一层可控但不可忽略的抽样噪声，重复跑同一份数据应固定子集种子。

## 六、95% VaR 分位数：三种方法的实战对拍

量化场景里更常见的是风险分位数。用标准正态损失、p=0.95，真分位数 1.64485、密度 0.10314，理论渐近 SE 是 $\sqrt{p(1-p)/n}/f(q_p)$。每个样本量跑 400 次重复，bootstrap 用 200 次重抽样。

![95% VaR 分位数三种标准误的比值](/images/jackknife-influence-function-delete-d/fig05_var_quantile.png)

n=100 时 delete-1 比值 0.953、delete-d（d=n/2）0.944、bootstrap 1.052；n=200 时 0.977、1.002、1.052；n=500 时 0.976、1.012、1.044；n=1000 时 0.986、1.026、1.038。三者在 n≥200 后都贴近 1，bootstrap 略偏保守。这里不能把第四节的中位数结论照搬过来：p=0.95 分位数在高斯样本里受极端次序统计量影响，但 400 次重复下 delete-1 的表现没有崩坏；分位数越靠近尾部、样本越小，伪值的离散结构才越接近中位数那种二值跳变。

## 七、什么时候用哪种重抽样

决策规则可以压缩成三行。统计量有一阶影响函数且样本量不紧张时，用 delete-1 jackknife，它比 bootstrap 便宜且方差更低；统计量涉及次序、阈值、排序或最大值这类非光滑映射时，先看伪值有几种取值，少于样本量的十分之一就换 bootstrap 或 delete-d；做分位数风险限额时，两种口径都算一遍，差异超过 5% 就说明样本量或尾部密度不够支撑这个分位数。

jackknife 与 [乘数自助经验过程](/blog/multiplier-bootstrap-empirical-process/) 的适用边界也不同：后者解决的是经验过程的临界值尺度，前者解决的是统计量对单个观测的敏感度。它们不是替代关系，但在小样本下都受同一个约束——重抽样分布再漂亮，也补不上原始数据里没有的信息。

```python
# -*- coding: utf-8 -*-
"""Jackknife 与影响函数：光滑统计量的对拍、中位数不一致、delete-d 修复、伪值阶梯、VaR 分位数。
自包含：numpy/matplotlib 即可运行；固定随机流；输出 5 张真实图与 results.json。
"""
import json
import math
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np

SEED = 20261205
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "jackknife-influence-function-delete-d")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"


def jack1(x, stat):
    n = len(x)
    vals = np.array([stat(np.delete(x, i)) for i in range(n)])
    return math.sqrt((n - 1) / n * np.sum((vals - vals.mean()) ** 2)), vals


def jackd(x, stat, d, B, rng):
    n = len(x)
    vals = np.empty(B)
    for b in range(B):
        idx = np.sort(rng.choice(n, n - d, replace=False))
        vals[b] = stat(x[idx])
    return math.sqrt((n - d) / d * np.mean((vals - vals.mean()) ** 2)), vals


def slope(x, y):
    xm, ym = x.mean(), y.mean()
    return float(np.sum((x - xm) * (y - ym)) / np.sum((x - xm) ** 2))


def jack1_pairs(x, y, stat2):
    n = len(x)
    vals = np.array([stat2(np.delete(x, i), np.delete(y, i)) for i in range(n)])
    return math.sqrt((n - 1) / n * np.sum((vals - vals.mean()) ** 2)), vals


results = {}

# ---------- 实验1：光滑统计量的 delete-1 jackknife ----------
rng = np.random.default_rng(SEED)
n1, reps1 = 200, 800
stats = {
    "mean": (lambda z: float(np.mean(z)), lambda x, y: 1.0 / np.sqrt(n1)),
    "variance": (lambda z: float(np.var(z, ddof=1)), lambda x, y: math.sqrt(2.0 / (n1 - 1))),
    "slope": (None, None),
}
acc1 = {k: {"est": [], "se": []} for k in stats}
for _ in range(reps1):
    x = rng.normal(size=n1)
    y = 1.5 * x + rng.normal(size=n1)
    for k in ("mean", "variance", "slope"):
        if k == "mean":
            st = stats["mean"][0]; est = st(x); se, _ = jack1(x, st)
        elif k == "variance":
            st = stats["variance"][0]; est = st(x); se, _ = jack1(x, st)
        else:
            est = slope(x, y)
            se, _ = jack1_pairs(x, y, slope)
        acc1[k]["est"].append(est); acc1[k]["se"].append(se)
exp1 = {}
for k, d in acc1.items():
    e = np.array(d["est"]); se = np.array(d["se"])
    emp = float(np.std(e, ddof=1))
    exp1[k] = {"empirical_sd": emp, "mean_jack_se": float(np.mean(se)),
               "ratio": float(np.mean(se) / emp),
               "coverage": float(np.mean(np.abs(e - {"mean": 0.0, "variance": 1.0, "slope": 1.5}[k]) <= 1.959963984540054 * se))}
results["exp1_smooth_statistics"] = exp1

fig, ax = plt.subplots(figsize=(8, 4.6))
ks = list(exp1); vals = [exp1[k]["ratio"] for k in ks]
ax.bar(ks, vals, color=[BLUE, GREEN, ORANGE], alpha=0.9)
ax.axhline(1.0, color="k", ls="--")
ax.set_ylim(0.9, 1.1); ax.set_ylabel("平均 jackknife SE / 经验 SD")
ax.set_title("实验1：n=200、800 次重复——光滑统计量的 delete-1 jackknife 对拍")
for i, v in enumerate(vals):
    ax.text(i, v + 0.003, f"{v:.4f}", ha="center", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig01_smooth_jackknife.png"), dpi=150); plt.close(fig)

# ---------- 实验2：中位数的 delete-1 不一致 ----------
rng = np.random.default_rng(SEED + 1)
ns2 = [50, 100, 200, 500, 1000]
reps2 = 600
med = lambda z: float(np.median(z))
acc2 = {}
for n in ns2:
    es, ses = [], []
    for _ in range(reps2):
        x = rng.normal(size=n)
        es.append(med(x)); se, _ = jack1(x, med); ses.append(se)
    emp = float(np.std(es, ddof=1))
    theory = math.sqrt(math.pi / 2.0 / n)  # 1/(2 f(0) sqrt(n))，f(0)=1/sqrt(2pi)
    acc2[str(n)] = {"empirical_sd": emp, "mean_jack_se": float(np.mean(ses)),
                    "jack_se_dispersion": float(np.std(ses, ddof=1)),
                    "jack_over_emp": float(np.mean(ses) / emp),
                    "jack_over_theory": float(np.mean(ses) / theory),
                    "emp_over_theory": emp / theory}
results["exp2_median_delete1"] = acc2

fig, ax = plt.subplots(figsize=(8, 4.6))
xs = np.arange(len(ns2)); w = 0.36
ax.bar(xs - w / 2, [acc2[str(n)]["jack_over_theory"] for n in ns2], w, color=RED,
       yerr=[acc2[str(n)]["jack_se_dispersion"] / math.sqrt(math.pi / 2.0 / n) for n in ns2],
       capsize=4, label="jackknife SE / 理论 SE（±跨重复离散）")
ax.bar(xs + w / 2, [acc2[str(n)]["emp_over_theory"] for n in ns2], w, color=BLUE, label="经验 SD / 理论 SE")
ax.axhline(1.0, color="k", ls="--")
ax.set_xticks(xs); ax.set_xticklabels([str(n) for n in ns2]); ax.set_xlabel("样本量 n")
ax.set_ylabel("相对标准误"); ax.set_title("实验2：中位数 delete-1 jackknife 的均值接近名义，但单次估计波动大")
ax.legend(); fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig02_median_delete1.png"), dpi=150); plt.close(fig)

# ---------- 实验3：delete-d 修复中位数 ----------
rng = np.random.default_rng(SEED + 2)
n3, reps3, B3 = 200, 300, 180
ds = [1, 5, 20, 50, 100, 150, 180]
es3 = []
for _ in range(reps3):
    es3.append(med(rng.normal(size=n3)))
emp3 = float(np.std(es3, ddof=1))
ratio3, sd3 = [], []
for d in ds:
    r = np.random.default_rng(SEED + 300 + d)
    ses = []
    for _ in range(reps3):
        x = r.normal(size=n3)
        se, _ = jackd(x, med, d, B3, r)
        ses.append(se)
    ratio3.append(float(np.mean(ses) / emp3))
    sd3.append(float(np.std(ses, ddof=1)))
exp3 = {"d": ds, "empirical_sd": emp3, "mean_se_ratio": ratio3, "se_dispersion": sd3}
results["exp3_delete_d_median"] = exp3

fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot(ds, ratio3, "o-", color=RED, label="平均 delete-d SE / 经验 SD")
ax.axhline(1.0, color="k", ls="--")
ax.set_xlabel("每次删除的个数 d（n=200）"); ax.set_ylabel("SE 比值")
ax.set_title("实验3：随机抽 180 个 d-子集近似 delete-d jackknife（中位数）")
ax.legend(); fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig03_delete_d.png"), dpi=150); plt.close(fig)

# ---------- 实验4：伪值与影响函数的形状 ----------
rng = np.random.default_rng(SEED + 3)
n4 = 60
x4 = np.sort(rng.normal(size=n4))
y4 = rng.normal(size=n4)
mhat = float(np.mean(x4)); medhat = med(x4)
pseudo_mean = np.array([n4 * mhat - (n4 - 1) * float(np.mean(np.delete(x4, i))) for i in range(n4)])
pseudo_med = np.array([n4 * medhat - (n4 - 1) * med(np.delete(x4, i)) for i in range(n4)])
bhat = slope(x4, y4)
pseudo_slope = np.array([n4 * bhat - (n4 - 1) * slope(np.delete(x4, i), np.delete(y4, i)) for i in range(n4)])
corr_mean = float(np.corrcoef(pseudo_mean, x4)[0, 1])
corr_med = float(np.corrcoef(pseudo_med, x4)[0, 1])
corr_slope = float(np.corrcoef(pseudo_slope, x4)[0, 1])
exp4 = {"n": n4, "unique_pseudo_mean": int(len(np.unique(np.round(pseudo_mean, 10)))),
        "unique_pseudo_median": int(len(np.unique(np.round(pseudo_med, 10)))),
        "unique_pseudo_slope": int(len(np.unique(np.round(pseudo_slope, 10)))),
        "corr_mean_pseudo_vs_x": corr_mean, "corr_median_pseudo_vs_x": corr_med,
        "corr_slope_pseudo_vs_x": corr_slope,
        "median_pseudo_min": float(pseudo_med.min()), "median_pseudo_max": float(pseudo_med.max())}
results["exp4_pseudo_values"] = exp4

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, pv, lab, c in ((axes[0], pseudo_mean, "均值：伪值 = x_i", BLUE),
                       (axes[1], pseudo_med, "中位数：伪值呈阶梯", RED),
                       (axes[2], pseudo_slope, "回归斜率：伪值依赖 x·y 交互", GREEN)):
    ax.scatter(x4, pv, s=22, color=c, alpha=0.8)
    ax.set_xlabel("x 排序"); ax.set_ylabel("jackknife 伪值"); ax.set_title(lab)
fig.suptitle("实验4：伪值是否近似影响函数——光滑统计量线性，中位数只有几档取值", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig04_pseudo_values.png"), dpi=150); plt.close(fig)

# ---------- 实验5：95% VaR 分位数的标准误 ----------
rng = np.random.default_rng(SEED + 4)
ns5 = [100, 200, 500, 1000]
reps5, B5 = 400, 200
p = 0.95
qtrue = float(statistics.NormalDist().inv_cdf(p))
dens = math.exp(-qtrue ** 2 / 2) / math.sqrt(2 * math.pi)
theory_se = lambda n: math.sqrt(p * (1 - p) / n) / dens
q95 = lambda z: float(np.quantile(z, p))
acc5 = {}
for n in ns5:
    rr = np.random.default_rng(SEED + 500 + n)
    es, s1, sd, sb = [], [], [], []
    for _ in range(reps5):
        x = rr.normal(size=n)
        es.append(q95(x))
        s1.append(jack1(x, q95)[0])
        sd.append(jackd(x, q95, n // 2, B5, rr)[0])
        boots = np.empty(B5)
        for b in range(B5):
            boots[b] = q95(x[rr.integers(0, n, n)])
        sb.append(float(np.std(boots, ddof=1)))
    emp = float(np.std(es, ddof=1))
    acc5[str(n)] = {"empirical_sd": emp, "theory_sd": theory_se(n),
                    "jack1_se": float(np.mean(s1)), "jackd_se": float(np.mean(sd)),
                    "boot_se": float(np.mean(sb)),
                    "jack1_ratio": float(np.mean(s1) / emp),
                    "jackd_ratio": float(np.mean(sd) / emp),
                    "boot_ratio": float(np.mean(sb) / emp)}
results["exp5_var_quantile"] = acc5

fig, ax = plt.subplots(figsize=(8, 4.6))
xs = np.arange(len(ns5)); w = 0.2
for j, (k, c, lab) in enumerate((("jack1_ratio", RED, "delete-1 jackknife"),
                                 ("jackd_ratio", GREEN, "delete-d (d=n/2)"),
                                 ("boot_ratio", BLUE, "bootstrap"))):
    ax.bar(xs + (j - 1) * w, [acc5[str(n)][k] for n in ns5], w, color=c, label=lab)
ax.axhline(1.0, color="k", ls="--")
ax.set_xticks(xs); ax.set_xticklabels([str(n) for n in ns5]); ax.set_xlabel("样本量 n")
ax.set_ylabel("SE / 经验 SD"); ax.set_title("实验5：95% VaR 分位数的三种标准误对拍")
ax.legend(); fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig05_var_quantile.png"), dpi=150); plt.close(fig)

with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(json.dumps(results, ensure_ascii=False, indent=2))
```

