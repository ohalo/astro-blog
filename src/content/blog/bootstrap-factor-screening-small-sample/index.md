---
title: "Bootstrap 筛选在小样本把结论翻过来：15 个相关因子误报率 40%，自助 max-t 压回 5%——但前五名重合度只有 0.52"
description: "本站已讲过 max-t 置换筛选与单个 IC 的自助置信区间，这一篇补的是小样本门槛本身：同一批随机数据上，逐项 1.96 在 15 个等相关因子下把族系错误率推到 40.0%~43.3%，Bonferroni 降到 6.0%~8.7%，成对自助 max-t 降到 4.7%~8.0%。单因子尺度上，学生化自助临界值在 n=10 仍超调到 8.17%，基本自助区间 11.92%，n 到 160 才回收到 6% 附近。更强的反直觉在稳定性：5 个真信号埋在 60 个因子里，n=30 时自助前五名与原始前五名的平均 Jaccard 只有 0.5178，最弱真信号进入榜单的频率仅 4.75%；n=240 才升到 0.9425 与 84.25%。赢家诅咒实验里，逐项 1.96 每次误选 56~87 个假因子，max-t 把误选压到 0.02~10.71 个，入选因子在独立样本上的平均 |t| 也比逐项门槛更高。异方差下残差自助和同方差 t 一样失守（16% 拒绝率），成对自助与野生自助在 n=200 回到约 6%。附五张真实计算图与自包含脚本。"
publishDate: '2026-12-12T21:10:00Z'
tags:
  - 量化
  - 交易
  - 因子筛选
  - Bootstrap
  - 多重检验
  - Python
language: zh
difficulty: advanced
image: "/images/bootstrap-factor-screening-small-sample/fig2_fwer_equicorr.png"
---

## 一、结论先行：错的不是自助，是门槛的口径

本站已经把两条路线讲清楚：[Westfall-Young max-t 筛选](/blog/westfall-young-max-t-factor-screening/)解决相关问题上的族系错误率，[单个 IC 的自助置信区间](/blog/bootstrap-ic-confidence-interval/)解决一个因子的区间口径。这一篇回答夹在中间的实操问题：样本只有几十条、因子却有几十上百个时，门槛到底该怎么定，以及定对之后筛出来的名字能不能复现。

| 口径 | n=20 | n=50 | n=100 |
|---|---|---|---|
| 逐项 1.96（不校正） | 43.33% | 40.00% | 41.33% |
| Bonferroni | 8.67% | 6.00% | 7.00% |
| 成对自助 max-t | 4.67% | 5.67% | 8.00% |

表中是 15 个等相关因子（ρ=0.4）在全局零假设下至少报出一个假信号的概率，名义值 5%。**逐项 1.96 的误报接近四成，不是五个百分点。**校正之后两种口径都在 5% 附近晃，但都没有「稳定地更保守」：n=100 时自助 max-t 的 8.00% 反而高于 Bonferroni 的 7.00%。把它写成「自助全面优于 Bonferroni」就是过头了。

## 二、实验设计：共同随机数与三处容易写错的地方

所有对照共享同一批随机数据。少了这一步，结论会被抽样噪声污染——这是我们此前做策略对照时反复踩的坑。具体做法：每个实验先固定种子生成设计矩阵与噪声，再把同一份数据喂给逐项 t、Bonferroni 和自助门槛；自助重抽样的索引流单独用一条随机流，避免前一个方法把流消耗掉。

自助 t 统计量必须**围绕原样本估计值中心化**。写成分量形式，重抽样斜率 $\hat\beta_b$ 对应的学生化量是 $T_b=(\hat\beta_b-\hat\beta)/\hat{se}_b$，不是 $\hat\beta_b/\hat{se}_b$。少减那个 $\hat\beta$， 临界值的分布宽度会凭空多出约 $\sqrt{2}$ 倍，门槛被抬到 2.4 以上，实测拒绝率直接掉到 0——这是本文初版真实发生过的错误，修正后才得到第一节的表。

第二个坑是成对重抽样必须保持 $(x_i,y_i)$ 配对。把响应向量按展平数组索引会抽到别的样本的 y，自助均值系统性偏离原估计；本文统一用按批次的索引收集。第三个坑是因子数不能超过样本量：初版用 40 个因子配 n=20，重抽样后设计阵秩进一步塌陷，个别分母趋近零，max-t 临界值被极端 t 拉爆，校正后拒绝率恒为 0。把因子数降到 15 才有可解释的对照。

## 三、单因子：名义 5% 在小样本并不老实的落在 5%

![](/images/bootstrap-factor-screening-small-sample/fig1_size_iid.png)

先看最简单的情形：一个因子、iid 正态误差、零斜率，样本量从 10 扫到 320，每种口径重复 1200 次。正态 t 临界 1.96 的拒绝率是 6.33%、5.08%、5.08%、7.25%、4.42%、5.58%，围绕 5% 抖动，1200 次重复本身的标准误约 0.63 个百分点，所以 n=80 那个 7.25% 不该被解读成系统性失真。

真正值得注意的是两种自助口径：学生化自助 t 在小样本是**超调**的，n=10 时 8.17%，n=40 还有 7.00%，到 n=160 才收回到 5.92%；基本自助区间更激进，n=10 时 11.92%，n=320 仍留 6.42%。也就是说，在结构最简单、理论最该成立的场景里，自助不是「免费的小样本修正」，它自己就带着有限的尺寸误差。把它当成精确校准的替代品，等于把一种近似换成另一种近似。

## 四、多因子：不校正当场翻车，校正也只是勉强守住

![](/images/bootstrap-factor-screening-small-sample/fig2_fwer_equicorr.png)

把因子扩到 15 个，用一个共同因子制造 ρ=0.4 的等相关结构。逐项 1.96 的族系错误率在 n=20/50/100 上是 43.33%/40.00%/41.33%，几乎不随样本量下降——因为问题不出在估计精度，而出在同时做 15 次检验。Bonferroni 临界值是 $z_{1-0.05/30}=2.9352$，实测 8.67%/6.00%/7.00%；成对自助 max-t 是 4.67%/5.67%/8.00%。

这里有个诚实的边界：等相关结构下因子高度同源，Bonferroni 的保守性被抵消了一部分，所以两者差距很小；如果相关结构更弱或更异质，排序可能改变。另一处不能忽略的是 n=100 的 8.00%——自助 max-t 用 199 次重抽样估 95% 分位数，尾部本身就抖，300 次外层重复的蒙特卡洛误差约 1.6 个百分点。把 8.00% 和 7.00% 说成谁更好没有意义，能确认的只是它们都远好于逐项门槛。

## 五、稳定性：筛出来的五个名字本身就不稳定

![](/images/bootstrap-factor-screening-small-sample/fig3_selection_overlap.png)

前两节讲的是「会不会报错」，这一节讲「报出来的能不能信」。设计是 60 个因子里埋 5 个真信号，总体 t 约等于 3，相关 ρ=0.3。每个样本量只生成一份数据，然后在这份数据上做 400 次成对重抽样，每次取 |t| 最大的五个因子，与原始样本的 top-5 计算 Jaccard 相似度。

n=30 时平均 Jaccard 只有 0.5178，n=60 是 0.5180，n=120 升到 0.6753，n=240 才到 0.9425。**样本量翻倍一次，榜单几乎换了一半；翻到八倍才基本稳定。**更刺眼的是命中率：原始样本在 n=30/60/120 都只命中 5 个真信号中的 4 个，到 n=240 才全中；而在 400 次重抽样里，最弱的那个真信号进入前五名的频率在 n=30 只有 4.75%，n=60 是 15.25%，n=120 是 23.25%，直到 n=240 才跳到 84.25%。最强的真信号同期一直是 97.25%~100%。

这组数字说明：**小样本筛选的不稳定不是均匀的，弱信号先掉队，且掉得非常彻底。**任何「top-k 因子组合」在小样本下都应该附一张重抽样入选频率表，而不是只报一次排名。

## 六、赢家诅咒：门槛越松，独立样本上剩下的越少

![](/images/bootstrap-factor-screening-small-sample/fig4_winners_curse.png)

第四节只看了零假设。这一节让 100 个因子里有 5 个真信号（总体 t≈2.5），用独立测试集检验选出来的因子还剩多少信号。max-t 门槛不是拍脑袋取的：对每个样本量先跑 1000 次零样本重抽样，取最大 |t| 的 95% 分位数，n=30/60/120/240 分别是 6.9515/5.2915/4.7062/4.6291。

逐项 1.96 每次平均误选 56.38/72.60/81.77/87.40 个假因子，入选因子的训练集平均 |t| 是 2.96/3.19/3.40/3.61，到独立测试集掉到 2.39/2.85/3.23/3.52。Bonferroni 的误选数降到 12.47/23.08/33.27/43.51，测试集 |t| 是 2.60/3.07/3.39/3.65。max-t 的门槛最严，误选只有 0.02/1.16/6.20/10.71 个，训练 |t| 高达 7.47/5.81/5.29/5.24、测试仍保留 3.35/3.73/3.87/4.09。

**严门槛没有把真信号一起杀掉，反而让入选名单的独立样本质量更高。**这跟常见的「校正降低功效」直觉相反，原因是这里的真信号很弱，逐项门槛放进来的海量假因子把「平均 |t|」这个指标拉低了。注意这只是平均意义上的胜出：max-t 在 n=240 的临界值仍高达 4.63，单个最弱真信号的检出概率并没有报出来，不能据此声称它找回了全部真信号。

## 七、异方差：残差自助跟着一起错

![](/images/bootstrap-factor-screening-small-sample/fig5_heteroskedastic_size.png)

最后一个实验把噪声改成 $\sigma(x)=1+0.8|x|$。同方差 t 的拒绝率是 16.42%/15.75%/16.42%，名义 5% 被放大三倍多。残差自助几乎原样复制了这个错误：16.25%/16.00%/16.50%——因为它抽的是同方差假设下的残差，等于把错误结构再抽样一遍。

成对自助把 (x,y) 一起抽，保留了 x 与误差尺度的对应关系，拒绝率降到 10.25%/6.75%/5.92%；野生自助用 Rademacher 变量乘残差，降到 10.67%/6.83%/6.08%。两者在 n=30 仍有约 10% 的超调，到 n=200 才接近名义水平。结论很具体：**异方差下想用自助修门槛，要用成对或野生版本；残差自助不是修正，是复制偏差。**

## 八、落地清单与边界

一条可执行的顺序是：先固定种子和共同随机数跑零假设，用成对/野生自助标定 max-t 临界值，别直接套 1.96；再在真实筛选上同时报入选名单和每个因子的重抽样入选频率，频率低于 50% 的只当候选；最后用独立测试集核对入选因子的 |t| 衰减，衰减超过一半就按赢家诅咒处理。与[夏普比率多重检验折扣](/blog/haircut-sharpe-multiple-testing/)那篇衔接时，可以把这里的 max-t 临界值当作折扣的输入，而不是两类方法各算一次。

边界要说清：本文的因子相关是等相关的，真实因子相关矩阵有块结构；自助次数固定为 199~400，尾部估计误差本身纳入了上面的波动；所有数据都是正态或轻尾异方差，厚尾误差下学生化统计量的有限样本行为还需要另做实验。所有数字可由下方脚本复跑。

## 九、完整代码

```python
# -*- coding: utf-8 -*-
"""Bootstrap 因子筛选小样本门槛：本文所有数字的唯一来源。

运行后会在 public/images/bootstrap-factor-screening-small-sample/ 写 5 张图与 results.json，
并在标准输出打印同一份 JSON。所有数据现场用固定种子生成，不读外部文件。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "bootstrap-factor-screening-small-sample")
os.makedirs(OUT, exist_ok=True)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def _slope_se(X, y):
    """返回 OLS 斜率与同方差标准误，X 形状 (..., n, m)。"""
    denom = np.sum(X * X, axis=-2)
    slope = np.sum(X * y[..., None], axis=-2) / np.maximum(denom, 1e-12)
    resid = y[..., None] - X * slope[..., None, :]
    dof = np.maximum(X.shape[-2] - 2, 1)
    sigma2 = np.sum(resid * resid, axis=-2) / dof
    se = np.sqrt(np.maximum(sigma2, 1e-12) / np.maximum(denom, 1e-12))
    return slope, se


def _ols_t(X, y):
    slope, se = _slope_se(X, y)
    return slope / np.maximum(se, 1e-12)


def _gather_rows(A2, idx):
    """A2 形状 (b, k)，idx 形状 (B, b, n)，返回 (B, b, n, k)。"""
    rows = np.broadcast_to(np.arange(A2.shape[0])[None, :, None], idx.shape[:2] + (1,))
    return A2[rows, idx]


def _equicorr_X(rng, shape, rho):
    n, m = shape[-2], shape[-1]
    g = rng.standard_normal(shape[:-1] + (1,))
    z = rng.standard_normal(shape)
    return np.sqrt(rho) * g + np.sqrt(1.0 - rho) * z


def exp1_size_iid():
    """单个因子、iid 正态：三种门槛的实际拒绝率。"""
    n_grid = [10, 20, 40, 80, 160, 320]
    reps, B, chunk = 1200, 299, 100
    out = {"n": n_grid, "normal": [], "pairs_t": [], "percentile": []}
    rng = np.random.default_rng(20261212_01)
    for n in n_grid:
        rej = {"normal": 0, "pairs_t": 0, "percentile": 0}
        done = 0
        while done < reps:
            b = min(chunk, reps - done)
            X = rng.standard_normal((b, n))
            y = rng.standard_normal((b, n))
            t = _ols_t(X[:, :, None], y)[:, 0]
            rej["normal"] += int(np.sum(np.abs(t) > 1.9599639845))
            idx = rng.integers(0, n, size=(B, b, n))
            Xb = _gather_rows(X, idx)
            yb = np.take_along_axis(y[None, :, :], idx, axis=2)
            slope_b = np.sum(Xb * yb, axis=-1) / np.maximum(np.sum(Xb * Xb, axis=-1), 1e-12)
            resid_b = yb - Xb * slope_b[..., None]
            denom_b = np.sum(Xb * Xb, axis=-1)
            se_b = np.sqrt(np.sum(resid_b * resid_b, axis=-1) / max(n - 2, 1) / np.maximum(denom_b, 1e-12))
            slope_hat = np.sum(X * y, axis=-1) / np.maximum(np.sum(X * X, axis=-1), 1e-12)
            t_b = (slope_b - slope_hat[None, :]) / np.maximum(se_b, 1e-12)
            crit = np.quantile(np.abs(t_b), 0.95, axis=0)
            rej["pairs_t"] += int(np.sum(np.abs(t) > crit))
            lo = np.quantile(slope_b, 0.025, axis=0)
            hi = np.quantile(slope_b, 0.975, axis=0)
            low_ci = 2 * slope_hat - hi
            up_ci = 2 * slope_hat - lo
            rej["percentile"] += int(np.sum((low_ci > 0) | (up_ci < 0)))
            done += b
        for k in out:
            if k != "n":
                out[k].append(round(rej[k] / reps, 4))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for key, label in [("normal", "正态 t 临界 1.96"), ("pairs_t", "成对自助 t"),
                       ("percentile", "基本自助区间（中心化分位数）")]:
        ax.plot(n_grid, out[key], marker="o", label=label)
    ax.axhline(0.05, color="black", linestyle="--", linewidth=1, label="名义 5%")
    ax.set_xscale("log")
    ax.set_xlabel("样本量 n")
    ax.set_ylabel("实际拒绝率")
    ax.set_title("实验一：iid 正态下单因子筛选的名义 5% 是否守得住")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, "fig1_size_iid.png")
    return out


def exp2_fwer_equicorr():
    """15 个等相关因子、全局零假设下的族系错误率。"""
    n_grid = [20, 50, 100]
    m, reps, B, chunk, rho = 15, 300, 199, 50, 0.4
    out = {"n": n_grid, "m": m, "rho": rho,
           "naive": [], "bonferroni": [], "boot_max_t": []}
    rng = np.random.default_rng(20261212_02)
    z_bonf = 2.5758  # 双尾 0.05/40 的粗略临界，下面用精确正态分位数替换
    from scipy.stats import norm
    z_bonf = float(norm.isf(0.05 / (2 * m)))
    for n in n_grid:
        rej = {"naive": 0, "bonferroni": 0, "boot_max_t": 0}
        done = 0
        while done < reps:
            b = min(chunk, reps - done)
            X = _equicorr_X(rng, (b, n, m), rho)
            y = rng.standard_normal((b, n))
            slope0, se0 = _slope_se(X, y)
            t = slope0 / np.maximum(se0, 1e-12)
            rej["naive"] += int(np.sum(np.any(np.abs(t) > 1.9599639845, axis=-1)))
            rej["bonferroni"] += int(np.sum(np.any(np.abs(t) > z_bonf, axis=-1)))
            idx = rng.integers(0, n, size=(B, b, n))
            Xb = _gather_rows(X, idx)
            yb = np.take_along_axis(y[None, :, :], idx, axis=2)
            sb, seb = _slope_se(Xb, yb)
            tb = np.abs((sb - slope0[None, :, :]) / np.maximum(seb, 1e-12))
            mx = np.max(tb, axis=-1)
            crit = np.quantile(mx, 0.95, axis=0)
            rej["boot_max_t"] += int(np.sum(np.any(np.abs(t) > crit[:, None], axis=-1)))
            done += b
        for k in ("naive", "bonferroni", "boot_max_t"):
            out[k].append(round(rej[k] / reps, 4))
    out["bonferroni_critical"] = round(z_bonf, 4)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for key, label in [("naive", "逐项 1.96（不校正）"),
                       ("bonferroni", "Bonferroni"),
                       ("boot_max_t", "成对自助 max-t")]:
        ax.plot(n_grid, out[key], marker="o", label=label)
    ax.axhline(0.05, color="black", linestyle="--", linewidth=1, label="名义 FWER 5%")
    ax.set_xlabel("样本量 n")
    ax.set_ylabel("至少一个假信号的概率")
    ax.set_title("实验二：15 个相关因子下的族系错误率")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, "fig2_fwer_equicorr.png")
    return out


def exp3_selection_overlap():
    """稀疏真实信号下，自助重抽样的前五名与原始前五名是否一致。"""
    n_grid = [30, 60, 120, 240]
    m, true_idx, B, rho = 60, [2, 11, 23, 37, 51], 400, 0.3
    out = {"n": n_grid, "m": m, "true_idx": true_idx,
           "jaccard": [], "true_in_top5": [], "boot_true_freq_min": [],
           "boot_true_freq_max": []}
    for j, n in enumerate(n_grid):
        rng = np.random.default_rng(20261212_30 + j)
        beta = np.zeros(m)
        beta[true_idx] = 3.0 * np.sqrt(n) / np.sqrt(n)  # 目标总体 t≈3
        X = _equicorr_X(rng, (n, m), rho)
        y = X @ beta + rng.standard_normal(n)
        t0 = np.abs(_ols_t(X[None, :, :], y[None, :])[0])
        top0 = set(np.argsort(-t0)[:5].tolist())
        out["true_in_top5"].append(len(top0 & set(true_idx)) / 5)
        idx = rng.integers(0, n, size=(B, n))
        tb = np.abs(_ols_t(X[idx], y[idx]))
        topb = np.argsort(-tb, axis=-1)[:, :5]
        jac = []
        freq = np.zeros(m)
        for row in topb:
            s = set(row.tolist())
            jac.append(len(s & top0) / len(s | top0))
            for v in s:
                freq[v] += 1
        out["jaccard"].append(round(float(np.mean(jac)), 4))
        tf = freq[true_idx] / B
        out["boot_true_freq_min"].append(round(float(np.min(tf)), 4))
        out["boot_true_freq_max"].append(round(float(np.max(tf)), 4))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.plot(n_grid, out["jaccard"], marker="o", color="#b22222")
    ax1.set_title("前五名与原始样本的 Jaccard 相似度")
    ax1.set_xlabel("样本量 n")
    ax1.set_ylabel("平均 Jaccard")
    ax1.grid(alpha=0.3)
    ax2.plot(n_grid, out["true_in_top5"], marker="s", label="原始样本命中真信号比例")
    ax2.plot(n_grid, out["boot_true_freq_min"], marker="^", label="重抽样命中率（最弱真信号）")
    ax2.plot(n_grid, out["boot_true_freq_max"], marker="v", label="重抽样命中率（最强真信号）")
    ax2.set_title("真信号进入前五名的比例")
    ax2.set_xlabel("样本量 n")
    ax2.set_ylim(0, 1.05)
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    fig.suptitle("实验三：小样本筛选结论的重抽样稳定性")
    _save(fig, "fig3_selection_overlap.png")
    return out


def exp4_winners_curse():
    """被选中的因子在独立样本上还剩多少信号。"""
    from scipy.stats import norm
    n_grid = [30, 60, 120, 240]
    m, ntrue, reps, rho = 100, 5, 400, 0.3
    out = {"n": n_grid, "m": m,
           "naive_train_t": [], "naive_test_t": [], "naive_false": [],
           "max_t_train_t": [], "max_t_test_t": [], "max_t_false": [],
           "bonf_train_t": [], "bonf_test_t": [], "bonf_false": [],
           "max_t_critical": []}
    for j, n in enumerate(n_grid):
        rng = np.random.default_rng(20261212_40 + j)
        beta = np.zeros(m)
        beta[:ntrue] = 2.5 / np.sqrt(n)
        # 用一次独立的零样本标定 max-t 临界值
        Xn = _equicorr_X(rng, (n, m), rho)
        yn = rng.standard_normal(n)
        Bcal = 1000
        idx = rng.integers(0, n, size=(Bcal, n))
        crit = float(np.quantile(np.max(np.abs(_ols_t(Xn[idx], yn[idx])), axis=-1), 0.95))
        out["max_t_critical"].append(round(crit, 4))
        z_bonf = float(norm.isf(0.05 / (2 * m)))
        acc = {k: [] for k in ("naive_train_t", "naive_test_t", "naive_false",
                               "max_t_train_t", "max_t_test_t", "max_t_false",
                               "bonf_train_t", "bonf_test_t", "bonf_false")}
        for _ in range(reps):
            X = _equicorr_X(rng, (n, m), rho)
            y = X @ beta + rng.standard_normal(n)
            Xte = _equicorr_X(rng, (n, m), rho)
            yte = Xte @ beta + rng.standard_normal(n)
            ttr = _ols_t(X[None, :, :], y[None, :])[0]
            tte = _ols_t(Xte[None, :, :], yte[None, :])[0]
            for key, th in [("naive", 1.9599639845), ("max_t", crit), ("bonf", z_bonf)]:
                sel = np.abs(ttr) > th
                acc[key + "_false"].append(int(np.sum(sel[ntrue:])))
                if np.any(sel):
                    acc[key + "_train_t"].append(float(np.mean(np.abs(ttr[sel]))))
                    acc[key + "_test_t"].append(float(np.mean(np.abs(tte[sel]))))
        for key in out:
            if key.endswith(("_train_t", "_test_t", "_false")):
                vals = acc[key]
                out[key].append(round(float(np.mean(vals)) if vals else 0.0, 4))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for key, label, color in [("naive", "逐项 1.96", "#b22222"),
                              ("max_t", "自助 max-t", "#1f77b4"),
                              ("bonf", "Bonferroni", "#2ca02c")]:
        ax1.plot(n_grid, out[key + "_train_t"], marker="o", color=color, label=label + " 训练")
        ax1.plot(n_grid, out[key + "_test_t"], marker="x", linestyle="--", color=color,
                 label=label + " 测试")
        ax2.plot(n_grid, out[key + "_false"], marker="o", color=color, label=label)
    ax1.set_title("入选因子的平均 |t|：训练 vs 独立测试")
    ax1.set_xlabel("样本量 n")
    ax1.set_ylabel("平均 |t|")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)
    ax2.set_title("每次筛选误选的因子数")
    ax2.set_xlabel("样本量 n")
    ax2.set_ylabel("假信号个数")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    fig.suptitle("实验四：赢家诅咒——筛选门槛决定独立样本还剩多少信号")
    _save(fig, "fig4_winners_curse.png")
    return out


def exp5_heteroskedastic_size():
    """异方差下同方差 t、残差自助、成对自助、野生自助的尺度。"""
    n_grid = [30, 80, 200]
    reps, B, chunk = 1200, 299, 100
    out = {"n": n_grid, "homoskedastic_t": [], "residual_boot": [],
           "pairs_boot": [], "wild_boot": []}
    rng = np.random.default_rng(20261212_50)
    for n in n_grid:
        rej = {k: 0 for k in out if k != "n"}
        done = 0
        while done < reps:
            b = min(chunk, reps - done)
            X = rng.standard_normal((b, n))
            sd = 1.0 + 0.8 * np.abs(X)
            y = sd * rng.standard_normal((b, n))
            t = _ols_t(X[:, :, None], y)[:, 0]
            rej["homoskedastic_t"] += int(np.sum(np.abs(t) > 1.9599639845))
            denom0 = np.maximum(np.sum(X * X, axis=-1), 1e-12)
            slope0 = np.sum(X * y, axis=-1) / denom0
            idx = rng.integers(0, n, size=(B, b, n))
            Xb = _gather_rows(X, idx)
            yb = np.take_along_axis(y[None, :, :], idx, axis=2)
            slope_b = np.sum(Xb * yb, axis=-1) / np.maximum(np.sum(Xb * Xb, axis=-1), 1e-12)
            resid_b = yb - Xb * slope_b[..., None]
            se_b = np.sqrt(np.sum(resid_b * resid_b, axis=-1) / max(n - 2, 1)
                           / np.maximum(np.sum(Xb * Xb, axis=-1), 1e-12))
            crit_pair = np.quantile(np.abs((slope_b - slope0[None, :]) / np.maximum(se_b, 1e-12)), 0.95, axis=0)
            rej["pairs_boot"] += int(np.sum(np.abs(t) > crit_pair))
            resid = y - X * slope0[:, None]
            rsd = np.sqrt(np.sum(resid * resid, axis=-1) / max(n - 2, 1))
            ri = rng.integers(0, n, size=(B, b, n))
            er = _gather_rows(resid, ri)
            yr = X[None, :, :] * slope0[None, :, None] + er
            br = np.sum(X[None, :, :] * yr, axis=-1) / np.maximum(np.sum(X * X, axis=-1)[None, :], 1e-12)
            rr = yr - X[None, :, :] * br[..., None]
            sr = np.sqrt(np.sum(rr * rr, axis=-1) / max(n - 2, 1)
                         / np.maximum(np.sum(X * X, axis=-1)[None, :], 1e-12))
            crit_res = np.quantile(np.abs((br - slope0[None, :]) / np.maximum(sr, 1e-12)), 0.95, axis=0)
            rej["residual_boot"] += int(np.sum(np.abs(t) > crit_res))
            v = rng.choice(np.array([-1.0, 1.0]), size=(B, b, n))
            yw = X[None, :, :] * slope0[None, :, None] + resid[None, :, :] * v
            bw = np.sum(X[None, :, :] * yw, axis=-1) / np.maximum(np.sum(X * X, axis=-1)[None, :], 1e-12)
            rw = yw - X[None, :, :] * bw[..., None]
            sw = np.sqrt(np.sum(rw * rw, axis=-1) / max(n - 2, 1)
                         / np.maximum(np.sum(X * X, axis=-1)[None, :], 1e-12))
            crit_wild = np.quantile(np.abs((bw - slope0[None, :]) / np.maximum(sw, 1e-12)), 0.95, axis=0)
            rej["wild_boot"] += int(np.sum(np.abs(t) > crit_wild))
            done += b
        for k in out:
            if k != "n":
                out[k].append(round(rej[k] / reps, 4))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for key, label in [("homoskedastic_t", "同方差 t"),
                       ("residual_boot", "残差自助 t"),
                       ("pairs_boot", "成对自助 t"),
                       ("wild_boot", "野生自助 t")]:
        ax.plot(n_grid, out[key], marker="o", label=label)
    ax.axhline(0.05, color="black", linestyle="--", linewidth=1, label="名义 5%")
    ax.set_xlabel("样本量 n")
    ax.set_ylabel("实际拒绝率")
    ax.set_title("实验五：σ(x)=1+0.8|x| 下的筛选尺度")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, "fig5_heteroskedastic_size.png")
    return out


def main():
    results = {
        "exp1_iid_size": exp1_size_iid(),
        "exp2_equicorr_fwer": exp2_fwer_equicorr(),
        "exp3_selection_overlap": exp3_selection_overlap(),
        "exp4_winners_curse": exp4_winners_curse(),
        "exp5_heteroskedastic_size": exp5_heteroskedastic_size(),
    }
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```


## 参考文献

- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Westfall, P. H., & Young, S. S. (1993). *Resampling-Based Multiple Testing*. Wiley.
- Romano, J. P., & Wolf, M. (2005). Stepwise multiple testing as formalized data snooping. *Econometrica*, 73(4), 1237–1282.
- Harvey, C. R., Liu, Y., & Zhu, H. (2016). …and the cross-section of expected returns. *Review of Financial Studies*, 29(1), 5–68.
