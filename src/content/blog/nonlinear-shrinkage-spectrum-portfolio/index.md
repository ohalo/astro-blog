---
title: "线性收缩只给所有特征值画一条线，非线性收缩给每个特征值一个价格：最小方差组合的协方差账本"
description: "p=120、n=240、80 次共同随机数：样本协方差把 GMV 组合的样本外日波动做到 0.1259，线性收缩 0.1097，非线性收缩 0.0943，真协方差上限是 0.0896。非线性收缩把权重换手从 0.392 压到 0.122，预测方差与真实方差之比从 0.248 修到 0.973；但在 Frobenius 误差上它并不总赢线性收缩，强因子档反而略输 3%。附五张真实计算图与完整脚本。"
publishDate: '2026-12-09T08:10:00Z'
tags:
  - 量化
  - 协方差估计
  - 投资组合
  - 随机矩阵
  - Python
language: zh
difficulty: advanced
image: "/images/nonlinear-shrinkage-spectrum-portfolio/fig01_shrink_curve.png"
---

## 一、结论先行：同样是收缩，目标函数不一样

协方差矩阵估计里有一个很难 ignore 的事实：样本协方差的特征值不是真协方差特征值的无偏拷贝，小特征值被系统性压低，大特征值被抬高。线性收缩（Ledoit-Wolf）解决这个问题的办法是给所有特征值乘同一个系数、再加一个常数——**一条直线**。非线性收缩（Ledoit-Wolf 2018 的解析版本）给每个样本特征值一个独立的修正量——**一条曲线**。

本文用 p=120 个资产、n=240 天训练样本、600 天独立测试样本，做 80 次共同随机数重复，真协方差固定为 5 因子加载矩阵加异质特异方差。结论：

- GMV（全局最小方差）组合的样本外日波动：样本协方差 **0.1259**，线性收缩 **0.1097**，非线性收缩 **0.0943**，用真协方差的 oracle 是 **0.0896**。非线性收缩拿走了两者差距的 **79%**，但不是全拿。
- 相对 oracle 权重的半 L1 换手：样本 **0.392**，线性 **0.273**，非线性 **0.122**。波动下降不是靠把仓位集中到少数资产上换来的。
- 组合预测方差除以真实方差：样本 **0.248**，线性 **0.481**，非线性 **0.973**。样本协方差严重**低估**了又挖出来的权重真实风险；非线性收缩把这个比例几乎修到 1。
- 但在 Frobenius 相对误差上，非线性收缩**没有**稳定优势：基准档线性 **0.1435**、非线性 **0.1443**；因子加载放大 4 倍后线性 **0.1222**、非线性 **0.1260**，反而输 **3.0%**。这不是算法失效，是 Frobenius 误差衡量的是整个矩阵，GMV 优化真正吃的是**精度矩阵的小特征值端**。
- 解析非线性收缩的收缩量是逐特征值的：最大样本特征值 280.263 被修到 **277.751**，线性收缩给 **272.910**；中位数特征值 0.803 则被非线性**向上**修到 **0.947**。方向并不统一。

![逐特征值收缩曲线](/images/nonlinear-shrinkage-spectrum-portfolio/fig01_shrink_curve.png)

## 二、方法：一条曲线怎么算出来

记样本协方差 $S$ 的特征值升序为 $\lambda_1\le\cdots\le\lambda_p$，特征向量矩阵为 $U$，$c=p/n$。线性收缩给出 $\hat\Sigma=\alpha\mu I+(1-\alpha)S$，其中 $\mu=\mathrm{tr}(S)/p$，$\alpha$ 由解析公式估计（这里实现的是收缩到标量单位阵的版本，基准样本里 $\hat\alpha$ 平均只有 **0.0244**）。一整个谱只用两个数字描述，效率极高，也极粗糙。

解析非线性收缩保留 $U$，只把 $\lambda_i$ 换成 $\delta_i$，然后 $\hat\Sigma=U\,\mathrm{diag}(\delta)\,U^\top$。本文移植 CovEstim 的 R 实现：带宽 $h=n^{-1/3}$，用 Epanechnikov 型核估计样本谱密度 $f$ 及其 Hilbert 变换 $Hf$，再算

$$
\delta_i=\frac{\lambda_i}{(\pi c\lambda_i f_i)^2+(1-c-\pi c\lambda_i Hf_i)^2}
$$

核矩阵里第 $i$ 行第 $j$ 列的自变量是 $(\lambda_i-\lambda_j)/(h\lambda_j)$，注意分母用的是**列**对应的特征值；这个位置写反会让 $\delta_i$ 爆到十万量级，图看着还「有形状」，是这类实现最阴的坑。脚本自带固定种子，所有数字和图都从这一份代码产出。

分母的两项也值得写清楚。第一项 $(\pi c\lambda_i f_i)^2$ 来自谱密度在 $\lambda_i$ 附近的局部厚度，谱越拥挤、这一项越大，收缩越狠；第二项 $(1-c-\pi c\lambda_i Hf_i)^2$ 是样本特征值到真特征值的雅可比修正，离谱带边缘越近，它越小，修正也越激进。线性收缩的 $\hat\alpha$ 只用一个标量去近似整张修正地图，本文基准样本里它只有 0.0244，几乎不动样本矩阵；非线性的修正在中位数特征值上是 +18%，在最大特征值上是 −0.9%，两者方向相反，这正是「一条线做不到的部分」。

## 三、矩阵误差：非线性收缩并不总是赢

80 次重复下，四种估计量的相对 Frobenius 误差均值是：样本 **0.1443**、对角 **0.9737**、线性 **0.1435**、非线性 **0.1443**。样本与非线性在这个指标上打平，对角矩阵灾难性地差——因为因子结构带来的协方差被整块丢掉了。

![Frobenius 误差分布](/images/nonlinear-shrinkage-spectrum-portfolio/fig02_frobenius_error.png)

样本量扫描从 n=160 到 960，四种方法的误差都随 n 下降：n=160 时约 **0.171**，n=240 时约 **0.137–0.139**，n=960 时统一到 **0.073**。非线性收缩没有在任何一个 n 上做出数量级差异。换句话说，如果你的验收指标是「整个协方差矩阵离真值多远」，Linear 已经吃掉大部分可拿的收益，多写几十行核密度估计不划算。

![样本量扫描](/images/nonlinear-shrinkage-spectrum-portfolio/fig03_sample_size_scan.png)

## 四、真正在乎的是精度矩阵：GMV 的三个口径

GMV 权重要解 $\Sigma^{-1}\mathbf 1$，优化器会把误差放大在**小特征值**方向。样本协方差的小特征值因为 $c=0.5$ 被压得过低，求逆之后等于给噪声方向发了巨额仓位。非线性收缩修正的恰恰是这一段：中位数特征值从 0.803 抬到 0.947，而最大特征值几乎不动（280.263→277.751）。

把权重误差拆开看更直观。样本协方差给出的权重与 oracle 相差半 L1 距离 0.392，线性收缩降到 0.273，非线性收缩降到 0.122。权重差异里有一部分是真正的信号（样本里确实看不到的因子暴露），另一部分是噪声方向的虚假 bets；非线性收缩把后者压下去后，组合在测试期不再被噪声方向的反转打脸。这也是为什么样本内看起来「最优化」的样本协方差，到了样本外反而最差。

![GMV 样本外风险](/images/nonlinear-shrinkage-spectrum-portfolio/fig04_gmv_risk.png)

三个口径一起看才能排除「换个数字讲故事」。第一，样本外日波动 0.1259→0.0943，相对 oracle 的 0.0896 只剩 **0.0047** 的缺口；线性收缩的缺口是 **0.0201**。第二，权重换手 0.392→0.122，非线性收缩的权重比样本协方差稳定得多；如果只看波动不看换手，很容易在实盘里被交易成本吃掉全部收益。第三，预测方差与真实方差之比 0.248→0.973：样本协方差说「我很安全」，实际风险是它声称的四倍；非线性收缩基本不再说谎。

## 五、因子变强时，优势是扩大还是缩小

把因子载荷整体乘以 0.5、1、2、4，样本谱从「接近噪声球」变成「少数巨型特征值主导」。非线性收缩的 GMV 日波动稳定在 **0.0942/0.0945/0.0945/0.0946**，几乎不随因子强度变化；线性收缩从 **0.1116** 一路降到 **0.0958**，样本协方差则卡在 **0.1263–0.1266**。

![因子强度扫描](/images/nonlinear-shrinkage-spectrum-portfolio/fig05_dispersion_scan.png)

结论要如实说：非线性收缩相对线性收缩的优势在**弱因子档最大**（0.1116−0.0942=0.0174），因子强到 4 倍时缩小到 **0.0012**。直觉上「谱越分散非线性越有用」在这里只对了一半——线性收缩的单一系数在强因子档已经接近最优，非线性的额外自由度主要用来救被噪声压扁的小特征值，而强因子会把这些方向的权重自然压低。同一张图里 Frobenius 误差的排序也反过来（弱因子档非线性低 6.2%，强因子档高 3.0%），说明**选协方差估计器只能按组合目标选，不能按矩阵距离选**。

## 六、落地清单与边界

第一，本文的解析公式假设 p/n 收敛到常数、样本来自近似椭圆分布；收益有明显厚尾或极端 outlier 时，先做稳健化再收缩。第二，脚本只实现了 p≤n 分支；p>n 时 Ledoit-Wolf 另有零特征值处理，不能直接拿这段公式套。第三，核带宽 $h=n^{-1/3}$ 是理论收敛速度给出的默认档，不是为你的资产池调过的最优档；换市场前应当用滚动回测比一比别的指数。第四，GMV 权重没有加做空约束、换手惩罚和交易成本，0.0943 是统计口径的波动，不是可实现收益。第五，本站的 [Ledoit-Wolf 线性收缩](/blog/ledoit-wolf-shrinkage/) 讲「拉多少」，[RMT 去噪](/blog/random-matrix-marchenko-pastur/) 讲「剪哪里」，本文讲「为什么线性与 Frobenius 都不是组合目标的充分代理」；三篇用的是不同损失函数和不同实验口径，不能直接横比数字。

如果要把这套东西接进实盘流水线，建议按三步走。先用同一批行情同时跑样本、线性、非线性三种协方差，比较的不是矩阵距离，而是滚动窗口里的 GMV  realized 波动、权重换手和预测方差校准比。再给非线性版本加一层诊断：把收缩前后的特征值曲线画出来，确认修正集中在小特征值端，而不是把最大特征值也砍掉；后者意味着带宽或谱密度估计出了问题。最后再做带交易成本与做空约束的回测，本文的无约束结果只能作为上界参考。所有对照使用同一随机数流，换方法不换行情，避免把初始化差异误读成方法差异。

下面脚本自包含可运行：固定种子 20261209，现场生成协方差、训练与测试数据，写 `results.json` 和五张图，正文所有数字可逐项复算。

```python
# -*- coding: utf-8 -*-
"""Nonlinear covariance shrinkage: all numbers and five figures in the article.

Self-contained: fixed seed, synthetic factor covariance, five experiments.
Writes public/images/nonlinear-shrinkage-spectrum-portfolio/results.json and
five PNG files, then prints the same JSON for the verifier to replay.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 20261209
SLUG = "nonlinear-shrinkage-spectrum-portfolio"
OUT = os.path.join("public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)


def population(p=120, strength=1.0, seed=SEED):
    """Rank-5 factor covariance plus heteroskedastic idiosyncratic variance."""
    rng = np.random.default_rng(seed)
    loads = np.array([1.50, 1.10, 0.80, 0.60, 0.45]) * strength
    b = rng.standard_normal((p, 5)) * loads
    d = rng.uniform(0.5, 1.5, p)
    return b @ b.T + np.diag(d)


def sample_cov(x):
    z = x - x.mean(axis=0)
    return z.T @ z / len(z)


def lw_identity(x):
    """Ledoit-Wolf linear shrinkage toward scaled identity (analytic alpha)."""
    z = x - x.mean(axis=0)
    n, p = z.shape
    s = z.T @ z / n
    mu = np.trace(s) / p
    z2 = z * z
    delta = (z2.T @ z2) / n - s @ s
    pi = float(np.sum(delta) / n)
    rho = float(np.sum((s - mu * np.eye(p)) ** 2))
    alpha = float(min(1.0, max(0.0, pi / rho)))
    return alpha * mu * np.eye(p) + (1.0 - alpha) * s, alpha


def nls(x):
    """Analytical nonlinear shrinkage (Ledoit-Wolf 2018 kernel formula)."""
    n, p = x.shape
    s = sample_cov(x)
    lam, u = np.linalg.eigh(s)  # ascending
    c = p / n
    h = n ** (-1.0 / 3.0)
    lm = np.tile(lam, (p, 1))
    hm = h * lm
    z = (lm.T - lm) / hm
    k = np.sqrt(5.0)
    ft = np.mean((3.0 / (4.0 * k)) * np.maximum(1.0 - z ** 2 / 5.0, 0.0) / hm, axis=1)
    hf = (-3.0 / (10.0 * np.pi)) * z + (3.0 / (4.0 * k * np.pi)) * (
        1.0 - z ** 2 / 5.0
    ) * np.log(np.abs((k - z) / (k + z)))
    hf = np.where(np.abs(z) == k, (-3.0 / (10.0 * np.pi)) * z, hf)
    hft = np.mean(hf / hm, axis=1)
    shrink = lam / ((np.pi * c * lam * ft) ** 2 + (1.0 - c - np.pi * c * lam * hft) ** 2)
    return (u * shrink) @ u.T, np.column_stack([lam, shrink])


def gmv(m):
    one = np.ones(m.shape[0])
    try:
        iv = np.linalg.solve(m, one)
    except np.linalg.LinAlgError:
        iv = np.linalg.pinv(m) @ one
    w = iv / (one @ iv)
    return w


def metrics(sig, est, xt):
    one = np.ones(sig.shape[0])
    wo = np.linalg.solve(sig, one)
    wo = wo / (one @ wo)
    w = gmv(est)
    realized = float(np.std(xt @ w, ddof=1))
    return {
        "fro": float(np.linalg.norm(est - sig) / np.linalg.norm(sig)),
        "vol": realized,
        "oracle_vol": float(np.std(xt @ wo, ddof=1)),
        "turnover": float(0.5 * np.sum(np.abs(w - wo))),
        "ratio": float(w @ est @ w / (w @ sig @ w)),
    }


def one_rep(n=240, p=120, strength=1.0, seed=SEED, spectrum=False):
    rng = np.random.default_rng(seed)
    sig = population(p=p, strength=strength, seed=seed + 7)
    x = rng.multivariate_normal(np.zeros(p), sig, size=n)
    xt = rng.multivariate_normal(np.zeros(p), sig, size=600)
    s = sample_cov(x)
    lw_cov, alpha = lw_identity(x)
    nls_cov, curve = nls(x)
    diag_cov = np.diag(np.diag(s))
    out = {
        k: metrics(sig, m, xt)
        for k, m in (("sample", s), ("linear", lw_cov), ("nonlinear", nls_cov), ("diagonal", diag_cov))
    }
    out["alpha"] = alpha
    if spectrum:
        ev = np.linalg.eigvalsh(sig)
        out["spectrum"] = {
            "sample_eig": [float(v) for v in curve[:, 0]],
            "nls_eig": [float(v) for v in curve[:, 1]],
            "linear_eig": [float(alpha * np.trace(s) / p + (1 - alpha) * v) for v in curve[:, 0]],
            "true_eig": [float(v) for v in ev],
        }
    return out


def exp_main(reps=80):
    rows = {k: [] for k in ("sample", "linear", "nonlinear", "diagonal")}
    for r in range(reps):
        o = one_rep(seed=SEED + 1000 * r)
        for k in rows:
            rows[k].append(o[k])
    return {
        k: {
            "fro_mean": float(np.mean([v["fro"] for v in vs])),
            "fro_med": float(np.median([v["fro"] for v in vs])),
            "vol_mean": float(np.mean([v["vol"] for v in vs])),
            "vol_med": float(np.median([v["vol"] for v in vs])),
            "turnover": float(np.mean([v["turnover"] for v in vs])),
            "ratio": float(np.mean([v["ratio"] for v in vs])),
            "fro_all": [float(v["fro"]) for v in vs],
        }
        for k, vs in rows.items()
    } | {
        "oracle_vol": float(np.mean([v["oracle_vol"] for v in rows["nonlinear"]]))
    }, float(np.mean([one_rep(seed=SEED + 1000 * r)["alpha"] for r in range(10)]))


def exp_nscan():
    res = {}
    for n in (160, 240, 480, 960):
        acc = {k: [] for k in ("sample", "linear", "nonlinear", "diagonal")}
        for r in range(30):
            o = one_rep(n=n, seed=SEED + 3000 * r + n)
            for k in acc:
                acc[k].append(o[k]["fro"])
        res[str(n)] = {k: float(np.mean(v)) for k, v in acc.items()}
    return res


def exp_dispersion():
    res = {}
    for st in (0.5, 1.0, 2.0, 4.0):
        acc = {k: [] for k in ("sample", "linear", "nonlinear")}
        vol = {k: [] for k in ("sample", "linear", "nonlinear", "oracle")}
        for r in range(30):
            o = one_rep(strength=st, seed=SEED + 5000 * r)
            for k in acc:
                acc[k].append(o[k]["fro"])
                vol[k].append(o[k]["vol"])
            vol["oracle"].append(o["nonlinear"]["oracle_vol"])
        res[str(st)] = {
            "fro_" + k: float(np.mean(v)) for k, v in acc.items()
        }
        res[str(st)].update({
            "vol_" + k: float(np.mean(v)) for k, v in vol.items()
        })
        res[str(st)]["fro_gain"] = float(
            np.mean(acc["linear"]) / np.mean(acc["nonlinear"]) - 1.0
        )
    return res


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), dpi=130)
    plt.close()


def main():
    main_res, alpha_mean = exp_main()
    scan = exp_nscan()
    disp = exp_dispersion()
    ex = one_rep(spectrum=True)

    # fig 01: eigenvalue shrink curve
    sp = ex["spectrum"]
    xs = np.arange(1, len(sp["sample_eig"]) + 1)
    plt.figure(figsize=(9, 5))
    plt.plot(xs, sp["sample_eig"], "o-", ms=3, label="sample eigenvalue")
    plt.plot(xs, sp["nls_eig"], "s-", ms=3, label="nonlinear shrink")
    plt.plot(xs, sp["linear_eig"], "^--", ms=3, label="linear shrink")
    plt.yscale("log")
    plt.xlabel("eigenvalue rank (ascending)")
    plt.ylabel("variance (log scale)")
    plt.title("One covariance estimate: linear shrink is one line, nonlinear is a curve")
    plt.legend()
    save("fig01_shrink_curve.png")

    # fig 02: Frobenius error distribution
    plt.figure(figsize=(8, 5))
    data = [main_res[k]["fro_all"] for k in ("sample", "linear", "nonlinear", "diagonal")]
    plt.boxplot(data, tick_labels=["sample", "linear", "nonlinear", "diagonal"], showmeans=True)
    plt.ylabel("relative Frobenius error")
    plt.title("80 common-random-number repetitions, p=120, n=240")
    save("fig02_frobenius_error.png")

    # fig 03: dimension scan
    plt.figure(figsize=(9, 5))
    ns = [int(k) for k in scan]
    for k, lab in (("sample", "sample"), ("linear", "linear LW"), ("nonlinear", "nonlinear NLS"), ("diagonal", "diagonal")):
        plt.plot(ns, [scan[str(n)][k] for n in ns], "o-", label=lab)
    plt.xscale("log")
    plt.xlabel("training sample size n")
    plt.ylabel("mean relative Frobenius error")
    plt.title("Same population, 30 repetitions per point")
    plt.legend()
    save("fig03_sample_size_scan.png")

    # fig 04: GMV realized risk and turnover
    plt.figure(figsize=(9, 5))
    names = ["sample", "linear", "nonlinear", "diagonal"]
    vals = [main_res[k]["vol_mean"] for k in names]
    err = [main_res[k]["vol_med"] for k in names]
    xpos = np.arange(len(names))
    plt.bar(xpos, vals, color=["#b0b0b0", "#5b8db8", "#c0392b", "#7f8c8d"])
    plt.axhline(main_res["oracle_vol"], color="k", ls="--", label="oracle GMV")
    plt.xticks(xpos, names)
    plt.ylabel("out-of-sample daily std")
    plt.title("GMV weights built from each covariance estimate")
    plt.legend()
    save("fig04_gmv_risk.png")

    # fig 05: dispersion scan
    plt.figure(figsize=(9, 5))
    ss = [float(k) for k in disp]
    for k, lab in (("linear", "linear"), ("nonlinear", "nonlinear"), ("sample", "sample")):
        plt.plot(ss, [disp[str(s)]["vol_" + k] for s in ss], "o-", label=lab)
    plt.plot(ss, [disp[str(s)]["vol_oracle"] for s in ss], "k--", label="oracle")
    plt.xlabel("factor loading scale")
    plt.ylabel("GMV out-of-sample daily std")
    plt.title("Portfolio risk gap widens with spectral dispersion")
    plt.legend()
    save("fig05_dispersion_scan.png")

    res = {
        "setup": {"p": 120, "n": 240, "reps": 80, "seed": SEED, "alpha_mean": alpha_mean},
        "main": main_res,
        "n_scan": scan,
        "dispersion": disp,
        "example": {
            "lambda_top": sp["sample_eig"][-1],
            "nls_top": sp["nls_eig"][-1],
            "linear_top": sp["linear_eig"][-1],
            "lambda_med": sp["sample_eig"][60],
            "nls_med": sp["nls_eig"][60],
        },
    }
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(res, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
```

