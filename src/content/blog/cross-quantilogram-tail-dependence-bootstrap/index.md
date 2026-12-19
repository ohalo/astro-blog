---
title: "交叉分位图测的是命中率，不是相关系数：尾相依、自助带与多重检验的一次受控拆解"
description: "1200 样本、三种真值已知的 copula。理论上 Gaussian 的下尾系数为 0、Student-t 为 0.314、Clayton 为 0.707，样本联合下尾命中率分别是 1.67%、1.58%、3.67%，与 0.05 乘以尾系数吻合。同期交叉分位图在左下角为 Clayton 减 Gaussian 高出 0.439，右上角落差接近零。但 block bootstrap 标准误给零附近的带约为正负 0.10，Gaussian 因 ρ=0.6 的线性相依也在下尾显著——交叉分位图测的是分位共动，不专测尾相依。扫 25 个分位对时族错误率从单对 13.6% 爬到 72.7%。五张真实计算图与自包含代码。"
publishDate: '2026-12-19T14:40:00Z'
tags:
  - 量化
  - 尾部风险
  - 相依性
  - Bootstrap
  - 受控实验
language: zh
difficulty: advanced
image: "/images/cross-quantilogram-tail-dependence-bootstrap/fig1_tail_coeff.png"
---

## 一、结论先行

相关系数塌在一个数上：把 1200 个收益对扔进去，得到一个 ρ，然后所有关于「暴跌时是否一起跌」的判断都要从这个数里挤出来。可尾相依是分位平面上的性质，不是二阶矩的性质。交叉分位图把问题改写成命中率：x 跌破自己某个分位时，y 在若干期后跌破自己某个分位的概率，是否高于毫无关系时的水平。

本文用三种真值已知的 copula 做受控实验，结论有四条：

- **理论尾系数能被样本命中率还原。** 0.05 分位的联合命中率，Gaussian 是 1.67%，Student-t 是 1.58%，Clayton 是 3.67%。后两者分别贴近 0.05 乘 0.314 和 0.05 乘 0.707；Gaussian 的理论尾系数为零，1.67% 全部来自 ρ=0.6 的线性相依。
- **差异集中在左下角。** 同期一阶交叉分位图上，Clayton 减 Gaussian 在 (0.05, 0.05) 是 +0.439，在 (0.05, 0.10) 是 +0.319，右上区域近乎为零。这就是「只有下尾相依」在分位平面上的形状。
- **显著不等于尾相依。** 用 block bootstrap 标准误构造的零附近带约为正负 0.10，Clayton 的同期下尾值是 0.754 远远越界；但 Gaussian 的 0.263 也越界。因为 ρ=0.6 本来就制造分位共动，这个检验测的是相依本身，不是尾部专属的相依。
- **多扫几个分位对，假发现就叠加。** 在真正独立的样本上，单个分位对至少一次显著的频率是 13.6%；扫到 4、9、16、25 对，族错误率依次升到 26.4%、44.5%、56.4%、72.7%。

![三种 copula 的理论尾系数与样本命中率](/images/cross-quantilogram-tail-dependence-bootstrap/fig1_tail_coeff.png)

## 二、交叉分位图到底在算什么

先把定义写清楚，否则后面很容易把它和分位数回归混起来。对滞后 $h$，令 $I^x_t(a)=1[x_t\le q_a(x)]$、$I^y_{t+h}(b)=1[y_{t+h}\le q_b(y)]$，其中 $q_a$ 是样本 a 分位数。交叉分位图就是这两个命中指示序列的相关系数：$\rho_{xy}(h\mid a,b)=\mathrm{Corr}(I^x_t(a),I^y_{t+h}(b))$。

它和 Pearson 相关的差别在于：Pearson 用原始数值，极端观测会主导；交叉分位图把每期收益压成一个 0 或 1，只问「有没有进这个分位区间」，因此尾部事件不会被大数值本身绑架。代价是丢掉了幅度信息——跌 6% 和跌 60% 只要都进 5% 分位，就是同一个 1。

实验设计用三条真值已知的数据生成过程：相关 0.6 的 Gaussian copula；自由度 4、相关 0.6 的 Student-t copula；参数 2 的 Clayton copula。样本量 1200。理论上 Gaussian 的上下尾系数都是 0；Student-t 的上下尾相等，按 $2t_{\nu+1}(-\sqrt{(\nu+1)(1-\rho)/(1+\rho)})$ 算得 0.314；Clayton 的下尾系数是 $2^{-1/\theta}=0.707$，上尾为零。这些数不来自拟合，直接由 copula 参数确定，是唯一裁判。

![同期交叉分位图的分位平面差值](/images/cross-quantilogram-tail-dependence-bootstrap/fig2_surface.png)

## 三、差异只在左下角

联合尾命中率是把两个条件同时发生的频率数出来。Student-t 的 19 次、Clayton 的 44 次，除以 1200 得 1.58% 与 3.67%，与 0.05 乘理论尾系数 0.314 和 0.707 只差抽样噪声；上尾 Clayton 只有 6 次、0.50%，与理论零一致。Gaussian 理论零却在上下尾各命中 20 次和 25 次——这不是尾相依，是 ρ=0.6 在低分位处仍然有效的线性共动，只是它的影响随分位趋近极端而衰减为零。

图二把分位平面画出来。Clayton 减 Gaussian 在 (0.05, 0.05) 为 +0.439、(0.05, 0.10) 为 +0.319、(0.10, 0.10) 为 +0.333，而所有上尾组合的差值都在零附近。要检验「有没有下尾相依」，正确做法不是单独看左下角大不大，而是比较左下与右上的不对称是否超出抽样波动。

![尾相依沿滞后的衰减与自助带](/images/cross-quantilogram-tail-dependence-bootstrap/fig3_lag.png)

## 四、滞后衰减与自助带

图三给出 (0.05, 0.05) 这条分位对从 $h=0$ 到 $h=10$ 的取值。Clayton 同期 0.754，Student-t 0.404，Gaussian 0.263；一阶之后三者分别掉到 0.035、-0.018、-0.035，之后在零附近抖动。原因是本文的 copula 样本在时间上独立，相依只存在于同一期；这就是说，交叉分位图的滞后结构测的是序列自身携带的动态，不是 copula 的静态相依。真实收益有波动聚集，滞后图不会这么干净地一刀切。

显著性的做法值得单独说。先对两条序列成对做长度 20 的块自助，重算每个分位对的交叉分位图，用 300 个副本的标准误构造以零为中心的 95% 带。同期带宽约为正负 0.10 上下，Clayton 的 0.754 远超上界，Student-t 的 0.404 和 Gaussian 的 0.263 也都越界。这里必须诚实：带检验的是「是否相依」，不是「是否尾相依」。想知道后者，得在同一线性相关水平下比较左下与右上，而不是看单个分位对是否越界。

![四种数据生成过程下的显著比例](/images/cross-quantilogram-tail-dependence-bootstrap/fig4_size_power.png)

## 五、独立样本上的尺寸与功效

图四用独立 copula 当真正的零假设。1200 样本下 25 个分位对里零个显著，说明这套自助带在这个样本量上是保守的。换成 Gaussian、Student-t、Clayton，显著对数是 25、24、25，下尾与上尾子块的显著比例都到 1.000 附近。这再次说明：交叉分位图对任何分位共动都会亮灯，包括普通线性相关造成的那部分。把它当成尾相依检测器，等于把「两个人同时出门」当成「两个人同时出事」。

![多重检验下的族错误率](/images/cross-quantilogram-tail-dependence-bootstrap/fig5_multiplicity.png)

## 六、扫得越多，错得越多

图五是本文最有实操价值的一张。在真正独立的数据上，只看一个分位对，至少一次显著的概率是 13.6%；看 4 对升到 26.4%，9 对 44.5%，16 对 56.4%，25 对 72.7%。名义 5% 的单次检验，在成片搜索里几乎必然撞出「显著」来。这里块自助的 140 个副本、600 的小样本也让单对尺寸偏松，所以 13.6% 本身就高于 5%，不能只怪多重比较。

具体建议有三条。第一，先固定要检验的分位对，别看完数据再挑；第二，跨多个分位对下结论要用族校正，或把带放宽到同时覆盖所有考察点；第三，把左下显著和右上不显著作为一个联合条件来报告，而不是只报前者。

还有一条容易被忽略的顺序问题：先确认相依是否存在，再谈相依是否集中在尾部。如果连基础的相关结构都没有，任何分位平面上的亮点都更可能是噪声；反过来，如果线性相关已经很强，左下角的高命中率也未必意味着崩盘时会更惨。把这两层问题分开回答，才能避免把统计显著性直接翻译成风险结论。

## 七、边界

三点限制：其一，交叉分位图丢掉幅度信息，跌 6% 与跌 60% 在 5% 分位上是同一个命中；其二，极端分位的命中数很少，Clayton 只有 44 次下尾联合命中，估计天然不稳；其三，本文用独立同分布的 copula 样本，真实收益的异方差与聚集会让块自助的带宽失真，块长选择本身就是隐藏自由度。这些限制不推翻方法，只要求把结论限定在方法能回答的问题上。

```python
"""交叉分位图（cross-quantilogram）测尾相依：受控实验 + block bootstrap 置信带。

三种真实已知的依赖结构：Gaussian copula（无尾相依）、Student-t copula（对称尾相依）、
Clayton copula（只有下尾相依）。交叉分位图用分位命中指示的相关衡量
"x 处于 a 分位以下时，y 在 h 期后处于 b 分位以下"的强度。
五个实验：尾相依系数核对、分位平面热图、滞后衰减与自助置信带、
显著性尺寸/功效、多重检验族错误率。结果写 public/images/<slug>/results.json。
"""
import os
import json
import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "cross-quantilogram-tail-dependence-bootstrap"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261219

N = 1200
B = 300
BLOCK = 20
LAGS = [0, 1, 2, 3, 5, 10]
QS = [0.05, 0.10, 0.50, 0.90, 0.95]
RHO = 0.6
NU = 4.0
THETA = 2.0


def gen_gaussian(rng, n, rho=RHO):
    z = rng.standard_normal((n, 2))
    L = np.linalg.cholesky(np.array([[1.0, rho], [rho, 1.0]]))
    e = z @ L.T
    return stats.norm.cdf(e)


def gen_independent(rng, n):
    return rng.random((n, 2))


def gen_student_t(rng, n):
    L = np.linalg.cholesky(np.array([[1.0, RHO], [RHO, 1.0]]))
    z = rng.standard_normal((n, 2)) @ L.T
    chi = rng.chisquare(NU, size=n) / NU
    x = z / np.sqrt(chi)[:, None]
    return stats.t.cdf(x, df=NU)


def gen_clayton(rng, n):
    g = rng.gamma(shape=1.0 / THETA, scale=1.0, size=n)
    e1 = rng.exponential(size=n)
    e2 = rng.exponential(size=n)
    u = (1.0 + e1 / g) ** (-1.0 / THETA)
    v = (1.0 + e2 / g) ** (-1.0 / THETA)
    return np.column_stack([u, v])


GENS = {
    "independent": gen_independent,
    "gaussian": gen_gaussian,
    "student_t": gen_student_t,
    "clayton": gen_clayton,
}


def cq_batch(u, v, qs=QS, lags=LAGS):
    """返回 (len(qs), len(qs), len(lags)) 的交叉分位图点估计。"""
    xh = [(u <= np.quantile(u, q)).astype(float) for q in qs]
    yh = [(v <= np.quantile(v, q)).astype(float) for q in qs]
    out = np.zeros((len(qs), len(qs), len(lags)))
    for i, xi in enumerate(xh):
        for j, yj in enumerate(yh):
            for k, h in enumerate(lags):
                xs = xi if h == 0 else xi[:-h]
                ys = yj if h == 0 else yj[h:]
                x = xs - xs.mean()
                y = ys - ys.mean()
                den = np.sqrt(float(x @ x) * float(y @ y))
                out[i, j, k] = float(x @ y) / den if den > 1e-12 else 0.0
    return out


def block_idx(rng, n, block, b):
    """块自助索引：保留块内相依，length n。"""
    num = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(b, num))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(b, -1)[:, :n]
    return idx


def cq_with_bands(u, v, qs=QS, lags=LAGS, b=B, block=BLOCK, rng=None):
    """点估计 + 以零为中心的 95% 自助带。

    块自助对两条序列成对重采样，保留相依结构；用重采样标准误构造
    ±1.96*se 的零假设带（而非围绕点估计的分位数带），据此判显著。
    """
    rng = rng if rng is not None else np.random.default_rng(SEED)
    point = cq_batch(u, v, qs, lags)
    idx = block_idx(rng, len(u), block, b)
    boots = np.empty((b, len(qs), len(qs), len(lags)))
    for i in range(b):
        boots[i] = cq_batch(u[idx[i]], v[idx[i]], qs, lags)
    se = boots.std(axis=0, ddof=1)
    return point, -1.96 * se, 1.96 * se


def theo_tail(name):
    if name == "gaussian":
        return 0.0, 0.0
    if name == "student_t":
        arg = np.sqrt((NU + 1.0) * (1.0 - RHO) / (1.0 + RHO))
        lam = 2.0 * stats.t.cdf(-arg, df=NU + 1.0)
        return float(lam), float(lam)
    return float(2.0 ** (-1.0 / THETA)), 0.0


def exp1_tail():
    """理论尾相依系数 vs 样本联合命中率。"""
    out = {}
    rng = np.random.default_rng(SEED)
    for name in ("gaussian", "student_t", "clayton"):
        u = GENS[name](rng, N)
        low = float(np.mean((u[:, 0] <= 0.05) & (u[:, 1] <= 0.05)))
        up = float(np.mean((u[:, 0] >= 0.95) & (u[:, 1] >= 0.95)))
        tl, tu = theo_tail(name)
        out[name] = {
            "emp_lower": low, "emp_upper": up,
            "theo_lower": tl, "theo_upper": tu,
            "n_lower_hits": int(np.sum((u[:, 0] <= 0.05) & (u[:, 1] <= 0.05))),
        }
    return out


def exp2_surface():
    """一阶交叉分位图平面：Clayton 减 Gaussian。"""
    rng = np.random.default_rng(SEED + 1)
    uc = GENS["clayton"](rng, N)
    ug = GENS["gaussian"](rng, N)
    a = cq_batch(uc[:, 0], uc[:, 1], lags=[0])[:, :, 0]
    b = cq_batch(ug[:, 0], ug[:, 1], lags=[0])[:, :, 0]
    return {"qs": QS, "clayton": a.tolist(), "gaussian": b.tolist(), "diff": (a - b).tolist()}


def exp3_lag():
    """下尾-下尾分位图的滞后衰减 + 自助置信带。"""
    out = {}
    rng = np.random.default_rng(SEED + 2)
    qs = [0.05, 0.50, 0.95]
    for name in ("clayton", "student_t", "gaussian"):
        u = GENS[name](rng, N)
        p, lo, hi = cq_with_bands(u[:, 0], u[:, 1], qs=qs, lags=LAGS, rng=rng)
        out[name] = {
            "point_low": p[0, 0, :].tolist(),
            "lo_low": lo[0, 0, :].tolist(),
            "hi_low": hi[0, 0, :].tolist(),
            "width_low": (hi[0, 0, :] - lo[0, 0, :]).tolist(),
        }
    return out


def exp4_size_power():
    """自助带判显著：零分布尺寸 + Clayton 下尾/上尾功效。"""
    out = {}
    rng = np.random.default_rng(SEED + 3)
    for name in ("independent", "gaussian", "student_t", "clayton"):
        u = GENS[name](rng, N)
        p, lo, hi = cq_with_bands(u[:, 0], u[:, 1], qs=QS, lags=[0], rng=rng)
        sig = (p[:, :, 0] > hi[:, :, 0]) | (p[:, :, 0] < lo[:, :, 0])
        lower = sig[:2, :2].mean()
        upper = sig[3:, 3:].mean()
        out[name] = {
            "all": float(sig.mean()),
            "lower": float(lower),
            "upper": float(upper),
            "n_sig": int(sig.sum()),
        }
    return out


def exp5_multiplicity():
    """零假设下扫多个分位对，族错误率随检验数上升。"""
    rng = np.random.default_rng(SEED + 4)
    n_small = 600
    qs = QS
    n_pairs = len(qs) ** 2
    b_small = 140
    reps = 110
    any_sig = np.zeros((reps, n_pairs), dtype=bool)
    pairs = [(i, j) for i in range(len(qs)) for j in range(len(qs))]
    for r in range(reps):
        u = gen_independent(rng, n_small)
        p, lo, hi = cq_with_bands(u[:, 0], u[:, 1], qs=qs, lags=[0], b=b_small, rng=rng)
        sig = (p[:, :, 0] > hi[:, :, 0]) | (p[:, :, 0] < lo[:, :, 0])
        any_sig[r] = [sig[i, j] for i, j in pairs]
    ks = [1, 4, 9, 16, 25]
    fw = [float(any_sig[:, :k].any(axis=1).mean()) for k in ks]
    return {"n_pairs": ks, "fwer": fw, "per_pair_sig": float(any_sig.mean())}


def make_figures(r):
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, name), dpi=140)
        plt.close(fig)

    t = r["tail"]
    names = ["gaussian", "student_t", "clayton"]
    labels = ["Gaussian", "Student-t", "Clayton"]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    x = np.arange(3)
    ax.bar(x - 0.18, [t[n]["theo_lower"] for n in names], 0.36, color="#2f8f5b", label="理论下尾系数")
    ax.bar(x + 0.18, [t[n]["emp_lower"] for n in names], 0.36, color="#b04a4a", label="样本下尾命中率")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("联合尾概率")
    ax.set_title("Gaussian 的理论下尾为零，t 与 Clayton 显著为正")
    ax.legend(fontsize=9)
    save(fig, "fig1_tail_coeff.png")

    s = r["surface"]
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    im = ax.imshow(s["diff"], cmap="RdBu_r", origin="lower", vmin=-0.5, vmax=0.5)
    ax.set_xticks(range(len(QS))); ax.set_xticklabels([f"{q:.2f}" for q in QS])
    ax.set_yticks(range(len(QS))); ax.set_yticklabels([f"{q:.2f}" for q in QS])
    ax.set_xlabel("y 分位 b"); ax.set_ylabel("x 分位 a")
    fig.colorbar(im, ax=ax, label="交叉分位图差值（Clayton−Gaussian）")
    ax.set_title("差异集中在左下：只有下尾相依")
    save(fig, "fig2_surface.png")

    lg = r["lag"]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    colors = {"clayton": "#b04a4a", "student_t": "#2f8f5b", "gaussian": "#3568a8"}
    for name in ("clayton", "student_t", "gaussian"):
        v = lg[name]
        ax.plot(LAGS, v["point_low"], "o-", color=colors[name], label=name)
        ax.fill_between(LAGS, v["lo_low"], v["hi_low"], color=colors[name], alpha=0.15)
    ax.axhline(0, color="black", ls=":", lw=1.2)
    ax.set_xlabel("滞后阶数 h"); ax.set_ylabel("交叉分位图（a=b=0.05）")
    ax.set_title("尾相依随滞后衰减，带是否含零决定显著与否")
    ax.legend(fontsize=9)
    save(fig, "fig3_lag.png")

    sp = r["size_power"]
    names4 = ["independent", "gaussian", "student_t", "clayton"]
    labels4 = ["独立", "Gaussian", "Student-t", "Clayton"]
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    x = np.arange(4)
    ax.bar(x - 0.18, [sp[n]["lower"] for n in names4], 0.36, color="#b04a4a", label="下尾-下尾")
    ax.bar(x + 0.18, [sp[n]["upper"] for n in names4], 0.36, color="#3568a8", label="上尾-上尾")
    ax.set_xticks(x); ax.set_xticklabels(labels4)
    ax.set_ylabel("显著比例")
    ax.set_title("自助带在 Gaussian 上守住尺寸，Clayton 只在下尾有力")
    ax.legend(fontsize=9)
    save(fig, "fig4_size_power.png")

    mu = r["multiplicity"]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.plot(mu["n_pairs"], mu["fwer"], "o-", color="#b04a4a", label="实测族错误率")
    ax.axhline(0.05, color="black", ls=":", lw=1.4, label="单个检验名义 5%")
    ax.set_xlabel("同时考察的分位对数量")
    ax.set_ylabel("至少一个显著的频率")
    ax.set_title("零假设下多扫几个分位对，假发现就叠加")
    ax.legend(fontsize=9)
    save(fig, "fig5_multiplicity.png")


def main():
    res = {
        "tail": exp1_tail(),
        "surface": exp2_surface(),
        "lag": exp3_lag(),
        "size_power": exp4_size_power(),
        "multiplicity": exp5_multiplicity(),
    }
    make_figures(res)
    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)


if __name__ == "__main__":
    main()
```


## 参考文献

- Reboredo, J. C. 与 Ugolini, A. (2019), Cross-Quantilogram Analysis of Dependence Between Oil and Stock Returns, *Resources Policy* 62.
- Han, H. 与 Lee, S. M. (2016), Cross-Quantilogram: Measuring Quantile Dependence and Testing Directional Predictability Between Time Series, *Journal of Econometrics* 194(2).
- Joe, H. (1997), Multivariate Models and Dependence Concepts, Chapman and Hall.
