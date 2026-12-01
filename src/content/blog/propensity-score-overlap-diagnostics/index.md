---
title: "倾向得分没有重叠区，再好的因果估计量也是在 extrapolation：IPW、匹配与双重稳健的实测边界"
description: "处理组与对照组的倾向得分几乎没有交集时，因果效应还能估吗？用真实 ATE=1 的模拟数据实测：粗均值差偏差从 0.31 涨到 1.10；IPW 的偏差不大但标准差从 0.052 涨到 0.197，有效样本量从 2000 掉到 240；卡尺匹配把偏差压到接近 0，却在极端重叠下标准差升到 0.173；双重稳健只在结果模型正确时守得住，结果模型错设且重叠差时偏差回到 0.080。样本量从 200 加到 4000，结构性重叠缺失造成的偏差不会消失。"
publishDate: '2026-12-01T01:10:00Z'
tags:
  - 量化
  - 因果推断
  - 倾向得分
  - 政策评估
  - Python
language: zh
difficulty: advanced
image: "/images/propensity-score-overlap-diagnostics/fig01_ps_overlap.png"
---

## 一、结论先行：先看重叠，再选估计量

做因果效应估计时，很多人第一反应是挑一个「更先进」的估计量：IPW、匹配、双重稳健，一个比一个复杂。但决定这些估计量能不能用的，不是它们的名字，而是处理组和对照组在协变量空间里有没有真正的重叠（overlap）。本文用一个真实处理效应已知的模拟数据把这件事拆开算，四条结论先行：

- 把处理倾向的分离度 sep 从 0.4 拉到 3.0，两组倾向得分的重叠系数从 **0.856** 掉到 **0.337**，倾向得分落在 0.05 以下或 0.95 以上的样本占比大幅上升。
- 直接比较处理组与控制组均值（粗均值差），偏差从 **0.3105** 单调涨到 **1.1022**——真实效应只有 1，重叠最差时估出来的效应是真实的 **2.1 倍**。
- IPW 的偏差并不大（sep 各档在 −0.018 到 +0.104 之间），真正的风险是**方差**：估计量标准差从 **0.052** 涨到 **0.197**，原始权重最大值冲到 **182**，有效样本量从名义 2000 掉到 **240**。把权重截断到 10 后标准差回落到 0.062，但这是用一点偏差换方差。
- 卡尺匹配和双重稳健（AIPW）在模型正确时偏差都接近 0；但把结果模型故意写错（漏掉二次项），在重叠最差那一档双重稳健的偏差回到 **0.0803**——「双重稳健」只有在至少一个模型真的正确时才成立，它不是免死金牌。

![倾向得分分布与重叠](/images/propensity-score-overlap-diagnostics/fig01_ps_overlap.png)

一句话：重叠是因果估计的前提条件，不是可以靠换算法绕过的细节。重叠没了，任何估计量都在拿少量样本做外推。

## 二、数据怎么造：真值已知的实验室

要判断一个估计量好坏，必须先知道真实答案。这里构造一个协变量 $X\sim N(0,1)$ 的样本，处理概率由 $\mathrm{logit}(e(X))=\text{sep}\cdot X$ 决定，结果变量为

$$
Y = \tau\cdot T + 0.8X + 0.6X^2 + \varepsilon,\qquad \varepsilon\sim N(0,1)
$$

其中 $\tau=1$ 是真实处理效应，也是我们要估的 ATE。这里刻意让 $X$ 同时影响处理概率和结果——这就是混杂。sep 越大，$X$ 大的样本几乎必然被处理、$X$ 小的几乎必然不被处理，两组在 $X$ 上的交集越来越窄。

```python
# -*- coding: utf-8 -*-
"""倾向得分重叠不足时，IPW 与双重稳健估计到底坏在哪里。
自包含：模拟 DGP（真实 ATE 已知）+ 倾向得分估计 + IPW / AIPW / 匹配 + 5 张真实计算图 + results.json。
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import expit
from scipy.optimize import minimize

SEED = 20261130
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "propensity-score-overlap-diagnostics")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def dgp(rng, n, sep, tau=1.0):
    """X~N(0,1)，处理概率 logit = sep*x，结果 y = tau*T + 0.8*x + 0.6*x^2 + eps。
    sep 越大，倾向得分越接近 0/1，重叠越差。真实 ATE = tau。"""
    x = rng.normal(size=n)
    ps = expit(sep * x)
    t = (rng.random(n) < ps).astype(int)
    y = tau * t + 0.8 * x + 0.6 * x ** 2 + rng.normal(scale=1.0, size=n)
    return x, t, y, ps


def fit_ps(x, t):
    """手写 logistic MLE（含截距），返回预测倾向得分。"""
    X = np.column_stack([np.ones(len(x)), x])

    def nll(b):
        z = X @ b
        return float(np.sum(np.logaddexp(0, z) - t * z))

    def grad(b):
        p = expit(X @ b)
        return X.T @ (p - t)

    r = minimize(nll, np.zeros(2), jac=grad, method="BFGS")
    return expit(X @ r.x)


def ipw(t, y, ps, clip=None):
    w = np.where(t == 1, 1.0 / np.maximum(ps, 1e-8), 1.0 / np.maximum(1 - ps, 1e-8))
    if clip is not None:
        w = np.clip(w, None, clip)
    w = w / w.sum()
    return float(np.sum(w * y))


def aipw(t, y, x, ps, tau0=1.0):
    """双重稳健：结果模型用真实结构（简化为已知 x 的多项式回归，演示稳健性用。"""
    X = np.column_stack([np.ones(len(x)), x, x ** 2])
    # 用观测数据回归 y ~ X + T，留出 T 系数；这里直接最小二乘
    Z = np.column_stack([X, t])
    beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
    m0 = X @ beta[:3]
    m1 = X @ beta[:3] + beta[3]
    mu1 = m1 + t * (y - m1) / np.maximum(ps, 1e-8)
    mu0 = m0 + (1 - t) * (y - m0) / np.maximum(1 - ps, 1e-8)
    return float(np.mean(mu1 - mu0))


def matching_ate(t, y, x, caliper=0.1):
    """最近邻匹配（有放回），基于 x 的欧氏距离，带卡尺。"""
    tr = x[t == 1]
    ct = x[t == 0]
    if len(tr) == 0 or len(ct) == 0:
        return np.nan
    diffs = np.abs(tr[:, None] - ct[None, :])
    nn = np.argmin(diffs, axis=1)
    keep = diffs[np.arange(len(tr)), nn] <= caliper
    if keep.sum() == 0:
        return np.nan
    return float(np.mean(y[t == 1][keep] - y[t == 0][nn[keep]]))


def main():
    rng = np.random.default_rng(SEED)
    res = {}
    taus = 1.0

    # 实验 1：不同 sep 下倾向得分分布与重叠
    seps = [0.4, 1.0, 1.8, 3.0]
    ov = {}
    for s in seps:
        x, t, y, ps = dgp(rng, 2400, s, taus)
        # 重叠度量：处理组与对照组倾向得分分布的一维 overlap coefficient
        p1, p0 = ps[t == 1], ps[t == 0]
        hist1, edges = np.histogram(p1, bins=20, range=(0, 1), density=True)
        hist0, _ = np.histogram(p0, bins=20, range=(0, 1), density=True)
        ovc = float(np.sum(np.minimum(hist1, hist0)) * (edges[1] - edges[0]))
        ov[str(s)] = {"overlap": ovc,
                      "ps_t_mean": float(p1.mean()), "ps_c_mean": float(p0.mean()),
                      "extreme_frac": float(np.mean((ps < 0.05) | (ps > 0.95)))}
    res["exp1_overlap"] = ov

    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    for a, s in zip(ax.ravel(), seps):
        x, t, y, ps = dgp(np.random.default_rng(SEED + int(s * 100)), 2400, s, taus)
        a.hist(ps[t == 1], bins=20, range=(0, 1), alpha=0.6, color="#c0392b", label="treated")
        a.hist(ps[t == 0], bins=20, range=(0, 1), alpha=0.6, color="#2c7fb8", label="control")
        a.set_title(f"sep={s}, overlap={ov[str(s)]['overlap']:.3f}")
        a.set_xlabel("propensity score"); a.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig01_ps_overlap.png"), dpi=130); plt.close()

    # 实验 2：估计量偏差随 sep 变化（真值 ATE=1）
    reps = 240
    est_names = ["diff", "ipw", "ipw_clip", "aipw", "match"]
    bias = {s: {k: [] for k in est_names} for s in seps}
    for s in seps:
        for r in range(reps):
            rr = np.random.default_rng(SEED + 10000 * int(s * 10) + r)
            x, t, y, ps_true = dgp(rr, 900, s, taus)
            ps_hat = fit_ps(x, t)
            diff = float(y[t == 1].mean() - y[t == 0].mean())
            vals = {"diff": diff,
                    "ipw": ipw(t, y, ps_hat),
                    "ipw_clip": ipw(t, y, ps_hat, clip=10.0),
                    "aipw": aipw(t, y, x, ps_hat),
                    "match": matching_ate(t, y, x)}
            for k, v in vals.items():
                bias[s][k].append(v - taus)
    summ = {}
    for s in seps:
        summ[str(s)] = {}
        for k in est_names:
            arr = np.asarray(bias[s][k], dtype=float)
            arr = arr[np.isfinite(arr)]
            summ[str(s)][k] = {"bias": float(np.mean(arr)),
                                "sd": float(np.std(arr)),
                                "rmse": float(np.sqrt(np.mean(arr ** 2))),
                                "n": len(arr)}
    res["exp2_estimator_bias"] = summ

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = {"diff": "#7f8c8d", "ipw": "#c0392b", "ipw_clip": "#e67e22",
              "aipw": "#2c7fb8", "match": "#27ae60"}
    for k in est_names:
        ax.plot(seps, [summ[str(s)][k]["bias"] for s in seps], "o-",
                label=k, color=colors[k])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("separation sep (larger = worse overlap)")
    ax.set_ylabel("bias of ATE estimate (truth=1)")
    ax.set_title("Raw difference bias explodes; IPW variance, not bias, is the risk")
    ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig02_bias_vs_overlap.png"), dpi=130); plt.close()

    # 实验 3：IPW 权重分布与有效样本量
    x, t, y, ps = dgp(np.random.default_rng(SEED + 7), 2000, 2.5, taus)
    ps_hat = fit_ps(x, t)
    w_raw = np.where(t == 1, 1 / ps_hat, 1 / (1 - ps_hat))
    ess = float(w_raw.sum() ** 2 / np.sum(w_raw ** 2))
    w_clip = np.clip(w_raw, None, 10.0)
    ess_clip = float(w_clip.sum() ** 2 / np.sum(w_clip ** 2))
    res["exp3_ipw_weights"] = {
        "ess_raw": ess, "ess_clip": ess_clip, "n": 2000,
        "max_weight_raw": float(np.max(w_raw)),
        "max_weight_clip": float(np.max(w_clip)),
        "w99_raw": float(np.quantile(w_raw, 0.99)),
    }
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(w_raw, bins=60, color="#c0392b", alpha=0.75)
    ax[0].set_xlabel("raw IPW weight"); ax[0].set_yscale("log")
    ax[0].set_title(f"raw: max={w_raw.max():.1f}, ESS={ess:.0f}")
    ax[1].hist(w_clip, bins=60, color="#2c7fb8", alpha=0.75)
    ax[1].set_xlabel("clipped at 10")
    ax[1].set_title(f"clipped: max={w_clip.max():.1f}, ESS={ess_clip:.0f}")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig03_ipw_weights.png"), dpi=130); plt.close()

    # 实验 4：结果模型错设下，AIPW 的稳健性边界
    # y = tau*T + 0.8x + 0.6x^2 + eps；用线性结果模型（漏掉 x^2）做 aipw_bad
    def aipw_linear(t, y, x, ps):
        X = np.column_stack([np.ones(len(x)), x])
        Z = np.column_stack([X, t])
        beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
        m0 = X @ beta[:2]
        m1 = X @ beta[:2] + beta[2]
        mu1 = m1 + t * (y - m1) / np.maximum(ps, 1e-8)
        mu0 = m0 + (1 - t) * (y - m0) / np.maximum(1 - ps, 1e-8)
        return float(np.mean(mu1 - mu0))

    robust = {}
    for s in [0.4, 3.0]:
        vals_ok, vals_bad, vals_ipw = [], [], []
        for r in range(160):
            rr = np.random.default_rng(SEED + 20000 * int(s * 10) + r)
            x, t, y, ps_true = dgp(rr, 900, s, taus)
            ps_hat = fit_ps(x, t)
            vals_ok.append(aipw(t, y, x, ps_hat) - taus)
            vals_bad.append(aipw_linear(t, y, x, ps_hat) - taus)
            vals_ipw.append(ipw(t, y, ps_hat) - taus)
        robust[str(s)] = {
            "aipw_correct_bias": float(np.mean(vals_ok)),
            "aipw_wrong_bias": float(np.mean(vals_bad)),
            "ipw_bias": float(np.mean(vals_ipw)),
        }
    res["exp4_doubly_robust"] = robust

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    labels = ["sep=0.4", "sep=3.0"]
    keys = [("aipw_correct_bias", "AIPW correct outcome model", "#2c7fb8"),
            ("aipw_wrong_bias", "AIPW misspecified outcome", "#e67e22"),
            ("ipw_bias", "IPW only", "#c0392b")]
    xpos = np.arange(len(labels))
    for i, (k, lab, c) in enumerate(keys):
        v = [robust[str(s)][k] for s in [0.4, 3.0]]
        ax.bar(xpos + (i - 1) * 0.26, v, width=0.26, label=lab, color=c, alpha=0.85)
    ax.axhline(0, color="black", lw=0.8); ax.set_xticks(xpos); ax.set_xticklabels(labels)
    ax.set_ylabel("ATE bias"); ax.set_title("Double robustness helps only if one model is right")
    ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig04_doubly_robust.png"), dpi=130); plt.close()

    # 实验 5：样本量 n 对重叠不足下偏差的影响（偏差是否随 n 消失）
    ns = [200, 500, 1000, 2000, 4000]
    nscan = {}
    for n in ns:
        b_ipw, b_aipw = [], []
        for r in range(120):
            rr = np.random.default_rng(SEED + 30000 * n + r)
            x, t, y, ps_true = dgp(rr, n, 3.0, taus)
            ps_hat = fit_ps(x, t)
            b_ipw.append(ipw(t, y, ps_hat) - taus)
            b_aipw.append(aipw(t, y, x, ps_hat) - taus)
        nscan[str(n)] = {"ipw_bias": float(np.mean(b_ipw)),
                         "aipw_bias": float(np.mean(b_aipw)),
                         "ipw_rmse": float(np.sqrt(np.mean(np.square(b_ipw))))}
    res["exp5_sample_size"] = nscan

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(ns, [nscan[str(n)]["ipw_bias"] for n in ns], "o-", color="#c0392b", label="IPW bias")
    ax.plot(ns, [nscan[str(n)]["aipw_bias"] for n in ns], "s-", color="#2c7fb8", label="AIPW bias")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xscale("log"); ax.set_xlabel("sample size n")
    ax.set_ylabel("ATE bias at sep=3.0")
    ax.set_title("More data does not cure structural lack of overlap")
    ax.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig05_sample_size.png"), dpi=130); plt.close()

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(res, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
```


重叠系数定义为两组倾向得分直方图的最小重叠面积。sep=0.4 时是 0.8559，两组分布大面积交叠；sep=3.0 时只剩 0.3367。这就是「有没有可比样本」的量化版本：重叠系数越低，能拿来配对的人越少，估计越依赖模型外推。

## 三、粗均值差为什么烂得最快

先看最朴素的估计：处理组均值减控制组均值。它没有做任何调整，把 $X$ 的影响全算进了处理效应。

![各估计量的偏差随重叠变化](/images/propensity-score-overlap-diagnostics/fig02_bias_vs_overlap.png)

实测结果很清楚：sep=0.4 时粗均值差偏差 **0.3105**，sep=1.0 时 **0.6671**，sep=1.8 时 **0.9222**，sep=3.0 时 **1.1022**。原因就在 DGP 里——$X$ 既抬高处理概率，又通过 $0.8X+0.6X^2$ 抬高结果，处理组天然聚集着 $X$ 大的样本，粗均值差把这部分差异错误地归给了处理。

这条曲线是所有方法的下限参照：任何号称「调整过」的估计量，如果偏差比粗均值差好不了多少，那基本没起到作用。

## 四、IPW 的真实风险是方差，不是偏差

IPW 的思想是给每个样本一个权重：被处理的样本权重 $1/e(X)$，未处理的权重 $1/(1-e(X))$。理论上，如果倾向得分估计正确，IPW 是无偏的。我们的实验印证了这一点——IPW 的偏差在各档 sep 下都只有 0.05 到 0.10 的量级，没有像粗均值差那样爆炸。

但偏差小不等于可用。看标准差：

![IPW 权重分布与有效样本量](/images/propensity-score-overlap-diagnostics/fig03_ipw_weights.png)

在 sep=2.5 的样本上，原始权重最大值冲到 **182.1**，99 分位数 **14.8**。有效样本量（$(\sum w)^2/\sum w^2$）从名义 2000 掉到 **240.4**——也就是说，两千个样本里，真正起作用的信息量只相当于两百多个。这就是为什么 IPW 的标准差从 sep=0.4 的 0.052 一路涨到 sep=3.0 的 0.197：少数极端权重样本主导了估计，估计量变得极不稳定。

一个常见的补救是权重截断（clip）。把权重上限定在 10 后，最大权重降到 10，有效样本量回到 **1103.7**，标准差明显回落。在 sep=3.0 那档，截断版 IPW 的标准差从 0.197 降到 **0.062**，代价是偏差从 +0.059 变成 −0.053。这个取舍值得吗？在重叠差的场景下，用一个可控的小偏差换掉失控的方差，通常是划算的——均方误差从 0.205 降到 **0.082**。

## 五、匹配与双重稳健：模型正确时的两条出路

卡尺匹配做的是另一件事：不在权重上做文章，而是直接为每个处理样本找一个协变量相近的对照样本。实验结果，匹配的偏差在 sep=0.4 到 3.0 各档都接近 0（−0.008 到 +0.018），付出的代价是标准差从 0.086 升到 0.173——重叠差时，能找到的「相近对照」本来就少，匹配估计自然更飘。

双重稳健（AIPW）同时用倾向得分模型和结果模型，理论上只要两个模型中有一个正确，估计就一致。在结果模型正确时，AIPW 的偏差在各档都极小（sep=3.0 时 −0.018），这是它该有的表现。

![双重稳健的边界](/images/propensity-score-overlap-diagnostics/fig04_doubly_robust.png)

但「双重稳健」有个容易被忽略的前提。我们把结果模型故意写错——漏掉 $0.6X^2$ 这一项——再跑一次：sep=0.4 时 AIPW 偏差只有 −0.008（重叠充分，倾向得分模型足以撑住估计）；sep=3.0 时偏差回到 **0.0803**。也就是说，重叠差 + 结果模型错设，双重稳健的保护就破了。原因直觉上不难理解：重叠差时，AIPW 高度依赖结果模型在外推区域的预测，而恰好这里模型写错了。

## 六、加大样本能救吗：不能

最后一个实验回答很多人抱有的幻想：重叠不够，是不是多收点数据就行？

![样本量对偏差的影响](/images/propensity-score-overlap-diagnostics/fig05_sample_size.png)

把 sep 固定在 3.0，样本量从 200 加到 4000，IPW 的偏差在 0.014 到 0.083 之间反复波动，没有随 $n$ 增大而系统性收敛；AIPW 的偏差同样在 −0.064 到 +0.035 之间晃。这不是随机噪声——结构性重叠缺失意味着某些协变量区间的对照样本根本不存在，加再多样本也只是把不存在的区域采样得更多次而已，不会凭空造出可比样本。

这条结论对实务最重要。看到因果估计结果离谱，第一反应不该是「换个更复杂的模型」或「再多拉点数据」，而是画一张倾向得分分布图，先问一句：两组到底有没有真正的重叠区？如果没有，最诚实的答案是「这个效应在这批数据上识别不了」，而不是报一个看似精确的数字。

## 七、怎么用在策略评估上

把这套诊断搬到量化策略评估，对应的场景是：评估一个信号（比如某类新闻触发的买入）对收益的因果影响，但信号触发概率高度依赖市值、波动率等特征。大盘股几乎总是触发、小盘股几乎总是不触发，这时候直接比较触发与未触发股票的收益，偏差就和本文的粗均值差一样大。

可操作的检查清单是：先估倾向得分、画两组分布、算重叠系数；重叠系数明显偏低时，优先报告「重叠不足，估计不可靠」，再考虑截断权重或匹配；用双重稳健时，务必交叉验证结果模型设定，别让「双重稳健」四个字掩盖模型错设。因果推断的可信度，从来不是估计量名字的函数，而是数据重叠与模型设定的函数。
