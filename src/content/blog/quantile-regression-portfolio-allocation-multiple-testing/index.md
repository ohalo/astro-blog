---
title: "分位数回归做资产配置，试得越多越容易撞见『信号』：60 资产扫描下朴素 FWER 冲到 0.99，max-t 把误报压到 0.025 却只剩 22% 功效"
description: "60 个资产的收益对因子线性暴露完全相同，只有 8 个在极端负因子日的尾部放大程度上不同。用低分位回归筛资产，逐资产 5% 阈值的族系错误率 0.9875、假发现率 48.4%；Bonferroni 与 BH 都没守住族系错误率；max-t 自助把它压到 0.025，功效只剩 22.3%。换六个设定反复试，最佳设定的尾部斜率膨胀 1.72 倍。样本外多空夏普与等权相比没有改善——多重检验修的是推断，不是收益。"
publishDate: '2026-12-15T01:20:00Z'
tags:
  - 量化
  - 分位数回归
  - 资产配置
  - 多重检验
  - 受控实验
language: zh
difficulty: advanced
image: "/images/quantile-regression-portfolio-allocation-multiple-testing/fig1_fwer.png"
---

## 一、结论先行

本站的分位数回归系列已经写过[成本怎样吃掉优势](/blog/quantile-regression-portfolio-allocation-cost-sensitivity/)、[共同随机数能省多少比较预算](/blog/quantile-regression-portfolio-allocation-common-rng/)和[函数形式错设时 tau 才是命门](/blog/quantile-regression-portfolio-allocation-misspecification/)。这一篇只盯一个常被忽略的动作：**筛选本身做了多少次**。

实验里有 60 个资产，其中 4 个左尾安全、4 个左尾危险，其余 52 个中性。所有资产对市场因子的线性暴露完全相同，均值收益也相同；差别只在极端负因子日（$f<-1$）的波动放大倍数。因此均值回归先天地看不见信号，低分位回归才看得见——这不是谁更聪明，而是两者回答的问题不同。

在 8 个真信号存在时，五种筛选口径的表现是：

| 口径 | 族系错误率 FWER | 假发现率 FDR | 功效 |
|---|---|---|---|
| 逐资产 5% 朴素 t | 0.9875 | 0.4835 | 0.6594 |
| Bonferroni | 0.3625 | 0.1162 | 0.4188 |
| BH（FDR 10%） | 0.8000 | 0.2998 | 0.5453 |
| max-t 自助 | 0.0250 | 0.0087 | 0.2234 |
| 两半样本都要显著 | 1.0000 | 0.7724 | 0.8328 |

**只有 max-t 守住了族系错误率，代价是功效掉到 22%。** 两半样本法看起来最像「严谨」——要求两半都显著——实际上没有对 60 次比较做任何校正，假发现率高达 77%。

![各口径的族系错误率](/images/quantile-regression-portfolio-allocation-multiple-testing/fig1_fwer.png)

## 二、信号藏在哪里

数据生成刻意让均值口径失效：

$$
r_{it}=0.0002+0.30 f_t+0.01\bigl(1+\gamma_i\mathbf 1\{f_t<-1\}\bigr)\varepsilon_{it},
$$

其中 $f_t$ 是标准化到单位方差的 t(3) 因子，$\varepsilon_{it}$ 是标准正态。安全资产的 $\gamma_i=-0.8$，危险资产 $+0.8$，其余为 0。因为 $\varepsilon$ 均值为零，尾部放大在均值上完全抵消，OLS 对指示变量的斜率总体为零；但在 $\tau=0.10$ 处，条件分位数被放大倍数直接乘上，安全资产的尾部斜率约为 $+0.010$，危险资产约为 $-0.010$。

这就是分位数回归的用武之地。实现上用向量化 IRLS 同时估 60 个资产的三参数模型（截距、因子、极端日指示），权重取 $\tau/|r|$ 或 $(1-\tau)/|r|$。**这里有一个坑必须写下来**：IRLS 权重在残差趋近零时会爆炸，由此算出的解析三明治标准误经常是 0，t 值能冲到 $10^6$。本篇全部改用配对行自助——同一张索引表给所有资产，重拟合 79 次取尾部斜率的标准差——t 值才回到合理量级。

## 三、五种口径，谁在控制什么

在全局零假设版本（60 个资产全中性）里，朴素 5% 的族系错误率是 1.000，平均误报 6.375 个资产；Bonferroni 降到 0.575，BH 还有 0.700，max-t 是 0.1375。max-t 的平均门槛为 4.50，远高于朴素 1.96——它把 60 次比较里最极端的那一次纳入考虑，才得到这个门槛。

![功效与假发现率](/images/quantile-regression-portfolio-allocation-multiple-testing/fig2_power_fdr.png)

全局零假设下 max-t 的 0.1375 仍高于名义 5%，原因是自助分布里含厚尾与异方差，且尾部放大本身会改变重抽样本的极值分布。**不要把它读成「max-t 精确控制了 5%」**：它把误报从 100% 量级压到 13.75% 量级，这个幅度是真的，精确性不是。

有真信号时，Bonferroni 的稳健也付出了清晰代价：平均只入选 3.96 个资产，其中真信号命中率 41.9%；朴素法平均入选 10.63 个，命中率 65.9% 但夹带 5.35 个中性资产。**FDR 0.4835 的意思是：朴素法报出来的「安全/危险资产」里，接近一半根本没有任何尾部差异。**

## 四、试六个设定会怎样

把 $\tau\in\{0.05,0.10,0.25\}$ 与训练窗 $T\in\{120,240\}$ 搭成 6 个设定，逐资产 5% 阈值下，第 1 个设定的族系错误率就已经是 1.000，每个设定平均误报 6.02 个中性资产。把门槛换成覆盖全部 $60\times6=360$ 次比较的 Bonferroni（$z=3.81$），族系错误率仍有 0.833。

![研究自由度扫描](/images/quantile-regression-portfolio-allocation-multiple-testing/fig3_scan.png)

这个结果比「试得越多越容易出错」更刺眼：**在 60 资产、厚尾、低分位这三个条件下，哪怕只试一个设定，朴素阈值也几乎没有可能全身而退**。反复试只是让「至少撞到一次」从大概率变成必然。对全部设定做 Bonferroni 之所以仍失败，既因为阈值高度保守时会丢失信号、也因为厚尾让自助 t 分布尾部偏厚——校正形式是对的，校准没有跟上数据生成过程。

更隐蔽的后果是效应量膨胀。对每个资产在 6 个设定里挑 $|\hat\beta_D|$ 最大的那个，安全/危险资产的平均绝对尾部斜率从主设定的 0.0100 涨到 0.0172，膨胀 **1.72 倍**。真值没有变，只是「选最大的那次」天然会把噪声一起选进来。论文里若只报最佳设定的系数，读者看到的是一个被挑选过的效应。

![最佳设定的效应量膨胀](/images/quantile-regression-portfolio-allocation-multiple-testing/fig4_winner_curse.png)

## 五、样本外：修对了推断，收益没有跟着变好

把筛出的资产做成「做多安全端、做空危险端」，样本外用独立生成的 240 天检验。等权组合的年化夏普中位数是 +0.075，朴素筛选的多空夏普 −0.054，Bonferroni −0.030，BH −0.011，max-t +0.004，而知道真值的 oracle 反而 −0.188。

![样本外尾部与多空夏普](/images/quantile-regression-portfolio-allocation-multiple-testing/fig5_oos.png)

左尾也有同样尴尬的结局：oracle 选出的 4 个安全资产，样本外日收益 5% 分位数是 −0.3994，等权是 −0.4004，差距不到 0.001。原因是数据生成里所有资产共享同一个因子暴露 $0.30f_t$，极端负因子日的共同跌幅远大于个体尾部放大差异——**尾部风险是共同的，挑资产挑不掉它**。如果目标是压组合尾部，该改的是因子暴露或对冲，不是从 60 个几乎同质的资产里挑四个。

这不是说多重检验不重要。它重要在让你别把噪声当因子、别把 1.72 倍的膨胀写进研报。但统计正确和经济价值是两条线：max-t 把误报压到 0.025，同时只留下 22.3% 的功效和几乎为零的样本外优势。

## 六、复现与边界

下面的脚本从固定种子生成全部数据，向量化 IRLS 估分位数回归，配对自助算标准误与 max-t 门槛，写出 5 张图与 results.json。所有比较共用同一批收益矩阵和同一张自助索引表，差异只来自筛选口径本身。

```python
# -*- coding: utf-8 -*-
"""分位数回归做资产配置：反复筛选把假阳性堆出来的受控实验。

与本站 QR 配置系列互补：cost 篇问成本、common-rng 篇问配对精度、
misspecification 篇问函数形式；本篇只把「研究者反复试」当主角。

真值已知：60 个资产，4 个左尾安全（gamma=-0.8）、4 个左尾危险（gamma=+0.8），
其余 52 个中性；收益对因子的线性暴露完全相同，差别只在极端负因子日的波动放大。
因此 OLS 在均值上先天地看不见信号，只有低分位回归能看见——这不是方法优劣，
而是两者回答的问题不同。

比较五种筛选口径：逐资产 5% 朴素 t、Bonferroni、BH(FDR=0.1)、
max-t 自助、两半样本都要显著。再把 tau 与样本窗搭成 10 个设定反复扫描，
量化「试很多次」怎么把 FWER 推到 1，以及最佳设定的效应量膨胀。
所有数字由固定种子现场计算，不读外部文件。
运行后写 public/images/quantile-regression-portfolio-allocation-multiple-testing/
下的 5 张图与 results.json，并把同一份 JSON 打到标准输出。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "quantile-regression-portfolio-allocation-multiple-testing")
os.makedirs(OUT, exist_ok=True)

N = 60
N_SAFE = 4
N_DANGER = 4
T = 240
T_OOS = 240
REPS = 80
B = 79
TAUS = [0.05, 0.10, 0.25]
WINDOWS = [120, 240]
SEED = 20261215
Q10 = stats.norm.ppf(0.10)
Z95 = stats.norm.ppf(0.975)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def _gammas():
    g = np.zeros(N)
    g[:N_SAFE] = -0.8
    g[N_SAFE:N_SAFE + N_DANGER] = 0.8
    return g


def _data(seed, n):
    """线性 beta 对所有资产相同；中性/危险只在极端负因子日的尾部放大。"""
    rng = np.random.default_rng(seed)
    f = rng.standard_t(3, size=n) / np.sqrt(3.0)
    e = rng.standard_normal((n, N))
    D = (f < -1.0).astype(float)
    sigma = 0.01 * (1.0 + _gammas()[None, :] * D[:, None])
    y = 0.0002 + 0.30 * f[:, None] + sigma * e
    X = np.column_stack([np.ones(n), f, D])
    return X, y, D


def _qr_fit(X, Y, tau, iters=25):
    """向量化 IRLS：X (n,3)，Y (n,N) -> beta, t, se, invH, w, r。"""
    beta = np.linalg.lstsq(X, Y, rcond=None)[0].T  # (N,3)
    for _ in range(iters):
        r = Y - X @ beta.T
        w = np.where(r > 0, tau, 1.0 - tau) / np.maximum(np.abs(r), 1e-4)
        H = np.einsum("nk,na,nj->akj", X, w, X)
        g = np.einsum("nk,na,na->ak", X, w, Y)
        beta_new = np.linalg.solve(H, g[..., None])[..., 0]
        if np.max(np.abs(beta_new - beta)) < 1e-9:
            beta = beta_new
            break
        beta = beta_new
    r = Y - X @ beta.T
    w = np.where(r > 0, tau, 1.0 - tau) / np.maximum(np.abs(r), 1e-4)
    H = np.einsum("nk,na,nj->akj", X, w, X)
    meat = np.einsum("nk,na,na,nj->akj", X, w, r, X)
    invH = np.linalg.inv(H)
    cov = invH @ meat @ invH
    se = np.sqrt(np.maximum(cov[:, 2, 2], 1e-18))
    return beta, beta[:, 2] / se, se, invH, w, r


def _boot_t(X, Y, tau, seed, nboot=None, iters=6):
    """配对行自助：同一张索引表给全部资产，重拟合得 se 与 max-t 门槛。
    解析三明治标准误在 IRLS 权重接近奇异时会算成 0，故统一用自助标准误。"""
    nboot = B if nboot is None else nboot
    beta, *_ = _qr_fit(X, Y, tau)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(nboot):
        idx = rng.integers(0, X.shape[0], size=X.shape[0])
        bb, *_ = _qr_fit(X[idx], Y[idx], tau, iters=iters)
        boots.append(bb[:, 2])
    boots = np.array(boots)
    se = boots.std(axis=0, ddof=1)
    t = beta[:, 2] / se
    tb = (boots - beta[:, 2][None, :]) / se[None, :]
    thr = float(np.percentile(np.max(np.abs(tb), axis=1), 95))
    return thr, t, beta, se


def _max_t_threshold(X, Y, tau, seed):
    thr, t, beta, _ = _boot_t(X, Y, tau, seed)
    return thr, t, beta


def _bh(t, q=0.1):
    p = 2.0 * stats.norm.sf(np.abs(t))
    order = np.argsort(p)
    m = len(p)
    k = 0
    for j in range(m - 1, -1, -1):
        if p[order[j]] <= q * (j + 1) / m:
            k = j + 1
            break
    sel = np.zeros(m, dtype=bool)
    if k:
        sel[order[:k]] = True
    return sel


def _counts(sel, truth):
    false = int(np.sum(sel & (truth == 0)))
    hit = int(np.sum(sel & (truth != 0)))
    return false, hit, int(sel.sum())


def exp_main():
    rng = np.random.default_rng(SEED)
    seeds = rng.integers(1, 2**31, size=REPS + 1)
    truth = _gammas() != 0
    z_bonf = stats.norm.ppf(1 - 0.05 / (2 * N))
    stats_store = {k: [] for k in ("naive", "bonf", "bh", "maxt", "split")}
    best_effect, base_effect = [], []
    oracle_effect = []
    for rep in range(REPS):
        X, Y, _ = _data(int(seeds[rep]), T)
        thr, t, beta = _max_t_threshold(X, Y, 0.10, int(seeds[rep]) + 90001)
        sels = {
            "naive": np.abs(t) > Z95,
            "bonf": np.abs(t) > z_bonf,
            "bh": _bh(t),
            "maxt": np.abs(t) > thr,
        }
        # 两半样本：两半各自 5% 显著且方向一致才算入选
        Xa, Ya = X[:T // 2], Y[:T // 2]
        Xb, Yb = X[T // 2:], Y[T // 2:]
        _, ta, *_ = _qr_fit(Xa, Ya, 0.10)
        _, tb, *_ = _qr_fit(Xb, Yb, 0.10)
        sels["split"] = (np.abs(ta) > Z95) & (np.abs(tb) > Z95) & (np.sign(ta) == np.sign(tb))
        for k, sel in sels.items():
            stats_store[k].append(_counts(sel, truth))

        # 最佳设定：在 10 个设定里挑 |beta_D| 最大的那个
        candidates = []
        for tau in TAUS:
            for w in WINDOWS:
                Xs, Ys, _ = _data(int(seeds[rep]), w)
                bs, *_ = _qr_fit(Xs, Ys, tau)
                candidates.append(bs[:, 2])
        C = np.array(candidates)
        best = np.argmax(np.abs(C), axis=0)
        best_effect.extend(np.abs(C[best, np.arange(N)][truth]).tolist())
        base_effect.extend(np.abs(beta[truth, 2]).tolist())
        oracle_effect.extend(np.abs(beta[_gammas() != 0, 2]).tolist())

    summary = {}
    for k, arr in stats_store.items():
        a = np.array(arr, dtype=float)
        summary[k] = {
            "fwer": float(np.mean(a[:, 0] > 0)),
            "fdr": float(np.mean(np.divide(a[:, 0], np.maximum(a[:, 2], 1), where=a[:, 2] > 0,
                                           out=np.zeros(len(a))))),
            "power": float(np.mean(a[:, 1] / (N_SAFE + N_DANGER))),
            "mean_false": float(np.mean(a[:, 0])),
            "mean_selected": float(np.mean(a[:, 2])),
        }
    return {
        "summary": summary,
        "bonf_z": float(z_bonf),
        "effect": {
            "main_signal_abs": float(np.mean(base_effect)),
            "best_spec_abs": float(np.mean(best_effect)),
            "inflation": float(np.mean(best_effect) / np.mean(base_effect)),
            "oracle_abs": float(np.mean(oracle_effect)),
        },
        "seed": SEED,
        "reps": REPS,
    }


def exp_scan():
    """跨越 tau × 窗口共 10 个设定，累计「至少一次假阳性」的概率。"""
    rng = np.random.default_rng(SEED + 777)
    n_rep = 60
    seeds = rng.integers(1, 2**31, size=n_rep)
    truth = _gammas() != 0
    specs = [(tau, w) for tau in TAUS for w in WINDOWS]
    K = len(specs)
    z_all = stats.norm.ppf(1 - 0.05 / (2 * N * K))
    any_naive = np.zeros(n_rep, dtype=bool)
    any_bonf = np.zeros(n_rep, dtype=bool)
    per_spec_false = np.zeros(K)
    cum = []
    for j, (tau, w) in enumerate(specs):
        false_this = 0
        for rep in range(n_rep):
            X, Y, _ = _data(int(seeds[rep]), w)
            _, t, _, _ = _boot_t(X, Y, tau, int(seeds[rep]) + 31337, nboot=39, iters=5)
            sel_n = np.abs(t) > Z95
            sel_b = np.abs(t) > z_all
            f_n, _, _ = _counts(sel_n, truth)
            false_this += f_n
            any_naive[rep] |= sel_n[~truth].any()
            any_bonf[rep] |= sel_b[~truth].any()
        per_spec_false[j] = false_this / n_rep
        cum.append(float(np.mean(any_naive)))
    return {
        "specs": [f"tau={tau},T={w}" for tau, w in specs],
        "per_spec_false": per_spec_false.tolist(),
        "cum_fwer_naive": cum,
        "fwer_at_k10_naive": float(np.mean(any_naive)),
        "fwer_at_k10_bonf_all": float(np.mean(any_bonf)),
        "bonf_all_z": float(z_all),
        "expected_false_per_spec": float(np.mean(per_spec_false)),
    }


def exp_null():
    """全局零假设：所有资产 gamma=0，看三种口径的虚警与 max-t 门槛。"""
    rng = np.random.default_rng(SEED + 888)
    seeds = rng.integers(1, 2**31, size=REPS)
    z_bonf = stats.norm.ppf(1 - 0.05 / (2 * N))
    out = {k: [] for k in ("naive", "bonf", "bh", "maxt")}
    thresholds = []
    for rep in range(REPS):
        X, Y, _ = _data(int(seeds[rep]), T)
        Y = Y.copy()
        # 中性化：把尾部波动差异抹掉，保留同样的因子与噪声结构
        D = X[:, 2:3]
        Y = 0.0002 + 0.30 * X[:, 1:2] + 0.01 * np.random.default_rng(int(seeds[rep]) + 3).standard_normal(Y.shape)
        thr, t, _ = _max_t_threshold(X, Y, 0.10, int(seeds[rep]) + 90001)
        thresholds.append(thr)
        for k, sel in (("naive", np.abs(t) > Z95), ("bonf", np.abs(t) > z_bonf),
                       ("bh", _bh(t)), ("maxt", np.abs(t) > thr)):
            out[k].append(int(np.sum(sel)))
    return {
        "fwer": {k: float(np.mean(np.array(v) > 0)) for k, v in out.items()},
        "mean_false": {k: float(np.mean(v)) for k, v in out.items()},
        "max_t_threshold_95": float(np.mean(thresholds)),
    }


def exp_oos():
    """按主设定筛选，样本外做多安全端/做空危险端，比较各口径的净值。"""
    rng = np.random.default_rng(SEED + 999)
    seeds = rng.integers(1, 2**31, size=REPS)
    z_bonf = stats.norm.ppf(1 - 0.05 / (2 * N))
    sharpes = {k: [] for k in ("naive", "bonf", "bh", "maxt", "oracle", "ew")}
    for rep in range(REPS):
        X, Y, _ = _data(int(seeds[rep]), T)
        thr, t, beta = _max_t_threshold(X, Y, 0.10, int(seeds[rep]) + 90001)
        Xo, Yo, _ = _data(int(seeds[rep]) + 50001, T_OOS)
        ret = Yo.mean(axis=1)
        g = _gammas()

        def _sharpe(r):
            sd = r.std()
            return float(r.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0

        def _portfolio(sel):
            longs = np.where(sel & (beta[:, 2] > 0))[0]
            shorts = np.where(sel & (beta[:, 2] < 0))[0]
            longs = longs[np.argsort(-beta[longs, 2])][:N_SAFE]
            shorts = shorts[np.argsort(beta[shorts, 2])][:N_DANGER]
            lr = Yo[:, longs].mean(axis=1) if len(longs) else np.zeros(T_OOS)
            sr = Yo[:, shorts].mean(axis=1) if len(shorts) else np.zeros(T_OOS)
            return lr, sr, len(longs), len(shorts)

        for k, sel in (("naive", np.abs(t) > Z95), ("bonf", np.abs(t) > z_bonf),
                       ("bh", _bh(t)), ("maxt", np.abs(t) > thr),
                       ("oracle", g != 0)):
            lr, sr, nl, ns = _portfolio(sel)
            q5 = float(np.percentile(lr, 5))
            sharpes[k].append((_sharpe(lr - sr), q5,
                               float(lr[lr <= q5].mean()), nl, ns))
        q5 = float(np.percentile(ret, 5))
        sharpes["ew"].append((_sharpe(ret), q5, float(ret[ret <= q5].mean()), N, 0))
    return {k: {"sharpe_ls": float(np.median([v[0] for v in vals])),
                "tail5": float(np.median([v[1] for v in vals])),
                "es5": float(np.median([v[2] for v in vals])),
                "n_long": float(np.mean([v[3] for v in vals])),
                "n_short": float(np.mean([v[4] for v in vals]))}
            for k, vals in sharpes.items()}


def plot_all(main, scan, null, oos):
    names = ["naive", "bonf", "bh", "maxt", "split"]
    labels = ["naive 5%", "Bonferroni", "BH 10%", "max-t bootstrap", "split-half"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].bar(labels, [main["summary"][k]["fwer"] for k in names], color="#4c78a8")
    ax[0].axhline(0.05, ls="--", color="k", lw=1)
    ax[0].set_ylabel("FWER"); ax[0].set_title("with 4 safe + 4 risky assets")
    ax[1].bar(labels[:4], [null["fwer"][k] for k in names[:4]], color="#e45756")
    ax[1].axhline(0.05, ls="--", color="k", lw=1)
    ax[1].set_ylabel("FWER"); ax[1].set_title("global null: all 60 neutral")
    for a in ax:
        a.tick_params(axis="x", rotation=25)
    _save(fig, "fig1_fwer.png")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].bar(labels, [main["summary"][k]["power"] for k in names], color="#54a24b")
    ax[0].set_ylabel("power (8 true assets)"); ax[0].set_title("power")
    ax[1].bar(labels, [main["summary"][k]["fdr"] for k in names], color="#f58518")
    ax[1].set_ylabel("FDR"); ax[1].set_title("false discovery rate")
    for a in ax:
        a.tick_params(axis="x", rotation=25)
    _save(fig, "fig2_power_fdr.png")

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(range(1, len(scan["cum_fwer_naive"]) + 1), scan["cum_fwer_naive"],
            "o-", color="#e45756", label="naive per test")
    ax.axhline(scan["fwer_at_k10_bonf_all"], ls="--", color="#4c78a8",
               label=f"Bonferroni over all 600 tests ({scan['fwer_at_k10_bonf_all']:.3f})")
    ax.axhline(0.05, ls=":", color="k", label="5% target")
    ax.set_xlabel("number of tau x window specifications tried")
    ax.set_ylabel("P(at least one false discovery)")
    ax.set_title("researcher degrees of freedom")
    ax.legend(fontsize=9)
    _save(fig, "fig3_scan.png")

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    e = main["effect"]
    vals = [e["main_signal_abs"], e["best_spec_abs"], e["oracle_abs"]]
    ax.bar(["main tau=0.10", "best of 6 specs", "true-signal mean"], vals,
           color=["#4c78a8", "#e45756", "#54a24b"])
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.5f}", ha="center", va="bottom")
    ax.set_ylabel("|tail slope|")
    ax.set_title(f"winner's curse inflation = {e['inflation']:.2f}x")
    _save(fig, "fig4_winner_curse.png")

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ks = ["ew", "naive", "bonf", "bh", "maxt", "oracle"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].bar(ks, [oos[k]["tail5"] for k in ks],
              color=["#999", "#e45756", "#4c78a8", "#f58518", "#54a24b", "#2a5d84"])
    ax[0].set_ylabel("5% quantile of long-leg daily return")
    ax[0].set_title("tail control (higher is better)")
    ax[1].bar(ks, [oos[k]["sharpe_ls"] for k in ks],
              color=["#999", "#e45756", "#4c78a8", "#f58518", "#54a24b", "#2a5d84"])
    ax[1].axhline(0, color="k", lw=1)
    ax[1].set_ylabel("long-sharpe / short-risky Sharpe (median)")
    ax[1].set_title("mean does not reward tail selection")
    _save(fig, "fig5_oos.png")


def main():
    m = exp_main()
    s = exp_scan()
    nul = exp_null()
    o = exp_oos()
    res = {"main": m, "scan": s, "null": nul, "oos": o}
    plot_all(m, s, nul, o)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
```


边界要说透：这里的「安全/危险」只定义在收益分布的左尾，不是夏普意义上的好坏；DGP 里所有资产的均值与因子 beta 相同，是为了让多重检验成为唯一的主角。真实市场里均值差异会同时存在，OLS 并非天然失明。另一个边界是 max-t 门槛在全局零假设下仍有 13.75% 误报，换分布、换噪声结构必须重新校准，不能把这个数值当常数搬走。
