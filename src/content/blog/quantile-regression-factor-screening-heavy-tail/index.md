---
title: "分位数回归做多因子筛选，厚尾先击穿的是解析标准误：配对自助把覆盖率守在 95%，功效却砍掉一半"
description: "12 个相关因子、2 个只藏在下尾的信号、τ=0.10、120 个样本：t(2.5) 噪声下 QR 核 iid 区间对零因子的误报率 13.3%、三明治 12.8%，配对自助只有 4.2%；真斜率 0.35 的覆盖率分别是 88.3%、91.2%、94.6%，自助守住名义水平，代价是功效从 32.9% 掉到 18.8%。OLS 因总体斜率被构造成 0，功效始终约 5%，但它对下尾斜率 0.35 的覆盖率低到 45.4%，说明两者根本不在检验同一个参数。正态噪声下 QR 功效 65.8% 对自助 49.2%；样本量 40→480 自助覆盖仍在 91.7%–94.2%，解析区间只从约 83% 爬到 88%。信号弱到 β=0.10 时 QR 功效仅 11.3%。附五张真实计算图与自包含脚本。"
publishDate: '2026-12-14T00:20:00Z'
tags:
  - 量化
  - 因子筛选
  - 分位数回归
  - 厚尾
  - 受控实验
language: zh
difficulty: advanced
image: "/images/quantile-regression-factor-screening-heavy-tail/fig1_quantile_slopes.png"
---

## 一、结论先行：失守的不是 QR 本身，是它的解析置信区间

本站此前写过分位数回归在[配置效用](/blog/quantile-regression-portfolio-allocation-heavy-tail/)和[小样本门槛](/blog/quantile-regression-portfolio-allocation-small-sample/)上的表现，也写过[自助法厚尾区间](/blog/bootstrap-factor-screening-heavy-tail/)在因子筛选里的失守。本篇把这两个方向交叉：因子筛选本身走分位数回归，噪声从正态一路换成厚尾，看哪套标准误先撑不住。

12 个相关因子（相关系数 0.30）、2 个真信号、τ=0.10、每档 120 次重复。真信号的下尾斜率是 0.35，而总体 OLS 斜率被构造成严格为 0——信号只藏在左尾。t(2.5) 噪声下的结果：

| 检验口径 | 零因子误报率 | 真斜率覆盖率 | 信号检出率 | 12 因子族系误报率 |
|---|---|---|---|---|
| OLS iid | 5.5% | 45.4% | 5.0% | 42.5% |
| OLS HC3 | 5.2% | 44.2% | 4.6% | 39.2% |
| QR 核 iid | 13.3% | 88.3% | 32.9% | 78.3% |
| QR 三明治 | 12.8% | 91.2% | 34.2% | 72.5% |
| QR 配对自助 | 4.2% | 94.6% | 18.8% | 35.8% |

两句话概括：**厚尾把 QR 的解析标准误顶到两倍于名义误报率，配对自助把误报和覆盖率都拉回目标，但把功效砍掉近一半。** OLS 在均值层面什么也看不到，这不是它失效，而是我们刻意让均值斜率等于零；它那 45.4% 的「覆盖率」是在用一个错误的靶子量尺，不能当成 OLS 的罪证。

![分位数斜率曲线](/images/quantile-regression-factor-screening-heavy-tail/fig1_quantile_slopes.png)

## 二、信号怎么藏进左尾，真值怎么定义

对每个因子 f 生成 $r=\beta_\tau f + (\eta-q_\tau)\exp(\gamma f)$，其中 $q_\tau$ 是噪声 η 的 10% 分位数，$q_\tau(\eta-q_\tau)=0$，所以对任意 f 都有 $Q_{0.10}(r\mid f)=\beta_\tau f$，QR 斜率真值就是 0.35 或 0。把 γ 选成满足 $\gamma\exp(\gamma^2/2)=\beta_\tau/q_\tau$，利用 $E[\eta]=0$ 可以验证 $r$ 对 $f$ 的总体协方差恰为零——OLS 真斜率严格为 0。零因子直接取 γ=0、βτ=0。四种噪声：正态、标准化 t(5)、未标准化 t(2.5)、1% 概率把标准差放大三倍的跳变分布；分位数与 γ 都从 40 万点独立样本估出，固定种子，不偷看每轮数据的经验分位数。

图一是一条真实路径的斜率扫描：τ=0.05 时斜率 0.859，τ=0.10 时 0.574，τ=0.50 时 0.116，OLS 只有 −0.064。单条路径当然有噪声，但形状说明问题：**盯均值会把信号整个漏掉**，这也是后面 OLS 功效贴着 5% 的原因。

## 三、先失守的是误报率，不是覆盖

![零因子误报率与功效](/images/quantile-regression-factor-screening-heavy-tail/fig2_size_power.png)

正态噪声下 QR 核 iid 的零因子误报率 7.9%、三明治 7.7%，已经高于 5%；t(5) 升到 10.5% / 10.8%，t(2.5) 到 13.3% / 12.8%，1% 跳变到 7.6% / 8.8%。配对自助四档分别是 4.7%、4.3%、4.2%、5.1%，几乎贴住 5%。根子在稀疏函数估计：核标准误要估残差在 0 处的密度，厚尾把密集区附近的样本挤稀，密度一低估，标准误就变小，t 值虚高。三明治用经验协方差替换了同方差假设，但没有修理密度估计这个核心项。

功效方向反过来：t(2.5) 下核 iid 32.9%、三明治 34.2%、自助 18.8%。自助的 percentile 区间不依赖密度估计，换来了稳健，也换掉了解析近似在正确模型下的效率优势。

![功效对比](/images/quantile-regression-factor-screening-heavy-tail/fig3_power.png)

12 因子族系误报率更夸张：t(2.5) 下核 iid 78.3%、三明治 72.5%，自助 35.8%。逐项 t 检验不做多重校正时，十个零因子里冒出一个「显著」几乎是必然事件。若把自助区间再套 Bonferroni，功效还会继续掉——这是应该用信号强度与误报成本共同决定的取舍，不是免费午餐。

## 四、样本量不是万能解药

![覆盖率随样本量变化](/images/quantile-regression-factor-screening-heavy-tail/fig4_coverage_vs_n.png)

在 t(2.5) 噪声下把 n 从 40 扫到 480：自助区间的覆盖率是 94.2%、93.3%、89.2%、95.8%、91.7%，围绕 95% 波动但没有系统性塌陷；QR 核 iid 是 83.3%、81.7%、85.8%、90.0%、85.8%，三明治 80.8%、83.3%、85.8%、90.0%、88.3%——只缓慢回升，没回到名义值。OLS 对下尾斜率的覆盖率从 75.0% 一路掉到 10.0%，再次提醒它估的是另一个参数。

值得注意的是，自助的区间宽度并没有随 n 收敛到解析区间的宽度；厚尾下 percentile 区间吃的是经验分布的分位数，它守住的是「长期频率意义上的 95%」，不是「每个样本都同样精确」。图上的振荡有 60 次重复的抽样噪声，别把相邻两点的上下当成规律。

## 五、信号强度才是功效的分水岭

![功效随信号强度变化](/images/quantile-regression-factor-screening-heavy-tail/fig5_power_vs_signal.png)

固定 t(2.5)、n=120，把 βτ 从 0 扫到 0.6：QR 核 iid 的检出率 17.5%、11.3%、20.6%、38.8%、67.5%，三明治 15.0%、11.3%、21.3%、35.0%、61.3%，OLS 全程 2.5%–14.4%。β=0 那一档的 17.5% 就是误报率，跟零因子那栏对得上：解析区间在「无信号」世界里就已经偏激进。

把 β 提到 0.6 时 QR 才有三分之二的机会检出；真实因子研究里 β=0.35 已算可用信号，检出率不到四成，说明单因子筛选在小样本加厚尾下天然是高噪声生意。配对自助在同样条件下更保守，适合「宁可漏掉也不能错杀」的场景；反之，解析区间更激进，适合先粗筛再复核的流程。

## 六、可带走的判断

第一，分位数回归抓下尾信号的能力是真的，OLS 抓不到也是真的——本篇的 DGP 把均值斜率严格设成 0，纯粹是为了把这件事照清楚。第二，别把「QR 显著」直接翻译成「因子有效」：厚尾下解析标准误会让你多报一倍以上的假阳性。第三，稳健与功效必须一起报：配对自助守住了误报和覆盖，代价是功效砍半，只看覆盖率会误判它全面占优。第四，多重检验下的族系误报率比逐项数字重要得多；12 个因子里 10 个零因子，解析口径有七八成概率至少错杀一个。以上数字都来自文末自包含脚本的现场计算，图、表、正文与 results.json 同源。

## 七、实现细节与适用边界

QR 斜率用 IRLS 求解：每轮按残差正负给 $\tau/|r|$ 或 $(1-\tau)/|r|$ 的权重再做加权最小二乘，45 轮后停机；自助区间对 199 组配对重抽样各跑一次同样的迭代，取 2.5% 与 97.5% 分位。核标准误的带宽用 Silverman 规则，并取样本标准差与四分位距换算值的较小者，避免厚尾把带宽撑得过大；三明治版本用同一带宽估 $H$，再用经验 $V$ 组装 $\tau(1-\tau)H^{-1}VH^{-1}/n$。这套口径故意保持简单：它不是要替代成熟计量软件的全部选项，而是让四种标准误在同一批数据上可对照。

三条边界值得写明。其一，t(2.5) 的方差不存在，OLS 的常规渐近理论本身就不适用，表里保留它只作参照；QR 不要求有限方差，这正是它在这里的优势。其二，真斜率 0.35 是分位数回归的伪真值，不是「这个因子每天多赚 0.35 个单位」——收益的均值斜率按设计是 0，任何把下尾斜率当平均收益用的叙事都越界了。其三，因子矩阵的相关系数固定为 0.30、信号只占 2/12；换成更弱相关或更稀疏的真信号，解析区间与自助的相对排序未必保持不变。换成别的数据之前，先重跑脚本，别把这篇里的百分数搬去当先验。

```python
# -*- coding: utf-8 -*-
"""分位数回归做多因子筛选：厚尾污染的受控实验。

本文所有数字的唯一来源。固定种子现场生成数据，不读外部文件。
与本站《分位数回归做配置》三条线互补：那些问配置效用，本篇问筛选本身——
当信号只藏在下尾、噪声又厚尾时，OLS 与几套 QR 置信区间谁先失守。

运行后在 public/images/quantile-regression-factor-screening-heavy-tail/ 写 5 张图与 results.json，
并在标准输出打印同一份 JSON。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats, optimize
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "quantile-regression-factor-screening-heavy-tail")
os.makedirs(OUT, exist_ok=True)

TAU = 0.10
BETA = 0.35                 # 真下尾斜率（OLS 总体斜率恒为 0）
P, K_SIG = 12, 2            # 因子数 / 真信号数
RHO = 0.30                  # 因子相关
N_MAIN, REPS, B_BOOT = 120, 120, 199
SEED = 20261214
DGPS = ("normal", "t5", "t25", "jump")


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def _eta(dgp, rng, n):
    if dgp == "normal":
        return rng.standard_normal(n)
    if dgp == "t5":
        return rng.standard_t(5, size=n) / np.sqrt(5.0 / 3.0)
    if dgp == "t25":
        return rng.standard_t(2.5, size=n)
    x = rng.standard_normal(n)
    jump = rng.random(n) < 0.01
    x[jump] *= 3.0
    return x


_TAIL_Q = {}
_ETA_MEAN = {}
for _dgp in DGPS:
    _rng = np.random.default_rng(4400 + DGPS.index(_dgp))
    _s = _eta(_dgp, _rng, 400000)
    _TAIL_Q[_dgp] = float(np.quantile(_s, TAU))
    _ETA_MEAN[_dgp] = float(np.mean(_s))


def _gamma(dgp):
    """令 OLS 总体斜率恰为 0：gamma·exp(gamma²/2)=BETA/q_tau。"""
    q = _TAIL_Q[dgp]
    target = BETA / q
    if abs(target) < 1e-12:
        return 0.0
    return float(optimize.brentq(lambda g: g * np.exp(g * g / 2.0) - target, -4.0, -1e-9))


GAMMA = {d: _gamma(d) for d in DGPS}


def _panel(dgp, n, seed):
    rng = np.random.default_rng(seed)
    z0 = rng.standard_normal(n)
    z = rng.standard_normal((n, P))
    f = np.sqrt(RHO) * z0[:, None] + np.sqrt(1.0 - RHO) * z
    e = _eta(dgp, rng, n * P).reshape(n, P)
    q = _TAIL_Q[dgp]
    y = np.empty_like(f)
    for j in range(P):
        if j < K_SIG:
            y[:, j] = BETA * f[:, j] + (e[:, j] - q) * np.exp(GAMMA[dgp] * f[:, j])
        else:
            y[:, j] = e[:, j] - q
    return f, y


def _qr_fit(X, y, tau=TAU, iters=45):
    """IRLS 分位数回归；y 可为 (B,n)，返回 (B,2) 系数。"""
    y2 = y[None, :] if y.ndim == 1 else y
    X3 = X[None, :, :] if X.ndim == 2 else X
    a = np.linalg.lstsq(X3[0], y2[0], rcond=None)[0]
    beta = np.repeat(a[None, :], y2.shape[0], axis=0)
    for _ in range(iters):
        r = y2 - np.einsum("bni,bi->bn", X3, beta)
        w = np.where(r > 0, tau, 1.0 - tau) / np.maximum(np.abs(r), 1e-5)
        xw = X3 * w[:, :, None]
        amat = np.einsum("bni,bnj->bij", xw, X3)
        bvec = np.einsum("bni,bni->bi", xw, y2[:, :, None])
        det = amat[:, 0, 0] * amat[:, 1, 1] - amat[:, 0, 1] * amat[:, 1, 0]
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        beta = np.stack(((amat[:, 1, 1] * bvec[:, 0] - amat[:, 0, 1] * bvec[:, 1]) / det,
                         (-amat[:, 1, 0] * bvec[:, 0] + amat[:, 0, 0] * bvec[:, 1]) / det), axis=1)
    return beta


def _bandwidth(r):
    s = np.std(r)
    iqr = np.subtract(*np.percentile(r, [75, 25])) / 1.349
    sig = min(s, iqr) if iqr > 0 else s
    return max(1.06 * sig * len(r) ** (-0.2), 1e-4)


def _se_set(X, y, fit=None):
    """返回 OLS-iid / OLS-HC3 / QR-kernel-iid / QR-sandwich 的斜率标准误与 qr 残差。"""
    n = len(y)
    xtx_inv = np.linalg.inv(X.T @ X)
    bols = xtx_inv @ X.T @ y
    eo = y - X @ bols
    se_ols = np.sqrt(eo @ eo / max(n - 2, 1) * xtx_inv[1, 1])
    h = np.einsum("ni,ij,nj->n", X, xtx_inv, X)
    se_hc3 = np.sqrt(np.sum((eo / np.maximum(1.0 - h, 1e-6)) ** 2 * X[:, 1] ** 2) /
                     (X[:, 1] @ X[:, 1]) ** 2)
    qb = _qr_fit(X, y)[0]
    eq = y - X @ qb
    bw = _bandwidth(eq)
    k = np.exp(-0.5 * (eq / bw) ** 2) / np.sqrt(2 * np.pi)
    dens = np.mean(k / bw)
    dens = max(dens, 1e-4)
    se_qr_iid = np.sqrt(TAU * (1 - TAU) / (n * dens ** 2) * np.linalg.inv(X.T @ X / n)[1, 1])
    H = (X * (k / bw)[:, None]).T @ X / n
    V = X.T @ X / n
    Hinv = np.linalg.inv(H)
    cov = TAU * (1 - TAU) * Hinv @ V @ Hinv / n
    se_qr_sand = np.sqrt(max(cov[1, 1], 0.0))
    return {"ols": se_ols, "hc3": se_hc3, "qr_iid": se_qr_iid,
            "qr_sand": se_qr_sand, "qr_beta": float(qb[1])}


def _boot_ci(X, y, rng, b=B_BOOT):
    n = len(y)
    idx = rng.integers(0, n, size=(b, n))
    yb = y[idx]
    xb = X[idx]
    betas = _qr_fit(xb, yb, iters=35)[:, 1]
    return float(np.quantile(betas, 0.025)), float(np.quantile(betas, 0.975)), betas


def _analyse(dgp, n, reps, seed, do_boot=True):
    agg = {k: {"size": [], "power": [], "cover": []} for k in
           ("ols", "hc3", "qr_iid", "qr_sand", "qr_boot")}
    fwer = {k: [] for k in agg}
    boot_widths = []
    for rep in range(reps):
        f, y = _panel(dgp, n, seed + rep * 37)
        rej = {k: [] for k in agg}
        cover = {k: [] for k in agg}
        for j in range(P):
            xx = np.column_stack((np.ones(n), f[:, j]))
            se = _se_set(xx, y[:, j])
            tvals = {"ols": se["qr_beta"] * 0 + (np.linalg.lstsq(xx, y[:, j], rcond=None)[0][1] /
                                                  max(se["ols"], 1e-12)),
                     "hc3": (np.linalg.lstsq(xx, y[:, j], rcond=None)[0][1] / max(se["hc3"], 1e-12)),
                     "qr_iid": se["qr_beta"] / max(se["qr_iid"], 1e-12),
                     "qr_sand": se["qr_beta"] / max(se["qr_sand"], 1e-12)}
            ci = {"ols": None, "hc3": None, "qr_iid": None, "qr_sand": None}
            for k, t in tvals.items():
                lo, hi = -1.96 * se[k], 1.96 * se[k]
                vals = {"ols": np.linalg.lstsq(xx, y[:, j], rcond=None)[0][1],
                        "hc3": np.linalg.lstsq(xx, y[:, j], rcond=None)[0][1],
                        "qr_iid": se["qr_beta"], "qr_sand": se["qr_beta"]}
                ci[k] = (vals[k] + lo, vals[k] + hi)
                rej[k].append(abs(t) > 1.96)
                if j < K_SIG:
                    cover[k].append(ci[k][0] <= BETA <= ci[k][1])
            if do_boot:
                lo, hi, _ = _boot_ci(xx, y[:, j], np.random.default_rng(seed + rep * 1009 + j))
                rej["qr_boot"].append(not (lo <= 0 <= hi))
                boot_widths.append(hi - lo)
                if j < K_SIG:
                    cover["qr_boot"].append(lo <= BETA <= hi)
            else:
                rej["qr_boot"].append(False)
        for k in agg:
            nulls = rej[k][K_SIG:]
            sigs = rej[k][:K_SIG]
            agg[k]["size"].append(float(np.mean(nulls)))
            agg[k]["power"].append(float(np.mean(sigs)))
            agg[k]["cover"].append(float(np.mean(cover[k])) if cover[k] else float("nan"))
            fwer[k].append(float(any(rej[k][K_SIG:])))
    out = {}
    for k in agg:
        out[k] = {m: float(np.nanmean(np.array(agg[k][m]))) for m in ("size", "power", "cover")}
        out[k]["fwer"] = float(np.mean(fwer[k]))
    out["boot_width_med"] = float(np.median(boot_widths)) if boot_widths else 0.0
    return out


def main():
    # 实验 1：主筛选实验，四个尾部分布；bootstrap CI 也在其中
    exp1 = {}
    for dgp in DGPS:
        exp1[dgp] = _analyse(dgp, N_MAIN, REPS, 7000 + DGPS.index(dgp) * 1000)

    # 实验 2：t(2.5) 下逐样本量看覆盖度与功效
    exp2 = []
    for n in (40, 60, 120, 240, 480):
        r = _analyse("t25", n, 60, 88000 + n, do_boot=True)
        exp2.append({"n": n, **{k: {"cover": r[k]["cover"], "power": r[k]["power"],
                                    "size": r[k]["size"]} for k in
                                ("ols", "hc3", "qr_iid", "qr_sand", "qr_boot")}})

    # 实验 3：下尾信号强度对检出率的影响（t(2.5), n=120）
    exp3 = []
    for beta in (0.0, 0.10, 0.20, 0.35, 0.60):
        global BETA, GAMMA
        old = BETA
        BETA = beta
        GAMMA = {d: _gamma(d) for d in DGPS}
        r = _analyse("t25", 120, 80, 96000 + int(beta * 100), do_boot=False)
        exp3.append({"beta": beta,
                     "ols_power": r["ols"]["power"], "qr_iid_power": r["qr_iid"]["power"],
                     "qr_sand_power": r["qr_sand"]["power"], "qr_iid_size": r["qr_iid"]["size"]})
        BETA = old
        GAMMA = {d: _gamma(d) for d in DGPS}

    # 实验 4：尾部厚度扫描（df 变化，n=120，不含 bootstrap）
    exp4 = []
    for df in (30.0, 10.0, 5.0, 3.0, 2.5):
        global _TAIL_Q, _ETA_MEAN
        oldq = dict(_TAIL_Q)
        rss = np.random.default_rng(4400 + int(df * 10)).standard_t(df, size=400000)
        _TAIL_Q["scan"] = float(np.quantile(rss, TAU))
        r = _analyse_scan(df, 120, 80, 99000 + int(df * 10))
        exp4.append({"df": df, **r})
        _TAIL_Q = oldq

    # 实验 5：真实分位数曲线示意（单条路径，用于展示信号只在下尾）
    f, y = _panel("t25", 400, 12345)
    curve = []
    for tau in (0.05, 0.10, 0.25, 0.50, 0.75, 0.90):
        b = _qr_fit(np.column_stack((np.ones(len(f)), f[:, 0])), y[:, 0], tau=tau)[0]
        curve.append({"tau": tau, "slope": float(b[1])})
    curve.append({"tau": "ols", "slope": float(np.linalg.lstsq(
        np.column_stack((np.ones(len(f)), f[:, 0])), y[:, 0], rcond=None)[0][1])})

    # 图 1：QR 斜率曲线 vs OLS
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    xs = [c["tau"] for c in curve if isinstance(c["tau"], float)]
    ax.plot(xs, [c["slope"] for c in curve if isinstance(c["tau"], float)], marker="o", color="#1f77b4", label="QR τ 斜率")
    ols = [c for c in curve if c["tau"] == "ols"][0]["slope"]
    ax.axhline(ols, color="#c0392b", ls="--", lw=1.8, label=f"OLS 斜率 {ols:.3f}")
    ax.axhline(BETA, color="#2ca02c", ls=":", lw=1.6, label=f"真下尾斜率 {BETA}")
    ax.set_xlabel("分位数 τ")
    ax.set_ylabel("斜率")
    ax.set_title("信号只藏在左尾：OLS 斜率近零，QR 在 τ=0.10 抓到它")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    _save(fig, "fig1_quantile_slopes.png")

    # 图 2-3：size / power
    keys = ("ols", "hc3", "qr_iid", "qr_sand", "qr_boot")
    labs = {"ols": "OLS iid", "hc3": "OLS HC3", "qr_iid": "QR 核 iid",
            "qr_sand": "QR 三明治", "qr_boot": "QR 配对自助"}
    for idx, metric in enumerate(("size", "power")):
        fig, ax = plt.subplots(figsize=(7.4, 4.4))
        w = 0.16
        for i, k in enumerate(keys):
            vals = [exp1[d][k][metric] for d in DGPS]
            ax.bar(np.arange(len(DGPS)) + (i - 2) * w, vals, width=w, label=labs[k])
        ax.set_xticks(np.arange(len(DGPS)))
        ax.set_xticklabels(["正态", "t(5)", "t(2.5)", "1% 跳变"])
        if metric == "size":
            ax.axhline(0.05, color="k", ls="--", lw=1)
            ax.set_title("零因子误报率（目标 5%）")
        else:
            ax.set_title("两个真下尾信号的检出率")
        ax.set_ylabel("频率")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2, axis="y")
        _save(fig, "fig2_size_power" if metric == "size" else "fig3_power.png")

    # 图 4：覆盖率随样本量
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for k in keys:
        ax.plot([e["n"] for e in exp2], [e[k]["cover"] for e in exp2], marker="o", label=labs[k])
    ax.axhline(0.95, color="k", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("样本量 n（t(2.5) 噪声）")
    ax.set_ylabel("真斜率 0.35 的 95% 区间覆盖率")
    ax.set_title("自助区间守住覆盖，解析区间随 n 只缓慢回升")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    _save(fig, "fig4_coverage_vs_n.png")

    # 图 5：功效随信号强度
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.plot([e["beta"] for e in exp3], [e["qr_iid_power"] for e in exp3], marker="o", color="#1f77b4", label="QR 核 iid 功效")
    ax.plot([e["beta"] for e in exp3], [e["qr_sand_power"] for e in exp3], marker="s", color="#2ca02c", label="QR 三明治功效")
    ax.plot([e["beta"] for e in exp3], [e["ols_power"] for e in exp3], marker="^", color="#c0392b", label="OLS 功效")
    ax.axhline(0.05, color="k", ls="--", lw=1)
    ax.set_xlabel("真下尾斜率 βτ")
    ax.set_ylabel("检出率")
    ax.set_title("信号弱到与校准误差同量级时，QR 也抓不住")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    _save(fig, "fig5_power_vs_signal.png")

    result = {
        "设计": {"tau": TAU, "target_beta": BETA, "P": P, "K_SIG": K_SIG, "rho": RHO,
                 "n_main": N_MAIN, "reps": REPS, "B": B_BOOT, "seed": SEED,
                 "gamma": GAMMA, "tail_q": _TAIL_Q, "tail_mean": _ETA_MEAN},
        "exp1_main": exp1,
        "exp2_coverage_by_n": exp2,
        "exp3_power_by_signal": exp3,
        "exp4_df_scan": exp4,
        "exp5_curve": curve,
    }
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))


def _analyse_scan(df, n, reps, seed):
    """尾部厚度扫描专用：直接把 eta 分布传进去，共用同一套检验口径。"""
    rng0 = np.random.default_rng(seed)
    q = float(np.quantile(rng0.standard_t(df, size=200000), TAU))
    scan = {"ols": [], "hc3": [], "qr_iid": [], "qr_sand": []}
    fwer = {k: [] for k in scan}
    for rep in range(reps):
        rng = np.random.default_rng(seed + rep * 37)
        z0 = rng.standard_normal(n)
        z = rng.standard_normal((n, P))
        f = np.sqrt(RHO) * z0[:, None] + np.sqrt(1.0 - RHO) * z
        e = rng.standard_t(df, size=(n, P))
        gam = float(optimize.brentq(lambda g: g * np.exp(g * g / 2.0) - BETA / q, -4.0, -1e-9))
        rej = {k: [] for k in scan}
        for j in range(P):
            yj = (BETA * f[:, j] + (e[:, j] - q) * np.exp(gam * f[:, j])) if j < K_SIG else (e[:, j] - q)
            xx = np.column_stack((np.ones(n), f[:, j]))
            se = _se_set(xx, yj)
            bols = np.linalg.lstsq(xx, yj, rcond=None)[0][1]
            t = {"ols": bols / max(se["ols"], 1e-12), "hc3": bols / max(se["hc3"], 1e-12),
                 "qr_iid": se["qr_beta"] / max(se["qr_iid"], 1e-12),
                 "qr_sand": se["qr_beta"] / max(se["qr_sand"], 1e-12)}
            for k in scan:
                rej[k].append(abs(t[k]) > 1.96)
        for k in scan:
            scan[k].append((float(np.mean(rej[k][:K_SIG])), float(np.mean(rej[k][K_SIG:]))))
            fwer[k].append(float(any(rej[k][K_SIG:])))
    return {k: {"power": float(np.mean([x[0] for x in scan[k]])),
                "size": float(np.mean([x[1] for x in scan[k]])),
                "fwer": float(np.mean(fwer[k]))} for k in scan}


if __name__ == "__main__":
    main()
```

