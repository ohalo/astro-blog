---
title: "Bootstrap 配对交易，共同随机数下才看得出方法差别：区间宽度配对降方差 52%，覆盖事件只降 29%"
description: "同一批价差路径、同一张重抽索引表上比较朴素 OLS、HAC、逐对自助与移动块自助。区间宽度的配对相关系数 0.893，配对标准误降 52%；是否覆盖的二值事件相关只有 0.511，标准误仅降 29%。净夏普差的标准误降 79 倍，但两点估计只差 0.028——统计精度不等于经济价值。五张真实计算图与自包含脚本。"
publishDate: '2026-12-15T01:10:00Z'
tags:
  - 量化
  - 配对交易
  - Bootstrap
  - 共同随机数
  - 受控实验
language: zh
difficulty: advanced
image: "/images/bootstrap-pairs-trading-common-rng/fig1_coverage.png"
---

## 一、结论先行

本站写过[用 bootstrap 做配对交易的小样本门槛](/blog/bootstrap-pairs-trading-small-sample/)，也写过[厚尾与序列相关怎样击穿 beta 置信区间](/blog/bootstrap-pairs-trading-heavy-tail/)。这两篇回答的是「用哪个区间、门槛设在哪」。本篇换一个问题：**当几种 bootstrap 方案摆在同一批路径上，我们凭什么相信它们之间的差别是真的，而不是抽样噪声？**

答案是共同随机数（common random numbers, CRN）：让所有方法吃同一份原始路径、同一张均匀随机数表导出的重抽索引。这样方法间的差就是配对差，方差里被路径本身的波动主导的部分会被减掉。实验中有三个层次，结论并不一致：

| 比较对象 | 配对相关系数 | 配对标准误 / 非配对标准误 | 方差降低 |
|---|---|---|---|
| 区间宽度（连续量） | 0.893 | 0.481 | 76.9% |
| 是否覆盖（二值事件） | 0.511 | 0.711 | 49.4% |
| 净夏普差（交易层） | 0.9998 | 0.0127 | 99.98% |

共同随机数对连续量极其有效，对二值事件只能算帮忙。更要紧的是第三行：夏普差的标准误被压低 79 倍，两点估计却只有 −0.028。**把方法差异量得极准，和这个差异值得改变决策，完全是两件事。**

![真协整与伪关系下的区间覆盖率](/images/bootstrap-pairs-trading-common-rng/fig1_coverage.png)

## 二、四种区间，同一批路径

设定是干净的：300 条路径，$x_t$ 是波动率 0.015 的随机游走，价差残差 $u_t$ 是 $\phi=0.7$ 的 AR(1)，新息取自由度 4 的 t 分布并标准化，真 beta 为 1.5。训练窗 120 天，另取 120 天做持仓期。四种 95% 区间分别是朴素 OLS t、Newey-West（Bartlett 核固定 6 阶）、逐对重抽 199 次、移动块重抽（块长 8）199 次。

关键在于重抽索引的构造：先从固定种子生成一张 $(199,120)$ 的均匀随机数表 $U$，逐对法用 $\lfloor U T\rfloor$ 取行索引，块法用 $U$ 的前若干列生成块起点。**两种 bootstrap 共享 $U$，而不是各抽各的。** 这样宽度之差只反映「块结构」这一件事，不混入随机数流的差异。

真协整下覆盖率：OLS 0.593、HAC 0.823、逐对自助 0.560、块自助 0.830。HAC 标准误相对朴素 OLS 的中位比值是 1.739（10–90 分位 1.396–2.067），和厚尾无关，纯粹是 AR(1) 残差被当成独立样本重复计数。逐对自助把相邻行打散，覆盖比 OLS 还差；块自助把 8 天一段整块重抽，保住了残差记忆，覆盖率才回到 0.83。

但块自助的代价写在伪关系那一栏：当 $y$ 与 $x$ 本来就是两条独立随机游走（真 beta 为 0），块自助有 56% 的路径不肯拒绝 beta=0，OLS 只有 13.7%。**块长换来的覆盖，是靠把区间吹宽的**：块自助宽度中位数 0.304，逐对自助只有 0.157，OLS 更是只有 0.086。覆盖率不是越高越好，得看它是在真值附近覆盖，还是在辽阔的区间里顺便把零也罩住。

## 三、宽度配对为什么有效

画逐对法与块法的宽度散点，相关系数 0.893——同一条路径上，区间宽的那条在两种方法里通常都宽，路径层面的共同波动被配对差分抵消。结果：配对差的标准误 0.00441，非配对（两组独立路径）标准误 0.00917，比值 0.481，即**方差降低 76.9%**。

![宽度配对散点与差值分布](/images/bootstrap-pairs-trading-common-rng/fig2_width_paired.png)

这个数字有个实用推论：如果你要比较两种 bootstrap 的宽度差，用 100 条共同路径的精度，大致相当于用 360 条各跑各的路径。蒙特卡洛预算该花在路径数还是花在对齐设计上，答案是先对齐。

## 四、覆盖事件没那么听话

同样的配对思路用在「区间是否罩住真值」上，效果就弱得多。配对相关 0.511，配对标准误 0.0257，对非配对的 0.0361，比值 0.711——只降了 29%。四格表说明了原因：两种区间同时覆盖的比例 0.56，逐对覆盖而块法不覆盖的是 **0**，反过来块法覆盖而逐对不覆盖的却有 0.27，都不覆盖 0.17。

![覆盖事件的配对错位](/images/bootstrap-pairs-trading-common-rng/fig3_coverage_paired.png)

因为逐对法的区间被裹在块法的区间里，覆盖事件是嵌套而非对齐的。共同路径让「这条路径难估」这件事被消掉，却消不掉「同一个覆盖判定在不同方法间翻转」这件事。二值指标只有两种取值，方法间的错位无法靠连续量那种共同波动抵消。**CRN 的收益取决于结局变量有多连续：越连续，配对越值钱；越像抛硬币，配对越接近白忙。**

## 五、交易层：精度极高，差异极小

把方法差别推到净夏普上，需要先定义什么是「方法差别」。这里不让 bootstrap 区间中点去当 beta 点估计——那会把区间抖动混进方向判断。做法是两条对照共用 OLS 点估计和真实价差方向，只用各自区间宽度做仓位缩放（目标宽度 0.30，缩放在 0.5 到 2 倍之间），成本按换手扣固定量。这样夏普差只来自区间宽度，是纯粹的方法效应。

300 条路径上，逐对法中位夏普 3.074，块法 3.037，配对差 −0.028。配对相关 0.9998，配对标准误 0.00137，非配对标准误 0.108——**降幅 79 倍，方差降低 99.98%**。

![净夏普的配对比较](/images/bootstrap-pairs-trading-common-rng/fig4_sharpe_paired.png)

这是本篇最想留下的分寸感：统计上我们几乎能确定块法在仓位含义上略输逐对法（差值是标准误的 20 倍），但经济上那点差距在年化夏普里只有百分之三不到。相反，区间覆盖率的 0.56 对 0.83 是实打实的方法差异。做方法比较时，先问「差多少」，再问「量得准不准」——顺序反了就会拿高精度去包装小结论。

## 六、换个残差持续度还成立吗

把 $\phi$ 从 0 扫到 0.9（每档 120 条路径，只做覆盖率与相关性诊断），逐对自助覆盖从 0.958 一路掉到 0.350，块自助从 0.917 降到 0.700，HAC 从 0.958 降到 0.600。宽度配对相关始终稳在 0.872–0.902，覆盖配对相关则在 0.441–0.692 之间晃，夏普配对相关始终高于 0.92。

![配对标准误比值的横向对照](/images/bootstrap-pairs-trading-common-rng/fig5_se_ratio.png)

也就是说，CRN 对连续量的优势不是某个 $\phi$ 下的偶然；它来自共享路径这个设计本身。而覆盖事件的相关系数随 $\phi$ 起伏，说明二值结局的对齐程度还要看方法本身有多容易翻脸。残差越持久，块法越占优，两家覆盖集合的错位也越有结构性——此时配对虽然仍有效，但两种方法的结论本来就不该被当成「同一个量的两种测法」。

## 七、复现与本方法的边界

下面的代码从固定种子生成全部路径与索引，重跑后写出同一目录的 5 张图和 results.json。想验证共同随机数的贡献，把 `_indices(U, "block")` 里的 $U$ 换成另一张独立表，就会看到宽度差的标准误回到非配对水平。

```python
# -*- coding: utf-8 -*-
"""Bootstrap 配对交易：共同随机数受控实验。

本站另有两篇配对交易 bootstrap 文章：small-sample 篇用 beta 标准误做门槛，
heavy-tail 篇查厚尾与序列相关对置信区间的破坏。本篇不再重复那两个问题，
只问一件事：同一批价差路径上，四种 beta 区间做法（朴素 OLS、HAC、
逐对重抽、移动块重抽）的差别，有多少能被共同随机数准确量出来？

所有路径、所有重抽索引都由固定种子现场生成，不读外部文件。
把「连续量（区间宽度、净夏普）」与「二值事件（是否覆盖）」放在同一张解剖台上：
预期共同随机数对前者的配对差方差压得很低，对后者帮助有限——
两个方法覆盖的是不同样本点，事件不对齐，配对消不掉这份错位。

运行后在 public/images/bootstrap-pairs-trading-common-rng/ 写 5 张图与 results.json，
并把同一份 JSON 打到标准输出。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "bootstrap-pairs-trading-common-rng")
os.makedirs(OUT, exist_ok=True)

N_PATH = 300
T_TRAIN = 120
T_TRADE = 120
B = 199
BLOCK = 8
BETA_TRUE = 1.5
SIG_X = 0.015
SIG_U = 0.020
PHI = 0.70
ENTRY, EXIT, STOP = 2.0, 0.5, 3.5
COST = 0.00002
SEED = 20261215
METHODS = ["ols", "hac", "iid_boot", "block_boot"]


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def _paths(seed, n, spurious=False):
    """生成 n 条共同路径：x 随机游走，y=beta*x+AR(1) 残差。"""
    rng = np.random.default_rng(seed)
    x = np.cumsum(SIG_X * rng.standard_normal((n, T_TRAIN + T_TRADE)), axis=1)
    z = rng.standard_t(4, size=(n, T_TRAIN + T_TRADE)) / np.sqrt(2.0)
    u = np.empty_like(z)
    u[:, 0] = SIG_U * z[:, 0] / np.sqrt(1 - PHI * PHI)
    for t in range(1, z.shape[1]):
        u[:, t] = PHI * u[:, t - 1] + SIG_U * z[:, t]
    y = BETA_TRUE * x + u if not spurious else np.cumsum(SIG_U * rng.standard_normal(x.shape), axis=1)
    return x, y


def _beta_se(x, y, resid=None):
    dx = x - x.mean()
    sxx = dx @ dx
    beta = (dx @ (y - y.mean())) / sxx
    if resid is None:
        resid = y - y.mean() - beta * dx
    se_ols = np.sqrt((resid @ resid) / (len(x) - 2) / sxx)
    # Newey-West Bartlett，固定 6 阶（不为每条路径单独选阶，避免调参污染）
    L = 6
    s = (resid * dx).astype(float)
    gamma0 = s @ s
    for lag in range(1, L + 1):
        w = 1 - lag / (L + 1)
        gamma0 += 2 * w * (s[lag:] @ s[:-lag])
    se_hac = np.sqrt(max(gamma0, 1e-18)) / sxx
    return beta, se_ols, se_hac, resid


def _indices(U, kind):
    """从同一张均匀随机数表 U 生成索引；共同随机数只在索引构造方式上分叉。"""
    if kind == "iid":
        return (U * T_TRAIN).astype(int)
    nblk = int(np.ceil(T_TRAIN / BLOCK))
    starts = (U[:, :nblk] * (T_TRAIN - BLOCK + 1)).astype(int)
    idx = starts[:, :, None] + np.arange(BLOCK)[None, None, :]
    return idx.reshape(U.shape[0], -1)[:, :T_TRAIN]


def _intervals(x, y, seed):
    """同一路径、同一张 U：四种区间。返回 (lo, hi, beta, se_ols, se_hac)。"""
    beta, se_ols, se_hac, resid = _beta_se(x, y)
    rng = np.random.default_rng(seed)
    U = rng.random((B, T_TRAIN))
    I_iid = _indices(U, "iid")
    I_blk = _indices(U, "block")
    dx = x - x.mean()
    dy = y - y.mean()
    sxx = dx @ dx
    # 逐对重抽：x/y 同行抽取，beta_b = sum(dx_b*dy_b)/sum(dx_b^2)
    xb, yb = x[I_iid], y[I_iid]
    dxb = xb - xb.mean(axis=1, keepdims=True)
    dyb = yb - yb.mean(axis=1, keepdims=True)
    b_iid = np.sum(dxb * dyb, axis=1) / np.sum(dxb * dxb, axis=1)
    # 残差重抽：y* = yhat + resid[同一索引]，用于块法（保留残差局部相关）
    xb2, rb = x[I_blk], resid[I_blk]
    dxb2 = xb2 - xb2.mean(axis=1, keepdims=True)
    rb_c = rb - rb.mean(axis=1, keepdims=True)
    b_blk = beta + np.sum(dxb2 * rb_c, axis=1) / np.sum(dxb2 * dxb2, axis=1)
    out = {}
    out["ols"] = (beta - 1.96 * se_ols, beta + 1.96 * se_ols)
    out["hac"] = (beta - 1.96 * se_hac, beta + 1.96 * se_hac)
    out["iid_boot"] = tuple(np.percentile(b_iid, [2.5, 97.5]))
    out["block_boot"] = tuple(np.percentile(b_blk, [2.5, 97.5]))
    return out, beta, se_ols, se_hac


def _trade_pnl(spread, scale=1.0):
    """按已构造的价差交易；z 高做空价差（pos=-1），回归时 pos*Δs 为正。
    scale 是仓位缩放：由beta区间宽度决定，两条对照路径共用 beta 点估计。"""
    s = spread
    mu, sd = s[:T_TRAIN].mean(), s[:T_TRAIN].std()
    if sd <= 0:
        return np.zeros(T_TRADE)
    z = (s[T_TRAIN:] - mu) / sd
    pos = 0
    blocked = False  # 止损后先回到场内才重新布防，避免止损次日立刻再进场
    pnl = np.zeros(T_TRADE)
    prev = s[T_TRAIN - 1]
    for t in range(T_TRADE):
        # 用 t-1 时刻的信号决定 t 期持仓，收益取 t-1 到 t 的价差变化（无前视）
        zt = (s[T_TRAIN - 1 + t] - mu) / sd
        old = pos
        if pos == 0 and abs(zt) < ENTRY:
            blocked = False
        if pos == 0 and not blocked and abs(zt) > ENTRY:
            pos = -1 if zt > 0 else 1
        elif pos != 0 and (abs(zt) < EXIT or abs(zt) > STOP):
            pos = 0
            if abs(zt) > STOP:
                blocked = True
        cur = s[T_TRAIN + t]
        pnl[t] = scale * pos * (cur - prev) - COST * abs(pos - old) / sd
        prev = cur
    return pnl


def _sharpe(pnl):
    sd = pnl.std()
    return float(pnl.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0


def exp_main():
    x1, y1 = _paths(SEED, N_PATH)
    x2, y2 = _paths(SEED + 10007, N_PATH)          # 独立对照组
    xs, ys = _paths(SEED + 20011, N_PATH, spurious=True)  # 伪协整参照
    rng = np.random.default_rng(SEED + 30001)
    seeds = rng.integers(1, 2**31, size=N_PATH)

    store = {m: {"lo": [], "hi": [], "cov": [], "beta": []} for m in METHODS}
    se_ratio = []
    for i in range(N_PATH):
        ints, beta, se_o, se_h = _intervals(x1[i], y1[i], int(seeds[i]))
        for m in METHODS:
            lo, hi = ints[m]
            store[m]["lo"].append(lo)
            store[m]["hi"].append(hi)
            store[m]["cov"].append(1.0 if lo <= BETA_TRUE <= hi else 0.0)
            store[m]["beta"].append(beta)
        se_ratio.append(se_h / se_o)

    spurious_cov = {m: [] for m in METHODS}
    for i in range(N_PATH):
        ints, *_ = _intervals(xs[i], ys[i], int(seeds[i]))
        for m in METHODS:
            lo, hi = ints[m]
            spurious_cov[m].append(1.0 if 0.0 <= hi and 0.0 >= lo else 0.0)

    # 宽度差：共同索引 vs 换一组索引（同路径、不同 U）
    widths_iid, widths_blk_same, widths_blk_diff = [], [], []
    for i in range(N_PATH):
        ints, *_ = _intervals(x1[i], y1[i], int(seeds[i]))
        widths_iid.append(ints["iid_boot"][1] - ints["iid_boot"][0])
        widths_blk_same.append(ints["block_boot"][1] - ints["block_boot"][0])
        _, *_ = _intervals(x1[i], y1[i], int(seeds[i]) + 777)
        # 只重算块区间，U 换一张：利用同一函数取第 4 个区间
        ints2, *_ = _intervals(x1[i], y1[i], int(seeds[i]) + 777)
        widths_blk_diff.append(ints2["block_boot"][1] - ints2["block_boot"][0])

    widths_iid = np.array(widths_iid)
    widths_blk_same = np.array(widths_blk_same)
    widths_blk_diff = np.array(widths_blk_diff)
    d_same = widths_blk_same - widths_iid
    d_diff_idx = widths_blk_diff - widths_iid

    # 覆盖差：共同路径 vs 独立路径（二值事件对齐率低）
    cov_iid = np.array(store["iid_boot"]["cov"])
    cov_blk = np.array(store["block_boot"]["cov"])
    cov_iid2, cov_blk2 = [], []
    for i in range(N_PATH):
        ints, *_ = _intervals(x2[i], y2[i], int(seeds[i]))
        lo1, hi1 = ints["iid_boot"]
        lo2, hi2 = ints["block_boot"]
        cov_iid2.append(1.0 if lo1 <= BETA_TRUE <= hi1 else 0.0)
        cov_blk2.append(1.0 if lo2 <= BETA_TRUE <= hi2 else 0.0)
    cov_iid2, cov_blk2 = np.array(cov_iid2), np.array(cov_blk2)

    # 交易：共同路径上比较两种 beta 口径的净夏普
    sh = {m: [] for m in ["iid_boot", "block_boot"]}
    sh2 = {m: [] for m in ["iid_boot", "block_boot"]}
    for i in range(N_PATH):
        ints, beta_o, _, _ = _intervals(x1[i], y1[i], int(seeds[i]))
        for m in ("iid_boot", "block_boot"):
            width = ints[m][1] - ints[m][0]
            scale = float(np.clip(0.30 / width, 0.5, 2.0))
            sh[m].append(_sharpe(_trade_pnl(y1[i] - BETA_TRUE * x1[i], scale)))
        ints_b, beta_b, _, _ = _intervals(x2[i], y2[i], int(seeds[i]))
        for m in ("iid_boot", "block_boot"):
            width = ints_b[m][1] - ints_b[m][0]
            scale = float(np.clip(0.30 / width, 0.5, 2.0))
            sh2[m].append(_sharpe(_trade_pnl(y2[i] - BETA_TRUE * x2[i], scale)))
    sh_iid, sh_blk = np.array(sh["iid_boot"]), np.array(sh["block_boot"])
    sh_iid2, sh_blk2 = np.array(sh2["iid_boot"]), np.array(sh2["block_boot"])

    def _paired(a1, b1, a2, b2):
        """返回 (共同配对SE, 独立两组SE, 相关系数, 方差降低比例)。"""
        d = b1 - a1
        d2 = b2 - a2
        se_p = d.std(ddof=1) / np.sqrt(len(d))
        se_u = np.sqrt(a1.var(ddof=1) / len(a1) + b2.var(ddof=1) / len(b2))
        corr = float(np.corrcoef(a1, b1)[0, 1])
        var_drop = 1 - d.var(ddof=1) / (a1.var(ddof=1) + b2.var(ddof=1))
        return {
            "paired_se": float(se_p),
            "unpaired_se": float(se_u),
            "se_ratio": float(se_p / se_u),
            "corr": corr,
            "diff_mean": float(d.mean()),
            "var_drop": float(var_drop),
        }

    res = {
        "config": {"n_paths": N_PATH, "t_train": T_TRAIN, "t_trade": T_TRADE,
                   "B": B, "block": BLOCK, "beta_true": BETA_TRUE, "df_t": 4,
                   "seed": SEED},
        "coverage": {m: float(np.mean(store[m]["cov"])) for m in METHODS},
        "spurious_coverage": {m: float(np.mean(spurious_cov[m])) for m in METHODS},
        "median_width": {m: float(np.median(np.array(store[m]["hi"]) - np.array(store[m]["lo"]))) for m in METHODS},
        "se_hac_over_ols": {"median": float(np.median(se_ratio)),
                            "q10": float(np.percentile(se_ratio, 10)),
                            "q90": float(np.percentile(se_ratio, 90))},
        "width_paired_same_index": _paired(widths_iid, widths_blk_same, widths_iid, widths_blk_diff),
        "coverage_paired_same_path": _paired(cov_iid, cov_blk, cov_iid2, cov_blk2),
        "sharpe": {"iid": float(np.median(sh_iid)), "block": float(np.median(sh_blk)),
                   "iid_indep": float(np.median(sh_iid2)), "block_indep": float(np.median(sh_blk2))},
        "sharpe_paired_same_path": _paired(sh_iid, sh_blk, sh_iid2, sh_blk2),
        "coverage_agreement": {
            "both": float(np.mean((cov_iid == 1) & (cov_blk == 1))),
            "only_iid": float(np.mean((cov_iid == 1) & (cov_blk == 0))),
            "only_block": float(np.mean((cov_iid == 0) & (cov_blk == 1))),
            "neither": float(np.mean((cov_iid == 0) & (cov_blk == 0))),
        },
        "series": {
            "width_iid": widths_iid.tolist(),
            "width_block_same": widths_blk_same.tolist(),
            "cover_iid": cov_iid.tolist(),
            "cover_block": cov_blk.tolist(),
            "sharpe_iid": sh_iid.tolist(),
            "sharpe_block": sh_blk.tolist(),
        },
    }
    return res


def exp_sensitivity():
    """在不同残差持续度 phi 上重复覆盖率比较，验证 CRN 结论不是单设定巧合。"""
    out = []
    global N_PATH, PHI
    N_PATH_SAVE = N_PATH
    N_PATH = 120
    for phi in (0.0, 0.4, 0.7, 0.9):
        PHI = phi
        r = exp_main()
        out.append({
            "phi": phi,
            "cov_iid": r["coverage"]["iid_boot"],
            "cov_block": r["coverage"]["block_boot"],
            "cov_hac": r["coverage"]["hac"],
            "width_corr": r["width_paired_same_index"]["corr"],
            "cover_corr": r["coverage_paired_same_path"]["corr"],
            "sharpe_corr": r["sharpe_paired_same_path"]["corr"],
        })
    PHI = 0.70
    N_PATH = N_PATH_SAVE
    return out


def plot_all(res, sens):
    methods = METHODS
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(methods))
    ax[0].bar(x, [res["coverage"][m] for m in methods], color=["#999", "#4c78a8", "#f58518", "#54a24b"])
    ax[0].axhline(0.95, ls="--", color="k", lw=1)
    ax[0].set_xticks(x); ax[0].set_xticklabels(methods)
    ax[0].set_ylim(0, 1.05); ax[0].set_title("true cointegration: 95% CI coverage")
    ax[0].set_ylabel("coverage")
    ax[1].bar(x, [res["spurious_coverage"][m] for m in methods], color=["#999", "#4c78a8", "#f58518", "#54a24b"])
    ax[1].axhline(0.05, ls="--", color="k", lw=1)
    ax[1].set_xticks(x); ax[1].set_xticklabels(methods)
    ax[1].set_ylim(0, 1.05); ax[1].set_title("spurious relation: false coverage of beta=0")
    _save(fig, "fig1_coverage.png")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].scatter(res["series"]["width_iid"], res["series"]["width_block_same"], s=12, alpha=0.45)
    lim = [min(res["series"]["width_iid"] + res["series"]["width_block_same"]),
           max(res["series"]["width_iid"] + res["series"]["width_block_same"])]
    ax[0].plot(lim, lim, "--", color="k", lw=1)
    ax[0].set_xlabel("iid bootstrap width"); ax[0].set_ylabel("block bootstrap width (same U)")
    ax[0].set_title(f"width paired corr = {res['width_paired_same_index']['corr']:.3f}")
    d = np.array(res["series"]["width_block_same"]) - np.array(res["series"]["width_iid"])
    ax[1].hist(d, bins=30, color="#54a24b", alpha=0.8)
    ax[1].axvline(0, color="k", lw=1)
    ax[1].set_xlabel("block - iid width"); ax[1].set_title("paired width difference")
    _save(fig, "fig2_width_paired.png")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    a = np.array(res["series"]["cover_iid"]); b = np.array(res["series"]["cover_block"])
    ax[0].scatter(a + np.random.default_rng(7).uniform(-0.03, 0.03, len(a)),
                  b + np.random.default_rng(8).uniform(-0.03, 0.03, len(b)), s=10, alpha=0.3)
    ax[0].set_xlabel("iid covers"); ax[0].set_ylabel("block covers")
    ax[0].set_title(f"coverage correlation = {res['coverage_paired_same_path']['corr']:.3f}")
    ag = res["coverage_agreement"]
    ax[1].bar(["both", "only iid", "only block", "neither"],
              [ag["both"], ag["only_iid"], ag["only_block"], ag["neither"]], color="#4c78a8")
    ax[1].set_ylabel("fraction of paths"); ax[1].set_title("coverage events rarely align")
    _save(fig, "fig3_coverage_paired.png")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].scatter(res["series"]["sharpe_iid"], res["series"]["sharpe_block"], s=12, alpha=0.45)
    lim = [min(res["series"]["sharpe_iid"] + res["series"]["sharpe_block"]),
           max(res["series"]["sharpe_iid"] + res["series"]["sharpe_block"])]
    ax[0].plot(lim, lim, "--", color="k", lw=1)
    ax[0].set_xlabel("iid beta Sharpe"); ax[0].set_ylabel("block beta Sharpe")
    ax[0].set_title(f"Sharpe paired corr = {res['sharpe_paired_same_path']['corr']:.3f}")
    dsh = np.array(res["series"]["sharpe_block"]) - np.array(res["series"]["sharpe_iid"])
    ax[1].hist(dsh, bins=30, color="#f58518", alpha=0.8)
    ax[1].axvline(0, color="k", lw=1)
    ax[1].set_xlabel("block - iid Sharpe"); ax[1].set_title("paired Sharpe difference")
    _save(fig, "fig4_sharpe_paired.png")

    fig, ax = plt.subplots(figsize=(8, 4.6))
    labels = ["CI width", "coverage (0/1)", "net Sharpe"]
    keys = ["width_paired_same_index", "coverage_paired_same_path", "sharpe_paired_same_path"]
    ratios = [res[k]["se_ratio"] for k in keys]
    ax.bar(labels, ratios, color=["#54a24b", "#e45756", "#4c78a8"])
    ax.axhline(1, ls="--", color="k", lw=1)
    ax.set_ylabel("paired SE / unpaired SE"); ax.set_title("common random numbers help continuous outcomes")
    for i, v in enumerate(ratios):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom")
    _save(fig, "fig5_se_ratio.png")


def main():
    res = exp_main()
    sens = exp_sensitivity()
    res["sensitivity"] = sens
    plot_all(res, sens)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
```


边界要说清楚：这里比较的是「区间做法」，不是「哪种策略更赚」。交易层刻意固定了价差方向，只让宽度影响仓位；真实配对交易里 beta 估计误差会随 $x_t$ 漂移，方向本身也会错，那是本站小样本门槛篇处理的问题。另外块长 8 与 HAC 的 6 阶都写死在设定里，换一个持续度或换一种厚尾，最优旋钮要重新校准——本篇的敏感性实验只证明方向稳健，不提供普适常数。
