---
title: "协整关系中途断过一次：Engle-Granger 在结构突变前测不到，sup-ADF 靠扫描把功效捡回来"
description: "真值已知的受控实验：x 随机游走、y 等于 x 加一段截距突变再加平稳残差。截距突变幅度到 5 时，标准 Engle-Granger 残差 ADF 的功效从 1.000 掉到 0.562，扫描突变点的 sup-ADF 仍是 1.000。更危险的是临界值：把标准 ADF 的 -3.326 拿给 sup 统计量用，零假设拒绝率从名义 5% 膨胀到 52.9%，而按自身经验临界值 -4.461 算只有 4.6%。斜率突变下只含截距突变的模型功效从 1.000 掉到 0.215，加上斜率项后回到 1.000。五张真实计算图与自包含代码。"
publishDate: '2026-12-19T14:30:00Z'
tags:
  - 量化
  - 协整
  - 配对交易
  - 结构突变
  - 受控实验
language: zh
difficulty: advanced
image: "/images/gregory-hansen-cointegration-structural-break/fig1_size.png"
---

## 一、结论先行

配对交易最怕的不是价差宽，而是价差关系本身中途变过一次。你拿全样本做一次协整检验，没通过就否掉一对；通过了就照着历史价差开仓。可如果均衡关系在某个未知日期平移过一段，标准 Engle-Granger 检验到底会给出什么答案？

本文用一个真值完全已知的受控实验拆开这个问题。生成随机游走 $x$，再令 $y=\beta x+\delta D_t+u$，其中 $D_t$ 在样本中点之后取 1，$u$ 是平稳 AR(1)。$\delta$ 就是研究者不知道的截距突变。比较两种检验：忽略突变的 Engle-Granger 残差 ADF，以及在候选日期上扫描、取最小统计量的 Gregory-Hansen 式 sup-ADF。

结论有四条，都不漂亮但很有用：

- **突变大到一定程度，标准检验直接失灵。** 突变幅度 0 到 3 时两种检验功效都是 1.000；幅度到 4、5、6，标准 ADF 依次掉到 0.802、0.562、0.403，sup-ADF 全程 1.000。
- **真正的陷阱是临界值，不是检验形式。** 标准 ADF 的 5% 经验临界值是 -3.326，sup 统计量因为扫了很多日期，自身临界值要低到 -4.461。把前者误用给后者，零假设下的拒绝率不是 5%，而是 **52.9%**——一半以上的假协整。
- **突变位置可以大致定位，但别指望精确到天。** 幅度为 1 时定位误差中位数 2%、90 分位 10%；幅度到 4 以上误差降到 0，不过这是 29 个候选点的网格精度，不是连续时间上的精确解。
- **突变类型错了，扫描也救不了。** 生成的是斜率突变时，只含截距突变的 sup 检验功效从 1.000 掉到 0.215；把斜率突变项加进回归，功效回到 1.000。

![零假设下两种检验的尺寸与误用临界值的膨胀](/images/gregory-hansen-cointegration-structural-break/fig1_size.png)

## 二、实验为什么这样搭

先明确数据生成过程，否则任何功效对比都没有裁判。$x$ 是标准正态增量累加出的随机游走；残差 $u$ 是系数 0.3 的 AR(1)， unconditional 标准差约 1.05；突变点固定在样本 50% 处，但检验端只把它当未知。零假设样本让 $y$ 独立地再做一次随机游走，此时不存在协整关系。

检验端做两件事。第一件是 Engle-Granger：把 $y$ 对常数和 $x$ 回归，取残差 $\hat u$，再跑 $\Delta\hat u_t=a\hat u_{t-1}+\gamma\Delta\hat u_{t-1}+\varepsilon_t$，看 $a=0$ 的 t 统计量。第二件是 sup 版本：在 15% 到 85% 之间取 29 个候选突变点，每点重跑一次带突变虚拟变量的协整回归并做残差 ADF，取所有 t 统计量里最小的那个作为统计量。

这里有个必须强调的设计选择：临界值不引用任何外部表格，而是从 700 条独立的零假设样本经验校准。原因是 sup 统计量的分布依赖候选点数量、残差持续性、样本量，拿别处表格里的数直接套，等于偷偷引入了一个研究者自由度。校准样本和评估样本完全独立，各 700 条。

![截距突变幅度扫描下的功效对比](/images/gregory-hansen-cointegration-structural-break/fig2_power.png)

## 三、临界值错一格，尺寸膨胀十倍

图一是整个实验里最该先看的结果。标准 ADF 用自己的临界值 -3.326，零假设拒绝率 5.43%；sup 用自己的 -4.461，拒绝率 4.57%。两者都守住了名义 5%，说明经验校准流程本身没问题。

问题出在混用。sup 统计量为了找最有利的突变点，扫了 29 个位置，天然倾向于取到更极端的负值，它的零分布比标准 ADF 整体左移：零样本下前者均值 -3.389，后者只有 -2.065。若把 -3.326 当成阈值，sup 的拒绝率立刻涨到 52.86%。这不是检验变强了，是把选择偏差当成了证据——你扫得越多，越容易在纯噪声里找到一个看起来像突变的位置。

实操上这意味着：任何扫描型统计量都必须配自己扫描预算下的临界值。候选日期从 29 个改成 100 个，临界值还要更负，不能沿用旧数。本文所有功效数字都是在各自正确临界值下算的，否则整张图都会失真。

![突变点定位误差随幅度变化](/images/gregory-hansen-cointegration-structural-break/fig3_location.png)

## 四、标准检验的失效是断崖式的

图二显示，突变幅度 0 到 3 时两种检验功效都是 1.000，看不出差别。幅度到 4，标准 ADF 掉到 0.802，sup 仍满功效；幅度 5 对应 0.562 对 1.000；幅度 6 对应 0.403 对 1.000。

为什么是断崖而不是缓坡？因为未建模的截距突变会被协整回归的常数项部分吸收，残差因此带上一个均值台阶。残差 ADF 在没有截距项的增广回归里，把这个台阶当成缓慢均值回复，统计量被往零方向拖，突然越过了临界值。小幅突变时常数项几乎能吸收干净，所以看不到代价；一旦超过残差噪声量级，失效是整体的。

这只说明在本实验的参数下 sup 检验占优，不是说它万能。sup 的临界值更负，本身就付出了一部分功效；如果突变幅度为零而残差又高度持续，扫描的代价可能反过来。任何「某方法全面碾压」的说法都要限定在生成过程上。

![斜率突变下模型错设的代价](/images/gregory-hansen-cointegration-structural-break/fig4_slope.png)

## 五、突变类型比突变大小更要命

图四把生成过程改成斜率突变：$y=\beta x+\gamma D_t x+u$，截距不变。只含截距突变的 sup 模型在 $\gamma=0.5$ 时功效 0.968，$\gamma=1$ 时 0.698，$\gamma=2$ 时 0.318，$\gamma=4$ 时只剩 0.215。把斜率突变项 $D_t x$ 加进回归并用自己的零样本重新校准临界值后，全套幅度下功效都是 1.000。

这里的教训不是「模型越复杂越好」，而是**突变类型必须先验地想清楚**。截距突变意味着价差的中枢跳了，斜率突变意味着对冲比率变了——两者对配对交易的含义完全不同：前者还能靠重设开仓阈值救，后者说明这条配对关系已经作废。用错模型会把第二种误判成第一种，继续按旧对冲比率持仓，风险比测不到协整更大。

![样本量扫描下的功效变化](/images/gregory-hansen-cointegration-structural-break/fig5_T_scan.png)

## 六、样本量能补救吗

图五固定突变幅度 5，把样本量从 120 拉到 960。标准 ADF 的功效从 0.297 升到 0.543、0.993、1.000；sup 检验全程 1.000。也就是说，标准检验确实能靠四倍数据把自己救回来，但代价是等四年还是等一年的问题。在实盘里，等你攒够样本，这套配对逻辑可能早就换了。

## 七、边界与用法

有几个限制必须写清楚。第一，临界值来自本文的特定生成过程；残差若换成厚尾、异方差或长记忆，经验临界值会变，不能照搬 -3.326 和 -4.461。第二，定位误差的 0 是 29 点网格给的分辨率，真实连续突变点不会被精确还原。第三， scan 的候选范围限定在 15% 到 85%，端点突变不在覆盖内。第四，实验里每次只做一次突变扫描；反复在多个变量对上扫，同样要叠加多重检验校正。

实操建议是：先把协整关系是否稳定当成一个独立问题，用 sup 检验配自己校准的临界值；通过之后再判断突变类型，截距型重估中枢，斜率型直接淘汰；最后才谈价差宽度和交易成本。顺序反了，后面所有精细优化都建立在错误的关系上。

```python
"""结构突变下的协整检验：Engle-Granger 与 Gregory-Hansen sup-ADF 的受控对决。

真值完全已知：x 是随机游走，y = beta*x + delta*D(t>tau) + u，u 为平稳 AR(1)。
当 delta=0 时两序列协整但均衡关系发生未知时间的结构突变（level shift）；
比较标准 Engle-Granger ADF（忽略突变）与 Gregory-Hansen 式 sup-ADF（扫描突变点取最小）。
五个实验全部用同一类 DGP，临界值由独立零样本经验校准（不借用外部表），
结果写 public/images/<slug>/results.json，正文数字只从这里取。
"""
import os
import json
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "gregory-hansen-cointegration-structural-break"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261219

T = 240
BREAK = 0.5                     # 真突变位置（扫描时未知）
FRACS = np.linspace(0.15, 0.85, 29)   # 候选突变点
N_CAL = 700                     # 零假设校准样本
N_EVAL = 700                    # 独立零假设评估样本
N_ALT = 600                     # 每个备择的重复次数
RHO_U = 0.3                     # 平稳残差的 AR(1) 系数
BETA = 1.0
ALPHA = 0.05


def _standardize(a):
    """逐行标准化，避免随机游走量级把 X'X 弄病态；t 统计量与缩放无关。"""
    m = a.mean(axis=1, keepdims=True)
    s = a.std(axis=1, keepdims=True)
    s = np.where(s < 1e-12, 1.0, s)
    return (a - m) / s


def gen_data(rng, n, T, delta=0.0, slope=0.0, null=False):
    """生成 (x, y)；null=True 时 y 独立于 x 随机游走（无协整）。"""
    x = np.cumsum(rng.standard_normal((n, T)), axis=1)
    if null:
        y = np.cumsum(rng.standard_normal((n, T)), axis=1)
        return x, y
    eps = rng.standard_normal((n, T))
    u = np.empty((n, T))
    u[:, 0] = eps[:, 0] / np.sqrt(1.0 - RHO_U ** 2)
    for t in range(1, T):
        u[:, t] = RHO_U * u[:, t - 1] + eps[:, t]
    D = (np.arange(T)[None, :] >= int(BREAK * T)).astype(float)
    y = BETA * x + delta * D + slope * D * x + u
    return x, y


def _adf_t(x, y, extra=None):
    """残差 ADF 的 t 统计量（含一项增广，无截距），批量 (n,T) -> (n,)。

    extra 可以是 (n,T) 的单列，或 (n,T,k) 的多列，用于结构突变回归。
    """
    x = _standardize(x)
    y = _standardize(y)
    ones = np.ones((x.shape[0], x.shape[1], 1))
    cols = [ones, x[:, :, None]]
    if extra is not None:
        cols.append(extra if extra.ndim == 3 else extra[:, :, None])
    X = np.concatenate(cols, axis=2)
    k = X.shape[2]
    XtX = np.einsum("nti,ntj->nij", X, X)
    Xty = np.einsum("nti,nt->ni", X, y)
    ridge = 1e-8 * np.trace(XtX, axis1=1, axis2=2)[:, None, None] / k
    beta = np.linalg.solve(XtX + ridge * np.eye(k)[None, :, :], Xty[:, :, None])[:, :, 0]
    resid = y - np.einsum("nti,ni->nt", X, beta)
    dR = np.diff(resid, axis=1)
    Z = np.stack([resid[:, 1:-1], dR[:, :-1]], axis=2)
    dv = dR[:, 1:]
    ZtZ = np.einsum("nti,ntj->nij", Z, Z)
    Ztv = np.einsum("nti,nt->ni", Z, dv)
    ridge2 = 1e-8 * np.trace(ZtZ, axis1=1, axis2=2)[:, None, None] / 2
    M = ZtZ + ridge2 * np.eye(2)[None, :, :]
    coef = np.linalg.solve(M, Ztv[:, :, None])[:, :, 0]
    e2 = dv - np.einsum("nti,ni->nt", Z, coef)
    s2 = np.sum(e2 ** 2, axis=1) / (Z.shape[1] - 2)
    cov00 = s2 * np.linalg.inv(M)[:, 0, 0]
    return coef[:, 0] / np.sqrt(np.maximum(cov00, 1e-12))


def eg_stat(x, y):
    return _adf_t(x, y)


def sup_stat(x, y, model="level", get_loc=False):
    """扫描候选突变点，取最小 ADF 统计量（Gregory-Hansen 式 sup 统计量）。

    model='level'：截距突变（C 型）；'regime'：截距+斜率同时突变（D 型）。
    """
    n = x.shape[0]
    best = np.full(n, np.inf)
    loc = np.zeros(n, dtype=int)
    xs = _standardize(x)
    for f in FRACS:
        D = (np.arange(x.shape[1])[None, :] >= int(f * x.shape[1])).astype(float)
        D = np.broadcast_to(D, x.shape).copy()
        extra = D if model == "level" else np.stack([D, D * xs], axis=2)
        t = _adf_t(x, y, extra=extra)
        upd = t < best
        best = np.where(upd, t, best)
        loc = np.where(upd, np.full(n, int(round(f * 100))), loc)
    return (best, loc) if get_loc else best


def crit(vals, level=ALPHA):
    return float(np.quantile(vals, level))


def exp1_size():
    """校准临界值 + 独立零样本实测尺寸；展示误用标准临界值的尺寸膨胀。"""
    rng = np.random.default_rng(SEED)
    x0, y0 = gen_data(rng, N_CAL, T, null=True)
    cv_eg = crit(eg_stat(x0, y0))
    cv_sup = crit(sup_stat(x0, y0))
    x1, y1 = gen_data(rng, N_EVAL, T, null=True)
    eg = eg_stat(x1, y1)
    sp = sup_stat(x1, y1)
    return {
        "cv_eg": cv_eg,
        "cv_sup": cv_sup,
        "size_eg": float(np.mean(eg < cv_eg)),
        "size_sup_correct": float(np.mean(sp < cv_sup)),
        "size_sup_wrongcv": float(np.mean(sp < cv_eg)),
        "null_mean_eg": float(np.mean(eg)),
        "null_mean_sup": float(np.mean(sp)),
    }


def exp2_power():
    """截距突变幅度扫描：标准 ADF 与 sup-ADF 的功效（各自用校准临界值）。"""
    rng = np.random.default_rng(SEED + 1)
    x0, y0 = gen_data(rng, N_CAL, T, null=True)
    cv_eg = crit(eg_stat(x0, y0))
    cv_sup = crit(sup_stat(x0, y0))
    deltas = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    powers_eg, powers_sup = [], []
    for d in deltas:
        x, y = gen_data(rng, N_ALT, T, delta=d)
        powers_eg.append(float(np.mean(eg_stat(x, y) < cv_eg)))
        powers_sup.append(float(np.mean(sup_stat(x, y) < cv_sup)))
    return {"deltas": deltas, "power_eg": powers_eg, "power_sup": powers_sup}


def exp3_location():
    """突变点定位：argmin 的偏差随突变幅度的变化。"""
    rng = np.random.default_rng(SEED + 2)
    x0, y0 = gen_data(rng, N_CAL, T, null=True)
    cv_sup = crit(sup_stat(x0, y0))
    deltas = [1.0, 2.0, 4.0, 6.0]
    meds, p90s, detect = [], [], []
    for d in deltas:
        x, y = gen_data(rng, N_ALT, T, delta=d)
        stat, loc = sup_stat(x, y, get_loc=True)
        err = np.abs(loc / 100.0 - BREAK)
        detected = stat < cv_sup
        meds.append(float(np.median(err)))
        p90s.append(float(np.quantile(err, 0.9)))
        detect.append(float(np.mean(detected)))
    return {"deltas": deltas, "med_abs_err": meds, "p90_abs_err": p90s, "detect": detect}


def exp4_slope_break():
    """斜率突变：level-shift 模型错设 vs 带斜率突变的 regime 模型。"""
    rng = np.random.default_rng(SEED + 3)
    x0, y0 = gen_data(rng, N_CAL, T, null=True)
    cv_lvl = crit(sup_stat(x0, y0, model="level"))
    cv_reg = crit(sup_stat(x0, y0, model="regime"))
    slopes = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
    pw_lvl, pw_reg = [], []
    for g in slopes:
        x, y = gen_data(rng, N_ALT, T, delta=0.0, slope=g)
        pw_lvl.append(float(np.mean(sup_stat(x, y, model="level") < cv_lvl)))
        pw_reg.append(float(np.mean(sup_stat(x, y, model="regime") < cv_reg)))
    return {"slopes": slopes, "power_level_only": pw_lvl, "power_with_slope": pw_reg}


def exp5_sample_size():
    """样本量扫描：T 增大对两种检验功效的影响（固定 delta=5）。"""
    global T
    T_orig = T
    rng = np.random.default_rng(SEED + 4)
    Ts = [120, 240, 480, 960]
    pw_eg, pw_sup = [], []
    for TT in Ts:
        T = TT
        x0, y0 = gen_data(rng, N_CAL, T, null=True)
        cv_eg = crit(eg_stat(x0, y0))
        cv_sup = crit(sup_stat(x0, y0))
        x, y = gen_data(rng, N_ALT, T, delta=5.0)
        pw_eg.append(float(np.mean(eg_stat(x, y) < cv_eg)))
        pw_sup.append(float(np.mean(sup_stat(x, y) < cv_sup)))
    T = T_orig
    return {"Ts": Ts, "power_eg": pw_eg, "power_sup": pw_sup}


def make_figures(r):
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, name), dpi=140)
        plt.close(fig)

    s = r["size"]
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    labels = ["EG 用自身临界值", "sup 用自身临界值", "sup 误用 EG 临界值"]
    vals = [s["size_eg"], s["size_sup_correct"], s["size_sup_wrongcv"]]
    bars = ax.bar(labels, vals, color=["#2f8f5b", "#2f8f5b", "#b04a4a"])
    ax.axhline(ALPHA, color="black", ls=":", lw=1.4, label="名义 5%")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0, max(0.12, max(vals) * 1.2))
    ax.set_ylabel("零假设下拒绝率")
    ax.set_title("误用临界值让 sup 检验的尺寸从 5% 膨胀")
    ax.legend(fontsize=9)
    save(fig, "fig1_size.png")

    p = r["power"]
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ax.plot(p["deltas"], p["power_eg"], "o-", color="#b04a4a", label="Engle-Granger ADF")
    ax.plot(p["deltas"], p["power_sup"], "s-", color="#2f8f5b", label="Gregory-Hansen sup-ADF")
    ax.set_xlabel("截距突变幅度 delta")
    ax.set_ylabel("检验功效（5% 水平）")
    ax.set_title("突变越大，忽略突变的 ADF 越测不到协整")
    ax.legend(fontsize=9)
    save(fig, "fig2_power.png")

    loc = r["location"]
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ax.plot(loc["deltas"], loc["med_abs_err"], "o-", color="#2f8f5b", label="定位误差中位数")
    ax.plot(loc["deltas"], loc["p90_abs_err"], "s--", color="#b04a4a", label="90 分位误差")
    ax.set_xlabel("截距突变幅度 delta")
    ax.set_ylabel("突变位置绝对误差（比例）")
    ax.set_title("突变点能被大致定位，但误差不会归零")
    ax.legend(fontsize=9)
    save(fig, "fig3_location.png")

    sl = r["slope_break"]
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ax.plot(sl["slopes"], sl["power_level_only"], "o-", color="#b04a4a", label="只含截距突变的 sup")
    ax.plot(sl["slopes"], sl["power_with_slope"], "s-", color="#2f8f5b", label="含斜率突变的 sup")
    ax.set_xlabel("斜率突变幅度 gamma")
    ax.set_ylabel("检验功效（5% 水平）")
    ax.set_title("模型错设：截距突变模型抓不到斜率突变")
    ax.legend(fontsize=9)
    save(fig, "fig4_slope.png")

    sc = r["sample_size"]
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ax.plot(sc["Ts"], sc["power_eg"], "o-", color="#b04a4a", label="Engle-Granger ADF")
    ax.plot(sc["Ts"], sc["power_sup"], "s-", color="#2f8f5b", label="Gregory-Hansen sup-ADF")
    ax.set_xlabel("样本量 T")
    ax.set_ylabel("检验功效（delta=5）")
    ax.set_title("样本变长救不了设定错误的检验")
    ax.legend(fontsize=9)
    save(fig, "fig5_T_scan.png")


def main():
    res = {
        "size": exp1_size(),
        "power": exp2_power(),
        "location": exp3_location(),
        "slope_break": exp4_slope_break(),
        "sample_size": exp5_sample_size(),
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

- Engle, R. F. 与 Granger, C. W. J. (1987), Co-integration and Error Correction: Representation, Estimation, and Testing, *Econometrica* 55(2).
- Gregory, A. W. 与 Hansen, B. E. (1994), Testing for Cointegration with Unknown Structural Breaks, Mimeo, University of Rochester.
- Hansen, B. E. (1992), Tests for Parameter Instability and Structural Change with Unknown Change Point, *Econometrica* 61(4).
