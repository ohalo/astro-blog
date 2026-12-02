---
title: "面板单位根遇上共同因子：横截面去均值虚警 11%，CADF 修好了却又在因子持续性 0.9 时崩掉"
description: "40 条面板、120 期、800 次蒙特卡洛。单位根真值配上一个 AR(0.6) 共同因子、载荷离散度 0.5 时，用独立面板临界值判断：IPS 虚警 8.75%，横截面去均值 11.0%，CADF/CIPS 8.5%；换成按因子零分布模拟的临界值，三者都回到 5%。载荷完全相同（disp=0）时去均值虚警恰为 5%，disp=1.0 时冲到 22.8%；CIPS 用因子临界值全程守在 3.4% 至 5.8%。但临界值不是万能：因子持续性升到 0.9 时 CIPS 虚警 20.4%。平稳备择 rho=0.95 下 CIPS 功效 88.6%，高于 IPS 的 22.6%，但 rho=0.98 时去均值反以 25.0% 略胜 CIPS 的 18.0%。附完整代码与五张真实计算图。"
publishDate: '2026-12-02T10:20:00Z'
tags:
  - 量化
  - 计量经济学
  - 面板数据
  - 单位根
  - Python
language: zh
difficulty: advanced
image: "/images/panel-unit-root-cross-sectional-dependence/fig01_panel_paths.png"
---

## 一、结论先行：截面相关让「平稳」变成假象

用一组价差、因子残差或基本面比率做面板均值回归时，第一步往往是单位根检验。本文用 40 条序列、120 期、800 次蒙特卡洛，把常见做法拆成四条可核对的结论：

- 真值全是单位根，但序列被一个 AR(1) 系数为 0.6 的共同因子驱动，载荷离散度 0.5。用独立面板的临界值判断，IPS 虚警 8.75%，横截面去均值 11.0%，CADF/CIPS 8.5%。
- 换成按同一个因子零分布现场模拟的临界值，三者尺寸都回到 5%。差别不在统计量本身，而在临界值来自哪个世界。
- 载荷完全相同时（离散度 0），去均值把因子精确消掉，虚警正好 5%；离散度升到 1.0，虚警冲到 22.8%。CIPS 在同一扫描里守在 3.4% 至 5.8%，是唯一稳健的那一列。
- 稳健不等于万能。临界值固定在因子持续性 0.6 时，若真值升到 0.9，CIPS 虚警反而到 20.4%。平稳备择下 CIPS 也不是永远最优：rho=0.95 时功效 88.6% 远高于 IPS 的 22.6%，但 rho=0.98 时去均值 25.0% 略胜 CIPS 的 18.0%。

![共同因子驱动的面板](/images/panel-unit-root-cross-sectional-dependence/fig01_panel_paths.png)

一句话：面板单位根检验的失败，通常不是「检验失灵」，而是你把有共同因子的世界，塞进了独立面板的临界值表。

## 二、实验室：单位根真值 + 一个共同因子

生成过程写成：

$$
y_{it}=\rho_y y_{i,t-1}+\beta_i f_t+\varepsilon_{it},\qquad f_t=\rho_f f_{t-1}+u_t
$$

其中 $\beta_i=1+\text{disp}\cdot N(0,1)$，$\varepsilon_{it}$ 与 $u_t$ 都是标准正态。单位根备择取 $\rho_y=1$，平稳备择取 $\rho_y<1$；基准共同因子 $\rho_f=0.6$、载荷离散度 0.5。40 条序列共享同一个因子，因此表面上「各自独立」的价差其实一起涨落。

三种统计量都基于逐条序列的 ADF 回归，再对个体 t 值取平均：

- **IPS**：$\Delta y$ 对 $y_{t-1}$、$\Delta y_{t-1}$ 和截距回归，取斜率 t 均值。
- **去均值**：先扣掉每期横截面均值 $\bar y_t$，再跑同样回归。它隐含假设所有序列的因子载荷相同。
- **CADF/CIPS**：回归里显式加入 $\bar y_{t-1}$、$\Delta\bar y_t$、$\Delta\bar y_{t-1}$，允许每条序列有不同载荷：

$$
\Delta y_{it}=a_i+b_i y_{i,t-1}+c_i\bar y_{t-1}+d_i\Delta\bar y_t+g_i\Delta\bar y_{t-1}+e_{it}
$$

三种统计量都用逐条序列的 OLS 实现，但为了避免八万次循环，脚本把设计矩阵堆成三维数组后用矩阵乘法批量求 $(X'X)^{-1}X'y$，再取斜率标准误得到 t 值。去掉前两期是为了让 $y_{t-1}$ 与 $\Delta y_{t-1}$ 对齐，三种方法使用完全相同的样本区间，差异只来自回归元集合。

本文不抄 IPS 原表，而是在同一 DGP 下模拟 5% 临界值。这样比较的是方法对截面相关的敏感度，而不是查表数值的精确性。独立零分布下，IPS、去均值、CIPS 的临界值分别是 −2.0548、−1.7510、−2.1011，尺寸当然都是 5%。CIPS 的临界值最负，是因为它多放了三个截面平均回归元，斜率标准误的估计更松。

## 三、均值右移，左尾却更肥：为什么虚警会涨

因子零分布下，三种统计量的均值是 IPS −1.3816、去均值 −1.4345、CIPS −1.8074；看起来 IPS 比独立情形的 −1.5199 **更靠右**，似乎更不容易拒绝单位根。但标准差从 0.3956 涨到 0.5857（IPS），去均值更是从 0.1404 涨到 0.2961。均值右移被方差放大抵消，左尾反而伸得更长。

结果就是：用独立临界值 −2.0548 去判因子世界里的 IPS，虚警 8.75%；去均值的独立临界值 −1.7510 对上因子世界的左尾，虚警 11.0%；CIPS 也有 8.5%。换成因子零分布模拟出的临界值 −2.1991、−1.8408、−2.1728，三者立刻回到 5%。这条对比说明，**临界值不是统计量的附属品，它本身就是模型假设的一部分**。

值得强调的是，这里的虚警不是大样本渐近才出现的小偏差：40 条序列、120 期已经是很多实务面板的规模，11% 意味着每九次里就有一次把纯单位根误判为可交易平稳。若再对几十组候选价差同时检验，多重比较会把这个数字推得更高。均值右移却左尾变肥，也提醒我们别只看 t 均值就下结论——面板检验判的是左尾分位，不是中心位置。

![三种统计量的零分布](/images/panel-unit-root-cross-sectional-dependence/fig02_t_distributions.png)

## 四、载荷异质性：去均值的成败全在一个假设

横截面去均值的逻辑是：如果每条序列都被同一个 $f_t$ 以相同载荷推动，扣掉 $\bar y_t$ 就把因子拿掉了。数值实验把这件事验证得很干净：离散度 0 时，去均值虚警正好 5%；用因子临界值反而只有 1.2%，因为它把已经很窄的分布又压了一遍。

离散度升到 0.1、0.3、0.6、1.0，去均值配独立临界值的虚警依次是 4.4%、6.4%、14.0%、22.8%。IPS 配独立临界值在同一扫描里是 12.2%、9.4%、9.0%、10.0%：它一直偏高，但对离散度不敏感，因为它根本没有利用截面结构。CIPS 配因子临界值则是 4.6%、3.4%、4.0%、5.8%，是唯一全程接近名义水平的列。

![载荷离散度扫描](/images/panel-unit-root-cross-sectional-dependence/fig03_loading_dispersion.png)

这也解释了为什么实务里「先去均值再跑 ADF」有时灵、有时灾难：它灵不灵，取决于载荷是否真的相同，而这个前提通常没法从数据里直接看出来。

## 五、持续性与功效：没有免费的稳健

把临界值固定在 $\rho_f=0.6$，再扫描真实因子持续性。$\rho_f$ 为 0、0.3、0.6、0.9 时，CIPS 尺寸是 2.8%、3.8%、5.2%、20.4%。前两档偏低是因为临界值按更持久的因子模拟，太保守；0.9 那一档则明确报警：CADF 的回归控制项跟不上因子记忆性，检验不再可信。这不是 CIPS 独有的失败，去均值同期也到 8.4%，IPS 7.6%，只是 CIPS 的恶化幅度最大。

![因子持续性扫描](/images/panel-unit-root-cross-sectional-dependence/fig04_factor_persistence.png)

功效扫描给出另一条边界。平稳系数 $\rho_y$ 从 0.98、0.95、0.90 降到 0.85，CIPS 检出率是 18.0%、88.6%、100%、100%，IPS 只有 8.8%、22.6%、68.2%、94.6%。但在最难检出的 0.98 处，去均值以 25.0% 反超 CIPS 的 18.0%。所以「CIPS 全面占优」是过度概括：它赢在尺寸稳健与中度平稳情形，不赢在每一个点。反过来说，若你只在极接近单位根的区间做判断，去均值的高功效是以载荷同质假设为前提的；假设错了，功效再高也只是更精确地拒绝错误的东西。

![功效扫描](/images/panel-unit-root-cross-sectional-dependence/fig05_power.png)

## 六、操作建议

第一，先做截面相关诊断：残差两两相关的均值、CD 检验或因子解释比例，任选一种，别直接跳到面板 ADF。第二，如果确实有共同因子，用 CADF 回归而不是裸 IPS，也别默认去均值就够了。第三，临界值要和因子持续性、载荷离散度一起模拟；本文的 0.9 反例说明，拿一组参数下的表去套另一组参数，稳健方法也会失真。第四，报告尺寸与功效时不要只挑一个备择：接近单位根处的排名和中度平稳处的排名可能相反。

边界同样明确。这里只有一个共同因子、误差正态、面板平衡、没有结构突变；真实价差面板常有异方差、缺失值和多个因子。本文的临界值由模拟得到，不是 Pesaran 原表，因此数字只在本 DGP 下可比。代码自包含，所有统计量、临界值和功效都能现场复算。若要把结论搬到实盘，至少补两件事：用滚动窗口重估临界值，检查因子持续性是否漂移；把检验结果和价差的经济逻辑一起看，别让一个 p 值替你决定是否存在均值回归。

```python
# -*- coding: utf-8 -*-
"""面板单位根与截面相关：IPS / 横截面去均值 / CADF 的尺寸、功效与因子载荷异质性。
自包含：模拟面板 DGP + 批量 OLS 的 ADF/CADF t 统计量 + 蒙特卡洛临界值 + 5 张真实计算图与 results.json。
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20261202
N_PANEL = 40
T_PANEL = 120
B_CALIB = 800
B_SCAN = 500
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "panel-unit-root-cross-sectional-dependence")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def simulate_panel(rng, n, t, rho_y, rho_f, loading_disp):
    """生成 n 条序列、t+1 期观测：y_it = rho_y*y_i,t-1 + beta_i*f_t + eps_it。"""
    f = np.zeros(t + 1)
    for s in range(1, t + 1):
        f[s] = rho_f * f[s - 1] + rng.normal()
    f = f / f.std(ddof=1)
    beta = 1.0 + loading_disp * rng.standard_normal(n)
    eps = rng.standard_normal((n, t + 1))
    y = np.zeros((n, t + 1))
    for s in range(1, t + 1):
        y[:, s] = rho_y * y[:, s - 1] + beta * f[s] + eps[:, s]
    return y, beta, f


def ols_t_batch(x, dep):
    """对所有面板批量 OLS，返回斜率列（第 1 列）的 t 值。"""
    xtx = np.einsum("nli,nlj->nij", x, x)
    xty = np.einsum("nli,nl->ni", x, dep)
    inv = np.linalg.inv(xtx)
    beta = np.einsum("nij,nj->ni", inv, xty)
    resid = dep - np.einsum("nli,ni->nl", x, beta)
    dof = x.shape[1] - x.shape[2]
    s2 = np.sum(resid * resid, axis=1) / dof
    var_slope = s2 * inv[:, 1, 1]
    return beta[:, 1] / np.sqrt(np.maximum(var_slope, 1e-12))


def panel_stats(y):
    """返回三种面板统计量的个体 t 均值：IPS、去均值后 ADF、CADF/CIPS。"""
    dep = y[:, 2:] - y[:, 1:-1]              # Δy_t
    ylag = y[:, 1:-1]                        # y_{t-1}
    dylag = y[:, 1:-1] - y[:, :-2]           # Δy_{t-1}
    length = dep.shape[1]
    ones = np.ones((y.shape[0], length, 1))

    x_ips = np.concatenate([ones, ylag[:, :, None], dylag[:, :, None]], axis=2)
    t_ips = ols_t_batch(x_ips, dep)

    ybar = y.mean(axis=0)
    yd = y - ybar[None, :]
    dep_d = yd[:, 2:] - yd[:, 1:-1]
    ylag_d = yd[:, 1:-1]
    dylag_d = yd[:, 1:-1] - yd[:, :-2]
    x_d = np.concatenate([ones, ylag_d[:, :, None], dylag_d[:, :, None]], axis=2)
    t_demean = ols_t_batch(x_d, dep_d)

    ybar_lag = np.broadcast_to(ybar[1:-1, None], (y.shape[0], length, 1))
    dybar_t = np.broadcast_to((ybar[2:] - ybar[1:-1])[:, None], (y.shape[0], length, 1))
    dybar_lag = np.broadcast_to((ybar[1:-1] - ybar[:-2])[:, None], (y.shape[0], length, 1))
    x_cadf = np.concatenate([ones, ylag[:, :, None], dylag[:, :, None],
                             ybar_lag, dybar_t, dybar_lag], axis=2)
    t_cadf = ols_t_batch(x_cadf, dep)
    return t_ips.mean(), t_demean.mean(), t_cadf.mean()


def simulate_stats_batch(seed, reps, n, t, rho_y, rho_f, disp):
    rng = np.random.default_rng(seed)
    out = np.empty((reps, 3))
    for b in range(reps):
        y, _, _ = simulate_panel(rng, n, t, rho_y, rho_f, disp)
        out[b] = panel_stats(y)
    return out


def reject_rate(stats_5, crit_5):
    return {k: float(np.mean(stats_5[:, j] < crit_5[j]))
            for j, k in enumerate(["ips", "demean", "cips"])}


def main():
    results = {"seed": SEED, "n": N_PANEL, "t": T_PANEL,
               "b_calib": B_CALIB, "b_scan": B_SCAN}

    # ---------- 实验 1：独立面板基准（截面相关为 0） ----------
    ind = simulate_stats_batch(SEED + 1, B_CALIB, N_PANEL, T_PANEL, 1.0, 0.0, 0.0)
    crit_ind = np.quantile(ind, 0.05, axis=0)
    results["independent_null"] = {
        "critical_5pct": {k: float(v) for k, v in zip(["ips", "demean", "cips"], crit_ind)},
        "mean": {k: float(v) for k, v in zip(["ips", "demean", "cips"], ind.mean(axis=0))},
        "sd": {k: float(v) for k, v in zip(["ips", "demean", "cips"], ind.std(axis=0, ddof=1))},
    }
    results["independent_null"]["size"] = reject_rate(ind, crit_ind)

    # ---------- 实验 2：共同因子下，用独立基准临界值会伪拒绝 ----------
    fac = simulate_stats_batch(SEED + 2, B_CALIB, N_PANEL, T_PANEL, 1.0, 0.6, 0.5)
    crit_fac = np.quantile(fac, 0.05, axis=0)
    results["factor_null"] = {
        "rho_f": 0.6, "loading_disp": 0.5,
        "critical_5pct": {k: float(v) for k, v in zip(["ips", "demean", "cips"], crit_fac)},
        "mean": {k: float(v) for k, v in zip(["ips", "demean", "cips"], fac.mean(axis=0))},
        "sd": {k: float(v) for k, v in zip(["ips", "demean", "cips"], fac.std(axis=0, ddof=1))},
        "size_with_independent_crit": reject_rate(fac, crit_ind),
        "size_with_factor_crit": reject_rate(fac, crit_fac),
        "samples": fac,
    }

    # ---------- 实验 3：载荷异质性扫描 ----------
    disp_rows = []
    for disp in [0.0, 0.1, 0.3, 0.6, 1.0]:
        st = simulate_stats_batch(SEED + 10 + int(disp * 100), B_SCAN,
                                  N_PANEL, T_PANEL, 1.0, 0.6, disp)
        r_ind = reject_rate(st, crit_ind)
        r_fac = reject_rate(st, crit_fac)
        disp_rows.append({
            "loading_disp": disp,
            "ips_ind_crit": r_ind["ips"],
            "demean_ind_crit": r_ind["demean"],
            "cips_ind_crit": r_ind["cips"],
            "ips_fac_crit": r_fac["ips"],
            "demean_fac_crit": r_fac["demean"],
            "cips_fac_crit": r_fac["cips"],
        })
    results["loading_dispersion_scan"] = disp_rows

    # ---------- 实验 4：因子持续性扫描（临界值固定在 rho_f=0.6） ----------
    rho_rows = []
    for rf in [0.0, 0.3, 0.6, 0.9]:
        st = simulate_stats_batch(SEED + 20 + int(rf * 10), B_SCAN,
                                  N_PANEL, T_PANEL, 1.0, rf, 0.5)
        r_fac = reject_rate(st, crit_fac)
        rho_rows.append({
            "rho_f": rf,
            "ips": r_fac["ips"], "demean": r_fac["demean"], "cips": r_fac["cips"],
            "mean_cips": float(np.mean(st[:, 2])),
        })
    results["factor_persistence_scan"] = rho_rows

    # ---------- 实验 5：平稳备择下的功效 ----------
    power_rows = []
    for rho_y in [0.98, 0.95, 0.90, 0.85]:
        st = simulate_stats_batch(SEED + 30 + int((1.0 - rho_y) * 1000), B_SCAN,
                                  N_PANEL, T_PANEL, rho_y, 0.6, 0.5)
        r_fac = reject_rate(st, crit_fac)
        power_rows.append({
            "rho_y": rho_y,
            "ips": r_fac["ips"], "demean": r_fac["demean"], "cips": r_fac["cips"],
            "mean_cips": float(np.mean(st[:, 2])),
        })
    results["power_scan"] = power_rows

    # ---------- 图 1：一条共同因子驱动的面板 ----------
    rng_show = np.random.default_rng(SEED + 99)
    y_show, beta_show, f_show = simulate_panel(rng_show, N_PANEL, T_PANEL, 1.0, 0.6, 0.5)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i in range(8):
        ax.plot(y_show[i], lw=1, alpha=0.8, label=f"series {i+1}" if i < 3 else None)
    ax.set_xlabel("time")
    ax.set_ylabel("level y_it")
    ax.set_title("Unit-root panel driven by one common factor (first 8 series)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_panel_paths.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 2：三种统计量的零分布 ----------
    fig, ax = plt.subplots(figsize=(9, 4.8))
    cols = {"ips": "#c0392b", "demean": "#e67e22", "cips": "#2471a3"}
    for j, key in enumerate(["ips", "demean", "cips"]):
        ax.hist(fac[:, j], bins=45, density=True, histtype="step", lw=1.6,
                color=cols[key], label=f"{key} crit={crit_fac[j]:.2f}")
        ax.axvline(crit_fac[j], color=cols[key], ls=":", lw=1.2)
    ax.set_xlabel("panel ADF statistic (mean t)")
    ax.set_ylabel("density")
    ax.set_title("Factor null: IPS shifts left, CADF keeps the nominal 5% tail")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_t_distributions.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 3：载荷异质性 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ds = [r["loading_disp"] for r in disp_rows]
    ax.plot(ds, [r["ips_ind_crit"] for r in disp_rows], "o-",
            color="#c0392b", label="IPS, independent critical")
    ax.plot(ds, [r["demean_ind_crit"] for r in disp_rows], "s-",
            color="#e67e22", label="demeaned, independent critical")
    ax.plot(ds, [r["cips_fac_crit"] for r in disp_rows], "^-",
            color="#2471a3", label="CIPS, factor critical")
    ax.axhline(0.05, color="grey", ls=":", lw=1)
    ax.set_xlabel("loading dispersion (beta_i = 1 + disp * N(0,1))")
    ax.set_ylabel("size at nominal 5%")
    ax.set_title("Demeaning works only when factor loadings are identical")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_loading_dispersion.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 4：因子持续性 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    rfs = [r["rho_f"] for r in rho_rows]
    ax.plot(rfs, [r["ips"] for r in rho_rows], "o-", color="#c0392b", label="IPS")
    ax.plot(rfs, [r["demean"] for r in rho_rows], "s-", color="#e67e22", label="demeaned")
    ax.plot(rfs, [r["cips"] for r in rho_rows], "^-", color="#2471a3", label="CIPS")
    ax.axhline(0.05, color="grey", ls=":", lw=1)
    ax.set_xlabel("factor AR(1) persistence")
    ax.set_ylabel("size with factor-calibrated critical")
    ax.set_title("CADF size holds to rho=0.6 but over-rejects at rho=0.9")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_factor_persistence.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 5：功效 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    rys = [r["rho_y"] for r in power_rows]
    ax.plot(rys, [r["ips"] for r in power_rows], "o-", color="#c0392b", label="IPS")
    ax.plot(rys, [r["demean"] for r in power_rows], "s-", color="#e67e22", label="demeaned")
    ax.plot(rys, [r["cips"] for r in power_rows], "^-", color="#2471a3", label="CIPS")
    ax.axhline(0.05, color="grey", ls=":", lw=1)
    ax.set_xlabel("AR(1) coefficient under stationary alternative")
    ax.set_ylabel("rejection rate")
    ax.set_title("Power under stationary alternative with a common factor")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_power.png"), dpi=150)
    plt.close(fig)

    # 只输出可 JSON 化结果，模拟数组留在内存里给图用
    clean = {k: v for k, v in results.items() if k != "factor_null"}
    clean["factor_null"] = {k: v for k, v in results["factor_null"].items() if k != "samples"}
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(clean, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
```

