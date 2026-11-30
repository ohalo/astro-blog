---
title: "两条毫无关系的随机游走，也能回归出 92% 的显著：样本越多越容易撞鬼，差分如何把虚警率收回 5%"
description: "把两条独立随机游走做带截距回归，名义 5% 的 t 检验虚警率随样本量不降反升：T=50 时 65.4%，T=1000 时 92.2%，平均 |t| 从 3.84 涨到 17.88；R² 稳定虚高在 0.23 到 0.24，Durbin-Watson 只有 0.018。改成一阶差分回归后虚警率回落到 4.9% 到 5.9%。但差分不是万能：在两个真正协整的序列上，水平回归斜率标准差 0.035 反而比差分的 0.064 更准，Engle-Granger 残差 DF 统计量 -7.44。"
publishDate: '2026-11-30T13:20:00Z'
tags:
  - 量化
  - 伪回归
  - 协整
  - 计量经济学
  - Python
language: zh
difficulty: advanced
image: /images/spurious-regression-random-walk/fig04_differencing_fix.png
---

量化研究里有个反直觉的陷阱：你拿两只走势完全无关的股票的累计收益做回归，样本越长，越容易得到一个高度显著的斜率。这不是发现，是伪回归（spurious regression）。Granger 和 Newbold 早在 1974 年就用蒙特卡洛指出，两个独立的随机游走回归时，t 检验会系统性地拒绝「无关系」这个真假设，而且**样本量越大，拒绝得越坚决**——和统计学里「样本越多推断越准」的常识正好相反。

先给结论。2500 次蒙特卡洛，两条完全独立的随机游走做带截距回归：名义 5% 的显著性检验，T=50 时虚警率 65.4%，T=1000 时 92.2%；平均绝对 t 值从 3.84 一路涨到 17.88。把两条序列都做一阶差分再回归，虚警率立刻回落到 4.9% 到 5.9%，贴住名义水平。但故事到差分就停会犯另一个错：在真正协整的序列上，水平回归才是有效估计，斜率标准差 0.035，比差分的 0.064 还准。

## 一、为什么随机游走能让 t 检验失效

普通最小二乘的 t 检验建立在一组假设上，其中关键的一条是残差平稳、近似独立。当 $y_t$ 和 $x_t$ 都是独立随机游走时，它们各自没有均值回归倾向，回归残差 $\hat{u}_t=y_t-\hat{a}-\hat{b}x_t$ 本身也是一个单位根过程，方差随时间累积。这时残差远不是独立的——相邻残差高度相关，导致斜率标准误 $\text{se}(\hat{b})$ 被严重低估。

t 统计量是 $\hat{b}/\text{se}(\hat{b})$。分母被压缩，t 值就被抬高，于是「显著」来得异常容易。更麻烦的是这个偏误不会随样本量消失：分子分母的发散速度不匹配，样本越多，t 值反而越大。这正是本文第一组实验要量化的东西。

## 二、虚警率随样本量单调上升

实验设定：用固定随机数流生成两条独立标准正态增量，逐点累加成随机游走 $x_t$ 和 $y_t$，对每一对做带截距回归，记录斜率 t 统计量是否超过 1.96。每个样本量做 2500 次，五个样本量 T=50、100、250、500、1000 共用同一批增量（共同随机数），确保差异只来自 T 而非抽样噪声。

![图1 随机游走回归的虚警率随样本量上升](/images/spurious-regression-random-walk/fig01_size_vs_T.png)

结果：T=50 虚警率 0.6544，T=100 是 0.7648，T=250 是 0.8600，T=500 是 0.8900，T=1000 冲到 0.9216。名义水平是 0.05，实测高出十几倍，而且单调上升。这一条足以否决常见做法——把两只票的价格序列直接回归、看 t 值判断有没有联动关系。在这个设定下，样本越长只会让你越确信一个不存在的结论。

## 三、R² 虚高与 t 值发散

再看两个症状。R² 衡量「解释掉的方差比例」，直觉上两条无关序列应该接近 0。实测五个样本量的平均 R² 是 0.232、0.236、0.242、0.240、0.239，稳定卡在 0.23 到 0.24 之间——不高到离谱，但足够让不懂的人以为「解释了差不多四分之一」。这个 R² 不是任何真实关系的反映，是两个非平稳序列各自的趋势偶然对齐的产物。

![图2 两条独立随机游走回归的R²虚高](/images/spurious-regression-random-walk/fig02_r2_inflation.png)

t 值的发散更直观：平均绝对 t 值从 T=50 的 3.84 涨到 T=100 的 5.52、T=250 的 9.07、T=500 的 12.69、T=1000 的 17.88。这是纯粹的统计假象——真斜率是 0，但 t 值随样本量线性往外跑。**一个经验法则：如果你在长周期价格回归里看到 t 值大到二三十，第一反应应当是检查平稳性，而不是庆祝发现。**

## 四、Durbin-Watson：把病征直接看出来

伪回归的残差有强正自相关，Durbin-Watson 统计量正好能捕捉这一点。DW 定义为相邻残差差的平方和除以残差平方和，取值在 0 到 4 之间：残差无自相关时约等于 2，强正自相关时贴近 0。

![图3 伪回归与平稳回归的DW分布对比](/images/spurious-regression-random-walk/fig03_dw.png)

在 T=200、2500 次重复下，两条随机游走回归的 DW 均值只有 0.0910，九十分位数 0.1653，几乎全挤在 0 附近；作为对照，平稳的 AR 序列加噪声回归，DW 均值 1.9979，十分位数 1.8134，紧贴 2。两个分布几乎不重叠。**所以看回归残差的 DW 是不是远低于 2，是识别伪回归最快的体检项**——比盯着 t 值有用得多。

## 五、一阶差分把虚警率收回名义水平

既然病根是非平稳，最直接的处方是把两条序列都做一阶差分：$\Delta y_t=y_t-y_{t-1}$、$\Delta x_t=x_t-x_{t-1}$。随机游走的差分是平稳白噪声，回归的假设重新成立。

![图4 水平回归与一阶差分回归的虚警率对比](/images/spurious-regression-random-walk/fig04_differencing_fix.png)

同一批路径、同样的 2500 次重复，差分回归的虚警率是 0.0588、0.0560、0.0520、0.0536、0.0492，五个样本量全部落在 4.9% 到 5.9% 的区间，贴住名义 5%。对照水平回归那张从 0.65 爬到 0.92 的曲线，差分的修复效果是决定性的。**做价格序列之间的回归之前先差分（或用收益率），这是成本最低、收益最大的一步。**

## 六、差分不是万能：协整时它会扔掉真信息

如果故事到「一律差分」就结束，会掉进另一个坑。两个非平稳序列可能共享一个长期均衡关系——这就是协整。构造一组：让 $x_t$ 是随机游走，$u_t$ 是 AR(1) 平稳项（系数 0.7），$y_t=1.5x_t+u_t$。两条序列各自非平稳，但线性组合 $y_t-1.5x_t=u_t$ 平稳，存在真实协整关系，真斜率 1.5。

![图5 协整情形下水平回归与差分回归的斜率分布](/images/spurious-regression-random-walk/fig05_cointegration.png)

800 次重复、T=300：水平回归的斜率均值 1.4994、标准差 0.0348；差分回归均值 1.4982、标准差 0.0636。两者都无偏，但水平回归的标准差只有差分的约 55%——这是协整估计的「超一致」性质，水平回归把长期均衡信息用上了，差分则把这部分信息差分掉了。更关键的是，差分回归丢掉了「长期关系」本身：你没法从差分系数里回答「长期均衡比是多少」这个策略问题。

那怎么区分伪回归和协整？Engle-Granger 两步法：先做水平回归拿到残差，再对残差做单位根检验。在协整样本上，残差 DF 统计量均值 -7.437、5% 分位 -8.423，以 -3.34 为临界值时检出率 100%，全部正确识别为平稳。而伪回归的残差通不过这个检验。**流程应当是：先差分排除伪回归的虚警，再用协整检验确认是否存在值得建模的长期关系——两步都要做，缺一不可。**

## 七、边界与实操清单

本文的随机游走是无漂移、同方差的理想化设定；带漂移的趋势序列、结构性突变、异方差都会改变具体数值，但「水平回归虚警率高、差分修复、协整例外」的三段式结构不变。另外，2500 次重复给出的是蒙特卡洛近似，虚警率小数后两位的波动属于抽样噪声，不要当成精确常数。

落到日常：价格或累计收益之间的回归，一律先看残差 DW 和 ADF；默认用收益率而非价格做回归；若确有基本面理由相信长期均衡，用 Engle-Granger 或 Johansen 检验确认协整，再决定是否在水平上建模；t 值异常大时先怀疑非平稳，而不是怀疑自己发现了 alpha。做完这些，回归才从「撞鬼」变成「证据」。

```python
# -*- coding: utf-8 -*-
"""伪回归：两个独立随机游走也能回归出显著关系。
自包含：蒙特卡洛水平/差分回归 + t 虚警率 + R² 虚高 + Durbin-Watson + 协整对照
(Engle-Granger 残差 DF 检验 + super-consistency) + 5 张真实计算图 + results.json。
固定 seed、共同随机数，全部确定性。
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20261130
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "spurious-regression-random-walk")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

REPS = 2500
SAMPLE_T = 200


def ols_tstat(y, x):
    """带截距回归 y~x，返回 (斜率, 斜率t统计量, R², DW)。"""
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    ssr = float(resid @ resid)
    sxx = float(((x - x.mean()) ** 2).sum())
    sigma2 = ssr / (n - 2)
    se_b = np.sqrt(sigma2 / sxx) if sxx > 0 else np.inf
    tstat = beta[1] / se_b
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ssr / sst if sst > 0 else 0.0
    dr = np.diff(resid)
    dw = float(dr @ dr) / ssr if ssr > 0 else 0.0
    return beta[1], tstat, r2, dw


def main():
    res = {}
    # ---- 共同随机数：先生成足够长的增量，不同 T 取前 T 段 ----
    rng = np.random.default_rng(SEED)
    T_max = 1000
    dx_all = rng.normal(size=(REPS, T_max))
    dy_all = rng.normal(size=(REPS, T_max))

    Ts = [50, 100, 250, 500, 1000]
    size_level, size_diff = [], []
    r2_means, dw_means = [], []
    t_abs_means = []
    for T in Ts:
        dl = dx_all[:, :T]; dy = dy_all[:, :T]
        x = np.cumsum(dl, axis=1)
        y = np.cumsum(dy, axis=1)
        tl = np.empty(REPS); td = np.empty(REPS)
        r2s = np.empty(REPS); dws = np.empty(REPS)
        for i in range(REPS):
            _, tl[i], r2s[i], dws[i] = ols_tstat(y[i], x[i])
            _, td[i], _, _ = ols_tstat(np.diff(y[i]), np.diff(x[i]))
        size_level.append(float((np.abs(tl) > 1.96).mean()))
        size_diff.append(float((np.abs(td) > 1.96).mean()))
        r2_means.append(float(r2s.mean()))
        dw_means.append(float(dws.mean()))
        t_abs_means.append(float(np.abs(tl).mean()))
    res["scale"] = {
        "T": Ts, "size_level": size_level, "size_diff": size_diff,
        "r2_mean": r2_means, "dw_mean": dw_means, "t_abs_mean": t_abs_means,
        "reps": REPS,
    }

    # 图1：t 虚警率随样本量上升（反直觉：样本越多越容易"显著"）
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.plot(Ts, size_level, "o-", color="#d62728", lw=2, label="level regression |t|>1.96")
    ax.axhline(0.05, color="k", ls="--", label="nominal 5%")
    ax.set_xscale("log"); ax.set_xlabel("sample size T")
    ax.set_ylabel("false rejection rate"); ax.set_ylim(0, 1.02)
    ax.set_title("More data -> MORE spurious significance")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig01_size_vs_T.png"), dpi=130); plt.close()

    # 图2：R² 虚高，即使两序列完全独立
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.plot(Ts, r2_means, "s-", color="#ff7f0e", lw=2)
    ax.set_xscale("log"); ax.set_xlabel("sample size T")
    ax.set_ylabel("mean R² of y~x"); ax.set_ylim(0, 1.02)
    ax.set_title("Independent random walks still give a high R²")
    ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig02_r2_inflation.png"), dpi=130); plt.close()

    # 图3：DW 分布——伪回归残差强正自相关，DW 贴近 0； stationary 对照贴近 2
    rng3 = np.random.default_rng(SEED + 3)
    xw = np.cumsum(rng3.normal(size=(REPS, SAMPLE_T)), axis=1)
    yw = np.cumsum(rng3.normal(size=(REPS, SAMPLE_T)), axis=1)
    dw_sp = np.empty(REPS)
    for i in range(REPS):
        _, _, _, dw_sp[i] = ols_tstat(yw[i], xw[i])
    # 对照：平稳 AR(1) 序列回归
    dw_st = np.empty(REPS)
    for i in range(REPS):
        xs = rng3.normal(size=SAMPLE_T)
        ys = 0.5 * xs + rng3.normal(size=SAMPLE_T)
        _, _, _, dw_st[i] = ols_tstat(ys, xs)
    res["dw_dist"] = {
        "spurious_mean": float(dw_sp.mean()), "spurious_p90": float(np.quantile(dw_sp, 0.9)),
        "stationary_mean": float(dw_st.mean()), "stationary_p10": float(np.quantile(dw_st, 0.1)),
    }
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    bins = np.linspace(0, 3, 40)
    ax.hist(dw_sp, bins=bins, density=True, alpha=0.7, color="#d62728", label="random walks")
    ax.hist(dw_st, bins=bins, density=True, alpha=0.6, color="#2ca02c", label="stationary")
    ax.axvline(2.0, color="k", ls="--", label="DW=2 (no autocorr)")
    ax.set_xlabel("Durbin-Watson"); ax.set_ylabel("density")
    ax.set_title("Spurious residuals pile up near DW=0")
    ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig03_dw.png"), dpi=130); plt.close()

    # 图4：一阶差分修复虚警——同一批路径，水平 vs 差分（共同随机数）
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.plot(Ts, size_level, "o-", color="#d62728", label="level")
    ax.plot(Ts, size_diff, "s-", color="#2ca02c", label="first difference")
    ax.axhline(0.05, color="k", ls="--", label="nominal 5%")
    ax.set_xscale("log"); ax.set_xlabel("sample size T")
    ax.set_ylabel("false rejection rate"); ax.set_ylim(0, 1.02)
    ax.set_title("Differencing restores the nominal size")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig04_differencing_fix.png"), dpi=130); plt.close()

    # 图5：协整对照——差分不是万能，真有长期关系时差分丢失信息
    # DGP: x 随机游走, u=AR(1,0.7) 平稳, y=BETA*x+u -> 协整
    BETA = 1.5
    rng5 = np.random.default_rng(SEED + 5)
    CoRep = 800
    Tc = 300
    b_level = np.empty(CoRep); b_diff = np.empty(CoRep)
    df_t = np.empty(CoRep)  # Engle-Granger: 残差单位根 DF t 统计量
    b_false = np.empty(CoRep)  # 无协整情形的水平斜率（仅参照）
    for i in range(CoRep):
        xc = np.cumsum(rng5.normal(size=Tc))
        u = np.empty(Tc); u[0] = rng5.normal()
        for t in range(1, Tc):
            u[t] = 0.7 * u[t - 1] + rng5.normal()
        yc = BETA * xc + u
        b_level[i], _, _, _ = ols_tstat(yc, xc)
        b_diff[i], _, _, _ = ols_tstat(np.diff(yc), np.diff(xc))
        # DF 检验：对水平回归残差做 Δê = gamma*ê_{t-1} + noise
        Xl = np.column_stack([np.ones(Tc), xc])
        bl, *_ = np.linalg.lstsq(Xl, yc, rcond=None)
        e = yc - Xl @ bl
        de = np.diff(e); elag = e[:-1]
        Xd = np.column_stack([np.ones(Tc - 1), elag])
        gd, *_ = np.linalg.lstsq(Xd, de, rcond=None)
        rd = de - Xd @ gd
        s2 = float(rd @ rd) / (Tc - 3)
        se_g = np.sqrt(s2 / float(((elag - elag.mean()) ** 2).sum()))
        df_t[i] = gd[1] / se_g
        # 无协整：u 也换成随机游走
        uf = np.cumsum(rng5.normal(size=Tc))
        yf = BETA * xc + uf
        b_false[i], _, _, _ = ols_tstat(yf, xc)
    res["cointegration"] = {
        "beta_true": BETA,
        "b_level_mean": float(b_level.mean()), "b_level_sd": float(b_level.std(ddof=1)),
        "b_diff_mean": float(b_diff.mean()), "b_diff_sd": float(b_diff.std(ddof=1)),
        "b_false_mean": float(b_false.mean()), "b_false_sd": float(b_false.std(ddof=1)),
        "df_t_mean": float(df_t.mean()), "df_t_p05": float(np.quantile(df_t, 0.05)),
        "df_t_reject": float((df_t < -3.34).mean()),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].hist(b_level - BETA, bins=40, density=True, alpha=0.7, color="#1f77b4", label="level (cointegrated)")
    axes[0].hist(b_diff - BETA, bins=40, density=True, alpha=0.6, color="#ff7f0e", label="first difference")
    axes[0].axvline(0, color="k", ls="--")
    axes[0].set_xlabel("β estimate - true"); axes[0].set_ylabel("density")
    axes[0].set_title("Level is super-consistent; diff wastes long-run info")
    axes[0].legend(fontsize=8)
    axes[1].hist(df_t, bins=40, density=True, alpha=0.75, color="#2ca02c", label="cointegrated resid")
    axes[1].axvline(-3.34, color="r", ls="--", label="DF 5% crit")
    axes[1].set_xlabel("DF t-statistic on residual"); axes[1].set_ylabel("density")
    axes[1].set_title("Engle-Granger: residual looks stationary")
    axes[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig05_cointegration.png"), dpi=130); plt.close()

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(res, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
```

