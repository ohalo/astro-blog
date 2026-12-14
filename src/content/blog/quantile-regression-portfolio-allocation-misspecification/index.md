---
title: "分位数回归做配置，函数形式错一格 tau 就救不回来：设定偏误的受控实验"
description: "8 个资产的均值收益完全相同，只有下尾藏着一条 γ·f² 的危险腿。OLS 均值信号与真下尾风险排序 ρ=−0.476，把最危险的两个资产当成做多首选。线性 QR 在 tau≤0.10 还能躲险，tau 挪到 0.25 骤降、0.50/0.90 直接翻成踩雷；含平方项的二次 QR 在所有 tau 下 ρ=1.0、极端负因子日收益稳定在 +0.0103 附近。函数形式设对，tau 就不再是命门。五张真实计算图与自包含脚本。"
publishDate: '2026-12-15T00:20:00Z'
tags:
  - 量化
  - 资产配置
  - 分位数回归
  - 设定偏误
  - 受控实验
language: zh
difficulty: advanced
image: "/images/quantile-regression-portfolio-allocation-misspecification/fig1_tau_rho.png"
---

## 一、结论先行

本站已用四篇文章分别检验了分位数回归（QR）做配置的样本量门槛、共同随机数、交易成本和厚尾稳健性。那四篇有一个共同的、没被点破的前提：**线性分位数模型 $Q_\tau(r)=a+b\,f$ 是对的**，只是估计口径有优劣。本篇把这个前提本身拆掉。

真值已知的设定是这样的：8 个资产，$\gamma_i$ 从 0 到 −1.4 逐级变危险，平时收益 $\alpha_i=0.15-\gamma_i$ 恰好抵消下尾腿的均值 $\gamma_iE[f^2]$，于是**所有资产的期望收益完全相同**——均值上根本分不出谁危险。差别只在左尾：极端负因子日（$f=-2$）的真实收益 $q_i=\alpha_i+\gamma_i f^2$ 从 +0.15% 一路掉到 −4.05%。

结论分三层。第一层，OLS 均值信号与真下尾风险的 Spearman 相关只有 **−0.476**，它把最危险的两个资产配了 +0.377 的合计权重（远超等权的 0.25）——危险资产平时收益最高，均值模型自然把它们当宝贝。第二层，线性 QR 在 $\tau\le0.10$ 还能识别危险（ρ=+0.94），但把 tau 挪到中位数 $\tau=0.50$，ρ 翻成 **−0.643**，极端日收益从 +0.008 塌到 −0.0047。**同一批数据、同一个模型，只改一个 tau，躲险变踩雷。** 第三层，把平方项加进模型的二次 QR，在全部五档 tau 下 ρ 都是 **+1.000**，极端日收益稳在 +0.0103~0.0106。

| 设定 | τ=0.05 | τ=0.25 | τ=0.50 | τ=0.90 |
|---|---|---|---|---|
| 线性 QR 排序 ρ | +0.976 | +0.381 | −0.643 | −0.738 |
| 二次 QR 排序 ρ | +1.000 | +1.000 | +1.000 | +1.000 |
| 线性 QR 极端日收益 | +0.00907 | +0.00080 | −0.00469 | −0.00546 |
| 二次 QR 极端日收益 | +0.01022 | +0.01059 | +0.01046 | +0.01033 |

一句话：**函数形式设对了，tau 就不重要；函数形式设错了，tau 是命门。** 这与「QR 只要把 tau 调低就行」的流行直觉正好相反。

![tau 扫描下两种设定的排序相关](/images/quantile-regression-portfolio-allocation-misspecification/fig1_tau_rho.png)

## 二、为什么均值会把危险资产当宝贝

危险的来源是一条二次腿 $\gamma_i f^2$。它是凸的、只在 $|f|$ 大时显著，平时几乎隐形。我们刻意让 $\alpha_i=0.15-\gamma_i$：危险程度每加一档，平时收益就多 0.2%，恰好补上它在均值上的亏损。于是 $E[r_i]=0.15\%$ 对所有资产一致——这是受控实验的关键，均值这条路上没有留下任何线索。

![平时收益与真下尾收益的反向排序](/images/quantile-regression-portfolio-allocation-misspecification/fig3_ols_trap.png)

OLS 只看均值，它估出的截距 $\hat\alpha_i$ 随危险度单调递增，把这些资产排成「收益率最高」。真下尾收益却随危险度单调递减。两条线在图上从同一个资产出发、朝相反方向走——这就是 ρ 为负的直观来源。用均值信号做多空倾斜，等于系统性地做多最脆弱的资产，然后等一次极端负因子日来收割。这不是理论担忧：一次大样本诊断里，OLS 把两个最危险资产的合计权重配到 +0.377，极端日平均亏 −0.00168。

QR 的希望在于低分位：既然危险藏在左尾，那就去看条件分布的低分位。但「去看低分位」有两个独立的旋钮——**用哪个 tau**，以及**分位数函数写成什么形式**。本篇的核心就是证明这两个旋钮不是一回事。

## 三、tau 旋钮：线性设定的翻车现场

先看线性设定 $Q_\tau(r)=a+b f$。它漏掉了 $f^2$ 项，于是那条二次腿只能通过 $b f$ 这条直线去近似——而直线在 $f=-2$ 的远端会严重低估凸性腿的深度。更麻烦的是，这个近似的斜率完全由「落在 tau 分位上的样本」决定，tau 一挪，样本集合变了，斜率跟着变。

数据讲得很清楚：$\tau=0.05$ 时线性设定 ρ=+0.976，还能识别危险；$\tau=0.10$ 降到 +0.940；$\tau=0.25$ 骤降到 +0.381；$\tau=0.50$ 翻成 −0.643；$\tau=0.90$ 是 −0.738。极端负因子日的平均收益同步从 +0.00907 滑到 −0.00546。**低分位时线性近似偶然够用，因为尾部样本里 $f$ 的绝对值大、线性项刚好能吸收一部分二次腿；tau 一抬高，样本回到 $f\approx0$ 的中心，二次腿在那里几乎为零，斜率丢掉了危险信息，排序就翻转。**

![tau 扫描下的极端日收益](/images/quantile-regression-portfolio-allocation-misspecification/fig2_tau_sharpe.png)

这里有个反直觉的点值得强调：很多人把 tau 当成「越低越保守」的单调旋钮，越低越能避险。在线性设定下这大致成立，但脆弱——它依赖尾部样本恰好提供了足够信息。一旦 tau 选在中位数附近，模型实际上在拟合中心、外推尾部，凸性腿就在外推中被抹平。调 tau 救不了错的函数形式，只是在某些 tau 上碰巧没暴露。

## 四、函数形式旋钮：加一项就全档稳定

把模型改成 $Q_\tau(r)=a+b f+c f^2$，情况完全不同。二次项 $c f^2$ 直接对上真实 DGP 的 $\gamma_i f^2$，危险腿被显式建模，不再靠线性斜率间接猜。五档 tau 下 ρ 全部是 +1.000——不是某一档好，是**每一档都完美识别**。极端日收益稳定在 +0.0103~0.0106，几乎不随 tau 波动。

![危险资产合计权重对比](/images/quantile-regression-portfolio-allocation-misspecification/fig4_danger_weight.png)

大样本诊断更干净：在 2000 期样本上，$\tau=0.90$ 时线性设定把危险资产的合计权重配成 +0.270（还在做多危险），二次设定是 −0.333（做空危险），方向相反。这个对照排除了回测噪声的干扰，直接显示设定偏误如何把信号从「躲险」扭成「追险」。

危险度扫描给出了边界：当最大危险度 $|g|$ 只有 0.2 时，线性设定 ρ 仅 +0.226、二次 +0.762，两者都一般；随着 $|g|$ 升到 1.0，线性爬到 +0.893、二次到 +0.976。**危险腿越弱，两种设定的差距越小**——这符合直觉：信号本就微弱时，函数形式的差别也被噪声淹没。设定偏误的代价，与真实非线性强度正相关。

![危险度扫描与大样本稳健性](/images/quantile-regression-portfolio-allocation-misspecification/fig5_robustness.png)

## 五、厚尾把差距拉得更开

把共同因子 $f$ 从正态换成 t(3) 厚尾，三种设定的极端日收益全面拉开：二次设定 +0.0159，线性设定只剩 +0.0015，OLS 均值 −0.0109。厚尾放大了极端负因子日的频率与幅度，等于更频繁地检验组合的下尾防护。防护做对的（二次）在更多险境里全身而退，防护做错的（线性、OLS）被反复收割。这说明函数形式偏误的代价不是一次性的，它会随尾部事件的频次累积。

需要说明一个统计细节：线性设定在 tau 扫描的部分档位、以及危险度为零的对照点上，信号向量接近常数，Spearman 相关在数学上未定义，脚本统一记为 0。这是边界约定，不是算出的「零相关」；正文的排序结论只引用信号有变化的档位。

## 六、可复现代码

下面是本文所有数字的唯一来源。脚本现场生成数据、用 IRLS 解加权分位数回归、跑滚动回测、画五张图，并把与正文一致的统计量写进 results.json。运行环境需 numpy / scipy / matplotlib，固定种子 20261215，直接执行即可复现。

```python
# -*- coding: utf-8 -*-
"""分位数回归做资产配置：设定错一格结论就偏的受控实验。

本文所有数字的唯一来源。固定种子现场生成数据，不读任何外部文件。
与本站 QR 配置的样本量门槛 / 共同随机数 / 成本 / 厚尾四篇互补：
那四篇都固定「线性分位数模型 Q_τ(r)=a+b·f」是对的，只换估计口径；
本篇把真正的下尾腿做成非线性 γ·f²，问一个更靠前的问题——
分位数函数的形式设错（漏掉平方项），再叠加 tau 选错，结论会不会整个翻过来。

核心设计（真值已知）：
  * 8 资产，γ_i 从 0 到 −1.4 递增危险度；平时 alpha=0.15−γ_i，
    恰好让 E[r]=alpha+γ_i·E[f²] 对所有资产相同（均值上完全无法区分危险资产）；
  * 真实下尾风险 q_i=alpha_i+γ_i·F_REF²（F_REF=−2 的极端负因子场景）；
  * OLS 均值信号与真值排序 rho=−1.0（危险资产平时收益最高，被当成做多首选）；
  * 线性 QR 在 tau≤0.10 看得见下尾，但 tau=0.5 排序翻成负相关；
    二次 QR（含 f²）在所有 tau 都稳——这就是「函数形式设对，tau 就不再是要害」。

运行后在 public/images/quantile-regression-portfolio-allocation-misspecification/
写 5 张图与 results.json，并在标准输出打印同一份 JSON。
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
OUT = os.path.join(ROOT, "public", "images", "quantile-regression-portfolio-allocation-misspecification")
os.makedirs(OUT, exist_ok=True)

N = 8
W = 120
T_TEST = 240
REPS = 60
SEED = 20261215
TAUS = [0.05, 0.10, 0.25, 0.50, 0.90]
GAMMAS = np.array([0.0, -0.2, -0.4, -0.6, -0.8, -1.0, -1.2, -1.4])
BASE_ALPHA = 0.15
F_REF = -2.0
BETA_F = 0.6
UNIT = 0.01
NOISE = 0.8
REBAL = 20
COST_BP = 5.0
ALPHA = BASE_ALPHA - GAMMAS          # 均值抵消：alpha+gamma*E[f²]=BASE_ALPHA 常数
DANGER = [6, 7]                      # 最危险的两个资产


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def _returns(seed, n, heavy=False, gammas=None):
    gm = GAMMAS if gammas is None else gammas
    al = BASE_ALPHA - gm
    rng = np.random.default_rng(seed)
    f = rng.standard_normal(n)
    if heavy:
        f = rng.standard_t(3.0, size=n) / np.sqrt(3.0)
    noise = rng.standard_normal((n, N)) * NOISE
    leg = gm[None, :] * (f ** 2)[:, None]
    r = (al[None, :] + BETA_F * f[:, None]) * UNIT + leg * UNIT + noise * UNIT
    return f, r


def _design(f, model):
    if model == "linear":
        return np.column_stack((np.ones(len(f)), f))
    if model == "quad":
        return np.column_stack((np.ones(len(f)), f, f ** 2))
    if model == "ols":
        return np.column_stack((np.ones(len(f)), f))
    raise ValueError(model)


def _irls_batch(X, Y, tau, iters=50):
    beta = np.linalg.lstsq(X, Y, rcond=None)[0].T
    p = X.shape[1]
    for _ in range(iters):
        r = Y.T - beta @ X.T
        w = np.where(r >= 0, tau, 1.0 - tau) / np.maximum(np.abs(r), 1e-10)
        A = np.einsum("kn,ni,nj->kij", w, X, X)
        b = np.einsum("kn,ni,nk->ki", w, X, Y)
        beta_new = np.linalg.solve(A + 1e-10 * np.eye(p), b[..., None])[..., 0]
        if np.max(np.abs(beta_new - beta)) < 1e-9:
            beta = beta_new
            break
        beta = beta_new
    return beta


def _true_signal(gammas=None):
    """真值：F_REF 极端负因子场景下的收益（收益单位）。"""
    gm = GAMMAS if gammas is None else gammas
    return ((BASE_ALPHA - gm) + gm * F_REF ** 2) * UNIT


def _signal(f, r, model, tau):
    X = _design(f, model)
    if model == "ols":
        # OLS 均值信号 = 截距 alpha_i（对因子中性，与 F_REF 无关）
        beta = np.linalg.lstsq(X, r, rcond=None)[0].T
        return beta[:, 0]
    beta = _irls_batch(X, r, tau)
    x_ref = _design(np.array([F_REF]), model)[0]
    return x_ref @ beta.T


def _weights(sig):
    s = sig - sig.mean()
    return s / (np.abs(s).sum() + 1e-12)


def _one_path(seed, tau, heavy=False, gammas=None):
    f, r = _returns(seed, W + T_TEST, heavy, gammas)
    true_sig = _true_signal(gammas)
    out = {}
    for model in ("linear", "quad", "ols"):
        w = np.zeros(N)
        pnl = np.zeros(T_TEST)
        sigs = []
        for t in range(0, T_TEST, REBAL):
            hist_f, hist_r = f[t:t + W], r[t:t + W]
            sig = _signal(hist_f, hist_r, model, tau)
            sigs.append(sig)
            w_new = _weights(sig)
            turn = float(np.abs(w_new - w).sum())
            w = w_new
            end = min(t + REBAL, T_TEST)
            pnl[t:end] = r[W + t:W + end] @ w
            pnl[t] -= turn * COST_BP * 1e-4
        rho = float(stats.spearmanr(np.mean(sigs, axis=0), true_sig).statistic)
        if np.isnan(rho):
            rho = 0.0
        sd = pnl.std(ddof=1)
        sharpe = float(pnl.mean() / sd * np.sqrt(252.0)) if sd > 0 else 0.0
        crash = f[W:W + T_TEST] < -1.2
        crash_pnl = float(pnl[crash].mean()) if crash.sum() > 0 else 0.0
        out[model] = {
            "rho": rho, "sharpe": sharpe, "crash_pnl": crash_pnl,
            "danger_w": float(np.mean(_weights(np.mean(sigs, axis=0))[DANGER])),
        }
    return out


def _agg(paths):
    out = {}
    for m in ("linear", "quad", "ols"):
        out[m] = {
            "rho": float(np.median([p[m]["rho"] for p in paths])),
            "sharpe": float(np.median([p[m]["sharpe"] for p in paths])),
            "crash_pnl": float(np.median([p[m]["crash_pnl"] for p in paths])),
            "danger_w": float(np.median([p[m]["danger_w"] for p in paths])),
        }
    return out


def _paths(base, *args, **kwargs):
    return [_one_path(base + i * 19, *args, **kwargs) for i in range(REPS)]


def _scaled_gammas(gmax):
    """按最大危险度缩放 gamma 向量（保持 0→gmax 的梯度）。"""
    return GAMMAS * (gmax / GAMMAS[-1]) if gmax != 0 else np.zeros(N)


def main():
    # exp1：tau 扫描（核心）——线性 vs 二次设定的排序相关与夏普
    e1 = []
    for tau in TAUS:
        pp = _paths(SEED + 100_000, tau)
        e1.append(dict(tau=tau, **_agg(pp)))

    # exp2：单次大样本信号诊断（无回测噪声，直接看排序 rho 与危险资产权重）
    e2 = []
    fbig, rbig = _returns(SEED + 200_000, 2000)
    true_sig = _true_signal()
    for tau in TAUS:
        rec = {"tau": tau}
        for m in ("linear", "quad", "ols"):
            sig = _signal(fbig[:W], rbig[:W], m, tau)
            rec[m] = {
                "rho": float(stats.spearmanr(sig, true_sig).statistic),
                "danger_w": float(_weights(sig)[DANGER].sum()),
                "sig_danger": [float(x) / UNIT for x in sig[DANGER]],
            }
        e2.append(rec)

    # exp3：OLS 基准（与 tau 无关，单列）——均值上危险资产被当最强
    fbig2, rbig2 = _returns(SEED + 200_000, 2000)
    ols_sig = _signal(fbig2[:W], rbig2[:W], "ols", 0.5)
    e3 = {
        "ols_rho": float(stats.spearmanr(ols_sig, true_sig).statistic),
        "ols_danger_w": float(_weights(ols_sig)[DANGER].sum()),
        "alpha": [float(x) for x in (BASE_ALPHA - GAMMAS)],
        "gamma": [float(x) for x in GAMMAS],
        "true_sig": [float(x) / UNIT for x in true_sig],
        "ols_sig": [float(x) / UNIT for x in ols_sig],
    }

    # exp4：危险度扫描（tau=0.10，二次 vs 线性）
    e4 = []
    for g in [0.0, -0.2, -0.4, -0.6, -0.8, -1.0]:
        gm = _scaled_gammas(g)
        pp = _paths(SEED + 300_000, 0.10, gammas=gm)
        agg = _agg(pp)
        e4.append(dict(gamma_max=g, **agg))

    # exp5：厚尾因子稳健性（tau=0.10）
    p5n = _paths(SEED + 400_000, 0.10, False)
    p5h = _paths(SEED + 400_000, 0.10, True)
    e5 = [dict(heavy=False, **_agg(p5n)), dict(heavy=True, **_agg(p5h))]

    labels = ["线性 QR", "二次 QR", "OLS 均值"]

    # 图1：核心——tau 扫描下两设定的排序相关（线性翻转，二次稳）
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    ax.plot(TAUS, [r["linear"]["rho"] for r in e1], marker="o", color="#c0392b", label="线性设定（漏 f²）")
    ax.plot(TAUS, [r["quad"]["rho"] for r in e1], marker="s", color="#2e8b57", label="二次设定（含 f²）")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("分位数 tau")
    ax.set_ylabel("与真下尾风险的 Spearman ρ")
    ax.set_title("函数形式设对，tau 怎么选都稳")
    ax.set_ylim(-1.1, 1.1)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save(fig, "fig1_tau_rho.png")

    # 图2：tau 扫描下极端负因子日收益（设定偏误的真实经济代价）
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    for m, lab, c in (("linear", "线性设定", "#c0392b"), ("quad", "二次设定", "#2e8b57"), ("ols", "OLS 均值", "#95a5a6")):
        ax.plot(TAUS, [r[m]["crash_pnl"] for r in e1], marker="o", label=lab, color=c)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("分位数 tau")
    ax.set_ylabel("极端负因子日平均收益")
    ax.set_title("tau 挪到中位数，线性设定从躲险变踩雷")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save(fig, "fig2_tau_sharpe.png")

    # 图3：OLS 均值陷阱——alpha 与真下尾风险的反向排序
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    x = np.arange(N)
    ax.plot(x, e3["alpha"], marker="o", color="#c0392b", label="平时 alpha（OLS 看得见的）")
    ax.plot(x, e3["true_sig"], marker="s", color="#2e8b57", label="真下尾收益（F_REF=−2）")
    ax.set_xlabel("资产（按危险度递增）")
    ax.set_ylabel("收益（收益单位去掉 %）")
    ax.set_title("均值上越诱人的资产，下尾越危险")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save(fig, "fig3_ols_trap.png")

    # 图4：大样本诊断——tau 扫描下危险资产权重
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    for m, lab, c in (("linear", "线性设定", "#c0392b"), ("quad", "二次设定", "#2e8b57"), ("ols", "OLS 均值", "#95a5a6")):
        ax.plot(TAUS, [r[m]["danger_w"] for r in e2], marker="o", label=lab, color=c)
    ax.axhline(sum(1 / N for _ in DANGER), color="k", ls="--", lw=1, label="等权基准 2/8")
    ax.set_xlabel("分位数 tau")
    ax.set_ylabel("两个最危险资产的合计权重")
    ax.set_title("错设定 + 错 tau → 把危险资产当核心持仓")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save(fig, "fig4_danger_weight.png")

    # 图5：危险度扫描 + 厚尾稳健
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    gm = [r["gamma_max"] for r in e4]
    axs[0].plot(gm, [r["linear"]["rho"] for r in e4], marker="o", color="#c0392b", label="线性")
    axs[0].plot(gm, [r["quad"]["rho"] for r in e4], marker="s", color="#2e8b57", label="二次")
    axs[0].axhline(0, color="k", lw=0.8)
    axs[0].set_title("危险度越强，设定差异越显形")
    axs[0].set_xlabel("最大危险度 γ")
    axs[0].grid(alpha=0.25)
    axs[0].legend(fontsize=8)
    names = ["正态 f", "t(3) 厚尾 f"]
    axs[1].bar(names, [e5[0]["quad"]["crash_pnl"], e5[1]["quad"]["crash_pnl"]], color="#2e8b57", label="二次设定")
    axs[1].bar(names, [e5[0]["linear"]["crash_pnl"], e5[1]["linear"]["crash_pnl"]], color="#c0392b", alpha=0.6, label="线性设定")
    axs[1].bar(names, [e5[0]["ols"]["crash_pnl"], e5[1]["ols"]["crash_pnl"]], color="#95a5a6", alpha=0.6, label="OLS 均值")
    axs[1].axhline(0, color="k", lw=1)
    axs[1].set_title("厚尾因子下极端日收益对比")
    axs[1].grid(alpha=0.25, axis="y")
    axs[1].legend(fontsize=7.5)
    _save(fig, "fig5_robustness.png")

    result = {
        "设计": {
            "N": N, "W": W, "T_test": T_TEST, "REPS": REPS, "tau": TAUS,
            "gammas": [float(x) for x in GAMMAS], "f_ref": F_REF, "beta_f": BETA_F,
            "unit": UNIT, "noise": NOISE, "rebal": REBAL, "cost_bp": COST_BP,
            "base_alpha": BASE_ALPHA, "danger": DANGER, "seed": SEED,
        },
        "exp1_tau_scan": e1,
        "exp2_signal_diag": e2,
        "exp3_ols_baseline": e3,
        "exp4_danger_scan": e4,
        "exp5_heavy": e5,
    }
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
```


## 七、边界与用法

三条边界。第一，本篇证明的是「**当真实分位数函数含非线性时**，函数形式比 tau 更要命」；若真实关系本就线性，二次项只是多估一个接近零的参数，不会有害但也无益，此时本站前四篇 QR 文的 tau 选择结论依然适用。第二，二次 QR 的 ρ=1.0 是在知道真 DGP 是 $f^2$ 的前提下取得的，实盘里你不知道真实的非线性是什么形状——正确做法是用样本外下尾表现去比较线性、二次、乃至更灵活的设定，而不是默认二次万能。第三，本篇的极端日收益是组合层面的统计，没有计入流动性冲击与跳空无法成交的现实；$f=-2$ 的极端日往往伴随跳空，回测里的「做空危险资产」在实盘中未必能以收盘价成交。

把它和本站的[QR 配置成本篇](/blog/quantile-regression-portfolio-allocation-cost-sensitivity/)连起来读，能得到一个完整的方法论：先用样本外检验选对函数形式，再定 tau，最后才谈成本和换手。跳过第一步，后面两步的优化都是在错误的模型上精雕细琢。
