---
title: "从风险中性到物理测度：定价核风险价格把 8% 漂移压成 1%，期权隐含收益为何不能当预测"
description: "定价核风险价格 0.35、波动率 20% 的标的，物理漂移 8% 在风险中性测度下只剩 1%。二十万条路径对拍显示两个测度下亏损概率分别为 37.96% 与 52.08%；期权反推的风险中性均值 101.0058 与远期 101.0050 一致，却比物理期望收益低 7.32 个百分点，二十年累积差扩大到 373 个百分点。"
publishDate: '2026-12-09T22:25:00Z'
tags:
  - 量化
  - 衍生品
  - 资产定价
  - Python
language: zh
difficulty: advanced
image: /images/pricing-kernel-implied-drift-decomposition/fig1_kernel_decomposition.png
---

期权隐含波动率被当成未来波动的预测已经饱受批评，但另一个更隐蔽的误用更常见：把期权价格反推出来的隐含漂移或远期收益，直接当作标的未来收益的预测。这种做法在数学上混淆了两个测度。风险中性测度是为定价服务的计价工具，物理测度才是真实世界收益的分布。连接两者的是定价核中的风险厌恶参数。本文用一个可复现实验把这条链路拆开：风险价格如何决定漂移差，期权数据究竟能反推出什么，以及从历史收益估计风险价格时为什么会失真。

## 一、漂移分解：无风险利率加风险补偿

设现价 100，无风险利率 3%，股息率 2%，年化波动率 20%。无套利要求风险中性漂移等于利率减股息，也就是 1%。若定价核的风险价格为 0.35，标的的物理漂移等于风险中性漂移加波动率乘风险价格，即 1% 加 7%，得到 8%。这个恒等式不是模型选择，而是测度变换的直接结果：风险资产之所以有高于无风险利率的期望收益，正是因为它承担了定价核所惩罚的风险。

![图1 定价核风险价格与漂移分解](/images/pricing-kernel-implied-drift-decomposition/fig1_kernel_decomposition.png)

把风险价格从 0 调到 0.15、0.35、0.60，物理漂移依次是 1%、4%、8%、13%，而风险中性漂移始终钉在 1%。这说明期权价格里根本看不到风险价格的变化：只要利率和股息不变，风险中性漂移不变，期权报价可以完全一样，真实世界的期望收益却相差 12 个百分点。任何声称只靠期权链就能预测未来收益的方法，都必须额外说明它从哪里得到了风险价格。

直观上可以把定价核理解成一个状态权重：坏状态里消费边际效用高，定价核取值大，于是坏状态的概率在风险中性测度里被放大。风险价格衡量的是这个放大有多强。它对期权定价的影响已经通过风险中性漂移与利率的关系被吸收，对真实收益预测的影响却完全留在物理测度里。这也是为什么同一个模型可以完美拟合期权链，却对下一年的收益分布只字未提。

## 二、同一资产、两个测度：二十万条路径对拍

用固定种子各生成二十万条一年期路径。物理测度下的平均简单收益是 8.46%，与理论值 8.33% 对得上；风险中性测度下是 0.98%，与理论值 1.005% 对得上。差异不是抽样噪声，而是两个分布的中心根本不同。更值得注意的是亏损概率：物理测度下 37.96%，风险中性测度下反而有 52.08%。

![图2 物理测度与风险中性测度的收益分布](/images/pricing-kernel-implied-drift-decomposition/fig2_measure_distributions.png)

风险中性亏损概率超过一半并不矛盾。年化 1% 的漂移低于方差半项 2%，所以风险中性对数漂移为负，分布的众数落在负收益区域。这正是风险中性分布的用途：它把状态价格揉进概率，让每个状态的价格等于期望折现，而不是描述真实发生频率。把这种分布的中位数或众数当成对未来行情的预测，会得到比远期收益还要悲观的数字。

## 三、期权能反推出什么：风险中性密度与远期

用布莱克公式生成行权价 20 到 350 的看涨报价，再用 Breeden-Litzenberger 关系对价格求二阶差分得到隐含密度。积分得到的风险中性均值是 101.0058，与理论远期 101.0050 几乎完全一致，换算成一年简单收益是 1.0050%。同一批路径给出的物理期望收益是 8.3287%，用期权隐含均值当预测会低估 7.32 个百分点。

![图3 风险中性看涨报价与隐含密度](/images/pricing-kernel-implied-drift-decomposition/fig3_implied_density.png)

隐含密度的众数只有 95，物理测度下的中位数是 106.18。两者相差十一个点，却各自在自己的测度里正确。这提醒我们，即便从期权链精确恢复了整条风险中性密度，得到的仍然是一个计价分布。真正的物理量，比如未来价格的中位数、亏损概率、期望收益，都必须显式给出定价核的风险价格才能换算。

数值上还有一个容易踩的坑：二阶差分对行权价间距很敏感，间距取 0.5 时积分均值与远期只差约 0.0001，间距放大到 2 之后尾部截断会明显压低均值。实盘期权链的行权价间距通常不均匀，直接做二阶差分前必须先插值到统一网格，并且始终用远期价格做自检。这里能对齐到小数点后四位，靠的是足够宽的报价范围和统一的网格，而不是密度估计本身有多神奇。

## 四、期限越长，误用作预测越危险

把期限拉到 1、5、10、20 年。期权隐含的累积收益分别是 1.005%、5.127%、10.517%、22.140%，物理期望累积收益是 8.329%、49.182%、122.554%、395.303%。一年差 7.32 个百分点，二十年差到 373 个百分点，原因是复利把漂移差指数化。与此同时，风险中性亏损概率从 51.99% 升到 58.85%，物理测度下却从 38.21% 降到 8.99%，方向完全相反。

![图4 期限拉长如何放大两个测度的差距](/images/pricing-kernel-implied-drift-decomposition/fig4_horizon_compounding.png)

需要说清楚方向性：本文设的是正风险价格，所以隐含收益系统性低估物理期望。若某类资产的风险价格为负，比如具备避险属性的资产，隐含收益反而会高估未来收益。因此更准确的结论不是隐含收益一定偏低，而是隐含收益里根本没有风险价格这一项，偏差的方向和大小完全由定价核决定。

## 五、风险价格能估准吗：短样本的衰减

构造 60 个资产，真实波动率从 10% 到 45%，风险价格恒为 0.35，再叠加与波动率正交的个体阿尔法。对每个资产抽取 60、252、1260 个交易日的收益，估计年化均值与波动率，再横截面回归超额均值对估计波动率。120 次重复下，斜率均值分别是 0.239、0.338、0.345，斜率标准差是 0.856、0.402、0.177。用真实波动率回归时，对应斜率是 0.244、0.335、0.345。

![图5 短样本下风险价格估计的衰减](/images/pricing-kernel-implied-drift-decomposition/fig5_risk_price_estimation.png)

三个月样本给出的平均风险价格只有真值的三分之二，单次估计的标准差却接近 0.86，完全不可用；五年样本才把斜率拉回 0.345，标准差仍有 0.177。关键在于年化均值把日度噪声放大了 252 倍，波动率估计误差又进入回归自变量，形成典型的测量误差衰减。这说明风险价格必须从长样本或跨资产面板里估，而且必须同时报告估计量的离散程度，不能给一个点估计就据此调整期权隐含预测。

## 边界与结论

实验采用常数利率、常数波动率和对数正态定价核，没有处理随机波动率、跳跃与状态依赖的风险价格。现实中标的的部分特质风险可以不定价，风险价格也可能随周期变化，这些都会让简化的恒等式变成近似。但核心机制不会改变：期权只能给出风险中性分布，物理漂移需要额外的风险价格输入。

三条结论值得记住。第一，1% 的风险中性漂移与 8% 的物理漂移可以同时成立，差别来自定价核中的风险补偿，不是谁算错了。第二，期权隐含均值与远期严格一致，本文反推出 101.0058 对 101.0050，因此它天然不含风险溢价，不能当未来收益预测。第三，风险价格靠短样本估计会被衰减和噪声双重伤害，60 天样本平均只估出 0.239，五年样本才接近 0.345；在做任何测度转换之前，先检查这个输入是否可靠。

```python
# -*- coding: utf-8 -*-
"""Pricing-kernel drift decomposition experiment.

Single deterministic data source: kernel risk price, Monte Carlo measure
comparison, option-implied risk-neutral density, horizon compounding and
short-sample risk price estimation. Writes five figures and results.json.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "pricing-kernel-implied-drift-decomposition")
os.makedirs(_OUT, exist_ok=True)

S0 = 100.0
R = 0.03
DIV = 0.02
SIG = 0.20
ETA_TRUE = 0.35
MU_Q = R - DIV
MU_P = MU_Q + SIG * ETA_TRUE
T = 1.0
N_PATHS = 200000


def mc_terminal(mu, sigma, n, seed, t=T):
    z = np.random.default_rng(seed).normal(size=n)
    log_ret = (mu - 0.5 * sigma ** 2) * t + sigma * np.sqrt(t) * z
    return np.exp(log_ret) - 1.0


def bs_call(F, K, sigma, t, r):
    v = sigma * np.sqrt(t)
    d1 = (np.log(F / K) + 0.5 * sigma ** 2 * t) / v
    d2 = d1 - v
    return np.exp(-r * t) * (F * norm.cdf(d1) - K * norm.cdf(d2))


def exp1_decomposition():
    etas = np.array([0.0, 0.15, ETA_TRUE, 0.60])
    physical = MU_Q + SIG * etas
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(etas))
    ax.bar(x, np.full(len(etas), MU_Q), color="#3b6ea8", label="risk-neutral base r-q")
    ax.bar(x, SIG * etas, bottom=MU_Q, color="#b03a3a", label="kernel premium sigma*eta")
    ax.set_xticks(x, [f"{e:.2f}" for e in etas])
    ax.set_xlabel("Kernel risk price eta")
    ax.set_ylabel("Annual drift")
    ax.set_title("Physical drift = (r-q) + sigma times risk price")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_kernel_decomposition.png"), dpi=150)
    plt.close(fig)
    return {"risk_neutral_drift": MU_Q, "eta_true": ETA_TRUE,
            "physical_drift": MU_P,
            "risk_premium": SIG * ETA_TRUE,
            "gap_pp": 100.0 * (MU_P - MU_Q),
            "physical_by_eta": [float(v) for v in physical]}


def exp2_measure_comparison():
    ret_p = mc_terminal(MU_P, SIG, N_PATHS, seed=91001)
    ret_q = mc_terminal(MU_Q, SIG, N_PATHS, seed=91002)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    bins = np.linspace(-0.5, 0.8, 90)
    ax.hist(ret_p, bins=bins, density=True, alpha=0.55, color="#3b6ea8", label="physical P")
    ax.hist(ret_q, bins=bins, density=True, alpha=0.55, color="#b03a3a", label="risk-neutral Q")
    ax.axvline(np.exp(MU_P) - 1, color="#3b6ea8", ls="--", lw=1.5)
    ax.axvline(np.exp(MU_Q) - 1, color="#b03a3a", ls="--", lw=1.5)
    ax.set_xlabel("One-year simple return")
    ax.set_ylabel("Density")
    ax.set_title("Same asset, two measures, different expected returns")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_measure_distributions.png"), dpi=150)
    plt.close(fig)
    return {"mc_physical_return": float(np.mean(ret_p)),
            "theory_physical_return": float(np.exp(MU_P) - 1),
            "mc_riskneutral_return": float(np.mean(ret_q)),
            "theory_riskneutral_return": float(np.exp(MU_Q) - 1),
            "loss_prob_physical": float(np.mean(ret_p < 0)),
            "loss_prob_riskneutral": float(np.mean(ret_q < 0))}


def exp3_option_implied_density():
    strikes = np.arange(20.0, 350.1, 0.5)
    F = S0 * np.exp((R - DIV) * T)
    call = np.array([bs_call(F, float(K), SIG, T, R) for K in strikes])
    h = strikes[1] - strikes[0]
    second = np.zeros_like(strikes)
    second[1:-1] = (call[2:] - 2 * call[1:-1] + call[:-2]) / h ** 2
    density = np.exp(R * T) * second
    keep = (strikes >= 25) & (strikes <= 345) & (density > 0)
    kk, dd = strikes[keep], density[keep]
    implied_mean = float(np.sum(kk * dd) / np.sum(dd))
    implied_simple = implied_mean / S0 - 1.0
    mode = float(kk[int(np.argmax(dd))])
    physical_median = float(S0 * np.exp((MU_P - 0.5 * SIG ** 2) * T))
    theoretical_q_mean = float(F)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    axes[0].plot(strikes, call, color="#3b6ea8", lw=1.8)
    axes[0].set_xlabel("Strike")
    axes[0].set_ylabel("Call price")
    axes[0].set_title("Risk-neutral call prices")
    axes[0].grid(alpha=0.2)
    axes[1].plot(kk, dd, color="#b03a3a", lw=1.8)
    axes[1].axvline(implied_mean, color="#3b6ea8", ls="--", label="implied mean")
    axes[1].axvline(physical_median, color="0.3", ls=":", label="physical median")
    axes[1].set_xlabel("Strike")
    axes[1].set_ylabel("Breeden-Litzenberger density")
    axes[1].set_title("Option-implied density")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_implied_density.png"), dpi=150)
    plt.close(fig)
    return {"forward": theoretical_q_mean,
            "implied_mean_from_density": implied_mean,
            "implied_simple_return": implied_simple,
            "forward_simple_return": float(np.exp(MU_Q * T) - 1),
            "physical_expected_return": float(np.exp(MU_P * T) - 1),
            "forecast_gap_pp": 100.0 * (np.exp(MU_P * T) - 1 - implied_simple),
            "density_mode": mode,
            "physical_median": physical_median}


def exp4_horizon():
    horizons = np.array([1.0, 5.0, 10.0, 20.0])
    implied = np.exp(MU_Q * horizons) - 1.0
    physical = np.exp(MU_P * horizons) - 1.0
    loss_q = norm.cdf(-(MU_Q - 0.5 * SIG ** 2) * np.sqrt(horizons) / SIG)
    loss_p = norm.cdf(-(MU_P - 0.5 * SIG ** 2) * np.sqrt(horizons) / SIG)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    axes[0].plot(horizons, implied, "o-", color="#b03a3a", label="option-implied")
    axes[0].plot(horizons, physical, "s-", color="#3b6ea8", label="physical expectation")
    axes[0].set_xlabel("Horizon (years)")
    axes[0].set_ylabel("Cumulative simple return")
    axes[0].set_title("Compounding widens the gap")
    axes[0].legend(frameon=False, fontsize=9)
    axes[0].grid(alpha=0.2)
    axes[1].plot(horizons, loss_q, "o-", color="#b03a3a", label="under Q")
    axes[1].plot(horizons, loss_p, "s-", color="#3b6ea8", label="under P")
    axes[1].set_xlabel("Horizon (years)")
    axes[1].set_ylabel("Probability of loss")
    axes[1].set_title("Risk-neutral loss odds can exceed 50 percent")
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_horizon_compounding.png"), dpi=150)
    plt.close(fig)
    return {"horizons": [float(v) for v in horizons],
            "implied_cumulative": [float(v) for v in implied],
            "physical_cumulative": [float(v) for v in physical],
            "loss_prob_q": [float(v) for v in loss_q],
            "loss_prob_p": [float(v) for v in loss_p],
            "gap_1y_pp": 100.0 * float(physical[0] - implied[0]),
            "gap_20y_pp": 100.0 * float(physical[-1] - implied[-1])}


def exp5_estimation():
    n_assets = 60
    reps = 120
    sigmas = np.linspace(0.10, 0.45, n_assets)
    rng = np.random.default_rng(20261210)
    alphas = rng.normal(0.0, 0.01, n_assets)
    sdev = sigmas - np.mean(sigmas)
    alphas = alphas - sdev * (np.dot(sdev, alphas) / np.dot(sdev, sdev))
    true_mu = MU_Q + ETA_TRUE * sigmas + alphas
    sample_sizes = [60, 252, 1260]
    slope_hat = {str(n): [] for n in sample_sizes}
    slope_truevol = {str(n): [] for n in sample_sizes}
    r2_hat = {str(n): [] for n in sample_sizes}
    example_x, example_y = None, None
    for n in sample_sizes:
        for _ in range(reps):
            daily = rng.normal((true_mu - 0.5 * sigmas ** 2) / 252.0,
                               sigmas / np.sqrt(252.0), (n, n_assets))
            sig_hat = daily.std(axis=0, ddof=1) * np.sqrt(252.0)
            mu_hat = daily.mean(axis=0) * 252.0 + 0.5 * sig_hat ** 2
            y = mu_hat - MU_Q
            x1 = sig_hat - np.mean(sig_hat)
            x2 = sigmas - np.mean(sigmas)
            b1 = float(np.dot(x1, y) / np.dot(x1, x1))
            b2 = float(np.dot(x2, y) / np.dot(x2, x2))
            yhat = np.mean(y) + b1 * x1
            r2 = float(1.0 - np.sum((y - yhat) ** 2) / np.sum((y - np.mean(y)) ** 2))
            slope_hat[str(n)].append(b1)
            slope_truevol[str(n)].append(b2)
            r2_hat[str(n)].append(r2)
            if n == 252 and example_x is None:
                example_x, example_y = sig_hat, y
    summary = {str(n): {
        "mean_slope": float(np.mean(slope_hat[str(n)])),
        "sd_slope": float(np.std(slope_hat[str(n)], ddof=1)),
        "mean_slope_with_true_vol": float(np.mean(slope_truevol[str(n)])),
        "mean_r2": float(np.mean(r2_hat[str(n)])),
    } for n in sample_sizes}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    axes[0].scatter(example_x, example_y, s=18, alpha=0.6, color="#3b6ea8")
    xx = np.linspace(0.08, 0.48, 50)
    axes[0].plot(xx, summary["252"]["mean_slope"] * (xx - np.mean(sigmas))
                 + float(np.mean(example_y)), color="#b03a3a", lw=1.5)
    axes[0].set_xlabel("Estimated volatility")
    axes[0].set_ylabel("Estimated excess mean over r-q")
    axes[0].set_title("One 252-day cross-section")
    axes[0].grid(alpha=0.2)
    keys = ["60", "252", "1260"]
    axes[1].bar(keys, [summary[k]["mean_slope"] for k in keys], color="#3b6ea8")
    axes[1].axhline(ETA_TRUE, color="#b03a3a", ls="--", label="true eta")
    axes[1].set_xlabel("Sample days")
    axes[1].set_ylabel("Mean estimated risk price")
    axes[1].set_title("Volatility noise attenuates eta")
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_risk_price_estimation.png"), dpi=150)
    plt.close(fig)
    return {"true_eta": ETA_TRUE, "assets": n_assets, "replications": reps,
            "by_sample": summary,
            "attenuation_60": ETA_TRUE - summary["60"]["mean_slope"],
            "attenuation_1260": ETA_TRUE - summary["1260"]["mean_slope"]}


def main():
    results = {
        "exp1_decomposition": exp1_decomposition(),
        "exp2_measure_comparison": exp2_measure_comparison(),
        "exp3_option_implied_density": exp3_option_implied_density(),
        "exp4_horizon": exp4_horizon(),
        "exp5_estimation": exp5_estimation(),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```

