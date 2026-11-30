---
title: "天气指数期权与季节温度模型：HDD 正态近似为何几乎无损，CDD 右尾与日间持续性却把定价打歪"
description: "用季节均值回复温度过程生成冬季 HDD 与夏季 CDD 累积指数。实测 HDD 分布接近正态、正态定价误差不到 4%，但 CDD 右尾被低估 60%；把日间持续性误设为独立同分布时，尾部看涨价格从 4.16 塌到 0.0003。"
publishDate: '2026-11-30T12:55:00Z'
tags:
  - 量化
  - 衍生品
  - 天气指数
  - Python
language: zh
difficulty: advanced
image: /images/weather-hdd-cdd-seasonal-option/fig2_hdd_distribution.png
---

天气衍生品最反直觉的地方，是它的标的不是价格，而是一段时间的天气累加。北美天然气取暖季常挂靠 HDD，夏季电力负荷常挂靠 CDD；指数本身没有可交易现货，无法像股票那样复制对冲，定价完全依赖对温度随机过程的假设。常见的朴素做法是：估一个季节均值，再把整季日温度当成独立正态，于是累积指数也是正态，期权直接套 Black 式正态公式。本文用一次可复现的数值实验检验这个做法到底错在哪里。结论先放在前面：冬季 HDD 的正态近似意外地好，灾难出在夏季 CDD 的右尾和日间持续性被抹掉这两个地方。

## 一、温度过程：季节漂移加 OU 残差

设定日温度等于一条确定性季节曲线加上一个均值回复残差。季节曲线取全年 10 度中线、振幅 12 度，最冷日落在第 15 天附近；残差服从离散 OU，日衰减系数 0.78，创新标准差 2.6 度。于是残差的平稳标准差是 2.6 除以根号下 1 减 0.78 平方，等于 4.1548 度，理论一阶自相关就是 0.78。冬季窗口取 11 月初到次年 3 月底共 151 天，夏季窗口取 6 月初到 9 月底共 122 天。

![图1 季节温度路径与季节均值](/images/weather-hdd-cdd-seasonal-option/fig1_temperature_season.png)

单条模拟路径的残差标准差是 3.9657 度，一阶自相关 0.7516，与理论 0.78 很接近；季节曲线在冬季给出 1.1054 度的均值、夏季给出 19.6268 度的均值。这里已经埋下第一个要点：日温度不是独立的，冷几天之后大概率还是冷几天。累积指数是 151 个高度相关日温度的函数，它的方差不只取决于单日方差，还取决于相关性加权的整段热噪声。

实验里所有数字都来自同一个固定种子的脚本，季节曲线、路径生成、期权定价和估计窗口共用一套参数，正文不另行手算。这样做的原因不是形式主义：天气合约常常以整季为标的，任何一处口径不一致，比如折现期限按 151 天还是按自然年算，都会让看似微小的误差在虚值价格上被放大。值得注意的是 CDD 的基准温度这里也取 18 度，与 HDD 对称；某些市场用 24 度作为制冷基准，换基准会同时改变均值和偏度，不能直接套用本文的绝对价格，但定性结论仍然成立。

## 二、累积指数的分布：HDD 对称，CDD 右偏

冬季 HDD 定义为每日 max(18 减温度, 0) 的季节求和，夏季 CDD 定义为 max(温度减 18, 0) 的求和。五万条路径下，HDD 均值 2550.96，标准差 142.42，偏度只有 0.0077，超额峰度负 0.0112；它的一百分位 2221.10 对正态预测 2219.65，九十九百分位 2886.37 对正态预测 2882.28。也就是说，对 HDD 这个指数，矩匹配正态几乎把整条分布画对了。

![图2 HDD 与 CDD 累积指数分布](/images/weather-hdd-cdd-seasonal-option/fig2_hdd_distribution.png)

CDD 就不是同一幅图景。均值 345.34，标准差 89.74，偏度 0.2902，超额峰度 0.0397；九十九百分位 571.39，比正态的 554.09 高出 17.3。原因是零下截断把冬季负温度压成同一个零，而夏季正温度没有对称的上界，热浪会累加成很长的右尾。这也提醒我们：不要把天气指数的偏度当成固定先验，冷指数和热指数的形状由截断方向决定。

分位数差异只有十几点，看起来不大，但期权关心的是超过行权价之后的期望损失，而不是分布中某个点的密度。尾部定价对分布的敏感度远高于分位数检验，这也是为什么统计检验常常判定正态可用、而交易台却发现虚值报价总是亏钱。对卖方而言，真正要盯的是条件超额损失，不是偏度这个词本身；对买方而言，HDD 的对称形状意味着价差结构与正态定价基本吻合，跨行权价的相对价值比绝对模型风险更值得研究。

## 三、期权定价：平价附近看不出问题，尾部才见分晓

用无风险利率 3% 折现，把四个行权价设在均值减一倍标准差、均值、均值加一倍标准差、均值加两倍标准差，再用同一批路径做蒙特卡洛，与矩匹配正态公式对拍。HDD 看涨在四个点分别是 152.31 对 152.38、56.14 对 56.12、11.7406 对 11.7193、1.2364 对 1.1943；相对误差从负 0.046% 到正 3.53%。如果只在平价附近报价，正态模型看起来完全可用。

![图3 HDD 与 CDD 看涨期权的模拟价与正态价](/images/weather-hdd-cdd-seasonal-option/fig3_hdd_call_pricing.png)

CDD 看涨的误差就不可忽略了：均值减一倍标准差处 95.15 对 96.24 还算接近，均值处 35.50 对 35.44 也几乎一致，但均值加一倍标准差处 8.3896 对 7.4018，低估 13.35%；均值加两倍标准差处 1.2065 对 0.7543，低估 59.95%。这不是波动率估错，因为两边用的是同一个标准差；差异全部来自右尾形状。实践中若只拿平值隐含波动率外推虚值天气期权，卖方的尾部风险会被系统性低估。

## 四、持续性误设：把相关日当成独立日，尾部价差四个数量级

更危险的误设是只匹配单日边际分布，却把 151 天当成独立抽样。此时单日标准差仍然取 4.1548 度，但整季 HDD 标准差只有 51.04，而真实 OU 路径给出 142.42，比值 2.7902。根源是相关和方差膨胀：正自相关让冷异常连续出现，累积指数的方差被放大约九倍。

![图4 独立日与 OU 日的累积指数密度对比](/images/weather-hdd-cdd-seasonal-option/fig4_persistence_misspec.png)

把行权价设在真实分布均值加 1.5 倍标准差，即 2764.59，真实 OU 路径的看涨价是 4.1576，独立日模型只有 0.000331，低估幅度达到 99.992%。这是一个纯粹由相关性结构造成的错误，任何只校准边际分布的流程都看不见它。风控含义也很直接：天气指数期权的尾部保证金不能用日波动乘以天数的平方根来拍，必须把持续性写进路径模型。

## 五、暖冬与短数据窗：方向相反的两个指数，同一种估计风险

固定上一节的行权价，把整段温度统一抬高 0、1、2 度。HDD 看涨从 27.94 掉到 3.65 再到 0.19，CDD 看涨从 18.31 升到 59.88 再到 132.86。同一气候冲击对冷、热合约的方向相反，持有单边尾部头寸的组合因此天然带有气候方向暴露。

![图5 暖冬情景与历史窗口长度对定价的影响](/images/weather-hdd-cdd-seasonal-option/fig5_warming_window_risk.png)

温度均值还要从历史估计，而持续性会大幅降低有效样本量。用 30 年、10 年、3 年冬季样本反复估均值，均值的抽样标准差分别是 0.1788、0.3047、0.5369 度；把估计误差直接折算成固定行权价的定价波动，标准差是 0.0547、0.0932、0.1642。三年窗口下均值误差超过半度，足以让虚值合约报价产生可见漂移。这里没有把估计误差伪装成模型误差：升温情景是趋势冲击，短窗口结果是估计噪声，两者在风控台账里必须分开记。

## 边界与结论

本文的模型只有一条季节曲线加一个线性 OU，没有包含降水、湿度、城市热岛和预报集合，也没有考虑指数结算规则里的缺失日处理。因此它的用途是拆解定价误差来源，而不是给出某个交易所合约的真实公允价值。工程上若要落地，还需把模拟天数与交易所结算日历逐一对齐，并把缺失日补全规则写进路径生成，否则季节窗口差一两天就足以改变虚值合约的尾部概率。另外，折现在这里使用常数无风险利率；真实市场短端利率曲线与指数结算日之间还有期限错配，但这一阶影响远小于持续性和截断效应。可带走的三条结论是：冬季 HDD 在矩匹配下接近正态，平值附近不必强行引入复杂分布；夏季 CDD 有实打实的右尾，虚值卖方不能用正态价；最致命的错误往往是抹掉日间持续性，它能在几乎相同的边际分布下把尾部价格压低几个数量级。下一步若要把这套框架推到真实合约，应把季节项改成傅里叶基、把残差换成带状态切换的 OU，并用历史预报误差而不是实现温度来校准条件分布。

```python
# -*- coding: utf-8 -*-
"""天气指数期权实验的唯一数值来源：季节均值回复温度路径、HDD/CDD 累积指数、
正态近似对照、持续性误设、暖冬情景与短样本估计误差。运行会现场生成数据、
画 5 张图到 public/images/weather-hdd-cdd-seasonal-option/ 并写 results.json。"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 20261130
BASE = 10.0
AMP = 12.0
PHASE = 15.0
PHI = 0.78
SIGMA = 2.6
RATE = 0.03
WINTER = np.concatenate([np.arange(304, 365), np.arange(0, 90)])
SUMMER = np.arange(151, 273)
_OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "public", "images", "weather-hdd-cdd-seasonal-option")
os.makedirs(_OUT, exist_ok=True)


def seasonal(day):
    return BASE - AMP * np.cos(2.0 * np.pi * (day - PHASE) / 365.0)


def draw_days(days, n, phi=PHI, sigma=SIGMA, warm=0.0, seed=SEED):
    rg = np.random.default_rng(seed)
    x = np.zeros(n)
    out = np.empty((len(days), n))
    for i, d in enumerate(days):
        x = phi * x + sigma * rg.standard_normal(n)
        out[i] = seasonal(d) + warm + x
    return out


def normal_price(mean, sd, strike, tau):
    # sd 是到期指数分布的标准差（已含时间维度），不能再乘 sqrt(tau)
    d = (mean - strike) / sd
    return np.exp(-RATE * tau) * ((mean - strike) * _ndtr(d) + sd * _npdf(d))


def _npdf(x):
    return np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)


def _ndtr(x):
    return 0.5 * (1.0 + np.vectorize(_erf)(x / np.sqrt(2.0)))


def _erf(x):
    from math import erf
    return erf(float(x))


def mc_price(index, strike, tau):
    return float(np.exp(-RATE * tau) * np.mean(np.maximum(index - strike, 0.0)))


def exp1():
    days = np.arange(365)
    path = draw_days(days, 1, seed=SEED)[:, 0]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(days, path, lw=1.0, color="#3b6ea8", label="Simulated temperature")
    ax.plot(days, seasonal(days), lw=1.8, color="#d98b3a", label="Seasonal mean")
    ax.axhline(BASE, color="#888888", ls="--", lw=1)
    ax.set_xlabel("Day of year")
    ax.set_ylabel("Temperature (C)")
    ax.set_title("Seasonal mean-reverting temperature process")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_temperature_season.png"), dpi=150)
    plt.close(fig)
    resid = path - seasonal(days)
    ac1 = float(np.corrcoef(resid[:-1], resid[1:])[0, 1])
    return {
        "summer_mean": float(np.mean(seasonal(SUMMER))),
        "winter_mean": float(np.mean(seasonal(WINTER))),
        "resid_sd": float(np.std(resid, ddof=1)),
        "resid_lag1": ac1,
        "theoretical_sd": float(SIGMA / np.sqrt(1 - PHI ** 2)),
        "theory_lag1": PHI,
    }


def exp2():
    temps = draw_days(WINTER, 50000, seed=SEED + 1)
    hdd = np.maximum(18.0 - temps, 0.0).sum(axis=0)
    mean, sd = float(hdd.mean()), float(hdd.std(ddof=1))
    skew = float(np.mean(((hdd - mean) / sd) ** 3))
    kurt = float(np.mean(((hdd - mean) / sd) ** 4) - 3.0)
    summer = draw_days(SUMMER, 50000, seed=SEED + 3)
    cdd = np.maximum(summer - 18.0, 0.0).sum(axis=0)
    cmean, csd = float(cdd.mean()), float(cdd.std(ddof=1))
    cskew = float(np.mean(((cdd - cmean) / csd) ** 3))
    ckurt = float(np.mean(((cdd - cmean) / csd) ** 4) - 3.0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    axes[0].hist(hdd, bins=70, density=True, color="#8ba9c8", alpha=0.75,
                 label="OU winter HDD")
    xs = np.linspace(mean - 4 * sd, mean + 4 * sd, 200)
    axes[0].plot(xs, _npdf((xs - mean) / sd) / sd, color="#b03a3a", lw=1.6,
                 label="Matched normal")
    axes[0].set_xlabel("Winter HDD index")
    axes[0].set_title("HDD distribution")
    axes[0].legend(frameon=False)
    axes[1].hist(cdd, bins=70, density=True, color="#a8c6a1", alpha=0.75,
                 label="OU summer CDD")
    xs2 = np.linspace(cmean - 4 * csd, cmean + 4 * csd, 200)
    axes[1].plot(xs2, _npdf((xs2 - cmean) / csd) / csd, color="#b03a3a", lw=1.6,
                 label="Matched normal")
    axes[1].set_xlabel("Summer CDD index")
    axes[1].set_title("CDD distribution")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.set_ylabel("Density")
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_hdd_distribution.png"), dpi=150)
    plt.close(fig)
    return {
        "mean": mean, "sd": sd, "skew": skew, "excess_kurtosis": kurt,
        "q01": float(np.quantile(hdd, 0.01)),
        "q99": float(np.quantile(hdd, 0.99)),
        "normal_q01": float(mean - 2.326347874 * sd),
        "normal_q99": float(mean + 2.326347874 * sd),
        "cdd_mean": cmean, "cdd_sd": csd, "cdd_skew": cskew,
        "cdd_excess_kurtosis": ckurt,
        "cdd_q99": float(np.quantile(cdd, 0.99)),
        "cdd_normal_q99": float(cmean + 2.326347874 * csd),
    }


def exp3():
    temps = draw_days(WINTER, 50000, seed=SEED + 1)
    hdd = np.maximum(18.0 - temps, 0.0).sum(axis=0)
    mean, sd = float(hdd.mean()), float(hdd.std(ddof=1))
    tau = len(WINTER) / 365.0
    rows = []
    strikes = [mean - sd, mean, mean + sd, mean + 2 * sd]
    for k in strikes:
        rows.append({"strike": float(k), "mc": mc_price(hdd, k, tau),
                     "normal": float(normal_price(mean, sd, k, tau))})
    rel = [(r["mc"] / r["normal"] - 1) if r["normal"] > 0 else None for r in rows]
    summer = draw_days(SUMMER, 50000, seed=SEED + 3)
    cdd = np.maximum(summer - 18.0, 0.0).sum(axis=0)
    cmean, csd = float(cdd.mean()), float(cdd.std(ddof=1))
    ctau = len(SUMMER) / 365.0
    crows = []
    for k in [cmean - csd, cmean, cmean + csd, cmean + 2 * csd]:
        crows.append({"strike": float(k), "mc": mc_price(cdd, k, ctau),
                      "normal": float(normal_price(cmean, csd, k, ctau))})
    crel = [(r["mc"] / r["normal"] - 1) if r["normal"] > 0 else None for r in crows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    axes[0].plot([r["strike"] for r in rows], [r["mc"] for r in rows], "o-",
                 color="#3b6ea8", label="Simulation")
    axes[0].plot([r["strike"] for r in rows], [r["normal"] for r in rows], "s--",
                 color="#b03a3a", label="Normal (MM)")
    axes[0].set_title("HDD calls")
    axes[0].set_xlabel("Strike (HDD)")
    axes[1].plot([r["strike"] for r in crows], [r["mc"] for r in crows], "o-",
                 color="#3b6ea8", label="Simulation")
    axes[1].plot([r["strike"] for r in crows], [r["normal"] for r in crows], "s--",
                 color="#b03a3a", label="Normal (MM)")
    axes[1].set_title("CDD calls")
    axes[1].set_xlabel("Strike (CDD)")
    for ax in axes:
        ax.set_ylabel("Discounted call price")
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_hdd_call_pricing.png"), dpi=150)
    plt.close(fig)
    return {"rows": rows, "rel_diff": rel, "mean": mean, "sd": sd,
            "cdd_rows": crows, "cdd_rel_diff": crel, "cdd_mean": cmean, "cdd_sd": csd}


def exp4():
    temps = draw_days(WINTER, 50000, seed=SEED + 1)
    hdd_ou = np.maximum(18.0 - temps, 0.0).sum(axis=0)
    sd_stationary = SIGMA / np.sqrt(1 - PHI ** 2)
    temps_iid = draw_days(WINTER, 50000, phi=0.0, sigma=sd_stationary, seed=SEED + 2)
    hdd_iid = np.maximum(18.0 - temps_iid, 0.0).sum(axis=0)
    sd_ou, sd_iid = float(hdd_ou.std(ddof=1)), float(hdd_iid.std(ddof=1))
    k = float(np.mean(hdd_ou) + 1.5 * sd_ou)
    tau = len(WINTER) / 365.0
    p_ou, p_iid = mc_price(hdd_ou, k, tau), mc_price(hdd_iid, k, tau)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(hdd_iid, bins=70, density=True, alpha=0.6, color="#6f9e8a", label="iid days")
    ax.hist(hdd_ou, bins=70, density=True, histtype="step", lw=1.8,
            color="#3b6ea8", label="OU days")
    ax.axvline(k, color="#b03a3a", ls="--", lw=1.4, label="Strike")
    ax.set_xlabel("Winter HDD index")
    ax.set_ylabel("Density")
    ax.set_title("Persistence inflates index variance and tail prices")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_persistence_misspec.png"), dpi=150)
    plt.close(fig)
    return {"sd_ou": sd_ou, "sd_iid": sd_iid, "sd_ratio": sd_ou / sd_iid,
            "strike": k, "price_ou": p_ou, "price_iid": p_iid,
            "underpricing": 1 - p_iid / p_ou}


def exp5():
    base = draw_days(WINTER, 30000, seed=SEED + 1)
    idx0 = np.maximum(18.0 - base, 0.0).sum(axis=0)
    k = float(np.mean(idx0) + 0.5 * np.std(idx0, ddof=1))
    tau = len(WINTER) / 365.0
    warm_prices = []
    cdd_base = draw_days(SUMMER, 30000, seed=SEED + 3)
    cidx0 = np.maximum(cdd_base - 18.0, 0.0).sum(axis=0)
    ck = float(np.mean(cidx0) + 0.5 * np.std(cidx0, ddof=1))
    ctau = len(SUMMER) / 365.0
    cdd_warm_prices = []
    for shift in (0.0, 1.0, 2.0):
        warm_prices.append(mc_price(np.maximum(18.0 - base - shift, 0.0).sum(axis=0), k, tau))
        cdd_warm_prices.append(mc_price(np.maximum(cdd_base + shift - 18.0, 0.0).sum(axis=0), ck, ctau))
    errs = {}
    sample_sizes = {}
    for yrs in (30, 10, 3):
        n_days = yrs * len(WINTER)
        rg = np.random.default_rng(SEED + 100 + yrs)
        noise = np.zeros((n_days, 400))
        x = np.zeros(400)
        for i in range(n_days):
            x = PHI * x + SIGMA * rg.standard_normal(400)
            noise[i] = x
        season = np.tile(seasonal(WINTER), yrs)[:, None]
        means = (season + noise).mean(axis=0)
        bias = means - float(np.mean(seasonal(WINTER)))
        prices = np.array([mc_price(np.maximum(idx0 - b, 0.0), k, tau) for b in bias])
        errs[str(yrs)] = float(prices.std(ddof=1))
        sample_sizes[str(yrs)] = float(np.std(bias, ddof=1))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    axes[0].plot([0, 1, 2], warm_prices, "o-", color="#3b6ea8", label="HDD call")
    axes[0].plot([0, 1, 2], cdd_warm_prices, "s--", color="#b03a3a", label="CDD call")
    axes[0].set_xlabel("Warming shift (C)")
    axes[0].set_ylabel("Option price")
    axes[0].set_title("Fixed strikes under warming")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.2)
    yrs = np.array([3, 10, 30])
    axes[1].plot(yrs, [errs[str(y)] for y in yrs], "o-", color="#3b6ea8")
    axes[1].set_xlabel("History length (years)")
    axes[1].set_ylabel("Price SD from mean error")
    axes[1].set_title("Short history destabilizes pricing")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_warming_window_risk.png"), dpi=150)
    plt.close(fig)
    return {"strike": k, "warm_prices": warm_prices,
            "cdd_strike": ck, "cdd_warm_prices": cdd_warm_prices,
            "mean_se": sample_sizes, "price_sd": errs}


def main():
    results = {
        "seasonal_process": exp1(),
        "hdd_index": exp2(),
        "hdd_call": exp3(),
        "persistence": exp4(),
        "warming_window": exp5(),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```

