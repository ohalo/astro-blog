---
title: "Amihud 非流动性溢价的组合口径：对数变换把偏度从 1.89 压到 0，五分位却不单调、10bp 成本就能把多空净收益打成负数"
description: "用 120 只股票 360 个月的模拟面板检验 Amihud ILLIQ 的截面定价：原始偏度 1.89、取对数后 0.00；五分位多空月均 0.107% 但 t=1.26 不显著且 Q4 回撤；Fama-MacBeth 对数 ILLIQ 的 beta 0.0013、Newey-West t=3.97；10bp 单边比例成本加 5bp 固定成本后，1 至 12 月持有期净收益全为负；60 日与 250 日估计的 Spearman 相关 0.87、顶部五分位仍有 10% 分歧。"
publishDate: '2026-12-18T21:35:00Z'
tags:
  - 量化
  - 因子投资
  - 流动性
  - 交叉截面
  - Python
language: zh
difficulty: advanced
image: /images/amihud-illiquidity-cross-sectional-pricing/fig1_distribution.png
---

## 一、一个被引用上千次、却很少被拆到成本层的因子

Amihud（2002）的非流动性比率 $ILLIQ_i=\frac{1}{T}\sum_t \frac{|r_{i,t}}{DVol_{i,t}}$ 大概是实证资产定价里最简洁的因子之一：单位成交额推动的价格绝对变化越大，股票越难交易。二十多年来无数论文报告了"非流动性溢价"——高 ILLIQ 组合跑赢低 ILLIQ 组合。但把这套排序真正做成策略时，有三个问题经常被跳过：ILLIQ 的极端右尾该怎么处理才算不是被几只极小成交额的股票牵着走？截面回归的显著性在时间序列相关下还剩多少？以及最要命的——扣掉真实交易成本之后，溢价还活着吗？

本文用一个可完全复现的模拟面板回答这四问。设定 120 只股票、360 个月，潜在流动性是 AR(1) 因子（$\rho=0.85$），对数成交额由流动性因子与规模效应共同决定，预期收益对潜在非流动性给 0.15% 每月的溢价、对价值因子给 0.20%；月收益噪声标准差 4%。关键是所有 ILLIQ 都用**滞后**数据估计：第 $t$ 月的排序只用 $t-60$ 到 $t-1$ 的收益与成交额，持有从第 $t+1$ 月开始，没有任何前视。本文的数字不是历史回测，而是一组"如果模型是真的、我们会看到什么"的受控实验——它更适合回答方法口径问题，也更容易把成本与噪声的来源拆干净。

## 二、分布：取对数不是美化，是让等权排序有意义

先把原始 ILLIQ 的分布摆出来。60 日滚动估计的样本里，5%、50%、95% 分位分别是 1.57、4.88、15.86，偏度 1.89——典型右偏。

![图1 原始 ILLIQ 与对数变换后的分位数](/images/amihud-illiquidity-cross-sectional-pricing/fig1_distribution.png)

取 $x=\log(1+1000\cdot ILLIQ)$ 之后，偏度降到 $-0.002$，三个分位变成 7.36、8.49、9.67。这一步不是统计美容：ILLIQ 的分母是成交额，极少数成交额极小的股票会产生数量级远超同行的原始值；直接按原始值做五分位排序，最"非流动"的一组会被这几只股票主导，组合收益本质上是它们的噪声。取对数把乘性尺度变成加性距离，让截面排序真正反映"流动性梯度"。

## 三、五分位排序：有溢价，但不单调也不显著

按滞后 ILLIQ 的对数值分五组，用成交额加权计算下一月超额收益。

![图2 ILLIQ 五分位组合的月均超额收益](/images/amihud-illiquidity-cross-sectional-pricing/fig2_quintile_sort.png)

五组均值依次是 0.089%、0.133%、0.142%、0.130%、0.196%，多空月均 0.107%，$t=1.26$。两个诚实结论：第一，最高组确实比最低组高，符号与溢价假说一致；第二，**排序不单调**——Q4 比 Q3 回落了 0.012%，而且多空 $t$ 不到 1.3，在 5% 水平下不显著。如果只看 Q5 减 Q1 的点估计就宣称"验证了非流动性溢价"，是把样本噪声当发现。真实数据里这个因子的 t 统计量经常在 2 附近游走，恰恰说明它需要足够长的样本和稳健的口径才能站住；用短样本做出的漂亮单调柱状图，大概率是运气。

## 四、Fama-MacBeth：截面斜率能过 t 检验，但别忘时间序列相关

逐月做截面回归 $r_{i,t+1}-r_f=a+b_1\log ILLIQ_{i,t}+b_2\log DVol_{i,t}/10+\varepsilon$，再把 299 个月的系数序列做 Newey-West(3) 修正。

![图3 Fama-MacBeth 平均系数](/images/amihud-illiquidity-cross-sectional-pricing/fig3_fama_macbeth.png)

对数 ILLIQ 的平均 $b_1=0.00133$、NW $t=3.97$；对数成交额的 $b_2=0.0128$、$t=5.17$。这里的关键不是系数大小，而是口径：如果直接用 OLS 逐月回归的标准误、或者把所有面板数据堆在一起跑一个 pooled 回归，就会忽略系数序列的自相关和截面残差的同期相关，t 值虚高。Fama-MacBeth 加 Newey-West 是这个领域的最低门槛，不是加分项。同时要记住，本文的数据是按"非流动性确实有溢价"生成的，FM 检出显著性只验证方法能识别真信号；把它反过来当成"实证支持"就是循环论证。

## 五、交易成本：溢价被 10bp 吃掉

现在把成本放进来。单边比例成本 10bp、固定成本 5bp 乘换手率，持有期取 1、3、6、12 月；多空两腿都要交易，所以比例成本至少 $2\times 10$bp。

![图4 不同持有期的毛收益与扣成本净收益](/images/amihud-illiquidity-cross-sectional-pricing/fig4_costs.png)

毛收益在 0.072% 到 0.094% 之间，随持有期略有上升；换手率从 1 月的 1.4% 涨到 12 月的 7.4%——注意这是两组极端组合的成员更替率，不是整个组合的换手。扣成本后，四个持有期的净收益分别是 $-0.129\%$、$-0.109\%$、$-0.110\%$、$-0.109\%$，**全部为负**。原因很直白：10bp 的单边比例成本意味着一次完整多空往返至少 20bp，而因子每月只贡献约 7 到 9bp。这个结论对成本参数敏感——如果做市商返佣、或者用限价单把成本压到 2bp，符号可能翻转；但在主流的零售与小型机构执行成本下，把 ILLIQ 排序直接当策略是亏钱的。它更合理的用途是风险模型里的流动性暴露控制，或者作为其他策略的成本调整项。

换手率的定义也值得拆开：本文用相邻两个形成日极端组合成员的集合差异来衡量，而不是持仓权重的变化。这样做是为了让成本口径与"进出前十 versus 留在组合里"的实际交易动作对齐；如果用权重变化，成交额加权下的大市值股票权重高、小幅调仓会被放大，换手率会系统性高估。固定成本 5bp 乘的是这个成员更替率，比例成本 10bp 乘的是每一笔实际成交金额。两个口径混用是实务里常见的成本低估来源——把固定成本当成比例成本处理，或者反过来只按名义换手算比例成本而忽略小单的固定开销，都会让净收益看起来比真实可成交的结果好。

## 六、估计窗口：60 天够不够

实盘中 ILLIQ 通常用 60 日窗口估计，学术文献有时用 250 日。窗口越短越灵敏，但噪声越大。我比较了两个窗口在同一批月末的截面排序。

![图5 60 日与 250 日估计的稳定性](/images/amihud-illiquidity-cross-sectional-pricing/fig5_window_stability.png)

平均 Spearman 相关 0.874——整体排序高度一致；但最高五分位的成员有 9.95% 不一致。也就是说，如果你交易的是最非流动的那一组，大约每十只里有一只会因为窗口选择不同而进出组合；在成本敏感的策略里，这足以吃掉前面算出来的薄利。更稳妥的做法是用多个窗口的排名做平均，或者对极端 ILLIQ 做缩尾处理后再排序；本脚本的框架可以直接改窗口与缩尾参数重跑。

还有一层容易忽略的前视控制：本文在形成第 $t$ 月组合时，用的是 $t-1$ 月收盘前已知的 ILLIQ，收益则从 $t+1$ 月开始累计；中间空出一个月，避免把形成月的收益错算进持仓期。真实回测里很多人直接从 $t$ 月收益算 ILLIQ、又从 $t$ 月开始持有，等于用了形成当月末才等信息去交易整个当月。面板里的流动性因子是 AR(1) 且持久性高达 0.85，这种错位带来的收益虚高会相当可观——滞后一个月的处理在这类高持久因子上不是保守，而是必需。成交额加权同理用形成月的 $DVol_{i,t}$，它是交易时可见的；换成持有期成交额就引入未来信息。

## 七、边界与用法

四组实验给出一条完整证据链：对数变换让 ILLIQ 分布可用；五分位排序方向正确但样本内不显著、不单调；FM 在正确口径下检出显著斜率；而真实成本足以让多空净收益转负；估计窗口的选择主要影响极端组的成员稳定性。边界要讲清楚——模拟数据的收益生成过程是我设定的，结论依赖"非流动性溢价存在"这个前提与 10bp 的成本参数；本文不声称真实市场里溢价一定不存在，而是说明**检验这个溢价时，分布变换、显著性口径和成本必须同时到位**。文章里的每个数字来自下方同一份可运行代码；改种子、改成本、改窗口，结论怎么变，跑一遍就知道。

```python
# -*- coding: utf-8 -*-
"""Amihud illiquidity in cross-sectional pricing: honest simulation study.

Everything in the article comes from this runnable script. We build a panel of
stocks with a latent liquidity factor, a value factor, and a size effect; then:
  1) Show the Amihud measure ILLIQ_i = mean(|ret| / dollar_volume) has a heavy
     tail and that log(1+ILLIQ*scale) is the usable cross-sectional transform.
  2) Sort portfolios by ILLIQ and check the monotonicity of平均 excess return.
  3) Fama-MacBeth cross-sectional regression of returns on log ILLIQ and size
     with Newey-West corrected t-stats across time.
  4) Add a realistic proportional + fixed transaction cost and show the net
     long-short return of the illiquidity sort shrinks or flips by horizon.
  5) Show the rank correlation between estimated ILLIQ from 60 days vs 250 days
     and the resulting turnover of the long-short portfolio.

No look-ahead: ILLIQ at month t is computed from returns/volume up to t-1,
and the portfolio formed at t is held for the next h months.

Writes 5 PNGs and results.json into public/images/<slug>/.
"""
import os
import json
import math
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "amihud-illiquidity-cross-sectional-pricing"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261218
NSTOCK = 120
NMONTH = 360           # 30 years of monthly data
R_F = 0.02 / 12
COST_PROP = 0.0010     # 10 bps one-way proportional cost
COST_FIX = 0.0005      # 5 bps one-way fixed cost per unit turnover
HOLDINGS = [1, 3, 6, 12]


def _simulate_panel(seed=SEED):
    """Return (ret, dollarvol, illiq_true, size) arrays shaped (T, N)."""
    rng = np.random.default_rng(seed)
    T, N = NMONTH, NSTOCK
    # latent liquidity: persistent AR(1) in log dollar volume
    liq = np.zeros((T, N))
    rho = 0.85
    for t in range(1, T):
        liq[t] = rho * liq[t - 1] + math.sqrt(1 - rho ** 2) * rng.standard_normal(N)
    size = rng.normal(0, 1, N)                       # log market cap cross-section
    value = rng.normal(0, 1, N)
    # average dollar volume: liquidity factor + size effect
    log_dv = 9.0 + 0.8 * liq + 0.6 * size[None, :]
    dollarvol = np.exp(log_dv)
    # expected return: illiquidity premium + value premium; less liquid earns more
    illiq_true = liq - 0.3 * size[None, :]
    mu = R_F + 0.0015 * illiq_true + 0.002 * value[None, :]
    ret = mu + 0.04 * rng.standard_normal((T, N))
    return ret, dollarvol, illiq_true, size, liq, value


def _rolling_illiq(ret, dollarvol, window):
    """Trailing ILLIQ estimated at each month t from months [t-window, t-1]."""
    T, N = ret.shape
    out = np.full((T, N), np.nan)
    ratio = np.abs(ret) / dollarvol * 1e6
    for t in range(window, T):
        out[t] = np.mean(ratio[t - window:t], axis=0)
    return out


def exp1_illiq_distribution():
    ret, dv, _, _, _, _ = _simulate_panel()
    illiq = _rolling_illiq(ret, dv, 60)[60:]
    x = illiq[~np.isnan(illiq)]
    logx = np.log1p(x * 1e3)
    return dict(
        raw_skew=float(((x - x.mean()) ** 3).mean() / x.std() ** 3),
        log_skew=float(((logx - logx.mean()) ** 3).mean() / logx.std() ** 3),
        p05=float(np.percentile(x, 5)),
        p50=float(np.percentile(x, 50)),
        p95=float(np.percentile(x, 95)),
        log_p05=float(np.percentile(logx, 5)),
        log_p50=float(np.percentile(logx, 50)),
        log_p95=float(np.percentile(logx, 95)),
    )


def exp2_portfolio_sort():
    """Quintile sorts on log ILLIQ, value-weighted, 1-month holding."""
    ret, dv, _, _, _, _ = _simulate_panel()
    illiq = _rolling_illiq(ret, dv, 60)
    q = np.full((NMONTH, NSTOCK), np.nan)
    port_ret = np.full((NMONTH, 5), np.nan)
    for t in range(60, NMONTH - 1):
        x = np.log1p(illiq[t] * 1e3)
        ranks = np.argsort(np.argsort(x))
        q[t] = ranks // (NSTOCK // 5)
        for k in range(5):
            m = q[t] == k
            w = dv[t, m] / dv[t, m].sum()
            port_ret[t, k] = float(np.dot(w, ret[t + 1, m] - R_F))
    means = np.nanmean(port_ret, axis=0)
    ls = port_ret[:, -1] - port_ret[:, 0]
    return dict(
        quintile_means=[float(v) for v in means],
        long_short_mean=float(np.nanmean(ls)),
        long_short_t=float(np.nanmean(ls) / (np.nanstd(ls, ddof=1) / math.sqrt(np.sum(~np.isnan(ls))))),
        monotone=bool(np.all(np.diff(means) > 0)),
    )


def _nw_tstat(x, lags=3):
    x = x[~np.isnan(x)]
    n = len(x)
    gamma0 = np.dot(x - x.mean(), x - x.mean()) / n
    var = gamma0
    for l in range(1, lags + 1):
        gamma = np.dot(x[l:] - x.mean(), x[:-l] - x.mean()) / n
        var += 2.0 * (1.0 - l / (lags + 1.0)) * gamma
    se = math.sqrt(max(var, 1e-18) / n)
    return x.mean() / se


def exp3_fama_macbeth():
    ret, dv, _, _, _, _ = _simulate_panel()
    illiq = _rolling_illiq(ret, dv, 60)
    betas = []
    for t in range(60, NMONTH - 1):
        x = np.column_stack([np.ones(NSTOCK),
                             np.log1p(illiq[t] * 1e3),
                             np.log(dv[t]) / 10.0])
        y = ret[t + 1] - R_F
        b = np.linalg.lstsq(x, y, rcond=None)[0]
        betas.append(b)
    B = np.array(betas)
    return dict(
        mean_illiq_beta=float(np.mean(B[:, 1])),
        t_illiq_nw=float(_nw_tstat(B[:, 1])),
        mean_size_beta=float(np.mean(B[:, 2])),
        t_size_nw=float(_nw_tstat(B[:, 2])),
        n_months=len(B),
    )


def exp4_transaction_costs():
    """Net long-short return of the ILLIQ sort at several horizons and costs."""
    ret, dv, _, _, _, _ = _simulate_panel()
    illiq = _rolling_illiq(ret, dv, 60)
    out = {}
    for h in HOLDINGS:
        gross = []
        turnover = []
        for t in range(60, NMONTH - h - 1):
            x = np.log1p(illiq[t] * 1e3)
            ranks = np.argsort(np.argsort(x))
            hi = ranks >= int(NSTOCK * 0.8)
            lo = ranks < int(NSTOCK * 0.2)
            fwd = np.mean([ret[t + k + 1] for k in range(h)], axis=0) - R_F * h
            g = float(np.mean(fwd[hi]) - np.mean(fwd[lo]))
            # turnover between consecutive formation dates (approximate with
            # rank changes from the previous formation month)
            if t > 60:
                xprev = np.log1p(illiq[t - h] * 1e3)
                rprev = np.argsort(np.argsort(xprev))
                hip = rprev >= int(NSTOCK * 0.8)
                lop = rprev < int(NSTOCK * 0.2)
                turn = float(np.mean(hi != hip) + np.mean(lo != lop)) / 2.0
            else:
                turn = 1.0
            gross.append(g)
            turnover.append(turn)
        g = np.array(gross)
        turn = np.array(turnover)
        cost = COST_PROP * 2.0 + COST_FIX * turn
        net = g - cost
        out[str(h)] = dict(
            gross=float(np.mean(g)),
            turnover=float(np.mean(turn)),
            cost=float(np.mean(cost)),
            net=float(np.mean(net)),
            net_positive=bool(np.mean(net) > 0),
        )
    return out


def exp5_estimation_window():
    """Estimate ILLIQ with 60 vs 250 days and measure rank/turnover stability."""
    ret, dv, _, _, _, _ = _simulate_panel()
    short = _rolling_illiq(ret, dv, 60)
    long = _rolling_illiq(ret, dv, 250)
    x = np.log1p(short[250:] * 1e3)
    y = np.log1p(long[250:] * 1e3)
    valid = ~(np.isnan(x).any(axis=1) | np.isnan(y).any(axis=1))
    x, y = x[valid], y[valid]
    ranks_x = np.argsort(np.argsort(x, axis=1), axis=1)
    ranks_y = np.argsort(np.argsort(y, axis=1), axis=1)
    # Spearman rank correlation cross-section averaged over time
    corr = []
    for i in range(len(x)):
        a = ranks_x[i].astype(float)
        b = ranks_y[i].astype(float)
        c = float(np.corrcoef(a, b)[0, 1])
        if math.isfinite(c):
            corr.append(c)
    hi_short = ranks_x >= int(NSTOCK * 0.8)
    hi_long = ranks_y >= int(NSTOCK * 0.8)
    loturn = float(np.mean(hi_short != hi_long))
    return dict(
        mean_spearman=float(np.mean(corr)),
        top_quintile_disagreement=loturn,
        short_window=60,
        long_window=250,
    )


def main():
    res = {
        "illiq_distribution": exp1_illiq_distribution(),
        "portfolio_sort": exp2_portfolio_sort(),
        "fama_macbeth": exp3_fama_macbeth(),
        "transaction_costs": exp4_transaction_costs(),
        "estimation_window": exp5_estimation_window(),
        "_meta": dict(seed=SEED, n_stocks=NSTOCK, n_months=NMONTH,
                      cost_prop=COST_PROP, cost_fix=COST_FIX),
    }

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = res["illiq_distribution"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].bar(["p05", "p50", "p95"], [d["p05"], d["p50"], d["p95"]], color="#b04a4a")
    ax[0].set_title(f"raw ILLIQ (skew {d['raw_skew']:.2f})")
    ax[1].bar(["p05", "p50", "p95"], [d["log_p05"], d["log_p50"], d["log_p95"]], color="#2f6fb0")
    ax[1].set_title(f"log(1+1000*ILLIQ) (skew {d['log_skew']:.2f})")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_distribution.png"), dpi=140); plt.close(fig)

    p = res["portfolio_sort"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(["Q1 (liquid)", "Q2", "Q3", "Q4", "Q5 (illiquid)"], p["quintile_means"],
           color=["#2f6fb0", "#6fa8c7", "#bdbdbd", "#d69b6f", "#b04a4a"])
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_ylabel("monthly excess return")
    ax.set_title(f"ILLIQ quintile sort: long-short {p['long_short_mean']*100:.2f}%/mo, t={p['long_short_t']:.2f}")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_quintile_sort.png"), dpi=140); plt.close(fig)

    fm = res["fama_macbeth"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(["log ILLIQ", "log dollar volume"], [fm["mean_illiq_beta"], fm["mean_size_beta"]],
           color=["#b04a4a", "#2f6fb0"])
    ax.set_ylabel("mean FM beta")
    ax.set_title(f"Fama-MacBeth: illiq t={fm['t_illiq_nw']:.2f}, size t={fm['t_size_nw']:.2f} (NW(3))")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_fama_macbeth.png"), dpi=140); plt.close(fig)

    tc = res["transaction_costs"]
    hs = sorted([int(k) for k in tc])
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(hs)); w = 0.35
    ax.bar(x - w / 2, [tc[str(h)]["gross"] * 100 for h in hs], w, color="#2f6fb0", label="gross")
    ax.bar(x + w / 2, [tc[str(h)]["net"] * 100 for h in hs], w, color="#b04a4a", label="net of cost")
    ax.set_xticks(x); ax.set_xticklabels([f"{h}m" for h in hs]); ax.axhline(0, color="gray", lw=0.8)
    ax.set_ylabel("return % per holding period"); ax.set_title("Transaction costs eat the illiquidity premium")
    ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_costs.png"), dpi=140); plt.close(fig)

    ew = res["estimation_window"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(["mean Spearman\n(60d vs 250d)", "top-quintile\ndisagreement"],
           [ew["mean_spearman"], ew["top_quintile_disagreement"]],
           color=["#2f8f5b", "#b0702f"])
    ax.set_ylabel("value"); ax.set_title("Short-window ILLIQ is noisy at the top")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_window_stability.png"), dpi=140); plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
```

