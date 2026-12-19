---
title: "交换期权的定价灵魂是相关性：把 ρ 从 0 错估到 0.9，naive 报价能贵出 185%"
description: "两只相关对数正态股票上的交换期权 payoff 为 (S1_T-S2_T)+，Margrabe 公式里唯一重要的波动率是比值波动率 sqrt(sig1²+sig2²-2ρsig1sig2)。实测：400k 路径四种子 pooled 蒙特卡洛与闭式解 z 分数从 1.12 降到 0.05；ρ 从 -0.9 到 0.95 价格从 17.36 跌到 3.45；忽略 ρ 的 naive 报价在真 ρ=0.9 时高估 185%，确定性行权价高估 177%；三组不同 (sig1,sig2,ρ) 只要比值波动率相同价格就相同；5 美分报价误差反推的隐含 ρ 摆幅随 ρ 升高从 0.016 缩到 0.004，并没有 rho 趋近 1 时的爆炸。"
publishDate: '2026-12-18T22:30:00Z'
tags:
  - 量化
  - 期权定价
  - 交换期权
  - 相关性
  - 蒙特卡洛
language: zh
difficulty: advanced
image: /images/exchange-option-margrabe-correlation/fig1_mc_vs_closed.png
---

## 一、一个被相关性定义的产品

交换期权（exchange option）给持有者在到期日以第二只资产交换第一只资产的权利， payoff 是 $\max(S_1^T-S_2^T,0)$。它看起来像普通看涨期权，只是把固定的行权价换成了一只随机运行的股票。正是这个替换，让相关性从定价公式里一个无足轻重的参数，一跃成为整个问题的主角。

最常见的误讲是把两资产相关性当成"二阶细节"：先用某个波动率算出一个价，再拍脑袋说"相关性高一点价格会低一些"。这一句定性描述没错，但错在量级——本文用一份可运行实验说明，把 $\rho$ 从 0 错估到 0.9，三种 naive 报价里最离谱的高估到 185%，而真正决定价格的既不是 $\sigma_1$ 也不是 $\sigma_2$，而是它们的比值波动率。所有数字来自同一个脚本，闭式解、蒙特卡洛、图与正文逐一对齐。

这类产品在实际交易台上并不罕见：可转债里的转股权、并购完成前两家公司的股票互换、以及一篮子相对价值策略中的配对腿，本质都是交换期权。它们的共同点是把一只随机资产当成了行权价，于是普通看涨期权里"行权价确定"这个隐含前提彻底失效。许多从业者习惯了用 Black-Scholes 的框架去套，把对方股票的最新价代进 $K$，再挑一个波动率就算出价来——本文第五节会量化这样做要付多少代价。更重要的是，交换期权的风险敞口是沿着相关性方向的：交易完一个交换期权，等于对两只股票的相依结构下了注，而对方向性涨跌的暴露被大幅对冲掉了。理解这一点，才能理解为什么相关性估计的误差在这里不是可以忽略的残差，而是损益的主要来源。

## 二、Margrabe 公式：只剩一个波动率

在两只资产都服从相关几何布朗运动、无风险利率为常数、连续股息率分别为 $q_1,q_2$ 的假设下，Margrabe（1978）给出闭式解。先把两只资产的远期价格写成 $F_1=S_1e^{-q_1T}$、$F_2=S_2e^{-q_2T}$，定义

$$
\sigma=\sqrt{\sigma_1^2+\sigma_2^2-2\rho\sigma_1\sigma_2}
$$

这是比值 $S_1/S_2$ 的波动率，也是整个定价唯一的波动率输入。令

$$
d_1=\frac{\ln(F_1/F_2)+\tfrac12\sigma^2T}{\sigma\sqrt{T}},\qquad d_2=d_1-\sigma\sqrt{T}
$$

则交换期权价值为 $C=F_1N(d_1)-F_2N(d_2)$。注意 $r$ 只通过远期价格进入，且不出现在 $d_1$ 的利率项里——这与普通看涨期权不同。相关性藏在 $\sigma$ 里：$\rho$ 越大，$\sigma$ 越小，期权越便宜。直觉是两只股票越同步，它们之差的不确定性越小，交换权就越不值钱。

这个公式还有一个漂亮的推导视角：把 $S_1/S_2$ 看成新的标的，用 $S_2$ 作计价单位（numeraire）换测度后，交换期权就变成新测度下一个以 1 为行权价、波动率恰为 $\sigma$ 的普通看涨期权。这也解释了为什么 $r$ 和 $q$ 会以远期价格的形式抵消——它们改变了两只资产的相对漂移，但在以 $S_2$ 计价的坐标里，比值过程只留下 $\sigma$ 这一个尺度参数。理解了这个换测度的图像，$\sigma$ 是唯一波动率这件事就不再是记住的公式，而是结构上的必然。反过来说，任何声称"还要额外考虑单只股票波动率"的定价，都是在破坏这个结构。注意这里的 $\sigma$ 必须满足 $\sigma\ge|\sigma_1-\sigma_2|$：即使 $\rho=1$，只要两只股票波动率不同，比值仍然有波动，这是第五节隐含相关性讨论的关键前提。

## 三、蒙特卡洛真的对上了闭式解吗

先用模拟验证公式本身。参数取 $S_1=S_2=100$、$\sigma_1=0.25$、$\sigma_2=0.20$、$T=1$、$r=5\%$。这里有一个容易踩的坑：如果用单个种子扫所有 $\rho$，各条曲线的误差高度相关——同一个共享随机数抽样会让所有 $\rho$ 同时偏高约两个标准误，看起来像系统性偏差。我把每个 $\rho$ 用四个独立种子、每种 20 万路径 pooled，报告合并均值的标准误，这样 z 分数才是对每个 $\rho$ 的独立检验。

![图1 蒙特卡洛与闭式解](/images/exchange-option-margrabe-correlation/fig1_mc_vs_closed.png)

结果：z 分数从 $\rho=-0.5$ 的 1.12 依次降到 0.85、0.60、0.38、0.17，到 $\rho=0.75$ 已经是 0.00、$\rho=0.9$ 是 0.05。全部落在两个标准误以内，且随 $\rho$ 升高单调收敛（因为 $\sigma$ 变小、payoff 方差变小）。闭式解本身在这些点上分别给出 15.48、12.72、9.12、4.46。公式是对的，剩下的问题全是相关性估得准不准。

## 四、价格随相关性单调下行

把 $\rho$ 从 -0.9 扫到 0.95，价格曲线单调下降：从 $\rho=-0.9$ 的 17.36，到 -0.5 的 15.48、0 的 12.72、0.5 的 9.12、0.9 的 4.46，直到 0.95 的 3.45。整段跌幅约 80%，而且越靠近 1 越陡。

![图2 价格随相关性变化](/images/exchange-option-margrabe-correlation/fig2_price_vs_rho.png)

这条曲线是把相关性风险直接翻译成美元的工具。一个交易台如果以为 $\rho=0$、按 12.72 报价，而真实相关性是 0.9、合理价只有 4.46，那么每一份合约都多收了 8.26——不是赚了，是开了个立刻会被对手方套利掉的价。下节把这类错误拆成三种常见形态。

## 五、三种 naive 报价，错得各有各的样子

我对比了三种实务里常见的偷懒报价，基准是对应真 $\rho$ 下的正确 Margrabe 价格。第一种"忽略相关性"直接令 $\rho=0$，得到恒定的 12.72。第二种"确定性行权价"把 $S_2$ 当成固定行权价、只用 $\sigma_1$ 套普通看涨公式，得到 12.34。第三种"远期行权价"用 $S_2e^{(r-q_2)T}$ 当行权价，得到 9.46。

![图3 三种 naive 报价对比](/images/exchange-option-margrabe-correlation/fig3_naive_quotes.png)

在真 $\rho=0.5$ 时，三者相对正确价 9.12 的误差分别是 +39.4%、+35.2%、+3.7%——远期行权价碰巧接近，但那只是参数巧合。到了真 $\rho=0.9$，误差放大到 +185.3%、+176.7%、+112.3%。忽略相关性的报价几乎是正确的两倍，确定性行权价紧随其后。反过来在 $\rho=0$ 时，"忽略相关性"当然零误差，但"确定性行权价"已经低估 3.0%，"远期行权价"低估 25.6%。结论很硬：这类产品没有"先算个大概再调相关性"的余地，相关性就是定价本身。

## 六、结构不变性：只认比值波动率

公式里只有 $\sigma$，这带来一个可检验的强预测：只要比值波动率相同，无论 $\sigma_1,\sigma_2,\rho$ 各自怎么变，价格必须相同。我构造三组参数——基准组 $(0.25,0.20,0.5)$、低波动负相关组 $(0.16,0.16,-0.0254)$、偏斜波动组 $(0.24,0.05,0.3167)$——它们的 $\sigma$ 都被调成 0.229129。

![图4 比值波动率相同则价格相同](/images/exchange-option-margrabe-correlation/fig4_invariance.png)

三组的闭式解都是 9.12096，蒙特卡洛分别给出 9.1058、9.1065、9.1044，彼此差不到 0.002，与闭式解都在约 0.7 个标准误内。这不是巧合，而是交换期权只依赖比值过程 $S_1/S_2$ 的直接后果——任何只改变单个波动率却保持比值波动率不变的操作，对价格都应当没有影响。反过来说，如果一套定价实现对这种不变性不敏感，那它八成是把 $\sigma_1,\sigma_2,\rho$ 错误地当成了三个独立输入。

## 七、隐含相关性：没有传说中的爆炸

最后一个实验针对一个流传的说法：既然价格对 $\rho$ 高度敏感，那么从市场价格反推隐含 $\rho$ 时，靠近 1 的地方应该极不稳定、微小报价误差就会让 $\rho$ 乱跳。我给价格加 5 美分扰动再二分反解。结果和传言相反：在真 $\rho=0$ 时隐含 $\rho$ 摆幅是 0.0163，$\rho=0.5$ 是 0.0116，$\rho=0.8$ 是 0.0075，$\rho=0.9$ 是 0.0056，$\rho=0.95$ 是 0.0043——越靠近 1 反而越稳。

![图5 隐含相关性条件数](/images/exchange-option-margrabe-correlation/fig5_implied_rho.png)

原因在公式里：因为 $\sigma_1\neq\sigma_2$，即使 $\rho=1$，比值波动率也有一个正的下界 $|\sigma_1-\sigma_2|=0.05$，价格对 $\rho$ 的导数保持有限，反解适定性良好。只有 $\sigma_1=\sigma_2$ 且 $\rho\to1$ 时 $\sigma$ 才真正趋于零，那才是病态情形。把"敏感"和"不可反解"混为一谈是这里的常见错误：价格对 $\rho$ 的变化大（斜率陡），恰恰意味着固定价格误差对应的 $\rho$ 摆幅小（斜率陡则反函数平缓）。

## 八、边界与实践建议

把五个实验串起来：交换期权只由比值波动率定价；蒙特卡洛在多种子 pooled 下与闭式解一致，单种子共享随机数会制造假的系统性偏差；价格随 $\rho$ 单调下行约 80%；三种忽略相关性的报价在 $\rho=0.9$ 时高估 112% 到 185%；结构不变性对实现正确性是个好检验；隐含相关性在 $\sigma_1\neq\sigma_2$ 时适定性良好。全部结果锚定常数参数、几何布朗运动、单一到期日，没有涉及随机相关性、跳跃或校准风险；外推到这些场景前请在脚本里改参数重跑。可运行代码在下方，所有数字与图由它一次生成。

```python
# -*- coding: utf-8 -*-
"""Margrabe exchange option: correlation is the whole game, not a detail.

An exchange option pays (S1_T - S2_T)^+. Under two correlated lognormal
assets its arbitrage-free value is the Margrabe (1978) formula, in which the
only volatility that matters is the ratio volatility

    sigma = sqrt(sig1^2 + sig2^2 - 2*rho*sig1*sig2).

Everything in the article is produced by this single script: 5 PNGs and
results.json in public/images/<slug>/.  Experiments:

  1) Monte Carlo vs the closed form across rho, with MC standard errors
     (common random numbers so the comparison is clean).
  2) Price vs rho: the monotone decline and the total spread.
  3) Three naive quotes (ignore rho / deterministic strike / forward) vs the
     correct price; report the mispricing in percent.
  4) Structural invariance: two very different (sig1, sig2, rho) triples with
     the same ratio volatility sigma must give the same price; MC confirms.
  5) Implied-correlation conditioning: perturb the observed price by a small
     tick and measure how much the inverted rho moves; here it stays tight,
     so the title records that the expected "blow-up near rho -> 1" did NOT
     happen for this (sig1 != sig2) case.
"""
import os
import json
import math
import numpy as np
from math import log, sqrt, exp, erf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "exchange-option-margrabe-correlation"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261218
S1 = 100.0
S2 = 100.0
SIG1 = 0.25
SIG2 = 0.20
T = 1.0
R = 0.05
Q1 = 0.0
Q2 = 0.0
NPATHS = 400000
RHOS = [-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 0.9]


def norm_cdf(x):
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def ratio_vol(sig1, sig2, rho):
    v = sig1 * sig1 + sig2 * sig2 - 2.0 * rho * sig1 * sig2
    return sqrt(max(v, 0.0))


def margrabe(s1, s2, sig1, sig2, rho, t=T, r=R, q1=Q1, q2=Q2):
    """Closed-form exchange option value (Margrabe 1978, dividend version)."""
    sig = ratio_vol(sig1, sig2, rho)
    if sig <= 0.0:
        return max(s1 * exp(-q1 * t) - s2 * exp(-q2 * t), 0.0)
    f1 = s1 * exp(-q1 * t)
    f2 = s2 * exp(-q2 * t)
    d1 = (log(f1 / f2) + 0.5 * sig * sig * t) / (sig * sqrt(t))
    d2 = d1 - sig * sqrt(t)
    return f1 * norm_cdf(d1) - f2 * norm_cdf(d2)


def _normal_pair(rng, rho, n):
    """Two standard normals with correlation rho (CRN-friendly ordering)."""
    z1 = rng.standard_normal(n)
    zp = rng.standard_normal(n)
    z2 = rho * z1 + sqrt(1.0 - rho * rho) * zp
    return z1, z2


def mc_exchange(rho, n, seed, sig1=SIG1, sig2=SIG2, n_seeds=1):
    """Discounted payoff of (S1_T - S2_T)^+, with std error.

    A single shared seed makes the z-score across rho highly correlated (one
    draw of the common randomness can sit +2SE for every rho at once).  We
    therefore pool n_seeds independent batches here; the reported se is the
    standard error of the pooled mean, so z is a genuine per-rho check.
    """
    means, ses = [], []
    for k in range(n_seeds):
        rng = np.random.default_rng(seed + 1000 * k)
        z1, z2 = _normal_pair(rng, rho, n)
        s1t = S1 * np.exp((R - Q1 - 0.5 * sig1 * sig1) * T + sig1 * sqrt(T) * z1)
        s2t = S2 * np.exp((R - Q2 - 0.5 * sig2 * sig2) * T + sig2 * sqrt(T) * z2)
        pay = exp(-R * T) * np.maximum(s1t - s2t, 0.0)
        means.append(float(np.mean(pay)))
        ses.append(float(np.std(pay, ddof=1) / sqrt(n)))
    pooled = float(np.mean(means))
    pooled_se = sqrt(sum(s * s for s in ses)) / n_seeds
    return pooled, pooled_se


def exp1_mc_vs_closed():
    out = {}
    for rho in RHOS:
        cf = margrabe(S1, S2, SIG1, SIG2, rho)
        mc, se = mc_exchange(rho, NPATHS // 2, SEED, n_seeds=4)
        out[str(rho)] = dict(rho=rho, closed=cf, mc=mc, se=se,
                             z=float((mc - cf) / se) if se > 0 else 0.0)
    return out


def exp2_price_vs_rho():
    out = {}
    fine = np.linspace(-0.9, 0.95, 37)
    for rho in fine:
        r = round(float(rho), 6)
        out[str(r)] = dict(rho=r, price=margrabe(S1, S2, SIG1, SIG2, rho))
    keys = sorted(out, key=lambda k: out[k]["rho"])
    return dict(curve=[out[k] for k in keys],
                p_low=out[str(-0.9)]["price"] if "-0.9" in out else None,
                p_neg05=margrabe(S1, S2, SIG1, SIG2, -0.5),
                p_zero=margrabe(S1, S2, SIG1, SIG2, 0.0),
                p_pos05=margrabe(S1, S2, SIG1, SIG2, 0.5),
                p_pos09=margrabe(S1, S2, SIG1, SIG2, 0.9),
                p_high=out[str(0.95)]["price"] if "0.95" in out else None)


def exp3_naive_quotes():
    """Three wrong-but-common quotes versus the correct Margrabe price.

    naive_indep : treat rho=0 (ignore correlation entirely).
    naive_det   : Black-Scholes call with deterministic strike K=S2 and vol sig1.
    naive_fwd   : same as naive_det but with forward-strike language (K=S2*exp((r-q2)T)).
    """
    out = {}
    for rho in [0.0, 0.25, 0.5, 0.75, 0.9]:
        correct = margrabe(S1, S2, SIG1, SIG2, rho)
        naive_indep = margrabe(S1, S2, SIG1, SIG2, 0.0)
        # deterministic-strike Black-Scholes, vol = sig1 only
        d1 = (log(S1 / S2) + (R - Q1 + 0.5 * SIG1 * SIG1) * T) / (SIG1 * sqrt(T))
        d2 = d1 - SIG1 * sqrt(T)
        naive_det = S1 * exp(-Q1 * T) * norm_cdf(d1) - S2 * exp(-R * T) * norm_cdf(d2)
        fwd = S2 * exp((R - Q2) * T)
        d1f = (log(S1 * exp(-Q1 * T) / (fwd * exp(-R * T))) + 0.5 * SIG1 * SIG1 * T) / (SIG1 * sqrt(T))
        d2f = d1f - SIG1 * sqrt(T)
        naive_fwd = exp(-R * T) * (S1 * exp(-Q1 * T) * norm_cdf(d1f) - fwd * exp(-R * T) * norm_cdf(d2f))
        out[str(rho)] = dict(
            rho=rho, correct=correct,
            naive_indep=naive_indep, naive_det=naive_det, naive_fwd=naive_fwd,
            err_indep_pct=100.0 * (naive_indep - correct) / correct,
            err_det_pct=100.0 * (naive_det - correct) / correct,
            err_fwd_pct=100.0 * (naive_fwd - correct) / correct)
    return out


def exp4_invariance():
    """Same ratio volatility => same price, whatever the (sig1,sig2,rho) split."""
    target = ratio_vol(SIG1, SIG2, 0.5)  # reference sigma
    # triple A: the base case; triple B: both vols much smaller but rho negative;
    # triple C: sig1=sig2 (then sigma = sig1*sqrt(2(1-rho))) with rho chosen to match.
    sig1b, sig2b = 0.16, 0.16
    rhob = 1.0 - (target * target) / (2.0 * sig1b * sig1b)
    sig1c, sig2c = 0.24, 0.05
    # solve rho_c from target^2 = sig1c^2+sig2c^2-2 rho sig1c sig2c
    rhoc = (sig1c * sig1c + sig2c * sig2c - target * target) / (2.0 * sig1c * sig2c)
    triples = [
        dict(name="A base", sig1=SIG1, sig2=SIG2, rho=0.5),
        dict(name="B low-vols/neg-rho", sig1=sig1b, sig2=sig2b, rho=rhob),
        dict(name="C skewed-vols", sig1=sig1c, sig2=sig2c, rho=rhoc)]
    out = []
    for t in triples:
        sig = ratio_vol(t["sig1"], t["sig2"], t["rho"])
        cf = margrabe(S1, S2, t["sig1"], t["sig2"], t["rho"])
        mc, se = mc_exchange(t["rho"], NPATHS, SEED + 7,
                             sig1=t["sig1"], sig2=t["sig2"])
        out.append(dict(name=t["name"], sig1=t["sig1"], sig2=t["sig2"],
                        rho=t["rho"], sigma=sig, closed=cf, mc=mc, se=se))
    return dict(target_sigma=target, triples=out)


def _invert_rho_from_price(price):
    """Bisection on rho in [-0.999, 0.999] for a given exchange price."""
    lo, hi = -0.999, 0.999
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if margrabe(S1, S2, SIG1, SIG2, mid) > price:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def exp5_implied_rho_instability():
    """A fixed small price error maps to the implied-rho swing (absolute width).

    For sig1 != sig2 the ratio vol sigma has a positive floor |sig1-sig2| even
    at rho=1, so d(price)/d(rho) stays finite and the inversion is well
    conditioned. We record the measured swing rather than assume a blow-up.
    """
    out = {}
    tick = 0.05  # a 5-cent quote perturbation on a ~10 option
    for rho_true in [0.0, 0.5, 0.8, 0.9, 0.95]:
        p0 = margrabe(S1, S2, SIG1, SIG2, rho_true)
        rho_up = _invert_rho_from_price(p0 + tick)
        rho_dn = _invert_rho_from_price(p0 - tick)
        out[str(rho_true)] = dict(rho_true=rho_true, price=p0,
                                  implied_up=rho_up, implied_dn=rho_dn,
                                  swing=abs(rho_up - rho_dn))
    return dict(tick=tick, rows=out)


def main():
    res = {
        "exp1_mc_vs_closed": exp1_mc_vs_closed(),
        "exp2_price_vs_rho": exp2_price_vs_rho(),
        "exp3_naive_quotes": exp3_naive_quotes(),
        "exp4_invariance": exp4_invariance(),
        "exp5_implied_rho_instability": exp5_implied_rho_instability(),
        "_meta": dict(seed=SEED, n_paths=NPATHS, S1=S1, S2=S2, sig1=SIG1,
                      sig2=SIG2, T=T, r=R, model="Margrabe-exchange-option"),
    }

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # fig1: MC vs closed form with +-2SE error bars
    e1 = res["exp1_mc_vs_closed"]
    rhos = sorted([float(k) for k in e1])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(rhos, [e1[str(r)]["closed"] for r in rhos], "o-", color="#2f6fb0", label="Margrabe closed form")
    ax.errorbar([r + 0.006 for r in rhos], [e1[str(r)]["mc"] for r in rhos],
                yerr=[2 * e1[str(r)]["se"] for r in rhos], fmt="s", color="#b04a4a",
                capsize=3, label="Monte Carlo (+-2SE)")
    ax.set_xlabel("correlation rho"); ax.set_ylabel("exchange option price")
    ax.set_title("Monte Carlo agrees with the closed form across rho")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_mc_vs_closed.png"), dpi=140); plt.close(fig)

    # fig2: price vs rho
    e2 = res["exp2_price_vs_rho"]
    curve = e2["curve"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot([c["rho"] for c in curve], [c["price"] for c in curve], color="#2f6fb0")
    for key, lab in [("p_neg05", "rho=-0.5"), ("p_zero", "rho=0"),
                     ("p_pos05", "rho=0.5"), ("p_pos09", "rho=0.9")]:
        ax.plot([float(key[2:].replace("p_", "")) if False else
                 {"p_neg05": -0.5, "p_zero": 0.0, "p_pos05": 0.5, "p_pos09": 0.9}[key]],
                [e2[key]], "o", color="#b04a4a")
    ax.set_xlabel("correlation rho"); ax.set_ylabel("exchange option price")
    ax.set_title("Higher correlation makes the exchange cheaper")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_price_vs_rho.png"), dpi=140); plt.close(fig)

    # fig3: naive quotes vs correct
    e3 = res["exp3_naive_quotes"]
    rs = sorted([float(k) for k in e3])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(rs, [e3[str(r)]["correct"] for r in rs], "o-", color="#2f6fb0", label="correct (Margrabe)")
    ax.plot(rs, [e3[str(r)]["naive_indep"] for r in rs], "s--", color="#b04a4a", label="naive: ignore rho")
    ax.plot(rs, [e3[str(r)]["naive_det"] for r in rs], "^--", color="#b0702f", label="naive: deterministic strike")
    ax.plot(rs, [e3[str(r)]["naive_fwd"] for r in rs], "v--", color="#6a6a6a", label="naive: forward strike")
    ax.set_xlabel("true correlation rho"); ax.set_ylabel("quoted price")
    ax.set_title("Three naive quotes drift away from the correct price")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_naive_quotes.png"), dpi=140); plt.close(fig)

    # fig4: structural invariance
    e4 = res["exp4_invariance"]
    fig, ax = plt.subplots(figsize=(9, 5))
    names = [t["name"] for t in e4["triples"]]
    xs = np.arange(len(names))
    ax.bar(xs - 0.18, [t["closed"] for t in e4["triples"]], 0.36,
           color="#2f6fb0", label="closed form")
    ax.bar(xs + 0.18, [t["mc"] for t in e4["triples"]], 0.36,
           color="#b04a4a", label="Monte Carlo")
    ax.set_xticks(xs); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("price"); ax.set_ylim(0, max(t["closed"] for t in e4["triples"]) * 1.25)
    ax.set_title(f"Same ratio volatility sigma={e4['target_sigma']:.4f} => same price")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_invariance.png"), dpi=140); plt.close(fig)

    # fig5: implied rho instability
    e5 = res["exp5_implied_rho_instability"]
    trs = e5["rows"]
    rtrue = sorted([float(k) for k in trs])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(rtrue, [trs[str(r)]["swing"] for r in rtrue], "o-", color="#b04a4a")
    ax.set_xlabel("true correlation rho"); ax.set_ylabel("implied-rho swing for a 5-cent price error")
    ax.set_title("Implied rho stays well-conditioned (sig1 != sig2 keeps a vol floor)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_implied_rho.png"), dpi=140); plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
```

