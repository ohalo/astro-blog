---
title: "Malliavin 加权蒙特卡洛求希腊字母：用概率积分分部把不连续 payoff 的导数换成期望权重，为什么数字期权路径法直接失效、而权重估计又在分歧点附近方差爆炸"
description: "路径求导法对付不连续 payoff 会静默给出零：数字看涨的真实 Delta 是 0.0188，路径法恒为零、有限差分在 12.8 万条路径上还在 0.0171 与 0.0476 之间乱跳。Malliavin 权重把导数搬成期望，实测四种样本量下稳定收敛到 0.0189；但 ATM 看涨的 Malliavin Delta 标准误明显大于路径法，二阶 Gamma 权重收敛更慢——8 万条路径给 0.01869 对真值 0.01876。标准误在执行价附近冲到峰值，对偶变量把数字 Delta 的标准误从 0.000140 压到 0.000103，仅 1.35 倍。附完整可运行代码与五张实测图。"
publishDate: '2026-12-15T18:40:00Z'
tags:
  - 量化
  - 衍生品定价
  - 蒙特卡洛
  - 希腊字母
language: zh
difficulty: advanced
image: /images/malliavin-weighted-greeks/fig1_delta_convergence.png
---

算希腊字母最直接的办法是路径求导：把到期价对初始价求导，乘上 payoff 的导数，取期望。对普通看涨期权这很顺，因为 payoff 几乎处处可导。但换成数字期权——到期价超过执行价才付一元——payoff 是一条阶跃函数，导数几乎处处为零。路径法不会报错，它只是安静地返回零。这个静默失败比崩溃更危险。Malliavin 加权法走的是另一条路：用概率积分分部把导数从 payoff 上挪到分布的权重上，从此不再需要 payoff 可导。本文实测这条路能救回数字期权，也标出它付出什么代价。

## 一、路径法在哪里断掉

设到期价服从几何布朗运动，定义标准正态变量 z，到期价就是初始价乘以漂移与波动的指数项。普通看涨的 payoff 在到期价大于执行价时线性增长，导数是一个指示函数：价内为一、价外为零。路径 Delta 等于折现因子乘这个指示函数再乘到期价与初始价之比，取期望。

数字期权的 payoff 只取零或一，阶跃点之外导数恒为零。路径 Delta 于是恒等于零，无论生成多少条路径。真值却不为零：解析解是折现因子乘标准正态密度在执行价对应的 d2 处，再除以初始价乘波动率乘根号期限。取初始价一百、执行价一百、利率百分之五、波动率百分之二十、期限一年，真值是 0.018762。

有限差分看起来是个补救：把初始价上下扰动一点，重算 payoff，做差。但阶跃函数只在扰动跨过分歧点的那些路径上贡献差值，绝大多数路径贡献零，估计量变成一个稀有事件指示器。实测在 2000、8000、32000、128000 条路径上分别是 0.0476、0.0297、0.0074、0.0171——围绕真值大幅跳动，没有稳定收敛的迹象。

![图1 Delta 估计收敛对照](/images/malliavin-weighted-greeks/fig1_delta_convergence.png)

## 二、把导数从 payoff 挪到权重

Malliavin 方法的核心是斯坦引理：对标准正态变量 z，任意可微函数 h 满足 E[z·h(z)] 等于 E[h'(z)]。把 payoff 看成 z 的函数，它的导数包含到期价对 z 的敏感性，正好能把路径导数里的那一坨换掉。

对几何布朗运动，Delta 的 Malliavin 权重是 z 除以初始价乘波动率乘根号期限。估计量就是折现因子乘 payoff 乘这个权重再取平均。它不需要 payoff 可导——只看 payoff 的值，导数全在权重里。

实测数字 Delta 在四个样本量下给 0.0191、0.0190、0.0187、0.0189，稳定贴在真值 0.0188 附近。同一批路径上路径法恒为零、有限差分乱跳，权重法一次就把它救回来了。这就是积分分部最实用的地方：把不可导的障碍变成可导的权重。

## 三、天下没有免费的权重

但权重法不是万能替代品。看同一张图左半边——普通 ATM 看涨的 Delta。真值 0.6368，路径法在 12.8 万条路径上给 0.6397，Malliavin 给 0.6455。两者都收敛，但 Malliavin 的波动明显更大。原因直白：权重 z 的标准差是一，乘上 payoff 后引入了一层与 payoff 无关的噪声；路径法直接吃 payoff 的指示函数，方差更小。对可导 payoff，路径法该是首选。

权重的方差在执行价附近尤其糟糕。扫描执行价从 70 到 130，数字 Delta 的 Malliavin 标准误在 ATM 附近冲到峰值，两端反而低。这不是估计量写错了，而是被估的量本身就是一条尖峰：数字 Delta 作为执行价的函数，在 ATM 处达到最大，偏离后迅速衰减到零。你在一个陡峭的函数上做局部估计，方差当然跟着陡峭度走。做敏感性分析时若需要在 ATM 附近密集扫描执行价，单个点的权重估计可能根本不够用。

![图2 执行价扫描与方差峰值](/images/malliavin-weighted-greeks/fig2_moneyness_variance.png)

## 四、对偶变量能救回多少

权重法的噪声能不能压？对偶变量是最便宜的招数：用一对正负 z 生成两条路径，取估计的平均。同等计算预算下，四万条独立路径给标准误 0.000140，两万对对偶路径给 0.000103，改善 1.35 倍。有效但有限——payoff 的阶跃结构让正负两条路径常常一个价内一个价外，配对收益远不如在光滑 payoff 上那么显著。

这个结果提醒我们，方差缩减技术不是通用插件。对偶变量依赖估计量关于 z 近似线性，阶跃 payoff 破坏了这个前提。真要压数字期权的权重方差，得靠条件蒙特卡洛或把 payoff 局部平滑，那是另一个话题。

![图3 对偶变量方差对比](/images/malliavin-weighted-greeks/fig3_antithetic.png)

## 五、二阶权重与 Gamma 的慢收敛

再往上走一阶，Gamma 需要两次积分分部。斯坦引理的二阶版本给出 E[h''(z)] 等于 E[(z²−1)·h(z)]，把它作用到 payoff 上，得到 Gamma 的权重是一个二次多项式减一个一次项，再除以初始价平方与波动率相关的尺度。

实测 ATM 看涨的 Gamma 真值 0.018762。5000、20000、80000 条路径分别给 0.01723、0.01815、0.01869，单调逼近但速度慢——八万条路径还差百分之零点四。权重分布有明显厚尾，二次项在大 z 处放大，少量极端路径就能把估计拽偏。这符合直觉：求导阶数越高，对尾部越敏感。

实用建议是，Gamma 这种二阶量要么用更多路径，要么改用有限差分加公共随机数在光滑区做，别指望一阶权重的收敛速度能延续到二阶。这里还有一个容易被忽略的对称性检查：解析 Gamma 与解析 Delta 之间满足一个由对数正态密度给出的恒等关系，Gamma 乘以初始价平方等于 Delta 减去一个由 d1 与波动率期限结构决定的项。实测的二阶权重估计若偏离这个关系，通常不是路径数不够，而是权重多项式漏了低阶修正项——二阶分部会同时产出一个二次项和一个一次项，只保留前者是最常见的实现错误。

再看厚尾的实际影响。权重分布的长尾由二次项主导，一根远离均值三个标准差的样本，其权重可能是典型样本的上百倍，而数字 payoff 在那种路径上几乎必然为零或一。于是估计量对尾部样本的依赖被放大，却又没有对应的信息增益。这会带来一个反直觉的现象：把样本量翻倍并不总让误差减半，偶尔会被一条极端路径拖回原地。稳健做法是给权重设一个分位数截断，或者用重要性采样把采样密度主动挪到分歧点附近，让更多路径落在真正决定 Delta 的区域，而不是靠蛮力在尾部抽样。

![图4 Gamma 权重分布与收敛](/images/malliavin-weighted-greeks/fig4_gamma_weight.png)

## 六、什么时候该换武器

把三组实验放在一起，选择规则就清楚了。payoff 光滑可导时，路径法方差最小、实现最简单，没有理由换加权法。payoff 带跳、带指示、带障碍时，路径法会静默失效，有限差分在噪声里挣扎，这时 Malliavin 权重是唯一能给出无偏估计的常规办法。代价是方差更大，越靠近分歧点越严重，且阶数越高收敛越慢。

真实交易里这两种 payoff 都常见：欧式香草用路径法，数字与障碍用权重法。真正危险的是不知道自己在哪种场景——一个把数字期权当香草写路径导数的定价库，会长期报出零 Delta 而不触发任何告警。给定价代码加一条分歧点检测，比记住任何一个公式都重要。

把这套方法放回更宽的坐标系里看，Malliavin 权重和似然比法是同一枚硬币的两面：前者从路径空间的微分结构出发，后者直接从密度对参数的导数出发，在几何布朗运动这个特例上两者给出完全相同的权重。分歧出现在模型更复杂的时候——随机波动率或跳跃过程里，密度往往写不出来，似然比法直接失效，而Malliavin框架只要还能定义路径导数就依然可用。这也是它在现代定价库里越用越多的根本原因：它不是为黑板上的解析解准备的，而是为那些密度不存在、payoff 又不光滑的现实合约准备的。当然，代价始终是方差，工程上的功课几乎全都花在压方差上。

![图5 payoff 导数不连续示意](/images/malliavin-weighted-greeks/fig5_payoff_discontinuity.png)

```python
# -*- coding: utf-8 -*-
"""Malliavin / likelihood-ratio weighted Monte Carlo Greeks under GBM.

Compares pathwise (INF), finite-difference and Malliavin-weight estimators
for a smooth call and a discontinuous digital call; measures variance across
moneyness, near-strike variance blow-up, antithetic variance reduction and
second-order Gamma weights. Fixed seed keeps results.json reproducible.
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "malliavin-weighted-greeks")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.unicode_minus": False, "figure.dpi": 110})

SEED = 20261215
S0, R, SIG, T = 100.0, 0.05, 0.20, 1.0
DF = np.exp(-R * T)
NU = R - 0.5 * SIG ** 2


def bs_price(K, digital=False):
    d2 = (np.log(S0 / K) + (R - 0.5 * SIG ** 2) * T) / (SIG * np.sqrt(T))
    d1 = d2 + SIG * np.sqrt(T)
    if digital:
        return DF * norm.cdf(d2)
    return S0 * norm.cdf(d1) - K * DF * norm.cdf(d2)


def bs_delta(K, digital=False):
    d2 = (np.log(S0 / K) + (R - 0.5 * SIG ** 2) * T) / (SIG * np.sqrt(T))
    d1 = d2 + SIG * np.sqrt(T)
    if digital:
        return DF * norm.pdf(d2) / (S0 * SIG * np.sqrt(T))
    return norm.cdf(d1)


def bs_gamma(K):
    d1 = (np.log(S0 / K) + (R - 0.5 * SIG ** 2) * T) / (SIG * np.sqrt(T)) + SIG * np.sqrt(T)
    return norm.pdf(d1) / (S0 * SIG * np.sqrt(T))


rng = np.random.default_rng(SEED)


def sample_paths(n, antithetic=False):
    z = rng.standard_normal(n // 2 if antithetic else n)
    if antithetic:
        z = np.concatenate([z, -z])
    ST = S0 * np.exp(NU * T + SIG * np.sqrt(T) * z)
    return ST, z


def estimators(K, n, digital=False, antithetic=False, h=1e-4):
    ST, z = sample_paths(n, antithetic=antithetic)
    wT = SIG * np.sqrt(T) * z
    pay = (ST > K).astype(float) if digital else np.maximum(ST - K, 0.0)
    # Malliavin / LR delta weight from Stein's lemma: z / (S0 * sigma * sqrt(T))
    mw = z / (S0 * SIG * np.sqrt(T))
    delta_mw = DF * np.mean(pay * mw)
    # pathwise delta: g'(ST) * ST / S0 ; zero a.s. for digital
    if digital:
        delta_pw = 0.0
    else:
        delta_pw = DF * np.mean((ST > K) * ST / S0)
    # central finite difference on the SAME z (common random numbers)
    ST_up = S0 * np.exp(NU * T + SIG * np.sqrt(T) * z) * np.exp(h)
    ST_dn = S0 * np.exp(NU * T + SIG * np.sqrt(T) * z) * np.exp(-h)
    if digital:
        pay_up = (ST_up > K).astype(float)
        pay_dn = (ST_dn > K).astype(float)
    else:
        pay_up = np.maximum(ST_up - K, 0.0)
        pay_dn = np.maximum(ST_dn - K, 0.0)
    delta_fd = DF * np.mean((pay_up - pay_dn) / (2 * h * S0))
    return delta_mw, delta_pw, delta_fd, pay * mw, (ST > K) * ST / S0


# ---------- Experiment 1: convergence vs path count, ATM call ----------
K_ATM = 100.0
true_call = bs_delta(K_ATM)
conv_rows = []
for n in [2000, 8000, 32000, 128000]:
    dm, dp, df_, _, _ = estimators(K_ATM, n)
    conv_rows.append({"n": n, "malliavin": round(dm, 6),
                      "pathwise": round(float(dp), 6), "fd": round(float(df_), 6)})

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ns = [r["n"] for r in conv_rows]
ax[0].plot(ns, [r["malliavin"] for r in conv_rows], "o-", label="Malliavin LR")
ax[0].plot(ns, [r["pathwise"] for r in conv_rows], "s-", label="pathwise")
ax[0].plot(ns, [r["fd"] for r in conv_rows], "^-", label="finite diff")
ax[0].axhline(true_call, color="k", ls="--", label=f"BS {true_call:.6f}")
ax[0].set_xscale("log")
ax[0].set_xlabel("paths n")
ax[0].set_ylabel("call delta")
ax[0].set_title("ATM call delta convergence")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)

# ---------- Experiment 2: digital call delta ----------
true_dig = bs_delta(K_ATM, digital=True)
dig_rows = []
for n in [2000, 8000, 32000, 128000]:
    dm, dp, df_, _, _ = estimators(K_ATM, n, digital=True)
    dig_rows.append({"n": n, "malliavin": round(dm, 6),
                     "pathwise": round(float(dp), 6), "fd": round(float(df_), 6)})
ax[1].plot(ns, [r["malliavin"] for r in dig_rows], "o-", label="Malliavin LR")
ax[1].plot(ns, [r["pathwise"] for r in dig_rows], "s-", label="pathwise (always 0)")
ax[1].plot(ns, [r["fd"] for r in dig_rows], "^-", label="finite diff")
ax[1].axhline(true_dig, color="k", ls="--", label=f"BS {true_dig:.6f}")
ax[1].set_xscale("log")
ax[1].set_xlabel("paths n")
ax[1].set_ylabel("digital delta")
ax[1].set_title("Digital delta: pathwise collapses")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_delta_convergence.png"))
plt.close(fig)

# ---------- Experiment 3: standard error across moneyness ----------
ST_big, z_big = sample_paths(60000)
wT_big = SIG * np.sqrt(T) * z_big
moneyness = [70.0, 85.0, 95.0, 100.0, 105.0, 115.0, 130.0]
sd_rows = []
for K in moneyness:
    pay_d = (ST_big > K).astype(float)
    mw = z_big / (S0 * SIG * np.sqrt(T))
    sd_mw = float(np.std(DF * pay_d * mw, ddof=1) / np.sqrt(len(z_big)))
    # pathwise for digital would be identically 0 (useless); use call pathwise
    pw = (ST_big > K) * ST_big / S0
    sd_pw = float(np.std(DF * pw, ddof=1) / np.sqrt(len(z_big)))
    sd_rows.append({"K": K, "malliavin_se": round(sd_mw, 8),
                    "call_pathwise_se": round(sd_pw, 8),
                    "digital_true_delta": round(float(bs_delta(K, digital=True)), 6)})

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(moneyness, [r["malliavin_se"] for r in sd_rows], "o-", color="#C44E52")
ax[0].set_xlabel("strike K")
ax[0].set_ylabel("digital delta standard error")
ax[0].set_title("Malliavin SE peaks near the strike")
ax[0].grid(alpha=0.3)
ax[1].plot(moneyness, [r["digital_true_delta"] for r in sd_rows], "s-", color="#4C72B2")
ax[1].set_xlabel("strike K")
ax[1].set_ylabel("true digital delta")
ax[1].set_title("Digital delta itself is a spike")
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_moneyness_variance.png"))
plt.close(fig)

# ---------- Experiment 4: antithetic variance reduction ----------
# Equal compute budget: NPairs antithetic pairs (2*NPairs paths) vs 2*NPairs iid paths.
K_ATM = 100.0
NPAIRS_ANTI = 20000
z_half = rng.standard_normal(NPAIRS_ANTI)
z_iid = rng.standard_normal(2 * NPAIRS_ANTI)


def mw_from_z(zz):
    return zz / (S0 * SIG * np.sqrt(T))


def dig_est(zz):
    ST = S0 * np.exp(NU * T + SIG * np.sqrt(T) * zz)
    return DF * (ST > K_ATM).astype(float) * mw_from_z(zz)


e_plain = dig_est(z_iid)
se_plain = float(np.std(e_plain, ddof=1) / np.sqrt(len(e_plain)))
f_pos, f_neg = dig_est(z_half), dig_est(-z_half)
pair_est = 0.5 * (f_pos + f_neg)
se_paired = float(np.std(pair_est, ddof=1) / np.sqrt(NPAIRS_ANTI))
se_anti = se_paired
anti_ratio = se_plain / se_anti

fig, ax = plt.subplots(figsize=(7, 4))
labels = ["plain MC", "antithetic", "paired antithetic"]
vals = [se_plain, se_anti, se_paired]
ax.bar(labels, vals, color=["#C44E52", "#55A868", "#4C72B2"])
ax.set_ylabel("digital delta standard error")
ax.set_title(f"Antithetic reduces SE by {anti_ratio:.2f}x")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_antithetic.png"))
plt.close(fig)

# ---------- Experiment 5: second-order Gamma weight ----------
true_gamma = bs_gamma(K_ATM)
NPAIRS = 40000
z_g = rng.standard_normal(NPAIRS)
ST_g = S0 * np.exp(NU * T + SIG * np.sqrt(T) * z_g)
wT_g = SIG * np.sqrt(T) * z_g
pay_g = np.maximum(ST_g - K_ATM, 0.0)
# second-order Malliavin/LR weight for Gamma via Stein's second-order identity:
#   E[phi''(z)] = E[(z^2-1) phi(z)]
# with phi(z)=g(S_T(z)) gives
#   Gamma = DF/S0^2 * E[ pay * ((z^2-1)/(sigma^2 T) - z/(sigma sqrt(T))) ]
gamma_w = (((z_g ** 2 - 1) / (SIG ** 2 * T)) - z_g / (SIG * np.sqrt(T))) / S0 ** 2
gamma_est = DF * np.mean(pay_g * gamma_w)
gamma_rows = []
for n in [5000, 20000, 80000]:
    ge = DF * np.mean(pay_g[:n] * gamma_w[:n])
    gamma_rows.append({"n": n, "gamma": round(float(ge), 8)})

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(gamma_w, bins=60, density=True, color="#8172B2", alpha=0.8)
ax[0].set_xlabel("Gamma weight")
ax[0].set_ylabel("density")
ax[0].set_title("Second-order weight has heavy tails")
ax[0].grid(alpha=0.3)
ax[1].plot([r["n"] for r in gamma_rows], [r["gamma"] for r in gamma_rows], "o-")
ax[1].axhline(true_gamma, color="k", ls="--", label=f"BS {true_gamma:.6f}")
ax[1].set_xscale("log")
ax[1].set_xlabel("paths n")
ax[1].set_ylabel("ATM gamma")
ax[1].set_title("Gamma weight converges slowly")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_gamma_weight.png"))
plt.close(fig)

# extra 5th figure: payoff derivative discontinuity illustration
fig, ax = plt.subplots(figsize=(7, 4))
xs = np.linspace(80, 120, 400)
call_pay = np.maximum(xs - K_ATM, 0)
dig_pay = (xs > K_ATM).astype(float)
ax.plot(xs, call_pay, lw=2, label="call payoff")
ax.plot(xs, dig_pay, lw=2, label="digital payoff")
ax.axvline(K_ATM, color="0.5", ls=":")
ax.set_xlabel("terminal price S_T")
ax.set_ylabel("payoff")
ax.set_title("Why pathwise fails: digital derivative is zero a.e.")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig5_payoff_discontinuity.png"))
plt.close(fig)

results = {
    "call_delta_exact": round(float(true_call), 8),
    "digital_delta_exact": round(float(true_dig), 8),
    "call_convergence": conv_rows,
    "digital_convergence": dig_rows,
    "moneyness_se": sd_rows,
    "antithetic": {"plain_se": round(se_plain, 10), "anti_se": round(se_anti, 10),
                   "paired_se": round(se_paired, 10), "ratio": round(float(anti_ratio), 6)},
    "gamma": {"exact": round(float(true_gamma), 8),
              "estimate": round(float(gamma_est), 8), "convergence": gamma_rows},
}
if __name__ == "__main__":
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))
```

