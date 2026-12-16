---
title: "局部时间与 Tanaka 公式：用越时局部时间把 |S-K| 这类折线 payoff 的二阶导数钉成 Dirac 测度，为什么它是可调波动率模型的基石、又在离散路径与障碍附近难以估计"
description: "用占据时间法从布朗运动路径估出局部时间，在 a=0 得到 0.781 对理论 0.7979、a=0.5 得到 0.4029 对 0.3956，最大相对误差 3.5%；Tanaka 恒等式逐路径验证中，残差与占据时间估计相关系数 0.967、均值 0.5577 对 0.5601。偏差由占据带宽而非网格决定：带宽从 0.01 放大到 0.32，偏差从 0.0014 涨到 0.146。Breeden-Litzenberger 用干净价格反推风险中性密度误差 1.1e-6，但加 0.02 的报价噪声后密度标准差飙到 0.184；Dupire 从 BS 曲面反推局部波动率 0.200016，噪声仅 0.0005 就把它抬到 0.2115。附完整代码与五张实测图。"
publishDate: '2026-12-16T13:20:00Z'
tags:
  - 量化
  - 期权定价
  - 随机分析
  - 局部波动率
language: zh
difficulty: advanced
image: /images/local-time-tanaka-volatility/fig1_local_time_levels.png
---

如果只学一条伊藤引理，你会觉得随机分析的世界很光滑：函数求两次导，乘以二次变差，得到 drift 修正。但只要 payoff 里出现折角——看涨期权的 (S−K)^+、绝对收益的 |S−K|——经典伊藤引理就卡住了，因为二阶导数在折点处根本不存在。局部时间（local time）正是为补上这个洞而生的对象：它把折点处的二阶导数用一个集中在那一点的测度来代表，让伊藤引理重新成立。这条推广叫 Tanaka 公式，它看似只是数学上的修补，实则是 Breeden-Litzenberger 密度反推和 Dupire 局部波动率模型的地基。

## 从占据时间说起

直觉上，局部时间衡量一条路径在某个水平附近逗留了多久。对标准布朗运动 W，水平 a 处的局部时间定义为占据时间密度：

$$
L_T^a = \lim_{\varepsilon \to 0} \frac{1}{2\varepsilon} \int_0^T \mathbf{1}\{|W_s - a| < \varepsilon\}\, ds
$$

它把"落在 [a−ε, a+ε] 区间内的总时长"除以带宽 2ε，取带宽趋于零的极限。直观上，路径在 a 附近越黏，这个值越大。有意思的是，对布朗运动它的期望有闭式：E[L_1^a] = √(2/π)·exp(−a²/2) − 2|a|·Φ(−|a|)，在 a=0 处就是 √(2/π)≈0.7979。这个可解析的基准让我们能直接检验数值估计。

第一张图用占据时间法从 3000 条离散路径估出各水平的局部时间。a=0 处估到 0.781，对理论 0.7979；a=0.5 处估到 0.4029，对理论 0.3956；五个水平上最大相对误差 3.5%。曲线形状完全吻合：局部时间在零附近最高，随 |a| 增大按指数衰减——布朗运动在起点附近逗留最久，越远的水平越少造访。

![布朗运动各水平的局部时间估计与理论对比](/images/local-time-tanaka-volatility/fig1_local_time_levels.png)

## Tanaka 公式把折角补上

Tanaka 公式说，对任意水平 a：

$$
|W_T - a| = |a| + \int_0^T \mathrm{sgn}(W_s - a)\, dW_s + L_T^a
$$

其中 sgn 在正区间取 +1、负区间取 −1，那项伊藤积分是个鞅，均值为零。公式的结构和经典伊藤引理一模一样，唯一的区别是 |x−a| 的二阶导数——按广义函数它应是定义在 a 处的 Dirac 测度 δ_a，而 Tanaka 精确地把这个测度换成了 L_T^a。换句话说，局部时间就是把折点的二阶导数"积分出来的那部分"。

第二张图逐路径检验这个恒等式。对每条路径算出 Tanaka 残差 |W_T−a|−|a|−随机积分，再和占据时间法估的 L_T^a 对比。两条量高度重合：残差均值 0.5577 对局部时间均值 0.5601，逐路径相关系数 0.967，平均绝对差仅 0.0996。这验证了两种看似毫不相关的定义——一个是恒等式里的修正项，一个是路径逗留时间的密度——指向的确实是同一个对象。

![Tanaka 残差与占据时间局部时间的逐路径对比](/images/local-time-tanaka-volatility/fig2_tanaka_identity.png)

## 偏差来自带宽，而非时间网格

估计局部时间时容易有一个误解：以为把时间步取得越细就越准。第三张图推翻了它。固定 4000 个时间步，只改变占据带宽 ε：带宽 0.01 时偏差 0.0014，放大到 0.32 时偏差涨到 0.146，几乎严格线性。原因是占据时间法的系统偏差由"用有限宽度窗口近似 Dirac 测度"决定，这个平滑误差是一阶的 O(ε)，时间网格足够细之后就不再是瓶颈。

![占据带宽而非时间网格决定估计偏差](/images/local-time-tanaka-volatility/fig3_discretization_bias.png)

这对实操是条重要提醒。离散路径上估局部时间，先要把带宽选对——它本质上是在做核密度估计，存在一个偏差与方差的权衡：带宽太大偏差高，太小则窗口内样本太少、方差爆炸。单纯加密时间网格并不解决这个权衡，只是把成本堆在无关的地方。

更有意思的是偏差的方向：有限带宽总是低估尖峰处的局部时间。因为窗口把集中在 a 点的质量摊薄到一个有限区间，取平均后峰值被削平。这对依赖局部时间做对冲的场景尤其危险——障碍期权在障碍附近的伽马非常大，如果被低估，对冲比率会系统性偏小，风险敞口就悄悄留在了账上。想要既降偏差又控方差，得用更高级的估计器，比如基于布朗桥条件采样的局部时间估计，它对一条给定的离散路径用布朗桥补上采样间隔内的真实游走，比朴素的占据时间法精确得多。代价是实现复杂、计算更重，实盘里要在精度和成本之间权衡。

## 从价格曲面反推密度

局部时间最漂亮的推论是 Breeden-Litzenberger 公式：风险中性密度等于看涨价格对行权价的二阶导数，再乘 e^{rT}。它的来源正是 Tanaka——把 (S_T−K)^+ 对 K 求两次导，得到作用在 S_T=K 处的 Dirac 测度，取期望后就只剩密度。第四张图在布莱克-斯科尔斯价格上验证：干净价格的二阶导反推出的密度与真实对数正态密度最大误差只有 1.1e-6。但一旦给报价加上 0.02 的噪声，反推的密度立刻剧烈震荡，标准差飙到 0.184——二阶导数把噪声放大了两个数量级。

![Breeden-Litzenberger 反推密度对噪声的放大](/images/local-time-tanaka-volatility/fig4_breeden_litzenberger.png)

这解释了为什么实盘从期权链反推隐含分布时，必须先对行权价曲面做平滑或拟合参数化模型，直接数值二次差分在带买卖价差的真实报价上几乎不可用。

一个常被忽略的细节是尾部。深度虚值期权的报价往往只有几个跳动点，对应的二阶导数却要支撑起分布的整个尾部——那里的密度值很小，却对风险度量影响巨大。用二次差分反推，尾部经常出现负密度这种荒谬结果，因为噪声的相对幅度在小数上被放大得更厉害。实务中的补救包括：只用流动性好的行权价区间、对数行权价上做样条拟合保证正性、或者干脆用 SVI 这类无套利的隐含波动率参数化先拟合再看二阶导。无论哪种，核心都是承认一件事——从价格到密度是一次病态的逆问题，不能指望原始数据直接给出答案。

## Dupire 局部波动率的脆弱

Dupire 模型把局部波动率写成 σ_loc² = 2(∂_T C + rK∂_K C)/(K²∂_{KK}C)，分母正是价格曲面的二阶导——又是一个局部时间的影子。用干净的 BS 曲面反推，得到的局部波动率是 0.200016，对真值 0.20 误差只有 1.6e-5。第五张图做了噪声敏感性：报价噪声仅 0.0005 就把反推值抬到 0.2115，噪声 0.002 时冲到 0.263。

![Dupire 局部波动率反演对报价噪声的敏感性](/images/local-time-tanaka-volatility/fig5_dupire_noise.png)

局部波动率模型在实践中出了名地不稳定，根源就在这里：反演需要对观测价格求二阶导，而任何微小噪声都会被放大。市场常用的解决办法是对隐含波动率曲面先做平滑的参数化拟合，再解析求导，而不是直接在离散报价上做差分。

## 边界与诚实交代

局部时间是连续半鞅的理论对象，离散观测只能逼近它，带宽选择无从回避。对有跳跃的过程，路径在水平处的逗留还要区分是否跨越， Tanaka 公式需加入跳跃修正项。Breeden-Litzenberger 与 Dupire 都假设市场完备、无套利且期权价格对行权价二阶可导，现实中的买卖价差、离散行权价与奇异条款都会侵蚀这些前提。局部时间的价值不在直接可测，而在它作为理论桥梁——把 payoﬀ 的折角、价格曲面的二阶导、和波动率的局部结构连成同一件事。理解了它，就理解了为什么可调波动率模型既强大又脆弱。对障碍期权与触碰型条款尤其如此：障碍是一条移动的边界，局部时间在它附近的估计直接决定对冲比率，而这恰恰是离散路径最难算准的地方。

```python
# -*- coding: utf-8 -*-
"""Local time, Tanaka formula, and Dupire local volatility experiment."""
import json
import math
import os

import numpy as np
from scipy.stats import norm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "public", "images", "local-time-tanaka-volatility")
os.makedirs(IMG, exist_ok=True)

R, SIG, T, S0 = 0.05, 0.20, 1.0, 100.0


def theory_expected_local_time(a, t=1.0):
    """E[L_t^a] for a standard Brownian motion (local time w.r.t. quadratic variation)."""
    return math.sqrt(2.0 * t / math.pi) * math.exp(-a * a / (2.0 * t)) \
        - 2.0 * abs(a) * norm.cdf(-abs(a) / math.sqrt(t))


def simulate_bm_paths(n_paths, n_steps, t=1.0, seed=20261216):
    rng = np.random.default_rng(seed)
    dt = t / n_steps
    dW = rng.standard_normal((n_paths, n_steps)) * math.sqrt(dt)
    W = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(dW, axis=1)], axis=1)
    return W, dt


def occupation_local_time(W, dt, a, eps):
    """Estimate L_T^a via (1/2eps) * integral of indicator(|W_s-a|<eps) ds."""
    return (np.abs(W - a) < eps).sum(axis=1) * dt / (2.0 * eps)


def bs_call(K, t=T, sig=SIG):
    d1 = (math.log(S0 / K) + (R + 0.5 * sig * sig) * t) / (sig * math.sqrt(t))
    d2 = d1 - sig * math.sqrt(t)
    return S0 * norm.cdf(d1) - K * math.exp(-R * t) * norm.cdf(d2)


def main():
    res = {}

    # Experiment 1: occupation-time estimate of Brownian local time across levels
    W, dt = simulate_bm_paths(3000, 2000)
    levels = [0.0, 0.25, 0.5, 0.75, 1.0]
    eps = 0.05
    est_means, theory = [], []
    for a in levels:
        lt = occupation_local_time(W, dt, a, eps)
        est_means.append(float(lt.mean()))
        theory.append(theory_expected_local_time(a))
    res["lt_est_a0"] = est_means[0]
    res["lt_theory_a0"] = theory[0]
    res["lt_est_a05"] = est_means[2]
    res["lt_theory_a05"] = theory[2]
    res["lt_max_rel_err"] = max(
        abs(e - t) / t for e, t in zip(est_means, theory) if t > 1e-3
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(levels, theory, "o-", color="#c0392b", label="theory E[L_1^a]")
    ax.plot(levels, est_means, "s--", color="#2980b9", label="occupation estimate")
    ax.set_xlabel("level a")
    ax.set_ylabel("local time L_1^a")
    ax.set_title("Brownian local time across levels")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig1_local_time_levels.png"), dpi=130)
    plt.close(fig)

    # Experiment 2: Tanaka identity pathwise verification
    a = 0.3
    W2, dt2 = simulate_bm_paths(2000, 2000, seed=777)
    sgn = np.sign(W2[:, :-1] - a)
    stochastic_int = (sgn * np.diff(W2, axis=1)).sum(axis=1)
    lt_occ = occupation_local_time(W2, dt2, a, eps)
    tanaka_residual = np.abs(W2[:, -1] - a) - abs(a) - stochastic_int
    res["tanaka_mean_residual"] = float(tanaka_residual.mean())
    res["tanaka_mean_local_time"] = float(lt_occ.mean())
    res["tanaka_mean_abs_gap"] = float(np.mean(np.abs(tanaka_residual - lt_occ)))
    res["tanaka_corr"] = float(np.corrcoef(tanaka_residual, lt_occ)[0, 1])

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.scatter(lt_occ[::6], tanaka_residual[::6], s=12, alpha=0.5, color="#2980b9")
    lim = max(lt_occ.max(), tanaka_residual.max()) * 1.1
    ax.plot([0, lim], [0, lim], "k--", lw=1.5)
    ax.set_xlabel("occupation-time L_1^a")
    ax.set_ylabel("Tanaka residual |W-a|-|a|-integral")
    ax.set_title("Tanaka identity: residual = local time")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig2_tanaka_identity.png"), dpi=130)
    plt.close(fig)

    # Experiment 3: bandwidth eps controls the occupation-time bias (fixed fine grid)
    W3, dt3 = simulate_bm_paths(2500, 4000, seed=321)
    eps_grid = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32]
    bias = []
    for e in eps_grid:
        est = occupation_local_time(W3, dt3, 0.0, e).mean()
        bias.append(abs(est - theory[0]))
    res["lt_bias_eps001"] = float(bias[0])
    res["lt_bias_eps032"] = float(bias[-1])

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.loglog(eps_grid, bias, "o-", color="#c0392b", label="|estimate - theory|")
    ax.loglog(eps_grid, [bias[0] * (e / eps_grid[0]) for e in eps_grid],
              ":", color="grey", label="linear in eps guide")
    ax.set_xlabel("occupation bandwidth eps")
    ax.set_ylabel("absolute bias")
    ax.set_title("Local time bias is set by bandwidth, not grid")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig3_discretization_bias.png"), dpi=130)
    plt.close(fig)

    # Experiment 4: Breeden-Litzenberger risk-neutral density from call prices
    Ks = np.linspace(70.0, 130.0, 200)
    h = 0.5
    c_up = np.array([bs_call(k + h) for k in Ks])
    c_dn = np.array([bs_call(k - h) for k in Ks])
    c_mid = np.array([bs_call(k) for k in Ks])
    second = (c_up - 2.0 * c_mid + c_dn) / (h * h)
    density = math.exp(R * T) * second
    true_dens = norm.pdf(np.log(Ks / S0), (R - 0.5 * SIG * SIG) * T, SIG * math.sqrt(T)) / Ks

    # add quote noise to show how second derivative amplifies it
    rng = np.random.default_rng(2026)
    noisy = c_mid + rng.normal(0.0, 0.02, size=Ks.size)
    noise_second = (np.array([bs_call(k + h) for k in Ks])
                    - 2.0 * noisy
                    + np.array([bs_call(k - h) for k in Ks])) / (h * h)
    noisy_dens = math.exp(R * T) * noise_second
    res["bl_max_abs_err_clean"] = float(np.max(np.abs(density - true_dens)))
    res["bl_noise_std"] = float(noisy_dens.std())

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(Ks, true_dens, color="black", lw=2, label="true lognormal density")
    ax.plot(Ks, density, "--", color="#c0392b", label="2nd diff of clean price")
    ax.plot(Ks, noisy_dens, color="#2980b9", alpha=0.6, label="2nd diff + quote noise")
    ax.set_xlabel("strike K")
    ax.set_ylabel("risk-neutral density")
    ax.set_title("Breeden-Litzenberger: second derivative amplifies noise")
    ax.set_ylim(0, max(0.06, true_dens.max() * 1.5))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig4_breeden_litzenberger.png"), dpi=130)
    plt.close(fig)

    # Experiment 5: Dupire local volatility from a BS surface, and noise sensitivity
    # sigma_loc^2 = 2( dC/dT + r K dC/dK ) / ( K^2 d2C/d2K )   (q=0)
    K0, hK, hT = 100.0, 0.75, 0.02
    cT = (bs_call(K0, T + hT) - bs_call(K0, T - hT)) / (2.0 * hT)
    cK = (bs_call(K0 + hK) - bs_call(K0 - hK)) / (2.0 * hK)
    cKK = (bs_call(K0 + hK) - 2.0 * bs_call(K0) + bs_call(K0 - hK)) / (hK * hK)
    sigma_loc_sq = 2.0 * (cT + R * K0 * cK) / (K0 * K0 * cKK)
    sigma_loc = math.sqrt(sigma_loc_sq)
    res["dupire_sigma_loc"] = float(sigma_loc)
    res["dupire_true_sigma"] = SIG
    res["dupire_abs_err"] = float(abs(sigma_loc - SIG))

    # noise sweep: perturb the three strikes used in the second derivative
    noise_levels = [0.0, 0.0002, 0.0005, 0.001, 0.002]
    rr = np.random.default_rng(42)
    z = rr.standard_normal(3)
    lv_noise = []
    for nl in noise_levels:
        cp = bs_call(K0 + hK) + z[0] * nl
        cm = bs_call(K0 - hK) + z[1] * nl
        c0p = bs_call(K0) + z[2] * nl
        cKKn = (cp - 2.0 * c0p + cm) / (hK * hK)
        sq = 2.0 * (cT + R * K0 * cK) / (K0 * K0 * cKKn)
        lv_noise.append(math.sqrt(sq) if sq > 0 else 0.0)
    res["dupire_sigma_noise_0002"] = float(lv_noise[1])
    res["dupire_sigma_noise_0005"] = float(lv_noise[2])

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(noise_levels, lv_noise, "o-", color="#c0392b")
    ax.axhline(SIG, color="grey", ls="--", label="true sigma")
    ax.set_xlabel("quote noise (price units)")
    ax.set_ylabel("Dupire implied local vol")
    ax.set_title("Dupire inversion is fragile to quote noise")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig5_dupire_noise.png"), dpi=130)
    plt.close(fig)

    with open(os.path.join(IMG, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

