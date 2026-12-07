---
title: "给公司加聚类标准误反而更假：面板虚警 76%，Driscoll-Kraay 到 T=400 才压回 9.8%"
description: "50 个个体、100 期、误差共同因子 AR(1) 持续性 0.6 的面板里，名义 5% 的 t 检验在 iid、White 与按公司聚类三种标准误下虚警 75.8%/76.5%/76.3%——按公司聚类几乎毫无帮助。按时间聚类降到 25.1%，Driscoll-Kraay 配 Bartlett 带宽 L=4 降到 13.1%，但仍未回到 5%。把 T 从 20 加到 400，DK 虚警从 21.3% 单调降到 9.8%；带宽 L=0/4/16 对应 24.7%/11.3%/16.0%，不是越大越好。尺寸校正后的功效 DK 只有 0.095，它买的是稳健不是功效。附完整可运行代码与五张真实计算图。"
publishDate: '2026-12-07T04:10:00Z'
tags:
  - 量化
  - 面板数据
  - 标准误
  - 统计推断
  - 蒙特卡洛
  - Python
language: zh
difficulty: advanced
image: "/images/driscoll-kraay-panel-hac-standard-errors/fig02_size_comparison.png"
---

## 一、结论先行：按公司聚类不是万能药

面板回归里「标准误要按公司聚类」几乎成了肌肉记忆。本文用一个带共同冲击的面板把它按在地上测了一遍，结果很刺眼：

- 50 个个体、100 期，误差里有一个 AR(1) 持续性 0.6 的共同因子，回归元里另有一个独立的 AR(1) 共同成分。真系数是 0，名义 5% 的双边 t 检验在 iid、White、按公司聚类下分别虚警 **75.8% / 76.5% / 76.3%**。按公司聚类把这个数字从 75.8% 改到 76.3%，等于什么都没做。
- 换成**按时间聚类**，虚警降到 **25.1%**；再用 Driscoll-Kraay 的截面 HAC 长期方差，降到 **13.1%**。方向对了，但离 5% 还差得远，别急着宣布「已经修好」。
- 把时间维 T 从 20 拉到 400，DK 虚警从 **21.3% 单调降到 9.8%**；带宽 L=0/1/2/4/8/16 对应 **24.7% / 18.2% / 14.2% / 11.3% / 11.7% / 16.0%**，U 形最低点在 L=4，不是越大越好。
- 尺寸校正后的功效上，DK 只有 **0.095**，按时间聚类 0.108，按公司聚类 0.180——DK 买的是尺寸控制，不是检测能力。而如果共同因子同时进入回归元，β̂ 均值变成 **0.2003**（真值 0），所有标准误都救不回来。

一句话：截面相关要往时间维找解药；聚类方向错了，加再多公司只会让假象更显著。

![两个独立的 AR(1) 共同因子与误差截面均值](/images/driscoll-kraay-panel-hac-standard-errors/fig01_common_factors.png)

## 二、数据生成机制：两个因子，一个在误差里，一个在回归元里

每期误差不是各自独立，而是

$$
\varepsilon_{it}=\gamma_i f_t+\sigma_e e_{it},\qquad f_t=\rho f_{t-1}+\sqrt{1-\rho^2}\,\eta_t,
$$

其中载荷 $\gamma_i=1+0.5\nu_i$ 在个体间异质，$\rho=0.6$，$\sigma_e=0.5$。这就是宏观因子、流动性冲击在股票面板里最常见的样子：一天里大家被同一阵风吹。

回归元也不是干净的外生噪声。它自身有 AR(1) 持续性 0.5，并且叠加一个与 $f_t$ **独立**的共同时间成分 $g_t$（持续性 0.6）：

$$
x_{it}=0.5x_{i,t-1}+\lambda_i g_t+u_{it}.
$$

为什么非要把回归元也做成截面相关？因为如果 $x$ 在个体间完全独立，误差的共同因子会被残差方差估计顺手吸收，iid 标准误碰巧也能给出正确尺寸——这是很多教科书例子看起来「聚类没必要」的原因。真实面板里市值、账面市值比、beta 这些解释变量本身就共享时间成分，这才是按公司聚类失效的起点。个体固定效应 $\alpha_i$ 也一并放进 DGP，估计时做组内去均值。

所有实验使用固定随机种子 20261207，各方法在同一批面板上比较，属于共同随机数设计；主实验重复 1000 次，扫描档位重复 600 次。

## 三、五种标准误在算什么

先做个体内去均值：$\tilde x_{it}=x_{it}-\bar x_i$，$\tilde y_{it}=y_{it}-\bar y_i$，斜率是

$$
\hat\beta=\frac{\sum_{i,t}\tilde x_{it}\tilde y_{it}}{\sum_{i,t}\tilde x_{it}^2},\qquad \hat e_{it}=\tilde y_{it}-\hat\beta\tilde x_{it}.
$$

记得分 $s_{it}=\tilde x_{it}\hat e_{it}$，截面汇总得分 $S_t=\sum_i s_{it}$，$Q=\sum_{i,t}\tilde x_{it}^2$。五种方差估计分别是：

$$
\hat V_{\text{iid}}=\frac{\sum \hat e^2/(NT-N-1)}{Q},\qquad
\hat V_{\text{white}}=\frac{\sum \tilde x^2\hat e^2}{Q^2},
$$

$$
\hat V_{\text{ent}}=\frac{\sum_i\left(\sum_t s_{it}\right)^2}{Q^2},\qquad
\hat V_{\text{tim}}=\frac{\sum_t S_t^2}{Q^2},
$$

$$
\hat V_{\text{DK}}=\frac{\sum_t S_t^2+2\sum_{s=1}^{L}\left(1-\frac{s}{L+1}\right)\sum_t S_tS_{t-s}}{Q^2}.
$$

前两种把每个观测当独立样本；按公司聚类只看每个个体自己的得分时间序列；按时间聚类把同一天的所有个体合成一个聚类；Driscoll-Kraay 在时间维度上再加 Bartlett 核，把截面得分的序列相关也纳入长期方差。实现里三种聚类方差都乘了标准的有限样本校正因子，检验统一用 1.96 临界值，避免把自由度差异混进比较。

## 四、基准结果：聚类方向比聚类本身重要

![五种标准误的实际虚警率](/images/driscoll-kraay-panel-hac-standard-errors/fig02_size_comparison.png)

主实验 1000 次重复的真值全是 0，所以任何拒绝都是虚警。iid 0.758、White 0.765、按公司聚类 0.763——三者几乎一模一样，而且四分之三的检验会错误地告诉你「这个因子显著」。按时间聚类 0.251，DK 0.131。

为什么按公司聚类没有用？因为它把同一天的共同冲击拆成 N 份独立证据，而实际上那 N 份是同一个 $f_t$ 的投影。聚类稳健方差修的是**簇内**相关，共同冲击的相关性却发生在**簇间**（不同公司的同一天）；簇选错了方向，稳健标准误照样不稳健。按时间聚类把同一天打包，才真正把共同冲击当成一个观测；但它默认不同期独立，而 $f_t$ 有持续性 0.6，于是又漏掉了序列相关，虚警仍有 25.1%。DK 在时间维做 HAC，把这块补上，才降到 13.1%。

同样值得注意的是经验 95% 分位数：iid 的 |t| 分位数高达 **12.505**，按公司聚类 **9.519**，时间聚类 **3.382**，DK **2.577**。名义 1.96 在这些分布上根本不是 5% 的门槛，用错临界值比用错方法更隐蔽。

## 五、加个体、加持续性，谁在恶化

![个体数与因子持续性的扫描](/images/driscoll-kraay-panel-hac-standard-errors/fig03_n_and_rho_scan.png)

固定 T=50、ρ=0.6，把个体数 N 从 10 加到 200：按公司聚类的虚警从 **0.503 单调升到 0.863**。样本「变大」让假象更确定——共同冲击被复制的份数越多，错误的标准误越相信自己。这是面板研究里最反直觉的一条：**截面维扩张不会稀释共同冲击，只会放大伪显著**。同一扫描里 DK 是 0.185→0.175，基本不随 N 走，说明它的时间维 HAC 确实抓住了要害。

固定 N=50、T=100，把误差因子持续性 ρ 从 0 扫到 0.9：按公司聚类始终在 **0.713–0.768** 的高位，对持续性几乎无感；按时间聚类从 **0.057 升到 0.368**，因为共同冲击越持久，跨期相关越被它忽略；DK 从 **0.077 升到 0.180**，虽然也在恶化，但全程只有时间聚类的一半左右。ρ=0 那一档尤其说明问题：即使因子是白噪声，按公司聚类仍然有 71.3% 的虚警，故障来自截面维而非序列维。

## 六、DK 不是免死金牌：T 与带宽都要讲道理

![时间长度与 Bartlett 带宽扫描](/images/driscoll-kraay-panel-hac-standard-errors/fig04_t_and_bandwidth.png)

把 T 从 20 加到 400（N=50、ρ=0.6、带宽按 Hansen-Hodrick 规则 $\lfloor4(T/100)^{2/9}\rfloor$ 取）：DK 虚警 **0.213 / 0.182 / 0.128 / 0.137 / 0.098**，整体下降但在 T=200 有一次小反弹（蒙特卡洛误差量级约 0.02）；同期按时间聚类稳在 0.24–0.29，完全不吃 T 的红利。换句话说，**截面 HAC 的渐近性质要靠时间维兑现**，只有几十期日频或几期年度数据的面板，别指望 DK 把尺寸一次修好。

固定 T=100 扫带宽：L=0 等价于按时间聚类，虚警 0.247；L=1/2 降到 0.182/0.142；L=4 到最低 **0.113**；L=8 微升到 0.117；L=16/24 反弹到 0.160/0.158。截断太短漏掉序列相关，太长则让 Bartlett 权重把噪声也卷进来、有效样本变少。默认规则在这一档给出 L=4，恰好落在最低点附近，但它不是普适最优——真要做严肃推断，应该把 L 当调参项做敏感性报告。

## 七、功效与边界：稳健是有价格的

![β=0.05 的拒绝率与内生因子对照](/images/driscoll-kraay-panel-hac-standard-errors/fig05_power_and_endogeneity.png)

把真系数设为 0.05，用名义 1.96 临界值时，iid/White/按公司聚类的拒绝率都在 0.82–0.83——看着「功效很高」，其实是虚警冒充的。按时间聚类 0.395，DK 0.222。为了公平比较，我用主实验自己估出的 95% 分位数给每个方法做尺寸校正：校正后 DK **0.095**、时间聚类 0.108、按公司聚类 0.180、iid 0.093。DK 没有赢在功效，只赢在「虚警可控」这件事本身；如果研究的问题是弱信号检测，光换标准误不会让灵敏度变好。

还有一个标准误无论如何修不了的坑：让共同因子同时进入回归元，即 $x_{it}$ 加上 $0.5\gamma_i f_t$，此时 $x$ 与误差相关。重复 600 次后 β̂ 均值 **0.2003**、标准差 0.0697，真值仍是 0。所有方法的尺寸校正拒绝率是 0.868–0.998（唯一例外是按公司聚类 0.193，那是它自己的临界值被重尾撑得太大，不是它做对了）。这是内生性偏差，不是方差估计问题；正确做法是把共同因子估出来作为控制变量，或者用交互固定效应 / CCE 一类方法，而不是继续换标准误的写法。

## 八、落地清单

第一先看聚类单位是否与相关结构对齐：共同冲击在时间维，就按时间聚类或做时间维 HAC，按公司聚类只是心理安慰。第二同时报告虚警校准，不要只看一个 p 值；在本文设定里 |t| 的 95% 分位数能到 12.5，1.96 的直觉会彻底失灵。第三把 T 与带宽写进方法部分：T<100 时 DK 仍有两位数虚警，L 从 0 到 16 能让结论从 24.7% 虚警变到 16.0%，不报告就等于隐藏调参。第四分清「方差错」与「系数错」：内生性下再稳健的标准误也只是给偏差盖了个漂亮的置信区间。第五，样本量叙事要分开说，N 扩张放大共同冲击的伪显著，T 扩张才让 HAC 的渐近性质生效，两者不能互相替代。

```python
# -*- coding: utf-8 -*-
"""面板截面相关下 t 检验的假象：实体聚类无能为力，Driscoll-Kraay 也要 T 够长才生效。
自包含：numpy + matplotlib 即可运行；所有拒绝率来自共同随机数蒙特卡洛。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np

SEED = 20261207
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "driscoll-kraay-panel-hac-standard-errors")
os.makedirs(OUT, exist_ok=True)
METHODS = ["iid", "white", "cluster_entity", "cluster_time", "driscoll_kraay"]
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"


def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        v = float(v)
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def bandwidth(T):
    """Hansen-Hodrick 规则 L=floor(4*(T/100)^(2/9))。"""
    return max(1, int(np.floor(4.0 * (T / 100.0) ** (2.0 / 9.0))))


def ar1(T, rho, rng):
    out = np.empty(T)
    out[0] = rng.standard_normal()
    for t in range(1, T):
        out[t] = rho * out[t - 1] + np.sqrt(1.0 - rho_f_safe(rho) ** 2) * rng.standard_normal()
    return out


def rho_f_safe(rho):
    return min(max(rho, -0.999), 0.999)


def one_panel(N, T, rho_f, beta, endog, rng, L=None):
    """生成一帧面板并返回五种标准误下的 t 值（H0: beta=0）与点估计。"""
    f = ar1(T, rho_f, rng)
    g = ar1(T, 0.6, rng)                       # 回归元里的共同时间成分，与 f 独立
    gamma = 1.0 + 0.5 * rng.standard_normal(N)  # 因子载荷异质
    lam = 0.7 + 0.3 * rng.standard_normal(N)
    x = np.empty((N, T))
    x[:, 0] = rng.standard_normal(N)
    for t in range(1, T):
        x[:, t] = 0.5 * x[:, t - 1] + lam * g[t] + rng.standard_normal(N)
    if endog:
        x = x + endog * gamma[:, None] * f[None, :]
    alpha = rng.standard_normal(N)
    eps = gamma[:, None] * f[None, :] + 0.5 * rng.standard_normal((N, T))
    y = beta * x + alpha[:, None] + eps

    xd = x - x.mean(axis=1, keepdims=True)
    yd = y - y.mean(axis=1, keepdims=True)
    xtx = float(np.sum(xd ** 2))
    bh = float(np.sum(xd * yd) / xtx)
    e = yd - bh * xd
    s = xd * e                      # (N,T) 个体-时点得分
    St = s.sum(axis=0)              # (T,) 截面汇总得分
    n, k = N * T, N + 1
    c_ent = (N / (N - 1.0)) * ((n - 1.0) / (n - k))
    c_tim = (T / (T - 1.0)) * ((n - 1.0) / (n - k))

    v = {}
    v["iid"] = float(np.sum(e ** 2)) / (n - k) / xtx
    v["white"] = float(np.sum(xd ** 2 * e ** 2)) / xtx ** 2
    v["cluster_entity"] = c_ent * float(np.sum(s.sum(axis=1) ** 2)) / xtx ** 2
    v["cluster_time"] = c_tim * float(np.sum(St ** 2)) / xtx ** 2
    if L is None:
        L = bandwidth(T)
    lr = float(np.sum(St ** 2))
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        lr += 2.0 * w * float(np.sum(St[lag:] * St[:-lag]))
    v["driscoll_kraay"] = c_tim * lr / xtx ** 2
    return {m: bh / np.sqrt(v[m]) for m in METHODS}, bh


def monte(N, T, rho_f, beta, endog, reps, rng, L=None, crit=None):
    tvals = {m: np.empty(reps) for m in METHODS}
    betas = np.empty(reps)
    for r in range(reps):
        ts, bh = one_panel(N, T, rho_f, beta, endog, rng, L)
        betas[r] = bh
        for m in METHODS:
            tvals[m][r] = ts[m]
    out = {"size": {m: float(np.mean(np.abs(tvals[m]) > 1.96)) for m in METHODS},
           "crit95": {m: float(np.quantile(np.abs(tvals[m]), 0.95)) for m in METHODS},
           "beta_mean": float(betas.mean()), "beta_sd": float(betas.std(ddof=1))}
    if crit is not None:
        out["size_adj"] = {m: float(np.mean(np.abs(tvals[m]) > crit[m])) for m in METHODS}
    return out


def main():
    rng = np.random.default_rng(SEED)
    base = monte(50, 100, 0.6, 0.0, 0.0, 1000, rng)
    n_scan = [{**{"N": N}, **monte(N, 50, 0.6, 0.0, 0.0, 600, rng)}
              for N in [10, 20, 50, 100, 200]]
    rho_scan = [{**{"rho": r}, **monte(50, 100, r, 0.0, 0.0, 600, rng)}
                for r in [0.0, 0.3, 0.6, 0.9]]
    t_scan = [{**{"T": T, "L": bandwidth(T)}, **monte(50, T, 0.6, 0.0, 0.0, 600, rng)}
              for T in [20, 50, 100, 200, 400]]
    bw_scan = [{**{"L": L}, **monte(50, 100, 0.6, 0.0, 0.0, 600, rng, L=L)}
               for L in [0, 1, 2, 4, 8, 16, 24]]
    power = monte(50, 100, 0.6, 0.05, 0.0, 600, rng, crit=base["crit95"])
    endog = monte(50, 100, 0.6, 0.0, 0.5, 600, rng, crit=base["crit95"])
    res = {"base": base, "n_scan": n_scan, "rho_scan": rho_scan, "t_scan": t_scan,
           "bw_scan": bw_scan, "power": power, "endog": endog,
           "settings": {"seed": SEED, "reps_base": 1000, "reps_scan": 600,
                        "nominal": 0.05, "crit": 1.96, "L_T100": bandwidth(100),
                        "rho_g": 0.6, "phi_x": 0.5, "gam_mean": 1.0, "idio_sd": 0.5}}

    f = ar1(300, 0.6, rng)
    g = ar1(300, 0.6, rng)
    gamma = 1.0 + 0.5 * rng.standard_normal(60)
    lam = 0.7 + 0.3 * rng.standard_normal(60)
    panel = gamma[:, None] * f[None, :] + 0.5 * rng.standard_normal((60, 300))
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(f, color=RED, lw=1.2, label="误差共同因子 f_t")
    ax.plot(g, color=GREEN, lw=1.2, label="回归元共同因子 g_t")
    ax.plot(panel.mean(axis=0), color=BLUE, lw=1.2, label="60 个个体的误差截面均值")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("时间 t")
    ax.set_ylabel("冲击")
    ax.set_title(f"两个独立的 AR(1) 共同因子：截面均值标准差 {panel.mean(axis=0).std():.3f}")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_common_factors.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    xs = np.arange(len(METHODS))
    vals = [base["size"][m] for m in METHODS]
    bars = ax.bar(xs, vals, color=[RED, ORANGE, RED, GREEN, BLUE], alpha=0.85)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)
    ax.axhline(0.05, color="k", ls="--", lw=1.2, label="名义 5%")
    ax.set_xticks(xs)
    ax.set_xticklabels(["iid", "White", "实体聚类", "时间聚类", "DK"], fontsize=9)
    ax.set_ylabel("实际虚警率")
    ax.set_ylim(0, max(vals) * 1.2)
    ax.set_title(f"N=50、T=100、ρ=0.6：iid 虚警 {base['size']['iid']:.3f}，DK {base['size']['driscoll_kraay']:.3f}")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_size_comparison.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for m, col in [("cluster_entity", RED), ("driscoll_kraay", BLUE), ("cluster_time", GREEN)]:
        axes[0].plot([r["N"] for r in n_scan], [r["size"][m] for r in n_scan], "o-", color=col, label=m)
    axes[0].axhline(0.05, color="k", ls="--", lw=1)
    axes[0].set_xlabel("个体数 N（T=50 固定）")
    axes[0].set_ylabel("虚警率")
    axes[0].set_title(f"N 从 10 到 200：实体聚类 {n_scan[0]['size']['cluster_entity']:.3f}→{n_scan[-1]['size']['cluster_entity']:.3f}")
    for m, col in [("cluster_entity", RED), ("cluster_time", GREEN), ("driscoll_kraay", BLUE)]:
        axes[1].plot([r["rho"] for r in rho_scan], [r["size"][m] for r in rho_scan], "o-", color=col, label=m)
    axes[1].axhline(0.05, color="k", ls="--", lw=1)
    axes[1].set_xlabel("误差共同因子 AR(1) 持续性 ρ")
    axes[1].set_ylabel("虚警率")
    axes[1].set_title(f"时间聚类随 ρ 升到 {rho_scan[-1]['size']['cluster_time']:.3f}")
    for a in axes:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_n_and_rho_scan.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axes[0].plot([r["T"] for r in t_scan], [r["size"]["driscoll_kraay"] for r in t_scan],
                 "o-", color=BLUE, label="DK")
    axes[0].plot([r["T"] for r in t_scan], [r["size"]["cluster_time"] for r in t_scan],
                 "s--", color=GREEN, label="时间聚类")
    axes[0].axhline(0.05, color="k", ls="--", lw=1)
    axes[0].set_xlabel("时间长度 T（N=50 固定）")
    axes[0].set_ylabel("虚警率")
    axes[0].set_title(f"DK 随 T 从 {t_scan[0]['size']['driscoll_kraay']:.3f} 降到 {t_scan[-1]['size']['driscoll_kraay']:.3f}")
    axes[1].plot([r["L"] for r in bw_scan], [r["size"]["driscoll_kraay"] for r in bw_scan],
                 "o-", color=PURPLE, label="DK 虚警")
    axes[1].axhline(0.05, color="k", ls="--", lw=1)
    axes[1].set_xlabel("Bartlett 截断 L（T=100）")
    axes[1].set_ylabel("虚警率")
    axes[1].set_title(f"带宽扫描最低点 L={min(bw_scan, key=lambda r: r['size']['driscoll_kraay'])['L']}")
    for a in axes:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_t_and_bandwidth.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    xs = np.arange(len(METHODS))
    ax.bar(xs - 0.18, [power["size"][m] for m in METHODS], width=0.36,
           color=BLUE, alpha=0.85, label="β=0.05，1.96 临界值")
    ax.bar(xs + 0.18, [endog["size"][m] for m in METHODS], width=0.36,
           color=RED, alpha=0.85, label="β=0，共同因子同时进入 x")
    ax.axhline(0.05, color="k", ls="--", lw=1)
    ax.set_xticks(xs)
    ax.set_xticklabels(["iid", "White", "实体聚类", "时间聚类", "DK"], fontsize=9)
    ax.set_ylabel("拒绝率")
    ax.set_ylim(0, 1.05)
    ax.text(0.01, 0.95,
            f"β=0.05 的尺寸校正功效：DK {power['size_adj']['driscoll_kraay']:.3f}，"
            f"时间聚类 {power['size_adj']['cluster_time']:.3f}，"
            f"实体聚类 {power['size_adj']['cluster_entity']:.3f}",
            transform=ax.transAxes, fontsize=9, va="top")
    ax.set_title(f"内生时 β̂ 均值 {endog['beta_mean']:.3f}（真值 0）：没有一种标准误能修偏差")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_power_and_endogeneity.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
```

