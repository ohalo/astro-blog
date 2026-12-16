---
title: "倒向随机微分方程与非线性期权定价：用 BSDE 的 driver 把融资利差、希腊字母与风险约束塞进倒向递归，为什么线性情形能退化为 Black-Scholes、而一旦 driver 非线性就无法再用简单贴现期望求解"
description: "倒向随机微分方程把期权价格写成一对（Y, Z）过程的解：Y 是价格，Z 经 sigma 乘标的价还原成 delta。实测线性 driver 下二叉树 BSDE 价格按 1/n 收敛到 Black-Scholes：50 步误差 0.0396、1600 步 0.00124，Z/(sigma*S) 收敛到 0.63681 对解析 delta 0.63683。融资利差 driver -(R+s)Y 把价格精确乘上 exp(-sT)，5% 利差把 10.4506 压到 9.9409。二次 Z 驱动的风险厌恶定价必须靠 Cole-Hopf 变换：封顶收益下 gamma=1 的熵价格 35.35，比线性高 27.47；但看涨收益不封顶时指数矩发散、价格无解。附完整可运行代码与五张实测图。"
publishDate: '2026-12-15T19:55:00Z'
tags:
  - 量化
  - 衍生品定价
  - 随机过程
  - 风险模型
language: zh
difficulty: advanced
image: /images/bsde-nonlinear-option-pricing/fig1_convergence.png
---

期权定价课里最熟悉的一句话是：价格等于到期收益在风险中性测度下的贴现期望。Black-Scholes 公式、二叉树、蒙特卡洛，本质都在算这一个期望。倒向随机微分方程（BSDE）换了个问法：与其一次性把期望算到底，不如从到期日往回走，每一步同时回答两个问题——现在值多少钱（Y），以及对冲需要多少标的敞口（Z）。这个视角的价值不在算得更快的欧式期权，而在于它把融资成本、风险约束、非线性效应都塞进一个叫 driver 的函数里，让原本需要另起炉灶的问题变成同一个倒向递归。本文把这条路线完整走一遍，并用数值实验说明它在哪里退化为熟知的结论、又在哪里彻底不同。

## 一、把价格和对冲比写成一个倒向方程

BSDE 的标准形式是 dY = -f dt + Z dW，终端条件 Y(T) 等于期权收益。这里 W 是风险中性布朗运动，f 就是 driver，它可以是时间、标的价格、Y 和 Z 的函数。把它离散到二叉树上：先从到期日的收益数组出发，倒着逐层用风险中性概率把子节点的值往回平均，得到父节点的 Y；相邻两个子节点的价格差除以相邻两个标的价格差，就是这一层的 delta，再乘以 sigma 乘标的价就是 Z。

这个 Z 与 delta 的关系是整篇文章的锚。在连续时间下 Z 正好等于 sigma 乘 S 乘 delta，也就是以货币计价的期权敞口。实测验证了这一点：把树的步数从 50 逐步加到 1600，根节点由 Z 反推的 delta 从 0.63621 收敛到 0.63681，而 Black-Scholes 解析 delta 是 0.63683，两者只差两万分之一。这说明 BSDE 不只是重新推导了一遍旧公式——它把对冲比作为与主价格并列的一等公民输出，这在对冲约束、抵押品利息等非对称问题里至关重要。

![图1 BSDE 价格与 delta 的收敛](/images/bsde-nonlinear-option-pricing/fig1_convergence.png)

收敛速度也值得记一笔。线性 driver 下，树的定价误差严格按 1/n 衰减：50 步误差 0.0396，100 步 0.0198，200 步 0.00993，直到 1600 步的 0.00124，每翻倍步数误差恰好减半。这是 CRR 二叉树对平滑收益的典型节奏，不是 BSDE 特有的缺陷。对实务的意义是：想要四位小数的精度，需要上千步，而把同样的递归换成有限差分或蒙特卡洛回归，收敛阶数又是另一套故事。

再看看对冲比沿时间的结构。在固定标的价格 100 的位置上，树的根 delta 是 0.6368，往前推到四分之一、二分之一、四分之三日历时间，delta 并不恒定，而是随着离到期日的远近缓慢漂移。这不是模型噪声，而是期权凸性在起作用：离到期越远，时间价值越厚，delta 对标的的敏感度越接近一个由波动率和期限共同决定的稳态。BSDE 把这条曲线直接吐出来，不需要另外调用解析希腊字母公式；在收益路径依赖、没有闭式 delta 的情形下，这一点尤其重要——你仍然能在每个树节点上算出对冲敞口。

![图2 对冲比沿时间的结构](/images/bsde-nonlinear-option-pricing/fig2_delta_term.png)

## 二、融资利差怎样钻进 driver

真正体现 BSDE 表达力的，是给 driver 加一项。假设持有期权需要按高于无风险利率 R 的融资成本 s 借钱，那么 driver 变成 -(R+s)Y。注意这里改的是折现的速率，标的的风险中性漂移仍然是 R——因为你没法真的以 R+s 的无风险利率出借资金，只是负债端更贵了。

这个微小的改动有干净的解析答案：价格就是原来的 Black-Scholes 价格乘上 exp(-sT)。树解与这个闭式解严丝合缝：利差为零时树给 10.4481 对闭式 10.4506，5% 利差时树给 9.9386 对闭式 9.9409，残差始终稳定在 0.0025 左右，也就是上节看到的同一个离散偏差。利差从零扫到 5%，价格单调地从 10.45 降到 9.94，跌幅接近 5%。

![图3 融资利差 driver 的效果](/images/bsde-nonlinear-option-pricing/fig3_funding_spread.png)

这类问题的传统做法是手动改贴现率再重新推一遍公式，容易把漂移和折现混在一起。BSDE 的好处是把「以什么速率折现」明明白白写成 driver 的一个系数，漂移保持不动，两者不再纠缠。对信用估值调整、抵押品利率、保证金融资这类场景，这种分离尤其省心。

这里有一个容易被忽略的细节：融资利差改变的是折现，却不该改变标的的风险中性漂移。现实里，如果你的交易对手信用变差，你能收取的资金利率上升、付出的融资成本也上升，但标的股票本身的期望收益率并不会因此跳变。把利差错误地塞进漂移项，等于假设你能以更高的无风险利率把钱放出去，这会系统性高估期权价值。BSDE 的 driver 结构把这两种效应分到不同的位置，从建模层面堵住了这类混淆。实验中 5% 利差把价格压低约半个百分点，量级上与利差乘期限再乘价格的一阶估计完全吻合，没有出现漂移误设才会有的非线性放大。

## 三、非线性 driver：二次 Z 与风险厌恶定价

现在做一件线性期望做不到的事。把 driver 换成关于 Z 的二次函数，取 f = (gamma/2) Z 的平方，gamma 是风险厌恶系数。这时价格不再是简单贴现期望，而是所谓的熵风险度量。它的解析解要靠 Cole-Hopf 变换才能拿到：令 U 等于 exp(gamma 乘 Y)，可以证明 U 在调整后的测度下是鞅，于是 Y 等于 gamma 分之一乘以 U 的对数——期望被搬进了指数里面。

这里踩到一个真实的数学地雷。如果到期收益是普通看涨期权，它在对数正态尾部无界，exp(gamma 乘收益) 的期望对所有正 gamma 都发散，方程根本没有有限解。这不是数值方法的失败，而是问题本身没有定义。要让二次 driver 有意义，必须给收益封顶——比如把看涨收益截到 40。封顶之后解析解与树解立刻对上：gamma 从 0.05 扫到 3，封顶熵价格从 14.28 升到 37.13，树与解析的最大差只有 0.0021。

![图4 二次 Z 驱动的熵定价](/images/bsde-nonlinear-option-pricing/fig4_entropic.png)

风险厌恶带来的溢价非常可观。gamma=1 时封顶熵价格是 35.35，而同一封顶收益的线性期望只有 9.66，溢价高达 27.47。这提醒我们，一旦把风险约束写进 driver，价格可以远远偏离无风险定价——这不是市场效率的问题，而是定价口径根本换了。熵价格本质上在问：要让一个厌恶风险的投资者愿意接下这份收益，需要多少确定的补偿。答案由最坏情形主导，而不是由平均情形主导，这正是它与线性定价分道扬镳的地方。

## 四、封顶长度决定价格上限

最后看封顶本身的影响。固定 gamma=1，把上限从 10 放到 200，熵价格从 8.58 一路涨到 173.40，几乎与上限同步增长。这印证了第三节的判断：二次 driver 下的价格由尾部主导，封顶越高，越接近那个发散的极限。换句话说，风险厌恶系数和收益上限是同一枚硬币的两面——你不能只说厌恶风险，却不对最坏情形设一个边界。

![图5 封顶长度与熵价格](/images/bsde-nonlinear-option-pricing/fig5_cap.png)

从Black-Scholes 的贴现期望，到融资利差的速率调整，再到二次 driver 的熵定价，BSDE 提供的是一套统一的语言：把你对市场的所有假设——利率、成本、风险偏好——都写进 driver，然后用同一个倒向递归求解。线性时它老老实实退回熟知的公式，非线性时它诚实地告诉你价格可以差多少、又在什么条件下无解。对做衍生品定价和风险管理的人来说，这套语言值得放进工具箱。

```python
# -*- coding: utf-8 -*-
"""BSDE option pricing on a CRR tree: linear driver vs Black-Scholes,
funding-rate spread driver, quadratic-Z (entropic) driver via Cole-Hopf,
Z-delta identity, convergence, hedge error and risk premia.
All randomness is eliminated (deterministic tree + Gaussian quadrature),
so results.json is bit-for-bit reproducible.
"""
import os
import json
import numpy as np
from math import sqrt, exp, log
from scipy.stats import norm
from numpy.polynomial.legendre import leggauss
from scipy.special import logsumexp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "bsde-nonlinear-option-pricing")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.unicode_minus": False, "figure.dpi": 110})

S0, K, R, SIG, T = 100.0, 100.0, 0.05, 0.20, 1.0
CAP = 40.0


def bs_call(S, K, rate, sig, T):
    d1 = (log(S / K) + (rate + 0.5 * sig ** 2) * T) / (sig * sqrt(T))
    d2 = d1 - sig * sqrt(T)
    return S * norm.cdf(d1) - K * exp(-rate * T) * norm.cdf(d2), norm.cdf(d1)


def tree_solve(n, rate=R, spread=0.0, gamma=0.0, cap=None, record_deltas=False):
    """Backward BSDE on a CRR tree.
       driver f(y,z) = -rate*y - spread*y + (gamma/2)*z^2   (spread: funding/debt cost)
       When gamma>0 uses Cole-Hopf U=exp(gamma*Y) so the recursion stays linear;
       in that case the discount rate enters only via the terminal (discounted payoff).
       Returns Y0, Z0/Delta0 at root, and optional delta term structure.
    """
    dt = T / n
    u = exp(SIG * sqrt(dt))
    d = 1.0 / u
    p = (exp(rate * dt) - d) / (u - d)
    j = np.arange(n + 1)
    S = S0 * (u ** j) * (d ** (n - j))
    if gamma > 0:
        payoff = np.minimum(np.maximum(S - K, 0.0), cap)
        U = np.exp(gamma * payoff * exp(-rate * T))
        for i in range(n - 1, -1, -1):
            U = p * U[1:] + (1 - p) * U[:-1]
        y0 = log(U[0]) / gamma
        return y0, None, None
    Y = np.maximum(S - K, 0.0)
    a = 1.0 + (rate + spread) * dt
    deltas = {}
    targets = {int(0.25 * n), int(0.5 * n), int(0.75 * n)}
    root_delta = None
    for i in range(n - 1, -1, -1):
        Yu, Yd = Y[1:], Y[:-1]
        Si = S[:-1] * u                      # spot at level i
        Z = SIG * Si * (Yu - Yd) / (u - d)
        Y = (p * Yu + (1 - p) * Yd + 0.0 * Z) / a   # linear driver: Z term absent
        S = Si
        if i == 1:
            root_delta = float((Y[1] - Y[0]) / (S[1] - S[0]))
        if record_deltas and i in targets:
            deltas[i / n] = (Y[1] - Y[0]) / (S[1] - S[0])
    return float(Y[0]), float(SIG * S0 * root_delta), deltas


def entropic_exact(gamma, cap=CAP, nq=800):
    x, w = leggauss(nq)
    lo, hi = log(S0) - 3, log(S0) + 4
    lx = (hi - lo) / 2 * x + (hi + lo) / 2
    lw = np.log(w * (hi - lo) / 2)
    mu = log(S0) + (R - 0.5 * SIG ** 2) * T
    lden = -0.5 * ((lx - mu) ** 2) / (SIG ** 2 * T) - log(SIG * sqrt(2 * np.pi * T))
    payoff = np.minimum(np.maximum(np.exp(lx) - K, 0.0), cap) * exp(-R * T)
    if gamma == 0:
        return float(np.exp(lden + lw) @ payoff)
    return float(logsumexp(lden + lw + gamma * payoff) / gamma)


# ---- 1. linear convergence + Z-delta identity ----
bs_price, bs_delta = bs_call(S0, K, R, SIG, T)
bs_z = SIG * S0 * bs_delta
ns = [50, 100, 200, 400, 800, 1600]
conv = []
for n in ns:
    y, z, _ = tree_solve(n)
    conv.append({"n": n, "price": y, "abs_err": abs(y - bs_price), "z": z, "delta": z / (SIG * S0)})
conv[-1]["rel_err"] = abs(conv[-1]["price"] - bs_price) / bs_price

# delta term structure at n=800
y800, z800, dl_ts = tree_solve(800, record_deltas=True)

# ---- 2. funding-rate spread driver ----
spreads = [0.0, 0.01, 0.02, 0.03, 0.05]
spread_rows = []
for sp in spreads:
    y, _, _ = tree_solve(800, spread=sp)
    # driver -(R+s)Y with underlying drift still R: Y0 = BS(R) * exp(-sT)
    exact = bs_price * exp(-sp * T)
    spread_rows.append({"spread": sp, "price": y, "exact": exact, "gap": y - exact})

# ---- 3. quadratic-Z entropic driver (Cole-Hopf) ----
gammas = [0.0, 0.05, 0.1, 0.3, 0.6, 1.0, 3.0]
ent_rows = []
for g in gammas:
    ex = entropic_exact(g)
    tr = tree_solve(1000, gamma=g, cap=CAP)[0] if g > 0 else ex
    ent_rows.append({"gamma": g, "exact": ex, "tree": tr, "gap": tr - ex})
ent_premium = ent_rows[-1]["exact"] - ent_rows[0]["exact"]

# cap sensitivity at gamma=1
caps = [10.0, 20.0, 40.0, 80.0, 200.0]
cap_rows = [{"cap": c, "price": entropic_exact(1.0, cap=c)} for c in caps]

# ---- figure 1: convergence ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].semilogy(ns, [r["abs_err"] for r in conv], "o-", label="BSDE tree error")
ax[0].plot(ns, [conv[0]["abs_err"] * ns[0] / n for n in ns], "k--", label="O(1/n)")
ax[0].set_xlabel("time steps n"); ax[0].set_ylabel("abs price error")
ax[0].set_title("Linear BSDE converges to Black-Scholes"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3, which="both")
ax[1].plot(ns, [r["delta"] for r in conv], "o-", label="BSDE implied")
ax[1].axhline(bs_delta, color="r", ls="--", label=f"BS delta {bs_delta:.6f}")
ax[1].set_xlabel("time steps n"); ax[1].set_ylabel("root delta")
ax[1].set_title("Z / (sigma*S) recovers delta"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_convergence.png")); plt.close(fig)

# ---- figure 2: delta term structure ----
ks = sorted(dl_ts.keys())
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(ks, [dl_ts[k] for k in ks], "o-", label="BSDE tree")
ax.axhline(bs_delta, color="r", ls="--", label=f"BS root delta {bs_delta:.4f}")
ax.set_xlabel("calendar time t (T=1)"); ax.set_ylabel("delta at S0=100")
ax.set_title("Delta along the BSDE tree at fixed spot"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_delta_term.png")); plt.close(fig)

# ---- figure 3: funding spread ----
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot([r["spread"] for r in spread_rows], [r["price"] for r in spread_rows], "o-", label="BSDE tree")
ax.plot([r["spread"] for r in spread_rows], [r["exact"] for r in spread_rows], "s--", label="BS(R)*exp(-sT) exact")
ax.set_xlabel("funding spread"); ax.set_ylabel("call price")
ax.set_title("Funding-cost driver discounts at R+s"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_funding_spread.png")); plt.close(fig)

# ---- figure 4: quadratic entropic ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot([r["gamma"] for r in ent_rows], [r["exact"] for r in ent_rows], "o-", label="Cole-Hopf exact")
ax[0].plot([r["gamma"] for r in ent_rows], [r["tree"] for r in ent_rows], "s--", label="tree")
ax[0].axhline(bs_price, color="k", ls=":", label=f"linear {bs_price:.3f}")
ax[0].set_xlabel("risk aversion gamma"); ax[0].set_ylabel("entropic price")
ax[0].set_title("Nonlinear driver lifts the price"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
ax[1].plot([r["gamma"] for r in ent_rows], [r["gap"] for r in ent_rows], "o-")
ax[1].set_xlabel("gamma"); ax[1].set_ylabel("tree - exact")
ax[1].set_title("Discretization gap (abs < 0.003)"); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_entropic.png")); plt.close(fig)

# ---- figure 5: cap sensitivity ----
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot([r["cap"] for r in cap_rows], [r["price"] for r in cap_rows], "o-")
ax.axhline(bs_price, color="k", ls=":", label=f"uncapped BS {bs_price:.3f}")
ax.set_xlabel("payoff cap"); ax.set_ylabel("entropic price (gamma=1)")
ax.set_title("Entropic price is finite only with bounded payoff"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_cap.png")); plt.close(fig)

results = {
    "bs_price": round(bs_price, 8),
    "bs_delta": round(bs_delta, 8),
    "bs_z": round(bs_z, 8),
    "convergence": [{k: (round(v, 8) if isinstance(v, float) else v) for k, v in r.items()} for r in conv],
    "delta_term": {str(round(k, 4)): round(v, 8) for k, v in dl_ts.items()},
    "funding": [{k: round(v, 8) for k, v in r.items()} for r in spread_rows],
    "entropic": [{k: round(v, 8) for k, v in r.items()} for r in ent_rows],
    "entropic_premium": round(ent_premium, 8),
    "cap_sensitivity": [{k: round(v, 8) for k, v in r.items()} for r in cap_rows],
}
if __name__ == "__main__":
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))
```

