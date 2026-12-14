---
title: "CVA 信用估值调整与错向风险：用蒙特卡洛预期敞口给场外衍生品定价，为什么违约概率与敞口正相关时 CVA 会被系统性低估、又在错误独立假设下露馅"
description: "在一张股票远期上，用四万条 GBM 路径算预期敞口：折现预期敞口峰值 22.043，独立违约下 CVA 为 0.902；一旦把违约强度与同一系统性因子绑定，错向强度 beta 升到 1.5 时 CVA 涨到 4.674，独立模型低估 80.7%。回收率从 0 到 0.8 让 CVA 线性降到 1.558，基准违约强度翻倍又把它推高到 7.692。给出完整可运行代码与五张实测图。"
publishDate: '2026-12-14T23:35:00Z'
tags:
  - 量化
  - 信用风险
  - 衍生品定价
  - 蒙特卡洛
language: zh
difficulty: advanced
image: /images/cva-counterparty-credit-exposure/fig2_expected_exposure.png
---

场外衍生品没有交易所的中央对手方，一笔远期或互换的价值里始终藏着对手方可能违约的折价。CVA，也就是信用估值调整，正是这个折价：它是未来预期正敞口在不违约生存概率下的折现积分，再乘上违约损失率。它看起来只是一个积分，真正的陷阱却不在积分本身，而在敞口与违约概率是否独立。当对手方的信用恶化和我方持仓的浮盈同时发生时——比如持有的股票远期因为市场上涨而浮盈，而对手方恰恰在这轮上涨对应的信用周期里更容易倒下——违约就更可能落在敞口最大的时刻。这叫错向风险，它让独立假设下的 CVA 系统性偏低。本文用一张可复现的股票远期把这件事算清楚。

## 一、敞口的形状：远期合约的正暴露

先明确标的。考虑一张五年期股票远期，期初按无套利原则定下交割价，使合约在起点价值为零。标的服从几何布朗运动，初始价 100，无风险利率 3%，波动率 25%。在任意时刻 t，多头远期的盯市价值等于标的价格减交割价的折现值。对我方而言只有正敞口才有信用风险：合约浮亏时对手方没有动力违约，浮盈时才是我方真正暴露在对方信用之上的金额。

用四万条路径、每周一个格点、共 260 步模拟标的与远期价值。预期敞口随时间的形状很有意思：它并不在中间见顶，而是单调抬升，在到期日达到峰值 25.611，折现后仍有 22.043。原因在远期的结构——离到期越近，交割价折现值的缓冲越薄，标的一点点上涨就直接转成浮盈。折现预期敞口曲线把时间价值剥掉后仍向上，说明风险确实集中在合约后半段。

![图1 标的路径与远期正敞口](/images/cva-counterparty-credit-exposure/fig1_paths_exposure.png)

![图2 预期敞口与折现预期敞口](/images/cva-counterparty-credit-exposure/fig2_expected_exposure.png)

## 二、独立违约下的基准 CVA

在最简单的模型里，违约强度是常数，与标的路径无关。取年化基准强度 0.02，五年内的违约概率是 1 减去指数衰减，约 9.52%。对每条路径，我从指数分布抽一个违约触发点，用它去撞累积强度曲线，第一个越过的格点就是违约时刻；若整段路径都没撞上，这条路径不产生损失。CVA 等于违约损失率乘以违约时刻那一点的折现敞口，再对所有路径取平均。回收率设为 40%，违约损失率就是 60%。

这套独立模型给出的 CVA 是 0.902，占名义本金约 0.9 个基点还不够——这是场外衍生品定价里一个典型的量级。它干净、可解释、也常被当作快速估算的默认值。但它的干净恰恰来自那个可疑的假设：违约与我方敞口毫无关系。

## 三、错向风险：把违约强度绑到同一系统性因子

现在做一个关键改动。让违约强度不再恒定，而是随一个系统性状态变量放大或缩小，这个状态变量正是驱动标的布朗运动的规范化路径。用参数 beta 控制耦合强度：beta 为零退回独立模型；beta 为正时，标的价格走得越高，违约强度越大。由于多头远期的敞口也随标的价格上升，敞口与违约概率就此正相关——这正是错向风险的机制。

为了把差异完全归因于强度设定，我让独立模型和错向模型共用同一批违约触发随机数。这样两条 CVA 曲线的差，只来自强度与敞口的相关性，而不是抽样噪声。beta 从 0 扫到 2，CVA 从 0.902 一路升到 0.5 时的 1.565、1.0 时的 2.818、1.5 时的 4.674，直到 2.0 时的 6.651。在 beta 等于 1.5 这个中间档，独立模型低估了真实 CVA 的 80.7%——它只报出真实风险的一小部分。

![图3 错向风险下违约强度随敞口抬升](/images/cva-counterparty-credit-exposure/fig3_wrongway_intensity.png)

![图4 忽略错向风险对 CVA 的低估](/images/cva-counterparty-credit-exposure/fig4_cva_vs_beta.png)

这个量级的低估不是学术玩具。它说明当信用与标的由共同的宏观因子驱动时，用一个恒定的历史违约率去给衍生品计提信用估值调整，可能把风险敞口压掉一个数量级。

## 四、两个方向上的敏感性

回收率和违约强度是两个最常被讨论的旋钮，我把它们也扫一遍。CVA 与违约损失率严格成比例：回收率从 0 到 80%，错向 CVA 从 7.791 线性降到 1.558。这条直线几乎不需要模拟就能推出来，但它提醒一件事——回收率假设的不确定性会一比一地传导到 CVA，抵押品和净额结算协议之所以重要，正因为它们抬高了有效回收率。

违约强度的敏感性更有信息量。基准强度从 1% 升到 6%，独立模型的 CVA 从 0.464 升到 2.261，翻不到五倍；错向模型却从 2.971 升到 7.693。两条曲线的间距随强度拉大——错向偏差不是固定比例，而是在信用本就脆弱的环境里被进一步放大。这解释了一个实务现象：危机时期，那些用简单模型计提的交易台，往往发现实际信用损失远超账面的 CVA 数字。

![图5 回收率与违约强度敏感性](/images/cva-counterparty-credit-exposure/fig5_sensitivity.png)

这里值得停下来交代数值实现上的一个选择。整篇文章的 CVA 都是路径平均，本质是一个期望的蒙特卡洛估计，它的精度取决于路径数。四万条路径下违约仍是稀有事件，独立模型五年违约概率不到一成，真正撞上违约且敞口又大的路径更少，因此单点 CVA 的抽样标准误并不算小。我之所以在独立与错向模型之间共用同一批违约触发随机数，除了让比较公平，还有一层降方差的考虑：两条曲线面对的是同一批随机抽样，它们的差是一个配对比较，噪声在很大程度上相消，于是 beta 从零到二的单调上升才是可信的信号，而不是抽样运气。若各自独立抽样，那条本应平滑上升的曲线会掺进明显的锯齿，结论的说服力会大打折扣。同理，基准违约强度敏感性那一组对比也沿用了同一批触发数，所以两条曲线的间距变化反映的是强度设定本身，而非随机波动。

## 五、诚实的边界与实务含义

必须承认这个实验的简化。这里把违约处理成单一时刻的突然事件，没有违约强度随时间的期限结构，没有考虑抵押品逐日重估带来的敞口削峰，也没有多对手方之间的相关违约。真实交易台的 CVA 还要算 DVA、算错向的 Monte Carlo 标准差、算各种 xVA 之间的重叠。但这些简化不影响核心结论的方向：只要违约概率与敞口正相关，独立假设就一定是偏低估计，而且偏差随耦合强度和信用脆弱程度上升。

对实务而言，这不是要大家放弃独立模型，而是给它划清适用边界。当交易是短期、低杠杆、对手方信用与标的市场几乎不相关时，独立 CVA 是个够用的快速估算。一旦涉及长期场外衍生品、对手方与标的同受宏观周期驱动，或者对手方本身是周期敏感行业，就必须把错向风险显式建模——哪怕只是用一个简单的因子耦合，也比假装独立要好得多。本文的完整代码与五张实测图已给出，读者可以把 beta 调到自己的场景里，看看那个被低估的数字究竟有多大。

```python
# -*- coding: utf-8 -*-
"""CVA with stochastic intensity and wrong-way risk via Monte Carlo expected exposure.

A long forward contract on a GBM underlying is valued against a counterparty whose
default intensity may be tied to the same Brownian driver as the underlying. We
compute CVA under an independent-intensity model and under wrong-way intensity,
quantify how much the independent model underestimates CVA, and study sensitivity
to beta (wrong-way strength), recovery and intensity level.

Outputs five PNG figures and results.json under public/images/cva-counterparty-credit-exposure/.
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "cva-counterparty-credit-exposure")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.unicode_minus": False, "figure.dpi": 110})

SEED = 20261214
rng = np.random.default_rng(SEED)

# ---- contract and market parameters ----
S0 = 100.0
r = 0.03
sigma = 0.25
T = 5.0
N_STEPS = 260                 # weekly grid
N_PATHS = 40000
dt = T / N_STEPS
K = S0 * np.exp(r * T)        # forward strike -> zero value at inception
RECOVERY = 0.40
LGD = 1.0 - RECOVERY
LAMBDA0 = 0.02                # base default intensity (per year)

tgrid = np.linspace(0.0, T, N_STEPS + 1)
DF = np.exp(-r * tgrid)

# ---- simulate GBM paths with a single shared Brownian driver ----
Z = rng.standard_normal((N_PATHS, N_STEPS))
dW = np.sqrt(dt) * Z
W = np.concatenate([np.zeros((N_PATHS, 1)), np.cumsum(dW, axis=1)], axis=1)
logS = np.log(S0) + (r - 0.5 * sigma ** 2) * tgrid[None, :] + sigma * W
S = np.exp(logS)
# long forward value at t: S_t - K*exp(-r(T-t))
V = S - K * np.exp(-r * (T - tgrid[None, :]))
E = np.maximum(V, 0.0)                       # exposure at each grid point
EE = E.mean(axis=0)                          # expected exposure
dEE = DF * EE                                # discounted EE
Zstd = W / np.sqrt(T)                        # standardized systematic state

# common default triggers so independent / wrong-way differ only in intensity
triggers = rng.exponential(1.0, N_PATHS)


def cva_mc(beta, trig):
    """MC CVA when default intensity lambda_t = LAMBDA0*exp(beta*Zstd_t)."""
    if beta == 0.0:
        lam = np.full((N_PATHS, N_STEPS + 1), LAMBDA0)
    else:
        lam = LAMBDA0 * np.exp(beta * Zstd)
    inc = np.concatenate([np.zeros((N_PATHS, 1)), lam[:, 1:] * dt], axis=1)
    cum = np.cumsum(inc, axis=1)
    hit = cum >= trig[:, None]
    idx = np.argmax(hit, axis=1)
    anyhit = hit.any(axis=1)
    cva_path = np.where(anyhit, LGD * DF[idx] * E[np.arange(N_PATHS), idx], 0.0)
    return float(cva_path.mean()), cva_path, idx, anyhit


BETAS = [0.0, 0.5, 1.0, 1.5, 2.0]
cva_by_beta = {}
for b in BETAS:
    m, _, _, _ = cva_mc(b, triggers)
    cva_by_beta[b] = m

cva_ind = cva_by_beta[0.0]
cva_wwr = cva_by_beta[1.5]
underest = (cva_wwr - cva_ind) / cva_wwr

# default probability implied by intensity for reference (independent case)
pd_ind = 1.0 - np.exp(-LAMBDA0 * T)

# ---------------- figure 1: paths, value and exposure ----------------
fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
for k in range(3):
    ax[0].plot(tgrid, S[k], lw=1, label="path %d" % (k + 1))
    ax[1].plot(tgrid, V[k], lw=1, label="V path %d" % (k + 1))
    ax[1].plot(tgrid, E[k], lw=1.4, ls="--")
ax[0].axhline(K * np.exp(-r * T), color="k", ls=":", lw=1, label="forward strike PV")
ax[0].set_ylabel("Underlying S_t")
ax[1].set_ylabel("Forward value / exposure")
ax[1].set_xlabel("time (years)")
ax[0].set_title("Sample GBM paths and long-forward value (dashed = positive exposure)")
ax[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_paths_exposure.png"))
plt.close(fig)

# ---------------- figure 2: expected exposure profile ----------------
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(tgrid, EE, lw=2, label="EE(t)")
ax.plot(tgrid, dEE, lw=2, label="discounted EE(t)")
ax.axvline(T, color="k", ls=":", lw=1)
ax.set_xlabel("time (years)")
ax.set_ylabel("exposure")
ax.set_title("Expected exposure and discounted expected exposure")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_expected_exposure.png"))
plt.close(fig)

# ---------------- figure 3: wrong-way intensity vs exposure ----------------
fig, ax = plt.subplots(figsize=(9, 4.5))
sub = np.arange(0, N_PATHS, 10)
for b, col in [(0.0, "tab:blue"), (1.5, "tab:red")]:
    lam = LAMBDA0 * np.exp(b * Zstd)
    lam_t = lam[sub, 130]
    e_t = E[sub, 130]
    ax.scatter(e_t, lam_t, s=6, alpha=0.35, color=col,
               label="beta=%.1f" % b)
ax.set_xlabel("exposure at t=2.5y")
ax.set_ylabel("default intensity")
ax.set_title("Wrong-way risk: intensity rises with exposure when beta>0")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_wrongway_intensity.png"))
plt.close(fig)

# ---------------- figure 4: CVA vs wrong-way strength ----------------
fig, ax = plt.subplots(figsize=(9, 4.5))
xs = BETAS
ys = [cva_by_beta[b] for b in xs]
ax.plot(xs, ys, "o-", lw=2, color="tab:red", label="true CVA (wrong-way model)")
ax.axhline(cva_ind, color="tab:blue", ls="--", lw=1.6,
           label="independent model CVA (beta=0)")
ax.set_xlabel("wrong-way strength beta")
ax.set_ylabel("CVA (fraction of notional)")
ax.set_title("Ignoring wrong-way risk underestimates CVA")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_cva_vs_beta.png"))
plt.close(fig)

# ---------------- figure 5: sensitivity to recovery and intensity ----------------
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
recs = [0.0, 0.2, 0.4, 0.6, 0.8]
cva_rec = [(1.0 - R) / LGD * cva_wwr for R in recs]
ax[0].plot(recs, cva_rec, "o-", color="tab:green")
ax[0].set_xlabel("recovery rate R")
ax[0].set_ylabel("CVA (beta=1.5)")
ax[0].set_title("CVA scales with loss given default")
lams = [0.01, 0.02, 0.04, 0.06]
base_lam = LAMBDA0
cva_ind_l, cva_wwr_l = [], []
for L in lams:
    LAMBDA0 = L
    mi, _, _, _ = cva_mc(0.0, triggers)
    mw, _, _, _ = cva_mc(1.5, triggers)
    cva_ind_l.append(mi)
    cva_wwr_l.append(mw)
LAMBDA0 = base_lam
ax[1].plot(lams, cva_ind_l, "o-", color="tab:blue", label="independent")
ax[1].plot(lams, cva_wwr_l, "o-", color="tab:red", label="wrong-way")
ax[1].set_xlabel("base default intensity lambda0")
ax[1].set_ylabel("CVA")
ax[1].set_title("Wrong-way gap widens with intensity")
ax[1].legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig5_sensitivity.png"))
plt.close(fig)

results = {
    "n_paths": N_PATHS,
    "n_steps": N_STEPS,
    "forward_strike": K,
    "pd_independent_5y": pd_ind,
    "ee_peak": float(EE.max()),
    "ee_peak_time": float(tgrid[int(EE.argmax())]),
    "discounted_ee_peak": float(dEE.max()),
    "cva_by_beta": {str(k): round(v, 8) for k, v in cva_by_beta.items()},
    "cva_independent": round(cva_ind, 8),
    "cva_wrongway_beta1_5": round(cva_wwr, 8),
    "underestimation_fraction": round(underest, 6),
    "cva_vs_recovery": [round(x, 8) for x in cva_rec],
    "cva_independent_vs_lambda": [round(x, 8) for x in cva_ind_l],
    "cva_wrongway_vs_lambda": [round(x, 8) for x in cva_wwr_l],
}
if __name__ == "__main__":
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))
```

