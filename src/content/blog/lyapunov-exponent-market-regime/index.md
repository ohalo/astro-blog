---
title: "最大李雅普诺夫指数与市场可预测性：用小数据 Rosenstein 算法从单条序列重建相空间、量测轨道发散率，为什么正指数才意味着混沌、而噪声与随机游走也会被误判成有结构"
description: "李雅普诺夫指数量的是相邻轨道指数发散的速率，正值通常被当成混沌的证据。实测揭示这个指标有多容易被误用：Benettin 切线 QR 法给出 Lorenz 系统真实最大指数 1.073，Rosenstein 小数据法在完整三维状态上却随拟合窗口给出 1.53 到 2.12 的系统性高估；单变量嵌入时估计值飙到每步零点零六、随时间步长换算暴涨十倍；AR(1) 与独立噪声正确给出近零，但随机游走却被稳定判出 0.030 的正指数，加宽 Theiler 窗口也无法消除。附完整可运行代码与五张实测图。"
publishDate: '2026-12-15T20:05:00Z'
tags:
  - 量化
  - 时间序列
  - 非线性
  - 风险模型
language: zh
difficulty: advanced
image: /images/lyapunov-exponent-market-regime/fig2_divergence.png
---

市场上一直有一个诱人的猜想：价格序列看似随机，背后会不会其实是一套确定性的混沌系统，只是对初值极度敏感，所以看起来不可预测？如果真是这样，用非线性动力学的方法就能找到短期可预测的窗口。最大李雅普诺夫指数是检验这个猜想最常用的工具——它量测两条无限接近的轨道会以多快的速度分开。正的指数意味着轨道确实在指数发散，是混沌的招牌；零或负则指向周期或收敛。这个定义干净，但把它用到一条有限、带噪、只能观测到单个变量的市场序列上，坑比想象中多得多。本文用已知真值的混沌系统做标尺，把这个指标的偏差来源逐一拆开。

## 一、什么是李雅普诺夫指数，为什么它该是正的

考虑动力系统里两条初始只差一点点的轨道。如果它们的距离按 exp(lambda 乘时间) 增长，lambda 就是李雅普诺夫指数。最大指数为正，说明至少有一个方向的扰动会被放大，系统对初值敏感——这是混沌的必要条件。一个三维连续系统有三个这样的指数，它们的和等于相空间体积的收缩率，对耗散系统会是负的。

为了让后面的对照有基准，先用切线空间 QR 法把 Lorenz 系统的整个谱算出来。这个方法沿着轨道传播一组正交基，每一步用 QR 分解把增长量逼出来再重新归一化，是数值上最可靠的做法。实测得到三个指数约为 1.073、0.235 和 -15.19，加总 -13.88，接近理论值负的 sigma 加一加 beta 即 -13.67。第一个分量 1.073 就是真值，后面所有近似算法都要拿它当尺子。

![图1 Lorenz 吸引子：已知混沌的参考系统](/images/lyapunov-exponent-market-regime/fig1_attractor.png)

![图3 切线 QR 法得到的李雅普诺夫谱](/images/lyapunov-exponent-market-regime/fig3_spectrum.png)

## 二、Rosenstein 小数据法怎么工作

真实市场里你拿不到完整状态向量，只有一条价格序列。Rosenstein 的办法是用延迟嵌入把单变量重建成伪相空间：取当前值和滞后若干个采样点的值拼成一个向量，靠 Takens 定理还原系统的拓扑。然后对每个点找它在相空间里最近邻、且时间上离得足够远的另一个点，跟踪这对点随时间推移的平均对数距离，在发散曲线的线性段上做一条直线拟合，斜率就是最大指数的估计。

这里有两个关键旋钮。一是 Theiler 窗口，也就是最近邻必须与当前点在时间上隔开多远，否则你会挑到时间上紧挨着的点，它们本来就是同一段轨道，发散曲线会被人为压平。二是拟合区间，取发散曲线的哪一段做线性回归。

要理解为什么这些旋钮这么要命，得回到方法的一个隐含前提：最近邻必须在相空间里真的接近，同时在时间上真的远离。前者保证初始距离足够小，能近似指数发散的起始阶段；后者保证两条轨道的后续演化近似独立，而不是同一段轨道的前后两截。有偏差的估计几乎都源于这两个前提没同时满足。对金融序列来说，样本短、噪声大，找到同时满足这两个条件的近邻本就困难，这决定了方法的精度上限。

## 三、系统性高估：拟合窗口一挪，结果就变

先在完整的 Lorenz 三维状态上跑 Rosenstein，避开嵌入带来的额外误差，单独看算法本身的偏差。固定起始点，把拟合上限从二十逐步推到五十，估计出的指数从每秒 1.53 一路升到 2.12，而真值只有 1.073。换句话说，即便状态完全已知、没有嵌入误差，Rosenstein 仍稳定地把指数高估五成到一倍。原因在发散曲线的形状：近邻点并非无限接近，短时段里有饱和效应，曲线的早期斜率比渐近指数更陡，拟合窗口选得越靠前，高估越明显。

![图2 发散曲线：混沌与随机过程的对比](/images/lyapunov-exponent-market-regime/fig2_divergence.png)

![图4 拟合窗口与嵌入维度对估计的影响](/images/lyapunov-exponent-market-regime/fig4_bias.png)

换成单变量嵌入后情况更糟。把延迟固定为十个采样点，嵌入维度从二扫到六，估计出的指数都在每步 0.06 附近，按采样间隔换算成每秒竟高达十二量级，比真值高出一个数量级。这不是方法彻底失效，而是延迟取得太短、嵌入维度不足，重建出来的伪轨道并没有正确展开原系统的发散方向。这一条对市场研究尤其刺眼：日频或分钟频数据的采样间隔和合理延迟之间没有现成答案，旋钮设错，指数可以被放大十倍。

## 四、伪混沌：随机游走也能给出正指数

最危险的坑不是高估，而是把根本没有结构的数据判成混沌。用三个已知答案的随机序列做对照：一阶自回归、独立正态噪声、以及随机游走。前两个正确给出接近零的指数，一阶自回归是 0.00035，独立噪声甚至是负的 0.00089，说明算法在没有混沌时基本安分。

但随机游走稳定地给出每步 0.030 的正指数。这个值和真正混沌系统的量级完全可以混淆。更糟的是，把 Theiler 窗口从零一路加宽到三百，指数始终在 0.027 到 0.032 之间徘徊，几乎纹丝不动。这意味着你无法靠调大时间隔离窗口把这个假信号洗掉——伪 positive 来自扩散过程本身的对数距离增长，不是近邻点选得太近造成的。

![图5 随机游走的伪正指数与数据长度漂移](/images/lyapunov-exponent-market-regime/fig5_false_positive.png)

数据长度也不让人省心。把 Lorenz 序列从两千点加到一万六千点，单变量嵌入下的估计在每秒 12.0 到 12.6 之间漂移，既不收敛到真值，也不随样本增多变稳定。有限样本加短延迟的组合，让这个估计量带着一个甩不掉的系统偏差。这点尤其反直觉：通常我们以为样本越多估计越准，但在一个旋钮没调对的相空间重建里，多做数据只是在更精确地重复同一个错误。

随机游走之所以骗过算法，本质上是因为它的对数距离增长在对数坐标下也近似一条直线，斜率恰好为正。指数发散和扩散式的幂律增长在有限的时间窗里长得几乎一样，光靠一条拟合直线的斜率区分不了。要拆开它们，得看发散曲线的曲率、或者做相位随机化的替代数据检验——但连替代检验也会被保留下来的功率谱误导，这正是这类方法最难的地方。

## 五、给市场研究的实操结论

把这些发现拼起来，结论相当克制。第一，正的李雅普诺夫指数是混沌的必要而非充分证据：随机游走同样能给正值，单看符号会误判。第二，指数的绝对数值对拟合窗口、嵌入维度、延迟和数据长度都高度敏感，跨研究比较时如果这些旋钮不一致，数字根本没有可比性。第三，任何声称在市场里测到正指数的结果，都应该同时报告随机游走 surrogate 的对照分布——如果对照也能给出相当的正值，那个指数说明不了可预测性。

对量化实务来说，更稳妥的态度是把李雅普诺夫指数当成诊断工具而非交易信号。它可以提示序列里存在非线性结构，值得进一步做置换检验或不可预测性检验，但绝不足以单独支撑一个策略。真正的可预测性要用样本外收益和风险调整后的表现来验，而不是靠一个对旋钮过度敏感的动力学指标。理解了它的边界，这个指标才从陷阱变成有用的探针。

```python
# -*- coding: utf-8 -*-
"""Largest Lyapunov exponent via Rosenstein's small-data algorithm.
Benettin QR spectrum as ground truth on Lorenz, systematic bias of Rosenstein,
false positive on a random walk, Theiler-window and fit-window sensitivity,
data-length convergence, and an AR(1)/iid control. Deterministic seeds.
"""
import os
import json
import numpy as np
from scipy.spatial import cKDTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "lyapunov-exponent-market-regime")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.unicode_minus": False, "figure.dpi": 110})

SEED = 20261215
S, RHO, BETA = 10.0, 28.0, 8.0 / 3.0
DT = 0.005


def f(x):
    return np.array([S * (x[1] - x[0]), x[0] * (RHO - x[2]) - x[1], x[0] * x[1] - BETA * x[2]])


def jac(x):
    return np.array([[-S, S, 0], [RHO - x[2], -1, -x[0]], [x[1], x[0], -BETA]])


def lorenz(n, dt=DT, transient=3000, seed=None):
    x = np.array([1.0, 1.0, 1.0])
    for _ in range(transient):
        k1 = f(x); k2 = f(x + dt / 2 * k1); k3 = f(x + dt / 2 * k2); k4 = f(x + dt * k3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    out = np.empty((n, 3))
    for i in range(n):
        out[i] = x
        k1 = f(x); k2 = f(x + dt / 2 * k1); k3 = f(x + dt / 2 * k2); k4 = f(x + dt * k3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return out


def benettin_spectrum(n=40000, burn=2000, dt=DT):
    x = np.array([1.0, 1.0, 1.0]); V = np.eye(3); ls = np.zeros(3)
    for i in range(n):
        k1 = f(x); k2 = f(x + dt / 2 * k1); k3 = f(x + dt / 2 * k2); k4 = f(x + dt * k3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        V = (np.eye(3) + dt * jac(x)) @ V
        Q, R = np.linalg.qr(V); V = Q
        if i >= burn:
            ls += np.log(np.abs(np.diag(R)))
    return ls / (n - burn) / dt


def embed(x, m, tau):
    n = len(x)
    return np.array([x[i:i + n - (m - 1) * tau] for i in range(m)]).T


def rosenstein(M, theiler=50, fit_lo=5, fit_hi=30, maxk=60, step=3):
    M = (M - M.mean(0)) / (M.std(0) + 1e-12)
    N = len(M); tree = cKDTree(M); nn = np.empty(N, dtype=int)
    for i in range(N):
        ds, idx = tree.query(M[i], k=min(12 + theiler, N))
        cand = idx[np.abs(idx - i) > theiler]
        nn[i] = cand[0] if len(cand) > 0 else i
    sm = np.zeros(maxk); c = 0
    for i in range(0, N - 1, step):
        j = nn[i]; kk = min(maxk, N - i, N - j)
        sm[:kk] += np.log(np.linalg.norm(M[i:i + kk] - M[j:j + kk], axis=1) + 1e-12); c += 1
    d = sm / c; t = np.arange(maxk)
    sl = np.polyfit(t[fit_lo:fit_hi], d[fit_lo:fit_hi], 1)[0]
    return float(sl), d


# ---- benettin ground truth ----
spec = benettin_spectrum()
true_l1 = float(spec[0]); spec_sum = float(spec.sum())
expected_sum = -(S + 1 + BETA)

# ---- Lorenz full 3D state, Rosenstein fit-window sensitivity ----
L = lorenz(10000)
ros_full = {}
for hi in [20, 30, 40, 50]:
    sl, d = rosenstein(L, theiler=100, fit_lo=5, fit_hi=hi)
    ros_full[hi] = {"lam_step": sl, "lam_sec": sl / DT}
# reference full-state curve at fit_hi=30
sl_full30, d_full = rosenstein(L, theiler=100, fit_lo=5, fit_hi=30)

# ---- Lorenz single-variable embedding, embedding-dim sensitivity ----
x = L[:, 0]
ros_embed = {}
for m in [2, 3, 4, 5, 6]:
    sl, d = rosenstein(embed(x, m, 10), theiler=50)
    ros_embed[m] = {"lam_step": sl, "lam_sec": sl / DT}

# ---- stochastic controls ----
rng = np.random.default_rng(SEED)
n = 8000
ar = np.zeros(n)
for i in range(1, n):
    ar[i] = 0.7 * ar[i - 1] + rng.standard_normal()
iid = rng.standard_normal(n)
rw = np.cumsum(rng.standard_normal(n))
controls = {}
for name, ser in [("ar1", ar), ("iid", iid), ("random_walk", rw)]:
    sl, d = rosenstein(embed(ser, 3, 10), theiler=50)
    controls[name] = {"lam_step": sl, "div_curve": d}

# ---- Theiler window on random walk (false positive persists) ----
theiler_scan = {}
for th in [0, 5, 20, 50, 100, 300]:
    sl, _ = rosenstein(embed(rw, 3, 10), theiler=th)
    theiler_scan[th] = sl

# ---- data-length convergence of Rosenstein on Lorenz embedding ----
len_scan = {}
for nn_ in [2000, 4000, 8000, 16000]:
    Ls = lorenz(nn_)
    sl, _ = rosenstein(embed(Ls[:, 0], 3, 10), theiler=50)
    len_scan[nn_] = sl / DT

# ---- figure 1: Lorenz attractor ----
fig = plt.figure(figsize=(6, 5))
ax = fig.add_subplot(111, projection="3d")
ax.plot(L[:2500, 0], L[:2500, 1], L[:2500, 2], lw=0.4, color="#1f77b4")
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z"); ax.set_title("Lorenz attractor (reference chaos)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_attractor.png")); plt.close(fig)

# ---- figure 2: divergence curves ----
fig, ax = plt.subplots(figsize=(7, 4))
t = np.arange(60)
ax.plot(t, d_full[:60], label="Lorenz (full state)")
ax.plot(t, controls["random_walk"]["div_curve"][:60], label="random walk")
ax.plot(t, controls["ar1"]["div_curve"][:60], label="AR(1)")
ax.set_xlabel("evolution step"); ax.set_ylabel("mean log divergence")
ax.set_title("Divergence curves: chaos vs stochastic"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_divergence.png")); plt.close(fig)

# ---- figure 3: Benettin spectrum ----
fig, ax = plt.subplots(figsize=(7, 4))
inds = np.arange(3)
ax.bar(inds, spec, color=["#d62728", "#1f77b4", "#2ca02c"])
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(inds); ax.set_xticklabels(["lambda1", "lambda2", "lambda3"])
ax.set_ylabel("exponent (1/sec)")
ax.set_title(f"Benettin QR spectrum: sum={spec_sum:.2f} vs theory {expected_sum:.2f}")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_spectrum.png")); plt.close(fig)

# ---- figure 4: Rosenstein bias vs fit window ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
his = sorted(ros_full.keys())
ax[0].plot(his, [ros_full[h]["lam_sec"] for h in his], "o-", label="Rosenstein")
ax[0].axhline(true_l1, color="k", ls="--", label=f"Benettin truth {true_l1:.3f}")
ax[0].set_xlabel("fit window upper bound"); ax[0].set_ylabel("lambda (1/sec)")
ax[0].set_title("Rosenstein overshoots true lambda"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
ms = sorted(ros_embed.keys())
ax[1].plot(ms, [ros_embed[m]["lam_sec"] for m in ms], "o-")
ax[1].axhline(true_l1, color="k", ls="--", label=f"truth {true_l1:.3f}")
ax[1].set_xlabel("embedding dimension m"); ax[1].set_ylabel("lambda (1/sec)")
ax[1].set_title("Embedding dimension changes the estimate"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_bias.png")); plt.close(fig)

# ---- figure 5: false positive + convergence ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ths = sorted(theiler_scan.keys())
ax[0].plot(ths, [theiler_scan[th] for th in ths], "o-")
ax[0].axhline(0, color="k", lw=0.8)
ax[0].set_xlabel("Theiler window"); ax[0].set_ylabel("lambda (per step)")
ax[0].set_title("Random walk: false positive survives Theiler"); ax[0].grid(alpha=0.3)
lns = sorted(len_scan.keys())
ax[1].plot(lns, [len_scan[k] for k in lns], "o-")
ax[1].axhline(true_l1, color="k", ls="--", label=f"truth {true_l1:.3f}")
ax[1].set_xlabel("data length N"); ax[1].set_ylabel("lambda (1/sec)")
ax[1].set_title("Estimate drifts with data length"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_false_positive.png")); plt.close(fig)

def rnd(x):
    if isinstance(x, dict): return {k: rnd(v) for k, v in x.items()}
    if isinstance(x, (list, np.ndarray)): return [rnd(v) for v in x]
    if isinstance(x, (np.floating, float)): return round(float(x), 8)
    if isinstance(x, (np.integer, int)): return int(x)
    return x

results = {
    "benettin": {"spectrum": rnd(spec), "sum": spec_sum, "expected_sum": expected_sum},
    "rosenstein_full_fit": rnd(ros_full),
    "rosenstein_embedding": rnd(ros_embed),
    "controls": {k: {"lam_step": rnd(v["lam_step"])} for k, v in controls.items()},
    "theiler_scan": rnd(theiler_scan),
    "length_scan": rnd(len_scan),
}
if __name__ == "__main__":
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fp:
        json.dump(results, fp, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))
```

