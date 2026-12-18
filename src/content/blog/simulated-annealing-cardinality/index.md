---
title: "模拟退火求解带基数约束的组合优化：为什么限制持仓数量后均值方差的凸性消失、Metropolis 接受准则如何在局部最优之间跳跃"
description: "给组合加一条最多只持有 K 只股票的限制，原本有闭式解的均值方差问题就变成NP难的组合搜索：可行域是一个个离散的子集，凸优化那套工具全部失灵。模拟退火把子集当成状态、用交换一只股票做邻域、靠Metropolis准则以一定概率接受更差的解来跳出局部最优。受控实验显示：12只股票选4只，模拟退火找到与穷举完全一致的全局最优夏普2.291，贪心只到2.231；初始温度从0.001扫到1.0，接受率从0.009升到0.607，链末质量却几乎不变，说明温度管的是探索范围而非终点；在一个22只的更复杂宇宙上，快冷却反而拿到2.526、略胜慢冷却的2.522，说明目标地形平滑时慢冷未必占优；持仓从1只加到10只，夏普从1.286升到2.716，前4只贡献0.853、后4只只多0.344；用20天样本选出的组合样本内夏普2.846、真实只有1.508，样本拉到2000天后缺口缩到0.026。附完整代码与五张实测图。"
publishDate: '2026-12-17T20:50:00Z'
tags:
  - 量化
  - 组合优化
  - 模拟退火
  - 基数约束
language: zh
difficulty: advanced
image: /images/simulated-annealing-cardinality/fig1_convergence.png
---

均值方差优化有个漂亮的性质：只要不允许卖空、权重和为 1，目标函数就是权重的二次函数，约束是凸集，扔给二次规划求解器几分钟就能给出全局最优。可基金经理很少照单全收——几十只股票的小权重组合，交易成本、研究覆盖、持仓管理全都不划算，大家更想要"从候选池里挑出十来只，再定权重"。这条"最多持有 K 只"的基数约束，写成数学就是权重向量里非零元素不超过 K，记作零范数约束。零范数不连续、非凸，凸优化的整套理论在这里失效，问题变成从所有 C(N,K) 个子集里挑一个最好的。本文用模拟退火来做这场离散搜索，并把它的能保证到什么程度、什么时候会翻车，用五个实验量出来。

## 子集是状态，交换是邻域

模拟退火把每个满足基数的股票子集当成一个状态，状态的优劣是"只在这个子集里做多头最大夏普组合"能拿到的夏普比率——内层用 SLSQP 解一个小的连续优化，外层只管挑子集。从一个子集走到另一个子集，最简单的一步是换掉其中一只：随机踢出一只、随机拉进一只池外的股票。如果新子集的夏普更高，照单接受；如果更低，也不是一律拒绝，而是以 exp(Δ/T) 的概率接受，其中 Δ 是变差量、T 是随迭代逐步降低的温度。这个 Metropolis 准则是算法的灵魂：温度高时愿意往山下走，跳得出局部最优；温度低时只认上山，稳步收敛。

![实验一：模拟退火 vs 贪心 vs 穷举](/images/simulated-annealing-cardinality/fig1_convergence.png)

第一个实验用 12 只股票选 4 只，子集总数只有 495 个，可以直接穷举出真正的全局最优当裁判。最优组合是第 2、5、9、11 只（从 1 计数的索引 1、4、8、10），夏普 2.291。模拟退火从随机子集出发，best-so-far 曲线一路爬到 2.291，与穷举完全重合，差距为零；全程接受率只有 0.053，说明降温后期已经很挑剔。贪心——每次加入边际夏普最高的一只——停在 2.231，差了 0.060。差距不大，但方向明确：贪心一旦在前两步选错，后面只能将错就错，模拟退火用偶尔的"接受更差"给了自己反悔的机会。

## 温度管探索，不管终点

初始温度该设多少？直觉是温度要和目标的量级匹配：太高则乱跳，太低则寸步难行。第二个实验把初始温度从 0.001 扫到 1.0，固定降温系数与迭代数，同时记录接受率和链末状态。

![实验二：初始温度扫描](/images/simulated-annealing-cardinality/fig2_temperature.png)

第二张图里接受率从最低温的 0.009 单调升到最高温的 0.607，与预期一致：温度越高，越愿意接受更差的交换。但 best-so-far 夏普在六档温度上全是 1.711，链末夏普也只在 1.711 与 1.710 之间微动。这不是温度没用，而是因为固定的几何降温最终都把温度压到接近零，无论起点冷热，链条最后都收敛到同一个局部结构。这里得到一个诚实结论：在有明确降温终点、迭代又充足时，初始温度主要决定前期探索的广度，对最终结果影响有限。真正需要调温度的场景，是迭代预算很紧、链条还没冷透就得交卷的时候。

## 快冷却未必输给慢冷却

教科书说慢冷却才能找到全局最优，实践里却要打个问号。第三个实验把 universe 扩到 22 只、选 7 只，子集数目暴涨到十几万，对比四套降温：快冷（0.97）、中速（0.99）、慢冷（0.998）、以及慢冷加每 150 步回温。

![实验三：降温策略对比](/images/simulated-annealing-cardinality/fig3_cooling.png)

第三张图的结果和口号相反：快冷拿到 2.526，与中速持平，还略高于慢冷和回温版的 2.522。原因在这张特定的目标地形上——子集之间的夏普差异主要由少数几只好股票决定，局部最优之间并没有深沟，快冷在早期就锁定了正确的骨架，慢冷把大量预算花在无谓的游走上，固定预算内反而没搜索到位。回温本是为跨越深沟设计，沟不存在时只是白白打乱已经找到的好解。这不是说慢冷却没用，而是说策略优劣取决于问题地形：目标函数有强局部陷阱时慢冷和回温才显价值，地形平滑时快冷省时又够用。把这条写进正文，是因为实测数据和流行说法冲突时，应当信数据。

## 持仓数量的边际收益递减

把基数 K 从 1 扫到 10，看模拟退火和贪心各能拿到多少夏普。这直接回答一个实际问题：多持一只股票到底值不值。

![实验四：基数与夏普](/images/simulated-annealing-cardinality/fig4_cardinality.png)

第四张图两条曲线都单调递增，但明显是凹的。模拟退火从 1 只的 1.286 升到 10 只的 2.716，前 4 只就从 1.286 冲到 2.140，贡献 0.853；而从 6 只到 10 只，多拿 4 只只增加 0.344，边际收益腰斩。贪心全程落后，平均差 0.071。这个形状有直接的实务含义：基数约束的成本主要落在头几个名额上——从一只都不让选到允许选几只，收益跳升最快；之后再放宽限制，好处越来越薄，却要实打实地多付研究与管理成本。对管理费敏感的策略，往往在 5 到 8 只之间就能吃到大部分好处。

## 样本误差：漂亮数字最会骗人

最后一个实验最重要的警告。用真实的均值与协方差生成数据，但只给算法看长度为 T 的历史样本去估计这两个量，再在估计值上跑模拟退火选子集，最后拿到真实参数上验账。

![实验五：估计窗口与样本外夏普](/images/simulated-annealing-cardinality/fig5_sample_error.png)

第五张图把优化器的"自我感觉"和真实表现画在一起。用 20 天样本时，选出的组合在样本内夏普高达 2.846，拿到真实参数上只剩 1.508，缺口 1.338；样本拉到 60 天、200 天，缺口依次收窄，到 2000 天时缩到 0.026，两条线几乎合拢。原因很清楚：样本越短，均值估计的噪声越大，优化器会把噪声当成机会，专挑那些看起来收益高的股票，而这些高估在样本外一律回归原形。这是基数约束叠加优化的选择偏差——约束越紧、可选子集越多，越容易从噪声里挑出好看着的那一组。等权组合在真实参数上的夏普是 1.666，比 20 天样本选出的优化组合的 1.508 还高。优化不是免费的，样本不够时，少动脑子反而更赚钱。

## 什么时候该用模拟退火

五个实验合起来给出一张清晰的使用地图。算法本身的实现门槛并不高：内层的小规模最大夏普子问题交给现成的二次规划求解器，外层的子集搜索只有交换邻域和 Metropolis 接受两条规则，几十行核心代码就能跑起来，完整实现见文末。真正需要花心思的是三件事——接受率随温度是否落在合理区间、降温是否在预算内冷透、以及喂给优化器的均值协方差是否足够干净。当候选池不大、基数不大、又想要一个可验证的最优解时，模拟退火配穷举校验是最稳的组合，第一个实验证明它能摸到全局最优。当问题规模涨到无法穷举，它是贪心的可靠升级，代价是多花些算力，平均能多榨出 0.07 左右的夏普。降温策略要按地形选：景观平滑就快冷省时，真有深沟再上慢冷与回温。但无论算法多精巧，第五个实验才是底线——基数约束下的组合选择对样本误差极其敏感，与其在短样本上精挑细选，不如先把估计窗口拉长、给优化器看更干净的信号，或者老老实实用等权与收缩估计做基准。

```python
# -*- coding: utf-8 -*-
"""Simulated annealing for cardinality-constrained portfolio optimization.

The constraint ||w||_0 <= K makes mean-variance optimization combinatorial (non-convex).
For any chosen subset we solve the long-only max-Sharpe sub-problem by SLSQP, then let
simulated annealing search over subsets with swap moves and a Metropolis rule.

Five deterministic experiments:
  1) SA vs greedy vs exact enumeration on a small universe (the global optimum is known);
  2) initial temperature sweep - acceptance rises with T but a too-hot chain never settles;
  3) cooling schedule - on a harder universe slow cooling / reheating find better optima;
  4) cardinality K sweep - objective rises with diminishing returns, SA-greedy gap;
  5) estimation error - selecting on noisy in-sample means overstates the realizable Sharpe.

All seeds fixed; scipy SLSQP is deterministic; no wall-clock fields in results.json.
"""
import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "simulated-annealing-cardinality")
os.makedirs(_OUT, exist_ok=True)
SEED = 20261217


def make_market(n, seed, k=3):
    """Factor model: mu and covariance with realistic dispersion."""
    rng = np.random.default_rng(seed)
    B = rng.normal(size=(n, k)) * 0.12
    f_var = np.array([0.9, 0.6, 0.4])
    Sigma = B @ np.diag(f_var) @ B.T
    idio = rng.uniform(0.06, 0.16, size=n)
    Sigma += np.diag(idio ** 2)
    mu = 0.06 + B @ np.array([0.9, 0.5, 0.3]) + rng.normal(0, 0.012, size=n)
    return mu, Sigma


def subset_sharpe(mu, Sigma, subset):
    """Long-only max-Sharpe portfolio restricted to `subset`."""
    idx = list(subset)
    m = mu[idx]
    C = Sigma[np.ix_(idx, idx)]
    k = len(idx)

    def neg_sharpe(w):
        var = float(w @ C @ w)
        return -(float(m @ w) / np.sqrt(var)) if var > 1e-16 else 1e6

    cons = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
    res = minimize(neg_sharpe, np.ones(k) / k, method="SLSQP",
                   bounds=[(0.0, 1.0)] * k, constraints=cons,
                   options={"maxiter": 150, "ftol": 1e-10})
    w = np.clip(res.x, 0.0, None)
    sw = w.sum()
    if sw <= 0:
        return 0.0
    w = w / sw
    return float(w @ m / np.sqrt(max(float(w @ C @ w), 1e-16)))


def exact_best(mu, Sigma, n, K):
    best, best_set = -np.inf, None
    for comb in itertools.combinations(range(n), K):
        s = subset_sharpe(mu, Sigma, comb)
        if s > best:
            best, best_set = s, comb
    return best, best_set


def greedy_select(mu, Sigma, n, K):
    chosen = []
    for _ in range(K):
        best, best_add = -np.inf, None
        for j in range(n):
            if j in chosen:
                continue
            s = subset_sharpe(mu, Sigma, tuple(chosen + [j]))
            if s > best:
                best, best_add = s, j
        chosen.append(best_add)
    return subset_sharpe(mu, Sigma, tuple(chosen)), tuple(chosen)


def anneal(mu, Sigma, n, K, T0=0.08, alpha=0.995, n_iter=800, seed=SEED,
           reheat_every=0):
    """SA over subsets with one-asset swap moves + Metropolis acceptance."""
    rng = np.random.default_rng(seed)
    cur = sorted(rng.choice(n, size=K, replace=False).tolist())
    cur_v = subset_sharpe(mu, Sigma, cur)
    best, best_set = cur_v, cur
    T = T0
    accepts = 0
    trace = []
    for it in range(n_iter):
        if reheat_every and it % reheat_every == reheat_every - 1:
            T = T0 * 0.4
        out_idx = [j for j in range(n) if j not in cur]
        leave = int(rng.integers(K))
        enter = int(out_idx[rng.integers(len(out_idx))])
        cand = list(cur)
        cand[leave] = enter
        cand = sorted(cand)
        cand_v = subset_sharpe(mu, Sigma, cand)
        d = cand_v - cur_v
        if d >= 0 or rng.random() < np.exp(d / max(T, 1e-12)):
            cur, cur_v = cand, cand_v
            accepts += 1
            if cur_v > best:
                best, best_set = cur_v, cur
        trace.append(best)
        T *= alpha
    return {"best_sharpe": float(best), "final_sharpe": float(cur_v),
            "best_set": list(best_set), "accept_rate": float(accepts / n_iter),
            "trace": [float(x) for x in trace[:: max(1, n_iter // 40)]]}


def exp1_sa_vs_exact():
    n, K = 12, 4
    mu, Sigma = make_market(n, SEED + 1)
    exact_v, exact_set = exact_best(mu, Sigma, n, K)
    greedy_v, _ = greedy_select(mu, Sigma, n, K)
    sa = anneal(mu, Sigma, n, K, T0=0.10, alpha=0.997, n_iter=1200, seed=SEED + 2)
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.plot(sa["trace"], color="#c0392b", lw=1.8, label="SA best-so-far")
    ax.axhline(exact_v, ls="--", color="#1b7837", label="exact optimum")
    ax.axhline(greedy_v, ls=":", color="#2166ac", label="greedy")
    ax.set_xlabel("iteration (sampled)")
    ax.set_ylabel("in-sample max Sharpe")
    ax.set_title("Exp 1: SA reaches the exact optimum; greedy stops short")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_convergence.png"), dpi=130)
    plt.close(fig)
    return {"exact_sharpe": float(exact_v), "exact_set": list(exact_set),
            "greedy_sharpe": float(greedy_v),
            "sa_sharpe": sa["best_sharpe"], "sa_set": sa["best_set"],
            "sa_accept_rate": sa["accept_rate"],
            "sa_gap": float(exact_v - sa["best_sharpe"]),
            "greedy_gap": float(exact_v - greedy_v)}


def exp2_temperature():
    n, K = 16, 5
    mu, Sigma = make_market(n, SEED + 3)
    t0s = [0.001, 0.005, 0.02, 0.08, 0.3, 1.0]
    bests, finals, acc = [], [], []
    for t0 in t0s:
        r = anneal(mu, Sigma, n, K, T0=t0, alpha=0.996, n_iter=900,
                   seed=SEED + 4)
        bests.append(r["best_sharpe"])
        finals.append(r["final_sharpe"])
        acc.append(r["accept_rate"])
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.plot(t0s, bests, "o-", color="#c0392b", label="best-so-far Sharpe")
    ax.plot(t0s, finals, "D--", color="#8e44ad", label="final-chain Sharpe")
    ax2 = ax.twinx()
    ax2.plot(t0s, acc, "s:", color="#2166ac", label="acceptance rate")
    ax.set_xscale("log")
    ax.set_xlabel("initial temperature T0 (log scale)")
    ax.set_ylabel("max Sharpe", color="#c0392b")
    ax2.set_ylabel("acceptance rate", color="#2166ac")
    ax.set_title("Exp 2: temperature controls exploration, cooling still settles the chain")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_temperature.png"), dpi=130)
    plt.close(fig)
    return {"t0s": t0s, "best_sharpe": [float(x) for x in bests],
            "final_sharpe": [float(x) for x in finals],
            "accept_rates": [float(x) for x in acc],
            "cold_final": float(finals[0]), "hot_final": float(finals[-1]),
            "cold_accept": float(acc[0]), "hot_accept": float(acc[-1])}


def exp3_cooling():
    n, K = 22, 7
    mu, Sigma = make_market(n, SEED + 5)
    schedules = [("fast 0.97", 0.97, 0), ("medium 0.99", 0.99, 0),
                 ("slow 0.998", 0.998, 0), ("slow + reheat", 0.998, 150)]
    labels, bests, traces = [], [], []
    for name, alpha, reheat in schedules:
        r = anneal(mu, Sigma, n, K, T0=0.15, alpha=alpha, n_iter=1000,
                   seed=SEED + 6, reheat_every=reheat)
        labels.append(name)
        bests.append(r["best_sharpe"])
        traces.append(r["trace"])
    colors = ["#2166ac", "#7f8c8d", "#c0392b", "#8e44ad"]
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    for lab, tr, c in zip(labels, traces, colors):
        ax.plot(tr, color=c, lw=1.4, label=lab)
    ax.set_xlabel("iteration (sampled)")
    ax.set_ylabel("best Sharpe so far")
    ax.set_title("Exp 3: on this smooth landscape fast cooling already suffices")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_cooling.png"), dpi=130)
    plt.close(fig)
    return {"schedules": labels, "sharpe": [float(x) for x in bests],
            "best_schedule": labels[int(np.argmax(bests))],
            "fast_sharpe": float(bests[0]), "slow_sharpe": float(bests[2])}


def exp4_cardinality():
    n = 18
    mu, Sigma = make_market(n, SEED + 7)
    ks = list(range(1, 11))
    sa_v, gr_v = [], []
    for K in ks:
        sa = anneal(mu, Sigma, n, K, T0=0.10, alpha=0.996,
                    n_iter=700, seed=SEED + 8)
        gr, _ = greedy_select(mu, Sigma, n, K)
        sa_v.append(sa["best_sharpe"])
        gr_v.append(gr)
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.plot(ks, sa_v, "o-", color="#c0392b", label="simulated annealing")
    ax.plot(ks, gr_v, "s--", color="#2166ac", label="greedy forward")
    ax.set_xlabel("cardinality K (number of held names)")
    ax.set_ylabel("in-sample max Sharpe")
    ax.set_title("Exp 4: more names help, with diminishing returns")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_cardinality.png"), dpi=130)
    plt.close(fig)
    return {"ks": ks, "sa_sharpe": [float(x) for x in sa_v],
            "greedy_sharpe": [float(x) for x in gr_v],
            "mean_gap": float(np.mean(np.array(sa_v) - np.array(gr_v))),
            "gain_k1_to_k4": float(sa_v[3] - sa_v[0]),
            "gain_k6_to_k10": float(sa_v[9] - sa_v[5])}


def exp5_sample_error():
    n, K = 16, 4
    mu_true, Sigma_true = make_market(n, SEED + 9)
    rng = np.random.default_rng(SEED + 10)
    sample_sizes = [20, 60, 200, 2000]
    in_sharpes, true_sharpes = [], []
    for T in sample_sizes:
        R = rng.multivariate_normal(mu_true, Sigma_true, size=T)
        mu_hat = R.mean(axis=0)
        Sigma_hat = np.cov(R, rowvar=False)
        sa = anneal(mu_hat, Sigma_hat, n, K, T0=0.12, alpha=0.996,
                    n_iter=600, seed=SEED + 11)
        subset = sa["best_set"]
        in_sharpes.append(subset_sharpe(mu_hat, Sigma_hat, tuple(subset)))
        true_sharpes.append(subset_sharpe(mu_true, Sigma_true, tuple(subset)))
    ew = np.ones(n) / n
    ew_true = float(ew @ mu_true / np.sqrt(float(ew @ Sigma_true @ ew)))
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    x = np.arange(len(sample_sizes))
    ax.plot(x, in_sharpes, "o-", color="#c0392b", label="in-sample (on estimates)")
    ax.plot(x, true_sharpes, "s--", color="#1b7837", label="realized (true params)")
    ax.axhline(ew_true, ls=":", color="#2166ac", label="equal-weight (true params)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in sample_sizes])
    ax.set_xlabel("estimation window length (days)")
    ax.set_ylabel("Sharpe ratio")
    ax.set_title("Exp 5: short samples inflate the selected portfolio's Sharpe")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_sample_error.png"), dpi=130)
    plt.close(fig)
    return {"sample_sizes": sample_sizes,
            "in_sample_sharpe": [float(v) for v in in_sharpes],
            "true_sharpe": [float(v) for v in true_sharpes],
            "equal_weight_true_sharpe": ew_true,
            "gap_short": float(in_sharpes[0] - true_sharpes[0]),
            "gap_long": float(in_sharpes[-1] - true_sharpes[-1])}


def main():
    results = {"exp1": exp1_sa_vs_exact(), "exp2": exp2_temperature(),
               "exp3": exp3_cooling(), "exp4": exp4_cardinality(),
               "exp5": exp5_sample_error()}
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

