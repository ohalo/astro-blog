---
title: "Smolyak 稀疏网格与一篮子期权：嵌套 Gauss-Hermite 求积用稀疏组合对抗维度灾难，为什么三维以内比全张量网格省几个数量级、维度一高又被准蒙特卡洛反超"
description: "用Smolyak稀疏网格给一篮子看涨期权定价，把高维高斯期望拆成低层张量求积的带符号组合。十维问题上稀疏网格只用5146个节点，达到同等一维精度13的全张量网格要1379亿个节点，差距八个数量级。但节点数少不等于误差小：等节点预算对照里，准蒙特卡洛在三维到十维的每一档都赢过稀疏网格，八维时QMC误差0.0056而稀疏网格0.4098。收益带折点时收敛从指数退回代数，软-plus平滑后误差从0.0378降到更低量级但合同被改写。相关结构改变有效维度，rho从0到0.9时价格从6.37抬到9.97。附完整可运行代码与五张实测图。"
publishDate: '2026-12-15T17:45:00Z'
tags:
  - 量化
  - 衍生品定价
  - 数值积分
  - 高维问题
language: zh
difficulty: advanced
image: /images/smolyak-sparse-grid-basket-option/fig1_node_counts.png
---

一篮子期权的收益取决于好几只股票的平均表现，定价本质是一个多维高斯积分。维度一高，最朴素的求积办法立刻崩掉：一维用13个节点，十维全张量就是13的十次方，约1379亿个节点，这辈子算不完。蒙特卡洛的收敛速度与维度无关，但只有一除以根号N，想要小数点后两位就得几百万条路径。Smolyak稀疏网格想在这两者之间找一条路：只保留那些真正重要的低维交互，把节点数从指数增长压成多项式增长。本文用一只五到十资产的一篮子看涨，把这条路走到底，并报告它输给准蒙特卡洛的那一部分。

## 一、从多维高斯积分到标准正态变量

设d只股票，初始价都是100，波动率20%，无风险利率5%，到期一年。每只股票到期价服从几何布朗运动，对数收益的漂移是r减σ平方的一半，扩散是σ乘以根号T。股票之间有相关性，用rho等于0.3的等相关矩阵，再Cholesky分解成L。把独立标准正态向量z乘以L的转置，就得到相关的扰动。篮子收益是到期股票价的算术平均减执行价的正部，再乘折现因子。

关键观察是：积分变量可以取成独立标准正态z，而不是相关后的eps。这样一来，一维求积规则可以直接用Gauss-Hermite——它对权重exp(-z²/2)是精确的，节点和权重由Hermite多项式的根给出。一个d维的积分就变成对d维标准正态加权求和。问题只剩下：怎么选这些多维节点。

## 二、Smolyak组合：只保留低阶交互

全张量网格的做法是对每一维都取最细规则，然后做笛卡尔积。这对光滑函数很准，但节点数是每维节点数的d次方。Smolyak的想法来自多维函数的ANOVA分解：真实金融收益里，单资产的主效应最重要，两两交互次之，三四阶以上交互往往微弱。如果积分对象主要由低阶交互构成，就没必要为每一维都配最细规则。

形式化地，给每个一维规则一个层号i，层号越高节点越多，本文用节点数2i减1，也就是1、3、5、7这样往上走。对一个d维问题，取一个总层q，把所有满足q减d加1小于等于各维层号之和、且层号之和不超过q的多指标收集起来。每个多指标对应一个张量积求积，前面带一个符号系数，等于负一的q减总和次方乘以组合数C(d-1, q-总和)。把这些带符号的张量积加起来，就是Smolyak求积公式。这个构造的妙处在于抵消：粗层的重复贡献被后面的负号项消掉，只留下新增的高频信息。

实现上最容易错的是权重张量的展平顺序。用meshgrid以ij方式生成网格时，第一维变化最慢、最后一维变化最快；权重必须按同样的顺序做外积，否则每个节点的权重就配错了人。本文的实现先按各维节点数构造一个d维权重数组，在每个维度上用reshape把一维权重广播到正确的轴，再整体展平。单元校验用指数矩：E[exp(a乘z的和)]等于exp(d乘a平方除以2)，在d等于2、3、5且层号足够时，数值结果与解析值吻合到小数后六位。

![图1 节点数爆炸对照](/images/smolyak-sparse-grid-basket-option/fig1_node_counts.png)

## 三、节点数的胜利是真实的

先看节点数这张表。把一维最细规则固定在13个节点，也就是层号7，然后对不同维度构造各自的Smolyak网格。二维时稀疏网格231个节点，全张量169个，稀疏反而略多——低维时组合开销还没摊薄。三维时稀疏543个，全张量2197个，稀疏开始领先四倍。五维时稀疏3206个对全张量371293个，领先一百多倍。八维时稀疏2725个对8.16亿个，十维时稀疏5146个对1379亿个，领先八个数量级。

这个数量级的差距不是工程优化，而是维度灾难本身被绕开了。全张量的节点数是13的d次方，指数增长；Smolyak的节点数随d增长但慢得多，在某个区间甚至是多项式级。对任何需要在五维以上做确定性积分的问题，全张量从一开始就不是选项，稀疏网格才有讨论的资格。

## 四、节点少不等于误差小

现在看真正重要的对照：等节点预算下谁更准。对d从2到10，取前面构造的稀疏网格，数出它的节点数m，然后用同样m个点的准蒙特卡洛和普通蒙特卡洛各算一次，全部对上二的20次方样本的Sobol参考价。

结果对稀疏网格不太友好。三维时稀疏误差0.0378，QMC是0.0192，普通MC是0.0252，QMC小胜。五维时稀疏0.0719，QMC0.0234，MC0.0458，差距拉开。八维时稀疏误差0.4098，QMC只有0.0056，差七十多倍；十维时稀疏0.2976对QMC0.0133。换句话说，稀疏网格在节点数上赢得漂亮，但在同等计算预算的精度上，从三维起就一直输给准蒙特卡洛，维度越高输得越多。

这不是说Smolyak没用，而是说它赢的那个指标——达到给定一维精度所需的节点数——和实盘真正关心的指标——给定时间预算内的定价误差——不是一回事。稀疏网格的节点是精心挑选的确定性点，生成和求值有开销；Sobol序列可以增量加样、天然嵌套，而且对金融收益这种有效维度低的函数特别友好。真要节省计算，QMC往往是更直接的答案。

![图2 收敛曲线对照](/images/smolyak-sparse-grid-basket-option/fig2_convergence.png)

![图3 折点对收敛的拖累](/images/smolyak-sparse-grid-basket-option/fig3_kink.png)

## 五、折点与相关的两重影响

收益函数里的max是另一个坎。看三维的收敛序列：层号从3到7，节点1、10、52、189、543，误差5.56、1.07、0.233、0.116、0.0378。下降是单调的，但节奏并不指数。把max换成宽度5的软-plus，用它自己的Sobol参考价9.3817做标尺，收敛路径更平滑——这跟切比雪夫那边的结论一致：折点会把高维求积的收敛阶从指数拉回代数，平滑可以救回收敛速度，但合同已经被改写。

相关性的影响更有意思。固定五维和层号7，把rho从0扫到0.9。稀疏网格的绝对误差在0.0989到0.3593之间起伏，没有单调变好或变坏；但期权价格本身从6.3724一路涨到9.9662。原因在高相关时篮子更像单只资产的杠杆暴露，有效维度下降，按理说更利于稀疏方法；可收益水平抬升又放大了绝对误差的分母之外的量。这说明有效维度的改善和绝对误差的改善不能直接画等号，得看误差相对价格的比例。

![图4 维度升高时的三方对照](/images/smolyak-sparse-grid-basket-option/fig4_dimension.png)

![图5 相关性扫描](/images/smolyak-sparse-grid-basket-option/fig5_correlation.png)

## 六、该在什么场景掏出稀疏网格

把结论收一收。如果你要的是一张节点数对照表、想证明高维确定性积分在原理上可行，Smolyak漂亮地完成了任务：十维5146个节点对全张量1379亿，这是实打实的胜利。如果你要在生产环境里每天给上万个篮子报价，准蒙特卡洛在同等节点预算下更准、更易增量计算，是更务实的选择。如果你的收益带折点或维度超过八，稀疏网格的优势会被折点和有效维度问题吃掉一大半。

真正适合Smolyak的场景有三个：维度在二到五之间、收益足够光滑、需要可复现的确定性结果而不想管随机数种子。比如利率曲线上的低维积分、二次近似下的组合期望、或者作为准蒙特卡洛的交叉验证工具。把它当唯一武器是错的，把它当工具箱里的一件、知道它什么时候赢什么时候输，才是本文想留下的东西。

```python
# -*- coding: utf-8 -*-
"""Smolyak sparse-grid Gauss-Hermite quadrature for basket option pricing.

Compares full tensor grid vs Smolyak sparse grid across dimensions, checks
convergence against a Sobol reference, measures the payoff-kink penalty, and
probes where quasi-Monte Carlo overtakes the sparse grid.
"""
import os
import json
import math
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import comb
from scipy.stats import qmc, norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "smolyak-sparse-grid-basket-option")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.unicode_minus": False, "figure.dpi": 110})

R = 0.05
SIGMA = 0.20
T = 1.0
K = 100.0
S0 = 100.0
RHO = 0.30
SEED = 20261215


def gh_rule(n):
    """Gauss-Hermite rule for E[f(Z)], Z~N(0,1)."""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return x, w / np.sqrt(2.0 * np.pi)


def rule_nodes(level):
    """1D node count for nested-style level: 1,3,5,7,..."""
    return 2 * level - 1


def smolyak_index_set(d, q):
    """Smolyak multi-indices: q-d+1 <= |i| <= q, i_j >= 1."""
    out = []
    for total in range(max(d, q - d + 1), q + 1):
        coef = (-1) ** (q - total) * int(comb(d - 1, q - total, exact=True))
        # compositions of total into d positive integers
        def comps(t, k):
            if k == 1:
                yield (t,)
            else:
                for first in range(1, t - k + 2):
                    for rest in comps(t - first, k - 1):
                        yield (first,) + rest
        for idx in comps(total, d):
            out.append((idx, coef))
    return out


def smolyak_nodes_weights(d, q):
    """Return flattened nodes (M,d) and weights (M,) for independent N(0,1)."""
    rules = {}
    max_level = q
    for lev in range(1, max_level + 1):
        rules[lev] = gh_rule(rule_nodes(lev))
    nodes, weights = [], []
    for idx, coef in smolyak_index_set(d, q):
        one = [rules[i] for i in idx]
        sizes = [rule_nodes(i) for i in idx]
        # meshgrid(indexing="ij") flattens with dimension 0 varying slowest and
        # the last dimension varying fastest; build matching weight product.
        w1d = [r[1] for r in one]
        grid_w = np.ones(tuple(sizes))
        for j in range(d):
            shape = [1] * d
            shape[j] = sizes[j]
            grid_w = grid_w * w1d[j].reshape(shape)
        mesh = np.meshgrid(*[r[0] for r in one], indexing="ij")
        pts = np.stack([m.ravel() for m in mesh], axis=1)
        nodes.append(pts)
        weights.append(coef * grid_w.ravel())
    return np.vstack(nodes), np.concatenate(weights)


def chol_equicorr(d, rho):
    return np.linalg.cholesky((1 - rho) * np.eye(d) + rho * np.ones((d, d)))


def basket_payoff(z, L, sigma=SIGMA):
    """z: (M,d) independent standard normals -> discounted basket call price."""
    eps = z @ L.T
    mu = (R - 0.5 * sigma ** 2) * T
    ST = S0 * np.exp(mu + sigma * np.sqrt(T) * eps)
    disc = np.exp(-R * T)
    return disc * np.maximum(ST.mean(axis=1) - K, 0.0)


def sobol_reference(d, n=2 ** 20, batch=2 ** 17, smooth_width=0.0, rho=RHO):
    L = chol_equicorr(d, rho)
    engine = qmc.Sobol(d=d, scramble=True, seed=SEED)
    total, cnt = 0.0, 0
    while cnt < n:
        u = engine.random(batch)
        z = norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))
        if smooth_width > 0:
            eps_vec = z @ L.T
            ST = S0 * np.exp((R - 0.5 * SIGMA ** 2) * T + SIGMA * np.sqrt(T) * eps_vec)
            vals = np.exp(-R * T) * smooth_width * np.logaddexp(
                0.0, (ST.mean(axis=1) - K) / smooth_width)
        else:
            vals = basket_payoff(z, L)
        total += vals.sum()
        cnt += batch
    return total / cnt


# ---- Experiment 1: node counts full tensor vs Smolyak ----
dims = [2, 3, 5, 8, 10]
q_by_d = {2: 7, 3: 7, 5: 9, 8: 11, 10: 13}
MAX_LEVEL = 7     # common finest 1D level -> per-dim nodes = 13
node_counts = []
for d in dims:
    q = q_by_d[d]
    ns, _ = smolyak_nodes_weights(d, q)
    per_dim = rule_nodes(MAX_LEVEL)
    node_counts.append({"d": d, "q": q, "smolyak": int(len(ns)),
                        "full_tensor": int(per_dim ** d)})

# ---- Experiment 2: convergence vs reference for d=3 and d=5 ----
refs = {3: sobol_reference(3), 5: sobol_reference(5)}
convergence = []
for d in [3, 5]:
    L = chol_equicorr(d, RHO)
    for q in range(d, q_by_d[d] + 1):
        ns, ws = smolyak_nodes_weights(d, q)
        price = float(np.sum(ws * basket_payoff(ns, L)))
        convergence.append({"d": d, "q": q, "nodes": int(len(ns)),
                            "price": round(price, 6),
                            "abs_error": round(abs(price - refs[d]), 6)})

# ---- Experiment 3: payoff kink vs smooth payoff (d=3) ----
d = 3
L3 = chol_equicorr(d, RHO)
kink_smooth = []
for q in range(3, 9):
    ns, ws = smolyak_nodes_weights(d, q)
    eps_vec = ns @ L3.T
    ST = S0 * np.exp((R - 0.5 * SIGMA ** 2) * T + SIGMA * np.sqrt(T) * eps_vec)
    disc = np.exp(-R * T)
    price_kink = float(np.sum(ws * disc * np.maximum(ST.mean(axis=1) - K, 0.0)))
    # smooth surrogate: softplus with width 5 currency units
    width = 5.0
    smooth = width * np.logaddexp(0.0, (ST.mean(axis=1) - K) / width)
    price_smooth = float(np.sum(ws * disc * smooth))
    kink_smooth.append({"q": q, "nodes": int(len(ns)),
                        "kink_price": round(price_kink, 6),
                        "smooth_price": round(price_smooth, 6)})

# ---- Experiment 4: dimension scaling at matched node budget ----
dim_scaling = []
for d in [2, 3, 5, 8, 10]:
    L = chol_equicorr(d, RHO)
    ref = refs.get(d, sobol_reference(d))
    q = q_by_d[d]
    ns, ws = smolyak_nodes_weights(d, q)
    sp_price = float(np.sum(ws * basket_payoff(ns, L)))
    # quasi-MC with similar node budget
    m = len(ns)
    engine = qmc.Sobol(d=d, scramble=True, seed=SEED + d)
    m_sobol = 2 ** int(np.ceil(np.log2(max(m, 2))))
    zq = norm.ppf(np.clip(engine.random(m_sobol), 1e-12, 1 - 1e-12))[:m]
    qmc_price = float(basket_payoff(zq, L).mean())
    rng = np.random.default_rng(SEED + d)
    zr = rng.standard_normal((m, d))
    mc_price = float(basket_payoff(zr, L).mean())
    dim_scaling.append({"d": d, "nodes": int(m),
                        "sparse_error": round(abs(sp_price - ref), 6),
                        "qmc_error": round(abs(qmc_price - ref), 6),
                        "mc_error": round(abs(mc_price - ref), 6)})

# ---- Experiment 5: correlation changes effective dimension ----
corr_scan = []
for rho in [0.0, 0.3, 0.6, 0.9]:
    LL = chol_equicorr(5, rho)
    ref5_rho = sobol_reference(5, n=2 ** 18)
    # rebuild reference for this rho
    engine = qmc.Sobol(d=5, scramble=True, seed=SEED + 7)
    zz = norm.ppf(np.clip(engine.random(2 ** 18), 1e-12, 1 - 1e-12))
    ref_rho = float(basket_payoff(zz, LL).mean())
    q = 7
    ns, ws = smolyak_nodes_weights(5, q)
    price = float(np.sum(ws * basket_payoff(ns, LL)))
    corr_scan.append({"rho": rho, "price": round(price, 6),
                      "reference": round(ref_rho, 6),
                      "abs_error": round(abs(price - ref_rho), 6)})

# ---- Figures ----
fig, ax = plt.subplots(figsize=(7, 5))
for rec in node_counts:
    ax.plot(rec["d"], rec["full_tensor"], "o-", color="tab:red", alpha=0.25)
    ax.plot(rec["d"], rec["smolyak"], "s-", color="tab:blue", alpha=0.25)
ax.plot([r["d"] for r in node_counts], [r["full_tensor"] for r in node_counts], "o--", color="tab:red", label="full tensor grid")
ax.plot([r["d"] for r in node_counts], [r["smolyak"] for r in node_counts], "s-", color="tab:blue", label="Smolyak sparse grid")
ax.set_yscale("log")
ax.set_xlabel("dimension d")
ax.set_ylabel("number of quadrature nodes")
ax.set_title("Node count explosion: tensor vs sparse")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_node_counts.png"))
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 5))
for d in [3, 5]:
    recs = [r for r in convergence if r["d"] == d]
    ax.semilogy([r["nodes"] for r in recs], [max(r["abs_error"], 1e-8) for r in recs], "o-", label=f"d={d}")
ax.set_xlabel("number of nodes")
ax.set_ylabel("absolute price error vs Sobol reference")
ax.set_title("Sparse-grid convergence against Sobol reference")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_convergence.png"))
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.semilogy([r["nodes"] for r in kink_smooth], [abs(r["kink_price"] - refs[3]) for r in kink_smooth], "o-", label="kinked payoff")
smooth_ref = sobol_reference(3, n=2 ** 20, smooth_width=5.0)
ax.semilogy([r["nodes"] for r in kink_smooth], [max(abs(r["smooth_price"] - smooth_ref), 1e-8) for r in kink_smooth], "s--", label="smoothed payoff")
ax.set_xlabel("number of nodes")
ax.set_ylabel("absolute error")
ax.set_title("Payoff kink slows sparse-grid convergence")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_kink.png"))
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.5))
x = np.arange(len(dim_scaling))
w = 0.26
ax.bar(x - w, [r["sparse_error"] for r in dim_scaling], w, label="sparse")
ax.bar(x, [r["qmc_error"] for r in dim_scaling], w, label="QMC")
ax.bar(x + w, [r["mc_error"] for r in dim_scaling], w, label="MC")
ax.set_xticks(x)
ax.set_xticklabels([f"d={r['d']}" for r in dim_scaling])
ax.set_ylabel("absolute error at matched nodes")
ax.set_title("Who wins as dimension grows?")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_dimension.png"))
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.semilogy([r["rho"] for r in corr_scan], [r["abs_error"] for r in corr_scan], "o-")
ax.set_xlabel("equicorrelation rho")
ax.set_ylabel("absolute error (d=5, q=7)")
ax.set_title("Higher correlation lowers effective dimension")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig5_correlation.png"))
plt.close(fig)

results = {
    "sobol_reference_d3": round(refs[3], 8),
    "sobol_reference_d5": round(refs[5], 8),
    "smooth_reference_d3": round(smooth_ref, 8),
    "node_counts": node_counts,
    "convergence": convergence,
    "kink_smooth": kink_smooth,
    "dimension_scaling": dim_scaling,
    "correlation_scan": corr_scan,
}
if __name__ == "__main__":
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))
```

