---
title: "矩阵树定理与生成树组合：把相关图拉普拉斯的余子式当成权重，为什么它天然分散、又在相关结构错位时不如最小方差"
description: "把资产相关矩阵当成一张加权图，用基尔霍夫矩阵树定理可以不用任何枚举就数出生成树、并算出每条边出现在随机生成树里的概率。把这些概率在节点上加总，就得到一种只依赖相关拓扑、不需要估计期望收益的组合权重。实测十二资产三板块加一个枢纽的结构里，所有主余子式的对数行列式最大只差 1.1e-14、边概率之和精确等于 N-1=11，验证了定理实现无误；枢纽资产拿到 0.150 的最大权重、有效持仓数 11.33 略低于等权的 12。样本外年化波动上，生成树权重 12.54% 介于等权 12.40% 与最小方差 11.93% 之间，相关结构用错时恶化到 12.79%，相对最小方差的劣势从 1.05 倍扩大到 1.07 倍。附完整代码与五张实测图。"
publishDate: '2026-12-16T15:35:00Z'
tags:
  - 量化
  - 投资组合
  - 图论
  - 矩阵树定理
  - 风险分散
language: zh
difficulty: advanced
image: /images/matrix-tree-portfolio/fig1_correlation_graph.png
---

组合构建里最省力的一条路是等权，最省力的一条"聪明"路是最小方差。前者完全无视相关结构，后者把整张协方差矩阵都吃进去。有没有中间地带——只用资产之间的相关拓扑、不碰期望收益、也不需要对协方差求逆？答案藏在图论的一个经典结果里：基尔霍夫矩阵树定理。它把"一张图有多少棵生成树"这种看起来要枚举的问题，变成一次行列式计算；顺带还能给出每条边出现在随机生成树中的概率。把这些概率在节点上加总，就得到一种朴素的"树中心度权重"。

## 从相关矩阵到加权图

第一步是把相关矩阵变成一张图。取十二只资产、分成三个板块各四只，板块内相关系数设为 0.60，板块间 0.10，再让第 0 号资产充当枢纽，与其余每只资产的相关都抬到 0.45。波动率按板块分别是 1.0%、1.3%、1.8% 的日频量级。有了相关矩阵 C，定义加权邻接矩阵 A 的元素为相关系数的平方，对角线置零，平方的目的是压掉弱相关的干扰。图拉普拉斯则定义为 L = D − A，其中 D 是对角线为节点加权度的对角阵。

![相关矩阵与由它派生的加权邻接图](/images/matrix-tree-portfolio/fig1_correlation_graph.png)

这里有个容易被忽略的细节：为什么用平方而不是直接用相关？因为相关矩阵里即使板块间只有 0.10，也仍然是一条边；平方把它压到 0.01，让生成树几乎只沿着板块内部的强边生长。这种"软阈值"是构造中少数几个需要拍脑袋的地方，换成一次函数或更陡的幂次，权重分布会明显不同。

## 矩阵树定理与它的一个恒等式

基尔霍夫定理说，拉普拉斯矩阵 L 任意一个主余子式——划掉同一行同一列后的行列式——都等于这张图的生成树总数（带权情形是生成树权重的和）。这意味着十二个主余子式应当完全相等。实测把每个余子式取对数行列式，最大值与最小值之差只有 1.1e-14，是浮点噪声量级，说明实现没有写错。更有用的是它的一个推论：一条边 (i, j) 出现在均匀生成树里的概率，等于 A_ij 乘以两个节点之间的有效电阻 R_ij，而有效电阻可以从拉普拉斯的伪逆读出，R_ij = L⁺_ii + L⁺_jj − 2 L⁺_ij。

![矩阵树定理与边概率恒等式的双重验证](/images/matrix-tree-portfolio/fig2_matrix_tree_check.png)

把所有这些边概率加起来，结果恰好等于 N−1，也就是任何一棵生成树必然有的边数。实测这个和是 11.000000，与十二个节点应有的 11 条边严丝合缝。这两个恒等式——余子式全等、边概率求和等于 N−1——是这类实现最好的自检，比盯着权重图看是否"合理"可靠得多。

## 由边概率定义组合权重

每棵树有 N−1 条边，把每条边的概率摊到它的两个端点，节点 i 的期望度就是所有 incident 边概率之和；再除以总和 2(N−1) 归一化，就得到一组和为 1 的组合权重。直觉上，一个节点如果处在很多高概率生成树的通路上，它就被赋予更高的权重。有效电阻在这里扮演关键角色：两个节点之间的替代路径越多，电阻越低，那条边对生成树越不重要。这解释了为什么枢纽资产权重最高——它连接所有板块，是网络里的交通要道。

![等权、最小方差与生成树三种权重对比](/images/matrix-tree-portfolio/fig3_weights_compare.png)

实测枢纽资产拿到 0.150 的权重，而等权只有 0.083，最小方差给它的权重是 0.095。有效持仓数——定义为 1 除以权重平方和——等权是满额的 12，最小方差 11.87，生成树 11.33。也就是说生成树权重比最小方差更集中一点，枢纽被系统性超配。这一点很重要，因为后面样本外表现的差异正是从这里来的。

## 样本外风险：正确图与错位图

真正要回答的问题是这套权重能不能降风险。用真实相关结构生成两年共 504 个交易日的样本外收益，比较四种组合的年化波动。等权是 12.40%，最小方差最低、为 11.93%，用正确相关图算出的生成树权重是 12.54%，略高于等权。换句话说，在这个设定下生成树权重并没有带来分散红利，反而因为超配枢纽而轻微抬高了波动。

![两年样本外四种组合的累计对数收益](/images/matrix-tree-portfolio/fig4_oos_pnl.png)

为了检验它对相关结构的敏感度，再做一次"错位图"实验：假设你手上只有过时的相关估计——枢纽被错当成第 8 号资产（恰恰是波动最高的那只），板块成员也调错了一个。用这张错图算出的生成树权重，样本外年化波动恶化到 12.79%。相对最小方差的波动劣势从正确图的 1.05 倍扩大到 1.07 倍。这个差距不大，但方向是干净的：相关拓扑一旦识别错，生成树权重的分散逻辑就跟着失效，而且错得越离谱、超配的越是高波动资产，代价越明显。

## 板块相关性扫描与适用边界

沿着板块内相关系数从 0.10 扫到 0.85，看两条曲线的相对位置。生成树权重的有效持仓数几乎不动，因为它只关心拓扑；最小方差的有效持仓数则随相关性上升而缓慢下降，在高相关区会把权重集中到少数低波动资产上。两者波动之比在扫描区间里始终大于 1，说明在这个枢纽加板块的结构下，生成树组合没有哪个相关性档位能赢最小方差。

![板块内相关扫描下的有效持仓数与风险比](/images/matrix-tree-portfolio/fig5_rho_sweep.png)

这不是说矩阵树定理对组合管理没用。它的价值有两处：第一，它给出了一种完全不需要估计期望收益、也不需要对协方差矩阵求逆的权重构造法，在高维、样本短、协方差估计本身病态的场景里，这种"只借拓扑"的思路反而稳；第二，边概率和有效电阻本身就是极好的网络诊断量，能告诉你哪些资产是风险传导的枢纽。但如果你追求的是最低的样本外波动，而且协方差估得准，最小方差仍然是那个绕不开的基准。

## 有效电阻为什么能当"重要性"指标

值得多说一句有效电阻的直觉，因为它是整套权重能否讲得通的关键。把每条边的电阻看成 1 除以权重，两个节点之间的有效电阻就是这张网络对它们之间的"通畅程度"：如果两点之间有大量高权重的平行路径，电流容易走，电阻就低；如果只靠一根独木桥连着，电阻就高。实测本例里板块内部的平均有效电阻是 1.31，跨板块是 2.45，差了将近一倍——高相关资产彼此贴得近，低相关资产之间隔得远，这和直觉一致。生成树权重奖励的正是那些"处在高概率通路交汇处"的节点：它的边概率是邻接权重与有效电阻的乘积，一项高不代表权重高，要两项配合。这也解释了为什么最小方差会把权重压向低波动资产，而生成树把权重压向网络枢纽——两者优化的根本不是同一个目标，前者盯方差，后者盯拓扑连通性。

## 计算复杂度上的取舍

从实现成本看，这套方法只做一次伪逆和若干次矩阵乘法，复杂度大约是 N 的三次方，与资产数的立方同阶；最小方差要解一个二次规划，带长仓约束时通常靠迭代，成本更高且对协方差的条件数敏感。当资产数上千、历史样本却只有几百天时，协方差矩阵秩亏、求逆不稳，生成树这种只借相关拓扑的做法反而能给出一组确定的权重。代价是它丢掉了波动率信息——本例三种板块波动率不同，但生成树权重只看相关平方，对波动率差异几乎无感，这正是它样本外波动略高于最小方差的原因之一。理解这个取舍，比记住任何一个具体数字更重要。

## 结语

把相关矩阵当成图，用矩阵树定理数生成树，是一个把抽象图论落到组合权重上的漂亮练习。它的实现有两个近乎零成本的校验——主余子式全等、边概率求和等于 N−1——值得写进任何类似实现。但这次实验也诚实地给出了它的边界：在带枢纽的板块结构里，生成树权重因为超配网络中心而略微跑输等权，更明显地跑输最小方差，相关结构用错时还会进一步恶化。方法优雅不等于绩效优越，这中间的落差本身就值得记下来。

```python
# -*- coding: utf-8 -*-
"""Matrix-tree theorem portfolio: spanning-tree degree weights from a correlation graph.

All randomness is seeded so that an exec replay reproduces results.json byte-for-byte.
"""
import json
import os

import numpy as np
from scipy.linalg import pinv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "public", "images", "matrix-tree-portfolio")
os.makedirs(IMG, exist_ok=True)

SEED = 20261216
N = 12                      # 12 assets, 3 sectors x 4 names
NPER = 4
RHO_IN = 0.60
RHO_OUT = 0.10
RHO_HUB = 0.45
VOL = np.array([0.010] * 4 + [0.013] * 4 + [0.018] * 4)
N_OOS = 504                 # 2 years of daily out-of-sample returns


def sector_corr(hub=0):
    """Block correlation with one hub asset linked to everyone; hub index sets the graph."""
    C = np.full((N, N), RHO_OUT)
    np.fill_diagonal(C, 1.0)
    for s in range(3):
        idx = np.arange(s * NPER, (s + 1) * NPER)
        for i in idx:
            for j in idx:
                if i != j:
                    C[i, j] = RHO_IN
    for j in range(N):
        if j != hub:
            C[hub, j] = C[j, hub] = RHO_HUB
    return C


def graph_laplacian(C):
    """Weighted adjacency A_ij=|corr|^2 (fully connected), then Laplacian L=D-A."""
    A = np.abs(C) ** 2
    np.fill_diagonal(A, 0.0)
    deg = A.sum(axis=1)
    L = np.diag(deg) - A
    return A, L


def spanning_tree_weights(C):
    """Return edge inclusion probabilities and node degree weights.

    Kirchhoff: prob edge (i,j) in a uniformly weighted spanning tree = A_ij * R_ij,
    where R_ij = L+_ii + L+_jj - 2 L+_ij is the effective resistance. Sum of all
    edge probabilities equals N-1 (a tree has N-1 edges).
    """
    A, L = graph_laplacian(C)
    Lp = pinv(L)
    d = np.diag(Lp)
    R = d[:, None] + d[None, :] - 2.0 * Lp
    P = A * R
    P = 0.5 * (P + P.T)
    node_deg = P.sum(axis=1)
    w = node_deg / node_deg.sum()
    return A, L, Lp, R, P, w


def minvar_long_only(Sigma, iters=4000, step=0.05):
    """Long-only minimum-variance weights by projected gradient descent (deterministic)."""
    n = Sigma.shape[0]
    w = np.ones(n) / n
    for _ in range(iters):
        g = 2.0 * Sigma @ w
        w = w - step * g
        # Euclidean projection onto the simplex
        u = np.sort(w)[::-1]
        css = np.cumsum(u) - 1.0
        k = np.arange(1, n + 1)
        rho = np.max(np.where(u > css / k, k - 1, 0))
        theta = css[rho] / (rho + 1.0)
        w = np.maximum(w - theta, 0.0)
    return w / w.sum()


def sim_returns(C, vol, n, rng):
    D = np.diag(vol)
    Sigma = D @ C @ D
    # eigen-clipped factor keeps sampling valid even for near-singular sweep cases
    evals, evecs = np.linalg.eigh(Sigma)
    evals = np.clip(evals, 1e-10, None)
    Lc = evecs @ np.diag(np.sqrt(evals))
    return rng.standard_normal((n, N)) @ Lc.T, Sigma


def main():
    res = {}
    rng = np.random.default_rng(SEED)

    C_true = sector_corr()
    D = np.diag(VOL)
    Sigma_true = D @ C_true @ D

    # --- Experiment 1: matrix-tree theorem verification ---
    A, L, Lp, R, P, w_tree = spanning_tree_weights(C_true)
    logcof = []
    for i in range(N):
        idx = [j for j in range(N) if j != i]
        sign, ld = np.linalg.slogdet(L[np.ix_(idx, idx)])
        logcof.append(ld)
    logcof = np.array(logcof)
    edge_sum = P[np.triu_indices(N, 1)].sum()
    res["mt_logdet_cofactor_spread"] = float(logcof.max() - logcof.min())
    res["mt_log10_spanning_trees"] = float(logcof.mean() / np.log(10.0))
    res["mt_edge_prob_sum"] = float(edge_sum)
    res["mt_tree_edge_count"] = float(N - 1)

    # --- Experiment 2: weight comparison (correct graph) ---
    w_eq = np.ones(N) / N
    w_mv = minvar_long_only(Sigma_true)
    res["ess_equal"] = float(1.0 / np.sum(w_eq ** 2))
    res["ess_minvar"] = float(1.0 / np.sum(w_mv ** 2))
    res["ess_tree"] = float(1.0 / np.sum(w_tree ** 2))
    res["tree_w_max"] = float(w_tree.max())
    res["minvar_w_max"] = float(w_mv.max())

    # --- Experiment 3: out-of-sample risk, correct vs mis-specified graph ---
    Rets, _ = sim_returns(C_true, VOL, N_OOS, rng)
    ann = np.sqrt(252.0)
    ret_eq = Rets @ w_eq
    ret_mv = Rets @ w_mv

    # A stale graph: hub moved to asset 8 (the highest-vol name) with an older
    # sector partition (swap two members across sectors). Topology mis-specified.
    C_wrong = sector_corr(hub=8)
    C_wrong[1, 8] = C_wrong[8, 1] = RHO_IN
    C_wrong[1, 4] = C_wrong[4, 1] = RHO_OUT
    _, _, _, _, _, w_tree_wrong = spanning_tree_weights(C_wrong)
    ret_tw = Rets @ w_tree
    ret_tw_wrong = Rets @ w_tree_wrong

    vol_eq = float(ret_eq.std() * ann)
    vol_mv = float(ret_mv.std() * ann)
    vol_tw = float(ret_tw.std() * ann)
    vol_tw_wrong = float(ret_tw_wrong.std() * ann)
    res["oos_vol_equal"] = vol_eq
    res["oos_vol_minvar"] = vol_mv
    res["oos_vol_tree_correct"] = vol_tw
    res["oos_vol_tree_wrong"] = vol_tw_wrong
    res["tree_over_minvar_correct"] = vol_tw / vol_mv
    res["tree_over_minvar_wrong"] = vol_tw_wrong / vol_mv

    cum_eq = np.cumsum(ret_eq)
    cum_mv = np.cumsum(ret_mv)
    cum_tw = np.cumsum(ret_tw)
    cum_tw_wrong = np.cumsum(ret_tw_wrong)
    res["oos_cum_tree_correct"] = float(cum_tw[-1])
    res["oos_cum_tree_wrong"] = float(cum_tw_wrong[-1])

    # --- Experiment 4: effective-resistance spread by sector ---
    sect = np.arange(N) // NPER
    r_in, r_out = [], []
    for i in range(N):
        for j in range(i + 1, N):
            (r_in if sect[i] == sect[j] else r_out).append(R[i, j])
    res["resistance_within_sector"] = float(np.mean(r_in))
    res["resistance_cross_sector"] = float(np.mean(r_out))

    # ---------- Figures ----------
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

    # fig1: correlation matrix and weighted graph adjacency
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    im0 = ax[0].imshow(C_true, cmap="coolwarm", vmin=-1, vmax=1)
    ax[0].set_title("True sector correlation matrix")
    fig.colorbar(im0, ax=ax[0], fraction=0.046)
    im1 = ax[1].imshow(A, cmap="viridis")
    ax[1].set_title("Weighted adjacency A_ij = |corr|^2")
    fig.colorbar(im1, ax=ax[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig1_correlation_graph.png"), dpi=130)
    plt.close(fig)

    # fig2: matrix-tree theorem verification
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    ax[0].plot(range(N), logcof, "o-", color="#2980b9")
    ax[0].axhline(logcof.mean(), color="grey", ls="--")
    ax[0].set_title("log-det of principal cofactors (all equal)")
    ax[0].set_xlabel("deleted row/column index")
    ax[0].set_ylabel("log determinant")
    ax[1].bar(["edge prob sum", "tree edges N-1"], [edge_sum, N - 1], color=["#27ae60", "#8e44ad"])
    ax[1].set_title("Kirchhoff edge-probability identity")
    ax[1].set_ylabel("count")
    for i, v in enumerate([edge_sum, N - 1]):
        ax[1].text(i, v, "%.6f" % v, ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig2_matrix_tree_check.png"), dpi=130)
    plt.close(fig)

    # fig3: three weight vectors
    fig, ax = plt.subplots(figsize=(10, 4.3))
    x = np.arange(N)
    ax.bar(x - 0.27, w_eq, width=0.26, label="equal weight", color="#7f8c8d")
    ax.bar(x, w_mv, width=0.26, label="min variance", color="#c0392b")
    ax.bar(x + 0.27, w_tree, width=0.26, label="spanning tree", color="#2980b9")
    ax.axhline(1.0 / N, color="black", ls=":", lw=1)
    ax.set_title("Portfolio weights (correct correlation graph)")
    ax.set_xlabel("asset index (sectors: 0-3, 4-7, 8-11)")
    ax.set_ylabel("weight")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig3_weights_compare.png"), dpi=130)
    plt.close(fig)

    # fig4: out-of-sample cumulative PnL
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    t = np.arange(N_OOS)
    ax.plot(t, cum_eq, label="equal vol=%.3f" % vol_eq, color="#7f8c8d")
    ax.plot(t, cum_mv, label="minvar vol=%.3f" % vol_mv, color="#c0392b")
    ax.plot(t, cum_tw, label="tree(correct) vol=%.3f" % vol_tw, color="#2980b9")
    ax.plot(t, cum_tw_wrong, label="tree(wrong graph) vol=%.3f" % vol_tw_wrong, color="#f39c12", ls="--")
    ax.set_title("Out-of-sample cumulative log PnL (2 years)")
    ax.set_xlabel("trading day")
    ax.set_ylabel("cumulative log return")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig4_oos_pnl.png"), dpi=130)
    plt.close(fig)

    # fig5: rho_in sweep -> ESS and risk ratio
    grid = np.linspace(0.10, 0.85, 16)
    ess_tree_curve, ess_mv_curve, ratio_curve = [], [], []
    for ri in grid:
        Ct = sector_corr(hub=0)
        np.fill_diagonal(Ct, 1.0)
        for s in range(3):
            idx = np.arange(s * NPER, (s + 1) * NPER)
            for i in idx:
                for j in idx:
                    if i != j:
                        Ct[i, j] = ri
        St = D @ Ct @ D
        # shrink correlation to keep SPD across the whole rho_in sweep
        Ct_spd = 0.98 * Ct + 0.02 * np.eye(N)
        St_spd = D @ Ct_spd @ D
        _, _, _, _, _, wt = spanning_tree_weights(Ct)
        mvt = minvar_long_only(St_spd, iters=1500)
        ess_tree_curve.append(1.0 / np.sum(wt ** 2))
        ess_mv_curve.append(1.0 / np.sum(mvt ** 2))
        Rt, _ = sim_returns(Ct_spd, VOL, N_OOS, rng)
        vt = Rt @ wt
        vm = Rt @ mvt
        ratio_curve.append(float(vt.std() / vm.std()))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    ax[0].plot(grid, ess_tree_curve, "o-", color="#2980b9", label="spanning tree")
    ax[0].plot(grid, ess_mv_curve, "s-", color="#c0392b", label="min variance")
    ax[0].set_title("Effective number of names vs sector correlation")
    ax[0].set_xlabel("rho_in")
    ax[0].set_ylabel("ESS = 1/sum(w^2)")
    ax[0].legend(fontsize=8)
    ax[1].plot(grid, ratio_curve, "d-", color="#8e44ad")
    ax[1].axhline(1.0, color="grey", ls="--")
    ax[1].set_title("Tree OOS vol / MinVar OOS vol")
    ax[1].set_xlabel("rho_in")
    ax[1].set_ylabel("vol ratio")
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fig5_rho_sweep.png"), dpi=130)
    plt.close(fig)

    with open(os.path.join(IMG, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(res, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
```

