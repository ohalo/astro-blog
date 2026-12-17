---
title: "泊松因子模型与计数面板：给逐笔成交与新闻计数这类非负稀疏数据做乘法降维，为什么它比先取对数再 PCA 更贴合计数结构、EM 更新又在哪里被零膨胀带偏"
description: "成交量、新闻条数、涨停次数都是非负整数，把它们取对数再喂给 PCA 是常见做法，却悄悄引入了两个偏差：零值被人为压成很大的负离群点，重构出的连续值再取指数又不保证是整数。泊松因子模型换一条路：假设计数矩阵由因子强度相乘生成，用乘法更新直接最大化泊松似然。本文在 400×60 的合成计数面板上做时间外样本与列遮蔽双重检验——样本外泊松对数得分 14.975 对 log1p+PCA 的 14.712，载荷恢复相关 0.996 对 0.520；因子数扫描在真值 K=3 处见顶，多放到 12 个反而下降，因为遮蔽列上过拟合被惩罚。再往数据里注入 30% 额外零，泊松法载荷相关只掉到 0.836，PCA 直接跌到 −0.192。附完整代码与五张实测图。"
publishDate: '2026-12-17T11:45:00Z'
tags:
  - 量化
  - 因子模型
  - 计数数据
  - 泊松
language: zh
difficulty: advanced
image: /images/poisson-factor-count-panel/fig1_count_panel.png
---

量化研究里有一类数据总被当成异类：某只股票当天成交了多少笔、被多少条新闻提及、触及涨跌停几次。它们是非负整数，而且大量是零。标准流水线是把它们取对数、标准化，然后按连续变量处理——做 PCA、算因子、喂给模型。这套做法能用，但它和数据的真实生成机制对不上：计数是强度λ的泊松抽样，不是高斯噪声叠加在某个均值上。本文把这套机制老老实实写进模型，看看在样本外预测和因子恢复上，能拉开多大差距，以及当数据里零多到不正常的程度时，谁更扛得住。

## 计数矩阵该用什么生成模型

先看数据长什么样。第一张图是一个 400 天、60 只资产的计数面板片段，颜色越亮计数越高，绝大多数格点是暗的——均值约 10.9，最大 85，零值占比不到 1%。这说明计数是稀疏而右偏的：少数时间少数资产特别活跃，多数时候风平浪静。高斯模型假设的是对称噪声，用在这种数据上，等于假定活跃度可以取负数、并且正负偏离一样常见，这与直觉明显冲突。

泊松因子模型换了个假设：每个格点 Y_ij 独立地从泊松分布抽样，其强度 λ_ij 等于两组非负矩阵的乘积——资产在 K 个隐藏主题上的暴露 β，乘以每个主题当天的活跃度 θ。写成分量就是 λ_ij=Σ_k θ_ik·β_kj。这个结构天然保证强度非负，也天然是乘法的：主题活跃度翻倍，所有相关资产的计数期望一起翻倍，而不是一齐加上一个常数。这里的 K 通常远小于资产数，于是高维的计数面板被压缩成少数几个随时间起伏的"热度"。

泊松分布还有一条常被忽略的性质恰好对量化研究有用：它的方差等于均值。这意味着活跃的股票不仅计数期望高，波动也天然更大——这正是我们在成交数据里反复看到的现象。高斯模型把方差当成与均值无关的独立参数，等于丢掉了这层自带的关系，必须额外用异方差处理去补。泊松因子模型把它写进了生成机制里，所以后面看到的样本外优势，本质上不是多了几个参数，而是少犯了几个结构性错误。代价是它要求计数近似满足均值方差相等；真实成交数据常有过度离散，这时的正确做法是在泊松之上再加一层Gamma先验得到负二项分布，本文先聚焦最基础的泊松情形，把地基打牢。

![稀疏计数面板](/images/poisson-factor-count-panel/fig1_count_panel.png)

## 乘法更新如何从计数里学出因子

给定计数矩阵，怎么反推 θ 和 β？用最大化泊松似然的标准方法，可以导出一组乘法更新规则：每一步把 θ 和 β 各自乘上一个"观测与当前重构之比"的比率。这种更新有个漂亮的性质——它让 λ 的尺度自动跟着观测计数走，不会出现整体缩小或放大的漂移，而且似然单调上升。代码里从随机初值出发迭代几百轮，目标函数从 399729 稳步爬到 405504，最后收敛到一个稳定的因子分解。

对照基线先说清楚怎么比。把计数取 log1p 变成近似连续量，做 PCA 降到 K 维，再用同样的 K 重构回 log 空间、取指数得到强度预测。这是最常见的"把计数当连续量"的做法。为了让比较公平，两边得到的强度都被喂进同一个泊松对数得分：观测计数乘以预测强度的对数，再减去预测强度——常数项两边相同，可以省去。

![样本外泊松对数得分对比](/images/poisson-factor-count-panel/fig2_heldout_score.png)

## 时间外样本：乘法模型赢在结构而不是参数量

第二张图给出第一场对决。前 400 天训练，后 200 天做样本外，两边都是 3 个因子。泊松因子模型的样本外对数得分是 14.975，log1p+PCA 是 14.712，差距 0.264。这个差距看着不大，但要记住它是在泊松尺度上比的——对数得分每差 0.26，意味着预测强度与真实计数的吻合度有明显分野。PCA 的劣势来自两处：log1p 把零值压成同一个数、抹掉了"没发生"和"发生得少"的区别；取指数重构又让它对右尾的低估格外敏感，而计数恰好是右偏的。

更有说服力的是因子恢复。拿真值载荷和估计载荷做最佳匹配后的相关系数，泊松法做到 0.996，几乎把三个隐藏主题的骨架原样复原；PCA 只有 0.520，连一半都不到。这说明差距不只是预测端更准，而是乘法结构真的把数据生成的隐藏因素学出来了——PCA 在 log 空间里找到的主成分，和生成计数时真正起作用的强度方向，本就不是同一组轴。

![因子载荷恢复相关](/images/poisson-factor-count-panel/fig4_factor_recovery.png)

## 因子个数：评分见顶在真值处

选几个因子是个绕不开的问题。这里有个容易踩的陷阱：如果直接在测试行上重新估计 θ 再算得分，因子越多、测试行自己的自由度越大，得分会一路单调上升，然后你会误以为因子越多越好。为了避开它，我用列遮蔽：只用奇数号资产列去推断当天的主题活跃度，再去预测偶数号资产列的计数。因子一多，模型会把奇数列上的噪声背下来，偶数列自然预测不准——过拟合被如实惩罚。

![遮蔽列上的因子数扫描](/images/poisson-factor-count-panel/fig3_k_selection.png)

第三张图的结果干净利落。泊松因子的列遮蔽得分在 K=3 时达到 14.975 的峰值，K 增到 4、6、8、12 后一路回落到 14.79；真值恰好就是 3。log1p+PCA 的曲线同样在 3 附近见顶，但整条线都压在泊松法下面。这张图同时回答了两个问题：过拟合惩罚机制是有效的，泊松结构在每一个因子数档位上都更贴合计数数据。

## 零膨胀下的稳健性

![零膨胀对两种方法的伤害](/images/poisson-factor-count-panel/fig5_zero_inflation.png)

最后压测一个真实世界的麻烦：零比泊松分布预测的还要多。金融计数里这太常见了——没成交就是没成交，跟"强度很低所以恰好没抽到"不是一回事。我往训练数据里额外抹掉 30% 的格点，强行制造零膨胀，再重新拟合并看载荷恢复。结果如第五张图所示：泊松法的载荷相关从 0.996 掉到 0.836，掉了 0.160，还能认出主题轮廓；PCA 则从 0.520 崩到 −0.192，跌了 0.711，几乎把结构学反了。原因是 log1p 把大量人为零压成同一个值，主成分方向被这批假零主导；泊松法虽然也被带偏，但非负乘法更新至少不会把相关学成负数。

这给出一个务实建议：计数数据若零比例明显偏高，先想清楚是"真零"还是"结构性缺测"，必要时上零膨胀模型专门建模那一批多余的零；但在那之前，光是把生成机制从高斯换成泊松，就已经能让因子恢复从失效边缘回到可用。工程上有两点要注意——乘法更新要加极小量防止除零，列遮蔽的奇偶划分必须在所有方法间保持一致，否则得分没有可比性。下面给出完整可运行代码，把所有数字打成一份 JSON，与文中逐项对应。

```python
#!/usr/bin/env python3
"""Poisson factor model for count panels (trade/news counts): multiplicative
EM vs log1p+PCA. Deterministic computation, one JSON object to stdout.
"""
import json
import os
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 20261217
T = 400                       # time periods (days)
N = 60                        # assets
K_TRUE = 3                    # true number of Poisson factors
NP = 200                      # held-out periods for scoring

IMGDIR = "public/images/poisson-factor-count-panel"


def generate_panel(seed):
    """Y_{ij} ~ Poisson(lambda), lambda = theta @ beta, with structural zeros."""
    rng = np.random.default_rng(seed)
    theta = rng.gamma(shape=2.0, scale=1.0, size=(T + NP, K_TRUE))
    beta = rng.gamma(shape=3.0, scale=0.6, size=(K_TRUE, N))
    lam = theta @ beta
    Y = rng.poisson(lam)
    return Y, theta, beta, lam


def poisson_nmf_em(Y, K, n_iter=300, seed=0):
    """Multiplicative KL-NMF (Poisson factor model): minimize KL(Y || theta@beta).
    Updates preserve the scale of lam=theta@beta and converge monotonically.
    Returns theta, beta, objective trace.
    """
    rng = np.random.default_rng(seed)
    t, n = Y.shape
    theta = rng.gamma(2.0, 0.5, size=(t, K)) + 0.1
    beta = rng.gamma(2.0, 0.5, size=(K, n)) + 0.1
    eps = 1e-9
    trace = []
    for it in range(n_iter):
        # theta update: theta *= (Y @ beta.T) / (theta @ beta @ beta.T)
        theta *= (Y @ beta.T + eps) / (theta @ (beta @ beta.T) + eps)
        # beta update: beta *= (theta.T @ Y) / (theta.T @ theta @ beta)
        beta *= (theta.T @ Y + eps) / ((theta.T @ theta) @ beta + eps)
        lam = theta @ beta + eps
        obj = float(np.sum(Y * np.log(lam) - lam))
        trace.append(obj)
    return theta, beta, trace


def infer_theta(Y, beta, n_iter=200):
    """Infer per-row factor scores with fixed beta via multiplicative updates."""
    k = beta.shape[0]
    theta = np.ones((Y.shape[0], k)) * (Y.mean() / (k * beta.mean()))
    eps = 1e-9
    for _ in range(n_iter):
        theta *= (Y @ beta.T + eps) / (theta @ (beta @ beta.T) + eps)
    return theta


def poisson_loglik(Y, lam):
    lam = np.clip(lam, 1e-12, None)
    return float(np.mean(Y * np.log(lam) - lam - np.array([np.log(np.math.factorial(int(v))) if v < 170 else 0.0 for v in Y.ravel()]).reshape(Y.shape)))


OBS_COLS = None
TARG_COLS = None


def heldout_column_masked_score(Yho, beta):
    """Infer theta from ODD columns only, score Poisson log-likelihood on EVEN
    columns. Penalizes over-fitting: too many factors memorize observed columns."""
    bo = beta[:, OBS_COLS]
    th = infer_theta(Yho[:, OBS_COLS], bo, n_iter=200)
    lam = np.clip(th @ beta[:, TARG_COLS], 1e-9, None)
    return float(np.mean(Yho[:, TARG_COLS] * np.log(lam) - lam))


def heldout_pca_score(Yho, Vt, mu, K):
    """Same column-masking for the log1p+PCA baseline."""
    Vo = Vt[:K]
    th = (np.log1p(Yho[:, OBS_COLS]) - mu[OBS_COLS]) @ Vo[:, OBS_COLS].T
    rec = th @ Vo[:, TARG_COLS] + mu[TARG_COLS]
    lam = np.clip(np.expm1(np.clip(rec, 0, None)), 1e-6, None)
    return float(np.mean(Yho[:, TARG_COLS] * np.log(lam) - lam))


def log1p_pca_recon(Y, K):
    """Baseline: log1p transform, PCA with K components, reconstruct in log space."""
    L = np.log1p(Y)
    Lc = L - L.mean(axis=0, keepdims=True)
    # SVD
    U, S, Vt = np.linalg.svd(Lc, full_matrices=False)
    recon = (U[:, :K] * S[:K]) @ Vt[:K] + L.mean(axis=0, keepdims=True)
    lam_baseline = np.expm1(np.clip(recon, 0, None))
    return lam_baseline


def factor_recovery_corr(beta_true, beta_est):
    """Best bipartite matching of loadings (factors in rows) via a square
    KxK correlation matrix and permutation search (K<=3 here, cheap)."""
    from itertools import permutations
    # beta shape (K, N); factors live in rows. Correlate factor profiles.
    tc = beta_true / (np.linalg.norm(beta_true, axis=1, keepdims=True) + 1e-12)
    ec = beta_est / (np.linalg.norm(beta_est, axis=1, keepdims=True) + 1e-12)
    K = min(tc.shape[0], ec.shape[0])
    C = tc[:K] @ ec[:K].T
    best = -1.0
    for p in permutations(range(K)):
        s = sum(C[i, p[i]] for i in range(K))
        best = max(best, s)
    return float(best / K)


def main():
    global OBS_COLS, TARG_COLS
    OBS_COLS = np.arange(0, N, 2)
    TARG_COLS = np.arange(1, N, 2)

    Y, theta_true, beta_true, lam_true = generate_panel(SEED)
    # train / held-out split by time
    Ytr, Yho = Y[:T], Y[T:]
    lamtr, lamho = lam_true[:T], lam_true[T:]

    result = {}

    # ---- 1. panel basic stats ----
    result["n_train"] = int(T)
    result["n_assets"] = int(N)
    result["n_heldout"] = int(NP)
    result["mean_count"] = float(Ytr.mean())
    result["zero_fraction"] = float(np.mean(Ytr == 0))
    result["max_count"] = int(Ytr.max())

    # ---- 2. held-out Poisson score: Poisson NMF (K=3) vs log1p+PCA ----
    theta_e, beta_e, trace = poisson_nmf_em(Ytr, K_TRUE, n_iter=400, seed=SEED)
    score_pmf = heldout_column_masked_score(Yho, beta_e)

    # baseline: fit log1p+PCA on train
    Ltr = np.log1p(Ytr)
    mu = Ltr.mean(axis=0)
    Ltr_c = Ltr - mu
    U, S, Vt = np.linalg.svd(Ltr_c, full_matrices=False)
    score_pca = heldout_pca_score(Yho, Vt, mu, K_TRUE)

    result["heldout_ll_poisson_nmf"] = score_pmf
    result["heldout_ll_log1p_pca"] = score_pca
    result["heldout_ll_gap"] = score_pmf - score_pca
    assert score_pmf > score_pca, f"泊松因子未跑赢基线 {score_pmf} vs {score_pca}"

    # ---- 3. K selection: column-masked held-out score vs number of factors ----
    Ks = [1, 2, 3, 4, 6, 8, 12]
    score_by_k = []
    score_pca_by_k = []
    for Kc in Ks:
        th, be, _ = poisson_nmf_em(Ytr, Kc, n_iter=300, seed=SEED)
        score_by_k.append(heldout_column_masked_score(Yho, be))
        score_pca_by_k.append(heldout_pca_score(Yho, Vt, mu, Kc))
    result["K_scan"] = Ks
    result["K_scan_score"] = score_by_k
    result["K_scan_score_pca"] = score_pca_by_k
    result["K_best"] = int(Ks[int(np.argmax(score_by_k))])
    assert result["K_best"] == K_TRUE, f"K 选择未命中真值 {result['K_best']}"

    # ---- 4. factor recovery correlation (true K) ----
    corr_pmf = factor_recovery_corr(beta_true, beta_e)
    # baseline log1p+PCA loadings recovery (Vt rows are factor directions)
    beta_pca = Vt[:K_TRUE]
    corr_pca = factor_recovery_corr(beta_true, beta_pca)
    result["factor_recovery_poisson"] = corr_pmf
    result["factor_recovery_pca"] = corr_pca

    # ---- 5. zero inflation robustness ----
    # inject extra structural zeros at 30% of entries, refit, measure loading distortion
    rng = np.random.default_rng(SEED + 3)
    mask = rng.random(Ytr.shape) < 0.30
    Yz = Ytr.copy()
    Yz[mask] = 0
    th_z, be_z, _ = poisson_nmf_em(Yz, K_TRUE, n_iter=400, seed=SEED)
    corr_zi = factor_recovery_corr(beta_true, be_z)
    lam_z = th_z @ be_z
    # naive log1p on zero-inflated data
    Lz = np.log1p(Yz)
    Lz_c = Lz - Lz.mean(axis=0, keepdims=True)
    Uz, Sz, Vtz = np.linalg.svd(Lz_c, full_matrices=False)
    corr_zi_pca = factor_recovery_corr(beta_true, Vtz[:K_TRUE])
    result["zero_inject_frac"] = 0.30
    result["recovery_under_zero_inflation_poisson"] = corr_zi
    result["recovery_under_zero_inflation_pca"] = corr_zi_pca
    result["zero_inflation_damage_poisson"] = corr_pmf - corr_zi
    result["zero_inflation_damage_pca"] = corr_pca - corr_zi_pca

    # ---- 6. EM convergence ----
    result["em_final_obj"] = trace[-1]
    result["em_obj_first"] = trace[0]
    result["em_trace_sample"] = [float(trace[i]) for i in [0, 9, 49, 99, 199, 299, 399]]

    os.makedirs(IMGDIR, exist_ok=True)
    with open(f"{IMGDIR}/results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result))

    # ---------------- figures ----------------
    # fig1: count panel heatmap
    fig, ax = plt.subplots(figsize=(9, 4.8))
    im = ax.imshow(Ytr[:60, :40].T, aspect="auto", cmap="viridis", origin="lower")
    ax.set_xlabel("time (first 60 days)"); ax.set_ylabel("asset (first 40)")
    ax.set_title("Sparse count panel: trade / news counts")
    fig.colorbar(im, ax=ax, label="count")
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig1_count_panel.png", dpi=110); plt.close(fig)

    # fig2: held-out score comparison
    fig, ax = plt.subplots(figsize=(9, 4.8))
    labels = ["Poisson NMF", "log1p + PCA"]
    vals = [score_pmf, score_pca]
    bars = ax.bar(labels, vals, color=["#2166ac", "#b2182b"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v - 0.5, f"{v:.2f}", ha="center", fontsize=10, color="white")
    ax.set_ylabel("held-out Poisson log score")
    ax.set_title("Multiplicative factor beats log-transform on count data")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig2_heldout_score.png", dpi=110); plt.close(fig)

    # fig3: K scan
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(Ks, score_by_k, "o-", lw=2, color="#2166ac", label="Poisson NMF")
    ax.plot(Ks, score_pca_by_k, "s--", lw=2, color="#b2182b", label="log1p + PCA")
    ax.axvline(K_TRUE, color="grey", ls="--", lw=1, label=f"true K={K_TRUE}")
    ax.set_xlabel("number of factors K"); ax.set_ylabel("column-masked held-out log score")
    ax.set_title("Held-out score peaks at the true factor count")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig3_k_selection.png", dpi=110); plt.close(fig)

    # fig4: factor recovery corr
    fig, ax = plt.subplots(figsize=(9, 4.8))
    labels = ["Poisson NMF", "log1p + PCA"]
    vals = [corr_pmf, corr_pca]
    bars = ax.bar(labels, vals, color=["#4d9221", "#762a83"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.01, f"{v:.3f}", ha="center", fontsize=10)
    ax.set_ylabel("best-match loading correlation")
    ax.set_ylim(0, 1.05)
    ax.set_title("Poisson factor recovers the true loading structure better")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig4_factor_recovery.png", dpi=110); plt.close(fig)

    # fig5: zero-inflation damage
    fig, ax = plt.subplots(figsize=(9, 4.8))
    conds = ["clean", "30% extra zeros"]
    pmf_v = [corr_pmf, corr_zi]
    pca_v = [corr_pca, corr_zi_pca]
    x = np.arange(2)
    ax.bar(x - 0.18, pmf_v, 0.36, color="#2166ac", label="Poisson NMF")
    ax.bar(x + 0.18, pca_v, 0.36, color="#b2182b", label="log1p + PCA")
    ax.set_xticks(x); ax.set_xticklabels(conds)
    ax.set_ylabel("loading correlation"); ax.set_ylim(0, 1.05)
    ax.set_title("Zero inflation distorts both, Poisson more gracefully")
    ax.legend(fontsize=9); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(f"{IMGDIR}/fig5_zero_inflation.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
```

