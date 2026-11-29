---
title: "四个资产的残差一起动，逐条回归就浪费了信息：似不相关回归 SUR 的真实增益、退化条件与小样本边界"
description: "跨资产残差相关 0.95 时，GLS 把斜率均方误差砍掉 93.12%，可行 GLS 砍掉 92.99%；相关为 0 时反而略输 OLS 约 1.16%。样本从 30 增到 480，可行 GLS 的增益只从 53.08% 爬到 60.98%。最关键的反例：若所有方程共用同一组回归元，残差相关再高、GLS 与 OLS 的系数差也不超过 5.4e-14，增益严格为零。附上标准误口径与厚尾边界的真实计算。"
publishDate: '2026-11-29T09:30:00Z'
tags:
  - 量化
  - 计量经济
  - 回归模型
  - 组合构建
  - Python
language: zh
difficulty: advanced
image: "/images/seemingly-unrelated-regression-sur/fig00_sample.png"
---

## 一、结论先行：SUR 卖的是相关性，不是玄学

多因子研究里有个常见流程：对每个资产单独跑一遍时间序列回归，估计它对市场、动量、行业因子的暴露，然后把八个系数摊到一张表上。如果这些资产的残差高度相关——同一条行业冲击、同一个流动性因子同时打在它们身上——逐条最小二乘其实把可利用的联动信息扔掉了。

本文在一个真值已知的面板上把这件事算清楚。四个资产、每资产两个不同的回归元、跨资产扰动为等相关矩阵，600 次蒙特卡洛：

- 残差相关 $\rho$ 从 0.2 升到 0.95，已知协方差的 GLS 斜率均方误差降幅从 **7.86%** 爬到 **93.12%**；可行 GLS（从 OLS 残差估协方差）从 7.07% 爬到 **92.99%**，几乎追平理论上限。
- 但 $\rho=0$ 时可行 GLS 反而比 OLS 差 **1.16%**：估出来的协方差只是噪声，白白引入估计误差。
- 样本量从 30 增到 480（$\rho=0.7$），可行 GLS 的降幅只从 **53.08%** 变到 **60.98%**，主体收益在小样本就已经拿到，不是「样本越多越神」。
- 最要命的边界：**如果所有方程用同一组回归元**，哪怕残差相关 0.9493，GLS 与 OLS 的系数差最大只有 **5.4e-14**，增益恒为零。很多人把 SUR 套到这种面板上，跑完发现毫无变化，就会误以为实现错了。

![单样本残差相关与系数估计](/images/seemingly-unrelated-regression-sur/fig00_sample.png)

图一是某一次抽样的结果。左图四条残差的相关系数普遍在 0.7 附近，联动是真实存在的；右图把 TRUE 斜率与两种估计的点摆在一起，可行 GLS 的点更贴着对角线。这只是一个样本，真正的证据在后面的重复实验。

## 二、为什么逐条 OLS 会丢东西

设资产 $k$ 的收益为 $y_k=X_k\beta_k+\varepsilon_k$，$X_k$ 是 $T\times 3$（截距加两个因子）。四个方程叠成一个大系统时，扰动协方差是 $\Omega=\Sigma\otimes I_T$。OLS 等价于把 $\Sigma$ 当成单位阵，只用自己的 $X_k'y_k$ 求系数；GLS 则用 $\Sigma^{-1}$ 把四个方程的残差交叉项也塞进正规方程。

对第 $k$ 个系数块，正规方程右端是 $\sum_l \Sigma^{-1}_{kl}X_k'y_l$——注意这里左侧始终是 $X_k'$，右侧才遍历所有方程。这一处下标极易写反：写成 $X_l'y_l$ 会让 GLS 系统性地偏离真值，而且不会报错，只会给出一组看起来很合理的数字。本文的实现用完整 Kronecker 矩阵对拍过块装配，两者差在 1e-12 量级。

效率增益的直觉是：当 $\varepsilon_k$ 与 $\varepsilon_l$ 高度相关，$y_l$ 里就藏着关于 $y_k$ 中冲击的信息，GLS 通过 $\Sigma^{-1}$ 的负非对角元把这部分信息借过来，从而压低方差。$\rho=0$ 时 $\Sigma^{-1}$ 回到单位阵，增益自然消失。

![相关度扫描](/images/seemingly-unrelated-regression-sur/fig01_rho_efficiency.png)

图二左边是三种估计器的斜率 MSE 取对数后的曲线：OLS 几乎水平，GLS 与可行 GLS 随 $\rho$ 单调下滑。右边是相对 OLS 的降幅，$\rho=0.4$ 约 26%，$\rho=0.8$ 约 74%，$\rho=0.95$ 约 93%。可行 GLS 与已知 $\Sigma$ 的 GLS 只差不到 1 个百分点——在这个样本量下，估计协方差的代价很小。

## 三、小样本：增益来得早，但会打折

理论增益属于「知道真 $\Sigma$」的上帝视角，实盘只能用 OLS 残差估。样本量 $T$ 较小时，估计出来的 $\Sigma$ 本身抖动大，理论上应该吃掉一部分收益。

![样本量扫描](/images/seemingly-unrelated-regression-sur/fig02_sample_size.png)

图三显示，$\rho=0.7$ 时 $T=30$ 的可行 GLS 降幅 **53.08%**，$T=60$ 升到 **59.72%**，之后在 59%–61% 之间 plateau，$T=480$ 为 **60.98%**。所以诚实的说法是：小样本让增益打折约 8 个百分点，但没有把它抹掉。本文的面板只有 4 个方程、每个方程 3 个参数，估计 $\Sigma$ 只需 10 个自由参数；若方程数 $K$ 接近 $T$，这个结论就不再成立，那是另一个需要专门模拟的场景。

另一个容易忽略的细节：$\rho=0$ 时可行 GLS 的 MSE 是 0.003354，OLS 是 0.003316，差 **1.16%**。方向虽小但稳定，说明「先检验残差是否相关、再决定要不要上 SUR」不是形式主义。

## 四、同回归元退化：最容易被误判为代码错误

这是本文最想强调的一点。计量教材里有个经典结论：当所有方程包含完全相同的回归元时，SUR 与逐方程 OLS 的估计量**代数上完全相同**，残差相关再强也没用。原因是正规方程可分解为 $(X'X)\hat\beta_k=X'y_k$ 对每个 $k$ 独立成立，$\Sigma^{-1}$ 的信息被共同设计矩阵吸收掉了。

![同回归元退化](/images/seemingly-unrelated-regression-sur/fig03_identical.png)

图四左轴是残差平均相关，随 $\rho$ 从 0.001 升到 **0.9493**；右轴是 OLS 与已知 $\Sigma$ 的 GLS 系数最大绝对差，从 2.2e-16 升到 **5.4e-14**——全部是浮点舍入量级。也就是说，相关信号清清楚楚地在残差里，效率增益却严格为零。

这条对实盘的直接含义是：如果你对所有股票都用同一套因子（市场、规模、动量、波动），残差即使高度相关，SUR 也不会改进因子暴露估计。想真正拿到增益，方程之间必须在回归元上有差异——比如每只股票额外加入自己的行业指数、分析师覆盖度或特有流动性指标。这是设计层面的选择，不是估计器层面的技巧。

## 五、标准误口径：估计对了，误差条也可能错

换估计器之后最容易忘记换协方差矩阵。$\rho=0.7$、$T=240$、1500 次重复，对 8 个斜率系数逐项做 95% 区间：

![覆盖率对比](/images/seemingly-unrelated-regression-sur/fig04_coverage.png)

OLS 配 OLS 标准误覆盖 **95.25%**，GLS 配 GLS 标准误覆盖 **95.38%**，两者都贴住名义水平。但把 GLS 系数配上 OLS 标准误，覆盖率飙到 **99.89%**——区间被系统性撑宽，你会以为估计非常保守，实际上只是用了错误的不确定性口径。GLS 与 OLS 标准误的平均比值只有 **0.6312**，正好解释了宽度差。

这类错误在研报里比系数估错更难被发现：点估计看起来更漂亮，区间又足够宽， reviewers 很难一眼看出标准误来自另一套模型。规则很简单——**估计量换了，方差公式必须同步换**。

## 六、为什么用系数 MSE 而不是样本外收益

本文全程用斜率均方误差做评价指标，而不是更常见的样本外夏普或预测 $R^2$。原因很简单：这个实验的真值是已知的，系数 MSE 直接度量「有没有把 $\beta$ 估对」，不受后续噪声的干扰。若改用样本外收益，结果的波动大头会来自不可预测的 $\varepsilon$，三种估计器的差异会被淹掉，读者也无法判断差距到底来自估计精度还是运气。这和前文讨论过的「矩阵误差不等于业绩」是同一类陷阱：指标必须对准你要检验的命题。

实验设计上还有一点需要交代。相关度扫描、样本量扫描、覆盖率与厚尾对照各用独立的、固定种子的随机数流；同一档内的重复试验共享同一条流，因此结果可逐位复现。不同参数点之间不是配对比较，相邻两档的差值里含有抽样噪声——这解释了图三里 $T=60$ 与 $T=240$ 的降幅有 0.1 个百分点的非单调抖动。判断趋势要看数量级：7.86% 到 93.12% 的单调爬升远远大于这点噪声，而 53% 到 61% 的小样本差异就不宜过度解读。

## 七、厚尾与适用边界

最后把扰动从正态换成自由度 5 的多元 t，样本降到 $T=120$。正态下 OLS 的斜率 MSE 是 0.006925、可行 GLS 是 0.002861（降 **58.68%**）；t(5) 下两者分别涨到 0.011478 与 0.004376，降幅 **61.87%**。厚尾把所有估计器的误差都抬高了近一倍，但没有抹掉 SUR 的相对优势。

不过不要把这条结果外推过头。多元 t 的协方差在自由度接近 2 时并不稳定，本文固定 $\nu=5$ 且各方程同分布；真实收益里常见的跳跃、波动聚集和缺失值会同时影响 $\Sigma$ 的估计质量。这里的结论只限于：在中等厚尾、方程数远小于样本量、回归元数据确实不同的面板上，SUR 的增益是稳健的。

实操上我的建议是三句话：先跑残差相关检验决定要不要做；确认方程之间有独有的回归元，否则别浪费算力；一旦采用 GLS，连标准误一起换。把这三条写进研究流程，比记住任何公式都值钱。

## 八、完整可运行代码

下面这段就是生成上述全部数字与配图的完整脚本，自包含数据生成、三种估计、蒙特卡洛与绘图，直接运行即可复现 `results.json`。

```python
# -*- coding: utf-8 -*-
"""似不相关回归 SUR：跨资产残差相关下的效率增益、同回归元退化和小样本失效。
自包含：DGP + OLS/GLS/FGLS 估计 + 蒙特卡洛 + 5 张真实计算图 + results.json。
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

SEED = 20261129
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "seemingly-unrelated-regression-sur")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

K = 4
B1 = np.array([0.80, 0.50, 1.20, 0.30])
B2 = np.array([0.40, -0.60, 0.20, 0.90])
ALPHA = 0.05
P = 3


def sigma_eq(rho):
    """等相关跨资产扰动协方差，rho in [0,1)。"""
    return (1.0 - rho) * np.eye(K) + rho * np.ones((K, K))


def make_data(rng, T, rho, identical=False, heavy=False):
    """生成 T×K 收益与每资产独立的回归元矩阵。"""
    m = rng.normal(size=T)
    xs, es = [], []
    for k in range(K):
        u = rng.normal(size=T)
        v = rng.normal(size=T)
        if identical:
            x1 = 0.8 * m + u
            x2 = v
            # 强制所有方程共用同一组回归元
            if k == 0:
                x1_shared, x2_shared = x1, v
            x1, x2 = x1_shared, x2_shared
        else:
            x1 = 0.8 * m + u
            x2 = v
        xs.append(np.column_stack([np.ones(T), x1, x2]))
    S = sigma_eq(rho)
    L = np.linalg.cholesky(S)
    z = rng.normal(size=(K, T))
    if heavy:
        mix = rng.chisquare(5, size=T) / 5.0
        z = z / np.sqrt(mix)
    eps = L @ z
    ys = []
    for k in range(K):
        ys.append(ALPHA + B1[k] * xs[k][:, 1] + B2[k] * xs[k][:, 2] + eps[k])
    return xs, ys, S


def ols_fit(xs, ys):
    return np.array([np.linalg.solve(x.T @ x, x.T @ y) for x, y in zip(xs, ys)])


def gls_fit(xs, ys, S, max_iter=0):
    """SUR/GLS：块对角设计下 X'Ω^-1X 的 (k,l) 块为 X_k' S^-1_kl X_l。"""
    Sinv = np.linalg.inv(S)
    xtx = np.zeros((K * P, K * P))
    xty = np.zeros(K * P)
    for k in range(K):
        for l in range(K):
            xtx[k * P:(k + 1) * P, l * P:(l + 1) * P] = xs[k].T @ xs[l] * Sinv[k, l]
        xty[k * P:(k + 1) * P] = sum(Sinv[k, l] * (xs[k].T @ ys[l]) for l in range(K))
    return np.linalg.solve(xtx, xty).reshape(K, P)


def fgls_fit(xs, ys, max_iter=2):
    """可行 GLS：OLS 残差估 Σ，迭代 max_iter 次。"""
    b_ols = ols_fit(xs, ys)
    Sig = np.zeros((K, K))
    for k in range(K):
        ek = ys[k] - xs[k] @ b_ols[k]
        for l in range(K):
            el = ys[l] - xs[l] @ b_ols[l]
            Sig[k, l] = np.mean(ek * el)
    b = b_ols
    for _ in range(max_iter):
        b = gls_fit(xs, ys, Sig)
        Sig = np.zeros((K, K))
        for k in range(K):
            ek = ys[k] - xs[k] @ b[k]
            for l in range(K):
                el = ys[l] - xs[l] @ b[l]
                Sig[k, l] = np.mean(ek * el)
    return b, Sig


def slope_mse(bhat):
    true = np.column_stack([np.full(K, ALPHA), B1, B2])
    return float(np.mean((bhat[:, 1:] - true[:, 1:]) ** 2))


def mc_mse(rng, T, rho, nrep, identical=False, heavy=False):
    acc = {"ols": 0.0, "gls": 0.0, "fgls": 0.0}
    for _ in range(nrep):
        xs, ys, S = make_data(rng, T, rho, identical, heavy)
        acc["ols"] += slope_mse(ols_fit(xs, ys))
        acc["gls"] += slope_mse(gls_fit(xs, ys, S))
        acc["fgls"] += slope_mse(fgls_fit(xs, ys)[0])
    return {k: v / nrep for k, v in acc.items()}


def main():
    res = {"seed": SEED, "K": K, "params": {"b1": B1.tolist(), "b2": B2.tolist(), "alpha": ALPHA}}

    # exp1: rho 扫描，不同回归元，T=240
    rhos = [0.0, 0.2, 0.4, 0.6, 0.8, 0.95]
    nrep = 600
    e1 = []
    r1 = np.random.default_rng(SEED + 1)
    for rho in rhos:
        m = mc_mse(r1, 240, rho, nrep)
        e1.append({"rho": rho, **m,
                   "gain_gls_pct": 100 * (1 - m["gls"] / m["ols"]),
                   "gain_fgls_pct": 100 * (1 - m["fgls"] / m["ols"])})
    res["exp1_rho_scan"] = e1

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    for key, color, label in [("ols", "#c0392b", "OLS"), ("gls", "#2c7fb8", "GLS (known Sigma)"),
                              ("fgls", "#27ae60", "FGLS (estimated)")]:
        ax[0].plot(rhos, [float(np.log10(e[key])) for e in e1], "o-", color=color, label=label)
    ax[0].set_xlabel("cross-equation rho"); ax[0].set_ylabel("log10 slope MSE")
    ax[0].set_title("Efficiency vs residual correlation"); ax[0].legend(fontsize=9)
    ax[1].plot(rhos, [e["gain_gls_pct"] for e in e1], "o-", color="#2c7fb8", label="GLS")
    ax[1].plot(rhos, [e["gain_fgls_pct"] for e in e1], "s--", color="#27ae60", label="FGLS")
    ax[1].axhline(0, color="#333", lw=0.8)
    ax[1].set_xlabel("cross-equation rho"); ax[1].set_ylabel("MSE reduction vs OLS (%)")
    ax[1].set_title("How much SUR actually buys"); ax[1].legend(fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig01_rho_efficiency.png"), dpi=130); plt.close()

    # exp2: 小样本，rho=0.7
    Ts = [30, 60, 120, 240, 480]
    e2 = []
    r2 = np.random.default_rng(SEED + 2)
    for T in Ts:
        m = mc_mse(r2, T, 0.7, nrep)
        e2.append({"T": T, **m, "gain_fgls_pct": 100 * (1 - m["fgls"] / m["ols"])})
    res["exp2_sample_scan"] = e2
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    x = np.arange(len(Ts)); w = 0.26
    ax.bar(x - w, [e["ols"] for e in e2], w, color="#c0392b", label="OLS")
    ax.bar(x, [e["fgls"] for e in e2], w, color="#27ae60", label="FGLS")
    ax.bar(x + w, [e["gls"] for e in e2], w, color="#2c7fb8", label="GLS")
    ax.set_xticks(x); ax.set_xticklabels([str(t) for t in Ts])
    ax.set_xlabel("T (per equation)"); ax.set_ylabel("slope MSE"); ax.legend(fontsize=9)
    ax.set_title("Small T costs some gain, not all")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig02_sample_size.png"), dpi=130); plt.close()

    # exp3: 同回归元退化
    r3 = np.random.default_rng(SEED + 3)
    e3 = []
    for rho in rhos:
        diffs, cors = [], []
        for _ in range(200):
            xs, ys, S = make_data(r3, 240, rho, identical=True)
            bo, bg = ols_fit(xs, ys), gls_fit(xs, ys, S)
            diffs.append(float(np.max(np.abs(bo - bg))))
            er = np.array([ys[k] - xs[k] @ bo[k] for k in range(K)])
            cors.append(float(np.mean([np.corrcoef(er[i], er[j])[0, 1]
                                       for i in range(K) for j in range(i + 1, K)])))
        e3.append({"rho": rho, "max_abs_diff": max(diffs), "mean_resid_corr": float(np.mean(cors))})
    res["exp3_identical_regressors"] = e3
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.plot(rhos, [e["mean_resid_corr"] for e in e3], "o-", color="#2c7fb8", label="mean residual corr")
    ax2 = ax.twinx()
    ax2.plot(rhos, [e["max_abs_diff"] for e in e3], "s--", color="#c0392b", label="max |OLS-GLS|")
    ax.set_xlabel("cross-equation rho"); ax.set_ylabel("residual correlation", color="#2c7fb8")
    ax2.set_ylabel("max |beta_OLS - beta_GLS|", color="#c0392b")
    ax.set_title("Same regressors: strong correlation, zero SUR gain")
    ax.legend(loc="upper left", fontsize=9); ax2.legend(loc="center right", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig03_identical.png"), dpi=130); plt.close()

    # exp4: 覆盖率与 SE 口径，rho=0.7 T=240
    r4 = np.random.default_rng(SEED + 4)
    n4 = 1500
    TRUE = np.column_stack([np.full(K, ALPHA), B1, B2])
    hit = {"ols": 0.0, "gls": 0.0, "gls_wrong": 0.0}
    se_ratios = []
    for _ in range(n4):
        xs, ys, S = make_data(r4, 240, 0.7)
        bo, bg = ols_fit(xs, ys), gls_fit(xs, ys, S)
        vo = np.array([S[k, k] * np.linalg.inv(xs[k].T @ xs[k]) for k in range(K)])
        Sinv = np.linalg.inv(S)
        xtx = np.zeros((K * P, K * P))
        for k in range(K):
            for l in range(K):
                xtx[k * P:(k + 1) * P, l * P:(l + 1) * P] = xs[k].T @ xs[l] * Sinv[k, l]
        vg_full = np.linalg.inv(xtx).reshape(K, P, K, P)
        vg = np.array([vg_full[k, :, k, :] for k in range(K)])
        se_o = np.sqrt(np.diagonal(vo, axis1=1, axis2=2)[:, 1:])
        se_g = np.sqrt(np.diagonal(vg, axis1=1, axis2=2)[:, 1:])
        zo = np.abs(bo - TRUE)[:, 1:] / se_o
        zg = np.abs(bg - TRUE)[:, 1:] / se_g
        zwrong = np.abs(bg - TRUE)[:, 1:] / se_o
        hit["ols"] += float(np.mean(zo < 1.96))
        hit["gls"] += float(np.mean(zg < 1.96))
        hit["gls_wrong"] += float(np.mean(zwrong < 1.96))
        se_ratios.append(float(np.mean(se_g / se_o)))
    res["exp4_coverage"] = {k: v / n4 for k, v in hit.items()}
    res["exp4_mean_se_ratio"] = float(np.mean(se_ratios))
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    names = ["OLS+OLS SE", "GLS+GLS SE", "GLS+OLS SE"]
    vals = [hit["ols"] / n4, hit["gls"] / n4, hit["gls_wrong"] / n4]
    ax.bar(names, vals, color=["#c0392b", "#2c7fb8", "#7f8c8d"])
    ax.axhline(0.95, ls="--", color="#333")
    ax.set_ylim(0.85, 1.01); ax.set_ylabel("joint 95% coverage")
    ax.set_title(f"Right estimator + right SE: mean GLS/OLS SE = {np.mean(se_ratios):.3f}")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig04_coverage.png"), dpi=130); plt.close()

    # exp5: 厚尾新息
    r5 = np.random.default_rng(SEED + 5)
    e5 = []
    for heavy in [False, True]:
        m = mc_mse(r5, 120, 0.7, nrep, heavy=heavy)
        e5.append({"distribution": "t5" if heavy else "normal", **m,
                   "gain_fgls_pct": 100 * (1 - m["fgls"] / m["ols"])})
    res["exp5_heavy_tails"] = e5
    # 厚尾结果只在正文与 results.json 中呈现，不额外占图位。

    # 一张单样本示意：残差相关热图 + 真值/估计散点
    rs = np.random.default_rng(SEED + 9)
    xs, ys, S = make_data(rs, 240, 0.7)
    bo, bf = ols_fit(xs, ys), fgls_fit(xs, ys)[0]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    im = ax[0].imshow(np.corrcoef(np.array([ys[k] - xs[k] @ bo[k] for k in range(K)])),
                      vmin=-1, vmax=1, cmap="RdBu_r")
    ax[0].set_xticks(range(K)); ax[0].set_yticks(range(K))
    ax[0].set_title("OLS residual correlation (one sample, rho=0.7)"); fig.colorbar(im, ax=ax[0], shrink=0.8)
    true = np.concatenate([B1, B2])
    ax[1].scatter(true, np.concatenate([bo[:, 1], bo[:, 2]]), color="#c0392b", label="OLS", s=38)
    ax[1].scatter(true, np.concatenate([bf[:, 1], bf[:, 2]]), color="#2c7fb8", label="FGLS", s=38, marker="s")
    ax[1].plot([-1, 1.5], [-1, 1.5], "--", color="#555")
    ax[1].set_xlabel("true slope"); ax[1].set_ylabel("estimated slope"); ax[1].legend(fontsize=9)
    ax[1].set_title("One realization")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig00_sample.png"), dpi=130); plt.close()

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

