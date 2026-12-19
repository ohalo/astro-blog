---
title: "PCA 降维做资产配置，设定错一格结论就偏：因子数、补噪声与小样本的三重启示"
description: "40 资产 4 因子、真协方差已知的最小方差组合受控实验里，PCA 保留因子数 K 选在真值 4 附近时样本外方差比 1.128；K=1 欠拟合劣化到 6.35 倍，K=40 退化成样本协方差也只有 1.48 倍——欠拟合远比过拟合致命。低秩协方差不补噪声对角项时条件数冲到 1e18 量级，组合方差比暴涨 60 到 259 倍。样本量 20 时样本协方差方差比高达 7963 倍而 PCA 稳在 1.4；因子载荷越弱，K 选错的代价越被噪声淹没。五张真实计算图与自包含代码。"
publishDate: '2026-12-19T12:20:00Z'
tags:
  - 量化
  - 资产配置
  - 主成分分析
  - 设定偏误
  - 受控实验
language: zh
difficulty: advanced
image: "/images/pca-factor-portfolio-allocation-misspecification/fig1_K_scan.png"
---

## 一、结论先行

用 PCA 给协方差降维，再解一个最小方差组合，是机构里常见的套路。大家都同意"要选对因子数"，但很少有人说清选错的代价到底有多大、朝哪个方向错更致命。本文用一个真协方差完全已知的受控实验，把这层模糊拆开。

核心发现有三条：

- **欠拟合比过拟合危险得多。** 真因子数是 4。保留 4 个因子时，样本外组合方差相对 oracle 只高 12.8%；砍到 1 个因子，劣化到 6.35 倍；而保留全部 40 个因子、等于退回样本协方差，也只到 1.48 倍。少选的代价是多选的五倍还多。
- **低秩协方差必须补噪声对角项，否则直接失效。** 一个秩低于资产数的样本协方差是奇异的，拿它求全局最小方差组合，条件数冲到 1e18 量级，权重剧烈放大，样本外方差比暴涨 60 到 259 倍。补上平均残余方差把它填成满秩，是让整套方法成立的必要一步。
- **小样本放大设定错误，但不原谅欠拟合。** n=20 时样本协方差的方差比高达 7963 倍，PCA 选对 K 仍稳在 1.40；可是不管样本多大，K=1 的欠拟合都停在 6 倍附近，样本量增长救不回来。

一句话：**PCA 配置里真正会毁掉组合的，不是把因子留多了，而是留少了，或者忘了给协方差补上噪声。**

## 二、实验为什么这样搭

生成一个干净的因子模型：40 个资产由 4 个因子驱动，$r=F B^\top+E$，载荷 $B$ 从正态抽取，特质噪声 $E$ 的方差按资产从 0.25 到 0.75 不等。真协方差 $\Sigma=B B^\top+\mathrm{diag}(\psi)$ 由参数直接算出，是唯一裁判。

评价用真 $\Sigma$：先算 oracle 全局最小方差组合 $w^*=\Sigma^{-1}\mathbf 1/(\mathbf 1^\top\Sigma^{-1}\mathbf 1)$，它满足满仓、可卖空；任何估计方法给出的权重 $w$，都用真 $\Sigma$ 算 $w^\top\Sigma w$，再除以 oracle 的方差。这里有个容易踩的坑：不能用估计协方差自己算的方差去比——那样会在估计协方差下占便宜，把病态解包装成低风险，比值甚至会小于 1，与理论下界矛盾。所有方法统一用真 $\Sigma$ 评估，比值恒不小于 1。

比较几条路径：样本协方差；PCA 截断到 K 个因子、丢弃方向用平均残余方差补满秩；同一个 PCA 但 K 选错；以及低秩不补噪声的奇异对照。另做样本量与因子强度两个扫描。重复 300 次独立样本。

## 三、因子数：少选比多选致命

![因子数 K 扫描的样本外方差比](/images/pca-factor-portfolio-allocation-misspecification/fig1_K_scan.png)

图一是主结果。K=4 时方差比 1.128，是全表最优附近；K=6、8 只略微抬到 1.14、1.15，几乎无损；一路增到 K=40、完全退化成样本协方差，也只到 1.482。可 K=3 就跳到 2.495，K=2 到 4.18，K=1 冲到 6.35。

这个不对称很关键。多留因子，本质是把更接近样本协方差的方向放进来，代价是引入噪声，但 PCA 的截断去噪仍让结果比纯样本协方差好一点或少一点，是平缓的。少留因子，则是直接丢掉真实的风险来源，组合在一个残缺的协方差上做优化，把没被建模的风险当成不存在，权重因此系统性错配——这是断崖式的。记住这个方向：**拿不准因子数时，宁可多留一两个，也别往少了砍。**

## 四、方差比接近一，不等于权重学对了

![各因子数下与 oracle 权重的 L1 距离](/images/pca-factor-portfolio-allocation-misspecification/fig2_wdist.png)

图二看权重本身。与 oracle 权重的 L1 距离在 K=4 时最小（0.263），K=1 是 0.344，K=40 反而升到 0.547。方差比和权重距离在 K=4 附近同时最好，这是好事。

但要注意 K=40：它的方差比只有 1.48，看起来"还行"，权重距离却已经涨到 0.547，接近 K=1 的水平。这说明方差比这个指标对某些权重错配并不敏感——当错配方向恰好落在低方差组合的平坦区域时，组合风险没变多少，但持仓结构已经差了很远。评估协方差估计，光看组合方差一个数字会漏掉信息，权重稳定性要一起看。

## 五、奇异对照：不补噪声项，整套方法崩掉

![低秩协方差不补噪声时的组合方差比](/images/pca-factor-portfolio-allocation-misspecification/fig3_singular.png)

图三是最该记住的一张。把 PCA 截断到 K 个因子、却不用残余方差补满秩，协方差的秩就是 K，小于资产数 40，矩阵奇异。用它求 GMV，K=2 时方差比中位数 259 倍，K=4 时 70 倍，K=8 时 87 倍。对应的条件数在 1e18 到 1e19，接近机器精度的极限。

代价体现在权重范数上：这些奇异解的组合权重 L1 范数在 5 到 7 之间，而正常的满仓组合 L1 范数约 1.07（K=40 对照组）。也就是说，求解器靠巨额的多空对冲凑出了一个在估计协方差下"零波动"的持仓，一旦拿到真协方差上结算，风险立刻暴露。低秩信号协方差是奇异的，这是线性代数的必然；补上 $\hat\sigma^2 I$ 把它变成满秩的标准去噪器，不是可选技巧，而是必需步骤。

## 六、样本量与因子强度的双重放大

![样本量扫描：三种方法的方差比](/images/pca-factor-portfolio-allocation-misspecification/fig4_T_scan.png)

图四把训练样本量从 20 扫到 480。样本协方差（红）在 T=20 时方差比高达 7963 倍，T=40 时 2862 倍，直到 T=80 才降到 1.98——这正是 N/T 接近或大于 1 时协方差病态的直接后果。PCA 选对 K=4（绿）全程平稳，T=20 时 1.40，缓降到 T=480 的 1.10。

但 K=1（黄）不论样本多大都钉在 6 倍附近，从 T=20 的 6.65 到 T=480 的 5.84，几乎不动。样本量能治好样本协方差的病态，却治不好欠拟合——因为欠拟合丢掉的是真实的风险方向，数据再多也不会自己长回来。

![因子强度扫描：因子越弱欠拟合代价越被淹没](/images/pca-factor-portfolio-allocation-misspecification/fig5_fac_scan.png)

图五扫描因子载荷强度。选对 K=4（绿）几乎是一条水平线，方差比稳定在 1.13，与因子强弱无关。K=1（红）则从载荷 0.3 时的 1.50 一路飙到载荷 2.0 时的 22.9。因子越强，被丢掉的那个因子携带的风险越大，欠拟合的代价越夸张。反过来说，当因子信号很弱时，K 选错看起来"没那么糟"——那不是方法更稳健，而是风险本就藏在噪声里，暂时的平静。

## 七、边界与结语

有几点必须说明。第一，实验用的是高斯因子模型，没有厚尾与杠杆效应，真实市场里协方差估计的病态只会更严重。第二，GMV 允许卖空且满仓，加了非负约束或仓位上限后，奇异解的行为会不同，但补噪声的必要性不变。第三，oracle 用的是真协方差，实盘里拿不到，它只是衡量估计损失的标尺，不是可实现的策略。第四，因子数用简单的特征值排序选取，没有做平行分析或交叉验证，那些方法能改善 K 的选择，但不改变"欠拟合更致命"的方向。

主结论不依赖这些细节：**PCA 做配置，因子数宁多勿少，低秩协方差务必补噪声，样本量能救病态却救不了欠拟合。** 设定错一格，结论就偏——而最危险的那格，是少选了一个因子。

```python
"""PCA 降维做资产配置：设定错一格结论就偏的受控实验。

真值完全已知：N 个资产由 K_true 个因子驱动，r = F B' + E，
真协方差 Sigma = B B' + diag(psi)。已知真 Sigma 可以算出 oracle GMV
（全局最小方差组合，满仓、可卖空）作为唯一裁判。
比较几条估计路径：
  - 样本协方差（不降维，N/T 大时病态）；
  - PCA 截断到 K 个因子，丢弃方向用平均残余方差补满秩（标准去噪器）；
  - 同一个 PCA 但 K 选错（偏小欠拟合 / 偏大吃噪声）；
  - 低秩协方差不补噪声对角项（奇异，GMV 权重爆炸）。
评价用真 Sigma 算样本外组合方差，与 oracle 的比值；另看权重 L1 距离、
条件数，以及因子强度、样本量 T 两个维度上"设定错一格"的代价。
所有方法吃同一批样本、同一真值；结果写 public/images/<slug>/results.json。
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "pca-factor-portfolio-allocation-misspecification"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261219

N = 40            # 资产数
K_TRUE = 4        # 真因子数
T = 120           # 训练样本（天数）
REPS = 300        # 重复次数
FAC_STRENGTH = 1.0  # 因子载荷强度
PSI = 0.5         # 特质方差基准


def make_data(rng, n, k, T, fac=FAC_STRENGTH):
    """生成因子模型样本，返回 (R (T,n), 真协方差 Sigma (n,n))。"""
    B = rng.normal(0, fac, size=(n, k))          # 载荷 (n,k)
    F = rng.standard_normal(size=(T, k))         # 因子收益
    psi = PSI * np.linspace(0.5, 1.5, n)         # 异质特质方差
    E = rng.standard_normal(size=(T, n)) * np.sqrt(psi)
    R = F @ B.T + E
    Sigma = B @ B.T + np.diag(psi)
    return R, Sigma


def gmv(sigma):
    """满仓、可卖空的全局最小方差组合：w = Sigma^-1 1 / (1' Sigma^-1 1)。"""
    n = sigma.shape[0]
    ones = np.ones(n)
    try:
        inv1 = np.linalg.solve(sigma, ones)
    except np.linalg.LinAlgError:
        return None, float("inf")
    denom = ones @ inv1
    if not np.isfinite(denom) or abs(denom) < 1e-12:
        return None, float("inf")
    w = inv1 / denom
    return w, float(w @ sigma @ w)


def pca_cov(R, K, fill_noise=True):
    """PCA 截断协方差：取前 K 个特征方向，丢弃方向用平均残余方差补满秩。"""
    n = R.shape[1]
    X = R - R.mean(axis=0)
    C = X.T @ X / (len(R) - 1)
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(-vals)
    vals, vecs = vals[order], vecs[:, order]
    K = min(K, n)
    if fill_noise:
        resid = vals[K:].mean() if K < n else 0.0
        cov = vecs[:, :K] @ np.diag(np.maximum(vals[:K] - resid, 0.0) + resid) @ vecs[:, :K].T
        cov += resid * (np.eye(n) - vecs[:, :K] @ vecs[:, :K].T)
        cov = (cov + cov.T) / 2
        return cov
    else:
        return vecs[:, :K] @ np.diag(vals[:K]) @ vecs[:, :K].T


def batch():
    rng = np.random.default_rng(SEED)
    Ks = [1, 2, 3, 4, 6, 8, 12, 20, 40]
    # 主实验：各 K 的样本外组合方差 / oracle
    ratio = {str(k): [] for k in Ks}
    wdist = {str(k): [] for k in Ks}
    cond_sample = []
    rs = []
    for _ in range(REPS):
        R, Sigma = make_data(rng, N, K_TRUE, T)
        w_or, _ = gmv(Sigma)
        v_or = float(w_or @ Sigma @ w_or)   # 统一用真 Sigma 评估
        C_samp = np.cov(R, rowvar=False)
        cond_sample.append(float(np.linalg.cond(C_samp)))
        # 样本协方差：权重在真 Sigma 下的风险
        w_s, _ = gmv(C_samp)
        rs.append(float((w_s @ Sigma @ w_s) / v_or))
        for k in Ks:
            cov = pca_cov(R, k, fill_noise=True)
            w, _ = gmv(cov)
            ratio[str(k)].append(float((w @ Sigma @ w) / v_or))
            wdist[str(k)].append(float(np.linalg.norm(w - w_or, 1)))
    out = {
        "K": Ks,
        "ratio_pca": {k: float(np.mean(v)) for k, v in ratio.items()},
        "ratio_sample": float(np.mean(rs)),
        "wdist_pca": {k: float(np.mean(v)) for k, v in wdist.items()},
        "cond_sample": float(np.median(cond_sample)),
        "cond_sample_p90": float(np.percentile(cond_sample, 90)),
    }

    # 奇异对照：低秩不补噪声对角，直接求 GMV
    sing = {"K": [], "ratio": [], "weight_l1": [], "cond": []}
    rng3 = np.random.default_rng(SEED + 222)
    for k in [2, 4, 8, 20, 40]:
        ratios, wls, conds = [], [], []
        for _ in range(REPS):
            R, Sigma = make_data(rng3, N, K_TRUE, T)
            w_or, _ = gmv(Sigma)
            v_or = float(w_or @ Sigma @ w_or)
            cov = pca_cov(R, k, fill_noise=False)
            conds.append(float(np.linalg.cond(cov)))
            w, _ = gmv(cov)
            if w is None:
                ratios.append(1e6); wls.append(1e6)
            else:
                ratios.append(float((w @ Sigma @ w) / v_or))
                wls.append(float(np.linalg.norm(w, 1)))
        sing["K"].append(k)
        sing["ratio"].append(float(np.median(ratios)))
        sing["weight_l1"].append(float(np.median(wls)))
        sing["cond"].append(float(np.median(conds)))

    # 样本量扫描：K 正确(4) vs K 错(1) vs 样本协方差，T 变化
    Ts = [20, 40, 80, 120, 240, 480]
    tscan = {"T": [], "k4": [], "k1": [], "sample": []}
    for Tt in Ts:
        r4, r1, rsp = [], [], []
        rng4 = np.random.default_rng(SEED + 3000 + Tt)
        for _ in range(REPS):
            R, Sigma = make_data(rng4, N, K_TRUE, Tt)
            w_or, _ = gmv(Sigma)
            v_or = float(w_or @ Sigma @ w_or)
            w4, _ = gmv(pca_cov(R, 4, True))
            w1, _ = gmv(pca_cov(R, 1, True))
            wsp, _ = gmv(np.cov(R, rowvar=False))
            r4.append(float((w4 @ Sigma @ w4) / v_or))
            r1.append(float((w1 @ Sigma @ w1) / v_or))
            rsp.append(float((wsp @ Sigma @ wsp) / v_or))
        tscan["T"].append(Tt)
        tscan["k4"].append(float(np.mean(r4)))
        tscan["k1"].append(float(np.mean(r1)))
        tscan["sample"].append(float(np.mean(rsp)))

    # 因子强度扫描：fac 变化，K 正确 vs K=1
    fscan = {"fac": [], "k4": [], "k1": []}
    for fac in [0.3, 0.5, 1.0, 1.5, 2.0]:
        r4, r1 = [], []
        rng5 = np.random.default_rng(SEED + 5000 + int(fac * 100))
        for _ in range(REPS):
            R, Sigma = make_data(rng5, N, K_TRUE, T, fac=fac)
            w_or, _ = gmv(Sigma)
            v_or = float(w_or @ Sigma @ w_or)
            w4, _ = gmv(pca_cov(R, 4, True))
            w1, _ = gmv(pca_cov(R, 1, True))
            r4.append(float((w4 @ Sigma @ w4) / v_or))
            r1.append(float((w1 @ Sigma @ w1) / v_or))
        fscan["fac"].append(fac)
        fscan["k4"].append(float(np.mean(r4)))
        fscan["k1"].append(float(np.mean(r1)))

    return dict(
        main=out, singular=sing, tscan=tscan, fscan=fscan,
        meta=dict(seed=SEED, N=N, K_TRUE=K_TRUE, T=T, REPS=REPS,
                  fac=FAC_STRENGTH, psi=PSI),
    )


def make_figures(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    m = res["main"]

    # fig1: 因子数 K 扫描
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(m["K"], [m["ratio_pca"][str(k)] for k in m["K"]], "o-", color="#2f8f5b", label="PCA 截断（补噪声）")
    ax.axhline(m["ratio_sample"], color="#b04a4a", ls="--", lw=1.4, label="样本协方差")
    ax.axhline(1.0, color="black", ls=":", lw=1.2, label="oracle = 1")
    ax.axvline(4, color="gray", ls=":", lw=1)
    ax.set_xlabel("PCA 保留的因子数 K（真值 K=4）")
    ax.set_ylabel("样本外组合方差 / oracle")
    ax.set_title("K 选在真值附近最好，选过头逐渐吃掉样本协方差的病态")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_K_scan.png"), dpi=140); plt.close(fig)

    # fig2: 权重 L1 距离
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(m["K"], [m["wdist_pca"][str(k)] for k in m["K"]], "o-", color="#3b6ea8")
    ax.axvline(4, color="gray", ls=":", lw=1)
    ax.set_xlabel("PCA 保留的因子数 K")
    ax.set_ylabel("与 oracle 权重的 L1 距离")
    ax.set_title("方差比接近 1，不等于权重学对了")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_wdist.png"), dpi=140); plt.close(fig)

    # fig3: 奇异对照
    s = res["singular"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(s["K"], s["ratio"], "o-", color="#b04a4a", label="方差比（中位数）")
    ax.axhline(1.0, color="black", ls=":", lw=1.2)
    ax.set_xlabel("保留因子数 K（不补噪声对角）")
    ax.set_ylabel("样本外方差 / oracle")
    ax.set_yscale("symlog")
    ax.set_title("低秩协方差不补噪声项：K<N 时 GMV 直接失效")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_singular.png"), dpi=140); plt.close(fig)

    # fig4: 样本量扫描
    t = res["tscan"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(t["T"], t["k4"], "^-", color="#2f8f5b", label="PCA K=4（对）")
    ax.plot(t["T"], t["k1"], "o-", color="#c98a2b", label="PCA K=1（欠拟合）")
    ax.plot(t["T"], t["sample"], "s--", color="#b04a4a", label="样本协方差")
    ax.axhline(1.0, color="black", ls=":", lw=1.2)
    ax.set_xscale("log")
    ax.set_xlabel("训练样本量 T")
    ax.set_ylabel("样本外方差 / oracle")
    ax.set_title("小样本惩罚设定错误，大样本也不自动原谅欠拟合")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_T_scan.png"), dpi=140); plt.close(fig)

    # fig5: 因子强度扫描
    f = res["fscan"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(f["fac"], f["k4"], "^-", color="#2f8f5b", label="PCA K=4（对）")
    ax.plot(f["fac"], f["k1"], "o-", color="#b04a4a", label="PCA K=1（欠拟合）")
    ax.axhline(1.0, color="black", ls=":", lw=1.2)
    ax.set_xlabel("因子载荷强度")
    ax.set_ylabel("样本外方差 / oracle")
    ax.set_title("因子越弱，欠拟合的代价越被噪声淹没")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_fac_scan.png"), dpi=140); plt.close(fig)


def main():
    res = batch()
    make_figures(res)
    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
```


## 参考文献

- Jolliffe, I. T. (1982), Discarding Variables in a Principal Component Analysis, *Applied Statistics* 31(1).
- Ledoit, O. 与 Wolf, M. (2004), A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices, *Journal of Multivariate Analysis* 88(2).
- Markowitz, H. M. (1952), Portfolio Selection, *Journal of Finance* 7(1).
- Bai, J. 与 Ng, S. (2002), Determining the Number of Factors in Approximate Factor Models, *Econometrica* 70(1).
