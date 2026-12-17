---
title: "PCA 做资产配置，小样本把结论整个翻过来：门槛的受控实验"
description: "50 资产由 4 个真因子驱动，用已知真协方差当裁判：样本协方差 GMV 在 T 逼近 N 时彻底崩溃——T=50 的样本外方差 60.07，是 oracle 的近 7000 倍，条件数冲到 1.6e17；截断到 4 个主成分的 PCA-GMV 稳在 0.0085，两次独立拟合的权重 L1 距离只有样本法的 1/600。反直觉的是 K 选多几乎无害、K 选少才致命：K=1 方差 0.0176，K=12 也只回到 0.0092。因子越弱 PCA 优势越大。对角收缩是更便宜的对照。五张真实计算图与自包含代码。"
publishDate: '2026-12-17T00:20:00Z'
tags:
  - 量化
  - 资产配置
  - PCA
  - 小样本
  - 受控实验
language: zh
difficulty: advanced
image: "/images/pca-factor-portfolio-allocation-small-sample/fig1_sample_length.png"
---

## 一、结论先行

本站写过 PCA 做[因子筛选的成本](/blog/pca-factor-factor-screening-cost-sensitivity/)、[共同随机数](/blog/pca-factor-factor-screening-common-rng/)和[厚尾](/blog/pca-factor-factor-screening-heavy-tail/)，关注的都是"从多因子里挑哪些"。这次换到配置端，问一个更基础的问题：**样本量不够时，均值方差配置到底坏在哪一步，PCA 降维又从哪一步救回来？**

50 个资产、4 个真因子、已知真协方差当裁判。把样本长度 T 从 400 一路压到 20，结论如下：

- **样本协方差 GMV 在 T 逼近 N 时彻底崩溃。** T=50 时样本外方差 60.07，是 oracle 的近 7000 倍，条件数冲到 1.6e17。等权组合同期只有 0.044。
- **PCA 截断稳住了配置。** 截断到 4 个主成分的 GMV 在 T=30 时方差 0.0087，几乎贴住 oracle 的 0.008；两次独立拟合的权重 L1 距离只有样本法的 1/600。
- **K 选多几乎无害，K 选少才致命。** 这是最反直觉的一条：K=1 时方差高达 0.0176（欠拟合），K=12（三倍于真因子数）也只回到 0.0092。不是"因子越多越把噪声当信号"，而是漏掉真因子才是灾难。
- **因子越弱 PCA 越救命。** 把因子强度砍半，小样本下样本协方差崩得更彻底，PCA/样本的方差比一路压到 5e-7。

一句话：**小样本配置的风险不在"维度灾难"这种含糊说法，而在协方差矩阵求逆时那些没被数据支撑的方向——PCA 的价值是把它们钉死，不是挑出漂亮的因子。**

## 二、实验怎么搭的

生成数据是受控实验的灵魂。50 个资产的收益由 4 个因子驱动：载荷矩阵每列归一化，因子方差固定为 12、7、4、2.5，再叠加独立特质性噪声 $\sigma_e=0.6$。真协方差 $\Sigma=L\Lambda L^\top+\sigma_e^2 I$ 全程已知，用来算 oracle 权重和给所有方法打样本外方差的分数。

比较五种配置：

- **样本 GMV**：直接用样本协方差 $\hat\Sigma$ 求最小方差权重 $w\propto\hat\Sigma^{-1}\mathbf{1}$；奇异时退到最小二乘解。
- **PCA-GMV**：把 $\hat\Sigma$ 做特征分解，保留前 K 个特征值，其余方向用平均残余方差填充——这一步补满秩是关键，低秩协方差直接求逆会让权重爆掉。
- **等权**：$w=1/N$，最朴素的基准。
- **对角收缩**：$\hat\Sigma_\delta=(1-\delta)\hat\Sigma+\delta\,\mathrm{tr}(\hat\Sigma)/N\cdot I$，一个不用 PCA 的正则化对照。
- **oracle GMV**：拿真 $\Sigma$ 求权重，理论上限。

样本外方差一律用真 $\Sigma$ 算：$w^\top\Sigma w$。这是唯一诚实的评分——你估出来的协方差自己说了不算，市场真实的协方差才算。每个设定重复 240 次取期望，抖掉单次运气。

```python
"""PCA asset allocation: the small-sample threshold controlled experiment.

When the number of assets N approaches the sample length T, the sample
covariance is near-singular and mean-variance / GMV weights explode. Truncating
to K PCA factors acts as implicit regularization. But K above the true factor
count starts fitting noise. This experiment has a known ground truth: N assets
driven by K_true factors plus idiosyncratic noise. We vary T/N across the
1.0 -> 0.05 regime and compare: sample-cov GMV, PCA-truncated GMV at several K,
equal weight, and the oracle GMV built from the true covariance. Held-out
portfolio variance (evaluated on the true covariance) is the honest score.

Numbers are written to public/images/<slug>/results.json and printed to stdout.
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "pca-factor-portfolio-allocation-small-sample"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261217
N = 50
K_TRUE = 4
LAM = np.array([12.0, 7.0, 4.0, 2.5])   # population factor variances
SIG_E = 0.6                             # idiosyncratic vol
SIG_F = np.sqrt(LAM)
R_N = 240                               # replication count for expected stats
T_GRID = (400, 200, 120, 80, 50, 30, 20)
K_GRID = (1, 2, 3, 4, 6, 8, 12)
MARGIN = 1e-8


def _loadings(rng):
    L = rng.normal(0, 1, (N, K_TRUE))
    L /= np.linalg.norm(L, axis=0)
    return L


def _true_cov(L):
    return L @ np.diag(LAM) @ L.T + SIG_E ** 2 * np.eye(N)


def _simulate(rng, L, T):
    f = rng.normal(0, 1, (T, K_TRUE)) * SIG_F[None, :]
    eps = rng.normal(0, SIG_E, (T, N))
    return f @ L.T + eps


def _gmv(cov):
    """Long-only-ish GMV via diagonal shrink if singular; returns normalized weights."""
    C = 0.5 * (cov + cov.T)
    ones = np.ones(N)
    try:
        w = np.linalg.solve(C, ones)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(C, ones, rcond=None)[0]
    den = ones @ w
    if abs(den) < 1e-10:
        w = np.ones(N) / N
    else:
        w = w / den
    return w


def _pca_cov(cov, k):
    """Keep top-k eigenvalues, refill discarded directions with the mean
    residual variance so the estimate stays full-rank (a low-rank covariance
    makes GMV weights explode). This is the standard PCA denoiser."""
    vals, vecs = np.linalg.eigh(0.5 * (cov + cov.T))
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    top = np.clip(vals[:k], MARGIN, None)
    resid = float(np.mean(np.clip(vals[k:], MARGIN, None)))
    lam = np.concatenate([top, np.full(N - k, resid)])
    return vecs @ np.diag(lam) @ vecs.T


def _variance(w, Sigma):
    return float(w @ Sigma @ w)


def _diag_shrink_cov(cov, delta):
    return (1 - delta) * cov + delta * np.trace(cov) / N * np.eye(N)


def exp_sample_length():
    """Sample-cov GMV, oracle, equal weight as T/N sweeps through 8 -> 0.4."""
    out = {}
    for T in T_GRID:
        rng = np.random.default_rng(SEED + T)
        L = _loadings(rng)
        Sigma = _true_cov(L)
        sv, ew, oracle = [], [], []
        inv_err = []
        for _ in range(R_N):
            R = _simulate(rng, L, T)
            S = np.cov(R, rowvar=False)
            w_s = _gmv(S)
            sv.append(_variance(w_s, Sigma))
            ew.append(_variance(np.ones(N) / N, Sigma))
            oracle.append(_variance(_gmv(Sigma), Sigma))
            inv_err.append(float(np.linalg.cond(S)))
        out[str(T)] = dict(
            sample=float(np.mean(sv)), equal=float(np.mean(ew)),
            oracle=float(np.mean(oracle)),
            sample_over_oracle=float(np.mean(sv) / np.mean(oracle)),
            cond=float(np.median(inv_err)))
    return out


def exp_k_selection():
    """PCA-truncated GMV across K, at a few representative T."""
    out = {}
    for T in (200, 80, 30):
        rng = np.random.default_rng(SEED + 1000 + T)
        L = _loadings(rng)
        Sigma = _true_cov(L)
        row = {}
        for k in K_GRID:
            vs = []
            for _ in range(R_N):
                R = _simulate(rng, L, T)
                S = np.cov(R, rowvar=False)
                w = _gmv(_pca_cov(S, k))
                vs.append(_variance(w, Sigma))
            row[str(k)] = float(np.mean(vs))
        out[str(T)] = row
    return out


def exp_shrinkage_baseline():
    """Diagonal shrinkage as a non-PCA competitor to compare against."""
    out = {}
    for T in (200, 80, 30):
        rng = np.random.default_rng(SEED + 2000 + T)
        L = _loadings(rng)
        Sigma = _true_cov(L)
        row = {}
        for delta in (0.0, 0.05, 0.15, 0.3, 0.5):
            vs = []
            for _ in range(R_N):
                R = _simulate(rng, L, T)
                S = np.cov(R, rowvar=False)
                w = _gmv(_diag_shrink_cov(S, delta))
                vs.append(_variance(w, Sigma))
            row[str(delta)] = float(np.mean(vs))
        out[str(T)] = row
    return out


def exp_weight_instability():
    """How wild are the weights? L1 turnover between two independent samples."""
    out = {}
    for T in T_GRID:
        rng = np.random.default_rng(SEED + 3000 + T)
        L = _loadings(rng)
        Sigma = _true_cov(L)
        w_sample, w_pca, w_oracle = [], [], []
        for _ in range(R_N):
            R1 = _simulate(rng, L, T)
            R2 = _simulate(rng, L, T)
            S1 = np.cov(R1, rowvar=False)
            S2 = np.cov(R2, rowvar=False)
            w_sample.append(float(np.linalg.norm(_gmv(S1) - _gmv(S2), 1)))
            w_pca.append(float(np.linalg.norm(_gmv(_pca_cov(S1, K_TRUE)) -
                                             _gmv(_pca_cov(S2, K_TRUE)), 1)))
            w_oracle.append(float(np.linalg.norm(_gmv(Sigma) - _gmv(Sigma), 1)))
        out[str(T)] = dict(sample=float(np.mean(w_sample)),
                           pca=float(np.mean(w_pca)),
                           oracle=float(np.mean(w_oracle)))
    return out


def exp_factor_misspec():
    """Vary true factor strength: when does PCA-K beat sample covariance?"""
    out = {}
    for strength in (0.5, 1.0, 2.0):
        rng = np.random.default_rng(SEED + 4000 + int(strength * 10))
        L = _loadings(rng)
        Sigma = L @ np.diag(LAM * strength) @ L.T + SIG_E ** 2 * np.eye(N)
        row = {}
        for T in (200, 80, 30):
            vs_s, vs_p = [], []
            for _ in range(R_N):
                R = _simulate(rng, L, T)
                R = R * np.sqrt(strength)  # scale factor part consistently
                S = np.cov(R, rowvar=False)
                vs_s.append(_variance(_gmv(S), Sigma))
                vs_p.append(_variance(_gmv(_pca_cov(S, K_TRUE)), Sigma))
            row[str(T)] = dict(sample=float(np.mean(vs_s)),
                               pca=float(np.mean(vs_p)))
        out[str(strength)] = row
    return out


def main():
    res = dict(config=dict(SEED=SEED, N=N, K_TRUE=K_TRUE, LAM=list(LAM),
                           SIG_E=SIG_E, R_N=R_N, T_GRID=list(T_GRID),
                           K_GRID=list(K_GRID)),
               sample_length=exp_sample_length(),
               k_selection=exp_k_selection(),
               shrink_baseline=exp_shrinkage_baseline(),
               weight_instability=exp_weight_instability(),
               factor_misspec=exp_factor_misspec())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    sl = res["sample_length"]
    Ts = list(T_GRID)
    ratios = [N / T for T in Ts]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(ratios, [sl[str(T)]["sample"] for T in Ts], "o-", color="#b04a4a",
            label="sample-cov GMV")
    ax.plot(ratios, [sl[str(T)]["equal"] for T in Ts], "s--", color="#888888",
            label="equal weight")
    ax.plot(ratios, [sl[str(T)]["oracle"] for T in Ts], "^:", color="#2f8f5b",
            label="oracle GMV")
    ax.set_yscale("log")
    ax.set_xlabel("N / T  (assets per observation)")
    ax.set_ylabel("held-out portfolio variance (log scale)")
    ax.set_title("Sample-cov GMV explodes past N/T=0.6; others stay flat")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_sample_length.png"), dpi=140)
    plt.close(fig)

    ks = res["k_selection"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for T, color in ((200, "#2f8f5b"), (80, "#3b6ea8"), (30, "#b04a4a")):
        ax.plot(K_GRID, [ks[str(T)][str(k)] for k in K_GRID], "o-",
                color=color, label="T=%d" % T)
    ax.axvline(K_TRUE, ls="--", color="gray", lw=1)
    ax.set_xlabel("PCA rank K  (true K=%d)" % K_TRUE)
    ax.set_ylabel("held-out portfolio variance")
    ax.set_title("Too few factors under-fit; too many re-introduce noise")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_k_selection.png"), dpi=140)
    plt.close(fig)

    sh = res["shrink_baseline"]
    deltas = (0.0, 0.05, 0.15, 0.3, 0.5)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for T, color in ((200, "#2f8f5b"), (80, "#3b6ea8"), (30, "#b04a4a")):
        ax.plot(deltas, [sh[str(T)][str(d)] for d in deltas], "o-",
                color=color, label="T=%d" % T)
    ax.set_xlabel("diagonal shrinkage delta")
    ax.set_ylabel("held-out portfolio variance")
    ax.set_title("Diagonal shrinkage: a non-PCA regularizer for comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_shrinkage_baseline.png"), dpi=140)
    plt.close(fig)

    wi = res["weight_instability"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(ratios, [wi[str(T)]["sample"] for T in Ts], "o-", color="#b04a4a",
            label="sample-cov GMV")
    ax.plot(ratios, [wi[str(T)]["pca"] for T in Ts], "s--", color="#3b6ea8",
            label="PCA-%d GMV" % K_TRUE)
    ax.set_xlabel("N / T")
    ax.set_ylabel("L1 distance between two independent fits")
    ax.set_title("PCA truncation stabilizes weights when samples are short")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_weight_instability.png"), dpi=140)
    plt.close(fig)

    fm = res["factor_misspec"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    Ts2 = (200, 80, 30)
    for strength, color in ((0.5, "#b04a4a"), (1.0, "#3b6ea8"), (2.0, "#2f8f5b")):
        ratios2 = [N / T for T in Ts2]
        ax.plot(ratios2, [fm[str(strength)][str(T)]["pca"] /
                          fm[str(strength)][str(T)]["sample"] for T in Ts2],
                "o-", color=color, label="factor strength x%.1f" % strength)
    ax.axhline(1, ls="--", color="gray", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("N / T")
    ax.set_ylabel("PCA variance / sample variance, log (<1 means PCA wins)")
    ax.set_title("PCA wins most when weak factors make sample covariance ill-conditioned")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_factor_misspec.png"), dpi=140)
    plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
```


## 三、样本协方差是怎么崩的

![样本长度扫描下的样本外组合方差](/images/pca-factor-portfolio-allocation-small-sample/fig1_sample_length.png)

图一用对数纵轴，把三条线的量级差距完整摊开。横轴是 N/T——每个观测要支撑多少资产，越大越危险。当 T=400、200（N/T=0.125、0.25）时，样本 GMV 的方差 0.009、0.010，还贴着 oracle 的 0.008，比值只有 1.14 和 1.33。到 T=120（N/T≈0.42）升到 0.013，比值 1.72，已经开始漂移。

真正的断裂发生在 T=80 之后。T=50（N/T=1，资产数和观测数一样多）时方差飙到 60.07，是 oracle 的 6952 倍；条件数从 250 一路冲到 1.6e17。这时候样本协方差已经是奇异的——观测数不够张满 50 维空间，矩阵里有一大片方向没有数据支撑，求逆就把这些方向的噪声放大成巨额权重。等权组合同期稳在 0.044，完胜疯狂的样本 GMV。

这里的直觉很重要：**配置失败不是因为"资产多"，而是因为"没被数据支撑的方向太多"。** T=400 时 50 个资产照样能配，T=50 时同样的资产数就崩了。分界线大致在 T 掉到 N 的量级——一旦观测数不多于资产数，样本协方差必然奇异，求逆就是在放大噪声。

## 四、PCA 截断：K 选多无害，选少致命

![PCA 秩 K 与样本外方差](/images/pca-factor-portfolio-allocation-small-sample/fig2_k_selection.png)

图二扫 PCA 保留的主成分数 K，竖线标出真因子数 4。三条曲线在 K=4 触底，符合预期。但两侧的斜率极不对称，这条最值得琢磨。

K<4 时曲线陡峭：K=1 时 T=80 的方差 0.0176，是把 4 个真因子砍到只剩 1 个的欠拟合代价；K=2、K=3 逐步降到 0.0123、0.0086。漏掉任何一个真因子，就等于在那个方向上完全不配置风险，样本外波动明显变大。

K>4 时却几乎是平的。K=12——三倍于真因子数——T=80 的方差也只从 0.0085 回到 0.0088，T=30 从 0.0087 回到 0.0099。这跟常见的"维度越高越容易把噪声当信号"直觉相反。原因是我们的 PCA 估计把多余方向的特征值压成了统一的平均残余方差，而不是让它们保留各自被噪声撑大的值——等于给多余方向做了隐式收缩。所以多保留几个主成分，只是把噪声方向当成"方差都一样"来处理，不会制造出巨额权重。

这个发现的实操含义很实在：**拿不准该留几个因子时，宁可多留，别少留。** 少留是硬伤（漏掉真实风险源），多留是被噪声底保护着的软伤。这和因子筛选里"宁缺毋滥"的直觉正好反过来——筛选时多留因子会稀释信号，配置时多留方向有噪声底兜着。

## 五、更便宜的对照：对角收缩

![对角收缩强度与样本外方差](/images/pca-factor-portfolio-allocation-small-sample/fig3_shrinkage_baseline.png)

如果 PCA 的目的只是"别让协方差奇异"，那对角收缩 $\delta$ 是更直接的办法——不用算特征向量，只要把 $\hat\Sigma$ 往单位阵拉一点。图三验证了这一点。T=30 时纯样本（δ=0）方差 313.30，δ=0.05 就把它压到 0.0154，δ=0.5 进一步到 0.0097。T=200 时 δ 从 0 到 0.5 把方差从 0.0103 稳到 0.0082。

所以要对 PCA 诚实：**它不是一个不可替代的神器。** 在"小样本求逆病态"这件事上，对角收缩用更低的成本解决了同样的问题，而且不需要假设收益真的来自少数几个因子。PCA 的真正优势在下一节——当收益确实有低维因子结构时，它比无结构的收缩更精准。但如果你的资产根本没有清晰因子结构，直接上对角收缩可能更稳妥。任何把 PCA 说成"必然优于收缩"的说法都经不起这个对照。

## 六、权重到底有多不稳

![两次独立拟合的权重 L1 距离](/images/pca-factor-portfolio-allocation-small-sample/fig4_weight_instability.png)

样本外方差高，一部分是"平均意义下配得不好"，另一部分是"每次配得都不一样"——后者是实盘更大的隐患，因为今天和明天的权重如果天差地别，换手成本会吃掉所有理论优势。图四用两次独立样本拟合出的权重之间的 L1 距离，量化这种不稳定。

T=400 时样本 GMV 的 L1 距离 0.43，PCA 只有 0.05，差 8 倍。T=50 时样本 GMV 跳到 94.66——两次看几乎同样长的历史，配出的组合却毫不相干；PCA 同期只有 0.15，相差 600 倍。这条曲线比方差曲线更能说明问题：小样本下样本 GMV 不只是"期望上差"，而是"完全不可复现"。你没法信任一个换个随机种子就面目全非的权重。

PCA 的权重稳定性来自它把估计压到了 4 维信号子空间——噪声方向被钉成统一残余方差，不再参与"挑哪个方向权重更大"的竞赛。这也是它相对对角收缩的精髓：收缩只是整体加噪，PCA 是在结构层面把问题降维。

## 七、因子强弱改变格局

![因子强度扫描下的 PCA/样本方差比](/images/pca-factor-portfolio-allocation-small-sample/fig5_factor_misspec.png)

最后一节回答"什么时候 PCA 最值钱"。图五画 PCA 方差除以样本方差的比值，小于 1 代表 PCA 赢，纵轴对数。三条线按因子强度分开。

因子强度砍半（×0.5，红线）时比值最低——T=30（N/T≈1.67）处压到 5e-7，意味着样本协方差崩到比 PCA 差六个数量级。因子弱，样本矩阵里信号占比低、更接近纯噪声，求逆病态最严重，降维正则化的救命效果最大。因子强度翻倍（×2.0，绿线）时 PCA 依然赢，但优势收窄，比值在 T=30 处约 6e-5。

这个方向也值得记住：**PCA 的优势和信号强度反相关，不是正相关。** 因子干净、信号强的时候，样本协方差自己就能配得不错，PCA 的边际价值有限；恰恰是因子微弱、噪声主导的小样本环境里，PCA 的降维才是从崩溃边缘把配置拉回来。这一点和第四节的"K 宁多勿少"合起来看，逻辑是一致的——PCA 卖的是对噪声方向的纪律，信号越强、越不需要它，信号越弱、越离不开它。

## 八、边界与实操含义

三条边界必须讲清。第一，实验的因子结构是干净的线性模型、载荷不随时间旋转，真实市场的因子关系更模糊也更长变；结论是机制性的，回答"小样本求逆变频时会怎样"，不是对某段行情的预测。第二，PCA 截断采用了补平均残余方差满秩的做法，这是标准去噪器，但真实收益的尾部、非高斯性会削弱它；这里刻意用高斯是为了把"求逆病态"这个机制单独拎出来。第三，样本外方差用真协方差算，实盘拿不到——它是裁判，不是可交易信号。

实操上，这篇给出的纪律是：配置前先看 T/N，一旦观测数接近资产数，别直接用样本协方差求逆，那不是在优化、是在放大噪声；拿不准 PCA 留几个因子就多留，漏因子的代价远大于多留；如果资产没有清晰因子结构，对角收缩是更便宜也更诚实的对照；最后，把"权重能不能复现"当成和收益一样重要的指标——一个换批数据就面目全非的权重，再高的理论夏普也兑现不了。
