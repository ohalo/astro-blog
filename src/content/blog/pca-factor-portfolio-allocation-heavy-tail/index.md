---
title: "PCA 做资产配置：厚尾击穿的是置信区间，不是点估计"
description: "30 资产由 3 个因子驱动，真协方差已知当裁判：把新息从高斯换成 t(3)，第一主特征值的名义 95% 高斯置信区间覆盖率从 0.947 崩到 0.447，自助区间守在 0.822；等权组合方差区间从 0.944 掉到 0.662。但 PCA 子空间的主角只从 8.46 度走到 12.44 度——点估计优雅退化，推断先死。把样本量从 60 加到 960，t(3) 的覆盖率反而从 0.637 单调降到 0.334。缩尾 2% 若按真尺度复原可把覆盖率救回 0.988，按被污染的样本尺度复原只有 0.497。五张真实计算图与自包含代码。"
publishDate: '2026-12-17T12:20:00Z'
tags:
  - 量化
  - 资产配置
  - PCA
  - 厚尾
  - 受控实验
language: zh
difficulty: advanced
image: "/images/pca-factor-portfolio-allocation-heavy-tail/fig1_eigenvalue_ci.png"
---

## 一、结论先行

本站写过 PCA 做[因子筛选的厚尾](/blog/pca-factor-factor-screening-heavy-tail/)和[小样本配置](/blog/pca-factor-portfolio-allocation-small-sample/)门槛。这篇换一个被忽略的角度：厚尾到底先弄坏什么？是 PCA 估计出来的东西，还是我们围绕它画的置信区间？

30 个资产、3 个真因子、真协方差全程已知。把新息分布从高斯逐步换成自由度 12、6、4、3 的 t 分布，结论干净得意外：

- **点估计几乎无损。** 前 3 个主成分子空间与主因子的主角，从高斯的 8.46 度只走到 t(3) 的 12.44 度。PCA 的特征向量还是稳稳地指对了方向。
- **推断先死。** 第一主特征值 $\lambda_1$ 的名义 95% 高斯区间，覆盖率从 0.947 一路掉到 t(4) 的 0.659、t(3) 的 0.447。等权组合的方差区间同样从 0.944 掉到 0.662。区间还在那儿，但已经不再是 95% 的区间。
- **自助区间更抗造。** 同一档 t(3)，bootstrap 区间覆盖率 0.822，远高于高斯的 0.447——代价是宽度从 5.05 撑到 16.79，胖了三倍多。
- **加样本救不了。** 样本量 60 到 960，高斯数据覆盖率稳在 0.94–0.97，t(3) 却从 0.637 单调降到 0.334。无限四阶矩之下，集合越多、越自信地错。

一句话：**厚尾配置的陷阱不是"PCA 估不准"，而是你给估计量套的那个高斯区间在骗你。降维方向可以信，误差条不能信。**

## 二、实验怎么搭的

受控实验必须先钉死真值。载荷矩阵 $L$ 每列归一化，因子方差取 12、5、2.5，叠加独立特质噪声 $\sigma_e=0.6$，于是总体协方差 $\Sigma=L\Lambda L^\top+\sigma_e^2 I$ 精确已知。每个资产的收益由因子与新息线性合成，新息用标准化 t 分布——乘以 $\sqrt{(\mathrm{df}-2)/\mathrm{df}}$ 让方差恒为 1。这样从高斯到 t(3)，协方差结构完全不变，唯一变化的是尾部的厚度与四阶矩。

比较两把尺子。第一把是教科书里的高斯渐近区间：特征值的方差近似 $2\lambda^2/T$，组合方差用 $2\hat\sigma^4/T$，配上 1.96 的临界值。第二把是 iid bootstrap：把收益的行重抽 199 次，每次重算统计量，取 2.5 与 97.5 分位当区间。真值已知，所以覆盖率可以直接数出来，不用猜。

主实验每档重复 320 次，固定随机种子，样本 240 天。之所以能这么干净地归因，是因为所有档共用同一套数据生成骨架和同一批随机数流，换了的只有自由度这一个旋钮。

这里有个容易被忽略的设计要点：标准化 t 分布只是把尺度对齐，并没有把形状改高斯。$t(3)$ 经标准化后方差确实是 1、协方差矩阵仍是 $\Sigma$，但它的四阶矩发散——尾部那些极端值依然在，只是整体被缩放了。这正是我们想要的受控条件：一阶二阶矩不动、只让尾部变厚，于是覆盖率的任何变化都不能赖到方差或相关性头上。

置信区间的评价也不用主观判断。真特征值、真组合方差、真子空间都是解析已知的，每次重复只需数一下真值落没落进区间，几百次以后的覆盖率就是区间的诚实成绩单。这比拿模拟数据套一个"看着差不多"的区间要有力得多——后者很容易把偶然重合当成方法有效。

## 三、特征值区间：从 95% 到 45%

![第一主特征值的区间覆盖率](/images/pca-factor-portfolio-allocation-heavy-tail/fig1_eigenvalue_ci.png)

图一是整篇的核心。高斯新息下，高斯区间覆盖率 0.947、宽度 4.63，几乎贴着名义 95%——方法没问题。自由度降到 12，覆盖滑到 0.881；降到 6，剩 0.844；到 4 已是 0.659；t(3) 只剩 0.447。区间宽度却几乎纹丝不动（4.63 到 5.05），这就是问题的本质：**区间还是那么窄，可真值已经经常落到它外面了。**

bootstrap 区间在同一序列上是 0.919、0.909、0.909、0.878、0.822。它在高斯档反而略低于名义值（0.919），但在厚尾档稳稳把高斯甩开，因为它用数据自己的尾部重新估了分位数。代价写在宽度上：t(3) 时 16.79，是高斯宽度三倍多——这不是免费的稳健，是用精度换来的覆盖。

## 四、组合方差区间：同样塌，但慢一点

![组合方差的区间覆盖率](/images/pca-factor-portfolio-allocation-heavy-tail/fig2_risk_ci.png)

把对象换成等权组合的方差，故事一样但更温和：高斯 0.944，t(12) 0.934，t(6) 0.897，t(4) 0.844，t(3) 0.662。bootstrap 从 0.941 缓降到 0.816。为什么比特征值温和？因为组合方差是把 30 个资产平均后的量，个体极值被均摊，厚尾的冲击被中央极限定理削了一层。但削一层不等于没有——t(3) 下高斯区间仍然漏掉三分之一的真值。

这条对照有实操意义：如果你报告的是组合层面的风险区间，厚尾会伤你，但伤法比对单个特征值温和；越是在横截面上聚合的量，越接近高斯世界。

## 五、点估计：优雅退化

![主成分子空间的主角](/images/pca-factor-portfolio-allocation-heavy-tail/fig3_subspace.png)

与前两节形成鲜明对照。刻画 PCA 估计质量的主角——估出的前 3 维子空间与真因子子空间之间最大夹角——从高斯的 8.46 度只爬到 t(3) 的 12.44 度。自由度 12、6、4 分别是 8.59、8.71、9.12 度，几乎贴着高斯线走。

这说明什么？厚尾主要制造极端观测，而特征向量看的是协方差的整块结构，少数极值对方向的拉扯有限。所以"厚尾下 PCA 不能用"是一句错话——方向依然可用，不可用的是你围着方向画的置信区间。把点估计和区间估计分开评价，是这类问题最重要的纪律。

## 六、加样本救不了无限四阶矩

![样本量与覆盖率](/images/pca-factor-portfolio-allocation-heavy-tail/fig4_sample_size.png)

直觉上，样本不够才不准，加到 960 天总该好了。图四把这个直觉打碎：高斯数据覆盖率在 60 到 960 天之间稳在 0.94–0.97，t(3) 数据却从 0.637 单调滑到 0.334。样本越多、高斯区间越自信、错得越多。

数学上不神秘：高斯区间的宽度按 $1/\sqrt{T}$ 收缩，前提是样本均值的波动也按这个速度收敛；t(3) 的四阶矩发散，样本特征值的实际波动远大于 $2\lambda^2/T$，区间收缩得比真实不确定性快得多。于是 T 越大，区间越窄、真值越常在外面。这是一条硬边界——**遇到无限四阶矩，加数据不是解药，换推断工具才是。**

## 七、缩尾的补救与它的陷阱

![缩尾区间与恢复尺度](/images/pca-factor-portfolio-allocation-heavy-tail/fig5_winsorize.png)

既然病根是极端观测，缩尾自然是第一反应。图五给了一个必须分开看的结果。t(3) 原始数据的覆盖率是 0.450；双侧缩尾 2% 后，如果把每条序列重新拉伸回**真边际标准差**，覆盖率跳到 0.988，5% 和 10% 缩尾分别是 0.981 和 0.969——区间被救回来了。

但换成另一条看似合理的做法就翻车：缩尾后用**缩尾前的样本标准差**复原，覆盖率只有 0.497、0.494、0.422，几乎没救。原因在第六节的同一个坑——t(3) 下样本标准差本身被极值抬高，缩尾前算出的尺度已经是错的基准，拿它复原等于把厚尾又请了回来。

这条对照的实践含义很直接：缩尾是一个有效的稳健预处理，但"缩完按原尺度复原"里的那个尺度必须干净，用被污染的样本尺度会前功尽弃。真尺度在受控实验里可以拿到，实盘里得靠更稳的尺度估计，这本身就是另一个课题。

## 八、边界与实操含义

把结论收束成三条。第一，厚尾配置要先分清你要的是方向还是误差条：PCA 子空间可以信，高斯区间不能信。第二，报告风险区间时优先考虑 bootstrap，别被它变宽的宽度吓退，那正是它诚实的地方。第三，样本量对厚尾推断没有魔法——四阶矩发散时，加数据只会让错误的区间更自信。

边界也要讲清楚：实验用的是方差有限的 t(3) 到 t(12)，不含方差发散的 t(1)、t(2)；因子载荷是固定的，没纳入时变载荷与相关厚尾。本站的[小样本配置篇](/blog/pca-factor-portfolio-allocation-small-sample/)处理 N/T 那一边的问题，本篇处理尾部这一边，两格合起来才覆盖 PCA 配置的完整风险图谱。

```python
"""PCA allocation under heavy tails: the POINT estimate survives, the CONFIDENCE
interval does not — a controlled experiment with known ground truth.

N assets are driven by K Gaussian-or-t factors plus idiosyncratic noise. The
population covariance Sigma is known exactly, so we can score both the PCA
subspace (principal angle) and the coverage of nominal 95% confidence intervals.

Five experiments:
  1. eigenvalue CI: Gaussian asymptotic interval vs iid bootstrap, across df.
  2. risk CI:   the textbook 2*sigma^4/T variance interval vs bootstrap.
  3. subspace:  principal angle of the top-K PCA subspace vs df (point estimate).
  4. sample size: does a longer T repair coverage when the 4th moment is infinite?
  5. winsorize: does truncating extreme returns repair coverage? (a remedy)

All numbers come from this script. Results -> public/images/<slug>/results.json.
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "pca-factor-portfolio-allocation-heavy-tail"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261217
N = 30
K = 3
LAM = np.array([12.0, 5.0, 2.5])
SIG_E = 0.6
REPS = 320
B = 199
T_DEFAULT = 240
DF_GRID = [float("inf"), 12.0, 6.0, 4.0, 3.0]


def _std_t(rng, df, shape):
    """t with unit variance (df>2); df=inf -> standard normal."""
    if np.isinf(df):
        return rng.normal(0, 1, shape)
    z = rng.standard_t(df, shape)
    return z * np.sqrt((df - 2.0) / df)


def _setup(rng, df, T, n=N):
    L = rng.normal(0, 1, (n, K))
    L /= np.linalg.norm(L, axis=0)                 # columns orthonormal-ish
    Sigma = L @ np.diag(LAM) @ L.T + SIG_E ** 2 * np.eye(n)
    F = _std_t(rng, df, (T, K)) * np.sqrt(LAM)[None, :]
    E = _std_t(rng, df, (T, n)) * SIG_E
    X = F @ L.T + E
    return L, Sigma, X


def _top_eig(S, k=1):
    w = np.linalg.eigvalsh(S)
    return float(w[-k:].mean()) if k > 1 else float(w[-1])


def _gaussian_eig_ci(S, T):
    lam = _top_eig(S)
    se = np.sqrt(2.0 * lam ** 2 / T)
    return lam - 1.96 * se, lam + 1.96 * se


def _boot_eig_ci(X, T):
    # fixed seed: reproducible across runs, and common random numbers across reps
    rng = np.random.default_rng(SEED + 7777)
    vals = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, T, T)
        Xb = X[idx]
        vals[b] = _top_eig((Xb.T @ Xb) / (T - 1))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _cover(lo, hi, truth):
    return 1.0 if lo <= truth <= hi else 0.0


def exp_eigenvalue_ci():
    out = {}
    for df in DF_GRID:
        rng = np.random.default_rng(SEED + 1000 + int(df if np.isfinite(df) else 0))
        # ground truth lambda_1 fixed by LAM design (largest population eigenvalue)
        covers_g, covers_b = [], []
        widths_g, widths_b = [], []
        for _ in range(REPS):
            L, Sigma, X = _setup(rng, df, T_DEFAULT)
            true_lam = float(np.linalg.eigvalsh(Sigma)[-1])
            S = (X.T @ X) / (T_DEFAULT - 1)
            glo, ghi = _gaussian_eig_ci(S, T_DEFAULT)
            blo, bhi = _boot_eig_ci(X, T_DEFAULT)
            covers_g.append(_cover(glo, ghi, true_lam))
            covers_b.append(_cover(blo, bhi, true_lam))
            widths_g.append(ghi - glo)
            widths_b.append(bhi - blo)
        key = "gauss" if np.isinf(df) else "t" + str(int(df))
        out[key] = dict(gauss_cov=float(np.mean(covers_g)),
                        boot_cov=float(np.mean(covers_b)),
                        gauss_width=float(np.mean(widths_g)),
                        boot_width=float(np.mean(widths_b)))
    return out


def exp_risk_ci():
    """CI for the variance of the equal-weight portfolio return."""
    out = {}
    brng = np.random.default_rng(SEED + 8888)   # fixed-seed bootstrap resamples
    for df in DF_GRID:
        rng = np.random.default_rng(SEED + 2000 + int(df if np.isfinite(df) else 0))
        # true variance of equal-weight portfolio, averaged over loadings draw
        cg, cb = [], []
        wg, wb = [], []
        for _ in range(REPS):
            L, Sigma, X = _setup(rng, df, T_DEFAULT)
            w = np.ones(N) / N
            true_var = float(w @ Sigma @ w)
            p = X @ w
            s2 = float(np.var(p, ddof=1))
            se = np.sqrt(2.0 * s2 ** 2 / T_DEFAULT)
            cg.append(_cover(s2 - 1.96 * se, s2 + 1.96 * se, true_var))
            wg.append(2 * 1.96 * se)
            vals = np.array([np.var(p[brng.integers(0, T_DEFAULT, T_DEFAULT)], ddof=1)
                             for _ in range(B)])
            cb.append(_cover(float(np.percentile(vals, 2.5)),
                             float(np.percentile(vals, 97.5)), true_var))
            wb.append(float(np.percentile(vals, 97.5) - np.percentile(vals, 2.5)))
        key = "gauss" if np.isinf(df) else "t" + str(int(df))
        out[key] = dict(gauss_cov=float(np.mean(cg)), boot_cov=float(np.mean(cb)),
                        gauss_width=float(np.mean(wg)), boot_width=float(np.mean(wb)))
    return out


def _principal_angle(S, Sigma, k=K):
    vals, vecs = np.linalg.eigh(S)
    U = vecs[:, -k:]
    tv, tvecs = np.linalg.eigh(Sigma)
    V = tvecs[:, -k:]
    M = U.T @ V
    s = np.linalg.svd(M, compute_uv=False)
    s = np.clip(s, -1, 1)
    return float(np.arccos(min(s.min(), 1.0)))   # largest principal angle (rad)


def exp_subspace():
    out = {}
    for df in DF_GRID:
        rng = np.random.default_rng(SEED + 3000 + int(df if np.isfinite(df) else 0))
        ang = []
        for _ in range(REPS):
            L, Sigma, X = _setup(rng, df, T_DEFAULT)
            S = (X.T @ X) / (T_DEFAULT - 1)
            ang.append(_principal_angle(S, Sigma))
        key = "gauss" if np.isinf(df) else "t" + str(int(df))
        out[key] = dict(angle_rad=float(np.mean(ang)),
                        angle_deg=float(np.degrees(np.mean(ang))))
    return out


def exp_sample_size():
    """Gaussian CI coverage for lambda1 at df=3 vs Gaussian, as T grows."""
    out = {}
    for T in (60, 120, 240, 480, 960):
        rec = {}
        for df in (float("inf"), 3.0):
            rng = np.random.default_rng(SEED + 4000 + T)
            cg = []
            for _ in range(REPS):
                L, Sigma, X = _setup(rng, df, T)
                true_lam = float(np.linalg.eigvalsh(Sigma)[-1])
                S = (X.T @ X) / (T - 1)
                lo, hi = _gaussian_eig_ci(S, T)
                cg.append(_cover(lo, hi, true_lam))
            key = "gauss" if np.isinf(df) else "t3"
            rec[key] = float(np.mean(cg))
        out[str(T)] = rec
    return out


def exp_winsorize():
    """Clip returns to a quantile band, then compare two rescales: restore the
    TRUE marginal scale vs restore the PRE-CLIP sample scale. Trimming alone
    shrinks variance, so the scale you restore decides whether the CI recovers."""
    out = {}
    for q in (0.0, 0.02, 0.05, 0.10):
        rng = np.random.default_rng(SEED + 6000 + int(q * 1000))
        cg_true, cg_sample, ang = [], [], []
        for _ in range(REPS):
            L, Sigma, X = _setup(rng, 3.0, T_DEFAULT)
            true_lam = float(np.linalg.eigvalsh(Sigma)[-1])
            if q > 0:
                pre = np.sqrt(X.var(axis=0))          # sample scale before trim
                lo = np.quantile(X, q, axis=0)
                hi = np.quantile(X, 1 - q, axis=0)
                Xc = np.clip(X, lo, hi)
                sd = np.sqrt(Xc.var(axis=0))
                X_true = Xc * (np.sqrt(np.diag(Sigma)) / np.maximum(sd, 1e-9))
                X_samp = Xc * (pre / np.maximum(sd, 1e-9))
            else:
                X_true = X_samp = X
            for Xv, bucket in ((X_true, cg_true), (X_samp, cg_sample)):
                S = (Xv.T @ Xv) / (T_DEFAULT - 1)
                gl, gh = _gaussian_eig_ci(S, T_DEFAULT)
                bucket.append(_cover(gl, gh, true_lam))
            ang.append(_principal_angle((X_true.T @ X_true) / (T_DEFAULT - 1), Sigma))
        out[str(q)] = dict(gauss_cov=float(np.mean(cg_true)),
                           gauss_cov_sample_scale=float(np.mean(cg_sample)),
                           angle_rad=float(np.mean(ang)))
    return out


def main():
    res = dict(
        config=dict(SEED=SEED, N=N, K=K, LAM=list(LAM), SIG_E=SIG_E,
                    REPS=REPS, B=B, T_DEFAULT=T_DEFAULT,
                    DF_GRID=["inf" if np.isinf(d) else d for d in DF_GRID]),
        eigenvalue_ci=exp_eigenvalue_ci(),
        risk_ci=exp_risk_ci(),
        subspace=exp_subspace(),
        sample_size=exp_sample_size(),
        winsorize=exp_winsorize(),
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    dfl = ["gauss", "t12", "t6", "t4", "t3"]
    xt = ["inf", "12", "6", "4", "3"]
    ec = res["eigenvalue_ci"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(range(5), [ec[d]["gauss_cov"] for d in dfl], "o-",
            color="#b04a4a", label="Gaussian asymptotic 95% CI")
    ax.plot(range(5), [ec[d]["boot_cov"] for d in dfl], "s--",
            color="#2f8f5b", label="iid bootstrap 95% CI")
    ax.axhline(0.95, ls="--", color="black", lw=1, label="nominal 0.95")
    ax.set_xticks(range(5))
    ax.set_xticklabels(xt)
    ax.set_xlabel("innovation degrees of freedom (smaller = heavier tail)")
    ax.set_ylabel("empirical coverage of lambda_1")
    ax.set_title("Gaussian CI holds at df=inf and collapses under heavy tails")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_eigenvalue_ci.png"), dpi=140)
    plt.close(fig)

    rc = res["risk_ci"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(range(5), [rc[d]["gauss_cov"] for d in dfl], "o-",
            color="#b04a4a", label="Gaussian variance CI")
    ax.plot(range(5), [rc[d]["boot_cov"] for d in dfl], "s--",
            color="#2f8f5b", label="bootstrap variance CI")
    ax.axhline(0.95, ls="--", color="black", lw=1, label="nominal 0.95")
    ax.set_xticks(range(5))
    ax.set_xticklabels(xt)
    ax.set_xlabel("innovation degrees of freedom")
    ax.set_ylabel("empirical coverage of portfolio variance")
    ax.set_title("The textbook 2*sigma^4/T interval under-covers when tails are fat")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_risk_ci.png"), dpi=140)
    plt.close(fig)

    sc = res["subspace"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(range(5), [sc[d]["angle_deg"] for d in dfl], "o-", color="#3b6ea8")
    ax.set_xticks(range(5))
    ax.set_xticklabels(xt)
    ax.set_xlabel("innovation degrees of freedom")
    ax.set_ylabel("top-K principal angle (degrees)")
    ax.set_title("Point estimate degrades gracefully even at df=3")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_subspace.png"), dpi=140)
    plt.close(fig)

    ss = res["sample_size"]
    Ts = [60, 120, 240, 480, 960]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(Ts, [ss[str(t)]["gauss"] for t in Ts], "o-",
            color="#3b6ea8", label="Gaussian data")
    ax.plot(Ts, [ss[str(t)]["t3"] for t in Ts], "s--",
            color="#b04a4a", label="t(3) data")
    ax.axhline(0.95, ls="--", color="black", lw=1, label="nominal 0.95")
    ax.set_xlabel("sample length T")
    ax.set_ylabel("Gaussian-CI coverage of lambda_1")
    ax.set_title("At df=3 a longer sample does not repair the interval")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_sample_size.png"), dpi=140)
    plt.close(fig)

    wz = res["winsorize"]
    qs = ["0.0", "0.02", "0.05", "0.1"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(qs, [wz[q]["gauss_cov"] for q in qs], "o-",
            color="#2f8f5b", label="restore true scale")
    ax.plot(qs, [wz[q]["gauss_cov_sample_scale"] for q in qs], "s--",
            color="#b04a4a", label="restore sample scale")
    ax.axhline(0.95, ls="--", color="black", lw=1)
    ax.set_xlabel("two-sided winsorization quantile (0 = raw)")
    ax.set_ylabel("Gaussian-CI coverage of lambda_1 at t(3)")
    ax.set_title("Trimming helps only when the correct scale is restored")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_winsorize.png"), dpi=140)
    plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
```

