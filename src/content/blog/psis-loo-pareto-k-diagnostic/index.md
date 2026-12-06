---
title: "Pareto k 只有 −0.07，PSIS-LOO 却把坏杠杆点算错 53 个 log 点：抽样数加到 16 倍也救不回"
description: "正态共轭回归里用 Sherman-Morrison 给出精确 LOO 真值。3000 个正常观测点上 PSIS 平均绝对误差 0.00193、最大 0.0366，Pareto k 最大 0.198；但把一个 x1=12、y=0 的坏杠杆点放进去，k 只有 −0.074，PSIS 的 elpd 是 −76.86 而真值 −130.20，误差 53.34。扫描 x1 从 4 到 20，k 始终低于 0，误差却从 0.264 涨到 114.66；后验抽样从 500 加到 16000，误差只从 55.32 降到 48.71。强先验 τ²=0.01 能把误差压到 5.87。附完整可运行代码与五张真实计算图。"
publishDate: '2026-12-07T01:20:00Z'
tags:
  - 量化
  - 贝叶斯
  - 模型诊断
  - 留一交叉验证
  - Python
language: zh
difficulty: advanced
image: "/images/psis-loo-pareto-k-diagnostic/fig01_well_specified.png"
---

## 一、结论先行：k 绿灯不等于结果可信

PSIS-LOO 是贝叶斯模型比较的常用工具：不重跑后验，就把每个观测点的留一预测密度估出来。大家都记得那条经验规则——Pareto k 小于 0.7 就可以信。本文用一个能算出精确答案的正态共轭模型把它按在地上测了一遍：

- 3000 个正常观测点上，k 的中位数 −0.067、最大 0.198，没有一个超过 0.7；PSIS 逐点 elpd 的平均绝对误差是 **0.00193**，最大 0.0366。这里它确实好用。
- 放进一个 x1=12、y=0 的坏杠杆点后，这个点的 k 是 **−0.074**，全样本最大的 k 也只有 0.106，按规则是彻头彻尾的绿灯；可 PSIS 给它的 elpd 是 **−76.86**，精确 LOO 是 **−130.20**，误差 **53.34** 个 log 点。原始重要性采样错得更像（误差 52.87），平滑根本没救回来。
- 把坏点的 x1 从 4 扫到 20，k 一直在 −0.19～−0.04 之间，误差却从 0.264 一路涨到 **114.66**，杠杆 h 从 0.146 涨到 0.798。绿灯全程亮着。
- 后验抽样数 S 从 500 加到 16000，误差只在 55.32 到 48.71 之间晃；强先验 τ²=0.01 把误差压到 **5.87**。问题出在后验被那个点拖走，不是抽样不够。

一句话：k 讲的是权重矩是否存在，不是权重有多大。有限但天文数字大的方差，一样能把估计带沟里。

![正常场景下的 k 分布与误差对照](/images/psis-loo-pareto-k-diagnostic/fig01_well_specified.png)

## 二、先把重要性权重的方向搞对

留一后验与全后验的密度比是

$$
\frac{p(\theta\mid y_{-i})}{p(\theta\mid y)}=\frac{p(y_i\mid y_{-i})}{p(y_i\mid\theta)}.
$$

分母里的 $p(y_i\mid\theta)$ 才是关键：用来修正的权重是似然的倒数，所以喂给 Pareto 尾部拟合的对数权重是 $-\log p(y_i\mid\theta)$，不是 $\log p(y_i\mid\theta)$。把符号写反的话，拟合的是「似然最大的那批抽样」，尾部永远是短的，k 会漂亮得可疑，elpd 却错得离谱——这是实现时最容易踩的坑。

PSIS 的做法是把最大的若干 $-\log p$ 作为上尾，拟合广义帕累托分布 $G_{\xi,\sigma}$，用

$$
\hat q_m=u+\frac{\hat\sigma}{\hat\xi}\left(p_m^{-\hat\xi}-1\right),\qquad p_m=\frac{m-1/2}{M}
$$

替换尾部权重，再做归一化。$\hat\xi$ 就是 Pareto k；经验规则 $\hat\xi<0.7$ 通常被读成「权重方差可控，可以放心用」。本文保留这条规则的原样表述，然后看它在什么情况下不够用。

## 三、精确答案从哪来

为了不拿「另一个近似」裁判「这个近似」，本文用正态-正态共轭：先验 $\beta\sim N(0,\tau^2I)$，似然噪声方差已知为 1，全后验 $N(m,V)$。删掉第 i 个点后的后验由 Sherman-Morrison 给出：

$$
V_{-i}=V+\frac{Vx_ix_i^\top V}{1-h_i},\qquad
m_{-i}=m-\frac{Vx_i(y_i-x_i^\top m)}{1-h_i},\qquad h_i=x_i^\top Vx_i.
$$

于是精确留一预测分布是 $N(x_i^\top m_{-i},\,1+x_i^\top V_{-i}x_i)$，其对数密度就是裁判值。这套公式只对共轭模型成立，正是把它当标尺的原因。

![坏杠杆点的 Pareto k 与权重尾部](/images/psis-loo-pareto-k-diagnostic/fig02_bad_leverage_weights.png)

## 四、坏点长什么样

基准数据有 100 个观测、两个解释变量，真系数 $(1,2,-1.5)$。把第 0 号点改成 $(x_1,x_2)=(12,0)$、$y=0$——按真值该在 25 附近。这个点不属于原来的总体，正是实盘里「某天的行情生成机制变了」的缩影。

全后验里，这个点把斜率拖到 $\hat\beta_1=0.7718$，于是预测均值只有 **10.30**；把它真正删掉再拟合，$\hat\beta_1=1.9855$，预测均值是 **25.02**。真实观测 0 在精确留一预测下的对数密度只有 −130.20，全后验却觉得这个点没那么离谱，给出 −76.86。

这里有个容易误读的细节：这个点的 $- \log p$ 在 30.54 到 85.38 之间，尾部形状在观测范围内接近指数衰减，GPD 给出的形状参数因此贴近 0 甚至为负。k 说的是「超过阈值的那部分尾有多重」，它没有告诉你「阈值离真正重要的区域还差多远」。权重矩在数学上有限（因为杠杆 h=0.589 小于 1），但数值上大到 4000 个抽样根本碰不到主导项。这就是绿灯与错值共存的全部原因。

## 五、杠杆扫描：误差平方级涨，k 纹丝不动

把坏点的 x1 从 4 加到 20，其余 99 个点固定。k 在 −0.037 到 −0.189 之间小幅波动，没有任何一次越过 0；对应的杠杆 h 从 0.146 单调升到 0.798。PSIS 误差则从 0.2645 经 5.6645（x1=6）、17.4304（x1=8）、34.3370（x1=10）涨到 114.6620（x1=20）。

注意 x1=4 的原始 IS 误差 0.0843 反而小于 PSIS 的 0.2645：平滑在有界但偏斜的尾部上会主动引入偏差。这不是平滑「坏了」，而是它要修的重尾问题在这个样本里并不存在；把 PSIS 当成无条件改进，同样是误读。

![杠杆幅度与先验强度的扫描](/images/psis-loo-pareto-k-diagnostic/fig03_leverage_scan.png)

## 六、先验与抽样数：谁能救，谁不能

把先验方差 τ² 从 100 压到 0.01，坏点 x1 固定 12：后验杠杆 h 从 0.589 降到 0.418，全后验斜率从 0.7718 变到 0.5412，PSIS 误差从 51.1071 降到 **5.8693**。强先验限制了单个点改写后验的能力，重要性权重不再需要跨越巨大的预测差距——这是「正则化顺手修好诊断」的一个实例，代价是其余系数也被压向 0。

再看抽样数：S=500/1000/2000/4000/8000/16000，PSIS 误差是 55.32/53.76/52.12/55.08/53.27/48.71，精确值始终是 −130.20。加到 16 倍只挪动约 6 个 log 点，还比不过把先验调强一次。遇到这种点，该做的是重拟合（真的做一次 leave-one-out）或检查数据生成机制，而不是继续烧采样。

![强先验与抽样数扫描](/images/psis-loo-pareto-k-diagnostic/fig04_prior_and_draws.png)

## 七、怎么用这张诊断表

第一，把 k 当作必要条件而不是充分条件：超过 0.7 一定要警惕，低于 0.7 也不能免检。第二，额外看「全后验预测」与「留一预测」的均值距离；本文里两者差了 14.7，比 k 有信息得多。第三，模型能写出解析留一就定期拿解析值对拍，不能解析就对最可疑的几个点真做重拟合。第四，别把 elpd 差几个点当成模型优劣，本文一个点就能贡献 53 个点的假象，模型比较时这种点必须单列审计。

![全后验预测与精确留一预测的分布错位](/images/psis-loo-pareto-k-diagnostic/fig05_exact_loo_refit.png)

## 八、把这套检查写进流水线

如果要把上面的发现变成可执行的规则，我建议按下面的顺序加护栏，而不是只看一行 `loo` 输出。

先看杠杆。后验设计矩阵里 $h_i=x_i^\top Vx_i$ 是可以逐点算出来的，本文坏点的 $h=0.589$，已经落在半数的警戒区；杠杆扫描里 $h>0.5$ 之后误差全部超过 34 个 log 点。可以在报告里给每个高杠杆点打标记，标记后强制做一次真的留一重拟合，成本只是一次小矩阵求逆（共轭模型）或一次短 MCMC（一般模型）。

再看预测位移。把全后验预测均值与留一预测均值之差除以预测标准差，本文是 $(25.02-10.30)/\sqrt{2.43}\approx 9.4$ 个标准差。这个量不需要精确 LOO 也能用一阶近似算出来，却比 Pareto k 更早暴露「这个点在改写后验」。

最后做先验敏感性。同一个坏点，$\tau^2=0.01$ 与 $\tau^2=100$ 的 PSIS 误差分别是 5.87 与 51.11，差了近一个数量级。模型比较结论如果随先验宽度剧烈摆动，就不该把 elpd 排序当成稳定证据。三条护栏都不需要新算法，只是把「k 小于 0.7」从结论降级为一条待核对的线索。

还有一条是口径上的：elpd 的可加性依赖于每个观测点近似独立，坏杠杆点往往伴随时间或截面上的聚集。本文把它当单点审计，没有把 53.34 的误差直接加到模型总分里比较。实盘里若多个点同属一个板块或同一天，应该按簇汇总误差，而不是逐点相加后再排序——那会把一次机制切换重复计成十几个独立证据。

```python
# -*- coding: utf-8 -*-
"""PSIS-LOO 的诊断边界：Pareto k 全绿也可能把坏杠杆点算错三十个 log 点。
自包含：numpy/scipy/matplotlib 即可运行；正态-正态共轭后验给出精确 LOO 真值。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from scipy import stats

SEED = 20261207
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "psis-loo-pareto-k-diagnostic")
os.makedirs(OUT, exist_ok=True)
N, P, S = 100, 3, 4000
BETA = np.array([1.0, 2.0, -1.5])
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"


def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        v = float(v)
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def fit_gpd(excess):
    """对对数重要性权重的上尾拟合广义帕累托；MLE 失败时退回矩估计。"""
    if np.all(excess <= 0):
        return 0.0, 1e-8
    try:
        xi, loc, sigma = stats.genpareto.fit(excess, floc=0)
        if np.isfinite(xi) and np.isfinite(sigma) and sigma > 0:
            return float(xi), float(sigma)
    except Exception:
        pass
    mu, var = excess.mean(), max(excess.var(), 1e-12)
    xi = 0.5 * (1.0 - mu ** 2 / var)
    sigma = 0.5 * mu * (1.0 + mu ** 2 / var)
    return float(xi), max(float(sigma), 1e-8)


def psis_log_weights(ll_row):
    """重要性比 p(theta|y_-i)/p(theta|y) = 1/p(y_i|theta)，故权重是 -log_lik 的上尾。"""
    lw = -np.asarray(ll_row)
    L = lw.max()
    shifted = lw - L
    M = int(min(len(lw) / 5.0, 3.0 * np.sqrt(len(lw))))
    order = np.argsort(shifted)[::-1][:M]
    tail = shifted[order]
    u = tail[-1]
    xi, sigma = fit_gpd(tail - u)
    smoothed = shifted.copy()
    if xi < 0.7:
        pr = (np.arange(1, M + 1) - 0.5) / M
        if abs(xi) > 1e-8:
            q = u + sigma / xi * (pr ** (-xi) - 1.0)
        else:
            q = u - sigma * np.log(pr)
        smoothed[order] = np.minimum(q, 0.0)
    return xi, smoothed, lw, order, u, sigma


def elpd_from_lw(smoothed, ll_row):
    den = np.log(np.exp(smoothed).sum())
    num = np.log(np.exp(smoothed + ll_row).sum())
    return float(num - den)


def exact_loo(X, y, V, m, i):
    """Sherman-Morrison 解析 LOO：有真实 predictive density 作为裁判。"""
    xi = X[i]
    h = float(xi @ V @ xi)
    Vm = V + np.outer(V @ xi, xi @ V) / (1.0 - h)
    mm = m - V @ xi * (y[i] - xi @ m) / (1.0 - h)
    mean = float(xi @ mm)
    var = 1.0 + float(xi @ Vm @ xi)
    return float(stats.norm.logpdf(y[i], mean, np.sqrt(var))), mean, var, h, mm


def posterior(X, y, tau2):
    V = np.linalg.inv(X.T @ X + np.eye(X.shape[1]) / tau2)
    m = V @ (X.T @ y)
    return V, m


def log_lik_matrix(X, y, draws):
    return np.array([stats.norm.logpdf(y[i], X[i] @ draws.T, 1.0) for i in range(len(y))])


def make_data(leverage=None, rng=None):
    X = np.column_stack([np.ones(N), rng.standard_normal((N, 2))])
    y = X @ BETA + rng.standard_normal(N)
    if leverage is not None:
        X[0] = [1.0, float(leverage), 0.0]
        y[0] = 0.0
    return X, y


def run_well_specified(rng):
    ks, err_psis, err_raw = [], [], []
    for _ in range(30):
        X, y = make_data(rng=rng)
        V, m = posterior(X, y, 100.0)
        draws = rng.multivariate_normal(m, V, S)
        LL = log_lik_matrix(X, y, draws)
        for i in range(N):
            k, sm, lw, _, _, _ = psis_log_weights(LL[i])
            ep = elpd_from_lw(sm, LL[i]) - exact_loo(X, y, V, m, i)[0]
            er = float(-np.log(np.mean(np.exp(lw)))) - exact_loo(X, y, V, m, i)[0]
            ks.append(k)
            err_psis.append(ep)
            err_raw.append(er)
    return {"ks": ks, "err_psis": err_psis, "err_raw": err_raw,
            "k_max": max(ks), "k_median": float(np.median(ks)),
            "k_above_0_7": sum(k > 0.7 for k in ks),
            "mean_abs_err_psis": float(np.mean(np.abs(err_psis))),
            "max_abs_err_psis": float(np.max(np.abs(err_psis))),
            "mean_abs_err_raw": float(np.mean(np.abs(err_raw)))}


def point_case(X, y, tau2, draws):
    V, m = posterior(X, y, tau2)
    LL = log_lik_matrix(X, y, draws)
    k, sm, lw, order, u, sigma = psis_log_weights(LL[0])
    ep = elpd_from_lw(sm, LL[0])
    er = float(-np.log(np.mean(np.exp(lw))))
    exact, mean_loo, var_loo, h, mm_loo = exact_loo(X, y, V, m, 0)
    return {"k": k, "elpd_psis": ep, "elpd_raw": er, "elpd_exact": exact,
            "err_psis": ep - exact, "err_raw": er - exact,
            "h": h, "mean_full": float(X[0] @ m), "var_full": 1.0 + float(X[0] @ V @ X[0]),
            "mean_loo": mean_loo, "var_loo": var_loo, "beta1_full": float(m[1]),
            "beta1_loo": float(mm_loo[1]),
            "log_weights": [float(v) for v in lw], "smoothed_tail": [float(v) for v in sm[order]]}


def scan_leverage(base_X, base_y, rng):
    rows = []
    for lev in [4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0]:
        X, y = base_X.copy(), base_y.copy()
        X[0] = [1.0, lev, 0.0]
        y[0] = 0.0
        V, m = posterior(X, y, 100.0)
        draws = rng.multivariate_normal(m, V, S)
        c = point_case(X, y, 100.0, draws)
        rows.append({"leverage": lev, "k": c["k"], "err_psis": c["err_psis"],
                     "err_raw": c["err_raw"], "elpd_exact": c["elpd_exact"],
                     "h": c["h"], "beta1_full": c["beta1_full"], "beta1_loo": c["beta1_loo"]})
    return rows


def scan_prior(base_X, base_y, rng, lev=12.0):
    rows = []
    for tau2 in [0.01, 0.1, 1.0, 10.0, 100.0]:
        X, y = base_X.copy(), base_y.copy()
        X[0] = [1.0, lev, 0.0]
        y[0] = 0.0
        V, m = posterior(X, y, tau2)
        draws = rng.multivariate_normal(m, V, S)
        c = point_case(X, y, tau2, draws)
        rows.append({"tau2": tau2, "k": c["k"], "err_psis": c["err_psis"],
                     "err_raw": c["err_raw"], "elpd_exact": c["elpd_exact"], "h": c["h"],
                     "beta1_full": c["beta1_full"], "beta1_loo": c["beta1_loo"]})
    return rows


def scan_draws(base_X, base_y, rng, lev=12.0):
    rows = []
    for ndraws in [500, 1000, 2000, 4000, 8000, 16000]:
        X, y = base_X.copy(), base_y.copy()
        X[0] = [1.0, lev, 0.0]
        y[0] = 0.0
        V, m = posterior(X, y, 100.0)
        draws = rng.multivariate_normal(m, V, ndraws)
        c = point_case(X, y, 100.0, draws)
        rows.append({"S": ndraws, "k": c["k"], "err_psis": c["err_psis"],
                     "err_raw": c["err_raw"], "elpd_psis": c["elpd_psis"],
                     "elpd_exact": c["elpd_exact"]})
    return rows


def main():
    rng = np.random.default_rng(SEED)
    well = run_well_specified(rng)
    base_X, base_y = make_data(rng=rng)
    Xb, yb = base_X.copy(), base_y.copy()
    Xb[0] = [1.0, 12.0, 0.0]
    yb[0] = 0.0
    Vb, mb = posterior(Xb, yb, 100.0)
    db = rng.multivariate_normal(mb, Vb, S)
    case = point_case(Xb, yb, 100.0, db)
    LLb = log_lik_matrix(Xb, yb, db)
    all_k = [psis_log_weights(LLb[i])[0] for i in range(N)]
    case["all_k"] = all_k
    res = {"well_specified": well, "leverage_case": case,
           "leverage_scan": scan_leverage(base_X, base_y, rng),
           "prior_scan": scan_prior(base_X, base_y, rng),
           "draws_scan": scan_draws(base_X, base_y, rng),
           "settings": {"n": N, "p": P, "S": S, "sigma": 1.0, "prior_tau2": 100.0,
                        "beta": [float(v) for v in BETA], "seed": SEED,
                        "leverage_x1": 12.0, "bad_y": 0.0}}

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axes[0].hist(well["ks"], bins=40, color=BLUE, alpha=0.8)
    axes[0].axvline(0.7, color=RED, ls="--", lw=1.4)
    axes[0].set_xlabel("Pareto k 形状参数")
    axes[0].set_ylabel("观测点数")
    axes[0].set_title(f"无污染：最大 k={well['k_max']:.3f}，无一超过 0.7")
    axes[1].scatter(well["err_psis"], well["err_raw"], s=8, alpha=0.4, color=GREEN)
    lim = max(np.max(np.abs(well["err_psis"])), np.max(np.abs(well["err_raw"]))) * 1.1
    axes[1].plot([-lim, lim], [-lim, lim], color="k", ls=":", lw=1)
    axes[1].set_xlabel("PSIS-LOO 逐点误差")
    axes[1].set_ylabel("原始重要性采样误差")
    axes[1].set_title("正常场景：平滑几乎不添乱")
    for a in axes:
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_well_specified.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axes[0].hist(case["all_k"], bins=30, color=BLUE, alpha=0.7)
    axes[0].axvline(0.7, color=RED, ls="--", lw=1.4)
    axes[0].axvline(case["k"], color=ORANGE, ls=":", lw=1.6)
    axes[0].set_xlabel("100 个点的 Pareto k")
    axes[0].set_ylabel("频数")
    axes[0].set_title(f"坏点 k={case['k']:.3f}，远低于 0.7")
    lw = np.array(case["log_weights"])
    axes[1].hist(lw, bins=60, color=ORANGE, alpha=0.7)
    axes[1].axvline(lw.max(), color=RED, ls="--", lw=1.4)
    axes[1].set_xlabel("-log p(y_0|θ)")
    axes[1].set_ylabel("后验抽样频数")
    axes[1].set_title(f"最大权重 {lw.max():.1f}，尾部样本稀少")
    for a in axes:
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_bad_leverage_weights.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    lev = res["leverage_scan"]
    xs = [r["leverage"] for r in lev]
    axes[0].plot(xs, [r["k"] for r in lev], "o-", color=BLUE, label="Pareto k")
    axes[0].axhline(0.7, color=RED, ls="--", lw=1.4)
    axes[0].set_xlabel("坏点 x1")
    axes[0].set_ylabel("k")
    axes[0].set_title("k 一直贴着 0，从不报警")
    axes[1].plot(xs, [abs(r["err_psis"]) for r in lev], "o-", color=RED, label="|PSIS 误差|")
    axes[1].plot(xs, [abs(r["err_raw"]) for r in lev], "s--", color=ORANGE, label="|原始 IS 误差|")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("坏点 x1")
    axes[1].set_ylabel("|elpd 误差|（对数轴）")
    axes[1].set_title("误差随杠杆平方级放大")
    for a in axes:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_leverage_scan.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    pr = res["prior_scan"]
    xs = [str(r["tau2"]) for r in pr]
    axes[0].plot(xs, [abs(r["err_psis"]) for r in pr], "o-", color=GREEN, label="|PSIS 误差|")
    axes[0].plot(xs, [r["h"] for r in pr], "s--", color=BLUE, label="杠杆 h")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("先验方差 τ²")
    axes[0].set_title("强先验收缩住坏点")
    dr = res["draws_scan"]
    axes[1].plot([r["S"] for r in dr], [abs(r["err_psis"]) for r in dr], "o-", color=PURPLE, label="PSIS")
    axes[1].plot([r["S"] for r in dr], [abs(r["err_raw"]) for r in dr], "s--", color=ORANGE, label="原始 IS")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("后验抽样数 S")
    axes[1].set_title("加抽样数救不了错")
    for a in axes:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_prior_and_draws.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 5))
    yy = np.linspace(-30, 30, 400)
    ax.plot(yy, stats.norm.pdf(yy, case["mean_full"], np.sqrt(case["var_full"])),
            color=BLUE, lw=2, label=f"全后验预测（均值 {case['mean_full']:.2f}）")
    ax.plot(yy, stats.norm.pdf(yy, case["mean_loo"], np.sqrt(case["var_loo"])),
            color=GREEN, lw=2, label=f"精确 LOO 预测（均值 {case['mean_loo']:.2f}）")
    ax.axvline(0.0, color=RED, ls="--", lw=1.6, label="实际观测 y0=0")
    ax.set_xlabel("y0 的预测值")
    ax.set_ylabel("密度")
    ax.set_title("留下的那一个点，把预测分布整体拖走")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_exact_loo_refit.png"), dpi=140)
    plt.close(fig)

    keep = {k: v for k, v in case.items() if k not in ("log_weights", "smoothed_tail", "all_k")}
    keep["all_k_max"] = float(np.max(case["all_k"]))
    keep["tail_max"] = float(np.max(case["log_weights"]))
    keep["tail_min"] = float(np.min(case["log_weights"]))
    res["leverage_case"] = keep
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
```

