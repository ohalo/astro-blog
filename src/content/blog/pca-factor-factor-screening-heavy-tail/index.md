---
title: "PCA 因子筛选撞上厚尾：lambda1 区间覆盖率从 0.95 掉到 0.25，换零分布也救不回来"
description: "40 资产、240 训练日、真因子数 K=3 的受控实验：高斯解析区间对 lambda1 的覆盖率从 0.950 降到 t(2.5) 下的 0.250，百分位自助从 0.930 降到 0.710；噪声头部特征值从 1.269 抬到 1.594。尾部匹配平行分析没有比高斯平行分析更准，t(3) 下准确选对 K 的概率反而 0.43 对 0.57。特征间隙区间在高斯下就只有 0.14，不能把构造缺陷赖到厚尾头上。"
publishDate: '2026-12-16T00:20:00Z'
tags:
  - 量化
  - 主成分分析
  - 因子筛选
  - 厚尾
  - 受控实验
language: zh
difficulty: advanced
image: "/images/pca-factor-factor-screening-heavy-tail/fig1_selection.png"
---

## 一、结论先行

本站写过[多因子筛选的小样本门槛](/blog/pca-factor-factor-screening-small-sample/)：T=40 时平行分析报 23 个因子，真值只有 3。那篇的病根是样本太短。本篇固定训练窗 240 天，只改一件事——把新息从高斯换成自由度递减的 t 分布，看 PCA 的统计推断先坏在哪里。

| 尾部设定 | 高斯解析 λ1 覆盖 | 自助 λ1 覆盖 | 高斯 PA 选对 K | 尾部匹配 PA 选对 K | 噪声头部 λ4 |
|---|---|---|---|---|---|
| 高斯 | 0.950 | 0.930 | 0.99 | 1.00 | 1.269 |
| t(8) | 0.920 | 0.950 | 1.00 | 0.99 | 1.282 |
| t(5) | 0.840 | 0.970 | 0.96 | 0.96 | 1.314 |
| t(3) | 0.560 | 0.840 | 0.57 | 0.43 | 1.510 |
| t(2.5) | 0.250 | 0.710 | 0.26 | 0.24 | 1.594 |

![因子数选择的五档尾部对比](/images/pca-factor-factor-screening-heavy-tail/fig1_selection.png)

结论分三层：**厚尾先击穿解析置信区间，再击穿因子数选择的稳定性；换成尾部匹配的零分布并没有救回来；而特征间隙的百分位自助区间在高斯下就已经坏了，不能算在厚尾账上。**

## 二、真值已知的实验台

40 个资产、3 个真因子，载荷分别对资产编号呈线性、二次和正弦形状，因子方差 1.0/0.8/0.75，特质噪声方差 0.7。总体相关系数矩阵的前四个特征值是 **12.40 / 2.31 / 1.95 / 0.915**，前三与噪声之间有干净的间隙。训练 240 天、样本外 80 天，每种尾部设定跑 100 次独立重复；t 分布按方差归一，保证各档总体协方差完全相同，差异纯粹来自四阶矩。

五档新息分别是高斯、t(8)、t(5)、t(3)、t(2.5)。t(ν) 的四阶矩只在 ν>4 时有限，所以 t(3) 与 t(2.5) 直接违反样本协方差经典渐近正态的前提。

## 三、平行分析：高斯零分布与尾部匹配零分布一起失守

因子数用三条规则选：Kaiser 特征值大于 1、高斯平行分析（用同尺寸正态随机矩阵的第 j 个特征值 95% 分位做门槛）、尾部匹配平行分析（由样本峰度反推自由度，再模拟同尾厚的独立噪声）。

高斯和 t(8)/t(5) 下，两种平行分析都稳定选中 3 个因子，准确率 0.96 到 1.00。到 t(3)，高斯平行分析准确率掉到 **0.57**，尾部匹配反而只有 **0.43**；t(2.5) 是 0.26 对 0.24。Kaiser 全程在 5.9 到 7.1 之间，永远是过度选择，不配做主判据。

![lambda1 区间覆盖率的塌陷](/images/pca-factor-factor-screening-heavy-tail/fig2_eigenvalue_ci.png)

为什么尾部匹配没帮上忙？从样本峰度反推的自由度在 t(3) 下均值只有 **4.5**，t(2.5) 下 **4.2**——都撞到有限四阶矩的边界附近。t(3) 的理论超额峰度为 6，估计出的峰度杠杆一抖动，自由度就落在 4 的两侧，零分布尾部时重时轻。**既要靠峰度估尾部、又要求四阶矩稳定，本身就是循环依赖。** 这不是说平行分析没用，而是说厚尾下必须先解决矩估计的稳健性。

![特征间隙区间覆盖率](/images/pca-factor-factor-screening-heavy-tail/fig3_gap_ci.png)

## 四、区间塌陷：解析先倒，自助后倒

lambda1 的高斯解析区间用 $\hat\lambda_1\pm1.96\hat\lambda_1\sqrt{2/T}$，覆盖率从高斯的 **0.950** 单调降到 t(5) 的 0.840、t(3) 的 0.560、t(2.5) 的 **0.250**。自助百分位区间在高斯下 0.930、t(5) 反而 0.970，t(3) 0.840、t(2.5) **0.710**。自助确实更抗打，但也没守住名义水平。

宽度揭示了代价：解析区间从 4.657 只涨到 5.289，几乎无视尾部；自助区间从 4.399 爆到 **22.105**，t(2.5) 下宽度是高斯的 5 倍。也就是说，自助是靠把区间吹得极宽才勉强覆盖到 0.71——**用可用性换覆盖率，宽到这个程度的区间已经没有筛选价值。**

![噪声头部特征值被顶起](/images/pca-factor-factor-screening-heavy-tail/fig4_noise_bulk.png)

噪声头部 $\lambda_4$ 的均值从高斯 1.269 抬到 t(3) 的 1.510、t(2.5) 的 1.594，涨了 25.6%。这就是平行分析准确率下降的直接原因：厚尾把噪声的上缘顶高，真因子和第三档噪声更难分开。

## 五、不能赖到厚尾头上的那一半

特征间隙 $\lambda_3-\lambda_4$ 的区间必须单独说。解析区间在高斯下覆盖率只有 **0.72**，自助百分位区间在高斯下更是只有 **0.14**；t(3) 分别是 0.17 和 0.21，t(2.5) 是 0.20 和 0.49。**自助区间在完全正常的高斯世界里就几乎从不覆盖真间隙**，厚尾只是让一条本来就坏掉的曲线换了个形状。

原因是间隙的抽样分布强偏、且 $\lambda_3$ 与 $\lambda_4$ 高度相关，逐边界分位数拼出来的区间系统性错位。正确的做法是用 delta 法或检验 $\lambda_3=\lambda_4$ 的原假设，而不是拿百分位区间当显著性判据。这条结论与尾部无关，属于工具本身的适用边界。

## 六、经济后果：推断坏了，因子本身还活着

样本前三主成分张成的子空间与真子空间的误差从高斯 **0.240** 升到 t(3) 的 0.366、t(2.5) 的 0.522，方向估计确实变差。但用训练窗估出的第一主成分去样本外跟踪真因子一，R² 只从 **0.555** 滑到 **0.539**，几乎没动。

![子空间误差与样本外跟踪](/images/pca-factor-factor-screening-heavy-tail/fig5_tracking.png)

这说明三件事要分开评价：**因子数选得对不对、特征值区间可不可信、因子方向能不能用。** 厚尾主要打击前两项，对第三项的影响在本设定下有限。不能因为区间覆盖率崩了就说 PCA 因子完全失效，也不能因为跟踪 R² 稳就说推断无关紧要——策略调仓依赖的是因子数和权重稳定性，不是样本外的单一 R²。

## 七、解析区间的公式从哪来

高斯解析区间用 $\hat\lambda_j\pm1.96\hat\lambda_j\sqrt{2/T}$，来源是特征值的渐近方差 $2\lambda_j^2/T$：它假设样本协方差围绕总体协方差做正态分布，且第四个矩有限。t(ν) 的超额峰度是 $6/(\nu-4)$，ν=5 时高达 6，ν=4 以下直接发散——所以 t(5) 覆盖 0.840 已经属于勉强，t(3) 掉到 0.560 是前提被破坏后的必然结果，不是实现 bug。

自助百分位不去估四阶矩，而是用重抽的经验分布代替正态极限。它在 t(5) 覆盖 0.970，说明四阶矩发散前自助更稳；t(2.5) 覆盖 0.710，说明重抽本身也逃不出重尾：少数极端行被反复抽到时，λ1* 的分布出现厚尾与多峰，2.5% 与 97.5% 分位被拉到远离总体的位置，宽度爆到 22.1 就是证据。**自助不是无假设的免检通道，它把「矩存在」换成了「经验分布可代表总体」。**

## 八、落地与边界

实践里建议：把峰度扫描作为 PCA 前置检查，超额峰度超过 3 就对解析区间打问号；因子数用平行分析与信息准则交叉验证，单一规则不拍板；需要给特征值做区间时用稳健自助或基于似然的检验，不要直接套正态公式；间隙判断改用假设检验。

边界同样明确：本实验因子载荷与噪声相互独立、无因子时变、无截面相关尾部共振；真实 A 股的厚尾常伴随同涨同跌，尾部依赖比边际峰度更难处理。100 次重复的覆盖率蒙特卡洛标准误约 0.05，0.95 与 0.92 的差别不宜过度解读；0.95 与 0.25 的差距才是信号。

```python
"""厚尾污染下 PCA 因子筛选的推断失守：受控蒙特卡洛实验。

真实因子结构已知（K=3），比较因子数选择、特征值区间、特征间隙区间、
子空间误差与样本外跟踪。所有图与 results.json 由本脚本一次生成。
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "pca-factor-factor-screening-heavy-tail"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261216
N = 40
T = 320
T_TR = 240
K_TRUE = 3
MC = 100
B_BOOT = 99
PA_N = 99
Z = 1.959963984540054
DFS = (1000, 8.0, 5.0, 3.0, 2.5)  # 1000 代表高斯
DF_LABEL = {1000: "Gaussian", 8.0: "t(8)", 5.0: "t(5)", 3.0: "t(3)", 2.5: "t(2.5)"}


def _innov(rng, df, shape):
    if df >= 100:
        return rng.standard_normal(shape)
    z = rng.standard_t(df, shape)
    return z / np.sqrt(df / (df - 2.0))


def _setup():
    rng = np.random.default_rng(SEED + 1)
    # 载荷：三列按资产编号给出不同形状，避免共线
    u = np.linspace(-1, 1, N)
    B = np.column_stack([
        0.9 * u,
        0.8 * (u ** 2 - np.mean(u ** 2)),
        0.7 * np.sin(np.pi * u),
    ])
    V = np.array([1.0, 0.8, 0.75])
    psi = 0.7 * np.ones(N)
    Sig = B @ np.diag(V) @ B.T + np.diag(psi)
    d = np.sqrt(np.diag(Sig))
    R = Sig / d[:, None] / d[None, :]
    w, Q = np.linalg.eigh(R)
    idx = np.argsort(w)[::-1]
    w, Q = w[idx], Q[:, idx]
    return B, V, psi, d, w, Q


B_LOAD, V_FAC, PSI, D_SD, W_POP, Q_POP = _setup()


def _sample(rng, df, n, t):
    F = _innov(rng, df, (t, K_TRUE)) * np.sqrt(V_FAC)[None, :]
    U = _innov(rng, df, (t, N)) * np.sqrt(PSI)[None, :]
    X = F @ B_LOAD.T + U
    return X / D_SD[None, :], F[:, 0]


def _eigs(X):
    S = X.T @ X / X.shape[0]
    w = np.linalg.eigvalsh(S)[::-1]
    return w


def _pair_eigs(X, idx):
    Xb = X[idx]
    S = np.einsum("bti,btj->bij", Xb, Xb) / X.shape[0]
    return np.linalg.eigvalsh(S)[:, ::-1]


def run_df(df, rng):
    """对单一尾部设定跑完整 MC；每轮共用同一批样本做四种推断。"""
    lam1 = float(W_POP[0])
    gap_true = float(W_POP[K_TRUE - 1] - W_POP[K_TRUE])
    rec = dict(kaiser=[], pa_gauss=[], pa_tailmatch=[], acc_gauss=[], acc_tailmatch=[],
               eig_analytic_hit=[], eig_boot_hit=[], eig_analytic_w=[], eig_boot_w=[],
               gap_analytic_hit=[], gap_boot_hit=[], gap_analytic_w=[], gap_boot_w=[],
               noise_eig=[], df_hat=[], subspace=[], track_r2=[])
    for rep in range(MC):
        X, F1 = _sample(rng, df, N, T)
        Xtr, ftr = X[:T_TR], F1[:T_TR]
        Xte, fte = X[T_TR:], F1[T_TR:]
        w = _eigs(Xtr)

        # 高斯平行分析：同尺寸 N(0,1) 零分布的第 j 个特征值 95% 分位
        null_g = np.array([_eigs(rng.standard_normal((T_TR, N)))[:K_TRUE + 2]
                           for _ in range(PA_N)])
        thr_g = np.quantile(null_g, 0.95, axis=0)
        # 尾部匹配零分布：由样本峰度反推自由度，模拟同尾厚的独立噪声
        xc = Xtr - Xtr.mean(axis=0)
        kurt = float(np.mean(xc ** 4) / np.mean(xc ** 2) ** 2 - 3.0)
        df_hat = 1000.0 if kurt <= 0.05 else float(np.clip(4 + 6.0 / kurt, 2.2, 100.0))
        null_s = np.array([_eigs(_innov(rng, df_hat, (T_TR, N)))[:K_TRUE + 2]
                           for _ in range(PA_N)])
        thr_s = np.quantile(null_s, 0.95, axis=0)
        k_g = int(np.sum(w[:K_TRUE + 2] > thr_g))
        k_s = int(np.sum(w[:K_TRUE + 2] > thr_s))
        rec["kaiser"].append(int(np.sum(w > 1.0)))
        rec["pa_gauss"].append(k_g)
        rec["pa_tailmatch"].append(k_s)
        rec["acc_gauss"].append(float(k_g == K_TRUE))
        rec["acc_tailmatch"].append(float(k_s == K_TRUE))

        # 特征值 λ1 与间隙 λ3−λ4 的区间
        eig_gap = w[K_TRUE - 1] - w[K_TRUE]
        rec["eig_analytic_hit"].append(
            float(abs(w[0] - lam1) <= Z * w[0] * np.sqrt(2.0 / T_TR)))
        rec["eig_analytic_w"].append(2 * Z * w[0] * np.sqrt(2.0 / T_TR))
        rec["gap_analytic_hit"].append(
            float(abs(eig_gap - gap_true) <=
                  Z * np.sqrt(2.0 * (w[K_TRUE - 1] ** 2 + w[K_TRUE] ** 2) / T_TR)))
        rec["gap_analytic_w"].append(
            2 * Z * np.sqrt(2.0 * (w[K_TRUE - 1] ** 2 + w[K_TRUE] ** 2) / T_TR))

        idx_boot = rng.integers(0, T_TR, (B_BOOT, T_TR))
        wb = _pair_eigs(Xtr, idx_boot)
        lo1, hi1 = np.quantile(wb[:, 0], [0.025, 0.975])
        gb = wb[:, K_TRUE - 1] - wb[:, K_TRUE]
        logap, higap = np.quantile(gb, [0.025, 0.975])
        rec["eig_boot_hit"].append(float(lo1 <= lam1 <= hi1))
        rec["eig_boot_w"].append(float(hi1 - lo1))
        rec["gap_boot_hit"].append(float(logap <= gap_true <= higap))
        rec["gap_boot_w"].append(float(higap - logap))
        rec["noise_eig"].append(float(w[K_TRUE]))
        rec["df_hat"].append(df_hat)

        # 子空间误差（与主成分方向对比）和样本外一因子跟踪 R²
        V3 = np.linalg.eigh(Xtr.T @ Xtr / T_TR)[1][:, ::-1][:, :K_TRUE]
        s = np.linalg.svd(V3.T @ Q_POP[:, :K_TRUE], compute_uv=False)
        rec["subspace"].append(float(np.sqrt(np.maximum(0, 1 - s ** 2).mean())))
        score = Xte @ V3[:, 0]
        ss = np.dot(score - score.mean(), score - score.mean())
        if ss > 0:
            beta = np.dot(fte - fte.mean(), score - score.mean()) / ss
            pred = fte.mean() + beta * (score - score.mean())
            sst = np.dot(fte - fte.mean(), fte - fte.mean())
            rec["track_r2"].append(float(1 - np.dot(fte - pred, fte - pred) / sst))
        else:
            rec["track_r2"].append(0.0)
    out = {}
    for k, v in rec.items():
        out[k] = dict(mean=float(np.mean(v)), sd=float(np.std(v)))
    out["lam1_pop"] = lam1
    out["gap_pop"] = gap_true
    return out


def plot_all(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang HK", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, name), dpi=140)
        plt.close(fig)

    xs = np.arange(len(DFS))
    labels = [DF_LABEL[d] for d in DFS]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for key, lab, col in (("kaiser", "Kaiser >1", "#7c7c7c"),
                          ("pa_gauss", "高斯平行分析", "#e45756"),
                          ("pa_tailmatch", "尾部匹配平行分析", "#4c78a8")):
        ax.plot(xs, [res[DF_LABEL[d]][key]["mean"] for d in DFS], marker="o", label=lab, color=col)
    ax.axhline(K_TRUE, color="k", ls="--", lw=1, label="真值 K=3")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("平均选出的因子数")
    ax.set_title("厚尾下因子数怎么选：高斯零分布系统性多报")
    ax.legend()
    save(fig, "fig1_selection.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(xs, [res[DF_LABEL[d]]["eig_analytic_hit"]["mean"] for d in DFS],
            marker="o", color="#e45756", label="高斯解析区间")
    ax.plot(xs, [res[DF_LABEL[d]]["eig_boot_hit"]["mean"] for d in DFS],
            marker="s", color="#4c78a8", label="百分位自助区间")
    ax.axhline(0.95, color="k", ls="--", lw=1, label="名义 95%")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("lambda1 的 95% 区间覆盖率")
    ax.set_title("特征值区间：厚尾把两种区间一起打歪")
    ax.legend()
    save(fig, "fig2_eigenvalue_ci.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(xs, [res[DF_LABEL[d]]["gap_analytic_hit"]["mean"] for d in DFS],
            marker="o", color="#e45756", label="解析间隔区间")
    ax.plot(xs, [res[DF_LABEL[d]]["gap_boot_hit"]["mean"] for d in DFS],
            marker="s", color="#54a24b", label="自助间隔区间")
    ax.axhline(0.95, color="k", ls="--", lw=1, label="名义 95%")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("lambda3-lambda4 的覆盖率")
    ax.set_title("特征间隙区间：判断第 K 个因子是否真存在")
    ax.legend()
    save(fig, "fig3_gap_ci.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(xs, [res[DF_LABEL[d]]["noise_eig"]["mean"] for d in DFS],
            marker="o", color="#f58518", label="噪声头部 lambda4")
    ax.axhline(float(W_POP[K_TRUE]), color="#4c78a8", ls="--", lw=1,
               label="高斯总体噪声 lambda4")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("样本噪声特征值")
    ax.set_title("厚尾把噪声头部顶起来：平行分析为什么会多报")
    ax.legend()
    save(fig, "fig4_noise_bulk.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(xs, [res[DF_LABEL[d]]["track_r2"]["mean"] for d in DFS],
            marker="o", color="#4c78a8", label="样本外一因子 R²")
    ax2 = ax.twinx()
    ax2.plot(xs, [res[DF_LABEL[d]]["subspace"]["mean"] for d in DFS],
             marker="s", color="#e45756", label="子空间误差")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("样本外 R²")
    ax2.set_ylabel("子空间误差")
    ax.set_title("推断坏了，因子本身还能不能用")
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")
    save(fig, "fig5_tracking.png")


def main():
    rng = np.random.default_rng(SEED + 77)
    res = {}
    for df in DFS:
        res[DF_LABEL[df]] = run_df(df, rng)
    res["design"] = dict(N=N, T=T, T_TR=T_TR, K_TRUE=K_TRUE, MC=MC,
                         B_BOOT=B_BOOT, PA_N=PA_N, pop_eigs=W_POP[:6].tolist())
    plot_all(res)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

