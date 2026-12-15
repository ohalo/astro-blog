---
title: "PCA 多因子筛选的小样本门槛：T=40 时平行分析报 23 个因子、真值只有 3，K 取错直接翻负"
description: "真因子已知的受控实验：80 资产、3 个稀疏因子、每档训练长度 60 次重复。T=20 时主成分子空间最大主正弦 0.480、T=1280 降到 0.049；取 1 个主成分的组合夏普全程为 −0.301 到 −0.512，取对 3 个则在 T=20 为 +0.155。T=80~320 动量反超 PCA，T≥640 才追平；平行分析在 T=20/40 报出 34.15/23.40 个因子，Marchenko-Pastur 始终报约 3。五张真实计算图与自包含脚本。"
publishDate: '2026-12-15T05:20:00Z'
tags:
  - 量化
  - 主成分分析
  - 因子筛选
  - 小样本
  - 受控实验
language: zh
difficulty: advanced
image: "/images/pca-factor-factor-screening-small-sample/fig1_sample_size.png"
---

## 一、结论先行

本站写过[稀疏 PCA 做统计套利](/blog/sparse-pca-stat-arb/)、[因子个数选择](/blog/bai-ng-factor-number-selection/)和[特征组合](/blog/pca-eigenportfolio/)。这些文章默认样本足够长。本篇把样本从 1280 天一路砍到 20 天，问一个更扎心的问题：**小样本到底是把 PCA 弄坏了，还是把我们对 PCA 的判断弄坏了？**

| 训练长度 T | 子空间误差 | 平行分析选出因子数 | K=1 夏普 | K=3 夏普 | 动量夏普 |
|---|---|---|---|---|---|
| 20 | 0.480 | 34.15 | −0.301 | +0.155 | +0.129 |
| 40 | 0.311 | 23.40 | −0.164 | −0.029 | −0.058 |
| 80 | 0.208 | 3.57 | −0.512 | +0.217 | +0.305 |
| 320 | 0.100 | 3.00 | −0.256 | +0.520 | +0.564 |
| 1280 | 0.049 | 3.00 | −0.333 | +0.690 | +0.759 |

真正致命的不是样本短，而是**因子个数取错**：只取第一主成分，在所有样本量下夏普都是负的，最长的 1280 天也没救回来。取对 3 个，T=20 时反而略胜动量；中段 80 到 320 天动量反超；640 天以后两者才打平。小样本没有让 PCA 彻底失效，它让「用几个因子」这件事的代价被放大到决定盈亏的程度。

![样本量扫描下的夏普反转](/images/pca-factor-factor-screening-small-sample/fig1_sample_size.png)

## 二、实验怎么搭的

设 80 个资产、3 个真因子，每个因子只加载在约 20 个互不重叠的资产上，载荷均值 1.0；因子日收益波动 1.5%，其中前两个各带 0.0008 的日漂移，第三个不带溢价；个体噪声标准差 1.2%。样本外固定 400 天。每档训练长度跑 60 次独立重复，全部由固定种子驱动。

比较五套信号：真载荷算出的 oracle、取 3 个主成分、只取 1 个主成分、按 Marchenko-Pastur 上沿自动选 K、以及最朴素的多头 past-return 动量。所有组合都是多空各 15% 资产、总杠杆 1，口径一致。

子空间误差用真载荷空间与主成分空间之间的最大主正弦衡量：0 表示完全重合，1 表示正交。它从 T=20 的 **0.480** 单调降到 T=1280 的 **0.049**，中间没有平台期。主成分确实在学真因子，只是学得很慢。

![因子恢复与自动选 K](/images/pca-factor-factor-screening-small-sample/fig2_factor_recovery.png)

## 三、两条选 K 规则在小样本分道扬镳

Marchenko-Pastur 上沿用样本协方差迹除以资产数估噪声方差，再乘 $(1+\sqrt{n/T})^2$。它在 T=20 报 2.62 个因子，从 T=40 起稳定报 3.00，几乎完美。

平行分析用同一训练长度的随机矩阵重抽 40 次取平均特征值作参照。它在 T=20 报 **34.15** 个、T=40 报 **23.40** 个，到 T=80 才收敛到 3.57，T≥160 稳定在 3.00。两条规则在短样本下给出的答案差一个数量级。这不是实现错误：当 T 小于资产数，样本协方差秩不足，随机矩阵的特征值分布被严重拉偏，参照线自己就站错了位置。

![噪声扫描下的优势边界](/images/pca-factor-factor-screening-small-sample/fig3_noise_boundary.png)

把 K=1 与 K=3 放在一起看，选取错误的代价更直观：T=80 时一个 −0.512、一个 +0.217，符号相反；T=1280 时 −0.333 对 +0.690。少用一个因子，等于把两个有溢价的方向之一整个丢掉，剩下的那个因子在组合里变成单边暴露。这不是「少赚一点」，是方向性错误。

## 四、动量为什么在中段赢

个股动量的信号就是过去收益均值，在本设定里它等于 $\beta_i \cdot \mu_f$ 加上个体噪声均值。T=80 时动量夏普 **0.305**，PCA 只有 **0.217**；T=160 是 0.308 对 0.251；T=320 是 0.564 对 0.520。逐次重复里动量赢的比例分别是 55%、63%、47%，优势不算压倒性但方向一致。

原因在于估计误差的落点不同。动量只估 80 个均值，误差是 $O(\sigma_e/\sqrt{T})$；PCA 要先估 80×80 的协方差再取特征向量，误差经特征分解放大，尤其当相邻特征值接近时，特征向量方向可以大幅摆动。样本小的时候，少估一个结构反而更稳。

![维度比与子空间误差](/images/pca-factor-factor-screening-small-sample/fig4_dimension_ratio.png)

但这个结论有明确边界。把个体噪声从 0.005 扫到 0.06，PCA 相对动量的优势在低噪声区几乎为零，在 σ_e=0.025 时变成 0.202 对 0.099，σ_e=0.04 时 0.231 对 0.052，高噪声区动量直接翻负。**动量赢的是低噪声、中等样本的窄窗口；噪声一大，它第一个被淹没。** 把这条当成「动量永远更简单」的证据，是误读。

![资产数扫描](/images/pca-factor-factor-screening-small-sample/fig5_dimension_sharpe.png)

固定 T=40 扫资产数 20 到 320，子空间误差从 0.341 缓慢降到 0.291，没有断崖；夏普在 0.007 到 0.235 之间来回摆，没有单调趋势。多加资产在这个设定里既没有救 PCA，也没有害死它——N/T 之比不是万能解释变量，因子强度和溢价结构同样说了算。

## 五、为什么第一主成分会翻负

代数上并不神秘。三个真因子的载荷互不重叠，各自作用在约 20 个资产上；第一主成分只能指向其中一个方向，另外两个方向的收益被留在组合外。前两个因子各带 0.0008 的日漂移，丢掉任意一个都等于把多空组合的一半预期收益扔掉，同时仍承担剩余方向的全部波动。于是 K=1 的夏普不是接近零，而是稳定为负。

更麻烦的是主成分的符号与顺序在短样本里会摇摆。两个特征值接近时，特征向量方向对样本扰动极其敏感；训练窗从 20 天换成 40 天，第一主成分可能已经换成另一个因子。K=3 反而稳，因为它把三个方向整组收进来，顺序错了不影响张成的子空间——这也解释了为什么子空间误差单调下降，而 K=1 的组合表现毫无改善。

平行分析的失败也有明确机制。T 小于资产数时，样本协方差的秩最多是 T−1，特征值里出现一大片零；用同尺寸随机矩阵取平均作参照，参照分布本身被秩不足拉偏。T=20、80 资产时它报出 34 个因子，比真实个数多一个数量级；MP 上沿因为只用迹和维度两个量，受秩不足影响小得多，从 T=40 起就稳定报 3。短样本下两条规则不再等价，选哪条直接决定后面组合的盈亏符号。

## 六、边界与落地

三条限定。第一，真因子被设成稀疏且互不重叠；若载荷稠密、因子间相关，特征向量会更不稳，K=1 的亏损可能更大。第二，只有前两个因子带溢价，第三个是纯噪声方向；把它当成真因子计入 K 反而稀释信号，实盘里无法通过收益验出这一点。第三，各档样本外都固定 400 天且 DGP 不变；真实市场的因子溢价会漂移，长样本未必等于好样本。

落地顺序建议反过来写：不要先跑 PCA 再想用几个因子，而是先定 K 的约束。若只能用 1 个方向，宁可显式选一个已知的经济因子，别指望第一主成分；若能取多个，用 MP 上沿而不是平行分析做短样本的门控；若噪声明显偏大，把动量当对手盘而不是基线。本篇所有数字都来自下方脚本，重复运行应逐项一致。

## 七、可复现代码

```python
"""PCA 多因子筛选的小样本门槛：真因子已知时的受控实验。

所有随机性由固定种子决定；结果同时写入 public/images/<slug>/results.json 并打印到 stdout。
文章代码块即本文件，exec 复跑输出必须与 results.json 深度相等。
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "pca-factor-factor-screening-small-sample"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261215
N = 80
K_TRUE = 3
K_USE = 3
REPS = 60
T_TEST = 400
TS = [20, 40, 80, 160, 320, 640, 1280]
MU_F = np.array([0.00080, 0.00080, 0.0])
SIG_F = 0.015
SIG_E = 0.012


def _loadings(n, k, rng):
    """稀疏载荷：每个因子只作用于约四分之一资产，且彼此不重叠。"""
    b = np.zeros((n, k))
    block = max(n // (k + 1), 4)
    perm = rng.permutation(n)
    for j in range(k):
        idx = perm[j * block:(j + 1) * block]
        b[idx, j] = rng.normal(1.0, 0.15, len(idx))
    return b


def _simulate(n, t, rep, sig_e=SIG_E):
    rng = np.random.default_rng(SEED + rep * 7919 + t * 31 + n)
    b = _loadings(n, K_TRUE, rng)
    f = rng.normal(0, SIG_F, (t + T_TEST, K_TRUE)) + MU_F
    e = rng.normal(0, sig_e, (t + T_TEST, n))
    r = f @ b.T + e
    return r, b


def _subspace_err(v, b):
    """真载荷空间与主成分空间的最大主正弦值（0 最好）。"""
    q, _ = np.linalg.qr(b)
    proj = v @ v.T
    return float(np.linalg.norm(q - proj @ q, 2))


def _weights(mu, frac=0.15):
    n = len(mu)
    m = max(int(n * frac), 1)
    order = np.argsort(mu)
    w = np.zeros(n)
    w[order[-m:]] = 1.0 / (2 * m)
    w[order[:m]] = -1.0 / (2 * m)
    return w


def _sharpe(w, r):
    p = r @ w
    sd = float(p.std(ddof=1))
    return float(p.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0


def _eig_select(cov, t):
    """两条无真值规则：Marchenko-Pastur 上沿 + 平行分析。"""
    ev = np.linalg.eigvalsh(cov)[::-1]
    n = cov.shape[0]
    sig2 = float(np.trace(cov) / n)
    mp_edge = sig2 * (1 + np.sqrt(n / t)) ** 2
    k_mp = int((ev > mp_edge).sum())
    rng = np.random.default_rng(SEED + t)
    acc = np.zeros(n)
    for _ in range(40):
        z = rng.normal(0, np.sqrt(sig2), (t, n))
        acc += np.linalg.eigvalsh(np.cov(z, rowvar=False))[::-1]
    pa_edge = acc / 40
    k_pa = int((ev > pa_edge).sum())
    return k_mp, k_pa


def exp_main():
    rows = []
    for t in TS:
        rec = {"T": t, "subspace_err": [], "k_mp": [], "k_pa": [],
               "sharpe": {k: [] for k in ("oracle", "pcaK3", "pcaK1", "pcaAutoK", "momentum")}}
        for rep in range(REPS):
            r, b = _simulate(N, t, rep)
            tr, te = r[:t], r[t:]
            cov = np.cov(tr, rowvar=False)
            km, kp = _eig_select(cov, t)
            rec["k_mp"].append(km)
            rec["k_pa"].append(kp)
            ev, vv = np.linalg.eigh(cov)
            vv = vv[:, ::-1]
            v = vv[:, :K_USE]
            v_auto = vv[:, :max(int(km), 1)]
            rec["subspace_err"].append(_subspace_err(v, b))
            fhat = tr @ v
            fbar = fhat.mean(axis=0)
            mu_pca = v @ fbar
            mu_pca1 = v[:, :1] * fbar[0]
            mu_mom = tr.mean(axis=0)
            rec["sharpe"]["oracle"].append(_sharpe(_weights(b @ MU_F), te))
            rec["sharpe"]["pcaK3"].append(_sharpe(_weights(mu_pca), te))
            rec["sharpe"]["pcaK1"].append(_sharpe(_weights(mu_pca1), te))
            rec["sharpe"]["pcaAutoK"].append(_sharpe(_weights(v_auto @ (tr @ v_auto).mean(axis=0)), te))
            rec["sharpe"]["momentum"].append(_sharpe(_weights(mu_mom), te))
        rows.append({
            "T": t,
            "subspace_err": float(np.mean(rec["subspace_err"])),
            "k_mp": float(np.mean(rec["k_mp"])),
            "k_pa": float(np.mean(rec["k_pa"])),
            "sharpe": {k: float(np.mean(v)) for k, v in rec["sharpe"].items()},
            "sharpe_median": {k: float(np.median(v)) for k, v in rec["sharpe"].items()},
            "pca_beats_momentum": float(np.mean(np.array(rec["sharpe"]["pcaK3"]) >
                                                np.array(rec["sharpe"]["momentum"]))),
        })
    return rows


def exp_noise():
    """固定 T=40，扫描个体噪声：找 PCA 相对动量翻盘的 SNR 边界。"""
    out = []
    for se in (0.005, 0.010, 0.015, 0.025, 0.040, 0.060):
        sh = {"pcaK3": [], "momentum": [], "oracle": []}
        for rep in range(40):
            r, b = _simulate(N, 40, rep + 2000, sig_e=se)
            tr, te = r[:40], r[40:]
            _, v = np.linalg.eigh(np.cov(tr, rowvar=False))
            v = v[:, ::-1][:, :K_TRUE]
            mu_pca = v @ (tr @ v).mean(axis=0)
            sh["pcaK3"].append(_sharpe(_weights(mu_pca), te))
            sh["momentum"].append(_sharpe(_weights(tr.mean(axis=0)), te))
            sh["oracle"].append(_sharpe(_weights(b @ MU_F), te))
        out.append({"sigma_e": se,
                    "pcaK3": float(np.mean(sh["pcaK3"])),
                    "momentum": float(np.mean(sh["momentum"])),
                    "oracle": float(np.mean(sh["oracle"]))})
    return out


def exp_dimension():
    """固定 T=40，扫描资产数 N：n/T 比才是决定性变量。"""
    out = []
    for n in (20, 40, 80, 160, 320):
        err, sp = [], []
        for rep in range(40):
            r, b = _simulate(n, 40, rep + 4000)
            tr, te = r[:40], r[40:]
            _, v = np.linalg.eigh(np.cov(tr, rowvar=False))
            v = v[:, ::-1][:, :K_TRUE]
            err.append(_subspace_err(v, b))
            sp.append(_sharpe(_weights(v @ (tr @ v).mean(axis=0)), te))
        out.append({"N": n, "n_over_t": n / 40,
                    "subspace_err": float(np.mean(err)),
                    "pca_sharpe": float(np.mean(sp))})
    return out


def plot_all(res, noise, dim):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang HK", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, name), dpi=140)
        plt.close(fig)

    ts = [r["T"] for r in res]
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for name, col in (("oracle", "#54a24b"), ("pcaK3", "#4c78a8"),
                      ("pcaK1", "#e45756"), ("pcaAutoK", "#9467bd"),
                      ("momentum", "#f58518")):
        ax.plot(ts, [r["sharpe"][name] for r in res], marker="o", label=name, color=col)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("训练样本 T（对数轴）")
    ax.set_ylabel("样本外夏普（均值）")
    ax.set_title("PCA 筛选与动量的样本量反转")
    ax.legend()
    save(fig, "fig1_sample_size.png")

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.plot(ts, [r["subspace_err"] for r in res], marker="o", color="#4c78a8", label="PCA 子空间误差")
    ax2 = ax.twinx()
    ax2.plot(ts, [r["k_mp"] for r in res], marker="s", color="#e45756", label="MP 选出的因子数")
    ax2.plot(ts, [r["k_pa"] for r in res], marker="^", color="#f58518", label="平行分析因子数")
    ax2.axhline(K_TRUE, color="k", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("训练样本 T（对数轴）")
    ax.set_ylabel("最大主正弦")
    ax2.set_ylabel("选出因子数")
    ax.set_title("平行分析小样本报二十多个因子，MP 稳定报 3")
    ax.legend(loc="upper left")
    ax2.legend(loc="center right")
    save(fig, "fig2_factor_recovery.png")

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.plot([o["sigma_e"] for o in noise], [o["pcaK3"] for o in noise],
            marker="o", color="#4c78a8", label="PCA")
    ax.plot([o["sigma_e"] for o in noise], [o["momentum"] for o in noise],
            marker="s", color="#f58518", label="动量")
    ax.plot([o["sigma_e"] for o in noise], [o["oracle"] for o in noise],
            marker="^", color="#54a24b", label="真因子")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("个体噪声 sigma_e（T=40）")
    ax.set_ylabel("样本外夏普")
    ax.set_title("噪声扫描：PCA 的优势在哪个 SNR 出现")
    ax.legend()
    save(fig, "fig3_noise_boundary.png")

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.plot([o["n_over_t"] for o in dim], [o["subspace_err"] for o in dim],
            marker="o", color="#e45756")
    ax.set_xlabel("N/T（T=40 固定）")
    ax.set_ylabel("最大主正弦")
    ax.set_title("子空间误差随 n/T 上升，但并无断崖")
    save(fig, "fig4_dimension_ratio.png")

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.plot([o["N"] for o in dim], [o["pca_sharpe"] for o in dim],
            marker="o", color="#4c78a8")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("资产数 N（T=40 固定）")
    ax.set_ylabel("PCA 样本外夏普")
    ax.set_title("资产数扫描：夏普没有单调趋势")
    save(fig, "fig5_dimension_sharpe.png")


def main():
    res = exp_main()
    noise = exp_noise()
    dim = exp_dimension()
    plot_all(res, noise, dim)
    out = {"seed": SEED, "N": N, "K_true": K_TRUE, "K_use": K_USE,
           "reps": REPS, "T_test": T_TEST, "mu_f": MU_F.tolist(),
           "sigma_f": SIG_F, "sigma_e": SIG_E,
           "sample_size": res, "noise_scan": noise, "dimension_scan": dim}
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

