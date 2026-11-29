---
title: "换一次旋转，因子还是那三个因子，归因却从 87% 变成 36%：varimax 的稳定性与不可辨识边界"
description: "60 资产、600 天的三因子面板上，PCA、varimax 与目标斜交旋转的子空间最大正弦差全部是 0.2030，一位不差；但第一因子的方差归因从 87.38% 被重写成 35.81%。varimax 准则从 0.000382 升到 0.001647，逐列 congruence 却只有约 0.49，并没有还原真实因子身份。200 次块自助下，最差因子载荷相关的 5 分位掉到 0.4724，而子空间最大正弦误差均值只有 0.1887。附完整代码与五张真实计算图。"
publishDate: '2026-11-29T09:40:00Z'
tags:
  - 量化
  - 因子模型
  - 降维
  - 稳健性
  - Python
language: zh
difficulty: advanced
image: "/images/varimax-factor-rotation-stability/fig01_loadings.png"
---

## 一、结论先行：旋转不换子空间，只换解释

因子模型里有个长期被含糊带过的动作：PCA 提取三个因子之后，再做一个 varimax 旋转，理由是「让载荷更好解释」。很少有人追问——这一步到底改变了什么，又保留了什么？

本文用真值已知的三因子面板把这件事算到底。60 个资产、600 天、三个真因子（前两个真实相关 0.6359），每个资产在自己所属因子上载荷 0.9、在另外两个上各 0.35，叠加标准差 0.8 的噪声。结果是：

- **子空间完全不变**。PCA、varimax、目标斜交三种载荷对真实因子张成空间的最大正弦差都是 **0.2030**，精确相同。旋转是用可逆线性变换换坐标轴，不移动那张平面。
- **归因份额被彻底重写**。第一因子的方差贡献从 PCA 的 **87.38%** 变成 varimax 的 **35.81%**，第二、第三因子从 9.23%、3.39% 变成 29.53%、34.66%。真值是三个各占三分之一。
- **简单结构确实变好**，但**因子身份没有恢复**。varimax 准则从 0.000382 升到 0.001647（约 4.3 倍），逐列 congruence 却只有 **0.49** 左右；PCA 未旋转时甚至出现 -0.86、-0.92 的符号翻转。
- **稳定性是分层的**。200 次块自助（块长 20）中，最差因子的载荷相关均值 0.7481、5 分位 **0.4724**；而子空间最大正弦误差均值只有 **0.1887**、95 分位 0.2448。换句话说，你很难说清「第二因子是哪一只」，但「这三个因子张成的空间」一直稳定。

![载荷热图](/images/varimax-factor-rotation-stability/fig01_loadings.png)

图一按真因子分组排列了四张载荷图。真值矩阵是清晰的三条带，PCA 的载荷是混合的，varimax 把带状结构拉回来，斜交版本肉眼几乎与 varimax 一样——这一点后面会给出数字解释。

## 二、旋转不变的到底是什么

把去均值后的收益矩阵做 SVD，取前三右奇异向量作为载荷方向 $A$，分数 $Z=RA$。任何正交旋转 $A\mapsto A Q$ 都满足 $Z Q\,(A Q)'=Z A'$，也就是**重构误差逐点相同**。把载荷列换成斜交变换 $A T$，只要 $T$ 可逆，令 $Z'=Z(T^{-1})'$，同样有 $Z'A'=ZA'$。所以拟合优度、解释方差总量、子空间距离都不可能因为旋转而变化。

![逐列一致性与简单结构准则](/images/varimax-factor-rotation-stability/fig02_congruence.png)

图二左图用只允许列置换和符号翻转的对齐方式（不允许拿真值做线性旋转）比对载荷：PCA 的第二、第三列 congruence 是 **-0.8557** 和 **-0.9227**，说明未旋转的主成分根本不是「某一个真因子」，而是若干真因子的线性混合，且方向还可能是反的。varimax 三列都回到正的 0.49 附近，符号问题解决了，但幅度仍远不到 1。原因是本文刻意给了 0.35 的交叉载荷，加上前两个真因子相关 0.6——真实因子本身就彼此不像正交轴，简单结构准则不可能把它们还原成独立坐标轴。

右图是 varimax 准则 $\sum_j \operatorname{Var}(a_{ij}^2)$：从 0.000382 提高到 0.001647。准则上升说明载荷矩阵更接近「每个资产只在一个因子上重 load」的形态，这是它唯一承诺的东西。把「准则变好」读成「找到了真因子」，是这一步最常见的越界。

## 三、归因漂移：同一张平面，三种故事

因子归因通常按「某因子解释的方差占比」计算。由于 PCA 各主成分的特征值极不均衡（本文前三成分的解释份额是 87.38%、9.23%、3.39%），未旋转的归因几乎把全部功劳记在第一主成分头上。旋转之后，各列的载荷范数与分数方差重新分配，归因就变了。

![三种旋转的归因份额](/images/varimax-factor-rotation-stability/fig05_attribution.png)

图五里真值是三个各 33.33%，varimax 给出 **35.81% / 29.53% / 34.66%**，斜交给出 35.17% / 29.89% / 34.94%，而 PCA 是 87.38% / 9.23% / 3.39%。三个数字讲的是同一份数据、同一张子空间、同一个重构误差，却导出完全不同的「哪个因子更重要」结论。

这不是说 PCA 的归因错了。它回答的是「按方差最大化排出来的第几根轴贡献多少」，而 varimax 回答的是「按简单结构排列后，每一簇因子贡献多少」。两者都是有效描述，但**不能混用**：如果研报前文用 PCA 的特征值排序挑因子，后文却用 varimax 后的归因解释经济含义，读者看到的就是自相矛盾的两套叙事。

![因子分数相关矩阵](/images/varimax-factor-rotation-stability/fig03_factor_corr.png)

分数相关性也有一个反直觉现象。PCA 分数按构造正交，相关是 1.8e-14；但 varimax 之后分数相关升到 **0.7551**——因为正交旋转的是载荷轴，而三个主成分的方差并不相等，把不等方差的轴转过角度后，分数自然产生相关。常见说法「正交旋转保证因子不相关」只在各成分方差相等时才成立，本文数据明确不满足这个前提。真实因子相关是 0.6359，varimax 的 0.7551 反而是高估。

## 四、斜交旋转：期望很高，实际几乎没动

既然真因子相关 0.6359，直觉上斜交旋转应该比正交更合适。本文实现的是目标斜交：以 varimax 的简单结构为目标矩阵，解一个带脊的最小二乘变换 $T$，再用 $Z(T^{-1})'$ 还原分数。

结果有点扫兴。变换矩阵 $T$ 的最大非对角元只有 **0.0143**，几乎就是单位阵；斜交后的载荷 congruence、归因份额、分数相关（0.7513）与 varimax 的差异都在小数点后两三位。图一里斜交热图与 varimax 肉眼难辨，正是这个原因。

我不打算把这个结果包装成「斜交更好」。诚实的解读是：当 varimax 已经把简单结构做出来、且交叉载荷是均匀散布时，目标旋转的最优解本来就靠近正交。这提示了一件事——**换旋转器不是万能药，先看你的载荷矩阵离简单结构有多远**。若真因子之间有强相关且载荷高度集中，斜交才可能实质改变结果；在本文这种均匀交叉载荷的设定下，它只是多了一层几乎恒等的变换。

## 五、块自助：标签会漂，空间不漂

把 600 天按块长 20 重抽 200 次，每次重做 PCA 与旋转，再用只允许置换和符号翻转的对齐方式比对载荷，并计算与参考子空间的最大正弦差。

![自助稳定性分布](/images/varimax-factor-rotation-stability/fig04_bootstrap.png)

最差因子的载荷相关均值 **0.7481**，5 分位掉到 **0.4724**，分布左尾很长；子空间最大正弦误差均值 **0.1887**，95 分位 **0.2448**，和全样本对真值的 0.2030 同一量级。这说明旋转后的因子**标签与逐列载荷**对重抽样敏感，而**因子张成的空间**稳健得多。

落地建议因此很具体：如果你的策略只依赖因子空间——比如用前 K 个主成分做对冲、做风险敞口投影——那么旋转方式基本无所谓；如果你要把「第二因子」解释成某个可交易的经济逻辑，就必须做重抽样检验，看看这个标签在扰动下还认不认得出来。本文的数据给出的答案是：认不太出来。

## 六、完整可运行代码

下面的脚本自包含面板生成、SVD、varimax、目标斜交、Procrustes 对齐、块自助与五张配图，直接运行即可复现 `results.json` 中的每一个数字。

```python
# -*- coding: utf-8 -*-
"""因子旋转的可辨识性边界：varimax / 目标斜交 / 子空间稳定性与归因漂移。
自包含：面板 DGP + PCA + 两种旋转 + Procrustes 对齐 + 块自助 + 5 图 + results.json。
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment

SEED = 20261129
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "varimax-factor-rotation-stability")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

T, P, K = 600, 60, 3
RHO_F = 0.6
NOISE = 0.8


def make_panel(rng):
    """三因子面板：因子 1 与因子 2 相关 RHO_F，载荷有交叉项。"""
    f1 = rng.normal(size=T)
    f2 = RHO_F * f1 + np.sqrt(1 - RHO_F ** 2) * rng.normal(size=T)
    f3 = rng.normal(size=T)
    F = np.column_stack([f1, f2, f3])
    F = (F - F.mean(0)) / F.std(0)
    Lam = np.zeros((P, K))
    for j in range(K):
        idx = np.arange(j * 20, (j + 1) * 20)
        Lam[idx, j] = 0.9
        for l in range(K):
            if l != j:
                Lam[idx, l] = 0.35
    R = F @ Lam.T + rng.normal(scale=NOISE, size=(T, P))
    return R, F, Lam


def pca_loadings(R, k=K):
    """对时间去均值后的收益矩阵做 SVD，返回单位长度载荷方向与分数。"""
    X = R - R.mean(0)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    A = Vt[:k].T
    Z = X @ A
    return A, Z


def varimax(A, gamma=1.0, q=200, tol=1e-10):
    """Kaiser 正交 varimax：最大化每个载荷列平方的方差和。"""
    p, k = A.shape
    Rm = np.eye(k)
    d = 0.0
    for _ in range(q):
        d_old = d
        L = A @ Rm
        u, s, vh = np.linalg.svd(
            A.T @ (L ** 3 - (gamma / p) * L @ np.diag(np.diag(L.T @ L)))
        )
        Rm = u @ vh
        d = float(s.sum())
        if d_old != 0 and d / d_old < 1 + tol:
            break
    return A @ Rm, Rm


def target_oblique(Avar, lam=1e-3):
    """目标斜交旋转：以 varimax 的简单结构为 target 做带脊的线性映射。"""
    p, k = Avar.shape
    G = np.zeros_like(Avar)
    idx = np.argmax(np.abs(Avar), axis=1)
    G[np.arange(p), idx] = np.sign(Avar[np.arange(p), idx])
    Tm = np.linalg.solve(Avar.T @ Avar + lam * np.eye(k), Avar.T @ G)
    Tm = Tm / np.sqrt(np.diag(Tm.T @ Tm))
    return Avar @ Tm, Tm


def scores_from(A_rot, A_base, Z_base, Tm=None):
    """由旋转矩阵生成分数，保证 Z_rot @ A_rot' == Z_base @ A_base'。"""
    if Tm is None:  # 正交旋转
        Rm = np.linalg.lstsq(A_base, A_rot, rcond=None)[0]
        return Z_base @ Rm
    return Z_base @ np.linalg.inv(Tm).T


def subspace_max_sin(A, B):
    QA, _ = np.linalg.qr(A)
    QB, _ = np.linalg.qr(B)
    s = np.linalg.svd(QA.T @ QB, compute_uv=False)
    return float(np.sqrt(max(0.0, 1.0 - min(s) ** 2)))


def congruence(A, Lam):
    """只允许列置换与符号翻转的对齐（不使用真值做线性旋转）。"""
    C = np.abs(np.corrcoef(np.concatenate([A.T, Lam.T], axis=0))[:K, K:])
    rows, cols = linear_sum_assignment(-C)
    aligned = A[:, cols].copy()
    for j in range(K):
        c = np.corrcoef(aligned[:, j], Lam[:, cols[j]])[0, 1]
        aligned[:, j] *= np.sign(c)
    return [float(np.corrcoef(aligned[:, j], Lam[:, j])[0, 1]) for j in range(K)]


def varimax_criterion(A):
    return float(np.sum(np.var(A ** 2, axis=0)))


def attribution(A, Z):
    """因子方差贡献 = 分数方差 × 载荷列范数平方，旋转后总量守恒。"""
    v = np.var(Z, axis=0) * np.sum(A ** 2, axis=0)
    return (v / v.sum()).tolist()


def main():
    rng = np.random.default_rng(SEED)
    R, F, Lam = make_panel(rng)
    A0, Z0 = pca_loadings(R)
    Av, Rm = varimax(A0)
    Ao, Tm = target_oblique(Av)
    Zv = scores_from(Av, A0, Z0)
    Zo = scores_from(Ao, Av, Zv, Tm)
    res = {"seed": SEED, "T": T, "P": P, "K": K, "rho_f": RHO_F, "noise": NOISE}
    res["true_factor_corr"] = float(np.corrcoef(F[:, 0], F[:, 1])[0, 1])
    res["factor_corr"] = {
        "pca": float(np.corrcoef(Z0[:, 0], Z0[:, 1])[0, 1]),
        "varimax": float(np.corrcoef(Zv[:, 0], Zv[:, 1])[0, 1]),
        "oblique": float(np.corrcoef(Zo[:, 0], Zo[:, 1])[0, 1]),
    }
    res["subspace_max_sin"] = {
        "pca": subspace_max_sin(A0, Lam),
        "varimax": subspace_max_sin(Av, Lam),
        "oblique": subspace_max_sin(Ao, Lam),
    }
    res["congruence"] = {
        "pca": congruence(A0, Lam),
        "varimax": congruence(Av, Lam),
        "oblique": congruence(Ao, Lam),
    }
    res["varimax_criterion"] = {"pca": varimax_criterion(A0), "varimax": varimax_criterion(Av)}
    res["attribution"] = {
        "true": attribution(Lam, F), "pca": attribution(A0, Z0),
        "varimax": attribution(Av, Zv), "oblique": attribution(Ao, Zo),
    }
    res["oblique_transform_max_offdiag"] = float(
        np.max(np.abs(Tm - np.diag(np.diag(Tm)))))

    # 图 1：四张载荷热图（按真因子分组排序）
    order = np.concatenate([np.arange(j * 20, (j + 1) * 20) for j in range(K)])
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, (title, A) in zip(axs, [("true", Lam), ("PCA", A0), ("varimax", Av), ("oblique", Ao)]):
        im = ax.imshow(A[order].T, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_title(title); ax.set_xlabel("asset (grouped)")
        ax.set_yticks(range(K)); ax.set_xticks([])
    axs[0].set_ylabel("factor")
    fig.colorbar(im, ax=axs, shrink=0.75, pad=0.01)
    fig.subplots_adjust(left=0.05, right=0.92, wspace=0.08)
    plt.savefig(os.path.join(OUT, "fig01_loadings.png"), dpi=130); plt.close()

    # 图 2：逐列 congruence 与 varimax 准则
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    x = np.arange(K); w = 0.26
    for i, key in enumerate(["pca", "varimax", "oblique"]):
        ax[0].bar(x + (i - 1) * w, res["congruence"][key], w,
                  color=["#c0392b", "#2c7fb8", "#27ae60"][i], label=key)
    ax[0].set_xticks(x); ax[0].set_xticklabels([f"factor {j+1}" for j in range(K)])
    ax[0].set_ylabel("congruence vs true"); ax[0].set_ylim(0, 1.02); ax[0].legend(fontsize=9)
    ax[0].set_title("Individual factor identity")
    keys = ["pca", "varimax"]
    ax[1].bar(keys, [res["varimax_criterion"][k] for k in keys], color=["#c0392b", "#2c7fb8"])
    ax[1].set_ylabel("sum of column var(loading^2)")
    ax[1].set_title("Simple-structure criterion")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig02_congruence.png"), dpi=130); plt.close()

    # 图 3：因子分数相关矩阵
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (title, Z) in zip(axs, [("PCA", Z0), ("varimax", Zv), ("oblique", Zo)]):
        im = ax.imshow(np.corrcoef(Z.T), cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_title(f"{title}: corr(f1,f2)={np.corrcoef(Z[:,0], Z[:,1])[0,1]:.3f}")
        ax.set_xticks(range(K)); ax.set_yticks(range(K))
        fig.colorbar(im, ax=ax, shrink=0.7)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig03_factor_corr.png"), dpi=130); plt.close()

    # 图 4：块自助稳定性（块长 20，B=200）
    B = 200
    brng = np.random.default_rng(SEED + 1)
    min_cong_v, sin_v, min_cong_o, sin_o = [], [], [], []
    block = 20
    for _ in range(B):
        starts = brng.integers(0, T - block, size=T // block)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:T]
        Rb = R[idx]
        Ab, _ = pca_loadings(Rb)
        Abv, _ = varimax(Ab)
        Abo, _ = target_oblique(Abv)
        for A, cl, sl in [(Abv, min_cong_v, sin_v), (Abo, min_cong_o, sin_o)]:
            C = np.abs(np.corrcoef(np.concatenate([A.T, Av.T], axis=0))[:K, K:])
            rows, cols = linear_sum_assignment(-C)
            aligned = A[:, cols].copy()
            for j in range(K):
                c = np.corrcoef(aligned[:, j], Av[:, cols[j]])[0, 1]
                aligned[:, j] *= np.sign(c)
            cl.append(min(float(np.corrcoef(aligned[:, j], Av[:, cols[j]])[0, 1]) for j in range(K)))
            sl.append(subspace_max_sin(A, Av))
    res["bootstrap"] = {
        "B": B, "block": block,
        "min_congruence_mean": {"varimax": float(np.mean(min_cong_v)), "oblique": float(np.mean(min_cong_o))},
        "min_congruence_p05": {"varimax": float(np.quantile(min_cong_v, 0.05)), "oblique": float(np.quantile(min_cong_o, 0.05))},
        "subspace_sin_mean": {"varimax": float(np.mean(sin_v)), "oblique": float(np.mean(sin_o))},
        "subspace_sin_p95": {"varimax": float(np.quantile(sin_v, 0.95)), "oblique": float(np.quantile(sin_o, 0.95))},
    }
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    ax[0].hist(min_cong_v, bins=30, alpha=0.75, color="#2c7fb8", label="varimax")
    ax[0].hist(min_cong_o, bins=30, alpha=0.6, color="#27ae60", label="oblique")
    ax[0].set_xlabel("worst-factor congruence vs reference"); ax[0].legend(fontsize=9)
    ax[0].set_title("Factor labels drift under resampling")
    ax[1].hist(sin_v, bins=30, alpha=0.75, color="#2c7fb8", label="varimax")
    ax[1].hist(sin_o, bins=30, alpha=0.6, color="#27ae60", label="oblique")
    ax[1].set_xlabel("max sin(theta) to reference subspace"); ax[1].legend(fontsize=9)
    ax[1].set_title("But the subspace barely moves")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig04_bootstrap.png"), dpi=130); plt.close()

    # 图 5：归因份额漂移
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(K); w = 0.2
    for i, key in enumerate(["true", "pca", "varimax", "oblique"]):
        ax.bar(x + (i - 1.5) * w, res["attribution"][key], w,
               color=["#333333", "#c0392b", "#2c7fb8", "#27ae60"][i], label=key)
    ax.set_xticks(x); ax.set_xticklabels([f"factor {j+1}" for j in range(K)])
    ax.set_ylabel("share of explained variance"); ax.legend(fontsize=9)
    ax.set_title("Same fit, different attribution")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig05_attribution.png"), dpi=130); plt.close()

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

