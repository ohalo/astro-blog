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
