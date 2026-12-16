"""PCA 多因子筛选的共同随机数受控实验。

问题：比较两种筛选方法（PCA 主成分 vs 单因子 IC 筛选）谁的组合更好时，
独立同分布抽样让方法差异被市场共同噪声淹没。让两方法吃同一批收益路径
（共同随机数），配对差的相关系数把差异的标准误压下来，才看得清方法差别。
四组实验：配对vs独立的标准误、样本门槛、因子相关结构、识别相关性的边界。
结果写入 public/images/<slug>/results.json，stdout 打印同一份 JSON。
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "pca-factor-factor-screening-common-rng"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261216
P = 40          # 候选因子数
K = 3           # 真因子数
RHO = 0.55      # 真因子间相关（生成载荷）
SIG_F = 1.0
SIG_E = 0.6
N_PATH = 400    # 蒙特卡洛路径数（共同随机数批次）


def _loadings(rng, p=P, k=K, rho=RHO):
    """构造相关因子：公共成分 + 个体特质，使因子相关矩阵非对角为 rho。"""
    common = rng.normal(0, 1, (p, 1))
    idio = rng.normal(0, 1, (p, k))
    F = np.sqrt(rho) * common + np.sqrt(1 - rho) * idio
    return F


def _one_batch(rng, T, p=P, k=K, rho=RHO, signal=1.0):
    """生成一批 (X, r)：X 是 p 个标准化因子收益，r 由 k 个隐藏方向驱动。"""
    lam = _loadings(rng, p, k, rho)
    F = rng.normal(0, SIG_F, (T, k))
    # 收益由 k 个正交方向驱动，因子暴露 lam
    beta = rng.normal(0, 1, k)
    beta /= np.linalg.norm(beta)
    sig = F @ beta * signal * SIG_F
    X = F @ lam.T + rng.normal(0, SIG_E, (T, p))
    X = (X - X.mean(0)) / (X.std(0) + 1e-12)
    r = sig + rng.normal(0, SIG_E, T)
    return X, r


def _long_only_sharpe(X, r, method):
    """用训练数据挑组合权重，返回样本内方向在收益上的 t 值（当作可比的"发现强度"）。"""
    T, p = X.shape
    if method == "ew":
        w = np.ones(p) / p
    elif method == "ic":
        ic = (X * (r - r.mean())[:, None]).mean(0)
        k = max(1, p // 10)
        idx = np.argsort(-np.abs(ic))[:k]
        w = np.zeros(p)
        w[idx] = np.sign(ic[idx]) / k
    elif method == "pca":
        # 对因子协方差做特征分解，取第一主成分方向
        C = X.T @ X / T
        vals, vecs = np.linalg.eigh(C)
        v = vecs[:, -1]
        corr = X @ v
        w = v * np.sign(np.dot(corr, r - r.mean()))
    else:
        raise ValueError(method)
    score = X @ w
    score = (score - score.mean()) / (score.std() + 1e-12)
    tstat = np.dot(score, r - r.mean()) / (np.sqrt(T) * (r.std() + 1e-12))
    return float(tstat)


def _paired_experiment(T, signal=1.0):
    """共同随机数：两方法在同一批 X,r 上算；独立：两方法各用一批。"""
    rng = np.random.default_rng(SEED + T)
    paired = {"pca": [], "ic": [], "ew": []}
    indep_a = []
    indep_b = []
    for _ in range(N_PATH):
        X, r = _one_batch(rng, T, signal=signal)
        tp = _long_only_sharpe(X, r, "pca")
        ti = _long_only_sharpe(X, r, "ic")
        paired["pca"].append(tp)
        paired["ic"].append(ti)
        paired["ew"].append(_long_only_sharpe(X, r, "ew"))
        # 独立批次：同样分布但不同随机数
        Xa, ra = _one_batch(rng, T, signal=signal)
        Xb, rb = _one_batch(rng, T, signal=signal)
        indep_a.append(_long_only_sharpe(Xa, ra, "pca"))
        indep_b.append(_long_only_sharpe(Xb, rb, "ic"))
    return paired, indep_a, indep_b


def exp_se_vs_independent():
    """实验1：配对差 vs 独立差的标准误，随样本量 T 变化。"""
    out = {}
    for T in (20, 40, 80, 160, 320):
        paired, ia, ib = _paired_experiment(T)
        d_pair = np.asarray(paired["pca"]) - np.asarray(paired["ic"])
        d_indep = np.asarray(ia) - np.asarray(ib)
        corr = float(np.corrcoef(paired["pca"], paired["ic"])[0, 1])
        out[str(T)] = dict(
            mean_pair=float(d_pair.mean()), mean_indep=float(d_indep.mean()),
            se_pair=float(d_pair.std(ddof=1) / np.sqrt(N_PATH)),
            se_indep=float(d_indep.std(ddof=1) / np.sqrt(N_PATH)),
            corr=corr,
            var_ratio=float(d_pair.var(ddof=1) / d_indep.var(ddof=1)),
        )
    return out


def exp_sample_threshold():
    """实验2：共同随机数下，PCA 与 IC 的配对差是否随样本量转正（用 t 判定）。"""
    out = {}
    for T in (20, 40, 80, 160, 320, 640):
        paired, _, _ = _paired_experiment(T)
        d = np.asarray(paired["pca"]) - np.asarray(paired["ic"])
        se = d.std(ddof=1) / np.sqrt(N_PATH)
        t = d.mean() / se if se > 0 else 0.0
        out[str(T)] = dict(mean_diff=float(d.mean()), t=float(t),
                           pca=float(np.mean(paired["pca"])),
                           ic=float(np.mean(paired["ic"])),
                           ew=float(np.mean(paired["ew"])))
    return out


def exp_corr_structure():
    """实验3：因子相关 rho 越高，PCA 越该占优；配对差的均值与 t 如何变。"""
    out = {}
    for rho in (0.0, 0.3, 0.55, 0.8, 0.95):
        rng = np.random.default_rng(SEED + int(rho * 1000))
        d = []
        for _ in range(N_PATH):
            lam = _loadings(rng, P, K, rho)
            F = rng.normal(0, SIG_F, (120, K))
            beta = rng.normal(0, 1, K); beta /= np.linalg.norm(beta)
            sig = F @ beta
            X = F @ lam.T + rng.normal(0, SIG_E, (120, P))
            X = (X - X.mean(0)) / (X.std(0) + 1e-12)
            r = sig + rng.normal(0, SIG_E, 120)
            d.append(_long_only_sharpe(X, r, "pca") - _long_only_sharpe(X, r, "ic"))
        d = np.asarray(d)
        se = d.std(ddof=1) / np.sqrt(N_PATH)
        out[str(rho)] = dict(mean_diff=float(d.mean()),
                             t=float(d.mean() / se) if se > 0 else 0.0,
                             se=float(se))
    return out


def exp_corr_boundary():
    """实验4：两方法相关性越高，配对越省方差；SE 比 = sqrt(1−corr) 的量纲核对。"""
    out = {}
    for T in (40, 80, 160):
        paired, ia, ib = _paired_experiment(T)
        a = np.asarray(paired["pca"]); b = np.asarray(paired["ic"])
        corr = float(np.corrcoef(a, b)[0, 1])
        d_pair = a - b
        se_pair = d_pair.std(ddof=1) / np.sqrt(N_PATH)
        se_indep = np.sqrt(a.var(ddof=1) / N_PATH + np.asarray(ib).var(ddof=1) / N_PATH)
        # 理论：Var(A−B)=VarA+VarB−2ρ√(VarA VarB)
        the_var = a.var(ddof=1) + b.var(ddof=1) - 2 * corr * np.sqrt(a.var(ddof=1) * b.var(ddof=1))
        out[str(T)] = dict(corr=corr, se_pair=float(se_pair),
                           se_indep=float(se_indep),
                           se_ratio=float(se_pair / se_indep),
                           the_se_ratio=float(np.sqrt(max(1e-12, the_var) / (a.var(ddof=1) + b.var(ddof=1)))))
    return out


def main():
    res = dict(config=dict(P=P, K=K, RHO=RHO, SIG_F=SIG_F, SIG_E=SIG_E,
                           N_PATH=N_PATH, SEED=SEED),
               se_vs_independent=exp_se_vs_independent(),
               sample_threshold=exp_sample_threshold(),
               corr_structure=exp_corr_structure(),
               corr_boundary=exp_corr_boundary())
    # 绘图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang HK", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    def save(fig, name):
        fig.tight_layout(); fig.savefig(os.path.join(OUT, name), dpi=140); plt.close(fig)

    Ts = sorted(res["se_vs_independent"], key=int)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot([int(t) for t in Ts], [res["se_vs_independent"][t]["se_pair"] for t in Ts],
            marker="o", label="配对差 SE")
    ax.plot([int(t) for t in Ts], [res["se_vs_independent"][t]["se_indep"] for t in Ts],
            marker="s", label="独立差 SE")
    ax.set_xlabel("样本量 T"); ax.set_ylabel("方法差异的标准误")
    ax.set_title("同一批数据做比较，差异的标准误被压下来")
    ax.legend(); save(fig, "fig1_se_compare.png")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot([int(t) for t in Ts], [res["se_vs_independent"][t]["corr"] for t in Ts],
            marker="o", color="#4c78a8", label="两方法相关系数")
    ax2 = ax.twinx()
    ax2.plot([int(t) for t in Ts], [res["se_vs_independent"][t]["var_ratio"] for t in Ts],
             marker="s", color="#e45756", label="配对/独立 方差比")
    ax.set_xlabel("样本量 T"); ax.set_ylabel("相关系数")
    ax2.set_ylabel("方差比")
    ax.set_title("配对省方差，来自两方法共享的市场噪声")
    ax.legend(loc="upper left"); ax2.legend(loc="upper right")
    save(fig, "fig2_corr_variance.png")

    Tt = sorted(res["sample_threshold"], key=int)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot([int(t) for t in Tt], [res["sample_threshold"][t]["pca"] for t in Tt],
            marker="o", label="PCA 筛选")
    ax.plot([int(t) for t in Tt], [res["sample_threshold"][t]["ic"] for t in Tt],
            marker="s", label="IC 筛选")
    ax.plot([int(t) for t in Tt], [res["sample_threshold"][t]["ew"] for t in Tt],
            marker="^", label="等权")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("样本量 T"); ax.set_ylabel("发现强度 t 值")
    ax.set_title("有监督 IC 全程领先，配对比较让差距估计更稳")
    ax.legend(); save(fig, "fig3_sample_threshold.png")

    rhos = sorted(res["corr_structure"], key=float)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot([float(r) for r in rhos], [res["corr_structure"][r]["mean_diff"] for r in rhos],
            marker="o", color="#54a24b")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("因子相关 rho"); ax.set_ylabel("PCA−IC 平均差")
    ax.set_title("因子相关越高，IC 的领先反而收窄")
    save(fig, "fig4_corr_structure.png")

    Tb = sorted(res["corr_boundary"], key=int)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot([int(t) for t in Tb], [res["corr_boundary"][t]["se_ratio"] for t in Tb],
            marker="o", label="实测 SE 比")
    ax.plot([int(t) for t in Tb], [res["corr_boundary"][t]["the_se_ratio"] for t in Tb],
            marker="o", ls="--", label="理论 sqrt(1−rho)")
    ax.set_xlabel("样本量 T"); ax.set_ylabel("配对/独立 SE 比")
    ax.set_title("SE 比与相关系数对得上")
    ax.legend(); save(fig, "fig5_corr_boundary.png")

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
