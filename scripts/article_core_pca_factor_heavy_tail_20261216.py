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
