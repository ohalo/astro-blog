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
