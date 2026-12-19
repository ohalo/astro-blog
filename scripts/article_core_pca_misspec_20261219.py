"""PCA 降维做资产配置：设定错一格结论就偏的受控实验。

真值完全已知：N 个资产由 K_true 个因子驱动，r = F B' + E，
真协方差 Sigma = B B' + diag(psi)。已知真 Sigma 可以算出 oracle GMV
（全局最小方差组合，满仓、可卖空）作为唯一裁判。
比较几条估计路径：
  - 样本协方差（不降维，N/T 大时病态）；
  - PCA 截断到 K 个因子，丢弃方向用平均残余方差补满秩（标准去噪器）；
  - 同一个 PCA 但 K 选错（偏小欠拟合 / 偏大吃噪声）；
  - 低秩协方差不补噪声对角项（奇异，GMV 权重爆炸）。
评价用真 Sigma 算样本外组合方差，与 oracle 的比值；另看权重 L1 距离、
条件数，以及因子强度、样本量 T 两个维度上"设定错一格"的代价。
所有方法吃同一批样本、同一真值；结果写 public/images/<slug>/results.json。
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "pca-factor-portfolio-allocation-misspecification"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261219

N = 40            # 资产数
K_TRUE = 4        # 真因子数
T = 120           # 训练样本（天数）
REPS = 300        # 重复次数
FAC_STRENGTH = 1.0  # 因子载荷强度
PSI = 0.5         # 特质方差基准


def make_data(rng, n, k, T, fac=FAC_STRENGTH):
    """生成因子模型样本，返回 (R (T,n), 真协方差 Sigma (n,n))。"""
    B = rng.normal(0, fac, size=(n, k))          # 载荷 (n,k)
    F = rng.standard_normal(size=(T, k))         # 因子收益
    psi = PSI * np.linspace(0.5, 1.5, n)         # 异质特质方差
    E = rng.standard_normal(size=(T, n)) * np.sqrt(psi)
    R = F @ B.T + E
    Sigma = B @ B.T + np.diag(psi)
    return R, Sigma


def gmv(sigma):
    """满仓、可卖空的全局最小方差组合：w = Sigma^-1 1 / (1' Sigma^-1 1)。"""
    n = sigma.shape[0]
    ones = np.ones(n)
    try:
        inv1 = np.linalg.solve(sigma, ones)
    except np.linalg.LinAlgError:
        return None, float("inf")
    denom = ones @ inv1
    if not np.isfinite(denom) or abs(denom) < 1e-12:
        return None, float("inf")
    w = inv1 / denom
    return w, float(w @ sigma @ w)


def pca_cov(R, K, fill_noise=True):
    """PCA 截断协方差：取前 K 个特征方向，丢弃方向用平均残余方差补满秩。"""
    n = R.shape[1]
    X = R - R.mean(axis=0)
    C = X.T @ X / (len(R) - 1)
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(-vals)
    vals, vecs = vals[order], vecs[:, order]
    K = min(K, n)
    if fill_noise:
        resid = vals[K:].mean() if K < n else 0.0
        cov = vecs[:, :K] @ np.diag(np.maximum(vals[:K] - resid, 0.0) + resid) @ vecs[:, :K].T
        cov += resid * (np.eye(n) - vecs[:, :K] @ vecs[:, :K].T)
        cov = (cov + cov.T) / 2
        return cov
    else:
        return vecs[:, :K] @ np.diag(vals[:K]) @ vecs[:, :K].T


def batch():
    rng = np.random.default_rng(SEED)
    Ks = [1, 2, 3, 4, 6, 8, 12, 20, 40]
    # 主实验：各 K 的样本外组合方差 / oracle
    ratio = {str(k): [] for k in Ks}
    wdist = {str(k): [] for k in Ks}
    cond_sample = []
    rs = []
    for _ in range(REPS):
        R, Sigma = make_data(rng, N, K_TRUE, T)
        w_or, _ = gmv(Sigma)
        v_or = float(w_or @ Sigma @ w_or)   # 统一用真 Sigma 评估
        C_samp = np.cov(R, rowvar=False)
        cond_sample.append(float(np.linalg.cond(C_samp)))
        # 样本协方差：权重在真 Sigma 下的风险
        w_s, _ = gmv(C_samp)
        rs.append(float((w_s @ Sigma @ w_s) / v_or))
        for k in Ks:
            cov = pca_cov(R, k, fill_noise=True)
            w, _ = gmv(cov)
            ratio[str(k)].append(float((w @ Sigma @ w) / v_or))
            wdist[str(k)].append(float(np.linalg.norm(w - w_or, 1)))
    out = {
        "K": Ks,
        "ratio_pca": {k: float(np.mean(v)) for k, v in ratio.items()},
        "ratio_sample": float(np.mean(rs)),
        "wdist_pca": {k: float(np.mean(v)) for k, v in wdist.items()},
        "cond_sample": float(np.median(cond_sample)),
        "cond_sample_p90": float(np.percentile(cond_sample, 90)),
    }

    # 奇异对照：低秩不补噪声对角，直接求 GMV
    sing = {"K": [], "ratio": [], "weight_l1": [], "cond": []}
    rng3 = np.random.default_rng(SEED + 222)
    for k in [2, 4, 8, 20, 40]:
        ratios, wls, conds = [], [], []
        for _ in range(REPS):
            R, Sigma = make_data(rng3, N, K_TRUE, T)
            w_or, _ = gmv(Sigma)
            v_or = float(w_or @ Sigma @ w_or)
            cov = pca_cov(R, k, fill_noise=False)
            conds.append(float(np.linalg.cond(cov)))
            w, _ = gmv(cov)
            if w is None:
                ratios.append(1e6); wls.append(1e6)
            else:
                ratios.append(float((w @ Sigma @ w) / v_or))
                wls.append(float(np.linalg.norm(w, 1)))
        sing["K"].append(k)
        sing["ratio"].append(float(np.median(ratios)))
        sing["weight_l1"].append(float(np.median(wls)))
        sing["cond"].append(float(np.median(conds)))

    # 样本量扫描：K 正确(4) vs K 错(1) vs 样本协方差，T 变化
    Ts = [20, 40, 80, 120, 240, 480]
    tscan = {"T": [], "k4": [], "k1": [], "sample": []}
    for Tt in Ts:
        r4, r1, rsp = [], [], []
        rng4 = np.random.default_rng(SEED + 3000 + Tt)
        for _ in range(REPS):
            R, Sigma = make_data(rng4, N, K_TRUE, Tt)
            w_or, _ = gmv(Sigma)
            v_or = float(w_or @ Sigma @ w_or)
            w4, _ = gmv(pca_cov(R, 4, True))
            w1, _ = gmv(pca_cov(R, 1, True))
            wsp, _ = gmv(np.cov(R, rowvar=False))
            r4.append(float((w4 @ Sigma @ w4) / v_or))
            r1.append(float((w1 @ Sigma @ w1) / v_or))
            rsp.append(float((wsp @ Sigma @ wsp) / v_or))
        tscan["T"].append(Tt)
        tscan["k4"].append(float(np.mean(r4)))
        tscan["k1"].append(float(np.mean(r1)))
        tscan["sample"].append(float(np.mean(rsp)))

    # 因子强度扫描：fac 变化，K 正确 vs K=1
    fscan = {"fac": [], "k4": [], "k1": []}
    for fac in [0.3, 0.5, 1.0, 1.5, 2.0]:
        r4, r1 = [], []
        rng5 = np.random.default_rng(SEED + 5000 + int(fac * 100))
        for _ in range(REPS):
            R, Sigma = make_data(rng5, N, K_TRUE, T, fac=fac)
            w_or, _ = gmv(Sigma)
            v_or = float(w_or @ Sigma @ w_or)
            w4, _ = gmv(pca_cov(R, 4, True))
            w1, _ = gmv(pca_cov(R, 1, True))
            r4.append(float((w4 @ Sigma @ w4) / v_or))
            r1.append(float((w1 @ Sigma @ w1) / v_or))
        fscan["fac"].append(fac)
        fscan["k4"].append(float(np.mean(r4)))
        fscan["k1"].append(float(np.mean(r1)))

    return dict(
        main=out, singular=sing, tscan=tscan, fscan=fscan,
        meta=dict(seed=SEED, N=N, K_TRUE=K_TRUE, T=T, REPS=REPS,
                  fac=FAC_STRENGTH, psi=PSI),
    )


def make_figures(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    m = res["main"]

    # fig1: 因子数 K 扫描
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(m["K"], [m["ratio_pca"][str(k)] for k in m["K"]], "o-", color="#2f8f5b", label="PCA 截断（补噪声）")
    ax.axhline(m["ratio_sample"], color="#b04a4a", ls="--", lw=1.4, label="样本协方差")
    ax.axhline(1.0, color="black", ls=":", lw=1.2, label="oracle = 1")
    ax.axvline(4, color="gray", ls=":", lw=1)
    ax.set_xlabel("PCA 保留的因子数 K（真值 K=4）")
    ax.set_ylabel("样本外组合方差 / oracle")
    ax.set_title("K 选在真值附近最好，选过头逐渐吃掉样本协方差的病态")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_K_scan.png"), dpi=140); plt.close(fig)

    # fig2: 权重 L1 距离
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(m["K"], [m["wdist_pca"][str(k)] for k in m["K"]], "o-", color="#3b6ea8")
    ax.axvline(4, color="gray", ls=":", lw=1)
    ax.set_xlabel("PCA 保留的因子数 K")
    ax.set_ylabel("与 oracle 权重的 L1 距离")
    ax.set_title("方差比接近 1，不等于权重学对了")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_wdist.png"), dpi=140); plt.close(fig)

    # fig3: 奇异对照
    s = res["singular"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(s["K"], s["ratio"], "o-", color="#b04a4a", label="方差比（中位数）")
    ax.axhline(1.0, color="black", ls=":", lw=1.2)
    ax.set_xlabel("保留因子数 K（不补噪声对角）")
    ax.set_ylabel("样本外方差 / oracle")
    ax.set_yscale("symlog")
    ax.set_title("低秩协方差不补噪声项：K<N 时 GMV 直接失效")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_singular.png"), dpi=140); plt.close(fig)

    # fig4: 样本量扫描
    t = res["tscan"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(t["T"], t["k4"], "^-", color="#2f8f5b", label="PCA K=4（对）")
    ax.plot(t["T"], t["k1"], "o-", color="#c98a2b", label="PCA K=1（欠拟合）")
    ax.plot(t["T"], t["sample"], "s--", color="#b04a4a", label="样本协方差")
    ax.axhline(1.0, color="black", ls=":", lw=1.2)
    ax.set_xscale("log")
    ax.set_xlabel("训练样本量 T")
    ax.set_ylabel("样本外方差 / oracle")
    ax.set_title("小样本惩罚设定错误，大样本也不自动原谅欠拟合")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_T_scan.png"), dpi=140); plt.close(fig)

    # fig5: 因子强度扫描
    f = res["fscan"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(f["fac"], f["k4"], "^-", color="#2f8f5b", label="PCA K=4（对）")
    ax.plot(f["fac"], f["k1"], "o-", color="#b04a4a", label="PCA K=1（欠拟合）")
    ax.axhline(1.0, color="black", ls=":", lw=1.2)
    ax.set_xlabel("因子载荷强度")
    ax.set_ylabel("样本外方差 / oracle")
    ax.set_title("因子越弱，欠拟合的代价越被噪声淹没")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_fac_scan.png"), dpi=140); plt.close(fig)


def main():
    res = batch()
    make_figures(res)
    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
