# -*- coding: utf-8 -*-
"""伪回归：两个独立随机游走也能回归出显著关系。
自包含：蒙特卡洛水平/差分回归 + t 虚警率 + R² 虚高 + Durbin-Watson + 协整对照
(Engle-Granger 残差 DF 检验 + super-consistency) + 5 张真实计算图 + results.json。
固定 seed、共同随机数，全部确定性。
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20261130
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "spurious-regression-random-walk")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

REPS = 2500
SAMPLE_T = 200


def ols_tstat(y, x):
    """带截距回归 y~x，返回 (斜率, 斜率t统计量, R², DW)。"""
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    ssr = float(resid @ resid)
    sxx = float(((x - x.mean()) ** 2).sum())
    sigma2 = ssr / (n - 2)
    se_b = np.sqrt(sigma2 / sxx) if sxx > 0 else np.inf
    tstat = beta[1] / se_b
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ssr / sst if sst > 0 else 0.0
    dr = np.diff(resid)
    dw = float(dr @ dr) / ssr if ssr > 0 else 0.0
    return beta[1], tstat, r2, dw


def main():
    res = {}
    # ---- 共同随机数：先生成足够长的增量，不同 T 取前 T 段 ----
    rng = np.random.default_rng(SEED)
    T_max = 1000
    dx_all = rng.normal(size=(REPS, T_max))
    dy_all = rng.normal(size=(REPS, T_max))

    Ts = [50, 100, 250, 500, 1000]
    size_level, size_diff = [], []
    r2_means, dw_means = [], []
    t_abs_means = []
    for T in Ts:
        dl = dx_all[:, :T]; dy = dy_all[:, :T]
        x = np.cumsum(dl, axis=1)
        y = np.cumsum(dy, axis=1)
        tl = np.empty(REPS); td = np.empty(REPS)
        r2s = np.empty(REPS); dws = np.empty(REPS)
        for i in range(REPS):
            _, tl[i], r2s[i], dws[i] = ols_tstat(y[i], x[i])
            _, td[i], _, _ = ols_tstat(np.diff(y[i]), np.diff(x[i]))
        size_level.append(float((np.abs(tl) > 1.96).mean()))
        size_diff.append(float((np.abs(td) > 1.96).mean()))
        r2_means.append(float(r2s.mean()))
        dw_means.append(float(dws.mean()))
        t_abs_means.append(float(np.abs(tl).mean()))
    res["scale"] = {
        "T": Ts, "size_level": size_level, "size_diff": size_diff,
        "r2_mean": r2_means, "dw_mean": dw_means, "t_abs_mean": t_abs_means,
        "reps": REPS,
    }

    # 图1：t 虚警率随样本量上升（反直觉：样本越多越容易"显著"）
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.plot(Ts, size_level, "o-", color="#d62728", lw=2, label="level regression |t|>1.96")
    ax.axhline(0.05, color="k", ls="--", label="nominal 5%")
    ax.set_xscale("log"); ax.set_xlabel("sample size T")
    ax.set_ylabel("false rejection rate"); ax.set_ylim(0, 1.02)
    ax.set_title("More data -> MORE spurious significance")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig01_size_vs_T.png"), dpi=130); plt.close()

    # 图2：R² 虚高，即使两序列完全独立
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.plot(Ts, r2_means, "s-", color="#ff7f0e", lw=2)
    ax.set_xscale("log"); ax.set_xlabel("sample size T")
    ax.set_ylabel("mean R² of y~x"); ax.set_ylim(0, 1.02)
    ax.set_title("Independent random walks still give a high R²")
    ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig02_r2_inflation.png"), dpi=130); plt.close()

    # 图3：DW 分布——伪回归残差强正自相关，DW 贴近 0； stationary 对照贴近 2
    rng3 = np.random.default_rng(SEED + 3)
    xw = np.cumsum(rng3.normal(size=(REPS, SAMPLE_T)), axis=1)
    yw = np.cumsum(rng3.normal(size=(REPS, SAMPLE_T)), axis=1)
    dw_sp = np.empty(REPS)
    for i in range(REPS):
        _, _, _, dw_sp[i] = ols_tstat(yw[i], xw[i])
    # 对照：平稳 AR(1) 序列回归
    dw_st = np.empty(REPS)
    for i in range(REPS):
        xs = rng3.normal(size=SAMPLE_T)
        ys = 0.5 * xs + rng3.normal(size=SAMPLE_T)
        _, _, _, dw_st[i] = ols_tstat(ys, xs)
    res["dw_dist"] = {
        "spurious_mean": float(dw_sp.mean()), "spurious_p90": float(np.quantile(dw_sp, 0.9)),
        "stationary_mean": float(dw_st.mean()), "stationary_p10": float(np.quantile(dw_st, 0.1)),
    }
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    bins = np.linspace(0, 3, 40)
    ax.hist(dw_sp, bins=bins, density=True, alpha=0.7, color="#d62728", label="random walks")
    ax.hist(dw_st, bins=bins, density=True, alpha=0.6, color="#2ca02c", label="stationary")
    ax.axvline(2.0, color="k", ls="--", label="DW=2 (no autocorr)")
    ax.set_xlabel("Durbin-Watson"); ax.set_ylabel("density")
    ax.set_title("Spurious residuals pile up near DW=0")
    ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig03_dw.png"), dpi=130); plt.close()

    # 图4：一阶差分修复虚警——同一批路径，水平 vs 差分（共同随机数）
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.plot(Ts, size_level, "o-", color="#d62728", label="level")
    ax.plot(Ts, size_diff, "s-", color="#2ca02c", label="first difference")
    ax.axhline(0.05, color="k", ls="--", label="nominal 5%")
    ax.set_xscale("log"); ax.set_xlabel("sample size T")
    ax.set_ylabel("false rejection rate"); ax.set_ylim(0, 1.02)
    ax.set_title("Differencing restores the nominal size")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig04_differencing_fix.png"), dpi=130); plt.close()

    # 图5：协整对照——差分不是万能，真有长期关系时差分丢失信息
    # DGP: x 随机游走, u=AR(1,0.7) 平稳, y=BETA*x+u -> 协整
    BETA = 1.5
    rng5 = np.random.default_rng(SEED + 5)
    CoRep = 800
    Tc = 300
    b_level = np.empty(CoRep); b_diff = np.empty(CoRep)
    df_t = np.empty(CoRep)  # Engle-Granger: 残差单位根 DF t 统计量
    b_false = np.empty(CoRep)  # 无协整情形的水平斜率（仅参照）
    for i in range(CoRep):
        xc = np.cumsum(rng5.normal(size=Tc))
        u = np.empty(Tc); u[0] = rng5.normal()
        for t in range(1, Tc):
            u[t] = 0.7 * u[t - 1] + rng5.normal()
        yc = BETA * xc + u
        b_level[i], _, _, _ = ols_tstat(yc, xc)
        b_diff[i], _, _, _ = ols_tstat(np.diff(yc), np.diff(xc))
        # DF 检验：对水平回归残差做 Δê = gamma*ê_{t-1} + noise
        Xl = np.column_stack([np.ones(Tc), xc])
        bl, *_ = np.linalg.lstsq(Xl, yc, rcond=None)
        e = yc - Xl @ bl
        de = np.diff(e); elag = e[:-1]
        Xd = np.column_stack([np.ones(Tc - 1), elag])
        gd, *_ = np.linalg.lstsq(Xd, de, rcond=None)
        rd = de - Xd @ gd
        s2 = float(rd @ rd) / (Tc - 3)
        se_g = np.sqrt(s2 / float(((elag - elag.mean()) ** 2).sum()))
        df_t[i] = gd[1] / se_g
        # 无协整：u 也换成随机游走
        uf = np.cumsum(rng5.normal(size=Tc))
        yf = BETA * xc + uf
        b_false[i], _, _, _ = ols_tstat(yf, xc)
    res["cointegration"] = {
        "beta_true": BETA,
        "b_level_mean": float(b_level.mean()), "b_level_sd": float(b_level.std(ddof=1)),
        "b_diff_mean": float(b_diff.mean()), "b_diff_sd": float(b_diff.std(ddof=1)),
        "b_false_mean": float(b_false.mean()), "b_false_sd": float(b_false.std(ddof=1)),
        "df_t_mean": float(df_t.mean()), "df_t_p05": float(np.quantile(df_t, 0.05)),
        "df_t_reject": float((df_t < -3.34).mean()),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].hist(b_level - BETA, bins=40, density=True, alpha=0.7, color="#1f77b4", label="level (cointegrated)")
    axes[0].hist(b_diff - BETA, bins=40, density=True, alpha=0.6, color="#ff7f0e", label="first difference")
    axes[0].axvline(0, color="k", ls="--")
    axes[0].set_xlabel("β estimate - true"); axes[0].set_ylabel("density")
    axes[0].set_title("Level is super-consistent; diff wastes long-run info")
    axes[0].legend(fontsize=8)
    axes[1].hist(df_t, bins=40, density=True, alpha=0.75, color="#2ca02c", label="cointegrated resid")
    axes[1].axvline(-3.34, color="r", ls="--", label="DF 5% crit")
    axes[1].set_xlabel("DF t-statistic on residual"); axes[1].set_ylabel("density")
    axes[1].set_title("Engle-Granger: residual looks stationary")
    axes[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig05_cointegration.png"), dpi=130); plt.close()

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(res, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
