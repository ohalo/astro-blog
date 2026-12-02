# -*- coding: utf-8 -*-
"""面板单位根与截面相关：IPS / 横截面去均值 / CADF 的尺寸、功效与因子载荷异质性。
自包含：模拟面板 DGP + 批量 OLS 的 ADF/CADF t 统计量 + 蒙特卡洛临界值 + 5 张真实计算图与 results.json。
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20261202
N_PANEL = 40
T_PANEL = 120
B_CALIB = 800
B_SCAN = 500
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "panel-unit-root-cross-sectional-dependence")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def simulate_panel(rng, n, t, rho_y, rho_f, loading_disp):
    """生成 n 条序列、t+1 期观测：y_it = rho_y*y_i,t-1 + beta_i*f_t + eps_it。"""
    f = np.zeros(t + 1)
    for s in range(1, t + 1):
        f[s] = rho_f * f[s - 1] + rng.normal()
    f = f / f.std(ddof=1)
    beta = 1.0 + loading_disp * rng.standard_normal(n)
    eps = rng.standard_normal((n, t + 1))
    y = np.zeros((n, t + 1))
    for s in range(1, t + 1):
        y[:, s] = rho_y * y[:, s - 1] + beta * f[s] + eps[:, s]
    return y, beta, f


def ols_t_batch(x, dep):
    """对所有面板批量 OLS，返回斜率列（第 1 列）的 t 值。"""
    xtx = np.einsum("nli,nlj->nij", x, x)
    xty = np.einsum("nli,nl->ni", x, dep)
    inv = np.linalg.inv(xtx)
    beta = np.einsum("nij,nj->ni", inv, xty)
    resid = dep - np.einsum("nli,ni->nl", x, beta)
    dof = x.shape[1] - x.shape[2]
    s2 = np.sum(resid * resid, axis=1) / dof
    var_slope = s2 * inv[:, 1, 1]
    return beta[:, 1] / np.sqrt(np.maximum(var_slope, 1e-12))


def panel_stats(y):
    """返回三种面板统计量的个体 t 均值：IPS、去均值后 ADF、CADF/CIPS。"""
    dep = y[:, 2:] - y[:, 1:-1]              # Δy_t
    ylag = y[:, 1:-1]                        # y_{t-1}
    dylag = y[:, 1:-1] - y[:, :-2]           # Δy_{t-1}
    length = dep.shape[1]
    ones = np.ones((y.shape[0], length, 1))

    x_ips = np.concatenate([ones, ylag[:, :, None], dylag[:, :, None]], axis=2)
    t_ips = ols_t_batch(x_ips, dep)

    ybar = y.mean(axis=0)
    yd = y - ybar[None, :]
    dep_d = yd[:, 2:] - yd[:, 1:-1]
    ylag_d = yd[:, 1:-1]
    dylag_d = yd[:, 1:-1] - yd[:, :-2]
    x_d = np.concatenate([ones, ylag_d[:, :, None], dylag_d[:, :, None]], axis=2)
    t_demean = ols_t_batch(x_d, dep_d)

    ybar_lag = np.broadcast_to(ybar[1:-1, None], (y.shape[0], length, 1))
    dybar_t = np.broadcast_to((ybar[2:] - ybar[1:-1])[:, None], (y.shape[0], length, 1))
    dybar_lag = np.broadcast_to((ybar[1:-1] - ybar[:-2])[:, None], (y.shape[0], length, 1))
    x_cadf = np.concatenate([ones, ylag[:, :, None], dylag[:, :, None],
                             ybar_lag, dybar_t, dybar_lag], axis=2)
    t_cadf = ols_t_batch(x_cadf, dep)
    return t_ips.mean(), t_demean.mean(), t_cadf.mean()


def simulate_stats_batch(seed, reps, n, t, rho_y, rho_f, disp):
    rng = np.random.default_rng(seed)
    out = np.empty((reps, 3))
    for b in range(reps):
        y, _, _ = simulate_panel(rng, n, t, rho_y, rho_f, disp)
        out[b] = panel_stats(y)
    return out


def reject_rate(stats_5, crit_5):
    return {k: float(np.mean(stats_5[:, j] < crit_5[j]))
            for j, k in enumerate(["ips", "demean", "cips"])}


def main():
    results = {"seed": SEED, "n": N_PANEL, "t": T_PANEL,
               "b_calib": B_CALIB, "b_scan": B_SCAN}

    # ---------- 实验 1：独立面板基准（截面相关为 0） ----------
    ind = simulate_stats_batch(SEED + 1, B_CALIB, N_PANEL, T_PANEL, 1.0, 0.0, 0.0)
    crit_ind = np.quantile(ind, 0.05, axis=0)
    results["independent_null"] = {
        "critical_5pct": {k: float(v) for k, v in zip(["ips", "demean", "cips"], crit_ind)},
        "mean": {k: float(v) for k, v in zip(["ips", "demean", "cips"], ind.mean(axis=0))},
        "sd": {k: float(v) for k, v in zip(["ips", "demean", "cips"], ind.std(axis=0, ddof=1))},
    }
    results["independent_null"]["size"] = reject_rate(ind, crit_ind)

    # ---------- 实验 2：共同因子下，用独立基准临界值会伪拒绝 ----------
    fac = simulate_stats_batch(SEED + 2, B_CALIB, N_PANEL, T_PANEL, 1.0, 0.6, 0.5)
    crit_fac = np.quantile(fac, 0.05, axis=0)
    results["factor_null"] = {
        "rho_f": 0.6, "loading_disp": 0.5,
        "critical_5pct": {k: float(v) for k, v in zip(["ips", "demean", "cips"], crit_fac)},
        "mean": {k: float(v) for k, v in zip(["ips", "demean", "cips"], fac.mean(axis=0))},
        "sd": {k: float(v) for k, v in zip(["ips", "demean", "cips"], fac.std(axis=0, ddof=1))},
        "size_with_independent_crit": reject_rate(fac, crit_ind),
        "size_with_factor_crit": reject_rate(fac, crit_fac),
        "samples": fac,
    }

    # ---------- 实验 3：载荷异质性扫描 ----------
    disp_rows = []
    for disp in [0.0, 0.1, 0.3, 0.6, 1.0]:
        st = simulate_stats_batch(SEED + 10 + int(disp * 100), B_SCAN,
                                  N_PANEL, T_PANEL, 1.0, 0.6, disp)
        r_ind = reject_rate(st, crit_ind)
        r_fac = reject_rate(st, crit_fac)
        disp_rows.append({
            "loading_disp": disp,
            "ips_ind_crit": r_ind["ips"],
            "demean_ind_crit": r_ind["demean"],
            "cips_ind_crit": r_ind["cips"],
            "ips_fac_crit": r_fac["ips"],
            "demean_fac_crit": r_fac["demean"],
            "cips_fac_crit": r_fac["cips"],
        })
    results["loading_dispersion_scan"] = disp_rows

    # ---------- 实验 4：因子持续性扫描（临界值固定在 rho_f=0.6） ----------
    rho_rows = []
    for rf in [0.0, 0.3, 0.6, 0.9]:
        st = simulate_stats_batch(SEED + 20 + int(rf * 10), B_SCAN,
                                  N_PANEL, T_PANEL, 1.0, rf, 0.5)
        r_fac = reject_rate(st, crit_fac)
        rho_rows.append({
            "rho_f": rf,
            "ips": r_fac["ips"], "demean": r_fac["demean"], "cips": r_fac["cips"],
            "mean_cips": float(np.mean(st[:, 2])),
        })
    results["factor_persistence_scan"] = rho_rows

    # ---------- 实验 5：平稳备择下的功效 ----------
    power_rows = []
    for rho_y in [0.98, 0.95, 0.90, 0.85]:
        st = simulate_stats_batch(SEED + 30 + int((1.0 - rho_y) * 1000), B_SCAN,
                                  N_PANEL, T_PANEL, rho_y, 0.6, 0.5)
        r_fac = reject_rate(st, crit_fac)
        power_rows.append({
            "rho_y": rho_y,
            "ips": r_fac["ips"], "demean": r_fac["demean"], "cips": r_fac["cips"],
            "mean_cips": float(np.mean(st[:, 2])),
        })
    results["power_scan"] = power_rows

    # ---------- 图 1：一条共同因子驱动的面板 ----------
    rng_show = np.random.default_rng(SEED + 99)
    y_show, beta_show, f_show = simulate_panel(rng_show, N_PANEL, T_PANEL, 1.0, 0.6, 0.5)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i in range(8):
        ax.plot(y_show[i], lw=1, alpha=0.8, label=f"series {i+1}" if i < 3 else None)
    ax.set_xlabel("time")
    ax.set_ylabel("level y_it")
    ax.set_title("Unit-root panel driven by one common factor (first 8 series)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_panel_paths.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 2：三种统计量的零分布 ----------
    fig, ax = plt.subplots(figsize=(9, 4.8))
    cols = {"ips": "#c0392b", "demean": "#e67e22", "cips": "#2471a3"}
    for j, key in enumerate(["ips", "demean", "cips"]):
        ax.hist(fac[:, j], bins=45, density=True, histtype="step", lw=1.6,
                color=cols[key], label=f"{key} crit={crit_fac[j]:.2f}")
        ax.axvline(crit_fac[j], color=cols[key], ls=":", lw=1.2)
    ax.set_xlabel("panel ADF statistic (mean t)")
    ax.set_ylabel("density")
    ax.set_title("Factor null: IPS shifts left, CADF keeps the nominal 5% tail")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_t_distributions.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 3：载荷异质性 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ds = [r["loading_disp"] for r in disp_rows]
    ax.plot(ds, [r["ips_ind_crit"] for r in disp_rows], "o-",
            color="#c0392b", label="IPS, independent critical")
    ax.plot(ds, [r["demean_ind_crit"] for r in disp_rows], "s-",
            color="#e67e22", label="demeaned, independent critical")
    ax.plot(ds, [r["cips_fac_crit"] for r in disp_rows], "^-",
            color="#2471a3", label="CIPS, factor critical")
    ax.axhline(0.05, color="grey", ls=":", lw=1)
    ax.set_xlabel("loading dispersion (beta_i = 1 + disp * N(0,1))")
    ax.set_ylabel("size at nominal 5%")
    ax.set_title("Demeaning works only when factor loadings are identical")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_loading_dispersion.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 4：因子持续性 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    rfs = [r["rho_f"] for r in rho_rows]
    ax.plot(rfs, [r["ips"] for r in rho_rows], "o-", color="#c0392b", label="IPS")
    ax.plot(rfs, [r["demean"] for r in rho_rows], "s-", color="#e67e22", label="demeaned")
    ax.plot(rfs, [r["cips"] for r in rho_rows], "^-", color="#2471a3", label="CIPS")
    ax.axhline(0.05, color="grey", ls=":", lw=1)
    ax.set_xlabel("factor AR(1) persistence")
    ax.set_ylabel("size with factor-calibrated critical")
    ax.set_title("CADF size holds to rho=0.6 but over-rejects at rho=0.9")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_factor_persistence.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 5：功效 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    rys = [r["rho_y"] for r in power_rows]
    ax.plot(rys, [r["ips"] for r in power_rows], "o-", color="#c0392b", label="IPS")
    ax.plot(rys, [r["demean"] for r in power_rows], "s-", color="#e67e22", label="demeaned")
    ax.plot(rys, [r["cips"] for r in power_rows], "^-", color="#2471a3", label="CIPS")
    ax.axhline(0.05, color="grey", ls=":", lw=1)
    ax.set_xlabel("AR(1) coefficient under stationary alternative")
    ax.set_ylabel("rejection rate")
    ax.set_title("Power under stationary alternative with a common factor")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_power.png"), dpi=150)
    plt.close(fig)

    # 只输出可 JSON 化结果，模拟数组留在内存里给图用
    clean = {k: v for k, v in results.items() if k != "factor_null"}
    clean["factor_null"] = {k: v for k, v in results["factor_null"].items() if k != "samples"}
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(clean, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
