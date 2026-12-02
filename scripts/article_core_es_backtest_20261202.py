# -*- coding: utf-8 -*-
"""期望损失（ES）回测：Acerbi-Szekely 的 Z1/Z2 统计量、蒙特卡洛临界值与功效边界。
自包含：正态/Student-t 损失模拟 + VaR/ES 解析公式 + Kupiec 频率检验 + 5 张真实计算图与 results.json。
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

SEED = 20261202
ALPHA = 0.025          # 97.5% VaR / ES 的尾部概率
N_CASE = 1000          # 单次案例样本长度
M_CRIT = 3000          # 临界值蒙特卡洛次数
M_POWER = 2000         # 功效模拟次数
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "expected-shortfall-backtest-monte-carlo")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def normal_params(alpha, sigma=1.0):
    """正态损失分布的 97.5% VaR 与 ES（均为正数，表示损失）。"""
    z = stats.norm.ppf(1.0 - alpha)
    var = sigma * z
    es = sigma * stats.norm.pdf(z) / alpha
    return float(var), float(es)


def t_params(df, alpha, sigma=1.0):
    """标准化 Student-t（单位方差）的 VaR 与 ES。"""
    q = stats.t.ppf(1.0 - alpha, df)
    scale = sigma * np.sqrt((df - 2.0) / df)
    var = scale * q
    es = scale * stats.t.pdf(q, df) / alpha * (df + q * q) / (df - 1.0)
    return float(var), float(es)


def t_params_at(df, alpha, sigma, threshold_mult):
    """给定 VaR 阈值乘数 m，计算真实尾概率与阈值上的 ES。"""
    q = stats.t.ppf(1.0 - alpha, df)
    cut = threshold_mult * q
    tail = float(1.0 - stats.t.cdf(cut, df))
    scale = sigma * np.sqrt((df - 2.0) / df)
    es = scale * stats.t.pdf(cut, df) / tail * (df + cut * cut) / (df - 1.0)
    return float(scale * cut), float(tail), float(es)


def simulate(dist, rng, size):
    """按指定分布生成单位方差损失；size 可为整数或 (m,n)。"""
    if dist == "normal":
        return rng.normal(0.0, 1.0, size=size)
    df = int(dist.replace("t", ""))
    return rng.standard_t(df, size=size) * np.sqrt((df - 2.0) / df)


def z_stats(loss, var, es, alpha):
    """返回 Z1（条件严重度）与 Z2（无条件频率+严重度），损失越大 Z 越负。"""
    loss = np.asarray(loss)
    hit = loss >= var
    n = loss.shape[-1]
    tail_sum = np.sum(np.where(hit, loss, 0.0), axis=-1)
    n_hit = np.sum(hit, axis=-1)
    z2 = 1.0 - tail_sum / (n * alpha * es)
    z1 = np.where(n_hit > 0, 1.0 - tail_sum / (np.maximum(n_hit, 1) * es), 1.0)
    return z1, z2, n_hit


def kupiec_p(n_hit, n, alpha):
    """Kupiec 无条件覆盖率似然比检验的卡方 p 值。"""
    phat = n_hit / n
    if phat <= 0.0:
        term1 = 0.0
    else:
        term1 = n_hit * np.log(phat / alpha)
    if phat >= 1.0:
        term2 = 0.0
    else:
        term2 = (n - n_hit) * np.log((1.0 - phat) / (1.0 - alpha))
    lr = 2.0 * (term1 + term2)
    return float(stats.chi2.sf(lr, 1)), float(lr)


def mc_pvalue(obs, sims):
    """左尾蒙特卡洛 p 值，含 +1 修正，保证不会报 0。"""
    return float((1.0 + np.sum(sims <= obs)) / (sims.size + 1.0))


def main():
    results = {"alpha": ALPHA, "n_case": N_CASE, "m_crit": M_CRIT, "m_power": M_POWER}

    # ---------- 实验 1：VaR 频率检验勉强通过，但 Z2 拒绝 ES ----------
    # 真值是标准 t5；预测模型把超过 VaR 的损失向阈值压缩 50%，
    # 因此 VaR 完全一致，但 ES 被低估。该预测分布可直接在蒙特卡洛里重建。
    a_tail = 0.5
    rng_case = np.random.default_rng(SEED)
    obs = simulate("t5", rng_case, N_CASE)
    var_n, es_n = normal_params(ALPHA)
    var_t, es_t = t_params(5, ALPHA)
    es_forecast = var_t + a_tail * (es_t - var_t)
    z1_obs, z2_obs, n_hit = z_stats(obs, var_t, es_forecast, ALPHA)
    p_kupiec, lr_kupiec = kupiec_p(int(n_hit), N_CASE, ALPHA)
    tail_mean = float(np.mean(obs[obs >= var_t]))
    rng_null = np.random.default_rng(SEED + 2)
    null_raw = simulate("t5", rng_null, (M_CRIT, N_CASE))
    null_loss = np.where(null_raw >= var_t, var_t + a_tail * (null_raw - var_t), null_raw)
    null_z1, null_z2, _ = z_stats(null_loss, var_t, es_forecast, ALPHA)
    p_z2 = mc_pvalue(z2_obs, null_z2)
    p_z1 = mc_pvalue(z1_obs, null_z1)
    results["case"] = {
        "true": "t5_unit_variance", "forecast": "t5_tail_compressed_50pct",
        "tail_compression": a_tail,
        "var_forecast": var_t, "es_forecast": es_forecast,
        "var_true": var_t, "es_true": es_t,
        "es_forecast_ratio": es_forecast / es_t,
        "normal_var": var_n, "normal_es": es_n,
        "exceptions": int(n_hit), "exception_rate": float(n_hit / N_CASE),
        "kupiec_lr": lr_kupiec, "kupiec_p": p_kupiec,
        "tail_mean_observed": tail_mean, "tail_es_ratio": tail_mean / es_forecast,
        "z1": float(z1_obs), "z2": float(z2_obs),
        "z2_null_5pct": float(np.quantile(null_z2, 0.05)), "z2_p": p_z2,
        "z1_null_5pct": float(np.quantile(null_z1, 0.05)), "z1_p": p_z1,
        "null_z2_mean": float(np.mean(null_z2)),
    }

    # ---------- 实验 2：Z2 零分布临界值跨分布稳定性 ----------
    rng_u = np.random.default_rng(SEED + 3)
    u = rng_u.uniform(1e-12, 1.0 - 1e-12, size=(M_CRIT, N_CASE))
    crit_rows = {}
    for dist in ["normal", "t3", "t5", "t10"]:
        if dist == "normal":
            var_d, es_d = normal_params(ALPHA)
            loss_mat = stats.norm.ppf(u)
        else:
            df = int(dist.replace("t", ""))
            var_d, es_d = t_params(df, ALPHA)
            loss_mat = stats.t.ppf(u, df) * np.sqrt((df - 2.0) / df)
        z1mat, zmat, _ = z_stats(loss_mat, var_d, es_d, ALPHA)
        crit_rows[dist] = {
            "critical_5pct": float(np.quantile(zmat, 0.05)),
            "critical_1pct": float(np.quantile(zmat, 0.01)),
            "critical_z1_5pct": float(np.quantile(z1mat, 0.05)),
            "mean_z2": float(np.mean(zmat)),
            "sd_z2": float(np.std(zmat, ddof=1)),
            "samples": zmat,
        }
    results["critical"] = {k: {kk: vv for kk, vv in v.items() if kk != "samples"}
                           for k, v in crit_rows.items()}
    crit_normal = crit_rows["normal"]["critical_5pct"]
    crit_t5 = crit_rows["t5"]["critical_5pct"]
    crit_z1_t5 = crit_rows["t5"]["critical_z1_5pct"]
    results["critical"]["range_5pct"] = [
        min(v["critical_5pct"] for v in crit_rows.values()),
        max(v["critical_5pct"] for v in crit_rows.values()),
    ]

    # ---------- 实验 3：只低估 ES 时，Z1/Z2 的检出率 ----------
    rng_pow = np.random.default_rng(SEED + 4)
    true_loss = simulate("t5", rng_pow, (M_POWER, N_CASE))
    _, _, true_hit = z_stats(true_loss, var_t, es_t, ALPHA)
    tail_sum_true = np.sum(np.where(true_loss >= var_t, true_loss, 0.0), axis=1)
    power_rows = []
    for f in [1.0, 0.95, 0.90, 0.85, 0.80]:
        es_f = es_t * f
        z1_f = 1.0 - tail_sum_true / (np.maximum(true_hit, 1) * es_f)
        z2_f = 1.0 - tail_sum_true / (N_CASE * ALPHA * es_f)
        power_rows.append({
            "es_factor": f,
            "reject_z2": float(np.mean(z2_f < crit_t5)),
            "power_z2": float(np.mean(z2_f < crit_t5)),
            "power_z1": float(np.mean(z1_f < crit_z1_t5)),
            "mean_z2": float(np.mean(z2_f)),
        })
    results["es_factor_scan"] = power_rows

    # ---------- 实验 4：VaR 阈值偏移，ES 按偏移后的阈值正确计算 ----------
    rng_thr = np.random.default_rng(SEED + 5)
    thr_loss = simulate("t5", rng_thr, (M_POWER, N_CASE))
    thr_rows = []
    for m in [0.85, 0.95, 1.0, 1.05, 1.15]:
        var_f, tail_f, es_f = t_params_at(5, ALPHA, 1.0, m)
        z1_m, z2_m, n_hit_m = z_stats(thr_loss, var_f, es_f, ALPHA)
        thr_rows.append({
            "var_mult": m,
            "var_forecast": var_f, "es_forecast": es_f,
            "true_tail_prob": tail_f,
            "exception_rate": float(np.mean(n_hit_m / N_CASE)),
            "mean_z1": float(np.mean(z1_m)),
            "mean_z2": float(np.mean(z2_m)),
            "reject_z2": float(np.mean(z2_m < crit_t5)),
        })
    results["threshold_scan"] = thr_rows

    # ---------- 实验 5：样本长度对检出率的影响（正态模型遇到 t5 真值） ----------
    rng_n = np.random.default_rng(SEED + 6)
    n_rows = []
    for n in [250, 500, 1000, 2000]:
        rn = np.random.default_rng(SEED + 100 + n)
        loss_null = simulate("normal", rn, (M_POWER, n))
        _, zn, _ = z_stats(loss_null, var_n, es_n, ALPHA)
        c_n = float(np.quantile(zn, 0.05))
        loss_alt = simulate("t5", rng_n, (M_POWER, n))
        _, za, _ = z_stats(loss_alt, var_n, es_n, ALPHA)
        n_rows.append({
            "n": n,
            "normal_size": float(np.mean(zn < c_n)),
            "t5_power": float(np.mean(za < c_n)),
            "critical": c_n,
            "mean_z2_alt": float(np.mean(za)),
        })
    results["sample_size_scan"] = n_rows

    # ---------- 图 1：同 VaR、不同 ES 的两个分布 ----------
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bins = np.linspace(-3.5, 6.0, 90)
    ax.hist(obs, bins=bins, density=True, histtype="step", lw=1.8,
            color="#c0392b", label="true: standardized t(5)")
    ax.hist(null_raw[0], bins=bins, density=True, histtype="step", lw=1.8,
            color="#2471a3", label="forecast: tail compressed 50%")
    ax.axvline(var_t, color="black", ls="--", lw=1.5, label="shared VaR 97.5%")
    ax.axvline(es_t, color="#c0392b", ls=":", lw=1.5, label="true ES")
    ax.axvline(es_forecast, color="#2471a3", ls=":", lw=1.5, label="forecast ES")
    ax.set_xlim(-3.5, 6.0)
    ax.set_xlabel("daily loss (unit variance)")
    ax.set_ylabel("density")
    ax.set_title("Identical VaR, different ES: exactly the case VaR backtests cannot see")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_tail_thresholds.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 2：Z2 零分布与临界值 ----------
    fig, ax = plt.subplots(figsize=(9, 4.8))
    colors = {"normal": "#2471a3", "t3": "#c0392b", "t5": "#e67e22", "t10": "#7d3c98"}
    for dist, row in crit_rows.items():
        ax.hist(row["samples"], bins=60, density=True, histtype="step",
                color=colors[dist], lw=1.6, label=f"{dist} crit={row['critical_5pct']:.3f}")
    ax.axvline(crit_normal, color="#2471a3", ls="--", lw=1)
    ax.set_xlim(-1.5, 0.8)
    ax.set_xlabel("Z2 under correct model")
    ax.set_ylabel("density")
    ax.set_title("Monte Carlo null distribution of Z2 (N=500, 3000 replications)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_z2_null.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 3：ES 低估幅度与检出率 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    fs = [r["es_factor"] for r in power_rows]
    ax.plot(fs, [r["power_z2"] for r in power_rows], "o-", color="#c0392b", label="Z2")
    ax.plot(fs, [r["power_z1"] for r in power_rows], "s--", color="#2471a3", label="Z1")
    ax.axhline(0.05, color="grey", ls=":", lw=1, label="nominal 5%")
    ax.set_xticks(fs)
    ax.set_xlabel("forecast ES / true ES")
    ax.set_ylabel("rejection rate (left tail)")
    ax.set_title("Both tests detect severity errors; Z2 does not isolate frequency")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_es_factor_power.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 4：阈值偏移下的频率与严重度 ----------
    fig, ax1 = plt.subplots(figsize=(9, 4.8))
    ms = [r["var_mult"] for r in thr_rows]
    ax1.plot(ms, [r["exception_rate"] for r in thr_rows], "o-",
             color="#e67e22", label="exception rate")
    ax1.axhline(ALPHA, color="#e67e22", ls=":", lw=1)
    ax1.set_xlabel("forecast VaR / true VaR")
    ax1.set_ylabel("exception rate", color="#e67e22")
    ax2 = ax1.twinx()
    ax2.plot(ms, [r["mean_z1"] for r in thr_rows], "s--",
             color="#2471a3", label="mean Z1 (severity)")
    ax2.plot(ms, [r["mean_z2"] for r in thr_rows], "^--",
             color="#c0392b", label="mean Z2 (unconditional)")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_ylabel("mean statistic")
    ax1.set_title("Conditional Z1 stays near zero when ES is correct at each threshold")
    ax1.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_threshold_scan.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 5：样本长度扫描 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ns = [r["n"] for r in n_rows]
    ax.plot(ns, [r["normal_size"] for r in n_rows], "o-", color="#2471a3", label="size (normal)")
    ax.plot(ns, [r["t5_power"] for r in n_rows], "s-", color="#c0392b", label="power (t5)")
    ax.axhline(0.05, color="grey", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("backtest window N")
    ax.set_ylabel("rejection rate")
    ax.set_title("More data helps: power rises while size stays near nominal")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_sample_size.png"), dpi=150)
    plt.close(fig)

    # 清掉仅用于画图的模拟数组，保证 JSON 可序列化且稳定
    clean = {k: v for k, v in results.items()}
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(clean, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
