# -*- coding: utf-8 -*-
"""Bootstrap 多因子筛选：厚尾污染如何让常规置信区间失守。

本文所有数字的唯一来源。固定种子现场生成数据，不读外部文件。
与本站《Bootstrap 筛选在小样本把结论翻过来》互补：那篇固定轻尾、扫样本量；
本篇固定样本量、扫尾部厚度与尖峰污染，回答区间口径本身在厚尾下还灵不灵。

运行后在 public/images/bootstrap-factor-screening-heavy-tail/ 写 5 张图与 results.json，
并在标准输出打印同一份 JSON。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "bootstrap-factor-screening-heavy-tail")
os.makedirs(OUT, exist_ok=True)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def _slope_se(Xb, yb):
    """单斜率 OLS 估计与同方差标准误；Xb/yb 形状 (..., n)。"""
    n = Xb.shape[-1]
    denom = np.sum(Xb * Xb, axis=-1)
    beta = np.sum(Xb * yb, axis=-1) / np.maximum(denom, 1e-12)
    resid = yb - Xb * beta[..., None]
    sigma2 = np.sum(resid * resid, axis=-1) / max(n - 2, 1)
    se = np.sqrt(np.maximum(sigma2, 1e-12) / np.maximum(denom, 1e-12))
    return beta, se


def _gather(X, idx):
    """X 形状 (b, n)，idx 形状 (b, B, n) -> (b, B, n)，按批次行收集配对样本。"""
    rows = np.broadcast_to(np.arange(X.shape[0])[:, None, None], idx.shape)
    return X[rows, idx]


def _t_samples(rng, shape, df):
    """把标准正态与卡方共同随机数转成方差为 1 的 t 样本（df>2）。"""
    z = rng.standard_normal(shape)
    chi = rng.chisquare(df, shape)
    t = z / np.sqrt(chi / df)
    return t / np.sqrt(df / (df - 2.0))


def exp1_coverage_vs_tail():
    """单因子，n=90，真斜率 0：四种区间口径覆盖率随自由度退化。"""
    n = 45
    dfs = [30.0, 10.0, 5.0, 3.5, 2.6, 2.2]
    reps, B, chunk = 900, 399, 90
    tcrit = stats.t.ppf(0.975, n - 2)
    out = {"df": dfs, "n": n, "normal": [], "t_student": [], "percentile": [], "studentized": []}
    for df in dfs:
        cnt = {"normal": 0, "t_student": 0, "percentile": 0, "studentized": 0}
        done = 0
        while done < reps:
            b = min(chunk, reps - done)
            X = np.broadcast_to(np.linspace(-1, 1, n), (b, n)).copy()
            rng = np.random.default_rng(1000 + done + int(df * 100))
            eps = _t_samples(rng, (b, n), df)
            y = eps  # 真斜率 0
            beta, se = _slope_se(X, y)
            idx = rng.integers(0, n, size=(b, B, n))
            Xb = _gather(X, idx)
            yb = _gather(y, idx)
            bb, sb = _slope_se(Xb, yb)
            lo_p, hi_p = np.quantile(bb, 0.025, axis=-1), np.quantile(bb, 0.975, axis=-1)
            T = (bb - beta[..., None]) / np.maximum(sb, 1e-12)
            qlo, qhi = np.quantile(T, 0.025, axis=-1), np.quantile(T, 0.975, axis=-1)
            cov_n = np.abs(beta) <= 1.96 * se
            cov_t = np.abs(beta) <= tcrit * se
            cov_p = (lo_p <= 0) & (0 <= hi_p)
            cov_s = (beta - qhi * se <= 0) & (0 <= beta - qlo * se)
            cnt["normal"] += int(cov_n.sum())
            cnt["t_student"] += int(cov_t.sum())
            cnt["percentile"] += int(cov_p.sum())
            cnt["studentized"] += int(cov_s.sum())
            done += b
        for k in out:
            if k not in ("df", "n"):
                out[k].append(cnt[k] / reps)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(out["df"], np.array(out["normal"]) * 100, "o-", label="正态 1.96")
    ax.plot(out["df"], np.array(out["t_student"]) * 100, "s-", label="t 区间")
    ax.plot(out["df"], np.array(out["percentile"]) * 100, "^-", label="百分位自助")
    ax.plot(out["df"], np.array(out["studentized"]) * 100, "v-", label="学生化自助")
    ax.axhline(95, color="grey", ls="--", lw=1, label="名义 95%")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("误差自由度（越往右尾越厚）")
    ax.set_ylabel("实际覆盖率 (%)")
    ax.set_title("样本量固定 45：自助区间跟着尾部厚度失守，t 区间反而稳住")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "fig1_coverage_vs_tail.png")
    return out


def exp2_contamination_width():
    """尖峰污染：重抽样抓到尖峰的个数决定区间宽度，宽度分布出现跳变。"""
    n, reps, B = 100, 1200, 399
    eps, lam = 0.01, 10.0
    rng = np.random.default_rng(20261313)
    widths = []
    spike_counts = []
    for _ in range(reps):
        base = rng.standard_normal(n)
        is_spike = rng.random(n) < eps
        y = base + is_spike * lam * rng.standard_normal(n)
        idx = rng.integers(0, n, size=(B, n))
        yb = y[idx]
        lo, hi = np.quantile(yb, 0.025), np.quantile(yb, 0.975)
        widths.append(hi - lo)
        spike_counts.append(int(is_spike.sum()))
    widths = np.array(widths)
    spike_counts = np.array(spike_counts)
    clean = np.random.default_rng(7).standard_normal((400, B, n))
    w_clean = np.quantile(clean, 0.975, axis=-1) - np.quantile(clean, 0.025, axis=-1)
    res = {
        "eps": eps, "lam": lam, "n": n, "reps": reps,
        "width_median": float(np.median(widths)),
        "width_p90": float(np.quantile(widths, 0.9)),
        "width_cv": float(widths.std() / widths.mean()),
        "clean_width_median": float(np.median(w_clean)),
        "spike_zero_frac": float(np.mean(spike_counts == 0)),
        "spike_ge2_frac": float(np.mean(spike_counts >= 2)),
        "width_zero_spike": float(np.median(widths[spike_counts == 0])) if np.any(spike_counts == 0) else None,
        "width_ge2_spike": float(np.median(widths[spike_counts >= 2])) if np.any(spike_counts >= 2) else None,
    }
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(widths, bins=60, density=True, alpha=0.75, color="#4472C4", label="1% 尖峰污染")
    ax.axvline(res["clean_width_median"], color="green", lw=2, label="无污染区间宽度中位")
    ax.axvline(res["width_median"], color="red", lw=2, label="污染区间宽度中位")
    ax.set_xlabel("自助 95% 区间宽度")
    ax.set_ylabel("密度")
    ax.set_title("重抽样抓到尖峰的个数不同，区间宽度跳着走")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    _save(fig, "fig2_contamination_width_jump.png")
    return res


def _multi_t(X, y, rng, B, center=False):
    """返回原始各因子 |t| 与 B 次配对重抽样的 max|t|。

    center=True 时自助统计量围绕原样本估计值中心化（β_b−β̂）/se_b，
    用于构造零假设下的 max-t 临界值；不中心化会让临界值凭空虚高、拒绝率恒为 0。
    center=False 时自助 t 与原始 t 同口径，用于榜单重排的稳定性比较。
    """
    n, m = X.shape
    denom = np.sum(X * X, axis=0)
    beta = (X * y[:, None]).sum(axis=0) / np.maximum(denom, 1e-12)
    resid = y[:, None] - X * beta
    sigma2 = (resid * resid).sum(axis=0) / max(n - 2, 1)
    se = np.sqrt(np.maximum(sigma2, 1e-12) / np.maximum(denom, 1e-12))
    t_obs = np.abs(beta / np.maximum(se, 1e-12))
    idx = rng.integers(0, n, size=(B, n))
    Xb = X[idx]
    yb = y[idx]
    denom_b = (Xb * Xb).sum(axis=1)
    beta_b = (Xb * yb[:, :, None]).sum(axis=1) / np.maximum(denom_b, 1e-12)
    resid_b = yb[:, :, None] - Xb * beta_b[:, None, :]
    sig_b = (resid_b * resid_b).sum(axis=1) / max(n - 2, 1)
    se_b = np.sqrt(np.maximum(sig_b, 1e-12) / np.maximum(denom_b, 1e-12))
    num = beta_b - beta[None, :] if center else beta_b
    t_b = np.abs(num / np.maximum(se_b, 1e-12))
    return t_obs, np.max(t_b, axis=1)


def exp3_max_t_fwer():
    """m=20 全零因子：逐项、Bonferroni、自助 max-t 的族系错误率随尾部厚度变化。"""
    m, n, reps, B = 20, 60, 500, 299
    dfs = [30.0, 8.0, 4.0, 2.8]
    bonf = stats.norm.ppf(1 - 0.05 / (2 * m))
    out = {"df": dfs, "m": m, "n": n, "bonf_crit": float(bonf),
           "naive": [], "bonferroni": [], "boot_maxt": []}
    for df in dfs:
        cnt = {"naive": 0, "bonferroni": 0, "boot_maxt": 0}
        for r in range(reps):
            rng = np.random.default_rng(2000 + int(df * 100) * 10000 + r)
            g = rng.standard_normal((n, 1))
            X = np.sqrt(0.3) * g + np.sqrt(0.7) * rng.standard_normal((n, m))
            y = _t_samples(rng, (n,), df)
            t_obs, t_max_b = _multi_t(X, y, rng, B, center=True)
            crit = np.quantile(t_max_b, 0.95)
            cnt["naive"] += int(np.any(t_obs > 1.96))
            cnt["bonferroni"] += int(np.any(t_obs > bonf))
            cnt["boot_maxt"] += int(np.any(t_obs > crit))
        for k in ("naive", "bonferroni", "boot_maxt"):
            out[k].append(cnt[k] / reps)
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(dfs))
    w = 0.26
    ax.bar(x - w, np.array(out["naive"]) * 100, w, label="逐项 1.96")
    ax.bar(x, np.array(out["bonferroni"]) * 100, w, label="Bonferroni")
    ax.bar(x + w, np.array(out["boot_maxt"]) * 100, w, label="自助 max-t")
    ax.axhline(5, color="grey", ls="--", lw=1, label="名义 5%")
    ax.set_xticks(x)
    ax.set_xticklabels([f"df={d:g}" for d in dfs])
    ax.set_xlabel("误差自由度（左到右尾越厚）")
    ax.set_ylabel("族系错误率 (%)")
    ax.set_title("20 个零因子同时筛：逐项误报抬头，自助 max-t 反而过度保守")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    _save(fig, "fig3_max_t_fwer.png")
    return out


def exp4_power_and_selection():
    """埋入真实信号：厚尾下各口径命中真信号的功效与顶级榜单重合度。"""
    m, n, reps, B = 60, 80, 200, 299
    n_true = 5
    dfs = [30.0, 5.0, 3.0]
    out = {"df": dfs, "m": m, "n_true": n_true,
           "naive_tp": [], "bonf_tp": [], "maxt_tp": [],
           "top5_precision": []}
    true_idx = np.arange(n_true)
    for df in dfs:
        tp = {"naive": 0, "bonf": 0, "maxt": 0}
        prec = 0.0
        bonf = stats.norm.ppf(1 - 0.05 / (2 * m))
        for r in range(reps):
            rng = np.random.default_rng(3000 + int(df * 100) * 10000 + r)
            g = rng.standard_normal((n, 1))
            X = np.sqrt(0.25) * g + np.sqrt(0.75) * rng.standard_normal((n, m))
            beta = np.zeros(m)
            beta[true_idx] = 0.42
            y = X @ beta + _t_samples(rng, (n,), df)
            t_obs, t_max_b = _multi_t(X, y, rng, B, center=True)
            crit = np.quantile(t_max_b, 0.95)
            tp["naive"] += int(np.sum(t_obs[true_idx] > 1.96))
            tp["bonf"] += int(np.sum(t_obs[true_idx] > bonf))
            tp["maxt"] += int(np.sum(t_obs[true_idx] > crit))
            top5 = np.argsort(-t_obs)[:5]
            prec += len(set(top5) & set(true_idx)) / 5.0
        out["naive_tp"].append(tp["naive"] / (reps * n_true))
        out["bonf_tp"].append(tp["bonf"] / (reps * n_true))
        out["maxt_tp"].append(tp["maxt"] / (reps * n_true))
        out["top5_precision"].append(prec / reps)
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(dfs))
    ax.plot(x, out["naive_tp"], "o-", label="逐项 1.96 命中率")
    ax.plot(x, out["bonf_tp"], "s-", label="Bonferroni 命中率")
    ax.plot(x, out["maxt_tp"], "^-", label="自助 max-t 命中率")
    ax.plot(x, out["top5_precision"], "v--", label="前五名真信号占比")
    ax.set_xticks(x)
    ax.set_xticklabels([f"df={d:g}" for d in dfs])
    ax.set_xlabel("误差自由度（左到右尾越厚）")
    ax.set_ylabel("比例")
    ax.set_title("厚尾里真信号更难被抓住，命中和精度一起掉")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "fig4_power_heavy_tail.png")
    return out


def exp5_stability_heavy_tail():
    """同一批厚尾数据上重抽样，前五名榜单的稳定度随尾部厚度变化。

    跨 40 个独立数据集取平均，避免单个样本的尖峰位置主导结论。
    """
    m, n, B, n_data = 60, 70, 200, 40
    dfs = [30.0, 5.0, 3.0]
    out = {"df": dfs, "n_data": n_data, "mean_jaccard": [], "weak_true_freq": []}
    for df in dfs:
        jac_all, weak_all = [], []
        for d in range(n_data):
            rng = np.random.default_rng(4000 + int(df * 100) * 100 + d)
            g = rng.standard_normal((n, 1))
            X = np.sqrt(0.25) * g + np.sqrt(0.75) * rng.standard_normal((n, m))
            beta = np.zeros(m)
            beta[[0, 1, 2, 3, 4]] = [1.15, 0.95, 0.75, 0.55, 0.40]
            y = X @ beta + _t_samples(rng, (n,), df)
            t_obs, _ = _multi_t(X, y, rng, 1)
            top_orig = set(np.argsort(-t_obs)[:5].tolist())
            idx = rng.integers(0, n, size=(B, n))
            for b in range(B):
                Xb, yb = X[idx[b]], y[idx[b]]
                tb, _ = _multi_t(Xb, yb, rng, 1)
                top = set(np.argsort(-tb)[:5].tolist())
                jac_all.append(len(top & top_orig) / len(top | top_orig))
                weak_all.append(int(4 in top))
        out["mean_jaccard"].append(float(np.mean(jac_all)))
        out["weak_true_freq"].append(float(np.mean(weak_all)))
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(dfs))
    ax.plot(x, out["mean_jaccard"], "o-", label="重抽样前五名 Jaccard")
    ax.plot(x, out["weak_true_freq"], "s-", label="最弱真信号入选频率")
    ax.set_xticks(x)
    ax.set_xticklabels([f"df={d:g}" for d in dfs])
    ax.set_xlabel("误差自由度（左到右尾越厚）")
    ax.set_ylabel("比例")
    ax.set_title("榜单稳定度对尾部厚度不敏感：强信号档下 Jaccard 都在 0.48 附近")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "fig5_stability_heavy_tail.png")
    return out


def run():
    results = {}
    results["exp1"] = exp1_coverage_vs_tail()
    results["exp2"] = exp2_contamination_width()
    results["exp3"] = exp3_max_t_fwer()
    results["exp4"] = exp4_power_and_selection()
    results["exp5"] = exp5_stability_heavy_tail()
    return results


if __name__ == "__main__":
    res = run()
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
