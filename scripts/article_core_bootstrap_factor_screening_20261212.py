# -*- coding: utf-8 -*-
"""Bootstrap 因子筛选小样本门槛：本文所有数字的唯一来源。

运行后会在 public/images/bootstrap-factor-screening-small-sample/ 写 5 张图与 results.json，
并在标准输出打印同一份 JSON。所有数据现场用固定种子生成，不读外部文件。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "bootstrap-factor-screening-small-sample")
os.makedirs(OUT, exist_ok=True)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def _slope_se(X, y):
    """返回 OLS 斜率与同方差标准误，X 形状 (..., n, m)。"""
    denom = np.sum(X * X, axis=-2)
    slope = np.sum(X * y[..., None], axis=-2) / np.maximum(denom, 1e-12)
    resid = y[..., None] - X * slope[..., None, :]
    dof = np.maximum(X.shape[-2] - 2, 1)
    sigma2 = np.sum(resid * resid, axis=-2) / dof
    se = np.sqrt(np.maximum(sigma2, 1e-12) / np.maximum(denom, 1e-12))
    return slope, se


def _ols_t(X, y):
    slope, se = _slope_se(X, y)
    return slope / np.maximum(se, 1e-12)


def _gather_rows(A2, idx):
    """A2 形状 (b, k)，idx 形状 (B, b, n)，返回 (B, b, n, k)。"""
    rows = np.broadcast_to(np.arange(A2.shape[0])[None, :, None], idx.shape[:2] + (1,))
    return A2[rows, idx]


def _equicorr_X(rng, shape, rho):
    n, m = shape[-2], shape[-1]
    g = rng.standard_normal(shape[:-1] + (1,))
    z = rng.standard_normal(shape)
    return np.sqrt(rho) * g + np.sqrt(1.0 - rho) * z


def exp1_size_iid():
    """单个因子、iid 正态：三种门槛的实际拒绝率。"""
    n_grid = [10, 20, 40, 80, 160, 320]
    reps, B, chunk = 1200, 299, 100
    out = {"n": n_grid, "normal": [], "pairs_t": [], "percentile": []}
    rng = np.random.default_rng(20261212_01)
    for n in n_grid:
        rej = {"normal": 0, "pairs_t": 0, "percentile": 0}
        done = 0
        while done < reps:
            b = min(chunk, reps - done)
            X = rng.standard_normal((b, n))
            y = rng.standard_normal((b, n))
            t = _ols_t(X[:, :, None], y)[:, 0]
            rej["normal"] += int(np.sum(np.abs(t) > 1.9599639845))
            idx = rng.integers(0, n, size=(B, b, n))
            Xb = _gather_rows(X, idx)
            yb = np.take_along_axis(y[None, :, :], idx, axis=2)
            slope_b = np.sum(Xb * yb, axis=-1) / np.maximum(np.sum(Xb * Xb, axis=-1), 1e-12)
            resid_b = yb - Xb * slope_b[..., None]
            denom_b = np.sum(Xb * Xb, axis=-1)
            se_b = np.sqrt(np.sum(resid_b * resid_b, axis=-1) / max(n - 2, 1) / np.maximum(denom_b, 1e-12))
            slope_hat = np.sum(X * y, axis=-1) / np.maximum(np.sum(X * X, axis=-1), 1e-12)
            t_b = (slope_b - slope_hat[None, :]) / np.maximum(se_b, 1e-12)
            crit = np.quantile(np.abs(t_b), 0.95, axis=0)
            rej["pairs_t"] += int(np.sum(np.abs(t) > crit))
            lo = np.quantile(slope_b, 0.025, axis=0)
            hi = np.quantile(slope_b, 0.975, axis=0)
            low_ci = 2 * slope_hat - hi
            up_ci = 2 * slope_hat - lo
            rej["percentile"] += int(np.sum((low_ci > 0) | (up_ci < 0)))
            done += b
        for k in out:
            if k != "n":
                out[k].append(round(rej[k] / reps, 4))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for key, label in [("normal", "正态 t 临界 1.96"), ("pairs_t", "成对自助 t"),
                       ("percentile", "基本自助区间（中心化分位数）")]:
        ax.plot(n_grid, out[key], marker="o", label=label)
    ax.axhline(0.05, color="black", linestyle="--", linewidth=1, label="名义 5%")
    ax.set_xscale("log")
    ax.set_xlabel("样本量 n")
    ax.set_ylabel("实际拒绝率")
    ax.set_title("实验一：iid 正态下单因子筛选的名义 5% 是否守得住")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, "fig1_size_iid.png")
    return out


def exp2_fwer_equicorr():
    """15 个等相关因子、全局零假设下的族系错误率。"""
    n_grid = [20, 50, 100]
    m, reps, B, chunk, rho = 15, 300, 199, 50, 0.4
    out = {"n": n_grid, "m": m, "rho": rho,
           "naive": [], "bonferroni": [], "boot_max_t": []}
    rng = np.random.default_rng(20261212_02)
    z_bonf = 2.5758  # 双尾 0.05/40 的粗略临界，下面用精确正态分位数替换
    from scipy.stats import norm
    z_bonf = float(norm.isf(0.05 / (2 * m)))
    for n in n_grid:
        rej = {"naive": 0, "bonferroni": 0, "boot_max_t": 0}
        done = 0
        while done < reps:
            b = min(chunk, reps - done)
            X = _equicorr_X(rng, (b, n, m), rho)
            y = rng.standard_normal((b, n))
            slope0, se0 = _slope_se(X, y)
            t = slope0 / np.maximum(se0, 1e-12)
            rej["naive"] += int(np.sum(np.any(np.abs(t) > 1.9599639845, axis=-1)))
            rej["bonferroni"] += int(np.sum(np.any(np.abs(t) > z_bonf, axis=-1)))
            idx = rng.integers(0, n, size=(B, b, n))
            Xb = _gather_rows(X, idx)
            yb = np.take_along_axis(y[None, :, :], idx, axis=2)
            sb, seb = _slope_se(Xb, yb)
            tb = np.abs((sb - slope0[None, :, :]) / np.maximum(seb, 1e-12))
            mx = np.max(tb, axis=-1)
            crit = np.quantile(mx, 0.95, axis=0)
            rej["boot_max_t"] += int(np.sum(np.any(np.abs(t) > crit[:, None], axis=-1)))
            done += b
        for k in ("naive", "bonferroni", "boot_max_t"):
            out[k].append(round(rej[k] / reps, 4))
    out["bonferroni_critical"] = round(z_bonf, 4)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for key, label in [("naive", "逐项 1.96（不校正）"),
                       ("bonferroni", "Bonferroni"),
                       ("boot_max_t", "成对自助 max-t")]:
        ax.plot(n_grid, out[key], marker="o", label=label)
    ax.axhline(0.05, color="black", linestyle="--", linewidth=1, label="名义 FWER 5%")
    ax.set_xlabel("样本量 n")
    ax.set_ylabel("至少一个假信号的概率")
    ax.set_title("实验二：15 个相关因子下的族系错误率")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, "fig2_fwer_equicorr.png")
    return out


def exp3_selection_overlap():
    """稀疏真实信号下，自助重抽样的前五名与原始前五名是否一致。"""
    n_grid = [30, 60, 120, 240]
    m, true_idx, B, rho = 60, [2, 11, 23, 37, 51], 400, 0.3
    out = {"n": n_grid, "m": m, "true_idx": true_idx,
           "jaccard": [], "true_in_top5": [], "boot_true_freq_min": [],
           "boot_true_freq_max": []}
    for j, n in enumerate(n_grid):
        rng = np.random.default_rng(20261212_30 + j)
        beta = np.zeros(m)
        beta[true_idx] = 3.0 * np.sqrt(n) / np.sqrt(n)  # 目标总体 t≈3
        X = _equicorr_X(rng, (n, m), rho)
        y = X @ beta + rng.standard_normal(n)
        t0 = np.abs(_ols_t(X[None, :, :], y[None, :])[0])
        top0 = set(np.argsort(-t0)[:5].tolist())
        out["true_in_top5"].append(len(top0 & set(true_idx)) / 5)
        idx = rng.integers(0, n, size=(B, n))
        tb = np.abs(_ols_t(X[idx], y[idx]))
        topb = np.argsort(-tb, axis=-1)[:, :5]
        jac = []
        freq = np.zeros(m)
        for row in topb:
            s = set(row.tolist())
            jac.append(len(s & top0) / len(s | top0))
            for v in s:
                freq[v] += 1
        out["jaccard"].append(round(float(np.mean(jac)), 4))
        tf = freq[true_idx] / B
        out["boot_true_freq_min"].append(round(float(np.min(tf)), 4))
        out["boot_true_freq_max"].append(round(float(np.max(tf)), 4))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.plot(n_grid, out["jaccard"], marker="o", color="#b22222")
    ax1.set_title("前五名与原始样本的 Jaccard 相似度")
    ax1.set_xlabel("样本量 n")
    ax1.set_ylabel("平均 Jaccard")
    ax1.grid(alpha=0.3)
    ax2.plot(n_grid, out["true_in_top5"], marker="s", label="原始样本命中真信号比例")
    ax2.plot(n_grid, out["boot_true_freq_min"], marker="^", label="重抽样命中率（最弱真信号）")
    ax2.plot(n_grid, out["boot_true_freq_max"], marker="v", label="重抽样命中率（最强真信号）")
    ax2.set_title("真信号进入前五名的比例")
    ax2.set_xlabel("样本量 n")
    ax2.set_ylim(0, 1.05)
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    fig.suptitle("实验三：小样本筛选结论的重抽样稳定性")
    _save(fig, "fig3_selection_overlap.png")
    return out


def exp4_winners_curse():
    """被选中的因子在独立样本上还剩多少信号。"""
    from scipy.stats import norm
    n_grid = [30, 60, 120, 240]
    m, ntrue, reps, rho = 100, 5, 400, 0.3
    out = {"n": n_grid, "m": m,
           "naive_train_t": [], "naive_test_t": [], "naive_false": [],
           "max_t_train_t": [], "max_t_test_t": [], "max_t_false": [],
           "bonf_train_t": [], "bonf_test_t": [], "bonf_false": [],
           "max_t_critical": []}
    for j, n in enumerate(n_grid):
        rng = np.random.default_rng(20261212_40 + j)
        beta = np.zeros(m)
        beta[:ntrue] = 2.5 / np.sqrt(n)
        # 用一次独立的零样本标定 max-t 临界值
        Xn = _equicorr_X(rng, (n, m), rho)
        yn = rng.standard_normal(n)
        Bcal = 1000
        idx = rng.integers(0, n, size=(Bcal, n))
        crit = float(np.quantile(np.max(np.abs(_ols_t(Xn[idx], yn[idx])), axis=-1), 0.95))
        out["max_t_critical"].append(round(crit, 4))
        z_bonf = float(norm.isf(0.05 / (2 * m)))
        acc = {k: [] for k in ("naive_train_t", "naive_test_t", "naive_false",
                               "max_t_train_t", "max_t_test_t", "max_t_false",
                               "bonf_train_t", "bonf_test_t", "bonf_false")}
        for _ in range(reps):
            X = _equicorr_X(rng, (n, m), rho)
            y = X @ beta + rng.standard_normal(n)
            Xte = _equicorr_X(rng, (n, m), rho)
            yte = Xte @ beta + rng.standard_normal(n)
            ttr = _ols_t(X[None, :, :], y[None, :])[0]
            tte = _ols_t(Xte[None, :, :], yte[None, :])[0]
            for key, th in [("naive", 1.9599639845), ("max_t", crit), ("bonf", z_bonf)]:
                sel = np.abs(ttr) > th
                acc[key + "_false"].append(int(np.sum(sel[ntrue:])))
                if np.any(sel):
                    acc[key + "_train_t"].append(float(np.mean(np.abs(ttr[sel]))))
                    acc[key + "_test_t"].append(float(np.mean(np.abs(tte[sel]))))
        for key in out:
            if key.endswith(("_train_t", "_test_t", "_false")):
                vals = acc[key]
                out[key].append(round(float(np.mean(vals)) if vals else 0.0, 4))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for key, label, color in [("naive", "逐项 1.96", "#b22222"),
                              ("max_t", "自助 max-t", "#1f77b4"),
                              ("bonf", "Bonferroni", "#2ca02c")]:
        ax1.plot(n_grid, out[key + "_train_t"], marker="o", color=color, label=label + " 训练")
        ax1.plot(n_grid, out[key + "_test_t"], marker="x", linestyle="--", color=color,
                 label=label + " 测试")
        ax2.plot(n_grid, out[key + "_false"], marker="o", color=color, label=label)
    ax1.set_title("入选因子的平均 |t|：训练 vs 独立测试")
    ax1.set_xlabel("样本量 n")
    ax1.set_ylabel("平均 |t|")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)
    ax2.set_title("每次筛选误选的因子数")
    ax2.set_xlabel("样本量 n")
    ax2.set_ylabel("假信号个数")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    fig.suptitle("实验四：赢家诅咒——筛选门槛决定独立样本还剩多少信号")
    _save(fig, "fig4_winners_curse.png")
    return out


def exp5_heteroskedastic_size():
    """异方差下同方差 t、残差自助、成对自助、野生自助的尺度。"""
    n_grid = [30, 80, 200]
    reps, B, chunk = 1200, 299, 100
    out = {"n": n_grid, "homoskedastic_t": [], "residual_boot": [],
           "pairs_boot": [], "wild_boot": []}
    rng = np.random.default_rng(20261212_50)
    for n in n_grid:
        rej = {k: 0 for k in out if k != "n"}
        done = 0
        while done < reps:
            b = min(chunk, reps - done)
            X = rng.standard_normal((b, n))
            sd = 1.0 + 0.8 * np.abs(X)
            y = sd * rng.standard_normal((b, n))
            t = _ols_t(X[:, :, None], y)[:, 0]
            rej["homoskedastic_t"] += int(np.sum(np.abs(t) > 1.9599639845))
            denom0 = np.maximum(np.sum(X * X, axis=-1), 1e-12)
            slope0 = np.sum(X * y, axis=-1) / denom0
            idx = rng.integers(0, n, size=(B, b, n))
            Xb = _gather_rows(X, idx)
            yb = np.take_along_axis(y[None, :, :], idx, axis=2)
            slope_b = np.sum(Xb * yb, axis=-1) / np.maximum(np.sum(Xb * Xb, axis=-1), 1e-12)
            resid_b = yb - Xb * slope_b[..., None]
            se_b = np.sqrt(np.sum(resid_b * resid_b, axis=-1) / max(n - 2, 1)
                           / np.maximum(np.sum(Xb * Xb, axis=-1), 1e-12))
            crit_pair = np.quantile(np.abs((slope_b - slope0[None, :]) / np.maximum(se_b, 1e-12)), 0.95, axis=0)
            rej["pairs_boot"] += int(np.sum(np.abs(t) > crit_pair))
            resid = y - X * slope0[:, None]
            rsd = np.sqrt(np.sum(resid * resid, axis=-1) / max(n - 2, 1))
            ri = rng.integers(0, n, size=(B, b, n))
            er = _gather_rows(resid, ri)
            yr = X[None, :, :] * slope0[None, :, None] + er
            br = np.sum(X[None, :, :] * yr, axis=-1) / np.maximum(np.sum(X * X, axis=-1)[None, :], 1e-12)
            rr = yr - X[None, :, :] * br[..., None]
            sr = np.sqrt(np.sum(rr * rr, axis=-1) / max(n - 2, 1)
                         / np.maximum(np.sum(X * X, axis=-1)[None, :], 1e-12))
            crit_res = np.quantile(np.abs((br - slope0[None, :]) / np.maximum(sr, 1e-12)), 0.95, axis=0)
            rej["residual_boot"] += int(np.sum(np.abs(t) > crit_res))
            v = rng.choice(np.array([-1.0, 1.0]), size=(B, b, n))
            yw = X[None, :, :] * slope0[None, :, None] + resid[None, :, :] * v
            bw = np.sum(X[None, :, :] * yw, axis=-1) / np.maximum(np.sum(X * X, axis=-1)[None, :], 1e-12)
            rw = yw - X[None, :, :] * bw[..., None]
            sw = np.sqrt(np.sum(rw * rw, axis=-1) / max(n - 2, 1)
                         / np.maximum(np.sum(X * X, axis=-1)[None, :], 1e-12))
            crit_wild = np.quantile(np.abs((bw - slope0[None, :]) / np.maximum(sw, 1e-12)), 0.95, axis=0)
            rej["wild_boot"] += int(np.sum(np.abs(t) > crit_wild))
            done += b
        for k in out:
            if k != "n":
                out[k].append(round(rej[k] / reps, 4))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for key, label in [("homoskedastic_t", "同方差 t"),
                       ("residual_boot", "残差自助 t"),
                       ("pairs_boot", "成对自助 t"),
                       ("wild_boot", "野生自助 t")]:
        ax.plot(n_grid, out[key], marker="o", label=label)
    ax.axhline(0.05, color="black", linestyle="--", linewidth=1, label="名义 5%")
    ax.set_xlabel("样本量 n")
    ax.set_ylabel("实际拒绝率")
    ax.set_title("实验五：σ(x)=1+0.8|x| 下的筛选尺度")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, "fig5_heteroskedastic_size.png")
    return out


def main():
    results = {
        "exp1_iid_size": exp1_size_iid(),
        "exp2_equicorr_fwer": exp2_fwer_equicorr(),
        "exp3_selection_overlap": exp3_selection_overlap(),
        "exp4_winners_curse": exp4_winners_curse(),
        "exp5_heteroskedastic_size": exp5_heteroskedastic_size(),
    }
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
