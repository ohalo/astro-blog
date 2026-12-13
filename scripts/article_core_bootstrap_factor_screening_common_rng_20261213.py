# -*- coding: utf-8 -*-
"""Bootstrap 多因子筛选：共同随机数受控实验。

本文所有数字的唯一来源。固定种子现场生成数据，不读外部文件。
与本站《Bootstrap 筛选在小样本把结论翻过来》《Bootstrap 厚尾区间失守》互补：
那两篇问「门槛怎么定、厚尾谁失守」，本篇问「方法之间的差别 why 时看得见」——
同一批数据与同一张重抽样索引表是否共用，直接决定配对差的方差。

运行后在 public/images/bootstrap-factor-screening-common-rng/ 写 5 张图与 results.json，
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
                   "public", "images", "bootstrap-factor-screening-common-rng")
os.makedirs(OUT, exist_ok=True)

P, N = 24, 60
AMP = 0.42
B = 249
R = 700


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def _draw(seed, amp=AMP, p=P, n=N):
    """相关因子矩阵 + 5 个真信号；同一 seed 完全复现。"""
    rng = np.random.default_rng(seed)
    z0 = rng.standard_normal(n)
    X = np.sqrt(0.30) * z0[:, None] + np.sqrt(0.70) * rng.standard_normal((n, p))
    beta = np.zeros(p)
    beta[:5] = amp * np.array([1.2, 0.9, 0.6, -0.9, -1.8])
    y = X @ beta + rng.standard_normal(n)
    return X, y, beta


def _multi_t(Xb, yb):
    """逐因子边际 t 统计量，输入 (..., n, p) / (..., n)，输出同批 (..., p)。"""
    xc = Xb - np.mean(Xb, axis=-2, keepdims=True)
    yc = yb - np.mean(yb, axis=-1, keepdims=True)
    sxx = np.sum(xc * xc, axis=-2)
    sxy = np.sum(xc * yc[..., None], axis=-2)
    syy = np.sum(yc * yc, axis=-1)
    den = np.maximum(sxx * syy[..., None], 1e-14)
    r = sxy / np.sqrt(den)
    dof = Xb.shape[-2] - 2
    return r * np.sqrt(dof / np.maximum(1.0 - r * r, 1e-12))


def _stats_from_t(t_obs, null_max, p=P, alpha=0.05):
    """返回 (选真数, 族系误报指示, 假发现比例, 入选数)。"""
    pval = 2 * stats.t.sf(np.abs(t_obs), N - 2)
    # 逐项 1.96 式（未校正）
    raw = np.abs(t_obs) > stats.t.ppf(1 - alpha / 2, N - 2)
    bonf = pval < alpha / p
    order = np.argsort(pval)
    m = len(pval)
    passed = pval[order] <= alpha * (np.arange(m) + 1) / m
    bh = np.zeros(m, dtype=bool)
    if passed.any():
        bh[order[:np.max(np.nonzero(passed)) + 1]] = True
    cut = np.quantile(null_max, 1 - alpha)
    maxt = np.abs(t_obs) > cut
    out = []
    for sel in (raw, bonf, bh, maxt):
        ntrue = int(np.sum(sel[:5]))
        nfalse = int(np.sum(sel[5:]))
        out.append((ntrue, int(nfalse > 0), nfalse / max(int(sel.sum()), 1), int(sel.sum())))
    return out, float(cut)


def _mysql(X, y, idx, t_obs=None):
    """按索引表取重抽样；t_obs 不空时返回中心化 max|t*−t̂| 零分布。"""
    Xb = X[idx]          # (B, n, p)
    yb = y[idx]          # (B, n)
    tb = _multi_t(Xb, yb)
    if t_obs is None:
        return np.max(np.abs(tb), axis=-1)
    return np.max(np.abs(tb - t_obs), axis=-1)


def _se(a):
    return float(np.std(np.asarray(a, dtype=float), ddof=1) / np.sqrt(len(a)))


def _ci(a):
    a = np.asarray(a, dtype=float)
    return [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]


def exp1_crn_variance():
    """同一批数据共用 vs 各方法另抽数据：配对差的方差能差几倍。"""
    d_pow_p, d_pow_u, d_fwer_p, d_fwer_u = [], [], [], []
    pow_b, pow_m_p, pow_m_u = [], [], []
    fwer_b, fwer_m = [], []
    corr_rows = []
    for r in range(R):
        X, y, beta = _draw(700000 + r)
        t = _multi_t(X[None], y[None])[0]
        idx = np.random.default_rng(710000 + r).integers(0, N, size=(B, N))
        null = _mysql(X, y, idx, t)
        st, _ = _stats_from_t(t, null)
        # 独立数据：bonf 与 max-t 各用一份新样本
        Xb, yb, _ = _draw(720000 + r)
        tb = _multi_t(Xb[None], yb[None])[0]
        idx_b = np.random.default_rng(730000 + r).integers(0, N, size=(B, N))
        null_b = _mysql(Xb, yb, idx_b, tb)
        st_b, _ = _stats_from_t(tb, null_b)
        d_pow_p.append(st[3][0] - st[1][0])       # max-t 减 Bonferroni，配对
        d_pow_u.append(st[3][0] - st_b[1][0])     # 各抽各的
        d_fwer_p.append(st[3][1] - st[1][1])
        d_fwer_u.append(st[3][1] - st_b[1][1])
        pow_b.append(st[1][0]); pow_m_p.append(st[3][0]); pow_m_u.append(st_b[3][0])
        fwer_b.append(st[1][1]); fwer_m.append(st[3][1])
        corr_rows.append([st[1][0], st[3][0]])
    corr = float(np.corrcoef(np.asarray(corr_rows).T)[0, 1])
    out = {
        "paired_power_diff_mean": float(np.mean(d_pow_p)),
        "paired_power_diff_se": _se(d_pow_p),
        "unpaired_power_diff_mean": float(np.mean(d_pow_u)),
        "unpaired_power_diff_se": _se(d_pow_u),
        "variance_ratio": float(np.var(d_pow_u, ddof=1) / np.var(d_pow_p, ddof=1)),
        "power_corr_same_data": corr,
        "paired_fwer_diff_mean": float(np.mean(d_fwer_p)),
        "paired_fwer_diff_se": _se(d_fwer_p),
        "unpaired_fwer_diff_se": _se(d_fwer_u),
        "bonf_power": float(np.mean(pow_b)),
        "maxt_power_paired": float(np.mean(pow_m_p)),
        "maxt_power_indep": float(np.mean(pow_m_u)),
        "bonf_fwer": float(np.mean(fwer_b)),
        "maxt_fwer": float(np.mean(fwer_m)),
        "reps": R,
    }
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(d_pow_u, bins=30, alpha=0.55, density=True, label="各方法另抽数据")
    ax.hist(d_pow_p, bins=30, alpha=0.55, density=True, label="共用数据（配对）")
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("max-t 入选真信号数 − Bonferroni 入选真信号数")
    ax.set_ylabel("密度")
    ax.set_title("同一个方法差距：配对把标准误从 %.4f 压到 %.4f" %
                 (out["unpaired_power_diff_se"], out["paired_power_diff_se"]))
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    _save(fig, "fig1_paired_vs_unpaired.png")
    return out


def exp2_power_curve():
    """共用底层随机数扫信号强度 vs 每档另抽：水平一致，增量精度不同。"""
    amps = [0.15, 0.22, 0.30, 0.38, 0.46, 0.54]
    reps = 260
    shared, indep = [], []
    shared_rows, indep_rows = [], []
    for ai, amp in enumerate(amps):
        pp, uu = [], []
        for r in range(reps):
            # 共用：X 与噪声只由 r 决定，信号强度只改 beta
            rng = np.random.default_rng(800000 + r)
            z0 = rng.standard_normal(N)
            X = np.sqrt(0.30) * z0[:, None] + np.sqrt(0.70) * rng.standard_normal((N, P))
            eps = rng.standard_normal(N)
            beta = np.zeros(P)
            beta[:5] = amp * np.array([1.2, 0.9, 0.6, -0.9, -1.8])
            t = _multi_t(X[None], X @ beta + eps)[0]
            idx = np.random.default_rng(810000 + r).integers(0, N, size=(B, N))
            null = _mysql(X, X @ beta + eps, idx, t)
            st, _ = _stats_from_t(t, null)
            pp.append(st[3][0] / 5)
            # 独立：该档该次完整重抽
            X2, y2, _ = _draw(820000 + ai * 10000 + r, amp=amp)
            t2 = _multi_t(X2[None], y2[None])[0]
            idx2 = np.random.default_rng(830000 + ai * 10000 + r).integers(0, N, size=(B, N))
            null2 = _mysql(X2, y2, idx2, t2)
            st2, _ = _stats_from_t(t2, null2)
            uu.append(st2[3][0] / 5)
        shared_rows.append(np.asarray(pp))
        indep_rows.append(np.asarray(uu))
        shared.append(float(np.mean(pp)))
        indep.append(float(np.mean(uu)))
    # 相邻两档的增量：共用时逐次配对，独立时两批样本毫无关联
    d_shared = [shared_rows[i + 1] - shared_rows[i] for i in range(len(amps) - 1)]
    d_indep = [indep_rows[i + 1] - indep_rows[i] for i in range(len(amps) - 1)]
    se_ds = [_se(d) for d in d_shared]
    se_di = [_se(d) for d in d_indep]
    out = {
        "amps": amps,
        "shared_power": shared,
        "indep_power": indep,
        "max_gap": float(np.max(np.abs(np.asarray(shared) - np.asarray(indep)))),
        "shared_decreases": int(np.sum(np.diff(shared) < 0)),
        "indep_decreases": int(np.sum(np.diff(indep) < 0)),
        "se_increment_shared": se_ds,
        "se_increment_indep": se_di,
        "mean_se_increment_shared": float(np.mean(se_ds)),
        "mean_se_increment_indep": float(np.mean(se_di)),
        "increment_precision_gain": float(np.mean(se_di) / np.mean(se_ds)),
    }
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(amps, shared, "o-", lw=2, label="共用随机数（逐档同一批路径）")
    ax.plot(amps, indep, "s--", lw=1.5, label="每档独立重抽")
    ax.set_xlabel("最弱真信号幅度缩放")
    ax.set_ylabel("max-t 功效（真信号入选比例）")
    ax.set_title("两条功效曲线几乎重合：共用随机数不挪水平，只提增量精度")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    _save(fig, "fig2_power_curve_crn.png")
    return out


def exp3_rng_stream():
    """B=249 与 B=99 两道门槛：索引表套用 vs 顺序消费 RNG。"""
    reps = 420
    small_b = 99
    cut_shared_a, cut_shared_b, cut_seq_a, cut_seq_b = [], [], [], []
    d_shared, d_seq = [], []
    seq_rng = np.random.default_rng(840000)
    for r in range(reps):
        X, y, _ = _draw(850000 + r)
        t = _multi_t(X[None], y[None])[0]
        # 方案一：大表前 99 行直接给小门槛，两个估计共用同一批重抽样
        idx = np.random.default_rng(860000 + r).integers(0, N, size=(B, N))
        qa = float(np.quantile(_mysql(X, y, idx, t), 0.95))
        qb = float(np.quantile(_mysql(X, y, idx[:small_b], t), 0.95))
        cut_shared_a.append(qa); cut_shared_b.append(qb)
        d_shared.append(float(np.sum(np.abs(t) > qb) - np.sum(np.abs(t) > qa)))
        # 方案二：同一流顺序消费，第二张表是全新样本
        ia = seq_rng.integers(0, N, size=(B, N))
        ib = seq_rng.integers(0, N, size=(small_b, N))
        qa2 = float(np.quantile(_mysql(X, y, ia, t), 0.95))
        qb2 = float(np.quantile(_mysql(X, y, ib, t), 0.95))
        cut_seq_a.append(qa2); cut_seq_b.append(qb2)
        d_seq.append(float(np.sum(np.abs(t) > qb2) - np.sum(np.abs(t) > qa2)))
    out = {
        "corr_cuts_shared": float(np.corrcoef(cut_shared_a, cut_shared_b)[0, 1]),
        "corr_cuts_sequential": float(np.corrcoef(cut_seq_a, cut_seq_b)[0, 1]),
        "se_diff_shared": _se(d_shared),
        "se_diff_sequential": _se(d_seq),
        "se_ratio": float(_se(d_seq) / _se(d_shared)),
        "mean_cut_shared_a": float(np.mean(cut_shared_a)),
        "mean_cut_sequential_a": float(np.mean(cut_seq_a)),
        "reps": reps,
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    axes[0].scatter(cut_shared_a, cut_shared_b, s=8, alpha=0.5)
    axes[0].set_title("索引表套用：门槛相关 %.3f" % out["corr_cuts_shared"])
    axes[1].scatter(cut_seq_a, cut_seq_b, s=8, alpha=0.5)
    axes[1].set_title("顺序消费 RNG：门槛相关 %.3f" % out["corr_cuts_sequential"])
    for ax in axes:
        ax.set_xlabel("B=249 的 max-t 门槛")
        ax.set_ylabel("B=99 的 max-t 门槛")
        ax.grid(alpha=0.3)
    _save(fig, "fig3_rng_stream.png")
    return out


def exp4_paired_forest():
    """四种口径与 max-t 的配对功效差，给出可判别的置信区间。"""
    reps = R
    names = ["逐项 1.96", "Bonferroni", "BH-FDR", "max-t"]
    acc = np.zeros((reps, 4))
    for r in range(reps):
        X, y, _ = _draw(700000 + r)
        t = _multi_t(X[None], y[None])[0]
        idx = np.random.default_rng(710000 + r).integers(0, N, size=(B, N))
        null = _mysql(X, y, idx, t)
        st, _ = _stats_from_t(t, null)
        acc[r] = [s[0] for s in st]
    means = acc.mean(axis=0)
    dif = acc - acc[:, [3]]
    cis = [_ci(dif[:, j]) for j in range(3)]
    fps = [float(np.mean(acc[:, j] == 0)) for j in range(4)]
    fwers = []
    for r in range(reps):
        X, y, _ = _draw(700000 + r)
        t = _multi_t(X[None], y[None])[0]
        idx = np.random.default_rng(710000 + r).integers(0, N, size=(B, N))
        st, _ = _stats_from_t(t, _mysql(X, y, idx, t))
        fwers.append([s[1] for s in st])
    fwer_means = np.asarray(fwers).mean(axis=0).tolist()
    out = {
        "names": names,
        "power_means": means.tolist(),
        "fwer_means": [float(x) for x in fwer_means],
        "diff_vs_maxt": [float(x) for x in means[:3] - means[3]],
        "diff_ci_low": [c[0] for c in cis],
        "diff_ci_high": [c[1] for c in cis],
        "zero_selection_freq": fps,
    }
    fig, ax = plt.subplots(figsize=(8, 5))
    ys = np.arange(3)
    for j, yv in enumerate(ys):
        ax.plot([cis[j][0], cis[j][1]], [yv, yv], "o-", lw=2)
    ax.axvline(0, color="grey", ls="--")
    ax.set_yticks(ys)
    ax.set_yticklabels(names[:3])
    ax.set_xlabel("该口径入选真信号数 − max-t 入选真信号数（配对，95% 区间）")
    ax.set_title("共用数据时，哪些方法差距能被统计分辨")
    ax.grid(alpha=0.3)
    _save(fig, "fig4_paired_forest.png")
    return out


def exp5_reps_needed():
    """同一对方法：把标准误压到目标值各要多少重复。"""
    d_p, d_u = [], []
    for r in range(R):
        X, y, _ = _draw(700000 + r)
        t = _multi_t(X[None], y[None])[0]
        idx = np.random.default_rng(710000 + r).integers(0, N, size=(B, N))
        st, _ = _stats_from_t(t, _mysql(X, y, idx, t))
        Xb, yb, _ = _draw(720000 + r)
        tb = _multi_t(Xb[None], yb[None])[0]
        idx_b = np.random.default_rng(730000 + r).integers(0, N, size=(B, N))
        st_b, _ = _stats_from_t(tb, _mysql(Xb, yb, idx_b, tb))
        d_p.append(st[3][0] - st[1][0])
        d_u.append(st[3][0] - st_b[1][0])
    d_p = np.asarray(d_p, dtype=float)
    d_u = np.asarray(d_u, dtype=float)
    target = 0.01
    rp = float(np.var(d_p, ddof=1) / target ** 2)
    ru = float(np.var(d_u, ddof=1) / target ** 2)
    grid = [50, 100, 200, 400, 700]
    se_p = [float(np.std(d_p[:k], ddof=1) / np.sqrt(k)) for k in grid]
    se_u = [float(np.std(d_u[:k], ddof=1) / np.sqrt(k)) for k in grid]
    out = {
        "target_se": target,
        "reps_paired_needed": rp,
        "reps_unpaired_needed": ru,
        "reps_saving_ratio": float(ru / rp),
        "grid": grid,
        "se_paired_grid": se_p,
        "se_unpaired_grid": se_u,
        "se_paired_full": se_p[-1],
        "se_unpaired_full": se_u[-1],
    }
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(grid, se_u, "s--", label="各抽各的")
    ax.plot(grid, se_p, "o-", label="共用随机数")
    ax.axhline(target, color="grey", ls=":", label="目标标准误 0.01")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("蒙特卡洛重复次数")
    ax.set_ylabel("功效差的标准误")
    ax.set_title("同样的精度：共用随机数少跑 %.1f 倍" % (ru / rp))
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    _save(fig, "fig5_reps_needed.png")
    return out


def run():
    results = {}
    results["exp1"] = exp1_crn_variance()
    results["exp2"] = exp2_power_curve()
    results["exp3"] = exp3_rng_stream()
    results["exp4"] = exp4_paired_forest()
    results["exp5"] = exp5_reps_needed()
    return results


if __name__ == "__main__":
    res = run()
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
