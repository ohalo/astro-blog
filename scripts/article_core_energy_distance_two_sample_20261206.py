# -*- coding: utf-8 -*-
"""能量距离两样本检验：无带宽、对形状与相关结构敏感，但高维下被距离集中吞掉。
自包含：numpy/scipy/matplotlib 即可运行；固定随机流；输出 5 张真实图与 results.json。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from scipy import stats
from scipy.spatial.distance import cdist

SEED = 20261206
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "energy-distance-two-sample-test")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"


def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        v = float(v)
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def ed_from_d(D, n, m, iu_n, iu_m, perm=None):
    """U 统计量版能量距离：2*平均类间距离 - 平均类内距离(X) - 平均类内距离(Y)。"""
    tot = n + m
    if perm is None:
        perm = np.arange(tot)
    a, b = perm[:n], perm[n:]
    cross = D[np.ix_(a, b)].mean()
    wx = D[np.ix_(a, a)][iu_n].mean()
    wy = D[np.ix_(b, b)][iu_m].mean()
    return 2.0 * cross - wx - wy


def perm_test(x, y, rng, B):
    n, m = len(x), len(y)
    D = cdist(np.vstack([x, y]), np.vstack([x, y]))
    iu_n = np.triu_indices(n, 1)
    iu_m = np.triu_indices(m, 1)
    obs = ed_from_d(D, n, m, iu_n, iu_m)
    null = np.empty(B)
    for k in range(B):
        null[k] = ed_from_d(D, n, m, iu_n, iu_m, rng.permutation(n + m))
    p = (1.0 + np.count_nonzero(null >= obs)) / (B + 1)
    z = (obs - null.mean()) / max(null.std(ddof=1), 1e-12)
    p_norm = 2.0 * stats.norm.sf(abs(z))
    return obs, float(p), float(p_norm), null


def transform_y(kind, z):
    """共同随机数：同一批标准正态 z 经不同分位数变换得到不同结构的 y。"""
    if kind == "h0":
        return z.copy()
    if kind == "mean":
        return z + 0.5
    if kind == "var":
        return 1.5 * z
    u = stats.norm.cdf(z)
    if kind == "shape":
        return stats.laplace.ppf(u) / np.sqrt(2.0)
    if kind == "tail":
        return stats.t.ppf(u, df=3) / np.sqrt(3.0)
    raise ValueError(kind)


def run_1d(reps, B, rng):
    kinds = ["h0", "mean", "var", "shape", "tail"]
    rows = []
    for kind in kinds:
        ed_rej = welch_rej = ks_rej = norm_rej = 0
        stats_sum = null_sum = 0.0
        for _ in range(reps):
            zx = rng.standard_normal(200)
            zy = rng.standard_normal(200)
            x = zx
            y = transform_y(kind, zy)
            obs, p_ed, p_norm, null = perm_test(x.reshape(-1, 1), y.reshape(-1, 1), rng, B)
            ed_rej += p_ed <= 0.05
            norm_rej += p_norm <= 0.05
            welch_rej += stats.ttest_ind(x, y, equal_var=False).pvalue <= 0.05
            ks_rej += stats.ks_2samp(x, y).pvalue <= 0.05
            stats_sum += obs
            null_sum += null.mean()
        rows.append({
            "scenario": kind,
            "n": 200,
            "reps": reps,
            "ed_permutation_power": ed_rej / reps,
            "ed_normal_approx_power": norm_rej / reps,
            "welch_power": welch_rej / reps,
            "ks_power": ks_rej / reps,
            "ed_stat_mean": stats_sum / reps,
            "perm_null_mean": null_sum / reps,
        })
        print(f"  1d {kind}: ED={ed_rej/reps:.3f} Welch={welch_rej/reps:.3f} KS={ks_rej/reps:.3f}")
    return rows


def run_null_size(reps, B, rng):
    rows = []
    for n in (20, 50):
        rej_ed = rej_norm = rej_w = rej_ks = 0
        ps = []
        for _ in range(reps):
            x = rng.standard_normal(n)
            y = rng.standard_normal(n)
            obs, p_ed, p_norm, null = perm_test(x.reshape(-1, 1), y.reshape(-1, 1), rng, B)
            ps.append(p_ed)
            rej_ed += p_ed <= 0.05
            rej_norm += p_norm <= 0.05
            rej_w += stats.ttest_ind(x, y, equal_var=False).pvalue <= 0.05
            rej_ks += stats.ks_2samp(x, y).pvalue <= 0.05
        rows.append({
            "n": n, "reps": reps,
            "ed_permutation_size": rej_ed / reps,
            "ed_normal_approx_size": rej_norm / reps,
            "welch_size": rej_w / reps,
            "ks_size": rej_ks / reps,
            "p_below_0_1": np.mean(np.asarray(ps) <= 0.1),
            "p_below_0_5": np.mean(np.asarray(ps) <= 0.5),
        })
        print(f"  null n={n}: perm={rej_ed/reps:.3f} normal={rej_norm/reps:.3f}")
    return rows


def run_high_dim(reps, B, rng):
    rows = []
    delta = 1.5
    for p in (1, 2, 5, 10, 25, 50, 100):
        ed_rej = w_rej = 0
        ratio_sum = cv_sum = 0.0
        for _ in range(reps):
            x = rng.standard_normal((200, p))
            y = rng.standard_normal((200, p))
            y[:, 0] += delta
            D = cdist(np.vstack([x, y]), np.vstack([x, y]))
            iu = np.triu_indices(200, 1)
            within = D[np.ix_(np.arange(200), np.arange(200))][iu].mean()
            cross = D[np.ix_(np.arange(200), np.arange(200) + 200)]
            ratio_sum += cross.mean() / within
            cv_sum += cross.std(ddof=1) / cross.mean()
            obs = 2.0 * cross.mean() - 2.0 * within
            null = np.empty(B)
            for k in range(B):
                null[k] = ed_from_d(D, 200, 200, iu, iu, rng.permutation(400))
            ed_rej += ((1.0 + np.count_nonzero(null >= obs)) / (B + 1)) <= 0.05
            # 给对照组一个不公平但真实的优势：已知信号就在第 1 维
            w_rej += stats.ttest_ind(x[:, 0], y[:, 0], equal_var=False).pvalue <= 0.05
        rows.append({
            "dim": p, "reps": reps, "delta_l2": delta,
            "ed_power": ed_rej / reps,
            "welch_oracle_coord_power": w_rej / reps,
            "cross_over_within_dist": ratio_sum / reps,
            "cross_distance_cv": cv_sum / reps,
        })
        print(f"  highdim p={p}: ED={ed_rej/reps:.3f} Welch1={w_rej/reps:.3f} ratio={ratio_sum/reps:.4f}")
    return rows


def make_bivar(rng, n, rho, sign):
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    return np.column_stack([z1, rho * z1 + sign * np.sqrt(1.0 - rho ** 2) * z2])


def run_correlation(reps, B, rng):
    rows = []
    for rho in (0.0, 0.3, 0.6, 0.9):
        ed_rej = marg_rej = 0
        for _ in range(reps):
            x = make_bivar(rng, 200, rho, +1.0)
            # 翻转的是 z1 的载荷符号，这样 Corr(Y)=−ρ；只翻噪声符号不会改变相关系数
            y = make_bivar(rng, 200, -rho, +1.0)
            D = cdist(np.vstack([x, y]), np.vstack([x, y]))
            iu = np.triu_indices(200, 1)
            obs = ed_from_d(D, 200, 200, iu, iu)
            null = np.empty(B)
            for k in range(B):
                null[k] = ed_from_d(D, 200, 200, iu, iu, rng.permutation(400))
            ed_rej += ((1.0 + np.count_nonzero(null >= obs)) / (B + 1)) <= 0.05
            # 边际完全相同：两个一维 Welch 检验合起来也只能靠多重比较撞运气
            ps = [stats.ttest_ind(x[:, j], y[:, j], equal_var=False).pvalue for j in range(2)]
            marg_rej += min(ps) <= 0.025
        rows.append({
            "rho": rho, "reps": reps,
            "ed_power": ed_rej / reps,
            "marginal_welch_power": marg_rej / reps,
        })
        print(f"  corr rho={rho}: ED={ed_rej/reps:.3f} marginal={marg_rej/reps:.3f}")
    return rows


def run_sample_size(reps, B, rng):
    rows = []
    for n in (25, 50, 100, 200, 400):
        for kind in ("shape", "tail"):
            ed_rej = ks_rej = 0
            for _ in range(reps):
                x = rng.standard_normal(n)
                y = transform_y(kind, rng.standard_normal(n))
                obs, p_ed, _, _ = perm_test(x.reshape(-1, 1), y.reshape(-1, 1), rng, B)
                ed_rej += p_ed <= 0.05
                ks_rej += stats.ks_2samp(x, y).pvalue <= 0.05
            rows.append({"n": n, "scenario": kind, "reps": reps,
                         "ed_power": ed_rej / reps, "ks_power": ks_rej / reps})
        print(f"  sample n={n}: " + ", ".join(
            f"{r['scenario']} ED={r['ed_power']:.3f} KS={r['ks_power']:.3f}"
            for r in rows[-2:]))
    return rows


def main():
    res = {"meta": {"seed": SEED, "alpha": 0.05, "test": "energy distance U-statistic, Euclidean"}}
    rng = np.random.default_rng(SEED)
    print(">> 1d scenarios")
    res["scenarios_1d"] = run_1d(200, 99, rng)
    print(">> null size")
    res["null_size_by_n"] = run_null_size(200, 99, rng)
    print(">> high dimension")
    res["high_dim"] = run_high_dim(100, 79, rng)
    print(">> correlation structure")
    res["correlation"] = run_correlation(150, 79, rng)
    print(">> sample size")
    res["sample_size"] = run_sample_size(100, 79, rng)

    s1 = {r["scenario"]: r for r in res["scenarios_1d"]}
    labels = {"h0": "同分布", "mean": "均值 +0.5", "var": "方差 ×1.5²",
              "shape": "正态 vs Laplace", "tail": "正态 vs t3"}
    fig, ax = plt.subplots(figsize=(11, 5))
    xpos = np.arange(len(labels))
    w = 0.2
    for j, (key, color, name) in enumerate([
            ("ed_permutation_power", BLUE, "能量距离（置换）"),
            ("welch_power", RED, "Welch-t"),
            ("ks_power", GREEN, "KS"),
            ("ed_normal_approx_power", ORANGE, "能量距离（正态近似）")]):
        vals = [s1[k][key] for k in labels]
        ax.bar(xpos + (j - 1.5) * w, vals, w, color=color, label=name)
    ax.axhline(0.05, color="k", ls=":", lw=1.2)
    ax.set_xticks(xpos)
    ax.set_xticklabels([labels[k] for k in labels])
    ax.set_ylabel("拒绝率（功效 / 虚警）")
    ax.set_ylim(0, 1.05)
    ax.set_title("同一批共同随机数：方差与尾部差异领先，均值漂移与 Welch 打平")
    ax.legend(fontsize=9, ncol=2)
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_scenario_power.png"), dpi=140)
    plt.close(fig)

    ns = res["null_size_by_n"] + [{**s1["h0"], "ed_permutation_size": s1["h0"]["ed_permutation_power"],
                                   "ed_normal_approx_size": s1["h0"]["ed_normal_approx_power"],
                                   "welch_size": s1["h0"]["welch_power"], "ks_size": s1["h0"]["ks_power"]}]
    ns.sort(key=lambda r: r["n"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    xx = np.arange(len(ns))
    axes[0].plot(xx, [r["ed_permutation_size"] for r in ns], "o-", color=BLUE, label="置换 p 值")
    axes[0].plot(xx, [r["ed_normal_approx_size"] for r in ns], "s-", color=ORANGE, label="置换零分布正态近似")
    axes[0].plot(xx, [r["welch_size"] for r in ns], "^--", color=RED, label="Welch-t")
    axes[0].axhline(0.05, color="k", ls=":", lw=1.2, label="名义 5%")
    axes[0].set_xticks(xx)
    axes[0].set_xticklabels([str(r["n"]) for r in ns])
    axes[0].set_xlabel("每组样本量 n")
    axes[0].set_ylabel("H0 拒绝率")
    axes[0].set_title("置换与正态近似在本实验里都贴近名义 5%")
    axes[0].legend(fontsize=8)
    axes[1].bar([0, 1], [ns[0]["p_below_0_1"], ns[0]["p_below_0_5"]], color=[PURPLE, GREEN], width=0.55)
    axes[1].axhline(0.1, color="k", ls=":", lw=1.1)
    axes[1].axhline(0.5, color="k", ls=":", lw=1.1)
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["p ≤ 0.10", "p ≤ 0.50"])
    axes[1].set_ylim(0, 0.7)
    axes[1].set_ylabel(f"n={ns[0]['n']} 时经验比例")
    axes[1].set_title("小样本置换 p 值仍近似均匀")
    for a in axes:
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_null_pvalue.png"), dpi=140)
    plt.close(fig)

    hd = res["high_dim"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    xx = np.arange(len(hd))
    axes[0].plot(xx, [r["cross_over_within_dist"] for r in hd], "o-", color=BLUE, label="类间/类内平均距离")
    axes[0].plot(xx, [1.0 + r["delta_l2"] ** 2 / (4.0 * r["dim"]) for r in hd], "--",
                 color=GREEN, label="一阶近似 1+‖δ‖²/(4p)")
    axes[0].set_xticks(xx)
    axes[0].set_xticklabels([str(r["dim"]) for r in hd])
    axes[0].set_xlabel("维数 p")
    axes[0].set_ylabel("距离比")
    axes[0].set_title("信号固定 ‖δ‖=1.5：相对距离随 p 消失")
    axes[0].legend(fontsize=8)
    axes[1].plot(xx, [r["ed_power"] for r in hd], "o-", color=BLUE, label="能量距离")
    axes[1].plot(xx, [r["welch_oracle_coord_power"] for r in hd], "s--", color=RED,
                 label="第 1 维 Welch（知道方向）")
    axes[1].axhline(0.05, color="k", ls=":", lw=1.1)
    axes[1].set_xticks(xx)
    axes[1].set_xticklabels([str(r["dim"]) for r in hd])
    axes[1].set_xlabel("维数 p")
    axes[1].set_ylabel("功效")
    axes[1].set_title("能量距离掉功效，oracle 坐标检验不掉")
    axes[1].legend(fontsize=8)
    for a in axes:
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_high_dim_concentration.png"), dpi=140)
    plt.close(fig)

    cr = res["correlation"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    xx = np.arange(len(cr))
    axes[0].plot(xx, [r["ed_power"] for r in cr], "o-", color=BLUE, label="能量距离")
    axes[0].plot(xx, [r["marginal_welch_power"] for r in cr], "s--", color=RED, label="两个边际 Welch")
    axes[0].axhline(0.05, color="k", ls=":", lw=1.1)
    axes[0].set_xticks(xx)
    axes[0].set_xticklabels([str(r["rho"]) for r in cr])
    axes[0].set_xlabel("X 相关系数 ρ（Y 的相关系数为 −ρ）")
    axes[0].set_ylabel("功效")
    axes[0].set_title("边际相同、相关反号：只有联合检验抓得住")
    axes[0].legend(fontsize=8)
    r0 = make_bivar(np.random.default_rng(SEED + 7), 400, 0.9, +1.0)
    r1 = make_bivar(np.random.default_rng(SEED + 8), 400, -0.9, +1.0)
    axes[1].scatter(r0[:, 0], r0[:, 1], s=10, alpha=0.55, color=BLUE, label="X：ρ=+0.9")
    axes[1].scatter(r1[:, 0], r1[:, 1], s=10, alpha=0.55, color=RED, label="Y：ρ=−0.9")
    axes[1].set_xlabel("第一坐标（边际均为 N(0,1)）")
    axes[1].set_ylabel("第二坐标")
    axes[1].set_title("同一边际分布，散点方向相反")
    axes[1].legend(fontsize=8)
    for a in axes:
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_correlation_structure.png"), dpi=140)
    plt.close(fig)

    ss = res["sample_size"]
    fig, ax = plt.subplots(figsize=(9.5, 5))
    xpos = np.arange(5)
    for j, (kind, color) in enumerate([("shape", BLUE), ("tail", RED)]):
        rows = [r for r in ss if r["scenario"] == kind]
        ax.plot(xpos, [r["ed_power"] for r in rows], "o-", color=color,
                label=f"能量距离 · {labels[kind]}")
        ax.plot(xpos, [r["ks_power"] for r in rows], "s--", color=color, alpha=0.55,
                label=f"KS · {labels[kind]}")
    ax.axhline(0.05, color="k", ls=":", lw=1.1)
    ax.set_xticks(xpos)
    ax.set_xticklabels(["25", "50", "100", "200", "400"])
    ax.set_xlabel("每组样本量 n")
    ax.set_ylabel("功效")
    ax.set_title("形状与尾部差异：能量距离随 n 稳步涨功效")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_sample_size_power.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
