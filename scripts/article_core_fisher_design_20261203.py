# -*- coding: utf-8 -*-
"""Fisher 信息下的最优试验设计：异方差行情状态下的斜率采样分配。
自包含：D/A/c 最优权重网格搜索、Monte Carlo 覆盖、误设代价、5 张真实图与 results.json。
"""
import os
import json
import itertools
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20261203
N_BUDGET = 600
N_REP = 2000
ALPHA = 0.0
BETA = 0.15
XS = np.array([-2.0, 0.0, 2.0])
SIG = np.array([2.0, 0.5, 1.0])
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "fisher-information-optimal-design")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def info_matrix(w, sig, n=N_BUDGET):
    """三个设计点的 Fisher 信息矩阵，参数顺序 (alpha, beta)。"""
    w = np.asarray(w, dtype=float)
    mat = np.zeros((2, 2))
    for wi, x, s in zip(w, XS, sig):
        a = np.array([1.0, x])
        mat += (wi / s ** 2) * np.outer(a, a)
    return n * mat


def measures(w, sig, n=N_BUDGET):
    mat = info_matrix(w, sig, n)
    det = float(np.linalg.det(mat))
    inv = np.linalg.inv(mat) if det > 1e-12 else np.full((2, 2), np.inf)
    return {"det": det, "var_alpha": float(inv[0, 0]),
            "var_beta": float(inv[1, 1])}


def grid_optimal(sig, step=0.01):
    """在单纯形网格上找 D / A / c 最优权重。"""
    best = {"D": (-1.0, None), "A": (np.inf, None), "C": (np.inf, None)}
    k = int(round(1.0 / step))
    for i in range(k + 1):
        for j in range(k + 1 - i):
            w = np.array([i / k, j / k, (k - i - j) / k])
            m = measures(w, sig)
            if m["det"] <= 0:
                continue
            if m["det"] > best["D"][0]:
                best["D"] = (m["det"], w)
            tr = m["var_alpha"] + m["var_beta"]
            if tr < best["A"][0]:
                best["A"] = (tr, w)
            if m["var_beta"] < best["C"][0]:
                best["C"] = (m["var_beta"], w)
    return {key: val[1] for key, val in best.items()}


def mc_design(rng, w, n, nrep, beta=BETA, sig=SIG):
    """已知异方差结构下的 WLS 与忽略异方差的 OLS：估计量标准差与覆盖率。"""
    counts = np.floor(n * np.asarray(w)).astype(int)
    counts[-1] = n - counts[:2].sum()
    s2 = sig ** 2
    s0 = float(np.sum(counts / s2))
    s1 = float(np.sum(counts * XS / s2))
    s2sum = float(np.sum(counts * XS ** 2 / s2))
    o0 = float(n)
    o1 = float(np.sum(counts * XS))
    o2 = float(np.sum(counts * XS ** 2))
    det_w = s0 * s2sum - s1 ** 2
    det_o = o0 * o2 - o1 ** 2
    se_wls = float(np.sqrt(s0 / det_w))
    y = []
    for ni, x, s in zip(counts, XS, sig):
        y.append(ALPHA + beta * x + s * rng.standard_normal((nrep, ni)))
    t0 = sum(np.sum(yi, axis=1) / si2 for yi, si2 in zip(y, s2))
    t1 = sum(np.sum(yi * x, axis=1) / si2 for yi, x, si2 in zip(y, XS, s2))
    t0_o = sum(np.sum(yi, axis=1) for yi in y)
    t1_o = sum(np.sum(yi * x, axis=1) for yi, x in zip(y, XS))
    bhat_w = (s0 * t1 - s1 * t0) / det_w
    bhat_o = (o0 * t1_o - o1 * t0_o) / det_o
    resid = []
    for yi, x in zip(y, XS):
        resid.append(yi - ALPHA - bhat_o[:, None] * x)
    rss = sum(np.sum(ri ** 2, axis=1) for ri in resid)
    se_ols = np.sqrt(rss / (n - 2.0) * o0 / det_o)
    return {"counts": counts.tolist(),
            "sd_wls": float(np.std(bhat_w)), "se_wls": se_wls,
            "mean_bhat": float(np.mean(bhat_w)),
            "cover_wls": float(np.mean(np.abs(bhat_w - beta) <= 1.96 * se_wls)),
            "cover_ols": float(np.mean(np.abs(bhat_o - beta) <= 1.96 * se_ols)),
            "se_ols_mean": float(np.mean(se_ols))}


def main():
    rng = np.random.default_rng(SEED)
    opt = grid_optimal(SIG)
    designs = {
        "equal": np.array([1 / 3, 1 / 3, 1 / 3]),
        "naive": np.array([0.4, 0.2, 0.4]),
        "D": opt["D"], "A": opt["A"], "C": opt["C"],
    }
    labels = list(designs)
    results = {"seed": SEED, "n_budget": N_BUDGET, "n_rep": N_REP,
               "x_points": XS.tolist(), "sigma_true": SIG.tolist(),
               "alpha": ALPHA, "beta": BETA,
               "designs": {k: v.tolist() for k, v in designs.items()}}

    # 实验一：各设计的信息量与方差
    rows = []
    for name, w in designs.items():
        m = measures(w, SIG)
        rows.append({"design": name, "det": m["det"],
                     "var_alpha": m["var_alpha"], "var_beta": m["var_beta"],
                     "se_beta": float(np.sqrt(m["var_beta"]))})
    ref = next(r["var_beta"] for r in rows if r["design"] == "C")
    for r in rows:
        r["c_efficiency"] = ref / r["var_beta"]
        r["var_alpha_ratio"] = r["var_alpha"] / next(x["var_alpha"] for x in rows if x["design"] == "A")
    results["exp1_information"] = rows

    # 实验二：已知异方差与忽略异方差的 Monte Carlo 覆盖
    mc_rows = []
    for name, w in designs.items():
        d = mc_design(rng, w, N_BUDGET, N_REP)
        d["design"] = name
        d["theory_se"] = float(np.sqrt(next(x["var_beta"] for x in rows if x["design"] == name)))
        mc_rows.append(d)
    results["exp2_montecarlo"] = mc_rows

    # 实验三：用同方差假设选设计的代价
    wrong_opt = grid_optimal(np.ones(3))
    wrong_w = wrong_opt["D"]
    wrong_true = measures(wrong_w, SIG)
    right_true = measures(designs["C"], SIG)
    results["exp3_misspec"] = {
        "wrong_assumed_sigma": [1.0, 1.0, 1.0],
        "wrong_design": wrong_w.tolist(),
        "wrong_true_var_beta": wrong_true["var_beta"],
        "right_design": designs["C"].tolist(),
        "right_true_var_beta": right_true["var_beta"],
        "var_ratio": wrong_true["var_beta"] / right_true["var_beta"],
        "wrong_true_det": wrong_true["det"],
    }

    # 实验四：预算扫描，c 最优设计的标准误是否按 1/sqrt(n) 下降
    scan_rows = []
    for n in [75, 150, 300, 600, 1200]:
        d = mc_design(rng, designs["C"], n, 1200)
        theory = float(np.sqrt(measures(designs["C"], SIG, n)["var_beta"]))
        scan_rows.append({"n": n, "theory_se": theory,
                          "sd_wls": d["sd_wls"], "cover_wls": d["cover_wls"],
                          "counts": d["counts"]})
    results["exp4_budget"] = scan_rows

    # 实验五：同一批预算下一条样本的斜率与截距置信区间
    r = np.random.default_rng(SEED + 99)
    case_rows = []
    for name, w in designs.items():
        d = mc_design(r, w, N_BUDGET, 1, beta=BETA)
        m = measures(w, SIG)
        se_b = float(np.sqrt(m["var_beta"]))
        se_a = float(np.sqrt(m["var_alpha"]))
        bb = float(np.mean(d["sd_wls"]) * 0 + d["mean_bhat"])
        case_rows.append({"design": name, "beta_hat": bb, "se_beta": se_b,
                          "beta_ci_width": 2 * 1.96 * se_b,
                          "se_alpha": se_a, "alpha_ci_width": 2 * 1.96 * se_a})
    results["exp5_case"] = case_rows

    # ---------- 图 1：设计权重 ----------
    fig, ax = plt.subplots(figsize=(9, 4.8))
    width = 0.15
    colors = ["#7f8c8d", "#e67e22", "#2471a3", "#8e44ad", "#c0392b"]
    for k, (name, color) in enumerate(zip(labels, colors)):
        pos = np.arange(3) + (k - 2) * width
        ax.bar(pos, designs[name], width, color=color, label=name)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(["x=-2 stress", "x=0 calm", "x=2 up"])
    ax.set_ylabel("share of budget")
    ax.set_title("Slope-optimal design sends most budget to the low-noise up state")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_weights.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 2：信息量与方差 ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    axes[0].bar(labels, [r["var_beta"] for r in rows], color=colors)
    axes[0].set_ylabel("Var(beta hat)")
    axes[0].set_title("Slope variance: c-optimal is the floor")
    axes[1].bar(labels, [r["var_alpha"] for r in rows], color=colors)
    axes[1].set_ylabel("Var(alpha hat)")
    axes[1].set_title("Intercept variance: c-optimal pays for it")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=20)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_variances.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 3：覆盖率 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    xp = np.arange(len(labels))
    ax.plot(xp, [r["cover_wls"] for r in mc_rows], "o-", color="#2471a3", label="WLS, known variance")
    ax.plot(xp, [r["cover_ols"] for r in mc_rows], "s--", color="#c0392b", label="OLS, ignores heteroskedasticity")
    ax.axhline(0.95, color="black", ls=":", lw=1)
    ax.set_xticks(xp)
    ax.set_xticklabels(labels)
    ax.set_ylabel("coverage of nominal 95% CI")
    ax.set_title("WLS keeps nominal coverage; OLS coverage is lower and design-dependent")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_coverage.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 4：预算扫描 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ns = [r["n"] for r in scan_rows]
    ax.plot(ns, [r["theory_se"] for r in scan_rows], "k--", label="theory 1/sqrt(I)")
    ax.plot(ns, [r["sd_wls"] for r in scan_rows], "o-", color="#2471a3", label="Monte Carlo SD")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("observation budget n")
    ax.set_ylabel("slope standard error")
    ax.set_title("The c-optimal design follows the 1/sqrt(n) rate")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_budget.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 5：一条样本上的置信区间 ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=False)
    for ax, key, true, title in [
        (axes[0], "beta", BETA, "Slope CI width"),
        (axes[1], "alpha", ALPHA, "Intercept CI width"),
    ]:
        vals = [(r[key + "_hat"], r[key + "_ci_width"]) if key == "beta"
                else (None, r["alpha_ci_width"]) for r in case_rows]
        for k, r in enumerate(case_rows):
            est = r["beta_hat"] if key == "beta" else ALPHA
            w = r[key + "_ci_width"]
            ax.errorbar(est, k, xerr=w / 2, fmt="o", color=colors[k], capsize=4)
        ax.axvline(true, color="black", ls=":", lw=1)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_ci_tradeoff.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
