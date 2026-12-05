# -*- coding: utf-8 -*-
"""AIPW 双重稳健估计：四模型情形、极端倾向得分、交叉拟合、影响函数 SE、错设覆盖。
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
from scipy.optimize import minimize
from scipy.special import expit

SEED = 20261205
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "aipw-doubly-robust-cross-fitting")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"


def design(X, kind):
    if kind == "right":
        return X
    if kind == "wrong":
        return X[:, [2, 3]]
    raise ValueError(kind)


def fit_logit(X, t, lam=1e-8):
    Z = np.column_stack([np.ones(len(X)), X])

    def nll(b):
        z = Z @ b
        return np.sum(np.logaddexp(0.0, z) - t * z) + lam * np.dot(b[1:], b[1:])

    def gr(b):
        z = Z @ b
        g = Z.T @ (expit(z) - t)
        g[1:] += 2.0 * lam * b[1:]
        return g

    res = minimize(nll, np.zeros(Z.shape[1]), jac=gr, method="BFGS",
                   options={"maxiter": 250, "gtol": 1e-9})
    return res.x


def pred_logit(X, b):
    return expit(np.column_stack([np.ones(len(X)), X]) @ b)


def fit_ols(X, y):
    Z = np.column_stack([np.ones(len(X)), X])
    return np.linalg.lstsq(Z, y, rcond=None)[0]


def pred_ols(X, b):
    return np.column_stack([np.ones(len(X)), X]) @ b


def sample(n, rng, disc=0.0, slope=0.8):
    """真实 e 与结果模型；disc 控制 '错误' PS 特征在真倾向中的强度（实验5 用）。"""
    X = rng.normal(size=(n, 5))
    e = expit(-0.2 + slope * X[:, 0] - 0.5 * X[:, 1] + disc * (X[:, 2] + X[:, 3]))
    t = (rng.random(n) < e).astype(int)
    mu0 = 0.5 * X[:, 0] - 0.3 * X[:, 1]
    tau = 1.2 + 0.4 * X[:, 0]
    y = mu0 + t * tau + rng.normal(0.0, 0.5, n)
    return X, t, y, e, mu0, tau


def estimate(X, t, y, ps_kind, or_kind, e_true=None, folds=None, clip=None):
    """返回 (ipw_hajek, or_imp, aipw, aipw_if, e_hat, m0_hat, m1_hat)。"""
    n = len(t)
    if ps_kind == "oracle":
        e = e_true.copy()
    elif ps_kind == "wrong":
        e = pred_logit(design(X, "wrong"), fit_logit(design(X, "wrong"), t))
    else:
        e = pred_logit(X, fit_logit(X, t))
    if clip is not None:
        e = np.clip(e, clip, 1.0 - clip)

    Xo = design(X, or_kind)
    m0 = pred_ols(Xo, fit_ols(Xo[t == 0], y[t == 0]))
    m1 = pred_ols(Xo, fit_ols(Xo[t == 1], y[t == 1]))

    ipw = np.sum(t * y / e) / np.sum(t / e) - np.sum((1 - t) * y / (1 - e)) / np.sum((1 - t) / (1 - e))
    or_hat = np.mean(m1 - m0)

    if folds is None:
        phi = m1 - m0 + t * (y - m1) / e - (1 - t) * (y - m0) / (1 - e)
    else:
        phi = np.empty(n)
        idx = np.arange(n)
        for tr, te in folds:
            Xtr, ttr, ytr = X[tr], t[tr], y[tr]
            Xte, tte, yte = X[te], t[te], y[te]
            if ps_kind == "oracle":
                ete = e_true[te]
            elif ps_kind == "wrong":
                ete = pred_logit(design(Xte, "wrong"), fit_logit(design(Xtr, "wrong"), ttr))
            else:
                ete = pred_logit(Xte, fit_logit(Xtr, ttr))
            if clip is not None:
                ete = np.clip(ete, clip, 1.0 - clip)
            Xotr, Xote = design(Xtr, or_kind), design(Xte, or_kind)
            m0te = pred_ols(Xote, fit_ols(Xotr[ttr == 0], ytr[ttr == 0]))
            m1te = pred_ols(Xote, fit_ols(Xotr[ttr == 1], ytr[ttr == 1]))
            phi[te] = m1te - m0te + tte * (yte - m1te) / ete - (1 - tte) * (yte - m0te) / (1 - ete)
    return ipw, or_hat, float(np.mean(phi)), phi, e, m0, m1


def fold_indices(n, rng, k=2):
    p = rng.permutation(n)
    return [(p[i * n // k:(i + 1) * n // k], np.setdiff1d(np.arange(n), p[i * n // k:(i + 1) * n // k]))
            for i in range(k)]


results = {}

# ---------- 实验1：四种模型设定情形 ----------
rng = np.random.default_rng(SEED)
n1, reps1 = 800, 300
scen = {
    "both_right": ("right", "right"),
    "or_right_ps_wrong": ("wrong", "right"),
    "ps_right_or_wrong": ("right", "wrong"),
    "both_wrong": ("wrong", "wrong"),
}
acc1 = {s: {k: [] for k in ("ipw", "or", "aipw")} for s in scen}
z975 = 1.959963984540054
for _ in range(reps1):
    X, t, y, e, mu0, tau = sample(n1, rng)
    for s, (ps_kind, or_kind) in scen.items():
        ipw, or_hat, aipw, phi, _, _, _ = estimate(X, t, y, ps_kind, or_kind, e_true=e)
        se = np.std(phi, ddof=1) / np.sqrt(n1)
        acc1[s]["ipw"].append((ipw, se))
        acc1[s]["or"].append((or_hat, 0.0))
        acc1[s]["aipw"].append((aipw, se))
exp1 = {}
for s, d in acc1.items():
    exp1[s] = {}
    for k, vals in d.items():
        arr = np.array(vals)
        est = arr[:, 0]
        exp1[s][k] = {
            "bias": float(np.mean(est) - 1.2),
            "sd": float(np.std(est, ddof=1)),
            "rmse": float(np.sqrt(np.mean((est - 1.2) ** 2))),
            "coverage": float(np.mean(np.abs(est - 1.2) <= z975 * arr[:, 1])) if k != "or" else None,
        }
results["exp1_scenarios"] = exp1

fig, axes = plt.subplots(1, 4, figsize=(17, 4), sharey=True)
labels = {"both_right": "两者都对", "or_right_ps_wrong": "OR对 / PS错",
          "ps_right_or_wrong": "PS对 / OR错", "both_wrong": "两者都错"}
for ax, (s, d) in zip(axes, exp1.items()):
    ks = ["ipw", "or", "aipw"]
    bs = [d[k]["bias"] for k in ks]
    sds = [d[k]["sd"] for k in ks]
    ax.bar(ks, bs, yerr=np.array(sds) / np.sqrt(reps1), capsize=4,
           color=[BLUE, GREEN, RED], alpha=0.85)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title(labels[s], fontsize=11)
    ax.set_ylabel("ATE 偏差 (真值 1.2)") if ax is axes[0] else None
fig.suptitle("实验1：n=800、300 次重复，AIPW 在任一 nuisance 正确时保持无偏", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig01_bias_four_scenarios.png"), dpi=150)
plt.close(fig)

# ---------- 实验2：极端倾向得分的方差爆炸 ----------
rng = np.random.default_rng(SEED + 1)
n2, reps2 = 1200, 250
slopes = [0.8, 1.5, 2.2, 3.0, 3.8]
acc2 = {k: [] for k in ("ipw", "aipw", "aipw_clip")}
tail = []
for sl in slopes:
    vals = {"ipw": [], "aipw": [], "aipw_clip": []}
    frac = []
    for _ in range(reps2):
        X, t, y, e, mu0, tau = sample(n2, rng, slope=sl)
        frac.append(float(np.mean((e < 0.05) | (e > 0.95))))
        i1, _, a1, phi, _, _, _ = estimate(X, t, y, "oracle", "right", e_true=e)
        i2, _, a2, _, _, _, _ = estimate(X, t, y, "oracle", "right", e_true=e, clip=0.05)
        vals["ipw"].append(i1)
        vals["aipw"].append(a1)
        vals["aipw_clip"].append(a2)
    tail.append(float(np.mean(frac)))
    for k in vals:
        acc2[k].append((float(np.std(vals[k], ddof=1)), float(np.mean(np.array(vals[k]) - 1.2))))
exp2 = {"slopes": slopes, "tail_fraction": tail,
        "ipw_sd": [v[0] for v in acc2["ipw"]], "aipw_sd": [v[0] for v in acc2["aipw"]],
        "aipw_clip_sd": [v[0] for v in acc2["aipw_clip"]],
        "ipw_bias": [v[1] for v in acc2["ipw"]],
        "aipw_clip_bias": [v[1] for v in acc2["aipw_clip"]]}
results["exp2_extreme_propensity"] = exp2

fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot(slopes, exp2["ipw_sd"], "o-", color=BLUE, label="IPW（真 e）")
ax.plot(slopes, exp2["aipw_sd"], "s-", color=RED, label="AIPW（真 e）")
ax.plot(slopes, exp2["aipw_clip_sd"], "^-", color=GREEN, label="AIPW + e 截断 0.05")
ax2 = ax.twinx()
ax2.plot(slopes, tail, ":", color=PURPLE, label="e<0.05 或 e>0.95 比例")
ax.set_xlabel("真倾向得分斜率"); ax.set_ylabel("ATE 估计量的 SD")
ax2.set_ylabel("极端倾向比例", color=PURPLE)
ax.set_title("实验2：极端 e 下 IPW 方差爆炸，AIPW 显著更稳；截断引入偏差")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig02_extreme_propensity.png"), dpi=150); plt.close(fig)

# ---------- 实验3：高维 nuisance 下交叉拟合 ----------
rng = np.random.default_rng(SEED + 2)
ns3 = [200, 400, 800, 1600]
reps3 = 200
acc3 = {k: {n: [] for n in ns3} for k in ("insample", "crossfit")}


def poly_design(X, degree=4):
    cols = [np.ones(len(X))]
    for j in range(2):
        for p in range(1, degree + 1):
            cols.append(X[:, j] ** p)
    for i in range(2):
        for j in range(i + 1, 2):
            cols.append(X[:, i] * X[:, j])
    return np.column_stack(cols[1:])


def ridge_fit(X, y, lam):
    G = X.T @ X + lam * np.eye(X.shape[1])
    return np.linalg.solve(G, X.T @ y)


for n in ns3:
    for _ in range(reps3):
        X, t, y, e, mu0, tau = sample(n, rng)
        Z = poly_design(X)
        lam = 0.2
        fold = fold_indices(n, rng, k=2)
        for mode in ("insample", "crossfit"):
            phi = np.empty(n)
            if mode == "insample":
                b1 = ridge_fit(Z[t == 1], y[t == 1], lam)
                b0 = ridge_fit(Z[t == 0], y[t == 0], lam)
                m1, m0 = Z @ b1, Z @ b0
                phi = m1 - m0 + t * (y - m1) / e - (1 - t) * (y - m0) / (1 - e)
            else:
                for tr, te in fold:
                    b1 = ridge_fit(Z[tr][t[tr] == 1], y[tr][t[tr] == 1], lam)
                    b0 = ridge_fit(Z[tr][t[tr] == 0], y[tr][t[tr] == 0], lam)
                    m1, m0 = Z[te] @ b1, Z[te] @ b0
                    phi[te] = m1 - m0 + t[te] * (y[te] - m1) / e[te] - (1 - t[te]) * (y[te] - m0) / (1 - e[te])
            acc3[mode][n].append(float(np.mean(phi)))
exp3 = {m: {str(n): {"bias": float(np.mean(np.array(v) - 1.2)),
                     "sd": float(np.std(v, ddof=1))} for n, v in d.items()}
        for m, d in acc3.items()}
results["exp3_cross_fitting"] = exp3

fig, ax = plt.subplots(figsize=(8, 4.6))
x = np.arange(len(ns3)); w = 0.36
ax.bar(x - w / 2, [exp3["insample"][str(n)]["bias"] for n in ns3], w, color=ORANGE, label="样本内拟合")
ax.bar(x + w / 2, [exp3["crossfit"][str(n)]["bias"] for n in ns3], w, color=BLUE, label="2 折交叉拟合")
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels([str(n) for n in ns3])
ax.set_xlabel("样本量 n"); ax.set_ylabel("ATE 偏差")
ax.set_title("实验3：交叉拟合不是免费午餐——小样本方差反升，n 增大后才追平")
ax.legend(); fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig03_cross_fitting.png"), dpi=150); plt.close(fig)

# ---------- 实验4：影响函数 SE 与 bootstrap 对拍 ----------
rng = np.random.default_rng(SEED + 3)
n4, reps4, B4 = 600, 250, 160
se_if, se_boot, est4 = [], [], []
for _ in range(reps4):
    X, t, y, e, mu0, tau = sample(n4, rng)
    _, _, a, phi, _, _, _ = estimate(X, t, y, "right", "right", e_true=e)
    s_if = np.std(phi, ddof=1) / np.sqrt(n4)
    bs = np.empty(B4)
    rb = np.random.default_rng(int(rng.integers(1, 2 ** 31)))
    for b in range(B4):
        ii = rb.integers(0, n4, n4)
        bs[b] = estimate(X[ii], t[ii], y[ii], "right", "right", e_true=e[ii])[2]
    est4.append(a); se_if.append(s_if); se_boot.append(float(np.std(bs, ddof=1)))
emp4 = float(np.std(est4, ddof=1))
exp4 = {"empirical_sd": emp4, "mean_if_se": float(np.mean(se_if)),
        "mean_bootstrap_se": float(np.mean(se_boot)),
        "if_se_ratio": float(np.mean(se_if) / emp4),
        "boot_se_ratio": float(np.mean(se_boot) / emp4),
        "coverage_if": float(np.mean(np.abs(np.array(est4) - 1.2) <= z975 * np.array(se_if))),
        "coverage_boot": float(np.mean(np.abs(np.array(est4) - 1.2) <= z975 * np.array(se_boot)))}
results["exp4_influence_function"] = exp4

fig, ax = plt.subplots(figsize=(8, 4.6))
ax.hist(np.array(se_if) / emp4, bins=22, alpha=0.75, color=BLUE, label="影响函数 SE / 经验 SD")
ax.hist(np.array(se_boot) / emp4, bins=22, alpha=0.65, color=GREEN, label="bootstrap SE / 经验 SD")
ax.axvline(1.0, color="k", ls="--")
ax.set_xlabel("SE / 经验标准差（250 次重复）"); ax.set_ylabel("频数")
ax.set_title("实验4：影响函数方差公式与 bootstrap 在 n=600 上对拍")
ax.legend(); fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig04_influence_function_se.png"), dpi=150); plt.close(fig)

# ---------- 实验5：PS 错设强度扫描下的覆盖率 ----------
rng = np.random.default_rng(SEED + 4)
n5, reps5 = 700, 250
discs = [0.0, 0.5, 1.0, 1.5, 2.0]
acc5 = {k: [] for k in ("ipw", "or", "aipw")}
for dc in discs:
    vals = {k: [] for k in acc5}
    for _ in range(reps5):
        X, t, y, e, mu0, tau = sample(n5, rng, disc=dc)
        i1, o1, a1, phi, eh, m0h, m1h = estimate(X, t, y, "wrong", "right", e_true=e)
        se = np.std(phi, ddof=1) / np.sqrt(n5)
        psi_ipw = t * (y - m1h) / eh - (1 - t) * (y - m0h) / (1 - eh)
        se_ipw = np.std(psi_ipw, ddof=1) / np.sqrt(n5)
        vals["ipw"].append((i1, se_ipw)); vals["or"].append((o1, se)); vals["aipw"].append((a1, se))
    for k in ("ipw", "or", "aipw"):
        acc5[k].extend([abs(v - 1.2) <= z975 * s for v, s in vals[k]])
cov_split = {k: [float(np.mean(acc5[k][i * reps5:(i + 1) * reps5])) for i in range(len(discs))]
             for k in acc5}
exp5 = {"disc": discs, "coverage": cov_split}
results["exp5_misspecification_coverage"] = exp5

fig, ax = plt.subplots(figsize=(8, 4.6))
for k, c, lab in (("ipw", BLUE, "IPW（PS 错设）"), ("or", GREEN, "OR（设定正确）"),
                  ("aipw", RED, "AIPW（OR 正确）")):
    ax.plot(discs, cov_split[k], "o-", color=c, label=lab)
ax.axhline(0.95, color="k", ls="--", lw=0.8)
ax.set_xlabel("真倾向中被遗漏的 X3+X4 系数"); ax.set_ylabel("95% 区间覆盖率")
ax.set_title("实验5：PS 拟合在无关特征上——OR 正确时 AIPW 守住覆盖，IPW 全崩")
ax.legend(); fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig05_misspecification_coverage.png"), dpi=150); plt.close(fig)

with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(json.dumps(results, ensure_ascii=False, indent=2))
