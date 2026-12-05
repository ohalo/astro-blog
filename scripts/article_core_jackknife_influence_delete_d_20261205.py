# -*- coding: utf-8 -*-
"""Jackknife 与影响函数：光滑统计量的对拍、中位数不一致、delete-d 修复、伪值阶梯、VaR 分位数。
自包含：numpy/matplotlib 即可运行；固定随机流；输出 5 张真实图与 results.json。
"""
import json
import math
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np

SEED = 20261205
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "jackknife-influence-function-delete-d")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"


def jack1(x, stat):
    n = len(x)
    vals = np.array([stat(np.delete(x, i)) for i in range(n)])
    return math.sqrt((n - 1) / n * np.sum((vals - vals.mean()) ** 2)), vals


def jackd(x, stat, d, B, rng):
    n = len(x)
    vals = np.empty(B)
    for b in range(B):
        idx = np.sort(rng.choice(n, n - d, replace=False))
        vals[b] = stat(x[idx])
    return math.sqrt((n - d) / d * np.mean((vals - vals.mean()) ** 2)), vals


def slope(x, y):
    xm, ym = x.mean(), y.mean()
    return float(np.sum((x - xm) * (y - ym)) / np.sum((x - xm) ** 2))


def jack1_pairs(x, y, stat2):
    n = len(x)
    vals = np.array([stat2(np.delete(x, i), np.delete(y, i)) for i in range(n)])
    return math.sqrt((n - 1) / n * np.sum((vals - vals.mean()) ** 2)), vals


results = {}

# ---------- 实验1：光滑统计量的 delete-1 jackknife ----------
rng = np.random.default_rng(SEED)
n1, reps1 = 200, 800
stats = {
    "mean": (lambda z: float(np.mean(z)), lambda x, y: 1.0 / np.sqrt(n1)),
    "variance": (lambda z: float(np.var(z, ddof=1)), lambda x, y: math.sqrt(2.0 / (n1 - 1))),
    "slope": (None, None),
}
acc1 = {k: {"est": [], "se": []} for k in stats}
for _ in range(reps1):
    x = rng.normal(size=n1)
    y = 1.5 * x + rng.normal(size=n1)
    for k in ("mean", "variance", "slope"):
        if k == "mean":
            st = stats["mean"][0]; est = st(x); se, _ = jack1(x, st)
        elif k == "variance":
            st = stats["variance"][0]; est = st(x); se, _ = jack1(x, st)
        else:
            est = slope(x, y)
            se, _ = jack1_pairs(x, y, slope)
        acc1[k]["est"].append(est); acc1[k]["se"].append(se)
exp1 = {}
for k, d in acc1.items():
    e = np.array(d["est"]); se = np.array(d["se"])
    emp = float(np.std(e, ddof=1))
    exp1[k] = {"empirical_sd": emp, "mean_jack_se": float(np.mean(se)),
               "ratio": float(np.mean(se) / emp),
               "coverage": float(np.mean(np.abs(e - {"mean": 0.0, "variance": 1.0, "slope": 1.5}[k]) <= 1.959963984540054 * se))}
results["exp1_smooth_statistics"] = exp1

fig, ax = plt.subplots(figsize=(8, 4.6))
ks = list(exp1); vals = [exp1[k]["ratio"] for k in ks]
ax.bar(ks, vals, color=[BLUE, GREEN, ORANGE], alpha=0.9)
ax.axhline(1.0, color="k", ls="--")
ax.set_ylim(0.9, 1.1); ax.set_ylabel("平均 jackknife SE / 经验 SD")
ax.set_title("实验1：n=200、800 次重复——光滑统计量的 delete-1 jackknife 对拍")
for i, v in enumerate(vals):
    ax.text(i, v + 0.003, f"{v:.4f}", ha="center", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig01_smooth_jackknife.png"), dpi=150); plt.close(fig)

# ---------- 实验2：中位数的 delete-1 不一致 ----------
rng = np.random.default_rng(SEED + 1)
ns2 = [50, 100, 200, 500, 1000]
reps2 = 600
med = lambda z: float(np.median(z))
acc2 = {}
for n in ns2:
    es, ses = [], []
    for _ in range(reps2):
        x = rng.normal(size=n)
        es.append(med(x)); se, _ = jack1(x, med); ses.append(se)
    emp = float(np.std(es, ddof=1))
    theory = math.sqrt(math.pi / 2.0 / n)  # 1/(2 f(0) sqrt(n))，f(0)=1/sqrt(2pi)
    acc2[str(n)] = {"empirical_sd": emp, "mean_jack_se": float(np.mean(ses)),
                    "jack_se_dispersion": float(np.std(ses, ddof=1)),
                    "jack_over_emp": float(np.mean(ses) / emp),
                    "jack_over_theory": float(np.mean(ses) / theory),
                    "emp_over_theory": emp / theory}
results["exp2_median_delete1"] = acc2

fig, ax = plt.subplots(figsize=(8, 4.6))
xs = np.arange(len(ns2)); w = 0.36
ax.bar(xs - w / 2, [acc2[str(n)]["jack_over_theory"] for n in ns2], w, color=RED,
       yerr=[acc2[str(n)]["jack_se_dispersion"] / math.sqrt(math.pi / 2.0 / n) for n in ns2],
       capsize=4, label="jackknife SE / 理论 SE（±跨重复离散）")
ax.bar(xs + w / 2, [acc2[str(n)]["emp_over_theory"] for n in ns2], w, color=BLUE, label="经验 SD / 理论 SE")
ax.axhline(1.0, color="k", ls="--")
ax.set_xticks(xs); ax.set_xticklabels([str(n) for n in ns2]); ax.set_xlabel("样本量 n")
ax.set_ylabel("相对标准误"); ax.set_title("实验2：中位数 delete-1 jackknife 的均值接近名义，但单次估计波动大")
ax.legend(); fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig02_median_delete1.png"), dpi=150); plt.close(fig)

# ---------- 实验3：delete-d 修复中位数 ----------
rng = np.random.default_rng(SEED + 2)
n3, reps3, B3 = 200, 300, 180
ds = [1, 5, 20, 50, 100, 150, 180]
es3 = []
for _ in range(reps3):
    es3.append(med(rng.normal(size=n3)))
emp3 = float(np.std(es3, ddof=1))
ratio3, sd3 = [], []
for d in ds:
    r = np.random.default_rng(SEED + 300 + d)
    ses = []
    for _ in range(reps3):
        x = r.normal(size=n3)
        se, _ = jackd(x, med, d, B3, r)
        ses.append(se)
    ratio3.append(float(np.mean(ses) / emp3))
    sd3.append(float(np.std(ses, ddof=1)))
exp3 = {"d": ds, "empirical_sd": emp3, "mean_se_ratio": ratio3, "se_dispersion": sd3}
results["exp3_delete_d_median"] = exp3

fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot(ds, ratio3, "o-", color=RED, label="平均 delete-d SE / 经验 SD")
ax.axhline(1.0, color="k", ls="--")
ax.set_xlabel("每次删除的个数 d（n=200）"); ax.set_ylabel("SE 比值")
ax.set_title("实验3：随机抽 180 个 d-子集近似 delete-d jackknife（中位数）")
ax.legend(); fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig03_delete_d.png"), dpi=150); plt.close(fig)

# ---------- 实验4：伪值与影响函数的形状 ----------
rng = np.random.default_rng(SEED + 3)
n4 = 60
x4 = np.sort(rng.normal(size=n4))
y4 = rng.normal(size=n4)
mhat = float(np.mean(x4)); medhat = med(x4)
pseudo_mean = np.array([n4 * mhat - (n4 - 1) * float(np.mean(np.delete(x4, i))) for i in range(n4)])
pseudo_med = np.array([n4 * medhat - (n4 - 1) * med(np.delete(x4, i)) for i in range(n4)])
bhat = slope(x4, y4)
pseudo_slope = np.array([n4 * bhat - (n4 - 1) * slope(np.delete(x4, i), np.delete(y4, i)) for i in range(n4)])
corr_mean = float(np.corrcoef(pseudo_mean, x4)[0, 1])
corr_med = float(np.corrcoef(pseudo_med, x4)[0, 1])
corr_slope = float(np.corrcoef(pseudo_slope, x4)[0, 1])
exp4 = {"n": n4, "unique_pseudo_mean": int(len(np.unique(np.round(pseudo_mean, 10)))),
        "unique_pseudo_median": int(len(np.unique(np.round(pseudo_med, 10)))),
        "unique_pseudo_slope": int(len(np.unique(np.round(pseudo_slope, 10)))),
        "corr_mean_pseudo_vs_x": corr_mean, "corr_median_pseudo_vs_x": corr_med,
        "corr_slope_pseudo_vs_x": corr_slope,
        "median_pseudo_min": float(pseudo_med.min()), "median_pseudo_max": float(pseudo_med.max())}
results["exp4_pseudo_values"] = exp4

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, pv, lab, c in ((axes[0], pseudo_mean, "均值：伪值 = x_i", BLUE),
                       (axes[1], pseudo_med, "中位数：伪值呈阶梯", RED),
                       (axes[2], pseudo_slope, "回归斜率：伪值依赖 x·y 交互", GREEN)):
    ax.scatter(x4, pv, s=22, color=c, alpha=0.8)
    ax.set_xlabel("x 排序"); ax.set_ylabel("jackknife 伪值"); ax.set_title(lab)
fig.suptitle("实验4：伪值是否近似影响函数——光滑统计量线性，中位数只有几档取值", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig04_pseudo_values.png"), dpi=150); plt.close(fig)

# ---------- 实验5：95% VaR 分位数的标准误 ----------
rng = np.random.default_rng(SEED + 4)
ns5 = [100, 200, 500, 1000]
reps5, B5 = 400, 200
p = 0.95
qtrue = float(statistics.NormalDist().inv_cdf(p))
dens = math.exp(-qtrue ** 2 / 2) / math.sqrt(2 * math.pi)
theory_se = lambda n: math.sqrt(p * (1 - p) / n) / dens
q95 = lambda z: float(np.quantile(z, p))
acc5 = {}
for n in ns5:
    rr = np.random.default_rng(SEED + 500 + n)
    es, s1, sd, sb = [], [], [], []
    for _ in range(reps5):
        x = rr.normal(size=n)
        es.append(q95(x))
        s1.append(jack1(x, q95)[0])
        sd.append(jackd(x, q95, n // 2, B5, rr)[0])
        boots = np.empty(B5)
        for b in range(B5):
            boots[b] = q95(x[rr.integers(0, n, n)])
        sb.append(float(np.std(boots, ddof=1)))
    emp = float(np.std(es, ddof=1))
    acc5[str(n)] = {"empirical_sd": emp, "theory_sd": theory_se(n),
                    "jack1_se": float(np.mean(s1)), "jackd_se": float(np.mean(sd)),
                    "boot_se": float(np.mean(sb)),
                    "jack1_ratio": float(np.mean(s1) / emp),
                    "jackd_ratio": float(np.mean(sd) / emp),
                    "boot_ratio": float(np.mean(sb) / emp)}
results["exp5_var_quantile"] = acc5

fig, ax = plt.subplots(figsize=(8, 4.6))
xs = np.arange(len(ns5)); w = 0.2
for j, (k, c, lab) in enumerate((("jack1_ratio", RED, "delete-1 jackknife"),
                                 ("jackd_ratio", GREEN, "delete-d (d=n/2)"),
                                 ("boot_ratio", BLUE, "bootstrap"))):
    ax.bar(xs + (j - 1) * w, [acc5[str(n)][k] for n in ns5], w, color=c, label=lab)
ax.axhline(1.0, color="k", ls="--")
ax.set_xticks(xs); ax.set_xticklabels([str(n) for n in ns5]); ax.set_xlabel("样本量 n")
ax.set_ylabel("SE / 经验 SD"); ax.set_title("实验5：95% VaR 分位数的三种标准误对拍")
ax.legend(); fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig05_var_quantile.png"), dpi=150); plt.close(fig)

with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(json.dumps(results, ensure_ascii=False, indent=2))
