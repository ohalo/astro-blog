# -*- coding: utf-8 -*-
"""Polyak-Ruppert 平均与步长 schedules 的唯一数值来源：固定种子现场生成回归数据，
比较末次迭代与迭代平均的误差、稳态方差、厚尾稳健性、漂移跟踪与非 RM 步长下的失效边界，
画 5 张图到 public/images/polyak-ruppert-averaging-step-size/ 并写 results.json。"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 6120901
D = 6
N = 4000
REPS = 48
BETA_STAR = np.array([1.5, -0.8, 0.4, 0.0, 0.0, 0.0])
_HERE = os.path.dirname(os.path.abspath(__file__))
_OUT = os.path.join(os.path.dirname(_HERE), "public", "images", "polyak-ruppert-averaging-step-size")
os.makedirs(_OUT, exist_ok=True)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, name), dpi=150)
    plt.close(fig)


def _design(seed, n, dist="normal", drift=0.0, period=4000):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((D, D)))
    eig = np.linspace(0.6, 3.0, D)
    cov = q @ np.diag(eig) @ q.T
    x = rng.multivariate_normal(np.zeros(D), cov, size=n)
    if dist == "t3":
        noise = rng.standard_t(3, size=n) / np.sqrt(3.0)
    else:
        noise = rng.standard_normal(n)
    beta_seq = BETA_STAR[None, :] + drift * np.sin(2 * np.pi * np.arange(n) / period)[:, None] * np.eye(D)[0][None, :]
    y = np.sum(x * beta_seq, axis=1) + noise
    return x, y, beta_seq, eig


def _sgd(x, y, gamma_fn, average, beta0=None):
    n = x.shape[0]
    beta = np.zeros(D) if beta0 is None else beta0.copy()
    acc = beta.copy()
    out = np.empty((n, D))
    for t in range(n):
        xt = x[t]
        grad = xt * (xt @ beta - y[t])
        beta -= gamma_fn(t) * grad
        acc += beta
        out[t] = acc / (t + 1.0) if average else beta
    return out


def _gamma(kind):
    if kind == "const":
        return lambda t: 0.03
    if kind == "half":
        return lambda t: 0.15 / np.sqrt(t + 1.0)
    if kind == "full":
        # t0=60 让首步 gamma=3/61 落在单步稳定区，避免早期大 x 把迭代打飞
        return lambda t: 3.0 / (t + 60.0)
    raise ValueError(kind)


def exp1_trajectories():
    x, y, beta_seq, _ = _design(SEED, N)
    grid = [1, 10, 50, 200, 1000, 4000]
    kinds = ["const", "half", "full"]
    curves = {}
    slopes = {}
    for k in kinds:
        g = _gamma(k)
        traj_last = _sgd(x, y, g, False)
        traj_avg = _sgd(x, y, g, True)
        for label, traj in [("last", traj_last), ("avg", traj_avg)]:
            err = np.linalg.norm(traj - beta_seq[-1][None, :], axis=1)
            curves[(k, label)] = [float(err[m - 1]) for m in grid]
            sl = np.polyfit(np.log(grid[2:]), np.log(curves[(k, label)][2:]), 1)[0]
            slopes[(k, label)] = float(round(sl, 4))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    titles = {"const": "常步长 0.03", "half": "gamma=0.15/sqrt(t)", "full": "gamma=3/t"}
    for ax, k in zip(axes, kinds):
        for label, color in [("last", "#c0392b"), ("avg", "#1f6f8b")]:
            ax.plot(grid, curves[(k, label)], "o-", color=color,
                    label=("末次迭代" if label == "last" else "迭代平均") +
                          f" 斜率{slopes[(k, label)]:+.2f}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(titles[k])
        ax.set_xlabel("迭代数 n")
        ax.set_ylabel("RMSE")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    _save(fig, "fig01_error_trajectories.png")
    return {"grid": [int(v) for v in grid], "curves": {f"{k}_{lab}": v for (k, lab), v in curves.items()},
            "slopes": {f"{k}_{lab}": v for (k, lab), v in slopes.items()}}


def exp2_step_sweep():
    _, _, _, eig = _design(SEED + 1, N)
    gammas = [0.005, 0.01, 0.02, 0.03, 0.04, 0.05]
    emp_last, emp_avg, theory = [], [], []
    for gval in gammas:
        errs_last, errs_avg = [], []
        for r in range(REPS):
            x, y, beta_seq, _ = _design(SEED + 100 + r, N)
            fn = lambda t, g=gval: g
            ol = _sgd(x, y, fn, False)[-1]
            oa = _sgd(x, y, fn, True)[-1]
            errs_last.append(np.linalg.norm(ol - beta_seq[-1]))
            errs_avg.append(np.linalg.norm(oa - beta_seq[-1]))
        emp_last.append(float(np.mean(errs_last)))
        emp_avg.append(float(np.mean(errs_avg)))
        # 常步长线性 SGD 的稳态协方差：vec(C)=(I-A⊗A)^-1 gamma^2 sigma^2 vec(H)
        q, _ = np.linalg.qr(np.linalg.qr(np.eye(D))[0])
        H = q @ np.diag(eig) @ q.T  # 仅用特征值谱，方向由固定 q 给出
        A = np.eye(D) - gval * H
        lhs = np.eye(D * D) - np.kron(A, A)
        vecC = np.linalg.solve(lhs, (gval ** 2) * H.reshape(-1, order="F"))
        C = vecC.reshape((D, D), order="F")
        theory.append(float(np.sqrt(max(np.trace(C), 0.0))))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogx(gammas, theory, "k--", label="稳态理论 sqrt(tr C)")
    ax.semilogx(gammas, emp_last, "o-", color="#c0392b", label=f"末次迭代 n={N}")
    ax.semilogx(gammas, emp_avg, "s-", color="#1f6f8b", label=f"迭代平均 n={N}")
    ax.set_xlabel("常步长 gamma")
    ax.set_ylabel("误差范数")
    ax.set_title("步长不是越小越好：混合时间与稳态噪声的拉锯")
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, "fig02_step_size_sweep.png")
    return {"gammas": gammas, "empirical_last": emp_last, "empirical_average": emp_avg,
            "stationary_theory": theory}


def exp3_heavy_tails():
    out = {}
    for dist in ["normal", "t3"]:
        for kind in ["const", "full"]:
            errs = {"last": [], "avg": []}
            for r in range(REPS):
                x, y, beta_seq, _ = _design(SEED + 300 + r, 2000, dist=dist)
                g = _gamma(kind)
                for lab, av in [("last", False), ("avg", True)]:
                    traj = _sgd(x, y, g, av)
                    errs[lab].append(np.linalg.norm(traj[-1] - beta_seq[-1]))
            out[f"{dist}_{kind}"] = {
                "median_last": float(np.median(errs["last"])),
                "median_avg": float(np.median(errs["avg"])),
                "p90_last": float(np.percentile(errs["last"], 90)),
                "p90_avg": float(np.percentile(errs["avg"], 90)),
            }
    labels = [("normal_const", "正态/常步长"), ("normal_full", "正态/3-t"),
              ("t3_const", "t3/常步长"), ("t3_full", "t3/3-t")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, stat, ttl in [(axes[0], "median", "中位误差"), (axes[1], "p90", "90 分位误差")]:
        xx = np.arange(len(labels))
        ax.bar(xx - 0.18, [out[k][f"{stat}_last"] for k, _ in labels], 0.36,
               color="#c0392b", label="末次迭代")
        ax.bar(xx + 0.18, [out[k][f"{stat}_avg"] for k, _ in labels], 0.36,
               color="#1f6f8b", label="迭代平均")
        ax.set_xticks(xx)
        ax.set_xticklabels([lab for _, lab in labels], fontsize=9)
        ax.set_title(ttl)
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=8)
    _save(fig, "fig03_heavy_tails.png")
    return out


def exp4_drift():
    drifts = [0.0, 0.05, 0.2, 0.5]
    out = {}
    for kind in ["const", "half", "full"]:
        for drift in drifts:
            errs = {"last": [], "avg": []}
            for r in range(REPS):
                x, y, beta_seq, _ = _design(SEED + 500 + r, N, drift=drift)
                g = _gamma(kind)
                for lab, av in [("last", False), ("avg", True)]:
                    traj = _sgd(x, y, g, av)
                    mse = np.mean(np.sum((traj[N // 2:] - beta_seq[N // 2:]) ** 2, axis=1))
                    errs[lab].append(np.sqrt(mse))
            out[f"{kind}_{drift}"] = {"last": float(np.mean(errs["last"])),
                                      "average": float(np.mean(errs["avg"]))}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, kind in zip(axes, ["const", "half", "full"]):
        ax.plot(drifts, [out[f"{kind}_{d}"]["last"] for d in drifts], "o-",
                color="#c0392b", label="末次迭代")
        ax.plot(drifts, [out[f"{kind}_{d}"]["average"] for d in drifts], "s-",
                color="#1f6f8b", label="迭代平均")
        ax.set_title({"const": "常步长", "half": "gamma~t^-1/2", "full": "gamma~t^-1"}[kind])
        ax.set_xlabel("漂移幅度 delta")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("跟踪 RMSE")
    _save(fig, "fig04_drift_tracking.png")
    return out


def exp5_alpha_threshold():
    avals = [0.2, 0.5, 0.9, 2.0, 4.0, 8.0]
    grids = [200, 1000, 4000]
    out = {}
    for a in avals:
        errs_last, errs_avg = [], []
        for r in range(REPS):
            x, y, beta_seq, _ = _design(SEED + 700 + r, max(grids))
            fn = lambda t, aa=a: aa / (t + 160.0)
            ol = _sgd(x, y, fn, False)
            oa = _sgd(x, y, fn, True)
            errs_last.append([np.linalg.norm(ol[m - 1] - beta_seq[m - 1]) for m in grids])
            errs_avg.append([np.linalg.norm(oa[m - 1] - beta_seq[m - 1]) for m in grids])
        el = np.sqrt(np.mean(np.array(errs_last) ** 2, axis=0))
        ea = np.sqrt(np.mean(np.array(errs_avg) ** 2, axis=0))
        out[str(a)] = {
            "last": [float(v) for v in el],
            "average": [float(v) for v in ea],
            "slope_last": float(np.polyfit(np.log(grids), np.log(el), 1)[0]),
            "slope_average": float(np.polyfit(np.log(grids), np.log(ea), 1)[0]),
        }
    fig, ax = plt.subplots(figsize=(8, 5))
    xx = np.arange(len(avals))
    ax.bar(xx - 0.18, [out[str(a)]["slope_last"] for a in avals], 0.36,
           color="#c0392b", label="末次迭代斜率")
    ax.bar(xx + 0.18, [out[str(a)]["slope_average"] for a in avals], 0.36,
           color="#1f6f8b", label="迭代平均斜率")
    ax.axhline(-0.5, color="k", linestyle="--", label="√n 速率 -0.5")
    ax.set_xticks(xx)
    ax.set_xticklabels([str(a) for a in avals])
    ax.set_xlabel("gamma=a/t 中的 a（理论阈值 1/(2 lambda_min)=0.833）")
    ax.set_ylabel("log RMSE 对 log n 斜率")
    ax.set_title("Robbins-Monro 条件不满足时，平均也救不回收敛速率")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)
    _save(fig, "fig05_alpha_threshold.png")
    return {"avalues": avals, "grids": grids, "detail": out, "theory_threshold": 0.8333333333}


def main():
    results = {
        "exp1_trajectories": exp1_trajectories(),
        "exp2_step_sweep": exp2_step_sweep(),
        "exp3_heavy_tails": exp3_heavy_tails(),
        "exp4_drift": exp4_drift(),
        "exp5_alpha_threshold": exp5_alpha_threshold(),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
