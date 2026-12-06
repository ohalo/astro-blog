# -*- coding: utf-8 -*-
"""稳健回归的边界：Huber 抗纵向离群，却和 OLS 一样被坏杠杆点拖走。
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

SEED = 20261207
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "huber-m-estimator-contamination-breakdown")
os.makedirs(OUT, exist_ok=True)
N, REPS = 200, 200
BETA = np.array([1.0, 2.0, -1.5])
BLUE, RED, GREEN, ORANGE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20"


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


def make_x(rng, n, rho=0.3):
    z = rng.standard_normal((n, 2))
    x = np.column_stack([np.ones(n), z[:, 0],
                         rho * z[:, 0] + np.sqrt(1.0 - rho * rho) * z[:, 1]])
    return x


def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def huber(X, y, c=1.345, iters=60):
    b = ols(X, y)
    for _ in range(iters):
        r = y - X @ b
        s = max(1.4826 * np.median(np.abs(r - np.median(r))), 1e-8)
        w = np.minimum(1.0, c * s / np.maximum(np.abs(r), 1e-12))
        A = X.T @ (w[:, None] * X)
        rhs = X.T @ (w * y)
        bn = np.linalg.solve(A + 1e-12 * np.eye(X.shape[1]), rhs)
        if np.max(np.abs(bn - b)) < 1e-11:
            return bn
        b = bn
    return b


def lts(X, y, frac=0.6, starts=20, iters=40):
    n, p = X.shape
    h = int(np.ceil(frac * n))
    best, best_obj = None, np.inf
    idx = np.random.default_rng(SEED + 31)
    for _ in range(starts):
        pick = idx.choice(n, p, replace=False)
        if np.linalg.matrix_rank(X[pick]) < p:
            continue
        b = np.linalg.solve(X[pick], y[pick])
        for _ in range(iters):
            r2 = (y - X @ b) ** 2
            keep = np.argpartition(r2, h - 1)[:h]
            bn = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
            if np.max(np.abs(bn - b)) < 1e-11:
                b = bn
                break
            b = bn
        obj = np.sort((y - X @ b) ** 2)[:h].sum()
        if obj < best_obj:
            best_obj, best = obj, b.copy()
    return best


def slope_rmse(b):
    return float(np.sqrt(np.mean((b[1:] - BETA[1:]) ** 2)))


def fit_all(X, y):
    return {"ols": ols(X, y), "huber": huber(X, y), "lts": lts(X, y)}


def run_clean(rng):
    acc = {k: [] for k in ("ols", "huber", "lts")}
    for _ in range(REPS):
        X = make_x(rng, N)
        y = X @ BETA + rng.standard_normal(N)
        for k, b in fit_all(X, y).items():
            acc[k].append(b)
    return [{"method": k,
             "slope_rmse": float(np.sqrt(np.mean([np.mean((b[1:] - BETA[1:]) ** 2) for b in acc[k]]))),
             "mean_beta1": float(np.mean([b[1] for b in acc[k]]))}
            for k in ("ols", "huber", "lts")], acc


def run_contamination(rng, levels, kind):
    out = {k: [] for k in ("ols", "huber", "lts")}
    for delta in levels:
        err = {k: [] for k in out}
        for _ in range(REPS):
            X = make_x(rng, N)
            base = X @ BETA
            y = base + rng.standard_normal(N)
            u = rng.random(N)
            sgn = rng.choice([-1.0, 1.0], N)
            mag = 15.0 + rng.exponential(3.0, N)
            bad = u < delta
            if kind == "vertical":
                y[bad] += sgn[bad] * mag[bad]
            else:
                X[bad, 1] = 8.0 + rng.standard_normal(bad.sum())
                X[bad, 2] = -8.0 + rng.standard_normal(bad.sum())
                y[bad] = 1.0 - 2.0 * X[bad, 1] + 1.5 * X[bad, 2] + 0.2 * rng.standard_normal(bad.sum())
            for k, b in fit_all(X, y).items():
                err[k].append(np.mean((b[1:] - BETA[1:]) ** 2))
        for k in out:
            out[k].append(float(np.sqrt(np.mean(err[k]))))
    return [{"level": d, **{k: out[k][i] for k in out}} for i, d in enumerate(levels)]


def run_tuning(rng):
    cs = [0.5, 1.0, 1.345, 2.0, 3.0, 6.0, 1e6]
    rows = []
    reps_tune = 3 * REPS
    for c in cs:
        e0, e1 = [], []
        for _ in range(reps_tune):
            X = make_x(rng, N)
            y = X @ BETA + rng.standard_normal(N)
            e0.append(np.mean((huber(X, y, c)[1:] - BETA[1:]) ** 2))
            u = rng.random(N)
            bad = u < 0.10
            sgn = rng.choice([-1.0, 1.0], N)
            y[bad] += sgn[bad] * (15.0 + rng.exponential(3.0, bad.sum()))
            e1.append(np.mean((huber(X, y, c)[1:] - BETA[1:]) ** 2))
        rows.append({"c": c, "clean_rmse": float(np.sqrt(np.mean(e0))),
                     "contaminated_rmse": float(np.sqrt(np.mean(e1)))})
    return rows


def run_influence():
    rng = np.random.default_rng(SEED + 77)
    X0 = make_x(rng, 100)
    y0 = X0 @ BETA + rng.standard_normal(100)
    base = fit_all(X0, y0)
    h = int(np.ceil(0.6 * 101))
    vertical, leverage = [], []
    for v in [0, 2, 4, 6, 8, 10, 15, 20]:
        row = {"v": v}
        Xv = np.vstack([X0, [1.0, 1.0, 0.0]])
        yv = np.append(y0, v)
        Xl = np.vstack([X0, [1.0, float(v), 0.0]])
        yl = np.append(y0, 0.0)
        for kind, X, y in (("vertical", Xv, yv), ("leverage", Xl, yl)):
            row2 = {"v": v}
            for k in ("ols", "huber", "lts"):
                X, y = (Xv, yv) if kind == "vertical" else (Xl, yl)
                b = ols(X, y) if k == "ols" else (
                    huber(X, y) if k == "huber" else lts(X, y, frac=h / len(X)))
                row2[k] = float(b[1] - base[k][1])
            (vertical if kind == "vertical" else leverage).append(row2)
    return vertical, leverage, {k: [float(x) for x in b] for k, b in base.items()}


def make_workshop():
    rng = np.random.default_rng(SEED + 9)
    X = make_x(rng, 80)
    y = X @ BETA + rng.standard_normal(80)
    idx = rng.choice(80, 7, replace=False)
    y[idx] += rng.choice([-1.0, 1.0], 7) * 15.0
    fits = fit_all(X, y)
    return {"x1": [float(v) for v in X[:, 1]], "y": [float(v) for v in y],
            "fits": {k: [float(v) for v in b] for k, b in fits.items()}}


def main():
    rng = np.random.default_rng(SEED)
    clean_rows, _ = run_clean(rng)
    vert = run_contamination(rng, [0.0, 0.02, 0.05, 0.10, 0.20, 0.30], "vertical")
    lev = run_contamination(rng, [0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50], "leverage")
    tune = run_tuning(rng)
    vin, lin, base = run_influence()
    workshop = make_workshop()
    res = {"clean": clean_rows, "vertical": vert, "leverage": lev,
           "tuning": tune, "influence_vertical": vin, "influence_leverage": lin,
           "workshop": workshop, "baseline_coefficients": base,
           "settings": {"n": N, "reps": REPS, "seed": SEED, "beta": [float(x) for x in BETA],
                        "huber_c": 1.345, "lts_frac": 0.6}}

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    names = ["ols", "huber", "lts"]
    labels = ["OLS", "Huber c=1.345", "LTS 60%"]
    axes[0].bar(labels, [next(r for r in clean_rows if r["method"] == k)["slope_rmse"] for k in names],
                color=[BLUE, GREEN, ORANGE])
    axes[0].set_ylabel("斜率 RMSE（真值 2 / −1.5）")
    axes[0].set_title("无污染样本：稳健性不是免费的")
    for a in axes[0].patches:
        axes[0].text(a.get_x() + a.get_width() / 2, a.get_height(), f"{a.get_height():.4f}",
                     ha="center", va="bottom", fontsize=9)
    w = workshop
    xx = np.linspace(-2.5, 2.5, 50)
    axes[1].scatter(w["x1"], w["y"], s=14, alpha=0.6, color=BLUE, label="含 7 个纵向离群点")
    for k, label, color, ls in zip(names, labels, [BLUE, GREEN, ORANGE], ["-", "--", ":"]):
        b = w["fits"][k]
        axes[1].plot(xx, b[0] + b[1] * xx, color=color, ls=ls, lw=2, label=label + f" β1={b[1]:.3f}")
    axes[1].plot(xx, BETA[0] + BETA[1] * xx + np.mean(w["fits"]["ols"][2]) * 0,
                 color="k", lw=1, alpha=0.5, label="真值斜率 2")
    axes[1].set_xlabel("x1")
    axes[1].set_ylabel("y")
    axes[1].set_title("同一批样本，三条拟合线")
    axes[1].legend(fontsize=8)
    for a in axes:
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_clean_efficiency.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    xs = [r["level"] for r in vert]
    for k, label, color in zip(names, labels, [BLUE, GREEN, ORANGE]):
        axes[0].plot(xs, [r[k] for r in vert], "o-", color=color, label=label)
        axes[1].plot(xs, [r[k] for r in vert], "o-", color=color, label=label)
    axes[0].set_xlabel("纵向污染比例 δ")
    axes[0].set_ylabel("斜率 RMSE")
    axes[0].set_title("纵向离群：Huber 与 LTS 几乎不塌")
    axes[1].set_xlabel("纵向污染比例 δ")
    axes[1].set_ylabel("同一指标（放大下端差异）")
    axes[1].set_yscale("log")
    axes[1].set_title("对数尺度看三者的量级差")
    for a in axes:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_vertical_outliers.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    xs = [r["level"] for r in lev]
    for k, label, color in zip(names, labels, [BLUE, GREEN, ORANGE]):
        axes[0].plot(xs, [r[k] for r in lev], "o-", color=color, label=label)
        axes[1].plot(xs, [r[k] for r in lev], "o-", color=color, label=label)
    axes[0].set_xlabel("坏杠杆点比例 δ")
    axes[0].set_ylabel("斜率 RMSE")
    axes[0].set_title("坏杠杆：Huber 也不再稳健")
    axes[1].set_xlabel("坏杠杆点比例 δ")
    axes[1].set_ylabel("斜率 RMSE（对数）")
    axes[1].set_yscale("log")
    axes[1].axvline(0.4, color="k", ls=":", lw=1.2)
    axes[1].set_title("LTS 的 40% 裁剪界线")
    for a in axes:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_bad_leverage.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    cs = [r["c"] for r in tune]
    axes[0].semilogx(cs, [r["clean_rmse"] for r in tune], "o-", color=BLUE, label="干净样本")
    axes[1].semilogx(cs, [r["clean_rmse"] for r in tune], "o-", color=BLUE, label="干净样本")
    axes[0].semilogx(cs, [r["contaminated_rmse"] for r in tune], "s--", color=RED, label="10% 纵向污染")
    axes[1].semilogx(cs, [r["contaminated_rmse"] for r in tune], "s--", color=RED, label="10% 纵向污染")
    axes[1].set_yscale("log")
    axes[0].axvline(1.345, color="k", ls=":", lw=1.2)
    axes[1].axvline(1.345, color="k", ls=":", lw=1.2)
    axes[0].set_title("完整尺度")
    axes[1].set_title("对数尺度：污染端差距")
    for a in axes:
        a.set_xlabel("Huber 调参 c（10^6 ≈ OLS）")
        a.set_ylabel("斜率 RMSE")
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_tuning_tradeoff.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ax, rows, title in ((axes[0], vin, "固定 x1=1，只挪动 y"),
                            (axes[1], lin, "固定 y=0，只挪动 x1")):
        for k, label, color in zip(names, labels, [BLUE, GREEN, ORANGE]):
            ax.plot([r["v"] for r in rows], [r[k] for r in rows], "o-", color=color, label=label)
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xlabel("新增点的位置偏移 v")
        ax.set_ylabel("β1 相对基准的变化")
        ax.set_title(title)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_influence_curve.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
