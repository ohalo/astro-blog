# -*- coding: utf-8 -*-
"""Cholesky 排序如何改写脉冲响应与方差分解的唯一数值来源：六种递归排序、结构成分、
蒙特卡洛覆盖、局部投影对照、滞后阶误设，画 5 张图到
public/images/cholesky-ordering-variance-decomposition/ 并写 results.json。"""
import itertools
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 6121002
PHI = np.array([[0.60, 0.10, 0.00],
                [0.20, 0.50, 0.10],
                [0.00, 0.15, 0.40]])
PHI2 = np.array([[0.15, 0.00, 0.00],
                 [0.00, 0.10, 0.00],
                 [0.00, 0.00, 0.05]])
B = np.array([[1.00, 0.00, 0.00],
              [0.60, 0.80, 0.00],
              [0.30, -0.40, 0.70]])
H = 10
T = 300
REPS = 400
ORDERS = list(itertools.permutations(range(3)))
_HERE = os.path.dirname(os.path.abspath(__file__))
_OUT = os.path.join(os.path.dirname(_HERE), "public", "images", "cholesky-ordering-variance-decomposition")
os.makedirs(_OUT, exist_ok=True)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, name), dpi=150)
    plt.close(fig)


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        v = float(x)
        return None if not np.isfinite(v) else round(v, 10)
    if isinstance(x, float):
        return None if not np.isfinite(x) else round(x, 10)
    return x


def simulate(rng, n=T, phi2=None):
    y = np.zeros((n + 20, 3))
    eps = rng.standard_normal((n + 20, 3))
    for t in range(1, n + 20):
        y[t] = PHI @ y[t - 1] + (PHI2 @ y[t - 2] if phi2 is not None else 0.0) + B @ eps[t]
    return y[20:], eps[20:]


def fit_var(y, p=1):
    n = len(y)
    cols = [np.ones((n - p, 1))] + [y[p - 1 - j:n - 1 - j] for j in range(p)]
    z = np.concatenate(cols, axis=1)
    target = y[p:]
    coef = np.linalg.lstsq(z, target, rcond=None)[0]
    a = [coef[1 + 3 * j:1 + 3 * j + 3, :].T for j in range(p)]
    resid = target - z @ coef
    sigma = resid.T @ resid / (n - p)
    return a, sigma


def irf_from(a, v, horizon=H):
    out = [np.asarray(v, dtype=float).copy()]
    for h in range(1, horizon + 1):
        acc = np.zeros(3)
        for j in range(1, min(len(a), h) + 1):
            acc = acc + a[j - 1] @ out[h - j]
        out.append(acc)
    return np.array(out)


def irf_true(phi2=None, horizon=H):
    a = [PHI] if phi2 is None else [PHI, PHI2]
    return irf_from(a, B[:, 0], horizon)


def cholesky_impact(sigma, order):
    sp = sigma[np.ix_(order, order)]
    lp = np.linalg.cholesky(sp)
    v = np.zeros(3)
    v[list(order)] = lp[:, 0]
    return v


def var_decomposition(a, sigma, v, horizon=H, index=0):
    mat = [np.eye(3)]
    for h in range(1, horizon + 1):
        acc = np.zeros((3, 3))
        for j in range(1, min(len(a), h) + 1):
            acc += a[j - 1] @ mat[h - j]
        mat.append(acc)
    total = sum(m @ sigma @ m.T for m in mat)[index, index]
    own = sum(np.outer(m @ v, m @ v) for m in mat)[index, index]
    return float(own / total)


def lp_irf(y, eps, horizon=H, controls=1):
    """局部投影：控制冲击发生前的 y_{t-1},...，不能控制冲击当期的内生 y_t。"""
    n = len(y)
    out = np.zeros((horizon + 1, 3))
    for h in range(0, horizon + 1):
        idx_t = np.arange(controls, n - h)
        cols = [np.ones((len(idx_t), 1)), eps[idx_t, 0][:, None]]
        cols += [y[idx_t - 1 - j] for j in range(controls)]
        z = np.concatenate(cols, axis=1)
        coef = np.linalg.lstsq(z, y[idx_t + h], rcond=None)[0]
        out[h] = coef[1]
    return out


def main():
    rng = np.random.default_rng(SEED)
    y, eps = simulate(rng)
    a_hat, sigma = fit_var(y, 1)

    # 实验一：六种排序的点估计脉冲响应，与真 ε1 的响应对照
    irfs = {}
    impacts = {}
    shares = {}
    decomp = {}
    true_irf = irf_true()
    for o in ORDERS:
        key = "".join(str(x + 1) for x in o)
        v = cholesky_impact(sigma, o)
        impacts[key] = v
        irfs[key] = irf_from(a_hat, v, H)
        w = np.linalg.solve(B, v)
        shares[key] = float(w[0] ** 2 / (w @ w))
        decomp[key] = var_decomposition(a_hat, sigma, v, H, 0)
    true_decomp = var_decomposition([PHI], B @ B.T, B[:, 0], H, 0)

    # 实验二：蒙特卡洛。前 200 次用于标定均值/标准差，后 200 次独立检验覆盖率
    mc = {key: [] for key in ("".join(str(x + 1) for x in o) for o in ORDERS)}
    mc_lp = []
    for r in range(REPS):
        yr, er = simulate(rng)
        ar, sr = fit_var(yr, 1)
        lp = lp_irf(yr, er, H, 1)
        mc_lp.append(lp[:, 0])
        for o in ORDERS:
            key = "".join(str(x + 1) for x in o)
            vr = cholesky_impact(sr, o)
            mc[key].append(irf_from(ar, vr, H)[:, 0])
    mc_lp = np.array(mc_lp)
    mid = REPS // 2
    cal_mean = {k: np.mean(v[:mid], axis=0) for k, v in mc.items()}
    cal_sd = {k: np.std(v[:mid], axis=0, ddof=1) for k, v in mc.items()}
    lp_mean, lp_sd = mc_lp[:mid].mean(axis=0), mc_lp[:mid].std(axis=0, ddof=1)
    diag = {}
    for k, v in mc.items():
        test = np.array(v[mid:])
        # 以真值为中心的名义 95% 区间（真值 ±1.96 抽样标准差）覆盖点估计的比例
        cov = np.mean(np.abs(test - true_irf[:, 0]) <= 1.96 * cal_sd[k], axis=0)
        diag[k] = {
            "bias_h5": float(np.mean(test[:, 5]) - true_irf[5, 0]),
            "bias_h10": float(np.mean(test[:, 10]) - true_irf[10, 0]),
            "sd_h1": float(cal_sd[k][1]), "sd_h5": float(cal_sd[k][5]), "sd_h10": float(cal_sd[k][10]),
            "coverage_h5": float(cov[5]), "coverage_h10": float(cov[10]),
        }
    lp_diag = {
        "bias_h5": float(mc_lp[mid:, 5].mean() - true_irf[5, 0]),
        "bias_h10": float(mc_lp[mid:, 10].mean() - true_irf[10, 0]),
        "sd_h1": float(lp_sd[1]), "sd_h5": float(lp_sd[5]), "sd_h10": float(lp_sd[10]),
        "coverage_h5": float(np.mean(np.abs(mc_lp[mid:, 5] - true_irf[5, 0]) <= 1.96 * lp_sd[5])),
    }

    # 实验三：滞后阶误设。真 DGP 含 AR(2)，分别用 VAR(1)/VAR(2) 与 LP(1)/LP(2) 估
    rng2 = np.random.default_rng(SEED + 7)
    e1_err, e2_err, l1_err, l2_err = [], [], [], []
    for r in range(220):
        ya, ea = simulate(rng2, phi2=PHI2)
        a1, s1 = fit_var(ya, 1)
        a2, s2 = fit_var(ya, 2)
        v1 = cholesky_impact(s1, (0, 1, 2))
        v2 = cholesky_impact(s2, (0, 1, 2))
        t_irf = irf_true(PHI2)
        e1_err.append(irf_from(a1, v1, H) - t_irf)
        e2_err.append(irf_from(a2, v2, H) - t_irf)
        l1_err.append(lp_irf(ya, ea, H, 1) - t_irf)
        l2_err.append(lp_irf(ya, ea, H, 2) - t_irf)
    misspec = {
        "var1": np.sqrt(np.mean(np.array(e1_err) ** 2, axis=(0, 2))).tolist(),
        "var2": np.sqrt(np.mean(np.array(e2_err) ** 2, axis=(0, 2))).tolist(),
        "lp1": np.sqrt(np.mean(np.array(l1_err) ** 2, axis=(0, 2))).tolist(),
        "lp2": np.sqrt(np.mean(np.array(l2_err) ** 2, axis=(0, 2))).tolist(),
    }

    # 图1：六种排序声称的「第一个冲击」对 y1 的响应
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    hs = np.arange(H + 1)
    colors = plt.cm.tab10(np.linspace(0, 1, len(ORDERS)))
    for (o, col) in zip(ORDERS, colors):
        key = "".join(str(x + 1) for x in o)
        ax.plot(hs, irfs[key][:, 0], color=col, lw=1.3, marker="o", ms=3,
                label=f"排序 {key}（{key[0]} 在前）")
    ax.plot(hs, true_irf[:, 0], "k--", lw=2.2, label="真结构冲击 ε1")
    ax.set_xlabel("滞后期 h")
    ax.set_ylabel("y1 的脉冲响应")
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("同一个协方差矩阵，六种排序给出六条不同的「外生冲击」")
    _save(fig, "fig01_six_orderings_irf.png")

    # 图2：结构成分与方差分解
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
    keys = [("".join(str(x + 1) for x in o)) for o in ORDERS]
    vals = [shares[k] for k in keys]
    bars = ax[0].bar(keys, vals, color=["#c8a44a" if k == "123" else "#9e9e9e" for k in keys])
    ax[0].set_ylim(0, 1.05)
    ax[0].set_ylabel("识别冲击中 ε1 的能量占比")
    for b, v in zip(bars, vals):
        ax[0].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax[0].set_title("排序换了，冲击的「身份」也换了")
    vals2 = [decomp[k] for k in keys]
    bars = ax[1].bar(keys, vals2, color=["#7fa6c9" if k == "123" else "#9e9e9e" for k in keys])
    ax[1].axhline(true_decomp, ls="--", color="#c46a5a", label=f"真 ε1 贡献 {true_decomp:.3f}")
    ax[1].set_ylabel("h=10 时 y1 预测误差方差占比")
    for b, v in zip(bars, vals2):
        ax[1].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax[1].legend(fontsize=9)
    ax[1].set_title("方差分解不是模型的客观属性")
    _save(fig, "fig02_shares_and_decomposition.png")

    # 图3：蒙特卡洛偏差与覆盖率
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
    b5 = [diag[k]["bias_h5"] for k in keys]
    cv5 = [diag[k]["coverage_h5"] for k in keys]
    ax[0].bar(keys, b5, color=["#c8a44a" if k == "123" else "#9e9e9e" for k in keys])
    ax[0].axhline(0, color="k", lw=1)
    ax[0].set_ylabel("h=5 时对真 ε1 响应的偏差")
    ax[0].set_title("错误排序在 h=5 已出现系统偏差")
    ax[1].bar(keys, cv5, color=["#7fa6c9" if k == "123" else "#9e9e9e" for k in keys])
    ax[1].axhline(0.95, ls="--", color="#c46a5a")
    ax[1].set_ylim(0, 1.05)
    ax[1].set_ylabel("真值±1.96SD 覆盖点估计的比例")
    ax[1].set_title("把任何首列都叫 ε1，名义区间就失去意义")
    _save(fig, "fig03_montecarlo_coverage.png")

    # 图4：滞后阶误设随 horizon 放大
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    for key, col, ls in (("var1", "#c46a5a", "-"), ("var2", "#7fa6c9", "-"),
                         ("lp1", "#c8a44a", "--"), ("lp2", "#555555", "--")):
        ax.plot(hs, misspec[key], ls, color=col, lw=1.8, label=key)
    ax.set_xlabel("滞后期 h")
    ax.set_ylabel("脉冲响应 RMSE（相对真结构响应）")
    ax.legend()
    ax.set_title("排序之外还有一阶误设：少写一期滞后，误差随 h 累积")
    _save(fig, "fig04_lag_misspecification.png")

    # 图5：LP 的方差代价
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    idx = [1, 5, 10]
    x = np.arange(3)
    w = 0.27
    for off, key, lab, col in ((-w, "123", "Cholesky 正确排序", "#c8a44a"),
                               (0, "213", "Cholesky 错误排序", "#c46a5a"),
                               (w, "lp", "局部投影（直接用 ε1）", "#7fa6c9")):
        vals = ([diag[key][f"sd_h{h}"] for h in idx]
                if key != "lp" else [lp_sd[h] for h in idx])
        bars = ax.bar(x + off, vals, width=w, label=lab, color=col)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, ["h=1", "h=5", "h=10"])
    ax.set_ylabel("跨重复的标准差")
    ax.legend(fontsize=9)
    ax.set_title("局部投影不依赖排序，代价是估计更松")
    _save(fig, "fig05_lp_variance_cost.png")

    res = {
        "orderings": keys,
        "impact_vectors": {k: impacts[k].tolist() for k in keys},
        "ep1_share": shares, "decomp_y1_h10": decomp, "true_decomp_y1_h10": true_decomp,
        "true_irf_y1": true_irf[:, 0].tolist(),
        "montecarlo": diag, "local_projection": lp_diag,
        "misspec": misspec,
    }
    res = _clean(res)
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
