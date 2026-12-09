# -*- coding: utf-8 -*-
"""高维稀疏协方差突变检测的唯一数值来源：固定种子现场生成协方差时间序列，
用蒙特卡洛校准 Frobenius / 最大元素 / top-k 三种 CUSUM 的零分布，比较尺寸、功效、
定位误差与二元分割，画 5 张图到 public/images/sparse-covariance-change-point-detection/ 并写 results.json。"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 2091209
P = 30
N = 400
RHO = 0.2
SHIFT = 2.0
TOPK = 5
MARGIN = 30  # 两端各截掉 30 期：单样本协方差的重尾会主导极值统计量
CAL_REPS = 400
REPS = 200
_HERE = os.path.dirname(os.path.abspath(__file__))
_OUT = os.path.join(os.path.dirname(_HERE), "public", "images", "sparse-covariance-change-point-detection")
os.makedirs(_OUT, exist_ok=True)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, name), dpi=150)
    plt.close(fig)


def _covariance(k):
    idx = np.arange(k)
    t = np.abs(np.arange(P)[:, None] - np.arange(P)[None, :])
    c = RHO ** t
    if k > 0:
        v = np.zeros(P)
        v[idx] = 1.0
        c = c + SHIFT * np.outer(v, v)
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d)


def _sample(rng, n, k, tau=None, tau2=None, k2=0):
    # 基线永远是 AR(1) 协方差；k 是突变后才出现的稀疏因子载荷
    z = rng.multivariate_normal(np.zeros(P), _covariance(0), size=n)
    if tau is not None:
        z[tau:] = rng.multivariate_normal(np.zeros(P), _covariance(k), size=n - tau)
    if tau2 is not None:
        z[tau2:] = rng.multivariate_normal(np.zeros(P), _covariance(k2), size=n - tau2)
    return z


def _stats(z, topk=TOPK):
    n, p = z.shape
    tt = np.arange(MARGIN, n - MARGIN)
    outer = np.einsum("ti,tj->tij", z, z)
    cs = np.cumsum(outer, axis=0)
    left = cs[tt - 1] / tt[:, None, None]
    right = (cs[-1] - cs[tt - 1]) / (n - tt)[:, None, None]
    w = np.sqrt(tt * (n - tt) / n)[:, None, None]
    u = (left - right) * w
    iu = np.triu_indices(p, 1)
    m = u[:, iu[0], iu[1]]
    f = np.sqrt(np.mean(m * m, axis=1))
    mx = np.max(np.abs(m), axis=1)
    tp = np.sum(np.sort(m * m, axis=1)[:, -topk:], axis=1)
    return {
        "frob": float(np.max(f)), "max": float(np.max(mx)), "topk": float(np.max(tp)),
        "loc_frob": int(tt[int(np.argmax(f))]),
        "loc_max": int(tt[int(np.argmax(mx))]),
        "loc_topk": int(tt[int(np.argmax(tp))]),
    }


def exp1_calibration():
    rng = np.random.default_rng(SEED)
    null_cal = {name: [] for name in ("frob", "max", "topk")}
    for _ in range(CAL_REPS):
        s = _stats(_sample(rng, N, 0))
        for name in null_cal:
            null_cal[name].append(s[name])
    crit = {name: float(np.percentile(v, 95)) for name, v in null_cal.items()}
    rng2 = np.random.default_rng(SEED + 1)
    sizes = {name: 0 for name in crit}
    for _ in range(CAL_REPS):
        s = _stats(_sample(rng2, N, 0))
        for name in crit:
            sizes[name] += int(s[name] > crit[name])
    sizes = {name: float(v / CAL_REPS) for name, v in sizes.items()}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for name, color in [("frob", "#c0392b"), ("max", "#7f8c8d"), ("topk", "#1f6f8b")]:
        axes[0].hist(np.array(null_cal[name]) / crit[name], bins=35, alpha=0.45,
                     color=color, label=name, density=True)
    axes[0].axvline(1.0, color="k", linestyle="--", label="5% 临界值=1")
    axes[0].set_xlabel("统计量 / 各自临界值")
    axes[0].set_ylabel("密度")
    axes[0].set_title("三种统计量的零分布（除以各自校准临界值）")
    axes[0].legend(fontsize=8)
    axes[1].bar(range(3), [sizes[n] for n in ("frob", "max", "topk")],
                color=["#c0392b", "#7f8c8d", "#1f6f8b"])
    axes[1].axhline(0.05, color="k", linestyle="--")
    axes[1].set_xticks(range(3))
    axes[1].set_xticklabels(["Frobenius", "max", "top-k"])
    axes[1].set_ylabel("独立零样本虚警率")
    axes[1].set_title("校准后尺寸（独立 400 次）")
    axes[1].grid(alpha=0.3, axis="y")
    _save(fig, "fig02_null_calibration.png")
    return {"critical": crit, "size": sizes, "cal_reps": CAL_REPS}


def exp2_power(crit):
    ks = [1, 2, 4, 6, 12, 20, P]
    power = {name: [] for name in ("frob", "max", "topk")}
    for k in ks:
        rng = np.random.default_rng(SEED + 10 + k)
        hits = {name: 0 for name in power}
        for _ in range(REPS):
            s = _stats(_sample(rng, N, k, tau=N // 2))
            for name in power:
                hits[name] += int(s[name] > crit[name])
        for name in power:
            power[name].append(float(hits[name] / REPS))
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, color in [("frob", "#c0392b"), ("max", "#7f8c8d"), ("topk", "#1f6f8b")]:
        ax.plot(ks, power[name], "o-", color=color, label=name)
    ax.set_xlabel(f"发生变化的变量个数 k（p={P}）")
    ax.set_ylabel("5% 水平下的检验功效")
    ax.set_title("单对变化 max 最灵；四变量起 Frobenius 已接近满功效")
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, "fig03_power_vs_sparsity.png")
    return {"k_values": ks, "power": power, "reps": REPS}


def exp3_localization(crit):
    taus = [60, 200, 340]
    out = {}
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in ("frob", "topk"):
        errors = []
        for tau in taus:
            rng = np.random.default_rng(SEED + 50 + tau)
            errs, detected = [], 0
            for _ in range(REPS):
                s = _stats(_sample(rng, N, 6, tau=tau))
                if s[name] > crit[name]:
                    detected += 1
                    errs.append(abs(s["loc_" + name] - tau))
            errors.append(errs)
            out[f"{name}_tau{tau}"] = {
                "detected": detected,
                "median_error": float(np.median(errs)) if errs else None,
                "q90_error": float(np.percentile(errs, 90)) if errs else None,
            }
        ax.boxplot(errors, positions=np.arange(3) + (0 if name == "frob" else 0.18),
                   widths=0.16, showfliers=False,
                   boxprops={"color": "#c0392b" if name == "frob" else "#1f6f8b"})
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"tau={t}" for t in taus])
    ax.set_ylabel("|tau_hat - tau|（仅检出的重复）")
    ax.set_title("稀疏变化 k=6：边界附近的定位误差（红 Frobenius / 蓝 top-k）")
    ax.grid(alpha=0.3, axis="y")
    _save(fig, "fig04_localization.png")
    return out


def _binary_segment(z, crit, min_len=90):
    n = z.shape[0]
    if n < 2 * min_len:
        return []
    s = _stats(z)
    if s["topk"] <= crit["topk"]:
        return []
    cut = int(np.clip(s["loc_topk"], min_len, n - min_len))
    return [cut] + _binary_segment(z[:cut], crit, min_len) + _binary_segment(z[cut:], crit, min_len)


def exp4_binary(crit):
    tau1, tau2 = 140, 260
    found_any = 0
    found_two = 0
    locs = []
    for r in range(REPS):
        rng = np.random.default_rng(SEED + 80 + r)
        z = _sample(rng, N, 6, tau=tau1, tau2=tau2, k2=6)
        s = _stats(z)
        found_any += int(s["topk"] > crit["topk"])
        cuts = sorted(_binary_segment(z, crit))
        if len(cuts) >= 2:
            found_two += 1
            locs.append(cuts[:2])
    locs = np.array(locs) if locs else np.zeros((0, 2))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axhline(tau1, color="#c0392b", linestyle="--", label="真 tau1=140")
    ax.axhline(tau2, color="#1f6f8b", linestyle="--", label="真 tau2=260")
    if len(locs):
        ax.scatter(np.arange(len(locs)), locs[:, 0], s=10, alpha=0.5, color="#c0392b", label="first split")
        ax.scatter(np.arange(len(locs)), locs[:, 1], s=10, alpha=0.5, color="#1f6f8b", label="second split")
    ax.set_xlabel("重复序号（仅两次切分都显著的重复）")
    ax.set_ylabel("切点位置")
    ax.set_title("二元分割在两个变化点上的切点分布")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, "fig05_binary_segmentation.png")
    return {"tau1": tau1, "tau2": tau2, "reps": REPS,
            "any_detection_rate": float(found_any / REPS),
            "two_split_rate": float(found_two / REPS),
            "median_first": float(np.median(locs[:, 0])) if len(locs) else None,
            "median_second": float(np.median(locs[:, 1])) if len(locs) else None,
            "n_two_split": int(len(locs))}


def exp0_heatmap():
    rng = np.random.default_rng(SEED + 200)
    z = _sample(rng, N, 6, tau=N // 2)
    d = z[:N // 2].T @ z[:N // 2] / (N // 2) - z[N // 2:].T @ z[N // 2:] / (N // 2)
    true = _covariance(6) - RHO ** np.abs(np.arange(P)[:, None] - np.arange(P)[None, :])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, mat, ttl in [(axes[0], true, "真实协方差差（6 个变量）"),
                         (axes[1], d, "单条序列估计的协方差差")]:
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.6, vmax=0.6)
        ax.set_title(ttl)
        ax.set_xlabel("变量 j")
        ax.set_ylabel("变量 i")
    fig.colorbar(im, ax=axes, shrink=0.85)
    _save(fig, "fig01_covariance_shift.png")
    return {"max_true_delta": float(np.max(np.abs(true))),
            "max_estimated_delta": float(np.max(np.abs(d))),
            "frobenius_true": float(np.linalg.norm(true)),
            "frobenius_estimated": float(np.linalg.norm(d))}


def main():
    calibration = exp1_calibration()
    results = {
        "heatmap": exp0_heatmap(),
        "calibration": calibration,
        "power": exp2_power(calibration["critical"]),
        "localization": exp3_localization(calibration["critical"]),
        "binary": exp4_binary(calibration["critical"]),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
