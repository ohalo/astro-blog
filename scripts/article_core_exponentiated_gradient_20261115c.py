# -*- coding: utf-8 -*-
"""Hedge 乘性权重在线聚合：把 6 个强弱不明的信号自动加权，regret 有硬上界。

本文全部数字的唯一来源。运行本脚本会：
1. 平稳世界：K=6 个技术信号（真实命中率 0.44~0.58），Hedge 权重更新
   w_i ∝ w_i·exp(-η·ℓ_i)，对拍累积损失与事后最优信号，验证 regret ≤ √(2T·lnK)；
2. 上界审计：4 个 η 各 200 个种子，实测 R_T 与解析上界 lnK/η + ηT/8 之比；
3. η 扫描：实测 regret 的 U 形曲线，与理论最优 η*=√(8lnK/T) 对拍；
4. 权重演化轨迹：6 条权重曲线，最优信号权重如何收敛到 1；
5. 非平稳世界：能力在中途互换，Hedge 的追踪速度 vs 固定权重多数投票；
6. 画 5 张图到 public/images/exponentiated-gradient-signal-aggregation/；
7. 把全部统计量写入同目录 results.json。
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 202611155
_HERE = os.path.dirname(os.path.abspath(__file__))
_OUT = os.path.join(
    os.path.dirname(_HERE), "public",
    "images", "exponentiated-gradient-signal-aggregation",
)
os.makedirs(_OUT, exist_ok=True)

P_TRUE = np.array([0.58, 0.55, 0.52, 0.50, 0.47, 0.44])  # 各信号真实命中率
K = P_TRUE.size
T = 2000


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, name), dpi=150)
    plt.close(fig)


def make_losses(rng, probs, t_steps):
    """0/1 损失矩阵 (t_steps, K)：信号答对损失 0，答错损失 1。"""
    return (rng.random((t_steps, K)) >= probs).astype(float)


def hedge(Lmat, eta):
    """标准 Hedge：初始等权，w ∝ w·exp(-η ℓ)。返回每步 (加权平均损失序列, 权重轨迹)。"""
    t_steps = Lmat.shape[0]
    logw = np.zeros(K)
    losses = np.empty(t_steps)
    wts = np.empty((t_steps, K))
    for t in range(t_steps):
        w = np.exp(logw - logw.max())
        w /= w.sum()
        wts[t] = w
        ell = Lmat[t]
        losses[t] = w @ ell
        logw -= eta * ell
    return losses, wts


def exp1_regret(rng):
    """平稳世界：Hedge vs 事后最优，regret 对 √(2T lnK) 上界。"""
    eta = np.sqrt(8.0 * np.log(K) / T)
    Lmat = make_losses(rng, P_TRUE, T)
    losses, _ = hedge(Lmat, eta)
    cum_h = np.cumsum(losses)
    cum_e = Lmat.sum(axis=0)
    best = cum_e.min()
    ub = np.sqrt(2.0 * np.arange(1, T + 1) * np.log(K))
    stat = {
        "eta": float(eta), "T": T, "K": K,
        "hedge_total": float(cum_h[-1]),
        "best_expert_total": float(best),
        "worst_expert_total": float(cum_e.max()),
        "regret_T": float(cum_h[-1] - best),
        "ub_sqrt": float(ub[-1]),
        "ub_ratio": float((cum_h[-1] - best) / ub[-1]),
        "random_loss": float(0.5 * T),
    }
    ts = np.arange(1, T + 1)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.6, 7.2), sharex=True,
                                 height_ratios=[1.6, 1])
    a1.plot(ts, cum_h, color="#c94f4f", lw=1.8, label="Hedge 加权损失（累计）")
    a1.plot(ts, cum_e[np.argmin(cum_e)], color="#2f6db3", lw=1.5,
            label=f"事后最优信号（{P_TRUE.max():.2f} 命中率）")
    a1.plot(ts, cum_e[np.argmax(cum_e)], color="#888888", lw=1.2, ls="--",
            label=f"事后最差信号（{P_TRUE.min():.2f} 命中率）")
    a1.set_ylabel("累计损失（错单数）")
    a1.legend(loc="upper left")
    a1.set_title(f"K=6 信号、T={T}：Hedge 总损失 {cum_h[-1]:.1f}，"
                 f"最优信号 {best:.0f}")
    a2.plot(ts, cum_h - best, color="#c94f4f", lw=1.8, label="regret（对事后最优）")
    a2.plot(ts, ub, "k--", lw=1.4, label=r"上界 $\sqrt{2T\ln K}$")
    a2.set_xlabel("交易日 t")
    a2.set_ylabel("regret")
    a2.legend(loc="upper left")
    _save(fig, "fig1_hedge_regret.png")
    return stat


def exp2_bound_audit(rng):
    """上界审计：R_T ≤ lnK/η + ηT/8（[0,1] 损失、η≤1/2 时成立）。"""
    etas = [0.02, 0.05, 0.10, 0.20]
    reps = 200
    rows = []
    for eta in etas:
        recs = []
        for _ in range(reps):
            Lmat = make_losses(rng, P_TRUE, T)
            losses, _ = hedge(Lmat, eta)
            recs.append(losses.sum() - Lmat.sum(axis=0).min())
        ubv = np.log(K) / eta + eta * T / 8.0
        rows.append({"eta": eta, "ub": float(ubv),
                     "mean_regret": float(np.mean(recs)),
                     "ratio_mean": float(np.mean(recs) / ubv),
                     "ratio_max": float(np.max(recs) / ubv),
                     "violations": int(sum(1 for r in recs if r > ubv))})
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    x = np.arange(len(etas))
    ax.bar(x - 0.18, [q["mean_regret"] for q in rows], 0.36, color="#c94f4f",
           label="实测平均 regret（200 种子）")
    ax.bar(x + 0.18, [q["ub"] for q in rows], 0.36, color="#2f6db3",
           label=r"解析上界 $\ln K/\eta+\eta T/8$")
    for i, q in enumerate(rows):
        ax.annotate(f"{q['ratio_mean']:.2f}×", (i - 0.18, q["mean_regret"]),
                    ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, [f"η={q['eta']:g}" for q in rows])
    ax.set_ylabel("regret（错单数）")
    ax.set_title("乘性权重保证的硬上界：200 个种子零违反")
    ax.legend()
    _save(fig, "fig2_bound_audit.png")
    return {"rows": rows, "total_violations": int(sum(q["violations"] for q in rows))}


# PART2_MARKER
