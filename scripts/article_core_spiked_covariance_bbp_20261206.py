# -*- coding: utf-8 -*-
"""尖峰协方差 BBP 相变：特征值出带不等于因子可识别，附对冲后果。
自包含：numpy/matplotlib 即可运行；固定随机流；输出 5 张真实图与 results.json。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np

SEED = 20261206
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "spiked-covariance-bbp-transition")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"


def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        v = float(v)
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def theory(c, theta):
    """Paul (2007) 极限：theta=sqrt(c) 处相变；theta 是总体特征值减去 1。"""
    edge = (1.0 + np.sqrt(c)) ** 2
    if theta <= np.sqrt(c):
        return edge, 0.0
    return (1.0 + theta) * (1.0 + c / theta), (1.0 - c / theta ** 2) / (1.0 + c / theta)


def scan(p, n, theta, reps, rng):
    """X = Z + sqrt(theta)*xi*u，总体协方差恰为 I_p + theta*u u^T，u=e_0。"""
    c = p / n
    lam_out, ov_out = [], []
    for _ in range(reps):
        z = rng.standard_normal((n, p))
        z[:, 0] += np.sqrt(theta) * rng.standard_normal(n)
        s = z.T @ z / n
        w, v = np.linalg.eigh(s)
        lam_out.append(float(w[-1]))
        ov_out.append(float(v[0, -1] ** 2))
    lam_out, ov_out = np.asarray(lam_out), np.asarray(ov_out)
    edge = (1.0 + np.sqrt(c)) ** 2
    return {
        "lambda_mean": float(lam_out.mean()), "lambda_sd": float(lam_out.std(ddof=1)),
        "overlap_mean": float(ov_out.mean()), "overlap_sd": float(ov_out.std(ddof=1)),
        "detect_rate": float(np.mean(lam_out > edge)),
    }


def main():
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED}

    # 实验一：固定 c=0.5，扫描尖峰强度，观察相变点 sqrt(c)=0.7071
    p1, n1, reps1 = 200, 400, 260
    c1 = p1 / n1
    thetas = [0.0, 0.30, 0.50, 0.65, 0.7071, 0.80, 1.00, 1.50, 2.50]
    rows = []
    for th in thetas:
        got = scan(p1, n1, th, reps1, rng)
        lam_th, ov_th = theory(c1, th)
        rows.append({"theta": th, **got, "lambda_theory": lam_th, "overlap_theory": ov_th})
    res["theta_scan"] = {"p": p1, "n": n1, "c": c1, "reps": reps1,
                         "critical": float(np.sqrt(c1)), "edge": float((1 + np.sqrt(c1)) ** 2),
                         "rows": rows}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    xs = [r["theta"] for r in rows]
    axes[0].errorbar(xs, [r["lambda_mean"] for r in rows], yerr=[r["lambda_sd"] for r in rows],
                     fmt="o", color=BLUE, ms=4, capsize=3, label="实测最大特征值")
    axes[0].plot(xs, [r["lambda_theory"] for r in rows], "s--", color=RED, ms=3, label="理论极限")
    axes[0].axhline(res["theta_scan"]["edge"], color="k", ls=":", lw=1, label="MP 上沿")
    axes[0].axvline(np.sqrt(c1), color=GREEN, ls="--", lw=1.3, label=r"$\theta=\sqrt{c}$")
    axes[0].set_xlabel(r"总体尖峰强度 $\theta$")
    axes[0].set_ylabel("样本最大特征值")
    axes[0].set_title("特征值：出带与理论拐点同步")
    axes[1].errorbar(xs, [r["overlap_mean"] for r in rows], yerr=[r["overlap_sd"] for r in rows],
                     fmt="o", color=BLUE, ms=4, capsize=3, label="实测特征向量重叠²")
    axes[1].plot(xs, [r["overlap_theory"] for r in rows], "s--", color=RED, ms=3, label="理论极限")
    axes[1].axvline(np.sqrt(c1), color=GREEN, ls="--", lw=1.3)
    axes[1].set_xlabel(r"总体尖峰强度 $\theta$")
    axes[1].set_ylabel("与真因子的重叠²")
    axes[1].set_title("特征向量：刚出带时几乎正交")
    for a in axes:
        a.legend(fontsize=8)
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_phase_transition.png"), dpi=140)
    plt.close(fig)

    # 实验二：固定 theta=1，扫描浓度比 c；阈值 sqrt(c)=1 处反转
    p2, reps2, theta2 = 200, 220, 1.0
    cs = [0.16, 0.25, 0.49, 1.00, 2.25, 4.00]
    rows2 = []
    for c in cs:
        got = scan(p2, int(round(p2 / c)), theta2, reps2, rng)
        lam_th, ov_th = theory(c, theta2)
        rows2.append({"c": c, "n": int(round(p2 / c)), **got,
                      "lambda_theory": lam_th, "overlap_theory": ov_th})
    res["c_scan"] = {"theta": theta2, "reps": reps2, "rows": rows2}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    csx = [r["c"] for r in rows2]
    axes[0].plot(csx, [r["overlap_mean"] for r in rows2], "o-", color=BLUE, label="实测重叠²")
    axes[0].plot(csx, [r["overlap_theory"] for r in rows2], "s--", color=RED, label="理论极限")
    axes[0].axvline(1.0, color=GREEN, ls="--", lw=1.3, label=r"$\sqrt{c}=\theta$")
    axes[0].set_xlabel(r"浓度比 $c=p/n$")
    axes[0].set_ylabel("与真因子的重叠²")
    axes[0].set_title("样本越多不是单调越好：越过 c=1 才识别")
    axes[1].plot(csx, [r["detect_rate"] for r in rows2], "o-", color=PURPLE,
                 label="实测出带比例")
    axes[1].axhline(0.5, color="k", ls=":", lw=1)
    axes[1].set_xlabel(r"浓度比 $c=p/n$")
    axes[1].set_ylabel("最大特征值超过 MP 上沿的比例")
    axes[1].set_title("出带判定在相变线两侧都接近随机猜测")
    for a in axes:
        a.legend(fontsize=9)
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_concentration_scan.png"), dpi=140)
    plt.close(fig)

    # 实验三：亚临界尖峰的伪信号——用 MP 上沿当阈值会怎样
    p3, n3, reps3 = 200, 400, 700
    c3 = p3 / n3
    theta3 = 0.5 * np.sqrt(c3)
    got3 = scan(p3, n3, theta3, reps3, rng)
    edge3 = (1 + np.sqrt(c3)) ** 2
    res["subcritical_trap"] = {"p": p3, "n": n3, "c": c3, "reps": reps3, "theta": float(theta3),
                               "true_max_eig": 1.0 + float(theta3), "mp_edge": float(edge3), **got3}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    names = ["真最大特征值", "MP 上沿", "实测平均"]
    vals = [1 + theta3, edge3, got3["lambda_mean"]]
    axes[0].bar(names, vals, color=[BLUE, RED, GREEN])
    axes[0].axhline(edge3, color="k", ls="--", lw=1)
    axes[0].set_ylabel("特征值")
    axes[0].set_title("亚临界：样本最大特征值贴着 MP 上沿")
    axes[1].bar(["超过上沿的比例", "重叠²"], [got3["detect_rate"], got3["overlap_mean"]],
                color=[PURPLE, ORANGE])
    axes[1].axhline(0.5, color="k", ls=":", lw=1)
    axes[1].set_title("拿上沿当阈值：伪信号与真因子都读不出来")
    for a in axes:
        a.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_subcritical_false_signal.png"), dpi=140)
    plt.close(fig)

    # 实验四：固定强度，增加样本量把不可见因子变成可见因子
    p4, reps4, theta4 = 200, 220, 0.80
    ns = [100, 150, 200, 320, 600, 1600]
    rows4 = []
    for n in ns:
        got = scan(p4, n, theta4, reps4, rng)
        lam_th, ov_th = theory(p4 / n, theta4)
        rows4.append({"n": n, "c": p4 / n, **got,
                      "lambda_theory": lam_th, "overlap_theory": ov_th})
    res["sample_size_rescue"] = {"p": p4, "theta": theta4, "threshold_c": theta4 ** 2,
                                 "reps": reps4, "rows": rows4}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    nxs = [r["n"] for r in rows4]
    axes[0].plot(nxs, [r["overlap_mean"] for r in rows4], "o-", color=BLUE, label="实测重叠²")
    axes[0].plot(nxs, [r["overlap_theory"] for r in rows4], "s--", color=RED, label="理论极限")
    axes[0].axvline(p4 / theta4 ** 2, color=GREEN, ls="--", lw=1.3, label=r"$n=p/\theta^2$")
    axes[0].set_xlabel("样本长度 n")
    axes[0].set_ylabel("与真因子的重叠²")
    axes[0].set_title("样本量越过 312 后因子突然可见")
    axes[1].plot(nxs, [r["detect_rate"] for r in rows4], "o-", color=PURPLE, label="实测出带比例")
    axes[1].set_xlabel("样本长度 n")
    axes[1].set_ylabel("出带比例")
    axes[1].set_title("出带比例并不等于重叠²")
    for a in axes:
        a.legend(fontsize=9)
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_sample_size.png"), dpi=140)
    plt.close(fig)

    # 实验五：方向估错的风险后果（对冲比例由独立验证样本给出，方向来自训练样本）
    p5, n_train, n_val, reps5 = 200, 600, 600, 160
    u = np.zeros(p5)
    u[0] = 1.0
    rows5 = []
    for theta5 in [0.4, 0.8, 1.2, 2.0]:
        sig = np.eye(p5) + theta5 * np.outer(u, u)
        red_oracle, red_est, red_random = [], [], []
        for _ in range(reps5):
            ztr = rng.standard_normal((n_train, p5))
            ztr[:, 0] += np.sqrt(theta5) * rng.standard_normal(n_train)
            w = np.linalg.eigh(ztr.T @ ztr / n_train)[1][:, -1]
            zva = rng.standard_normal((n_val, p5))
            zva[:, 0] += np.sqrt(theta5) * rng.standard_normal(n_val)
            sva = zva.T @ zva / n_val
            wr = rng.standard_normal(p5)
            wr /= np.linalg.norm(wr)
            for target, bucket in ((u, red_oracle), (w, red_est), (wr, red_random)):
                denom = float(target @ sva @ target)
                beta = float(target @ sva @ u) / denom
                residual = float(u @ sig @ u) - 2 * beta * float(u @ sig @ target) + beta ** 2 * denom
                bucket.append(1.0 - residual / float(u @ sig @ u))
        rows5.append({"theta": theta5, "c": p5 / n_train,
                      "critical": float(np.sqrt(p5 / n_train)),
                      "oracle_reduction": float(np.mean(red_oracle)),
                      "estimated_reduction": float(np.mean(red_est)),
                      "random_reduction": float(np.mean(red_random))})
    res["hedge_consequence"] = {"p": p5, "n_train": n_train, "n_val": n_val,
                                "reps": reps5, "rows": rows5}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    tx = [r["theta"] for r in rows5]
    axes[0].plot(tx, [r["oracle_reduction"] for r in rows5], "s--", color=RED, label="真方向（上限）")
    axes[0].plot(tx, [r["estimated_reduction"] for r in rows5], "o-", color=BLUE,
                 label="样本最大特征向量")
    axes[0].plot(tx, [r["random_reduction"] for r in rows5], "^-", color=ORANGE, label="随机方向")
    axes[0].axvline(np.sqrt(p5 / n_train), color=GREEN, ls="--", lw=1.3,
                    label=r"$\sqrt{c}=0.577$")
    axes[0].set_xlabel(r"总体尖峰强度 $\theta$")
    axes[0].set_ylabel("样本外风险下降比例")
    axes[0].set_title("方向估不出来，对冲就白做")
    axes[1].plot(tx, [r["estimated_reduction"] - r["random_reduction"] for r in rows5],
                 "o-", color=PURPLE)
    axes[1].axhline(0, color="k", ls=":", lw=1)
    axes[1].set_xlabel(r"总体尖峰强度 $\theta$")
    axes[1].set_ylabel("相对随机方向的超额下降")
    axes[1].set_title("低于阈值时超额收益接近零")
    axes[0].legend(fontsize=8)
    for a in axes:
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_hedge_consequence.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
