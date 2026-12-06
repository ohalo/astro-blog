---
title: "尖峰没过 √c 时最大特征值出带也读不出因子：对冲只降 5.7% 风险，过阈值后同一样本降 76.6%"
description: "p=200、n=400 的已知真值实验：总体协方差 I+θuuᵀ 中 θ 只差 0.1 就能让特征向量重叠从 0.087 跳到 0.168。θ=0.8 时样本最大特征值刚出 Marchenko-Pastur 上沿，出带比例只有 52.3%，真因子重叠才 0.168；θ=1.0 时重叠 0.3225 对理论 0.3333。亚临界 θ=0.354 的真最大特征值只有 1.354，却被样本噪声顶到 2.869，按上沿判断有 18.6% 的伪信号。把估出的方向拿去做对冲，θ=0.4 只降 5.7% 风险、几乎等同随机方向，θ=1.2 降 76.6%。附完整可运行代码与五张真实计算图。"
publishDate: '2026-12-06T01:10:00Z'
tags:
  - 量化
  - 随机矩阵
  - 协方差估计
  - 因子模型
  - Python
language: zh
difficulty: advanced
image: "/images/spiked-covariance-bbp-transition/fig01_phase_transition.png"
---

## 一、结论先行：特征值出带，不等于你找到了因子

高维协方差里有一个广泛流传的经验法则：样本协方差的最大特征值只要超过 Marchenko-Pastur 噪声上沿 $(1+\sqrt{c})^2$，就认定存在一个真公共因子。本文用 $p=200$、$n=400$、真值完全已知的实验说明，这条法则只能回答「有没有东西」，回答不了「估出来的方向能不能用」。

在浓度比 $c=p/n=0.5$ 时，理论临界尖峰强度是 $\sqrt{c}=0.7071$。$\theta=0.8$ 已经越过临界：样本最大特征值平均 2.9272，确实超过 2.9142 的噪声上沿，但 260 次重复里只有 52.3% 真正出带，样本特征向量与真因子的重叠平方只有 0.1677。再往前走一小步到 $\theta=1.0$，重叠平方跳到 0.3225，与 Paul（2007）的极限值 0.3333 吻合；出带比例升到 85%。**特征值出带是 necessary condition，不是充分条件；刚出带时的特征向量几乎是噪声。**

![尖峰强度扫描：特征值与特征向量的相变不同步](/images/spiked-covariance-bbp-transition/fig01_phase_transition.png)

这和[随机矩阵去噪那篇](/blog/random-matrix-covariance-denoising/)是互补关系：那篇关心怎样把噪声特征值抹平，让组合协方差更好用；本篇关心更前面一步——你凭什么相信那个最大的特征方向就是真实因子，以及认错方向要付多少风险。

## 二、尖峰模型与两条极限曲线

设收益矩阵 $Z$ 是 $n\times p$ 的标准正态噪声，取一个单位向量 $u=e_1$，构造

$$

X = Z + \sqrt{\theta}\,\xi u^\top,\qquad \xi\sim N(0,I_n),

$$

于是总体协方差恰为 $\Sigma=I_p+\theta uu^\top$，最大特征值 $1+\theta$，其余 $p-1$ 个都是 1。这里 $\theta$ 是总体特征值减去 1 的超出量，不是特征值本身。样本协方差 $S=X^\top X/n$ 的最大特征值 $\lambda_{\max}$ 与真方向的重叠平方 $|\langle \hat u,u\rangle|^2$ 由 BBP 相变给出：

$$

\lambda_{\max}\to\begin{cases}(1+\sqrt c)^2,&\theta\le\sqrt c\\(1+\theta)(1+c/\theta),&\theta>\sqrt c\end{cases}

$$

$$

|\langle \hat u,u\rangle|^2\to\begin{cases}0,&\theta\le\sqrt c\\\dfrac{1-c/\theta^2}{1+c/\theta},&\theta>\sqrt c\end{cases}

$$

两式的临界点完全相同，但收敛速度完全不同。$\theta$ 刚过 $\sqrt c$ 时，特征值只比噪声上沿高一点点，重叠平方却从 0 慢慢起步：在 $\theta=0.8$、$c=0.5$ 时理论重叠只有 0.1346，有限样本的实测均值是 0.1677，标准差高达 0.1283。也就是说，即便信号在统计上「被检出」，你从主成分里读出来的那个因子负荷仍有大半是噪声。

反过来，$\theta=1.5$ 时实测特征值 3.3557 对理论 3.3333，重叠 0.5867 对理论 0.5833；$\theta=2.5$ 时重叠 0.7635 对理论 0.7667。理论曲线在中远区吻合得很好，危险区恰恰在门槛附近——这正是实务里最常遇到的弱因子区。

## 三、把阈值固定住，浓度比本身就能让因子消失

固定 $\theta=1.0$，只改变样本长度。$\sqrt{c}$ 随 $c$ 增大而增大，当 $c>1$ 时同一个真因子就掉到临界线以下。实测重叠平方从 $c=0.16$ 时的 0.7214 降到 $c=0.49$ 时的 0.3225，到 $c=1.0$ 只剩 0.1237（理论极限已经归零），$c=4.0$ 时是 0.0291。

![浓度比扫描：同一强度的因子在短样本里不可识别](/images/spiked-covariance-bbp-transition/fig02_concentration_scan.png)

最需要警惕的是出带比例这一列：$c=1.0$ 时是 0.500，$c=2.25$ 和 $c=4.0$ 时仍有 0.2545、0.2227。也就是说，用「最大特征值超过上沿」做信号判定，在一个理论重叠为零的区间里仍然会给出约两成的阳性读数。有限样本的 Tracy-Widom 波动会自然跨过阈值，这不是方法实现有 bug，而是把连续波动当成二元判定必然付出的代价。

亚临界实验把这点做得更干净：$\theta=0.3536$ 时真实最大特征值只有 1.3536，比噪声上沿 2.9142 低得多，但 700 次重复里样本最大特征值平均 2.8691，仍有 18.6% 的次数越过上沿；重叠平方只有 0.0207，接近 $1/p=0.005$ 的随机基线。**这 18.6% 全部是噪声顶出来的伪信号。**

![亚临界尖峰：真特征值很低，样本最大特征值却贴着噪声上沿](/images/spiked-covariance-bbp-transition/fig03_subcritical_false_signal.png)

## 四、样本量不是线性补药，而是开关

固定 $\theta=0.8$，把 $n$ 从 100 加到 1600，$p$ 始终是 200。相变条件 $\theta>\sqrt{p/n}$ 等价于 $n>p/\theta^2=312.5$，所以 312 附近应该出现一次跳变。实测：

- $n=200$（$c=1.0$）：重叠平方 0.0617，出带比例 26.8%，理论重叠为 0；
- $n=320$（$c=0.625$）：重叠 0.1242，出带比例 39.1%，理论刚开始脱离 0；
- $n=600$（$c=0.333$）：重叠 0.3114，出带比例 79.1%，理论 0.3382；
- $n=1600$（$c=0.125$）：重叠 0.6921，出带比例 100%，理论 0.6959。

![样本长度扫描：越过 312 之后因子突然可见](/images/spiked-covariance-bbp-transition/fig04_sample_size.png)

从 200 到 320 只多了 60% 的数据，重叠翻了一倍，但离可用还很远；真正接近理论值要到 600 以上。这解释了为什么同一个因子在短窗口回测里「消失」、拉长窗口又「回来」，未必是因子衰减，可能只是样本量没有跨过该强度对应的可识别门槛。反过来，如果 $\theta$ 本身很弱，$p/\theta^2$ 会大到不现实——这时该做的是降维或加约束，而不是继续攒数据。

## 五、认错方向的风险后果：对冲白做

方向估错不是学术细节。构造一个风险几乎全部来自 $u$ 方向的组合：目标就是 $u$ 本身，真实方差 $1+\theta$；用一个方向 $w$ 作为对冲工具，对冲比例 $\beta$ 由独立验证样本协方差给出，$\beta=\hat u^\top\hat\Sigma_{\mathrm{val}}w/(w^\top\hat\Sigma_{\mathrm{val}}w)$，样本外残差风险下降比例是 $1-\mathrm{Var}(u-\beta w)/\mathrm{Var}(u)$。训练样本估 $w$，验证样本估 $\beta$，不存在同一批数据既选方向又调比例的前视偏差。

在 $p=200$、训练与验证各 600 天、160 次重复下，真方向的对冲上限接近 100%——这是 $w=u$ 时二次方程的代数结果，不是方法本事。样本最大特征向量交出的成绩是：$\theta=0.4$ 只降 5.7%，随机方向降 0.3%；$\theta=0.8$ 降 45.3%；$\theta=1.2$ 降 76.6%，随机方向 1.0%；$\theta=2.0$ 降 91.6%。临界值是 $\sqrt{c}=0.5774$，所以 $\theta=0.4$ 落在不可识别区，$\theta=0.8$ 以上落在可识别区。

![方向估计误差直接吃掉对冲收益](/images/spiked-covariance-bbp-transition/fig05_hedge_consequence.png)

注意 $\theta=0.4$ 时 5.7% 对 0.3% 的差距虽然小，却不是零：有限样本下主成分仍残留一点与真方向的相关，只是远不足以支撑一个可用的对冲。把 5.7% 当成「弱信号也有效」，是对有限样本噪声的过度解读。

## 六、落地边界与检查清单

本文只处理一个尖峰、噪声同方差、观测独立的高斯设定。真实收益里有行业块结构、时变波动和厚尾，多尖峰还会互相污染；此时经验阈值要换成针对具体 $p/n$ 与噪声谱的置换检验或 Tracy-Widom 标定，不能直接套 $(1+\sqrt c)^2$。另外，$\theta$ 是总体特征值超出 1 的量，实务中未知，所有结论只能以「样本内估计勉强出带」的形式给出，不能反推真实强度。

上线前建议按这个顺序自查：先报 $c=p/n$ 与对应的 $\sqrt c$，而不是只报样本量；同时报最大特征值和它在独立验证样本上与策略方向的重叠，只报前者会掉进亚临界伪信号；如果用的是主成分方向，先做一次合成尖峰的注入测试，看该强度下方向估计能到什么水平；最后把对冲或配置收益与随机方向对照，本文的低强度组说明「略好于随机」离「可用」还差得远。

```python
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
```

