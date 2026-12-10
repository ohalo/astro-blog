---
title: "目标策略只被日志选中 3% 时，IPS 误差翻三倍：离线策略评估的重叠账本"
description: "三动作上下文老虎机、120000 个评估上下文与固定随机数：目标动作倾向从 0.30 掉到 0.03 时，IPS 均方根误差从 0.0075 涨到 0.0264，直接法 0.0042 到 0.0087；样本量加到 50000 也压不回 IPS 的方差；权重截到 5 时 IPS 偏 −0.2475，双重稳健几乎不动。重叠度和结果模型错设各算各的账。"
publishDate: '2026-12-10T06:20:00Z'
tags:
  - 量化
  - 交易
  - 因果推断
  - Python
language: zh
difficulty: advanced
---

## 一、你只有别人的日志，却想评估自己的策略

新策略上线前最省事的验证方式，是拿历史日志做离线评估：日志里记录了当时的上下文、实际动作用了什么、拿到的收益是多少，还记录了日志记录策略选择该动作的概率。问题是，新策略偏好的动作，旧策略可能很少做。本站此前写过 [重要性采样在尾部风险估计里的方差问题](/blog/importance-sampling-tail-var/)，也写过 [AIPW 与交叉拟合](/blog/aipw-doubly-robust-cross-fitting/)。这篇把两件事放进同一个可控实验里：倾向概率权重与结果模型各自出问题时，误差到底由谁负责。

设上下文服从二维标准正态，三个动作的条件均值为线性函数，第三个动作另加二次项 $0.60x_1x_2$，噪声标准差 0.50。目标策略取条件均值最大的动作；日志策略则把概率大头给「目标动作的下一个编号」，目标动作本身的倾向概率固定为 $\varepsilon/3$。这样 $\varepsilon$ 一个参数就能把重叠度从充足调到近乎断裂，而目标策略始终不变。真值不用样本估计：在 12 万个固定上下文上直接对条件均值取最大再平均，得到 $V(\pi_1)=0.29275$，所有估计量都跟它比。

## 二、比较的四个估计量，谁在借谁的力量

直接法先用日志拟合结果模型，再在评估上下文上按目标策略加权平均，完全不看倾向概率；重要性采样只认权重 $w=\pi_1(a|x)/\pi_0(a|x)$，无偏但方差随 $1/\pi_0$ 涨；自归一化重要性采样把权重除以权重和，压低方差却引入偏差；双重稳健是两者相加——直接法的价值估计加上重要性加权的结果残差，结果模型对或倾向模型对，只要有一个对就一致。

实现上，结果模型用带动作哑变量与动作交互项的线性最小二乘，完整版还包含 $x_1x_2$ 项；所有方法共用同一批上下文、同一批奖励噪声、同一批动作抽样随机数，重复 150 次。权重里没有任何人为裁剪，除非实验明确说明。共用随机数是这里最容易写错的一环：若在四种方法里各调一次随机数发生器，即使真值不变，误差曲线的微小高低也会混进抽样噪声，最后讨论的就不是方法而是运气。日志策略的动作抽样用累积概率一次性向量化，倾向概率取实际选中动作对应的那一列，不用名义上的平均值代替；最小倾向概率在 150 次重复里与设定值完全对齐，0.30、0.15、0.08、0.03 就是实测值。

![图1 目标动作倾向概率下降时的误差与偏差](/images/off-policy-evaluation-logged-strategy-overlap/fig1_overlap_scan.png)

目标动作倾向从 0.30、0.15、0.08 降到 0.03，日志中目标动作的实际占比同步是 0.3000、0.1499、0.0800、0.0298。IPS 的均方根误差从 0.0075 升到 0.0106、0.0147、0.0264，放大约 3.5 倍；直接法只从 0.0042 走到 0.0087；双重稳健 0.0046 到 0.0152，夹在两者中间；自归一化版本 0.0067 到 0.0226，始终比 IPS 低一点，但偏差从 0.0003 涨到 0.0018。偏差列在四档里都不大，说明这里真正的杀手是方差，不是系统性偏斜。把「IPS 无偏」写在报告里很容易，把它的标准差一起写出来才是评估。

## 三、多加日志能不能救？只能救一半

把目标倾向固定在 0.08，日志样本量从 500 加到 50000，每档 150 次。

![图2 样本量从 500 增到 50000 的误差曲线](/images/off-policy-evaluation-logged-strategy-overlap/fig2_sample_size.png)

IPS 的均方根误差是 0.0953、0.0435、0.0190、0.0099，直接法是 0.0398、0.0228、0.0085、0.0038，双重稳健是 0.0517、0.0297、0.0108、0.0051。样本量扩大一百倍，IPS 确实降下来了，却始终没有追上直接法：在 n=50000 时仍高出约 2.6 倍。原因是权重分布的重尾不会因为样本变多而消失——少数被日志选中目标动作的样本扛着大部分估计量，多出来的样本大多在贡献弱重叠动作。遇到重叠断裂时，采集更多同分布日志是低效解法，改日志策略或缩小目标策略的动作集合更直接。

## 四、裁剪权重：先砍掉偏差，还是先砍掉方差

在最极端的 0.03 档，把权重分别截到 5、20、100 以及不截。

![图3 重要性权重裁剪阈值与偏差方差](/images/off-policy-evaluation-logged-strategy-overlap/fig3_weight_clipping.png)

IPS 的偏差分别是 −0.2475、−0.0731、−0.0019、−0.0019，标准差随阈值放宽而上升；阈值 100 与不截已经几乎相同，因为这一档的最大权重约 100。双重稳健在同一组阈值下的偏差是 0.0000、−0.0001、−0.0002、−0.0002，均方根误差 0.0092、0.0140、0.0156、0.0156。这里的反直觉之处是：裁剪对 IPS 是把偏差换方差，对双重稳健则几乎只增加方差。原因很清楚——残差项在结果模型正确时均值接近零，权重再大也放大不了多少噪声。别把「所有 IPS 类方法都要裁剪」当成定律。

## 五、结果模型写错时，双重稳健还剩什么

把奖励里的二次项保留，但拟合时刻意漏掉它。

![图4 结果模型漏掉二次项后的偏差对比](/images/off-policy-evaluation-logged-strategy-overlap/fig4_outcome_misspecification.png)

模型正确时，直接法偏差 −0.0010、均方根误差 0.0073，双重稳健 −0.0008 与 0.0087；漏掉二次项后，直接法偏差 −0.2106、均方根误差 0.2107，几乎整个错在偏差上；双重稳健偏差只有 −0.0023、均方根误差 0.0144，重要性采样两项分别是 −0.0026 与 0.0148。这个结果支持「双重稳健」的名字，但要读对条件：它靠的是倾向模型仍正确、且错掉的结果项还能被残差里的加权均值补回来。若倾向概率本身估错、或重叠极低导致残差补不回来，这个保护会一起失效，不能当成免死金牌。

## 六、目标策略离日志越远，重叠统计越先报警

把目标策略从均匀分布逐步锐化，温度取 0、0.25、0.5、1.0，日志倾向固定为 0.08 档。

![图5 策略距离、重叠统计与估计误差](/images/off-policy-evaluation-logged-strategy-overlap/fig5_policy_distance.png)

重叠统计量 $\mathbb{E}_x[\sum_a\pi_1(a|x)^2/\pi_0(a|x)]$ 从 2.91、3.51、4.44 升到 6.16。它的倒数可以粗略读成有效样本比例：数值从约 2.9 掉到 6.2，相当于 20000 条日志的有效信息缩到七千条上下。IPS 的均方根误差从 0.0094 升到 0.0104、0.0121、0.0137，双重稳健从 0.0059 升到 0.0063、0.0071、0.0084，直接法在 0.0051 到 0.0063 之间几乎不动。注意各档的目标价值本身也在变（从 −0.0009 到 0.2928），所以这里比的是估计误差而不是估计值大小；若只看策略收益的绝对数字，会得出完全相反的直觉。这个统计量不依赖收益、只依赖两个策略，能在看结果之前就判断离线评估可不可信。落地时把它设为上线闸门：一旦新策略相对旧日志的重叠统计跳升，先去补日志或缩小策略变动幅度，再看估计出来的收益数字。

## 七、边界与复现

实验里的倾向概率是已知的。真实日志往往只知道一个估计的 propensity，估计误差会直接漏进 IPS 与双重稳健；另外上下文维度只有二维、结果模型形式明确，高维非线性下直接法本身的偏差会更难压。本文也没有模拟未观测混淆，这里评估的是给定上下文后的策略价值，不是因果效应。真要用于策略上线，至少补三样：按时间切分的留出日志、倾向概率的模型诊断、以及对估计值本身做自助置信区间。

还有一处容易误读：本文的日志策略故意把目标动作压到低概率，属于离线评估里最难的情形。若新旧策略本来就接近，直接法、IPS 与双重稳健的差距会缩小到抽样误差量级，此时花力气调权重裁剪不如把时间花在结果模型诊断上。真正的顺序应该是先测重叠、再挑估计量、最后才谈调参，反过来做通常会得到一个漂亮但不可信的回测收益。

复现脚本在下方，运行会重算五张图与 results.json，正文数字与 JSON 同源。

```python
# -*- coding: utf-8 -*-
"""Deterministic data source for the logged-policy evaluation article.

Simulates contextual bandit logs, computes IPS / SNIPS / direct method /
doubly robust estimates against exact context-integrated values, and writes
five figures plus results.json under public/images/off-policy-evaluation-logged-strategy-overlap.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "off-policy-evaluation-logged-strategy-overlap")
os.makedirs(_OUT, exist_ok=True)

SEED = 20261210
K = 3
THETA = np.array([[0.35, -0.15], [0.05, 0.25], [-0.25, 0.40]])
Q = 0.60
NOISE = 0.50
N_EVAL = 120000
EVAL_X = np.random.default_rng(SEED + 900).normal(size=(N_EVAL, 2))


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, name), dpi=150)
    plt.close(fig)


def _mu(x, quad=True):
    m = x @ THETA.T
    if quad:
        m[:, 2] += Q * x[:, 0] * x[:, 1]
    return m


def _design(x, actions, correct=True):
    n = len(x)
    p = 10 if correct else 9
    f = np.zeros((n, p))
    f[:, 0] = 1.0
    f[:, 1:3] = x
    for j in range(1, K):
        col = 3 + 3 * (j - 1)
        mask = actions == j
        f[mask, col] = 1.0
        f[mask, col + 1] = x[mask, 0]
        f[mask, col + 2] = x[mask, 1]
    if correct:
        f[actions == 2, 9] = x[actions == 2, 0] * x[actions == 2, 1]
    return f


def _eval_design(x, correct=True):
    out = []
    p = 10 if correct else 9
    for j in range(K):
        f = np.zeros((len(x), p))
        f[:, 0] = 1.0
        f[:, 1:3] = x
        if j > 0:
            col = 3 + 3 * (j - 1)
            f[:, col] = 1.0
            f[:, col + 1] = x[:, 0]
            f[:, col + 2] = x[:, 1]
        if correct and j == 2:
            f[:, 9] = x[:, 0] * x[:, 1]
        out.append(f)
    return out


def _fit(f, r):
    return np.linalg.solve(f.T @ f + 1e-6 * np.eye(f.shape[1]), f.T @ r)


def _target_probs(x, temp):
    if temp == 0.0:
        return np.full((len(x), K), 1.0 / K)
    m = _mu(x)
    z = temp * (m - m.max(axis=1, keepdims=True)) / 0.35
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _one_rep(n, eps, seed, temp=1.0, correct=True, clip=None, quad=True):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    mu = _mu(x, quad=quad)
    pi1 = _target_probs(x, temp)
    target = np.argmax(pi1, axis=1)
    base = (target + 1) % K
    pi0 = np.full((n, K), eps / 3.0)
    pi0[np.arange(n), base] = 1.0 - 2.0 * eps / 3.0
    u = rng.random(n)
    cum = np.cumsum(pi0, axis=1)
    action = (u[:, None] > cum).sum(axis=1)
    action = np.minimum(action, K - 1)
    p_log = pi0[np.arange(n), action]
    reward = mu[np.arange(n), action] + NOISE * rng.normal(size=n)

    f_log = _design(x, action, correct=correct)
    beta = _fit(f_log, reward)
    muhat_log = f_log @ beta
    f_eval = _eval_design(EVAL_X, correct=correct)
    muhat_eval = np.array([f @ beta for f in f_eval])
    w = pi1[np.arange(n), action] / p_log
    w_clip = np.minimum(w, clip) if clip is not None else w
    ratio_sum = w.sum()

    pi1_eval = _target_probs(EVAL_X, temp)
    mu_eval = _mu(EVAL_X, quad=quad)
    v_true = float(np.mean(np.sum(pi1_eval * mu_eval, axis=1)))
    dm = float(np.mean(np.sum(pi1_eval * muhat_eval.T, axis=1)))
    ips = float(np.mean(w * reward))
    snips = float(np.sum(w * reward) / ratio_sum) if ratio_sum > 0 else float("nan")
    dr = dm + float(np.mean(w * (reward - muhat_log)))
    ips_c = float(np.mean(w_clip * reward))
    dr_c = dm + float(np.mean(w_clip * (reward - muhat_log)))
    overlap = float(np.mean(np.sum(pi1 ** 2 / pi0, axis=1)))
    return {
        "v_true": v_true, "dm": dm, "ips": ips, "snips": snips, "dr": dr,
        "ips_clip": ips_c, "dr_clip": dr_c, "overlap": overlap,
        "min_prop": float(np.min(pi0[np.arange(n), target])),
        "target_share": float(np.mean(action == target)),
    }


def _summarize(rows, keys, true_key="v_true"):
    true_vals = np.array([row[true_key] for row in rows])
    out = {}
    for key in keys:
        vals = np.array([row[key] for row in rows])
        bias = float(np.mean(vals - true_vals))
        sd = float(np.std(vals - true_vals, ddof=1))
        out[key] = {"bias": bias, "sd": sd, "rmse": float(np.sqrt(bias ** 2 + sd ** 2))}
    return {"v_true": float(np.mean(true_vals)), "by_method": out}


def exp1_overlap_scan():
    eps_list = [0.90, 0.45, 0.24, 0.09]
    reps = 150
    keys = ["dm", "ips", "snips", "dr"]
    summaries = []
    for eps in eps_list:
        rows = [_one_rep(20000, eps, SEED + 1000 + rep) for rep in range(reps)]
        s = _summarize(rows, keys)
        s["eps"] = eps
        s["nominal_min_propensity"] = eps / 3.0
        s["observed_min_propensity"] = float(np.mean([r["min_prop"] for r in rows]))
        s["target_action_share"] = float(np.mean([r["target_share"] for r in rows]))
        summaries.append(s)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    xs = [s["nominal_min_propensity"] for s in summaries]
    for key, lab, col in [("dm", "DM", "#2b6cb0"), ("ips", "IPS", "#c05621"),
                          ("snips", "SNIPS", "#4c9f70"), ("dr", "DR", "#805ad5")]:
        axes[0].plot(xs, [s["by_method"][key]["rmse"] for s in summaries], "o-", label=lab, color=col)
        axes[1].plot(xs, [s["by_method"][key]["bias"] for s in summaries], "s-", label=lab, color=col)
    axes[0].set_xlabel("propensity of the target action")
    axes[0].set_ylabel("RMSE for V(pi1)")
    axes[0].set_title("Overlap collapse inflates IPS")
    axes[1].set_xlabel("propensity of the target action")
    axes[1].set_ylabel("bias")
    axes[1].set_title("SNIPS trades bias for variance")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=9)
    _save(fig, "fig1_overlap_scan.png")
    return {"reps": reps, "n_log": 20000, "by_propensity": summaries}


def exp2_sample_size():
    sizes = [500, 2000, 10000, 50000]
    reps = 150
    keys = ["dm", "ips", "snips", "dr"]
    summaries = []
    for n in sizes:
        rows = [_one_rep(n, 0.24, SEED + 2000 + rep) for rep in range(reps)]
        s = _summarize(rows, keys)
        s["n_log"] = n
        summaries.append(s)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    for key, lab, col in [("ips", "IPS", "#c05621"), ("snips", "SNIPS", "#4c9f70"),
                          ("dr", "DR", "#805ad5"), ("dm", "DM", "#2b6cb0")]:
        axes[0].plot(sizes, [s["by_method"][key]["rmse"] for s in summaries], "o-", label=lab, color=col)
        axes[1].plot(sizes, [s["by_method"][key]["sd"] for s in summaries], "s-", label=lab, color=col)
    axes[0].set_xscale("log")
    axes[1].set_xscale("log")
    axes[0].set_xlabel("logged sample size n")
    axes[0].set_ylabel("RMSE")
    axes[0].set_title("More logs do not fix weak overlap")
    axes[1].set_xlabel("logged sample size n")
    axes[1].set_ylabel("sampling standard deviation")
    axes[1].set_title("Where the error comes from")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=9)
    _save(fig, "fig2_sample_size.png")
    return {"eps": 0.24, "reps": reps, "by_n": summaries}


def exp3_clipping():
    caps = [5.0, 20.0, 100.0, float("inf")]
    reps = 150
    summaries = []
    for cap in caps:
        rows = [_one_rep(20000, 0.09, SEED + 3000 + rep, clip=None if np.isinf(cap) else cap)
                for rep in range(reps)]
        s = _summarize(rows, ["ips_clip", "dr_clip"])
        s["cap"] = None if np.isinf(cap) else cap
        summaries.append(s)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    labx = ["5", "20", "100", "none"]
    for key, lab, col in [("ips_clip", "clipped IPS", "#c05621"), ("dr_clip", "clipped DR", "#805ad5")]:
        axes[0].plot(labx, [s["by_method"][key]["bias"] for s in summaries], "o-", label=lab, color=col)
        axes[1].plot(labx, [s["by_method"][key]["sd"] for s in summaries], "s-", label=lab, color=col)
    axes[0].set_xlabel("importance-weight cap")
    axes[0].set_ylabel("bias")
    axes[1].set_xlabel("importance-weight cap")
    axes[1].set_ylabel("sampling standard deviation")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=9)
    _save(fig, "fig3_weight_clipping.png")
    return {"eps": 0.09, "n_log": 20000, "reps": reps, "by_cap": summaries}


def exp4_outcome_misspecification():
    reps = 150
    summaries = []
    for correct in (True, False):
        rows = [_one_rep(20000, 0.24, SEED + 4000 + rep, correct=correct) for rep in range(reps)]
        s = _summarize(rows, ["dm", "ips", "dr"])
        s["outcome_model"] = "with quadratic term" if correct else "without quadratic term"
        summaries.append(s)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    x = np.arange(2)
    for key, lab, col in [("dm", "DM", "#2b6cb0"), ("ips", "IPS", "#c05621"), ("dr", "DR", "#805ad5")]:
        axes[0].plot(x, [s["by_method"][key]["bias"] for s in summaries], "o-", label=lab, color=col)
        axes[1].plot(x, [s["by_method"][key]["rmse"] for s in summaries], "s-", label=lab, color=col)
    axes[0].set_xticks(x, ["correct", "missing x0*x1"])
    axes[1].set_xticks(x, ["correct", "missing x0*x1"])
    axes[0].set_ylabel("bias")
    axes[1].set_ylabel("RMSE")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=9)
    _save(fig, "fig4_outcome_misspecification.png")
    return {"eps": 0.24, "n_log": 20000, "reps": reps, "by_model": summaries}


def exp5_policy_distance():
    temps = [0.0, 0.25, 0.5, 1.0]
    reps = 120
    summaries = []
    for temp in temps:
        rows = [_one_rep(20000, 0.24, SEED + 5000 + rep, temp=temp) for rep in range(reps)]
        s = _summarize(rows, ["dm", "ips", "dr"])
        s["target_temperature"] = temp
        s["overlap_statistic"] = float(np.mean([r["overlap"] for r in rows]))
        summaries.append(s)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    xs = [s["overlap_statistic"] for s in summaries]
    for key, lab, col in [("dm", "DM", "#2b6cb0"), ("ips", "IPS", "#c05621"), ("dr", "DR", "#805ad5")]:
        axes[0].plot(xs, [s["by_method"][key]["rmse"] for s in summaries], "o-", label=lab, color=col)
        axes[1].plot(xs, [s["by_method"][key]["bias"] for s in summaries], "s-", label=lab, color=col)
    axes[0].set_xlabel("overlap statistic E[sum pi1^2/pi0]")
    axes[0].set_ylabel("RMSE")
    axes[1].set_xlabel("overlap statistic E[sum pi1^2/pi0]")
    axes[1].set_ylabel("bias")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=9)
    _save(fig, "fig5_policy_distance.png")
    return {"eps": 0.24, "n_log": 20000, "reps": reps, "by_temperature": summaries}


def main():
    results = {
        "overlap_scan": exp1_overlap_scan(),
        "sample_size": exp2_sample_size(),
        "weight_clipping": exp3_clipping(),
        "outcome_misspecification": exp4_outcome_misspecification(),
        "policy_distance": exp5_policy_distance(),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```

