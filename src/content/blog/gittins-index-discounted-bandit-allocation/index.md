---
title: "四条策略线同时试盘，该给谁加仓：Gittins 指数的探索税账本"
description: "用退休期权动态规划算出 Beta(1,1) 后验下的 Gittins 指数表，再与 Thompson 采样、贪心、ε 贪心在同一批奖励随机数上对照。四臂场景折现后悔 2.2714（指数）、3.0605（Thompson）、2.0602（贪心）；折现率 0.8 升到 0.99 时初始指数从 0.6404 涨到 0.8709。指数并非全面冠军，两臂和大臂数档贪心都能反超。"
publishDate: '2026-12-10T06:10:00Z'
tags:
  - 量化
  - 交易
  - 强化学习
  - Python
language: zh
difficulty: advanced
---

## 一、问题不是选哪条线，而是为「还不知道」付多少钱

实盘里常有这样的场景：四条策略线各有一小段试盘记录，本周的资金应该压在哪一条上？直接用历史胜率最高的那条，容易把早期幸运的样本当成能力；平均分配资金，又等于永远不利用已经学到的东西。本站此前在 [多臂老虎机与资金分配](/blog/multi-armed-bandit-allocation/) 里用过简单的分配规则，也写过 [非平稳环境下 Thompson 采样的后验坍缩](/blog/thompson-sampling-nonstationary-posterior-collapse/)。这篇补的是另一种口径：如果明天还有钱、后天还有钱，且未来的钱要按折现率打折，那么「继续试一条线」这件事本身值多少钱。

Gittins 定理给出的答案很漂亮：相互独立、折扣相同的臂，各自算出一个只依赖自身后验的指数，每期选指数最大的那条即可，不需要联合状态。这个结论常被念成「指数策略最优」，但最优性有严格前提——无限期、几何折现、臂的收益分布固定、每次只拉一个臂。下面四个实验就专门检验这些前提被挪动后会怎样，数字全部来自同一份固定种子的计算。

## 二、指数怎么算：把「退休」当成一个可卖掉的期权

设某条线的伯努利成功概率未知，先验取 Beta(1,1)，观测到 $a$ 次成功、$b$ 次失败后验为 Beta(a,b)。引入一个常数费率 $\lambda$：如果此刻停止试盘，以后每期固定拿 $\lambda$；如果继续，则按后验均值预测下一期收益并更新后验。把折扣后的值函数写成 $W=(1-\gamma)V$，递推式是 $W(a,b)=\max\{\lambda,(1-\gamma)p+\gamma[pW(a+1,b)+(1-p)W(a,b+1)]\}$，其中 $p=a/(a+b)$。指数就是让「继续」与「退休」恰好相等的 $\lambda$：低于它继续更值，高于它退休更值。

![图1 Gittins 指数热力图与后验均值对照](/images/gittins-index-discounted-bandit-allocation/fig1_index_table.png)

数值上我没有套用近似公式，而是把 $\lambda$ 在 0 到 1 上扫 400 个格点：对每个格点从后验计数上限往回递推整张值函数表，记录每个状态「继续项减去 $\lambda$」由正转负的位置，再取相邻格点中点。上限设在 340，模拟 horizon 最长 240，因此搜索路径几乎不会碰到边界；真碰上时按后验均值处理，不再外推期权价值。网格宽度约 0.0025，远小于下文要报告的 0.01 量级差异。这里不存在拍脑袋的系数，整张表就是反复解同一个动态规划得到的。

在 $\gamma=0.95$、后验计数上限 340 的网格上，Beta(1,1) 即 a=b=1 的指数是 0.7607，而其后验均值只有 0.5；a=5,b=1 时指数 0.9085 对均值 0.8333，a=1,b=5 时指数 0.2870 对均值 0.1667。成功数从 1 增到 15、失败固定为 1 时指数单调上升，反过来固定成功为 1、失败从 1 增到 15 时单调下降，扫描中的反向违规次数是 0；指数低于后验均值的次数同样是 0。也就是说，指数不是「更乐观的均值」，而是给样本量少的臂额外付了一笔选择权溢价：a=10,b=1 的指数 0.9436 已经逼近 1，a=1,b=10 则压到 0.1466。

## 三、同随机数对照：指数赢 Thompson，却没赢贪心

第一组对照设四条线的真实成功率 0.08、0.22、0.38、0.55， horizon 为 200 期，折现率 0.95，重复 800 次。所有策略共用同一批奖励随机数与同一批臂顺序随机置换，平局时随机打破；后悔按 $\sum\gamma^t(p_{\max}-p_{a_t})$ 累积。这样比较的是策略本身，不是谁碰巧先拿到了好随机数。

![图2 四种分配策略的折现后悔与最优臂占比](/images/gittins-index-discounted-bandit-allocation/fig2_policy_comparison.png)

指数策略平均折现后悔 2.2714（标准差 1.1136），Thompson 采样 3.0605（0.8353），贪心 2.0602（1.4774），ε=0.1 贪心 2.3504（1.2985）。指数相对 Thompson 低 25.8%，但比贪心高 10.2%。最优臂拉取占比分别是 0.8251、0.7471、0.7697、0.7448：指数确实最少浪费试盘次数，可「少试」不等于「后悔最小」。贪心在这个设定下承担了更大的尾部波动（标准差 1.4774 是四种里最高），却靠迅速锁死 0.55 那条线拿到了最低均值。差距的来源不难追：最强臂与次强臂相差 0.17，一次成功就足以让后验均值拉开，继续给未试臂付选择权溢价反而是净支出；指数策略按定理照付，于是多交了一笔探索税。若把资金曲线换到更接近的臂上，这笔税会变成保险费。结论不能改成「指数全面最优」：它赢在稳定性与识别效率，不赢在这组参数下的均值后悔；同一批随机数下的相对排序才是可信的，单独跑某一种策略得到的漂亮数字没有比较价值。

## 四、折现率改的不是策略，而是问题本身

$\gamma$ 从 0.8 升到 0.99，有效视野 $1/(1-\gamma)$ 从 5 期拉长到 100 期。初始状态的指数从 0.6404、0.7030、0.7607 一路升到 0.8709：未来越值钱，未试过的臂越贵，越不肯早早锁死。

![图3 折现率对初始指数与折现后悔的影响](/images/gittins-index-discounted-bandit-allocation/fig3_discount_scan.png)

同一组四条线、每档 400 次重复下，指数策略的折现后悔是 0.8600、1.4357、2.2165、5.4403。这四个数字**不能横向比较大小**：每档的权重 $\gamma^t$ 不同，0.99 档把 200 期几乎全算进来，数字自然更大。可读的信息是相对变化：最优臂占比 0.7724、0.8051、0.8266、0.8184 并没有随 $\gamma$ 单调改善，说明更长视野只改变探索节奏，不保证识别更准。把折现率当超参数扫之前，先确认它对应的是你真实的资金期限，否则优化的是一个假问题。

## 五、臂数增加时，三个策略的距离被拉开

把臂数改为 2、5、10、20，真实成功率在 0.05 到 0.95 之间等距铺开，每档 400 次、240 期。这个设定把「最强的一条明显强」写进了数据生成过程，是对指数策略最不友好的一类场景。

![图4 臂数从 2 增到 20 时的后悔与识别率](/images/gittins-index-discounted-bandit-allocation/fig4_arm_count.png)

K=2 时指数 0.5751、Thompson 1.4599、贪心 0.5483，前两者几乎打平；K=5 时指数 2.1532 明显低于贪心 2.8275，Thompson 3.9507 垫底；K=10 时 3.2656 对 3.9141；到 K=20，指数 4.0466 又被贪心 4.1314 反超，差距很小但确实存在。最优臂拉取占比从 K=2 的 0.9973 掉到 K=20 的 0.3268（指数），贪心从 0.9974 掉到 0.2139，Thompson 从 0.9908 掉到 0.4334。Thompson 在臂多时识别占比最高却后悔最大，因为它把大量试盘撒在了中低档臂上；这与其渐近性质不冲突，有限期里抽样噪声就是成本。

## 六、每期同时给两条线加仓：最优性保证到此为止

真实组合往往不是每期只选一条。把 K=8、成功率 0.1 到 0.8，每期同时拨付两条线，分别取指数前二、Thompson 抽样前二、后验均值前二，400 次重复。

![图5 每期资助两条线时的后悔对比](/images/gittins-index-discounted-bandit-allocation/fig5_parallel_allocation.png)

指数前二的平均后悔 6.7638，Thompson 前二 8.5109，贪心前二 6.9941；前二臂命中率分别是 0.4249、0.4391、0.3673。指数在这里仍然占优，但定理里的「每次只拉一个臂」已经被破坏，结果只是这组参数下的实测，不再有最优性背书。若每期要拨十条线，或存在资金上限、行业暴露上限，正确的做法是把指数当作排序分数，再叠一层约束优化，并单独验证。

## 七、落地边界

第一，伯努利奖励假设很窄。日收益是连续、厚尾且波动聚集的，直接把「赚钱」编码成 1 会丢掉幅度信息；换成正态或重尾奖励时指数表要重算，本文数字不适用。第二，固定收益率的假设经不起策略衰减与 regime 切换，滚动窗口或加折忘记数能缓解，但会破坏定理前提，必须重新回测。第三，先验 Beta(1,1) 只代表「一无所知」；有历史研究底稿时换强先验会明显改变初始指数。第四，本文所有臂相互独立，而实盘策略线共用同一批行情，相关性会把「独立臂」的探索价值算高。第五，比较时务必共用随机数、随机化臂顺序与平局处理，否则一次稳定的排序偏差就能把结论方向倒过来。

如果一定要上实盘，建议把指数只当排序分，先把策略线的日收益换成同一口径的二元事件，再按周检查指数排名与后验均值的分歧；分歧最大的时候通常正是新线值得小仓位跟踪的时候，也最容易被误判成噪声。

复现脚本在下方，运行会重算全部五张图与 results.json，正文数字与该 JSON 同源。

```python
# -*- coding: utf-8 -*-
"""Deterministic data source for the Gittins-index bandit article.

Computes the Bernoulli Beta(1,1) Gittins table by a retirement-option
dynamic program, then compares index, Thompson, greedy and epsilon-greedy
allocation under common reward draws. Writes five figures and results.json.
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
                    "public", "images", "gittins-index-discounted-bandit-allocation")
os.makedirs(_OUT, exist_ok=True)

SEED = 20261210
MAXN = 340
GRID = 400
TABLE_CACHE = {}


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, name), dpi=150)
    plt.close(fig)


def _continuation(gamma, max_n, lam):
    """Scaled value W=(1-gamma)V and continuation term for a fixed retirement rate."""
    w = np.zeros((max_n + 1, max_n + 1))
    c = np.zeros_like(w)
    for n in range(max_n, -1, -1):
        a = np.arange(n + 1)
        b = n - a
        p = np.where(n > 0, a / max(n, 1), 0.5)
        if n == max_n:
            w[a, b] = p
            c[a, b] = p
        else:
            cont = (1.0 - gamma) * p + gamma * (p * w[a + 1, b] + (1.0 - p) * w[a, b + 1])
            c[a, b] = cont
            w[a, b] = np.maximum(lam, cont)
    return c


def gittins_table(gamma, max_n=MAXN, grid=GRID):
    """Index = lambda where continuation equals the retirement rate lambda."""
    lo = np.zeros((max_n + 1, max_n + 1))
    hi = np.ones_like(lo)
    for lam in np.linspace(0.0, 1.0, grid):
        c = _continuation(gamma, max_n, lam)
        up = c > lam
        lo = np.where(up & (lam > lo), lam, lo)
        hi = np.where((~up) & (lam < hi), lam, hi)
    return (lo + hi) / 2.0


def get_table(gamma):
    if gamma not in TABLE_CACHE:
        TABLE_CACHE[gamma] = gittins_table(gamma)
    return TABLE_CACHE[gamma]


def _index_of(tab, a, b, gamma):
    if a + b > MAXN:
        return a / (a + b)
    return float(tab[a, b])


def _run_bandit(policies, true_p, horizon, reps, gamma, seed, pulls_per_step=1):
    """Common rewards, common arm permutations, random tie-breaks across policies."""
    k = len(true_p)
    rng = np.random.default_rng(seed)
    u_all = rng.random((reps, horizon, k))
    perm_all = np.array([rng.permutation(k) for _ in range(reps)])
    thompson_rng = np.random.default_rng(seed + 101)
    tie_rng = np.random.default_rng(seed + 202)
    eps_rng = np.random.default_rng(seed + 303)
    tab = get_table(gamma)
    weights = gamma ** np.arange(horizon)
    out = {}
    for pol in policies:
        regret = np.empty(reps)
        share = np.empty(reps)
        for rep in range(reps):
            p = np.asarray(true_p)[perm_all[rep]]
            best = int(np.argmax(p))
            u = u_all[rep]
            a = np.ones(k, dtype=int)
            b = np.ones(k, dtype=int)
            rr = 0.0
            hits = 0
            for t in range(horizon):
                if pol == "gittins":
                    scores = np.array([_index_of(tab, a[i], b[i], gamma) for i in range(k)])
                elif pol == "thompson":
                    scores = thompson_rng.beta(a, b)
                else:
                    scores = a / (a + b)
                scores = scores + 1e-12 * tie_rng.random(k)
                if pol == "eps":
                    chosen = []
                    for j in range(pulls_per_step):
                        if eps_rng.random() < 0.10:
                            jj = int(eps_rng.integers(k))
                        else:
                            jj = int(np.argmax(scores))
                        while jj in chosen:
                            jj = (jj + 1) % k
                        chosen.append(jj)
                    chosen = np.array(chosen)
                else:
                    chosen = np.argsort(-scores, kind="stable")[:pulls_per_step]
                for arm in chosen:
                    reward = float(u[t, arm] < p[arm])
                    rr += weights[t] * (max(true_p) - p[arm])
                    if arm == best:
                        hits += 1
                    if reward > 0.5:
                        a[arm] += 1
                    else:
                        b[arm] += 1
            regret[rep] = rr
            share[rep] = hits / (horizon * pulls_per_step)
        out[pol] = {"regret": regret, "share": share}
    return out


def exp1_index_table():
    tab = get_table(0.95)
    states = [(1, 1), (2, 1), (5, 1), (1, 5), (10, 2), (20, 2)]
    vals = [_index_of(tab, a, b, 0.95) for a, b in states]
    aa = np.arange(1, 16)
    inc = [_index_of(tab, int(a), 1, 0.95) for a in aa]
    dec = [_index_of(tab, 1, int(b), 0.95) for b in aa]
    mean_line = [a / (a + 1) for a in aa]
    violations = sum(1 for i in range(len(aa) - 1) if inc[i + 1] < inc[i] - 1e-12)
    violations += sum(1 for i in range(len(aa) - 1) if dec[i + 1] > dec[i] + 1e-12)
    above = sum(1 for i in range(len(aa)) if inc[i] < mean_line[i] - 1e-12)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    grid = np.full((20, 20), np.nan)
    for a in range(1, 21):
        for b in range(1, 21):
            grid[a - 1, b - 1] = _index_of(tab, a, b, 0.95)
    im = axes[0].imshow(grid, origin="lower", cmap="viridis", vmin=0.3, vmax=1.0)
    axes[0].set_xlabel("posterior failures b")
    axes[0].set_ylabel("posterior successes a")
    axes[0].set_title("Gittins index, gamma=0.95")
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    axes[1].plot(aa, inc, "o-", label="index at (a,1)")
    axes[1].plot(aa, dec, "s-", label="index at (1,b)")
    axes[1].plot(aa, mean_line, "--", color="grey", label="posterior mean at (a,1)")
    axes[1].set_xlabel("posterior count")
    axes[1].set_ylabel("index / posterior mean")
    axes[1].set_title("Index beats the naive posterior mean")
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].grid(alpha=0.2)
    _save(fig, "fig1_index_table.png")
    return {
        "gamma": 0.95,
        "states": [list(s) for s in states],
        "index_values": vals,
        "posterior_means": [a / (a + b) for a, b in states],
        "index_at_1_1": vals[0],
        "monotonicity_violations": violations,
        "index_below_mean_violations": above,
        "index_at_a10_b1": inc[9],
        "index_at_a1_b10": dec[9],
    }


def exp2_policy_comparison():
    p = [0.08, 0.22, 0.38, 0.55]
    r = _run_bandit(["gittins", "thompson", "greedy", "eps"], p, 200, 800, 0.95, SEED + 1)
    names = ["gittins", "thompson", "greedy", "eps"]
    means = [float(np.mean(r[n]["regret"])) for n in names]
    sds = [float(np.std(r[n]["regret"], ddof=1)) for n in names]
    shares = [float(np.mean(r[n]["share"])) for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    x = np.arange(len(names))
    axes[0].bar(x, means, yerr=sds, capsize=4, color=["#2b6cb0", "#4c9f70", "#c05621", "#805ad5"])
    axes[0].set_xticks(x, ["Gittins", "Thompson", "greedy", "eps=0.1"])
    axes[0].set_ylabel("discounted regret")
    axes[0].set_title("Common reward draws, 800 runs, T=200")
    axes[0].grid(alpha=0.2, axis="y")
    axes[1].bar(x, shares, color=["#2b6cb0", "#4c9f70", "#c05621", "#805ad5"])
    axes[1].set_xticks(x, ["Gittins", "Thompson", "greedy", "eps=0.1"])
    axes[1].set_ylabel("share of pulls on best arm")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Exploration is paid for by regret")
    axes[1].grid(alpha=0.2, axis="y")
    _save(fig, "fig2_policy_comparison.png")
    return {
        "true_p": p,
        "horizon": 200,
        "reps": 800,
        "policies": names,
        "mean_discounted_regret": means,
        "sd_discounted_regret": sds,
        "best_arm_share": shares,
        "gittins_over_thompson": means[0] / means[1],
    }


def exp3_discount_scan():
    gammas = [0.8, 0.9, 0.95, 0.99]
    p = [0.08, 0.22, 0.38, 0.55]
    idx11 = []
    regrets = []
    shares = []
    for g in gammas:
        idx11.append(_index_of(get_table(g), 1, 1, g))
        r = _run_bandit(["gittins"], p, 200, 400, g, SEED + 2)
        regrets.append(float(np.mean(r["gittins"]["regret"])))
        shares.append(float(np.mean(r["gittins"]["share"])))
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    axes[0].plot(gammas, idx11, "o-", color="#2b6cb0")
    axes[0].set_xlabel("discount gamma")
    axes[0].set_ylabel("index at Beta(1,1)")
    axes[0].set_title("Longer horizon raises the option value")
    axes[0].grid(alpha=0.2)
    axes[1].plot(gammas, regrets, "s-", color="#c05621")
    axes[1].set_xlabel("discount gamma")
    axes[1].set_ylabel("discounted regret")
    axes[1].set_title("Same policy, different evaluation horizon")
    axes[1].grid(alpha=0.2)
    _save(fig, "fig3_discount_scan.png")
    return {
        "gammas": gammas,
        "index_at_1_1": idx11,
        "mean_discounted_regret": regrets,
        "best_arm_share": shares,
        "effective_horizons": [1.0 / (1.0 - g) for g in gammas],
    }


def exp4_arm_count_scan():
    counts = [2, 5, 10, 20]
    rows = []
    for k in counts:
        p = [0.05 + 0.90 * (k - 1 - i) / max(k - 1, 1) for i in range(k)]
        r = _run_bandit(["gittins", "thompson", "greedy"], p, 240, 400, 0.95, SEED + 3)
        rows.append({
            "k": k,
            "mean_discounted_regret": [float(np.mean(r[n]["regret"])) for n in ["gittins", "thompson", "greedy"]],
            "best_arm_share": [float(np.mean(r[n]["share"])) for n in ["gittins", "thompson", "greedy"]],
        })
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    xs = np.arange(len(counts))
    for j, (lab, col) in enumerate([("Gittins", "#2b6cb0"), ("Thompson", "#4c9f70"), ("greedy", "#c05621")]):
        axes[0].plot(xs, [row["mean_discounted_regret"][j] for row in rows], "o-", label=lab, color=col)
        axes[1].plot(xs, [row["best_arm_share"][j] for row in rows], "s-", label=lab, color=col)
    axes[0].set_xticks(xs, [str(c) for c in counts])
    axes[0].set_xlabel("number of arms")
    axes[0].set_ylabel("discounted regret")
    axes[0].set_title("More arms, more exploration cost")
    axes[1].set_xticks(xs, [str(c) for c in counts])
    axes[1].set_xlabel("number of arms")
    axes[1].set_ylabel("best-arm pull share")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Identification degrades with K")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=9)
    _save(fig, "fig4_arm_count.png")
    return {"by_k": rows}


def exp5_parallel_allocation():
    p = [0.10 + 0.10 * i for i in range(8)]
    r = _run_bandit(["gittins", "thompson", "greedy"], p, 200, 400, 0.95, SEED + 4, pulls_per_step=2)
    names = ["gittins", "thompson", "greedy"]
    means = [float(np.mean(r[n]["regret"])) for n in names]
    sds = [float(np.std(r[n]["regret"], ddof=1)) for n in names]
    shares = [float(np.mean(r[n]["share"])) for n in names]
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    x = np.arange(3)
    ax.bar(x, means, yerr=sds, capsize=4, color=["#2b6cb0", "#4c9f70", "#c05621"])
    ax.set_xticks(x, ["index top-2", "Thompson top-2", "greedy top-2"])
    ax.set_ylabel("discounted regret")
    ax.set_title("Two strategies funded per period, 400 runs")
    ax.grid(alpha=0.2, axis="y")
    _save(fig, "fig5_parallel_allocation.png")
    return {
        "true_p": p,
        "arms_funded_per_step": 2,
        "reps": 400,
        "policies": names,
        "mean_discounted_regret": means,
        "sd_discounted_regret": sds,
        "top_arm_share": shares,
    }


def main():
    results = {
        "index_table": exp1_index_table(),
        "policy_comparison": exp2_policy_comparison(),
        "discount_scan": exp3_discount_scan(),
        "arm_count_scan": exp4_arm_count_scan(),
        "parallel_allocation": exp5_parallel_allocation(),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```

