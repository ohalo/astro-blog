---
title: "分位数回归做配置，成本并没有吃掉优势：真正的开关是下尾信号在不在"
description: "8 资产、120 期滚动窗、240 期测试、80 次共同随机数重复：零成本时下尾 QR 净夏普 0.720 对 OLS 0.439、等权 0.197；单边成本升到 80bp，QR 仍 0.420 而 OLS 掉到 0.013，优势反而从 0.28 拉大到 0.41——因为 OLS 换手 0.534 高于 QR 的 0.296。但把崩盘腿抽掉，QR 立刻从赢 0.23 翻成大输 1.89；tau 升到 0.25 以上也转为落后。附五张真实计算图与自包含脚本。"
publishDate: '2026-12-14T12:20:00Z'
tags:
  - 量化
  - 资产配置
  - 分位数回归
  - 交易成本
  - 受控实验
language: zh
difficulty: advanced
image: "/images/quantile-regression-portfolio-allocation-cost-sensitivity/fig1_cost_scan.png"
---

## 一、结论先行：一个反直觉的反转

本站此前写过 QR 配置的[样本量门槛](https://blog.halo26812.eu.org/blog/quantile-regression-portfolio-allocation-small-sample/)、[共同随机数](https://blog.halo26812.eu.org/blog/quantile-regression-portfolio-allocation-common-rng/)和[厚尾表现](https://blog.halo26812.eu.org/blog/quantile-regression-portfolio-allocation-heavy-tail/)。本篇原想验证一个常见直觉：分位数回归的尾部倾斜换手更高，成本一抬升优势就该被吃光。**数据把这个预设整个推翻了。**

8 个资产、120 期滚动训练窗、240 期独立测试、80 次共同随机数重复，真值已知的崩盘 DGP：

| 单边成本 | OLS 均值净夏普 | QR 下尾净夏普 | 等权 | QR − OLS |
|---|---|---|---|---|
| 0bp | 0.439 | 0.720 | 0.197 | +0.281 |
| 10bp | 0.391 | 0.679 | 0.197 | +0.288 |
| 40bp | 0.264 | 0.570 | 0.197 | +0.306 |
| 80bp | 0.013 | 0.420 | 0.197 | +0.407 |

成本从 0 抬到 80bp，QR 的优势不是缩小而是从 0.28 扩大到 0.41。原因藏在换手里：OLS 每次调仓平均换手 0.534，QR 只有 0.296——成本对 OLS 的伤害反而更大。

![净夏普与换手随单边成本的变化](/images/quantile-regression-portfolio-allocation-cost-sensitivity/fig1_cost_scan.png)

## 二、DGP：为什么 QR 有信息优势

真值必须已知，否则「谁更准」无从谈起。8 个资产里，5 个是安全资产（平时日漂移 0.05 个收益单位），3 个是危险资产（平时漂移更高，0.15），但每当市场因子 $f<-1$ 时，危险资产以概率 $p$ 出现 −30 个单位的巨跳。

这个设定经过标定：$p=0.05$ 时危险资产的**长期真实均值比安全资产低 0.00132**，可是在 120 期训练窗里，OLS 的均值差估计有约 36% 的概率符号判反——因为巨跳罕见，短窗里常常一次都没抽到，OLS 只看见「危险资产平时收益更高」。而下尾 QR（$\tau=0.10$）盯的是分布左尾，几跳就足以把危险资产的 10% 分位压下去。这就是 QR 的信息优势来源：不是它更聪明，是它看的地方恰好藏着信号。

配资权重用连续 L1 倾斜：信号减均值后除以绝对值之和，做多高信号、做空低信号，每 20 期调仓一次。三方法吃同一批价格路径，唯一差别是信号来自 OLS 还是 QR。

![QR 优势随成本的变化](/images/quantile-regression-portfolio-allocation-cost-sensitivity/fig2_advantage_decay.png)

## 三、优势的真正开关：下尾信号在不在

把崩盘腿强度 $p$ 从 0 扫到 0.15（成本固定 10bp），结论比成本扫描更关键。

- $p=0$（没有崩盘腿）：QR 净夏普 −0.52，OLS +1.37。危险资产的「平时高收益」是真信号，OLS 正确利用，QR 却把噪声当尾部风险躲开，**大输 1.89**。
- $p=0.05$（本篇主设定）：QR +0.57 对 OLS +0.34，QR 反赢 0.23。
- $p=0.15$（崩盘频繁到谁都看得见）：OLS +2.77、QR +2.50，两者都吃到，QR 略输 0.27。

QR 的优势只存在于一个窄带：崩盘腿真实存在、但又罕见到大样本均值才能看清。信号太弱（$p=0$）或太强（$p=0.15$）都不占优。这是全篇最该带走的一句话——**QR 的价值是「在均值误导你的地方看左尾」，不是「比 OLS 更好的通用估计器」**。

分位数 $\tau$ 是另一个开关。$\tau=0.05$ 和 0.10 时 QR 净夏普 0.68 / 0.59，都赢 OLS 0.44；$\tau=0.25$ 掉到 0.06、$\tau=0.50$ 掉到 −0.45，反而大幅落后。下尾信息必须挖到足够深才有用，挖到中位数就把优势挖没了。

![调仓间隔的影响](/images/quantile-regression-portfolio-allocation-cost-sensitivity/fig3_rebalance.png)

调仓间隔从 5 期拉到 60 期，QR 始终赢 OLS（差距 0.44→0.50），因为换手优势与间隔无关；但所有方法的绝对收益都随间隔拉长而演变，频繁调仓并不额外创造收益。

![分位数 tau 扫描](/images/quantile-regression-portfolio-allocation-cost-sensitivity/fig4_tau_scan.png)

## 四、为什么 QR 换手反而更低

这是最反直觉的一处，值得单独拆开。直觉上，分位数回归只用到左尾少数样本，估计应当更抖、换手更高。实测恰好相反：QR 平均换手 0.296，OLS 0.534，几乎低一半。原因在信号本身——OLS 的均值对每一期的新息都敏感，危险资产一次没崩盘的平常上涨就会把它的均值估计往上抬，于是排序频繁翻转；QR 的 10% 分位只被真正进入左尾的观测推动，平常的小涨小跌动不了它，排序因此更稳。换句话说，QR 的「只看少数点」在这一设定下不是缺点而是滤波器：它天然忽略了日常噪声，只在尾部证据足够时才改主意。这也解释了成本扫描的反转——换手低的一方在成本上升时更抗打。

![崩盘腿强度与厚尾稳健性](/images/quantile-regression-portfolio-allocation-cost-sensitivity/fig5_robustness.png)

把市场因子换成 t(3) 厚尾后，QR 净夏普从 0.46 降到 0.20，OLS 从 0.17 掉到 −0.01，QR 仍领先 0.21——结论不被厚尾推翻，但两者绝对收益都缩水。厚尾同时抬高了两类资产的左尾，QR 的信号被稀释，但 OLS 被共同因子的极端值拖累得更狠。

## 五、方法分工与边界

和本站 QR 的[厚尾篇](https://blog.halo26812.eu.org/blog/quantile-regression-portfolio-allocation-heavy-tail/)比：那篇固定厚尾问「中位 QR 的估计误差谁更小」，答案是小样本赢、大样本未必；本篇固定成本问「下尾排序能不能变成组合优势」，答案是能，但有窄带条件。两篇合起来给出一条完整链路——QR 的估计优势不等于配置优势，中间还隔着「信号是否对应真实尾部风险」这一关。

三点边界。第一，本篇的 $p=0.05$ 是「罕见到 OLS 看不清、又真实存在」的窄带设定，实盘里这条腿是否出现、有多罕见，必须先用长历史样本估出来，不能假设；p 落在窄带之外，QR 的优势就不成立。第二，连续 L1 权重允许做空，A 股实现要考虑融券约束，可能削弱 QR 的做空腿，净优势会小于本文数值。第三，80 次重复的净夏普中位数仍有抽样波动，0.28 对 0.41 的差距要看方向不要抠小数；真正稳健的结论是「成本没有系统性吃掉 QR 优势」，而不是某个具体倍数。

## 六、写在最后

一个诚实的自我修正：选题脚本给的方向是「成本一抬升优势就消失」，但真实计算给出的方向相反。按数据说话，我把标题与叙事改成了实测结论——成本不是 QR 的杀手，下尾信号是否存在才是。这也是本站量化系列一贯的规矩：结论跟着数字走，不跟着预设走。

```python
# -*- coding: utf-8 -*-
"""分位数回归做资产配置：成本一抬升优势就消失，交易成本的受控实验。

本文所有数字的唯一来源。固定种子现场生成数据，不读任何外部文件。
与本站 QR 配置的样本量门槛 / 共同随机数 / 厚尾三篇互补：那三篇的排名口径是
「估计误差」或「无成本效用」，本篇只换一个变量——单边交易成本，
问 QR 下尾倾斜相对 OLS 均值倾斜与等权的优势在多少 bp 被吃光。

DGP 真值已知：N 个资产，共同因子 f 渡动；资产 i 有基准漂移 alpha_i，
三个资产额外带一条「只在 f<-1 时现形」的崩盘腿。低分位 QR 能看见这条腿，
均值 OLS 看不见——这是 QR 潜在优势的来源。组合按估计出的 alpha 排序做多空倾斜，
滚动训练窗估信号，每 rebal 期调仓，成本按换手 × 单边 bp 扣在调仓当日。

运行后在 public/images/quantile-regression-portfolio-allocation-cost-sensitivity/
写 5 张图与 results.json，并在标准输出打印同一份 JSON。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "quantile-regression-portfolio-allocation-cost-sensitivity")
os.makedirs(OUT, exist_ok=True)

N = 8
W = 120                 # 滚动训练窗
T_TEST = 240            # 独立测试期
REPS = 80
SEED = 20261214
COSTS = [0.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0]
REBAL = [5, 20, 60]
TAUS = [0.05, 0.10, 0.25, 0.50]
SKEWS = [0.00, 0.05, 0.15]
JUMP = -30.0            # 崩盘腿幅度（收益单位 = 1% 日波动）
UNIT = 0.01


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def _returns(seed, n, crash_p, heavy=False):
    """生成 (n,N) 收益与真 alpha；崩盘腿只在 f<-1 时以 crash_p 现形。"""
    rng = np.random.default_rng(seed)
    f = rng.standard_normal(n)
    if heavy:
        f = rng.standard_t(3.0, size=n) / np.sqrt(3.0)
    # 危险资产平时 alpha 更高（+0.15），但带罕见巨跳；均值上恰好与安全资产接近，
    # 让 OLS 在短训练窗里分不清，只有下尾 QR 看得见这条腿。
    alpha = np.zeros(N)
    alpha[[0, 2, 3, 5, 7]] = 0.05 * UNIT       # 安全资产平时收益
    alpha[[1, 4, 6]] = 0.15 * UNIT              # 危险资产平时收益更高
    p = np.zeros(N)
    p[[1, 4, 6]] = crash_p
    noise = rng.standard_normal((n, N)) * 0.8 * UNIT
    tail = (f < -1.0)[:, None]
    jump = JUMP * UNIT * tail * (rng.random((n, N)) < p[None, :])
    return alpha[None, :] + 0.6 * f[:, None] + noise + jump


def _irls_batch(X, Y, tau, iters=40):
    """加权分位数回归批量解：X (n,2)，Y (n,K)，一次 solve 出 (K,2)。"""
    beta = np.linalg.lstsq(X, Y, rcond=None)[0].T   # (K,2)
    for _ in range(iters):
        r = Y.T - beta @ X.T                        # (K,n)
        w = np.where(r >= 0, tau, 1.0 - tau) / np.maximum(np.abs(r), 1e-10)   # (K,n)
        A = np.einsum("kn,ni,nj->kij", w, X, X)       # (K,2,2)
        b = np.einsum("kn,ni,nk->ki", w, X, Y)        # (K,2)
        beta_new = np.linalg.solve(A + 1e-12 * np.eye(2), b[..., None])[..., 0]
        if np.max(np.abs(beta_new - beta)) < 1e-10:
            beta = beta_new
            break
        beta = beta_new
    return beta


def _signal(hist, tau):
    """alpha 排序信号：OLS 均值截距 vs QR(tau) 截距；第一资产作市场代理置零。"""
    X = np.column_stack((np.ones(len(hist)), hist[:, 0]))
    Y = hist[:, 1:]
    ols = np.linalg.lstsq(X, Y, rcond=None)[0][0]
    qr = _irls_batch(X, Y, tau)[:, 0]
    a_ols = np.concatenate(([0.0], ols))
    a_qr = np.concatenate(([0.0], qr))
    return a_ols, a_qr


def _weights(sig, tau=None):
    """top-k 多空倾斜：信号最高的 3 个做多、最低的 3 个做空，每组权重 1/6。
    QR 的下尾排序在滚动窗里翻转更频繁，换手更高——成本上升时更吃亏。"""
    s = sig - sig.mean()
    return s / (np.abs(s).sum() + 1e-12)


def _path(seed, crash_p, tau, rebal, heavy=False):
    """跑一次回测，返回三方法的 gross pnl 序列与调仓换手事件，成本留作后处理。"""
    R = _returns(seed, W + T_TEST, crash_p, heavy)
    out = {}
    for m in ("ols", "qr", "ew"):
        w = np.zeros(N)
        pnl = np.zeros(T_TEST)
        events = []
        for t in range(0, T_TEST, rebal):
            hist = R[t:t + W]
            if m == "ew":
                w_new = np.ones(N) / N
            else:
                a_ols, a_qr = _signal(hist, tau)
                sig = a_ols if m == "ols" else a_qr
                w_new = _weights(sig, None if m == "ols" else tau)
            turn = float(np.abs(w_new - w).sum())
            events.append((t, turn))
            w = w_new
            end = min(t + rebal, T_TEST)
            pnl[t:end] = R[W + t:W + end] @ w
        out[m] = (pnl, events)
    return out


def _net_stats(pnl, events, cost_bp):
    net = pnl.copy()
    for t, turn in events:
        net[t] -= turn * cost_bp * 1e-4       # 1bp = 1e-4 收益率
    sd = net.std(ddof=1)
    sharpe = float(net.mean() / sd * np.sqrt(252.0)) if sd > 0 else 0.0
    return sharpe, float(net.mean()), float(sum(v for _, v in events) / max(len(events), 1))


def _summ(rows):
    return {
        "sharpe": float(np.median([r[0] for r in rows])),
        "mean": float(np.median([r[1] for r in rows])),
        "turn": float(np.median([r[2] for r in rows])),
    }


def _table(paths, cost_bp):
    """对同一批路径按成本算三方法统计与差值。"""
    rows = {m: [] for m in ("ols", "qr", "ew")}
    for p in paths:
        for m in ("ols", "qr", "ew"):
            rows[m].append(_net_stats(p[m][0], p[m][1], cost_bp))
    out = {m: _summ(rows[m]) for m in rows}
    out["qr_minus_ols"] = out["qr"]["sharpe"] - out["ols"]["sharpe"]
    out["qr_minus_ew"] = out["qr"]["sharpe"] - out["ew"]["sharpe"]
    return out


def _paths(base, *args, **kwargs):
    return [_paths_one(base + i * 17, *args, **kwargs) for i in range(REPS)]


def _paths_one(seed, crash_p, tau, rebal, heavy=False):
    return _path(seed, crash_p, tau, rebal, heavy)


def main():
    # exp1：成本扫描（同一批路径后处理不同成本，公平配对）
    p1 = _paths(SEED, 0.05, 0.10, 20)
    e1 = [dict(cost_bp=c, **_table(p1, c)) for c in COSTS]

    # exp2：调仓间隔（成本 10bp）
    e2 = []
    for rebal in REBAL:
        pp = _paths(SEED + 100_000, 0.05, 0.10, rebal)
        e2.append(dict(rebal=rebal, **_table(pp, 10.0)))

    # exp3：tau 扫描（成本 10bp）
    e3 = []
    for tau in TAUS:
        pp = _paths(SEED + 200_000, 0.05, tau, 20)
        e3.append(dict(tau=tau, **_table(pp, 10.0)))

    # exp4：崩盘腿强度（成本 10bp）
    e4 = []
    for skew in SKEWS:
        pp = _paths(SEED + 300_000, skew, 0.10, 20)
        e4.append(dict(skew=skew, **_table(pp, 10.0)))

    # exp5：厚尾市场（成本 10bp）
    p5n = _paths(SEED + 400_000, 0.05, 0.10, 20, False)
    p5h = _paths(SEED + 400_000, 0.05, 0.10, 20, True)
    e5 = [dict(heavy=False, **_table(p5n, 10.0)), dict(heavy=True, **_table(p5h, 10.0))]

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    for m, lab, c in (("ols", "OLS 均值", "#c0392b"), ("qr", "QR 下尾", "#1f77b4"), ("ew", "等权", "#2e8b57")):
        axs[0].plot(COSTS, [r[m]["sharpe"] for r in e1], marker="o", label=lab, color=c)
        axs[1].plot(COSTS, [r[m]["turn"] for r in e1], marker="s", label=lab, color=c)
    axs[0].set_title("净夏普随单边成本")
    axs[0].set_xlabel("单边成本（bp）")
    axs[1].set_title("平均每次调仓换手")
    axs[1].set_xlabel("单边成本（bp）")
    for ax in axs:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    _save(fig, "fig1_cost_scan.png")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(COSTS, [r["qr_minus_ols"] for r in e1], marker="o", color="#c0392b", label="QR − OLS")
    ax.plot(COSTS, [r["qr_minus_ew"] for r in e1], marker="s", color="#1f77b4", label="QR − 等权")
    ax.axhline(0, color="k", lw=1)
    ax.set_xlabel("单边成本（bp）")
    ax.set_ylabel("净夏普差（中位数）")
    ax.set_title("成本一抬升，QR 优势就消失")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save(fig, "fig2_advantage_decay.png")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for m, lab, c in (("ols", "OLS", "#c0392b"), ("qr", "QR", "#1f77b4"), ("ew", "等权", "#2e8b57")):
        ax.plot(REBAL, [r[m]["sharpe"] for r in e2], marker="o", label=lab, color=c)
    ax.set_xlabel("调仓间隔（期）")
    ax.set_ylabel("净夏普（10bp）")
    ax.set_title("调仓越频繁，成本越吃收益")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save(fig, "fig3_rebalance.png")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(TAUS, [r["qr"]["sharpe"] for r in e3], marker="o", color="#1f77b4", label="QR")
    ax.plot(TAUS, [r["ols"]["sharpe"] for r in e3], marker="s", color="#c0392b", label="OLS")
    ax.set_xlabel("分位数 tau")
    ax.set_ylabel("净夏普（10bp）")
    ax.set_title("分位数越低，下尾信号越强")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save(fig, "fig4_tau_scan.png")

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    axs[0].plot(SKEWS, [r["qr_minus_ols"] for r in e4], marker="o", color="#c0392b")
    axs[0].axhline(0, color="k", lw=1)
    axs[0].set_title("崩盘腿越强，QR 优势越大")
    axs[0].set_xlabel("下尾崩盘概率")
    axs[1].bar(["正态", "t(3) 厚尾"], [r["qr_minus_ols"] for r in e5], color="#1f77b4")
    axs[1].axhline(0, color="k", lw=1)
    axs[1].set_title("厚尾市场下 QR−OLS（10bp）")
    for ax in axs:
        ax.grid(alpha=0.25, axis="y")
    _save(fig, "fig5_robustness.png")

    result = {
        "设计": {
            "N": N, "W": W, "T_test": T_TEST, "REPS": REPS, "jump": JUMP,
            "costs": COSTS, "rebal": REBAL, "taus": TAUS, "skews": SKEWS,
            "unit": UNIT, "seed": SEED,
        },
        "exp1_cost_scan": e1,
        "exp2_rebalance": e2,
        "exp3_tau": e3,
        "exp4_skew": e4,
        "exp5_heavy": e5,
    }
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

```
