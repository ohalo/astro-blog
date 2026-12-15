---
title: "Bootstrap 配对交易的成本敏感性：自适应门槛的净收益优势在 40bp 归零、80bp 反向"
description: "用块自助标准误给 240 对冲账对的开仓门槛调档，同一批路径上扫 0 到 80bp 单边成本。零成本时自适应门槛相对固定门槛的日均净收益差为 +0.0114（t=3.24），40bp 降到 0.00011（t=0.03），80bp 转为 −0.0112（t=−3.34）。块自助标准误相对 OLS 放大 1.48 倍，Spearman 与真实持续度相关 0.852；但它只追到真值放大倍数 1.90 的八成。五张真实计算图与自包含脚本。"
publishDate: '2026-12-15T05:10:00Z'
tags:
  - 量化
  - 配对交易
  - Bootstrap
  - 交易成本
  - 受控实验
language: zh
difficulty: advanced
image: "/images/bootstrap-pairs-trading-cost-sensitivity/fig1_cost_sharpe.png"
---

## 一、结论先行

本站写过[用 bootstrap 做配对交易的小样本门槛](/blog/bootstrap-pairs-trading-small-sample/)、[厚尾与序列相关怎样击穿 beta 区间](/blog/bootstrap-pairs-trading-heavy-tail/)，以及[共同随机数下四种区间的比较](/blog/bootstrap-pairs-trading-common-rng/)。这三篇回答的是「区间怎么算」。本篇往前走一步：**区间算得更准之后，交易成本会不会把这点准确吃掉？**

答案是会，而且吃得相当彻底。240 对冲账对共用一份随机数，训练 120 天、持仓 120 天，四套开仓门槛在同一批价差路径上对决：

| 单边成本 | 块自助自适应 − 固定门槛（日均净收益） | t 值 | 判定 |
|---|---|---|---|
| 0 bp | +0.01140 | 3.24 | 自适应明显占优 |
| 10 bp | +0.00858 | 2.47 | 仍占优 |
| 20 bp | +0.00575 | 1.68 | 边缘 |
| 40 bp | +0.00011 | 0.03 | 优势归零 |
| 80 bp | −0.01119 | −3.34 | 显著反向 |

零成本时块自助「看得更准」是有钱可赚的；成本抬到 40bp，这点钱刚好被额外换手吃掉；再抬到 80bp，自适应反而成了负资产。**统计上的更优，不等于扣完成本之后还更优。**

![成本扫描下的净夏普](/images/bootstrap-pairs-trading-cost-sensitivity/fig1_cost_sharpe.png)

图中绝对夏普约在 7 到 33 之间，这是理想化模拟的量级：成交按中价、没有冲击成本、价差可直接交易。不要把它当成实盘预期，只用它读四种方法之间的相对位置。

## 二、块自助到底多看见了什么

配对交易的 beta 是用一阶差分近似协整关系估出来的，残差几乎必然自相关。OLS 把相关残差当独立样本计数，标准误会系统性偏小。本实验让每对价差的残差服从 AR(1)，持续度 $\phi$ 从 0.20 均匀抽到 0.85，均值 0.521。

块自助对残差做移动块重抽，块长 8 天，重抽 199 次。它相对朴素 OLS 标准误的放大倍数是 **1.477**；用真实 $\phi$ 算出的渐近正确放大倍数是 **1.896**，块自助追到其中约 **80.1%**。放大倍数与 $\phi$ 的 Spearman 相关为 **0.852**，说明块长确实在识别自相关，而不是一律把区间吹宽。

![块自助标准误随持续度放大](/images/bootstrap-pairs-trading-cost-sensitivity/fig4_se_inflation.png)

分组看得更清楚：低持续度组（$\phi$ 均值 0.349）的放大倍数只有 1.249，高持续度组（$\phi$ 均值 0.669）达到 1.704。块自助不是一律变保守，而是**对快的对子松、对慢的对子紧**。这正是自适应门槛想要的信息。

块长扫描给出第二个证据：块长 1 时放大倍数 0.999，等于逐对自助，完全看不见自相关；块长 4 升到 1.337，8 天到 1.428 达峰，再拉长反而回落到 1.345。块并非越长越好，8 天恰好覆盖本设定的记忆长度。

![块长敏感性](/images/bootstrap-pairs-trading-cost-sensitivity/fig5_block_length.png)

## 三、把标准误变成开仓门槛

常见做法是拿区间中点当点估计，但那会把区间抖动混进方向判断。这里只取标准误的大小做仓位节奏：门槛 $k_i = \text{clip}(2\,\widehat{se}_i / \text{median}(\widehat{se}),\,1.2,\,3.5)$。估计得准的对子门槛压到 1.2 附近，多给机会；估计得糊的对子推到 3.5，少碰。

四套门槛分别是：固定 2.0、OLS 标准误自适应、块自助标准误自适应、真值标准误自适应。块自助版在低持续度组的平均门槛 1.836，高持续度组 2.265，方向与设计一致。交易规则统一：价差 z 值超过门槛反向开仓，回到 0.5 以内或持有满 10 天平仓，当日收盘建仓、次日开始吃价差变化。

固定门槛下，低持续度组的累计价差收益 16.30，高持续度组 10.13。快的对子确实更肥，所以把门槛往快的对子上压，零成本时应当多赚——这是自适应策略的经济逻辑。

## 四、成本如何把优势抹平

按每对残差的平均标准差把 bp 换算成 z 单位，再按换手逐日扣费。日均换手：固定门槛 0.090，块自助版 0.119，多出 32%。零成本时这点额外交易换来 +0.0114 的日均净收益差；成本每上一档，差价就缩一截。

![自适应与固定门槛的配对差](/images/bootstrap-pairs-trading-cost-sensitivity/fig3_paired_diff.png)

配对差用同一批路径算，所以不受路径层面波动污染：t 值从 3.24 单调滑到 0.03，再翻成 −3.34。这不是「估计误差变大」，而是**优势本身的符号被成本改写**。20bp 时 t=1.68 已经不可信；40bp 是真正的盈亏平衡处。

更值得注意的是「优势」和「夏普」不是同一件事。块自助版在零成本的日均收益更高，但换手更重、波动更大，绝对夏普 31.15 反而低于固定门槛的 33.30。到 80bp，块自助夏普 14.77，固定门槛 12.38——看夏普会以为块自助赢了，看配对净收益差才发现它已经翻负。

![换手与净夏普的分歧](/images/bootstrap-pairs-trading-cost-sensitivity/fig2_turnover.png)

原因是夏普的分母也在随成本变化。成本拖累高换手组合时，均值与波动同时下降，比值可能不降反升。**做成本敏感性分析，先看配对净收益差，再看风险调整后的指标；顺序反了会被分母骗。**

## 五、40bp 这个拐点能算出来

把配对差写成一阶近似就能解释拐点的位置。设自适应门槛相对固定门槛多出来的日均换手是 $\Delta \mathrm{turn}$，多出来的毛收益是 $\Delta g$。净收益差就是 $\Delta g - c\,\Delta \mathrm{turn}$，其中 $c$ 是换算成 z 单位后的单边成本。令它等于零，得到盈亏平衡成本 $c^* = \Delta g / \Delta \mathrm{turn}$。

实测 $\Delta \mathrm{turn}=0.1195-0.0903=0.0292$，$\Delta g=0.0114$，所以 $c^*=0.393$ 个 z 单位。样本残差平均标准差 0.01034，按 1bp 等于万分之一换算回去，$c^*=0.393\times 0.01034/10^{-4}\approx 40.6$bp。扫描里 t 值穿零的位置恰好是 40bp，一阶近似与全量重算吻合。

这个账本也说明为什么不能只看成本百分比。同样的 20bp，在残差波动 0.005 的组合里相当于 4 个 z 单位，在波动 0.02 的组合里只相当于 1 个。**成本要按策略自身的价格尺度折算，才有可比性。** 换手增量是另一半故事：自适应门槛多换手 32%，这笔钱零成本时是买信息的门票，成本高了就纯粹是过路费。

## 六、边界与落地

三条边界必须写清。第一，块自助只追到真值放大倍数的八成，说明 8 天块长仍低估长记忆；如果残差持续度更高，结论要重测。第二，四套门槛共用同一个裁剪区间，若把裁剪上界放宽，高持续度对子的门槛会更高，成本拐点会左移。第三，本实验所有对子都是真协整；掺入伪协整后，门槛自适应还会叠加筛选效应，拐点位置不会等于这里的 40bp。

落地建议很直接：先用块自助标准误做门槛，但把成本当成门槛函数的一部分而不是事后扣费。若单边成本接近 40bp，宁可退回固定门槛；若低于 10bp，自适应值得用。不要只看夏普排名——它会把「赚得少但波动也小」包装成胜利。

## 七、可复现代码

```python
"""Bootstrap 配对交易的成本敏感性：共同随机数下的受控实验。

所有随机性由固定种子决定；结果同时写入 public/images/<slug>/results.json 并打印到 stdout。
文章代码块即本文件，exec 复跑输出必须与 results.json 深度相等。
"""
import os
import json
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "bootstrap-pairs-trading-cost-sensitivity"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261215
B = 199
N_PAIR = 240
T_TR = 120
T_TE = 120
BLOCK = 8
COSTS = [0.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0]  # bp，单边换手扣


def _noise(rng, n, df=5):
    z = rng.standard_t(df, n)
    return z / np.sqrt(df / (df - 2.0))


def _block_index(rng, length, block):
    """移动块重抽索引：块起点均匀，块内连续，越界回绕。"""
    nblk = int(np.ceil(length / block))
    starts = rng.integers(0, length, (B, nblk))
    off = np.arange(block)[None, :]
    idx = (starts[:, :, None] + off[None, :, :]) % length
    return idx.reshape(B, nblk * block)[:, :length]


def _make_pairs():
    """生成持续度异质的价差；含不可套利的共同冲击，使组合夏普落在现实量级。"""
    rng = np.random.default_rng(SEED)
    T = T_TR + T_TE
    x = np.cumsum(rng.normal(0, 0.015, (N_PAIR, T)), axis=1)
    phi = rng.uniform(0.20, 0.85, N_PAIR)
    beta = np.full(N_PAIR, 1.4)
    innov = _noise(rng, N_PAIR * T) * 0.010
    innov = innov.reshape(N_PAIR, T)
    common = _noise(rng, T) * 0.004  # 所有对共享，不可分散
    resid = np.zeros_like(innov)
    scale = np.sqrt(1.0 - phi ** 2)
    for t in range(1, T):
        resid[:, t] = phi * resid[:, t - 1] + scale * (innov[:, t] + common[t])
    y = beta[:, None] * x + resid
    return x, y, phi, beta


def _estimate_one(x, y, phi_true, i):
    """训练窗估 beta 与三种标准误；block 用残差移动块自助。"""
    xt, yt = x[:T_TR], y[:T_TR]
    xc = xt - xt.mean()
    sxx = float(xc @ xc)
    bh = float(xc @ (yt - yt.mean()) / sxx)
    e = yt - bh * xt
    se_e = float(np.std(e, ddof=1))
    se_normal = se_e / np.sqrt(sxx)
    se_true = se_normal * np.sqrt((1.0 + phi_true) / (1.0 - phi_true))

    rng = np.random.default_rng(SEED + i)
    idx = _block_index(rng, T_TR, BLOCK)
    ys = bh * xt[None, :] + e[idx]
    xcs = xt[None, :] - xt.mean()
    bstar = (xcs * (ys - ys.mean(axis=1, keepdims=True))).sum(axis=1) / sxx
    se_block = float(np.std(bstar, ddof=1))
    z_trade = (y[T_TR:] - bh * x[T_TR:]) / se_e
    return se_e, se_normal, se_block, se_true, z_trade


def _trade(z, entry, exit_band=0.5, max_hold=10):
    """超阈值开反向仓，回到内带或超时平；当日收盘建仓，次日吃价差变化。"""
    n = len(z)
    pos = np.zeros(n)
    holding = 0
    side = 0
    for t in range(n):
        if side != 0:
            holding += 1
            if abs(z[t]) < exit_band or holding >= max_hold:
                side = 0
                holding = 0
        if side == 0 and abs(z[t]) > entry:
            side = -1 if z[t] > 0 else 1
            holding = 0
            pos[t] = side
        else:
            pos[t] = side
    pnl = np.zeros(n)
    if n > 1:
        pnl[1:] = pos[:-1] * (z[1:] - z[:-1])
    turnover = np.abs(np.diff(np.concatenate([[0.0], pos])))
    return pnl, turnover


def _run_portfolio(zs, entries, cost_unit):
    port = np.zeros(T_TE)
    turn = np.zeros(T_TE)
    for z, k in zip(zs, entries):
        p, t = _trade(z, k)
        port += (p - cost_unit * t) / len(zs)
        turn += t / len(zs)
    sd = float(port.std(ddof=1))
    sh = float(port.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0
    return sh, float(turn.mean())


def exp_main():
    x, y, phi, beta = _make_pairs()
    est = [_estimate_one(x[i], y[i], phi[i], i) for i in range(N_PAIR)]
    se_e = np.array([e[0] for e in est])
    se_normal = np.array([e[1] for e in est])
    se_block = np.array([e[2] for e in est])
    se_true = np.array([e[3] for e in est])
    zs = [e[4] for e in est]
    avg_se = float(se_e.mean())

    # 开仓阈值：用标准误相对大小调门。低 SE 的对子多给机会，高 SE 的少碰。
    def thresholds(se):
        raw = 2.0 * se / np.median(se)
        return np.clip(raw, 1.2, 3.5)

    entries = {
        "fixed": np.full(N_PAIR, 2.0),
        "normal": thresholds(se_normal),
        "block": thresholds(se_block),
        "oracle": thresholds(se_true),
    }
    table = {}
    for c in COSTS:
        cu = c * 1e-4 / avg_se
        row = {}
        for name in entries:
            sh, tn = _run_portfolio(zs, entries[name], cu)
            row[name] = {"sharpe": sh, "turnover": tn}
        table[str(int(c))] = row

    # 配对差：同一批路径，block 门槛与固定门槛的组合日收益差
    paired = {}
    for c in COSTS:
        cu = c * 1e-4 / avg_se
        pnls = [_trade(z, k)[0] for z, k in zip(zs, entries["block"])]
        turns = [_trade(z, k)[1] for z, k in zip(zs, entries["block"])]
        pnlf = [_trade(z, k)[0] for z, k in zip(zs, entries["fixed"])]
        turnf = [_trade(z, k)[1] for z, k in zip(zs, entries["fixed"])]
        d = np.mean([p - cu * t for p, t in zip(pnls, turns)], axis=0)
        d -= np.mean([p - cu * t for p, t in zip(pnlf, turnf)], axis=0)
        sd = float(d.std(ddof=1))
        paired[str(int(c))] = {
            "mean_diff": float(d.mean()),
            "se_diff": sd / np.sqrt(len(d)),
            "t": float(d.mean() / (sd / np.sqrt(len(d)))),
        }

    lo = phi <= np.median(phi)
    ratio = {
        "low_phi": float(np.mean(se_block[lo] / se_normal[lo])),
        "high_phi": float(np.mean(se_block[~lo] / se_normal[~lo])),
        "true_phi_low": float(phi[lo].mean()),
        "true_phi_high": float(phi[~lo].mean()),
        "entry_block_low": float(entries["block"][lo].mean()),
        "entry_block_high": float(entries["block"][~lo].mean()),
    }
    rho_se = float(stats.spearmanr(phi, se_block / se_normal).statistic)
    # 固定门槛下，低持续度与高持续度组的每笔平均收益（检验分组是否有真实经济差异）
    pnl_by_group = {}
    for label, mask in (("low", lo), ("high", ~lo)):
        vals = []
        for i in np.where(mask)[0]:
            p, _ = _trade(zs[i], 2.0)
            vals.append(float(p.sum()))
        pnl_by_group[label] = float(np.mean(vals))
    return {
        "seed": SEED,
        "n_pair": N_PAIR,
        "B": B,
        "block": BLOCK,
        "t_train": T_TR,
        "t_trade": T_TE,
        "phi_mean": float(phi.mean()),
        "se_ratio": {
            "block_over_normal_mean": float(np.mean(se_block / se_normal)),
            "true_over_normal_mean": float(np.mean(se_true / se_normal)),
            "block_over_true_mean": float(np.mean(se_block / se_true)),
            "spearman_phi_vs_block_ratio": rho_se,
        },
        "phi_groups": ratio,
        "group_pnl_fixed": pnl_by_group,
        "table": table,
        "paired": paired,
        "avg_resid_sd": avg_se,
    }, {"phi": phi, "se_normal": se_normal, "se_block": se_block,
        "entry_block": entries["block"]}


def exp_sensitivity():
    """换块长，看 block 标准误是否真的随自相关被识别。"""
    x, y, phi, beta = _make_pairs()
    out = {}
    for blk in (1, 4, 8, 16, 32):
        ses = []
        for i in range(0, N_PAIR, 4):
            xt = x[i, :T_TR]
            xc = xt - xt.mean()
            sxx = float(xc @ xc)
            bh = float(xc @ (y[i, :T_TR] - y[i, :T_TR].mean()) / sxx)
            e = y[i, :T_TR] - bh * xt
            rng = np.random.default_rng(SEED + i)
            idx = _block_index(rng, T_TR, blk)
            ys = bh * xt[None, :] + e[idx]
            bstar = (xc[None, :] * (ys - ys.mean(axis=1, keepdims=True))).sum(axis=1) / sxx
            ses.append(np.std(bstar, ddof=1) / (np.std(e, ddof=1) / np.sqrt(sxx)))
        out[f"block{blk}"] = float(np.mean(ses))
    return out


def plot_all(res, sens):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang HK", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, name), dpi=140)
        plt.close(fig)

    costs = COSTS
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for name, col in (("fixed", "#7c7c7c"), ("normal", "#e45756"),
                      ("block", "#4c78a8"), ("oracle", "#54a24b")):
        ax.plot(costs, [res["table"][str(int(c))][name]["sharpe"] for c in costs],
                marker="o", label=name, color=col)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("单边成本 (bp)")
    ax.set_ylabel("净夏普 (年化)")
    ax.set_title("自适应开仓门槛的成本扫描（共同路径）")
    ax.legend()
    save(fig, "fig1_cost_sharpe.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for name, col in (("fixed", "#7c7c7c"), ("block", "#4c78a8")):
        ax.plot(costs, [res["table"][str(int(c))][name]["turnover"] for c in costs],
                marker="s", label=name, color=col)
    ax.set_xlabel("单边成本 (bp)")
    ax.set_ylabel("日均换手")
    ax.set_title("门槛自适应带来的额外交易")
    ax.legend()
    save(fig, "fig2_turnover.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(costs, [res["paired"][str(int(c))]["mean_diff"] for c in costs],
            marker="o", color="#e45756")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("单边成本 (bp)")
    ax.set_ylabel("block − fixed 组合日收益差")
    ax.set_title("配对差：成本如何吃掉自适应门槛的优势")
    save(fig, "fig3_paired_diff.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    g = res["phi_groups"]
    ax.bar(["低持续度", "高持续度"], [g["low_phi"], g["high_phi"]],
           color=["#54a24b", "#f58518"])
    ax.axhline(1, color="k", ls="--", lw=1)
    ax.set_ylabel("block SE / OLS SE")
    ax.set_title(f"块自助识别自相关：Spearman={res['se_ratio']['spearman_phi_vs_block_ratio']:.3f}")
    save(fig, "fig4_se_inflation.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ks = sorted(sens, key=lambda k: int(k.replace("block", "")))
    ax.plot([int(k.replace("block", "")) for k in ks], [sens[k] for k in ks],
            marker="o", color="#4c78a8")
    ax.axhline(1, color="k", ls="--", lw=1)
    ax.set_xlabel("块长")
    ax.set_ylabel("block SE / OLS SE (均值)")
    ax.set_title("块长敏感性：块长太短看不见自相关")
    save(fig, "fig5_block_length.png")


def main():
    res, _ = exp_main()
    res["sensitivity"] = exp_sensitivity()
    plot_all(res, res["sensitivity"])
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

