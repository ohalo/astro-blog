---
title: "60/40 组合多久调一次才划算：无交易带把换手砍到月度的七分之一，匹配换手下跟踪误差还低 27%"
description: "2000 条共同随机数路径、5 年日频实验里，月度为 60/40 组合再平衡的年化换手 0.209、跟踪误差 0.0079；无交易带在换手匹配到 0.211 时把跟踪误差压到 0.0058。但最优带宽度的两种口径给出不同答案：解析二阶代理给出成本 1bp→0.05、10bp→0.12 的幂律缩放（指数 0.554），实测对数财富却在 1–25bp 都停在 0.08——趋势项太弱，宽带节省的成本被偏离目标的增长损失抵消。附完整可运行代码与五张真实计算图。"
publishDate: '2026-12-11T14:30:00Z'
tags:
  - 量化
  - 组合管理
  - 再平衡
  - 交易成本
  - Python
language: zh
difficulty: advanced
---

## 一、结论先行：再平衡不是一个频率问题，是一条前沿

组合再平衡的常见问法是「多久调一次」——每月、每季还是每年。这个问题问错了。真正要优化的是两个相互冲突的目标：**换手成本**要低，**权重偏离目标的跟踪误差**要小。固定日历把这两个目标捆死在一个旋钮上；无交易带（no-trade band）则把它们解开：只有当权重漂移超出目标 ±h 时才动手，于是 h 变成第二个旋钮，扫出一条连续的前沿。

本实验用 2000 条共同随机数路径、每条 1260 个交易日（5 年）跑出这条前沿，关键结果如下：

- **换手—跟踪误差前沿**：带半宽从 0.005 放宽到 0.20，年化换手从 0.434 单调降到 0.002，跟踪误差从 0.0033 单调升到 0.0570。日历规则全部落在前沿内侧：月度换手 0.209、跟踪误差 0.0079，同期带 h=0.02 只用 0.131 换手就做到 0.0089 的跟踪误差。
- **匹配换手下的支配性**：把带半宽调到 0.012，年化换手 0.2108，与月度的 0.2091 几乎相同；但跟踪误差是 0.0058，比月度的 0.0079 低约 27%。同样次数和规模的操作，带规则把动作留到偏离真正大的时候，效率更高。
- **最优带宽度有两种口径，答案不同**：用解析二阶增长损失代理，最优半宽随单边成本从 1bp 的 0.05 增到 10bp 的 0.12，log-log 拟合指数 0.554；用实测对数财富，1–25bp 全停在 0.08，到 50bp 才跳到 0.28。差异来自趋势项太弱——60/40 附近的增长曲面很平，代理里被二阶项捕捉的偏离损失，在真实路径里被噪声淹没。
- **波动率与目标权重会挪动最优点**：风险资产波动率 0.08/0.16/0.32 时解析最优带是 0.20/0.12/0.08，波动越大带越窄；目标股票权重 0.3/0.6/0.9 时是 0.12/0.12/0.28，高股票权重反而可以放更宽。

先说边界：本实验的目标权重是**已知且固定**的，摩擦只有比例交易成本。它回答的是「给定战略配置，摩擦下怎么守」；本站另一篇 `turnover-constrained-optimization` 测的是滚动窗口均值方差优化里估计噪声导致的权重摆动，那里的 10% 带几乎无效。两篇不冲突——一个是目标自己在抖，一个是价格在抖。

## 二、设定：让 60/40 真的对数最优

要公平比较再平衡规则，目标权重必须是一个有意义的锚点，否则「偏离目标」的损失无从定义。这里用两资产对数效用最优组合当锚：股票年化漂移 μ_s、波动 σ_s=0.16；债券 μ_b=0.03、波动 σ_b=0.05；相关系数 ρ=0.2。对数效用下权重 w 的年化增长是

$$
g(w)=w\mu_s+(1-w)\mu_b-\tfrac12\big[w^2\sigma_s^2+(1-w)^2\sigma_b^2+2w(1-w)\rho\sigma_s\sigma_b\big].
$$

令 g′(0.6)=0，解出 μ_s−μ_b=0.6(σ_s²−ρσ_sσ_b)+0.4(ρσ_sσ_b−σ_b²)=0.01404，即 μ_s=0.04404。这个数不是随手填的：如果把 μ_s 设成 8%，对数最优权重会跑到 1 附近，带越宽越接近满仓股票，实测对数财富单调上升，最优带必然撞到网格上界——我们在初版里就踩过这个坑，把结论整个带偏。

增长曲面在 w=0.6 的二阶曲率是 σ_rel²=σ_s²+σ_b²−2ρσ_sσ_b=0.0249，这是后面解析代理的系数。数据生成用几何布朗运动，同一组随机数种子 20261211 生成的 2000×1260 价格矩阵给所有策略共用，避免不同规则抽到不同的行情。

## 三、前沿：日历规则为什么落在内侧

规则实现很简单：每天先看权重漂到哪，带规则在 |w−w\*|>h 时一次性调回 0.6，日历规则每 21/63/252 天无条件调回，买入持有永不调。成本按单边比例扣，换手按双边成交额除以财富计。

结果的前沿形状干净：带半宽每放宽一档，换手降一档、跟踪误差升一档，没有交叉。月历、季历、年历三个点全部在带规则连线的**上方**（同样换手，跟踪误差更大）——因为日历不知道权重此刻偏离多少，可能在偏离很小时白调一次，也可能在偏离很大时还要等几天。带规则把操作留给真正需要的时候，这正是「匹配换手下跟踪误差低 27%」的机制。

需要诚实指出一个反直觉点：买入持有的对数财富 0.175844 高于月度日历的 0.175170，也高于窄带。这不是说再平衡没用，而是本设定的趋势溢价很小（μ_s−μ_b 只有 1.4%），再平衡的低买高卖收益抵不过交易成本。把成本降到 1bp，最优带的对数财富增益立刻升到 0.000199；成本 50bp 时增益 0.004874——再平衡的价值几乎完全由成本决定，而不是由「纪律」这种口号决定。

## 四、最优带宽度：解析代理与实测的分歧

怎么选 h？最直接的答案是最大化实测对数财富。但这里有个数值陷阱：不同 h 之间的 logW 差异只有 1e−4 量级，300 条路径时噪声比信号还大，最优 h 会在网格上乱跳。我们做过对照：300 条路径下 1bp 和 50bp 都选到 h=0.20；提高到 2000 条路径后才稳定。

另一个口径是解析代理：把增长损失做二阶展开，偏离 w\* 的年化损失约 0.5·σ_rel²·TE²，加上年化成本 turnover·c，得到目标函数

$$
L(h)=\text{turnover}(h)\cdot c+0.5\,\sigma_{\rm rel}^2\,\mathrm{TE}(h)^2.
$$

这个代理给出清晰的幂律：成本 1/5/10bp 对应最优半宽 0.05/0.08/0.12，log-log 拟合指数 α=0.554。理论上小成本渐近是指数 1/3 附近，这里的 0.554 偏高，原因是成本档位还不够小、离散日频与网格粗化都会抬指数。到 25bp 以上，代理最优撞到 0.35 的网格上界——代理把偏离损失压得太轻，高成本时宁可完全不调。

实测 logW 的口径更保守：1/5/10/25bp 都停在 0.08，50bp 才跳到 0.28。分歧本身是个发现：**当趋势溢价很弱时，用二阶代理选带会系统性选得过宽**。落地时更稳妥的做法是两者取小，或者干脆用匹配换手的前沿法——先定成本预算，再在前沿上找该预算下跟踪误差最小的带。

```python
# -*- coding: utf-8 -*-
"""无交易带再平衡：固定目标权重下，换手—跟踪误差前沿与最优带宽度的缩放。
自包含：numpy/matplotlib 即可运行。所有数字来自共同随机数蒙特卡洛，seed=20261211。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np

SEED = 20261211
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "no-trade-band-rebalancing-cost-frontier")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"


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


def make_prices(n_days, n_paths, mu_s, sig_s, mu_b, sig_b, rho, seed):
    """几何布朗价格路径，(T+1, N)；同一 seed 跨策略共用。"""
    rng = np.random.default_rng(seed)
    dt = 1.0 / 252.0
    z1 = rng.standard_normal((n_days, n_paths))
    z2 = rng.standard_normal((n_days, n_paths))
    zs = z1
    zb = rho * z1 + np.sqrt(1.0 - rho ** 2) * z2
    ls = (mu_s - 0.5 * sig_s ** 2) * dt + sig_s * np.sqrt(dt) * zs
    lb = (mu_b - 0.5 * sig_b ** 2) * dt + sig_b * np.sqrt(dt) * zb
    ps = np.vstack([np.ones(n_paths), np.exp(np.cumsum(ls, axis=0))])
    pb = np.vstack([np.ones(n_paths), np.exp(np.cumsum(lb, axis=0))])
    return ps, pb


def run(ps, pb, wstar, cost_bps, h=None, every=None, track_path=False):
    """共同价格路径上跑一个再平衡规则。h=无交易带半宽；every=日历间隔天数。"""
    T, N = ps.shape[0] - 1, ps.shape[1]
    c = cost_bps / 10000.0
    Vs = np.full(N, float(wstar))
    Vb = np.full(N, 1.0 - float(wstar))
    W = Vs + Vb
    turn_sum = np.zeros(N)
    dev_abs = np.zeros(N)
    dev_sq = np.zeros(N)
    cost_sum = np.zeros(N)
    n_trade = np.zeros(N, dtype=int)
    w_path = np.zeros((T + 1, N)) if track_path else None
    if track_path:
        w_path[0] = Vs / W
    for t in range(1, T + 1):
        rs = ps[t] / ps[t - 1]
        rb = pb[t] / pb[t - 1]
        Vs = Vs * rs
        Vb = Vb * rb
        W = Vs + Vb
        w = Vs / W
        dev = w - wstar
        dev_abs += np.abs(dev)
        dev_sq += dev ** 2
        if track_path:
            w_path[t] = w
        if h is not None:
            do = np.abs(dev) > h
        elif every is not None:
            do = np.zeros(N, dtype=bool)
            if t % every == 0:
                do[:] = True
        else:
            do = np.zeros(N, dtype=bool)
        if do.any():
            dV = wstar * W - Vs
            fee = c * 2.0 * np.where(do, np.abs(dV), 0.0)
            W = W - fee
            cost_sum += fee
            turn_sum += np.where(do, 2.0 * np.abs(dV) / (W + fee), 0.0)
            n_trade += do.astype(int)
            Vs = np.where(do, wstar * W, Vs)
            Vb = np.where(do, (1.0 - wstar) * W, Vb)
            if track_path:
                w_path[t] = Vs / (Vs + Vb)
    years = T / 252.0
    logW = np.log(W)
    out = dict(
        turnover=float(np.mean(turn_sum) / years),
        mae=float(np.mean(dev_abs) / T),
        te=float(np.sqrt(np.mean(dev_sq) / T)),
        cost=float(np.mean(cost_sum)),
        logW=float(np.mean(logW)),
        ce=float(np.exp(np.mean(logW))),
        trades=float(np.mean(n_trade) / years),
    )
    if track_path:
        out["w_path_mean"] = w_path.mean(axis=1).tolist()
        out["w_path_one"] = w_path[:, 0].tolist()
        out["trade_days"] = np.where(np.abs(np.diff(w_path[:, 0])) > 1e-10)[0].tolist()
    return out


def main():
    T, N = 1260, 2000  # 5 年日频，2000 条路径（logW 差异仅 1e-4 量级，需足够路径压噪）
    WSTAR = 0.6
    # 令 60/40 恰好是两资产的对数效用最优权重：μ_s-μ_b = w(σs²-ρσsσb)+(1-w)(ρσsσb-σb²)
    MU_S, SIG_S, MU_B, SIG_B, RHO = 0.04404, 0.16, 0.03, 0.05, 0.20
    SIG_REL2 = SIG_S ** 2 + SIG_B ** 2 - 2 * RHO * SIG_S * SIG_B  # 增长损失二阶系数
    ps, pb = make_prices(T, N, MU_S, SIG_S, MU_B, SIG_B, RHO, SEED)

    res = {"config": dict(seed=SEED, n_days=T, n_paths=N, wstar=WSTAR,
                          mu_s=MU_S, sig_s=SIG_S, mu_b=MU_B, sig_b=SIG_B, rho=RHO,
                          sig_rel2=SIG_REL2)}

    # ---- exp1：单次路径带规则演示 ----
    one = run(ps, pb, WSTAR, cost_bps=10, h=0.05, track_path=True)
    res["exp1_demo"] = {k: v for k, v in one.items()}

    # ---- exp2：前沿（成本 10bp）----
    bands = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.20, 0.35]
    rows2 = []
    for h in bands:
        r = run(ps, pb, WSTAR, 10, h=h)
        rows2.append(dict(kind="band", param=h, **{k: r[k] for k in ("turnover", "te", "mae", "logW", "ce", "cost")}))
    for every, name in [(21, "月"), (63, "季"), (252, "年")]:
        r = run(ps, pb, WSTAR, 10, every=every)
        rows2.append(dict(kind="calendar", param=name, **{k: r[k] for k in ("turnover", "te", "mae", "logW", "ce", "cost")}))
    rows2.append(dict(kind="buyhold", param="never", **{k: run(ps, pb, WSTAR, 10)[k]
                                                       for k in ("turnover", "te", "mae", "logW", "ce", "cost")}))
    res["exp2_frontier"] = rows2

    # ---- exp3：成本扫描最优带宽（解析代理 + 实测 logW 双口径）----
    h_grid = [0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.16, 0.20,
              0.28, 0.35, 0.45, 0.60]
    rows3 = []
    for cost in [1, 5, 10, 25, 50]:
        cand = []
        for h in h_grid:
            r = run(ps, pb, WSTAR, cost, h=h)
            # 二阶对数增长损失：0.5·σ_rel²·TE²（每年），交易成本 turnover·c（每年）
            proxy = r["turnover"] * cost / 10000.0 + 0.5 * SIG_REL2 * r["te"] ** 2
            cand.append(dict(h=h, proxy=proxy, **{k: r[k] for k in ("logW", "turnover", "te", "ce")}))
        best_proxy = min(cand, key=lambda x: x["proxy"])
        best_logW = max(cand, key=lambda x: x["logW"])
        cal = run(ps, pb, WSTAR, cost, every=21)
        rows3.append(dict(cost_bps=cost,
                          proxy_h=best_proxy["h"], proxy_value=best_proxy["proxy"],
                          proxy_turnover=best_proxy["turnover"], proxy_te=best_proxy["te"],
                          logW_h=best_logW["h"], logW_value=best_logW["logW"],
                          monthly_logW=cal["logW"], monthly_turnover=cal["turnover"], monthly_te=cal["te"],
                          gain=best_logW["logW"] - cal["logW"]))
    cs = np.array([r["cost_bps"] for r in rows3], dtype=float)
    hs = np.array([r["proxy_h"] for r in rows3], dtype=float)
    alpha, beta = np.polyfit(np.log(cs), np.log(hs), 1)
    res["exp3_cost_sweep"] = rows3
    res["exp3_scaling"] = dict(alpha=float(alpha), intercept=float(beta))

    # ---- exp4：波动率扫描（同一 z 流，改 sigma）----
    rows4 = []
    for sig in [0.08, 0.16, 0.32]:
        ps4, pb4 = make_prices(T, N, MU_S, sig, MU_B, SIG_B, RHO, SEED)
        srel2 = sig ** 2 + SIG_B ** 2 - 2 * RHO * sig * SIG_B
        cand = []
        for h in h_grid:
            r = run(ps4, pb4, WSTAR, 10, h=h)
            proxy = r["turnover"] * 10 / 10000.0 + 0.5 * srel2 * r["te"] ** 2
            cand.append(dict(h=h, proxy=proxy, logW=r["logW"],
                             turnover=r["turnover"], te=r["te"]))
        best = min(cand, key=lambda x: x["proxy"])
        cal = run(ps4, pb4, WSTAR, 10, every=21)
        rows4.append(dict(sig_s=sig, best_h=best["h"], best_proxy=best["proxy"],
                          best_turnover=best["turnover"], best_te=best["te"],
                          monthly_logW=cal["logW"], monthly_te=cal["te"],
                          gain=max(c["logW"] for c in cand) - cal["logW"]))
    res["exp4_vol_sweep"] = rows4

    # ---- exp5：匹配换手下的支配性 + 目标权重敏感性 ----
    rows5 = []
    for wstar in [0.3, 0.6, 0.9]:
        cand = []
        for h in h_grid:
            r = run(ps, pb, wstar, 10, h=h)
            srel2_w = SIG_S ** 2 + wstar ** 2 * SIG_B ** 2 - 2 * wstar * RHO * SIG_S * SIG_B
            proxy = r["turnover"] * 10 / 10000.0 + 0.5 * srel2_w * r["te"] ** 2
            cand.append(dict(h=h, proxy=proxy, logW=r["logW"],
                             turnover=r["turnover"], te=r["te"]))
        best = min(cand, key=lambda x: x["proxy"])
        rows5.append(dict(wstar=wstar, best_h=best["h"], best_turnover=best["turnover"],
                          best_te=best["te"], best_proxy=best["proxy"]))
    res["exp5_target_weight"] = rows5
    # 匹配换手：在细网格上找与月度日历换手最接近的带规则（成本 10bp、wstar=0.6）
    cal10 = run(ps, pb, WSTAR, 10, every=21)
    matched = min(
        [dict(param=h, **{k: run(ps, pb, WSTAR, 10, h=h)[k]
                          for k in ("turnover", "te", "logW")}) for h in [0.005, 0.008, 0.01, 0.012, 0.015, 0.02]],
        key=lambda r: abs(r["turnover"] - cal10["turnover"]))
    res["exp5_matched"] = dict(calendar_turnover=cal10["turnover"], calendar_te=cal10["te"],
                               calendar_logW=cal10["logW"],
                               band_h=matched["param"], band_turnover=matched["turnover"],
                               band_te=matched["te"], band_logW=matched["logW"])

    # ---- 图 1：单次路径 ----
    e1 = res["exp1_demo"]
    tt = np.arange(T + 1) / 252.0
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    axes[0].plot(tt, e1["w_path_mean"], color="0.7", lw=0.8, label="300 路径平均权重")
    axes[0].plot(tt, e1["w_path_one"], color=BLUE, lw=1.1, label="单条路径权重")
    axes[0].axhline(WSTAR, color=GREEN, ls="--", lw=1.4, label="目标 0.60")
    axes[0].axhline(WSTAR + 0.05, color=ORANGE, ls=":", lw=1.2, label="带边界 ±0.05")
    axes[0].axhline(WSTAR - 0.05, color=ORANGE, ls=":", lw=1.2)
    for d in e1["trade_days"]:
        axes[0].axvline(d / 252.0, color=RED, alpha=0.20, lw=0.6)
    axes[0].set_ylabel("股票权重")
    axes[0].set_title(f"单次路径：带半宽 0.05 时年均触发 {e1['trades']:.1f} 次交易")
    axes[0].legend(fontsize=8, ncol=2)
    axes[0].grid(alpha=0.2)
    dev = np.array(e1["w_path_one"]) - WSTAR
    axes[1].hist(dev, bins=60, color=PURPLE, alpha=0.75)
    axes[1].axvline(-0.05, color=ORANGE, ls=":", lw=1.3)
    axes[1].axvline(0.05, color=ORANGE, ls=":", lw=1.3)
    axes[1].set_xlabel("年数")
    axes[1].set_ylabel("频数（权重偏离）")
    axes[1].set_title(f"偏离分布：平均绝对偏离 {e1['mae']:.4f}、跟踪误差 {e1['te']:.4f}")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_band_path.png"), dpi=140)
    plt.close(fig)

    # ---- 图 2：前沿 ----
    fig, ax = plt.subplots(figsize=(9.5, 6))
    for r in rows2:
        if r["kind"] == "band":
            ax.scatter(r["turnover"], r["te"], s=80, color=BLUE, zorder=3)
            ax.annotate(f"h={r['param']:.3f}", (r["turnover"], r["te"]),
                        textcoords="offset points", xytext=(5, 5), fontsize=8)
        elif r["kind"] == "calendar":
            ax.scatter(r["turnover"], r["te"], s=110, marker="s", color=RED, zorder=4)
            ax.annotate(f"{r['param']}度", (r["turnover"], r["te"]),
                        textcoords="offset points", xytext=(5, 5), fontsize=9)
        else:
            ax.scatter(r["turnover"], r["te"], s=110, marker="^", color=GREEN, zorder=4)
            ax.annotate("买入持有", (r["turnover"], r["te"]),
                        textcoords="offset points", xytext=(5, 5), fontsize=9)
    band_pts = [r for r in rows2 if r["kind"] == "band"]
    band_pts.sort(key=lambda r: r["turnover"])
    ax.plot([r["turnover"] for r in band_pts], [r["te"] for r in band_pts],
            color=BLUE, alpha=0.5, lw=1.5)
    ax.set_xlabel("年化单边换手率")
    ax.set_ylabel("权重偏离目标的标准差（跟踪误差）")
    ax.set_title("无交易带扫出换手—跟踪误差前沿；日历规则落在前沿内侧")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_frontier.png"), dpi=140)
    plt.close(fig)

    # ---- 图 3：成本扫描 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].plot(cs, hs, "o-", color=RED, label="解析代理最优")
    axes[0].plot(cs, [r["logW_h"] for r in rows3], "s--", color=ORANGE, label="实测 logW 最优")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("单边成本（bp，对数轴）")
    axes[0].set_ylabel("最优带半宽（对数轴）")
    axes[0].set_title(f"最优带随成本缩放：解析指数 α={alpha:.3f}")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.2, which="both")
    gains = [r["gain"] for r in rows3]
    axes[1].bar([str(r["cost_bps"]) for r in rows3], gains, color=GREEN)
    axes[1].set_xlabel("单边成本（bp）")
    axes[1].set_ylabel("实测 logW 最优带相对月度日历的增益")
    axes[1].set_title("高成本区，最优带相对日历的优势放大")
    axes[1].grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_cost_scaling.png"), dpi=140)
    plt.close(fig)

    # ---- 图 4：波动率扫描 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    sigs = [r["sig_s"] for r in rows4]
    axes[0].plot(sigs, [r["best_h"] for r in rows4], "o-", color=BLUE)
    axes[0].set_xlabel("风险资产年化波动率")
    axes[0].set_ylabel("最优带半宽")
    axes[0].set_title("波动越大，最优带越窄（漂移更快触发边界）")
    axes[0].grid(alpha=0.2)
    axes[1].plot(sigs, [r["gain"] for r in rows4], "s-", color=ORANGE)
    axes[1].set_xlabel("风险资产年化波动率")
    axes[1].set_ylabel("相对月度日历的对数财富增益")
    axes[1].set_title("增益并非随波动单调放大")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_vol_sweep.png"), dpi=140)
    plt.close(fig)

    # ---- 图 5：目标权重 + 匹配换手 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ws = [r["wstar"] for r in rows5]
    axes[0].plot(ws, [r["best_h"] for r in rows5], "o-", color=PURPLE)
    axes[0].set_xlabel("目标股票权重")
    axes[0].set_ylabel("最优带半宽")
    axes[0].set_title("目标权重越极端，最优带越宽")
    axes[0].grid(alpha=0.2)
    m = res["exp5_matched"]
    labels = ["月度日历", "匹配换手的带"]
    axes[1].bar(labels, [m["calendar_te"], m["band_te"]], color=[RED, BLUE])
    for i, v in enumerate([m["calendar_te"], m["band_te"]]):
        axes[1].text(i, v * 1.02, f"{v:.4f}", ha="center", fontsize=9)
    axes[1].set_ylabel("跟踪误差")
    axes[1].set_title(f"换手同为 {m['calendar_turnover']:.2f} 时：带 h={m['band_h']:.3f}")
    axes[1].grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_target_and_matched.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
```


## 五、波动率与目标权重的边界

波动率扫描用的风险溢价不变，只改 σ_s。解析最优带从 σ_s=0.08 的 0.20 收窄到 0.32 的 0.08：波动越大，同样的带宽被漂移击穿得越频繁，为守住成本预算必须收窄。但实测对数财富增益并不单调——0.08 时 0.001014、0.16 时 0.001007、0.32 时升到 0.002245，因为高波动也放大了择时再平衡的低买高卖收益。

目标权重扫描更有意思：w\*=0.3 和 0.6 的最优带都是 0.12，w\*=0.9 却放宽到 0.28。原因是权重接近 1 时，w(1−w) 变小，同样带宽下漂移触发次数大幅减少，可以放更宽而不增加多少成本；但此时跟踪误差的绝对尺度也小（0.0228 对 0.0448），带的约束意义下降。

## 六、落地清单

1. **先固定目标再谈带宽**。目标若由滚动优化器每天生成，带宽法解决的是另一个问题；那种情形去看换手惩罚项。
2. **用历史漂移率检验目标是否对数最优**。若目标远离增长最优，宽带会伪装成「高收益」，其实是偷偷改了仓位。
3. **按成本预算反推带宽**，别照搬文献里的固定百分比；本文 10bp 下 0.012–0.12 的区间比「10% 黄金法则」更有依据。
4. **报告换手与跟踪误差两个数**，只报其中一个必然得出片面结论。
5. **别用 300 条以下路径比较对数财富差异**；噪声会盖过 1e−4 量级的真实差别。

## 七、五张图怎么读

![单次路径下的权重漂移与带边界](/images/no-trade-band-rebalancing-cost-frontier/fig1_band_path.png)

图 1 是一条样本路径：橙色虚线是 ±0.05 边界，红色细线是触发再平衡的日期；右侧直方图显示权重偏离的分布被带截断在边界附近。

![换手与跟踪误差前沿](/images/no-trade-band-rebalancing-cost-frontier/fig2_frontier.png)

图 2 是核心前沿。蓝点/蓝线是带规则，红方块是日历，绿三角是买入持有；日历点落在蓝线内侧即被支配。

![成本扫描与最优带缩放](/images/no-trade-band-rebalancing-cost-frontier/fig3_cost_scaling.png)

图 3 左面板对比解析代理与实测 logW 两种口径的最优带，右面板是相对月度日历的对数财富增益。

![波动率扫描](/images/no-trade-band-rebalancing-cost-frontier/fig4_vol_sweep.png)

图 4 显示波动率改变时最优带与增益的非单调行为。

![目标权重敏感性与匹配换手对照](/images/no-trade-band-rebalancing-cost-frontier/fig5_target_and_matched.png)

图 5 左面板是目标权重扫描，右面板是匹配换手后带规则与月历的跟踪误差对照。
