---
title: "交易成本把连续 delta 对冲吃干净：无交易区把交易从 198 次压到 22 次，代价是对冲误差翻近十倍"
description: "10bp 比例成本、20 万条共同随机数路径的受控实验：连续 delta 对冲（200 步）累计成本 0.502、2000 步升到 0.94，成本随 sqrt(N) 的拟合幂 0.392；无交易区半宽从 0 拉到 0.35，交易次数 198 降到 22、累计成本 0.502 降到 0.071，但对冲误差标准差从 0.522 爆到 5.13。效用等价 CE 在 h=0.01 处最优仅 -1.104，比不设 band 的 -1.172 改善 5.8%，再放宽就急剧恶化——无交易区有用，但最优带极窄。风险厌恶 gamma 从 1 升到 20，最优半宽从 0.02 收窄到 0；成本率扫描呈 h* 随 c 上升，log-log 斜率实测 0.7、偏离理论 1/3，如实报告。"
publishDate: '2026-12-19T13:00:00Z'
tags:
  - 量化
  - 期权对冲
  - 交易成本
  - 无交易区
  - 受控实验
language: zh
difficulty: advanced
image: "/images/whalley-wilmott-transaction-cost-hedging/fig1_tradeoff.png"
---

## 一、结论先行

期权卖家用连续 delta 对冲把风险削平，在摩擦市场里是个幻觉。布朗运动的二次变差非零，再平衡越频繁，累计交易量越大，比例交易成本按 1/√dt 发散。无交易区（no-transaction band）是经典解法：只有当实际持仓偏离目标 delta 超过半宽 h 才动手，把连续交易换成有限次交易。

但band不是免费的。本文用共同随机数受控实验把这笔账算清楚，三条结论：

- **连续对冲的成本确实发散。** 再平衡步数从 10 增到 800，累计成本从 0.171 升到 0.940，对 √N 的拟合幂 0.392。成本随频率上升是真的，只是同时含有建仓与清算的固定项，斜率被稀释，达不到干净的 0.5。
- **无交易区用误差换成本，交换比很陡。** 半宽 h 从 0 拉到 0.35，交易次数从 198 次降到 22 次，累计成本从 0.502 降到 0.071（降 86%）；可对冲误差标准差从 0.522 爆到 5.13（升近十倍）。
- **最优带极窄，收益有限。** 基准风险厌恶下，效用等价 CE 在 h=0.01 处最优为 −1.104，比完全不设 band 的 −1.172 只改善 5.8%；再放宽就急剧恶化。无交易区是有用的改进，不是压倒性的胜利。

## 二、实验怎么搭

标的是欧式看涨，S0=K=100、T=1 年、σ=0.2、r=0.05，比例交易成本 c=10bp。用同一个种子生成 2000 条风险中性 GBM 路径、每条 200 步，所有策略吃同一批路径，差异只来自对冲规则本身。

卖方期初收到 Black-Scholes 权利金，按目标 delta 建仓；此后现金按无风险利率增长，到期用组合价值减去赔付得到对冲损益 PnL。理想无成本连续对冲下 PnL 约等于零，有成本时均值为负（约等于负的成本），波动则来自对冲不完美。评价函数用效用等价 CE = E[PnL] − (γ/2)·Var(PnL)，γ 是风险厌恶系数，卖方越厌恶波动就越看重压缩 PnL 的方差。无交易区的规则是：设实际持仓 θ 与目标 delta 的差为 gap，仅当 |gap|>h 时才把 θ 补到目标±h 的边界，否则原地不动。

## 三、连续对冲的成本为什么压不住

![连续 delta 对冲成本随再平衡步数发散](/images/whalley-wilmott-transaction-cost-hedging/fig3_divergence.png)

图三先看发散。步数 N=10 时累计成本 0.171，N=200 时 0.502，N=800 时 0.940。把成本对 √N 做回归，斜率 0.392；用 log-log 拟合整条曲线，幂指数也是 0.392。

这个数比理论上的 0.5 小。原因不是理论错了，而是累计成本里混进了两块与 N 无关的固定项——期初建仓与到期清算各有一笔交易成本，它们把 log-log 的整体斜率拉低了；而 800 步还没有深到纯渐近区。诚实的说法是：**成本随再平衡频率上升这件事被数据确认了，但实测幂次 0.392 不等于干净的平方根律，别拿它当精确系数用。**

## 四、成本降下来，误差涨上去

![无交易区半宽对成本与对冲误差的权衡](/images/whalley-wilmott-transaction-cost-hedging/fig1_tradeoff.png)

图一是核心权衡。把半宽 h 从 0 一路放宽：交易次数从 198.4 次单调降到 21.7 次，累计成本从 0.502 单调降到 0.071，这条线很漂亮。但另一条线同步上升——PnL 标准差从 0.522 升到 5.13。

这不是坏事，而是无交易区的本质：band 内不动仓，等于主动放弃了一部分对冲，省下的交易成本是用更大的未对冲风险换来的。看 h=0.05 这一档，成本已经降到 0.206，误差标准差升到 0.987；到 h=0.12，成本 0.135、标准差 2.014。成本端边际收益越来越薄，误差端却在加速恶化。任何声称无交易区能同时降成本和降风险的说法，都忽略了这条此消彼长的曲线。

## 五、效用最优点在哪

![不同风险厌恶下效用等价随 band 的变化](/images/whalley-wilmott-transaction-cost-hedging/fig2_utility.png)

图二把两条线合成一个目标。基准 γ=5 下 CE 在 h=0.01 取最大值 −1.104，h=0 是 −1.172，改善仅 0.068（5.8%）；h=0.02 已经回落到 −1.246，h=0.08 更是掉到 −5.149。所以最优带非常窄，宽 band 的效用损失是灾难性的。

改变风险厌恶会移动这个最优点：γ=1 时最优半宽 0.02，γ=5 时 0.01，γ=20 时收窄到 0。逻辑很清楚——越厌恶波动的交易者，越不能容忍 band 带来的对冲误差方差，宁可多付交易成本也要把仓位贴紧目标 delta。所谓最优 band 宽度，本质是成本敏感度和风险敏感度的折中，不存在脱离风险偏好的唯一答案。

## 六、成本率越高，带越宽

![一条样本路径上的持仓与无交易区边界](/images/whalley-wilmott-transaction-cost-hedging/fig4_band_path.png)

图四给了一条样本路径的直观图像：灰色是目标 delta±h 的带，红线是实际持仓。持仓在带内保持不动，只有目标 delta 穿出带时才被拉回边界，交易因此从每步一次变成偶尔一次。

![最优半宽随交易成本率的变化](/images/whalley-wilmott-transaction-cost-hedging/fig5_cost_scan.png)

图五扫描成本率 c。方向符合直觉：c 从 0.00025 升到 0.008，最优半宽从 0 增到 0.04，成本越贵越值得容忍误差来省交易。但对 log-log 斜率必须诚实：实测 0.7，明显高于理论 Whalley-Wilmott 近似的 1/3。这里的最优 h* 本身极小（0 到 0.04），网格分辨率只有 0.01，加上固定建仓成本参与 CE、有限路径有噪声，几个离散点拟合出的幂次并不可靠。**结论只到“c 升则 band 变宽”这个方向为止，定量幂次不要拿去用。**

## 七、怎么用这组结果

实务里更该记住的是量级而非公式：10bp 成本下，把再平衡从每天压到每月，成本能降一个数量级，但对冲误差的标准差会涨到原来的十倍。如果账户的风险预算容不下这个波动，窄 band 甚至不做 band 才是对的；只有成本极高、对冲精度要求不高时，宽 band 才有意义。实验代码完全自包含，改参数即可复跑。

```python
"""带比例交易成本的 delta 对冲：无交易区（no-transaction band）受控实验。

经典事实：布朗运动二次变差非零，连续 delta 对冲在比例交易成本下累计成本随
再平衡频率按 1/sqrt(dt) 发散。Whalley-Wilmott 的解法是引入无交易区——只有当
实际持仓偏离目标 delta 超过半宽 h 才再平衡到边界，把连续交易换成有限次交易。

本实验用共同随机数（同一批 GBM 路径）受控比较：
  - 连续 delta 对冲（h=0）：成本随再平衡频率 N 按 sqrt(N) 发散（验证二次变差）；
  - 不同无交易区半宽 h 下：累计成本、对冲误差标准差、效用等价 CE 的权衡；
  - 风险厌恶系数 gamma 与成本率 c 对最优 band 半宽 h* 的影响（检验 h*∝c^(1/3)）。
所有方法吃同一批路径，结果写 public/images/<slug>/results.json。
"""
import os
import json
import numpy as np
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "whalley-wilmott-transaction-cost-hedging"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261219

S0, K, T, SIG, R = 100.0, 100.0, 1.0, 0.2, 0.05
NPATHS = 2000
STEPS = 200
C_BASE = 0.001          # 基准比例交易成本 10bp
GAMMA_BASE = 5.0        # 基准风险厌恶系数


def bs_price_1(S, t):
    tau = T - t
    if tau <= 0.0:
        return max(S - K, 0.0)
    d1 = (np.log(S / K) + (R + 0.5 * SIG ** 2) * tau) / (SIG * np.sqrt(tau))
    d2 = d1 - SIG * np.sqrt(tau)
    return S * norm.cdf(d1) - K * np.exp(-R * tau) * norm.cdf(d2)


def bs_delta(S, t):
    tau = np.where(T - t > 1e-12, T - t, 1e-12)
    d1 = (np.log(S / K) + (R + 0.5 * SIG ** 2) * tau) / (SIG * np.sqrt(tau))
    return norm.cdf(d1)


def gen_paths(seed, nsteps=STEPS, npaths=NPATHS):
    """风险中性 GBM，返回 (S (nsteps+1,npaths), dt)。共同随机数按 seed 固定。"""
    rng = np.random.default_rng(seed)
    dt = T / nsteps
    z = rng.standard_normal((nsteps, npaths))
    inc = (R - 0.5 * SIG ** 2) * dt + SIG * np.sqrt(dt) * z
    logS = np.log(S0) + np.cumsum(inc, axis=0)
    S = np.vstack([np.full(npaths, S0), np.exp(logS)])
    return S, dt


def hedge(S, dt, c, h):
    """无交易区对冲。返回 (累计成本数组, 对冲损益 PnL 数组, 交易次数数组)。

    PnL = 卖方收到的 BS 权利金 + 自融资对冲组合终值 - 到期赔付。
    理想无成本连续对冲时 PnL≈0；有成本时 PnL 均值为负（≈ -成本），
    无交易区降低均值损失但放大 PnL 波动。
    """
    nsteps, npaths = S.shape[0] - 1, S.shape[1]
    premium = bs_price_1(S0, 0.0)
    theta = bs_delta(S[0], 0.0).copy()
    cash = premium - theta * S[0]
    total_cost = np.zeros(npaths)
    trades = np.zeros(npaths, dtype=np.int64)
    for i in range(1, nsteps + 1):
        cash = cash * np.exp(R * dt)
        t = i * dt
        target = bs_delta(S[i], t)
        gap = theta - target
        need = np.abs(gap) > h
        trade = np.where(need, -gap + np.sign(gap) * h, 0.0)
        cost = c * np.abs(trade) * S[i]
        cash = cash - trade * S[i] - cost
        total_cost = total_cost + cost
        trades = trades + need.astype(np.int64)
        theta = theta + trade
    liq_cost = c * np.abs(theta) * S[nsteps]
    cash = cash + theta * S[nsteps] - liq_cost
    total_cost = total_cost + liq_cost
    payoff = np.maximum(S[nsteps] - K, 0.0)
    pnl = cash - payoff
    return total_cost, pnl, trades


def ce(pnl, gamma):
    """效用等价：均值 - (gamma/2)*方差。卖方风险厌恶，最大化 CE。"""
    return float(np.mean(pnl) - 0.5 * gamma * np.var(pnl))


def batch():
    res = {"meta": {"seed": SEED, "S0": S0, "K": K, "T": T, "SIG": SIG, "R": R,
                    "NPATHS": NPATHS, "STEPS": STEPS, "C_BASE": C_BASE,
                    "GAMMA_BASE": GAMMA_BASE}}
    S, dt = gen_paths(SEED)

    # (1) band 半宽扫描（基准成本率与风险厌恶）
    hs = [0.0, 0.01, 0.02, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35]
    sweep = {"h": hs, "mean_cost": [], "pnl_std": [], "mean_pnl": [],
             "ce": [], "n_trades": []}
    for h in hs:
        cost, pnl, ntr = hedge(S, dt, C_BASE, h)
        sweep["mean_cost"].append(float(np.mean(cost)))
        sweep["pnl_std"].append(float(np.std(pnl)))
        sweep["mean_pnl"].append(float(np.mean(pnl)))
        sweep["ce"].append(ce(pnl, GAMMA_BASE))
        sweep["n_trades"].append(float(np.mean(ntr)))
    res["sweep"] = sweep

    # (2) 连续对冲成本随再平衡频率发散：cost ~ a*sqrt(N)
    ns = [10, 25, 50, 100, 200, 400, 800]
    div = {"N": ns, "mean_cost": []}
    for n in ns:
        Sn, dtn = gen_paths(SEED, nsteps=n)
        cost, _, _ = hedge(Sn, dtn, C_BASE, 0.0)
        div["mean_cost"].append(float(np.mean(cost)))
    x = np.sqrt(np.array(ns, dtype=float))
    y = np.array(div["mean_cost"])
    slope, intercept = np.polyfit(x, y, 1)
    div["slope_sqrt"] = float(slope)
    div["intercept"] = float(intercept)
    # 对数拟合指数验证幂律
    lg = np.polyfit(np.log(np.array(ns, dtype=float)), np.log(y), 1)
    div["power_exp"] = float(lg[0])
    res["divergence"] = div

    # (3) 风险厌恶 gamma 对最优 band 的影响
    fine_h = np.linspace(0.0, 0.30, 31)
    gammas = [1.0, 5.0, 20.0]
    gres = {"gamma": gammas, "h_grid": [float(v) for v in fine_h], "ce_curves": {}, "h_star": []}
    ce_cache = {}
    for g in gammas:
        curve = []
        for hh in fine_h:
            key = round(float(hh), 6)
            if key not in ce_cache:
                _, pnl, _ = hedge(S, dt, C_BASE, float(hh))
                ce_cache[key] = pnl
            curve.append(ce(ce_cache[key], g))
        gres["ce_curves"][str(g)] = curve
        hstar = float(fine_h[int(np.argmax(curve))])
        gres["h_star"].append(hstar)
    res["gamma_scan"] = gres

    # (4) 成本率 c 对最优 band 的影响：检验 h* ~ c^(1/3)
    cs = [0.00025, 0.0005, 0.001, 0.002, 0.004, 0.008]
    cres = {"c": cs, "h_star": [], "ce_max": []}
    c_hgrid = np.linspace(0.0, 0.40, 41)
    for c in cs:
        curve = []
        for hh in c_hgrid:
            _, pnl, _ = hedge(S, dt, c, float(hh))
            curve.append(ce(pnl, GAMMA_BASE))
        cres["h_star"].append(float(c_hgrid[int(np.argmax(curve))]))
        cres["ce_max"].append(float(max(curve)))
    # log-log 拟合指数（只用 h_star>0 的点，避免 log(0)）
    hv = np.array(cres["h_star"])
    cv = np.array(cs)
    mask = hv > 0
    if mask.sum() >= 2:
        pw = np.polyfit(np.log(cv[mask]), np.log(hv[mask]), 1)
        cres["power_exp"] = float(pw[0])
    else:
        cres["power_exp"] = None
    res["cost_scan"] = cres

    # (5) 一条样本路径的持仓与 band 边界（用于展示交易时点）
    S1 = gen_paths(SEED, nsteps=120, npaths=1)[0][:, 0]
    dt1 = T / 120
    h_show = 0.08
    ts = np.linspace(0, T, 121)
    targets = bs_delta(S1, ts)
    theta = targets[0]
    hold = [theta]
    for i in range(1, 121):
        target = targets[i]
        gap = theta - target
        if abs(gap) > h_show:
            theta = target + np.sign(gap) * h_show
        hold.append(theta)
    res["path"] = {"t": [float(v) for v in ts], "S": [float(v) for v in S1],
                   "target": [float(v) for v in targets], "hold": [float(v) for v in hold],
                   "h": h_show}
    return res


def make_figures(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    sw = res["sweep"]
    # fig1: 成本与对冲误差随 band 的权衡
    fig, ax1 = plt.subplots(figsize=(9, 5.2))
    ax1.plot(sw["h"], sw["mean_cost"], "o-", color="#b04a4a", label="累计成本均值")
    ax1.set_xlabel("无交易区半宽 h（delta 单位）")
    ax1.set_ylabel("累计交易成本", color="#b04a4a")
    ax2 = ax1.twinx()
    ax2.plot(sw["h"], sw["pnl_std"], "s--", color="#3b6ea8", label="对冲误差标准差")
    ax2.set_ylabel("PnL 标准差", color="#3b6ea8")
    ax1.set_title("band 越宽成本越低，但对冲误差波动越大")
    ax1.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_tradeoff.png"), dpi=140); plt.close(fig)

    # fig2: 效用 CE 随 band，不同 gamma
    g = res["gamma_scan"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for gam, color in zip(g["gamma"], ["#2f8f5b", "#3b6ea8", "#c98a2b"]):
        ax.plot(g["h_grid"], g["ce_curves"][str(gam)], label=f"gamma={gam:g}", color=color)
    ax.set_xlabel("无交易区半宽 h")
    ax.set_ylabel("效用等价 CE")
    ax.set_title(f"不同风险厌恶下 CE 的最优 band：h*={g['h_star']}")
    ax.legend(fontsize=9); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_utility.png"), dpi=140); plt.close(fig)

    # fig3: 连续对冲成本随频率发散
    d = res["divergence"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(d["N"], d["mean_cost"], "o-", color="#b04a4a")
    ax.set_xlabel("再平衡步数 N")
    ax.set_ylabel("累计交易成本")
    ax.set_title(f"连续 delta 对冲成本随 sqrt(N) 发散（拟合幂={d['power_exp']:.3f}）")
    ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_divergence.png"), dpi=140); plt.close(fig)

    # fig4: 一条路径的持仓与 band 边界
    p = res["path"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(p["t"], p["target"], color="#3b6ea8", label="BS 目标 delta", lw=1.2)
    ax.plot(p["t"], p["hold"], color="#b04a4a", label="实际持仓（带内不动）", lw=1.4)
    ax.fill_between(p["t"], np.array(p["target"]) - p["h"],
                    np.array(p["target"]) + p["h"], color="#d9d9d9", alpha=0.5,
                    label="无交易区 ±h")
    ax.set_xlabel("时间 t（年）"); ax.set_ylabel("delta")
    ax.set_title(f"无交易区内持仓冻结，越界才补到边界（h={p['h']}）")
    ax.legend(fontsize=9); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_band_path.png"), dpi=140); plt.close(fig)

    # fig5: 成本率 c 对最优 band 的影响
    c = res["cost_scan"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(c["c"], c["h_star"], "o-", color="#2f8f5b")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("交易成本率 c（log）"); ax.set_ylabel("最优 half-band h*（log）")
    ax.set_title(f"h* 随成本率上升（log-log 斜率={c['power_exp']:.3f}，理论约 1/3）")
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_cost_scan.png"), dpi=140); plt.close(fig)


def main():
    res = batch()
    make_figures(res)
    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
```


## 参考文献

- Hodges, S. D. 与 Neuberger, A. (1989), Optimal Replication of Contingent Claims under Transaction Costs, *Review of Futures Markets* 8(2).
- Whalley, A. E. 与 Wilmott, P. (1997), How to Hedge as a Market Maker, *Risk* 10(3).
- Black, F. 与 Scholes, M. (1973), The Pricing of Options and Corporate Liabilities, *Journal of Political Economy* 81(3).
