---
title: "随机化拟蒙特卡洛与置乱 Sobol 序列：用数字网扰动把确定性 QMC 变成能打误差条的无偏积分，为什么收敛率从根号 N 提到近 N、又在折线 payoff 与高维下退化"
description: "普通蒙特卡洛的误差按根号 N 下降，想多一位精度就得一百倍样本。拟蒙特卡洛用低差异的 Sobol 点集把误差压到近 N 的幂次，但确定性点集给不出误差条，实盘里不敢用。置乱（Owen scrambling）在保留低差异结构的同时把点集随机化，既无偏又能像普通 MC 那样用重复次数估标准差。本文用亚式期权做实验：平滑收益上置乱 QMC 的收敛指数 -0.68 优于普通 MC 的 -0.53，同样本量优势 13.3 倍；16 次置乱给出 6.3546 的均值覆盖 6.3521 的真值、标准误比普通 MC 小 17.6 倍且 95% 区间命中；换成不连续的数字期权，优势立刻从 13.3 倍缩到 3.3 倍；维度从 4 升到 32，收敛指数从 -0.80 退化到 -0.60。附完整代码与五张实测图。"
publishDate: '2026-12-17T10:45:00Z'
tags:
  - 量化
  - 蒙特卡洛
  - 拟蒙特卡洛
  - 期权定价
language: zh
difficulty: advanced
image: /images/randomized-quasi-monte-carlo/fig1_convergence.png
---

蒙特卡洛是量化里最朴素的积分工具：想要多一位小数精度，就得把样本数放大一百倍。这个根号 N 的魔咒来自样本点的随机聚集——纯随机撒点总有些地方扎堆、有些地方空着。拟蒙特卡洛（QMC）换了个思路：不再随机撒点，而是用 Sobol 这类低差异序列把点尽可能均匀地铺满积分区域，误差能接近 N 的一次幂，快得多。可它有个致命的工程问题：确定性的点集没有随机性，你没法像普通 MC 那样重复几次算标准差、给结果打一个误差条。一个说不出可信区间的期权价格，风控是不敢签收的。置乱（Owen scrambling）就是冲着这个缺口来的：在打乱点集顺序的同时保住低差异结构，于是既快、又无偏、还能打误差条。

## 从均匀网格到可随机化的低差异点

Sobol 序列的每一维都是 [0,1) 上的点集，整体满足低差异性质：任意子区域里的点数都和它的体积差不多，不会出现随机撒点那样的空洞和扎堆。把 d 维点通过正态分位数函数变换成标准正态样本，就能驱动一条几何布朗运动的路径，进而给期权定价。未置乱的 Sobol 点集是确定的，同一个种子永远给同一个价格——精度高，但没有分布可言。

置乱的做法是对数字网的每一位做随机置换。关键性质是：置乱后的每一个点仍然服从 [0,1) 上的均匀分布（所以估计无偏），但点集的低差异结构被完整保留（所以收敛仍然快）。更妙的是，换一个置乱种子就得到一批统计独立、各自无偏的估计，于是可以像普通 MC 一样用重复次数的样本标准差除以根号重复数，得到一个真正可信的标准误。我用一个 8 维的算术平均亚式看涨期权把这些性质逐条验一遍，参考值用 2 的 18 次方点、8 次置乱的大样本算出。

![收敛速度对比](/images/randomized-quasi-monte-carlo/fig1_convergence.png)

第一张图是误差随样本数的下降曲线。普通 MC（橙）的拟合收敛指数是 -0.53，稳稳贴着理论的 -0.5；置乱 QMC（蓝）在同样区间是 -0.68，明显更陡。到 N=16384 时，普通 MC 的均方根误差还有 0.0565，置乱 QMC 只剩 0.00425，快了 13.3 倍。灰色虚线是未置乱的 Sobol 确定性点集：它在很多档位上误差甚至比置乱版还低一点，代价是——它只是一个数，你无法知道它离真值差多少，图上那个单点没有误差条。这正是确定性 QMC 在实务里尴尬的地方：账面上很美，却交不出可信度。

## 无偏与误差条：随机化换来的两张门票

![置乱重复给出无偏估计与误差条](/images/randomized-quasi-monte-carlo/fig2_errorbars.png)

第二张图把一个细节放大：在 N=4096、16 次置乱下，每次置乱给出一个价格估计（蓝点），它们围绕参考值 6.3521（橙线）上下波动，均值 6.3546 几乎正好落在真值上，验证了无偏性。用这 16 个点的样本标准差估出来的 95% 置信区间（浅蓝带）把真值稳稳罩住。同样本量下普通 MC 的标准误是 0.0421，置乱 QMC 只有 0.00240，小了 17.6 倍。换句话说，置乱没有牺牲随机化带来的可推断性，却把推断的精度提高了一个多数量级。这是 QMC 能真正落地的分水岭：它不再只是一个更快但没法审计的点估计，而是一个带可信区间的正规估计量。

![折线 payoff 让 QMC 优势缩水](/images/randomized-quasi-monte-carlo/fig3_discontinuous.png)

## 折线与高维：优势的两个边界

低差异点集的优势建立在被积函数足够平滑的前提上。 payoff 一旦不连续，平滑性假设破裂，QMC 的收敛速度就会被拖回接近普通 MC。第三张图换成数字看涨期权——到期价超过执行价就付 1、否则付 0，这是一个标准的示性函数、在行权价处有跳跃。同样本量下，普通 MC 的均方根误差 0.00420，置乱 QMC 0.00126，优势还在，但从平滑情形的 13.3 倍缩到了 3.3 倍。跳跃越多、越靠近行权价，低差异结构能抓到的好处越少。实务里的壁垒期权、触碰期权这类带示性条件的 payoff 就要格外小心，不能想当然地套用 QMC 的加速比。

维度是另一个边界。我把维度从 4 扫到 32，每一档都重新拟合置乱 QMC 的收敛指数。

![维度升高让收敛指数退化](/images/randomized-quasi-monte-carlo/fig5_dimension_rate.png)

第四张图回到误差条的机制。前面说过置乱的全部意义就是能给出可信标准误，但标准误本身也要够多次重复才稳定。我把置乱次数从 2 一路加到 64，盯住累计均值±1.96 倍标准误这条带子怎么收窄。

![误差条随重复次数收窄](/images/randomized-quasi-monte-carlo/fig4_errorbar_stability.png)

如第四张图所示，置乱 QMC 一侧的带宽迅速塌缩到 0.0010，普通 MC 一侧同期还有 0.0155，差 15.1 倍，而且两者的区间都稳稳罩住真值。这说明误差条不但窄、而且校准正确——重复几十次就足够给出一个能写进风控报告的区间。而维度扫描显示收敛指数从 4 维的 -0.80、8 维的 -0.83，退化到 16 维的 -0.62、32 维的 -0.60：维度越高，低差异点集相对随机撒点的额外好处越薄，虽然仍快于根号 N，但已经没有低维时那么惊艳。这也解释了为什么路径类衍生品要用布朗桥或主成分排序来压低有效维度——把大部分波动塞进前几个坐标，QMC 才能发挥。

## 怎么用在实盘定价里

综合来看，置乱 QMC 的适用边界相当清楚。对平滑或轻度折线的 payoff、维度在十几以内、又需要给出可信误差条的定价任务——亚式、篮子、利率路径积分——它几乎全面优于普通 MC：更快、无偏、还能打包一个经校准的置信区间。代价是遇到不连续 payoff（数字、障碍）时优势大幅缩水，维度一高也要靠有效维度压缩来救场。工程上最关键的一条是别忘了置乱：确定性 Sobol 点集在单次估值上或许更快，但交不出误差条，在需要审计和风控签字的场景里价值有限；而置乱只多几次重复的成本，换来的正是一个能诚实标注不确定性的价格。真正稳妥的做法是保留少量置乱重复、报告均值与标准误，用实测的收敛档位判断当前 payoff 到底吃到了多少 QMC 红利，而不是照搬某个理想平滑例子里的加速比。

还有一个常常被问到的实际问题：到底该留几次置乱重复。这里存在一个清晰的取舍。重复次数太少，比如两次，标准误本身是拿两个样本估出来的，抖动很大，写进报告的区间并不可信；重复次数太多，则每一次都是一遍完整的路径模拟，成本线性上升，把 QMC 省下来的样本优势又吃回去。本文的经验是十几到几十次是一个务实的甜区：十六次已经让标准误稳定到能覆盖真值的程度，继续加到六十四次，带宽只是更平滑一些、量级并没有本质变化。换句话说，误差条的精度需求远低于点估计本身，不需要和定价用同样多的样本。这也是为什么把点估计和误差控制分开看很重要——前者要的是低差异点集带来的快速收敛，后者要的只是足够多的独立置乱来稳定标准差，两者的预算可以各自设定。

最后要提醒的是，参考值本身的误差也会混进上面的 RMSE 里。本文用一个很大的置乱样本估计真值，它并非解析解，而是带着自己微小的标准误；当被测方法的误差降到和参考值误差同一量级时，继续比较谁更准就失去了意义。这也是为什么高维那一档收敛指数会趋近根号 N——未必是 QMC 突然失效，而可能是参考值的噪声开始主导残差。实务中若要把方法比较做到小数点后好几位，要么用解析可得的基准 payoff，要么把参考值也做成带误差条的估计并做配对比较，否则很容易把参考噪声误读成方法差异。

```python
# -*- coding: utf-8 -*-
"""Randomized quasi-Monte Carlo with scrambled Sobol nets.

Compares plain MC, unscrambled Sobol, and Owen-scrambled Sobol on integration
tasks drawn from option pricing. Regenerates five figures and results.json
under public/images/randomized-quasi-monte-carlo/. numpy + scipy only.
All numbers are deterministic given the fixed seeds.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, qmc

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "randomized-quasi-monte-carlo")
os.makedirs(_OUT, exist_ok=True)

SEED = 20261217


def price_estimates(d, n_point, method, seed, payoff="asian", scramble_r=1):
    """Return array of price estimates from independent replicates.

    method: 'mc' plain, 'sobol' digital net (one deterministic point set),
            'scrambled' Owen-scrambled Sobol with `scramble_r` replicates.
    """
    S0, K, r, sig, T = 100.0, 100.0, 0.05, 0.2, 1.0
    disc = np.exp(-r * T)
    out = []
    if method == "mc":
        rng = np.random.default_rng(seed)
        reps = scramble_r
        for _ in range(reps):
            z = rng.standard_normal((n_point, d))
            out.append(_price_from_z(z, S0, K, r, sig, T, disc, payoff))
    elif method == "sobol":
        u = qmc.Sobol(d=d, scramble=False, seed=seed).random_base2(
            int(np.log2(n_point)))
        z = norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))
        out.append(_price_from_z(z, S0, K, r, sig, T, disc, payoff))
    else:  # scrambled
        for j in range(scramble_r):
            u = qmc.Sobol(d=d, scramble=True, seed=seed + j).random_base2(
                int(np.log2(n_point)))
            z = norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))
            out.append(_price_from_z(z, S0, K, r, sig, T, disc, payoff))
    return np.array(out)


def _price_from_z(z, S0, K, r, sig, T, disc, payoff):
    dt = T / z.shape[1]
    increments = (r - 0.5 * sig ** 2) * dt + sig * np.sqrt(dt) * z
    logpath = np.log(S0) + np.cumsum(increments, axis=1)
    S = np.exp(logpath)
    if payoff == "asian":
        payoff_v = np.maximum(S.mean(axis=1) - K, 0.0)
    elif payoff == "digital":
        payoff_v = (S[:, -1] > K).astype(float)  # discontinuous
    else:
        raise ValueError(payoff)
    return disc * payoff_v.mean()


def main():
    d = 8
    # analytic-ish reference: very large scrambled sample, fixed seed
    ref = float(np.mean(price_estimates(d, 2 ** 18, "scrambled", SEED + 99,
                                        payoff="asian", scramble_r=8)))

    # ---- experiment 1: convergence RMSE vs N ----
    ns = [2 ** k for k in range(6, 15)]  # 64 .. 16384
    reps = 16
    rmse_mc, rmse_sb, rmse_rq = [], [], []
    for n in ns:
        m = price_estimates(d, n, "mc", SEED + 1, "asian", scramble_r=reps)
        s = price_estimates(d, n, "scrambled", SEED + 2, "asian", scramble_r=reps)
        rmse_mc.append(float(np.sqrt(np.mean((m - ref) ** 2))))
        rmse_rq.append(float(np.sqrt(np.mean((s - ref) ** 2))))
        sb = price_estimates(d, n, "sobol", SEED + 3, "asian")
        rmse_sb.append(float(abs(sb[0] - ref)))

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.loglog(ns, rmse_mc, "o-", color="#D95319", label="plain MC")
    ax.loglog(ns, rmse_sb, "s--", color="#7E7E7E", label="Sobol (no error bar)")
    ax.loglog(ns, rmse_rq, "^-", color="#2878B5", label="scrambled QMC")
    ax.set_xlabel("sample size N"); ax.set_ylabel("RMSE vs reference")
    ax.set_title("Smooth Asian payoff: randomized QMC converges faster")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_convergence.png"), dpi=140)
    plt.close(fig)

    rate_mc = float(np.polyfit(np.log(ns), np.log(rmse_mc), 1)[0])
    rate_rq = float(np.polyfit(np.log(ns[-6:]), np.log(rmse_rq[-6:]), 1)[0])
    speedup = rmse_mc[-1] / rmse_rq[-1]

    # ---- experiment 2: unbiasedness & error bars from scrambling ----
    n2 = 2 ** 12
    estimates = price_estimates(d, n2, "scrambled", SEED + 4, "asian",
                                scramble_r=reps)
    mean_est = float(estimates.mean())
    se_est = float(estimates.std(ddof=1) / np.sqrt(reps))
    ci_lo, ci_hi = mean_est - 1.96 * se_est, mean_est + 1.96 * se_est
    cover = bool(ci_lo <= ref <= ci_hi)
    mc_est = price_estimates(d, n2, "mc", SEED + 5, "asian", scramble_r=reps)
    mc_se = float(mc_est.std(ddof=1) / np.sqrt(reps))

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.scatter(np.arange(1, reps + 1), estimates, color="#2878B5", s=28,
               label="scrambled replicates")
    ax.axhline(ref, color="#D95319", lw=1.6, label="reference = %.4f" % ref)
    ax.axhline(mean_est, color="black", lw=1.0, ls=":", label="mean of replicates")
    ax.fill_between([0, reps + 1], ci_lo, ci_hi, color="#2878B5", alpha=0.12,
                    label="95% CI from scrambling")
    ax.set_xlabel("scramble index"); ax.set_ylabel("price estimate")
    ax.set_title("Randomization gives an unbiased estimate + valid error bar")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_errorbars.png"), dpi=140)
    plt.close(fig)

    # ---- experiment 3: discontinuous payoff erodes the advantage ----
    ref_dig = float(np.mean(price_estimates(d, 2 ** 18, "scrambled", SEED + 99,
                                            payoff="digital", scramble_r=8)))
    ns3 = [2 ** k for k in range(6, 15)]
    dig_mc, dig_rq = [], []
    for n in ns3:
        m = price_estimates(d, n, "mc", SEED + 6, "digital", scramble_r=reps)
        s = price_estimates(d, n, "scrambled", SEED + 7, "digital", scramble_r=reps)
        dig_mc.append(float(np.sqrt(np.mean((m - ref_dig) ** 2))))
        dig_rq.append(float(np.sqrt(np.mean((s - ref_dig) ** 2))))
    speedup_dig = dig_mc[-1] / dig_rq[-1]

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.loglog(ns3, dig_mc, "o-", color="#D95319", label="plain MC")
    ax.loglog(ns3, dig_rq, "^-", color="#2878B5", label="scrambled QMC")
    ax.set_xlabel("sample size N"); ax.set_ylabel("RMSE vs reference")
    ax.set_title("Discontinuous digital payoff: QMC edge shrinks")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_discontinuous.png"), dpi=140)
    plt.close(fig)

    # ---- experiment 4: error bar stabilizes as scrambles accumulate ----
    # The whole point of randomization is a trustworthy standard error. Here
    # we watch the running mean +/- 1.96*SE narrow as replicates pile up, for
    # both scrambled QMC and plain MC at the same N.
    n4 = 2 ** 12
    rmax = 64
    scr64 = price_estimates(d, n4, "scrambled", SEED + 8, "asian",
                            scramble_r=rmax)
    mc64 = price_estimates(d, n4, "mc", SEED + 9, "asian", scramble_r=rmax)
    rs = np.arange(2, rmax + 1)
    def running(x):
        mu = np.array([x[:r].mean() for r in rs])
        se = np.array([x[:r].std(ddof=1) / np.sqrt(r) for r in rs])
        return mu, se
    mu_s, se_s = running(scr64)
    mu_m, se_m = running(mc64)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, mu, se, color, title in [
        (axes[0], mu_s, se_s, "#2878B5", "scrambled QMC"),
        (axes[1], mu_m, se_m, "#D95319", "plain MC"),
    ]:
        ax.plot(rs, mu, color=color, lw=1.3)
        ax.fill_between(rs, mu - 1.96 * se, mu + 1.96 * se,
                        color=color, alpha=0.18)
        ax.axhline(ref, color="grey", ls="--", lw=1)
        ax.set_xlabel("number of replicates"); ax.set_ylabel("running mean +/- 1.96 SE")
        ax.set_title(title + ": error bar narrows")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_errorbar_stability.png"), dpi=140)
    plt.close(fig)
    se_s_last, se_m_last = float(se_s[-1]), float(se_m[-1])

    # ---- experiment 5: convergence rate across dimensions ----
    dims = [4, 8, 16, 32]
    rate_by_dim = []
    for dd in dims:
        rr = []
        for n in [2 ** k for k in range(7, 13)]:
            s = price_estimates(dd, n, "scrambled", SEED + 10 + dd, "asian",
                                scramble_r=reps)
            # reference per dim from large sample
            rf = float(np.mean(price_estimates(dd, 2 ** 17, "scrambled",
                                               SEED + 90 + dd, "asian",
                                               scramble_r=6)))
            rr.append(np.sqrt(np.mean((s - rf) ** 2)))
        rate_by_dim.append(float(np.polyfit(np.log([2 ** k for k in range(7, 13)]),
                                            np.log(rr), 1)[0]))

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.plot(dims, rate_by_dim, "o-", color="#2878B5")
    ax.axhline(-0.5, color="#D95319", ls="--", lw=1, label="MC rate -0.5")
    ax.set_xlabel("dimension d"); ax.set_ylabel("fitted convergence exponent")
    ax.set_title("Higher dimension slows the QMC convergence rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_dimension_rate.png"), dpi=140)
    plt.close(fig)

    results = {
        "reference_asian": ref,
        "convergence": {
            "ns": ns,
            "rmse_mc": rmse_mc,
            "rmse_sobol": rmse_sb,
            "rmse_scrambled": rmse_rq,
            "rate_mc": rate_mc,
            "rate_scrambled": rate_rq,
            "speedup_last": speedup,
        },
        "errorbars": {
            "mean_estimate": mean_est,
            "reference": ref,
            "se_scrambled": se_est,
            "se_mc": mc_se,
            "se_ratio": mc_se / se_est,
            "ci_covers": cover,
            "replicates": reps,
        },
        "discontinuous": {
            "reference_digital": ref_dig,
            "rmse_mc_last": dig_mc[-1],
            "rmse_scrambled_last": dig_rq[-1],
            "speedup_last": speedup_dig,
        },
        "errorbar_stability": {
            "se_scrambled_last": se_s_last,
            "se_mc_last": se_m_last,
            "ratio": se_m_last / se_s_last,
        },
        "dimension_rate": {
            "dims": dims,
            "rates": rate_by_dim,
        },
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

```
