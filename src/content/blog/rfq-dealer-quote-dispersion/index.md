---
title: "RFQ 询价问几家才划算：报价离散度把最优价压低，信息泄漏却在第七家之后反噬"
description: "用一万两千次询价模拟拆解 RFQ 家数决策：报价离散度把八家最优卖价从高出中间价 0.1848 压到 0.0661，但每个知情做市商带来 0.03 的盘后冲击，低泄漏最优 12 家、中泄漏 7 家、高泄漏 3 家。离散度窄时最优只有 2 家，宽时升到 9 家。"
publishDate: '2026-12-09T22:20:00Z'
tags:
  - 量化
  - 交易执行
  - 微观结构
  - Python
language: zh
difficulty: advanced
image: /images/rfq-dealer-quote-dispersion/fig1_quote_dispersion.png
---

做市商询价是最朴素也最容易被做错的交易执行方式。买方按下按钮向若干家做市商同时发出请求，取其中最好的报价成交。直觉上问得越多，最好报价越好，几乎没有代价。但做市商不是静止的报价机器：看到询价的公司可能推断出客户的交易意图，先在银行间市场对冲，再把这部分成本体现在盘后价格上。于是最优家数是一个有内部解的优化问题，不是越大越好。本文用一个固定种子的模拟把三条力量放进同一张账：报价离散度带来的价格改善、被问询交易商的信息泄漏、以及客户紧迫程度对两者的放大。所有数字都由文末代码现场生成，不手算、不引用外部行情。

## 一、实验设定：报价由三部分组成

设标的中间价为 100，基准半价差 0.18。每家做市商的卖价等于中间价加基准半价差，再加三项扰动：长期偏紧程度服从标准差 0.035 的正态分布，单次报价噪声标准差 0.09，另有 30% 概率属于知情做市商、报价额外抬高 0.035。知情状态同时决定泄漏：询价盘后中间价上移 0.03 乘以被问到的知情做市商数量。每次询价从固定的 12 家名单中取前 n 家，重复 12000 次。这个设定刻意让报价离散度与信息泄漏同源：正是那些报得贵的知情做市商，把客户的方向泄露给市场。

![图1 单次询价的各家报价与离散度](/images/rfq-dealer-quote-dispersion/fig1_quote_dispersion.png)

单次询价里 8 家报价最高与最低之间相差 0.2225，颜色标出的知情做市商确实报得更贵。把家数从 1 加到 8，报价横截面的平均标准差从 0 升到 0.0880；一家客户拿到 8 家报价时，最优卖价相对中间价只剩 0.0661，而只问一家时是 0.1848。离散度本身是好事：它意味着有人会因库存或模型差异报出便宜价，询价就是在买这张彩票。

## 二、价格改善迅速递减，后五家只买到一成多

把最优报价相对基准半价差的超额记为改善量。问两家得到 -0.0519，问四家 -0.0776，问八家 -0.1139，问十二家 -0.1328。若把十二家的改善量当作满分，两家已经拿到 39.07%，四家拿到 58.46%，八家拿到 85.80%。从一家到四家，卖价从高出中间价 0.1848 降到 0.1024；从八家到十二家，只再降 0.0189。这个形状来自极值统计：从若干个近似正态的报价里取最小值，边际收益随家数近似按对数速度衰减，绝不是线性的。

![图2 最优报价改善与边际递减](/images/rfq-dealer-quote-dispersion/fig2_price_improvement.png)

执行台常见的话术是尽量多问几家，反正免费。统计上确实免费，但只有在报价之间独立且信息不外流时才成立。上面这组数字同时说明，如果把询价名单从四家扩到八家，多付的通信与操作成本换来的价格改善只有 0.0363，用基点衡量是 3.6 个基点。对一笔大单，这可能已经接近市场冲击的量级。

更进一步，极值改善的方差比均值更值得盯。名单越长，最优报价越依赖那家偶尔报出极端低价的做市商；如果这家做市商的报价来自过时的库存估计，成交后它可能在二级市场迅速回补，把价格推回去。模拟里把长期偏紧程度设成固定特征，恰好保留了这种可重复的赢家效应：同样的几家名单反复询价，赢家会集中而不是均匀轮换。实盘若观察到赢家高度集中，应当怀疑拿到的是库存倾销价而不是可持续的流动性。

## 三、把泄漏写进成本，最优家数变成内部解

每个知情做市商的盘后冲击系数取三档。低泄漏 0.010 时，最优家数是 12，即模拟区间的上界；中泄漏 0.030 时最优降到 7；高泄漏 0.060 时只剩 3。中泄漏情形下，最优家数的总成本是 -0.0454，而只问一家是 +0.0138，问满十二家反而回升到 -0.0244。高泄漏时更明显：十二家的总成本 +0.0839，已经比一家的 +0.0228 差了近三倍。

![图3 泄漏强度决定最优询价家数](/images/rfq-dealer-quote-dispersion/fig3_leakage_optimum.png)

这里要把两个量分开记账。报价改善是成交瞬间省下的价差，泄漏是成交之后标的向不利方向移动造成的机会成本。中泄漏下问十二家时，报价改善达到 -0.1328，但泄漏累计 0.1084，几乎把价格改善吃光。执行算法若只盯成交瞬间的价差改善，会系统性选到过长的询价名单；把盘后五分钟或二十分钟的中间价漂移并入绩效归因，结论才会翻转。

泄漏系数不是先验常数，必须从自家成交数据里估。做法是给每笔询价记录被问名单、成交价和成交后固定窗口的中间价变化，用变化量对知情代理变量回归；代理变量可以是做市商的历史成交占比，也可以是它在同类询价中的报价偏离。估计时要扣除市场整体的同期漂移，否则会把行情方向误记成信息泄漏。本实验把这一步压缩成已知参数，正是为了突出：最优家数对这个参数的敏感度远高于对报价噪声的敏感度。

## 四、离散度和紧迫度共同改写最优家数

报价离散度本身不是固定的。把单次报价噪声标准差分别设成 0.03、0.09、0.15，最优家数从 2 升到 7 再升到 9，相对只问一家的成本改善分别是 0.0163、0.0590、0.1405。离散度窄说明各家报价高度同质，多问没有彩票可买；离散度宽则值得把名单铺开。这个结果给出一个可操作的判定：先用历史询价数据估计同一批做市商的报价横截面标准差，再决定名单长度，而不是套用固定五家。

![图4 不同报价离散度下的成本曲线](/images/rfq-dealer-quote-dispersion/fig4_dispersion_regimes.png)

客户紧迫度从另一条路径生效。把知情概率从 0.10 提到 0.30 再提到 0.60，最优家数从 12 降到 7 再降到 3。正常情形下问八家平均会碰到 2.401 个知情做市商，泄漏成本 0.0720，几乎抵掉 -0.1139 的报价改善；加上盘后噪声后实测中间价漂移 0.0726，与理论泄漏 0.0720 对得上。急于成交的大单往往正是信息含量最高的单，此时缩短名单不是保守，而是省钱。

![图5 客户紧迫度与盘后中间价漂移](/images/rfq-dealer-quote-dispersion/fig5_urgency_posttrade.png)

## 边界与结论

这个实验把泄漏简化为知情做市商数量的线性函数，没有考虑多家做市商之间的信息串通、报价相关性随市场状态上升、以及大单拆单后的动态询价。它也没有区分现货与期权：期权询价还涉及隐含波动率曲面的泄漏，冲击可能更大。这里的最优家数是给定参数下的模拟结果，不是放之四海皆准的魔法数字。

可以带走三条结论。第一，价格改善递减极快，八家已经拿到约八成半的收益，后四家只买到剩下的一成多。第二，最优家数由泄漏强度主导，泄漏从中档升到高档时最优从 7 家掉到 3 家，只盯成交价的执行评价会完全看不出这笔损失。第三，名单长度应该随报价离散度上调、随客户紧迫度下调，先把这两个量从自家成交数据里估出来，再谈所谓最佳实践。

```python
# -*- coding: utf-8 -*-
"""RFQ dealer-selection experiment: quote dispersion, price improvement and information leakage.

Single deterministic data source for the article. Running it regenerates five
figures and results.json under public/images/rfq-dealer-quote-dispersion/.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "rfq-dealer-quote-dispersion")
os.makedirs(_OUT, exist_ok=True)

SEED = 20261210
N_RFQ = 12000
MAX_N = 12
MID = 100.0
BASE_HALF = 0.18
TIGHT_SD = 0.035
EPS_SD = 0.09
P_INFORMED = 0.30
INFORMED_WIDEN = 0.035
DELTA = 0.030
NS = np.arange(1, MAX_N + 1)

rng = np.random.default_rng(SEED)
dealer_tight = rng.normal(0.0, TIGHT_SD, MAX_N)
eps = rng.normal(0.0, EPS_SD, (N_RFQ, MAX_N))
informed = rng.random((N_RFQ, MAX_N)) < P_INFORMED
quotes = BASE_HALF + dealer_tight[None, :] + eps + INFORMED_WIDEN * informed


def metrics(n, delta=DELTA, informed_mask=None, quote_mat=None):
    im = informed if informed_mask is None else informed_mask
    qm = quotes if quote_mat is None else quote_mat
    best = np.min(qm[:, :n], axis=1)
    n_inf = np.sum(im[:, :n], axis=1)
    return {
        "dealers": int(n),
        "best_ask": float(np.mean(best)),
        "best_premium": float(np.mean(best - BASE_HALF)),
        "quote_dispersion": float(np.mean(np.std(qm[:, :n], axis=1, ddof=0))),
        "informed_count": float(np.mean(n_inf)),
        "leakage": float(delta * np.mean(n_inf)),
        "total_cost": float(np.mean(best - BASE_HALF) + delta * np.mean(n_inf)),
    }


def curve(delta=DELTA, informed_mask=None, quote_mat=None):
    return [metrics(int(n), delta, informed_mask, quote_mat) for n in NS]


def argmin_curve(rows):
    return int(rows[int(np.argmin([r["total_cost"] for r in rows]))]["dealers"])


def exp1_dispersion():
    single = metrics(1)
    eight = metrics(8)
    sample_quotes = quotes[0, :8]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].bar(np.arange(1, 9), sample_quotes,
                color=["#3b6ea8" if not informed[0, j] else "#b03a3a" for j in range(8)])
    axes[0].axhline(0.0, color="0.3", lw=0.8)
    axes[0].set_xlabel("Dealer index")
    axes[0].set_ylabel("Ask minus mid")
    axes[0].set_title("Quotes in one RFQ (red = informed)")
    axes[0].grid(alpha=0.2, axis="y")
    axes[1].plot(NS, [r["quote_dispersion"] for r in curve()], "o-", color="#3b6ea8")
    axes[1].set_xlabel("Dealers queried")
    axes[1].set_ylabel("Cross-dealer quote SD")
    axes[1].set_title("Dispersion grows with the panel")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_quote_dispersion.png"), dpi=150)
    plt.close(fig)
    return {"single_dealer_ask": single["best_ask"],
            "eight_dealer_ask": eight["best_ask"],
            "dispersion_n1": single["quote_dispersion"],
            "dispersion_n8": eight["quote_dispersion"],
            "sample_quote_spread": float(np.max(sample_quotes) - np.min(sample_quotes))}


def exp2_price_improvement():
    rows = curve()
    best_n12 = rows[-1]["best_premium"]
    fractions = [(r["best_premium"] / best_n12) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(NS, [r["best_premium"] for r in rows], "o-", color="#3b6ea8")
    axes[0].axhline(0.0, color="0.3", lw=0.8)
    axes[0].set_xlabel("Dealers queried")
    axes[0].set_ylabel("Best quote premium over base")
    axes[0].set_title("Diminishing price improvement")
    axes[0].grid(alpha=0.2)
    axes[1].plot(NS, fractions, "s--", color="#b03a3a")
    axes[1].set_xlabel("Dealers queried")
    axes[1].set_ylabel("Share of full improvement")
    axes[1].set_title("Most of the gain arrives early")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_price_improvement.png"), dpi=150)
    plt.close(fig)
    return {"best_premium_n2": rows[1]["best_premium"],
            "best_premium_n4": rows[3]["best_premium"],
            "best_premium_n8": rows[7]["best_premium"],
            "best_premium_n12": best_n12,
            "share_n2": fractions[1], "share_n4": fractions[3], "share_n8": fractions[7],
            "ask_n1": rows[0]["best_ask"], "ask_n4": rows[3]["best_ask"]}


def exp3_leakage_tradeoff():
    deltas = {"low": 0.010, "medium": DELTA, "high": 0.060}
    all_rows = {k: curve(delta=v) for k, v in deltas.items()}
    opts = {k: argmin_curve(v) for k, v in all_rows.items()}
    costs = {k: [r["total_cost"] for r in v] for k, v in all_rows.items()}
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for k, c in costs.items():
        ax.plot(NS, c, "o-", label=f"leakage {deltas[k]:.3f}/informed dealer")
    for k, n in opts.items():
        ax.axvline(n, color="0.6", ls=":", lw=1.0)
    ax.set_xlabel("Dealers queried")
    ax.set_ylabel("Best premium plus leakage")
    ax.set_title("Total execution cost has an interior optimum")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_leakage_optimum.png"), dpi=150)
    plt.close(fig)
    return {"delta": deltas, "optimal_dealers": opts,
            "cost_at_optimum": {k: all_rows[k][opts[k] - 1]["total_cost"] for k in deltas},
            "cost_n1": {k: costs[k][0] for k in deltas},
            "cost_n12": {k: costs[k][-1] for k in deltas},
            "premium_n1": all_rows["medium"][0]["best_premium"],
            "leakage_n12": all_rows["medium"][-1]["leakage"]}


def exp4_dispersion_regimes():
    sigmas = {"tight": 0.03, "normal": EPS_SD, "wide": 0.15}
    rows, opts = {}, {}
    for k, s in sigmas.items():
        q = BASE_HALF + dealer_tight[None, :] + rng.normal(0.0, s, (N_RFQ, MAX_N)) \
            + INFORMED_WIDEN * informed
        rows[k] = curve(quote_mat=q)
        opts[k] = argmin_curve(rows[k])
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for k, r in rows.items():
        ax.plot(NS, [x["total_cost"] for x in r], "o-", label=f"quote SD {sigmas[k]:.2f}")
    ax.set_xlabel("Dealers queried")
    ax.set_ylabel("Total cost")
    ax.set_title("Wider quote dispersion justifies a larger panel")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_dispersion_regimes.png"), dpi=150)
    plt.close(fig)
    return {"sigma": sigmas, "optimal_dealers": opts,
            "gain_vs_n1": {k: rows[k][0]["total_cost"] - rows[k][opts[k] - 1]["total_cost"]
                           for k in sigmas},
            "premium_n6_normal": rows["normal"][5]["best_premium"]}


def exp5_client_urgency():
    probs = {"calm": 0.10, "normal": P_INFORMED, "urgent": 0.60}
    rows, opts = {}, {}
    for k, p in probs.items():
        im = rng.random((N_RFQ, MAX_N)) < p
        rows[k] = curve(informed_mask=im)
        opts[k] = argmin_curve(rows[k])
    post_noise = rng.normal(0.0, 0.008, N_RFQ)
    drift_n8 = float(np.mean(DELTA * np.sum(informed[:, :8], axis=1) + post_noise))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for k, r in rows.items():
        axes[0].plot(NS, [x["total_cost"] for x in r], "o-", label=f"p(informed)={probs[k]:.2f}")
    axes[0].set_xlabel("Dealers queried")
    axes[0].set_ylabel("Total cost")
    axes[0].set_title("Urgency shortens the optimal panel")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.2)
    axes[1].bar(["n=1", "n=4", "n=8", "n=12"],
                [DELTA * rows["normal"][i - 1]["informed_count"] for i in (1, 4, 8, 12)],
                color="#b03a3a")
    axes[1].set_ylabel("Expected post-trade mid drift")
    axes[1].set_title("Leakage grows almost linearly")
    axes[1].grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_urgency_posttrade.png"), dpi=150)
    plt.close(fig)
    return {"p_informed": probs, "optimal_dealers": opts,
            "leakage_n8_normal": rows["normal"][7]["leakage"],
            "premium_n8_normal": rows["normal"][7]["best_premium"],
            "posttrade_drift_n8": drift_n8,
            "informed_count_n8": rows["normal"][7]["informed_count"]}


def main():
    results = {
        "exp1_dispersion": exp1_dispersion(),
        "exp2_price_improvement": exp2_price_improvement(),
        "exp3_leakage_tradeoff": exp3_leakage_tradeoff(),
        "exp4_dispersion_regimes": exp4_dispersion_regimes(),
        "exp5_client_urgency": exp5_client_urgency(),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```

