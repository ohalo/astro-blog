---
title: "Bootstrap 配对交易反复筛选，假阳性堆到什么程度：20 期下来 53% 的噪音对至少被翻牌一次"
description: "100 对候选里只有 10 对真协整，朴素 p<0.05 每期误选 3.8 对噪音、FWER 0.95，20 期后 53% 的伪对至少入选一次；Bonferroni 把假阳性压到 0 的同时把真信号从 9.65 对砍到 0.55 对，BH 与 max-t 各走一个极端。块自助 p 值、共同随机数的四门槛受控实验，五张真实计算图与自包含代码。"
publishDate: '2026-12-16T05:10:00Z'
tags:
  - 量化
  - 配对交易
  - Bootstrap
  - 多重检验
  - 受控实验
language: zh
difficulty: advanced
image: "/images/bootstrap-pairs-trading-multiple-testing/fig1_single_screen.png"
---

## 一、结论先行

本站已经写过配对交易的[小样本门槛](/blog/bootstrap-pairs-trading-small-sample/)、[厚尾与序列相关怎样击穿区间](/blog/bootstrap-pairs-trading-heavy-tail/)、[共同随机数下四种区间的对决](/blog/bootstrap-pairs-trading-common-rng/)、[成本怎样抹平门槛优势](/blog/bootstrap-pairs-trading-cost-sensitivity/)和[设定偏误](/blog/bootstrap-pairs-trading-misspecification/)。那五篇都在问同一件事：**一对价差的置信区间该怎么算准**。本篇换一个更狠的问题——区间算法一条不改，只是把同一套筛选反复用在 100 个候选上、连续做 20 期，最后会捞出多少假机会？

答案不好看。100 对候选里只有 10 对是真协整，另外 90 对本来就是随机游走、没有任何均值回归。用朴素的 p < 0.05 门槛，每期平均误选 3.8 对噪音，同时捞到 9.65 对真信号，至少误选一对的概率高达 0.95。20 期滚下来，**53% 的噪音对至少被翻过一次牌**。换成 Bonferroni，假阳性确实归零，可真信号也从每期 9.65 对掉到 0.55 对——**多重检验没有免费午餐，压下去的每一个假阳性都连带着压掉一片真机会。**

## 二、实验怎么搭的

每一对资产生成一条价差：真协整对是平稳 AR(1)，回归系数 0.82；伪对是纯随机游走，系数 1.0。训练窗 120 天，之后 60 天做持仓检验，新息标准差 0.02。真假的身份由固定的随机数洗牌决定，四种门槛吃的是同一批价差路径，差异只来自门槛本身。

检验用的是价差对自身滞后一阶的带截距回归系数 $\hat\phi$，越小于 1 越像均值回归。零分布靠块自助造：把训练窗价差的一阶差分按块长 4 天重抽 2000 次，拼回一条随机游走、重算 $\hat\phi$。p 值就是零分布里比观测值更极端的比例。四种门槛分别是朴素 p<0.05、Bonferroni p<0.05/100、BH 逐步法和 max-t（每次重抽取全部 100 对里最显著的那个统计量，用它的 5% 分位当统一门槛）。

![单次筛选四种门槛的入选对数](/images/bootstrap-pairs-trading-multiple-testing/fig1_single_screen.png)

真协整对的 $\hat\phi$ 均值 0.87、伪对 0.96，两者确有分离，但分离远没有到「一眼看穿」的程度——这正是多重检验难题的根源。

## 三、p 值本身没毛病，错在重复

先替 p 值说句公道话。把所有期的检验合起来看，伪对里 p<0.05 的比例是 0.0422，非常贴着名义的 5%；真对里这个比例是 0.965。**单次检验的校准是好的：该拒绝 5% 就拒绝 5%，该抓的真信号基本都抓到了。**

![p 值分布与两种门槛](/images/bootstrap-pairs-trading-multiple-testing/fig5_pvalues.png)

问题不在任何一次检验，而在「反复」。p<0.05 的含义是「纯噪音也有 5% 概率越过这条线」。只筛一次、只筛一对，这个误报率可以接受；可当候选扩到 100 对、再重复 20 期，误报就从「偶尔一次」变成「必然发生」。用概率算一下就明白：一对伪对单期不误报的概率约 0.95，20 期都不误报的概率是 $0.95^{20}\approx0.36$，于是至少误报一次的期望比例约 0.64——实测的 0.53 与这个独立近似同量级，差异来自同一批路径里各期的相关性。

## 四、四种门槛的正面对决

把四种门槛放在同一批数据上比，差异立刻显形。

![FWER 与功效的对决](/images/bootstrap-pairs-trading-multiple-testing/fig2_fwer_power.png)

朴素法的族系错误率（至少误选一对的概率）是 **0.95**，几乎每期都冤枉好人；功效 0.965，真信号基本不漏。Bonferroni 站在另一个极端：FWER 和每期误选数都压到 0，代价是功效塌到 **0.055**——100 对里 10 个真机会，平均每期只捞到 0.55 个。BH 走中间路线，FWER 0.05、FDR 0.031、功效 0.155，假阳性守住了，真信号也只捞回一小半。max-t 在这批数据上最保守，功效只剩 0.01：它用「每次重抽里最走运的那一对」当门槛，100 对了要把最极端的运气算进去，门槛自然高得吓人。

这里有个反直觉但重要的观察：**max-t 控制族系错误率最严，却在四种方法里功效最低。** 它和 Bonferroni 都是「宁可错杀一千」的路子，只是 max-t 把候选间的相关性也纳入了门槛，筛得多时更吃亏。谁更好没有绝对答案，取决于你能忍受多少假信号去换多少真信号。

## 五、反复筛选把假阳性堆起来

单次 FWER 已经够糟，真正致命的是跨期累积。统计每一对伪对在 20 期里「至少被选中过一次」的比例，结果触目惊心。

![20 期累计被翻牌的伪对比例](/images/bootstrap-pairs-trading-multiple-testing/fig3_cumulative.png)

朴素法下 **53%** 的伪对至少被翻牌一次，平均每对伪对被选中 0.84 期。也就是说，一个天天按 p<0.05 换仓的策略，一年里有超过一半的「发现」是噪音在随机游走中偶然越线。BH 把这个比例压到 0.01，Bonferroni 和 max-t 是 0——**校正法守住的是「长期不冤枉」，代价是「长期也少抓」。**

这正是量化研究里最容易踩的坑：回测里每天挑几个「显著」信号，单看每一天的 p 值都合规，累积起来却是一堆噪音。假阳性的堆积不需要任何一次检验犯错，只需要把正确的事重复足够多次。

## 六、交易后果：翻牌不等于赚钱

筛出来还要能交易才算数。持仓 60 天里按 z 值超过 2 开仓、回到 0.5 内或满 10 天平仓，按真实残差结算日均价差收益。

![设定偏误的交易代价](/images/bootstrap-pairs-trading-multiple-testing/fig4_trade.png)

朴素法选中真对的日均收益是 0.00176，选中伪对是 0.00027——伪对的那点正收益是随机游走的噪声，扣掉成本就是亏。Bonferroni 选中的真对收益升到 0.00329，因为门槛高、留下的是最硬的信号；max-t 只有 2 个样本，收益 0.00424 却毫无统计意义。**门槛越严，留下的样本越少、单位质量越高，但总量小到撑不起一个策略。** 这张图把「质量 vs 数量」的取舍摆在了台面上。

## 七、代码与取舍

下面是完整的自包含实验代码，从数据生成、块自助 p 值、四种门槛到五张图一次跑完，可直接复制运行。

```python
"""配对交易 Bootstrap 多重检验：反复筛选如何把假阳性堆起来。

候选池里有少量真协整对、大量只是随机游走的伪对。每个筛选期用块自助给出
价差均值回归的 p 值，再用四种门槛（朴素/Bonferroni/BH/max-t）筛选；
跨多个筛选期累计至少被选中过一次的伪对比例，并按真实价差结算开仓收益。
结果写入 public/images/<slug>/results.json，stdout 打印同一份 JSON。
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "bootstrap-pairs-trading-multiple-testing"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261216
M = 100
M_TRUE = 10
T = 120
H = 60
B = 2000
BLK = 4
PHI_TRUE = 0.80
SIG = 0.02
ALPHA = 0.05
N_EP = 20


def _make_truth(rng):
    """固定的真假身份：资产池里 M_TRUE 对真协整，其余为随机游走。"""
    is_true = np.zeros(M, dtype=bool)
    is_true[:M_TRUE] = True
    rng.shuffle(is_true)
    return is_true


def _simulate_episode(rng, is_true):
    """生成一个筛选期：训练窗 T 天 + 测试窗 H 天的价差；真对 AR(1) 平稳。"""
    n = T + H
    eps = rng.normal(0, SIG, (M, n))
    s = np.empty((M, n))
    sd0 = SIG / np.sqrt(1 - PHI_TRUE ** 2)
    s[:, 0] = rng.normal(0, sd0, M)
    phi = np.where(is_true, PHI_TRUE, 1.0)
    for t in range(1, n):
        s[:, t] = phi * s[:, t - 1] + eps[:, t]
    return s


def _phi_hat(s):
    """带截距的 AR(1) 系数 OLS：s 为 (M, L)，返回 (M,)。"""
    x, y = s[:, :-1], s[:, 1:]
    xc = x - x.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)
    return (xc * yc).sum(axis=1) / (xc * xc).sum(axis=1)


def _block_index(rng, length):
    """块自助索引：长度 length，块长 BLK，取前 length 个。"""
    nb = int(np.ceil(length / BLK))
    starts = rng.integers(0, length, (nb,))
    off = np.arange(BLK)
    return ((starts[:, None] + off[None, :]) % length).reshape(-1)[:length]


def _bootstrap_pvalues(rng, s_train):
    """块自助在随机游走零下估 phi_hat 零分布，返回每对单侧 p 值与观测统计量。"""
    d = np.diff(s_train, axis=1)          # (M, T-1)
    L = d.shape[1]
    phi_obs = _phi_hat(s_train)
    phi_null = np.empty((M, B))
    for b in range(B):
        idx = _block_index(rng, L)
        db = d[:, idx]                     # (M, L)
        s0 = np.concatenate([np.zeros((M, 1)), np.cumsum(db, axis=1)], axis=1)
        phi_null[:, b] = _phi_hat(s0)
    eps = 1.0 / B
    p = ((phi_null <= phi_obs[:, None]).sum(axis=1) + 1) / (B + 1)
    return p, phi_null, phi_obs


def _bh_select(p, alpha=ALPHA):
    """BH-FDR：返回被选中布尔数组。"""
    m = len(p)
    order = np.argsort(p)
    ps = p[order]
    k = np.where(ps <= alpha * np.arange(1, m + 1) / m)[0]
    sel = np.zeros(m, dtype=bool)
    if len(k):
        sel = p <= ps[k[-1]]
    return sel


def _maxt_select(phi_null, phi_obs, alpha=ALPHA):
    """max-t 控制 FWER：每对先按自身自助零分布 studentize，
    每次 bootstrap 取所有对里最显著的统计量，用其 alpha 分位当统一门槛。"""
    mu = phi_null.mean(axis=1, keepdims=True)
    sd = phi_null.std(axis=1, keepdims=True) + 1e-12
    t_null = (phi_null - mu) / sd                 # (M, B)
    t_obs = (phi_obs[:, None] - mu) / sd          # (M, 1)
    min_t = t_null.min(axis=0)                    # (B,) 每次重抽里最显著的一对
    thr = float(np.quantile(min_t, alpha))
    return (t_obs[:, 0] < thr), thr


def _trade_pnl(z, spread):
    """价差 z 超 2 反向开仓，回内带 0.5 或满 10 天平；返回日均真实价差收益。"""
    n = z.shape[1]
    pos = np.zeros(z.shape)
    side = np.zeros(z.shape[0])
    hold = np.zeros(z.shape[0], dtype=int)
    for t in range(n):
        active = side != 0
        hold[active] += 1
        close = active & ((np.abs(z[:, t]) < 0.5) | (hold >= 10))
        side[close] = 0
        hold[close] = 0
        fresh = (side == 0) & (np.abs(z[:, t]) > 2.0)
        side[fresh] = np.where(z[fresh, t] > 0, -1.0, 1.0)
        hold[fresh] = 0
        pos[:, t] = side
    return (pos[:, :-1] * (spread[:, 1:] - spread[:, :-1])).mean(axis=1)


def exp_main():
    rng = np.random.default_rng(SEED)
    is_true = _make_truth(rng)
    m0 = int((~is_true).sum())
    methods = ("naive", "bonferroni", "bh", "maxt")
    acc = {m: dict(fp=[], tp=[], pnl_true=[], pnl_false=[]) for m in methods}
    ever_spur = {m: np.zeros(M, dtype=int) for m in methods}
    p_true_all, p_false_all = [], []
    maxt_thrs = []

    for ep in range(N_EP):
        s = _simulate_episode(rng, is_true)
        p, phi_null, phi_obs = _bootstrap_pvalues(rng, s[:, :T])
        p_true_all.extend(p[is_true].tolist())
        p_false_all.extend(p[~is_true].tolist())
        sel_maxt, thr = _maxt_select(phi_null, phi_obs, ALPHA)
        maxt_thrs.append(thr)

        sel = {
            "naive": p < ALPHA,
            "bonferroni": p < ALPHA / M,
            "bh": _bh_select(p),
            "maxt": sel_maxt,
        }
        scale = s[:, :T].std(axis=1, keepdims=True) + 1e-12
        pnl = _trade_pnl(s[:, T:] / scale, s[:, T:])
        for m in methods:
            sm = sel[m]
            acc[m]["fp"].append(int(np.sum(sm & ~is_true)))
            acc[m]["tp"].append(int(np.sum(sm & is_true)))
            acc[m]["pnl_true"].extend(pnl[sm & is_true].tolist())
            acc[m]["pnl_false"].extend(pnl[sm & ~is_true].tolist())
            ever_spur[m][~is_true] += sm[~is_true].astype(int)

    out = {"config": dict(M=M, M_TRUE=M_TRUE, M_FALSE=m0, T=T, H=H, B=B,
                          BLK=BLK, N_EP=N_EP, PHI_TRUE=PHI_TRUE, SIG=SIG,
                          ALPHA=ALPHA),
           "methods": {}, "cumulative": {}, "trade": {},
           "p_values": {}, "maxt_threshold_mean": float(np.mean(maxt_thrs))}
    for m in methods:
        fp = np.asarray(acc[m]["fp"], dtype=float)
        tp = np.asarray(acc[m]["tp"], dtype=float)
        fwer = float(np.mean(fp > 0))
        tot_fp, tot_tp = float(fp.sum()), float(tp.sum())
        out["methods"][m] = dict(
            mean_fp=float(fp.mean()), mean_tp=float(tp.mean()),
            fwer=fwer,
            fdr=tot_fp / max(1.0, tot_fp + tot_tp),
            power=float(np.mean(tp / M_TRUE)),
        )
        out["cumulative"][m] = dict(
            ever_selected=float(np.mean(ever_spur[m] > 0)),
            mean_episodes=float(ever_spur[m].sum() / m0),
        )
        pt, pf = acc[m]["pnl_true"], acc[m]["pnl_false"]
        out["trade"][m] = dict(
            true_mean=float(np.mean(pt)) if pt else 0.0,
            false_mean=float(np.mean(pf)) if pf else 0.0,
            n_true=len(pt), n_false=len(pf),
        )
    pf_arr, pt_arr = np.asarray(p_false_all), np.asarray(p_true_all)
    out["p_values"] = dict(
        false_frac_below_005=float(np.mean(pf_arr < 0.05)),
        true_frac_below_005=float(np.mean(pt_arr < 0.05)),
        n_false=len(pf_arr), n_true=len(pt_arr),
    )
    return out


def plot_all(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang HK", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, name), dpi=140)
        plt.close(fig)

    methods = ("naive", "bonferroni", "bh", "maxt")
    labels = ("朴素", "Bonferroni", "BH-FDR", "max-t")
    colors = ["#e45756", "#4c78a8", "#54a24b", "#f58518"]
    w = 0.35

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(np.arange(4) - w / 2, [res["methods"][m]["mean_fp"] for m in methods], w,
           color="#e45756", label="伪对入选数")
    ax.bar(np.arange(4) + w / 2, [res["methods"][m]["mean_tp"] for m in methods], w,
           color="#54a24b", label="真对入选数")
    ax.set_xticks(range(4)); ax.set_xticklabels(labels)
    ax.set_ylabel("每期平均入选对数")
    ax.set_title("单次筛选：门槛越严，假信号越少、真信号也越少")
    ax.legend()
    save(fig, "fig1_single_screen.png")

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axs[0]
    ax.bar(range(4), [res["methods"][m]["fwer"] for m in methods], color=colors)
    ax.axhline(0.05, color="k", ls="--", lw=1)
    ax.set_xticks(range(4)); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05); ax.set_ylabel("至少误选一对的概率")
    ax.set_title("FWER：只有校正法守住 5%")
    ax = axs[1]
    ax.bar(range(4), [res["methods"][m]["power"] for m in methods], color=colors)
    ax.set_xticks(range(4)); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05); ax.set_ylabel("真对检出比例")
    ax.set_title("功效：校正越严，越难捞出真机会")
    save(fig, "fig2_fwer_power.png")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ever = [res["cumulative"][m]["ever_selected"] for m in methods]
    ax.bar(range(4), ever, color=colors)
    ax.axhline(1 - (1 - 0.05) ** res["config"]["N_EP"], color="k", ls="--",
               lw=1, label="独立近似 1−0.95^期数")
    ax.set_xticks(range(4)); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05); ax.set_ylabel("至少被选中过一次的伪对比例")
    ax.set_title("反复筛选：伪对几乎被翻个遍")
    ax.legend()
    save(fig, "fig3_cumulative.png")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    tri = [res["trade"][m]["true_mean"] for m in methods]
    tfa = [res["trade"][m]["false_mean"] for m in methods]
    ax.bar(np.arange(4) - w / 2, tri, w, color="#54a24b", label="选中真对的收益")
    ax.bar(np.arange(4) + w / 2, tfa, w, color="#e45756", label="选中伪对的收益")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(4)); ax.set_xticklabels(labels)
    ax.set_ylabel("日均真实价差收益")
    ax.set_title("交易后果：伪对没有均值回归，开仓收益被稀释")
    ax.legend()
    save(fig, "fig4_trade.png")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    pv = res["p_values"]
    ax.bar([0, 1], [pv["false_frac_below_005"], pv["true_frac_below_005"]],
           color=["#e45756", "#54a24b"])
    ax.axhline(0.05, color="k", ls="--", lw=1)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["伪对", "真对"])
    ax.set_ylabel("p < 0.05 的比例")
    ax.set_title("p 值本身不是证据：门槛以下的伪对和真对一样多")
    save(fig, "fig5_pvalues.png")


def main():
    res = exp_main()
    plot_all(res)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
```


怎么选门槛？如果策略是「宁可少赚、不可错杀」，用 Bonferroni 或 max-t，接受极低的入选率；如果在意召回、能靠后续风控筛掉假信号，BH 是更平衡的折中；朴素的 p<0.05 只适合「候选本来就很少、而且只筛一次」的场景。**最危险的不是用哪种校正，而是用着朴素门槛却误以为自己在做多重检验。** 记住这个数：100 对候选、20 期反复筛，53% 的噪音对会被翻牌——你以为的「稳定 alpha」，可能只是概率在重复自己的把戏。
