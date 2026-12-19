---
title: "Bootstrap 做配对交易，换把尺子排序就变：真正不稳的不是抽样，是你选的度量"
description: "60 对候选里 30 对真协整、30 对伪协整，把两类价差的宽度刻意调到几乎一样（0.471 对 0.437），看五种距离度量谁真能把可交易的对挑到前面。按价差宽窄或相关系数排序，top-10 里真协整只占 0.2 和 0.4；按 ADF、Hurst、半衰期排序是 1.0。但 block bootstrap 重抽样下同一把尺子的排序相当稳：秩相关 0.8007、top-10 保留率 0.799。所以排序的全部不确定性来自研究者选哪把尺子，不是数据噪声。用真残差结算，平稳性尺子 top-1 净收益 3.04%，宽窄尺子 -0.28%。换个度量就等于换了个策略，而 bootstrap 不会替你做这个选择。五张真实计算图与自包含代码。"
publishDate: '2026-12-19T00:10:00Z'
tags:
  - 量化
  - 配对交易
  - Bootstrap
  - 稳健性
  - 受控实验
language: zh
difficulty: advanced
image: "/images/bootstrap-pairs-trading-robustness/fig1_precision.png"
---

## 一、结论先行

配对交易选对子的第一步，是给所有候选对排序。排的依据五花八门：价差窄的、相关系数高的、协整检验显著的、半衰期短的。直觉上大家默认这些尺子大同小异，换一把只是细节调整。本文用一个真值完全已知的受控实验，把这个默认假设拆开看。

结论有三条，而且第一条就反直觉：

- **换尺子，排序天差地别。** 按价差波动率排，top-10 里真协整对只占 20%；按相关系数的绝对值排占 40%；按 ADF、Hurst 或半衰期排，都是 100%。三把平稳性尺子与宽窄尺子的秩相关分别只有 0.201 和 0.019——基本是各排各的。
- **但同一把尺子内部，bootstrap 重抽样其实很稳。** 对残差做 block bootstrap 重估 199 次，排序与原始排序的平均秩相关 0.8007，原始 top-10 里平均有 79.9% 在重抽样后仍留在 top-10。也就是说，真正让结论翻天的不是抽样噪声，而是研究者一开始选了哪把尺子。
- **排序选错，真金白银跟着错。** 用拟合残差开仓、用真残差结算，平稳性尺子选出的 top-1 配对净收益 3.04%，宽窄尺子 -0.28%。这里的关键设计是两类价差的宽度被刻意调成几乎相同（真协 0.471、伪协 0.437），所以"选窄的"根本占不到便宜。

一句话：**bootstrap 能量化一把尺子的抽样误差，却无法告诉你该选哪把尺子——而后者才是决定策略生死的那一步。**

## 二、实验为什么这样搭

60 对候选股票对，前 30 对是真协整：价差 $e_t$ 是一阶自回归的平稳过程，$\phi$ 取 0.70、0.85、0.95 三档，真的会均值回归。后 30 对是伪协整：两条各自独立的随机游走，价差没有任何回归倾向。

这里有一个刻意的设计。伪协对的随机游走步长被标定到 0.09，使得它去趋势后的残差宽度落在 0.437，和真协对的 0.471 几乎重合。这一步很重要：如果伪协的价差明显更宽，那么"选窄的"这把尺子看起来就会有效，实验结论会被 DGP 的参数选择污染。把宽度拉平之后，任何单看"价差窄不窄"的方法都失去信息优势，只能靠检验平稳性。

五种度量全部只用数据、不看标签：

1. 残差标准差 $\text{std}(e)$，越小越"紧"；
2. 价格水平相关系数绝对值 $|\rho|$；
3. ADF 检验统计量，对 $\Delta e_t=a+b\,e_{t-1}+c\,\Delta e_{t-1}$ 做最小二乘，取 $b$ 的 t 值，越负越平稳；
4. R/S 估计的 Hurst 指数，小于 0.5 偏均值回归；
5. AR(1) 拟合出的半衰期 $-\ln 2/\ln\hat\phi$，越短回归越快。

所有度量统一成"分数越大越像真协整"，再对 60 对排序。评价尺子是 precision@k（top-k 里真协对的比例）、度量间的 Spearman 秩相关、block bootstrap 下的排序稳定性，以及按真残差结算的实际净收益。

## 三、哪些尺子真能把好的挑到前面

![各度量的 precision@k](/images/bootstrap-pairs-trading-robustness/fig1_precision.png)

图一是最直白的结果。k=10 时，残差标准差和绝对相关的 precision 分别是 0.2 和 0.4，接近甚至低于随机基线（30/60=0.5）。三种平稳性度量清一色 1.0——top-10 全是真协整对。k=5 时刻画更尖锐：宽窄和相关都是 0.2，平稳性三兄弟仍是满分的 1.0。

随着 k 放大到 20，平稳性度量的 precision 回落到 0.8 到 0.95，这是因为真协对总共只有 30 对，扩展到 20 个名额时开始掺入伪对；但宽窄和相关依旧在 0.2 到 0.3 徘徊，始终没有辨别力。

按宽度排序甚至略差于随机，原因在 DGP 里就埋下了：真协对的平稳波动是持续抖动的，累积出来的样本标准差反而略大于短程随机游走去趋势后的残差。这不是笔误，而是一个常见陷阱——平稳不等于窄，均值回归的代价就是来回穿越均值，样本上的"宽度"未必小。

## 四、换个尺子，排序还剩多少一致

![五种度量的秩相关热力图](/images/bootstrap-pairs-trading-robustness/fig2_rank_corr.png)

图二是五种度量的两两 Spearman 秩相关。残差标准差与绝对相关之间相关 0.506，算是同一类"看形状"的尺子；它们与 ADF 的相关分别是 0.201 和 0.019。也就是说，你按"价差窄、相关高"排出来的名单，和按"真的会回归"排出来的名单，几乎是两份互不相干的榜单。

平稳性三兄弟彼此高度一致（图中左上角到右下角的深蓝区块），这说明如果研究者一开始就选对类别，选哪一把平稳性尺子差别不大。真正致命的分叉发生在类别之间：选宽窄/相关，还是选平稳性检验。这个决定没有统计量能替你做，它来自你对策略经济机制的理解——配对交易赚的是回归的钱，不是赚价差窄的钱。

## 五、bootstrap：同一把尺子很稳，跨尺子才乱

![bootstrap 下 top-10 的保留比例](/images/bootstrap-pairs-trading-robustness/fig3_boot_stability.png)

这是全文最想强调的一张图。对每对的残差做块长 12 的 block bootstrap，重估 ADF 分数 199 次，再看原始 top-10 的候选在每次重抽样里有多大比例仍留在 top-10。绿色柱是真协对、红色柱是伪对，平均保留率 0.799，整体排序的秩相关 0.8007。

换句话说，ADF 这把尺子的抽样误差并不大——换一批同样的历史数据重抽，入选名单八成不变。如果 bootstrap 是你的全部稳健性工具，你会得出"排序很稳，策略可靠"的结论。但这个结论只对"你已经选对尺子"这件事成立。换到宽窄尺子，同一批数据立刻排出一份截然不同、且毫无预测力的榜单，而 bootstrap 对这把错尺子同样会给出"排序很稳"的结果。

**bootstrap 检验的是估计的稳定性，不是设定的正确性。** 一把系统性错误的尺子，可以稳定地给出错误答案。

## 六、真金白银：结算用真残差

![各度量选出组合的真实净收益](/images/bootstrap-pairs-trading-robustness/fig4_trade_pnl.png)

光看 precision 还不够，排序最终要落到收益上。对每对候选，用训练窗估出的 beta 构造价差，当价差偏离两倍标准差时开均值回归仓位；关键在于结算用真残差 $u_t$ 的变动，而不是拟合残差自己的变动——后者会自我实现，把任何方法都包装得能赚钱。成本按 10bp 单边扣。

图四显示，ADF 尺子选出的 top-1 净收益 3.04%，半衰期尺子 1.80%，Hurst 尺子 1.80%；宽窄尺子 -0.28%，相关尺子 -0.17%。随着 k 增大到 20，平稳性尺子的收益摊薄到 1.45% 左右，宽窄和相关依旧贴着零线上下。选得准，才赚得到；precision 和实际收益在这里是一一对应的。

## 七、真伪到底差在哪

![真伪协整的 ADF 分布](/images/bootstrap-pairs-trading-robustness/fig5_separation.png)

最后一张图回答"平稳性尺子凭什么有效"。真协对的 ADF t 值均值 -4.216，伪协对 -1.871，两组分布明显错开；真协对标准差 1.594，伪协对 0.848。而它们的价差宽度均值是 0.471 对 0.437，几乎重合。ADF 抓住的是"偏离后会不会回来"这个动态特征，宽度量的只是"偏离了多远"这个静态特征——后者对可交易性没有信息。

## 八、可复现的完整代码

```python
"""配对交易距离度量的稳健性受控实验：换个"尺子"，排序就变。

真值完全已知：60 对候选里前 30 对是真协整（价差 AR(1) 平稳、真的均值回归），
后 30 对是伪协整（两条独立随机游走、价差无回归）。两者残差的无条件波动被
刻意调到同一量级，让"单看价差宽窄"这把常用尺子失灵。
同一批价格上算五种距离/质量度量，比较：
  - 谁更会把真协整排在前面（precision@k）；
  - 度量之间的秩相关（换尺子排序变不变）；
  - block bootstrap 下 top-k 排序的稳定性；
  - 用各度量选出的配对按真残差结算的真实净收益（绝不拿拟合残差自我实现）。
所有方法吃同一份数据、同一套结算口径；结果写 public/images/<slug>/results.json。
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "bootstrap-pairs-trading-robustness"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261219
N = 60            # 候选对数（30 真 / 30 伪）
T = 240           # 天数
N_TRUE = 30
B = 199           # bootstrap 次数
BLOCK = 12        # block bootstrap 块长
K = 10            # top-k
COST_BP = 10.0    # 每单位换手成本（bp）


def adf_t(e):
    """简化 ADF：Δe_t = a + b*e_{t-1} + c*Δe_{t-1}，返回 b 的 t 值。越负越平稳。"""
    de = np.diff(e)          # 长度 T-1，索引 j 对应 e[j+1]-e[j]
    elag = e[:-1]            # e[j]，与 de[j] 对齐
    y = de[1:]
    X = np.column_stack([np.ones(len(y)), elag[1:], de[:-1]])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    n, k = X.shape
    s2 = resid @ resid / (n - k)
    cov = s2 * np.linalg.inv(X.T @ X)
    return float(coef[1] / np.sqrt(max(cov[1, 1], 1e-18)))


def hurst_rs(x):
    """R/S 估计 Hurst：<0.5 均值回归，≈0.5 随机游走。"""
    n = len(x)
    lags = [l for l in (8, 16, 32, 64, 128) if l < n // 2]
    taus, rs = [], []
    for lag in lags:
        chunks = n // lag
        if chunks < 2:
            continue
        resh = x[:chunks * lag].reshape(chunks, lag)
        dev = np.cumsum(resh - resh.mean(axis=1, keepdims=True), axis=1)
        R = dev.max(axis=1) - dev.min(axis=1)
        S = resh.std(axis=1)
        valid = S > 1e-12
        if valid.sum() < 2:
            continue
        rs.append(float((R[valid] / S[valid]).mean()))
        taus.append(lag)
    if len(taus) < 2:
        return 0.5
    return float(np.polyfit(np.log(taus), np.log(rs), 1)[0])


def ar1_halflife(e):
    x, y = e[:-1], e[1:]
    x, y = x - x.mean(), y - y.mean()
    phi = float((x @ y) / (x @ x))
    if phi <= 0 or phi >= 1:
        return 1e4
    return float(-np.log(2) / np.log(phi))


def generate(seed):
    rng = np.random.default_rng(seed)
    xs, ys, us, flags = [], [], [], []
    for i in range(N):
        x = 100.0 + np.cumsum(rng.normal(0, 0.15, T))
        beta = rng.uniform(0.6, 1.4)
        if i < N_TRUE:
            phi = float(rng.choice([0.70, 0.85, 0.95]))
            u = np.empty(T)
            u[0] = rng.normal(0, 0.5)
            innov = rng.normal(0, 0.5 * np.sqrt(1 - phi ** 2), T)
            for t in range(1, T):
                u[t] = phi * u[t - 1] + innov[t]
            flag = True
        else:
            u = np.cumsum(rng.normal(0, 0.09, T))    # 随机游走，无回归；步长调到与真协残差同量级
            flag = False
        y = beta * x + u + rng.normal(0, 0.02, T)
        xs.append(x); ys.append(y); us.append(u); flags.append(flag)
    return xs, ys, us, np.array(flags)


def measures(xs, ys):
    raw = {k: [] for k in ("resid_std", "abs_corr", "adf_t", "hurst", "half_life")}
    betas, errs = [], []
    for x, y in zip(xs, ys):
        xc, yc = x - x.mean(), y - y.mean()
        beta = float((xc @ yc) / (xc @ xc))
        e = y - (y.mean() + beta * (x - x.mean()))
        betas.append(beta); errs.append(e)
        raw["resid_std"].append(float(e.std()))
        raw["abs_corr"].append(float(abs(np.corrcoef(x, y)[0, 1])))
        raw["adf_t"].append(adf_t(e))
        raw["hurst"].append(hurst_rs(e))
        raw["half_life"].append(ar1_halflife(e))
    return raw, np.array(betas), errs


METRICS = ("resid_std", "abs_corr", "adf_t", "hurst", "half_life")


def to_score(raw):
    """统一成 score 越大越像真协整。"""
    return {
        "resid_std": -np.array(raw["resid_std"]),
        "abs_corr": np.array(raw["abs_corr"]),
        "adf_t": -np.array(raw["adf_t"]),
        "hurst": -np.array(raw["hurst"]),
        "half_life": -np.minimum(np.array(raw["half_life"]), 1e4),
    }


def rankdata(a):
    order = np.argsort(a, kind="stable")
    r = np.empty(len(a), float)
    r[order] = np.arange(len(a), dtype=float)
    return r


def spearman(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def precision_at_k(score, flags, k):
    order = np.argsort(-score)
    return float(flags[order[:k]].mean())


def settle(order, k, errs, us, cost_bp):
    """按候选顺序选 top-k 对做均值回归，信号用拟合残差、结算用真残差变动。"""
    total = 0.0
    for idx in order[:k]:
        e, u = errs[idx], us[idx]
        thr = 2.0 * e.std()
        pos = 0
        pnl = 0.0
        turn = 0.0
        for t in range(len(e) - 1):
            if e[t] > thr:
                target = -1
            elif e[t] < -thr:
                target = 1
            else:
                target = 0
            turn += abs(target - pos)
            pos = target
            pnl += pos * (u[t + 1] - u[t]) / 100.0
        pnl -= cost_bp * 1e-4 * turn
        total += pnl
    return float(total / k)


def batch():
    xs, ys, us, flags = generate(SEED)
    raw, betas, errs = measures(xs, ys)
    scores = to_score(raw)

    # exp1: precision@k
    ks = [5, 10, 15, 20]
    prec = {}
    for m in METRICS:
        prec[m] = {str(k): precision_at_k(scores[m], flags, k) for k in ks}

    # exp2: 度量间秩相关
    rho = {}
    for a in METRICS:
        rho[a] = {b: spearman(scores[a], scores[b]) for b in METRICS}

    # exp3: block bootstrap 下 adf 尺度的排序稳定性
    brng = np.random.default_rng(SEED + 7777)
    base = scores["adf_t"]
    order0 = np.argsort(-base)
    top0 = set(order0[:K].tolist())
    kept = {int(i): 0 for i in top0}
    rank_cors = []
    sd_across = []
    for b in range(B):
        sb = np.empty(N)
        for i, e in enumerate(errs):
            starts = brng.integers(0, T - BLOCK + 1, int(np.ceil(T / BLOCK)))
            eb = np.concatenate([e[s:s + BLOCK] for s in starts])[:T]
            sb[i] = -adf_t(eb)
        ob = np.argsort(-sb)
        topb = set(ob[:K].tolist())
        for i in top0:
            if i in topb:
                kept[int(i)] += 1
        rank_cors.append(spearman(base, sb))
        sd_across.append(float(sb.std()))
    stability = {str(i): kept[i] / B for i, _ in kept.items()}
    boot_summary = dict(
        mean_rank_corr=float(np.mean(rank_cors)),
        mean_topk_retained=float(np.mean(list(stability.values()))),
        mean_measure_sd=float(np.mean(sd_across)),
    )

    # exp4: 各度量选 top-k 的真实净收益（真残差结算）
    k_scan = [1, 3, 5, 10, 15, 20]
    trade = {}
    for m in METRICS:
        order = np.argsort(-scores[m])
        trade[m] = {str(k): settle(order, k, errs, us, COST_BP) for k in k_scan}

    # exp5: 真/伪对在最有用尺子(adf)上的分布分离度
    adf_true = np.array(raw["adf_t"])[flags]
    adf_false = np.array(raw["adf_t"])[~flags]
    separation = dict(
        adf_true=adf_true.tolist(),
        adf_false=adf_false.tolist(),
        true_mean=float(np.mean(adf_true)),
        false_mean=float(np.mean(adf_false)),
        true_sd=float(np.std(adf_true)),
        false_sd=float(np.std(adf_false)),
        corr_std_true=float(np.mean(np.array(raw["resid_std"])[flags])),
        corr_std_false=float(np.mean(np.array(raw["resid_std"])[~flags])),
    )

    return dict(
        precision=prec,
        rank_corr=rho,
        boot_stability=stability,
        boot_summary=boot_summary,
        trade=trade,
        separation=separation,
        meta=dict(N=N, T=T, N_TRUE=N_TRUE, B=B, BLOCK=BLOCK, K=K,
                  COST_BP=COST_BP, seed=SEED,
                  metrics=list(METRICS)),
    )


def make_figures(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    colors = {"resid_std": "#b04a4a", "abs_corr": "#c98a2b", "adf_t": "#2f8f5b",
              "hurst": "#3b6ea8", "half_life": "#7a5aa8"}

    # fig1: precision@k
    fig, ax = plt.subplots(figsize=(9, 5))
    ks = [5, 10, 15, 20]
    for m, c in colors.items():
        ax.plot(ks, [res["precision"][m][str(k)] for k in ks], "o-", color=c, label=m)
    ax.axhline(0.5, color="gray", ls=":", lw=1, label="随机 50%")
    ax.set_xlabel("top-k 候选数")
    ax.set_ylabel("真协整对占比")
    ax.set_title("只有平稳性类尺子能把真协整挑到前面")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_precision.png"), dpi=140); plt.close(fig)

    # fig2: 秩相关热力图
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    ms = list(METRICS)
    M = np.array([[res["rank_corr"][a][b] for b in ms] for a in ms])
    im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(ms)), ms, rotation=45, ha="right")
    ax.set_yticks(range(len(ms)), ms)
    for i in range(len(ms)):
        for j in range(len(ms)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("换一把尺子，候选排序还剩多少一致")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_rank_corr.png"), dpi=140); plt.close(fig)

    # fig3: bootstrap 排序稳定性
    fig, ax = plt.subplots(figsize=(9, 5))
    st = res["boot_stability"]
    ids = sorted(int(i) for i in st)
    vals = [st[str(i)] for i in ids]
    is_true = [i < res["meta"]["N_TRUE"] for i in ids]
    ax.bar(range(len(ids)), vals,
           color=["#2f8f5b" if t else "#b04a4a" for t in is_true])
    ax.axhline(0.5, color="gray", ls=":", lw=1)
    ax.set_xlabel("原始 top-10 里的候选对编号（绿=真协整 红=伪）")
    ax.set_ylabel("bootstrap 复制中仍留 top-10 的比例")
    ax.set_title("同一把尺子下重抽样其实很稳（约 80% 保留）")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_boot_stability.png"), dpi=140); plt.close(fig)

    # fig4: 真实净收益 vs k
    fig, ax = plt.subplots(figsize=(9, 5))
    kk = [1, 3, 5, 10, 15, 20]
    for m, c in colors.items():
        ax.plot(kk, [res["trade"][m][str(k)] * 100 for k in kk], "o-", color=c, label=m)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("选入的候选对数 k")
    ax.set_ylabel("按真残差结算的净收益 (%)")
    ax.set_title("挑得准才赚得到：平稳性尺子选出的组合真正回本")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_trade_pnl.png"), dpi=140); plt.close(fig)

    # fig5: 真伪对的 ADF 分布（并排直方图）
    fig, ax = plt.subplots(figsize=(9, 5))
    sep = res["separation"]
    bins = np.linspace(min(sep["true_mean"] - 4 * sep["true_sd"], sep["false_mean"] - 4 * sep["false_sd"]),
                       max(sep["true_mean"] + 4 * sep["true_sd"], sep["false_mean"] + 4 * sep["false_sd"]), 26)
    ax.hist(sep["adf_true"], bins=bins, alpha=0.65, color="#2f8f5b", label="真协整对")
    ax.hist(sep["adf_false"], bins=bins, alpha=0.65, color="#b04a4a", label="伪协整对")
    ax.axvline(sep["true_mean"], color="#2f8f5b", ls="--", lw=1.5)
    ax.axvline(sep["false_mean"], color="#b04a4a", ls="--", lw=1.5)
    ax.set_xlabel("ADF t 值（越负越平稳）")
    ax.set_ylabel("候选对数量")
    ax.set_title("真伪协整在平稳性上分开，在价差宽窄上几乎重合")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_separation.png"), dpi=140); plt.close(fig)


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


## 九、边界与结语

有几点必须诚实说明。第一，真协对的 $\phi$ 固定在 0.70 到 0.95 三档，如果均值回归极慢（$\phi$ 逼近 1），ADF 的辨别力会下降，precision 不会这么漂亮。第二，本文只用单一训练窗估 beta，没有做滚动重估，因此没有引入估计误差随时间的漂移；真实交易里这层复杂性会叠加在度量选择之上。第三，收益结算用真残差，这是有意的裁判口径，实盘里你永远看不到真残差，只能用拟合残差，收益会比这里低。

但主结论不依赖这些细节：**配对交易的排序不确定度，大头在方法设定而不在数据噪声。** 与其花力气把同一把尺子磨得更精确，不如先退一步问：这把尺子量的东西，到底是不是我赚钱的那个东西？bootstrap 回答不了这个问题，它只会精确地告诉你，你在错的路上走得很稳。

## 参考文献

- Engle, R. F. 与 Granger, C. W. J. (1987), Co-integration and Error Correction: Representation, Estimation, and Testing, *Econometrica* 55(2).
- Dickey, D. A. 与 Fuller, W. A. (1979), Distribution of the Estimators for Autoregressive Time Series with a Unit Root, *Journal of the American Statistical Association* 74(366).
- Hurst, H. E. (1951), Long-term storage capacity of reservoirs, *Transactions of the American Society of Civil Engineers* 116.
