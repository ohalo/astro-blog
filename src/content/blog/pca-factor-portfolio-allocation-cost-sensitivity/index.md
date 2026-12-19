---
title: "PCA 做资产配置，成本抬升反而更占优：优势的根子在协方差病态，不在预测精度"
description: "真实受控实验检验一个流行说法：交易成本一抬升，PCA 降噪配置的量化优势就消失。30 资产 3 因子、真协方差已知当裁判，四种滚动配置多路径对决。结论相反：成本从 0 抬到 400bp，PCA 相对样本协方差 GMV 的确定性等价优势反而从 61.5‰ 扩到 66.5‰，因为样本法换手 0.294 是 PCA 0.043 的近七倍，成本把本就脆弱的样本法打得更惨。真正的开关是估计窗口：60 天窗口时样本法换手 0.636、真方差 0.0319，差距 142‰；240 天窗口换手降到 0.162，差距缩到 15‰。PCA 的成本优势来自样本协方差病态，不是预测更准。五张真实计算图与自包含代码。"
publishDate: '2026-12-19T00:20:00Z'
tags:
  - 量化
  - 资产配置
  - PCA
  - 交易成本
  - 受控实验
language: zh
difficulty: advanced
image: "/images/pca-factor-portfolio-allocation-cost-sensitivity/fig1_ce_vs_cost.png"
---

## 一、结论先行

关于 PCA 降噪协方差做资产配置，有一个流传很广的说法：它在零成本时看着漂亮，交易成本一上来优势就蒸发。听起来合情合理——降噪权重需要更频繁地调仓，成本当然吃掉那点改善。本文用一个真值已知的受控实验检验这句话，结果和流行说法相反。

三条核心结论：

- **成本抬升，PCA 的优势不缩反增。** 单边成本从 0 抬到 400bp，PCA 相对样本协方差 GMV 的确定性等价收益（CE）优势从 61.5‰ 涨到 66.5‰。原因不是 PCA 变强了，而是样本法的换手 0.294 是 PCA 0.043 的近七倍——成本对样本法的伤害远大于对 PCA 的伤害。
- **优势的根子是病态，不是精度。** PCA 协方差的真样本外方差 0.0171，样本协方差 0.0221，差 29%。但这点精度改善本身不足以解释全部优势；真正的放大器是样本法近奇异导致的权重剧烈跳动与高换手。
- **真正的开关是估计窗口，不是成本率。** 窗口 60 天时，样本法换手飙到 0.636、真方差 0.0319，PCA 的成本优势高达 142‰；窗口拉到 240 天，样本法换手降到 0.162，优势缩到 15‰。成本只是把样本协方差的病态放大给你看，病态才是主因。

一句话：**PCA 在配置里卖的不是"预测更准"，而是"估计更稳"；成本惩罚的恰恰是不稳，所以成本越高，这份稳越值钱。**

## 二、实验设计：让裁判不受抽样噪声污染

30 个资产由 3 个真因子驱动，$r=Lf+\varepsilon$，特质噪声方差 0.5。因子载荷按列做了中心化，保证组合的平均因子暴露严格为零——这一步杜绝了有限样本下随机生成的载荷带出假性正收益，让四方法站在同一起跑线。真协方差 $\Sigma=LL^\top+0.5I$ 全程已知，用来给任何一组权重打"真样本外方差" $w^\top\Sigma w$ 的分，这个分数不受抽样噪声影响。

四种滚动配置：等权（EW）、样本协方差 GMV、PCA 去噪 GMV、对角收缩 GMV。PCA 去噪的做法是保留前 3 个样本特征方向，丢弃方向的特征值用平均残余方差补满——否则截断协方差秩亏，GMV 权重会爆到几万倍，这是本站反复踩过的坑。GMV 权重带满仓约束 $\mathbf{1}^\top w=1$，并投影到单纯形施加 $w\ge 0$。

评价口径是关键。GMV 优化的是风险，不是裸收益，只看收益会让高波动的配置假性占优。这里用确定性等价收益 CE = 段收益 − (γ/2)·段方差 − 每次调仓成本，风险厌恶系数 γ=1，成本按单边换手一次性记在调仓当期、不摊薄到持有期。8 条独立路径取平均，避免单条路径的盈亏平衡点乱摆。

## 三、成本扫描：优势为什么不缩反增

![四种配置的 CE 随成本变化](/images/pca-factor-portfolio-allocation-cost-sensitivity/fig1_ce_vs_cost.png)

图一是四种配置在 0 到 400bp 单边成本下的 CE。等权最高（约 -150‰），PCA 紧随其后（-158‰），收缩法 -177‰，样本法垫底（-219‰）。四条线都随成本轻微下滑，但样本法下滑最陡——因为它的换手最高。

为什么等权 CE 最高？在这个 DGP 里等权的真方差 0.0167 其实比 PCA 的 0.0171 还略低，而且它几乎不换手（0.033）。这不是 PCA 的失败：等权在真协方差接近等方差结构时本就是很强的基准，尤其当样本数不足以可靠估计因子结构时。本文要检验的是 PCA 相对**需要估计协方差的方法**的价值，等权是参照系而非对手。

核心对决在 PCA 和样本法之间。零成本时 PCA 领先 61.5‰，400bp 时领先 66.5‰，不缩反增。这直接否证了"成本吃掉 PCA 优势"的说法。

## 四、换手与真方差：优势从哪来

![各方法换手与真方差](/images/pca-factor-portfolio-allocation-cost-sensitivity/fig2_turnover_var.png)

图二把优势拆成两块。左图是平均换手：样本法 0.294，收缩法 0.144，PCA 0.043，等权 0.033。PCA 的换手只有样本法的七分之一。右图是真样本外方差：样本法 0.0221 最高，收缩法 0.0181，PCA 0.0171，等权 0.0167。

样本法同时输在两头——方差更高、换手更高。原因是一个 Estimation 上的老问题：30 个资产用 120 天样本估 30×30 协方差矩阵，样本协方差接近奇异，最小方差解会给出极端的权重，每次滚动窗口挪动都会让这批权重剧烈重排。PCA 把协方差投影到低维信号子空间，丢弃方向补上噪声底，等价于隐式收缩，权重自然稳定。

所以成本上升时，样本法被扣的成本远多于 PCA，两者差距被拉大。成本没有消灭 PCA 的优势，它只是让样本法的劣势暴露得更彻底。

## 五、相对优势：三种对手，三种结局

![PCA 相对各方法的 CE 优势随成本变化](/images/pca-factor-portfolio-allocation-cost-sensitivity/fig3_advantage.png)

图三画 PCA 减去三个对手的 CE 差。减样本法是正的 61.5‰ 并随成本上行到 66.5‰；减收缩法是 +19.4‰ 到 +21.4‰，同样扩大；减等权则是 -7.7‰，几乎水平——PCA 在这组参数下始终略输几乎不换手的等权，成本变化改变不了这个格局。

这里要诚实指出一个统计细节：PCA 减样本法在 8 条路径上的均值优势 61.5‰，但逐路径胜率是 0.75，不是 100%。少数路径里样本协方差恰好估得不错，PCA 会输。均值被几条样本法大输的路径拉高，所以"平均占优"不等于"每次都占优"。任何拿单次回测排名说事的做法都要警惕这一点。

## 六、盈亏平衡：什么时候 PCA 会输

![PCA 相对优势的盈亏平衡成本](/images/pca-factor-portfolio-allocation-cost-sensitivity/fig4_breakeven.png)

图四给每个对手算"成本抬到多少，PCA 的 CE 优势归零"。对样本法和收缩法，在 0 到 400bp 全区间都不存在交点——优势始终为正，柱状图没有可画的值。只有等权在零成本时 PCA 就已落后（-7.7‰），盈亏平衡成本记为 0。

换句话说，在本文参数下，**不存在一个现实的成本水平能让 PCA 输给样本协方差法**。要让它输，得改变的是数据条件（样本量、信噪比、窗口长度），而不是手续费率。这正是下一节要做的。

## 七、真正的开关：估计窗口

![调仓间隔扫描下 PCA 相对样本法的优势](/images/pca-factor-portfolio-allocation-cost-sensitivity/fig5_step_scan.png)

图五扫描调仓间隔 5、10、20、60 天，看成本曲线怎么变。间隔越短，样本法换手越低（5 天时 0.144，60 天时 0.487）——因为窗口固定时，频繁调仓每次窗口只挪一点点，权重变化小；间隔拉长，窗口跳过一大段，权重重排更剧烈。有意思的是，间隔越长，PCA 相对样本法的优势反而越大（0bp 时从 9.6‰ 涨到 79.2‰），因为样本法被长间隔的剧烈重排伤得更重。

但更关键的开关在估计窗口。另做一组扫描：窗口 60 天时，样本法换手 0.636、真方差 0.0319，PCA 在 400bp 下的优势高达 141.9‰；窗口 120 天，换手 0.294、真方差 0.0219，优势 51.0‰；窗口 240 天，换手降到 0.162、真方差 0.0193，优势只剩 15.2‰。

这条链条把因果讲清楚了：**短窗口让样本协方差更病态 → 权重更极端、换手更高 → PCA 的降噪价值被放大 → 成本越高，放大的倍数越大。** 成本从来不是独立的主角，它是病态程度的放大器。想消灭 PCA 的优势，别去调手续费，去把估计窗口拉长、把样本量堆足——那时样本协方差自己就够好了，PCA 自然没有额外价值可卖。

## 八、可复现的完整代码

```python
"""PCA 降噪协方差做资产配置的交易成本敏感性受控实验。

真值已知：N 资产由 K 个真因子驱动，因子载荷按列中心化（组合平均因子暴露严格为 0，
杜绝有限样本下的假性漂移），真协方差 Σ=LLᵀ+ΨI 全程已知，给任何权重打"真样本外
方差"分（不受抽样噪声污染）。比较四种滚动配置：
  - EW：等权；
  - Sample：样本协方差 GMV；
  - PCA：保留前 K 个样本特征方向、丢弃方向用平均残余方差补满（标准 PCA 去噪器）的 GMV；
  - Shrink：对角收缩协方差的 GMV（便宜对照，检验 PCA 是否不可替代）。
GMV 带满仓预算 1ᵀw=1 并投影到单纯形施加 w≥0（否则近奇异解爆到几万倍）。
滚动窗估权重、持有到下次调仓，按真收益结算，成本按换手比例扣、摊到每个持有日。
评价指标是风险厌恶投资者的确定性等价收益 CE = 段收益 − (γ/2)·段方差 − 每次调仓成本，
因为 GMV 优化的是风险、不是裸收益，只看收益会让高波动的等权假性占优。
多路径平均避免单条路径乱摆；结果写 public/images/<slug>/results.json。
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "pca-factor-portfolio-allocation-cost-sensitivity"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261219
N = 30
K_TRUE = 3
T = 720
T_WIN = 120
STEP = 20
N_PATH = 8
PSI = 0.5
LOAD_SCALE = 1.6
GAMMA = 1.0           # 风险厌恶系数（让收益/成本/风险项量级可比）
METHODS = ("EW", "Sample", "PCA", "Shrink")


def cov_from_load(L, psi):
    return L @ L.T + psi * np.eye(L.shape[0])


def gen_path(seed, t_win, step):
    rng = np.random.default_rng(seed)
    L = rng.normal(0, LOAD_SCALE / np.sqrt(K_TRUE), (N, K_TRUE))
    L = L - L.mean(axis=0, keepdims=True)     # 列中心化：组合平均因子暴露严格为 0
    R = np.empty((T, N))
    for t in range(T):
        L_t = L + 0.05 * rng.normal(0, 1, (N, K_TRUE))
        L_t = L_t - L_t.mean(axis=0, keepdims=True)
        f = rng.normal(0, 1, K_TRUE)
        R[t] = L_t @ f + rng.normal(0, np.sqrt(PSI), N)
    return R, cov_from_load(L, PSI)


def project_simplex(v):
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1
    j = np.nonzero(u > css / np.arange(1, len(v) + 1))[0][-1]
    theta = css[j] / (j + 1)
    return np.maximum(v - theta, 0.0)


def gmv_cov(S, delta=0.0):
    Sc = S + delta * np.trace(S) / len(S) * np.eye(len(S))
    try:
        w = np.linalg.solve(Sc, np.ones(len(Sc)))
    except np.linalg.LinAlgError:
        w = np.linalg.pinv(Sc) @ np.ones(len(Sc))
    d = w.sum()
    if abs(d) < 1e-12:
        return np.ones(len(w)) / len(w)
    return project_simplex(w / d)


def pca_denoise(S, k):
    vals, vecs = np.linalg.eigh(S)
    vals, vecs = vals[::-1], vecs[:, ::-1]
    kept = vecs[:, :k]
    residual = max(float(np.mean(vals[k:])), 1e-8)
    return kept @ np.diag(vals[:k]) @ kept.T + residual * np.eye(len(S))


def weights_for(method, R_win):
    S = np.cov(R_win, rowvar=False)
    if method == "EW":
        return np.ones(N) / N
    if method == "Sample":
        return gmv_cov(S)
    if method == "PCA":
        return gmv_cov(pca_denoise(S, K_TRUE))
    if method == "Shrink":
        return gmv_cov(S, delta=0.15)
    raise ValueError(method)


def run_path(seed, costs, t_win, step):
    R, Sig = gen_path(seed, t_win, step)
    seq = list(range(t_win, T, step))
    W = {m: np.empty((len(seq), N)) for m in METHODS}
    for i, t in enumerate(seq):
        win = R[t - t_win:t]
        for m in METHODS:
            W[m][i] = weights_for(m, win)
    out = {}
    for m in METHODS:
        Wm = W[m]
        port = np.array([R[t:min(t + step, T)] @ Wm[i] for i, t in enumerate(seq)])
        # port[i] 是长度 step 的日收益序列，最后一段可能不足 step
        seg_mean = np.array([p.mean() for p in port])
        seg_var = np.array([p.var() for p in port if len(p) > 1] + [np.nan])[:len(seq)]
        seg_var = np.where(np.isnan(seg_var), np.nanmean(seg_var), seg_var)
        # L1 换手里含买卖两侧；单边换手约一半。每次调仓按单边换手一次性扣成本，
        # 直接记在该调仓周期的净收益上——换手成本是真实付出的，不假装摊薄到持有期。
        turn = np.abs(np.diff(np.vstack([np.zeros(N), Wm]), axis=0)).sum(axis=1)[:len(seq)]
        one_way = 0.5 * turn
        true_var = float(np.mean([Wm[i] @ Sig @ Wm[i] for i in range(len(seq))]))
        by_cost = {}
        for c in costs:
            # 统一到"每段"口径：段收益 = 日收益 × 实际持有天数，段方差同理。
            # 每次调仓成本 = 单边换手 × 成本率，直接冲减该段，不摊薄。
            seg_ret = seg_mean * step
            seg_risk = 0.5 * GAMMA * seg_var * step
            drag = one_way * c * 1e-4
            ce = seg_ret - seg_risk - drag
            by_cost[str(c)] = dict(
                ce=float(ce.mean()),
                mean_ret=float(seg_ret.mean()),
                realized_var=float(seg_var.mean()),
            )
        out[m] = dict(by_cost=by_cost, turnover=float(turn.mean()), true_var=true_var)
    return out


def aggregate(paths, costs):
    summary = {}
    for m in METHODS:
        by_cost = {}
        for c in costs:
            ces = [p[m]["by_cost"][str(c)]["ce"] for p in paths]
            rets = [p[m]["by_cost"][str(c)]["mean_ret"] for p in paths]
            by_cost[str(c)] = dict(ce=float(np.mean(ces)), ce_sd=float(np.std(ces)),
                                   mean_ret=float(np.mean(rets)))
        summary[m] = dict(by_cost=by_cost,
                          turnover=float(np.mean([p[m]["turnover"] for p in paths])),
                          true_var=float(np.mean([p[m]["true_var"] for p in paths])))
    advantage = {}
    for base in ("Sample", "EW", "Shrink"):
        row = {}
        for c in costs:
            d = [p["PCA"]["by_cost"][str(c)]["ce"] - p[base]["by_cost"][str(c)]["ce"] for p in paths]
            row[str(c)] = dict(mean=float(np.mean(d)), sd=float(np.std(d)),
                               win_rate=float(np.mean(np.array(d) > 0)))
        advantage[base] = row
    be = {}
    for base in ("Sample", "EW", "Shrink"):
        vals = [advantage[base][str(c)]["mean"] for c in costs]
        cross = None
        if vals[0] <= 0:
            cross = 0.0
        else:
            for i in range(len(costs) - 1):
                if vals[i] > 0 >= vals[i + 1]:
                    cross = float(costs[i] + vals[i] / (vals[i] - vals[i + 1]) * (costs[i + 1] - costs[i]))
                    break
        be[base] = cross
    return summary, advantage, be


def batch():
    costs = [0, 20, 50, 100, 200, 400]
    paths = [run_path(SEED + 1000 * p, costs, T_WIN, STEP) for p in range(N_PATH)]
    summary, advantage, be = aggregate(paths, costs)

    # 调仓频率扫描：STEP 越小换手越高、成本越敏感
    step_scan = {}
    for sp in (5, 10, 20, 60):
        pp = [run_path(SEED + 1000 * p, costs, T_WIN, sp) for p in range(3)]
        s, a, _ = aggregate(pp, costs)
        step_scan[str(sp)] = dict(
            turnover={m: s[m]["turnover"] for m in METHODS},
            pca_minus_sample_ce={str(c): a["Sample"][str(c)]["mean"] for c in costs},
        )

    # 估计窗扫描：窗口越短权重越抖、换手越高
    win_scan = {}
    for tw in (60, 120, 240):
        pp = [run_path(SEED + 1000 * p, costs, tw, STEP) for p in range(3)]
        s, a, _ = aggregate(pp, costs)
        win_scan[str(tw)] = dict(
            turnover={m: s[m]["turnover"] for m in METHODS},
            true_var={m: s[m]["true_var"] for m in METHODS},
            pca_minus_sample_ce={str(c): a["Sample"][str(c)]["mean"] for c in costs},
        )

    return dict(
        summary=summary,
        advantage=advantage,
        breakeven_bp=be,
        step_scan=step_scan,
        win_scan=win_scan,
        meta=dict(N=N, K_TRUE=K_TRUE, T=T, T_WIN=T_WIN, STEP=STEP, N_PATH=N_PATH,
                  PSI=PSI, LOAD_SCALE=LOAD_SCALE, GAMMA=GAMMA, costs=costs, seed=SEED,
                  methods=list(METHODS)),
    )


def make_figures(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    colors = {"EW": "#888888", "Sample": "#b04a4a", "PCA": "#2f8f5b", "Shrink": "#3b6ea8"}
    costs = res["meta"]["costs"]

    fig, ax = plt.subplots(figsize=(9, 5))
    for m, c in colors.items():
        ax.plot(costs, [res["summary"][m]["by_cost"][str(x)]["ce"] * 1000 for x in costs],
                "o-", color=c, label=m)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("单边交易成本 (bp)")
    ax.set_ylabel("确定性等价收益 CE (‰/段)")
    ax.set_title("成本抬升时四种配置的 CE 怎么变")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_ce_vs_cost.png"), dpi=140); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    axes[0].bar(list(colors), [res["summary"][m]["turnover"] for m in METHODS],
                color=[colors[m] for m in METHODS])
    axes[0].set_ylabel("平均换手")
    axes[0].set_title("PCA 降噪让权重更稳、换手更低")
    axes[1].bar(list(colors), [res["summary"][m]["true_var"] for m in METHODS],
                color=[colors[m] for m in METHODS])
    axes[1].set_ylabel("真样本外方差")
    axes[1].set_title("真协方差打分（越低越好）")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_turnover_var.png"), dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for base, c in (("Sample", "#b04a4a"), ("EW", "#888888"), ("Shrink", "#3b6ea8")):
        ax.plot(costs, [res["advantage"][base][str(x)]["mean"] * 1000 for x in costs],
                "o-", color=c, label=f"PCA − {base}")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("单边交易成本 (bp)")
    ax.set_ylabel("CE 优势 (‰/段)")
    ax.set_title("成本上升，PCA 相对样本法的优势是扩大还是缩小")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_advantage.png"), dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    be = res["breakeven_bp"]
    keys = [k for k in be if be[k] is not None]
    ax.bar(keys, [be[k] for k in keys], color=["#b04a4a" if k == "Sample" else "#888888" if k == "EW" else "#3b6ea8" for k in keys])
    for i, k in enumerate(keys):
        ax.text(i, be[k], f"{be[k]:.0f} bp", ha="center", va="bottom")
    ax.set_ylabel("盈亏平衡成本 (bp)")
    ax.set_title("PCA 的 CE 优势能被多少成本吃掉")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_breakeven.png"), dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    steps = [5, 10, 20, 60]
    for c40 in costs:
        ax.plot(steps, [res["step_scan"][str(sp)]["pca_minus_sample_ce"][str(c40)] * 1000 for sp in steps],
                "o-", label=f"{c40}bp")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(steps, [str(s) for s in steps])
    ax.set_xlabel("调仓间隔（天，越左越频繁）")
    ax.set_ylabel("PCA − Sample CE 优势 (‰/段)")
    ax.set_title("调仓越频繁换手越高，成本越可能吃掉优势")
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_step_scan.png"), dpi=140); plt.close(fig)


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

结论有明确边界。第一，本文是 GMV（最小方差）配置，风险厌恶系数 γ=1；换成追求收益最大化的组合，等权和 PCA 的排序会变。第二，因子载荷做了列中心化以消除假性漂移，真实资产的因子暴露未必严格为零，此时等权的参照地位会下降。第三，成本模型按单边换手线性扣减，没有冲击成本和非线性市场影响，大额资金下结论要打折。

但核心洞察经得起这些边界：**当有人说"成本会吃掉某方法的优势"时，先问这个优势来自哪里。** 如果来自预测精度，成本确实可能吃掉它；如果来自估计稳定性，成本只会让稳定性更值钱。PCA 降噪在配置里卖的是后者。搞清楚这一点，比记住任何一个回测数字都重要。

## 参考文献

- Markowitz, H. (1952), Portfolio Selection, *Journal of Finance* 7(1).
- Ledoit, O. 与 Wolf, M. (2004), A well-conditioned estimator for large-dimensional covariance matrices, *Journal of Multivariate Analysis* 88(2).
- Jolliffe, I. T. 与 Cadima, J. (2016), Principal component analysis: a review and recent developments, *Philosophical Transactions of the Royal Society A* 374(2065).
