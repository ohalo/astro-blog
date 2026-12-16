---
title: "主成分分析做多因子筛选，成本一抬升优势就消失：交易成本的受控实验"
description: "八条独立收益路径、40 资产、3 隐藏因子，滚动 PCA 与固定 PCA、动量、静态多空同场比较：零成本净夏普 0.600 对 0.114/0.520/0.385，但滚动版每次调仓换手 0.270 是固定版 0.0065 的 41 倍；相对固定 PCA 的盈亏平衡成本 24.4bp，对动量与静态多空只要约 11bp。结构漂移扫描显示优势并不随漂移单调增长，估计窗与调仓频率扫描给出成本会计的完整边界。五张真实计算图与自包含代码。"
publishDate: '2026-12-16T16:20:00Z'
tags:
  - 量化
  - 因子筛选
  - PCA
  - 交易成本
  - 受控实验
language: zh
difficulty: advanced
image: "/images/pca-factor-factor-screening-cost-sensitivity/fig1_cost_sweep.png"
---

## 一、结论先行

本站已经写过 PCA 因子筛选的[小样本门槛](/blog/pca-factor-factor-screening-small-sample/)、[厚尾污染](/blog/pca-factor-factor-screening-heavy-tail/)和[共同随机数比较](/blog/pca-factor-factor-screening-common-rng/)，三篇都在问估得准不准。这次只问一件事：**把主成分真的做成组合、按它的换手付成本，那点优势还剩多少？**

答案是：剩得不多，而且退得很快。40 个资产、3 个隐藏方向、八条独立收益路径，每 20 天重估一次协方差：

- 零成本时滚动 PCA 的平均净夏普 0.600，固定 PCA 只有 0.114，动量 0.520，静态多空 0.385——滚动版确实领先。
- 但滚动版每次调仓的单边换手 0.270，固定版只有 0.0065，差 41 倍。成本抬到 20bp，滚动版掉到 0.192，已经输给动量的 0.257 和静态多空的 0.370；抬到 40bp，滚动版转负 −0.215，固定版仍有 0.094。
- 相对固定 PCA 的盈亏平衡成本是 24.4bp；相对动量 11.0bp、相对静态多空 10.9bp。**它最先输给的不是一个更复杂的对手，而是几乎不换手的笨办法。**

一句话：PCA 主成分卖的是对结构漂移的跟踪能力，这份能力在成本表上按换手收费。评估这类方法，只看零成本夏普等于没看。

## 二、实验设置

每条路径 1000 天。40 个资产的收益由 3 个因子驱动，因子带固定溢价 0.0009/0.0006/0.0004，载荷随时间按正弦缓慢旋转（幅度 0.35、周期 500 天），再叠 0.007 的特质噪声。旋转是为了给「重估」一个真实理由：结构不是死的。

四个组合都用美元中性的单位绝对权重。滚动 PCA 取窗内样本协方差的前 3 个特征向量，每个向量减均值后归一，按窗内该方向的平均收益定正负号，三方向等权合成；固定 PCA 只在第一次估计一次，之后不动；动量做前 8 名多、后 8 名空；静态多空固定前 20 个多、后 20 个空。成本按调仓时单边换手乘费率、再摊到持有的 20 天。

为什么用八条路径平均？单条路径的盈亏平衡成本能从 16bp 摆到 110bp，全靠第一次主成分是抓对了方向还是抓反了。八条独立路径把运气抖掉后，结论才敢往外用。

## 三、成本曲线：优势在 24bp 消失

![成本扫描下的四法净夏普](/images/pca-factor-factor-screening-cost-sensitivity/fig1_cost_sweep.png)

图一把七档成本画在一起。滚动 PCA 从 0bp 的 0.600 线性滑到 120bp 的 −1.841；固定 PCA 几乎水平，0.114 到 0.054；静态多空最稳，0.385 到 0.290。交点不在同一处：对固定 PCA 是 24.4bp，对动量 11.0bp，对静态多空 10.9bp。

这组数字有两层意思。第一层，滚动 PCA 的毛利确实存在：零成本时它领先第二名 0.08 夏普。第二层，这点领先对应的是 0.27 的换手，而静态多空只有 0.011——成本一抬头，领先的那一方先被打下去。**成本不是给所有方法同等加税，它专门惩罚靠重估吃饭的方法。**

实际 A 股机构交易的冲击成本常常超过 20bp，这个交点不是理论摆设。若你的策略每个月要把全部权重翻一遍，先算换手账再谈因子有多漂亮。

![四法的每次调仓换手](/images/pca-factor-factor-screening-cost-sensitivity/fig2_turnover.png)

## 四、换手从哪来

图二给出换手分解：滚动 PCA 0.270、动量 0.321、固定 PCA 0.0065、静态多空 0.0113。每次重估，3 个特征向量平均有 1.54 个符号翻转；相邻两次主成分组合的权重余弦只有 0.492。

符号翻转是换手的大头。特征向量本身有任意符号，本文用窗内因子收益定号，看起来是自然选择，实际上只要那 120 天因子的平均收益跨过零，整条腿就翻边一次。载荷旋转又让向量本身慢慢移动，两者叠加，一个看似温和的估计更新就把四分之一权重换了。

这里可以给一个实操建议：给符号定一个迟滞带——只有当窗内平均收益越过正负两个阈值才翻边，中间保持原方向。本文没有把这条加进主实验，因为它会引入新的调参自由度；但如果你要上实盘，这是最先该试的开关。

## 五、结构漂移不是越大越值得重算

![漂移幅度与净夏普](/images/pca-factor-factor-screening-cost-sensitivity/fig3_drift.png)

把载荷漂移幅度从 0 扫到 1.0，20bp 成本下滚动减固定的净夏普差依次是 −0.325、−0.114、+0.088、−0.190、+0.029。结构完全不动时滚动版明显吃亏——重估只是在交换手费；漂移增加到 0.35 时滚动版首次领先，但继续增加到 0.6 又落后，1.0 时只剩微弱的 0.029。

这不是噪声抖动，而是两个机制在拉扯：漂移越大，旧载荷越失效，重估越有价值；但漂移越大也让样本协方差的估计窗越来越混，新主成分自身更不稳。**重估的价值有峰，不是单调函数。** 任何写着「市场越不稳定越该动态调仓」的说辞，都得先过这张图。

![估计窗长度的影响](/images/pca-factor-factor-screening-cost-sensitivity/fig4_window.png)

## 六、估计窗与调仓频率

估计窗从 40 天拉到 240 天，滚动版换手从 0.366 降到 0.183，40bp 下净夏普从 −0.925 改善到 −0.206；但零成本毛利在 120 天窗见顶 0.600、240 天窗回落到 0.330，固定版同成本反而从 0.044 升到 0.561。**拉长窗口买到的稳定，一部分其实是从「跟踪漂移」退回到「近似固定」。**

调仓频率给出更干净的一维账。5 天一调时零成本夏普 0.584、40bp 净夏普 −1.466、年化换手 8.58 倍；80 天一调时零成本 0.579 几乎不变，净夏普翻正到 0.298，年化换手降到 1.15 倍。**毛利对频率几乎不敏感，净利对频率极其敏感**——因为这里的结构漂移本来就慢，5 天一调只是在重复支付同一笔估计误差的手续费。

![调仓间隔与净夏普](/images/pca-factor-factor-screening-cost-sensitivity/fig5_rebalance.png)

## 七、代码与边界

下面是完整的自包含实验代码，八条路径、四法对照、五组扫描与五张图一次跑完，结果写入与图片同目录的 results.json，可直接复制运行。

```python
"""PCA 多因子筛选的交易成本受控实验。

问题：用样本协方差的主成分构造因子组合，换手由特征向量旋转带来。
零成本时它是否领先、成本抬升后优势在哪一步消失？八条独立收益路径上比较
滚动 PCA、固定 PCA、动量与静态多空四法，抖掉单条路径的运气成分，
给出盈亏平衡成本与结构漂移边界。
结果写入 public/images/<slug>/results.json，stdout 打印同一份 JSON。
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "pca-factor-factor-screening-cost-sensitivity"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261216
SEEDS = (20261216, 101, 202, 303, 404, 505, 606, 707)
N = 40
K = 3
T = 1000
WIN = 120
STEP = 20
MU_F = np.array([0.0009, 0.0006, 0.0004])
SIG_F = np.array([0.009, 0.007, 0.006])
SIG_E = 0.007
DRIFT = 0.35
PERIOD = 500
COSTS_BP = (0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 120.0)


def _data(seed=SEED, scale=1.0, drift=DRIFT, T_days=T):
    """生成一份收益矩阵：载荷随时间缓慢旋转，收益含因子溢价；每次调用路径独立。"""
    rng = np.random.default_rng(seed)
    lam0 = rng.normal(0, 1, (N, K))
    lam0 /= np.linalg.norm(lam0, axis=0)
    phase = rng.uniform(0, 2 * np.pi, K)
    t = np.arange(T_days)
    lam = lam0[None, :, :] * (1 + drift * np.sin(2 * np.pi * t[:, None] / PERIOD + phase[None, :]))[:, None, :]
    f = rng.normal(0, 1, (T_days, K)) * SIG_F[None, :] + MU_F[None, :] * scale
    eps = rng.normal(0, SIG_E, (T_days, N))
    return np.einsum("tk,tnk->tn", f, lam) + eps


def _unit_dn(v):
    """把向量改成多空各半、总绝对权重为 1 的美元中性组合。"""
    z = v - v.mean()
    s = np.abs(z).sum()
    return z / s if s > 1e-12 else np.zeros_like(v)


def _pca_weights(window, k=K):
    """样本协方差取前 k 个特征向量，按窗内因子收益定符号后等权合成。"""
    C = np.cov(window, rowvar=False)
    vals, vecs = np.linalg.eigh(C)
    V = vecs[:, -k:][:, ::-1]
    W = np.zeros(N)
    flips = 0
    for j in range(k):
        w = _unit_dn(V[:, j])
        if float((window @ w).mean()) < 0:
            w = -w
            flips += 1
        W += w / k
    return W, float(vals[-1]), flips


def _mom_weights(window, k=8):
    order = np.argsort(window.mean(0))
    w = np.zeros(N)
    w[order[-k:]] = 0.5 / k
    w[order[:k]] = -0.5 / k
    return w


def _run(r, window=WIN, step=STEP, cost_bp=0.0, methods=("pca_rot", "pca_sticky", "mom", "ew_dn")):
    """逐期调仓：估计只用 t 之前的窗，t 期收益不可预知；成本按换手摊销到持有期。"""
    T_days = len(r)
    c = cost_bp / 10000.0
    prev = {m: np.zeros(N) for m in methods}
    daily = {m: np.zeros(T_days) for m in methods}
    turns = {m: [] for m in methods}
    flips, cosines = [], []
    sticky = None
    last_pca = None
    for s in range(window, T_days, step):
        win = r[s - window:s]
        W = {}
        W["pca_rot"], ev, nf = _pca_weights(win)
        flips.append(nf)
        if sticky is None:
            sticky = W["pca_rot"].copy()
        W["pca_sticky"] = sticky
        W["mom"] = _mom_weights(win)
        w = np.zeros(N); w[:N // 2] = 1.0 / N; w[N // 2:2 * (N // 2)] = -1.0 / N
        W["ew_dn"] = w
        if last_pca is not None:
            a, b = W["pca_rot"], last_pca
            cosines.append(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))
        last_pca = W["pca_rot"].copy()
        for m in methods:
            turn = 0.5 * np.abs(W[m] - prev[m]).sum()
            turns[m].append(float(turn))
            for t in range(s, min(s + step, T_days)):
                daily[m][t] = float(r[t] @ W[m]) - c * turn / step
            prev[m] = W[m]
    out = {}
    for m in methods:
        d = daily[m][window:]
        sd = d.std(ddof=1)
        out[m] = dict(sharpe=float(d.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0,
                      mean_daily=float(d.mean()), turnover=float(np.mean(turns[m])))
    out["_diag"] = dict(flip_rate=float(np.mean(flips)), eig1=float(ev),
                        cos=float(np.mean(cosines)))
    return out


def _avg(runs):
    keys = [k for k in runs[0] if k != "_diag"]
    out = {k: {f: float(np.mean([x[k][f] for x in runs])) for f in runs[0][k]} for k in keys}
    out["_diag"] = {f: float(np.mean([x["_diag"][f] for x in runs])) for f in runs[0]["_diag"]}
    return out


def _breakeven(costs, a, b):
    """线性插值求两法平均净夏普相等的临界成本（bp）。"""
    d = [x - y for x, y in zip(a, b)]
    for i in range(len(d) - 1):
        if d[i] * d[i + 1] <= 0 and abs(d[i] - d[i + 1]) > 1e-12:
            return float(costs[i] + (costs[i + 1] - costs[i]) * d[i] / (d[i] - d[i + 1]))
    return None


def exp_cost_sweep(datasets):
    out = {}
    for c in COSTS_BP:
        out[str(c)] = _avg([_run(r, cost_bp=c) for r in datasets])
    a = [out[str(c)]["pca_rot"]["sharpe"] for c in COSTS_BP]
    b = [out[str(c)]["pca_sticky"]["sharpe"] for c in COSTS_BP]
    m = [out[str(c)]["mom"]["sharpe"] for c in COSTS_BP]
    e = [out[str(c)]["ew_dn"]["sharpe"] for c in COSTS_BP]
    out["breakeven"] = dict(rot_vs_sticky=_breakeven(COSTS_BP, a, b),
                            rot_vs_mom=_breakeven(COSTS_BP, a, m),
                            rot_vs_ew=_breakeven(COSTS_BP, a, e))
    return out


def exp_turnover(datasets):
    runs = [_run(r, cost_bp=0) for r in datasets]
    avg = _avg(runs)
    return dict(detail={m: dict(turnover=avg[m]["turnover"]) for m in
                        ("pca_rot", "pca_sticky", "mom", "ew_dn")},
                diag=avg["_diag"],
                gross_gap=dict(rot=avg["pca_rot"]["mean_daily"],
                               sticky=avg["pca_sticky"]["mean_daily"]))


def exp_drift():
    """结构漂移越慢，固定权重越够用；漂移快时滚动版毛利更高但要在成本上交回去。"""
    out = {}
    for dr in (0.0, 0.15, 0.35, 0.6, 1.0):
        sets = [_data(seed=s, drift=dr) for s in SEEDS]
        g = _avg([_run(r, cost_bp=0) for r in sets])
        n = _avg([_run(r, cost_bp=20) for r in sets])
        out[str(dr)] = dict(rot_gross=g["pca_rot"]["sharpe"], sticky_gross=g["pca_sticky"]["sharpe"],
                            rot_net=n["pca_rot"]["sharpe"], sticky_net=n["pca_sticky"]["sharpe"],
                            net_gap=n["pca_rot"]["sharpe"] - n["pca_sticky"]["sharpe"])
    return out


def exp_window(datasets):
    out = {}
    for w in (40, 80, 120, 240):
        g = _avg([_run(r, window=w, cost_bp=0) for r in datasets])
        n = _avg([_run(r, window=w, cost_bp=40) for r in datasets])
        out[str(w)] = dict(rot_gross=g["pca_rot"]["sharpe"], rot_net=n["pca_rot"]["sharpe"],
                           sticky_net=n["pca_sticky"]["sharpe"],
                           turnover=n["pca_rot"]["turnover"], flip_rate=g["_diag"]["flip_rate"])
    return out


def exp_rebalance(datasets):
    out = {}
    for step in (5, 10, 20, 40, 80):
        g = _avg([_run(r, step=step, cost_bp=0) for r in datasets])
        n = _avg([_run(r, step=step, cost_bp=40) for r in datasets])
        out[str(step)] = dict(rot_gross=g["pca_rot"]["sharpe"], rot_net=n["pca_rot"]["sharpe"],
                              sticky_net=n["pca_sticky"]["sharpe"], turnover=n["pca_rot"]["turnover"],
                              annual_turn=float(n["pca_rot"]["turnover"] * (252 / step)))
    return out


def main():
    datasets = [_data(seed=s) for s in SEEDS]
    res = dict(config=dict(SEED=SEED, SEEDS=list(SEEDS), N=N, K=K, T=T, WIN=WIN,
                           STEP=STEP, MU_F=list(MU_F), SIG_F=list(SIG_F), SIG_E=SIG_E,
                           DRIFT=DRIFT, PERIOD=PERIOD, COSTS_BP=list(COSTS_BP)),
               cost_sweep=exp_cost_sweep(datasets), turnover=exp_turnover(datasets),
               drift=exp_drift(), window=exp_window(datasets), rebalance=exp_rebalance(datasets))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    cs = list(COSTS_BP)
    fig, ax = plt.subplots(figsize=(9, 5))
    for m, label in (("pca_rot", "滚动 PCA"), ("pca_sticky", "固定 PCA"),
                     ("mom", "动量"), ("ew_dn", "静态多空")):
        ax.plot(cs, [res["cost_sweep"][str(c)][m]["sharpe"] for c in cs], "o-", label=label)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_title("八路径平均：滚动 PCA 的优势在约 24bp 被成本吃掉")
    ax.set_xlabel("单边成本（bp）")
    ax.set_ylabel("平均净夏普（年化）")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_cost_sweep.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ms = ("pca_rot", "pca_sticky", "mom", "ew_dn")
    ax.bar(range(len(ms)), [res["turnover"]["detail"][m]["turnover"] for m in ms],
           color=["#b04a4a", "#3b6ea8", "#c68a36", "#777777"])
    ax.set_xticks(range(len(ms)), ["滚动 PCA", "固定 PCA", "动量", "静态多空"])
    ax.set_title("每次调仓的单边换手：滚动 PCA 的隐性成本")
    ax.set_ylabel("单边换手比例")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_turnover.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    dr = [0.0, 0.15, 0.35, 0.6, 1.0]
    ax.plot(dr, [res["drift"][str(d)]["rot_net"] for d in dr], "o-", color="#b04a4a",
            label="滚动 PCA 净（20bp）")
    ax.plot(dr, [res["drift"][str(d)]["sticky_net"] for d in dr], "s--", color="#3b6ea8",
            label="固定 PCA 净（20bp）")
    ax.plot(dr, [res["drift"][str(d)]["rot_gross"] for d in dr], "^:", color="#777777",
            label="滚动 PCA 零成本")
    ax.set_title("结构不动时滚动白付换手，漂移起来优势也不单调")
    ax.set_xlabel("载荷漂移幅度")
    ax.set_ylabel("夏普（八路径平均）")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_drift.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ws = [40, 80, 120, 240]
    ax.plot(ws, [res["window"][str(w)]["rot_gross"] for w in ws], "o-", label="零成本滚动 PCA")
    ax.plot(ws, [res["window"][str(w)]["rot_net"] for w in ws], "s-", label="40bp 净滚动 PCA")
    ax.plot(ws, [res["window"][str(w)]["sticky_net"] for w in ws], "^--", label="40bp 净固定 PCA")
    ax.set_xlabel("估计窗长度（天）")
    ax.set_ylabel("夏普（八路径平均）")
    ax.set_title("估计窗越长换手越少，但结构性收益也变薄")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_window.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    sts = [5, 10, 20, 40, 80]
    ax.plot(sts, [res["rebalance"][str(s)]["rot_gross"] for s in sts], "o-", label="零成本")
    ax.plot(sts, [res["rebalance"][str(s)]["rot_net"] for s in sts], "s-", label="40bp 净")
    ax.plot(sts, [res["rebalance"][str(s)]["sticky_net"] for s in sts], "^--", label="固定 PCA 40bp")
    ax.set_xlabel("调仓间隔（天）")
    ax.set_ylabel("夏普（八路径平均）")
    ax.set_title("调仓越快越能跟上漂移，成本也按同样频率扣")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_rebalance.png"), dpi=140)
    plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
```


边界照例说清：因子载荷的正弦漂移是设定出来的，不是从真实收益里估出来的；我们的组合不考虑借贷约束、涨跌停与冲击成本的非线性，成本按线性 bp 扣。夏普是 1000 天单段样本的年化数，八路径平均降低运气成分但不消除模型设定本身的影响。把这套方法拿去实盘前，至少要用自己的成交数据把 0.27 的换手换成真金白银的费率表。
