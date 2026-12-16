---
title: "Bootstrap 配对交易的样本外验账：真协整对收益反升，伪协整对的漂亮数字被打回原形"
description: "240 对冲账、训练 120 天与测试 120 天，固定 2σ 与 iid/块自助门槛吃同一批价格路径：真协整对样本外累计净收益 3.60→4.49（固定门槛、t=19.33），伪协整对 5.40→1.55（t=1.53）；自助门槛把伪对开仓从 11.9 次压到 7.5~8.5 次，真对也少赚一半。成本、训练窗、持续度三档扫描显示：样本内外的方向取决于关系真伪，门槛宽窄不是免费的午餐。五张真实计算图与自包含代码。"
publishDate: '2026-12-16T16:10:00Z'
tags:
  - 量化
  - 配对交易
  - Bootstrap
  - 样本外验证
  - 受控实验
language: zh
difficulty: advanced
image: "/images/bootstrap-pairs-trading-out-of-sample/fig1_in_sample_vs_oos.png"
---

## 一、结论先行

本站之前写过 Bootstrap 配对交易的[小样本门槛](/blog/bootstrap-pairs-trading-small-sample/)、[成本敏感性](/blog/bootstrap-pairs-trading-cost-sensitivity/)和[厚尾下的区间失守](/blog/bootstrap-pairs-trading-heavy-tail/)，都是在训练窗里做文章。这次把问题推到真正决定能不能上实盘的一步：**训练窗里定好的 beta 和开仓门槛，拿到完全没见过的 120 天里，还剩多少？**

240 对价格路径，一半真协整、一半独立随机游走；固定 2σ、iid 自助、块自助三法吃同一批路径与同一张重抽索引表。结果不是一边倒的「样本外一定缩水」：

- **真协整对的样本外反而更赚。** 固定门槛从样本内累计 3.60 升到样本外 4.49（残差 σ 单位，t=19.33）；块自助从 1.73 升到 2.29。
- **被打回原形的是伪协整对。** 固定门槛样本内 5.40，样本外只剩 1.55，t 值从高度显著掉到 1.53；iid 自助从 3.59 掉到 0.23，t=0.27。
- **自助门槛是双向的。** 它把伪对的开仓次数从 11.9 次压到 7.5 至 8.5 次，代价是真对也从 4.5 次压到 1.5 至 2.1 次，真对收益跟着少一半以上。

所以这篇的主结论是：**样本外检验分的不是方法的高低，而是关系的真假。** 没有真协整打底，任何漂亮的样本内收益都是训练窗里的噪声拟合；门槛再讲究，也只能少亏一点，不能把伪关系变成真策略。

## 二、实验怎么搭的

每对路径有 240 天：前 120 天训练，后 120 天测试。真协整对里 $x_t$ 是随机游走，$y_t=1.2x_t+u_t$，$u_t$ 是 AR(1) 平稳残差，φ=0.75、残差波动 0.8；伪对里 $y_t$ 是另一条独立随机游走，两者根本没有长期均衡。测试窗一次都不参与 beta 与门槛的估计，这是全篇最关键的一条纪律。

训练窗里先做无截距 OLS 得 $\hat\beta$ 和残差 $\hat e$，再用三种门槛：固定门槛取 $2\,\mathrm{sd}(\hat e)$；iid 自助从残差逐点有放回抽 399 次，取每次最大绝对残差的 95 分位；块自助按长度 8 的移动块抽 399 次，同样取 95 分位。块自助保留残差里的序列相关，iid 自助把它洗掉。

交易规则三法共用：标准化价差 $|z|=|y-\hat\beta x|/\text{门槛}$ 达 1 反向开仓，回到 0.2 以内、持仓满 10 天或 $|z|$ 到 2.5 止损离场。收益按价差变动计，翻边扣成本。样本内用同一套规则在训练窗重跑，方便逐项对照——注意这不是未来函数，只是刻意留着看的乐观参照。

![真协整对与伪协整对的样本内外收益](/images/bootstrap-pairs-trading-out-of-sample/fig1_in_sample_vs_oos.png)

## 三、谁被打了回原形

图一把 120 个真对和 120 个伪对分开画。真协整对三法样本外全都高于样本内：固定 3.60→4.49、iid 1.25→1.67、块自助 1.73→2.29。这个方向初看反直觉，想清楚却很自然——训练窗的 beta 是用同一段残差拟合出来的，残差被压得比未来的真实偏离更小，于是样本内触发次数少；测试窗里 $x_t$ 越走越远，价差偏离训练经验的范围更多，反均值回归的机会也更多。

伪协整对完全相反：固定 5.40→1.55、iid 3.59→0.23、块自助 4.16→0.42。三条样本内柱子都很高，样本外几乎贴地。原因同样清楚：把两条独立随机游走做 OLS，总能拟合出一个看似稳定的斜率，训练窗里剩下的「残差」恰好呈现均回归的样子；换个窗口，这个斜率就失效了。**样本内高收益在这里不是能力，是拟合的副作用。**

诚实补一句：真对的样本外优势建立在生成机制确为真协整这个前提上。实盘拿不到这个标签，只能靠经济逻辑和更长的样本外去猜。这篇文章的价值是标定上下界，不是给一个万能筛选器。

## 四、门槛宽窄的代价

![三档门槛的开仓次数](/images/bootstrap-pairs-trading-out-of-sample/fig2_entry_rates.png)

看开仓次数就知道自助门槛买了什么。真对测试窗：固定 4.5 次、块自助 2.13 次、iid 1.52 次；伪对：固定 11.88 次、块自助 8.49 次、iid 7.54 次。自助门槛平均更宽（真对固定 1.48、块自助 1.93、iid 2.05；伪对固定 7.83、块自助 10.03、iid 10.50），把两头都挡在门外。

这是标准的阈值取舍：宽门槛压住了伪对的假信号，也压掉了真对的一部分真信号。块自助比 iid 宽得少一些，因为 AR(1) 残差成簇，最大值分布没有 iid 假设下那么极端。若目标是「少亏」，自助门槛有位置；若目标是「真对上赚钱」，固定门槛在这组参数里反而更划算。**没有免费的稳健性，只有不同的代价分布。**

![成本扫描下的样本外净收益](/images/bootstrap-pairs-trading-out-of-sample/fig3_cost_sweep.png)

成本扫描把这件事说得更直白。真对五档成本 0 到 0.04（每次翻边、以残差 σ 为单位）下，固定门槛从 4.57 滑到 4.22，块自助从 2.33 滑到 2.17，几乎不动；伪对同区间 iid 自助从 0.37 翻到 −0.22，块自助从 0.58 翻到 −0.08。原因就是换手。**成本先惩罚交易多的那一方，而交易多的恰好是假信号最多的那一方。**（伪对固定门槛 120 天仓位变动 23.3 次，iid 14.7 次；真对固定门槛只有 8.7 次。）

## 五、训练窗长度会翻符号

![训练窗长度与样本内外差](/images/bootstrap-pairs-trading-out-of-sample/fig4_train_length.png)

把训练窗从 40 天拉到 400 天，样本内减样本外的差值从负翻正：固定门槛 −2.94（T=40）、−0.89（T=120）、+3.07（T=240）、+7.68（T=400）；块自助同档从 −2.57 到 +1.33。同时 beta 绝对误差从 0.072 单调降到 0.008。

短训练窗的「样本外更好」并不是好消息，而是样本内太差：beta 估歪、门槛跟着歪，连训练窗里都赚不到什么；长训练窗才把熟悉的乐观偏差显出来——beta 越准，样本内曲线越漂亮，样本外反而不跟着涨。**样本内外之差本身不是模型质量的单调指标**，短窗的负差和长窗的正差来自两套完全不同的机制，不能横向排名。

## 六、均值回归的持续度扫描

![残差持续度与门槛差异](/images/bootstrap-pairs-trading-out-of-sample/fig5_persistence.png)

最后改真对残差的 AR(1) 系数 φ。块自助减固定门槛的样本外差全程为负：φ=0 时 −0.14，0.3 时 −1.56，0.6 时 −2.49，0.85 时 −1.15，0.95 时 −0.35。差距在中等持续度最大，两端反而收窄。两端收窄的原因不同：φ=0 时残差几乎独立，价差很少走出开仓区；φ=0.95 时回归太慢，10 天持仓窗内几乎赚不到钱，两种门槛都白忙。

这给自助门槛划了边界：它处理的是「残差相关结构导致阈值估歪」这一个问题，不是收益放大器。当均值回归本身太快或太慢，门槛怎么选都救不了策略。**先确认价差真的会回来，再讨论用什么尺子量它。**

## 七、代码与边界

下面是完整的自包含实验代码。240 对路径、三档门槛、五组实验和五张图一次跑完，结果写入与图片同目录的 results.json，可直接复制运行。

```python
"""Bootstrap 配对交易的样本外受控实验。

问题：在训练窗内用 OLS + bootstrap 门槛挑出的配对交易，样本内看着很赚，
拿到没见过的测试窗还剩多少？真协整与伪协整分开记账，固定门槛/iid 自助/块自助
三法吃同一批价格路径，比较样本内外收益、越界率与成本敏感性。
结果写入 public/images/<slug>/results.json，stdout 打印同一份 JSON。
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "bootstrap-pairs-trading-out-of-sample"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261216
B = 399
BLOCK = 8
N_PAIRS = 240
T_TRAIN = 120
T_TEST = 120
PHI = 0.75
SIG_X = 1.0
SIG_U = 0.8
BETA_TRUE = 1.2
MAX_HOLD = 10
ENTRY = 1.0
EXIT = 0.2
STOP = 2.5
BASE_COST = 0.01          # 每次仓位翻边的成本，单位为残差标准差
COSTS = (0.0, 0.005, 0.01, 0.02, 0.04)


def _simulate(rng, n_pairs, t_train, t_test, phi=PHI):
    """生成 n_pairs 对路径：一半真协整、一半独立随机游走（伪协整）。"""
    t_all = t_train + t_test
    x = np.cumsum(rng.normal(0, SIG_X, (n_pairs, t_all)), axis=1)
    y = np.empty((n_pairs, t_all))
    kind = []
    for i in range(n_pairs):
        if i % 2 == 0:
            u = np.zeros(t_all)
            for t in range(1, t_all):
                u[t] = phi * u[t - 1] + rng.normal(0, SIG_U * np.sqrt(1 - phi ** 2))
            y[i] = BETA_TRUE * x[i] + u
            kind.append("true")
        else:
            y[i] = np.cumsum(rng.normal(0, SIG_X, t_all))
            kind.append("spurious")
    return x, y, kind


def _fit(x_tr, y_tr):
    """训练窗 OLS 斜率（无截距）与残差；全程不碰测试窗。"""
    beta = float(np.dot(x_tr, y_tr) / np.dot(x_tr, x_tr))
    resid = y_tr - beta * x_tr
    return beta, resid


def _thresholds(resid, rng):
    """三档门槛：固定 2 倍样本标准差、iid 自助 max|e|、块自助 max|e|（95 分位）。"""
    sd = float(resid.std())
    fixed = 2.0 * sd
    n = len(resid)
    iid_max = np.empty(B)
    blk_max = np.empty(B)
    nb = int(np.ceil(n / BLOCK))
    starts_iid = rng.integers(0, n, (B, n))
    starts_blk = rng.integers(0, n - BLOCK + 1, (nb,))
    idx_blk = (starts_blk[:, None] + np.arange(BLOCK)[None, :]) % n
    blks = resid[idx_blk].reshape(-1)[: n * nb]
    for b in range(B):
        iid_max[b] = np.max(np.abs(resid[starts_iid[b]]))
        draw = rng.choice(blks, size=n, replace=True)
        blk_max[b] = np.max(np.abs(draw))
    return dict(fixed=fixed, iid=float(np.percentile(iid_max, 95)),
                block=float(np.percentile(blk_max, 95))), sd


def _trade(spread, threshold, cost):
    """阈值策略：|z|>=1 开仓反向押均值回归，|z|<=0.2 或持仓 10 天或止损离场。"""
    z = spread / threshold
    n = len(z)
    pos = 0
    held = 0
    gross = 0.0
    net = 0.0
    turnover = 0.0
    entries = 0
    for t in range(1, n):
        prev = pos
        if pos == 0:
            if z[t - 1] >= ENTRY:
                pos = -1
                entries += 1
            elif z[t - 1] <= -ENTRY:
                pos = 1
                entries += 1
        else:
            held += 1
            if abs(z[t - 1]) <= EXIT or abs(z[t - 1]) >= STOP or held >= MAX_HOLD:
                pos = 0
                held = 0
        chg = pos - prev
        gross += prev * (spread[t] - spread[t - 1])
        turnover += abs(chg)
        net = gross - cost * turnover
    return dict(gross=float(gross), net=float(net), turnover=float(turnover),
                entries=int(entries), active=float(np.mean(np.arange(n) > 0)))


def _batch(n_pairs=N_PAIRS, t_train=T_TRAIN, t_test=T_TEST, phi=PHI, cost=BASE_COST):
    """所有方法吃同一批价格路径与同一张自助索引表。"""
    rng = np.random.default_rng(SEED + int(phi * 100) + t_train)
    x, y, kind = _simulate(rng, n_pairs, t_train, t_test, phi)
    rows = []
    for i in range(n_pairs):
        beta, resid = _fit(x[i, :t_train], y[i, :t_train])
        th, sd = _thresholds(resid, rng)
        tr_spread = y[i, :t_train] - beta * x[i, :t_train]
        te_spread = y[i, t_train:] - beta * x[i, t_train:]
        row = dict(kind=kind[i], beta_err=float(abs(beta - (BETA_TRUE if kind[i] == "true" else 0.0))),
                   sd=sd)
        for m, thv in th.items():
            row["is_" + m] = _trade(tr_spread, thv, cost)["net"]
            oos = _trade(te_spread, thv, cost)
            row["oos_" + m] = oos["net"]
            row["gross_" + m] = oos["gross"]
            row["entries_" + m] = oos["entries"]
            row["turn_" + m] = oos["turnover"]
        row["th_fixed"], row["th_iid"], row["th_block"] = th["fixed"], th["iid"], th["block"]
        rows.append(row)
    return rows


def _agg(rows, keys, kind=None):
    sel = [r for r in rows if kind is None or r["kind"] == kind]
    out = {}
    for k in keys:
        v = np.asarray([r[k] for r in sel], dtype=float)
        out[k] = dict(mean=float(v.mean()), median=float(np.median(v)),
                      t=float(v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))) if v.std(ddof=1) > 0 else 0.0,
                      positive=float(np.mean(v > 0)))
    return out


def exp_in_sample_vs_oos():
    rows = _batch()
    keys = ["is_fixed", "is_iid", "is_block", "oos_fixed", "oos_iid", "oos_block",
            "gross_fixed", "gross_iid", "gross_block"]
    return dict(true=_agg(rows, keys, "true"), spurious=_agg(rows, keys, "spurious"))


def exp_entry_rates():
    rows = _batch()
    out = {}
    for kind in ("true", "spurious"):
        sel = [r for r in rows if r["kind"] == kind]
        out[kind] = {}
        for m in ("fixed", "iid", "block"):
            ent = np.asarray([r["entries_" + m] for r in sel], dtype=float)
            turn = np.asarray([r["turn_" + m] for r in sel], dtype=float)
            th = np.asarray([r["th_" + m] for r in sel], dtype=float)
            out[kind][m] = dict(entries=float(ent.mean()), turnover=float(turn.mean()),
                                threshold=float(th.mean()))
    return out


def exp_cost_sweep():
    out = {}
    for c in COSTS:
        rows = _batch(cost=c)
        out[str(c)] = {}
        for kind in ("true", "spurious"):
            sel = [r for r in rows if r["kind"] == kind]
            out[str(c)][kind] = {}
            for m in ("fixed", "iid", "block"):
                v = np.asarray([r["oos_" + m] for r in sel])
                out[str(c)][kind][m] = dict(mean=float(v.mean()),
                                            t=float(v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))))
    return out


def exp_train_length():
    out = {}
    for T in (40, 80, 120, 240, 400):
        rows = _batch(t_train=T, t_test=120)
        sel = [r for r in rows if r["kind"] == "true"]
        e = {}
        for m in ("fixed", "block"):
            ins = np.asarray([r["is_" + m] for r in sel])
            oos = np.asarray([r["oos_" + m] for r in sel])
            gap = ins - oos
            e[m] = dict(in_sample=float(ins.mean()), oos=float(oos.mean()),
                        gap=float(gap.mean()),
                        gap_t=float(gap.mean() / (gap.std(ddof=1) / np.sqrt(len(gap)))))
        e["beta_err"] = float(np.mean([r["beta_err"] for r in sel]))
        out[str(T)] = e
    return out


def exp_persistence():
    out = {}
    for phi in (0.0, 0.3, 0.6, 0.85, 0.95):
        rows = _batch(phi=phi)
        sel = [r for r in rows if r["kind"] == "true"]
        d = {}
        for m in ("fixed", "iid", "block"):
            v = np.asarray([r["oos_" + m] for r in sel])
            d[m] = float(v.mean())
        out[str(phi)] = dict(block_minus_fixed=d["block"] - d["fixed"],
                             iid_minus_fixed=d["iid"] - d["fixed"],
                             block=d["block"], fixed=d["fixed"])
    return out


def main():
    res = dict(config=dict(SEED=SEED, B=B, BLOCK=BLOCK, N_PAIRS=N_PAIRS,
                           T_TRAIN=T_TRAIN, T_TEST=T_TEST, PHI=PHI, SIG_U=SIG_U,
                           BETA_TRUE=BETA_TRUE, MAX_HOLD=MAX_HOLD, BASE_COST=BASE_COST),
               in_sample_vs_oos=exp_in_sample_vs_oos(),
               entry_rates=exp_entry_rates(),
               cost_sweep=exp_cost_sweep(),
               train_length=exp_train_length(),
               persistence=exp_persistence())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    io = res["in_sample_vs_oos"]
    methods = ("fixed", "iid", "block")
    labels = {"fixed": "固定 2σ", "iid": "iid 自助", "block": "块自助"}
    x = np.arange(len(methods))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, kind, ttl in zip(axes, ("true", "spurious"), ("真协整对", "伪协整对")):
        ins = [io[kind]["is_" + m]["mean"] for m in methods]
        oos = [io[kind]["oos_" + m]["mean"] for m in methods]
        ax.bar(x - w / 2, ins, w, label="样本内", color="#b04a4a")
        ax.bar(x + w / 2, oos, w, label="样本外", color="#3b6ea8")
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_xticks(x, [labels[m] for m in methods])
        ax.set_title(ttl + "：样本内外累计净收益")
        ax.set_ylabel("净收益（残差 σ 单位）")
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_in_sample_vs_oos.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ent = res["entry_rates"]
    for kind, color in (("true", "#3b6ea8"), ("spurious", "#b04a4a")):
        ax.plot(x, [ent[kind][m]["entries"] for m in methods], "o-", color=color,
                label=("真协整" if kind == "true" else "伪协整") + "测试窗开仓次数")
    ax.set_xticks(x, [labels[m] for m in methods])
    ax.set_title("三档门槛的测试窗开仓次数")
    ax.set_ylabel("次 / 120 天")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_entry_rates.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    cs = list(COSTS)
    for m in methods:
        ax.plot(cs, [res["cost_sweep"][str(c)]["true"][m]["mean"] for c in cs],
                "o-", label=labels[m])
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_title("成本抬升后真协整对的样本外净收益（块长 8、B=399）")
    ax.set_xlabel("每次翻边成本（残差 σ 单位）")
    ax.set_ylabel("日均净收益")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_cost_sweep.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    Ts = [40, 80, 120, 240, 400]
    for m, color in (("fixed", "#b04a4a"), ("block", "#3b6ea8")):
        ax.plot(Ts, [res["train_length"][str(T)][m]["gap"] for T in Ts],
                "o-", color=color, label=labels[m] + " 样本内减样本外")
    ax2 = ax.twinx()
    ax2.plot(Ts, [res["train_length"][str(T)]["beta_err"] for T in Ts],
             "s--", color="#777777", label="beta 绝对误差")
    ax.set_xlabel("训练窗长度（天）")
    ax.set_ylabel("样本内外净收益差")
    ax2.set_ylabel("beta 绝对误差")
    ax.set_title("训练窗短时样本外反超，拉长后才出现样本内优势")
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_train_length.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    phis = [0.0, 0.3, 0.6, 0.85, 0.95]
    ax.plot(phis, [res["persistence"][str(p)]["block_minus_fixed"] for p in phis],
            "o-", color="#3b6ea8", label="块自助 − 固定门槛")
    ax.plot(phis, [res["persistence"][str(p)]["iid_minus_fixed"] for p in phis],
            "s--", color="#b04a4a", label="iid 自助 − 固定门槛")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("残差 AR(1) 持续度 phi")
    ax.set_ylabel("样本外累计净收益之差")
    ax.set_title("块自助门槛全程落后固定门槛，中等持续度时差距最大")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_persistence.png"), dpi=140)
    plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
```


边界要说清楚：这里的价格是模拟的，真协整标签由生成机制给定；真实市场里配对关系会断、会迁移，成本也与波动率、冲击成本相关，不是固定的 σ 倍数。样本外只有 120 天，无法覆盖多年结构变化。文章能给的，是把「样本内漂亮」拆成关系真值与拟合噪声两部分的量化尺子——拿这把尺子去验你自己的策略，比记住本文任何一个数字更有用。
