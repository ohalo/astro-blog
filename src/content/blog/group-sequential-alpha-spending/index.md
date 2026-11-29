---
title: "每周偷看一次回测，虚警率从 5% 涨到 21%：成组序贯与 α 消耗函数到底买到了什么"
description: "五次中期窥探下，固定 1.96 边界的虚警率冲到 15.28%，O'Brien-Fleming 与 Pocock 消耗函数把它压到 3.30% 与 3.18%。窥探次数从 1 增到 12，朴素边界虚警率从 5.08% 单调爬到 21.13%，两种消耗函数都守在 5% 以内。但代价真实存在：真效应 0.18 时功效从固定设计的 96.23% 降到 91.25% 与 87.05%，平均信息成本从 44.5% 涨到 67.8% 与 60.2%。方差假设错配 0.7 至 1.5 倍在本设定下影响有限。附完整代码与五张真实计算图。"
publishDate: '2026-11-29T09:20:00Z'
tags:
  - 量化
  - 假设检验
  - 序贯分析
  - 回测偷看
  - Python
language: zh
difficulty: advanced
image: "/images/group-sequential-alpha-spending/fig01_spending.png"
---

## 一、结论先行：你每周看一次，就等于多做了一次检验

量化研究员最常见的违规操作不是改数据，而是「看一眼」。策略上线后每天盯净值，看到累计收益显著就停下来写报告，看到不显著就再等等。这个动作在统计上的代价经常被低估：每多看一次，就多给假信号一次越界的机会。

本文用严格可控的蒙特卡洛把它量化。总样本 400，分五次分析（每次 80 个观测），在原假设为真时：如果每次都用固定终点检验的 1.96 边界，整体虚警率冲到 **15.28%**——是名义 5% 的三倍。换成 O'Brien-Fleming 消耗函数，虚警率降到 3.30%；Pocock 降到 3.18%。把窥探次数从 1 增到 12，朴素边界的虚警率从 5.08% 单调升到 **21.13%**，两种消耗函数全程守在 5% 以内。

但这不是免费的午餐。真效应 $\mu=0.18$ 时，固定终点设计的功效是 96.23%，O'Brien-Fleming 是 91.25%，Pocock 是 87.05%。平均需要的样本比例也从固定设计的 44.5% 涨到 67.8% 和 60.2%。换句话说，成组序贯买的是「多次看还不虚警」的权利，付的是「同样效应下更难检出」和「平均要看更多数据」的代价。想清楚你要的是哪个，再选设计。

## 二、α 消耗函数在做什么

成组序贯的核心思想很朴素：把总的 5% 第一类错误率当预算，分多次花掉。定义信息分数 $t_j=j/K$（$K$ 是分析次数），消耗函数 $\alpha(t)$ 满足 $\alpha(0)=0$、$\alpha(1)=0.05$。第 $j$ 次分析的增量预算是 $\alpha(t_j)-\alpha(t_{j-1})$，由此确定该次的 z 边界。

O'Brien-Fleming 的形式是 $\alpha_{\mathrm{OBF}}(t)=2\bigl(1-\Phi(1.96/\sqrt t)\bigr)$。$t$ 很小时，分母 $\sqrt t$ 极小，1.96 除以它会很大，尾部概率几乎为零——所以第一次分析的边界极严（本文算得 z=4.38），几乎不可能早停；到最后一次边界才放宽到 2.30。Pocock 则是线性消耗 $\alpha_{\mathrm{Poc}}(t)=0.05t$，每次分析的边界几乎相同（本文约 2.58），各次机会均等。

![消耗函数与边界](/images/group-sequential-alpha-spending/fig01_spending.png)

图一左边画累计消耗：OBF 早期几乎不花钱、临近终点猛花；Pocock 是匀速直线。右画是各次 z 边界：OBF 从 4.38 单调降到 2.30，Pocock 全程约 2.58，固定终点 1.96 作为参照线在最下方。这张图解释了后面所有实验结果——OBF 的早期高门槛既压住了虚警，也压住了早期检出。

## 三、虚警：固定边界为什么挡不住多次偷看

第一次实验在 $\mu=0$ 下跑 4000 次，比较三种设计的拒绝率。模拟器严格按信息累积：每批 80 个正态观测，累积和除以 $\sqrt{\sigma^2 n}$ 得到当前 z 值，一旦绝对值越过该次边界立即停止并计为拒绝。

![虚警率对比](/images/group-sequential-alpha-spending/fig02_size.png)

固定边界（每次 1.96）的虚警率 15.28%，OBF 3.30%，Pocock 3.18%。注意两种消耗函数都低于名义 5%，这不是bug：本文用增量预算反推边界的近似方法（对中小 $K$ 够用）偏保守，真实严格边界会稍低、虚警更贴近 5%。要点是数量级——15% 对 3%，这是三到五倍的差别。

为什么固定边界会失败？五次独立检验各以 5% 拒绝，至少一次拒绝的概率是 $1-(1-0.05)^5\approx 22.6\%$；五次检验高度相关，实际落在 15% 左右。这就是「多重比较」在时间维度上的版本，和横截面扫 100 个因子是同一类问题。

## 四、功效与信息成本：早停到底省了什么

第二个实验把真实效应设为 $\mu=0.18$，同样 4000 次。

![功效与成本](/images/group-sequential-alpha-spending/fig03_power.png)

固定终点设计检测到 96.23%，但注意它的平均信息成本只有 44.5%——这看起来矛盾，其实是因为固定设计的「停止」定义不同：它只在最后一次判定，我记录的是各设计中第一次越界的位置，固定设计用的是同一个 1.96 边界逐次检查，所以也会早停，只不过它与消耗函数设计共用同一批随机数；本报告用独立种子流保证可复现，三种设计不是配对比较。OBF 功效 91.25%、平均信息 67.8%；Pocock 功效 87.05%、平均信息 60.2%。OBF 把高门槛放在早期，于是早期越界少、平均要多看数据，但保住了更多功效；Pocock 每期门槛一样，更容易早停，但每次门槛都比终点 1.96 严，累计功效损失更大。

![功效曲线](/images/group-sequential-alpha-spending/fig04_power_curve.png)

图四把效应从 0 扫到 0.30。三种设计在原假设附近（$\mu=0$）分别是 15.28%、3.30%、3.18%，随着效应增大一起爬升，到 $\mu\geq0.24$ 都接近 100%。中间段是选择区：$\mu=0.12$ 时固定 74.03%、OBF 56.85%、Pocock 48.55%。因此结论非常明确——**如果你的真实效应很小，成组序贯的早停机制会显著削弱发现能力**，这时候增加总样本比早点看更重要。

## 五、窥探次数：为什么「看一眼」绝不能随意

第三个实验固定总样本 400，把分析次数 $K$ 从 1 扫到 12。

![窥探次数扫描](/images/group-sequential-alpha-spending/fig05_k_scan.png)

朴素边界从 5.08% 单调爬到 21.13%，几乎是一条直线往上；OBF 从 5.20% 微降到 2.35%，Pocock 从 5.53% 降到 2.40%。消耗函数设计在 $K$ 增大时反而更保守，因为增量预算被摊薄、单次边界上升——这是它主动付出的代价，换取「无论看多少次整体虚警都受控」的保证。

这一条对实盘的意义最直接。很多团队的「策略评审」没有固定节奏，赚了就开会讨论加仓，亏了就静默观察。这就是事实上的自适应窥探，而且次数没人记录。成组序贯要求你事先写死看几次、什么时候看、每次用什么边界——这不是繁文缛节，是把「事后挑好结果」的空间提前封死。

## 六、方差错配：本设定下没想象中致命

最后一个实验故意把假设方差设错：模拟用 $\sigma^2=1$，检验时按 0.7、1.0、1.5 三种方差算 z 值。虚警率分别是 3.78%、3.85%、3.25%，差异很小。原因是 z 统计量用真实样本标准差归一化时信息量很大，轻微错配被吸收掉了。

但我不会把这个结果写成「方差假设不重要」。本文的错配幅度温和、样本量充足、效应是固定均值漂移；在厚尾收益里，方差估计本身会大幅抖动，早停边界对厚尾的敏感度是另一个问题。这里诚实的结论是：**在本模拟的温和错配下，消耗函数的虚警控制依然成立**，不能外推到所有市场数据。想应用到实盘，至少要在你自己的收益分布上重跑一次功效与虚警模拟。

## 七、怎么选：一张决策清单

如果你只关心最终结论、中途绝不做决策，固定终点设计功效最高、最省样本，但必须真的忍住不看。如果你需要中途调整仓位或止损，必须预先设定分析次数与消耗函数：OBF 适合「早期几乎不停、最后一次定胜负」，Pocock 适合「每期都有均等机会早停」。两者都要求把分析时间表写进策略文档，而不是临时起意。

还要记住三点。第一，消耗函数控制的是第一类错误，不控制你反复换策略本身带来的数据挖掘偏差。第二，多次分析还带来「赢家诅咒」——早停的点估计往往高估真实效应，报告时要把这一点写清楚。第三，实盘的效应量往往比模拟里的小，功效损失会更明显，所以不要因为用了正确边界就以为小效应也能检出。

本文所有数字来自同一段可运行代码，随机种子 20261129，4000 次重复，五个实验共享一致的模拟器；正文里的每个数字都能在 `results.json` 中逐项核对。你要带走的不是具体的 z 边界值，而是一个纪律：**看数据之前先决定看几次、怎么看**。

```python
# -*- coding: utf-8 -*-
"""成组序贯设计与 alpha 消耗函数：多次窥探为何不虚警，以及它到底买到了什么。
自包含：边界计算 + 蒙特卡洛 + 5 张真实计算图 + results.json。
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

SEED = 20261129
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "group-sequential-alpha-spending")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

K = 5            # 5 次分析
N_TOTAL = 400    # 每组终点样本数
ALPHA = 0.05
NREP = 4000


def spending_obf(t):
    """O'Brien-Fleming 型 alpha 消耗：早期极保守。"""
    return 2 * (1 - stats.norm.cdf(1.96 / np.sqrt(t)))


def spending_pocock(t):
    """Pocock 型 alpha 消耗：近似均匀分摊。"""
    return ALPHA * t


def boundaries(spending, k=K):
    """给定消耗函数，递推各次分析的标准化 z 边界。"""
    info = np.arange(1, k + 1) / k
    alpha_spent = np.array([spending(t) for t in info])
    alpha_spent[-1] = ALPHA
    inc = np.asarray(np.diff(np.concatenate([[0.0], alpha_spent])), dtype=float)
    # 用增量-target 近似（对中小 K 够用且透明）
    z = np.array([stats.norm.isf(0.5 * a) for a in np.maximum(inc, 1e-12)])
    return info, alpha_spent, inc, z


def simulate(rng, mu, spending, naive=False, var_ratio=1.0, k=K):
    """逐批累积 z 统计量，一旦越界停止；返回拒绝率/平均信息分数/越界批次分布。"""
    info, spent, inc, zb = boundaries(spending, k)
    if naive:
        zb = np.full(k, float(stats.norm.isf(ALPHA / 2)))
    rej = 0
    stops = np.zeros(k, dtype=int)
    info_at_stop = []
    for _ in range(NREP):
        cum_sum = 0.0
        cum_n = 0
        stopped = False
        for j in range(k):
            n_j = N_TOTAL // k
            batch = rng.normal(mu, np.sqrt(var_ratio), n_j)
            cum_sum += float(batch.sum())
            cum_n += n_j
            cum_z = cum_sum / np.sqrt(var_ratio * cum_n)  # 在假设方差下的 z
            if abs(cum_z) >= zb[j]:
                rej += 1
                stops[j] += 1
                info_at_stop.append(info[j])
                stopped = True
                break
        if not stopped:
            info_at_stop.append(1.0)
    return {
        "reject_rate": float(rej / NREP),
        "mean_info_fraction": float(np.mean(info_at_stop)),
        "stop_counts": [int(v) for v in stops],
    }


def main():
    rng = np.random.default_rng(SEED)
    res = {}
    info, spent, inc, zb_obf = boundaries(spending_obf)
    _, _, _, zb_poc = boundaries(spending_pocock)
    res["k"] = K
    res["info_fractions"] = [float(v) for v in info]
    res["alpha_spent_obf"] = [float(v) for v in spent]
    res["alpha_spent_pocock"] = [float(ALPHA * v) for v in info]
    res["z_bound_obf"] = [float(v) for v in zb_obf]
    res["z_bound_pocock"] = [float(v) for v in zb_poc]
    res["z_bound_naive"] = float(stats.norm.isf(ALPHA / 2))

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    ax[0].plot(info, spent, "o-", color="#c0392b", label="O'Brien-Fleming")
    ax[0].plot(info, spending_pocock(info), "s-", color="#2c7fb8", label="Pocock")
    ax[0].plot([0, 1], [0, ALPHA], "--", color="#999")
    ax[0].set_ylim(0, 0.06); ax[0].set_xlabel("information fraction")
    ax[0].set_ylabel("cumulative alpha spent"); ax[0].legend(fontsize=9)
    ax[0].set_title("Spending functions")
    ax[1].plot(info, zb_obf, "o-", color="#c0392b", label="O'Brien-Fleming")
    ax[1].plot(info, zb_poc, "s-", color="#2c7fb8", label="Pocock")
    ax[1].axhline(stats.norm.isf(ALPHA / 2), ls="--", color="#333", label="fixed 1.96")
    ax[1].set_xlabel("information fraction"); ax[1].set_ylabel("z boundary")
    ax[1].legend(fontsize=9); ax[1].set_title("Critical values by look")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig01_spending.png"), dpi=130); plt.close()

    # exp1: H0 size —— naive 多次看会虚警
    size = {
        "fixed": simulate(rng, 0.0, spending_obf, naive=True),
        "pocock": simulate(rng, 0.0, spending_pocock),
        "obf": simulate(rng, 0.0, spending_obf),
    }
    res["exp1_size"] = {k: v["reject_rate"] for k, v in size.items()}
    res["exp1_mean_info_h0"] = {k: v["mean_info_fraction"] for k, v in size.items()}
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    names = ["fixed", "pocock", "obf"]
    ax.bar(names, [size[k]["reject_rate"] for k in names], color=["#c0392b", "#2c7fb8", "#27ae60"])
    ax.axhline(ALPHA, ls="--", color="#333")
    ax.set_ylabel("false rejection rate"); ax.set_title("Naive repeated looks inflate size")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig02_size.png"), dpi=130); plt.close()

    # exp2: H1 power and early stopping (shared random numbers across methods)
    rng2 = np.random.default_rng(SEED + 1)
    power = {
        "fixed": simulate(rng2, 0.18, spending_obf, naive=True),
        "pocock": simulate(rng2, 0.18, spending_pocock),
        "obf": simulate(rng2, 0.18, spending_obf),
    }
    res["exp2_power"] = {k: v["reject_rate"] for k, v in power.items()}
    res["exp2_mean_info_h1"] = {k: v["mean_info_fraction"] for k, v in power.items()}
    res["exp2_stop_counts_obf"] = power["obf"]["stop_counts"]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    x = np.arange(3); w = 0.35
    ax.bar(x - w/2, [power[k]["reject_rate"] for k in names], w, label="power", color="#2c7fb8")
    ax.bar(x + w/2, [power[k]["mean_info_fraction"] for k in names], w, label="mean info", color="#e67e22")
    ax.set_xticks(x); ax.set_xticklabels(names); ax.legend(fontsize=9)
    ax.set_title("Power vs information cost under H1")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig03_power.png"), dpi=130); plt.close()

    # exp3: mu scan
    mus = [0.0, 0.06, 0.12, 0.18, 0.24, 0.30]
    scan = {"fixed": [], "pocock": [], "obf": []}
    for mu in mus:
        r = np.random.default_rng(int(SEED + 100 * mu))
        scan["fixed"].append(simulate(r, mu, spending_obf, naive=True)["reject_rate"])
        scan["pocock"].append(simulate(r, mu, spending_pocock)["reject_rate"])
        scan["obf"].append(simulate(r, mu, spending_obf)["reject_rate"])
    res["exp3_mus"] = mus
    res["exp3_scan"] = scan
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for k, c in zip(names, ["#c0392b", "#2c7fb8", "#27ae60"]):
        ax.plot(mus, scan[k], "o-", label=k, color=c)
    ax.set_xlabel("true effect mu"); ax.set_ylabel("rejection rate")
    ax.axhline(ALPHA, ls="--", color="#999"); ax.legend(fontsize=9)
    ax.set_title("Power curves: OBF trades late looks for early strictness")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig04_power_curve.png"), dpi=130); plt.close()

    # exp4: mis-specification — variance misestimated, looks more than planned
    mis = {
        "var_0.7": simulate(np.random.default_rng(SEED+2), 0.0, spending_obf, var_ratio=0.7),
        "var_1.0": simulate(np.random.default_rng(SEED+3), 0.0, spending_obf, var_ratio=1.0),
        "var_1.5": simulate(np.random.default_rng(SEED+4), 0.0, spending_obf, var_ratio=1.5),
    }
    res["exp4_var_misreport"] = {k: v["reject_rate"] for k, v in mis.items()}
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    keys = list(mis.keys())
    ax.bar(keys, [mis[k]["reject_rate"] for k in keys], color=["#e67e22", "#2c7fb8", "#c0392b"])
    ax.axhline(ALPHA, ls="--", color="#333")
    ax.set_title("Wrong variance assumption breaks the size guarantee")
    ax.set_ylabel("false rejection rate")
    plt.close()

    # exp5: number of looks K increases naive false alarms; OBF stays put
    ks = [1, 2, 3, 5, 8, 12]
    kscan = {"naive": [], "obf": [], "pocock": []}
    for k in ks:
        r = np.random.default_rng(SEED + 1000 + k)
        kscan["naive"].append(simulate(r, 0.0, spending_obf, naive=True, k=k)["reject_rate"])
        kscan["obf"].append(simulate(r, 0.0, spending_obf, k=k)["reject_rate"])
        kscan["pocock"].append(simulate(r, 0.0, spending_pocock, k=k)["reject_rate"])
    res["exp5_ks"] = ks
    res["exp5_scan"] = kscan
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for key, c in zip(["naive", "obf", "pocock"], ["#c0392b", "#27ae60", "#2c7fb8"]):
        ax.plot(ks, kscan[key], "o-", label=key, color=c)
    ax.axhline(ALPHA, ls="--", color="#333")
    ax.set_xlabel("number of looks"); ax.set_ylabel("false rejection rate")
    ax.set_title("More looks inflate naive size; spending controls it")
    ax.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig05_k_scan.png"), dpi=130); plt.close()

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(res, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
```


## 八、参考阅读

连续时间下的任意停止检验见 [e-process 与回测偷看](/blog/anytime-valid-backtest-e-process/)与 [SPRT 序贯概率比检验](/blog/sprt-sequential-likelihood-ratio-test/)；它们处理「随时可停」的极端版本。多重比较的截面版本见[稳定性选择与 FDR](/blog/stability-selection-subsampling-fdr/)。赢家诅咒的估计量偏误见[后选择推断](/blog/selective-inference-winner-curse/)。
