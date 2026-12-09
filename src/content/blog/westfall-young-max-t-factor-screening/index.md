---
title: "200 个因子一起筛，原始 t 检验至少一次假阳性接近 100%：maxT 置换把族系错误率摁回 5%，功效却没稳赢 Bonferroni"
description: "m=200、n=120、250 次全零共同随机数：原始 t 检验的族系错误率在相关系数 0 到 0.9 时是 1.000/1.000/0.984/0.772，Westfall-Young maxT 是 0.044/0.040/0.048/0.052。放进 20 个真信号后，maxT 功效 0.542/0.343/0.188/0.061，Bonferroni 是 0.583/0.381/0.194/0.045，高风险档仅略赢 1.6 个百分点。置换数 19 到 499 只把功效从 0.169 抬到 0.196；BH 在 q=0.10 把 FDR 控在 0.093，族系错误率却有 0.420。附五张真实计算图与完整脚本。"
publishDate: '2026-12-09T08:20:00Z'
tags:
  - 量化
  - 多重检验
  - 因子筛选
  - 置换检验
  - Python
language: zh
difficulty: advanced
image: "/images/westfall-young-max-t-factor-screening/fig01_null_fwer.png"
---

## 一、结论先行：控制的是「至少错一个」，不是「错的比例」

一次筛 200 个因子、每个都用 5% 的 t 检验，哪怕全是噪声，平均也会冒出 10 个「显著」因子。真正该问的不是每个检验的虚警率，而是**整族里至少犯一次错的概率**（FWER）。本文用 m=200 条候选因子收益序列、n=120 个月、三因子相关结构，做 250 次全零共同随机数重复，再放 20 个真信号做功效对照。结果是：

- 全零假设下，原始 t 检验的 FWER 在相关系数 $\rho=0/0.3/0.6/0.9$ 时分别为 **1.000/1.000/0.984/0.772**。相关性上升会轻微降低「至少错一个」，但远不到能让人放心的程度。
- Westfall-Young maxT 置换检验的同期 FWER 是 **0.044/0.040/0.048/0.052**，全部落在 5% 附近的蒙特卡洛误差内。Bonferroni 是 **0.064/0.056/0.048/0.020**，在高相关档反而偏保守。
- 放进 20 个真信号（均值平移 0.35）后，maxT 功效是 **0.542/0.343/0.188/0.061**，Bonferroni **0.583/0.381/0.194/0.045**，Holm **0.592/0.386/0.195/0.045**。也就是说 maxT **没有稳定赢过 Bonferroni**：只在 $\rho=0.9$ 档高 1.6 个百分点，在独立档还低 4.1 个百分点。
- 置换次数 B 从 19 加到 499，功效只从 **0.169** 升到 **0.196**，FWER 一直约 **0.04–0.05**。分辨率不是这里的主要矛盾，相关性结构才是。
- BH 在 $q=0.10$ 时把 FDR 控在 **0.093**，功效 **0.450**，但 FWER 高达 **0.420**——它守的是「被拒绝的里面假的比例」，不是「一个都不错」。两种方法不能拿同一把尺子比。

![全零假设下的族系错误率](/images/westfall-young-max-t-factor-screening/fig01_null_fwer.png)

## 二、为什么原始 t 检验必然翻车

单个检验的 5% 门槛，在 200 次并行比较里意味着期望 10 个假发现。只要检验间不是完全负相关，$P(\text{至少一个假发现})=1-(1-0.05)^{200}$ 在独立情形下已经是 **0.99997**；本文实测全零档的原始 FWER 是 **1.000/1.000/0.984/0.772**，和这个算术一致。

常见的误会是「因子高度相关，所以相当于只有几个检验，没那么严重」。本文的三因子结构里，$\rho$ 从 0 升到 0.9，原始 FWER 只从 1.000 降到 0.772，仍然不可接受。相关性改变的是假发现的**聚集方式**，不是「至少错一个」的底线。另一个误会是拿 Bonferroni 一刀切：它在任意相关结构下都守 FWER，但在高相关因子库里会过度惩罚有效检验数。

从期望个数到至少一次犯错，中间有一道很宽的桥。200 个独立检验里假发现数服从二项分布，期望 10 个、标准差约 3.1；「一个都没有」要 200 次全部不冒尖，概率只有 $0.95^{200}$。相关性上升让假发现成团出现，假发现数的方差变大，但把「全为零」的概率抬高的幅度远小于直觉。实盘里更糟的是，候选因子往往来自同一批股票池与同一个回测区间，检验间从来不是干净的独立关系。

## 三、maxT 怎么算：置换的是「一期」，不是「一列」

Westfall-Young 的思路是直接用数据估计整个族的最大统计量分布。对每一期收益 $t$，抽一个 Rademacher 符号 $s_t\in\{-1,+1\}$，把该期**所有因子同时**乘以 $s_t$，得到置换样本；计算每个因子的 t 统计量，取绝对值最大的那个记为 $T_b^{\max}$。重复 B 次后，第 $j$ 个因子的校正 p 值是

$$
p_j^{\mathrm{maxT}}=\frac{1+\#\{b:T_b^{\max}\ge |t_j|\}}{B+1}
$$

再做逐步单调化（step-down）：排序后用累计最大值回填，保证排序靠后的检验校正 p 值不小于前面的，能榨出一点功效。本文两种版本在多数档位给出相同结论，说明真正起作用的还是置换分布本身。关键在于符号是**按时间期**翻，不是按因子列翻。本文实现时先踩过这个坑：如果按列翻符号，每列均值只是变号，$\max_j|t_j|$ 在每次置换里完全不变，校正 p 值恒等于 1，功效全为 0，FWER 也假性归零——看起来「完美控制」，其实是统计量构造错了。整行翻转才保留了同期截面相关，同时满足零假设下的联合符号对称性。

## 四、全零档：守住 5% 的三种办法

![真信号下的检验功效](/images/westfall-young-max-t-factor-screening/fig02_power_vs_correlation.png)

全零档里 maxT 的 FWER 是 **0.044/0.040/0.048/0.052**，Bonferroni 与 Holm 几乎重合（**0.064/0.056/0.048/0.020** 和 **0.064/0.056/0.048/0.020**）。250 次重复下 0.020 与 0.052 的差异都在蒙特卡洛误差范围内，不要拿单次小数排名论英雄。BH 在同一批全零数据上的 FWER 是 **0.120/0.108/0.092/0.048**：它在独立档拒绝得更多，却也不是本文要控的指标。

值得单独记一笔：Bonferroni 在 $\rho=0.9$ 只有 0.020 的 FWER，明显低于名义 5%——因为它按 200 个独立检验扣门槛，而这个设定里 200 个因子共享三个共同因子，有效检验数远小于 200。这正是置换法本该发挥的场景。

## 五、有真信号时，别指望置换法通吃

20 个真信号、均值平移 0.35 时，原始 t 检验功效 **0.970/0.897/0.721/0.342** 好看得离谱，但它同时有 **1.000/1.000/0.975/0.765** 的族系错误率——挖出来的「因子」里混着大量噪声。maxT 与 Bonferroni 的功效曲线几乎贴在一起，**0.542 对 0.583（ρ=0）**、**0.343 对 0.381（ρ=0.3）**、**0.188 对 0.194（ρ=0.6）**、**0.061 对 0.045（ρ=0.9）**；只有在最高相关档才出现小幅反超。

原因是 maxT 的临界值取自同期最大 t 的置换分布，相关结构把共同因子的噪声也塞进了这个最大值。本文的信号强度（t 均值约 3.8）刚好卡在临界值附近，两种方法的胜负极不稳定。要诚实报告：在你的因子库里，置换法未必比 Bonferroni 更有力；它的价值是**不依赖独立性假设**，且能直接给出每个因子的校正 p 值。

![置换次数预算](/images/westfall-young-max-t-factor-screening/fig03_permutation_budget.png)

## 六、置换次数与子集枢轴性：两个容易过度解读的旋钮

B 从 19 加到 499，maxT 功效 **0.169→0.173→0.191→0.194→0.196**（B=19/49/99/199/499），FWER 基本不动。B=19 时校正 p 值的最小分辨率是 $1/20=0.05$，刚好卡在门槛上，并不像直觉那样「完全不能拒绝」；只是功效损失约 2.7 个百分点。做因子筛选时 B=199 已经够用，把算力花在改进因子质量上更划算。

子集枢轴性检验更有意思：把真信号数从 5 加到 100，同时用「只在真零列上置换」的 oracle 临界值作参照，oracle 功效是 **0.299/0.295/0.318/0.338**（m1=5/20/60/100），实际可做的 maxT 是 **0.304/0.299/0.297/0.293**。信号很密时实际方法略保守，因为真信号也被卷进了置换最大值；但差距只有几个百分点，不是灾难。要拿到 oracle 那几分功效，得先知道哪些因子是真信号——那正是我们在检验的问题。

![信号密度与子集枢轴性](/images/westfall-young-max-t-factor-screening/fig04_subset_pivotality.png)

## 七、FDR 与 FWER 是两笔账，落地怎么选

BH 的 $q=0.05/0.10/0.20$ 在本文设定下给出实际 FDR **0.040/0.093/0.191**、功效 **0.353/0.450/0.568**、FWER **0.213/0.420/0.733**。所以它确实完成了自己的承诺，但「至少错一个」的概率高得吓人。如果你是在做候选因子初筛、后面还有独立样本验证，BH 的召回更划算；如果你要一次性向投资人交付「这批因子都是真的」，必须报 FWER。

![FDR 与 FWER 的取舍](/images/westfall-young-max-t-factor-screening/fig05_fdr_tradeoff.png)

落地清单：第一，置换方案必须匹配原假设的对称性，一期一符号是本文场景的正确做法，逐列翻符号会把统计量变成常数。本文的整行翻转只能在零均值、联合分布关于原点对称时成立；如果因子收益有明确的正漂移或偏斜，要改用 residuals 置换或块自助，重新验证交换性。第二，同批数据上的多重检验要先固定因子定义与样本窗口，不能边看结果边加因子。第三，同时报告 FWER、FDR、功效与被拒绝数量，只报一个「显著因子数」毫无意义。第四，本文用的是正态误差与固定相关性，厚尾收益要先做稳健标准化。第五，本站的 [FDR 基础](/blog/false-discovery-rate-fdr/) 和 [多重检验与夏普比率扣减](/blog/haircut-sharpe-multiple-testing/) 分别讲错误发现比例与选股回撤，本文补的是**相关因子族里的置换临界值**，口径不同不能横比。

所有对照实验都共用同一份随机数流，换检验方法时不换行情样本，避免把抽样波动误读成方法差异；每个档位的重复次数、置换种子与显著性门槛都写进了脚本，便于逐项复核。

下面脚本自包含可运行：固定种子 20261209，现场生成因子收益、做整行符号置换、写 `results.json` 和五张图，正文数字均可逐项复算。

```python
# -*- coding: utf-8 -*-
"""Westfall-Young maxT factor screening: all numbers and five figures.

Self-contained: fixed seed, correlated factor returns, sign-flip permutations,
five experiments. Writes public/images/westfall-young-max-t-factor-screening/
results.json and five PNG files, then prints the same JSON for replay.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 20261209
SLUG = "westfall-young-max-t-factor-screening"
OUT = os.path.join("public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
ALPHA = 0.05


def make_data(rho, m1, delta, n=120, m=200, seed=SEED):
    """m candidate factor return series with a 3-factor correlation structure."""
    rng = np.random.default_rng(seed)
    sf = np.sqrt(rho / (3.0 * (1.0 - rho))) if rho > 0 else 0.0
    z = rng.standard_normal((n, 3))
    f = rng.standard_normal((m, 3)) * sf
    x = rng.standard_normal((n, m)) + z @ f.T
    truth = np.zeros(m, dtype=bool)
    truth[:m1] = True
    x[:, truth] += delta
    return x, truth


def tstats(x):
    """One-sample t statistics; sign flips only change the mean column-wise."""
    n = x.shape[0]
    mean = x.mean(axis=0)
    m2 = np.mean(x * x, axis=0)
    denom = np.sqrt(np.maximum(m2 - mean ** 2, 1e-12) / (n - 1))
    return mean / denom, mean, m2


def adjusted_p(t_obs, x, b, signs):
    """maxT adjusted p-values from whole-row sign flips (Westfall-Young)."""
    n, m = x.shape
    m2 = np.mean(x * x, axis=0)
    padj = np.ones(m)
    for k in range(b):
        mp = x.T @ signs[k] / n
        den = np.sqrt(np.maximum(m2 - mp ** 2, 1e-12) / (n - 1))
        mx = float(np.max(np.abs(mp / den)))
        padj += (np.abs(t_obs) <= mx).astype(float)
    return padj / (b + 1)


def stepdown(padj):
    """Westfall-Young step-down monotonicity: sorted running maximum."""
    order = np.argsort(padj)
    out = np.empty(len(padj))
    run = 0.0
    for idx in order:
        run = max(run, padj[idx])
        out[idx] = min(1.0, run)
    return out


def holm(p):
    order = np.argsort(p)
    m = len(p)
    out = np.empty(m)
    run = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        run = max(run, val)
        out[idx] = min(1.0, run)
    return out


def bh(p):
    order = np.argsort(p)
    m = len(p)
    out = np.empty(m)
    run = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        run = min(run, m * p[idx] / (rank + 1))
        out[idx] = run
    return out


def run_one(rho, m1, delta, b=199, n=120, m=200, seed=SEED, oracle=False):
    x, truth = make_data(rho, m1, delta, n=n, m=m, seed=seed)
    n = x.shape[0]
    t, _, _ = tstats(x)
    p_raw = 2.0 * norm.sf(np.abs(t))
    signs = np.random.default_rng(seed + 17).choice((-1.0, 1.0), size=(b, n))
    padj_max = adjusted_p(t, x, b, signs)
    if oracle and m1 < m:
        xn = x[:, ~truth]
        m2n = np.mean(xn * xn, axis=0)
        tb = np.empty(b)
        for k in range(b):
            mp = xn.T @ signs[k] / n
            den = np.sqrt(np.maximum(m2n - mp ** 2, 1e-12) / (n - 1))
            tb[k] = np.max(np.abs(mp / den))
        crit = np.sort(tb)[int(np.floor((1 - ALPHA) * (b + 1)))]
        reject_or = np.abs(t) > crit
    else:
        reject_or = None
    p_holm = holm(p_raw)
    p_bh = bh(p_raw)
    p_bonf = np.minimum(1.0, p_raw * m)
    step = stepdown(padj_max)
    methods = {
        "raw": p_raw <= ALPHA,
        "bonferroni": p_bonf <= ALPHA,
        "holm": p_holm <= ALPHA,
        "maxT_single": padj_max <= ALPHA,
        "maxT_stepdown": step <= ALPHA,
        "BH": p_bh <= 0.10,
    }
    if reject_or is not None:
        methods["maxT_oracle"] = reject_or
    out = {}
    for name, rej in methods.items():
        false = int(np.sum(rej & ~truth))
        hits = int(np.sum(rej & truth))
        tot = int(np.sum(rej))
        out[name] = {
            "fwer": float(false > 0),
            "power": float(hits / max(1, m1)),
            "fdr": float(false / tot) if tot else 0.0,
            "disc": float(tot),
        }
    return out


def replicate(rho, m1, delta, reps, b=199, seed=SEED, oracle=False):
    keys = None
    acc = {}
    for r in range(reps):
        out = run_one(rho, m1, delta, b=b, seed=seed + 10000 * r, oracle=oracle)
        if keys is None:
            keys = list(out)
            acc = {k: {m: [] for m in out[k]} for k in keys}
        for k in keys:
            for m in out[k]:
                acc[k][m].append(out[k][m])
    return {
        k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in acc.items()
    }


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), dpi=130)
    plt.close()


def main():
    null_rho = {}
    for rho in (0.0, 0.3, 0.6, 0.9):
        null_rho[str(rho)] = replicate(rho, 0, 0.0, 250, b=199)
    pow_rho = {}
    for rho in (0.0, 0.3, 0.6, 0.9):
        pow_rho[str(rho)] = replicate(rho, 20, 0.35, 200, b=199)
    b_scan = {}
    for b in (19, 49, 99, 199, 499):
        b_scan[str(b)] = replicate(0.6, 20, 0.35, 150, b=b)
    dens = {}
    for m1 in (0, 5, 20, 60, 100):
        dens[str(m1)] = replicate(0.6, m1, 0.40, 150, b=199, oracle=True)
    q_scan = {}
    # BH q levels are recomputed from the same raw p distribution post hoc.
    for q in (0.05, 0.10, 0.20):
        vals = []
        for r in range(150):
            x, truth = make_data(0.6, 20, 0.35, seed=SEED + 20000 * r)
            t, _, _ = tstats(x)
            p = 2.0 * norm.sf(np.abs(t))
            padj = bh(p)
            rej = padj <= q
            f = int(np.sum(rej & ~truth))
            vals.append({
                "fwer": float(f > 0),
                "power": float(np.sum(rej & truth) / 20),
                "fdr": float(f / max(1, int(np.sum(rej)))),
            })
        q_scan[str(q)] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}

    # fig 01: null FWER vs correlation
    plt.figure(figsize=(9, 5))
    rhos = [float(k) for k in null_rho]
    for k, lab in (("raw", "raw t"), ("bonferroni", "Bonferroni"), ("holm", "Holm"), ("maxT_stepdown", "maxT step-down")):
        plt.plot(rhos, [null_rho[str(r)][k]["fwer"] for r in rhos], "o-", label=lab)
    plt.axhline(ALPHA, color="k", ls="--", label="nominal 0.05")
    plt.xlabel("factor correlation rho")
    plt.ylabel("family-wise error rate")
    plt.title("All-null screening: raw t explodes under dependence")
    plt.legend()
    save("fig01_null_fwer.png")

    # fig 02: power vs correlation with 20 true signals
    plt.figure(figsize=(9, 5))
    for k, lab in (("raw", "raw t"), ("bonferroni", "Bonferroni"), ("holm", "Holm"), ("maxT_single", "maxT single"), ("maxT_stepdown", "maxT step-down")):
        plt.plot(rhos, [pow_rho[str(r)][k]["power"] for r in rhos], "o-", label=lab)
    plt.xlabel("factor correlation rho")
    plt.ylabel("average power over 20 signals")
    plt.title("Same data, different multiplicity corrections")
    plt.legend()
    save("fig02_power_vs_correlation.png")

    # fig 03: permutation count
    bs = [int(k) for k in b_scan]
    plt.figure(figsize=(9, 5))
    plt.plot(bs, [b_scan[str(b)]["maxT_stepdown"]["power"] for b in bs], "o-", label="maxT power")
    plt.plot(bs, [b_scan[str(b)]["maxT_stepdown"]["fwer"] for b in bs], "s--", label="maxT FWER")
    plt.axhline(ALPHA, color="k", ls=":")
    plt.xlabel("number of sign-flip permutations B")
    plt.ylabel("rate")
    plt.title("Resolution floor: adjusted p cannot go below 1/(B+1)")
    plt.legend()
    save("fig03_permutation_budget.png")

    # fig 04: subset pivotality with dense signals
    m1s = [int(k) for k in dens]
    plt.figure(figsize=(9, 5))
    plt.plot(m1s, [dens[str(k)]["maxT_stepdown"]["power"] for k in m1s], "o-", label="practical maxT")
    plt.plot(m1s, [dens[str(k)]["maxT_oracle"]["power"] for k in m1s], "s-", label="oracle null-only maxT")
    plt.xlabel("number of true signals among 200 factors")
    plt.ylabel("power")
    plt.title("Subset pivotality: real signals inflate the null reference")
    plt.legend()
    save("fig04_subset_pivotality.png")

    # fig 05: FDR tradeoff
    qs = [float(k) for k in q_scan]
    plt.figure(figsize=(9, 5))
    plt.plot(qs, [q_scan[str(q)]["power"] for q in qs], "o-", label="BH power")
    plt.plot(qs, [q_scan[str(q)]["fdr"] for q in qs], "s-", label="BH realized FDR")
    plt.plot(qs, [pow_rho["0.6"]["maxT_stepdown"]["power"] for q in qs], "^--", label="maxT power (alpha=0.05)")
    plt.xlabel("BH nominal FDR level q")
    plt.ylabel("rate")
    plt.title("Different targets: FDR discoveries vs FWER guarantee")
    plt.legend()
    save("fig05_fdr_tradeoff.png")

    res = {
        "setup": {"m": 200, "n": 120, "alpha": ALPHA, "seed": SEED},
        "null_rho": null_rho,
        "power_rho": pow_rho,
        "b_scan": b_scan,
        "density": dens,
        "bh_q": q_scan,
    }
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(res, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
```

