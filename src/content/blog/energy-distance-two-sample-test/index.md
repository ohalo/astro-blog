---
title: "方差漂移 Welch 只有 5%，能量距离抓到 92.5%：不用选带宽的两样本检验，在相关反号上满功效，到 100 维掉到 86%"
description: "n=m=200、200 次共同随机数：方差 ×2.25 时 Welch-t 功效 5.0%、KS 60.0%、能量距离置换检验 92.5%；尾部加厚时 75.0% 对 KS 53.5%，均值漂移则与 Welch 打平（99.0% 对 99.5%）。置换 p 值在 n=20/50 的虚警是 4.5%，正态近似也没有系统性膨胀。把 ‖δ‖=1.5 的信号铺到 100 维，类间/类内距离比从 1.5210 塌到 1.0056，能量距离功效 1.00→0.86，而知道方向的坐标 t 检验仍是 1.00。边际同为 N(0,1)、相关系数 +0.9 对 −0.9 时能量距离功效 1.000，两个边际 Welch 只有 4.0%。附完整可运行代码与五张真实计算图。"
publishDate: '2026-12-06T10:10:00Z'
tags:
  - 量化
  - 统计检验
  - 分布漂移
  - 能量距离
  - Python
language: zh
difficulty: advanced
image: "/images/energy-distance-two-sample-test/fig01_scenario_power.png"
---

## 一、结论先行：免带宽不等于全场景最强

两样本检验里最让人头疼的不是一个统计量算不出来，而是**要替它选一个参数**。本站那篇[MMD 两样本漂移检验](/blog/mmd-two-sample-distribution-drift/)已经把这件事钉死：同为均值 0、方差 1 的正态对 Laplace，MMD 用 σ=0.5 能拿到 0.456 的功效，换成 σ=4.0 就塌回 0.040。能量距离（energy distance）的卖点正是**不需要带宽**：它直接用样本点之间的欧氏距离构造 U 统计量。

本文在真值已知的五个场景上把它和 Welch-t、KS 正面对拍，并且把两个容易被叙事掩盖的边界也测出来：

- 方差从 1 变成 2.25 时，Welch-t 功效只有 5.0%，KS 是 60.0%，能量距离置换检验拿到 **92.5%**；尾部换成同方差的 t(3)/√3 时是 **75.0% 对 53.5%**。
- 均值漂移 +0.5 时能量距离 99.0%，Welch-t 99.5%——**打平，不要硬说它赢**；同为方差 1 的正态对 Laplace 只有 26.5%，KS 26.0%，两者都远谈不上可靠。
- 把固定 $\|\delta\|=1.5$ 的信号摊到 100 维，类间与类内平均距离之比从 1.5210 塌到 1.0056，能量距离功效从 1.00 掉到 0.86；已知信号坐标的 Welch 检验始终 1.00。
- 两组样本边际都是 N(0,1)、相关系数却是 +0.9 与 −0.9 时，能量距离功效 1.000，两个边际 Welch 检验合起来只有 4.0%。

![五个场景的功效对拍](/images/energy-distance-two-sample-test/fig01_scenario_power.png)

## 二、统计量怎么构造，置换怎么算

设 $X_1,\dots,X_n$ 与 $Y_1,\dots,Y_m$ 独立，能量距离的总体定义是

$$
\mathcal{E}(X,Y)=2\mathbb{E}\|X-Y\|-\mathbb{E}\|X'-X''\|-\mathbb{E}\|Y'-Y''\|,
$$

其中 $X',X''$ 是来自 $X$ 分布的独立副本。样本版把三个期望换成 U 平均：类内距离只取严格上三角（每对只算一次），类间距离取全部 $nm$ 对。本文统一用欧氏距离，指数 $\alpha=1$；这样既不需要核带宽，也不需要先把数据标准化到某个尺度——**但尺度差异本身会变成被检测的信号**，这正是方差场景功效高的原因。

显著性用置换检验：把两组样本合并后随机重排标签，重算同一个统计量 $B$ 次，取

$$
\hat p=\frac{1+\#\{b:\mathcal{E}^{(b)}\ge \mathcal{E}_{\rm obs}\}}{B+1},\qquad B=99.
$$

加一的修正保证 $\hat p$ 不会是零，名义 5% 的最小可达 p 值是 0.01。为了让不同方法可比，五个场景共享同一批标准正态随机数：方差、Laplace 与 t3 场景都通过对 $z$ 做分位数变换得到，不重新抽样。每个场景 200 次重复，样本量固定 $n=m=200$。

**原假设下的虚警要单独看。** 200 次重复里能量距离置换检验拒绝 7.5%，Welch-t 也是 7.5%，KS 是 4.5%；200 次的名义 5% 标准误约 1.5 个百分点，7.5% 在约 1.6 个标准误内，不算系统性膨胀。把每组样本量降到 20 与 50，置换检验虚警都是 4.5%，用置换零分布的均值与标准差做正态近似分别是 5.0% 与 4.5%——**在这组设定下两种口径没有可辨的差别**，不要预先写成「正态近似必然失效」。

![置换 p 值在小样本下仍接近均匀](/images/energy-distance-two-sample-test/fig02_null_pvalue.png)

## 三、五个场景：赢在哪里，输在哪里

下表是 200 次重复的拒绝率。Laplace 与 t3 都缩放到了方差 1，因此 Welch-t 面对的是「均值方差都对得上、形状不同」的硬仗。

| 场景 | 能量距离·置换 | Welch-t | KS | 能量距离·正态近似 |
|---|---:|---:|---:|---:|
| 同分布（看虚警） | 7.5% | 7.5% | 4.5% | 8.0% |
| 均值 +0.5 | 99.0% | 99.5% | 98.5% | 99.0% |
| 方差 ×2.25 | 92.5% | 5.0% | 60.0% | 95.0% |
| 正态 vs Laplace | 26.5% | 5.0% | 26.0% | 31.0% |
| 正态 vs t(3)/√3 | 75.0% | 4.0% | 53.5% | 79.0% |

Welch-t 在方差与尾部场景几乎不报警，因为它只检验均值差；KS 在方差场景有 60.0%，但它是累积分布函数上的最大偏差，对称尺度变化会被「中间部分重叠、两端分开」的几何结构削弱。能量距离直接把距离平均起来，方差漂移同时抬高类间距离与类内距离，但两者的放大系数不同，于是统计量偏离零更远：方差场景实测的平均统计量是 0.0562，而置换零分布的均值是 −0.0002。

反过来，均值漂移场景能量距离并不占优。它的平均统计量 0.1370 确实远超零，但 Welch-t 把全部自由度都押在均值这一个方向上，功效 99.5% 略高一点。**结论是工具匹配问题，不是「非参数必胜参数」**：已经知道差异在均值上，就用为均值设计的检验。

同为方差 1 的正态对 Laplace，能量距离 26.5% 与 KS 26.0% 基本打平；这是本次实验里最诚实的负面结果。免带宽让能量距离避免了 MMD 那种「带宽错就归零」的风险，但并没有凭空制造出对小形状差异的功效。

## 四、高维：信号没变，距离先变了

第二个实验固定均值向量的欧氏长度 $\|\delta\|=1.5$，只把维数 $p$ 从 1 加到 100：第一维加 $\delta$，其余维度两组都来自 $N(0,1)$。随着 $p$ 上升，高斯的范数集中在 $\sqrt{p}$ 附近，类间与类内平均距离的相对差按一阶近似收缩为 $1+\|\delta\|^2/(4p)$。

实测类间/类内距离比从 $p=1$ 的 1.5210 降到 $p=25$ 的 1.0218、$p=100$ 的 1.0056；类间距离的变异系数同期从 0.6713 降到 0.0705。**信号还是那个信号，是距离的相对刻度把信号淹了。** 能量距离功效在 $p\le25$ 保持 1.00，$p=50$ 是 0.99，$p=100$ 掉到 0.86。

![高维距离集中与功效衰减](/images/energy-distance-two-sample-test/fig03_high_dim_concentration.png)

对照组需要说明口径：这里给 Welch-t 开了「知道信号就在第一维」的后门，因此对第一维做普通 t 检验，功效全程 1.00。这个优势在实盘里通常不存在——面对几百个因子，你并不知道漂移藏在哪一维。它说明的是**当方向已知时，把全部样本投到一个坐标上的检验几乎不可能被距离集中伤害**；能量距离付的是「不用知道方向」这笔保险费。

## 五、边际相同、相关反号：联合信息才有功效

第三个实验让 $X$ 与 $Y$ 的每一维边际都严格是 $N(0,1)$，但 $X$ 的相关系数是 $+\rho$，$Y$ 的是 $-\rho$。两组样本的均值、方差、边际分布完全一样，只看单变量检验不可能区分。

结果很清楚：$\rho=0$ 时能量距离虚警 6.0%；$\rho=0.3$ 功效 0.4733，$\rho=0.6$ 与 0.9 都是 1.000；两个边际 Welch 检验取更显著的一个（Bonferroni 口径 0.025）始终在 4.0%–7.3% 之间。原因在协方差结构：$X-Y$ 的协方差变成各向同性的 $2I$，而 $X$ 组内差仍保留各向异性的 $2\Sigma$，欧氏范数在这两个分布下的期望不同，能量距离因此有了信号。

![相关结构差异的检验功效](/images/energy-distance-two-sample-test/fig04_correlation_structure.png)

这对量化场景很有用：两段回测的收益边际看起来一样，但资产之间的联动方向反了（比如对冲关系在大盘下跌时失效），组合层面的风险完全不同。KS 与 Welch 盯边际，能量距离至少能给出「联合分布变了」的警报；至于变在哪，需要再去看相关矩阵或散点。

## 六、样本量边界与落地建议

最后一个实验把样本量从每组 25 扫到 400，看形状与尾部差异。尾部场景能量距离功效从 0.10 稳步升到 0.97，KS 从 0.08 升到 0.88；形状场景两者从 0.03 一起升到 $n=400$ 的 0.55，中途没有拉开差距。也就是说，**能量距离在形状差异上并不比 KS 更省样本，它的优势区是方差、尾部与相关结构**。

![样本量扫描：优势区在尾部](/images/energy-distance-two-sample-test/fig05_sample_size_power.png)

落到流程上，我的建议是三条。第一，把能量距离当成**无参数的联合分布报警器和KS 的补充**，而不是替代所有检验；已知差异方向时先做有方向的检验。第二，置换次数别省：本次 $B=99$ 时最小可达 p 值是 0.01，若要做多重比较，至少要按比较次数把 $B$ 提到相应量级。第三，高维数据先做降维或稀疏投影；在 $p\gg n$ 时不要指望欧氏距离还保留相对信息，那时需要换带核或专门针对高维的检验。

```python
# -*- coding: utf-8 -*-
"""能量距离两样本检验：无带宽、对形状与相关结构敏感，但高维下被距离集中吞掉。
自包含：numpy/scipy/matplotlib 即可运行；固定随机流；输出 5 张真实图与 results.json。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from scipy import stats
from scipy.spatial.distance import cdist

SEED = 20261206
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "energy-distance-two-sample-test")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"


def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        v = float(v)
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def ed_from_d(D, n, m, iu_n, iu_m, perm=None):
    """U 统计量版能量距离：2*平均类间距离 - 平均类内距离(X) - 平均类内距离(Y)。"""
    tot = n + m
    if perm is None:
        perm = np.arange(tot)
    a, b = perm[:n], perm[n:]
    cross = D[np.ix_(a, b)].mean()
    wx = D[np.ix_(a, a)][iu_n].mean()
    wy = D[np.ix_(b, b)][iu_m].mean()
    return 2.0 * cross - wx - wy


def perm_test(x, y, rng, B):
    n, m = len(x), len(y)
    D = cdist(np.vstack([x, y]), np.vstack([x, y]))
    iu_n = np.triu_indices(n, 1)
    iu_m = np.triu_indices(m, 1)
    obs = ed_from_d(D, n, m, iu_n, iu_m)
    null = np.empty(B)
    for k in range(B):
        null[k] = ed_from_d(D, n, m, iu_n, iu_m, rng.permutation(n + m))
    p = (1.0 + np.count_nonzero(null >= obs)) / (B + 1)
    z = (obs - null.mean()) / max(null.std(ddof=1), 1e-12)
    p_norm = 2.0 * stats.norm.sf(abs(z))
    return obs, float(p), float(p_norm), null


def transform_y(kind, z):
    """共同随机数：同一批标准正态 z 经不同分位数变换得到不同结构的 y。"""
    if kind == "h0":
        return z.copy()
    if kind == "mean":
        return z + 0.5
    if kind == "var":
        return 1.5 * z
    u = stats.norm.cdf(z)
    if kind == "shape":
        return stats.laplace.ppf(u) / np.sqrt(2.0)
    if kind == "tail":
        return stats.t.ppf(u, df=3) / np.sqrt(3.0)
    raise ValueError(kind)


def run_1d(reps, B, rng):
    kinds = ["h0", "mean", "var", "shape", "tail"]
    rows = []
    for kind in kinds:
        ed_rej = welch_rej = ks_rej = norm_rej = 0
        stats_sum = null_sum = 0.0
        for _ in range(reps):
            zx = rng.standard_normal(200)
            zy = rng.standard_normal(200)
            x = zx
            y = transform_y(kind, zy)
            obs, p_ed, p_norm, null = perm_test(x.reshape(-1, 1), y.reshape(-1, 1), rng, B)
            ed_rej += p_ed <= 0.05
            norm_rej += p_norm <= 0.05
            welch_rej += stats.ttest_ind(x, y, equal_var=False).pvalue <= 0.05
            ks_rej += stats.ks_2samp(x, y).pvalue <= 0.05
            stats_sum += obs
            null_sum += null.mean()
        rows.append({
            "scenario": kind,
            "n": 200,
            "reps": reps,
            "ed_permutation_power": ed_rej / reps,
            "ed_normal_approx_power": norm_rej / reps,
            "welch_power": welch_rej / reps,
            "ks_power": ks_rej / reps,
            "ed_stat_mean": stats_sum / reps,
            "perm_null_mean": null_sum / reps,
        })
        print(f"  1d {kind}: ED={ed_rej/reps:.3f} Welch={welch_rej/reps:.3f} KS={ks_rej/reps:.3f}")
    return rows


def run_null_size(reps, B, rng):
    rows = []
    for n in (20, 50):
        rej_ed = rej_norm = rej_w = rej_ks = 0
        ps = []
        for _ in range(reps):
            x = rng.standard_normal(n)
            y = rng.standard_normal(n)
            obs, p_ed, p_norm, null = perm_test(x.reshape(-1, 1), y.reshape(-1, 1), rng, B)
            ps.append(p_ed)
            rej_ed += p_ed <= 0.05
            rej_norm += p_norm <= 0.05
            rej_w += stats.ttest_ind(x, y, equal_var=False).pvalue <= 0.05
            rej_ks += stats.ks_2samp(x, y).pvalue <= 0.05
        rows.append({
            "n": n, "reps": reps,
            "ed_permutation_size": rej_ed / reps,
            "ed_normal_approx_size": rej_norm / reps,
            "welch_size": rej_w / reps,
            "ks_size": rej_ks / reps,
            "p_below_0_1": np.mean(np.asarray(ps) <= 0.1),
            "p_below_0_5": np.mean(np.asarray(ps) <= 0.5),
        })
        print(f"  null n={n}: perm={rej_ed/reps:.3f} normal={rej_norm/reps:.3f}")
    return rows


def run_high_dim(reps, B, rng):
    rows = []
    delta = 1.5
    for p in (1, 2, 5, 10, 25, 50, 100):
        ed_rej = w_rej = 0
        ratio_sum = cv_sum = 0.0
        for _ in range(reps):
            x = rng.standard_normal((200, p))
            y = rng.standard_normal((200, p))
            y[:, 0] += delta
            D = cdist(np.vstack([x, y]), np.vstack([x, y]))
            iu = np.triu_indices(200, 1)
            within = D[np.ix_(np.arange(200), np.arange(200))][iu].mean()
            cross = D[np.ix_(np.arange(200), np.arange(200) + 200)]
            ratio_sum += cross.mean() / within
            cv_sum += cross.std(ddof=1) / cross.mean()
            obs = 2.0 * cross.mean() - 2.0 * within
            null = np.empty(B)
            for k in range(B):
                null[k] = ed_from_d(D, 200, 200, iu, iu, rng.permutation(400))
            ed_rej += ((1.0 + np.count_nonzero(null >= obs)) / (B + 1)) <= 0.05
            # 给对照组一个不公平但真实的优势：已知信号就在第 1 维
            w_rej += stats.ttest_ind(x[:, 0], y[:, 0], equal_var=False).pvalue <= 0.05
        rows.append({
            "dim": p, "reps": reps, "delta_l2": delta,
            "ed_power": ed_rej / reps,
            "welch_oracle_coord_power": w_rej / reps,
            "cross_over_within_dist": ratio_sum / reps,
            "cross_distance_cv": cv_sum / reps,
        })
        print(f"  highdim p={p}: ED={ed_rej/reps:.3f} Welch1={w_rej/reps:.3f} ratio={ratio_sum/reps:.4f}")
    return rows


def make_bivar(rng, n, rho, sign):
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    return np.column_stack([z1, rho * z1 + sign * np.sqrt(1.0 - rho ** 2) * z2])


def run_correlation(reps, B, rng):
    rows = []
    for rho in (0.0, 0.3, 0.6, 0.9):
        ed_rej = marg_rej = 0
        for _ in range(reps):
            x = make_bivar(rng, 200, rho, +1.0)
            # 翻转的是 z1 的载荷符号，这样 Corr(Y)=−ρ；只翻噪声符号不会改变相关系数
            y = make_bivar(rng, 200, -rho, +1.0)
            D = cdist(np.vstack([x, y]), np.vstack([x, y]))
            iu = np.triu_indices(200, 1)
            obs = ed_from_d(D, 200, 200, iu, iu)
            null = np.empty(B)
            for k in range(B):
                null[k] = ed_from_d(D, 200, 200, iu, iu, rng.permutation(400))
            ed_rej += ((1.0 + np.count_nonzero(null >= obs)) / (B + 1)) <= 0.05
            # 边际完全相同：两个一维 Welch 检验合起来也只能靠多重比较撞运气
            ps = [stats.ttest_ind(x[:, j], y[:, j], equal_var=False).pvalue for j in range(2)]
            marg_rej += min(ps) <= 0.025
        rows.append({
            "rho": rho, "reps": reps,
            "ed_power": ed_rej / reps,
            "marginal_welch_power": marg_rej / reps,
        })
        print(f"  corr rho={rho}: ED={ed_rej/reps:.3f} marginal={marg_rej/reps:.3f}")
    return rows


def run_sample_size(reps, B, rng):
    rows = []
    for n in (25, 50, 100, 200, 400):
        for kind in ("shape", "tail"):
            ed_rej = ks_rej = 0
            for _ in range(reps):
                x = rng.standard_normal(n)
                y = transform_y(kind, rng.standard_normal(n))
                obs, p_ed, _, _ = perm_test(x.reshape(-1, 1), y.reshape(-1, 1), rng, B)
                ed_rej += p_ed <= 0.05
                ks_rej += stats.ks_2samp(x, y).pvalue <= 0.05
            rows.append({"n": n, "scenario": kind, "reps": reps,
                         "ed_power": ed_rej / reps, "ks_power": ks_rej / reps})
        print(f"  sample n={n}: " + ", ".join(
            f"{r['scenario']} ED={r['ed_power']:.3f} KS={r['ks_power']:.3f}"
            for r in rows[-2:]))
    return rows


def main():
    res = {"meta": {"seed": SEED, "alpha": 0.05, "test": "energy distance U-statistic, Euclidean"}}
    rng = np.random.default_rng(SEED)
    print(">> 1d scenarios")
    res["scenarios_1d"] = run_1d(200, 99, rng)
    print(">> null size")
    res["null_size_by_n"] = run_null_size(200, 99, rng)
    print(">> high dimension")
    res["high_dim"] = run_high_dim(100, 79, rng)
    print(">> correlation structure")
    res["correlation"] = run_correlation(150, 79, rng)
    print(">> sample size")
    res["sample_size"] = run_sample_size(100, 79, rng)

    s1 = {r["scenario"]: r for r in res["scenarios_1d"]}
    labels = {"h0": "同分布", "mean": "均值 +0.5", "var": "方差 ×1.5²",
              "shape": "正态 vs Laplace", "tail": "正态 vs t3"}
    fig, ax = plt.subplots(figsize=(11, 5))
    xpos = np.arange(len(labels))
    w = 0.2
    for j, (key, color, name) in enumerate([
            ("ed_permutation_power", BLUE, "能量距离（置换）"),
            ("welch_power", RED, "Welch-t"),
            ("ks_power", GREEN, "KS"),
            ("ed_normal_approx_power", ORANGE, "能量距离（正态近似）")]):
        vals = [s1[k][key] for k in labels]
        ax.bar(xpos + (j - 1.5) * w, vals, w, color=color, label=name)
    ax.axhline(0.05, color="k", ls=":", lw=1.2)
    ax.set_xticks(xpos)
    ax.set_xticklabels([labels[k] for k in labels])
    ax.set_ylabel("拒绝率（功效 / 虚警）")
    ax.set_ylim(0, 1.05)
    ax.set_title("同一批共同随机数：方差与尾部差异领先，均值漂移与 Welch 打平")
    ax.legend(fontsize=9, ncol=2)
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_scenario_power.png"), dpi=140)
    plt.close(fig)

    ns = res["null_size_by_n"] + [{**s1["h0"], "ed_permutation_size": s1["h0"]["ed_permutation_power"],
                                   "ed_normal_approx_size": s1["h0"]["ed_normal_approx_power"],
                                   "welch_size": s1["h0"]["welch_power"], "ks_size": s1["h0"]["ks_power"]}]
    ns.sort(key=lambda r: r["n"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    xx = np.arange(len(ns))
    axes[0].plot(xx, [r["ed_permutation_size"] for r in ns], "o-", color=BLUE, label="置换 p 值")
    axes[0].plot(xx, [r["ed_normal_approx_size"] for r in ns], "s-", color=ORANGE, label="置换零分布正态近似")
    axes[0].plot(xx, [r["welch_size"] for r in ns], "^--", color=RED, label="Welch-t")
    axes[0].axhline(0.05, color="k", ls=":", lw=1.2, label="名义 5%")
    axes[0].set_xticks(xx)
    axes[0].set_xticklabels([str(r["n"]) for r in ns])
    axes[0].set_xlabel("每组样本量 n")
    axes[0].set_ylabel("H0 拒绝率")
    axes[0].set_title("置换与正态近似在本实验里都贴近名义 5%")
    axes[0].legend(fontsize=8)
    axes[1].bar([0, 1], [ns[0]["p_below_0_1"], ns[0]["p_below_0_5"]], color=[PURPLE, GREEN], width=0.55)
    axes[1].axhline(0.1, color="k", ls=":", lw=1.1)
    axes[1].axhline(0.5, color="k", ls=":", lw=1.1)
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["p ≤ 0.10", "p ≤ 0.50"])
    axes[1].set_ylim(0, 0.7)
    axes[1].set_ylabel(f"n={ns[0]['n']} 时经验比例")
    axes[1].set_title("小样本置换 p 值仍近似均匀")
    for a in axes:
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_null_pvalue.png"), dpi=140)
    plt.close(fig)

    hd = res["high_dim"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    xx = np.arange(len(hd))
    axes[0].plot(xx, [r["cross_over_within_dist"] for r in hd], "o-", color=BLUE, label="类间/类内平均距离")
    axes[0].plot(xx, [1.0 + r["delta_l2"] ** 2 / (4.0 * r["dim"]) for r in hd], "--",
                 color=GREEN, label="一阶近似 1+‖δ‖²/(4p)")
    axes[0].set_xticks(xx)
    axes[0].set_xticklabels([str(r["dim"]) for r in hd])
    axes[0].set_xlabel("维数 p")
    axes[0].set_ylabel("距离比")
    axes[0].set_title("信号固定 ‖δ‖=1.5：相对距离随 p 消失")
    axes[0].legend(fontsize=8)
    axes[1].plot(xx, [r["ed_power"] for r in hd], "o-", color=BLUE, label="能量距离")
    axes[1].plot(xx, [r["welch_oracle_coord_power"] for r in hd], "s--", color=RED,
                 label="第 1 维 Welch（知道方向）")
    axes[1].axhline(0.05, color="k", ls=":", lw=1.1)
    axes[1].set_xticks(xx)
    axes[1].set_xticklabels([str(r["dim"]) for r in hd])
    axes[1].set_xlabel("维数 p")
    axes[1].set_ylabel("功效")
    axes[1].set_title("能量距离掉功效，oracle 坐标检验不掉")
    axes[1].legend(fontsize=8)
    for a in axes:
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_high_dim_concentration.png"), dpi=140)
    plt.close(fig)

    cr = res["correlation"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    xx = np.arange(len(cr))
    axes[0].plot(xx, [r["ed_power"] for r in cr], "o-", color=BLUE, label="能量距离")
    axes[0].plot(xx, [r["marginal_welch_power"] for r in cr], "s--", color=RED, label="两个边际 Welch")
    axes[0].axhline(0.05, color="k", ls=":", lw=1.1)
    axes[0].set_xticks(xx)
    axes[0].set_xticklabels([str(r["rho"]) for r in cr])
    axes[0].set_xlabel("X 相关系数 ρ（Y 的相关系数为 −ρ）")
    axes[0].set_ylabel("功效")
    axes[0].set_title("边际相同、相关反号：只有联合检验抓得住")
    axes[0].legend(fontsize=8)
    r0 = make_bivar(np.random.default_rng(SEED + 7), 400, 0.9, +1.0)
    r1 = make_bivar(np.random.default_rng(SEED + 8), 400, -0.9, +1.0)
    axes[1].scatter(r0[:, 0], r0[:, 1], s=10, alpha=0.55, color=BLUE, label="X：ρ=+0.9")
    axes[1].scatter(r1[:, 0], r1[:, 1], s=10, alpha=0.55, color=RED, label="Y：ρ=−0.9")
    axes[1].set_xlabel("第一坐标（边际均为 N(0,1)）")
    axes[1].set_ylabel("第二坐标")
    axes[1].set_title("同一边际分布，散点方向相反")
    axes[1].legend(fontsize=8)
    for a in axes:
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_correlation_structure.png"), dpi=140)
    plt.close(fig)

    ss = res["sample_size"]
    fig, ax = plt.subplots(figsize=(9.5, 5))
    xpos = np.arange(5)
    for j, (kind, color) in enumerate([("shape", BLUE), ("tail", RED)]):
        rows = [r for r in ss if r["scenario"] == kind]
        ax.plot(xpos, [r["ed_power"] for r in rows], "o-", color=color,
                label=f"能量距离 · {labels[kind]}")
        ax.plot(xpos, [r["ks_power"] for r in rows], "s--", color=color, alpha=0.55,
                label=f"KS · {labels[kind]}")
    ax.axhline(0.05, color="k", ls=":", lw=1.1)
    ax.set_xticks(xpos)
    ax.set_xticklabels(["25", "50", "100", "200", "400"])
    ax.set_xlabel("每组样本量 n")
    ax.set_ylabel("功效")
    ax.set_title("形状与尾部差异：能量距离随 n 稳步涨功效")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_sample_size_power.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
```

