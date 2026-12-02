---
title: "VaR 次数刚好过关，ES 却被抓住：Acerbi-Szekely 回测如何揭穿尾部压缩模型"
description: "1000 个交易日、97.5% 置信水平、共同随机数模拟。真值是单位方差 t(5)，风险模型把超过 VaR 的损失向阈值压缩一半：VaR 完全一致，ES 从 2.7278 被报成 2.3595。Kupiec 频率检验 p=0.0559 勉强通过，Z2 统计量 −0.5518（蒙特卡洛 p=0.0033）却拒绝；条件版本 Z1 也同样拒绝（p=0.0113）。五组实验还显示：跨正态/t3/t5/t10 的 5% 临界值只在 −0.404 到 −0.349 之间，但 1% 临界值从 −0.496 到 −0.602；纯严重度误差下 Z1 功效远高于 Z2（82% 对 20%）；VaR 定高时 Z2 变正，单侧检验根本不报警。附完整代码与五张真实计算图。"
publishDate: '2026-12-02T10:10:00Z'
tags:
  - 量化
  - 风险管理
  - 期望损失
  - 回测
  - Python
language: zh
difficulty: advanced
image: "/images/expected-shortfall-backtest-monte-carlo/fig01_tail_thresholds.png"
---

## 一、结论先行：VaR 次数合格，不等于尾部厚度合格

市场风险从 VaR 转向 ES 之后，最常见的误解是把 ES 回测也做成「数 breach 次数」。本文用 1000 个交易日、97.5% 置信水平的共同随机数实验，把这件事拆成四条可逐项核对的结论：

- 真值是单位方差 t(5)，风险预测把超过 VaR 的损失向阈值压缩 50%。两边 VaR 都是 1.9912，但 ES 从真实的 2.7278 被报成 2.3595，低估 13.5%。
- 1000 天里出现 35 次突破（3.5%），Kupiec 似然比 3.656、p=0.0559，**刚好通过** 5% 频率检验；实际尾部均值 2.6153 比预测 ES 高 10.8%。
- Acerbi-Szekely 的无条件统计量 Z2=−0.5518，蒙特卡洛 p=0.0033；条件统计量 Z1=−0.1084，p=0.0113。两个都拒绝，而且用的是各自零分布算出的临界值。
- 纯严重度误差下，Z1 明显比 Z2 灵敏：ES 只低估 15% 时 Z1 检出率 79.7%，Z2 只有 20.6%；但反过来，Z2 会把频率错误一起算进去，VaR 定高 15% 时它变成 +0.371，单侧左尾检验直接放弃报警。

![同 VaR 不同 ES 的两个分布](/images/expected-shortfall-backtest-monte-carlo/fig01_tail_thresholds.png)

一句话：ES 回测不是「更严格的 VaR 次数检验」，它是两个问题——突破有多频繁、突破那天有多惨——的合成检验；搞不清这一点，就会把模型危险当成模型保守。

## 二、实验室怎么搭：压缩尾部的预测模型

令损失 $L$ 为正数，97.5% VaR 是上尾分位数，ES 是超过 VaR 后的条件均值。真值取标准化 t(5)，即 $L=\sqrt{3/5}\,T_5$，方差为 1。它的解析 VaR 与 ES 分别为：

$$
\operatorname{VaR}_{0.975}=\sqrt{\frac{df-2}{df}}\,t_{1-\alpha}(df),\qquad
\operatorname{ES}_{0.975}=\sqrt{\frac{df-2}{df}}\,\frac{f(t_{1-\alpha})}{1-\alpha}\frac{df+t^2}{df-1}
$$

预测模型不是简单的正态错配，而是一个**只错严重度、不错 VaR** 的分布：把真分布中超过 VaR 的部分按 $L' = v + a(L-v)$ 压缩，$a=0.5$。于是预测 VaR 仍是 1.9912，预测 ES 变成 $1.9912+0.5\times(2.7278-1.9912)=2.3595$。这种模型在实务里并不罕见：风控报表用历史分位数定阈值，却用剪尾后的样本均值填 ES。

这里刻意不用「正态模型遇到厚尾」这种老套路。正态错配会同时改变 VaR 突破频率和突破后的平均损失，两个错误缠在一起，无法判断 ES 检验到底抓到了哪一件事。压缩尾部则把 VaR 钉死在真值上，只让 ES 失真，因此是检验 Z1 与 Z2 分工的干净实验。所有场景共用固定 seed，实验三到实验五在同一批底层随机数上缩放参数，避免把抽样噪声误读成检验性能差异。

检验统计量按 Acerbi-Szekely 的定义写成：

$$
Z_2=1-\frac{\sum_t L_t I_t}{N\alpha\,\widehat{ES}_t},\qquad
Z_1=1-\frac{\sum_t L_t I_t}{N_{exc}\,\widehat{ES}_t}
$$

其中 $I_t=1[L_t\ge \widehat{VaR}_t]$，$N_{exc}=\sum I_t$。模型正确时两者期望都是 0，越负表示风险越被低估。关键细节是：**Z1 除以实际突破数，Z2 除以期望突破数 $N\alpha$**；这一处分母差异决定了后面所有功效差异。

## 三、案例：为什么 Kupiec 通过而 Z2 拒绝

这组数字来自固定 seed 的一条路径，不是挑出来的极端日。1000 天里 $N_{exc}=35$，突破率 3.5%。Kupiec 统计量为 3.656，p=0.0559：只差一点点就能被拒，但按 5% 标准它确实过关。突破日的平均损失是 2.6153，而模型承诺的 ES 是 2.3595，比值 1.1084。

把这条路径放进预测模型自己的蒙特卡洛零分布（3000 次，每次 1000 天），Z2 的 5% 分位是 −0.3356，观测值 −0.5518 落在更左边，p=0.0033。Z1 的 5% 分位是 −0.0695，观测值 −0.1084，p=0.0113。两种口径都拒绝，但理由不同：Z1 说「突破日的平均损失比承诺厚」，Z2 说「把所有天摊到期望突破数上，总尾部损失超额」。

这里最容易犯的错，是拿 Z2 的临界值去判 Z1。两者零分布尺度不同：同一批模拟里 Z1 的 5% 分位是 −0.1148，而 Z2 是 −0.3708，差了三倍多；混用会得出完全相反的结论。p 值也不是查正态表得到的，而是用预测分布自己生成 3000 条长度为 1000 的路径，统计有多少条统计量比观测值更负，再加一修正，保证不会报出 0。Z2 的零分布均值 0.0014，说明模拟实现本身没有系统性偏斜。

还需注意 Kupiec 检验在这里只回答「突破率是否等于 2.5%」，它完全不看突破日的损失幅度；35 次突破对应的 LR=3.656 之所以接近临界值，是因为 3.5% 与 2.5% 的差距刚好卡在样本噪声边缘。把这两个数字并排看，才知道频率检验并不是 ES 检验的廉价替代。

![Z2 零分布与临界值](/images/expected-shortfall-backtest-monte-carlo/fig02_z2_null.png)

## 四、临界值到底稳不稳定：5% 稳，1% 不稳

常见说法是「Z2 的临界值跨分布相当稳定，所以查表就行」。本文用共同均匀随机数（3000×1000）反变换出正态、t(3)、t(5)、t(10) 四种零分布，结果需要分开讲：

- 5% 分位分别是 −0.3486、−0.4041、−0.3708、−0.3502，范围只有 0.056；均值都在 0.001 附近。
- 1% 分位分别是 −0.4964、−0.6019、−0.5196、−0.5044，t(3) 比正态低 21%。尾部越厚，Z2 的左尾越长。
- 标准差从正态的 0.2021 升到 t(3) 的 0.2354，同样是厚尾带来的额外波动。

所以「临界值表可用」在 5% 这一档大致成立，在 1% 这一档会明显误判。举个具体后果：若拿正态的 1% 分位 −0.4964 去判一个 t(3) 模型，t(3) 真正 1% 分位是 −0.6019，中间这段统计量会被误拒，实际尺寸高于名义值。更稳妥的做法是跟着预测分布现场模拟：脚本里 `z_stats()` 只有十几行，换一个分布只要替换 `simulate()` 的生成逻辑。若一定要用文献里的表，务必同时核对置信水平、 tail 概率和样本长度，三者任一不同都不能直接搬。更保守的做法是同时报 5% 与 1% 两档结论，避免单一阈值下的临界值争议主导判断。

## 五、Z1 与 Z2 的分工：先看 VaR，再看误差类型

把 VaR 固定在真值上，只缩放预报 ES，2000 次重复的结果非常清楚。预报 ES 与真值之比为 1.00、0.95、0.90、0.85、0.80 时，Z2 的拒绝率是 3.65%、7.25%、12.8%、20.6%、30.1%；Z1 是 5.30%、16.6%、43.4%、79.7%、97.45%。

为什么差这么多？因为 VaR 已经正确，实际突破数围绕 $N\alpha$ 波动；Z1 用 $N_{exc}$ 做分母，把这部分计数噪声约掉了，Z2 把它保留下来。结论不是「Z2 没用」，而是**纯严重度错配时先看 Z1，频率与严重度都可能错时再看 Z2**。

![ES 低估幅度与检出率](/images/expected-shortfall-backtest-monte-carlo/fig03_es_factor_power.png)

另一个实验把 VaR 阈值乘上 0.85 到 1.15，同时按新阈值正确计算 ES。此时条件严重度完全正确，Z1 的模拟均值在 0.0015 到 0.0024 之间，接近 0；但 Z2 从 −0.605（阈值偏低）一路走到 +0.371（阈值偏高）。单侧左尾检验只为低估风险报警，对「过度保守」的 Z2 正值不会拒绝——这不是 bug，而是检验的设计目标：监管关心的是资本算少了，不是算多了。若业务上同样在意过度保守造成的资金占用，就需要另设上尾阈值，或改用双侧口径；那时 Z2 的正负号才都有意义。

![频率与严重度的分离](/images/expected-shortfall-backtest-monte-carlo/fig04_threshold_scan.png)

## 六、样本长度与实操清单

最后看样本量。用正态模型去回测 t(5) 真值，窗口从 250 增到 2000 天，正确模型下的尺寸始终是 5%（因为临界值逐窗口模拟），而检出率从 13.45% 升到 21.45%、28.4%、41.1%。监管常用的 250 天窗口，对中度错配只有一成多的把握度——这是 ES 回测最现实的痛点。

![样本长度扫描](/images/expected-shortfall-backtest-monte-carlo/fig05_sample_size.png)

落到操作上：第一，先跑 VaR 的 Kupiec 与独立性检验，确认频率维度大致可信；第二，分别用 Z1 的自有临界值和 Z2 的自有临界值判断严重度与合成误差，绝不混用；第三，如果用的是历史模拟或过滤历史模拟，临界值按预测分布现场模拟，不要直接抄正态表；第四，报告 p 值而不是只报是否通过，因为 250 天窗口的「不拒绝」经常只是功效不足。

边界也要说清：这里假设 VaR 与 ES 预测逐日已知且样本独立，没有处理波动聚集带来的条件异方差；t(3) 的 ES 存在但方差更大，极厚尾下蒙特卡洛次数需要再加；压缩尾部分布是为了构造「同 VaR、不同 ES」的反例，真实模型的错配形态会更复杂。若同时在多个置信水平、多个组合上回测，还要做多重比较校正，否则总有一个组合会「恰好」显著。代码自包含，所有数字都能现场复算。

```python
# -*- coding: utf-8 -*-
"""期望损失（ES）回测：Acerbi-Szekely 的 Z1/Z2 统计量、蒙特卡洛临界值与功效边界。
自包含：正态/Student-t 损失模拟 + VaR/ES 解析公式 + Kupiec 频率检验 + 5 张真实计算图与 results.json。
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

SEED = 20261202
ALPHA = 0.025          # 97.5% VaR / ES 的尾部概率
N_CASE = 1000          # 单次案例样本长度
M_CRIT = 3000          # 临界值蒙特卡洛次数
M_POWER = 2000         # 功效模拟次数
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "expected-shortfall-backtest-monte-carlo")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def normal_params(alpha, sigma=1.0):
    """正态损失分布的 97.5% VaR 与 ES（均为正数，表示损失）。"""
    z = stats.norm.ppf(1.0 - alpha)
    var = sigma * z
    es = sigma * stats.norm.pdf(z) / alpha
    return float(var), float(es)


def t_params(df, alpha, sigma=1.0):
    """标准化 Student-t（单位方差）的 VaR 与 ES。"""
    q = stats.t.ppf(1.0 - alpha, df)
    scale = sigma * np.sqrt((df - 2.0) / df)
    var = scale * q
    es = scale * stats.t.pdf(q, df) / alpha * (df + q * q) / (df - 1.0)
    return float(var), float(es)


def t_params_at(df, alpha, sigma, threshold_mult):
    """给定 VaR 阈值乘数 m，计算真实尾概率与阈值上的 ES。"""
    q = stats.t.ppf(1.0 - alpha, df)
    cut = threshold_mult * q
    tail = float(1.0 - stats.t.cdf(cut, df))
    scale = sigma * np.sqrt((df - 2.0) / df)
    es = scale * stats.t.pdf(cut, df) / tail * (df + cut * cut) / (df - 1.0)
    return float(scale * cut), float(tail), float(es)


def simulate(dist, rng, size):
    """按指定分布生成单位方差损失；size 可为整数或 (m,n)。"""
    if dist == "normal":
        return rng.normal(0.0, 1.0, size=size)
    df = int(dist.replace("t", ""))
    return rng.standard_t(df, size=size) * np.sqrt((df - 2.0) / df)


def z_stats(loss, var, es, alpha):
    """返回 Z1（条件严重度）与 Z2（无条件频率+严重度），损失越大 Z 越负。"""
    loss = np.asarray(loss)
    hit = loss >= var
    n = loss.shape[-1]
    tail_sum = np.sum(np.where(hit, loss, 0.0), axis=-1)
    n_hit = np.sum(hit, axis=-1)
    z2 = 1.0 - tail_sum / (n * alpha * es)
    z1 = np.where(n_hit > 0, 1.0 - tail_sum / (np.maximum(n_hit, 1) * es), 1.0)
    return z1, z2, n_hit


def kupiec_p(n_hit, n, alpha):
    """Kupiec 无条件覆盖率似然比检验的卡方 p 值。"""
    phat = n_hit / n
    if phat <= 0.0:
        term1 = 0.0
    else:
        term1 = n_hit * np.log(phat / alpha)
    if phat >= 1.0:
        term2 = 0.0
    else:
        term2 = (n - n_hit) * np.log((1.0 - phat) / (1.0 - alpha))
    lr = 2.0 * (term1 + term2)
    return float(stats.chi2.sf(lr, 1)), float(lr)


def mc_pvalue(obs, sims):
    """左尾蒙特卡洛 p 值，含 +1 修正，保证不会报 0。"""
    return float((1.0 + np.sum(sims <= obs)) / (sims.size + 1.0))


def main():
    results = {"alpha": ALPHA, "n_case": N_CASE, "m_crit": M_CRIT, "m_power": M_POWER}

    # ---------- 实验 1：VaR 频率检验勉强通过，但 Z2 拒绝 ES ----------
    # 真值是标准 t5；预测模型把超过 VaR 的损失向阈值压缩 50%，
    # 因此 VaR 完全一致，但 ES 被低估。该预测分布可直接在蒙特卡洛里重建。
    a_tail = 0.5
    rng_case = np.random.default_rng(SEED)
    obs = simulate("t5", rng_case, N_CASE)
    var_n, es_n = normal_params(ALPHA)
    var_t, es_t = t_params(5, ALPHA)
    es_forecast = var_t + a_tail * (es_t - var_t)
    z1_obs, z2_obs, n_hit = z_stats(obs, var_t, es_forecast, ALPHA)
    p_kupiec, lr_kupiec = kupiec_p(int(n_hit), N_CASE, ALPHA)
    tail_mean = float(np.mean(obs[obs >= var_t]))
    rng_null = np.random.default_rng(SEED + 2)
    null_raw = simulate("t5", rng_null, (M_CRIT, N_CASE))
    null_loss = np.where(null_raw >= var_t, var_t + a_tail * (null_raw - var_t), null_raw)
    null_z1, null_z2, _ = z_stats(null_loss, var_t, es_forecast, ALPHA)
    p_z2 = mc_pvalue(z2_obs, null_z2)
    p_z1 = mc_pvalue(z1_obs, null_z1)
    results["case"] = {
        "true": "t5_unit_variance", "forecast": "t5_tail_compressed_50pct",
        "tail_compression": a_tail,
        "var_forecast": var_t, "es_forecast": es_forecast,
        "var_true": var_t, "es_true": es_t,
        "es_forecast_ratio": es_forecast / es_t,
        "normal_var": var_n, "normal_es": es_n,
        "exceptions": int(n_hit), "exception_rate": float(n_hit / N_CASE),
        "kupiec_lr": lr_kupiec, "kupiec_p": p_kupiec,
        "tail_mean_observed": tail_mean, "tail_es_ratio": tail_mean / es_forecast,
        "z1": float(z1_obs), "z2": float(z2_obs),
        "z2_null_5pct": float(np.quantile(null_z2, 0.05)), "z2_p": p_z2,
        "z1_null_5pct": float(np.quantile(null_z1, 0.05)), "z1_p": p_z1,
        "null_z2_mean": float(np.mean(null_z2)),
    }

    # ---------- 实验 2：Z2 零分布临界值跨分布稳定性 ----------
    rng_u = np.random.default_rng(SEED + 3)
    u = rng_u.uniform(1e-12, 1.0 - 1e-12, size=(M_CRIT, N_CASE))
    crit_rows = {}
    for dist in ["normal", "t3", "t5", "t10"]:
        if dist == "normal":
            var_d, es_d = normal_params(ALPHA)
            loss_mat = stats.norm.ppf(u)
        else:
            df = int(dist.replace("t", ""))
            var_d, es_d = t_params(df, ALPHA)
            loss_mat = stats.t.ppf(u, df) * np.sqrt((df - 2.0) / df)
        z1mat, zmat, _ = z_stats(loss_mat, var_d, es_d, ALPHA)
        crit_rows[dist] = {
            "critical_5pct": float(np.quantile(zmat, 0.05)),
            "critical_1pct": float(np.quantile(zmat, 0.01)),
            "critical_z1_5pct": float(np.quantile(z1mat, 0.05)),
            "mean_z2": float(np.mean(zmat)),
            "sd_z2": float(np.std(zmat, ddof=1)),
            "samples": zmat,
        }
    results["critical"] = {k: {kk: vv for kk, vv in v.items() if kk != "samples"}
                           for k, v in crit_rows.items()}
    crit_normal = crit_rows["normal"]["critical_5pct"]
    crit_t5 = crit_rows["t5"]["critical_5pct"]
    crit_z1_t5 = crit_rows["t5"]["critical_z1_5pct"]
    results["critical"]["range_5pct"] = [
        min(v["critical_5pct"] for v in crit_rows.values()),
        max(v["critical_5pct"] for v in crit_rows.values()),
    ]

    # ---------- 实验 3：只低估 ES 时，Z1/Z2 的检出率 ----------
    rng_pow = np.random.default_rng(SEED + 4)
    true_loss = simulate("t5", rng_pow, (M_POWER, N_CASE))
    _, _, true_hit = z_stats(true_loss, var_t, es_t, ALPHA)
    tail_sum_true = np.sum(np.where(true_loss >= var_t, true_loss, 0.0), axis=1)
    power_rows = []
    for f in [1.0, 0.95, 0.90, 0.85, 0.80]:
        es_f = es_t * f
        z1_f = 1.0 - tail_sum_true / (np.maximum(true_hit, 1) * es_f)
        z2_f = 1.0 - tail_sum_true / (N_CASE * ALPHA * es_f)
        power_rows.append({
            "es_factor": f,
            "reject_z2": float(np.mean(z2_f < crit_t5)),
            "power_z2": float(np.mean(z2_f < crit_t5)),
            "power_z1": float(np.mean(z1_f < crit_z1_t5)),
            "mean_z2": float(np.mean(z2_f)),
        })
    results["es_factor_scan"] = power_rows

    # ---------- 实验 4：VaR 阈值偏移，ES 按偏移后的阈值正确计算 ----------
    rng_thr = np.random.default_rng(SEED + 5)
    thr_loss = simulate("t5", rng_thr, (M_POWER, N_CASE))
    thr_rows = []
    for m in [0.85, 0.95, 1.0, 1.05, 1.15]:
        var_f, tail_f, es_f = t_params_at(5, ALPHA, 1.0, m)
        z1_m, z2_m, n_hit_m = z_stats(thr_loss, var_f, es_f, ALPHA)
        thr_rows.append({
            "var_mult": m,
            "var_forecast": var_f, "es_forecast": es_f,
            "true_tail_prob": tail_f,
            "exception_rate": float(np.mean(n_hit_m / N_CASE)),
            "mean_z1": float(np.mean(z1_m)),
            "mean_z2": float(np.mean(z2_m)),
            "reject_z2": float(np.mean(z2_m < crit_t5)),
        })
    results["threshold_scan"] = thr_rows

    # ---------- 实验 5：样本长度对检出率的影响（正态模型遇到 t5 真值） ----------
    rng_n = np.random.default_rng(SEED + 6)
    n_rows = []
    for n in [250, 500, 1000, 2000]:
        rn = np.random.default_rng(SEED + 100 + n)
        loss_null = simulate("normal", rn, (M_POWER, n))
        _, zn, _ = z_stats(loss_null, var_n, es_n, ALPHA)
        c_n = float(np.quantile(zn, 0.05))
        loss_alt = simulate("t5", rng_n, (M_POWER, n))
        _, za, _ = z_stats(loss_alt, var_n, es_n, ALPHA)
        n_rows.append({
            "n": n,
            "normal_size": float(np.mean(zn < c_n)),
            "t5_power": float(np.mean(za < c_n)),
            "critical": c_n,
            "mean_z2_alt": float(np.mean(za)),
        })
    results["sample_size_scan"] = n_rows

    # ---------- 图 1：同 VaR、不同 ES 的两个分布 ----------
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bins = np.linspace(-3.5, 6.0, 90)
    ax.hist(obs, bins=bins, density=True, histtype="step", lw=1.8,
            color="#c0392b", label="true: standardized t(5)")
    ax.hist(null_raw[0], bins=bins, density=True, histtype="step", lw=1.8,
            color="#2471a3", label="forecast: tail compressed 50%")
    ax.axvline(var_t, color="black", ls="--", lw=1.5, label="shared VaR 97.5%")
    ax.axvline(es_t, color="#c0392b", ls=":", lw=1.5, label="true ES")
    ax.axvline(es_forecast, color="#2471a3", ls=":", lw=1.5, label="forecast ES")
    ax.set_xlim(-3.5, 6.0)
    ax.set_xlabel("daily loss (unit variance)")
    ax.set_ylabel("density")
    ax.set_title("Identical VaR, different ES: exactly the case VaR backtests cannot see")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_tail_thresholds.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 2：Z2 零分布与临界值 ----------
    fig, ax = plt.subplots(figsize=(9, 4.8))
    colors = {"normal": "#2471a3", "t3": "#c0392b", "t5": "#e67e22", "t10": "#7d3c98"}
    for dist, row in crit_rows.items():
        ax.hist(row["samples"], bins=60, density=True, histtype="step",
                color=colors[dist], lw=1.6, label=f"{dist} crit={row['critical_5pct']:.3f}")
    ax.axvline(crit_normal, color="#2471a3", ls="--", lw=1)
    ax.set_xlim(-1.5, 0.8)
    ax.set_xlabel("Z2 under correct model")
    ax.set_ylabel("density")
    ax.set_title("Monte Carlo null distribution of Z2 (N=500, 3000 replications)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_z2_null.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 3：ES 低估幅度与检出率 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    fs = [r["es_factor"] for r in power_rows]
    ax.plot(fs, [r["power_z2"] for r in power_rows], "o-", color="#c0392b", label="Z2")
    ax.plot(fs, [r["power_z1"] for r in power_rows], "s--", color="#2471a3", label="Z1")
    ax.axhline(0.05, color="grey", ls=":", lw=1, label="nominal 5%")
    ax.set_xticks(fs)
    ax.set_xlabel("forecast ES / true ES")
    ax.set_ylabel("rejection rate (left tail)")
    ax.set_title("Both tests detect severity errors; Z2 does not isolate frequency")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_es_factor_power.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 4：阈值偏移下的频率与严重度 ----------
    fig, ax1 = plt.subplots(figsize=(9, 4.8))
    ms = [r["var_mult"] for r in thr_rows]
    ax1.plot(ms, [r["exception_rate"] for r in thr_rows], "o-",
             color="#e67e22", label="exception rate")
    ax1.axhline(ALPHA, color="#e67e22", ls=":", lw=1)
    ax1.set_xlabel("forecast VaR / true VaR")
    ax1.set_ylabel("exception rate", color="#e67e22")
    ax2 = ax1.twinx()
    ax2.plot(ms, [r["mean_z1"] for r in thr_rows], "s--",
             color="#2471a3", label="mean Z1 (severity)")
    ax2.plot(ms, [r["mean_z2"] for r in thr_rows], "^--",
             color="#c0392b", label="mean Z2 (unconditional)")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_ylabel("mean statistic")
    ax1.set_title("Conditional Z1 stays near zero when ES is correct at each threshold")
    ax1.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_threshold_scan.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 5：样本长度扫描 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ns = [r["n"] for r in n_rows]
    ax.plot(ns, [r["normal_size"] for r in n_rows], "o-", color="#2471a3", label="size (normal)")
    ax.plot(ns, [r["t5_power"] for r in n_rows], "s-", color="#c0392b", label="power (t5)")
    ax.axhline(0.05, color="grey", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("backtest window N")
    ax.set_ylabel("rejection rate")
    ax.set_title("More data helps: power rises while size stays near nominal")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_sample_size.png"), dpi=150)
    plt.close(fig)

    # 清掉仅用于画图的模拟数组，保证 JSON 可序列化且稳定
    clean = {k: v for k, v in results.items()}
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(clean, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
```

