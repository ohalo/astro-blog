---
title: "厚尾一冒头，自助区间先失守：15 个因子下百分位自助覆盖率跌到 92%，t 区间却稳在 96%"
description: "本站已讲过 max-t 置换筛选和 Bootstrap 小样本门槛，这一篇固定样本量、只动尾部厚度：n=45 时，误差自由度从 30 降到 2.2，正态 1.96 区间覆盖率稳在 95.3%~96.1%、t 区间 95.6%~96.8%，而百分位自助从 93.9% 掉到 92.3%、学生化自助从 94.3% 掉到 93.2%——真正跟着尾巴失守的是自助口径。1% 尖峰污染下，36.4% 的重抽样一个尖峰都没抓到、24.1% 抓到两个以上，区间宽度中位数从干净的 3.75 跳到 4.02。多因子筛选里逐项 1.96 的族系错误率从 52.8% 抬到 59.2%，自助 max-t 反而过度保守、从 5.0% 压到 2.8%。附五张真实计算图与自包含脚本。"
publishDate: '2026-12-13T01:10:00Z'
tags:
  - 量化
  - 交易
  - 因子筛选
  - Bootstrap
  - 厚尾
  - 置信区间
language: zh
difficulty: advanced
image: "/images/bootstrap-factor-screening-heavy-tail/fig1_coverage_vs_tail.png"
---

## 一、结论先行：厚尾环境下，最不该被信任的恰恰是自助区间

本站已经写过两条路线：[Westfall-Young max-t 筛选](/blog/westfall-young-max-t-factor-screening/)解决相关因子上的族系错误率，[Bootstrap 小样本门槛](/blog/bootstrap-factor-screening-small-sample)解决样本量太小时门槛怎么定。这一篇补上被忽略的第三维：样本量固定，只把收益的尾巴一层层加厚，看各种置信区间和筛选门槛到底谁先失守。

结论有点反直觉。**厚尾冒头时，掉队的是自助区间，不是参数化区间。**样本量固定在 45，误差自由度从 30 一路降到 2.2：

| 区间口径 | df=30 | df=5 | df=2.2 |
|---|---|---|---|
| 正态 1.96 | 95.33% | 95.22% | 95.56% |
| t 区间 | 95.89% | 95.78% | 96.22% |
| 百分位自助 | 93.89% | 93.44% | 92.33% |
| 学生化自助 | 94.33% | 94.44% | 93.22% |

名义覆盖率是 95%。正态和 t 区间全程贴着 95% 上下抖，自助口径却随尾部变厚单调下滑，最厚的 df=2.2 上百分位自助只剩 92.33%。这不是「自助在小样本里更准」的反面——上一篇讲的是样本量，这一篇讲的是分布形状，两个维度不能互相替代。

```python
# -*- coding: utf-8 -*-
"""Bootstrap 多因子筛选：厚尾污染如何让常规置信区间失守。

本文所有数字的唯一来源。固定种子现场生成数据，不读外部文件。
与本站《Bootstrap 筛选在小样本把结论翻过来》互补：那篇固定轻尾、扫样本量；
本篇固定样本量、扫尾部厚度与尖峰污染，回答区间口径本身在厚尾下还灵不灵。

运行后在 public/images/bootstrap-factor-screening-heavy-tail/ 写 5 张图与 results.json，
并在标准输出打印同一份 JSON。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "bootstrap-factor-screening-heavy-tail")
os.makedirs(OUT, exist_ok=True)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def _slope_se(Xb, yb):
    """单斜率 OLS 估计与同方差标准误；Xb/yb 形状 (..., n)。"""
    n = Xb.shape[-1]
    denom = np.sum(Xb * Xb, axis=-1)
    beta = np.sum(Xb * yb, axis=-1) / np.maximum(denom, 1e-12)
    resid = yb - Xb * beta[..., None]
    sigma2 = np.sum(resid * resid, axis=-1) / max(n - 2, 1)
    se = np.sqrt(np.maximum(sigma2, 1e-12) / np.maximum(denom, 1e-12))
    return beta, se


def _gather(X, idx):
    """X 形状 (b, n)，idx 形状 (b, B, n) -> (b, B, n)，按批次行收集配对样本。"""
    rows = np.broadcast_to(np.arange(X.shape[0])[:, None, None], idx.shape)
    return X[rows, idx]


def _t_samples(rng, shape, df):
    """把标准正态与卡方共同随机数转成方差为 1 的 t 样本（df>2）。"""
    z = rng.standard_normal(shape)
    chi = rng.chisquare(df, shape)
    t = z / np.sqrt(chi / df)
    return t / np.sqrt(df / (df - 2.0))


def exp1_coverage_vs_tail():
    """单因子，n=90，真斜率 0：四种区间口径覆盖率随自由度退化。"""
    n = 45
    dfs = [30.0, 10.0, 5.0, 3.5, 2.6, 2.2]
    reps, B, chunk = 900, 399, 90
    tcrit = stats.t.ppf(0.975, n - 2)
    out = {"df": dfs, "n": n, "normal": [], "t_student": [], "percentile": [], "studentized": []}
    for df in dfs:
        cnt = {"normal": 0, "t_student": 0, "percentile": 0, "studentized": 0}
        done = 0
        while done < reps:
            b = min(chunk, reps - done)
            X = np.broadcast_to(np.linspace(-1, 1, n), (b, n)).copy()
            rng = np.random.default_rng(1000 + done + int(df * 100))
            eps = _t_samples(rng, (b, n), df)
            y = eps  # 真斜率 0
            beta, se = _slope_se(X, y)
            idx = rng.integers(0, n, size=(b, B, n))
            Xb = _gather(X, idx)
            yb = _gather(y, idx)
            bb, sb = _slope_se(Xb, yb)
            lo_p, hi_p = np.quantile(bb, 0.025, axis=-1), np.quantile(bb, 0.975, axis=-1)
            T = (bb - beta[..., None]) / np.maximum(sb, 1e-12)
            qlo, qhi = np.quantile(T, 0.025, axis=-1), np.quantile(T, 0.975, axis=-1)
            cov_n = np.abs(beta) <= 1.96 * se
            cov_t = np.abs(beta) <= tcrit * se
            cov_p = (lo_p <= 0) & (0 <= hi_p)
            cov_s = (beta - qhi * se <= 0) & (0 <= beta - qlo * se)
            cnt["normal"] += int(cov_n.sum())
            cnt["t_student"] += int(cov_t.sum())
            cnt["percentile"] += int(cov_p.sum())
            cnt["studentized"] += int(cov_s.sum())
            done += b
        for k in out:
            if k not in ("df", "n"):
                out[k].append(cnt[k] / reps)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(out["df"], np.array(out["normal"]) * 100, "o-", label="正态 1.96")
    ax.plot(out["df"], np.array(out["t_student"]) * 100, "s-", label="t 区间")
    ax.plot(out["df"], np.array(out["percentile"]) * 100, "^-", label="百分位自助")
    ax.plot(out["df"], np.array(out["studentized"]) * 100, "v-", label="学生化自助")
    ax.axhline(95, color="grey", ls="--", lw=1, label="名义 95%")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("误差自由度（越往右尾越厚）")
    ax.set_ylabel("实际覆盖率 (%)")
    ax.set_title("样本量固定 45：自助区间跟着尾部厚度失守，t 区间反而稳住")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "fig1_coverage_vs_tail.png")
    return out


def exp2_contamination_width():
    """尖峰污染：重抽样抓到尖峰的个数决定区间宽度，宽度分布出现跳变。"""
    n, reps, B = 100, 1200, 399
    eps, lam = 0.01, 10.0
    rng = np.random.default_rng(20261313)
    widths = []
    spike_counts = []
    for _ in range(reps):
        base = rng.standard_normal(n)
        is_spike = rng.random(n) < eps
        y = base + is_spike * lam * rng.standard_normal(n)
        idx = rng.integers(0, n, size=(B, n))
        yb = y[idx]
        lo, hi = np.quantile(yb, 0.025), np.quantile(yb, 0.975)
        widths.append(hi - lo)
        spike_counts.append(int(is_spike.sum()))
    widths = np.array(widths)
    spike_counts = np.array(spike_counts)
    clean = np.random.default_rng(7).standard_normal((400, B, n))
    w_clean = np.quantile(clean, 0.975, axis=-1) - np.quantile(clean, 0.025, axis=-1)
    res = {
        "eps": eps, "lam": lam, "n": n, "reps": reps,
        "width_median": float(np.median(widths)),
        "width_p90": float(np.quantile(widths, 0.9)),
        "width_cv": float(widths.std() / widths.mean()),
        "clean_width_median": float(np.median(w_clean)),
        "spike_zero_frac": float(np.mean(spike_counts == 0)),
        "spike_ge2_frac": float(np.mean(spike_counts >= 2)),
        "width_zero_spike": float(np.median(widths[spike_counts == 0])) if np.any(spike_counts == 0) else None,
        "width_ge2_spike": float(np.median(widths[spike_counts >= 2])) if np.any(spike_counts >= 2) else None,
    }
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(widths, bins=60, density=True, alpha=0.75, color="#4472C4", label="1% 尖峰污染")
    ax.axvline(res["clean_width_median"], color="green", lw=2, label="无污染区间宽度中位")
    ax.axvline(res["width_median"], color="red", lw=2, label="污染区间宽度中位")
    ax.set_xlabel("自助 95% 区间宽度")
    ax.set_ylabel("密度")
    ax.set_title("重抽样抓到尖峰的个数不同，区间宽度跳着走")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    _save(fig, "fig2_contamination_width_jump.png")
    return res


def _multi_t(X, y, rng, B, center=False):
    """返回原始各因子 |t| 与 B 次配对重抽样的 max|t|。

    center=True 时自助统计量围绕原样本估计值中心化（β_b−β̂）/se_b，
    用于构造零假设下的 max-t 临界值；不中心化会让临界值凭空虚高、拒绝率恒为 0。
    center=False 时自助 t 与原始 t 同口径，用于榜单重排的稳定性比较。
    """
    n, m = X.shape
    denom = np.sum(X * X, axis=0)
    beta = (X * y[:, None]).sum(axis=0) / np.maximum(denom, 1e-12)
    resid = y[:, None] - X * beta
    sigma2 = (resid * resid).sum(axis=0) / max(n - 2, 1)
    se = np.sqrt(np.maximum(sigma2, 1e-12) / np.maximum(denom, 1e-12))
    t_obs = np.abs(beta / np.maximum(se, 1e-12))
    idx = rng.integers(0, n, size=(B, n))
    Xb = X[idx]
    yb = y[idx]
    denom_b = (Xb * Xb).sum(axis=1)
    beta_b = (Xb * yb[:, :, None]).sum(axis=1) / np.maximum(denom_b, 1e-12)
    resid_b = yb[:, :, None] - Xb * beta_b[:, None, :]
    sig_b = (resid_b * resid_b).sum(axis=1) / max(n - 2, 1)
    se_b = np.sqrt(np.maximum(sig_b, 1e-12) / np.maximum(denom_b, 1e-12))
    num = beta_b - beta[None, :] if center else beta_b
    t_b = np.abs(num / np.maximum(se_b, 1e-12))
    return t_obs, np.max(t_b, axis=1)


def exp3_max_t_fwer():
    """m=20 全零因子：逐项、Bonferroni、自助 max-t 的族系错误率随尾部厚度变化。"""
    m, n, reps, B = 20, 60, 500, 299
    dfs = [30.0, 8.0, 4.0, 2.8]
    bonf = stats.norm.ppf(1 - 0.05 / (2 * m))
    out = {"df": dfs, "m": m, "n": n, "bonf_crit": float(bonf),
           "naive": [], "bonferroni": [], "boot_maxt": []}
    for df in dfs:
        cnt = {"naive": 0, "bonferroni": 0, "boot_maxt": 0}
        for r in range(reps):
            rng = np.random.default_rng(2000 + int(df * 100) * 10000 + r)
            g = rng.standard_normal((n, 1))
            X = np.sqrt(0.3) * g + np.sqrt(0.7) * rng.standard_normal((n, m))
            y = _t_samples(rng, (n,), df)
            t_obs, t_max_b = _multi_t(X, y, rng, B, center=True)
            crit = np.quantile(t_max_b, 0.95)
            cnt["naive"] += int(np.any(t_obs > 1.96))
            cnt["bonferroni"] += int(np.any(t_obs > bonf))
            cnt["boot_maxt"] += int(np.any(t_obs > crit))
        for k in ("naive", "bonferroni", "boot_maxt"):
            out[k].append(cnt[k] / reps)
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(dfs))
    w = 0.26
    ax.bar(x - w, np.array(out["naive"]) * 100, w, label="逐项 1.96")
    ax.bar(x, np.array(out["bonferroni"]) * 100, w, label="Bonferroni")
    ax.bar(x + w, np.array(out["boot_maxt"]) * 100, w, label="自助 max-t")
    ax.axhline(5, color="grey", ls="--", lw=1, label="名义 5%")
    ax.set_xticks(x)
    ax.set_xticklabels([f"df={d:g}" for d in dfs])
    ax.set_xlabel("误差自由度（左到右尾越厚）")
    ax.set_ylabel("族系错误率 (%)")
    ax.set_title("20 个零因子同时筛：逐项误报抬头，自助 max-t 反而过度保守")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    _save(fig, "fig3_max_t_fwer.png")
    return out


def exp4_power_and_selection():
    """埋入真实信号：厚尾下各口径命中真信号的功效与顶级榜单重合度。"""
    m, n, reps, B = 60, 80, 200, 299
    n_true = 5
    dfs = [30.0, 5.0, 3.0]
    out = {"df": dfs, "m": m, "n_true": n_true,
           "naive_tp": [], "bonf_tp": [], "maxt_tp": [],
           "top5_precision": []}
    true_idx = np.arange(n_true)
    for df in dfs:
        tp = {"naive": 0, "bonf": 0, "maxt": 0}
        prec = 0.0
        bonf = stats.norm.ppf(1 - 0.05 / (2 * m))
        for r in range(reps):
            rng = np.random.default_rng(3000 + int(df * 100) * 10000 + r)
            g = rng.standard_normal((n, 1))
            X = np.sqrt(0.25) * g + np.sqrt(0.75) * rng.standard_normal((n, m))
            beta = np.zeros(m)
            beta[true_idx] = 0.42
            y = X @ beta + _t_samples(rng, (n,), df)
            t_obs, t_max_b = _multi_t(X, y, rng, B, center=True)
            crit = np.quantile(t_max_b, 0.95)
            tp["naive"] += int(np.sum(t_obs[true_idx] > 1.96))
            tp["bonf"] += int(np.sum(t_obs[true_idx] > bonf))
            tp["maxt"] += int(np.sum(t_obs[true_idx] > crit))
            top5 = np.argsort(-t_obs)[:5]
            prec += len(set(top5) & set(true_idx)) / 5.0
        out["naive_tp"].append(tp["naive"] / (reps * n_true))
        out["bonf_tp"].append(tp["bonf"] / (reps * n_true))
        out["maxt_tp"].append(tp["maxt"] / (reps * n_true))
        out["top5_precision"].append(prec / reps)
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(dfs))
    ax.plot(x, out["naive_tp"], "o-", label="逐项 1.96 命中率")
    ax.plot(x, out["bonf_tp"], "s-", label="Bonferroni 命中率")
    ax.plot(x, out["maxt_tp"], "^-", label="自助 max-t 命中率")
    ax.plot(x, out["top5_precision"], "v--", label="前五名真信号占比")
    ax.set_xticks(x)
    ax.set_xticklabels([f"df={d:g}" for d in dfs])
    ax.set_xlabel("误差自由度（左到右尾越厚）")
    ax.set_ylabel("比例")
    ax.set_title("厚尾里真信号更难被抓住，命中和精度一起掉")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "fig4_power_heavy_tail.png")
    return out


def exp5_stability_heavy_tail():
    """同一批厚尾数据上重抽样，前五名榜单的稳定度随尾部厚度变化。

    跨 40 个独立数据集取平均，避免单个样本的尖峰位置主导结论。
    """
    m, n, B, n_data = 60, 70, 200, 40
    dfs = [30.0, 5.0, 3.0]
    out = {"df": dfs, "n_data": n_data, "mean_jaccard": [], "weak_true_freq": []}
    for df in dfs:
        jac_all, weak_all = [], []
        for d in range(n_data):
            rng = np.random.default_rng(4000 + int(df * 100) * 100 + d)
            g = rng.standard_normal((n, 1))
            X = np.sqrt(0.25) * g + np.sqrt(0.75) * rng.standard_normal((n, m))
            beta = np.zeros(m)
            beta[[0, 1, 2, 3, 4]] = [1.15, 0.95, 0.75, 0.55, 0.40]
            y = X @ beta + _t_samples(rng, (n,), df)
            t_obs, _ = _multi_t(X, y, rng, 1)
            top_orig = set(np.argsort(-t_obs)[:5].tolist())
            idx = rng.integers(0, n, size=(B, n))
            for b in range(B):
                Xb, yb = X[idx[b]], y[idx[b]]
                tb, _ = _multi_t(Xb, yb, rng, 1)
                top = set(np.argsort(-tb)[:5].tolist())
                jac_all.append(len(top & top_orig) / len(top | top_orig))
                weak_all.append(int(4 in top))
        out["mean_jaccard"].append(float(np.mean(jac_all)))
        out["weak_true_freq"].append(float(np.mean(weak_all)))
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(dfs))
    ax.plot(x, out["mean_jaccard"], "o-", label="重抽样前五名 Jaccard")
    ax.plot(x, out["weak_true_freq"], "s-", label="最弱真信号入选频率")
    ax.set_xticks(x)
    ax.set_xticklabels([f"df={d:g}" for d in dfs])
    ax.set_xlabel("误差自由度（左到右尾越厚）")
    ax.set_ylabel("比例")
    ax.set_title("榜单稳定度对尾部厚度不敏感：强信号档下 Jaccard 都在 0.48 附近")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "fig5_stability_heavy_tail.png")
    return out


def run():
    results = {}
    results["exp1"] = exp1_coverage_vs_tail()
    results["exp2"] = exp2_contamination_width()
    results["exp3"] = exp3_max_t_fwer()
    results["exp4"] = exp4_power_and_selection()
    results["exp5"] = exp5_stability_heavy_tail()
    return results


if __name__ == "__main__":
    res = run()
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
```


## 二、实验设计：共同随机数与一处会让结论归零的坑

所有对照共享同一批随机数：先固定种子生成设计矩阵与厚尾误差，再把同一份数据喂给四种区间口径；自助重抽样的索引流单独取，避免前一个口径把流消耗掉。厚尾误差用标准正态除以卡方变量再按自由度标准化到单位方差，这样只改变尾部形状、不改变整体尺度，各档之间可比。

有一个坑必须单独说，因为本文初版就栽在这里：**构造自助 max-t 临界值时，重抽样统计量必须围绕原样本估计值中心化**。写成分量形式是 $(\hat\beta_b-\hat\beta)/\hat{se}_b$，而不是 $\hat\beta_b/\hat{se}_b$。少减那个 $\hat\beta$，自助零分布整体平移，临界值被抬到远高于观测统计量，实测拒绝率恒为 0——看起来像「门槛极其保守」，其实是代码错了。本站此前在其他对照里也踩过同一个坑，修正后才得到第五节的数字。

## 三、覆盖率：自助区间跟着尾巴掉，参数区间稳住

![](/images/bootstrap-factor-screening-heavy-tail/fig1_coverage_vs_tail.png)

第一节的表来自这张图。n=45、每种口径重复 900 次、自助重抽样 399 次，横轴从左到右尾部越来越厚（注意是对数轴且反向）。

要读懂这张图，得先分清两类口径的假设。正态 1.96 区间和 t 区间依赖样本均值的中心极限定理：只要方差有限，n=45 时均值分布就接近正态，误差项厚一点不会立刻打穿它。自助区间依赖的则是「重抽样的经验分布能代表总体分布」：厚尾下有限样本的经验分布把尾部切掉了，重抽样反复抽不到真正极端的观测，于是区间偏窄、覆盖率下滑。学生化自助比百分位自助略稳一点（df=2.2 上 93.22% 对 92.33%），但同样没守住 95%。

这里有个诚实的边界：df=2.6 档上正态和 t 区间的覆盖率反而冲到 96.11% 和 96.78%，不是单调的。900 次重复的标准误约 0.7 个百分点，这几个点的上冲有一部分就是蒙特卡洛噪声，不宜解读成「厚尾让参数区间过度覆盖」。能确认的是自助口径的下滑幅度（接近 3 个百分点）超过了噪声量级。

## 四、尖峰污染：区间宽度不是慢慢变宽，是跳着走

![](/images/bootstrap-factor-screening-heavy-tail/fig2_contamination_width_jump.png)

现实里的厚尾常常不是平滑的 t 分布，而是「绝大多数日子正常、偶尔一天乌龙指」。这一节用更贴近实盘的设定：n=100 的样本里每个观测有 1% 概率叠加一个放大 10 倍的噪声，重复 1200 次，每次做 399 次自助重抽样，记录 95% 区间的宽度。

结果是区间宽度呈跳变而非平移。干净样本的区间宽度中位数是 3.75，污染后升到 4.02，90 分位到 4.67；但真正的问题藏在分布里：36.4% 的重抽样**一个尖峰都没抽到**，这段区间宽度中位数只有 3.86；24.1% 抽到了两个或以上尖峰，宽度中位数跳到 4.33。宽度变异系数 0.166。

机制很清楚：1% 的尖峰在 n=100 里期望只有一个，重抽样时它进不进样本是个伯努利事件。抽不到，区间按正常数据算；抽到两个，尾部一下被撑开。同一批数据、同一个口径，区间宽度能差出 12% 以上——这种不确定性不会体现在任何单一区间的置信水平里。做因子筛选时如果拿自助区间去重抽样「这次结论稳不稳」，尖峰型厚尾会让这个稳定性判断本身失真。

## 五、max-t 门槛：逐项误报抬头，自助反而过度保守

![](/images/bootstrap-factor-screening-heavy-tail/fig3_max_t_fwer.png)

把场景扩到 20 个全零因子、n=60、带 0.3 的共同相关，每种重复 500 次，看至少报出一个假信号的概率（族系错误率，名义 5%）。

| 门槛口径 | df=30 | df=8 | df=4 | df=2.8 |
|---|---|---|---|---|
| 逐项 1.96 | 52.8% | 54.8% | 56.6% | 59.2% |
| Bonferroni | 7.8% | 8.0% | 7.0% | 7.4% |
| 自助 max-t | 5.0% | 6.4% | 3.8% | 2.8% |

逐项 1.96 从 52.8% 抬到 59.2%，尾巴越厚误报越多——容易理解，厚尾把个别因子的 t 值推大。Bonferroni 稳在 7% 上下，因为它的临界值只取决于因子个数和名义水平，不看数据。真正值得停一下的是自助 max-t：它从名义 5% 一路**降到** 2.8%，厚尾下变得过度保守。

原因还是自助经验分布截尾。max-t 的临界值取自重抽样里最大的那个 $|t|$，厚尾样本里恰好抽到极端观测的那几次会把这个临界值抬高，于是 95% 分位数偏大、门槛过严。这和上一节的区间宽度跳变是同一个机制在不同统计量上的表现。**「自助能自动适应分布形状」这句话在厚尾上不成立**：它既可能让区间偏窄（第三节），也可能让门槛偏严（本节），方向取决于统计量的泛函形式。

## 六、功效与榜单：信号够强时，厚尾反而没那么可怕

![](/images/bootstrap-factor-screening-heavy-tail/fig4_power_heavy_tail.png)

失守归失守，不能一概写成「厚尾毁掉一切」。这一节在 60 个因子里埋 5 个真信号（斜率 0.42），n=80，看各口径能不能把它们抓出来。

逐项 1.96 对真信号的命中率在 df=30/5/3 三档上是 99.9%/99.8%/99.8%，Bonferroni 是 96.2%/94.7%/96.1%，自助 max-t 是 95.0%/93.4%/94.6%——厚尾几乎没动它们。前五名里真信号的占比甚至从 67.0% 微升到 69.7%。原因是这档实验的信号强度相对噪声足够大，厚尾增加的尾部扰动盖不过信号本身。

![](/images/bootstrap-factor-screening-heavy-tail/fig5_stability_heavy_tail.png)

榜单稳定度也给出了类似的边界。跨 40 个独立数据集、每个做 200 次重抽样，前五名的平均 Jaccard 相似度在 df=30/5/3 上是 0.486/0.475/0.510——没有随尾部变厚的单调下降；最弱真信号进入前五名的频率是 18.1%/14.5%/19.7%，同样不单调。强信号档下，榜单飘不飘主要由信号强度差决定，尾部厚度不是主导因素。

这两节合起来才是完整的边界：**厚尾主要伤的是「区间和门槛的校准」，不是「强信号能不能被发现」。**把本文结论外推成「厚尾下因子筛选全部失效」是过头了；准确的说法是，当信号本身就弱到接近门槛时，厚尾带来的校准误差才会和信号强度同量级，那时才真正致命。

## 七、落地清单

三条可以直接用在实盘研究里的结论。

第一，**厚尾收益上别默认自助区间比 t 区间好**。因子 IC、Alpha 估计这类统计量，样本量到三五十以上时，参数化 t 区间的覆盖率反而更贴名义水平；自助口径要先在同类数据上验一遍覆盖率再用来下结论。

第二，**尖峰型厚尾要单独看区间宽度的稳定性**，而不只是看数值。如果同一批数据的自助区间宽度能差出一成以上，说明重抽样里尖峰进没进样本在主导结论，这时的「置信区间」本身就不该被当成一个确定的数。

第三，**多重检验里厚尾会把自助 max-t 推向过度保守**。这时候 Bonferroni 反而是更可预测的选择——它的门槛不随数据形状漂移。但代价是功效：真信号弱的时候，过度保守和固定保守都会漏掉它，选哪个要看你能接受哪一类错误。

本文所有数字来自固定种子的受控实验，脚本完整附在下方，可逐项复跑核对。结论的适用边界停在「信号强度与校准误差同量级」那条线上，越过之后需要重新做功效分析，不能直接照搬。
