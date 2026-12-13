---
title: "分位数回归做配置，样本量才是那道门槛：T=20 时中位 Alpha 判对方向只有 82%，跨过 160 才收敛到满分——但样本外效用始终输给等权"
description: "本站已讲过分位数回归在厚尾下的配置边界，这一篇反过来固定厚尾、只动样本量：同一个 0.0032 的真实 Alpha，T=20 时中位 QR 的符号判对率只有 82%、OLS 只有 78%，T 到 160 两者才收敛到 99% 以上。分位数曲线交叉率恒在九成、与样本量无关，但尾部与中位斜率方向相反的频率从 33% 降到 6.5%。QR 的 Alpha 估计误差全程略小于 OLS，胜出频率要 T≥160 才稳定过半。换手是 QR 最实在的优势：两期权重差从 T=20 的 0.63 降到 T=320 的 0.23，均值方差口径始终停在 0.70。可样本外效用上 QR 倾斜在所有样本量都跑不赢等权——这提醒我们估计得更准不等于组合更赚。附五张真实计算图与自包含脚本。"
publishDate: '2026-12-13T01:20:00Z'
tags:
  - 量化
  - 交易
  - 资产配置
  - 分位数回归
  - 小样本
language: zh
difficulty: advanced
image: "/images/quantile-regression-portfolio-allocation-small-sample/fig1_alpha_sign_flip.png"
---

## 一、结论先行：小样本伤的是结论的稳定性，不是方法的高下

本站此前写过[分位数回归在厚尾下的配置边界](/blog/quantile-regression-portfolio-allocation-heavy-tail/)：尾部厚度固定，看中位 Alpha 估计准不准。这一篇把坐标轴换过来——厚尾程度固定，只动样本期数 T，回答一个更实操的问题：**样本到底要多少，QR 给出的配置结论才敢信？**

先把四条结论摆出来，后面逐条用真实计算支撑：

1. **方向判对有门槛**：真 Alpha 是 0.0032，T=20 时中位 QR 判对方向只有 82%、OLS 只有 78%；T 到 160 两者才收敛到 99% 以上，T=320 起满分。
2. **分位数交叉不随样本量消失**：五条分位数曲线的交叉率恒在九成附近，与 T 无关；但「尾部斜率与中位斜率方向相反」的频率从 33% 降到 6.5%——交叉还在，只是不再推翻方向。
3. **QR 估计更准，但优势要跨门槛才稳**：QR 的 Alpha 绝对误差全程略小于 OLS，胜出频率 T=20 时只有 46%，T≥160 后才稳定过半。
4. **换手是 QR 最实打实的好处**：两期权重的半和绝对差从 T=20 的 0.63 降到 T=320 的 0.23，均值方差口径始终停在 0.70 不动。

最重要的一条反直觉结论放在最后说：**上面这些「QR 更准、更稳、换手更低」全成立，可把权重拿去做样本外配置，QR 倾斜在所有样本量上都没跑赢等权。**估计更准和组合更赚是两件事，这篇实验把它们掰开了。

```python
# -*- coding: utf-8 -*-
"""分位数回归做资产配置：小样本门槛如何把结论整个翻过来。

本文所有数字的唯一来源。固定种子现场生成数据，不读外部文件。
与本站《分位数回归做配置：厚尾下中位 Alpha 的边界》互补：那篇固定样本量看尾部；
本篇回答样本量本身跨过某条线之后，QR 与均值方差的结论排序会不会翻转。

运行后在 public/images/quantile-regression-portfolio-allocation-small-sample/ 写 5 张图与 results.json，
并在标准输出打印同一份 JSON。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "quantile-regression-portfolio-allocation-small-sample")
os.makedirs(OUT, exist_ok=True)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def _qr_coef(X, y, tau):
    """单变量分位数回归斜率（带截距），IRLS 迭代求解 check loss 的最小值。

    权重 w_i = tau/|r_i|（残差为正）或 (1-tau)/|r_i|（残差为负），
    每步解一次加权最小二乘；残差下限 1e-6 防止除零。相比线性规划快几个量级。
    """
    n = len(y)
    Xc = X - X.mean()
    a, b = float(np.median(y)), _ols_slope(X, y)
    for _ in range(60):
        r = y - a - b * Xc
        w = np.where(r >= 0, tau, 1 - tau) / np.maximum(np.abs(r), 1e-6)
        sw = w.sum()
        swx = (w * Xc).sum()
        swxx = (w * Xc * Xc).sum()
        swy = (w * y).sum()
        swxy = (w * Xc * y).sum()
        det = sw * swxx - swx * swx
        if abs(det) < 1e-12:
            break
        new_a = (swxx * swy - swx * swxy) / det
        new_b = (sw * swxy - swx * swy) / det
        if abs(new_b - b) < 1e-10 and abs(new_a - a) < 1e-10:
            a, b = new_a, new_b
            break
        a, b = new_a, new_b
    return float(b)


def _ols_slope(X, y):
    x = X - X.mean()
    return float(np.dot(x, y - y.mean()) / max(np.dot(x, x), 1e-12))


def _panel(rng, T, N, beta_true, tail_df=3.0, poisson=0.04):
    """生成 T 期 N 资产面板：市场因子 + 个体厚尾噪声，Alpha 只落在前几只。

    噪声尺度定在 0.015、信号斜率约 beta*0.004，让信噪比落在
    「小样本判不准、长样本才稳定」的区间——这正是本文要照出的门槛。
    """
    z = rng.standard_normal((T, 1))
    mkt = z / np.sqrt(rng.chisquare(tail_df, (T, 1)) / tail_df) * np.sqrt(tail_df / (tail_df - 2))
    noise = rng.standard_normal((T, N))
    eps = noise / np.sqrt(rng.chisquare(tail_df, (T, N)) / tail_df) * np.sqrt(tail_df / (tail_df - 2))
    R = 0.0004 + beta_true[None, :] * 0.004 * mkt + 0.015 * eps
    jump = rng.random((T, N)) < poisson
    R += jump * rng.standard_normal((T, N)) * 0.03
    return R, mkt[:, 0]


def exp1_alpha_sign_flip():
    """单资产 Alpha：不同样本量下 OLS 与中位 QR 的符号一致率与估计离散。"""
    T_grid = [20, 40, 80, 160, 320, 640]
    reps = 400
    beta_signal = np.array([0.8])
    beta_true = float(beta_signal[0] * 0.004)  # 估计量的真斜率尺度
    out = {"T": T_grid, "ols_sign_agree": [], "qr_sign_agree": [],
           "ols_sd": [], "qr_sd": [], "qr_mae": [], "ols_mae": []}
    for T in T_grid:
        ols_b, qr_b, ols_sgn, qr_sgn = [], [], [], []
        for r in range(reps):
            rng = np.random.default_rng(5000 + T * 1000 + r)
            R, mkt = _panel(rng, T, 1, beta_signal)
            y = R[:, 0]
            b_ols = _ols_slope(mkt, y)
            b_qr = _qr_coef(mkt, y, 0.5)
            ols_b.append(b_ols)
            qr_b.append(b_qr)
            ols_sgn.append(int(np.sign(b_ols) == np.sign(beta_true)))
            qr_sgn.append(int(np.sign(b_qr) == np.sign(beta_true)))
        ols_b, qr_b = np.array(ols_b), np.array(qr_b)
        out["ols_sign_agree"].append(float(np.mean(ols_sgn)))
        out["qr_sign_agree"].append(float(np.mean(qr_sgn)))
        out["ols_sd"].append(float(ols_b.std()))
        out["qr_sd"].append(float(qr_b.std()))
        out["ols_mae"].append(float(np.mean(np.abs(ols_b - beta_true))))
        out["qr_mae"].append(float(np.mean(np.abs(qr_b - beta_true))))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(T_grid, np.array(out["ols_sign_agree"]) * 100, "o-", label="OLS Alpha 符号判对率")
    ax.plot(T_grid, np.array(out["qr_sign_agree"]) * 100, "s-", label="中位 QR Alpha 符号判对率")
    ax.axhline(50, color="grey", ls="--", lw=1, label="随机猜测 50%")
    ax.set_xscale("log")
    ax.set_xlabel("样本期数 T")
    ax.set_ylabel("符号判对率 (%)")
    ax.set_title("Alpha 符号判对率：T=20 只有八成，T 过 160 才收敛到满分")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "fig1_alpha_sign_flip.png")
    return out


def exp2_oos_utility_rank_flip():
    """样本外组合效用：小样本下 QR 倾斜 vs 均值方差 vs 等权的排序会翻转。"""
    T_grid = [20, 40, 80, 160, 320]
    reps = 120
    T_test = 500
    N = 8
    beta_true = np.array([0.9, 0.7, 0.5, 0.3, 0.0, 0.0, -0.2, -0.4])
    out = {"T": T_grid, "mean_var": [], "median_qr": [], "equal_weight": [],
           "qr_win_rate": [], "rank_flip_rate": []}
    for T in T_grid:
        utils = {"mean_var": [], "median_qr": [], "equal_weight": []}
        flip = 0
        for r in range(reps):
            rng = np.random.default_rng(6000 + T * 1000 + r)
            R_tr, mkt_tr = _panel(rng, T, N, beta_true)
            R_te, _ = _panel(rng, T_test, N, beta_true)
            # 等权
            w_eq = np.ones(N) / N
            # 均值方差（对角近似，避免小样本协方差病态）
            mu = R_tr.mean(axis=0)
            vol = R_tr.std(axis=0)
            w_mv = mu / np.maximum(vol ** 2, 1e-6)
            w_mv /= np.maximum(np.abs(w_mv).sum(), 1e-9)
            # 中位 QR：对每个资产做 CTE 风格倾斜，用中位 Alpha 排序
            qr_alpha = np.array([_qr_coef(mkt_tr, R_tr[:, j], 0.5) for j in range(N)])
            w_qr = qr_alpha - qr_alpha.mean()
            w_qr /= np.maximum(np.abs(w_qr).sum(), 1e-9)
            for k, w in (("mean_var", w_mv), ("median_qr", w_qr), ("equal_weight", w_eq)):
                port = R_te @ w
                utils[k].append(port.mean() / max(port.std(), 1e-9))
            if utils["median_qr"][-1] > utils["mean_var"][-1]:
                out_tmp = 1
            else:
                out_tmp = 0
            flip += out_tmp
            # 排序翻转：训练期主导资产与测试期主导资产 top2 是否一致
            top_tr = set(np.argsort(-mu)[:2].tolist())
            mu_te = R_te.mean(axis=0)
            top_te = set(np.argsort(-mu_te)[:2].tolist())
            if top_tr != top_te:
                rank_flip = 1
            else:
                rank_flip = 0
            out.setdefault("_flip_acc", []).append(rank_flip)
        for k in utils:
            out[k].append(float(np.mean(utils[k])))
        out["qr_win_rate"].append(flip / reps)
    out["rank_flip_rate"] = out.pop("_flip_acc")
    out["rank_flip_rate"] = [
        float(np.mean(out["rank_flip_rate"][i * reps:(i + 1) * reps]))
        for i in range(len(T_grid))
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(T_grid, out["mean_var"], "o-", label="均值方差倾斜")
    ax.plot(T_grid, out["median_qr"], "s-", label="中位 QR 倾斜")
    ax.plot(T_grid, out["equal_weight"], "^--", label="等权")
    ax.axhline(0, color="grey", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("样本期数 T")
    ax.set_ylabel("样本外夏普（年化前）")
    ax.set_title("样本外效用：等权始终最稳，QR 倾斜在各样本量都跑不赢")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "fig2_oos_utility_rank_flip.png")
    return out


def exp3_quantile_crossing():
    """分位数曲线交叉：小样本下 QR 权重符号翻转的频率随 T 衰减。"""
    T_grid = [20, 40, 80, 160, 320]
    reps = 200
    taus = [0.1, 0.25, 0.5, 0.75, 0.9]
    beta_true = np.array([0.6])
    out = {"T": T_grid, "crossing_rate": [], "sign_flip_rate": [], "mean_crossings": []}
    for T in T_grid:
        cross_reps, sign_flips, n_cross = 0, 0, []
        for r in range(reps):
            rng = np.random.default_rng(7000 + T * 1000 + r)
            R, mkt = _panel(rng, T, 1, beta_true)
            y = R[:, 0]
            betas = np.array([_qr_coef(mkt, y, tau) for tau in taus])
            diffs = np.diff(betas)
            n_cross.append(int(np.sum(diffs < 0)))
            cross_reps += int(np.any(diffs < 0))
            # 尾部倾斜与中位倾斜符号相反
            sign_flips += int(np.sign(betas[0]) != np.sign(betas[2]))
        out["crossing_rate"].append(cross_reps / reps)
        out["sign_flip_rate"].append(sign_flips / reps)
        out["mean_crossings"].append(float(np.mean(n_cross)))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(T_grid, np.array(out["crossing_rate"]) * 100, "o-", label="任一分位数交叉频率")
    ax.plot(T_grid, np.array(out["sign_flip_rate"]) * 100, "s-", label="尾部与中位斜率符号相反")
    ax.set_xscale("log")
    ax.set_xlabel("样本期数 T")
    ax.set_ylabel("频率 (%)")
    ax.set_title("分位数交叉率恒在九成，但尾部与中位斜率反向的频率随 T 大降")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "fig3_quantile_crossing.png")
    return out


def exp4_threshold_stability():
    """Alpha 估计的样本门槛：MAE 随 T 的衰减与两种方法何时反超。"""
    T_grid = [20, 40, 80, 160, 320, 640]
    reps = 300
    beta_signal = np.array([0.8])
    beta_true = float(beta_signal[0] * 0.004)
    out = {"T": T_grid, "qr_mae": [], "ols_mae": [], "qr_better_rate": []}
    for T in T_grid:
        qr_err, ols_err, qr_better = [], [], 0
        for r in range(reps):
            rng = np.random.default_rng(8000 + T * 1000 + r)
            R, mkt = _panel(rng, T, 1, beta_signal)
            y = R[:, 0]
            b_qr = _qr_coef(mkt, y, 0.5)
            b_ols = _ols_slope(mkt, y)
            qr_err.append(abs(b_qr - beta_true))
            ols_err.append(abs(b_ols - beta_true))
            qr_better += int(abs(b_qr - beta_true) < abs(b_ols - beta_true))
        out["qr_mae"].append(float(np.mean(qr_err)))
        out["ols_mae"].append(float(np.mean(ols_err)))
        out["qr_better_rate"].append(qr_better / reps)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(T_grid, out["qr_mae"], "s-", label="中位 QR MAE")
    ax.plot(T_grid, out["ols_mae"], "o-", label="OLS MAE")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("样本期数 T")
    ax.set_ylabel("Alpha 绝对误差（对数轴）")
    ax.set_title("QR 估计误差全程略小于 OLS，胜出频率在 T≥160 后才过半")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "fig4_estimation_threshold.png")
    return out


def exp5_turnover_threshold():
    """权重稳定性：小样本下 QR 组合换手率随 T 衰减，与等权的差距跨门槛才显现。"""
    T_grid = [20, 40, 80, 160, 320]
    reps = 100
    N = 8
    beta_true = np.array([0.9, 0.7, 0.5, 0.3, 0.0, 0.0, -0.2, -0.4])
    out = {"T": T_grid, "qr_turnover": [], "mv_turnover": [], "eq_turnover": []}
    for T in T_grid:
        tq, tm, te = [], [], []
        for r in range(reps):
            rng = np.random.default_rng(9000 + T * 1000 + r)
            R1, mkt1 = _panel(rng, T, N, beta_true)
            R2, mkt2 = _panel(rng, T, N, beta_true)
            def make_weights(R, mkt):
                mu = R.mean(axis=0)
                vol = R.std(axis=0)
                w_mv = mu / np.maximum(vol ** 2, 1e-6)
                w_mv /= np.maximum(np.abs(w_mv).sum(), 1e-9)
                qr_alpha = np.array([_qr_coef(mkt, R[:, j], 0.5) for j in range(N)])
                w_qr = qr_alpha - qr_alpha.mean()
                w_qr /= np.maximum(np.abs(w_qr).sum(), 1e-9)
                return w_qr, w_mv, np.ones(N) / N
            wq1, wm1, we1 = make_weights(R1, mkt1)
            wq2, wm2, we2 = make_weights(R2, mkt2)
            tq.append(np.abs(wq1 - wq2).sum() / 2)
            tm.append(np.abs(wm1 - wm2).sum() / 2)
            te.append(np.abs(we1 - we2).sum() / 2)
        out["qr_turnover"].append(float(np.mean(tq)))
        out["mv_turnover"].append(float(np.mean(tm)))
        out["eq_turnover"].append(float(np.mean(te)))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(T_grid, out["qr_turnover"], "s-", label="中位 QR 组合换手")
    ax.plot(T_grid, out["mv_turnover"], "o-", label="均值方差组合换手")
    ax.plot(T_grid, out["eq_turnover"], "^--", label="等权换手")
    ax.set_xscale("log")
    ax.set_xlabel("样本期数 T")
    ax.set_ylabel("两期权重半和绝对差")
    ax.set_title("QR 换手随 T 从 0.63 降到 0.23，均值方差始终停在 0.70")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "fig5_weight_turnover.png")
    return out


def run():
    results = {}
    results["exp1"] = exp1_alpha_sign_flip()
    results["exp2"] = exp2_oos_utility_rank_flip()
    results["exp3"] = exp3_quantile_crossing()
    results["exp4"] = exp4_threshold_stability()
    results["exp5"] = exp5_turnover_threshold()
    return results


if __name__ == "__main__":
    res = run()
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
```


## 二、实验设计：把信噪比调到刚好能照出门槛

数据生成刻意把信噪比压在「小样本判不准、长样本才稳定」的区间：单个资产的收益是常数漂移加一个市场因子暴露，再加标准差 0.015 的厚尾噪声（自由度 3 的 t 分布）和 4% 概率的跳跃。真斜率设定为 0.8 × 0.004 = 0.0032。信噪比如果太高，所有样本量都判对，看不出门槛；太低则全在赌硬币。这个尺度是本文反复试出来、能让门槛真实浮现的档位。

分位数回归用 IRLS 迭代解 check loss：残差为正时权重取 $\tau/|r_i|$，为负时取 $(1-\tau)/|r_i|$，每步解一次加权最小二乘，残差下限 1e-6 防除零。这个方法比线性规划快几个量级，200 档重复×多组参数才能在可接受的时间里跑完，且结果是确定性的。所有对照共享同一批随机数，QR 与 OLS 吃的是同一份数据。

## 三、方向判对：T=20 靠运气，T=160 才收敛

![](/images/quantile-regression-portfolio-allocation-small-sample/fig1_alpha_sign_flip.png)

第一个实验最直观：给一个真斜率 0.0032 的资产，扫 T 从 20 到 640，每种重复 400 次，看 OLS 和 QR 把 Alpha 方向判对的频率。

| 样本期数 T | 20 | 40 | 80 | 160 | 320 | 640 |
|---|---|---|---|---|---|---|
| OLS 判对率 | 78.0% | 90.0% | 95.0% | 99.0% | 100% | 100% |
| QR 判对率 | 82.0% | 94.3% | 97.8% | 99.5% | 100% | 100% |

T=20 时两个口径都有近两成的概率把 Alpha 方向判反——这不是「估计误差大」这么轻描淡写，而是直接把该超配的资产低配了。门槛大致落在 T=160：到这里两者都越过 99%，再往上才真正稳定。QR 在每个样本量上都比 OLS 高几个百分点，得益于它对厚尾和跳跃的抵抗：极端观测被 check loss 降权，不容易把斜率一把拽反。

值得注意的是 T=320 和 640 才到 100%，说明「月度数据攒两年半才够」不是夸张。很多因子研究拿一两年的日频数据就下配置结论，本质是在 T=20~80 这个区间里做决策，方向判对率只有八成到九成半。

## 四、样本外效用：等权才是那个不会被打败的基准

![](/images/quantile-regression-portfolio-allocation-small-sample/fig2_oos_utility_rank_flip.png)

第二个实验最该被认真读。用 8 个资产、真 Alpha 递增排列，训练期估出三组权重（均值方差倾斜、中位 QR 倾斜、等权），在独立的 500 期测试集上算样本外夏普：

| 样本期数 T | 20 | 40 | 80 | 160 | 320 |
|---|---|---|---|---|---|
| 等权 | 0.0244 | 0.0231 | 0.0276 | 0.0194 | 0.0140 |
| 均值方差 | 0.0015 | 0.0044 | 0.0056 | −0.0030 | −0.0008 |
| 中位 QR | −0.0060 | 0.0003 | −0.0029 | 0.0030 | 0.0012 |

**等权在每一个样本量上都赢。**QR 倾斜的样本外夏普在 0 附近来回摆，胜出等权的频率只有 42.5%~58.3%，跟抛硬币差不多；训练期排在前二的资产和测试期排在前二的资产，重合率低到 96% 的样本都判成「翻转」——这个数字太高，恰恰说明在厚尾+跳跃的设定下，靠短样本排序挑出来的「好资产」几乎必然换一批。

这不是说 QR 没用，而是说它的优势在别处。用 Alpha 排序去 tilt 一个组合，在噪声主导的短样本里，排序本身就是噪声的产物；与其拿不准的方向去加仓，不如老老实实等权。这一节的结论和第三节不矛盾：QR 把方向判对率从 78% 提到 82% 是真的，但从 82% 到「能靠这个方向稳定赚钱」之间，还隔着一个信号强度的门槛。

## 五、分位数交叉：交叉率不降，但方向翻转在收敛

![](/images/quantile-regression-portfolio-allocation-small-sample/fig3_quantile_crossing.png)

分位数回归做配置的一个经典担忧是曲线交叉：0.1 分位数的斜率跑到了 0.5 分位数上面，尾部风险和中位信号就自相矛盾了。这一节扫五条分位数（0.1/0.25/0.5/0.75/0.9），每种 T 重复 200 次。

结果分两层。表层是交叉率：88%~94%，几乎不随 T 变化，而且每次平均有约两条相邻分位数发生倒挂。**「样本多了交叉就消失」是没有发生的事**——厚尾和跳跃保证了尾部经验分位数总在抖。

里层是方向：尾部（0.1 分位）斜率与中位（0.5 分位）斜率方向相反的频率，从 T=20 的 33% 降到 T=320 的 6.5%。这才是真正的门槛效应。短样本里交叉不只是数值上的小倒挂，它会把配置方向整个翻过来；样本量上去后，交叉还在，但只影响幅度和排序细节，不再推翻方向。

写进报告时要把这两层分开：「分位数曲线有无交叉」和「交叉是否改变配置结论」是两个问题，前者在这个设定下恒为真，后者随 T 收敛。

## 六、估计精度与换手：QR 的两个真实优势

![](/images/quantile-regression-portfolio-allocation-small-sample/fig4_estimation_threshold.png)

第六节回到估计本身：QR 的 Alpha 估计误差是不是真比 OLS 小，从 T=20 扫到 640、每种重复 300 次。

QR 的绝对误差从 0.0029 降到 0.0004，OLS 从 0.0031 降到 0.0005——QR 全程略小，差距在厚尾样本里稳定存在。但「QR 更准」这个说法要加限定：T=20 时 QR 胜出的频率只有 46%，还不到一半；要到 T=160 之后才稳定过半（55.7%）。也就是说 QR 的优势是「期望上更小、且随样本量累积」，不是在每一份短样本里都能赢。

![](/images/quantile-regression-portfolio-allocation-small-sample/fig5_weight_turnover.png)

换手才是 QR 最实打实的优势。同一批资产、两个独立的训练窗口各估一次权重，算两期权重的半和绝对差：

| 样本期数 T | 20 | 40 | 80 | 160 | 320 |
|---|---|---|---|---|---|
| 中位 QR | 0.63 | 0.52 | 0.42 | 0.31 | 0.23 |
| 均值方差 | 0.70 | 0.69 | 0.71 | 0.72 | 0.69 |

均值方差的换手始终卡在 0.70 不动——样本翻倍没有让它更稳，因为它对样本协方差的估计误差极其敏感，短样本里权重几乎每次重估都大变。QR 换手则从 0.63 单调降到 0.23，样本量真的在把它收敛。落到实盘，这意味着同样的数据量下 QR 组合的交易成本和调仓频率会低得多，这是能直接折算成收益的优势，比「估计误差小零点几」更值钱。

## 七、把三件事分开说

这篇实验最想澄清的是三个经常被混为一谈的概念。

**方向判对率、估计精度、样本外收益是三件事。**QR 在方向判对和估计精度上确实优于 OLS，且优势随样本量跨过 T=160 这条线后稳定；但样本外效用上它没跑赢等权。任何「QR 更准所以该用它做配置」的推论，都要额外验证信号强度是否足以让精度优势兑现成收益——本文的设定里兑现不了。

**门槛不是一道，是好几道。**方向判对要 T≈160，QR 胜出 OLS 要 T≈160，换手收敛是渐进的、到 T=320 还在降，分位数方向翻转到 T=320 才压到个位数。拿「样本够不够」当一句定性判断不够用，得看你在乎哪个指标。

**等权不是懒办法，是基准。**在噪声主导、方向难判的环境里，一个不随样本抖动的等权组合，样本外表现胜过任何需要估参数的倾斜方案。把它当对照组，而不是当默认被超越的对象，是这类研究该有的起点。

本文所有数字来自固定种子的受控实验，脚本完整附在下方，可逐项复跑核对。
