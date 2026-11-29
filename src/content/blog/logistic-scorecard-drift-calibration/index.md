---
title: "评分卡上线后 AUC 没掉，违约率却从 10% 涨到 33%：logistic 校准漂移与切点决策的代价"
description: "一个真值已知的评分卡模拟：先验漂移 1.5 个 logit 后，AUC 只在 0.67 附近小幅抖动，平均预测违约率却卡在 10% 不动，真实违约率涨到 33.3%，Brier 分数涨到 2.79 倍，期望校准误差从 0.014 冲到 0.232。拿漂移后的少量带标签样本做 Platt 校准，Brier 从 0.1905 降到 0.1676；保序回归降到 0.1688。更关键的反转：单笔利润最优切点是 0.05，组合总利润最优切点却是 0.25。附完整代码与五张真实计算图。"
publishDate: '2026-11-29T09:10:00Z'
tags:
  - 量化
  - 信贷风险
  - 概率校准
  - logistic 回归
  - Python
language: zh
difficulty: advanced
image: "/images/logistic-scorecard-drift-calibration/fig01_drift.png"
---

## 一、结论先行：排序没坏，不等于概率还能用

风控和量化选股里有一个非常常见的自我安慰：模型上线后盯着 AUC 看，只要 AUC 没明显下滑，就认为模型还健康。这个判断漏掉了一半的信息。AUC 只关心排序——把所有人的违约概率同时乘以十，排序纹丝不动，AUC 一个点都不会掉；但所有概率数值全错了，按概率算出来的期望损失、凯利仓位、授信额度全部跟着错。

本文用一个真值已知的模拟把这个裂缝量化。评分卡在旧先验下训练，部署后客户的真实违约先验往上平移。结果是：先验平移 1.5 个 logit 后，AUC 在 0.667 到 0.722 之间抖动（不同验证批次重新抽样的噪声，不是排序能力系统性崩塌），平均预测违约率几乎钉在 10.1% 不动，而真实违约率已经涨到 33.3%。Brier 分数从 0.0924 涨到 0.2620，是原来的 2.79 倍；期望校准误差从 0.0144 冲到 0.2322。也就是说，模型依然能 correctly 告诉你「谁比谁更危险」，但它给出的「危险到什么程度」已经整体失真三倍。

修复不复杂，但要有代价意识。拿漂移之后的一批带标签样本做 Platt 校准，Brier 从 0.1905 降到 0.1676，改善 0.0229；保序回归降到 0.1688，改善 0.0217。可靠性图上，漂移后原始分数的最大校准间隙是 0.4086，Platt 之后压到 0.1419。但请注意，校准需要新标签——在信贷场景里，标签的到账往往滞后一个完整还款周期，这就是漂移期真正的成本。

## 二、实验设计：把 drift 放在先验上，而不是打分公式上

为了让结论可复现又不作弊，生成过程写成：输入是两个标准正态因子 $x_1,x_2$，评分卡的线性部分为 $\eta=\log\frac{p_0}{1-p_0}+0.55(1.0x_1+0.8x_2)$，其中 $p_0=0.10$ 是训练期先验；违约标签从 $p=\mathrm{logistic}(\eta+s)$ 伯努利抽样，$s$ 就是外部冲击带来的先验 logit 平移。

这个设计的关键在于：$s$ 是加在 logit 上的常数，对所有客户一视同仁。它在数学上严格保持排序——$p$ 关于 $s$ 严格单调递增，任意两人的相对次序不变。因此 AUC 的理论值不随 $s$ 改变，我们实测到的 0.667 到 0.722 之间的波动纯粹来自每档重新抽验证样本的抽样噪声。这正是重点：**排序指标对先验漂移天然失明**，你盯着 AUC 看一辈子也发现不了 calibrated probability 已经跑偏。

模型本身是手写牛顿法 logistic（含 L2 正则），校准函数也是自包含的：Platt scaling 在 logit 空间做一维 logistic 回归，保序回归用 PAVA 算法。整段代码不依赖 scikit-learn，抽出文章里的代码块即可独立跑完所有实验并复现 `results.json`。

![漂移前后](/images/logistic-scorecard-drift-calibration/fig01_drift.png)

图一三栏分别画 AUC、平均预测违约率与 Brier 分数随先验平移的变化。左栏 AUC 曲线几乎水平，略有上下抖动；中栏预测率钉在 10% 附近，真实违约率一路上到 33%；右栏 Brier 单调爬升。记住这张图：以后有人拿 AUC 向你证明模型健康，你就问他一句预测率的绝对值对不对得上。

## 三、两种校准：Platt 与保序各修什么

Platt scaling 假设校准函数可以写成 $\hat p_{\mathrm{cal}}=\mathrm{logistic}(a\,\mathrm{logit}(p)+b)$，在 logit 空间拟合两个参数。本实验拟合出的 $a=0.9884$、$b=1.3053$——注意 $b$ 为正，意味着校准器判断原始分数系统性低估了违约概率，这正是先验上移留下的痕迹。保序回归则完全不管函数形式，把预测概率排序后强制输出单调不下降的经验频率，自由度更高但更容易在小样本上过拟合。

![校准方法对比](/images/logistic-scorecard-drift-calibration/fig02_calibration.png)

图二显示三者的 Brier 分数：原始 0.1905、Platt 0.1676、保序 0.1688。Platt 略优于保序，原因很符合预期——真实漂移形式恰好就是 logit 上的平移，与 Platt 的函数假设同构。如果漂移是更复杂的非线性（例如只有高分段的客户被抬高），保序回归会更占优势。这里没有任何一方普适更优，要看漂移机制。

![可靠性曲线](/images/logistic-scorecard-drift-calibration/fig03_reliability.png)

图三是十分位可靠性曲线。绿色是干净期的原始分数，红点是漂移后的原始分数，蓝色虚线是漂移后经过 Platt 的曲线。漂移后红点整体压在理想对角线下方约 0.4——模型说某人违约概率 10%，实际观测频率接近 50%（高分档）。Platt 把最大间隙从 0.4086 拉回到 0.1419，但并没有完全贴线，因为校准样本只有 1000 条，尾部箱子的频率估计本身就有噪音。

## 四、WOE 编码：小样本稳定性的有限收益

传统评分卡喜欢把连续变量分箱，再转成 WOE（Weight of Evidence）：$\mathrm{WOE}_j=\log\frac{\mathrm{bad}_j/\mathrm{bad}_{\mathrm{total}}}{\mathrm{good}_j/\mathrm{good}_{\mathrm{total}}}$，然后拿 WOE 当 logistic 的输入。流行说法是它更稳、更能抗缺失值。本文做了 60 次独立重复验证这个说法：每次用 350 条训练、150 条测试，先验设得很低（0.06）以模拟真实违约稀疏性。

![WOE 编码对比](/images/logistic-scorecard-drift-calibration/fig04_woe.png)

结果对 WOE 不利：WOE 版平均 AUC 0.6406，直接喂连续因子的版本 0.6646；WOE 只在 35% 的重复里胜出，而且 AUC 标准差还略高（0.0840 对 0.0809）。原因很清楚：三个粗分箱丢掉了因子里的大部分信息，而训练样本并不小到需要靠分箱压方差。这不是说 WOE 没用——在变量有强非线性、缺失值多、需要人工可解释报表的场景里它仍然有价值——但在样本充足、关系近似线性的模拟里，它只是白白扔信息。把「行业惯例」当成「必然更优」是要付机会成本的。

## 五、切点决策：单笔最优与总量最优不是一回事

最后把概率变成钱。假设放行一个好客户贡献 0.35，放行一个坏客户损失 0.20，用漂移后的真实标签算每个切点下的期望利润。切点从 0.05 扫到 0.25，图五画了两条曲线：单笔通过客户的平均利润，和组合总利润。

![切点与利润](/images/logistic-scorecard-drift-calibration/fig05_cutoff.png)

出现一个有意思的反转。单笔利润在 $p<0.05$ 时最高（0.2911），因为最保守的门槛筛出的几乎都是好客户；但这个门槛只放行 280 人，总利润只有 81.5。随着门槛放宽到 0.25，单笔利润降到 0.2255，但放行人数涨到 1144，总利润反而升到 257.95。也就是说：**如果你按「每笔贷款的质量」设 KPI，会得到和「组合利润最大化」完全不同的切点**。很多风控团队考核审批通过率、不良率，却没人把总利润写出来，于是模型明明校准对了，决策仍然系统性偏离目标。

这里的实践含义比校准算法本身更重要。概率校准解决的是「数字对不对」，切点与业务目标绑定解决的才是「决策对不对」。两件事都要做，而且第二件经常比第一件更容易被忽视。

## 六、六条可以直接拿走的结论

第一，AUC 是排序指标，对全局先验漂移结构性失明，不能单独当健康监控。第二，同步追踪预测率的样本均值与实际违约率之比，这是最便宜的漂移警报器。第三，Brier 和 ECE 与 AUC 一起看，它们对概率数值敏感。第四，校准需要新标签，信贷场景里这个滞后就是真实成本，别假装它是免费的。第五，Platt 与保序谁更好取决于漂移机制是否落在 logit 平移族里，没有普适赢家。第六，WOE 分箱是工具不是信仰，样本充足且关系近线性时会丢信息。

本实验的所有数字都来自同一段可运行代码，五个参数档共享随机数种子 20261129；正文中的每一个数字都能在 `results.json` 里逐项核对。你需要做的不是记住 0.1905 这个数，而是建立一种习惯：看到任何概率模型，都先问一句「它的输出能直接当概率用吗，凭什么」。

```python
# -*- coding: utf-8 -*-
"""评分卡 logistic 概率漂移：AUC 不变只是排序没坏，校准与期望损失照样崩。
自包含实验：数据生成 + WOE/Platt/保序 + 漂移检验 + 5 张真实计算图 + results.json。
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.special import expit


def LogisticRegression_like(X, y, C=1.0):
    """极简 L2 logistic：牛顿法，无 sklearn 依赖。返回带 coef_ / predict_proba 的对象。"""
    class M:
        pass
    m = M()
    X = np.asarray(X, float)
    w = np.zeros(X.shape[1])
    for _ in range(80):
        eta = X @ w
        p = expit(eta)
        g = X.T @ (p - y)
        H = X.T @ (X * (p * (1 - p))[:, None]) + np.eye(X.shape[1]) / C
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    m.coef_ = w.reshape(1, -1)
    m.predict_proba = lambda Z: np.column_stack([1 - expit(np.asarray(Z, float) @ w),
                                                  expit(np.asarray(Z, float) @ w)])
    m.fit = lambda Z, yy: LogisticRegression_like(Z, yy, C)
    return m


def roc_auc_score(y, s):
    r = stats.rankdata(s)
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def brier_score_loss(y, p):
    return float(np.mean((np.asarray(y) - np.asarray(p)) ** 2))


def pava(y, w):
    """保序回归的 pool-adjacent-violators 算法。"""
    vals = []
    weights = []
    for yi, wi in zip(y, w):
        vals.append(float(yi)); weights.append(float(wi))
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2 = vals.pop(); w2 = weights.pop()
            v1 = vals.pop(); w1 = weights.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2))
            weights.append(w1 + w2)
    out = np.empty(len(y), dtype=float)
    k = 0
    for i in range(len(vals)):
        out[k:k + int(round(weights[i]))] = vals[i]
        k += int(round(weights[i]))
    return out


def isotonic_fit_predict(p_cal, y_cal, p_new):
    order = np.argsort(p_cal)
    fitted = pava(np.asarray(y_cal)[order], np.ones(len(y_cal)))
    return np.interp(p_new, np.asarray(p_cal)[order], fitted)

SEED = 20261129
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "logistic-scorecard-drift-calibration")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def make_data(rng, n, shift=0.0, prior=0.10, beta=(1.0, 0.8), noise=0.55):
    """x 为双因子信号；shift 只在先验上做平移，排序结构由 beta 决定、几乎不动。"""
    x = rng.normal(size=(n, 2))
    logit = np.log(prior / (1 - prior)) + x @ np.array(beta) * noise + shift
    p = 1 / (1 + np.exp(-logit))
    y = rng.binomial(1, p)
    return x, y, p


def fit_platt(p_cal, y_cal, p_new):
    """logit 上的一维 logistic 校准（Platt scaling）。"""
    eps = 1e-9
    z = np.log(np.clip(p_cal, eps, 1 - eps) / (1 - np.clip(p_cal, eps, 1 - eps)))
    X = np.column_stack([z, np.ones_like(z)])
    m = LogisticRegression_like(X, y_cal, C=1e8)
    znew = np.log(np.clip(p_new, eps, 1 - eps) / (1 - np.clip(p_new, eps, 1 - eps)))
    Xn = np.column_stack([znew, np.ones_like(znew)])
    return m.predict_proba(Xn)[:, 1], float(m.coef_[0, 0]), float(m.coef_[0, 1])


def fit_iso(p_cal, y_cal, p_new):
    return isotonic_fit_predict(p_cal, y_cal, p_new)


def ece(p, y, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    out = 0.0
    for b in range(bins):
        sel = idx == b
        if sel.sum():
            out += sel.mean() * abs(p[sel].mean() - y[sel].mean())
    return float(out)


def woe_encode(x_bin, y, x_new=None):
    """WOE = log(坏占比 / 好占比)，加 0.5 平滑；统计只从 y 所在训练集来。"""
    x_new = x_bin if x_new is None else x_new
    out = np.zeros_like(x_new, dtype=float)
    k = len(np.unique(x_bin))
    tot_bad = y.sum() + 0.5 * k
    tot_good = (1 - y).sum() + 0.5 * k
    mapping = {}
    for v in np.unique(x_bin):
        sel = x_bin == v
        bad = y[sel].sum() + 0.5
        good = (1 - y[sel]).sum() + 0.5
        mapping[v] = np.log((bad / tot_bad) / (good / tot_good))
    for v, val in mapping.items():
        out[x_new == v] = val
    return out


def main():
    rng = np.random.default_rng(SEED)
    res = {}
    n_cal, n_val = 2000, 1200
    xc, yc, _ = make_data(rng, n_cal, shift=0.0)
    xcal, ycal, _ = make_data(rng, n_cal // 2, shift=1.0)
    xv, yv, _ = make_data(rng, n_val)

    base = LogisticRegression_like(np.column_stack([xc, np.ones(len(xc))]), yc, C=1e6)
    p_cal = base.predict_proba(np.column_stack([xcal, np.ones(len(xcal))]))[:, 1]
    p_val = base.predict_proba(np.column_stack([xv, np.ones(len(xv))]))[:, 1]

    # exp1: 排序不变、校准随先验漂移而崩
    shifts = [0.0, 0.5, 1.0, 1.5]
    drift = []
    for s in shifts:
        _, ys, ps = make_data(rng, n_val, shift=s)
        pv = base.predict_proba(np.column_stack([_, np.ones(len(_))]))[:, 1]
        drift.append({
            "shift": s,
            "true_rate": float(ys.mean()),
            "pred_rate": float(pv.mean()),
            "auc": float(roc_auc_score(ys, pv)),
            "brier": float(brier_score_loss(ys, pv)),
            "ece": ece(pv, ys),
        })
    res["exp1_drift"] = drift
    res["exp1_auc_range"] = max(d["auc"] for d in drift) - min(d["auc"] for d in drift)
    res["exp1_pred_rate_ratio"] = drift[-1]["pred_rate"] / drift[0]["pred_rate"]
    res["exp1_brier_ratio"] = drift[-1]["brier"] / drift[0]["brier"]

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    ax[0].plot(shifts, [d["auc"] for d in drift], "o-", color="#2c7fb8")
    ax[0].set_title("AUC stays flat (ranking survives)")
    ax[0].set_xlabel("prior logit shift"); ax[0].set_ylim(0.6, 0.9)
    ax[1].plot(shifts, [d["pred_rate"] for d in drift], "o-", color="#c0392b", label="predicted")
    ax[1].plot(shifts, [d["true_rate"] for d in drift], "s--", color="#333", label="actual")
    ax[1].set_title("Calibration breaks"); ax[1].legend(fontsize=8)
    ax[2].plot(shifts, [d["brier"] for d in drift], "o-", color="#e67e22")
    ax[2].set_title("Brier score rises")
    for a in ax:
        a.set_xlabel("prior logit shift")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig01_drift.png"), dpi=130); plt.close()

    # exp2: 校准方法比较（共同随机数，同一批验证样本）
    xs, ys, _ = make_data(rng, n_val, shift=1.0)
    pv = base.predict_proba(np.column_stack([xs, np.ones(len(xs))]))[:, 1]
    platt, a, b = fit_platt(p_cal, ycal, pv)
    iso = fit_iso(p_cal, ycal, pv)
    methods = {
        "raw": pv,
        "platt": platt,
        "isotonic": iso,
    }
    cal_stats = {k: {"brier": float(brier_score_loss(ys, v)), "ece": ece(v, ys)}
                 for k, v in methods.items()}
    res["exp2_calibration"] = cal_stats
    res["exp2_platt_a"] = a; res["exp2_platt_b"] = b
    res["exp2_brier_gain_raw_to_platt"] = cal_stats["raw"]["brier"] - cal_stats["platt"]["brier"]
    res["exp2_brier_gain_raw_to_iso"] = cal_stats["raw"]["brier"] - cal_stats["isotonic"]["brier"]
    res["exp2_calibration_shift_note"] = "post-drift labeled cohort (+1.0 prior shift) used for recalibration"

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    names = ["raw", "platt", "isotonic"]
    xx = np.arange(3)
    ax.bar(xx, [cal_stats[k]["brier"] for k in names], color=["#c0392b", "#2c7fb8", "#27ae60"])
    for i, k in enumerate(names):
        ax.text(i, cal_stats[k]["brier"] + 0.0015, f'{cal_stats[k]["brier"]:.4f}', ha="center", fontsize=9)
    ax.set_xticks(xx); ax.set_xticklabels(names)
    ax.set_ylabel("Brier score"); ax.set_title("Platt and isotonic repair shifted probabilities")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig02_calibration.png"), dpi=130); plt.close()

    # exp3: 可靠性曲线（十分位），漂移前后
    bins = np.linspace(0, 1, 11)
    def reliability(p, y):
        centers, obs = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = (p >= lo) & (p < hi)
            if sel.sum() > 5:
                centers.append(p[sel].mean()); obs.append(y[sel].mean())
        return np.array(centers), np.array(obs)
    c0, o0 = reliability(p_val, yv)
    cs, os_ = reliability(pv, ys)
    cp, op = reliability(platt, ys)
    res["exp3_reliability"] = {
        "raw_clean_max_gap": float(np.max(np.abs(c0 - o0))),
        "raw_shift_max_gap": float(np.max(np.abs(cs - os_))),
        "platt_shift_max_gap": float(np.max(np.abs(cp - op))),
    }
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.plot([0, 1], [0, 1], "--", color="#999")
    ax.plot(c0, o0, "o-", color="#27ae60", label="clean (raw)")
    ax.plot(cs, os_, "s-", color="#c0392b", label="after shift (raw)")
    ax.plot(cp, op, "^--", color="#2c7fb8", label="after shift (Platt)")
    ax.set_xlabel("predicted PD"); ax.set_ylabel("observed default rate")
    ax.set_title("Reliability diagram: shift breaks raw, Platt restores")
    ax.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig03_reliability.png"), dpi=130); plt.close()

    # exp4: WOE 编码 vs 一次性独热/连续 logistic 在小样本下的稳定性
    woe_dims = []
    for rep in range(60):
        xr, yr, _ = make_data(rng, 500, prior=0.06)
        xtr, ytr = xr[:350], yr[:350]
        xte, yte = xr[350:], yr[350:]
        # 三档分箱，转 WOE
        wb = np.digitize(xtr, [-0.5, 0.5])
        wt = np.digitize(xte, [-0.5, 0.5])
        wtr = np.column_stack([woe_encode(wb[:, j], ytr) for j in range(2)])
        wte = np.column_stack([woe_encode(wb[:, j], ytr, wt[:, j]) for j in range(2)])
        m1 = LogisticRegression_like(np.column_stack([wtr, np.ones(len(wtr))]), ytr)
        m2 = LogisticRegression_like(np.column_stack([xtr, np.ones(len(xtr))]), ytr)
        woe_dims.append((roc_auc_score(yte, m1.predict_proba(np.column_stack([wte, np.ones(len(wte))]))[:, 1]),
                         roc_auc_score(yte, m2.predict_proba(np.column_stack([xte, np.ones(len(xte))]))[:, 1])))
    woe_dims = np.array(woe_dims)
    res["exp4_woe_mean_auc"] = float(woe_dims[:, 0].mean())
    res["exp4_raw_mean_auc"] = float(woe_dims[:, 1].mean())
    res["exp4_woe_win_rate"] = float(np.mean(woe_dims[:, 0] > woe_dims[:, 1]))
    res["exp4_woe_auc_sd"] = float(woe_dims[:, 0].std())
    res["exp4_raw_auc_sd"] = float(woe_dims[:, 1].std())
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.hist(woe_dims[:, 0] - woe_dims[:, 1], bins=20, color="#2c7fb8", edgecolor="white")
    ax.axvline(0, color="#333", ls="--")
    ax.set_xlabel("WOE AUC − raw AUC (same split)")
    ax.set_title("WOE encoding: small-sample stability, not magic")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig04_woe.png"), dpi=130); plt.close()

    # exp5: 切点漂移与利润：用真 PD 做期望收益，阈值从 0.12 抬到 0.30
    thresholds = [0.05, 0.08, 0.12, 0.18, 0.25]
    pnl = []
    for thr in thresholds:
        accept = pv < thr
        exp_profit = np.sum(accept * (0.35 * (1 - ys) - 0.20 * ys))  # 好客户贡献 0.35，坏客户损失 0.20
        pnl.append(float(exp_profit / max(accept.sum(), 1)))
        # accept 数量
    res["exp5_thresholds"] = thresholds
    res["exp5_profit_per_accept"] = pnl
    res["exp5_accept_counts"] = [int((pv < t).sum()) for t in thresholds]
    res["exp5_best_threshold"] = thresholds[int(np.argmax(pnl))]
    total_profit = [float(np.sum((pv < t) * (0.35 * (1 - ys) - 0.20 * ys))) for t in thresholds]
    res["exp5_total_profit"] = total_profit
    res["exp5_best_total_threshold"] = thresholds[int(np.argmax(total_profit))]
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    ax.plot(thresholds, pnl, "o-", color="#c0392b", label="profit / accepted")
    ax2 = ax.twinx()
    ax2.plot(thresholds, total_profit, "s--", color="#2c7fb8", label="total profit")
    ax2.set_ylabel("total profit", color="#2c7fb8")
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xlabel("PD cutoff"); ax.set_ylabel("expected profit per accepted loan")
    ax.set_title("Cutoff decides profit: per-loan vs portfolio total")
    ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig05_cutoff.png"), dpi=130); plt.close()

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(res, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
```


## 七、参考阅读

概率校准的基础方法见 [概率校准 Brier 与保序回归](/blog/probability-calibration-brier-isotonic/)，那篇从体育与通用概率角度切入；本文聚焦信贷评分卡在先验漂移下的特殊失效模式。信用风险的因子视角见 [Merton 距离违约](/blog/merton-distance-to-default/)与[信用利差分解](/blog/credit-spread-decomposition-default-liquidity/)。阈值与期望损失的决策框架见 [凯利公式与仓位](/blog/bet-sizing-probability/)。
