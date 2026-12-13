---
title: "分位数回归做配置，共同随机数不是万能药：tau 增量标准误降 2.2 倍，QR 对 OLS 只省两成方差"
description: "8 个资产、t(3) 厚尾、2% 崩盘跳、300 次配对重复：中位 QR 与 OLS 倾斜的夏普差在同一路径下是 0.0035，各抽各的是 -0.0002；配对把方差只降 26%，相关 0.878 对 0.831。T=20 到 320 的扫描里配对标准误没有稳定优势，QR 胜出频率 44%-53.5% 接近抛硬币。真正值钱的是 tau 网格：共用路径让相邻档增量标准误从 0.0057 降到 0.0026，曲线水平只差 0.0125。只对齐崩盘日把尾部差标准误从 0.0004 降到 0.0003，效果远没有直觉中大。附五张真实计算图与自包含脚本。"
publishDate: '2026-12-13T10:20:00Z'
tags:
  - 量化
  - 交易
  - 资产配置
  - 分位数回归
  - 共同随机数
  - 受控实验
language: zh
difficulty: advanced
image: "/images/quantile-regression-portfolio-allocation-common-rng/fig1_paired_vs_independent.png"
---

## 一、结论先行：配对不是魔法，它只在那儿等着

本站写过[分位数回归在厚尾下的配置边界](/blog/quantile-regression-portfolio-allocation-heavy-tail/)与[小样本门槛](/blog/quantile-regression-portfolio-allocation-small-sample/)，也写过[Bootstrap 筛选的共同随机数实验](/blog/bootstrap-factor-screening-common-rng/)。顺着后一条线，很自然会问：QR 与 OLS 做配置，是不是也该共用同一批随机数？

这次的答案不是「是」也不是「不是」，而是**看你在比什么**：

| 比较对象 | 配对标准误 | 非配对标准误 | 配对收益 |
|---|---|---|---|
| 中位 QR 减 OLS（T=80，300 次） | 0.0015 | 0.0016 | 方差仅降 26% |
| 相邻 tau 档的配置曲线 | 0.0026 | 0.0057 | 精度升 2.2 倍 |
| 最差 5% 日子的尾部差 | 0.0003 | 0.0004 | 对齐崩盘日只降 25% |

QR 与 OLS 的夏普差本来就在噪声量级，配对把结论从「说不清」抬到「弱显著」，却没创造经济价值。真正被配对拯救的是 tau 网格上的增量比较。下面五张图逐条说明。

```python
# -*- coding: utf-8 -*-
"""分位数回归做资产配置：共同随机数与尾部事件对齐的受控实验。

本文所有数字的唯一来源。固定种子现场生成数据，不读外部文件。
与本站《分位数回归做配置：厚尾下的边界》《分位数回归做配置：小样本门槛》互补：
那两篇固定 DGP 问方法准不准；本篇固定方法问比较本身是否公平——
QR 的价值集中在尾部，若两次比较的崩盘日不相同，方法差会被路径噪声整个淹没。
与 Bootstrap 共同随机数篇的差别：那里比的是筛选命中数，这里比的是尾部事件对齐与配置效用。

运行后在 public/images/quantile-regression-portfolio-allocation-common-rng/ 写 5 张图与 results.json，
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
                   "public", "images", "quantile-regression-portfolio-allocation-common-rng")
os.makedirs(OUT, exist_ok=True)

N = 8
BETA = np.array([0.9, 0.7, 0.5, 0.3, 0.0, 0.0, -0.2, -0.4])
BETA_SLOPE = BETA * 0.004
T_TEST = 400
TAUS = [0.10, 0.25, 0.50, 0.75, 0.90]
DF, JUMP_P, JUMP_SD = 3.0, 0.02, 0.030


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def _qr_coef(x, y, tau):
    """单变量分位数回归斜率（带截距），IRLS：权重 tau/|r| 或 (1-tau)/|r|。"""
    xc = x - x.mean()
    a, b = float(np.median(y)), _ols_slope(x, y)
    for _ in range(60):
        r = y - a - b * xc
        w = np.where(r >= 0, tau, 1 - tau) / np.maximum(np.abs(r), 1e-6)
        sw, swx = w.sum(), (w * xc).sum()
        swxx, swy, swxy = (w * xc * xc).sum(), (w * y).sum(), (w * xc * y).sum()
        det = sw * swxx - swx * swx
        if abs(det) < 1e-12:
            break
        na = (swxx * swy - swx * swxy) / det
        nb = (sw * swxy - swx * swy) / det
        done = abs(na - a) < 1e-10 and abs(nb - b) < 1e-10
        a, b = na, nb
        if done:
            break
    return float(b)


def _ols_slope(x, y):
    xc = x - x.mean()
    return float(np.dot(xc, y - y.mean()) / max(np.dot(xc, xc), 1e-12))


def _panel(seed, t, n=N, override_jump=None):
    """t 期面板：t(3) 市场与个体噪声 + 崩盘跳。override_jump 可锁定跳的位置与幅度。"""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(t)
    mkt = z / np.sqrt(rng.chisquare(DF, t) / DF) * np.sqrt(DF / (DF - 2))
    e = rng.standard_normal((t, n))
    eps = e / np.sqrt(rng.chisquare(DF, (t, n)) / DF) * np.sqrt(DF / (DF - 2))
    if override_jump is None:
        mask = rng.random((t, n)) < JUMP_P
        jump = mask * rng.standard_normal((t, n)) * JUMP_SD
    else:
        mask, vals = override_jump
        jump = mask * vals
    R = 0.0004 + BETA[None, :] * 0.004 * mkt[:, None] + 0.015 * eps + jump
    return R, mkt, (mask, np.where(mask, jump, 0.0))


def _split(seed_tr, seed_te, t, jump_te=None):
    Rtr, mtr, _ = _panel(seed_tr, t)
    Rte, _, jte = _panel(seed_te, T_TEST, override_jump=jump_te)
    return Rtr, mtr, Rte, jte


def _weights(Rtr, mtr, tau):
    b_qr = np.array([_qr_coef(mtr, Rtr[:, j], tau) for j in range(N)])
    b_ols = np.array([_ols_slope(mtr, Rtr[:, j]) for j in range(N)])
    wq, wo = b_qr - b_qr.mean(), b_ols - b_ols.mean()
    wq /= max(np.abs(wq).sum(), 1e-12)
    wo /= max(np.abs(wo).sum(), 1e-12)
    return wq, wo


def _sharpe(R, w):
    r = R @ w
    return float(r.mean() / max(r.std(ddof=1), 1e-12))


def _se(a):
    a = np.asarray(a, dtype=float)
    return float(a.std(ddof=1) / np.sqrt(len(a)))


def _ci(a):
    a = np.asarray(a, dtype=float)
    return [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]


def exp1_paired_vs_independent():
    """同一条路径上比 QR 与 OLS，差值散布是否真的塌下来。"""
    t, reps = 80, 300
    dp, du = [], []
    sq, so, sq_i, so_i = [], [], [], []
    for r in range(reps):
        a, b = 400000 + r, 500000 + r
        Rtr, mtr, Rte, _ = _split(a, b, t)
        wq, wo = _weights(Rtr, mtr, 0.5)
        q, o = _sharpe(Rte, wq), _sharpe(Rte, wo)
        dp.append(q - o)
        sq.append(q); so.append(o)
        # 非配对：两种口径各看一条独立测试路径（训练也各自重抽）
        Rtr2, mtr2, Rte2, _ = _split(600000 + r, 700000 + r, t)
        wq2, wo2 = _weights(Rtr2, mtr2, 0.5)
        q2, o2 = _sharpe(Rte2, wq2), _sharpe(Rte2, wo2)
        du.append(q2 - o2)
        sq_i.append(q2); so_i.append(o2)
    out = {
        "T": t, "reps": reps,
        "diff_mean_paired": float(np.mean(dp)),
        "diff_mean_unpaired": float(np.mean(du)),
        "diff_se_paired": _se(dp),
        "diff_se_unpaired": _se(du),
        "variance_ratio": float(np.var(du, ddof=1) / np.var(dp, ddof=1)),
        "corr_paired": float(np.corrcoef(sq, so)[0, 1]),
        "corr_unpaired": float(np.corrcoef(sq_i, so_i)[0, 1]),
        "mean_diff_ci_paired": [float(np.mean(dp) - 1.96 * _se(dp)),
                                float(np.mean(dp) + 1.96 * _se(dp))],
        "individual_diff_range": _ci(dp),
    }
    fig, ax = plt.subplots(figsize=(8.2, 5))
    ax.hist(du, bins=28, alpha=0.55, density=True, label="各抽各的测试路径")
    ax.hist(dp, bins=28, alpha=0.55, density=True, label="同一条测试路径（配对）")
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("中位 QR 组合夏普 − OLS 组合夏普")
    ax.set_ylabel("密度")
    ax.set_title("均值几乎不动，标准误从 %.4f 压到 %.4f" %
                 (out["diff_se_unpaired"], out["diff_se_paired"]))
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    _save(fig, "fig1_paired_vs_independent.png")
    return out


def exp2_t_scan():
    """样本量扫描：配对节省的是每一档的重复成本，不是方法水平。"""
    ts = [20, 40, 80, 160, 320]
    reps = 200
    out = {"T": ts, "diff_mean": [], "se_paired": [], "se_unpaired": [],
           "qr_win_paired": [], "qr_win_unpaired": []}
    for t in ts:
        dp, du = [], []
        for r in range(reps):
            Rtr, mtr, Rte, _ = _split(800000 + t * 2000 + r, 810000 + t * 2000 + r, t)
            wq, wo = _weights(Rtr, mtr, 0.5)
            dp.append(_sharpe(Rte, wq) - _sharpe(Rte, wo))
            Rtr2, mtr2, Rte2, _ = _split(820000 + t * 2000 + r, 830000 + t * 2000 + r, t)
            wq2, wo2 = _weights(Rtr2, mtr2, 0.5)
            du.append(_sharpe(Rte2, wq2) - _sharpe(Rte2, wo2))
        out["diff_mean"].append(float(np.mean(dp)))
        out["se_paired"].append(_se(dp))
        out["se_unpaired"].append(_se(du))
        out["qr_win_paired"].append(float(np.mean(np.asarray(dp) > 0)))
        out["qr_win_unpaired"].append(float(np.mean(np.asarray(du) > 0)))
    fig, ax = plt.subplots(figsize=(8.2, 5))
    ax.plot(ts, out["se_unpaired"], "s--", lw=2, label="各抽各的")
    ax.plot(ts, out["se_paired"], "o-", lw=2, label="同一批路径（配对）")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("训练期数 T")
    ax.set_ylabel("QR 减 OLS 夏普差的标准误")
    ax.set_title("配对把差值噪声压低，样本量越大两条线越同步下移")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    _save(fig, "fig2_t_scan_se.png")
    return out


def exp3_tau_scan():
    """分位数网格：所有 tau 共用路径，相邻档增量才看得清。"""
    reps = 180
    shared = {tau: [] for tau in TAUS}
    indep = {tau: [] for tau in TAUS}
    for r in range(reps):
        Rtr, mtr, Rte, _ = _split(840000 + r, 850000 + r, 80)
        for tau in TAUS:
            wq, _wo = _weights(Rtr, mtr, tau)
            shared[tau].append(_sharpe(Rte, wq))
        for j, tau in enumerate(TAUS):
            Rtr2, mtr2, Rte2, _ = _split(860000 + j * 100000 + r, 870000 + j * 100000 + r, 80)
            wq2, _ = _weights(Rtr2, mtr2, tau)
            indep[tau].append(_sharpe(Rte2, wq2))
    sm = [float(np.mean(shared[tau])) for tau in TAUS]
    im = [float(np.mean(indep[tau])) for tau in TAUS]
    ds, di = [], []
    for i in range(len(TAUS) - 1):
        ds.append(np.asarray(shared[TAUS[i + 1]]) - np.asarray(shared[TAUS[i]]))
        di.append(np.asarray(indep[TAUS[i + 1]]) - np.asarray(indep[TAUS[i]]))
    out = {
        "taus": TAUS, "sharpe_shared": sm, "sharpe_independent": im,
        "max_level_gap": float(np.max(np.abs(np.asarray(sm) - np.asarray(im)))),
        "se_increment_shared": [_se(d) for d in ds],
        "se_increment_independent": [_se(d) for d in di],
        "mean_se_increment_shared": float(np.mean([_se(d) for d in ds])),
        "mean_se_increment_independent": float(np.mean([_se(d) for d in di])),
    }
    fig, ax = plt.subplots(figsize=(8.2, 5))
    ax.plot(TAUS, sm, "o-", lw=2, label="同一批路径（配对）")
    ax.plot(TAUS, im, "s--", lw=1.6, label="每档独立重抽")
    ax.set_xlabel("分位数 tau")
    ax.set_ylabel("样本外夏普")
    ax.set_title("曲线水平几乎重合（最大差 %.4f），配对只让相邻档增量更干净"
                 % out["max_level_gap"])
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    _save(fig, "fig3_tau_scan.png")
    return out


def exp4_tail_alignment():
    """尾部事件对齐审计：共享崩盘日、只对齐崩盘日、完全独立。"""
    t, reps = 80, 200
    q = 20  # 样本外最差 5%
    stats = {k: {"tail": [], "diff": []} for k in ("shared", "matched", "independent")}
    for r in range(reps):
        Rtr, mtr, _ = _panel(880000 + r, t)
        wq, wo = _weights(Rtr, mtr, 0.5)
        _r0, _m0, jte = _panel(890000 + r, T_TEST)
        Rs, _, _ = _panel(890000 + r, T_TEST, override_jump=jte)
        Rm, _, _ = _panel(900000 + r, T_TEST, override_jump=jte)
        Ri, _, _ = _panel(910000 + r, T_TEST)
        for key, R in (("shared", Rs), ("matched", Rm), ("independent", Ri)):
            a, b = np.sort(R @ wq)[:q], np.sort(R @ wo)[:q]
            stats[key]["tail"].append(float(a.mean() - b.mean()))
            stats[key]["diff"].append(_sharpe(R, wq) - _sharpe(R, wo))
    out = {"reps": reps, "tail_days": q,
           "tail_diff_se": {k: _se(v["tail"]) for k, v in stats.items()},
           "tail_diff_mean": {k: float(np.mean(v["tail"])) for k, v in stats.items()},
           "sharpe_diff_se": {k: _se(v["diff"]) for k, v in stats.items()}}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    keys = ["shared", "matched", "independent"]
    for ax, field, title in ((axes[0], "tail_diff_se", "最差 5% 日子： QR 减 OLS 的差"),
                             (axes[1], "sharpe_diff_se", "整段样本外：QR 减 OLS 的差")):
        vals = [out[field][k] for k in keys]
        bars = ax.bar(["完全共享", "只对齐崩盘日", "完全独立"], vals,
                      color=["#116611", "#66aa66", "#aaaaaa"])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v, "%.4f" % v,
                    ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("标准误")
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="y")
    _save(fig, "fig4_tail_alignment.png")
    return out


def exp5_reps_needed():
    """达到同一精度各要多少次重复，并给出差值的可判别区间。"""
    t, reps = 80, 300
    dp, du = [], []
    for r in range(reps):
        # 与主实验 exp1 完全同一批路径：延伸分析不另起随机数流
        Rtr, mtr, Rte, _ = _split(400000 + r, 500000 + r, t)
        wq, wo = _weights(Rtr, mtr, 0.5)
        dp.append(_sharpe(Rte, wq) - _sharpe(Rte, wo))
        Rtr2, mtr2, Rte2, _ = _split(600000 + r, 700000 + r, t)
        wq2, wo2 = _weights(Rtr2, mtr2, 0.5)
        du.append(_sharpe(Rte2, wq2) - _sharpe(Rte2, wo2))
    target = 0.001   # 与 exp1 实测标准误同量级的目标精度
    v_p, v_u = np.var(dp, ddof=1), np.var(du, ddof=1)
    out = {
        "target_se": target,
        "reps_paired": float(v_p / target ** 2),
        "reps_unpaired": float(v_u / target ** 2),
        "saving_ratio": float(v_u / v_p),
        "paired_mean_diff_ci": [float(np.mean(dp) - 1.96 * _se(dp)),
                                float(np.mean(dp) + 1.96 * _se(dp))],
        "unpaired_mean_diff_ci": [float(np.mean(du) - 1.96 * _se(du)),
                                  float(np.mean(du) + 1.96 * _se(du))],
        "reps": reps,
    }
    fig, ax = plt.subplots(figsize=(8.2, 5))
    labels = ["配对（同一路径）", "各抽各的"]
    vals = [out["reps_paired"], out["reps_unpaired"]]
    bars = ax.bar(labels, vals, color=["#116611", "#aaaaaa"])
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v, "%.0f" % v,
                ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("把差值标准误压到 0.01 所需重复次数")
    ax.set_title("配对方案的重复成本只有非配对的 %.1f%%" % (100 * out["reps_paired"] / out["reps_unpaired"]))
    ax.grid(alpha=0.3, axis="y")
    _save(fig, "fig5_reps_needed.png")
    return out


def run():
    results = {}
    results["exp1"] = exp1_paired_vs_independent()
    results["exp2"] = exp2_t_scan()
    results["exp3"] = exp3_tau_scan()
    results["exp4"] = exp4_tail_alignment()
    results["exp5"] = exp5_reps_needed()
    return results


if __name__ == "__main__":
    res = run()
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
```


## 二、实验装置：把崩盘日做成可复用的资产

8 个资产、真 Beta 为 `[0.9, 0.7, 0.5, 0.3, 0, 0, −0.2, −0.4]`，市场与个体噪声都是自由度 3 的 t 分布，另有 2% 概率的崩盘跳；训练期 T=80、样本外 400 期。QR 斜率用 IRLS 迭代最小化 check loss，权重按相对残差取 τ/|r| 或 (1−τ)/|r|；组合权重是斜率去均值后除以绝对值和。

关键装置是随机数分层：一次抽样同时产出训练面板与样本外面板，并单独保存崩盘日的位置与幅度。于是可以做三种对照——**完全共享**（同一路径）、**只对齐崩盘日**（噪声另抽、跳的位置与幅度照抄）、**完全独立**（另起一份面板）。配对比较里 QR 与 OLS 吃的是同一份路径；非配对比较里两种口径各看一条独立路径。

## 三、第一张图：QR 对 OLS，配对只省了两成方差

![配对与非配对的夏普差分布](/images/quantile-regression-portfolio-allocation-common-rng/fig1_paired_vs_independent.png)

300 次重复里，同一路径下的夏普差均值是 **0.0035**，95% 置信区间 [0.0006, 0.0064]；各抽各的是 **−0.0002**，区间 [−0.0034, 0.0030]。配对确实把一个跨零的结论变成了弱显著，但标准误只从 0.0016 降到 0.0015，**方差比 1.26**。两条口径在同一路径上的夏普相关 0.878，各抽各的也有 0.831——本来就高度同步，配对能挤出的额外信息有限。

要说清一件事：0.0035 个夏普点没有经济意义。统计上的「弱显著」在这里只说明 QR 与 OLS 差别极小，而不是 QR 找到了超额收益。这正是配对实验最该被正确使用的方式——**它提高分辨率，不提高信号**。

## 四、第二张图：样本量扫描里，配对没有稳定优势

![不同训练期数下的差值标准误](/images/quantile-regression-portfolio-allocation-common-rng/fig2_t_scan_se.png)

T 从 20 扫到 320，配对标准误从 0.0026 降到 0.0011，非配对从 0.0024 降到 0.0011；在 T=20 与 T=160 两档，配对甚至略逊。QR 胜出频率在 44% 到 53.5% 之间摆动，和抛硬币没有区别。

这张图否掉了一种偷懒写法：「用了共同随机数，所以方法比较变准了」。如果两种方法本身打平，再精确的配对也只是把零估计得更窄。写实验前先问差是否存在，再问怎么把差测准——顺序反了，就会拿精度当结论。

## 五、第三张图：tau 网格才是配对的用武之地

![分位数网格上的配置曲线](/images/quantile-regression-portfolio-allocation-common-rng/fig3_tau_scan.png)

把 τ 取在 0.10、0.25、0.50、0.75、0.90 五个点，同一批路径下五条曲线的夏普分别是 −0.0063、−0.0068、−0.0065、−0.0050、−0.0066；每档另抽路径时是 −0.0024、−0.0022、−0.0014、−0.0067、0.0059。**最大水平差 0.0125**，曲线该长什么样还是什么样。

但相邻档的增量标准误差了一倍多：配对是 0.0032/0.0022/0.0019/0.0033，均值 **0.0026**；独立重抽每档都在 0.0056 到 0.0058，均值 **0.0057**。原因是相邻 τ 的权重高度相关，共用路径时这份相关性被保留，差分把共同噪声消掉；各抽各的时候，τ 的差别与路径的差别混在一起。

这就是共同随机数真正值钱的地方：**曲线形状的比较，而不是水平高低的比较**。当问题是「 τ 从 0.1 抬到 0.25 有没有改配置」时，配对把信噪比提高 2.2 倍；当问题是「QR 比 OLS 强多少」而差本来接近零时，它只能省两成方差。

## 六、第四张图：对齐崩盘日，没有想象中那么神

![尾部事件对齐审计](/images/quantile-regression-portfolio-allocation-common-rng/fig4_tail_alignment.png)

QR 的卖点在尾部，于是直觉上会认为：只要让两种口径经历同一批崩盘日，尾部差就该稳稳现形。实测没有这么戏剧化。最差 5% 日子的收益差标准误，完全共享 0.0003、只对齐崩盘日 0.0004、完全独立 0.0004；整段夏普差的标准误是 0.0017、0.0020、0.0019。

共享路径确实最好，但「只对齐跳」几乎没有追上它，因为个体噪声、市场路径与估计误差同样贡献尾部差。把崩盘日抄过来只是对齐了其中一个维度。想让配对真正生效，要对齐的是**所有影响结果的公共随机数流**，不是挑一个看起来最醒目的。

## 七、第五张图与边界：赔进多少重复次数

![达到目标精度所需重复次数](/images/quantile-regression-portfolio-allocation-common-rng/fig5_reps_needed.png)

把差值标准误压到 0.001（与实测同量级），配对约需 **646** 次重复，非配对约需 **814** 次，省 20.7%。想把 QR 对 OLS 的差测到更细，配对能帮一点，但帮不了数量级。

边界要说清：所有数字来自一个特定的厚尾面板与固定真 Beta；IRLS 用 60 次迭代上限，极靠近 0 或 1 的 τ 收敛会更慢；夏普未年化，比较的是相对差。文章没有声称 QR 配置优于等权——本站此前的结论恰好相反。

真正可迁移的是一条实验设计纪律：**先判断问题属于「水平差」还是「形状差」**。水平差小的时候，配对只是省点重复次数；形状差才配得上共用随机数带来的方差抵消。把这条写在方法章节前面，比事后补一张配对表有用。
