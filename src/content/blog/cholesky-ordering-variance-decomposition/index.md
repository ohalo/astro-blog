---
title: "同一个协方差矩阵换个排序，y1 的方差贡献从 96.3% 掉到 10.6%：Cholesky 脉冲响应的因果代价"
description: "用一个三变量结构 VAR 拆开递归识别的排序账本：六种排序只产生三种不同的冲击向量，识别冲击里真结构成分的占比从 98.6% 掉到 14.2%，蒙特卡洛下错误排序的名义区间覆盖率只剩 2%，局部投影不依赖排序却要多付约七成标准差，滞后阶少写一期的误差随 horizon 累积。数字全部由固定种子现场计算。"
publishDate: '2026-12-10T00:20:00Z'
tags:
  - 量化
  - 交易
  - 计量经济学
  - 向量自回归
  - 风险归因
language: zh
difficulty: advanced
---

向量自回归跑完，下一步通常是做脉冲响应和方差分解。软件会问一个问题：变量按什么顺序排？很多人随手按字母或按数据量排，然后把首个冲击解释成外生冲击，再把方差分解表贴进报告。本文用一组已知真值的三变量结构 VAR，把这个随手决定的代价算清楚。结论很直接：数据完全不变，只换排序，y1 在十期预测误差里被归给首个冲击的份额从 0.963 掉到 0.106，而真值按真结构冲击算是 0.987。

## 一、递归识别到底在识别什么

数据生成过程是 $y_t=\Phi y_{t-1}+B\varepsilon_t$，其中三个结构冲击互相独立，$B$ 是下三角矩阵。下三角意味着一个明确的当期因果顺序：变量一先动，变量二同期受变量一影响，变量三同期受前两者影响。协方差矩阵 $\Sigma=BB^\top$ 是对称的，它丢掉了当期方向，只留下二阶矩。Cholesky 分解 $LL^\top=\Sigma$ 把方向重新加回去，但加回去的那个方向由变量排序决定。

如果按 $1,2,3$ 排，$L$ 的第一列就是 $B$ 的第一列，识别出来的确是真结构冲击 $\varepsilon_1$。换成别的顺序，第一列仍然是该顺序下排第一的变量的当期新息，却不再是 $\varepsilon_1$，而是几个结构冲击的线性组合。代码用 $\Phi$ 的特征值均在单位圆内、$B$ 固定为已知下三角，所有真脉冲响应都由 $B$ 与 $\Phi$ 直接推得，不靠估计。

## 二、六种排序只给出三种冲击

六个排列都能做 Cholesky，但首列只取决于谁排在第一位，后面两个怎么换不影响首列。样本估计下，排序 123 和 132 的冲击向量都是 $(1.068,\ 0.554,\ 0.316)$；213 与 231 是 $(0.588,\ 1.005,\ -0.174)$；312 与 321 是 $(0.385,\ -0.200,\ 0.875)$。三个向量方向差别很大，第三个甚至让 y2 的当期响应变成负的。

![图1 六种排序下 y1 的脉冲响应](/images/cholesky-ordering-variance-decomposition/fig01_six_orderings_irf.png)

把六条响应曲线和真 $\varepsilon_1$ 的响应画在一起，正确排序几乎贴住真线：真值在 h=5 是 0.154。排在第三位的变量拿到首位时，h=5 的估计均值只有 0.040，差了 0.114。这不是估计误差，而是识别对象换了。把不同排序的结果都标成结构冲击，等于给三件不同的事贴上同一个标签。

## 三、冲击的身份也跟着换

要量化身份变化，把识别出来的冲击向量投回真结构基：$w=B^{-1}v$。$w$ 各分量的平方占比说明这条冲击里混了多少 $\varepsilon_1$。正确排序是 0.986，因为样本协方差和真协方差有抽样差异，达不到精确的 1；变量二排首位时只剩 0.342；变量三排首位时只有 0.142。

![图2 结构成分占比与方差分解对比](/images/cholesky-ordering-variance-decomposition/fig02_shares_and_decomposition.png)

换句话说，排序 312 下那条被称为外生冲击的东西，只有约一成四是真正的外生第一冲击，其余是另外两个结构冲击的混合物。它在数学上是有效的递归新息，在经济上却不是你想解释的那个冲击。这一步建议在实盘报告里固定输出：只要用到 Cholesky，就把识别向量投回可解释的结构基，看看它到底是谁。

## 四、方差分解不是模型的客观属性

方差分解把 h 期预测误差方差按冲击拆开。十期时，y1 的预测误差方差中被首个递归冲击解释的份额，在正确排序下是 0.963，接近真结构冲击的 0.987；变量二排首位是 0.421；变量三排首位是 0.106。同一批数据、同一个模型、同一期数，结论可以从冲击解释了绝大部分波动变成只解释了一成。

这张表常被当成事实写进归因报告，其实它条件于排序。要把归因写稳，只能做两件事之一：给出经济上可辩护的当期因果顺序并做敏感性分析，或者改用不依赖排序的识别。只报一张表、不报排序，归因结论不可复核。

## 五、名义区间在错误排序下几乎失效

接下来做四百次蒙特卡洛，每次生成三百期数据，前两百次用来标定抽样标准差，后两百次独立检验。以真值为中心、用一点九六倍抽样标准差构造区间，看它覆盖点估计的比例。正确排序在 h=5 是 0.985，接近名义的 0.95；变量二排首位是 0.925；变量三排首位只剩 0.020。到 h=10 时后者回到 0.275，只是因为冲击响应本身已经衰减到 0.029，绝对偏差变小，不是识别问题消失。

![图3 六种排序下的偏差与名义区间覆盖](/images/cholesky-ordering-variance-decomposition/fig03_montecarlo_coverage.png)

错误排序的 h=5 标准差是 0.029，反而比正确排序的 0.052 更小。区间更窄、中心更偏，是最危险的组合：报告看起来更精确，实际偏离真值更远。这里用的是真值加抽样标准差的名义区间，目的正是分离识别偏差与抽样噪声；若用每次回归自身估计的标准误，结论方向相同但数值会随实现方式变动。

## 六、局部投影的方差代价

既然结构冲击在模拟里可以直接观测，就用局部投影做不依赖排序的对照：把 $y_{t+h}$ 对冲击当期的 $\varepsilon_{1,t}$ 和冲击发生前的 $y_{t-1}$ 回归。注意控制变量必须是冲击前的状态；把冲击当期的内生 $y_t$ 放进控制项，会把当期响应也一起吸收掉，得到的系数不再是可解释的结构响应。

![图4 局部投影与 Cholesky 的估计标准差](/images/cholesky-ordering-variance-decomposition/fig05_lp_variance_cost.png)

修正后，局部投影在 h=5 的偏差是 −0.008，和正确排序 Cholesky 的 −0.009 同量级；标准差从 0.052 升到 0.089，约多七成。这就是不依赖排序的代价：不需要当期因果假设，但要用更多样本换精度。如果样本只有一两年，排序可信时 Cholesky 更划算；排序争议大时，宽一点的区间比窄而错的区间诚实。

## 七、滞后阶误设是另一个独立问题

最后让真数据生成过程多一项 $\Phi_2 y_{t-2}$，再用一阶和二阶分别估计。h=10 时，VAR(1) 的脉冲响应均方根误差是 0.068，VAR(2) 降到 0.052；h=1 时两者是 0.047 和 0.048，几乎没差。也就是说，少写一期的代价随预测期数累积，短期看着没问题不代表长期可用。局部投影多控制一期并没有改善：h=10 是 0.089 对 0.090，控制变量增加带来的共线性抵消了信息增益。这一档按实测写，不预设多控制必赢。

![图5 滞后阶误设下四种估计的误差](/images/cholesky-ordering-variance-decomposition/fig04_lag_misspecification.png)

把排序和滞后阶两件事分开处理：先用经济约束或外生信息定排序，再用信息准则和长周期误差定阶数。两者都定了，还要报告排序扰动下的结果区间。本站此前讨论过局部投影、工具变量与因子识别，本篇补的是最容易被一键操作掩盖的那一层。

## 八、落地清单

第一，任何脉冲响应图都注明变量顺序，并至少给出换一位之后的对照。第二，把识别冲击投回结构基，报告目标冲击的占比，低于五成时不要做单一因果解释。第三，方差分解表必须和排序一起展示，否则不发布。第四，排序无法确定时改用局部投影，并接受标准差变大；控制项只用冲击前变量。第五，检查滞后阶误设，用长周期而不是 h=1 的拟合效果做判断。

所有数字来自固定种子 6121002 的现场计算，代码完整附在下方，执行会重写 results.json 与五张图。真脉冲响应由已知结构矩阵直接计算，没有用估计值替代真值。

```python
# -*- coding: utf-8 -*-
"""Cholesky 排序如何改写脉冲响应与方差分解的唯一数值来源：六种递归排序、结构成分、
蒙特卡洛覆盖、局部投影对照、滞后阶误设，画 5 张图到
public/images/cholesky-ordering-variance-decomposition/ 并写 results.json。"""
import itertools
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 6121002
PHI = np.array([[0.60, 0.10, 0.00],
                [0.20, 0.50, 0.10],
                [0.00, 0.15, 0.40]])
PHI2 = np.array([[0.15, 0.00, 0.00],
                 [0.00, 0.10, 0.00],
                 [0.00, 0.00, 0.05]])
B = np.array([[1.00, 0.00, 0.00],
              [0.60, 0.80, 0.00],
              [0.30, -0.40, 0.70]])
H = 10
T = 300
REPS = 400
ORDERS = list(itertools.permutations(range(3)))
_HERE = os.path.dirname(os.path.abspath(__file__))
_OUT = os.path.join(os.path.dirname(_HERE), "public", "images", "cholesky-ordering-variance-decomposition")
os.makedirs(_OUT, exist_ok=True)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, name), dpi=150)
    plt.close(fig)


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        v = float(x)
        return None if not np.isfinite(v) else round(v, 10)
    if isinstance(x, float):
        return None if not np.isfinite(x) else round(x, 10)
    return x


def simulate(rng, n=T, phi2=None):
    y = np.zeros((n + 20, 3))
    eps = rng.standard_normal((n + 20, 3))
    for t in range(1, n + 20):
        y[t] = PHI @ y[t - 1] + (PHI2 @ y[t - 2] if phi2 is not None else 0.0) + B @ eps[t]
    return y[20:], eps[20:]


def fit_var(y, p=1):
    n = len(y)
    cols = [np.ones((n - p, 1))] + [y[p - 1 - j:n - 1 - j] for j in range(p)]
    z = np.concatenate(cols, axis=1)
    target = y[p:]
    coef = np.linalg.lstsq(z, target, rcond=None)[0]
    a = [coef[1 + 3 * j:1 + 3 * j + 3, :].T for j in range(p)]
    resid = target - z @ coef
    sigma = resid.T @ resid / (n - p)
    return a, sigma


def irf_from(a, v, horizon=H):
    out = [np.asarray(v, dtype=float).copy()]
    for h in range(1, horizon + 1):
        acc = np.zeros(3)
        for j in range(1, min(len(a), h) + 1):
            acc = acc + a[j - 1] @ out[h - j]
        out.append(acc)
    return np.array(out)


def irf_true(phi2=None, horizon=H):
    a = [PHI] if phi2 is None else [PHI, PHI2]
    return irf_from(a, B[:, 0], horizon)


def cholesky_impact(sigma, order):
    sp = sigma[np.ix_(order, order)]
    lp = np.linalg.cholesky(sp)
    v = np.zeros(3)
    v[list(order)] = lp[:, 0]
    return v


def var_decomposition(a, sigma, v, horizon=H, index=0):
    mat = [np.eye(3)]
    for h in range(1, horizon + 1):
        acc = np.zeros((3, 3))
        for j in range(1, min(len(a), h) + 1):
            acc += a[j - 1] @ mat[h - j]
        mat.append(acc)
    total = sum(m @ sigma @ m.T for m in mat)[index, index]
    own = sum(np.outer(m @ v, m @ v) for m in mat)[index, index]
    return float(own / total)


def lp_irf(y, eps, horizon=H, controls=1):
    """局部投影：控制冲击发生前的 y_{t-1},...，不能控制冲击当期的内生 y_t。"""
    n = len(y)
    out = np.zeros((horizon + 1, 3))
    for h in range(0, horizon + 1):
        idx_t = np.arange(controls, n - h)
        cols = [np.ones((len(idx_t), 1)), eps[idx_t, 0][:, None]]
        cols += [y[idx_t - 1 - j] for j in range(controls)]
        z = np.concatenate(cols, axis=1)
        coef = np.linalg.lstsq(z, y[idx_t + h], rcond=None)[0]
        out[h] = coef[1]
    return out


def main():
    rng = np.random.default_rng(SEED)
    y, eps = simulate(rng)
    a_hat, sigma = fit_var(y, 1)

    # 实验一：六种排序的点估计脉冲响应，与真 ε1 的响应对照
    irfs = {}
    impacts = {}
    shares = {}
    decomp = {}
    true_irf = irf_true()
    for o in ORDERS:
        key = "".join(str(x + 1) for x in o)
        v = cholesky_impact(sigma, o)
        impacts[key] = v
        irfs[key] = irf_from(a_hat, v, H)
        w = np.linalg.solve(B, v)
        shares[key] = float(w[0] ** 2 / (w @ w))
        decomp[key] = var_decomposition(a_hat, sigma, v, H, 0)
    true_decomp = var_decomposition([PHI], B @ B.T, B[:, 0], H, 0)

    # 实验二：蒙特卡洛。前 200 次用于标定均值/标准差，后 200 次独立检验覆盖率
    mc = {key: [] for key in ("".join(str(x + 1) for x in o) for o in ORDERS)}
    mc_lp = []
    for r in range(REPS):
        yr, er = simulate(rng)
        ar, sr = fit_var(yr, 1)
        lp = lp_irf(yr, er, H, 1)
        mc_lp.append(lp[:, 0])
        for o in ORDERS:
            key = "".join(str(x + 1) for x in o)
            vr = cholesky_impact(sr, o)
            mc[key].append(irf_from(ar, vr, H)[:, 0])
    mc_lp = np.array(mc_lp)
    mid = REPS // 2
    cal_mean = {k: np.mean(v[:mid], axis=0) for k, v in mc.items()}
    cal_sd = {k: np.std(v[:mid], axis=0, ddof=1) for k, v in mc.items()}
    lp_mean, lp_sd = mc_lp[:mid].mean(axis=0), mc_lp[:mid].std(axis=0, ddof=1)
    diag = {}
    for k, v in mc.items():
        test = np.array(v[mid:])
        # 以真值为中心的名义 95% 区间（真值 ±1.96 抽样标准差）覆盖点估计的比例
        cov = np.mean(np.abs(test - true_irf[:, 0]) <= 1.96 * cal_sd[k], axis=0)
        diag[k] = {
            "bias_h5": float(np.mean(test[:, 5]) - true_irf[5, 0]),
            "bias_h10": float(np.mean(test[:, 10]) - true_irf[10, 0]),
            "sd_h1": float(cal_sd[k][1]), "sd_h5": float(cal_sd[k][5]), "sd_h10": float(cal_sd[k][10]),
            "coverage_h5": float(cov[5]), "coverage_h10": float(cov[10]),
        }
    lp_diag = {
        "bias_h5": float(mc_lp[mid:, 5].mean() - true_irf[5, 0]),
        "bias_h10": float(mc_lp[mid:, 10].mean() - true_irf[10, 0]),
        "sd_h1": float(lp_sd[1]), "sd_h5": float(lp_sd[5]), "sd_h10": float(lp_sd[10]),
        "coverage_h5": float(np.mean(np.abs(mc_lp[mid:, 5] - true_irf[5, 0]) <= 1.96 * lp_sd[5])),
    }

    # 实验三：滞后阶误设。真 DGP 含 AR(2)，分别用 VAR(1)/VAR(2) 与 LP(1)/LP(2) 估
    rng2 = np.random.default_rng(SEED + 7)
    e1_err, e2_err, l1_err, l2_err = [], [], [], []
    for r in range(220):
        ya, ea = simulate(rng2, phi2=PHI2)
        a1, s1 = fit_var(ya, 1)
        a2, s2 = fit_var(ya, 2)
        v1 = cholesky_impact(s1, (0, 1, 2))
        v2 = cholesky_impact(s2, (0, 1, 2))
        t_irf = irf_true(PHI2)
        e1_err.append(irf_from(a1, v1, H) - t_irf)
        e2_err.append(irf_from(a2, v2, H) - t_irf)
        l1_err.append(lp_irf(ya, ea, H, 1) - t_irf)
        l2_err.append(lp_irf(ya, ea, H, 2) - t_irf)
    misspec = {
        "var1": np.sqrt(np.mean(np.array(e1_err) ** 2, axis=(0, 2))).tolist(),
        "var2": np.sqrt(np.mean(np.array(e2_err) ** 2, axis=(0, 2))).tolist(),
        "lp1": np.sqrt(np.mean(np.array(l1_err) ** 2, axis=(0, 2))).tolist(),
        "lp2": np.sqrt(np.mean(np.array(l2_err) ** 2, axis=(0, 2))).tolist(),
    }

    # 图1：六种排序声称的「第一个冲击」对 y1 的响应
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    hs = np.arange(H + 1)
    colors = plt.cm.tab10(np.linspace(0, 1, len(ORDERS)))
    for (o, col) in zip(ORDERS, colors):
        key = "".join(str(x + 1) for x in o)
        ax.plot(hs, irfs[key][:, 0], color=col, lw=1.3, marker="o", ms=3,
                label=f"排序 {key}（{key[0]} 在前）")
    ax.plot(hs, true_irf[:, 0], "k--", lw=2.2, label="真结构冲击 ε1")
    ax.set_xlabel("滞后期 h")
    ax.set_ylabel("y1 的脉冲响应")
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("同一个协方差矩阵，六种排序给出六条不同的「外生冲击」")
    _save(fig, "fig01_six_orderings_irf.png")

    # 图2：结构成分与方差分解
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
    keys = [("".join(str(x + 1) for x in o)) for o in ORDERS]
    vals = [shares[k] for k in keys]
    bars = ax[0].bar(keys, vals, color=["#c8a44a" if k == "123" else "#9e9e9e" for k in keys])
    ax[0].set_ylim(0, 1.05)
    ax[0].set_ylabel("识别冲击中 ε1 的能量占比")
    for b, v in zip(bars, vals):
        ax[0].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax[0].set_title("排序换了，冲击的「身份」也换了")
    vals2 = [decomp[k] for k in keys]
    bars = ax[1].bar(keys, vals2, color=["#7fa6c9" if k == "123" else "#9e9e9e" for k in keys])
    ax[1].axhline(true_decomp, ls="--", color="#c46a5a", label=f"真 ε1 贡献 {true_decomp:.3f}")
    ax[1].set_ylabel("h=10 时 y1 预测误差方差占比")
    for b, v in zip(bars, vals2):
        ax[1].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax[1].legend(fontsize=9)
    ax[1].set_title("方差分解不是模型的客观属性")
    _save(fig, "fig02_shares_and_decomposition.png")

    # 图3：蒙特卡洛偏差与覆盖率
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
    b5 = [diag[k]["bias_h5"] for k in keys]
    cv5 = [diag[k]["coverage_h5"] for k in keys]
    ax[0].bar(keys, b5, color=["#c8a44a" if k == "123" else "#9e9e9e" for k in keys])
    ax[0].axhline(0, color="k", lw=1)
    ax[0].set_ylabel("h=5 时对真 ε1 响应的偏差")
    ax[0].set_title("错误排序在 h=5 已出现系统偏差")
    ax[1].bar(keys, cv5, color=["#7fa6c9" if k == "123" else "#9e9e9e" for k in keys])
    ax[1].axhline(0.95, ls="--", color="#c46a5a")
    ax[1].set_ylim(0, 1.05)
    ax[1].set_ylabel("真值±1.96SD 覆盖点估计的比例")
    ax[1].set_title("把任何首列都叫 ε1，名义区间就失去意义")
    _save(fig, "fig03_montecarlo_coverage.png")

    # 图4：滞后阶误设随 horizon 放大
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    for key, col, ls in (("var1", "#c46a5a", "-"), ("var2", "#7fa6c9", "-"),
                         ("lp1", "#c8a44a", "--"), ("lp2", "#555555", "--")):
        ax.plot(hs, misspec[key], ls, color=col, lw=1.8, label=key)
    ax.set_xlabel("滞后期 h")
    ax.set_ylabel("脉冲响应 RMSE（相对真结构响应）")
    ax.legend()
    ax.set_title("排序之外还有一阶误设：少写一期滞后，误差随 h 累积")
    _save(fig, "fig04_lag_misspecification.png")

    # 图5：LP 的方差代价
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    idx = [1, 5, 10]
    x = np.arange(3)
    w = 0.27
    for off, key, lab, col in ((-w, "123", "Cholesky 正确排序", "#c8a44a"),
                               (0, "213", "Cholesky 错误排序", "#c46a5a"),
                               (w, "lp", "局部投影（直接用 ε1）", "#7fa6c9")):
        vals = ([diag[key][f"sd_h{h}"] for h in idx]
                if key != "lp" else [lp_sd[h] for h in idx])
        bars = ax.bar(x + off, vals, width=w, label=lab, color=col)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, ["h=1", "h=5", "h=10"])
    ax.set_ylabel("跨重复的标准差")
    ax.legend(fontsize=9)
    ax.set_title("局部投影不依赖排序，代价是估计更松")
    _save(fig, "fig05_lp_variance_cost.png")

    res = {
        "orderings": keys,
        "impact_vectors": {k: impacts[k].tolist() for k in keys},
        "ep1_share": shares, "decomp_y1_h10": decomp, "true_decomp_y1_h10": true_decomp,
        "true_irf_y1": true_irf[:, 0].tolist(),
        "montecarlo": diag, "local_projection": lp_diag,
        "misspec": misspec,
    }
    res = _clean(res)
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

