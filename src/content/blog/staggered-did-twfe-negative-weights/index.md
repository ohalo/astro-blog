---
title: "事件研究里凭空长出的前期趋势：交错 DID 的 TWFE 权重如何让预处理系数虚警 89%，以及 never-treated 对照的修复边界"
description: "320 个单位、12 期、三个错开的处理时点，用 400 次共同随机数实验拆开双向固定效应 DID。静态 ATT 的组权重全部为正（0.30、0.40、0.30），异质效应下偏误只有 −0.016；真正的灾难在事件研究：晚处理组在 k=−3 的权重是 −0.080、k=−2 是 −0.054，前期系数被拟合成 −0.119 与 −0.135，名义 5% 的预趋势检验虚警率高达 89.5% 与 81.3%。换成 never-treated 组期 ATT 后前期系数回到 −0.0017 与 −0.0005。但交错程度与偏误并不单调：间距从 1 加到 4，前期系数分别是 −0.174、−0.106、−0.134、−0.134。附完整代码与五张真实计算图。"
publishDate: '2026-12-02T09:10:00Z'
tags:
  - 量化
  - 因果推断
  - 双重差分
  - 政策评估
  - Python
language: zh
difficulty: advanced
image: "/images/staggered-did-twfe-negative-weights/fig01_adoption_timeline.png"
---

## 一、结论先行：问题不在平均效应，而在事件研究

关于交错采纳（staggered adoption）下的双向固定效应（TWFE）双重差分，最常见的说法是「晚处理组被当成对照组，产生负权重，所以估计有偏」。这个描述不够准确。本文用 320 个单位、12 个时期、真实效应已知的模拟数据，把这句话拆成四条可以被数字逐条核对的结论：

- 静态 ATT 上，这次实验里**没有负权重**。三组效应权重分别是 0.30、0.40、0.30，和为 1；把真实效应设成 0.5、1.0、2.0 后，权重公式预测的期望与单次回归值只差 1.2e−16。异质效应下 TWFE 的偏误只有 −0.0163，覆盖率 91.5%。
- 事件研究才是重灾区。晚处理组在 k=−3 的权重是 **−0.0803**、k=−2 是 **−0.0543**；前期系数被拟合成 **−0.1190** 与 **−0.1350**，而真值都是 0。按 1.96 倍标准误做预趋势检验，虚警率冲到 **89.5%** 与 **81.3%**。
- 换成 never-treated 组期 ATT（Callaway-Sant'Anna，下称 CS）后，同一批数据的前期系数是 **−0.0017** 与 **−0.0005**；处理期 k=0/1/2 的系数是 1.1667/1.1668/1.1672，精确贴住三组等权真值 1.1667。
- **交错程度与污染不是单调关系**。把三组采纳时点间距 d 从 1 加到 4，TWFE 的 k=−2 系数依次是 −0.1737、−0.1059、−0.1339、−0.1341；晚处理组在 k=−2 的权重是 −0.1172、−0.0296、−0.0543、−0.0417。常见的「越交错越糟」在这个设定下不成立。

![处理采纳时间线](/images/staggered-did-twfe-negative-weights/fig01_adoption_timeline.png)

一句话：如果你只报一个平均 ATT，TWFE 在这类平衡设计里未必出错；一旦画事件研究曲线，同样的权重结构就会把异质效应漏到预处理期，制造出根本不存在的「预趋势」。

## 二、实验室怎么搭：真值已知的错开采纳

构造 320 个单位、12 期，四个组各 80 个：一个永不处理的对照组，以及三个在第 3、6、9 期采纳处理的组。个体固定效应来自 $N(0,0.3)$，时间效应是 $0.04t+0.05\sin(t/2)$，噪声标准差 0.4。处理变量为 $D_{it}=1[G_i>0,\,t\ge G_i]$，结果变量为

$$
Y_{it}=\alpha_i+\gamma_t+\tau_{G_i}D_{it}+\varepsilon_{it},\qquad \varepsilon_{it}\sim N(0,0.4^2)
$$

三种效应设定共用同一批个体固定效应与噪声：同质 (1,1,1)、递增 (0.5,1,2)、递减 (2,1,0.5)。三组等权，真实 ATT 分别是 1.0 与 1.1667。静态 TWFE 用双向去均值后的一元回归：$\hat\beta=\widetilde{D}'\widetilde{Y}/\widetilde{D}'\widetilde{D}$，其中波浪号表示同时扣掉个体均值与时间均值。事件研究用 k=−3 到 k=3 的虚拟变量（省略 k=−1），极端期并入端点箱。CS 估计量对每个采纳组 g 与每个处理后期 t，计算 $(Y_{it}-Y_{i,g-1})$ 在 g 组与 never 组的均值差，再按组均衡聚合。

## 三、静态 ATT：先纠正一个过度流行的说法

把 $Y$ 的期望代入 TWFE 公式，时间效应与个体效应都被 $\widetilde{D}$ 正交掉，于是 $\mathbb{E}[\hat\beta]=\sum_g\lambda_g\tau_g$，其中

$$
\lambda_g=\frac{\sum_{i\in g,t}\widetilde{D}_{it}D_{it}}{\sum_{i,t}\widetilde{D}_{it}^2},\qquad \sum_g\lambda_g=1
$$

在本文的平衡设计里，$\lambda=(0.30,0.40,0.30)$：**所有权重都是正的**，晚处理组的效应只是权重大一点，没有被反向计入。数值上，把一次样本的效应贡献与纯噪声部分拆开，权重公式预测值 1.1386842877677528 与直接回归值 1.1386842877677525 相差 1.2e−16，恒等式逐位成立。

![TWFE 事件研究组权重](/images/staggered-did-twfe-negative-weights/fig02_negative_weights.png)

400 次蒙特卡洛也印证了这一点：同质效应下 TWFE 偏差 0.0004、标准差 0.0247、覆盖率 93.3%；递增效应下偏差 −0.0163、覆盖率 91.5%。CS 在相应设定的偏差是 −0.0020，覆盖率 93.3%，但标准差 0.0433 明显高于 TWFE 的 0.0247——never-treated 对照只用了 80 个单位，代价就是精度。这里要说清楚：并不是「TWFE 的静态 ATT 一律不可信」，而是它的风险取决于比较结构；本设计有 25% 的永不处理组、各组规模相等，恰好是最温和的情形。

## 四、事件研究：负权重真正藏在这里

把同样的组效应放进动态设定，结论完全反转。对每个组 g，把 $Y_{it}$ 设为 $1[t\ge g]$ 后直接跑事件回归，得到的系数就是该组效应在 TWFE 动态系数里的权重。晚处理组 g=9 在 k=−3 的权重是 −0.0803、k=−2 是 −0.0543，甚至在 k=3 还是 −0.0363；早处理组 g=3 在同一位置的权重是 +0.1877、+0.0113、+0.5799。三组效应 (0.5,1,2) 乘上这些权重再求和，预测出 k=−3 系数 −0.1164、k=−2 系数 −0.1321。

实际 400 次重复给出的均值是 −0.1190 与 −0.1350，与权重预测只差 0.0026 与 0.0029；k=0/1/2 的预测 0.967/0.964/0.993 对实测 0.966/0.962/0.994。权重恒等式在事件研究里同样成立，只是这一次权重是负的。后果很直接：名义 5% 的双边检验，在 k=−3 有 89.5% 的重复拒绝「无预趋势」，k=−2 有 81.3%。你以为自己通过了预趋势检验，实际上检验本身已经被异质效应污染。

![三种效应设定的偏差对比](/images/staggered-did-twfe-negative-weights/fig03_bias_scenarios.png)

CS 在同一批数据上的前期系数是 −0.0017 与 −0.0005，处理期 k=0/1/2 的系数是 1.1667/1.1668/1.1672。k=3 处两者都缩水（TWFE 0.6601、CS 0.7481），因为 g=9 组在 12 期里最多只能观察到 k=2，端点箱里混入了不同组的效应——这是**估计窗口**造成的结果，不是负权重的锅，读图时不能把最右端的下降当成效应衰减。

![事件研究系数对比](/images/staggered-did-twfe-negative-weights/fig04_event_study.png)

## 五、交错程度扫描：不是越乱越坏

把三组采纳时点改成围绕第 6 期对称的 $(6-d,6,6+d)$，d 取 1 到 4，其余参数不变。静态 ATT 的偏误确实单调扩大：0.0023、−0.0051、−0.0191、−0.0387；但事件研究的 k=−2 系数并不单调：−0.1737、−0.1059、−0.1339、−0.1341。晚处理组在 k=−2 的权重也不单调：−0.1172、−0.0296、−0.0543、−0.0417。d=1 时所有组几乎同时处理，反而出现最严重的负权重；d=2 时权重接近零，污染最轻。

![交错程度扫描](/images/staggered-did-twfe-negative-weights/fig05_spacing_scan.png)

这条反直觉结果提醒我们：「负权重」是设计矩阵与组规模共同决定的数值性质，不能靠「看看采纳时间散不散」来目测。实践里更稳的做法是把权重矩阵直接算出来——本文脚本里 `event_group_weights()` 只用十几行就完成了这件事——或者绕开 TWFE 的事件回归，改用组期 ATT 与 never-treated（或尚未处理）对照，再显式聚合。

## 六、边界与可操作建议

本实验有几个明确边界。第一，平行趋势本身没有被检验：DGP 在组间只有固定效应差异，如果真实趋势本就不同，CS 的无偏性同样依赖不可检验的假设。第二，never-treated 组有效的前提是它不受处理组的溢出影响；板块联动、政策外溢都会破坏这一点。第三，所有组规模相等、面板平衡；组规模悬殊时静态权重也可能为负，本文没有覆盖那一格。第四，CS 的标准误来自单位级影响函数，在组数很少时要改用聚类或自助法。

落到操作上：先看采纳时间线和处理组规模，再算一张组权重表；报告平均 ATT 时同时报告事件曲线，且预趋势检验不要用 TWFE 的 t 统计量直接下结论；如果必须有 never-treated 对照，就接受它的方差代价，用它换回动态系数的可信度。附完整可运行代码，所有数字均由脚本现场计算并写入 results.json。

```python
# -*- coding: utf-8 -*-
"""交错采纳下 TWFE 双重差分的负权重：组权重分解、事件研究污染与 never-treated 修复。
自包含：模拟 DGP + TWFE / Goodman-Bacon 式权重 / Callaway-Sant'Anna 估计 + 5 张真实计算图与 results.json。
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20261202
N = 320
T = 12
SHARES = [80, 80, 80, 80]
SIGMA = 0.40
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "staggered-did-twfe-negative-weights")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COHORTS = (4, 7, 10)
SCENARIOS = {
    "homogeneous": (1.0, 1.0, 1.0),
    "increasing": (0.5, 1.0, 2.0),
    "decreasing": (2.0, 1.0, 0.5),
}


def cohorts_for(spacing):
    """三组处理时点围绕 T/2 对称散开，spacing 控制交错程度。"""
    return (6 - spacing, 6, 6 + spacing)


def make_cohorts(times):
    return np.repeat(np.array([0] + list(times)), SHARES)


def treatment_matrix(g, times):
    tt = np.arange(T)[None, :]
    gg = g[:, None]
    return ((gg > 0) & (tt >= gg)).astype(float)


def demean2(a):
    """双向去均值：个体均值 + 时间均值 - 总均值。"""
    return a - a.mean(axis=1, keepdims=True) - a.mean(axis=0, keepdims=True) + a.mean()


def twfe_group_weights(g, times):
    """TWFE 静态估计对每组真实效应的线性权重 lambda_g。

    y_it = alpha_i + gamma_t + tau_{G_i} D_it + eps 时
    E[beta_hat] = sum_g lambda_g tau_g，
    lambda_g = sum_{i in g,t} Dtilde_it D_it / sum Dtilde^2，且 sum_g lambda_g = 1。
    lambda_g < 0 就是负权重：该组的效应被反向计入。
    """
    d = treatment_matrix(g, times)
    dt = demean2(d)
    den = float(np.sum(dt * dt))
    lam = []
    for gc in times:
        mask = g == gc
        lam.append(float(np.sum(dt[mask] * d[mask]) / den))
    return lam, float(np.sum(lam))


def simulate_y(g, tau_values, times, rng, alpha=None, eps=None):
    tt = np.arange(T)
    if alpha is None:
        alpha = rng.normal(0.0, 0.3, N)
    if eps is None:
        eps = rng.normal(0.0, SIGMA, (N, T))
    gamma = 0.04 * tt + 0.05 * np.sin(tt / 2.0)
    y = alpha[:, None] + gamma[None, :] + eps
    for gc, tau in zip(times, tau_values):
        y[g == gc, gc:] += tau
    return y


def twfe_static(y, g, times):
    d = treatment_matrix(g, times)
    dt = demean2(d)
    yt = demean2(y)
    beta = float(np.sum(dt * yt) / np.sum(dt * dt))
    resid = yt - beta * dt
    dof = max(d.size - N - T - 1, 1)
    s2 = float(np.sum(resid ** 2) / dof)
    se = float(np.sqrt(s2 / np.sum(dt * dt)))
    return beta, se


def event_design(g, times, klo=-3, khi=3):
    """事件研究虚拟变量（省略 k=-1 基准期），极端期并入端点箱。"""
    cols = [k for k in range(klo, khi + 1) if k != -1]
    x = np.zeros((N, T, len(cols)))
    for i, gi in enumerate(g):
        if gi == 0:
            continue
        for t in range(T):
            k = t - int(gi)
            k = max(klo, min(khi, k))
            if k == -1:
                continue
            x[i, t, cols.index(k)] = 1.0
    return x, cols


def twfe_event(y, g, times):
    x, cols = event_design(g, times)
    xd = demean2(x)
    yd = demean2(y)
    beta = np.linalg.lstsq(xd.reshape(-1, xd.shape[2]), yd.ravel(), rcond=None)[0]
    fitted = xd.reshape(-1, len(cols)) @ beta
    resid = yd.ravel() - fitted
    dof = max(yd.size - len(cols) - N - T, 1)
    s2 = float(np.sum(resid ** 2) / dof)
    xtx_inv = np.linalg.inv(xd.reshape(-1, len(cols)).T @ xd.reshape(-1, len(cols)))
    se = np.sqrt(np.diag(xtx_inv) * s2)
    return dict(zip(cols, beta)), dict(zip(cols, se))


def cs_cells(y, g, times):
    """Callaway-Sant'Anna 组-期 ATT：用 never-treated 做对照，基线为 g-1 期。
    同时返回单位级影响函数，供解析标准误使用。
    """
    out = {}
    never = g == 0
    for gc in times:
        treated = g == gc
        for t in range(gc, T):
            dtr = y[treated, t] - y[treated, gc - 1]
            dco = y[never, t] - y[never, gc - 1]
            att = float(dtr.mean() - dco.mean())
            inf = np.zeros(N)
            # 单位级影响函数须按 N/n_g 缩放，否则标准误会系统性偏小
            inf[treated] = N / int(treated.sum()) * (dtr - dtr.mean())
            inf[never] = -N / int(never.sum()) * (dco - dco.mean())
            out[(gc, t)] = (att, inf)
    return out


def cs_aggregate(cells, key_filter=None):
    """按组均衡聚合：每个采纳组先对自身组-期单元取均值，再在组间等权平均。
    直接把全部 (g,t) 单元等权会让早采纳组（存续期长）被过度计权。"""
    keys = [k for k in cells if key_filter is None or key_filter(k)]
    by_group = {}
    for k in keys:
        by_group.setdefault(k[0], []).append(k)
    parts = []
    for gkeys in by_group.values():
        w = 1.0 / len(gkeys)
        att = float(np.sum([cells[k][0] * w for k in gkeys]))
        inf = np.sum([cells[k][1] * w for k in gkeys], axis=0)
        parts.append((att, inf))
    att = float(np.mean([p[0] for p in parts]))
    inf = np.mean([p[1] for p in parts], axis=0)
    se = float(np.std(inf, ddof=1) / np.sqrt(N))
    return att, se, len(keys)


def event_group_weights(g, times, klo=-3, khi=3):
    """事件研究系数对每个采纳组效应的线性权重：把 y 设成 1[t>=g] 后直接跑 TWFE 事件回归。
    负权重即某些组的真实效应被反向计入某个 k 的系数。"""
    weights = {}
    for gc in times:
        y = np.zeros((N, T))
        y[g == gc, gc:] = 1.0
        b, _ = twfe_event(y, g, times)
        weights[gc] = {k: float(v) for k, v in b.items()}
    return weights


def run_mc(scenarios, times, reps=400):
    """共同随机数：三种效应设定复用同一批个体固定效应与噪声。"""
    rng = np.random.default_rng(SEED)
    g = make_cohorts(times)
    truth_att = {}
    for name, taus in scenarios.items():
        truth_att[name] = float(np.mean(taus))  # 等组规模：按组等权 = 按单位等权
    res = {name: {"twfe": [], "twfe_se": [], "cs": [], "cs_se": []} for name in scenarios}
    for _ in range(reps):
        alpha = rng.normal(0.0, 0.3, N)
        eps = rng.normal(0.0, SIGMA, (N, T))
        for name, taus in scenarios.items():
            y = simulate_y(g, taus, times, rng, alpha=alpha, eps=eps)
            b, sb = twfe_static(y, g, times)
            c = cs_cells(y, g, times)
            a, sa, _ = cs_aggregate(c)
            res[name]["twfe"].append(b)
            res[name]["twfe_se"].append(sb)
            res[name]["cs"].append(a)
            res[name]["cs_se"].append(sa)
    summary = {}
    for name in scenarios:
        truth = truth_att[name]
        row = {"true_att": truth}
        for method in ("twfe", "cs"):
            vals = np.array(res[name][method])
            ses = np.array(res[name][method + "_se"])
            row[method] = {
                "mean": float(vals.mean()),
                "bias": float(vals.mean() - truth),
                "sd": float(vals.std(ddof=1)),
                "coverage": float(np.mean(np.abs(vals - truth) <= 1.96 * ses)),
                "mean_se": float(ses.mean()),
            }
        summary[name] = row
    return summary


def run_event(times, reps=400):
    """异质效应下的事件研究系数：TWFE 全样本 vs CS never-treated 对照。"""
    rng = np.random.default_rng(SEED + 1)
    g = make_cohorts(times)
    taus = SCENARIOS["increasing"]
    wg = event_group_weights(g, times)
    acc_t = {k: [] for k in range(-3, 4) if k != -1}
    acc_c = {k: [] for k in range(-3, 4) if k != -1}
    rej_t = {k: 0 for k in (-3, -2)}
    for _ in range(reps):
        y = simulate_y(g, taus, times, rng)
        bt, st = twfe_event(y, g, times)
        cells = cs_cells(y, g, times)
        for k in acc_t:
            acc_t[k].append(bt[k])
            if k in rej_t:
                rej_t[k] += int(abs(bt[k]) > 1.96 * st[k])
            if k >= 0:
                a, _, _ = cs_aggregate(cells, lambda key, k=k: key[1] - key[0] == k)
            else:
                # 事件前系数：用 g-1 作基线、t<g-1 的组期差分（同样的 never 对照逻辑）
                a = []
                never = g == 0
                for gc in times:
                    t = gc + k
                    if t < 1:
                        continue
                    tr = y[g == gc, t] - y[g == gc, gc - 1]
                    co = y[never, t] - y[never, gc - 1]
                    a.append(float(tr.mean() - co.mean()))
                a = float(np.mean(a)) if a else 0.0
            acc_c[k].append(a)
    out = {}
    for k in acc_t:
        pred = float(np.sum([wg[gc][k] * tau for gc, tau in zip(times, taus)]))
        mc_mean = float(np.mean(acc_t[k]))
        out[str(k)] = {
            "twfe": mc_mean,
            "cs": float(np.mean(acc_c[k])),
            "predicted_from_weights": pred,
            "weight_identity_residual": float(abs(mc_mean - pred)),
            "twfe_reject": float(rej_t[k] / reps) if k in rej_t else None,
        }
    return out, {str(gc): {str(k): v[k] for k in v} for gc, v in wg.items()}


def run_spacing_scan(reps=300):
    """交错程度 d 增大时，负权重与 TWFE 偏误如何变化。"""
    out = []
    rng = np.random.default_rng(SEED + 2)
    for d in (1, 2, 3, 4):
        times = cohorts_for(d)
        g = make_cohorts(times)
        lam, total = twfe_group_weights(g, times)
        pred = float(np.sum(np.array(lam) * np.array(SCENARIOS["increasing"])))
        truth = float(np.mean([0.5, 1.0, 2.0]))
        wg = event_group_weights(g, times)
        pred_lead = float(np.sum([wg[gc][-2] * tau for gc, tau in zip(times, SCENARIOS["increasing"])]))
        bs, cs, leads = [], [], []
        for _ in range(reps):
            alpha = rng.normal(0.0, 0.3, N)
            eps = rng.normal(0.0, SIGMA, (N, T))
            y = simulate_y(g, SCENARIOS["increasing"], times, rng, alpha=alpha, eps=eps)
            b, _ = twfe_static(y, g, times)
            a, _, _ = cs_aggregate(cs_cells(y, g, times))
            eb, _ = twfe_event(y, g, times)
            bs.append(b)
            cs.append(a)
            leads.append(eb[-2])
        out.append({
            "spacing": d,
            "times": list(times),
            "lambda": lam,
            "lambda_sum": total,
            "lambda_min": float(min(lam)),
            "predicted_twfe": pred,
            "twfe_bias": float(np.mean(bs) - truth),
            "cs_bias": float(np.mean(cs) - truth),
            "weight_on_late_at_lead2": wg[times[-1]][-2],
            "predicted_lead2": pred_lead,
            "twfe_lead2": float(np.mean(leads)),
        })
    return out


def main():
    times = cohorts_for(3)
    g = make_cohorts(times)
    lam, lam_sum = twfe_group_weights(g, times)

    # 权重恒等式数值校验：beta = sum(lambda_g * tau_g) 对一组固定噪声样本逐点成立
    rng = np.random.default_rng(SEED + 9)
    tau_values = SCENARIOS["increasing"]
    alpha = rng.normal(0.0, 0.3, N)
    eps = rng.normal(0.0, SIGMA, (N, T))
    y = simulate_y(g, tau_values, times, rng, alpha=alpha, eps=eps)
    beta_one, _ = twfe_static(y, g, times)
    # 把 tau 置零后的同一噪声样本给出纯噪声项，恒等式残差应为 0
    y0 = simulate_y(g, (0.0, 0.0, 0.0), times, rng, alpha=alpha, eps=eps)
    beta0, _ = twfe_static(y0, g, times)
    identity = {"beta_with_effect": beta_one,
                "predicted_from_lambda": float(np.sum(np.array(lam) * np.array(tau_values)) + beta0),
                "abs_residual": float(abs(beta_one - np.sum(np.array(lam) * np.array(tau_values)) - beta0))}

    mc = run_mc(SCENARIOS, times)
    event, event_weights = run_event(times)
    scan = run_spacing_scan()

    results = {
        "design": {"N": N, "T": T, "sigmas": SIGMA, "shares": SHARES,
                   "times": list(times), "seed": SEED},
        "group_weights": {"lambda": lam, "sum": lam_sum, "identity": identity},
        "monte_carlo": mc,
        "event_study": event,
        "event_group_weights": event_weights,
        "spacing_scan": scan,
    }

    # ---------- 图 1：处理采纳时间线 ----------
    fig, ax = plt.subplots(figsize=(9, 4.2))
    d = treatment_matrix(g, times)
    order = np.argsort(g, kind="stable")
    ax.imshow(d[order], aspect="auto", cmap="Blues", interpolation="nearest")
    boundaries = np.cumsum(SHARES[:-1])
    for b in boundaries:
        ax.axhline(b - 0.5, color="black", lw=0.8)
    ax.set_yticks([s + SHARES[i] / 2 for i, s in enumerate(np.cumsum([0] + SHARES[:-1]))])
    ax.set_yticklabels(["never"] + [f"g={x}" for x in times])
    ax.set_xlabel("calendar period t")
    ax.set_title("Staggered adoption: treatment matrix (80 units per cohort)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_adoption_timeline.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 2：事件研究系数对每组效应的权重（负权重在此出现） ----------
    fig, ax = plt.subplots(figsize=(9, 4.5))
    kshow = [-3, -2, 0, 3]
    wide = 0.2
    for j, gc in enumerate(times):
        vals = [event_weights[str(gc)][str(k)] for k in kshow]
        ax.bar(np.arange(len(kshow)) + (j - 1) * wide, vals, wide,
               label=f"g={gc}", color=["#2471a3", "#e67e22", "#7d3c98"][j])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(np.arange(len(kshow)))
    ax.set_xticklabels([f"k={k}" for k in kshow])
    ax.set_ylabel("weight on cohort effect")
    ax.set_title("Event-study weights: the late cohort enters leads with a negative sign")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_negative_weights.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 3：三种效应设定下的偏差 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    names = list(SCENARIOS)
    x = np.arange(len(names))
    w = 0.35
    for j, (method, label, color) in enumerate([("twfe", "TWFE", "#c0392b"),
                                                ("cs", "CS never-treated", "#1e8449")]):
        vals = [mc[n][method]["bias"] for n in names]
        errs = [1.96 * mc[n][method]["sd"] / np.sqrt(400) for n in names]
        ax.bar(x + (j - 0.5) * w, vals, w, label=label, color=color, yerr=errs, capsize=3)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Monte Carlo bias")
    ax.set_title("Bias by effect heterogeneity (400 replications, common random numbers)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_bias_scenarios.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 4：事件研究系数 ----------
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ks = sorted((int(k) for k in event), key=int)
    ax.plot(ks, [event[str(k)]["twfe"] for k in ks], "o-", color="#c0392b", label="TWFE")
    ax.plot(ks, [event[str(k)]["cs"] for k in ks], "s--", color="#1e8449", label="CS")
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(-0.5, color="grey", ls=":", lw=1)
    ax.set_xlabel("event time k (baseline k=-1 omitted)")
    ax.set_ylabel("average coefficient")
    ax.set_title("Event study under heterogeneous effects: TWFE leads are contaminated")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_event_study.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 5：交错程度扫描 ----------
    fig, ax1 = plt.subplots(figsize=(9, 4.6))
    ds = [r["spacing"] for r in scan]
    ax1.plot(ds, [r["twfe_lead2"] for r in scan], "o-", color="#c0392b", label="TWFE lead k=-2")
    ax1.plot(ds, [r["predicted_lead2"] for r in scan], "o--", color="#e67e22", label="predicted from weights")
    ax1.axhline(0, color="black", lw=0.8)
    ax1.set_xlabel("cohort spacing d")
    ax1.set_ylabel("average lead coefficient (true = 0)")
    ax2 = ax1.twinx()
    ax2.plot(ds, [r["weight_on_late_at_lead2"] for r in scan], "^--",
             color="#7d3c98", label="late cohort weight at k=-2")
    ax2.set_ylabel("late cohort weight")
    ax1.set_title("Lead contamination is real but NOT monotone in cohort spacing")
    ax1.legend(loc="upper left")
    ax2.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_spacing_scan.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(results, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
```

