---
title: "同步协方差把两只跟随腿当成独立资产：领先滞后藏在 Γ3 里，H=20 的真实风险被低估 69%"
description: "本站写过谁先动、领先几秒，也写过异步交易如何把高频相关压扁。这一篇往前走一步：领先滞后不只是信号，更是风险账本上的漏项。四资产受控实验里，两条跟随腿分别滞后共同因子 2 期和 5 期，同步协方差 Γ0 里它们的相关恰好为零，但 Γ3 里是 0.64，H=20 的每期相关仍有 0.425。只用 Γ0 做最小方差组合，自报每期方差 0.2974，真实却是 0.5021——低估 68.9%；把滞后交叉项按 Bartlett 权重补进去，真实风险降到 0.4586，接近 oracle 的 0.4552。但补账要付两笔钱：样本 T=200 时延迟协方差估计的 Γ3 RMSE 高达 0.1072，补账组合 300 条路径里只有 35.3% 跑赢同步口径，T≥2000 才 100% 胜出；资产每期更新概率 q=0.1 时 Γ3 只剩真值的 5.9%，还会凭空造出 0.0149 的伪同步相关。附五张真实计算图与自包含脚本。"
publishDate: '2026-12-12T12:10:00Z'
tags:
  - 量化
  - 交易
  - 市场微观结构
  - 协方差估计
  - 领先滞后
  - Python
language: zh
difficulty: advanced
image: "/images/lead-lag-correlation-asynchronous-trading/fig1_cov_matrices.png"
---

## 一、结论先行：漏掉的不是收益，是风险

本站此前两篇把「谁先动」讲透了：[高频领先滞后估计](/blog/lead-lag-highfreq-estimation/)用网格互相关与 HRY 估计器测出 θ=2 秒，「同期相关只有 0.066 而峰值 0.120」；[Hayashi-Yoshida 领先滞后估计](/blog/lead-lag-hayashi-yoshida/)则在异步 tick 上平移时间轴扫出峰值。[Epps 效应](/blog/epps-effect-highfreq/)进一步说明异步观测怎样把高频相关机械地压扁。这些文章都把领先滞后当成**信号**——抓到它就能预测跟随者。

这一篇问另一个问题：**如果信号没法交易，领先滞后还要不要进风险模型？** 答案是必须进。四资产实验（X 领先者、Y1/Y2 两条跟随腿、Z 独立资产，共同因子 iid，Y1 滞后 2 期、Y2 滞后 5 期）给出三行关键读数：

| 口径 | Γ0 里的 Y1-Y2 相关 | H=20 每期相关 | 权重 (X, Y1, Y2, Z) | 真实每期方差 |
|---|---|---|---|---|
| 同步 Γ0 | 0.0000 | 0.425（真实） | 0.238 / 0.232 / 0.232 / 0.297 | 0.5021 |
| 补满 Γ1–Γ19 | 0.0000 | 0.425（真实） | 0.165 / 0.176 / 0.203 / 0.455 | 0.4586 |
| oracle C20/H | 0.0000 | 0.425 | 0.165 / 0.176 / 0.203 / 0.455 | 0.4552 |

同步口径的自报方差是 0.2974，真实是 0.5021——**低估 68.9%**。它以为自己把风险分散到四条腿上，实际上 Y1 和 Y2 在 3 期后同时收到同一个因子的冲击，分散化是假的。

## 二、实验设计：让「同步无关、延迟共动」成为真值

设计故意让因子 f 为 iid 标准正态，Y1_t = ρ f_(t−2) + 噪声，Y2_t = ρ f_(t−5) + 噪声，ρ=0.8。于是同步协方差 Γ0[Y1,Y2] = ρ²·Cov(f_(t−2), f_(t−5)) = 0，而 Γ3[Y1,Y2] = ρ² = 0.64——**相关不消失，只是搬到了滞后 3 期的自协方差矩阵里**。

持有 H 期时，累积收益的协方差是把所有 Γ_s 按三角形权重加起来：

$$
\frac{C_H}{H}=\Gamma_0+\sum_{s=1}^{H-1}\Bigl(1-\frac{s}{H}\Bigr)(\Gamma_s+\Gamma_s^{\mathsf T}).
$$

所以 H=20 时 Y1-Y2 的每期相关是 0.85×0.64/1.28=0.425。五种估计口径：sync 只用 Γ0；lag2 只补到滞后 2 期（漏掉 Δθ=3 的那一格）；full 按上式补满 H−1 阶；oracle 用解析真值；eq 为等权。所有 GMV 权重都解 Cw=1、约束 1ᵀw=1，允许做空。

## 三、第一张图：两个口径看见的是两家公司

![](/images/lead-lag-correlation-asynchronous-trading/fig1_cov_matrices.png)

左热图里 Y1-Y2 格是 0.00，右热图里同一格是 0.42。样本估计也印证：4000 期样本上，同步相关估计 −0.0242（纯抽样噪声），补满滞后后是 0.4220，对上真值 0.425。权重从「四条腿平均撒」变成「把 45.5% 压到独立资产 Z 上」——这才是延迟共动被记账后的样子。

## 四、持有窗口一跨过滞后间距，缺口就显形

![](/images/lead-lag-correlation-asynchronous-trading/fig2_horizon_sweep.png)

H=1 时所有正确口径都该退回 Γ0：sync 与 full 的真实方差同为 0.2974，而 lag2 因为把滞后项错用在 1 期风险上，反而升到 0.3779。这是个重要提醒：**口径必须与持有期配套，补得越多不等于越对**。H=5 时 sync 0.3786、full 0.3649，差距还小；H=20 时 sync 0.5021 对 full 0.4586，缺口 9.5%；H=80 时 sync 0.5330 对 full 0.4798。等权组合始终是 0.30→0.57 的最差一档，说明这不是「随便分散一下」能绕过去的问题。

## 五、滞后间距决定漏掉的幅度

![](/images/lead-lag-correlation-asynchronous-trading/fig3_lag_gap.png)

把 Y2 的滞后从 3 期扫到 10 期（与 Y1 的间距 Δθ=1..8），H=20 的真实每期相关从 0.475 单调降到 0.300，同步口径的读数却一直钉在 0。同步 GMV 的真实风险相对 full GMV 的比值从 1.1138 降到 1.0794——**间距越大，漏项越轻，但永远不会归零**。更刺眼的是另一列：同步口径自己以为的风险只有真实值的 57.4%（Δθ=1 时 minvar_ratio 1.741），到 Δθ=8 仍有 64.3%。风控报告上那句「组合分散良好」，前提就是协方差矩阵没漏项。

## 六、异步观测：既抹掉真相，又造出虚假的同步相关

![](/images/lead-lag-correlation-asynchronous-trading/fig4_asynchrony.png)

真实 tick 不是每期都更新。给每个资产加上「每期以概率 q 更新、否则沿用上一成交价」的机制，再用 previous-tick 对齐：q=1 时 Γ3 估计 0.6368（真值 0.64），q=0.4 时只剩 0.1875（29.3%），q=0.1 时只有 0.0378（5.9%）。更糟的是同步格：q=0.1 时 Γ0[Y1,Y2] 的估计相关变成 0.0149，q=0.4 时 0.0328——**异步本身制造了虚假的同步相关，同时抹掉了真实的延迟相关**，两头都错。以 q=0.1 的估计矩阵建仓，H=20 的真实风险比 oracle 高 7.99%；q=1 时这个数字只有 0.02%。[Epps 效应](/blog/epps-effect-highfreq/)讲的是高频同步相关被压扁，这里补上另一半：连拿来做修正的滞后交叉项也被压扁了。

## 七、样本长度：补账能力的门槛

![](/images/lead-lag-correlation-asynchronous-trading/fig5_sample_length.png)

延迟协方差要靠长样本才能估准。300 条独立路径的 Γ3 估计 RMSE 从 T=200 的 0.1072 降到 T=2000 的 0.0320、T=4000 的 0.0241；偏差始终在 +0.0019 到 +0.0029 之间，问题全是方差。后果直接落在胜率上：T=200 时 full 只有 35.3% 的路径跑赢 sync（平均真实方差 0.5443 对 0.5068，补账反而更差）；T=500 升到 71.3%，T=1000 到 92.0%，T≥2000 达 100%（0.4596 对 0.5019）。**「该不该补滞后项」没有一刀切答案，取决于你有没有足够长的样本把 Γ3 估出来。**

## 八、落地清单

一条实操链：(1) 先对候选资产对扫互相关，确认 Δθ 与 θ 的量级——方法细节见[领先滞后估计](/blog/lead-lag-highfreq-estimation/)；(2) 估计 Γ_s 到 s ≥ max θ，用 Bartlett 权重组装风险矩阵，权重按自己的实际持有期 H 取；(3) 检查样本长度：Δθ 的滞后项估计 RMSE 要小于该项真值的量级，否则宁可退回同步口径；(4) 直接用原始 tick 时先处理异步观测，previous-tick 会把 Γ_Δθ 按 q² 量级稀释；(5) 别把滞后协方差当成 alpha 来源，它是风险账本——[Hayashi-Yoshida](/blog/lead-lag-hayashi-yoshida/)负责抓信号，本文负责记账。

边界也说清楚：本文 DGP 的因子是 iid，若因子本身有持续性，同步口径本来就会捕获部分共动，缺口会缩小；无做空约束、有交易成本、有涨跌停时，GMV 权重的绝对值会变，但「漏掉 Γ_Δθ 就低估 H 期风险」的方向不变。所有数字可由下方脚本逐项复跑。

实现上有三个容易被忽略的细节。第一，Γ_s 的样本估计必须按可用观测数归一化：本文用 mean_t(r_t r_(t+s)ᵀ) 而不是直接矩阵乘再除样本长度，否则高阶滞后项的端点损失会系统性压低交叉协方差，恰好抵消掉我们想补回来的那部分。第二，Bartlett 权重不能省：把 Γ_3 原样加进去等于假设它对 H 期风险贡献一整期，实际上 H=20 时它只覆盖 17 个重叠日，权重应为 1−3/20=0.85；权重写成常数会让风险矩阵不再对应任何真实持有期。第三，矩阵必须对称化后再求逆：Γ_s 本身不对称，只取 Γ_s+Γ_sᵀ 的一半才能保持协方差的对称正定性，否则解出的 GMV 权重会出现与风险无关的虚偏移。本文实验中同步矩阵是严格对角的，所以同步 GMV 的权重几乎就是方差倒数；一旦加入滞后交叉项，四只资产的权重结构立刻重排，Z 的权重从 0.297 抬到 0.455——这个变化不是为了追收益，而是记账之后独立资产终于被正确识别为唯一的分散化来源。

还有一个实操层面的取舍：如果只能用日频收盘数据，Γ_3 对应的就是三天后的共动，风险窗口 H 通常以月计，这时 Δθ 相对 H 很小，漏项占比有限；反过来若用分钟频做日内风险，H 与 Δθ 常在同一量级，同步口径几乎必然失准。所以这条修正的价值与数据频率成正比，与持有期成反比。

## 九、完整代码

```python
# -*- coding: utf-8 -*-
"""领先滞后如何污染协方差矩阵：同步相关看不见的延迟共动风险.

四资产 DGP：X 为领先者，Y1/Y2 分别滞后 X 的 2 期与 5 期因子，Z 独立。
共同因子 f 为 iid 标准正态，因此 Γ_0[Y1,Y2]=0（同步相关为零），
但 Γ_3[Y1,Y2]=ρ²（两条跟随腿在 3 期后同时到账）。

五种估计：
  sync  只用 Γ_0（等价于 H=1）；
  lag2  用 Γ_0 + s=1,2 的对称交叉项；
  full  用 Γ_0 + s=1..H-1 的 Bartlett 加权交叉项；
  oracle 用解析 C_H/H（已知 DGP 的基准）；
  eq    等权。

五个实验：协方差矩阵热图、H 扫描、θ2 扫描、异步观测概率 q 扫描、
样本长度 T 扫描。图与 results.json 写到 public/images/lead-lag-correlation-asynchronous-trading/。
"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "lead-lag-correlation-asynchronous-trading")
os.makedirs(OUT, exist_ok=True)

SEED = 20261212
RHO = 0.8
TH1, TH2 = 2, 5
SX, S1, S2 = 0.5, 0.8, 0.8
T_LONG = 200000
N_PATH = 300
BLUE, RED, GREEN, ORANGE, PURPLE, GRAY = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1", "#4a5568"


def gamma_true(th2=TH2, rho=RHO):
    """解析自协方差 Γ_s[i,j]=Cov(r_t^i, r_{t+s}^j)，s=0..max(th2, |th2-th1|)+2。"""
    S = th2 + 3
    g = np.zeros((S + 1, 4, 4))
    g[0] = np.diag([1.0 + SX**2, rho**2 + S1**2, rho**2 + S2**2, 1.0])
    g[TH1][0, 1] = rho
    g[th2][0, 2] = rho
    g[abs(th2 - TH1)][1, 2] = rho**2
    return g


def c_horizon(g, H):
    """累积 H 期收益的协方差除以 H，即每期口径的风险矩阵。"""
    C = g[0].astype(float).copy()
    for s in range(1, min(H, len(g))):
        w = 1.0 - s / H
        C += w * (g[s] + g[s].T)
    return C


def gmv(C):
    """无预期收益的最小方差权重，允许做空。"""
    ones = np.ones(C.shape[0])
    try:
        inv = np.linalg.solve(C, ones)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(C) @ ones
    d = ones @ inv
    if abs(d) < 1e-12:
        return np.full(4, 0.25)
    return inv / d


def simulate(T, seed, th1=TH1, th2=TH2, rho=RHO):
    """生成 (T,4) 收益矩阵：列顺序 X, Y1, Y2, Z。"""
    rng = np.random.default_rng(seed)
    f = rng.standard_normal(T + max(th1, th2) + 1)
    u = rng.standard_normal((T + max(th1, th2) + 1, 4)) * np.array([SX, S1, S2, 1.0])
    X = f[max(th1, th2):] + u[max(th1, th2):, 0]
    Y1 = rho * f[max(th1, th2) - th1:-th1] + u[max(th1, th2):, 1]
    Y2 = rho * f[max(th1, th2) - th2:-th2] + u[max(th1, th2):, 2]
    Z = u[max(th1, th2):, 3]
    return np.column_stack([X, Y1, Y2, Z])[:T]


def gamma_hat(r, maxlag):
    """样本自协方差 Γ_s = mean_t r_t r_{t+s}^T。"""
    T = r.shape[0]
    out = np.zeros((maxlag + 1, 4, 4))
    for s in range(maxlag + 1):
        out[s] = r[:T - s].T @ r[s:] / (T - s)
    return out


def cov_estimators(r, H):
    """返回 sync / lag2 / full 三种样本估计矩阵。"""
    g = gamma_hat(r, max(H - 1, TH2))
    sync = g[0].copy()
    lag2 = g[0].copy()
    for s in (1, 2):
        lag2 += (1.0 - s / H) * (g[s] + g[s].T)
    full = c_horizon(g, H)
    return sync, lag2, full


def risk_of(C, w):
    return float(w @ C @ w)


def exp1():
    """同步矩阵把两条跟随腿当成独立资产，Bartlett 加权后延迟共动浮出水面。"""
    g = gamma_true()
    cs, cf = c_horizon(g, 1), c_horizon(g, 20)
    ws, wf = gmv(cs), gmv(cf)
    r = simulate(4000, SEED)
    es, _, ef = cov_estimators(r, 20)
    return {
        "g0_y1y2": float(g[0][1, 2]),
        "g3_y1y2": float(g[3][1, 2]),
        "sync_corr_y1y2": float(g[0][1, 2] / math.sqrt(g[0][1, 1] * g[0][2, 2])),
        "lagfull_corr_y1y2": float(cf[1, 2] / math.sqrt(cf[1, 1] * cf[2, 2])),
        "sync_weights": [round(float(x), 6) for x in ws],
        "lagfull_weights": [round(float(x), 6) for x in wf],
        "sync_predicted_var": risk_of(cs, ws),
        "lagfull_predicted_var": risk_of(cf, ws),
        "sync_oracle_var": risk_of(cf, ws),
        "lagfull_oracle_var": risk_of(cf, wf),
        "est_corr_y1y2": float(ef[1, 2] / math.sqrt(ef[1, 1] * ef[2, 2])),
        "est_corr_sync": float(es[1, 2] / math.sqrt(es[1, 1] * es[2, 2])),
    }


def exp2():
    """风险窗口 H 扫描：H 跨过 θ2−θ1 后同步口径开始系统性低估风险。"""
    g = gamma_true()
    Hs = [1, 2, 3, 4, 5, 8, 12, 20, 40, 80]
    out = {"H": Hs, "sync": [], "lag2": [], "full": [], "eq": [], "oracle": [], "understate": []}
    r = simulate(8000, SEED + 1)
    eqw = np.full(4, 0.25)
    for H in Hs:
        C = c_horizon(g, H)
        es, e2, ef = cov_estimators(r, H)
        ws, w2, wf = gmv(es), gmv(e2), gmv(ef)
        wo = gmv(C)
        vs, v2, vf, ve = risk_of(C, ws), risk_of(C, w2), risk_of(C, wf), risk_of(C, eqw)
        out["sync"].append(round(vs, 8))
        out["lag2"].append(round(v2, 8))
        out["full"].append(round(vf, 8))
        out["eq"].append(round(ve, 8))
        out["oracle"].append(round(risk_of(C, wo), 8))
        out["understate"].append(round(vs / vf - 1.0, 6) if vf > 0 else 0.0)
    return out


def exp3():
    """跟随腿间距 Δθ 扫描：Δθ 越小同步口径的风险缺口越大。"""
    out = {"dtheta": [], "true_corr": [], "sync_corr": [], "risk_ratio": [], "minvar_ratio": []}
    for th2 in (3, 4, 5, 6, 8, 10):
        g = gamma_true(th2=th2)
        C20 = c_horizon(g, 20)
        C1 = c_horizon(g, 1)
        ws = gmv(C1)
        wf = gmv(C20)
        vs, vf = risk_of(C20, ws), risk_of(C20, wf)
        out["dtheta"].append(int(th2 - TH1))
        out["true_corr"].append(round(C20[1, 2] / math.sqrt(C20[1, 1] * C20[2, 2]), 6))
        out["sync_corr"].append(round(C1[1, 2] / math.sqrt(C1[1, 1] * C1[2, 2]), 6))
        out["risk_ratio"].append(round(vs / vf, 6))
        out["minvar_ratio"].append(round(vs / risk_of(C1, ws), 6))
    return out


def exp4():
    """异步观测：资产以概率 q 才更新，previous-tick 稀释了延迟交叉协方差。"""
    out = {"q": [], "g3_est": [], "g3_ratio": [], "risk_gap": [], "sync_corr_est": []}
    T = 40000
    g = gamma_true()
    C20 = c_horizon(g, 20)
    C1 = c_horizon(g, 1)
    latent = simulate(T, SEED + 2)
    rng = np.random.default_rng(SEED + 3)
    for q in (0.1, 0.2, 0.4, 0.6, 1.0):
        obs = np.empty_like(latent)
        last = np.zeros(4)
        for t in range(T):
            upd = rng.random(4) < q
            last[upd] = latent[t, upd]
            obs[t] = last
        gh = gamma_hat(obs, 19)
        est = gh[0].copy()
        for s in range(1, 20):
            est += (1.0 - s / 20.0) * (gh[s] + gh[s].T)
        w = gmv(est)
        gap = risk_of(C20, w) / risk_of(C20, gmv(C20)) - 1.0
        out["q"].append(q)
        out["g3_est"].append(round(float(gh[3][1, 2]), 6))
        out["g3_ratio"].append(round(float(gh[3][1, 2] / g[3][1, 2]), 6))
        out["risk_gap"].append(round(float(gap), 6))
        out["sync_corr_est"].append(round(float(gh[0][1, 2] / math.sqrt(gh[0][1, 1] * gh[0][2, 2])), 6))
    return out


def exp5():
    """样本长度 T：估计 Γ_3 的噪声需要多久才不毁掉 GMV 的优势。"""
    out = {"T": [], "g3_bias": [], "g3_rmse": [], "sync_risk": [], "full_risk": [], "win_rate": []}
    g = gamma_true()
    C20 = c_horizon(g, 20)
    wins = {T: 0 for T in (200, 500, 1000, 2000, 4000)}
    for T in wins:
        errs, vs_list, vf_list = [], [], []
        for i in range(N_PATH):
            r = simulate(T, SEED + 10000 + 7919 * i)
            es, _, ef = cov_estimators(r, 20)
            ws, wf = gmv(es), gmv(ef)
            errs.append(float(gamma_hat(r, 3)[3][1, 2]) - float(g[3][1, 2]))
            v_s, v_f = risk_of(C20, ws), risk_of(C20, wf)
            vs_list.append(v_s)
            vf_list.append(v_f)
            wins[T] += int(v_f < v_s)
        out["T"].append(T)
        out["g3_bias"].append(round(float(np.mean(errs)), 6))
        out["g3_rmse"].append(round(float(np.sqrt(np.mean(np.square(errs)))), 6))
        out["sync_risk"].append(round(float(np.mean(vs_list)), 8))
        out["full_risk"].append(round(float(np.mean(vf_list)), 8))
        out["win_rate"].append(round(wins[T] / N_PATH, 6))
    return out


def fig1(res):
    g = gamma_true()
    cs, cf = c_horizon(g, 1), c_horizon(g, 20)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
    labels = ["X", "Y1", "Y2", "Z"]
    for a, M, ttl in zip(ax, (cs, cf), ("同步口径 Γ0：Y1-Y2 相关为 0", "H=20 每期口径：Y1-Y2 相关 0.42")):
        im = a.imshow(M, cmap="RdBu_r", vmin=-1.1, vmax=1.1)
        a.set_xticks(range(4)); a.set_xticklabels(labels)
        a.set_yticks(range(4)); a.set_yticklabels(labels)
        for i in range(4):
            for j in range(4):
                a.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9)
        a.set_title(ttl, fontsize=10)
        fig.colorbar(im, ax=a, shrink=0.8)
    fig.suptitle("同一组资产，两个口径：延迟共动只在 H 期风险里出现", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    p = os.path.join(OUT, "fig1_cov_matrices.png")
    fig.savefig(p); plt.close(fig); return p


def fig2(res):
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    Hs = res["H"]
    for k, col in (("sync", RED), ("lag2", ORANGE), ("full", GREEN), ("eq", GRAY), ("oracle", PURPLE)):
        ax.plot(Hs, [100 * v for v in res[k]], marker="o", ms=4, label=k, color=col, lw=1.8)
    ax.set_xscale("log"); ax.set_xticks(Hs); ax.set_xticklabels([str(h) for h in Hs], fontsize=8)
    ax.set_xlabel("持有窗口 H（期，对数轴）")
    ax.set_ylabel("真实每期方差 ×100")
    ax.set_title("同步 GMV 的风险缺口在 H>Δθ 后才显现", fontsize=11)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "fig2_horizon_sweep.png")
    fig.savefig(p); plt.close(fig); return p


def fig3(res):
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    x = res["dtheta"]
    ax.plot(x, res["true_corr"], marker="o", color=GREEN, label="H=20 真实每期相关")
    ax.plot(x, res["sync_corr"], marker="s", color=RED, label="同步口径相关")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xlabel("两条跟随腿的滞后间距 Δθ")
    ax.set_ylabel("Y1-Y2 相关系数")
    ax.set_title("同步相关对滞后间距完全失明", fontsize=11)
    ax.legend(fontsize=8.5); ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "fig3_lag_gap.png")
    fig.savefig(p); plt.close(fig); return p


def fig4(res):
    fig, ax1 = plt.subplots(figsize=(7.4, 4.3))
    x = res["q"]
    ax1.plot(x, res["g3_ratio"], marker="o", color=BLUE, label="Γ3 估计/真值")
    ax1.set_xlabel("资产每期更新概率 q")
    ax1.set_ylabel("Γ3 估计比例", color=BLUE)
    ax1.tick_params(axis="y", labelcolor=BLUE)
    ax2 = ax1.twinx()
    ax2.plot(x, res["risk_gap"], marker="s", color=RED, label="H=20 风险超出 oracle")
    ax2.set_ylabel("风险超出比例", color=RED)
    ax2.tick_params(axis="y", labelcolor=RED)
    ax1.set_title("异步观测把延迟交叉协方差按 q² 量级稀释", fontsize=11)
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "fig4_asynchrony.png")
    fig.savefig(p); plt.close(fig); return p


def fig5(res):
    fig, ax1 = plt.subplots(figsize=(7.4, 4.3))
    x = res["T"]
    ax1.plot(x, res["g3_rmse"], marker="o", color=BLUE, label="Γ3 估计 RMSE")
    ax1.set_xscale("log"); ax1.set_xticks(x); ax1.set_xticklabels([str(t) for t in x], fontsize=8)
    ax1.set_xlabel("样本长度 T（对数轴）")
    ax1.set_ylabel("Γ3 估计 RMSE", color=BLUE)
    ax1.tick_params(axis="y", labelcolor=BLUE)
    ax2 = ax1.twinx()
    ax2.plot(x, res["win_rate"], marker="s", color=GREEN, label="full 跑赢 sync 的比例")
    ax2.set_ylabel("跑赢比例", color=GREEN)
    ax2.tick_params(axis="y", labelcolor=GREEN)
    ax1.set_title("样本长度决定延迟协方差能否被可靠估计", fontsize=11)
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "fig5_sample_length.png")
    fig.savefig(p); plt.close(fig); return p


def main():
    res = {}
    for e in (exp1(), exp2(), exp3(), exp4(), exp5()):
        res.update(e)
    figs = [fig1(res), fig2(res), fig3(res), fig4(res), fig5(res)]
    print("figs:", *figs, sep="\n  ")
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```


## 参考文献

- Hayashi, T., & Yoshida, N. (2005). On covariance estimation of non-synchronously observed diffusion processes. *Biometrika*, 92(2), 359–379.
- Hoffmann, M., Rosenbaum, M., & Yoshida, N. (2013). Estimation of the lead-lag parameter from non-synchronous data. *Bernoulli*, 19(2), 471–508.
- Epps, T. W. (1979). Comovements in stock prices and in the stock market. *Journal of Financial Economics*, 7(1), 29–46.
- Zhang, L., Mykland, P. A., & Aït-Sahalia, Y. (2005). A tale of two time scales. *JASA*, 100(472), 1394–1411.
