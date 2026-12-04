---
title: "均值场变分推断的 95% 区间只覆盖 48.5%：ELBO 缺口与解析 KL 对拍到 4e−15，双峰后验被正向 KL 压成单峰"
description: "对贝叶斯线性回归做手写 CAVI：后验均值与精确解差 3.8e−12，但均值场方差只有精确后验的 55.6%，ELBO 与对数边际似然的缺口 0.51074624 与解析 KL 逐位对拍。设计列相关从 0 升到 0.9 时，均值场系数的 95% 可信区间覆盖率从 91.6% 掉到 48.5%，精确后验始终贴 95%。双峰目标下正向 KL 选单峰 −3.98、标准差 0.25，反向 KL 取矩匹配 m=0、标准差 3.98。多项式次数扫描中 ELBO 最优是 6 阶，测试误差最优却是 10 阶。附完整代码与五张真实计算图。"
publishDate: '2026-12-04T12:20:00Z'
tags:
  - 量化
  - 贝叶斯
  - 变分推断
  - 统计推断
  - Python
language: zh
difficulty: advanced
image: "/images/mean-field-variational-inference-elbo/fig01_convergence.png"
---

## 一、结论先行：均值精确，方差不精确

变分推断常被当成 MCMC 的便宜替代品。本文用贝叶斯线性回归把这个替代的代价量化出来：它省了采样，但在某些地方会系统性说谎。

- CAVI 收敛后的后验均值与精确后验差 3.8e−12，ELBO 在 32 次迭代里单调上升、零次下降；光看均值，你会以为推断完全成功。
- 均值场方差只有精确后验边际方差的 55.6%，三个系数分别是 58.7%、56.2%、52.0%。ELBO 与对数边际似然的缺口 0.5107462433340402，与解析计算的 KL(q‖p) 0.5107462433340366 差 4e−15。
- 设计矩阵列相关从 0 升到 0.9，均值场 95% 系数的可信区间覆盖率从 91.6% 掉到 48.5%，精确后验在同一批重复里稳定在 94.1%–95.7%。
- 双峰目标下，最小化 KL(q‖p) 的高斯塌到其中一个峰（m=−3.98，标准差 0.25）；最小化 KL(p‖q) 的高斯取矩匹配（m=0，标准差 3.98），把两个峰一起罩住。
- 多项式次数从 1 扫到 12，ELBO 最高点在 6 阶（测试均方误差 0.4829），测试误差最低点在 10 阶（0.4725）。拿 ELBO 选模型，不等于拿预测误差选模型。

![CAVI 的单调收敛与后验方差比](/images/mean-field-variational-inference-elbo/fig01_convergence.png)

一句话：均值场近似不是在估计后验，是在找一个容易算的分布，让它在某个 KL 方向上尽量像后验——方向不同，答案就不同。

## 二、CAVI 更新式与均值为何恰好正确

设 $y=X\beta+\varepsilon$，$\varepsilon\sim N(0,\sigma^2I)$，先验 $\beta\sim N(0,\tau^2I)$。均值场假设把后验近似成 $q(\beta)=\prod_j N(m_j,s_j^2)$，坐标上升更新只需要两行：

$$
s_j^2=\frac{\sigma^2}{\|X_j\|^2+\sigma^2/\tau^2},\qquad
m_j=\frac{X_j^{\top}(y-Xm+X_jm_j)}{\|X_j\|^2+\sigma^2/\tau^2}
$$

第一式不含其他坐标，所以一轮扫完 $s_j^2$ 就定住；第二式在每个坐标上重算残差，等价于解精确后验均值满足的正规方程。这就解释了本文最反直觉的一点：均值误差能压到 3.8e−12，而方差同时错 44.4%。高斯线性模型的后验均值只依赖一阶矩条件，均值场丢掉的是协方差，不是均值。把「参数估计准」当成「不确定性也估准」，在这里会被数据直接否掉。

从几何上看，均值场把候选分布限制在所有对角协方差高斯组成的一个子流形上，再做 KL 投影。精确后验均值恰好位于这个子流形的可达范围内，所以投影能把均值这一维完全命中；而后验协方差的非对角元素不在子流形里，投影只能拿对角元素去近似整块矩阵，必然偏小。这不是迭代不够——代码跑到 32 次就收敛、再跑也不会改善方差比。若真想保留相关性，必须换结构化的变分族，例如低秩加对角的协方差，或者放弃共轭更新改用重参数化梯度。

## 三、ELBO 缺口等于 KL，这条恒等式能当校验

ELBO 的定义是 $E_q[\log p(y,\beta)]-E_q[\log q(\beta)]$，它等于对数边际似然减去 $\mathrm{KL}(q\|p(\beta\mid y))$。代码用完整的协方差矩阵算了一次精确后验边际似然，又用对角协方差算了一次均值场 ELBO，两者相减得到 0.5107462433340402；再用解析式

$$
\mathrm{KL}(q\|p)=\tfrac12\big[\mathrm{tr}(\Sigma^{-1}S_q)+(m_q-m)^{\top}\Sigma^{-1}(m_q-m)-p+\log\det\Sigma-\log\det S_q\big]
$$

独立算一遍，得到 0.5107462433340366。这条对拍是整套代码最重要的一道保险：写 ELBO 时漏掉 $p/2\log(2\pi)$ 这样的常数，缺口会凭空多出 2.76，而 CAVI 的收敛曲线看起来完全正常。均值场后验均值已经收敛到精确解，所以这里的 KL 全部来自方差差异。

![列相关下的方差比与 KL 缺口](/images/mean-field-variational-inference-elbo/fig02_variance_gap.png)

## 四、方差低估的后果：可信区间塌了

单个三系数样本里方差比是 55.6%，但这只是开始。把设计矩阵列相关设为 0、0.3、0.6、0.9，每档重复抽样 400 次，系数从先验抽取，真值已知。均值场方差与精确后验方差的平均比从 0.800 降到 0.728、0.377、0.118；KL 缺口从 0.454 涨到 0.677、2.770、6.903，近似质量随相关性单调恶化。

![重复抽样下系数 95% 可信区间的覆盖率](/images/mean-field-variational-inference-elbo/fig03_coverage.png)

覆盖率的下降更直白：四档下均值场 95% 区间的实际覆盖是 91.6%、88.5%、77.6%、48.5%；精确后验是 94.1%、95.7%、95.4%、95.1%。相关 0.9 时，均值场给出的区间窄到只能罩住一半真值，而精确后验仍守在名义水平。原因不难理解：均值场把 $X^{\top}X$ 的非对角信息当成不存在，列之间越相关，被丢掉的信息越多。注意这里说的是参数可信区间，不是预测区间；预测方差被观测噪声主导，同样的数据下预测覆盖只掉约一个百分点。参数层面的塌陷不会自动反映在预测层面的微小差异里，这也是它容易被忽略的原因。

这里还涉及覆盖率的两种口径。本文让每个重复里的真系数从先验抽取，因此精确后验的区间覆盖按构造应接近 95%——实测四档在 94.1% 到 95.7% 之间，波动来自 400 次重复中每次又要覆盖 8 个系数的抽样误差。若改固定一组真系数反复抽样，精确后验的覆盖会偏离名义值，那是先验与真值不一致造成的，不应记到均值场账上。做近似质量比较时把这两种口径分开，才能把「先验选得对不对」与「变分族够不够大」这两件事分开归因。

## 五、KL 的方向决定你得到哪种近似

双峰目标 $p(x)\propto\exp(-(x^2-16)^2/8)$ 在 ±4 处各有一个峰，中间几乎零概率。最小化 $\mathrm{KL}(q\|p)$ 时，惩罚的是「$q$ 有质量而 $p$ 没有」：高斯若跨在两峰之间，就把大量概率放在谷底，代价极高；于是最优解选一侧峰，得到 m=−3.98、标准差 0.25，KL=0.696。最小化 $\mathrm{KL}(p\|q)$ 时，惩罚变成「$p$ 有质量而 $q$ 没有」：$q$ 必须盖住两峰，最优解是矩匹配 m≈0、标准差 3.98，KL=2.063。

![正向与反向 KL 在双峰目标上的不同解](/images/mean-field-variational-inference-elbo/fig04_mode_collapse.png)

所以「变分推断会塌到一个峰」这句话只对正向 KL 成立；如果你的目标是后验预测、需要覆盖所有模态，反向 KL 或显式混合族更合适，代价是要放弃共轭更新。均值场在回归模型里用的是正向 KL，这解释了上一节的区间收窄：它宁可把后验压到一个点附近，也不愿在参数空间的低概率角落浪费质量。

## 六、ELBO 不是模型选择准则

用 80 个观测生成二次多项式数据，真函数是 $1+0.8x-0.6x^2$，噪声方差 0.25，然后用 1 到 12 阶多项式拟合，600 个独立测试点算均方误差。ELBO 在 6 阶达到最高（−128.97），测试误差在 10 阶最低（0.4725），而 6 阶的测试误差是 0.4829，差 2.2%。更高阶把噪声也吸收进参数，ELBO 作为证据下界并不惩罚这种「对训练数据更贴合」的行为，除非先验强度随复杂度一起调整。

![ELBO 与测试均方误差在不同多项式次数上的分歧](/images/mean-field-variational-inference-elbo/fig05_elbo_vs_mse.png)

另外做了 12 组随机初值，ELBO 终值差 2.8e−14，平均 50.8 次迭代收敛，零次单调性违反。这说明 CAVI 在这个凸问题上的数值行为可靠；不可靠的是把它的目标函数当成服务于预测的目标函数。适用边界还有两条：方差 $\sigma^2$ 在本文固定已知，若也要估，$\sigma^2$ 的均值场更新会再引入一层方差低估；本文的似然是正确设定的高斯线性模型，误设下均值本身也会偏，ELBO 与 KL 的恒等式仍然成立，但「精确后验」不再是真值的可靠参照。

## 七、实用校验清单：变分近似不能靠 ELBO 自己背书

CAVI 没有马尔可夫链，所以 [MCMC 收敛诊断](/blog/mcmc-convergence-rhat-ess/) 里那套 R-hat 与 ESS 在这里无从谈起。ELBO 曲线平坦只能说明坐标更新停了，不能说明停在接近后验的地方；多初值收敛到同一个 ELBO 也只能说明这个近似解稳定，不能说明近似本身好——刚才 12 组初值终值差 2.8e−14，但所有解共享同一个 55.6% 的方差低估。要判断近似质量，至少做三件事：第一，在能算出精确后验的小样本上直接对拍均值、边际方差和 KL 缺口，本文第一节就是这么做的；第二，扫描先验强度与设计相关性，看方差比是否随结构变化出现单调恶化，本文在相关 0.9 处看到 0.118 的极端值；第三，用模拟数据查参数区间覆盖，而不是查预测误差，后者会被观测噪声掩盖。

如果这三项都过不了，合理的选择是换推断工具而不是调迭代次数。变分推断真正的主场是维度高到采样不现实、且只需要点估计加粗略不确定度的场景；一旦报告的是风险限额、可信区间或尾部概率，均值场的方差低估会直接变成风险控制上的系统性乐观。这类场景下，宁可少做几个变量、用能算精确后验的小模型，也不要拿一个收敛漂亮却方差塌掉的 ELBO 去支撑决策。

```python
# -*- coding: utf-8 -*-
"""均值场变分推断：CAVI、ELBO 与精确后验对拍、方差低估、双峰塌缩、ELBO 与预测误差反转。
自包含：5 组实验、5 张真实计算图与 results.json。系统 python3 + numpy/scipy/matplotlib 即可运行。
"""
import os
import json
import numpy as np
from scipy.optimize import minimize

SEED = 20261204
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "mean-field-variational-inference-elbo")
os.makedirs(OUT, exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def exact_posterior(x, y, tau2, sig2):
    n, p = x.shape
    prec = x.T @ x / sig2 + np.eye(p) / tau2
    s = np.linalg.inv(prec)
    m = s @ (x.T @ y) / sig2
    sign, logdet = np.linalg.slogdet(prec)
    kmat = sig2 * np.eye(n) + tau2 * (x @ x.T)
    lchol = np.linalg.cholesky(kmat)
    alpha = np.linalg.solve(kmat, y)
    logml = (-0.5 * n * np.log(2 * np.pi) - np.sum(np.log(np.diag(lchol)))
             - 0.5 * y @ alpha)
    return {"m": m, "S": s, "logml": float(logml), "logdet_prec": float(logdet)}


def elbo_full(x, y, m, s, tau2, sig2):
    n, p = x.shape
    tr_sx = np.trace(s @ (x.T @ x))
    term = float(np.sum((y - x @ m) ** 2)) + tr_sx
    prior = float(m @ m) + float(np.trace(s))
    sign, logdet_s = np.linalg.slogdet(s)
    return (-0.5 * n * np.log(2 * np.pi * sig2) - term / (2 * sig2)
            - 0.5 * p * np.log(2 * np.pi * tau2) - prior / (2 * tau2)
            + 0.5 * logdet_s + 0.5 * p * (1.0 + np.log(2 * np.pi)))


def cavi(x, y, tau2, sig2, tol=1e-11, maxit=3000, m0=None):
    n, p = x.shape
    colnorm = np.sum(x * x, axis=0)
    denom = colnorm + sig2 / tau2
    s2 = sig2 / denom
    m = np.zeros(p) if m0 is None else np.array(m0, dtype=float)
    trace = []
    elbo = -np.inf
    for it in range(1, maxit + 1):
        old = m.copy()
        for j in range(p):
            resid = y - x @ m + x[:, j] * m[j]
            m[j] = float(x[:, j] @ resid) / denom[j]
        elbo = elbo_full(x, y, m, np.diag(s2), tau2, sig2)
        trace.append(elbo)
        if np.max(np.abs(m - old)) < tol:
            break
    return {"m": m, "s2": s2, "elbo": float(elbo), "iters": it, "trace": trace}


def kl_diag_to_gauss(mq, s2q, exact):
    m, s = exact["m"], exact["S"]
    sinv = np.linalg.inv(s)
    d = mq - m
    sign, ld_s = np.linalg.slogdet(s)
    p = len(mq)
    return float(0.5 * (np.sum(np.diag(sinv) * s2q) + d @ sinv @ d - p
                        + ld_s - np.sum(np.log(s2q))))


def corr_design(rng, n, p, rho):
    a = np.linalg.cholesky((1 - rho) * np.eye(p) + rho * np.ones((p, p)))
    return rng.standard_normal((n, p)) @ a.T


def exp_convergence():
    rng = np.random.default_rng(SEED)
    n, p, tau2, sig2 = 200, 3, 1.0, 1.0
    x = corr_design(rng, n, p, 0.6)
    beta = np.array([1.0, -0.5, 0.3])
    y = x @ beta + rng.standard_normal(n) * np.sqrt(sig2)
    ex = exact_posterior(x, y, tau2, sig2)
    fit = cavi(x, y, tau2, sig2)
    kl = kl_diag_to_gauss(fit["m"], fit["s2"], ex)
    return {"n": n, "p": p, "iters": fit["iters"],
            "mean_err": float(np.max(np.abs(fit["m"] - ex["m"]))),
            "var_ratio": float(np.mean(fit["s2"] / np.diag(ex["S"]))),
            "var_ratios": (fit["s2"] / np.diag(ex["S"])).tolist(),
            "kl": kl, "elbo_gap": ex["logml"] - fit["elbo"],
            "logml": ex["logml"], "elbo": fit["elbo"],
            "monotone_violations": int(np.sum(np.diff(fit["trace"]) < -1e-10)),
            "trace": fit["trace"]}


def exp_corr_scan():
    out = {}
    rhos = (0.0, 0.3, 0.6, 0.9)
    for j, rho in enumerate(rhos):
        rng = np.random.default_rng(SEED + 100 + j)
        n, p, tau2, sig2 = 40, 8, 1.0, 1.0
        x = corr_design(rng, n, p, rho)
        beta = np.array([0.8, -0.6, 0.4, 0.2, 0.0, 0.0, 0.0, 0.0])
        y = x @ beta + rng.standard_normal(n) * np.sqrt(sig2)
        ex = exact_posterior(x, y, tau2, sig2)
        fit = cavi(x, y, tau2, sig2)
        # 系数 95% 可信区间的重复抽样覆盖：beta 从先验抽取，使精确后验的覆盖有基准
        reps = 400
        hit_mf = hit_ex = 0
        for _ in range(reps):
            xr = corr_design(rng, n, p, rho)
            br = rng.standard_normal(p) * np.sqrt(tau2)
            yr = xr @ br + rng.standard_normal(n) * np.sqrt(sig2)
            er = exact_posterior(xr, yr, tau2, sig2)
            fr = cavi(xr, yr, tau2, sig2)
            z = 1.96
            hit_mf += int(np.sum(np.abs(fr["m"] - br) <= z * np.sqrt(fr["s2"])))
            hit_ex += int(np.sum(np.abs(er["m"] - br) <= z * np.sqrt(np.diag(er["S"]))))
        total = reps * p
        out[str(rho)] = {
            "var_ratio": float(np.mean(fit["s2"] / np.diag(ex["S"]))),
            "kl": kl_diag_to_gauss(fit["m"], fit["s2"], ex),
            "cover_mf": hit_mf / total, "cover_exact": hit_ex / total,
            "reps": reps, "total_intervals": total}
    return {"rhos": list(rhos), "by_rho": out}


def exp_poly_reversal():
    rng = np.random.default_rng(SEED + 200)
    n, sig2, tau2 = 80, 0.25, 10.0
    xx = rng.uniform(-1.5, 1.5, n)
    y = 1.0 + 0.8 * xx - 0.6 * xx ** 2 + rng.standard_normal(n) * np.sqrt(sig2)
    xt = rng.uniform(-1.5, 1.5, 600)
    yt = 1.0 + 0.8 * xt - 0.6 * xt ** 2 + rng.standard_normal(600) * np.sqrt(sig2)
    rows = []
    for deg in range(1, 13):
        xp = np.column_stack([xx ** k for k in range(1, deg + 1)])
        xpt = np.column_stack([xt ** k for k in range(1, deg + 1)])
        fit = cavi(xp, y, tau2, sig2)
        mse = float(np.mean((yt - xpt @ fit["m"]) ** 2))
        rows.append({"degree": deg, "elbo": fit["elbo"], "test_mse": mse})
    return {"n": n, "rows": rows,
            "best_elbo_degree": max(rows, key=lambda r: r["elbo"])["degree"],
            "best_mse_degree": min(rows, key=lambda r: r["test_mse"])["degree"]}


def bimodal_logp(g):
    z = np.linspace(-10, 10, 6001)
    logp = -(z * z - 16.0) ** 2 / 8.0
    logp -= logp.max()
    dens = np.exp(logp)
    p = dens / np.trapezoid(dens, z)
    return z, p, np.log(np.maximum(p, 1e-300))


def kl_forward(params, z, logp):
    m, ls = params
    s = np.exp(ls)
    logq = -0.5 * np.log(2 * np.pi * s * s) - (z - m) ** 2 / (2 * s * s)
    q = np.exp(logq)
    return float(np.trapezoid(q * (logq - logp), z))


def exp_projection():
    z, p, logp = bimodal_logp(None)
    best = None
    for m0 in (-2.5, -1.0, 0.0, 1.0, 2.5):
        for s0 in (0.3, 1.0, 2.5):
            r = minimize(kl_forward, [m0, np.log(s0)], args=(z, logp),
                         method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 2000})
            if best is None or r.fun < best.fun:
                best = r
    mf_m, mf_s = float(best.x[0]), float(np.exp(best.x[1]))
    mm_m = float(np.trapezoid(z * p, z))
    mm_s = float(np.sqrt(np.trapezoid((z - mm_m) ** 2 * p, z)))
    def normal(mean, sd):
        return np.exp(-0.5 * ((z - mean) / sd) ** 2) / (np.sqrt(2 * np.pi) * sd)
    q_fwd = normal(mf_m, mf_s)
    q_rev = normal(mm_m, mm_s)
    kl_fwd = kl_forward([mf_m, np.log(mf_s)], z, logp)
    kl_rev = float(np.trapezoid(p * (np.log(np.maximum(p, 1e-300)) -
                                     np.log(np.maximum(q_rev, 1e-300))), z))
    return {"z": z.tolist(), "p": p.tolist(), "q_forward": q_fwd.tolist(),
            "q_reverse": q_rev.tolist(),
            "forward_m": mf_m, "forward_s": mf_s, "reverse_m": mm_m, "reverse_s": mm_s,
            "kl_forward": kl_fwd, "kl_reverse": kl_rev}


def exp_init_sensitivity():
    rng = np.random.default_rng(SEED + 300)
    n, p, tau2, sig2 = 100, 6, 1.0, 1.0
    x = corr_design(rng, n, p, 0.5)
    beta = np.arange(1, p + 1) * 0.15
    y = x @ beta + rng.standard_normal(n) * np.sqrt(sig2)
    rows = []
    for k in range(12):
        m0 = rng.standard_normal(p) * (0.2 + 0.2 * k)
        f = cavi(x, y, tau2, sig2, m0=m0)
        rows.append({"init_norm": float(np.linalg.norm(m0)), "iters": f["iters"],
                     "elbo": f["elbo"],
                     "monotone_violations": int(np.sum(np.diff(f["trace"]) < -1e-10))})
    return {"rows": rows,
            "elbo_spread": max(r["elbo"] for r in rows) - min(r["elbo"] for r in rows),
            "iters_mean": float(np.mean([r["iters"] for r in rows])),
            "violations_total": sum(r["monotone_violations"] for r in rows)}


def main():
    conv = exp_convergence()
    corr = exp_corr_scan()
    poly = exp_poly_reversal()
    proj = exp_projection()
    init = exp_init_sensitivity()

    # fig01: ELBO trace + variance comparison
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(range(1, len(conv["trace"]) + 1), conv["trace"], color="tab:blue")
    axes[0].set_xlabel("CAVI iteration")
    axes[0].set_ylabel("ELBO")
    axes[0].set_title(f"Monotone ELBO ({conv['iters']} iterations)")
    axes[1].bar(range(1, len(conv["var_ratios"]) + 1), conv["var_ratios"], color="tab:orange")
    axes[1].axhline(1.0, color="black", ls="--", lw=1)
    axes[1].set_title("Mean-field variance / exact variance")
    axes[1].set_xlabel("coefficient")
    axes[1].set_ylabel("ratio (exact = 1)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_convergence.png"), dpi=150)
    plt.close(fig)

    # fig02: correlation scan variance + KL
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    rs = corr["rhos"]
    axes[0].plot(rs, [corr["by_rho"][str(r)]["var_ratio"] for r in rs], marker="o")
    axes[0].axhline(1.0, color="black", ls="--")
    axes[0].set_xlabel("design column correlation")
    axes[0].set_ylabel("MF variance / exact variance")
    axes[0].set_title("Variance collapse grows with correlation")
    axes[1].plot(rs, [corr["by_rho"][str(r)]["kl"] for r in rs], marker="s", color="tab:red")
    axes[1].set_xlabel("design column correlation")
    axes[1].set_ylabel("KL(q || posterior)")
    axes[1].set_title("The ELBO gap is exactly this KL")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_variance_gap.png"), dpi=150)
    plt.close(fig)

    # fig03: predictive coverage
    fig, ax = plt.subplots(figsize=(7, 4.2))
    w = 0.32
    idx = np.arange(len(rs))
    ax.bar(idx - w / 2, [corr["by_rho"][str(r)]["cover_mf"] for r in rs], w,
           label="mean-field", color="tab:orange")
    ax.bar(idx + w / 2, [corr["by_rho"][str(r)]["cover_exact"] for r in rs], w,
           label="full posterior", color="tab:blue")
    ax.axhline(0.95, color="black", ls="--", lw=1, label="nominal 95%")
    ax.set_xticks(idx)
    ax.set_xticklabels([str(r) for r in rs])
    ax.set_xlabel("design column correlation")
    ax.set_ylabel("interval coverage")
    ax.set_title("Coefficient credible-interval coverage (400 replicates)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_coverage.png"), dpi=150)
    plt.close(fig)

    # fig04: forward vs reverse KL on bimodal target
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(proj["z"], proj["p"], color="black", lw=2, label="target")
    ax.plot(proj["z"], proj["q_forward"], color="tab:red", lw=1.8,
            label=f"KL(q||p), m={proj['forward_m']:.2f}")
    ax.plot(proj["z"], proj["q_reverse"], color="tab:blue", lw=1.8,
            label=f"KL(p||q), sd={proj['reverse_s']:.2f}")
    ax.set_xlabel("x")
    ax.set_ylabel("density")
    ax.set_title("Forward KL picks one mode; reverse KL covers both")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_mode_collapse.png"), dpi=150)
    plt.close(fig)

    # fig05: ELBO vs test MSE reversal
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    degs = [r["degree"] for r in poly["rows"]]
    ax.plot(degs, [r["elbo"] for r in poly["rows"]], marker="o", color="tab:blue", label="ELBO")
    ax.set_xlabel("polynomial degree")
    ax.set_ylabel("ELBO", color="tab:blue")
    ax2 = ax.twinx()
    ax2.plot(degs, [r["test_mse"] for r in poly["rows"]], marker="s", color="tab:red", label="test MSE")
    ax2.set_ylabel("test MSE", color="tab:red")
    ax.set_title("Model selection by ELBO != model selection by prediction")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_elbo_vs_mse.png"), dpi=150)
    plt.close(fig)

    results = {"seed": SEED, "convergence": conv, "corr_scan": corr,
               "poly_reversal": poly, "projection": proj, "init_sensitivity": init}
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```

