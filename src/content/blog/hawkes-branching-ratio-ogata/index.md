---
title: "Hawkes 的 branching ratio 没那么好测：临界爆炸、Ogata  thinning 与 MLE 有限样本偏差的一次实测"
description: "指数核 Hawkes 的 branching ratio η 决定订单流到底是短暂簇发还是自我维持。用 Ogata thinning 精确模拟验证稳态强度 μ/(1-η) 与簇规模 1/(1-η) 的临界爆炸，再用条件似然 MLE 反估 η：短样本偏差可达 -0.047、标准差 0.16，样本放大三十倍才收敛到 -0.004；幂律真值被指数核误设时 η 被系统性低估 0.18。全部数字来自可复现模拟。"
publishDate: '2026-12-18T19:45:00Z'
tags:
  - 量化
  - 交易
  - 点过程
  - 统计推断
  - Python
language: zh
difficulty: advanced
---

## 一、问题：一个参数，决定订单流是"热闹一阵"还是"停不下来"

限价单簿上的成交不是均匀到达的。一笔大单会引来算法拆单、跟风单和撤单，形成一阵密集的簇发，然后慢慢平息。Hawkes 自激点过程正是为这种"事件点燃事件"的现象而生：强度 $\lambda(t)=\mu+\sum_{t_i<t}h(t-t_i)$，其中 $\mu$ 是基线强度，每次历史事件通过核函数 $h$ 抬高未来的到达强度。站点此前几篇《Hawkes 自激过程》系列已经讲清了用它给订单到达、成交簇发建模的基本框架。本文往前走一步，盯住里面最关键也最容易被误读的一个参数——branching ratio $\eta$。

取指数核 $h(t)=\alpha e^{-\beta t}$，则 $\eta=\int_0^\infty h=\alpha/\beta$ 的含义极其直白：**一个新事件平均直接催生的后代数**。它同时是整个系统的相变开关：$\eta<1$ 时过程平稳，$\eta\ge1$ 时自激形成永不熄灭的分支，强度会失控。$\eta$ 因此不只描述"簇有多密"，而是决定市场微观结构处在亚临界还是临界边缘。问题是，这个参数在真实数据里到底能不能测准？我用一套可复现的模拟把它拆成四个问题：稳态强度是否真按 $1/(1-\eta)$ 放大、簇规模如何临界爆炸、MLE 在有限样本下偏多少、以及核函数设错会不会把 $\eta$ 估歪。

## 二、Ogata thinning：先造出可信的数据

要检验估计方法，得先有真值已知的样本。指数核 Hawkes 可以用 Ogata thinning 精确模拟：维护一个上界 $\bar\lambda$，从强度为 $\bar\lambda$ 的齐次泊松过程里提案下一个事件时刻 $t_c$，再以概率 $\lambda(t_c)/\bar\lambda$ 接受它。指数核在两次事件之间单调衰减，所以取事件发生瞬间的强度作为段内上界是合法的；被拒绝就把上界下调到当前强度。这样生成的事件流严格服从给定的 Hawkes 分布，没有任何离散化近似。

![图1 Ogata 模拟的稳态强度贴合理论放大倍数](/images/hawkes-branching-ratio-ogata/fig1_intensity.png)

固定 $\mu=0.2,\ \beta=1$，把 $\eta$ 从 0 扫到 0.85，各模拟 40 次、每次时长 400，统计单位时间事件数。理论稳态强度是 $\mu/(1-\eta)$：$\eta=0$ 时应为 0.2（退化成普通泊松），$\eta=0.5$ 时为 0.4，$\eta=0.85$ 时为 1.333。模拟均值依次是 0.199、0.399、1.306，相对误差在 $-2\%$ 以内，越接近临界方差越大（$\eta=0.85$ 时 40 次重复的标准差升到 0.37）。这告诉两个事实：模拟实现是对的，而且 $\eta$ 越大、样本均值的波动越剧烈——后者正是后面 MLE 估计困难的先兆。

## 三、临界爆炸：簇规模按 1/(1-η) 发散

branching ratio 之所以叫"临界"，是因为它控制的簇规模在 $\eta\to1$ 时发散。单次冲击引发的完整簇（含始祖）的期望规模是 $1/(1-\eta)$：$\eta=0.5$ 时平均 2 个事件，$\eta=0.9$ 时平均 10 个。我用 Galton-Watson 分支过程直接模拟——每个个体独立产生服从 Poisson($\eta$) 的后代——画了 4000 次簇规模的分布。

![图2 η 趋近 1 时簇规模与大簇概率急升](/images/hawkes-branching-ratio-ogata/fig2_cluster.png)

理论值与模拟均值逐点吻合：$\eta=0.3$ 时 1.41 对 1.43，$\eta=0.5$ 时 1.98 对 2.00，$\eta=0.85$ 时 6.32 对 6.67，$\eta=0.92$ 时 12.32 对 12.50。真正触目惊心的是尾部概率：规模不小于 10 的簇，$\eta=0.5$ 时只占 1.3%，$\eta=0.92$ 时升到 20.9%；规模不小于 100 的巨型簇，从几乎为零升到 2.5%。这意味着当市场运行在 $\eta\approx0.9$ 附近时，虽然过程仍平稳，但一次普通冲击有五分之一的概率演变成十笔以上的连锁成交——这是"闪崩"类级联在微观模型里的雏形，也解释了为什么估计 $\eta$ 的精度不是学究问题。

## 四、MLE 的有限样本偏差：短样本能偏 8%，长样本才收敛

有了精确模拟的数据，就可以检验反过来的问题：给定一段事件流，用指数核的条件似然做 MLE，能把 $\eta$ 估得多准？似然函数是 $\ell=\sum_i\log\lambda(t_i)-\int_0^T\lambda(t)\,dt$，其中 $\lambda(t_i)=\mu+\sum_{j<i}\alpha e^{-\beta(t_i-t_j)}$，积分项有闭式 $\mu T+\sum_i\tfrac{\alpha}{\beta}(1-e^{-\beta(T-t_i)})$。为避免始祖处理的歧义，我用 $O(n)$ 递推逐点算强度（$\lambda_0=\mu$，之后 $\lambda_i=\mu+(\lambda_{i-1}-\mu+\alpha)e^{-\beta\Delta_i}$），并与 $O(n^2)$ 直接求和逐项核对过，两者一致到小数第六位。

![图3 MLE 的 η 估计偏差与标准差随样本时长收敛](/images/hawkes-branching-ratio-ogata/fig3_mle_bias.png)

真值固定 $\eta=0.6$，把样本时长 $T$ 从 100 拉到 3000，多次重复取均值。结果诚实而不完美：$T=100$（平均 60 个事件）时估计均值 0.556，偏差 $-0.044$，标准差高达 0.163——短样本不仅偏低，而且极不稳定；$T=300$ 时偏差 $-0.047$ 反而略扩大，标准差降到 0.096；直到 $T=1000$（449 个事件）才回到 0.613，偏差转正 0.013；$T=3000$（1521 个事件）时均值 0.596，偏差收敛到 $-0.004$，标准差压到 0.026。

这条轨迹有两个要点。第一，有限样本下 MLE 存在系统性 downward bias，短样本能偏 8%，这不是代码错误而是似然在小样本下的固有性质——把短样本估计的 $\eta$ 当成真值去做风控阈值，会低估级联风险。第二，$T=300$ 时偏差比 $T=100$ 更大，说明偏差与方差的收敛不是同步的，别指望"样本翻倍精度翻倍"。本站讨论 wild cluster bootstrap、共同随机数等主题时反复强调过：**估计量偏差和抽样波动是两回事，报告结论前要分开看。**

## 五、核误设：把幂律当指数拟合，η 被系统性低估

最后一个坑更隐蔽。真实市场的衰减核未必是指数——文献里常报告幂律（长记忆）衰减。如果真值是幂律核 $h(t)\propto(1+t)^{-p}$，你却图省事套指数核 MLE，会发生什么？我把真值核设为幂律、branching ratio 固定 0.5，用 Ogata thinning 生成数据，再强行用指数核拟合。

![图4 幂律真值被指数核误设时 η 被系统性低估](/images/hawkes-branching-ratio-ogata/fig4_misspec.png)

结果是系统性的低估，且低估幅度取决于幂律指数 $p$：$p=1.5$（衰减最慢、长记忆最强）时 $\hat\eta=0.319$，偏差 $-0.181$；$p=2.0$ 时 $\hat\eta=0.406$，偏差 $-0.094$；$p=3.0$（衰减快、接近指数）时 $\hat\eta=0.477$，偏差缩到 $-0.023$。规律很清楚：真核离指数越远，指数核拟合对自激程度的低估越严重。因为幂律的长尾被强行塞进指数核时，模型更倾向于把远处的强度抬高解释成基线 $\mu$ 而非自激 $\eta$。这给实践一条硬提醒：**在报告 branching ratio 之前，先检验核函数设定；用一个错的核估出来的 $\eta$，再精确也是错的。**

## 六、thinning 效率：η 越大反而接受率越高

补充一个算法层面的实测。Ogata thinning 的效率取决于上界有多紧。常见直觉是"$\eta$ 越大、强度跳得越高、上界越松、接受率越低"，但实测给出了相反的答案：接受率从 $\eta=0$ 的 1.00（此时就是泊松，每次提案都接受），到 $\eta=0.5$ 的 0.672，$\eta=0.92$ 时反而升到 0.835。

![图5 段内上界随 η 收紧，接受率不降反升](/images/hawkes-branching-ratio-ogata/fig5_efficiency.png)

原因在段内上界的取法：这里用的是"事件发生瞬间的强度"，$\eta$ 越大，事件后的强度峰值越高，但两次事件之间的衰减也越快，提案落在峰附近被接受的比例反而上升。这提醒我们，别凭直觉判断模拟算法效率，实测提案数与接受数才是硬证据。同时也说明，$\eta$ 接近 1 时真正的计算瓶颈不是 thinning 接受率，而是事件总量本身就是 $\mu T/(1-\eta)$ 量级地爆炸。

## 七、结论与边界

四个实验串起来，结论是：branching ratio 是一个理论上干净、实测上刁钻的参数。稳态强度与簇规模严格遵循 $1/(1-\eta)$ 的放大规律，临界附近的巨型簇概率急升让精确估计 $\eta$ 有实际风控意义；但 MLE 在短样本下偏低且波动大（60 个事件时偏差 $-0.044$、标准差 0.163），样本放大到 1521 个事件才收敛到偏差 $-0.004$；核函数一旦误设，$\eta$ 会被系统性低估最多 0.18。

边界必须写清：所有数字来自 $\mu=0.2,\ \beta=1$ 的指数核模拟与幂律对照，结论的量级依赖这些设定，但"短样本有偏、核误设有偏、临界放大"的机制是普适的。MLE 的多起点 Nelder-Mead 优化不保证每次都落在全局最优，文中用多起点取最小负对数似然来缓解。想更进一步，可以上贝叶斯后验给出 $\eta$ 的可信区间，而不是只报一个点估计——那样才能把"$\eta$ 究竟离 1 有多近"这个决定风险级别的问题回答得更诚实。

```python
# -*- coding: utf-8 -*-
"""Hawkes branching ratio 的临界现象、Ogata thinning 精确模拟与 MLE 有限样本偏差。

所有数字的唯一来源。运行会：1) 用 Ogata thinning 精确模拟指数核 Hawkes 事件流；
2) 展示稳态强度、簇规模随 eta 的临界行为；3) 对模拟数据做指数核 MLE，量化 eta 估计偏差；
4) 展示核误设（幂律真值被指数核拟合）如何污染 eta；5) 展示 thinning 接受率与效率。
5 张图画到 public/images/hawkes-branching-ratio-ogata/，统计写同目录 results.json。

理论锚点（指数核 h(t)=alpha*exp(-beta*t)，branching ratio eta=alpha/beta）：
  - 平稳条件 eta<1；稳态强度 E[lambda]=mu/(1-eta)
  - 单次冲击的期望后代总数 = eta/(1-eta)，含始祖的期望簇规模 = 1/(1-eta)
  - Ogata thinning：用逐段上界 lambda_bar 提案，接受概率 lambda(t)/lambda_bar
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "hawkes-branching-ratio-ogata"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261218
MU = 0.2          # 基线强度
BETA = 1.0        # 指数核衰减率
T_END = 400.0     # 单次模拟时长
N_REP = 40        # 重复次数（取均值降噪）


def simulate_ogata(mu, beta, eta, T, rng):
    """Ogata thinning 精确模拟指数核 Hawkes。返回事件时间数组。
    上界用每个事件后 lambda 的当前值（指数核单调衰减，故为段内上界）。"""
    alpha = eta * beta
    t = 0.0
    lam = mu                    # 当前强度（事件刚发生后）
    lam_bar = lam               # 当前段上界
    events = []
    while True:
        # 从指数(lam_bar)提案下一事件间隔
        w = rng.exponential(1.0 / lam_bar)
        t_cand = t + w
        if t_cand > T:
            break
        # 段内强度衰减到 t_cand（自上次事件以来）
        lam_cand = mu + (lam - mu) * np.exp(-beta * w)
        if rng.random() < lam_cand / lam_bar:
            # 接受：记录事件，强度跳升 alpha，更新上界
            events.append(t_cand)
            lam = lam_cand + alpha
            lam_bar = lam
            t = t_cand
        else:
            # 拒绝：推进时间，强度衰减，上界下调到当前强度
            t = t_cand
            lam = lam_cand
            lam_bar = lam
            # lam_bar 不能低于 mu
            lam_bar = max(lam_bar, mu)
    return np.array(events)


def exp1_intensity():
    """模拟稳态强度 vs 理论 mu/(1-eta)。"""
    out = {}
    for eta in (0.0, 0.3, 0.5, 0.7, 0.85):
        rng = np.random.default_rng(SEED + int(eta * 1000))
        rates = []
        for _ in range(N_REP):
            ev = simulate_ogata(MU, BETA, eta, T_END, rng)
            rates.append(len(ev) / T_END)
        rates = np.array(rates)
        theory = MU / (1.0 - eta)
        out[str(eta)] = dict(
            sim_mean=float(rates.mean()), sim_sd=float(rates.std(ddof=1)),
            theory=float(theory), rel_err=float((rates.mean() - theory) / theory),
        )
    return out


def exp2_cluster_explosion():
    """簇规模临界：模拟 progeny 分支过程，验证 E[簇规模]=1/(1-eta)，eta->1 爆炸。"""
    out = {}
    for eta in (0.3, 0.5, 0.7, 0.85, 0.92):
        rng = np.random.default_rng(SEED + 7000 + int(eta * 100))
        sizes = []
        for _ in range(4000):
            # Galton-Watson：每个个体后代数 ~ Poisson(eta)
            frontier = 1
            size = 0
            while frontier > 0:
                size += frontier
                frontier = rng.poisson(eta, size=frontier).sum()
                if size > 100000:
                    break
            sizes.append(size)
        sizes = np.array(sizes, dtype=float)
        theory = 1.0 / (1.0 - eta)
        out[str(eta)] = dict(
            sim_mean=float(sizes.mean()), theory=float(theory),
            p_ge_10=float((sizes >= 10).mean()),
            p_ge_100=float((sizes >= 100).mean()),
        )
    return out


def hawkes_loglike(params, ev, T, mu_fix=None):
    """指数核 Hawkes 条件对数似然的负值（用于最小化）。
    lam(t_i)=mu+sum_{j<i} alpha*exp(-beta*(t_i-t_j))；积分项 mu*T+sum alpha/beta*(1-exp(-beta*(T-t_i)))。
    params=(mu,alpha,beta)。"""
    if mu_fix is not None:
        mu = mu_fix
        alpha, beta = params
    else:
        mu, alpha, beta = params
    if mu <= 0 or alpha <= 0 or beta <= 0:
        return 1e12
    n = len(ev)
    if n == 0:
        return mu * T
    # 递推（正确）：lam_i = mu + (lam_{i-1}-mu)exp(-beta*dt)+alpha*S
    # 其中初始 lam(t_0)=mu（无历史事件），之后每时刻先衰减再加跳
    # 用 O(n^2) 直接累加避免递推始祖歧义
    # O(n) 正确递推：lam(t_0)=mu；lam(t_i)=mu+(lam(t_{i-1})-mu+alpha)*exp(-beta*dt) (i>=1)
    dt = np.diff(ev)
    lam = np.empty(n)
    lam[0] = mu
    for i in range(1, n):
        lam[i] = mu + (lam[i - 1] - mu + alpha) * np.exp(-beta * dt[i - 1])
    ll = np.log(np.maximum(lam, 1e-12)).sum()
    integral = mu * T + np.sum(alpha / beta * (1.0 - np.exp(-beta * (T - ev))))
    return -(ll - integral)


def fit_mle(ev, T, rng=None):
    from scipy.optimize import minimize
    best = None
    for mu0 in (0.1, 0.25):
        for eta0 in (0.3, 0.6, 0.85):
            x0 = np.array([mu0, eta0 * BETA, BETA])
            r = minimize(hawkes_loglike, x0, args=(ev, T), method="Nelder-Mead",
                         options=dict(maxiter=1500, xatol=1e-6, fatol=1e-6))
            if best is None or r.fun < best.fun:
                best = r
    mu_h, alpha_h, beta_h = best.x
    eta_h = alpha_h / beta_h
    return mu_h, alpha_h, beta_h, eta_h


def exp3_mle_bias():
    """MLE 估计 eta 的有限样本偏差：T 增大，偏差与方差下降。真 eta=0.6。"""
    eta_true = 0.6
    out = {}
    for T in (100.0, 300.0, 1000.0, 3000.0):
        rng = np.random.default_rng(SEED + 11000 + int(T))
        etahs = []
        reps = 12 if T <= 300 else 8
        for _ in range(reps):
            ev = simulate_ogata(MU, BETA, eta_true, T, rng)
            _mu, _a, _b, eh = fit_mle(ev, T, rng)
            etahs.append(eh)
        etahs = np.array(etahs)
        out[str(T)] = dict(
            eta_true=eta_true, mean=float(np.mean(etahs)),
            bias=float(np.mean(etahs) - eta_true),
            sd=float(np.std(etahs, ddof=1)) if len(etahs) > 1 else 0.0,
            n_events_avg=float(len(ev)), reps=reps,
        )
    return out


def simulate_power_kernel(mu, eta, T, rng, power=1.5, scale=1.0):
    """真值设为幂律衰减核 h(t)=c/(1+t)^power（非指数），用于核误设实验。
    用 Ogata thinning 的通用上界版本：上界取事件后强度，衰减用解析尾积分。"""
    # 归一化使分支比=eta：int_0^inf c/(1+t)^p dt = c/(p-1) = eta => c=eta*(p-1)
    c = eta * (power - 1.0)
    t = 0.0
    events = []
    lam = mu
    lam_bar = mu
    # 记忆所有历史事件用于精确强度（幂律无简单递推，直接求和）
    while True:
        w = rng.exponential(1.0 / lam_bar)
        t_cand = t + w
        if t_cand > T:
            break
        # 从上次事件 t 到 t_cand 的衰减：历史各事件贡献
        if events:
            dt_since = t_cand - np.asarray(events)
            hist = c * np.sum(1.0 / (scale + dt_since) ** power)
        else:
            hist = 0.0
        lam_cand = mu + hist
        if rng.random() < lam_cand / lam_bar:
            events.append(t_cand)
            lam = lam_cand + c   # 新事件瞬时贡献 c/(1+0)^p = c
            lam_bar = lam
            t = t_cand
        else:
            t = t_cand
            lam = lam_cand
            lam_bar = max(lam, mu)
    return np.array(events)


def exp4_kernel_misspec():
    """核误设：真值幂律核（eta 由积分定义），用指数核 MLE 拟合，eta 被系统性错估。"""
    out = {}
    eta_true = 0.5
    for power in (1.5, 2.0, 3.0):
        rng = np.random.default_rng(SEED + 13000 + int(power * 10))
        eh_list, n_list = [], []
        for _ in range(8):
            ev = simulate_power_kernel(MU, eta_true, 1500.0, rng, power=power)
            _mu, _a, _b, eh = fit_mle(ev, 1500.0, rng)
            eh_list.append(eh); n_list.append(len(ev))
        eh_list = np.array(eh_list)
        out[str(power)] = dict(
            eta_true=eta_true, eta_hat_mean=float(eh_list.mean()),
            eta_hat_sd=float(eh_list.std(ddof=1)),
            bias=float(eh_list.mean() - eta_true),
            n_events=float(np.mean(n_list)),
        )
    return out


def exp5_thinning_efficiency():
    """Ogata thinning 接受率与效率：eta 越大，上界越松，接受率越低。"""
    out = {}
    for eta in (0.0, 0.3, 0.5, 0.7, 0.85, 0.92):
        rng = np.random.default_rng(SEED + 15000 + int(eta * 100))
        acc = prop = 0
        T_local = 200.0
        # 复用模拟逻辑但统计提案/接受
        alpha = eta * BETA
        t = 0.0; lam = MU; lam_bar = MU
        while True:
            w = rng.exponential(1.0 / lam_bar)
            t_cand = t + w
            if t_cand > T_local:
                break
            prop += 1
            lam_cand = MU + (lam - MU) * np.exp(-BETA * w)
            if rng.random() < lam_cand / lam_bar:
                acc += 1
                lam = lam_cand + alpha; lam_bar = lam; t = t_cand
            else:
                t = t_cand; lam = lam_cand; lam_bar = max(lam, MU)
        out[str(eta)] = dict(
            proposals=prop, accepted=acc,
            accept_rate=float(acc / prop) if prop else 0.0,
            theory_intensity=float(MU / (1.0 - eta)),
        )
    return out


def main():
    res = dict(
        config=dict(SEED=SEED, MU=MU, BETA=BETA, T_END=T_END, N_REP=N_REP),
        intensity=exp1_intensity(),
        cluster_explosion=exp2_cluster_explosion(),
        mle_bias=exp3_mle_bias(),
        kernel_misspec=exp4_kernel_misspec(),
        thinning_efficiency=exp5_thinning_efficiency(),
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    it = res["intensity"]
    etas = [0.0, 0.3, 0.5, 0.7, 0.85]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(etas, [it[str(e)]["sim_mean"] for e in etas], "o-", color="#2f6fb0", label="Ogata 模拟")
    ax.plot(etas, [it[str(e)]["theory"] for e in etas], "s--", color="black", label="理论 μ/(1-η)")
    ax.set_xlabel("branching ratio η"); ax.set_ylabel("稳态事件强度")
    ax.set_title("自激把基线强度放大 1/(1-η) 倍"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_intensity.png"), dpi=140); plt.close(fig)

    ce = res["cluster_explosion"]
    es = [0.3, 0.5, 0.7, 0.85, 0.92]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0))
    ax = axes[0]
    ax.plot(es, [ce[str(e)]["sim_mean"] for e in es], "o-", color="#b04a4a", label="模拟簇规模")
    ax.plot(es, [ce[str(e)]["theory"] for e in es], "s--", color="black", label="理论 1/(1-η)")
    ax.set_xlabel("η"); ax.set_ylabel("E[簇规模]"); ax.set_title("η→1 簇规模爆炸"); ax.legend()
    ax = axes[1]
    ax.plot(es, [ce[str(e)]["p_ge_10"] for e in es], "o-", color="#2f8f5b", label="P(≥10)")
    ax.plot(es, [ce[str(e)]["p_ge_100"] for e in es], "s--", color="#b0702f", label="P(≥100)")
    ax.set_xlabel("η"); ax.set_ylabel("概率"); ax.set_title("大簇概率急升"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_cluster.png"), dpi=140); plt.close(fig)

    mb = res["mle_bias"]
    Ts = [100.0, 300.0, 1000.0, 3000.0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0))
    ax = axes[0]
    ax.plot(Ts, [mb[str(t)]["mean"] for t in Ts], "o-", color="#2f6fb0", label="η 估计均值")
    ax.axhline(0.6, ls="--", color="black", label="真值 0.6")
    ax.set_xlabel("样本时长 T"); ax.set_ylabel("η 估计"); ax.set_title("样本越长越接近真值"); ax.legend()
    ax = axes[1]
    ax.plot(Ts, [mb[str(t)]["bias"] for t in Ts], "o-", color="#b04a4a", label="偏差")
    ax.plot(Ts, [mb[str(t)]["sd"] for t in Ts], "s--", color="#888888", label="标准差")
    ax.axhline(0, ls=":", color="black")
    ax.set_xlabel("样本时长 T"); ax.set_ylabel("偏差 / 标准差"); ax.set_title("有限样本偏差随 T 收敛"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_mle_bias.png"), dpi=140); plt.close(fig)

    km = res["kernel_misspec"]
    powers = [1.5, 2.0, 3.0]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(powers, [km[str(p)]["eta_hat_mean"] for p in powers], "o-", color="#b04a4a", label="指数核误设 η̂")
    ax.axhline(0.5, ls="--", color="black", label="真 η=0.5")
    ax.set_xlabel("真实幂律核指数 p"); ax.set_ylabel("指数核 MLE 的 η̂")
    ax.set_title("核误设系统性错估 branching ratio"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_misspec.png"), dpi=140); plt.close(fig)

    te = res["thinning_efficiency"]
    es2 = [0.0, 0.3, 0.5, 0.7, 0.85, 0.92]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(es2, [te[str(e)]["accept_rate"] for e in es2], "o-", color="#2f8f5b")
    ax.set_xlabel("η"); ax.set_ylabel("提案接受率")
    ax.set_title("段内上界随 η 收紧，接受率不降反升")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_efficiency.png"), dpi=140); plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
```

