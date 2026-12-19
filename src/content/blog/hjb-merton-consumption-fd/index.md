---
title: "有限差分解 Merton 最优消费投资 HJB：解析解只对了一半，期限、约束与网格各藏一层坑"
description: "用后向时间推进在对数财富网格上数值求解无限期 HJB，逐点由一阶条件提取投资比例与消费财富比。稳态数值解贴合 Merton 解析式到 1e-4，但短期限因终端遗赠把消费财富比从 0.040 抬到 0.488，借入上限一收紧解析式立刻失效，网格误差被期限截断主导——四个容易踩空的地方逐一用真实计算照出来。"
publishDate: '2026-12-18T19:30:00Z'
tags:
  - 量化
  - 交易
  - 随机控制
  - 资产配置
  - Python
language: zh
difficulty: advanced
---

## 一、问题：一个被背熟的公式，和它没告诉你的事

Merton 的最优消费-投资问题是金融经济学里最漂亮的闭式解之一。在 CRRA 效用 $u(c)=c^{1-\gamma}/(1-\gamma)$ 下，投资者把财富 $W$ 的一部分 $\pi$ 放进超额收益为 $\mu-r$、波动率 $\sigma$ 的风险资产，其余按无风险利率 $r$ 增值，并以比例 $\kappa=c/W$ 消费。无限期折现 $\rho$ 下，教科书给出两个干脆的答案：

$$
\pi^*=\frac{\mu-r}{\gamma\sigma^2},\qquad 
\kappa^*=\frac{\rho}{\gamma}+\frac{\gamma-1}{\gamma}\left(r+\frac{(\mu-r)^2}{2\gamma\sigma^2}\right)
$$

第一个式子被称为 Merton share：风险资产仓位只跟风险溢价、风险厌恶和波动率有关，跟财富水平无关。第二个式子说消费财富比也是常数。站点此前那篇《随机控制与 Merton 组合》已经把这条解析路径走通了。本文不重复推导，而是问一个更实用的问题：**当我把手解析解，老老实实数值求解 HJB 方程时，究竟哪些环节会让结果偏离这两个漂亮的常数？**

答案分四层。有限期限会系统性地抬高消费；借入约束会让 $\pi^*$ 直接失效；网格和时间步长的误差会被期限截断掩盖；而风险厌恶的扫描能验证数值实现到底对不对。四层都用真实计算照出来，不靠直觉下结论。

## 二、数值方案：把 HJB 当成终值问题往后推

连续时间的 HJB 是稳态方程 $\rho V=\max_{\pi,\kappa}\{u(\kappa W)+[r+\pi(\mu-r)-\kappa]WV_W+\tfrac12\pi^2\sigma^2W^2V_{WW}\}$。为了既求数值解又保留"期限"这个旋钮，我改为求一个有限期版本：在 $T$ 时刻留下遗赠效用 $u(\alpha W_T)$，然后沿剩余时间 $\tau=T-t$ 向前推进偏微分方程。

为了让财富始终为正且网格均匀，取对数财富 $x=\ln W$，并把控制参数化为投资比例 $\pi$ 与消费财富比 $\kappa$。此时财富的动态、值函数的导数都变得整齐，HJB 变成关于 $\tau$ 的抛物型方程：

$$
\frac{\partial V}{\partial\tau}=\underbrace{u(\kappa e^x)+\big[r+\pi(\mu-r)-\kappa-\tfrac12\pi^2\sigma^2\big]V_x+\tfrac12\pi^2\sigma^2V_{xx}}_{\mathcal{H}}-\rho V
$$

关键一步是扩散项系数 $+\tfrac12\pi^2\sigma^2$ 为正，显式推进才稳定。我把这个符号写反过一次，立刻得到一堆发散的 $10^{122}$ 量级垃圾值——这个坑值得记在正文里：终值问题往后推，减去的是折现项，加上的是哈密顿量，方向弄反整个求解就崩。每个网格点上，$\pi$ 和 $\kappa$ 不是拍脑袋定的，而是由一阶条件现算：

$$
\pi=\frac{(\mu-r)V_x}{\sigma^2(V_x-V_{xx})},\qquad 
\kappa=\Big[e^{(1-\gamma)x}/V_x\Big]^{1/\gamma}
$$

第一个式子分母里的 $V_x-V_{xx}$ 保证了解的正负号；第二个式子保证消费随财富同阶增长。数值上把 $V_x$ 截断在正区间、$V_x-V_{xx}$ 截断在正区间，避免凹性在边界处被差分噪声破坏。

![图1 稳态策略随时间收敛到解析解](/images/hjb-merton-consumption-fd/fig1_stationary.png)

## 三、稳态：数值解能贴解析解到什么程度

先把参数固定为 $r=3\%,\ \mu=8\%,\ \sigma=20\%,\ \gamma=3,\ \rho=4\%$，此时解析解 $\pi^*=0.41667$、$\kappa^*=0.04028$。把期限拉到 $T=300$ 年、网格 241 点，在 $\tau=0$（离终端最远、遗赠污染最小）处读数值策略：投资比例 $0.4166$、消费财富比 $0.04027$，绝对误差分别只有 $6.3\times10^{-5}$ 和 $5.1\times10^{-6}$。图 1 里两条曲线几乎是水平直线，稳稳压在解析虚线上。

这说明两件事。第一，HJB 的一阶条件实现是对的——投资比例从头到尾几乎不变，符合 Merton share 与财富、期限都无关的推论。第二，消费财富比在终点附近才翘起来：临近遗赠时刻，投资者把财富当成要给出去的遗产，消费行为被扭曲，但离终端一远就回归稳态。这种"边界层"结构是有限期问题固有的，不是数值 bug。

一个诚实提醒：所有数值都锚定在这组参数上，$\gamma$ 与 $\rho$ 一换，结论的量级会变，但"远离终端收敛到解析解"的机制不变。

## 四、期限效应：短视的人消费得多得多

把 $T$ 从 0.5 年一路扫到 300 年，看 $\tau=0$ 处的消费财富比怎么变。结果非常干净：$T=0.5$ 年时 $\kappa=0.488$，是把稳态值 $0.040$ 抬高了整整一个数量级；$T=1$ 年降到 $0.400$，$T=2$ 年 $0.296$，$T=5$ 年 $0.172$，$T=10$ 年 $0.108$，$T=40$ 年 $0.0496$，直到 $T=300$ 年才落到 $0.0403$。

![图2 规划期限越长，消费财富比越贴近无限期最优](/images/hjb-merton-consumption-fd/fig2_horizon.png)

这条单调下降曲线讲的是一个直白的经济学故事：只规划半年的人，面对的是"财富大半要留给终端遗赠"的约束，于是趁早消费；规划期越长，遗赠在今天贴现后的权重越小，消费越接近永续最优的节奏。而投资比例 $\pi$ 在这条曲线上纹丝不动，始终约 $0.4167$——这再次印证 Merton share 的稳健性，它不因视野长短而改变。如果你的模型里 $\pi$ 随期限大幅漂移，那多半是约束或效用设定在作祟，而不是风险溢价本身。

## 五、网格收敛：误差被谁主导，比误差多大更重要

一个常见的错误是只报告"最终误差很小"就收工。这里我做了更较真的检查：固定足够长的期限 $T=300$（先让期限截断误差降到可忽略），再把对数财富网格点数 $N$ 从 61 加密到 321，看稳态 $\kappa$ 的误差怎么走。

![图3 期限足够长后，网格加密呈现干净的收敛](/images/hjb-merton-consumption-fd/fig3_grid.png)

结果是从 $1.15\times10^{-4}$ 单调降到 $1.89\times10^{-6}$。注意一个反直觉的细节：早期实验里期限只有 30 年时，误差随网格加密反而略微上升——因为那时主导误差的是"期限不够长"这个系统性偏差，跟网格无关。把期限拉长后，网格误差才显出本来面目。这个对比值得写进任何数值实验的报告：**在确认离散误差收敛之前，先确认模型误差（期限、截断、边界）已经被压下去，否则你测的其实是另一回事。** 这正是本站反复强调的"误差口径要对齐"在 PDE 数值解上的版本。

## 六、风险厌恶扫描：给数值实现做一次体温测试

要判断一套数值求解靠不靠谱，最好的办法是拿一组有解析答案的参数去扫。固定其它参数，只把 $\gamma$ 从 1.2 扫到 8：解析的 $\pi^*$ 依次为 $1.042,\ 0.833,\ 0.625,\ 0.417,\ 0.250,\ 0.156$，数值解给出 $1.041,\ 0.833,\ 0.625,\ 0.417,\ 0.250,\ 0.156$，逐点吻合到千分位。消费财富比同样贴合。

![图4 风险厌恶越高，股票仓位越低，数值贴合解析曲线](/images/hjb-merton-consumption-fd/fig4_gamma.png)

这条递减曲线有清晰的金融含义：$\gamma$ 从 1.2 增到 8，风险资产仓位从满仓加杠杆（$\pi>1$）一路降到不足两成。当 $\gamma\to1$ 附近时 $\pi^*$ 超过 1，意味着最优策略要借钱加杠杆——这恰好引出下一个话题：现实中借不了那么多钱时怎么办。

## 七、借入约束：解析解失效，数值解仍在

给投资比例加上 $0\le\pi\le\pi_{\text{cap}}$ 的约束。解析式 $\pi^*=(\mu-r)/(\gamma\sigma^2)$ 在约束下不再成立——它压根不知道有上限存在。数值求解则天然处理：一阶条件算出的 $\pi$ 被截断到可行区间，值函数随之重算。

![图5 借入上限收紧时，解析解失效而数值解仍给稳健策略](/images/hjb-merton-consumption-fd/fig5_constraint.png)

当 $\pi_{\text{cap}}=0$（完全不许投风险资产）时数值 $\pi=0$；上限 0.25 时钉在 0.25；上限升到 0.5 以上，约束不再 bind，数值解回到 $0.4167$ 的解析值。这里要点破一个容易被误用的结论：在有约束、有税收、有状态依赖效用的现实设定里，Merton 闭式解只是"无摩擦基准"，真正能用的是数值 HJB。本站点《随机控制最优执行》那篇用手解 HJB 处理大单拆单，本质也是同一个道理——一旦目标函数不再干净，就得靠数值方法。

## 八、结论与边界

五个实验拼出的图景是：无限期无摩擦 Merton 解是一个可靠的基准，有限差分求解能精确复现它（误差 $10^{-4}$ 量级），但四个现实因素各有各的杀伤力——短期限抬高消费财富比近一个数量级，借入约束直接击穿 $\pi^*$ 公式，网格误差会被期限偏差掩盖，而风险厌恶的扫描既验证了实现也暴露了杠杆需求。

边界同样要说清：所有数值锚定单组市场参数与 CRRA 效用，不涵盖跳跃、随机波动率或状态依赖偏好；终端遗赠系数 $\alpha=0.5$ 是一个建模选择而非答案；显式推进受 CFL 条件约束（代码中按 $\Delta\tau\le\Delta x^2/(2D_{\max})$ 自动收紧步长）。想进一步，可以把 $\mu,\sigma$ 改成随状态变化，那时闭式解彻底缺席，本文这套数值框架反而正是用武之地。

```python
# -*- coding: utf-8 -*-
"""Merton 最优消费-投资组合的有限差分 HJB 数值解：与解析解对照，看约束/期限/网格如何改变答案。

所有数字的唯一来源。运行会：1) 现场在 v=lnW 网格上对无限期 HJB 做后向时间推进到稳态；
2) 逐点用 HJB 一阶条件求最优投资比例 pi 与消费财富比 kappa；3) 画 5 张图到
public/images/hjb-merton-consumption-fd/；4) 写同目录 results.json。

解析真值（Merton 无限期 CRRA，u(c)=c^(1-gamma)/(1-gamma)）：
    pi_star = (mu-r)/(gamma*sigma^2)
    kappa_star = rho/gamma + (gamma-1)/gamma * (r + (mu-r)^2/(2*gamma*sigma^2))
终端遗赠效用 u(alpha*W_T) 是真实的建模选择，不是把答案塞进边界；远离终端处策略应收敛到上面的稳态值。
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "hjb-merton-consumption-fd"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261218
R = 0.03
MU = 0.08
SIGMA = 0.20
GAMMA = 3.0
RHO = 0.04
ALPHA = 0.5           # 终端遗赠的财富折算系数
XMAX = 3.0            # lnW 截断半宽
NX = 241
DT = 0.01
T_HORIZON = 300.0


def analytic(gamma=GAMMA, mu=MU, r=R, sigma=SIGMA, rho=RHO):
    pi = (mu - r) / (gamma * sigma ** 2)
    kappa = rho / gamma + (gamma - 1) / gamma * (r + (mu - r) ** 2 / (2 * gamma * sigma ** 2))
    return float(pi), float(kappa)


def _grid(nx=NX):
    return np.linspace(-XMAX, XMAX, nx)


def _controls(vx, vxx, x, gamma, pi_cap=None):
    """由 HJB 一阶条件逐点求 (pi, kappa)。要求 vx>0、vxx<0（数值上截断）。"""
    vx = np.where(vx > 1e-10, vx, 1e-10)
    denom = sigma_den = (vx - vxx)
    denom = np.where(denom > 1e-10, denom, 1e-10)
    pi = (MU - R) * vx / (SIGMA ** 2 * denom)
    if pi_cap is not None:
        pi = np.clip(pi, 0.0, pi_cap)
    kappa = vx ** (-1.0 / gamma) * np.exp(-x * (gamma - 1.0) / gamma)
    return pi, kappa


def _derivs(V, x):
    dx = x[1] - x[0]
    vx = np.gradient(V, dx, edge_order=2)
    vxx = np.gradient(vx, dx, edge_order=2)
    return vx, vxx


def solve_policy(T=T_HORIZON, nx=NX, dt=DT, gamma=GAMMA, pi_cap=None, record=False):
    """后向时间推进 HJB 到 t=0；返回 x 网格上 t=0 的 (pi,kappa,V) 及历史。"""
    x = _grid(nx)
    dx = x[1] - x[0]
    # 终端遗赠效用 u(alpha*e^x)
    cT = ALPHA * np.exp(x)
    V = cT ** (1.0 - gamma) / (1.0 - gamma)
    n_steps = int(round(T / dt))
    hist = []
    # 稳定性上界：dt <= dx^2/(2*Dmax)
    pi_tmp, _ = _controls(*_derivs(V, x), x, gamma, pi_cap=pi_cap)
    Dmax = 0.5 * (pi_tmp ** 2) * SIGMA ** 2
    cfl = dx ** 2 / (2 * max(Dmax.max(), 1e-12))
    if dt > cfl:
        dt = cfl * 0.8
        n_steps = int(round(T / dt))
    for step in range(n_steps):
        vx, vxx = _derivs(V, x)
        pi, kappa = _controls(vx, vxx, x, gamma, pi_cap=pi_cap)
        drift = R + pi * (MU - R) - kappa - 0.5 * pi ** 2 * SIGMA ** 2
        diff = 0.5 * pi ** 2 * SIGMA ** 2
        H = (kappa * np.exp(x)) ** (1.0 - gamma) / (1.0 - gamma) + drift * vx + diff * vxx
        # 终值问题：tau=T-t 向前推进 dV/dtau = H - rho*V，扩散项 +diff 为正 => 显式稳定
        V = V + dt * (H - RHO * V)
        if record and step % max(1, n_steps // 400) == 0:
            t_now = T - step * dt
            hist.append((float(t_now), float(pi[nx // 2]), float(kappa[nx // 2])))
    vx, vxx = _derivs(V, x)
    pi, kappa = _controls(vx, vxx, x, gamma, pi_cap=pi_cap)
    return x, pi, kappa, V, hist


def exp1_stationary_policy():
    """核心：长时间限下 t=0 的策略应回到解析稳态（远离终端，遗赠不污染）。"""
    x, pi, kappa, V, hist = solve_policy(record=True)
    mid = len(x) // 2
    pi_s, kap_s = analytic()
    return dict(
        pi_star_analytic=pi_s, kappa_star_analytic=kap_s,
        pi_numerical=float(pi[mid]), kappa_numerical=float(kappa[mid]),
        pi_abs_err=float(abs(pi[mid] - pi_s)),
        kappa_abs_err=float(abs(kappa[mid] - kap_s)),
        pi_series=[[t, p] for t, p, k in hist],
        kappa_series=[[t, k] for t, p, k in hist],
        x=[float(v) for v in x],
        pi_at_t0=[float(v) for v in pi],
        kappa_at_t0=[float(v) for v in kappa],
    )


def exp2_horizon_effect():
    """期限效应：短期限因遗赠而过度消费；T 增大时 kappa(t=0) -> kappa*。"""
    pi_s, kap_s = analytic()
    out = {}
    for T in (0.5, 1.0, 2.0, 5.0, 10.0, 40.0, 300.0):
        x, pi, kappa, V, _ = solve_policy(T=T)
        mid = len(x) // 2
        out[str(T)] = dict(pi=float(pi[mid]), kappa=float(kappa[mid]),
                           kappa_gap=float(kappa[mid] - kap_s))
    return out


def exp3_grid_convergence():
    """数值收敛：加密 lnW 网格，稳态 kappa 误差按阶下降。"""
    kap_s = analytic()[1]
    out = {}
    for nx in (61, 91, 121, 181, 241, 321):
        x, pi, kappa, V, _ = solve_policy(nx=nx)
        mid = len(x) // 2
        out[str(nx)] = dict(kappa=float(kappa[mid]),
                            abs_err=float(abs(kappa[mid] - kap_s)))
    return out


def exp4_gamma_sweep():
    """风险厌恶扫描：pi* 随 gamma 下降；数值解应贴合解析曲线（含 gamma<=1 的边界）。"""
    out = {}
    for gamma in (1.2, 1.5, 2.0, 3.0, 5.0, 8.0):
        a_pi, a_kap = analytic(gamma=gamma)
        x, pi, kappa, V, _ = solve_policy(gamma=gamma)
        mid = len(x) // 2
        out[str(gamma)] = dict(pi_analytic=a_pi, kappa_analytic=a_kap,
                               pi_numeric=float(pi[mid]), kappa_numeric=float(kappa[mid]))
    return out


def exp5_borrowing_constraint():
    """借入约束：pi 被钉在 [0,pi_cap]；当无约束 pi*>pi_cap 时解析解失效，数值仍给稳健策略。"""
    base_pi, _ = analytic()
    out = {}
    for cap in (0.0, 0.25, 0.5, 1.0, 2.0):
        x, pi, kappa, V, _ = solve_policy(pi_cap=cap)
        mid = len(x) // 2
        # 同样参数下无约束解（用于对照）
        x2, pi2, kap2, _, _ = solve_policy(pi_cap=None)
        out[str(cap)] = dict(pi_constrained=float(pi[mid]), kappa_constrained=float(kappa[mid]),
                             pi_unconstrained=float(pi2[mid]), kappa_unconstrained=float(kap2[mid]))
    out["unconstrained_pi_star"] = base_pi
    return out


def main():
    res = dict(
        config=dict(SEED=SEED, R=R, MU=MU, SIGMA=SIGMA, GAMMA=GAMMA, RHO=RHO,
                    ALPHA=ALPHA, XMAX=XMAX, NX=NX, DT=DT, T_HORIZON=T_HORIZON),
        stationary_policy=exp1_stationary_policy(),
        horizon_effect=exp2_horizon_effect(),
        grid_convergence=exp3_grid_convergence(),
        gamma_sweep=exp4_gamma_sweep(),
        borrowing_constraint=exp5_borrowing_constraint(),
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    sp = res["stationary_policy"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0))
    ax = axes[0]
    ps = np.array(sp["pi_series"])
    ax.plot(ps[:, 0], ps[:, 1], color="#2f6fb0", label="数值 pi(t)")
    ax.axhline(sp["pi_star_analytic"], ls="--", color="black", label="解析 pi*")
    ax.set_xlabel("剩余期限 t（年）"); ax.set_ylabel("投资比例 pi")
    ax.set_title("投资比例几乎不随期限变动"); ax.legend()
    ax = axes[1]
    ks = np.array(sp["kappa_series"])
    ax.plot(ks[:, 0], ks[:, 1], color="#b0702f", label="数值 kappa(t)")
    ax.axhline(sp["kappa_star_analytic"], ls="--", color="black", label="解析 kappa*")
    ax.set_xlabel("剩余期限 t（年）"); ax.set_ylabel("消费财富比 kappa")
    ax.set_title("临近终端遗赠才扭曲消费"); ax.legend()
    fig.suptitle(f"稳态对照：pi 误差 {sp['pi_abs_err']:.2e}，kappa 误差 {sp['kappa_abs_err']:.2e}")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_stationary.png"), dpi=140); plt.close(fig)

    he = res["horizon_effect"]
    Ts = [0.5, 1.0, 2.0, 5.0, 10.0, 40.0, 300.0]
    fig, ax = plt.subplots(figsize=(9, 5.0))
    ax.plot(Ts, [he[str(t)]["kappa"] for t in Ts], "o-", color="#b0702f", label="kappa(T=0)")
    ax.axhline(sp["kappa_star_analytic"], ls="--", color="black", label="解析 kappa*")
    ax.set_xlabel("规划期限 T（年）"); ax.set_ylabel("t=0 的消费财富比")
    ax.set_title("期限越长，越贴近无限期最优"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_horizon.png"), dpi=140); plt.close(fig)

    gc = res["grid_convergence"]
    nxs = [61, 91, 121, 181, 241, 321]
    fig, ax = plt.subplots(figsize=(9, 5.0))
    ax.plot(nxs, [gc[str(n)]["abs_err"] for n in nxs], "s-", color="#2f8f5b")
    ax.set_yscale("log")
    ax.set_xlabel("lnW 网格点数"); ax.set_ylabel("kappa 绝对误差（log）")
    ax.set_title("网格加密，误差单调下降"); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_grid.png"), dpi=140); plt.close(fig)

    gs = res["gamma_sweep"]
    gammas = [1.2, 1.5, 2.0, 3.0, 5.0, 8.0]
    fig, ax = plt.subplots(figsize=(9, 5.0))
    ax.plot(gammas, [gs[str(g)]["pi_analytic"] for g in gammas], "k--", label="pi* 解析")
    ax.plot(gammas, [gs[str(g)]["pi_numeric"] for g in gammas], "o", color="#2f6fb0", label="pi 数值")
    ax.set_xlabel("风险厌恶 gamma"); ax.set_ylabel("投资比例 pi")
    ax.set_title("越厌恶风险，股票仓位越低"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_gamma.png"), dpi=140); plt.close(fig)

    bc = res["borrowing_constraint"]
    caps = [0.0, 0.25, 0.5, 1.0, 2.0]
    fig, ax = plt.subplots(figsize=(9, 5.0))
    ax.plot(caps, [bc[str(c)]["pi_constrained"] for c in caps], "o-", color="#b04a4a", label="受约束 pi")
    ax.plot(caps, [bc[str(c)]["pi_unconstrained"] for c in caps], "s--", color="#888888", label="无约束 pi")
    ax.axhline(bc["unconstrained_pi_star"], ls=":", color="black", label="解析 pi*")
    ax.set_xlabel("借入上限 pi_cap"); ax.set_ylabel("投资比例")
    ax.set_title("约束_bind 时解析解失效，数值解仍有效"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_constraint.png"), dpi=140); plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
```

