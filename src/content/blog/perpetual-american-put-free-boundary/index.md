---
title: "永久美式看跌的自由边界：最优执行价不是行权价，二叉树还要多久才肯收敛"
description: "解特征方程负根得 H*=βK/(β−1)：r=5%、σ=20%、q=0、K=100 时 H*=71.43、V(100)=12.32；σ 从 10% 升到 50%，H*/K 从 0.909 降到 0.286；二叉树价格 T=1 年 6.08（误差 −50.6%）、T=20 年 11.99（−2.7%）、T=50 年 12.30（−0.19%）；长寿命树在剩余 20~40 年读出的边界 71.22，与解析值差 −0.3%；共同随机数路径上 H* 策略贴现 payoff 11.91，深虚值 50 阈值 8.20、持有到期 3.31，配对 t 分别 59.9 与 152.0；q 升到 10% 时 H*/K 降到 0.378。"
publishDate: '2026-12-18T23:10:00Z'
tags:
  - 量化
  - 期权定价
  - 美式期权
  - 自由边界
  - 最优停止
language: zh
difficulty: advanced
image: /images/perpetual-american-put-free-boundary/fig1_closed_form.png
---

## 一、没有到期日的期权，为什么反而更好算

美式期权难在自由边界：不知道什么时候该行权，就得在每个时点比较继续持有与立刻兑现。但如果把到期日推到无穷远，问题反而塌缩成一个代数方程——因为稳态下不再有时间维度，只剩一个待定的执行价 $H^*$。这个模型不是纯数学玩具：永久看跌可以理解为永续的下方保险，也是检验数值格式是否把边界处理对的最干净基准。

常识容易在这里出错。很多人把"看跌期权行权价 100"和"股价跌到 100 就该行权"混为一谈，其实只要还在持有期权，股价 100 时立刻行权拿到 0，而继续持有至少有机会等到更低的价格。真正的触发线必然在 $K$ 之下。本文用一份可运行脚本把这条线解出来，并检查三件容易被含糊带过的事：二叉树多久才能逼近永久解、树上的边界能不能读准、以及"用对阈值"在真实路径上到底值多少钱。

## 二、负根、阈值与光滑贴合

风险中性下股价满足 $dS/S=(r-q)dt+\sigma dW$。在继续持有区，永久看跌价值满足常系数方程

$$
\tfrac12\sigma^2S^2V''+(r-q)SV'-rV=0
$$

试 $V=S^\beta$ 得特征方程 $\tfrac12\sigma^2\beta^2+(r-q-\tfrac12\sigma^2)\beta-r=0$，两根一负一正。看跌的解必须取负根 $\beta_-$，否则价格随 $S$ 发散。设执行边界为 $H$，价值匹配给出 $V(H)=K-H$，光滑贴合给出 $V'(H)=-1$，两式相除得到

$$
H^*=\frac{\beta_-}{\beta_--1}K,\qquad V(S)=(K-H^*)(S/H^*)^{\beta_-},\ S>H^*
$$

以 $r=5\%$、$q=0$、$\sigma=20\%$、$K=100$ 为例，$\beta_-=-2.5$，于是 $H^*=71.43$，$V(100)=12.32$。注意 $H^*$ 只依赖于 $r,q,\sigma$，与当前股价无关；股价决定的是"离边界还有多远"。

![图1 闭式解与敏感性](/images/perpetual-american-put-free-boundary/fig1_closed_form.png)

脚本对五个波动率逐点验算：PDE 残差最大只有 $1.06\times10^{-7}$（数值差分离散误差），光滑贴合残差 $4.4\times10^{-16}$，即机器精度。$H^*/K$ 随 $\sigma$ 从 10% 的 0.909 单调降到 50% 的 0.286，$V(100)$ 从 3.50 升到 43.28。波动率越大，等待的价值越高，所以越要等到更深的虚值区才肯兑现——这个方向是对的，但幅度值得记住：波动率翻五倍，执行线几乎砍到三分之一。

## 三、有限到期树：慢得超出直觉

把同一份 CRR 二叉树从 $T=0.25$ 年拉到 50 年，固定时间步 0.01 年，看 $S=100$ 处的价格如何逼近 12.32：

$$
\varepsilon(T)=\frac{V_{tree}(T)-V_{\perp}}{V_{\perp}}
$$

![图2 树价随期限收敛](/images/perpetual-american-put-free-boundary/fig2_tree_price_convergence.png)

结果是 $T=0.25$ 年 3.47（$-71.8\%$）、1 年 6.08（$-50.6\%$）、5 年 9.89（$-19.7\%$）、20 年 11.99（$-2.72\%$）、50 年 12.30（$-0.19\%$）。收敛是单调的，但慢：要到 20 年才进 3% 以内。实务里用 5 年期树的价格去"近似永久"会低估近两成，这不是树的实现有误，而是有限到期本来就少了一大截选择权。任何声称"用十年期树就能代替永久解"的说法，都应该先报出这张表。

为什么短期限的低估如此夸张？因为 $T=0.25$ 年时，期权几乎只剩"到期日附近的一次性赌博"，股价要跌到 71 附近才会触发行权，这在三个月里概率很低；而永久期权允许等上几十年，几乎必然等到一次足够深的回撤。两者差的根本不是定价精度，而是可选时间长度本身。把有限期工具用来近似永久问题，首先该问的不是"步长够不够细"，而是"期限够不够长"，这是两类完全不同的误差来源。

这也解释了为什么实务里看到"用五年期二叉树算出的永久期权价"要格外警惕：步长细化只能收敛到那个有限期问题的真值，也就是表格里的 9.89，而不是 12.32。网格再密也补不上缺失的年限。真正需要的是把期限拉长并检查读数是否已进入平台区，本文第四节就是干这件事。

## 四、树上的边界能读准吗

价格收敛不代表边界也收敛。我用一棵 $T=50$ 年、10000 步的树，在剩余期限 $\tau=2,5,10,20,40$ 年的时间片上，找出所有"立即执行价值大于继续持有价值"的节点，取其中最大的 $S$ 作为边界估计。

![图3 树的边界与解析值](/images/perpetual-american-put-free-boundary/fig3_tree_boundary.png)

读出的边界依次是 77.53、73.26、73.26、71.22、71.22，解析值 71.43。长端误差只有 $-0.3\%$，短端 $\tau=2$ 年仍高估 8.5%。这里有个必须诚实说明的细节：相邻 $\tau$ 的读数会完全相同（5 年与 10 年都是 73.26），因为边界只能落在树的离散节点上，节点间距就是分辨率下限。想要更细的边界只能加密网格或改用插值，不能把重复读数当成"边界停滞"。

## 五、用对阈值，在路径上值多少钱

闭式解说的是风险中性期望，未必等于一次实盘的感觉。我用同一批 4 万条周度监控的 GBM 路径（20 年、固定种子），比较三种规则：股价触及 $H^*=71.43$ 就行权、等到 50 才行权、以及一直持有到期。三者共用完全相同的路径，所以差值可以做配对检验，不会被路径噪声污染。

![图4 三种执行规则损益对比](/images/perpetual-american-put-free-boundary/fig4_policy_comparison.png)

贴现 payoff 的均值分别是 11.91、8.20、3.31，标准误 0.061、0.072、0.035。$H^*$ 规则相对深虚值规则的配对差 3.72（t=59.9），相对持有到期的配对差 8.60（t=152.0）。三个结果都低于解析永久价值 12.32，原因有两个且都可量化：模拟只运行 20 年，永久解允许无限等待；监控是周度而非连续，会漏掉周内的短暂穿越。所以这张图不是"闭式解错了"，而是"有限期、离散监控会打折"。把阈值改浅（50）之所以更差，是因为它把大量本可以在 71 附近兑现的机会推到了到期日，而 20 年后股价大概率已经涨上去。

## 六、股息率把执行线往下压

看跌持有者拿不到股息，股息率上升等于股价的漂移下降，等待的机会成本降低，因此更早行权。把 $q$ 从 0 扫到 10%，$H^*/K$ 依次是 0.714、0.649、0.537、0.434、0.378，$V(100)$ 从 12.32 升到 34.41。

![图5 波动率与股息率敏感性](/images/perpetual-american-put-free-boundary/fig5_sensitivity.png)

这个方向同样符合直觉，但幅度容易被低估：$q=5\%$ 就把执行线压到 53.67，几乎是 $q=0$ 时的四分之三。若把股息当成"小修正"而沿用无股息阈值，在永久期权的尺度上会系统性等到太深才动手。

## 七、结论与边界

五个实验串起来：负根给出 $H^*=71.43$ 和 $V=12.32$，PDE 与光滑贴合残差在数值精度内；树价收敛缓慢，20 年才进 3%；长端树边界与解析值差 $-0.3\%$，但受节点离散限制；共同随机数的策略对照显示 $H^*$ 阈值显著优于两种简单规则，但 20 年截断让它低于理论永久值；股息率上升压低执行线。全部结果锚定常数参数、连续股息与几何布朗运动，没有跳跃、随机波动率或交易成本；把这些纳入模型前请在脚本里改参数重跑。可运行代码在下方，所有图与数字由它一次生成。

```python
# -*- coding: utf-8 -*-
"""永久美式看跌：自由边界 H* 的解析解、二叉树收敛与策略损益的全部真值源。

运行会在 public/images/perpetual-american-put-free-boundary/ 下生成 5 张
真实计算 PNG 与 results.json。五个实验：
  1) 解特征方程的负根 beta_-，给出 H* = beta_- K/(beta_- - 1) 与 V(S)，
     并用数值差分验证 PDE 残差与光滑贴合残差。
  2) 有限到期 CRR 二叉树价格随 T 增大向永久解收敛，报告相对误差。
  3) 从长寿命二叉树中直接读出不同剩余期限的自由边界，与 H* 对比。
  4) 共同随机数的策略对照：H* 阈值 / 深虚值 0.5K 阈值 / 持有到期，
     在同一批路径上比较贴现 payoff 的均值与配对差。
  5) 波动率与股息率敏感性：H*/K 和 V(S0) 怎么动。
"""
import os
import json
import math
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "perpetual-american-put-free-boundary"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261218
S0 = 100.0
K = 100.0
R = 0.05
Q = 0.0
SIG = 0.20


def beta_roots(r, q, sig):
    """0.5 sig^2 b^2 + (r-q-0.5sig^2) b - r = 0 的两个根。"""
    a = 0.5 * sig * sig
    b = r - q - 0.5 * sig * sig
    disc = b * b + 4.0 * a * r  # b^2 - 4*a*(-r)
    root = math.sqrt(disc)
    return (-b - root) / (2.0 * a), (-b + root) / (2.0 * a)


def put_boundary(r, q, sig, k=K):
    bm, _ = beta_roots(r, q, sig)
    return bm * k / (bm - 1.0), bm


def put_value(s, r, q, sig, k=K):
    h, bm = put_boundary(r, q, sig, k)
    if s <= h:
        return k - s
    return (k - h) * (s / h) ** bm


def crr_put(s0, k, t, r, q, sig, n):
    """CRR 美式看跌价格；返回 (price, 最后一层执行区域节点数)。"""
    dt = t / n
    u = math.exp(sig * math.sqrt(dt))
    d = 1.0 / u
    disc = math.exp(-r * dt)
    p = (math.exp((r - q) * dt) - d) / (u - d)
    j = np.arange(n + 1, dtype=float)
    s = s0 * np.power(u, j) * np.power(d, n - j)
    v = np.maximum(k - s, 0.0)
    exercise_nodes = 0
    for i in range(n - 1, -1, -1):
        cont = disc * (p * v[1:] + (1.0 - p) * v[:-1])
        payoff = k - s0 * np.power(u, np.arange(i + 1, dtype=float)) * np.power(
            d, i - np.arange(i + 1, dtype=float)
        )
        ex = payoff > cont
        if i == n // 2:
            exercise_nodes = int(np.count_nonzero(ex))
        v = np.maximum(payoff, cont)
    return float(v[0]), exercise_nodes


def crr_put_boundary(s0, k, t, r, q, sig, n, tau_target):
    """在剩余期限 tau_target 的时间片上，读出最大的执行节点 S。"""
    dt = t / n
    u = math.exp(sig * math.sqrt(dt))
    d = 1.0 / u
    disc = math.exp(-r * dt)
    p = (math.exp((r - q) * dt) - d) / (u - d)
    j = np.arange(n + 1, dtype=float)
    s = s0 * np.power(u, j) * np.power(d, n - j)
    v = np.maximum(k - s, 0.0)
    target_i = int(round((t - tau_target) / dt))
    answer = None
    for i in range(n - 1, -1, -1):
        cont = disc * (p * v[1:] + (1.0 - p) * v[:-1])
        idx = np.arange(i + 1, dtype=float)
        payoff = k - s0 * np.power(u, idx) * np.power(d, i - idx)
        if i == target_i:
            ex = payoff > cont
            if np.any(ex):
                answer = float(np.max(payoff_nodes(s0, u, d, i, idx[ex])))
            break
        v = np.maximum(payoff, cont)
    return answer


def payoff_nodes(s0, u, d, i, idx):
    return s0 * np.power(u, idx) * np.power(d, i - idx)


def simulate_paths(n_paths, years, steps, seed):
    """风险中性 GBM，返回 (S_tau 矩阵第一 hit 索引由策略函数处理, S_path末值)。"""
    rng = np.random.default_rng(seed)
    dt = years / steps
    drift = (R - Q - 0.5 * SIG * SIG) * dt
    vol = SIG * math.sqrt(dt)
    s = np.full(n_paths, S0)
    # 逐块推进；hitting 时间由调用方在每步检查
    for _ in range(steps):
        s *= np.exp(drift + vol * rng.standard_normal(n_paths))
        yield s.copy()


def exp1_closed_form():
    sigmas = [0.10, 0.15, 0.20, 0.30, 0.50]
    rows = {}
    for sg in sigmas:
        h, bm = put_boundary(R, Q, sg)
        val = put_value(S0, R, Q, sg)
        # PDE 残差：0.5 sig^2 S^2 V'' + (r-q) S V' - r V，取 S=1.5K
        s = 1.5 * K
        hstep = s * 1e-4
        v2 = (put_value(s + hstep, R, Q, sg) - 2.0 * put_value(s, R, Q, sg)
              + put_value(s - hstep, R, Q, sg)) / (hstep * hstep)
        v1 = (put_value(s + hstep, R, Q, sg) - put_value(s - hstep, R, Q, sg)) / (2.0 * hstep)
        pde_res = 0.5 * sg * sg * s * s * v2 + (R - Q) * s * v1 - R * put_value(s, R, Q, sg)
        smooth_res = bm * (K - h) / h + 1.0
        rows[str(sg)] = {
            "sigma": sg, "beta_minus": bm, "H": h, "H_over_K": h / K,
            "V_at_S100": val, "pde_resid": pde_res, "smooth_fit_resid": smooth_res,
        }
    return {
        "rows": rows,
        "max_abs_pde_resid": max(abs(v["pde_resid"]) for v in rows.values()),
        "max_abs_smooth_resid": max(abs(v["smooth_fit_resid"]) for v in rows.values()),
    }


def exp2_tree_price_convergence():
    h, _ = put_boundary(R, Q, SIG)
    perp = put_value(S0, R, Q, SIG)
    rows = {}
    # 固定时间步长 0.01 年：到期越长步数越多，上限 6000 步
    for t in [0.25, 1.0, 5.0, 20.0, 50.0]:
        n = min(6000, max(50, int(round(t / 0.01))))
        price, _ = crr_put(S0, K, t, R, Q, SIG, n)
        rows[str(t)] = {
            "T": t, "steps": n, "price": price, "perpetual": perp,
            "rel_error": (price - perp) / perp,
        }
    return {"analytic_H": h, "perpetual_price": perp, "rows": rows}


def exp3_tree_boundary():
    h, _ = put_boundary(R, Q, SIG)
    t, n = 50.0, 10000
    rows = {}
    for tau in [2.0, 5.0, 10.0, 20.0, 40.0]:
        b = crr_put_boundary(S0, K, t, R, Q, SIG, n, tau)
        rows[str(tau)] = {
            "tau": tau,
            "boundary": b,
            "analytic_H": h,
            "rel_error": None if b is None else (b - h) / h,
        }
    return {"tree_T": t, "tree_steps": n, "rows": rows}


def exp4_policy_comparison():
    """共同随机数：同一批路径上比较三种执行规则的贴现 payoff。"""
    n_paths = 40000
    years = 20.0
    steps = int(years * 52)  # 周度监控
    h_star, _ = put_boundary(R, Q, SIG)
    thresholds = {"boundary_H_star": h_star, "deep_50": 50.0}
    hit = {name: np.full(n_paths, -1, dtype=np.int32) for name in thresholds}
    s_at_hit = {name: np.zeros(n_paths) for name in thresholds}
    s_terminal = None
    for step, s in enumerate(simulate_paths(n_paths, years, steps, SEED)):
        for name, level in thresholds.items():
            newly = (hit[name] < 0) & (s <= level)
            hit[name][newly] = step
            s_at_hit[name][newly] = s[newly]
        s_terminal = s
    disc = math.exp(-R * years)
    term_payoff = np.maximum(K - s_terminal, 0.0) * disc
    rows = {}
    payoffs = {}
    for name, level in thresholds.items():
        idx = hit[name]
        exercised = idx >= 0
        tau = np.where(exercised, idx + 1, steps) / 52.0
        s_exec = np.where(exercised, s_at_hit[name], s_terminal)  # 首次穿越当刻真实 S
        p = np.where(exercised, np.exp(-R * tau) * (K - s_exec), term_payoff)
        payoffs[name] = p
        rows[name] = {
            "threshold": level,
            "exercise_prob": float(exercised.mean()),
            "mean_disc_payoff": float(p.mean()),
            "se": float(p.std(ddof=1) / math.sqrt(n_paths)),
        }
    payoffs["hold_to_T"] = term_payoff
    rows["hold_to_T"] = {
        "threshold": None,
        "exercise_prob": 0.0,
        "mean_disc_payoff": float(term_payoff.mean()),
        "se": float(term_payoff.std(ddof=1) / math.sqrt(n_paths)),
    }
    base = payoffs["boundary_H_star"]
    diffs = {}
    for name in ["deep_50", "hold_to_T"]:
        d = base - payoffs[name]
        diffs[name] = {
            "mean_pair_diff": float(d.mean()),
            "se_pair_diff": float(d.std(ddof=1) / math.sqrt(n_paths)),
            "t_stat": float(d.mean() / (d.std(ddof=1) / math.sqrt(n_paths))),
        }
    return {
        "n_paths": n_paths, "years": years, "steps": steps,
        "monitoring": "weekly", "analytic_perpetual_value": put_value(S0, R, Q, SIG),
        "rows": rows, "paired_vs_boundary": diffs,
    }


def exp5_sensitivity():
    sig_rows = {}
    for sg in [0.10, 0.15, 0.20, 0.30, 0.50]:
        h, bm = put_boundary(R, Q, sg)
        sig_rows[str(sg)] = {"sigma": sg, "H_over_K": h / K, "V": put_value(S0, R, Q, sg)}
    q_rows = {}
    for q in [0.0, 0.02, 0.05, 0.08, 0.10]:
        h, bm = put_boundary(R, q, SIG)
        q_rows[str(q)] = {"q": q, "H_over_K": h / K, "V": (K - h) * (S0 / h) ** bm}
    return {"sigma_rows": sig_rows, "q_rows": q_rows}


def make_figures(res):
    e1 = res["exp1_closed_form"]
    sigs = sorted(float(k) for k in e1["rows"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(sigs, [e1["rows"][str(s)]["H_over_K"] for s in sigs], "o-", color="#2f6fb0")
    axes[0].set_xlabel("sigma"); axes[0].set_ylabel("H*/K")
    axes[0].set_title("Higher vol => exercise deeper out of the money")
    axes[1].plot(sigs, [e1["rows"][str(s)]["V_at_S100"] for s in sigs], "s-", color="#b04a4a")
    axes[1].set_xlabel("sigma"); axes[1].set_ylabel("V(S0=100)")
    axes[1].set_title("Perpetual put value rises with vol")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_closed_form.png"), dpi=140)
    plt.close(fig)

    e2 = res["exp2_tree_price_convergence"]
    ts = sorted(float(k) for k in e2["rows"])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ts, [e2["rows"][str(t)]["price"] for t in ts], "o-", color="#2f6fb0", label="finite-T CRR")
    ax.axhline(e2["perpetual_price"], color="#b04a4a", ls="--", label="perpetual closed form")
    ax.set_xscale("log"); ax.set_xlabel("maturity T (years)"); ax.set_ylabel("put value at S=100")
    ax.set_title("Finite-maturity tree value converges slowly to the perpetual value")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_tree_price_convergence.png"), dpi=140)
    plt.close(fig)

    e3 = res["exp3_tree_boundary"]
    taus = sorted(float(k) for k in e3["rows"])
    fig, ax = plt.subplots(figsize=(9, 5))
    vals = [e3["rows"][str(t)]["boundary"] for t in taus]
    ax.plot(taus, vals, "o-", color="#2f6fb0", label="tree boundary")
    ax.axhline(e3["rows"][str(taus[0])]["analytic_H"], color="#b04a4a", ls="--", label="analytic H*")
    ax.set_xlabel("remaining time tau (years)"); ax.set_ylabel("early-exercise boundary")
    ax.set_title("Tree boundary at long tau approaches the analytic H*")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_tree_boundary.png"), dpi=140)
    plt.close(fig)

    e4 = res["exp4_policy_comparison"]
    names = list(e4["rows"])
    means = [e4["rows"][n]["mean_disc_payoff"] for n in names]
    ses = [e4["rows"][n]["se"] for n in names]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(names, means, yerr=ses, capsize=4, color=["#2f6fb0", "#b0702f", "#6a6a6a"])
    ax.axhline(e4["analytic_perpetual_value"], color="#b04a4a", ls="--", label="true perpetual value")
    ax.set_ylabel("mean discounted payoff"); ax.set_title("CRN policy comparison (error bars = 1 SE)")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_policy_comparison.png"), dpi=140)
    plt.close(fig)

    e5 = res["exp5_sensitivity"]
    s5 = sorted(float(k) for k in e5["sigma_rows"])
    q5 = sorted(float(k) for k in e5["q_rows"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(s5, [e5["sigma_rows"][str(s)]["H_over_K"] for s in s5], "o-", color="#2f6fb0")
    axes[0].set_xlabel("sigma"); axes[0].set_ylabel("H*/K")
    axes[0].set_title("Volatility sensitivity (q=0)")
    axes[1].plot(q5, [e5["q_rows"][str(q)]["H_over_K"] for q in q5], "s-", color="#b04a4a")
    axes[1].set_xlabel("dividend yield q"); axes[1].set_ylabel("H*/K")
    axes[1].set_title("Dividend sensitivity (sigma=20%)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_sensitivity.png"), dpi=140)
    plt.close(fig)


def main():
    res = {
        "exp1_closed_form": exp1_closed_form(),
        "exp2_tree_price_convergence": exp2_tree_price_convergence(),
        "exp3_tree_boundary": exp3_tree_boundary(),
        "exp4_policy_comparison": exp4_policy_comparison(),
        "exp5_sensitivity": exp5_sensitivity(),
    }
    make_figures(res)
    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
```

