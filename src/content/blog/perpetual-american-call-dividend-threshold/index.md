---
title: "永久美式看涨的提前行权阈值：只要股息不为零，永远别行权就是错的"
description: "特征方程正根 β 在 q=0 时恰为 1，此时永久看涨等于股价、永不提前行权；只要 q>0 阈值 H*=βK/(β−1) 就有限：q=0.1% 时 H/K=70.29，q=1% 时 7.32，q=5% 时 1.86，q=8% 时 1.44。r=5%、σ=20%、K=100、q=8% 时 H*=144.14、V(100)=13.38；5 年期树上 q=2% 就出现 213783 个提前执行节点，美式 22.03 高于欧式 22.01；树价 T=5 年 10.91（−18.4%）、T=50 年 13.36（−0.08%）；长端树边界 144.44 与解析值差 +0.2%；共同随机数下 H* 策略贴现 payoff 13.17，120 阈值 11.40、200 阈值 9.95、持有到期 3.55，配对 t 分别 24.8、30.8、94.9；σ 从 10% 升到 50% 阈值从 1.14K 升到 2.98K。"
publishDate: '2026-12-18T23:20:00Z'
tags:
  - 量化
  - 期权定价
  - 美式期权
  - 股息
  - 最优停止
language: zh
difficulty: advanced
image: /images/perpetual-american-call-dividend-threshold/fig1_threshold_vs_dividend.png
---

## 一、一条被讲错的交易常识

"美式看涨永远不该提前行权"是期权课里最常背的结论之一。它成立，但成立条件比大多数人记得的窄：只在无股息、且标的完全可按期交割的框架里才是严格定理。把到期日拉到无穷远，这条结论会露出一个很干净的例外——只要连续股息率 $q>0$，就存在一个有限的股价阈值，触及它时提前行权是最优的。

这不是抬杠。永续美式看涨可以看成一份永久的资本增值权：持有者不收股息，却要承担资金的机会成本。股息越高，留在期权里放弃的现金流越多，兑现的吸引力越大。本文用同一份脚本解出阈值，检查二叉树在何时真的出现提前执行，比较有限到期与永久解，并在共同随机数路径上量化"门槛定错"的损失。所有数字都来自脚本，没有手调。

还有一个容易被忽略的口径问题：所谓"提前行权划算"，比较的是立刻兑现 $S-K$ 与继续持有的风险中性期望，而不是与"卖出期权再买入股票"的某个主观方案比。后一种比较会引入交易成本与税负，那是另一个问题。本文始终在标准的无摩擦框架里讨论，这样阈值才能有唯一答案；把摩擦加进来之后，阈值会上移，但方向不会变。

两项实验互为镜像：看跌篇里波动率把执行线压低、股息也把执行线压低；看涨篇里波动率把执行线推高、股息却把执行线压低。同一个 $q$ 在两边方向相同（都让等待更贵），同一个 $\sigma$ 方向相反（收益在价格的不同一侧）。把这两篇一起读，比单独记任何一条口诀都更不容易搞混。

## 二、正根什么时候等于一

继续持有区里，永久看涨价值满足与看跌相同的常系数方程，只是解取正根 $\beta_+$：

$$
\tfrac12\sigma^2\beta^2+(r-q-\tfrac12\sigma^2)\beta-r=0
$$

把 $\beta=1$ 代进去，方程左边恰好等于 $-q$。所以 **$\beta_+=1$ 当且仅当 $q=0$**；此时 $V=S$，提前行权拿到 $S-K<S$，永远不划算。只要 $q>0$，就有 $\beta_+>1$，价值匹配与光滑贴合给出

$$
H^*=\frac{\beta_+}{\beta_+-1}K,\qquad V(S)=(H^*-K)(S/H^*)^{\beta_+},\ S<H^*
$$

以 $r=5\%$、$\sigma=20\%$、$K=100$、$q=8\%$ 为例，$\beta_+=3.2656$，$H^*=144.14$，$V(100)=13.38$。

![图1 阈值随股息率变化](/images/perpetual-american-call-dividend-threshold/fig1_threshold_vs_dividend.png)

真正有意思的是 $q$ 很小时的行为：$q=0.1\%$ 时 $H^*/K=70.29$（触发价 7029），$q=0.5\%$ 是 14.30，$q=1\%$ 是 7.32，$q=2\%$ 是 3.85，$q=5\%$ 是 1.86，$q=8\%$ 是 1.44，$q=12\%$ 降到 1.25。阈值随 $q\to0^+$ 发散，但发散得极快：股息率翻十倍（0.1%→1%），阈值从 70 倍行权价掉到 7 倍。所以"只要有点股息就该考虑行权"在数学上对，在交易上往往仍然遥不可及——这是理论正确与实务相关之间的差距，不该混为一谈。

## 三、二叉树里提前行权真的会出现吗

闭式解说了阈值存在，还得确认数值格式能在有限期限里看出它。我用 $T=5$ 年、1000 步的 CRR 树，逐节点统计"立即执行价值大于继续持有价值"的次数，并把美式价与 BS 欧式闭式解对照。

![图2 美式与欧式对照](/images/perpetual-american-call-dividend-threshold/fig2_american_vs_european.png)

$q=0$ 时提前执行节点数是 0，美式价 29.1343，欧式 29.1386，差 $-0.0043$。这点小差是 CRR 离散步数下的收敛误差，不是行权造成的；硬证据是节点计数为零。$q=2\%$ 时节点数升到 213783，美式 22.0254 高于欧式 22.0111；$q=8\%$ 时节点数 240932，美式 10.9159 高出欧式 8.0971 足足 2.82。注意 $q=2\%$ 在永久模型里的阈值是 385，远高于现价，但在 5 年树上已经出现大量执行节点——有限到期与永久期的边界行为不同，不能拿其中一个的结论直接套另一个。

## 四、有限到期要多久才逼近永久解

固定 $q=8\%$，把树从 1 年拉到 50 年，看 $S=100$ 的价格相对永久值 13.38 的误差：

$$
\varepsilon(T)=\frac{V_{tree}(T)-V_{\perp}}{V_{\perp}}
$$

![图3 树价向永久解收敛](/images/perpetual-american-call-dividend-threshold/fig3_finite_T_convergence.png)

1 年 6.53（$-51.2\%$）、5 年 10.91（$-18.4\%$）、20 年 13.13（$-1.81\%$）、50 年 13.36（$-0.08\%$）。方向和看跌篇一致，收敛同样缓慢。另外从 $T=50$ 年、10000 步的树上，在剩余 10 年的切片读出最小的执行节点是 144.44，与解析 $H^*=144.14$ 相差 $+0.21\%$——边界比价格更早稳定，但读数仍受晶格间距限制，不应过度解读小数位。

## 五、门槛定错，在共同路径上亏多少

用 4 万条周度监控、20 年的风险中性路径（$q=8\%$，固定种子），比较四种规则：触及 $H^*=144.14$ 行权、触及 120 行权、触及 200 行权、以及持有到期。四条规则共用相同路径，差值可以做配对 $t$ 检验。

![图4 四种执行规则损益对比](/images/perpetual-american-call-dividend-threshold/fig4_policy_comparison.png)

贴现 payoff 均值分别是 13.17、11.40、9.95、3.55，标准误 0.091、0.049、0.123、0.078。$H^*$ 相对 120 的配对差 1.77（t=24.8），相对 200 是 3.22（t=30.8），相对持有到期是 9.62（t=94.9）。两个"拍脑袋"的门槛都显著更差，但犯错方式不同：120 太浅，把太多上涨空间提前兑掉，触发概率高达 58.7%；200 太深，触发概率只有 13.5%，大量路径最后两手空空。$H^*$ 的触发概率 35.4%，正好落在中间。和看跌篇一样，$H^*$ 策略的 13.17 仍低于理论永久值 13.38，因为模拟只有 20 年且是周度监控，这是截断与离散化折扣，不是公式失效。

## 六、波动率把阈值往上推

最后扫波动率：$q=8\%$ 时 $\sigma$ 从 10% 升到 50%，$H^*/K$ 依次为 1.139、1.441、1.850、2.978，$V(100)$ 从 4.77 升到 38.25。

![图5 波动率与极小股息敏感性](/images/perpetual-american-call-dividend-threshold/fig5_sensitivity.png)

这个方向容易直觉反转：波动率越高，等待越有价值，所以触发价越高，与看跌篇"波动率高则执行线更低"恰好相反，原因是看涨的收益在上方、止损线也在上方。实务含义是：用历史波动率估计阈值时，波动率高估会让门槛过于遥远，白白错过本该兑现的行情；反过来低估波动率会让门槛偏低，在尚未真正充分上涨时就过早落袋。由于阈值对波动率的弹性在 10% 到 50% 之间从 1.14 倍行权价一路升到 2.98 倍，波动率输入上的一点点偏差，会被阈值放大成很不一样的执行纪律，这比期权价格本身的误差更值得关注。

需要强调的是，这里的"更优"是同一批路径上的期望差，并不意味着每一次都赢。阈值 120 的规则触发概率高、单笔兑现小，波动作风与 $H^*$ 完全不同；如果策略还有仓位约束或风险预算，均值最优未必等于效用最优。脚本给出的配对标准差能量化这种差异，但要不要接受它，取决于使用者的风险偏好，不能从期权公式里读出来。

## 七、结论与边界

把五组结果合起来：$\beta=1$ 只在 $q=0$ 成立，其余情形阈值有限且随 $q\to0$ 发散；5 年树上 $q=2\%$ 已出现大量提前执行节点；树价到 50 年才贴近永久解，边界则更早稳定在 144.44；共同随机数下 $H^*$ 显著优于浅门槛、深门槛与持有到期；波动率上升抬高阈值。全部结果基于常数 $r,q,\sigma$、连续股息与几何布朗运动，没有跳跃、随机股息、交易成本或税负；真实市场里这些都会移动阈值。可运行代码在下方，所有数字与图由它一次生成。

```python
# -*- coding: utf-8 -*-
"""永久美式看涨的提前行权阈值：股息率只要大于零，阈值就是有限值。

全部数字、5 张图与 results.json 的唯一来源，位于
public/images/perpetual-american-call-dividend-threshold/。
  1) 特征方程正根 beta_+：q=0 时恰为 1（H=∞，永不提前行权），q>0 时有限阈值。
  2) 二叉树检验：q=0 的美式看涨没有任何提前执行节点、与欧式价相同；q>0 则出现。
  3) 有限到期树价随 T 增大收敛到永久解，并读出长剩余期限的执行边界。
  4) 共同随机数策略对照：H* 阈值 / 120 阈值 / 200 阈值 / 持有到期。
  5) 波动率与极小股息率的敏感性：阈值怎么爆炸、怎么回落。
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
SLUG = "perpetual-american-call-dividend-threshold"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261218
S0 = 100.0
K = 100.0
R = 0.05
SIG = 0.20
Q_BASE = 0.08


def beta_roots(r, q, sig):
    a = 0.5 * sig * sig
    b = r - q - 0.5 * sig * sig
    disc = b * b + 4.0 * a * r
    root = math.sqrt(disc)
    return (-b - root) / (2.0 * a), (-b + root) / (2.0 * a)


def call_boundary(r, q, sig, k=K):
    """返回 (H, beta_plus)；q=0 时 H=None 表示永不提前行权。"""
    _, bp = beta_roots(r, q, sig)
    if q <= 0.0:
        return None, bp
    return bp * k / (bp - 1.0), bp


def call_value(s, r, q, sig, k=K):
    h, bp = call_boundary(r, q, sig, k)
    if h is None:
        return s  # q=0：永久看涨 = 标的价格，无提前行权收益
    if s >= h:
        return s - k
    return (h - k) * (s / h) ** bp


def crr_call(s0, k, t, r, q, sig, n, count_exercise=False):
    """CRR 美式看涨；返回 (price, 提前执行节点数)。"""
    dt = t / n
    u = math.exp(sig * math.sqrt(dt))
    d = 1.0 / u
    disc = math.exp(-r * dt)
    p = (math.exp((r - q) * dt) - d) / (u - d)
    j = np.arange(n + 1, dtype=float)
    s = s0 * np.power(u, j) * np.power(d, n - j)
    v = np.maximum(s - k, 0.0)
    ex_count = 0
    for i in range(n - 1, -1, -1):
        cont = disc * (p * v[1:] + (1.0 - p) * v[:-1])
        idx = np.arange(i + 1, dtype=float)
        payoff = s0 * np.power(u, idx) * np.power(d, i - idx) - k
        ex = payoff > cont
        if count_exercise:
            ex_count += int(np.count_nonzero(ex))
        v = np.maximum(np.maximum(payoff, 0.0), cont)
    return float(v[0]), ex_count


def european_call(s0, k, t, r, q, sig):
    from math import erf, sqrt, log, exp

    nd = lambda x: 0.5 * (1.0 + erf(x / sqrt(2.0)))
    v = sig * sqrt(t)
    d1 = (log(s0 / k) + (r - q + 0.5 * sig * sig) * t) / v
    d2 = d1 - v
    return s0 * exp(-q * t) * nd(d1) - k * exp(-r * t) * nd(d2)


def crr_call_boundary(s0, k, t, r, q, sig, n, tau_target):
    """在剩余期限 tau_target 的时间片读出最小的执行节点 S（看涨执行区在上方）。"""
    dt = t / n
    u = math.exp(sig * math.sqrt(dt))
    d = 1.0 / u
    disc = math.exp(-r * dt)
    p = (math.exp((r - q) * dt) - d) / (u - d)
    j = np.arange(n + 1, dtype=float)
    s = s0 * np.power(u, j) * np.power(d, n - j)
    v = np.maximum(s - k, 0.0)
    target_i = int(round((t - tau_target) / dt))
    answer = None
    for i in range(n - 1, -1, -1):
        cont = disc * (p * v[1:] + (1.0 - p) * v[:-1])
        idx = np.arange(i + 1, dtype=float)
        nodes = s0 * np.power(u, idx) * np.power(d, i - idx)
        payoff = nodes - k
        if i == target_i:
            ex = payoff > cont
            if np.any(ex):
                answer = float(np.min(nodes[ex]))
            break
        v = np.maximum(np.maximum(payoff, 0.0), cont)
    return answer


def simulate_paths(n_paths, years, steps, seed, q):
    rng = np.random.default_rng(seed)
    dt = years / steps
    drift = (R - q - 0.5 * SIG * SIG) * dt
    vol = SIG * math.sqrt(dt)
    s = np.full(n_paths, S0)
    for _ in range(steps):
        s *= np.exp(drift + vol * rng.standard_normal(n_paths))
        yield s.copy()


def exp1_root_condition():
    qs = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.08, 0.12]
    rows = {}
    for q in qs:
        h, bp = call_boundary(R, q, SIG)
        rows[str(q)] = {
            "q": q, "beta_plus": bp, "beta_minus_1": bp - 1.0,
            "H": h, "H_over_K": None if h is None else h / K,
            "V_at_S100": call_value(S0, R, q, SIG),
        }
    return {"rows": rows, "q_zero_gives_beta_one": abs(rows["0.0"]["beta_minus_1"]) < 1e-12}


def exp2_no_dividend_no_exercise():
    t, n = 5.0, 1000
    rows = {}
    for q in [0.0, 0.02, 0.08]:
        am, cnt = crr_call(S0, K, t, R, q, SIG, n, count_exercise=True)
        eu = european_call(S0, K, t, R, q, SIG)
        rows[str(q)] = {
            "q": q, "american": am, "european": eu,
            "am_minus_eu": am - eu, "early_exercise_nodes": cnt,
        }
    return {"T": t, "steps": n, "rows": rows}


def exp3_finite_T_convergence():
    q = Q_BASE
    perp = call_value(S0, R, q, SIG)
    h, _ = call_boundary(R, q, SIG)
    rows = {}
    for t in [1.0, 5.0, 20.0, 50.0]:
        n = min(8000, max(100, int(round(t / 0.01))))
        price, _ = crr_call(S0, K, t, R, q, SIG, n)
        rows[str(t)] = {
            "T": t, "steps": n, "price": price, "perpetual": perp,
            "rel_error": (price - perp) / perp,
        }
    t_long, n_long = 50.0, 10000
    b = crr_call_boundary(S0, K, t_long, R, q, SIG, n_long, 10.0)
    return {
        "q": q, "analytic_H": h, "perpetual_price": perp,
        "rows": rows, "tree_boundary_tau10": b,
        "boundary_rel_error": None if b is None else (b - h) / h,
        "boundary_tree_T": t_long, "boundary_tree_steps": n_long,
    }


def exp4_policy_comparison():
    q = Q_BASE
    n_paths = 40000
    years = 20.0
    steps = int(years * 52)
    h_star, _ = call_boundary(R, q, SIG)
    thresholds = {"boundary_H_star": h_star, "naive_120": 120.0, "naive_200": 200.0}
    hit = {name: np.full(n_paths, -1, dtype=np.int32) for name in thresholds}
    s_at_hit = {name: np.zeros(n_paths) for name in thresholds}
    s_terminal = None
    for step, s in enumerate(simulate_paths(n_paths, years, steps, SEED, q)):
        for name, level in thresholds.items():
            newly = (hit[name] < 0) & (s >= level)
            hit[name][newly] = step
            s_at_hit[name][newly] = s[newly]
        s_terminal = s
    term_payoff = np.exp(-R * years) * np.maximum(s_terminal - K, 0.0)
    rows, payoffs = {}, {}
    for name, level in thresholds.items():
        idx = hit[name]
        ex = idx >= 0
        tau = np.where(ex, idx + 1, steps) / 52.0
        s_exec = np.where(ex, s_at_hit[name], s_terminal)
        p = np.where(ex, np.exp(-R * tau) * (s_exec - K), term_payoff)
        payoffs[name] = p
        rows[name] = {
            "threshold": level, "exercise_prob": float(ex.mean()),
            "mean_disc_payoff": float(p.mean()),
            "se": float(p.std(ddof=1) / math.sqrt(n_paths)),
        }
    payoffs["hold_to_T"] = term_payoff
    rows["hold_to_T"] = {
        "threshold": None, "exercise_prob": 0.0,
        "mean_disc_payoff": float(term_payoff.mean()),
        "se": float(term_payoff.std(ddof=1) / math.sqrt(n_paths)),
    }
    base = payoffs["boundary_H_star"]
    diffs = {}
    for name in ["naive_120", "naive_200", "hold_to_T"]:
        d = base - payoffs[name]
        se = d.std(ddof=1) / math.sqrt(n_paths)
        diffs[name] = {
            "mean_pair_diff": float(d.mean()), "se_pair_diff": float(se),
            "t_stat": float(d.mean() / se),
        }
    return {
        "q": q, "n_paths": n_paths, "years": years, "steps": steps,
        "monitoring": "weekly", "analytic_perpetual_value": call_value(S0, R, q, SIG),
        "rows": rows, "paired_vs_boundary": diffs,
    }


def exp5_sensitivity():
    sig_rows = {}
    for sg in [0.10, 0.20, 0.30, 0.50]:
        h, bp = call_boundary(R, Q_BASE, sg)
        sig_rows[str(sg)] = {
            "sigma": sg, "H_over_K": h / K, "beta_plus": bp,
            "V": call_value(S0, R, Q_BASE, sg),
        }
    q_rows = {}
    for q in [0.001, 0.005, 0.01, 0.02, 0.04]:
        h, bp = call_boundary(R, q, SIG)
        q_rows[str(q)] = {"q": q, "H_over_K": h / K, "V": call_value(S0, R, q, SIG)}
    return {"sigma_rows": sig_rows, "q_rows": q_rows}


def make_figures(res):
    e1 = res["exp1_root_condition"]
    qs = sorted(float(k) for k in e1["rows"] if float(k) > 0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(qs, [e1["rows"][str(q)]["H_over_K"] for q in qs], "o-", color="#2f6fb0")
    axes[0].set_yscale("log"); axes[0].set_xlabel("dividend yield q"); axes[0].set_ylabel("H*/K (log)")
    axes[0].set_title("q -> 0 sends the exercise threshold to infinity")
    axes[1].plot(sorted(float(k) for k in e1["rows"]),
                 [e1["rows"][str(q)]["V_at_S100"] for q in sorted(float(k) for k in e1["rows"])],
                 "s-", color="#b04a4a")
    axes[1].set_xlabel("dividend yield q"); axes[1].set_ylabel("V(S0=100)")
    axes[1].set_title("More dividend => lower call value")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_threshold_vs_dividend.png"), dpi=140)
    plt.close(fig)

    e2 = res["exp2_no_dividend_no_exercise"]
    keys = sorted(float(k) for k in e2["rows"])
    fig, ax = plt.subplots(figsize=(9, 5))
    xs = np.arange(len(keys))
    ax.bar(xs - 0.18, [e2["rows"][str(q)]["american"] for q in keys], 0.36,
           color="#2f6fb0", label="American (tree)")
    ax.bar(xs + 0.18, [e2["rows"][str(q)]["european"] for q in keys], 0.36,
           color="#b04a4a", label="European (closed form)")
    ax.set_xticks(xs); ax.set_xticklabels([f"q={q:g}" for q in keys])
    ax.set_ylabel("call value"); ax.set_title(f"T={e2['T']}y: q=0 never exercises early")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_american_vs_european.png"), dpi=140)
    plt.close(fig)

    e3 = res["exp3_finite_T_convergence"]
    ts = sorted(float(k) for k in e3["rows"])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ts, [e3["rows"][str(t)]["price"] for t in ts], "o-", color="#2f6fb0", label="finite-T CRR")
    ax.axhline(e3["perpetual_price"], color="#b04a4a", ls="--", label="perpetual closed form")
    ax.set_xscale("log"); ax.set_xlabel("maturity T (years)"); ax.set_ylabel("call value at S=100")
    ax.set_title("Finite-maturity tree value converges to the perpetual value")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_finite_T_convergence.png"), dpi=140)
    plt.close(fig)

    e4 = res["exp4_policy_comparison"]
    names = list(e4["rows"])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(names, [e4["rows"][n]["mean_disc_payoff"] for n in names],
           yerr=[e4["rows"][n]["se"] for n in names], capsize=4,
           color=["#2f6fb0", "#b0702f", "#b0702f", "#6a6a6a"])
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
    axes[0].set_title("Higher vol => higher exercise threshold (q=8%)")
    axes[1].plot(q5, [e5["q_rows"][str(q)]["H_over_K"] for q in q5], "s-", color="#b04a4a")
    axes[1].set_xlabel("small dividend yield q"); axes[1].set_ylabel("H*/K")
    axes[1].set_title("Even q=0.1% gives a huge threshold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_sensitivity.png"), dpi=140)
    plt.close(fig)


def main():
    res = {
        "exp1_root_condition": exp1_root_condition(),
        "exp2_no_dividend_no_exercise": exp2_no_dividend_no_exercise(),
        "exp3_finite_T_convergence": exp3_finite_T_convergence(),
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

