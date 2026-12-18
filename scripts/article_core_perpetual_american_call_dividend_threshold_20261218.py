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
