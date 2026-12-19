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
