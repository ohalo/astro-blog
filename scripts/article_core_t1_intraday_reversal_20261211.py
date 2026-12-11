# -*- coding: utf-8 -*-
"""A 股 T+1 下的日内反转可执行性：名义 T+0 收益 vs 真正能落地的隔夜反转。

自包含：numpy/matplotlib 即可运行。所有数字来自固定种子 20261211 的真实蒙特卡洛。
数据生成含两层反转：日内 r_pm=-theta_intra*r_am（T+0 才能抓），
隔夜 r_on[t+1]=-theta_on*(当日全天收益)（T+1 尾盘建仓次日开盘平可抓）。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np

SEED = 20261211
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "t-plus-one-intraday-reversal-backtest")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"

T_DAYS, N_STOCK = 500, 60
MU_AM, SIG_AM = 0.0002, 0.012
SIG_PM = 0.010
MU_ON, SIG_ON = 0.0001, 0.008
THETA_INTRA = 0.18
THETA_ON = 0.06
COST = 0.0005  # 单边 5bp（佣金+冲击）


def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        v = float(v)
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def make_data(seed=SEED, theta_intra=THETA_INTRA, theta_on=THETA_ON):
    rng = np.random.default_rng(seed)
    r_am = rng.normal(MU_AM, SIG_AM, (T_DAYS, N_STOCK))
    r_pm = -theta_intra * (r_am - MU_AM) + rng.normal(0, SIG_PM, (T_DAYS, N_STOCK))
    # 隔夜反转：今天全天跌得多的，明早开盘反弹（T+1 尾盘建仓可抓）
    r_day = r_am + r_pm
    r_on = np.zeros((T_DAYS, N_STOCK))
    r_on[1:] = -theta_on * (r_day[:-1] - r_day[:-1].mean(axis=1, keepdims=True)) \
        + rng.normal(MU_ON, SIG_ON, (T_DAYS - 1, N_STOCK))
    r_on[0] = rng.normal(MU_ON, SIG_ON, N_STOCK)
    return r_am, r_pm, r_on


def ols_beta(x, y):
    x = x - x.mean()
    y = y - y.mean()
    beta = float((x @ y) / (x @ x))
    resid = y - beta * x
    se = float(np.sqrt((resid @ resid) / (len(x) - 2) / (x @ x)))
    return beta, se, beta / se


def strategy_returns(r_am, r_pm, r_on, k=10, cost=COST):
    """四种策略的日收益序列（等权、只做多跌幅最大的 k 只，A 股不含做空）。"""
    n = T_DAYS
    # T+0 名义（不可执行）：t 日午盘按上午跌幅选股，收盘平
    nominal = np.zeros(n)
    for t in range(n):
        losers = np.argsort(r_am[t])[:k]
        nominal[t] = r_pm[t, losers].mean() - 2 * cost
    # T+1 隔夜（可执行）：t 日尾盘按全天跌幅选股，t+1 开盘平
    overnight = np.zeros(n)
    for t in range(n - 1):
        losers = np.argsort(r_am[t] + r_pm[t])[:k]
        overnight[t + 1] = r_on[t + 1, losers].mean() - 2 * cost
    # T+1 次日平（可执行但信号过期）：t 日尾盘按上午跌幅选股，t+1 收盘平
    t1_stale = np.zeros(n)
    for t in range(n - 1):
        losers = np.argsort(r_am[t])[:k]
        t1_stale[t + 1] = (r_am[t + 1, losers] + r_pm[t + 1, losers]).mean() - 2 * cost
    # 市场基准（等权持有全池）
    bench = (r_am + r_pm).mean(axis=1)
    return nominal, overnight, t1_stale, bench


def stats(r):
    r = np.asarray(r)
    r = r[np.isfinite(r)]
    mu = float(r.mean())
    sd = float(r.std(ddof=1))
    sharpe = mu / sd * np.sqrt(252) if sd > 0 else 0.0
    cum = float(np.prod(1 + r) - 1)
    return {"mean": mu, "std": sd, "sharpe": sharpe, "cum": cum,
            "win": float(np.mean(r > 0))}


def main():
    rng = np.random.default_rng(SEED)
    res = {}
    r_am, r_pm, r_on = make_data()

    # ---- 实验 1：两层反转强度的回归估计 ----
    beta_pm, se_pm, t_pm = ols_beta(r_am.ravel(), r_pm.ravel())
    r_day = r_am + r_pm
    beta_on, se_on, t_on = ols_beta(r_day[:-1].ravel(), r_on[1:].ravel())
    res["exp1_signal"] = {"beta_pm": beta_pm, "se_pm": se_pm, "t_pm": t_pm,
                          "beta_on": beta_on, "se_on": se_on, "t_on": t_on,
                          "true_intra": THETA_INTRA, "true_on": THETA_ON}

    # ---- 实验 2：四策略对比（k=10，成本 5bp） ----
    nom, ovn, stale, bench = strategy_returns(r_am, r_pm, r_on, k=10, cost=COST)
    res["exp2_strategies"] = {"nominal": stats(nom), "overnight": stats(ovn),
                              "t1_stale": stats(stale), "benchmark": stats(bench)}

    # ---- 实验 3：成本扫描（名义 vs 隔夜 vs 过期） ----
    rows3 = []
    for c in [0.0, 0.0002, 0.0005, 0.0010, 0.0020]:
        n, o, s, _ = strategy_returns(r_am, r_pm, r_on, k=10, cost=c)
        rows3.append({"cost_bp": c * 10000,
                      "nominal_sharpe": stats(n)["sharpe"],
                      "overnight_sharpe": stats(o)["sharpe"],
                      "stale_sharpe": stats(s)["sharpe"]})
    res["exp3_cost"] = rows3

    # ---- 实验 4：持仓数 k 扫描 ----
    rows4 = []
    for k in [1, 3, 5, 10, 20, 40]:
        n, o, s, _ = strategy_returns(r_am, r_pm, r_on, k=k, cost=COST)
        rows4.append({"k": k, "nominal_sharpe": stats(n)["sharpe"],
                      "overnight_sharpe": stats(o)["sharpe"],
                      "stale_sharpe": stats(s)["sharpe"],
                      "overnight_mean_bp": stats(o)["mean"] * 10000})
    res["exp4_k"] = rows4

    # ---- 实验 5：反转信号的多日衰减（滞后 h 天） ----
    rows5 = []
    for h in [0, 1, 2, 3, 5, 10]:
        if h == 0:
            x, y = r_day.ravel(), r_on.ravel()
        else:
            x = r_day[:-h].ravel()
            y = r_on[h:].ravel()
        b, se, t = ols_beta(x, y)
        rows5.append({"lag": h, "beta": b, "t": t})
    res["exp5_decay"] = rows5

    # ---- 实验 6：反转强度参数扫描（名义/可执行 sharpe 如何变） ----
    rows6 = []
    for tie, ton in [(0.0, 0.0), (0.08, 0.03), (0.18, 0.06), (0.30, 0.12), (0.45, 0.05)]:
        ra, rp, ro = make_data(theta_intra=tie, theta_on=ton)
        n, o, s, _ = strategy_returns(ra, rp, ro, k=10, cost=COST)
        rows6.append({"theta_intra": tie, "theta_on": ton,
                      "nominal_sharpe": stats(n)["sharpe"],
                      "overnight_sharpe": stats(o)["sharpe"],
                      "gap": stats(n)["sharpe"] - stats(o)["sharpe"]})
    res["exp6_regime"] = rows6

    # ---- 图 1：两层反转散点 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    idx = rng.choice(r_am.size, 3000, replace=False)
    axes[0].scatter(r_am.ravel()[idx], r_pm.ravel()[idx], s=6, alpha=0.3, color=BLUE)
    xs = np.linspace(r_am.min(), r_am.max(), 50)
    axes[0].plot(xs, beta_pm * xs, color=RED, lw=2,
                 label=f"β={beta_pm:.3f}（真 −{THETA_INTRA}）")
    axes[0].set_xlabel("上午收益 r_am")
    axes[0].set_ylabel("下午收益 r_pm")
    axes[0].set_title(f"图1a 日内反转：t={t_pm:.1f}")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.2)
    axes[1].scatter(r_day[:-1].ravel()[idx % (r_day[:-1].size)],
                    r_on[1:].ravel()[idx % (r_on[1:].size)], s=6, alpha=0.3, color=GREEN)
    xs2 = np.linspace(r_day.min(), r_day.max(), 50)
    axes[1].plot(xs2, beta_on * xs2, color=ORANGE, lw=2,
                 label=f"β={beta_on:.3f}（真 −{THETA_ON}）")
    axes[1].set_xlabel("当日全天收益 r_day")
    axes[1].set_ylabel("次日隔夜收益 r_on")
    axes[1].set_title(f"图1b 隔夜反转：t={t_on:.1f}")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_two_reversals.png"), dpi=140)
    plt.close(fig)

    # ---- 图 2：四策略累计净值 ----
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for r, lab, col in [(nom, "T+0 名义（当日不可执行）", RED),
                        (ovn, "T+1 隔夜（可执行）", GREEN),
                        (stale, "T+1 信号过期（可执行）", ORANGE),
                        (bench, "等权持有基准", BLUE)]:
        cum = np.cumprod(1 + r)
        ax.plot(cum, label=lab, color=col, lw=1.6)
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.set_xlabel("交易日")
    ax.set_ylabel("累计净值（成本 5bp/边）")
    ax.set_title("图2 名义收益遥遥领先，但 T+0 那条线根本执行不了")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_equity_curves.png"), dpi=140)
    plt.close(fig)

    # ---- 图 3：成本扫描 ----
    fig, ax = plt.subplots(figsize=(9, 5))
    cs = [r["cost_bp"] for r in rows3]
    ax.plot(cs, [r["nominal_sharpe"] for r in rows3], "o-", color=RED, label="T+0 名义")
    ax.plot(cs, [r["overnight_sharpe"] for r in rows3], "s-", color=GREEN, label="T+1 隔夜")
    ax.plot(cs, [r["stale_sharpe"] for r in rows3], "^--", color=ORANGE, label="T+1 过期信号")
    ax.axhline(0, color="gray", lw=1)
    ax.set_xlabel("单边成本（基点）")
    ax.set_ylabel("年化 Sharpe")
    ax.set_title("图3 成本上升时隔夜策略先翻负")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_cost_scan.png"), dpi=140)
    plt.close(fig)

    # ---- 图 4：k 扫描 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ks = [r["k"] for r in rows4]
    axes[0].plot(ks, [r["nominal_sharpe"] for r in rows4], "o-", color=RED, label="T+0 名义")
    axes[0].plot(ks, [r["overnight_sharpe"] for r in rows4], "s-", color=GREEN, label="T+1 隔夜")
    axes[0].plot(ks, [r["stale_sharpe"] for r in rows4], "^--", color=ORANGE, label="T+1 过期")
    axes[0].set_xlabel("持仓股票数 k")
    axes[0].set_ylabel("年化 Sharpe")
    axes[0].set_title("图4a 持仓越集中，名义 Sharpe 越高")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.2)
    axes[1].bar([str(k) for k in ks], [r["overnight_mean_bp"] for r in rows4], color=GREEN)
    axes[1].set_xlabel("持仓股票数 k")
    axes[1].set_ylabel("隔夜策略日均收益（基点）")
    axes[1].set_title("图4b 可执行策略的收益被成本吃掉")
    axes[1].grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_k_scan.png"), dpi=140)
    plt.close(fig)

    # ---- 图 5：衰减 + 参数扫描 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    lags = [r["lag"] for r in rows5]
    axes[0].plot(lags, [r["beta"] for r in rows5], "o-", color=BLUE)
    axes[0].axhline(0, color="gray", lw=1)
    axes[0].set_xlabel("滞后天数 h")
    axes[0].set_ylabel("隔夜回归 β")
    axes[0].set_title("图5a 反转信号隔夜后迅速衰减")
    axes[0].grid(alpha=0.2)
    labels = [f"{r['theta_intra']:.2f}/{r['theta_on']:.2f}" for r in rows6]
    x = np.arange(len(labels))
    axes[1].bar(x - 0.18, [r["nominal_sharpe"] for r in rows6], 0.36,
                color=RED, label="T+0 名义")
    axes[1].bar(x + 0.18, [r["overnight_sharpe"] for r in rows6], 0.36,
                color=GREEN, label="T+1 隔夜")
    axes[1].set_xticks(x, labels)
    axes[1].set_xlabel("(日内反转, 隔夜反转) 真参数")
    axes[1].set_ylabel("年化 Sharpe")
    axes[1].set_title("图5b 名义与可执行的差距随结构变化")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_decay_regime.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
