# -*- coding: utf-8 -*-
"""储能实物期权实验的唯一数值来源：均值回复电价、动态规划上界、因果阈值策略、
一步前瞻策略、效率与循环成本敏感性、价格波动对等待价值的影响。
运行会现场生成数据、画 5 张图到 public/images/battery-storage-real-option-switching/
并写 results.json。"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 20261130
T = 480
N_TEST = 80
N_TRAIN = 80
CAP = 10
PHI = 0.965
SIGMA = 0.075
BASE_LOG = np.log(60.0)
ETA = 0.92
CYCLE = 1.5
_OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "public", "images", "battery-storage-real-option-switching")
os.makedirs(_OUT, exist_ok=True)


def seasonal(t):
    return 0.24 * np.cos(2.0 * np.pi * (t % 24 - 18.0) / 24.0)


def simulate(n, sigma=SIGMA, seed=SEED):
    rg = np.random.default_rng(seed)
    x = np.zeros(n)
    p = np.empty((T, n))
    state = np.empty((T, n))
    for t in range(T):
        x = PHI * x + sigma * rg.standard_normal(n)
        p[t] = np.exp(BASE_LOG + seasonal(t) + x)
        state[t] = x
    return p, state


def dp_value(path, eta=ETA, cycle=CYCLE):
    dp = np.zeros(CAP + 1)
    for t in range(T - 1, -1, -1):
        p = path[t]
        hold = dp.copy()
        charge = -p / eta - cycle + np.r_[dp[1:], -1e12]
        discharge = p * eta - cycle + np.r_[-1e12, dp[:-1]]
        dp = np.maximum.reduce((hold, charge, discharge))
    return float(dp[CAP // 2])


def threshold_profit(path, lo, hi, eta=ETA, cycle=CYCLE):
    s = CAP // 2
    total = 0.0
    for p in path:
        if p <= lo and s < CAP:
            total += -p / eta - cycle
            s += 1
        elif p >= hi and s > 0:
            total += p * eta - cycle
            s -= 1
    return total


def forecast_policy(path, state, eta=ETA, cycle=CYCLE, sigma=SIGMA, horizon=8):
    """因果滚动策略：只用当前价格与 OU 条件预测的未来 8 小时价格做有限期 DP。"""
    s = CAP // 2
    total = 0.0
    for t, p_now in enumerate(path):
        x = state[t]
        forecast = np.empty(horizon)
        for h in range(horizon):
            x = PHI * x
            forecast[h] = np.exp(BASE_LOG + seasonal(t + h + 1) + x + 0.5 * sigma ** 2)
        dp = np.arange(CAP + 1, dtype=float) * float(np.median(forecast))
        for h in range(horizon - 1, -1, -1):
            pf = forecast[h]
            dp = np.maximum.reduce((
                dp,
                -pf / eta - cycle + np.r_[dp[1:], -1e12],
                pf * eta - cycle + np.r_[-1e12, dp[:-1]],
            ))
        c = dp[s + 1] - p_now / eta - cycle if s < CAP else -1e12
        d = dp[s - 1] + p_now * eta - cycle if s > 0 else -1e12
        a = max(0, c, d)
        if a == c and c > 0:
            total += -p_now / eta - cycle
            s += 1
        elif a == d and d > 0:
            total += p_now * eta - cycle
            s -= 1
    return total


def exp1():
    p, state = simulate(3, seed=SEED)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i in range(3):
        ax.plot(p[:, i], lw=0.8, alpha=0.85, label=f"Path {i + 1}")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Price (EUR/MWh)")
    ax.set_title("Mean-reverting hourly electricity price")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_price_paths.png"), dpi=150)
    plt.close(fig)
    p_all, x_all = simulate(200, seed=SEED + 1)
    return {
        "mean_price": float(p_all.mean()), "sd_price": float(p_all.std(ddof=1)),
        "q05": float(np.quantile(p_all, 0.05)), "q95": float(np.quantile(p_all, 0.95)),
        "log_lag1": float(np.corrcoef(x_all[:-1].ravel(), x_all[1:].ravel())[0, 1]),
        "theory_lag1": PHI,
    }


def exp2():
    p_train, x_train = simulate(N_TRAIN, seed=SEED + 2)
    lo_grid = np.quantile(p_train, np.linspace(0.05, 0.45, 9))
    hi_grid = np.quantile(p_train, np.linspace(0.55, 0.95, 9))
    scores = np.zeros((len(lo_grid), len(hi_grid)))
    for i, lo in enumerate(lo_grid):
        for j, hi in enumerate(hi_grid):
            scores[i, j] = np.mean([threshold_profit(p_train[:, k], lo, hi)
                                    for k in range(N_TRAIN)])
    bi, bj = np.unravel_index(np.argmax(scores), scores.shape)
    best_lo, best_hi = float(lo_grid[bi]), float(hi_grid[bj])
    p_test, x_test = simulate(N_TEST, seed=SEED + 3)
    test_profit = np.array([threshold_profit(p_test[:, k], best_lo, best_hi)
                            for k in range(N_TEST)])
    fig, ax = plt.subplots(figsize=(7, 4.4))
    im = ax.imshow(scores, origin="lower", aspect="auto", cmap="YlGnBu")
    ax.set_xticks(range(len(hi_grid)), [f"{v:.0f}" for v in hi_grid], rotation=45)
    ax.set_yticks(range(len(lo_grid)), [f"{v:.0f}" for v in lo_grid])
    ax.set_xlabel("Discharge threshold (EUR/MWh)")
    ax.set_ylabel("Charge threshold (EUR/MWh)")
    ax.set_title("Training-grid profit for the threshold rule")
    fig.colorbar(im, ax=ax, label="Mean profit (EUR)")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_threshold_grid.png"), dpi=150)
    plt.close(fig)
    return {"best_lo": best_lo, "best_hi": best_hi,
            "train_profit": float(scores[bi, bj]),
            "test_profit": float(test_profit.mean())}


def exp3():
    p_test, x_test = simulate(N_TEST, seed=SEED + 3)
    cal = exp2()
    lo, hi = cal["best_lo"], cal["best_hi"]
    th = np.array([threshold_profit(p_test[:, k], lo, hi) for k in range(N_TEST)])
    la = np.array([forecast_policy(p_test[:, k], x_test[:, k]) for k in range(N_TEST)])
    fp = np.array([dp_value(p_test[:, k]) for k in range(N_TEST)])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = 28
    ax.hist(th, bins=bins, alpha=0.65, color="#7fa6c4", label="Threshold")
    ax.hist(la, bins=bins, alpha=0.65, color="#e0a45c", label="Rolling DP forecast")
    ax.hist(fp, bins=bins, histtype="step", lw=1.7, color="#4b4b4b", label="Perfect foresight")
    ax.set_xlabel("Profit per 20-day path (EUR)")
    ax.set_ylabel("Count")
    ax.set_title("Causal policies vs the perfect-foresight bound")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_policy_profits.png"), dpi=150)
    plt.close(fig)
    return {
        "threshold_mean": float(th.mean()), "forecast_mean": float(la.mean()),
        "foresight_mean": float(fp.mean()),
        "forecast_gain": float((la - th).mean()),
        "forecast_win_rate": float(np.mean(la > th)),
        "foresight_gap": float((fp - la).mean()),
        "threshold_gap": float((fp - th).mean()),
        "causal_capture": float(la.mean() / fp.mean()),
        "threshold_capture": float(th.mean() / fp.mean()),
    }


def exp4():
    p_test, x_test = simulate(60, seed=SEED + 4)
    lo, hi = exp2()["best_lo"], exp2()["best_hi"]
    etas = [0.84, 0.88, 0.92, 0.96, 0.99]
    cycles = [0.0, 1.5, 3.0, 5.0]
    gains = np.zeros((len(etas), len(cycles)))
    for i, eta in enumerate(etas):
        for j, cyc in enumerate(cycles):
            th = np.array([threshold_profit(p_test[:, k], lo, hi, eta, cyc)
                           for k in range(40)])
            la = np.array([forecast_policy(p_test[:, k], x_test[:, k], eta, cyc)
                           for k in range(40)])
            gains[i, j] = float((la - th).mean())
    fig, ax = plt.subplots(figsize=(7, 4.4))
    im = ax.imshow(gains, origin="lower", aspect="auto", cmap="RdYlGn",
                   vmin=-max(abs(gains.min()), abs(gains.max())),
                   vmax=max(abs(gains.min()), abs(gains.max())))
    ax.set_xticks(range(len(cycles)), [str(v) for v in cycles])
    ax.set_yticks(range(len(etas)), [str(v) for v in etas])
    ax.set_xlabel("Cycle cost (EUR/MWh)")
    ax.set_ylabel("Round-trip efficiency")
    ax.set_title("Lookahead advantage over the calibrated threshold")
    fig.colorbar(im, ax=ax, label="Mean profit gain (EUR)")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_efficiency_cost_grid.png"), dpi=150)
    plt.close(fig)
    return {"etas": etas, "cycles": cycles, "gains": gains.tolist(),
            "max_gain": float(gains.max()), "min_gain": float(gains.min()),
            "negative_cells": int(np.sum(gains < 0))}


def exp5():
    scales = [0.5, 1.0, 1.5, 2.0]
    gaps, causal, profits = [], [], []
    for sc in scales:
        p, x = simulate(60, sigma=SIGMA * sc, seed=SEED + 5)
        la = np.array([forecast_policy(p[:, k], x[:, k], sigma=SIGMA * sc)
                       for k in range(40)])
        fp = np.array([dp_value(p[:, k]) for k in range(40)])
        gaps.append(float((fp - la).mean()))
        causal.append(float(la.mean()))
        profits.append(float(fp.mean()))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(scales, gaps, "o-", color="#b03a3a", label="Foresight - causal DP")
    ax.plot(scales, causal, "s--", color="#3b6ea8", label="Causal DP profit")
    ax.set_xlabel("Volatility multiplier")
    ax.set_ylabel("EUR per path")
    ax.set_title("Waiting value vs price volatility")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_volatility_waiting_value.png"), dpi=150)
    plt.close(fig)
    return {"scales": scales, "foresight_gap": gaps, "causal_profit": causal,
            "foresight_profit": profits}


def main():
    results = {
        "price_process": exp1(),
        "threshold_calibration": exp2(),
        "policy_comparison": exp3(),
        "efficiency_cost": exp4(),
        "volatility_waiting": exp5(),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
