# -*- coding: utf-8 -*-
"""天气指数期权实验的唯一数值来源：季节均值回复温度路径、HDD/CDD 累积指数、
正态近似对照、持续性误设、暖冬情景与短样本估计误差。运行会现场生成数据、
画 5 张图到 public/images/weather-hdd-cdd-seasonal-option/ 并写 results.json。"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 20261130
BASE = 10.0
AMP = 12.0
PHASE = 15.0
PHI = 0.78
SIGMA = 2.6
RATE = 0.03
WINTER = np.concatenate([np.arange(304, 365), np.arange(0, 90)])
SUMMER = np.arange(151, 273)
_OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "public", "images", "weather-hdd-cdd-seasonal-option")
os.makedirs(_OUT, exist_ok=True)


def seasonal(day):
    return BASE - AMP * np.cos(2.0 * np.pi * (day - PHASE) / 365.0)


def draw_days(days, n, phi=PHI, sigma=SIGMA, warm=0.0, seed=SEED):
    rg = np.random.default_rng(seed)
    x = np.zeros(n)
    out = np.empty((len(days), n))
    for i, d in enumerate(days):
        x = phi * x + sigma * rg.standard_normal(n)
        out[i] = seasonal(d) + warm + x
    return out


def normal_price(mean, sd, strike, tau):
    # sd 是到期指数分布的标准差（已含时间维度），不能再乘 sqrt(tau)
    d = (mean - strike) / sd
    return np.exp(-RATE * tau) * ((mean - strike) * _ndtr(d) + sd * _npdf(d))


def _npdf(x):
    return np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)


def _ndtr(x):
    return 0.5 * (1.0 + np.vectorize(_erf)(x / np.sqrt(2.0)))


def _erf(x):
    from math import erf
    return erf(float(x))


def mc_price(index, strike, tau):
    return float(np.exp(-RATE * tau) * np.mean(np.maximum(index - strike, 0.0)))


def exp1():
    days = np.arange(365)
    path = draw_days(days, 1, seed=SEED)[:, 0]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(days, path, lw=1.0, color="#3b6ea8", label="Simulated temperature")
    ax.plot(days, seasonal(days), lw=1.8, color="#d98b3a", label="Seasonal mean")
    ax.axhline(BASE, color="#888888", ls="--", lw=1)
    ax.set_xlabel("Day of year")
    ax.set_ylabel("Temperature (C)")
    ax.set_title("Seasonal mean-reverting temperature process")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_temperature_season.png"), dpi=150)
    plt.close(fig)
    resid = path - seasonal(days)
    ac1 = float(np.corrcoef(resid[:-1], resid[1:])[0, 1])
    return {
        "summer_mean": float(np.mean(seasonal(SUMMER))),
        "winter_mean": float(np.mean(seasonal(WINTER))),
        "resid_sd": float(np.std(resid, ddof=1)),
        "resid_lag1": ac1,
        "theoretical_sd": float(SIGMA / np.sqrt(1 - PHI ** 2)),
        "theory_lag1": PHI,
    }


def exp2():
    temps = draw_days(WINTER, 50000, seed=SEED + 1)
    hdd = np.maximum(18.0 - temps, 0.0).sum(axis=0)
    mean, sd = float(hdd.mean()), float(hdd.std(ddof=1))
    skew = float(np.mean(((hdd - mean) / sd) ** 3))
    kurt = float(np.mean(((hdd - mean) / sd) ** 4) - 3.0)
    summer = draw_days(SUMMER, 50000, seed=SEED + 3)
    cdd = np.maximum(summer - 18.0, 0.0).sum(axis=0)
    cmean, csd = float(cdd.mean()), float(cdd.std(ddof=1))
    cskew = float(np.mean(((cdd - cmean) / csd) ** 3))
    ckurt = float(np.mean(((cdd - cmean) / csd) ** 4) - 3.0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    axes[0].hist(hdd, bins=70, density=True, color="#8ba9c8", alpha=0.75,
                 label="OU winter HDD")
    xs = np.linspace(mean - 4 * sd, mean + 4 * sd, 200)
    axes[0].plot(xs, _npdf((xs - mean) / sd) / sd, color="#b03a3a", lw=1.6,
                 label="Matched normal")
    axes[0].set_xlabel("Winter HDD index")
    axes[0].set_title("HDD distribution")
    axes[0].legend(frameon=False)
    axes[1].hist(cdd, bins=70, density=True, color="#a8c6a1", alpha=0.75,
                 label="OU summer CDD")
    xs2 = np.linspace(cmean - 4 * csd, cmean + 4 * csd, 200)
    axes[1].plot(xs2, _npdf((xs2 - cmean) / csd) / csd, color="#b03a3a", lw=1.6,
                 label="Matched normal")
    axes[1].set_xlabel("Summer CDD index")
    axes[1].set_title("CDD distribution")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.set_ylabel("Density")
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_hdd_distribution.png"), dpi=150)
    plt.close(fig)
    return {
        "mean": mean, "sd": sd, "skew": skew, "excess_kurtosis": kurt,
        "q01": float(np.quantile(hdd, 0.01)),
        "q99": float(np.quantile(hdd, 0.99)),
        "normal_q01": float(mean - 2.326347874 * sd),
        "normal_q99": float(mean + 2.326347874 * sd),
        "cdd_mean": cmean, "cdd_sd": csd, "cdd_skew": cskew,
        "cdd_excess_kurtosis": ckurt,
        "cdd_q99": float(np.quantile(cdd, 0.99)),
        "cdd_normal_q99": float(cmean + 2.326347874 * csd),
    }


def exp3():
    temps = draw_days(WINTER, 50000, seed=SEED + 1)
    hdd = np.maximum(18.0 - temps, 0.0).sum(axis=0)
    mean, sd = float(hdd.mean()), float(hdd.std(ddof=1))
    tau = len(WINTER) / 365.0
    rows = []
    strikes = [mean - sd, mean, mean + sd, mean + 2 * sd]
    for k in strikes:
        rows.append({"strike": float(k), "mc": mc_price(hdd, k, tau),
                     "normal": float(normal_price(mean, sd, k, tau))})
    rel = [(r["mc"] / r["normal"] - 1) if r["normal"] > 0 else None for r in rows]
    summer = draw_days(SUMMER, 50000, seed=SEED + 3)
    cdd = np.maximum(summer - 18.0, 0.0).sum(axis=0)
    cmean, csd = float(cdd.mean()), float(cdd.std(ddof=1))
    ctau = len(SUMMER) / 365.0
    crows = []
    for k in [cmean - csd, cmean, cmean + csd, cmean + 2 * csd]:
        crows.append({"strike": float(k), "mc": mc_price(cdd, k, ctau),
                      "normal": float(normal_price(cmean, csd, k, ctau))})
    crel = [(r["mc"] / r["normal"] - 1) if r["normal"] > 0 else None for r in crows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    axes[0].plot([r["strike"] for r in rows], [r["mc"] for r in rows], "o-",
                 color="#3b6ea8", label="Simulation")
    axes[0].plot([r["strike"] for r in rows], [r["normal"] for r in rows], "s--",
                 color="#b03a3a", label="Normal (MM)")
    axes[0].set_title("HDD calls")
    axes[0].set_xlabel("Strike (HDD)")
    axes[1].plot([r["strike"] for r in crows], [r["mc"] for r in crows], "o-",
                 color="#3b6ea8", label="Simulation")
    axes[1].plot([r["strike"] for r in crows], [r["normal"] for r in crows], "s--",
                 color="#b03a3a", label="Normal (MM)")
    axes[1].set_title("CDD calls")
    axes[1].set_xlabel("Strike (CDD)")
    for ax in axes:
        ax.set_ylabel("Discounted call price")
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_hdd_call_pricing.png"), dpi=150)
    plt.close(fig)
    return {"rows": rows, "rel_diff": rel, "mean": mean, "sd": sd,
            "cdd_rows": crows, "cdd_rel_diff": crel, "cdd_mean": cmean, "cdd_sd": csd}


def exp4():
    temps = draw_days(WINTER, 50000, seed=SEED + 1)
    hdd_ou = np.maximum(18.0 - temps, 0.0).sum(axis=0)
    sd_stationary = SIGMA / np.sqrt(1 - PHI ** 2)
    temps_iid = draw_days(WINTER, 50000, phi=0.0, sigma=sd_stationary, seed=SEED + 2)
    hdd_iid = np.maximum(18.0 - temps_iid, 0.0).sum(axis=0)
    sd_ou, sd_iid = float(hdd_ou.std(ddof=1)), float(hdd_iid.std(ddof=1))
    k = float(np.mean(hdd_ou) + 1.5 * sd_ou)
    tau = len(WINTER) / 365.0
    p_ou, p_iid = mc_price(hdd_ou, k, tau), mc_price(hdd_iid, k, tau)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(hdd_iid, bins=70, density=True, alpha=0.6, color="#6f9e8a", label="iid days")
    ax.hist(hdd_ou, bins=70, density=True, histtype="step", lw=1.8,
            color="#3b6ea8", label="OU days")
    ax.axvline(k, color="#b03a3a", ls="--", lw=1.4, label="Strike")
    ax.set_xlabel("Winter HDD index")
    ax.set_ylabel("Density")
    ax.set_title("Persistence inflates index variance and tail prices")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_persistence_misspec.png"), dpi=150)
    plt.close(fig)
    return {"sd_ou": sd_ou, "sd_iid": sd_iid, "sd_ratio": sd_ou / sd_iid,
            "strike": k, "price_ou": p_ou, "price_iid": p_iid,
            "underpricing": 1 - p_iid / p_ou}


def exp5():
    base = draw_days(WINTER, 30000, seed=SEED + 1)
    idx0 = np.maximum(18.0 - base, 0.0).sum(axis=0)
    k = float(np.mean(idx0) + 0.5 * np.std(idx0, ddof=1))
    tau = len(WINTER) / 365.0
    warm_prices = []
    cdd_base = draw_days(SUMMER, 30000, seed=SEED + 3)
    cidx0 = np.maximum(cdd_base - 18.0, 0.0).sum(axis=0)
    ck = float(np.mean(cidx0) + 0.5 * np.std(cidx0, ddof=1))
    ctau = len(SUMMER) / 365.0
    cdd_warm_prices = []
    for shift in (0.0, 1.0, 2.0):
        warm_prices.append(mc_price(np.maximum(18.0 - base - shift, 0.0).sum(axis=0), k, tau))
        cdd_warm_prices.append(mc_price(np.maximum(cdd_base + shift - 18.0, 0.0).sum(axis=0), ck, ctau))
    errs = {}
    sample_sizes = {}
    for yrs in (30, 10, 3):
        n_days = yrs * len(WINTER)
        rg = np.random.default_rng(SEED + 100 + yrs)
        noise = np.zeros((n_days, 400))
        x = np.zeros(400)
        for i in range(n_days):
            x = PHI * x + SIGMA * rg.standard_normal(400)
            noise[i] = x
        season = np.tile(seasonal(WINTER), yrs)[:, None]
        means = (season + noise).mean(axis=0)
        bias = means - float(np.mean(seasonal(WINTER)))
        prices = np.array([mc_price(np.maximum(idx0 - b, 0.0), k, tau) for b in bias])
        errs[str(yrs)] = float(prices.std(ddof=1))
        sample_sizes[str(yrs)] = float(np.std(bias, ddof=1))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    axes[0].plot([0, 1, 2], warm_prices, "o-", color="#3b6ea8", label="HDD call")
    axes[0].plot([0, 1, 2], cdd_warm_prices, "s--", color="#b03a3a", label="CDD call")
    axes[0].set_xlabel("Warming shift (C)")
    axes[0].set_ylabel("Option price")
    axes[0].set_title("Fixed strikes under warming")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.2)
    yrs = np.array([3, 10, 30])
    axes[1].plot(yrs, [errs[str(y)] for y in yrs], "o-", color="#3b6ea8")
    axes[1].set_xlabel("History length (years)")
    axes[1].set_ylabel("Price SD from mean error")
    axes[1].set_title("Short history destabilizes pricing")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_warming_window_risk.png"), dpi=150)
    plt.close(fig)
    return {"strike": k, "warm_prices": warm_prices,
            "cdd_strike": ck, "cdd_warm_prices": cdd_warm_prices,
            "mean_se": sample_sizes, "price_sd": errs}


def main():
    results = {
        "seasonal_process": exp1(),
        "hdd_index": exp2(),
        "hdd_call": exp3(),
        "persistence": exp4(),
        "warming_window": exp5(),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
