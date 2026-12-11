# -*- coding: utf-8 -*-
"""无交易带再平衡：固定目标权重下，换手—跟踪误差前沿与最优带宽度的缩放。
自包含：numpy/matplotlib 即可运行。所有数字来自共同随机数蒙特卡洛，seed=20261211。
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
                   "images", "no-trade-band-rebalancing-cost-frontier")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"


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


def make_prices(n_days, n_paths, mu_s, sig_s, mu_b, sig_b, rho, seed):
    """几何布朗价格路径，(T+1, N)；同一 seed 跨策略共用。"""
    rng = np.random.default_rng(seed)
    dt = 1.0 / 252.0
    z1 = rng.standard_normal((n_days, n_paths))
    z2 = rng.standard_normal((n_days, n_paths))
    zs = z1
    zb = rho * z1 + np.sqrt(1.0 - rho ** 2) * z2
    ls = (mu_s - 0.5 * sig_s ** 2) * dt + sig_s * np.sqrt(dt) * zs
    lb = (mu_b - 0.5 * sig_b ** 2) * dt + sig_b * np.sqrt(dt) * zb
    ps = np.vstack([np.ones(n_paths), np.exp(np.cumsum(ls, axis=0))])
    pb = np.vstack([np.ones(n_paths), np.exp(np.cumsum(lb, axis=0))])
    return ps, pb


def run(ps, pb, wstar, cost_bps, h=None, every=None, track_path=False):
    """共同价格路径上跑一个再平衡规则。h=无交易带半宽；every=日历间隔天数。"""
    T, N = ps.shape[0] - 1, ps.shape[1]
    c = cost_bps / 10000.0
    Vs = np.full(N, float(wstar))
    Vb = np.full(N, 1.0 - float(wstar))
    W = Vs + Vb
    turn_sum = np.zeros(N)
    dev_abs = np.zeros(N)
    dev_sq = np.zeros(N)
    cost_sum = np.zeros(N)
    n_trade = np.zeros(N, dtype=int)
    w_path = np.zeros((T + 1, N)) if track_path else None
    if track_path:
        w_path[0] = Vs / W
    for t in range(1, T + 1):
        rs = ps[t] / ps[t - 1]
        rb = pb[t] / pb[t - 1]
        Vs = Vs * rs
        Vb = Vb * rb
        W = Vs + Vb
        w = Vs / W
        dev = w - wstar
        dev_abs += np.abs(dev)
        dev_sq += dev ** 2
        if track_path:
            w_path[t] = w
        if h is not None:
            do = np.abs(dev) > h
        elif every is not None:
            do = np.zeros(N, dtype=bool)
            if t % every == 0:
                do[:] = True
        else:
            do = np.zeros(N, dtype=bool)
        if do.any():
            dV = wstar * W - Vs
            fee = c * 2.0 * np.where(do, np.abs(dV), 0.0)
            W = W - fee
            cost_sum += fee
            turn_sum += np.where(do, 2.0 * np.abs(dV) / (W + fee), 0.0)
            n_trade += do.astype(int)
            Vs = np.where(do, wstar * W, Vs)
            Vb = np.where(do, (1.0 - wstar) * W, Vb)
            if track_path:
                w_path[t] = Vs / (Vs + Vb)
    years = T / 252.0
    logW = np.log(W)
    out = dict(
        turnover=float(np.mean(turn_sum) / years),
        mae=float(np.mean(dev_abs) / T),
        te=float(np.sqrt(np.mean(dev_sq) / T)),
        cost=float(np.mean(cost_sum)),
        logW=float(np.mean(logW)),
        ce=float(np.exp(np.mean(logW))),
        trades=float(np.mean(n_trade) / years),
    )
    if track_path:
        out["w_path_mean"] = w_path.mean(axis=1).tolist()
        out["w_path_one"] = w_path[:, 0].tolist()
        out["trade_days"] = np.where(np.abs(np.diff(w_path[:, 0])) > 1e-10)[0].tolist()
    return out


def main():
    T, N = 1260, 2000  # 5 年日频，2000 条路径（logW 差异仅 1e-4 量级，需足够路径压噪）
    WSTAR = 0.6
    # 令 60/40 恰好是两资产的对数效用最优权重：μ_s-μ_b = w(σs²-ρσsσb)+(1-w)(ρσsσb-σb²)
    MU_S, SIG_S, MU_B, SIG_B, RHO = 0.04404, 0.16, 0.03, 0.05, 0.20
    SIG_REL2 = SIG_S ** 2 + SIG_B ** 2 - 2 * RHO * SIG_S * SIG_B  # 增长损失二阶系数
    ps, pb = make_prices(T, N, MU_S, SIG_S, MU_B, SIG_B, RHO, SEED)

    res = {"config": dict(seed=SEED, n_days=T, n_paths=N, wstar=WSTAR,
                          mu_s=MU_S, sig_s=SIG_S, mu_b=MU_B, sig_b=SIG_B, rho=RHO,
                          sig_rel2=SIG_REL2)}

    # ---- exp1：单次路径带规则演示 ----
    one = run(ps, pb, WSTAR, cost_bps=10, h=0.05, track_path=True)
    res["exp1_demo"] = {k: v for k, v in one.items()}

    # ---- exp2：前沿（成本 10bp）----
    bands = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.20, 0.35]
    rows2 = []
    for h in bands:
        r = run(ps, pb, WSTAR, 10, h=h)
        rows2.append(dict(kind="band", param=h, **{k: r[k] for k in ("turnover", "te", "mae", "logW", "ce", "cost")}))
    for every, name in [(21, "月"), (63, "季"), (252, "年")]:
        r = run(ps, pb, WSTAR, 10, every=every)
        rows2.append(dict(kind="calendar", param=name, **{k: r[k] for k in ("turnover", "te", "mae", "logW", "ce", "cost")}))
    rows2.append(dict(kind="buyhold", param="never", **{k: run(ps, pb, WSTAR, 10)[k]
                                                       for k in ("turnover", "te", "mae", "logW", "ce", "cost")}))
    res["exp2_frontier"] = rows2

    # ---- exp3：成本扫描最优带宽（解析代理 + 实测 logW 双口径）----
    h_grid = [0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.16, 0.20,
              0.28, 0.35, 0.45, 0.60]
    rows3 = []
    for cost in [1, 5, 10, 25, 50]:
        cand = []
        for h in h_grid:
            r = run(ps, pb, WSTAR, cost, h=h)
            # 二阶对数增长损失：0.5·σ_rel²·TE²（每年），交易成本 turnover·c（每年）
            proxy = r["turnover"] * cost / 10000.0 + 0.5 * SIG_REL2 * r["te"] ** 2
            cand.append(dict(h=h, proxy=proxy, **{k: r[k] for k in ("logW", "turnover", "te", "ce")}))
        best_proxy = min(cand, key=lambda x: x["proxy"])
        best_logW = max(cand, key=lambda x: x["logW"])
        cal = run(ps, pb, WSTAR, cost, every=21)
        rows3.append(dict(cost_bps=cost,
                          proxy_h=best_proxy["h"], proxy_value=best_proxy["proxy"],
                          proxy_turnover=best_proxy["turnover"], proxy_te=best_proxy["te"],
                          logW_h=best_logW["h"], logW_value=best_logW["logW"],
                          monthly_logW=cal["logW"], monthly_turnover=cal["turnover"], monthly_te=cal["te"],
                          gain=best_logW["logW"] - cal["logW"]))
    cs = np.array([r["cost_bps"] for r in rows3], dtype=float)
    hs = np.array([r["proxy_h"] for r in rows3], dtype=float)
    alpha, beta = np.polyfit(np.log(cs), np.log(hs), 1)
    res["exp3_cost_sweep"] = rows3
    res["exp3_scaling"] = dict(alpha=float(alpha), intercept=float(beta))

    # ---- exp4：波动率扫描（同一 z 流，改 sigma）----
    rows4 = []
    for sig in [0.08, 0.16, 0.32]:
        ps4, pb4 = make_prices(T, N, MU_S, sig, MU_B, SIG_B, RHO, SEED)
        srel2 = sig ** 2 + SIG_B ** 2 - 2 * RHO * sig * SIG_B
        cand = []
        for h in h_grid:
            r = run(ps4, pb4, WSTAR, 10, h=h)
            proxy = r["turnover"] * 10 / 10000.0 + 0.5 * srel2 * r["te"] ** 2
            cand.append(dict(h=h, proxy=proxy, logW=r["logW"],
                             turnover=r["turnover"], te=r["te"]))
        best = min(cand, key=lambda x: x["proxy"])
        cal = run(ps4, pb4, WSTAR, 10, every=21)
        rows4.append(dict(sig_s=sig, best_h=best["h"], best_proxy=best["proxy"],
                          best_turnover=best["turnover"], best_te=best["te"],
                          monthly_logW=cal["logW"], monthly_te=cal["te"],
                          gain=max(c["logW"] for c in cand) - cal["logW"]))
    res["exp4_vol_sweep"] = rows4

    # ---- exp5：匹配换手下的支配性 + 目标权重敏感性 ----
    rows5 = []
    for wstar in [0.3, 0.6, 0.9]:
        cand = []
        for h in h_grid:
            r = run(ps, pb, wstar, 10, h=h)
            srel2_w = SIG_S ** 2 + wstar ** 2 * SIG_B ** 2 - 2 * wstar * RHO * SIG_S * SIG_B
            proxy = r["turnover"] * 10 / 10000.0 + 0.5 * srel2_w * r["te"] ** 2
            cand.append(dict(h=h, proxy=proxy, logW=r["logW"],
                             turnover=r["turnover"], te=r["te"]))
        best = min(cand, key=lambda x: x["proxy"])
        rows5.append(dict(wstar=wstar, best_h=best["h"], best_turnover=best["turnover"],
                          best_te=best["te"], best_proxy=best["proxy"]))
    res["exp5_target_weight"] = rows5
    # 匹配换手：在细网格上找与月度日历换手最接近的带规则（成本 10bp、wstar=0.6）
    cal10 = run(ps, pb, WSTAR, 10, every=21)
    matched = min(
        [dict(param=h, **{k: run(ps, pb, WSTAR, 10, h=h)[k]
                          for k in ("turnover", "te", "logW")}) for h in [0.005, 0.008, 0.01, 0.012, 0.015, 0.02]],
        key=lambda r: abs(r["turnover"] - cal10["turnover"]))
    res["exp5_matched"] = dict(calendar_turnover=cal10["turnover"], calendar_te=cal10["te"],
                               calendar_logW=cal10["logW"],
                               band_h=matched["param"], band_turnover=matched["turnover"],
                               band_te=matched["te"], band_logW=matched["logW"])

    # ---- 图 1：单次路径 ----
    e1 = res["exp1_demo"]
    tt = np.arange(T + 1) / 252.0
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    axes[0].plot(tt, e1["w_path_mean"], color="0.7", lw=0.8, label="300 路径平均权重")
    axes[0].plot(tt, e1["w_path_one"], color=BLUE, lw=1.1, label="单条路径权重")
    axes[0].axhline(WSTAR, color=GREEN, ls="--", lw=1.4, label="目标 0.60")
    axes[0].axhline(WSTAR + 0.05, color=ORANGE, ls=":", lw=1.2, label="带边界 ±0.05")
    axes[0].axhline(WSTAR - 0.05, color=ORANGE, ls=":", lw=1.2)
    for d in e1["trade_days"]:
        axes[0].axvline(d / 252.0, color=RED, alpha=0.20, lw=0.6)
    axes[0].set_ylabel("股票权重")
    axes[0].set_title(f"单次路径：带半宽 0.05 时年均触发 {e1['trades']:.1f} 次交易")
    axes[0].legend(fontsize=8, ncol=2)
    axes[0].grid(alpha=0.2)
    dev = np.array(e1["w_path_one"]) - WSTAR
    axes[1].hist(dev, bins=60, color=PURPLE, alpha=0.75)
    axes[1].axvline(-0.05, color=ORANGE, ls=":", lw=1.3)
    axes[1].axvline(0.05, color=ORANGE, ls=":", lw=1.3)
    axes[1].set_xlabel("年数")
    axes[1].set_ylabel("频数（权重偏离）")
    axes[1].set_title(f"偏离分布：平均绝对偏离 {e1['mae']:.4f}、跟踪误差 {e1['te']:.4f}")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_band_path.png"), dpi=140)
    plt.close(fig)

    # ---- 图 2：前沿 ----
    fig, ax = plt.subplots(figsize=(9.5, 6))
    for r in rows2:
        if r["kind"] == "band":
            ax.scatter(r["turnover"], r["te"], s=80, color=BLUE, zorder=3)
            ax.annotate(f"h={r['param']:.3f}", (r["turnover"], r["te"]),
                        textcoords="offset points", xytext=(5, 5), fontsize=8)
        elif r["kind"] == "calendar":
            ax.scatter(r["turnover"], r["te"], s=110, marker="s", color=RED, zorder=4)
            ax.annotate(f"{r['param']}度", (r["turnover"], r["te"]),
                        textcoords="offset points", xytext=(5, 5), fontsize=9)
        else:
            ax.scatter(r["turnover"], r["te"], s=110, marker="^", color=GREEN, zorder=4)
            ax.annotate("买入持有", (r["turnover"], r["te"]),
                        textcoords="offset points", xytext=(5, 5), fontsize=9)
    band_pts = [r for r in rows2 if r["kind"] == "band"]
    band_pts.sort(key=lambda r: r["turnover"])
    ax.plot([r["turnover"] for r in band_pts], [r["te"] for r in band_pts],
            color=BLUE, alpha=0.5, lw=1.5)
    ax.set_xlabel("年化单边换手率")
    ax.set_ylabel("权重偏离目标的标准差（跟踪误差）")
    ax.set_title("无交易带扫出换手—跟踪误差前沿；日历规则落在前沿内侧")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_frontier.png"), dpi=140)
    plt.close(fig)

    # ---- 图 3：成本扫描 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].plot(cs, hs, "o-", color=RED, label="解析代理最优")
    axes[0].plot(cs, [r["logW_h"] for r in rows3], "s--", color=ORANGE, label="实测 logW 最优")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("单边成本（bp，对数轴）")
    axes[0].set_ylabel("最优带半宽（对数轴）")
    axes[0].set_title(f"最优带随成本缩放：解析指数 α={alpha:.3f}")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.2, which="both")
    gains = [r["gain"] for r in rows3]
    axes[1].bar([str(r["cost_bps"]) for r in rows3], gains, color=GREEN)
    axes[1].set_xlabel("单边成本（bp）")
    axes[1].set_ylabel("实测 logW 最优带相对月度日历的增益")
    axes[1].set_title("高成本区，最优带相对日历的优势放大")
    axes[1].grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_cost_scaling.png"), dpi=140)
    plt.close(fig)

    # ---- 图 4：波动率扫描 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    sigs = [r["sig_s"] for r in rows4]
    axes[0].plot(sigs, [r["best_h"] for r in rows4], "o-", color=BLUE)
    axes[0].set_xlabel("风险资产年化波动率")
    axes[0].set_ylabel("最优带半宽")
    axes[0].set_title("波动越大，最优带越窄（漂移更快触发边界）")
    axes[0].grid(alpha=0.2)
    axes[1].plot(sigs, [r["gain"] for r in rows4], "s-", color=ORANGE)
    axes[1].set_xlabel("风险资产年化波动率")
    axes[1].set_ylabel("相对月度日历的对数财富增益")
    axes[1].set_title("增益并非随波动单调放大")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_vol_sweep.png"), dpi=140)
    plt.close(fig)

    # ---- 图 5：目标权重 + 匹配换手 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ws = [r["wstar"] for r in rows5]
    axes[0].plot(ws, [r["best_h"] for r in rows5], "o-", color=PURPLE)
    axes[0].set_xlabel("目标股票权重")
    axes[0].set_ylabel("最优带半宽")
    axes[0].set_title("目标权重越极端，最优带越宽")
    axes[0].grid(alpha=0.2)
    m = res["exp5_matched"]
    labels = ["月度日历", "匹配换手的带"]
    axes[1].bar(labels, [m["calendar_te"], m["band_te"]], color=[RED, BLUE])
    for i, v in enumerate([m["calendar_te"], m["band_te"]]):
        axes[1].text(i, v * 1.02, f"{v:.4f}", ha="center", fontsize=9)
    axes[1].set_ylabel("跟踪误差")
    axes[1].set_title(f"换手同为 {m['calendar_turnover']:.2f} 时：带 h={m['band_h']:.3f}")
    axes[1].grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_target_and_matched.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
