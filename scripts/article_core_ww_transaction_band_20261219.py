"""带比例交易成本的 delta 对冲：无交易区（no-transaction band）受控实验。

经典事实：布朗运动二次变差非零，连续 delta 对冲在比例交易成本下累计成本随
再平衡频率按 1/sqrt(dt) 发散。Whalley-Wilmott 的解法是引入无交易区——只有当
实际持仓偏离目标 delta 超过半宽 h 才再平衡到边界，把连续交易换成有限次交易。

本实验用共同随机数（同一批 GBM 路径）受控比较：
  - 连续 delta 对冲（h=0）：成本随再平衡频率 N 按 sqrt(N) 发散（验证二次变差）；
  - 不同无交易区半宽 h 下：累计成本、对冲误差标准差、效用等价 CE 的权衡；
  - 风险厌恶系数 gamma 与成本率 c 对最优 band 半宽 h* 的影响（检验 h*∝c^(1/3)）。
所有方法吃同一批路径，结果写 public/images/<slug>/results.json。
"""
import os
import json
import numpy as np
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "whalley-wilmott-transaction-cost-hedging"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261219

S0, K, T, SIG, R = 100.0, 100.0, 1.0, 0.2, 0.05
NPATHS = 2000
STEPS = 200
C_BASE = 0.001          # 基准比例交易成本 10bp
GAMMA_BASE = 5.0        # 基准风险厌恶系数


def bs_price_1(S, t):
    tau = T - t
    if tau <= 0.0:
        return max(S - K, 0.0)
    d1 = (np.log(S / K) + (R + 0.5 * SIG ** 2) * tau) / (SIG * np.sqrt(tau))
    d2 = d1 - SIG * np.sqrt(tau)
    return S * norm.cdf(d1) - K * np.exp(-R * tau) * norm.cdf(d2)


def bs_delta(S, t):
    tau = np.where(T - t > 1e-12, T - t, 1e-12)
    d1 = (np.log(S / K) + (R + 0.5 * SIG ** 2) * tau) / (SIG * np.sqrt(tau))
    return norm.cdf(d1)


def gen_paths(seed, nsteps=STEPS, npaths=NPATHS):
    """风险中性 GBM，返回 (S (nsteps+1,npaths), dt)。共同随机数按 seed 固定。"""
    rng = np.random.default_rng(seed)
    dt = T / nsteps
    z = rng.standard_normal((nsteps, npaths))
    inc = (R - 0.5 * SIG ** 2) * dt + SIG * np.sqrt(dt) * z
    logS = np.log(S0) + np.cumsum(inc, axis=0)
    S = np.vstack([np.full(npaths, S0), np.exp(logS)])
    return S, dt


def hedge(S, dt, c, h):
    """无交易区对冲。返回 (累计成本数组, 对冲损益 PnL 数组, 交易次数数组)。

    PnL = 卖方收到的 BS 权利金 + 自融资对冲组合终值 - 到期赔付。
    理想无成本连续对冲时 PnL≈0；有成本时 PnL 均值为负（≈ -成本），
    无交易区降低均值损失但放大 PnL 波动。
    """
    nsteps, npaths = S.shape[0] - 1, S.shape[1]
    premium = bs_price_1(S0, 0.0)
    theta = bs_delta(S[0], 0.0).copy()
    cash = premium - theta * S[0]
    total_cost = np.zeros(npaths)
    trades = np.zeros(npaths, dtype=np.int64)
    for i in range(1, nsteps + 1):
        cash = cash * np.exp(R * dt)
        t = i * dt
        target = bs_delta(S[i], t)
        gap = theta - target
        need = np.abs(gap) > h
        trade = np.where(need, -gap + np.sign(gap) * h, 0.0)
        cost = c * np.abs(trade) * S[i]
        cash = cash - trade * S[i] - cost
        total_cost = total_cost + cost
        trades = trades + need.astype(np.int64)
        theta = theta + trade
    liq_cost = c * np.abs(theta) * S[nsteps]
    cash = cash + theta * S[nsteps] - liq_cost
    total_cost = total_cost + liq_cost
    payoff = np.maximum(S[nsteps] - K, 0.0)
    pnl = cash - payoff
    return total_cost, pnl, trades


def ce(pnl, gamma):
    """效用等价：均值 - (gamma/2)*方差。卖方风险厌恶，最大化 CE。"""
    return float(np.mean(pnl) - 0.5 * gamma * np.var(pnl))


def batch():
    res = {"meta": {"seed": SEED, "S0": S0, "K": K, "T": T, "SIG": SIG, "R": R,
                    "NPATHS": NPATHS, "STEPS": STEPS, "C_BASE": C_BASE,
                    "GAMMA_BASE": GAMMA_BASE}}
    S, dt = gen_paths(SEED)

    # (1) band 半宽扫描（基准成本率与风险厌恶）
    hs = [0.0, 0.01, 0.02, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35]
    sweep = {"h": hs, "mean_cost": [], "pnl_std": [], "mean_pnl": [],
             "ce": [], "n_trades": []}
    for h in hs:
        cost, pnl, ntr = hedge(S, dt, C_BASE, h)
        sweep["mean_cost"].append(float(np.mean(cost)))
        sweep["pnl_std"].append(float(np.std(pnl)))
        sweep["mean_pnl"].append(float(np.mean(pnl)))
        sweep["ce"].append(ce(pnl, GAMMA_BASE))
        sweep["n_trades"].append(float(np.mean(ntr)))
    res["sweep"] = sweep

    # (2) 连续对冲成本随再平衡频率发散：cost ~ a*sqrt(N)
    ns = [10, 25, 50, 100, 200, 400, 800]
    div = {"N": ns, "mean_cost": []}
    for n in ns:
        Sn, dtn = gen_paths(SEED, nsteps=n)
        cost, _, _ = hedge(Sn, dtn, C_BASE, 0.0)
        div["mean_cost"].append(float(np.mean(cost)))
    x = np.sqrt(np.array(ns, dtype=float))
    y = np.array(div["mean_cost"])
    slope, intercept = np.polyfit(x, y, 1)
    div["slope_sqrt"] = float(slope)
    div["intercept"] = float(intercept)
    # 对数拟合指数验证幂律
    lg = np.polyfit(np.log(np.array(ns, dtype=float)), np.log(y), 1)
    div["power_exp"] = float(lg[0])
    res["divergence"] = div

    # (3) 风险厌恶 gamma 对最优 band 的影响
    fine_h = np.linspace(0.0, 0.30, 31)
    gammas = [1.0, 5.0, 20.0]
    gres = {"gamma": gammas, "h_grid": [float(v) for v in fine_h], "ce_curves": {}, "h_star": []}
    ce_cache = {}
    for g in gammas:
        curve = []
        for hh in fine_h:
            key = round(float(hh), 6)
            if key not in ce_cache:
                _, pnl, _ = hedge(S, dt, C_BASE, float(hh))
                ce_cache[key] = pnl
            curve.append(ce(ce_cache[key], g))
        gres["ce_curves"][str(g)] = curve
        hstar = float(fine_h[int(np.argmax(curve))])
        gres["h_star"].append(hstar)
    res["gamma_scan"] = gres

    # (4) 成本率 c 对最优 band 的影响：检验 h* ~ c^(1/3)
    cs = [0.00025, 0.0005, 0.001, 0.002, 0.004, 0.008]
    cres = {"c": cs, "h_star": [], "ce_max": []}
    c_hgrid = np.linspace(0.0, 0.40, 41)
    for c in cs:
        curve = []
        for hh in c_hgrid:
            _, pnl, _ = hedge(S, dt, c, float(hh))
            curve.append(ce(pnl, GAMMA_BASE))
        cres["h_star"].append(float(c_hgrid[int(np.argmax(curve))]))
        cres["ce_max"].append(float(max(curve)))
    # log-log 拟合指数（只用 h_star>0 的点，避免 log(0)）
    hv = np.array(cres["h_star"])
    cv = np.array(cs)
    mask = hv > 0
    if mask.sum() >= 2:
        pw = np.polyfit(np.log(cv[mask]), np.log(hv[mask]), 1)
        cres["power_exp"] = float(pw[0])
    else:
        cres["power_exp"] = None
    res["cost_scan"] = cres

    # (5) 一条样本路径的持仓与 band 边界（用于展示交易时点）
    S1 = gen_paths(SEED, nsteps=120, npaths=1)[0][:, 0]
    dt1 = T / 120
    h_show = 0.08
    ts = np.linspace(0, T, 121)
    targets = bs_delta(S1, ts)
    theta = targets[0]
    hold = [theta]
    for i in range(1, 121):
        target = targets[i]
        gap = theta - target
        if abs(gap) > h_show:
            theta = target + np.sign(gap) * h_show
        hold.append(theta)
    res["path"] = {"t": [float(v) for v in ts], "S": [float(v) for v in S1],
                   "target": [float(v) for v in targets], "hold": [float(v) for v in hold],
                   "h": h_show}
    return res


def make_figures(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    sw = res["sweep"]
    # fig1: 成本与对冲误差随 band 的权衡
    fig, ax1 = plt.subplots(figsize=(9, 5.2))
    ax1.plot(sw["h"], sw["mean_cost"], "o-", color="#b04a4a", label="累计成本均值")
    ax1.set_xlabel("无交易区半宽 h（delta 单位）")
    ax1.set_ylabel("累计交易成本", color="#b04a4a")
    ax2 = ax1.twinx()
    ax2.plot(sw["h"], sw["pnl_std"], "s--", color="#3b6ea8", label="对冲误差标准差")
    ax2.set_ylabel("PnL 标准差", color="#3b6ea8")
    ax1.set_title("band 越宽成本越低，但对冲误差波动越大")
    ax1.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_tradeoff.png"), dpi=140); plt.close(fig)

    # fig2: 效用 CE 随 band，不同 gamma
    g = res["gamma_scan"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for gam, color in zip(g["gamma"], ["#2f8f5b", "#3b6ea8", "#c98a2b"]):
        ax.plot(g["h_grid"], g["ce_curves"][str(gam)], label=f"gamma={gam:g}", color=color)
    ax.set_xlabel("无交易区半宽 h")
    ax.set_ylabel("效用等价 CE")
    ax.set_title(f"不同风险厌恶下 CE 的最优 band：h*={g['h_star']}")
    ax.legend(fontsize=9); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_utility.png"), dpi=140); plt.close(fig)

    # fig3: 连续对冲成本随频率发散
    d = res["divergence"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(d["N"], d["mean_cost"], "o-", color="#b04a4a")
    ax.set_xlabel("再平衡步数 N")
    ax.set_ylabel("累计交易成本")
    ax.set_title(f"连续 delta 对冲成本随 sqrt(N) 发散（拟合幂={d['power_exp']:.3f}）")
    ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_divergence.png"), dpi=140); plt.close(fig)

    # fig4: 一条路径的持仓与 band 边界
    p = res["path"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(p["t"], p["target"], color="#3b6ea8", label="BS 目标 delta", lw=1.2)
    ax.plot(p["t"], p["hold"], color="#b04a4a", label="实际持仓（带内不动）", lw=1.4)
    ax.fill_between(p["t"], np.array(p["target"]) - p["h"],
                    np.array(p["target"]) + p["h"], color="#d9d9d9", alpha=0.5,
                    label="无交易区 ±h")
    ax.set_xlabel("时间 t（年）"); ax.set_ylabel("delta")
    ax.set_title(f"无交易区内持仓冻结，越界才补到边界（h={p['h']}）")
    ax.legend(fontsize=9); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_band_path.png"), dpi=140); plt.close(fig)

    # fig5: 成本率 c 对最优 band 的影响
    c = res["cost_scan"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(c["c"], c["h_star"], "o-", color="#2f8f5b")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("交易成本率 c（log）"); ax.set_ylabel("最优 half-band h*（log）")
    ax.set_title(f"h* 随成本率上升（log-log 斜率={c['power_exp']:.3f}，理论约 1/3）")
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_cost_scan.png"), dpi=140); plt.close(fig)


def main():
    res = batch()
    make_figures(res)
    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
