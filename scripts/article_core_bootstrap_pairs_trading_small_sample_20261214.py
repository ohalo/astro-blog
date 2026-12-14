# -*- coding: utf-8 -*-
"""Bootstrap 重抽样做配对交易：小样本门槛的受控实验。

本文所有数字的唯一来源。固定种子现场生成数据，不读任何外部文件。
与本站 kalman-pairs-trading 等策略篇互补：那些篇问「怎么交易」；本篇只问一件事——
训练窗短到与阈值估计同量级时，对 (x,y) 做 block bootstrap 得到的 beta 稳定性，
能不能当一道「这道价差可信吗」的门槛，把伪协整里的假仓挡在门外。

关键设计：
  * 真协整 y=βx+u（u 平稳 AR(1)）与伪协整（y 是独立随机游走）两个世界；
  * 插件法总按 OLS beta + 样本 std 阈值开仓；自助筛法先看 bootstrap 的 se_beta，
    超过门槛就整段观望；两者都带 3.5σ 止损；
  * 期望分叉：短样本伪协整里插件法反复开仓又被止损打穿，自助筛法拒开而全身而退；
    长样本里两者趋同——这就是「小样本门槛」。

运行后在 public/images/bootstrap-pairs-trading-small-sample/ 写 5 张图与 results.json，
并在标准输出打印同一份 JSON。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "bootstrap-pairs-trading-small-sample")
os.makedirs(OUT, exist_ok=True)

BETA_TRUE = 1.5
SIG_X = 0.015
SIG_U = 0.020
T_MAX = 400
HOLD = 240
REPS = 200
B = 200
BLOCK = 10
ENTRY, EXIT, STOP = 2.0, 0.5, 3.5
STOP_LOSS = 0.60          # 触及止损时额外记 0.6σ 的滑点损失
SEED = 20261214
TS = [20, 40, 60, 100, 200, 400]
COSTS = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0]
PHIS = [0.20, 0.50, 0.70, 0.90, 0.98]


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def _innov(rng, n, heavy):
    z = rng.standard_normal(n)
    if heavy:
        z = rng.standard_t(3.0, size=n) / np.sqrt(3.0)
    return z


def _pair(seed, phi, heavy, spurious=False):
    """x 为随机游走；真协整时 y=βx+u（u 平稳 AR(1)），伪协整时 y 是独立随机游走。"""
    rng = np.random.default_rng(seed)
    n = T_MAX + HOLD
    x = np.cumsum(SIG_X * rng.standard_normal(n))
    if spurious:
        y = np.cumsum(SIG_X * rng.standard_normal(n))
        return x, y
    u = np.empty(n)
    z = _innov(rng, n, heavy)
    u[0] = SIG_U * z[0] / np.sqrt(max(1.0 - phi * phi, 1e-6))
    for t in range(1, n):
        u[t] = phi * u[t - 1] + SIG_U * z[t]
    return x, BETA_TRUE * x + u


def _beta_ols(x, y):
    dx, dy = x - x.mean(), y - y.mean()
    den = dx @ dx
    return float((dx @ dy) / den) if den > 0 else 0.0


def _signal(x, y, method, rng):
    """估 beta / 中心 / 尺度 / bootstrap se_beta。所有方法的尺度统一为残差样本 std。"""
    beta = _beta_ols(x, y)
    e = y - beta * x
    center, scale = float(e.mean()), float(e.std(ddof=1))
    se_beta = 0.0
    if method != "plug":
        nb = int(np.ceil(len(x) / BLOCK))
        starts = rng.integers(0, len(x), size=(B, nb))
        idx = (starts[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(B, -1)[:, :len(x)] % len(x)
        xb, yb = x[idx], y[idx]
        xc, yc = xb - xb.mean(axis=1, keepdims=True), yb - yb.mean(axis=1, keepdims=True)
        den = np.sum(xc * xc, axis=1)
        bb = np.where(den > 0, np.sum(xc * yc, axis=1) / np.maximum(den, 1e-18), 0.0)
        se_beta = float(bb.std(ddof=1))
        if method == "boot":
            # 自助尺度：每次重抽残差的 std 取中位数，比单次样本 std 稳健
            scale = float(np.median((yb - bb[:, None] * xb).std(axis=1, ddof=1)))
    return beta, center, scale, se_beta


def _backtest(e, center, scale, cost_bp):
    """持仓期逐日回测：±2σ 开仓、|z|<0.5 平仓、|z|>3.5 止损。"""
    z = (e - center) / scale
    pos = 0
    pnl = np.zeros(len(e) - 1)
    trades = stops = 0
    for t in range(len(e) - 1):
        zt = z[t]
        if pos == 0:
            if zt > ENTRY:
                pos, trades = -1, trades + 1
                pnl[t] -= cost_bp * 1e-4
            elif zt < -ENTRY:
                pos, trades = 1, trades + 1
                pnl[t] -= cost_bp * 1e-4
        else:
            if abs(zt) < EXIT:
                pos, trades = 0, trades + 1
                pnl[t] -= cost_bp * 1e-4
            elif abs(zt) > STOP:
                pnl[t] -= STOP_LOSS
                pos, stops = 0, stops + 1
        if pos != 0:
            pnl[t] += pos * (e[t + 1] - e[t]) / scale
    sd = pnl.std(ddof=1)
    sharpe = float(pnl.mean() / sd * np.sqrt(252.0)) if sd > 0 else 0.0
    return sharpe, trades, stops, float(pnl.sum())


def _one(seed, T, method, cost_bp, cap, phi=0.70, heavy=False, spurious=False):
    x, y = _pair(seed, phi, heavy, spurious)
    rng = np.random.default_rng(seed + 7_000_000 + (1 if method != "plug" else 0))
    beta, center, scale, se_beta = _signal(x[:T], y[:T], method, rng)
    if method == "filter" and se_beta > cap:
        return {"sharpe": 0.0, "trades": 0, "stops": 0, "cum": 0.0, "se": se_beta, "opened": 0}
    e = y - beta * x
    seg = e[-HOLD - 1:]
    sh, tr, st, cum = _backtest(seg, center, scale, cost_bp)
    return {"sharpe": sh, "trades": tr, "stops": st, "cum": cum, "se": se_beta, "opened": 1}


def _agg(rows):
    return {
        "sharpe": float(np.median([r["sharpe"] for r in rows])),
        "cum": float(np.median([r["cum"] for r in rows])),
        "trades": float(np.median([r["trades"] for r in rows])),
        "stops": float(np.median([r["stops"] for r in rows])),
        "opened_rate": float(np.mean([r["opened"] for r in rows])),
        "se": float(np.median([r["se"] for r in rows])),
    }


def _scan_T(cap):
    rows = []
    for spurious in (False, True):
        for T in TS:
            rec = {"spurious": spurious, "T": T}
            for m in ("plug", "boot", "filter"):
                got = [_one(SEED + r * 13, T, m, 2.0, cap, spurious=spurious) for r in range(REPS)]
                rec[m] = _agg(got)
            rows.append(rec)
    return rows


def _scan_se():
    rows = []
    for spurious in (False, True):
        for T in TS:
            ses = {"plug": [], "boot": []}
            for r in range(REPS):
                x, y = _pair(SEED + 1_000_000 + r * 13, 0.70, False, spurious)
                for m in ("plug", "boot"):
                    rng = np.random.default_rng(SEED + 1_000_000 + r * 13 + 7_000_000 + (1 if m == "boot" else 0))
                    _b, _c, _s, se = _signal(x[:T], y[:T], m, rng)
                    ses[m].append(se)
            rows.append({
                "spurious": spurious, "T": T,
                "se_boot": float(np.median(ses["boot"])),
                "se_boot_q90": float(np.quantile(ses["boot"], 0.90)),
                "se_plug": 0.0,
            })
    return rows


def _scan_cost(cap):
    rows = []
    for spurious in (False, True):
        for cost in COSTS:
            rec = {"spurious": spurious, "cost_bp": cost}
            for m in ("plug", "filter"):
                got = [_one(SEED + 2_000_000 + r * 13, 200, m, cost, cap, spurious=spurious) for r in range(REPS)]
                rec[m] = _agg(got)
            rows.append(rec)
    return rows


def _scan_phi(cap):
    rows = []
    for phi in PHIS:
        rec = {"phi": phi}
        for m in ("plug", "boot", "filter"):
            got = [_one(SEED + 3_000_000 + r * 13, 200, m, 2.0, cap, phi=phi) for r in range(REPS)]
            rec[m] = _agg(got)
        rows.append(rec)
    return rows


def _scan_heavy(cap):
    rows = []
    for heavy in (False, True):
        rec = {"heavy": heavy}
        for m in ("plug", "boot", "filter"):
            got = [_one(SEED + 4_000_000 + r * 13, 200, m, 2.0, cap, heavy=heavy) for r in range(REPS)]
            rec[m] = _agg(got)
        rows.append(rec)
    return rows


def main():
    # 先用真/伪协整的 se_beta 量级自动定门槛：取真协整 T=200 的 90 分位与伪协整 T=200 的中位之间
    probe = _scan_se()
    real200 = [r for r in probe if (not r["spurious"]) and r["T"] == 200][0]
    spur200 = [r for r in probe if r["spurious"] and r["T"] == 200][0]
    cap = float(np.sqrt(max(real200["se_boot_q90"], 1e-9) * max(spur200["se_boot"], 1e-9)))
    cap = round(cap, 3)

    e1 = _scan_T(cap)
    e3 = _scan_cost(cap)
    e4 = _scan_phi(cap)
    e5 = _scan_heavy(cap)

    # 图1：净夏普随 T，真协整（左）与伪协整（右）
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, sp, title in ((axs[0], False, "真协整：价差有均值回复"), (axs[1], True, "伪协整：两腿各自随机游走")):
        sub = [r for r in e1 if r["spurious"] == sp]
        for m, lab, c in (("plug", "插件", "#c0392b"), ("boot", "自助阈值", "#1f77b4"), ("filter", "自助筛选", "#2e8b57")):
            ax.plot(TS, [r[m]["sharpe"] for r in sub], marker="o", label=lab, color=c)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("训练窗 T")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    _save(fig, "fig1_sharpe_vs_T.png")

    # 图2：se_beta 随 T，真协整下降、伪协整不降
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for sp, lab, c in ((False, "真协整", "#2e8b57"), (True, "伪协整", "#c0392b")):
        sub = [r for r in probe if r["spurious"] == sp]
        ax.plot(TS, [r["se_boot"] for r in sub], marker="o", label=lab, color=c)
        ax.fill_between(TS, [r["se_boot"] for r in sub], [r["se_boot_q90"] for r in sub], alpha=0.12, color=c)
    ax.axhline(cap, color="k", ls="--", lw=1, label=f"筛选门槛 {cap}")
    ax.set_xlabel("训练窗 T")
    ax.set_ylabel("bootstrap beta 标准误")
    ax.set_title("beta 稳定性：真协整收敛，伪协整不收敛")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save(fig, "fig2_se_beta.png")

    # 图3：开仓率随 T
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for sp, ls in ((False, "-"), (True, "--")):
        sub = [r for r in e1 if r["spurious"] == sp]
        for m, lab in (("plug", "插件"), ("filter", "自助筛")):
            ax.plot(TS, [r[m]["opened_rate"] for r in sub], marker="o", ls=ls,
                    label=f"{'真' if not sp else '伪'}·{lab}")
    ax.set_xlabel("训练窗 T")
    ax.set_ylabel("允许开仓的重复比例")
    ax.set_title("自助筛在伪协整短样本里拒开")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save(fig, "fig3_open_rate.png")

    # 图4：成本扫描（T=60）
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, sp, title in ((axs[0], False, "真协整 T=200"), (axs[1], True, "伪协整 T=200")):
        sub = [r for r in e3 if r["spurious"] == sp]
        for m, lab, c in (("plug", "插件", "#c0392b"), ("filter", "自助筛", "#2e8b57")):
            ax.plot(COSTS, [r[m]["sharpe"] for r in sub], marker="o", label=lab, color=c)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("单边成本（bp）")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    _save(fig, "fig4_cost_scan.png")

    # 图5：phi 与厚尾稳健性
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    for m, lab, c in (("plug", "插件", "#c0392b"), ("boot", "自助阈值", "#1f77b4"), ("filter", "自助筛", "#2e8b57")):
        axs[0].plot(PHIS, [r[m]["sharpe"] for r in e4], marker="o", label=lab, color=c)
    axs[0].set_title("均值回复速度 φ（T=200，含 2bp）")
    axs[0].set_xlabel("价差 AR(1) φ")
    xs = [0, 1]
    for m, lab, c in (("plug", "插件", "#c0392b"), ("boot", "自助阈值", "#1f77b4"), ("filter", "自助筛", "#2e8b57")):
        axs[1].plot(xs, [r[m]["sharpe"] for r in e5], marker="o", label=lab, color=c)
    axs[1].set_xticks(xs)
    axs[1].set_xticklabels(["正态", "t(3) 厚尾"])
    axs[1].set_title("新息厚尾（T=200，含 2bp）")
    for ax in axs:
        ax.axhline(0, color="k", lw=0.8)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    _save(fig, "fig5_robustness.png")

    result = {
        "设计": {
            "beta_true": BETA_TRUE, "SIG_X": SIG_X, "SIG_U": SIG_U,
            "REPS": REPS, "B": B, "BLOCK": BLOCK, "HOLD": HOLD,
            "entry": ENTRY, "exit": EXIT, "stop": STOP, "stop_loss": STOP_LOSS,
            "se_cap": cap, "seed": SEED,
            "se_probe": probe,
        },
        "exp1_T_scan": e1,
        "exp3_cost_scan": e3,
        "exp4_phi_scan": e4,
        "exp5_heavy_scan": e5,
    }
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
