# -*- coding: utf-8 -*-
"""Bootstrap 重抽样做配对交易：厚尾让常规置信区间失守的受控实验。

本文所有数字的唯一来源。固定种子现场生成数据，不读任何外部文件。
与本站 bootstrap-pairs-trading-small-sample（beta 稳定性当小样本门槛）互补：
那篇把厚尾当稳健性脚注，本篇把厚尾放在正中央——真协整价差的新息从近正态
一路加厚到 t(2.5)，看三件事怎么一起失灵：
  1. beta 的常规 OLS t 置信区间覆盖率 / 宽度；
  2. block bootstrap 百分位区间与 bootstrap-t 区间能不能守住；
  3. 用残差样本 std 设的 ±2σ 开仓阈值，越界率（假信号）怎样飙升，
     以及换成 bootstrap 稳健尺度 / MAD 尺度后能不能救回来。

真值已知：y=βx+u，u 是平稳 AR(1)，新息标准化到单位方差。
运行后在 public/images/bootstrap-pairs-trading-heavy-tail/ 写 5 张图与 results.json，
并在标准输出打印同一份 JSON。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "bootstrap-pairs-trading-heavy-tail")
os.makedirs(OUT, exist_ok=True)

BETA_TRUE = 1.5
SIG_X = 0.015
SIG_U = 0.020
PHI = 0.70
T_TRAIN = 120
HOLD = 240
REPS = 320
B = 199
BLOCK = 8
ENTRY = 2.0
EXIT = 0.5
STOP = 3.5
STOP_LOSS = 0.60
SEED = 20261215
DFS = [0, 30, 10, 6, 4, 3, 2.5]   # 0 表示正态（方差有限基准），其余为 t(df)
BLOCKS = [2, 4, 8, 16, 32]


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def _innov(rng, n, df):
    """标准化到单位方差：df=0 用正态，否则用 t(df)/sqrt(df/(df-2))。"""
    if df == 0:
        return rng.standard_normal(n)
    z = rng.standard_t(df, size=n) / np.sqrt(df / (df - 2.0))
    return z


def _pair(seed, df):
    rng = np.random.default_rng(seed)
    n = T_TRAIN + HOLD + 1
    x = np.cumsum(SIG_X * rng.standard_normal(n))
    z = _innov(rng, n, df)
    u = np.empty(n)
    u[0] = SIG_U * z[0] / np.sqrt(1.0 - PHI * PHI)
    for t in range(1, n):
        u[t] = PHI * u[t - 1] + SIG_U * z[t]
    return x, BETA_TRUE * x + u


def _beta_ols(x, y):
    dx, dy = x - x.mean(), y - y.mean()
    sxx = dx @ dx
    if sxx <= 0:
        return 0.0, 0.0, 0.0
    b = float((dx @ dy) / sxx)
    resid = dy - b * dx
    mse = float(resid @ resid) / max(len(x) - 2, 1)
    se = float(np.sqrt(mse / sxx))
    return b, se, float(np.sqrt(mse))


def _boot_beta(x, y, rng):
    """circular block bootstrap：返回 B 个 beta* 与对应的 bootstrap se_beta*。"""
    n = len(x)
    nb = int(np.ceil(n / BLOCK))
    starts = rng.integers(0, n, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(B, -1)[:, :n] % n
    xb, yb = x[idx], y[idx]
    xc = xb - xb.mean(axis=1, keepdims=True)
    yc = yb - yb.mean(axis=1, keepdims=True)
    den = np.sum(xc * xc, axis=1)
    bb = np.where(den > 0, np.sum(xc * yc, axis=1) / np.maximum(den, 1e-18), 0.0)
    se_star = np.array([
        _beta_ols(xb[i], yb[i])[1] for i in range(B)
    ])
    return bb, se_star


def _hac_se(x, resid, lags=6):
    """Newey-West HAC 标准误（Bartlett 核），修正残差序列相关。"""
    dx = x - x.mean()
    sxx = dx @ dx
    g = dx * resid
    g = g - g.mean()
    om = g @ g
    for h in range(1, lags + 1):
        w = 1.0 - h / (lags + 1)
        om += 2.0 * w * (g[h:] @ g[:-h])
    return float(np.sqrt(max(om, 1e-18)) / sxx)


def _intervals(x, y, seed_boot):
    b, se_ols, _ = _beta_ols(x, y)
    resid = y - b * x
    se_hac = _hac_se(x, resid, 6)
    rng = np.random.default_rng(seed_boot)
    bb, se_star = _boot_beta(x, y, rng)
    tcrit = stats.t.ppf(0.975, len(x) - 2)
    ols_lo, ols_hi = b - tcrit * se_ols, b + tcrit * se_ols
    hac_lo, hac_hi = b - tcrit * se_hac, b + tcrit * se_hac
    pct_lo, pct_hi = np.quantile(bb, [0.025, 0.975])
    tstar = (bb - b) / np.maximum(se_star, 1e-12)
    tq = np.quantile(tstar, [0.025, 0.975])
    bt_lo, bt_hi = b - tq[1] * se_ols, b - tq[0] * se_ols
    return {
        "b": b, "se_ols": se_ols, "se_hac": se_hac,
        "ols": (float(ols_lo), float(ols_hi)),
        "hac": (float(hac_lo), float(hac_hi)),
        "pct": (float(pct_lo), float(pct_hi)),
        "bt": (float(bt_lo), float(bt_hi)),
    }


def _coverage_scan(seed_base):
    rows = []
    for df in DFS:
        cov = {"ols": 0, "hac": 0, "pct": 0, "bt": 0}
        wid = {"ols": [], "hac": [], "pct": [], "bt": []}
        bhats, se_ratios = [], []
        for r in range(REPS):
            x, y = _pair(seed_base + int(df * 1000) * 7 + r * 13, df)
            iv = _intervals(x[:T_TRAIN], y[:T_TRAIN],
                            seed_base + int(df * 1000) * 7 + r * 13 + 5_000_000)
            bhats.append(iv["b"])
            se_ratios.append(iv["se_hac"] / max(iv["se_ols"], 1e-12))
            for m in ("ols", "hac", "pct", "bt"):
                lo, hi = iv[m]
                cov[m] += int(lo <= BETA_TRUE <= hi)
                wid[m].append(hi - lo)
        rows.append({
            "df": df,
            "cov_ols": cov["ols"] / REPS,
            "cov_hac": cov["hac"] / REPS,
            "cov_pct": cov["pct"] / REPS,
            "cov_bt": cov["bt"] / REPS,
            "wid_ols": float(np.median(wid["ols"])),
            "wid_hac": float(np.median(wid["hac"])),
            "wid_pct": float(np.median(wid["pct"])),
            "wid_bt": float(np.median(wid["bt"])),
            "se_b": float(np.std(bhats)),
            "se_hac_over_ols": float(np.median(se_ratios)),
        })
    return rows


def _scale_and_exceed(seed_base):
    """假越界率：平稳残差用 std / bootstrap 稳健尺度 / MAD 尺度标准化后 |z|>2 的比例。"""
    rows = []
    for df in DFS:
        exc = {"std": [], "boot": [], "mad": []}
        widths = {"std": [], "mad": []}
        for r in range(REPS):
            x, y = _pair(seed_base + int(df * 1000) * 7 + r * 13 + 100_000, df)
            xtr, ytr = x[:T_TRAIN], y[:T_TRAIN]
            b, _, _ = _beta_ols(xtr, ytr)
            e_tr = ytr - b * xtr
            e_ho = y[T_TRAIN:] - b * x[T_TRAIN:]
            s_std = float(e_tr.std(ddof=1))
            s_mad = 1.4826 * float(np.median(np.abs(e_tr - np.median(e_tr))))
            rng = np.random.default_rng(seed_base + r * 13 + 200_000)
            bb, _ = _boot_beta(xtr, ytr, rng)
            resid_boot = []
            nb = int(np.ceil(T_TRAIN / BLOCK))
            starts = rng.integers(0, T_TRAIN, size=(B, nb))
            idx = (starts[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(B, -1)[:, :T_TRAIN] % T_TRAIN
            for i in range(B):
                resid_boot.append(np.std(ytr[idx[i]] - bb[i] * xtr[idx[i]], ddof=1))
            s_boot = float(np.median(resid_boot))
            for key, s in (("std", s_std), ("boot", s_boot), ("mad", s_mad)):
                z = (e_ho - np.median(e_tr)) / max(s, 1e-12)
                exc[key].append(float(np.mean(np.abs(z) > ENTRY)))
            widths["std"].append(s_std)
            widths["mad"].append(s_mad)
        rows.append({
            "df": df,
            "exc_std": float(np.median(exc["std"])),
            "exc_boot": float(np.median(exc["boot"])),
            "exc_mad": float(np.median(exc["mad"])),
            "width_std": float(np.median(widths["std"])),
            "width_mad": float(np.median(widths["mad"])),
        })
    return rows


def _backtest(e, center, scale, cost_bp):
    z = (e - center) / scale
    pos = 0
    pnl = np.zeros(len(z) - 1)
    trades = stops = 0
    for t in range(len(z) - 1):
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


def _pnl_scan(seed_base):
    rows = []
    for df in DFS:
        agg = {m: [] for m in ("std", "boot", "mad")}
        for r in range(REPS):
            x, y = _pair(seed_base + int(df * 1000) * 7 + r * 13 + 300_000, df)
            xtr, ytr = x[:T_TRAIN], y[:T_TRAIN]
            b, _, _ = _beta_ols(xtr, ytr)
            e_tr = ytr - b * xtr
            e_ho = y[T_TRAIN:] - b * x[T_TRAIN:]
            center = float(np.median(e_tr))
            s_std = float(e_tr.std(ddof=1))
            s_mad = 1.4826 * float(np.median(np.abs(e_tr - center)))
            rng = np.random.default_rng(seed_base + r * 13 + 400_000)
            bb, _ = _boot_beta(xtr, ytr, rng)
            nb = int(np.ceil(T_TRAIN / BLOCK))
            starts = rng.integers(0, T_TRAIN, size=(B, nb))
            idx = (starts[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(B, -1)[:, :T_TRAIN] % T_TRAIN
            s_boot = float(np.median([np.std(ytr[idx[i]] - bb[i] * xtr[idx[i]], ddof=1) for i in range(B)]))
            for m, s in (("std", s_std), ("boot", s_boot), ("mad", s_mad)):
                agg[m].append(_backtest(e_ho, center, s, 2.0))
        rec = {"df": df}
        for m in ("std", "boot", "mad"):
            rec[m] = {
                "sharpe": float(np.median([a[0] for a in agg[m]])),
                "trades": float(np.median([a[1] for a in agg[m]])),
                "stops": float(np.median([a[2] for a in agg[m]])),
                "cum": float(np.median([a[3] for a in agg[m]])),
            }
        rows.append(rec)
    return rows


def _block_scan(seed_base):
    """厚尾 t(3) 下 block 长度对百分位区间覆盖率/宽度的影响。"""
    global BLOCK
    old = BLOCK
    rows = []
    for bl in BLOCKS:
        BLOCK = bl
        df = 3.0
        cov = 0
        wid = []
        for r in range(REPS):
            x, y = _pair(seed_base + 7000 + r * 13, df)
            iv = _intervals(x[:T_TRAIN], y[:T_TRAIN], seed_base + 7000 + r * 13 + 6_000_000)
            lo, hi = iv["pct"]
            cov += int(lo <= BETA_TRUE <= hi)
            wid.append(hi - lo)
        rows.append({"block": bl, "cov_pct": cov / REPS, "wid_pct": float(np.median(wid))})
    BLOCK = old
    return rows


def _dflabel(df):
    return "正态" if df == 0 else f"t({df:g})"


def main():
    cov = _coverage_scan(SEED)
    exc = _scale_and_exceed(SEED)
    pnl = _pnl_scan(SEED)
    blk = _block_scan(SEED)
    labels = [_dflabel(r["df"]) for r in cov]

    # 图1：beta 区间覆盖率（序列相关才是主犯，厚尾是帮凶）
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    ax.plot(labels, [r["cov_ols"] for r in cov], marker="o", label="朴素 OLS t 区间", color="#c0392b")
    ax.plot(labels, [r["cov_hac"] for r in cov], marker="D", label="HAC 稳健 t 区间", color="#8e44ad")
    ax.plot(labels, [r["cov_pct"] for r in cov], marker="s", label="bootstrap 百分位", color="#1f77b4")
    ax.plot(labels, [r["cov_bt"] for r in cov], marker="^", label="bootstrap-t", color="#2e8b57")
    ax.axhline(0.95, color="k", ls="--", lw=1, label="名义 95%")
    ax.set_ylabel("beta 真值落入区间的比例")
    ax.set_title("第一杀手是序列相关，不是厚尾")
    ax.set_ylim(0.5, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, ncol=2)
    _save(fig, "fig1_coverage.png")

    # 图2：区间宽度（HAC/bootstrap 把区间撑开到接近真波动）
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    ax.plot(labels, [r["wid_ols"] for r in cov], marker="o", label="朴素 OLS", color="#c0392b")
    ax.plot(labels, [r["wid_hac"] for r in cov], marker="D", label="HAC 稳健", color="#8e44ad")
    ax.plot(labels, [r["wid_pct"] for r in cov], marker="s", label="bootstrap 百分位", color="#1f77b4")
    ax.plot(labels, [r["wid_bt"] for r in cov], marker="^", label="bootstrap-t", color="#2e8b57")
    ax.plot(labels, [2 * 1.96 * r["se_b"] for r in cov], marker="x", ls=":",
            color="k", label="真抽样波动 2×1.96sd(β̂)")
    ax.set_ylabel("区间宽度中位数")
    ax.set_title("朴素 OLS 区间太窄，HAC/bootstrap 才够宽")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, ncol=2)
    _save(fig, "fig2_width.png")

    # 图3：假越界率
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    ax.plot(labels, [r["exc_std"] for r in exc], marker="o", label="样本 std 阈值", color="#c0392b")
    ax.plot(labels, [r["exc_boot"] for r in exc], marker="s", label="bootstrap 稳健尺度", color="#1f77b4")
    ax.plot(labels, [r["exc_mad"] for r in exc], marker="^", label="MAD 尺度", color="#2e8b57")
    ax.axhline(0.0455, color="k", ls="--", lw=1, label="正态基准 |z|>2 ≈4.55%")
    ax.set_ylabel("持仓期 |z|>2 的比例")
    ax.set_title("±2σ 阈值在厚尾下的假越界率")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save(fig, "fig3_false_exceed.png")

    # 图4：净夏普与止损次数
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    for m, lab, c in (("std", "样本 std", "#c0392b"), ("boot", "bootstrap 尺度", "#1f77b4"), ("mad", "MAD 尺度", "#2e8b57")):
        axs[0].plot(labels, [r[m]["sharpe"] for r in pnl], marker="o", label=lab, color=c)
        axs[1].plot(labels, [r[m]["stops"] for r in pnl], marker="o", label=lab, color=c)
    axs[0].axhline(0, color="k", lw=0.8)
    axs[0].set_title("净夏普（含 2bp）")
    axs[1].set_title("中位止损次数")
    for ax in axs:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    _save(fig, "fig4_pnl.png")

    # 图5：block 长度敏感性
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    ax.plot(BLOCKS, [r["cov_pct"] for r in blk], marker="o", color="#1f77b4", label="覆盖率")
    ax.axhline(0.95, color="k", ls="--", lw=1, label="名义 95%")
    ax.set_xlabel("block 长度")
    ax.set_ylabel("t(3) 下百分位区间覆盖率")
    ax.set_title("块长对 bootstrap 区间的影响")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save(fig, "fig5_block.png")

    result = {
        "设计": {
            "beta_true": BETA_TRUE, "sig_x": SIG_X, "sig_u": SIG_U, "phi": PHI,
            "T_train": T_TRAIN, "hold": HOLD, "REPS": REPS, "B": B,
            "block": 8, "entry": ENTRY, "exit": EXIT, "stop": STOP,
            "stop_loss": STOP_LOSS, "seed": SEED, "dfs": DFS, "blocks": BLOCKS,
        },
        "exp1_coverage": cov,
        "exp2_exceed": exc,
        "exp3_pnl": pnl,
        "exp4_block": blk,
    }
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
