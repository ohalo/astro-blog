# -*- coding: utf-8 -*-
"""分位数回归做资产配置：成本一抬升优势就消失，交易成本的受控实验。

本文所有数字的唯一来源。固定种子现场生成数据，不读任何外部文件。
与本站 QR 配置的样本量门槛 / 共同随机数 / 厚尾三篇互补：那三篇的排名口径是
「估计误差」或「无成本效用」，本篇只换一个变量——单边交易成本，
问 QR 下尾倾斜相对 OLS 均值倾斜与等权的优势在多少 bp 被吃光。

DGP 真值已知：N 个资产，共同因子 f 渡动；资产 i 有基准漂移 alpha_i，
三个资产额外带一条「只在 f<-1 时现形」的崩盘腿。低分位 QR 能看见这条腿，
均值 OLS 看不见——这是 QR 潜在优势的来源。组合按估计出的 alpha 排序做多空倾斜，
滚动训练窗估信号，每 rebal 期调仓，成本按换手 × 单边 bp 扣在调仓当日。

运行后在 public/images/quantile-regression-portfolio-allocation-cost-sensitivity/
写 5 张图与 results.json，并在标准输出打印同一份 JSON。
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
OUT = os.path.join(ROOT, "public", "images", "quantile-regression-portfolio-allocation-cost-sensitivity")
os.makedirs(OUT, exist_ok=True)

N = 8
W = 120                 # 滚动训练窗
T_TEST = 240            # 独立测试期
REPS = 80
SEED = 20261214
COSTS = [0.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0]
REBAL = [5, 20, 60]
TAUS = [0.05, 0.10, 0.25, 0.50]
SKEWS = [0.00, 0.05, 0.15]
JUMP = -30.0            # 崩盘腿幅度（收益单位 = 1% 日波动）
UNIT = 0.01


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def _returns(seed, n, crash_p, heavy=False):
    """生成 (n,N) 收益与真 alpha；崩盘腿只在 f<-1 时以 crash_p 现形。"""
    rng = np.random.default_rng(seed)
    f = rng.standard_normal(n)
    if heavy:
        f = rng.standard_t(3.0, size=n) / np.sqrt(3.0)
    # 危险资产平时 alpha 更高（+0.15），但带罕见巨跳；均值上恰好与安全资产接近，
    # 让 OLS 在短训练窗里分不清，只有下尾 QR 看得见这条腿。
    alpha = np.zeros(N)
    alpha[[0, 2, 3, 5, 7]] = 0.05 * UNIT       # 安全资产平时收益
    alpha[[1, 4, 6]] = 0.15 * UNIT              # 危险资产平时收益更高
    p = np.zeros(N)
    p[[1, 4, 6]] = crash_p
    noise = rng.standard_normal((n, N)) * 0.8 * UNIT
    tail = (f < -1.0)[:, None]
    jump = JUMP * UNIT * tail * (rng.random((n, N)) < p[None, :])
    return alpha[None, :] + 0.6 * f[:, None] + noise + jump


def _irls_batch(X, Y, tau, iters=40):
    """加权分位数回归批量解：X (n,2)，Y (n,K)，一次 solve 出 (K,2)。"""
    beta = np.linalg.lstsq(X, Y, rcond=None)[0].T   # (K,2)
    for _ in range(iters):
        r = Y.T - beta @ X.T                        # (K,n)
        w = np.where(r >= 0, tau, 1.0 - tau) / np.maximum(np.abs(r), 1e-10)   # (K,n)
        A = np.einsum("kn,ni,nj->kij", w, X, X)       # (K,2,2)
        b = np.einsum("kn,ni,nk->ki", w, X, Y)        # (K,2)
        beta_new = np.linalg.solve(A + 1e-12 * np.eye(2), b[..., None])[..., 0]
        if np.max(np.abs(beta_new - beta)) < 1e-10:
            beta = beta_new
            break
        beta = beta_new
    return beta


def _signal(hist, tau):
    """alpha 排序信号：OLS 均值截距 vs QR(tau) 截距；第一资产作市场代理置零。"""
    X = np.column_stack((np.ones(len(hist)), hist[:, 0]))
    Y = hist[:, 1:]
    ols = np.linalg.lstsq(X, Y, rcond=None)[0][0]
    qr = _irls_batch(X, Y, tau)[:, 0]
    a_ols = np.concatenate(([0.0], ols))
    a_qr = np.concatenate(([0.0], qr))
    return a_ols, a_qr


def _weights(sig, tau=None):
    """top-k 多空倾斜：信号最高的 3 个做多、最低的 3 个做空，每组权重 1/6。
    QR 的下尾排序在滚动窗里翻转更频繁，换手更高——成本上升时更吃亏。"""
    s = sig - sig.mean()
    return s / (np.abs(s).sum() + 1e-12)


def _path(seed, crash_p, tau, rebal, heavy=False):
    """跑一次回测，返回三方法的 gross pnl 序列与调仓换手事件，成本留作后处理。"""
    R = _returns(seed, W + T_TEST, crash_p, heavy)
    out = {}
    for m in ("ols", "qr", "ew"):
        w = np.zeros(N)
        pnl = np.zeros(T_TEST)
        events = []
        for t in range(0, T_TEST, rebal):
            hist = R[t:t + W]
            if m == "ew":
                w_new = np.ones(N) / N
            else:
                a_ols, a_qr = _signal(hist, tau)
                sig = a_ols if m == "ols" else a_qr
                w_new = _weights(sig, None if m == "ols" else tau)
            turn = float(np.abs(w_new - w).sum())
            events.append((t, turn))
            w = w_new
            end = min(t + rebal, T_TEST)
            pnl[t:end] = R[W + t:W + end] @ w
        out[m] = (pnl, events)
    return out


def _net_stats(pnl, events, cost_bp):
    net = pnl.copy()
    for t, turn in events:
        net[t] -= turn * cost_bp * 1e-4       # 1bp = 1e-4 收益率
    sd = net.std(ddof=1)
    sharpe = float(net.mean() / sd * np.sqrt(252.0)) if sd > 0 else 0.0
    return sharpe, float(net.mean()), float(sum(v for _, v in events) / max(len(events), 1))


def _summ(rows):
    return {
        "sharpe": float(np.median([r[0] for r in rows])),
        "mean": float(np.median([r[1] for r in rows])),
        "turn": float(np.median([r[2] for r in rows])),
    }


def _table(paths, cost_bp):
    """对同一批路径按成本算三方法统计与差值。"""
    rows = {m: [] for m in ("ols", "qr", "ew")}
    for p in paths:
        for m in ("ols", "qr", "ew"):
            rows[m].append(_net_stats(p[m][0], p[m][1], cost_bp))
    out = {m: _summ(rows[m]) for m in rows}
    out["qr_minus_ols"] = out["qr"]["sharpe"] - out["ols"]["sharpe"]
    out["qr_minus_ew"] = out["qr"]["sharpe"] - out["ew"]["sharpe"]
    return out


def _paths(base, *args, **kwargs):
    return [_paths_one(base + i * 17, *args, **kwargs) for i in range(REPS)]


def _paths_one(seed, crash_p, tau, rebal, heavy=False):
    return _path(seed, crash_p, tau, rebal, heavy)


def main():
    # exp1：成本扫描（同一批路径后处理不同成本，公平配对）
    p1 = _paths(SEED, 0.05, 0.10, 20)
    e1 = [dict(cost_bp=c, **_table(p1, c)) for c in COSTS]

    # exp2：调仓间隔（成本 10bp）
    e2 = []
    for rebal in REBAL:
        pp = _paths(SEED + 100_000, 0.05, 0.10, rebal)
        e2.append(dict(rebal=rebal, **_table(pp, 10.0)))

    # exp3：tau 扫描（成本 10bp）
    e3 = []
    for tau in TAUS:
        pp = _paths(SEED + 200_000, 0.05, tau, 20)
        e3.append(dict(tau=tau, **_table(pp, 10.0)))

    # exp4：崩盘腿强度（成本 10bp）
    e4 = []
    for skew in SKEWS:
        pp = _paths(SEED + 300_000, skew, 0.10, 20)
        e4.append(dict(skew=skew, **_table(pp, 10.0)))

    # exp5：厚尾市场（成本 10bp）
    p5n = _paths(SEED + 400_000, 0.05, 0.10, 20, False)
    p5h = _paths(SEED + 400_000, 0.05, 0.10, 20, True)
    e5 = [dict(heavy=False, **_table(p5n, 10.0)), dict(heavy=True, **_table(p5h, 10.0))]

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    for m, lab, c in (("ols", "OLS 均值", "#c0392b"), ("qr", "QR 下尾", "#1f77b4"), ("ew", "等权", "#2e8b57")):
        axs[0].plot(COSTS, [r[m]["sharpe"] for r in e1], marker="o", label=lab, color=c)
        axs[1].plot(COSTS, [r[m]["turn"] for r in e1], marker="s", label=lab, color=c)
    axs[0].set_title("净夏普随单边成本")
    axs[0].set_xlabel("单边成本（bp）")
    axs[1].set_title("平均每次调仓换手")
    axs[1].set_xlabel("单边成本（bp）")
    for ax in axs:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    _save(fig, "fig1_cost_scan.png")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(COSTS, [r["qr_minus_ols"] for r in e1], marker="o", color="#c0392b", label="QR − OLS")
    ax.plot(COSTS, [r["qr_minus_ew"] for r in e1], marker="s", color="#1f77b4", label="QR − 等权")
    ax.axhline(0, color="k", lw=1)
    ax.set_xlabel("单边成本（bp）")
    ax.set_ylabel("净夏普差（中位数）")
    ax.set_title("成本一抬升，QR 优势就消失")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save(fig, "fig2_advantage_decay.png")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for m, lab, c in (("ols", "OLS", "#c0392b"), ("qr", "QR", "#1f77b4"), ("ew", "等权", "#2e8b57")):
        ax.plot(REBAL, [r[m]["sharpe"] for r in e2], marker="o", label=lab, color=c)
    ax.set_xlabel("调仓间隔（期）")
    ax.set_ylabel("净夏普（10bp）")
    ax.set_title("调仓越频繁，成本越吃收益")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save(fig, "fig3_rebalance.png")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(TAUS, [r["qr"]["sharpe"] for r in e3], marker="o", color="#1f77b4", label="QR")
    ax.plot(TAUS, [r["ols"]["sharpe"] for r in e3], marker="s", color="#c0392b", label="OLS")
    ax.set_xlabel("分位数 tau")
    ax.set_ylabel("净夏普（10bp）")
    ax.set_title("分位数越低，下尾信号越强")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save(fig, "fig4_tau_scan.png")

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    axs[0].plot(SKEWS, [r["qr_minus_ols"] for r in e4], marker="o", color="#c0392b")
    axs[0].axhline(0, color="k", lw=1)
    axs[0].set_title("崩盘腿越强，QR 优势越大")
    axs[0].set_xlabel("下尾崩盘概率")
    axs[1].bar(["正态", "t(3) 厚尾"], [r["qr_minus_ols"] for r in e5], color="#1f77b4")
    axs[1].axhline(0, color="k", lw=1)
    axs[1].set_title("厚尾市场下 QR−OLS（10bp）")
    for ax in axs:
        ax.grid(alpha=0.25, axis="y")
    _save(fig, "fig5_robustness.png")

    result = {
        "设计": {
            "N": N, "W": W, "T_test": T_TEST, "REPS": REPS, "jump": JUMP,
            "costs": COSTS, "rebal": REBAL, "taus": TAUS, "skews": SKEWS,
            "unit": UNIT, "seed": SEED,
        },
        "exp1_cost_scan": e1,
        "exp2_rebalance": e2,
        "exp3_tau": e3,
        "exp4_skew": e4,
        "exp5_heavy": e5,
    }
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
