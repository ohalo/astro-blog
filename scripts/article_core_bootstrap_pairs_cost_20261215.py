"""Bootstrap 配对交易的成本敏感性：共同随机数下的受控实验。

所有随机性由固定种子决定；结果同时写入 public/images/<slug>/results.json 并打印到 stdout。
文章代码块即本文件，exec 复跑输出必须与 results.json 深度相等。
"""
import os
import json
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "bootstrap-pairs-trading-cost-sensitivity"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261215
B = 199
N_PAIR = 240
T_TR = 120
T_TE = 120
BLOCK = 8
COSTS = [0.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0]  # bp，单边换手扣


def _noise(rng, n, df=5):
    z = rng.standard_t(df, n)
    return z / np.sqrt(df / (df - 2.0))


def _block_index(rng, length, block):
    """移动块重抽索引：块起点均匀，块内连续，越界回绕。"""
    nblk = int(np.ceil(length / block))
    starts = rng.integers(0, length, (B, nblk))
    off = np.arange(block)[None, :]
    idx = (starts[:, :, None] + off[None, :, :]) % length
    return idx.reshape(B, nblk * block)[:, :length]


def _make_pairs():
    """生成持续度异质的价差；含不可套利的共同冲击，使组合夏普落在现实量级。"""
    rng = np.random.default_rng(SEED)
    T = T_TR + T_TE
    x = np.cumsum(rng.normal(0, 0.015, (N_PAIR, T)), axis=1)
    phi = rng.uniform(0.20, 0.85, N_PAIR)
    beta = np.full(N_PAIR, 1.4)
    innov = _noise(rng, N_PAIR * T) * 0.010
    innov = innov.reshape(N_PAIR, T)
    common = _noise(rng, T) * 0.004  # 所有对共享，不可分散
    resid = np.zeros_like(innov)
    scale = np.sqrt(1.0 - phi ** 2)
    for t in range(1, T):
        resid[:, t] = phi * resid[:, t - 1] + scale * (innov[:, t] + common[t])
    y = beta[:, None] * x + resid
    return x, y, phi, beta


def _estimate_one(x, y, phi_true, i):
    """训练窗估 beta 与三种标准误；block 用残差移动块自助。"""
    xt, yt = x[:T_TR], y[:T_TR]
    xc = xt - xt.mean()
    sxx = float(xc @ xc)
    bh = float(xc @ (yt - yt.mean()) / sxx)
    e = yt - bh * xt
    se_e = float(np.std(e, ddof=1))
    se_normal = se_e / np.sqrt(sxx)
    se_true = se_normal * np.sqrt((1.0 + phi_true) / (1.0 - phi_true))

    rng = np.random.default_rng(SEED + i)
    idx = _block_index(rng, T_TR, BLOCK)
    ys = bh * xt[None, :] + e[idx]
    xcs = xt[None, :] - xt.mean()
    bstar = (xcs * (ys - ys.mean(axis=1, keepdims=True))).sum(axis=1) / sxx
    se_block = float(np.std(bstar, ddof=1))
    z_trade = (y[T_TR:] - bh * x[T_TR:]) / se_e
    return se_e, se_normal, se_block, se_true, z_trade


def _trade(z, entry, exit_band=0.5, max_hold=10):
    """超阈值开反向仓，回到内带或超时平；当日收盘建仓，次日吃价差变化。"""
    n = len(z)
    pos = np.zeros(n)
    holding = 0
    side = 0
    for t in range(n):
        if side != 0:
            holding += 1
            if abs(z[t]) < exit_band or holding >= max_hold:
                side = 0
                holding = 0
        if side == 0 and abs(z[t]) > entry:
            side = -1 if z[t] > 0 else 1
            holding = 0
            pos[t] = side
        else:
            pos[t] = side
    pnl = np.zeros(n)
    if n > 1:
        pnl[1:] = pos[:-1] * (z[1:] - z[:-1])
    turnover = np.abs(np.diff(np.concatenate([[0.0], pos])))
    return pnl, turnover


def _run_portfolio(zs, entries, cost_unit):
    port = np.zeros(T_TE)
    turn = np.zeros(T_TE)
    for z, k in zip(zs, entries):
        p, t = _trade(z, k)
        port += (p - cost_unit * t) / len(zs)
        turn += t / len(zs)
    sd = float(port.std(ddof=1))
    sh = float(port.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0
    return sh, float(turn.mean())


def exp_main():
    x, y, phi, beta = _make_pairs()
    est = [_estimate_one(x[i], y[i], phi[i], i) for i in range(N_PAIR)]
    se_e = np.array([e[0] for e in est])
    se_normal = np.array([e[1] for e in est])
    se_block = np.array([e[2] for e in est])
    se_true = np.array([e[3] for e in est])
    zs = [e[4] for e in est]
    avg_se = float(se_e.mean())

    # 开仓阈值：用标准误相对大小调门。低 SE 的对子多给机会，高 SE 的少碰。
    def thresholds(se):
        raw = 2.0 * se / np.median(se)
        return np.clip(raw, 1.2, 3.5)

    entries = {
        "fixed": np.full(N_PAIR, 2.0),
        "normal": thresholds(se_normal),
        "block": thresholds(se_block),
        "oracle": thresholds(se_true),
    }
    table = {}
    for c in COSTS:
        cu = c * 1e-4 / avg_se
        row = {}
        for name in entries:
            sh, tn = _run_portfolio(zs, entries[name], cu)
            row[name] = {"sharpe": sh, "turnover": tn}
        table[str(int(c))] = row

    # 配对差：同一批路径，block 门槛与固定门槛的组合日收益差
    paired = {}
    for c in COSTS:
        cu = c * 1e-4 / avg_se
        pnls = [_trade(z, k)[0] for z, k in zip(zs, entries["block"])]
        turns = [_trade(z, k)[1] for z, k in zip(zs, entries["block"])]
        pnlf = [_trade(z, k)[0] for z, k in zip(zs, entries["fixed"])]
        turnf = [_trade(z, k)[1] for z, k in zip(zs, entries["fixed"])]
        d = np.mean([p - cu * t for p, t in zip(pnls, turns)], axis=0)
        d -= np.mean([p - cu * t for p, t in zip(pnlf, turnf)], axis=0)
        sd = float(d.std(ddof=1))
        paired[str(int(c))] = {
            "mean_diff": float(d.mean()),
            "se_diff": sd / np.sqrt(len(d)),
            "t": float(d.mean() / (sd / np.sqrt(len(d)))),
        }

    lo = phi <= np.median(phi)
    ratio = {
        "low_phi": float(np.mean(se_block[lo] / se_normal[lo])),
        "high_phi": float(np.mean(se_block[~lo] / se_normal[~lo])),
        "true_phi_low": float(phi[lo].mean()),
        "true_phi_high": float(phi[~lo].mean()),
        "entry_block_low": float(entries["block"][lo].mean()),
        "entry_block_high": float(entries["block"][~lo].mean()),
    }
    rho_se = float(stats.spearmanr(phi, se_block / se_normal).statistic)
    # 固定门槛下，低持续度与高持续度组的每笔平均收益（检验分组是否有真实经济差异）
    pnl_by_group = {}
    for label, mask in (("low", lo), ("high", ~lo)):
        vals = []
        for i in np.where(mask)[0]:
            p, _ = _trade(zs[i], 2.0)
            vals.append(float(p.sum()))
        pnl_by_group[label] = float(np.mean(vals))
    return {
        "seed": SEED,
        "n_pair": N_PAIR,
        "B": B,
        "block": BLOCK,
        "t_train": T_TR,
        "t_trade": T_TE,
        "phi_mean": float(phi.mean()),
        "se_ratio": {
            "block_over_normal_mean": float(np.mean(se_block / se_normal)),
            "true_over_normal_mean": float(np.mean(se_true / se_normal)),
            "block_over_true_mean": float(np.mean(se_block / se_true)),
            "spearman_phi_vs_block_ratio": rho_se,
        },
        "phi_groups": ratio,
        "group_pnl_fixed": pnl_by_group,
        "table": table,
        "paired": paired,
        "avg_resid_sd": avg_se,
    }, {"phi": phi, "se_normal": se_normal, "se_block": se_block,
        "entry_block": entries["block"]}


def exp_sensitivity():
    """换块长，看 block 标准误是否真的随自相关被识别。"""
    x, y, phi, beta = _make_pairs()
    out = {}
    for blk in (1, 4, 8, 16, 32):
        ses = []
        for i in range(0, N_PAIR, 4):
            xt = x[i, :T_TR]
            xc = xt - xt.mean()
            sxx = float(xc @ xc)
            bh = float(xc @ (y[i, :T_TR] - y[i, :T_TR].mean()) / sxx)
            e = y[i, :T_TR] - bh * xt
            rng = np.random.default_rng(SEED + i)
            idx = _block_index(rng, T_TR, blk)
            ys = bh * xt[None, :] + e[idx]
            bstar = (xc[None, :] * (ys - ys.mean(axis=1, keepdims=True))).sum(axis=1) / sxx
            ses.append(np.std(bstar, ddof=1) / (np.std(e, ddof=1) / np.sqrt(sxx)))
        out[f"block{blk}"] = float(np.mean(ses))
    return out


def plot_all(res, sens):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang HK", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, name), dpi=140)
        plt.close(fig)

    costs = COSTS
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for name, col in (("fixed", "#7c7c7c"), ("normal", "#e45756"),
                      ("block", "#4c78a8"), ("oracle", "#54a24b")):
        ax.plot(costs, [res["table"][str(int(c))][name]["sharpe"] for c in costs],
                marker="o", label=name, color=col)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("单边成本 (bp)")
    ax.set_ylabel("净夏普 (年化)")
    ax.set_title("自适应开仓门槛的成本扫描（共同路径）")
    ax.legend()
    save(fig, "fig1_cost_sharpe.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for name, col in (("fixed", "#7c7c7c"), ("block", "#4c78a8")):
        ax.plot(costs, [res["table"][str(int(c))][name]["turnover"] for c in costs],
                marker="s", label=name, color=col)
    ax.set_xlabel("单边成本 (bp)")
    ax.set_ylabel("日均换手")
    ax.set_title("门槛自适应带来的额外交易")
    ax.legend()
    save(fig, "fig2_turnover.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(costs, [res["paired"][str(int(c))]["mean_diff"] for c in costs],
            marker="o", color="#e45756")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("单边成本 (bp)")
    ax.set_ylabel("block − fixed 组合日收益差")
    ax.set_title("配对差：成本如何吃掉自适应门槛的优势")
    save(fig, "fig3_paired_diff.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    g = res["phi_groups"]
    ax.bar(["低持续度", "高持续度"], [g["low_phi"], g["high_phi"]],
           color=["#54a24b", "#f58518"])
    ax.axhline(1, color="k", ls="--", lw=1)
    ax.set_ylabel("block SE / OLS SE")
    ax.set_title(f"块自助识别自相关：Spearman={res['se_ratio']['spearman_phi_vs_block_ratio']:.3f}")
    save(fig, "fig4_se_inflation.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ks = sorted(sens, key=lambda k: int(k.replace("block", "")))
    ax.plot([int(k.replace("block", "")) for k in ks], [sens[k] for k in ks],
            marker="o", color="#4c78a8")
    ax.axhline(1, color="k", ls="--", lw=1)
    ax.set_xlabel("块长")
    ax.set_ylabel("block SE / OLS SE (均值)")
    ax.set_title("块长敏感性：块长太短看不见自相关")
    save(fig, "fig5_block_length.png")


def main():
    res, _ = exp_main()
    res["sensitivity"] = exp_sensitivity()
    plot_all(res, res["sensitivity"])
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
