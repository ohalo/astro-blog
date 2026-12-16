"""配对交易 Bootstrap 的设定偏误：共同随机数下的受控实验。

对偶对作为独立蒙特卡洛单元；同一份随机数上比较四种标准误/区间：
iid 配对自助、残差块自助、Newey-West HAC、近窗估计。
三种真实 DGP：设定正确、训练窗内波动区制切换、beta 在中点跳变。
结果写入 public/images/<slug>/results.json，stdout 打印同一份 JSON。
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "bootstrap-pairs-trading-misspecification"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261216
N_PAIR = 600
T_TR = 120
T_TE = 120
B = 199
BLOCK = 8
HAC_L = 6
LOCAL_W = 40
Z = 1.959963984540054


def _simulate(scenario, rng):
    """生成 N_PAIR 对 (x,y)；返回 x,y,真 beta 终点,残差真波动路径。"""
    T = T_TR + T_TE
    x = np.cumsum(rng.normal(0, 0.015, (N_PAIR, T)), axis=1)
    phi = 0.0  # 基线残差独立，单独隔离异方差与结构突变的设定偏误
    scale = 1.0
    eps = rng.normal(0, 0.010, (N_PAIR, T))
    if scenario == "vol_regime":
        sig = np.where(np.arange(T) < 60, 0.30, 2.80)
        eps = eps * sig[None, :]
    else:
        sig = np.ones(T)
    e = np.zeros_like(eps)
    for t in range(1, T):
        e[:, t] = phi * e[:, t - 1] + scale * eps[:, t]
    if scenario == "jump":
        beta_path = np.where(np.arange(T) < 60, 1.40, 1.75)
        beta_truth = 1.75
    else:
        beta_path = np.full(T, 1.40)
        beta_truth = 1.40
    y = beta_path[None, :] * x + e
    return x, y, beta_truth, e, sig


def _ciences(x, y, idx_block, idx_iid, hac_L=HAC_L, local_w=LOCAL_W, need_pair=True):
    """逐对计算点估计、四种标准误、局部窗估计。"""
    xt = x[:, :T_TR]
    yt = y[:, :T_TR]
    xc = xt - xt.mean(axis=1, keepdims=True)
    sxx = (xc * xc).sum(axis=1)
    xbar = xt.mean(axis=1)
    ybar = yt.mean(axis=1)
    bh = (xc * (yt - ybar[:, None])).sum(axis=1) / sxx
    e = yt - bh[:, None] * xt

    se_iid = np.sqrt((e * e).sum(axis=1) / (T_TR - 2) / sxx)

    # Newey-West Bartlett 核
    g = xc * e
    S = (g * g).sum(axis=1).copy()
    for lag in range(1, hac_L + 1):
        w = 1 - lag / (hac_L + 1)
        S += 2 * w * (g[:, lag:] * g[:, :-lag]).sum(axis=1)
    se_hac = np.sqrt(S / sxx ** 2)

    # 残差块自助（所有对共用索引，共同随机数）
    eb = e[:, idx_block]
    yb = bh[:, None, None] * xt[:, None, :] + eb
    ybc = yb - yb.mean(axis=2, keepdims=True)
    bstar_blk = (xc[:, None, :] * ybc).sum(axis=2) / sxx[:, None]
    se_blk = bstar_blk.std(axis=1, ddof=1)

    # iid 配对自助（同一批索引，共同随机数）
    if need_pair:
        xs = xt[:, idx_iid]
        ys = yt[:, idx_iid]
        xsc = xs - xs.mean(axis=2, keepdims=True)
        ysc = ys - ys.mean(axis=2, keepdims=True)
        bstar_iid = (xsc * ysc).sum(axis=2) / (xsc * xsc).sum(axis=2)
        se_pair = bstar_iid.std(axis=1, ddof=1)
    else:
        se_pair = np.full(N_PAIR, np.nan)

    # 近窗 OLS + 解析 iid 标准误
    xl = xt[:, -local_w:]
    yl = yt[:, -local_w:]
    xcl = xl - xl.mean(axis=1, keepdims=True)
    sxxl = (xcl * xcl).sum(axis=1)
    bl = (xcl * (yl - yl.mean(axis=1, keepdims=True))).sum(axis=1) / sxxl
    el = yl - bl[:, None] * xl
    se_loc = np.sqrt((el * el).sum(axis=1) / (local_w - 2) / sxxl)
    return dict(bh=bh, se_iid=se_iid, se_hac=se_hac, se_blk=se_blk,
                se_pair=se_pair, bl=bl, se_loc=se_loc, e=e, xt=xt, xc=xc, sxx=sxx)


def _trade(z, spread, entry, exit_band=0.5, max_hold=10):
    """价差 z 超阈值反向开仓，回内带或满 10 天平；返回仓位与逐日收益。"""
    n = z.shape[1]
    pos = np.zeros(z.shape)
    side = np.zeros(z.shape[0])
    holding = np.zeros(z.shape[0], dtype=int)
    for t in range(n):
        active = side != 0
        holding[active] += 1
        close = active & ((np.abs(z[:, t]) < exit_band) | (holding >= max_hold))
        side[close] = 0
        holding[close] = 0
        fresh = (side == 0) & (np.abs(z[:, t]) > entry)
        side[fresh] = np.where(z[fresh, t] > 0, -1.0, 1.0)
        holding[fresh] = 0
        pos[:, t] = side
    pnl = pos[:, :-1] * (spread[:, 1:] - spread[:, :-1])
    return pos, pnl


def _coverage(best, se, truth):
    lo, hi = best - Z * se, best + Z * se
    return float(np.mean((lo <= truth) & (truth <= hi))), float(np.mean(hi - lo)), \
        float(np.mean(best - truth))


def exp_main():
    rng = np.random.default_rng(SEED)
    out = {}
    for scen in ("correct", "vol_regime", "jump"):
        x, y, truth, eres, sig = _simulate(scen, rng)
        idx_rng = np.random.default_rng(SEED + 7)
        nblk = int(np.ceil(T_TR / BLOCK))
        starts = idx_rng.integers(0, T_TR, (B, nblk))
        off = np.arange(BLOCK)[None, :]
        idx_blk = ((starts[:, :, None] + off[None, :, :]) % T_TR).reshape(B, -1)[:, :T_TR]
        idx_iid = idx_rng.integers(0, T_TR, (B, T_TR))
        c = _ciences(x, y, idx_blk, idx_iid)
        row = {}
        for name, (b, s) in {
            "iid": (c["bh"], c["se_iid"]), "pair_boot": (c["bh"], c["se_pair"]),
            "block_boot": (c["bh"], c["se_blk"]), "hac": (c["bh"], c["se_hac"]),
            "local_window": (c["bl"], c["se_loc"]),
        }.items():
            cov, width, bias = _coverage(b, s, truth)
            row[name] = dict(coverage=cov, width=width, bias=bias,
                             rmse=float(np.sqrt(np.mean((b - truth) ** 2))))
        out[scen] = row

        if scen == "vol_regime":
            scan = {}
            for blk in (1, 2, 4, 8, 16, 32):
                nb = int(np.ceil(T_TR / blk))
                st = idx_rng.integers(0, T_TR, (B, nb))
                ii = ((st[:, :, None] + np.arange(blk)[None, :]) % T_TR).reshape(B, -1)[:, :T_TR]
                cc = _ciences(x, y, ii, idx_iid, need_pair=False)
                cov, width, _ = _coverage(cc["bh"], cc["se_blk"], truth)
                scan[str(blk)] = dict(coverage=cov, width=width,
                                      ratio=float(np.mean(cc["se_blk"] / cc["se_iid"])))
            out["block_scan"] = scan
            # 波动区制下的越界率：用统一 se_iid 与 block se 分别定门槛
            se_e = np.sqrt((c["e"] ** 2).sum(axis=1) / (T_TR - 2))
            se_recent = np.sqrt((c["e"][:, -40:] ** 2).sum(axis=1) / 38)
            spread_v = y[:, T_TR:] - c["bh"][:, None] * x[:, T_TR:]
            z_pair = spread_v / se_e[:, None]
            z_blk = spread_v / (c["se_blk"] / c["se_iid"] * se_e)[:, None]
            z_recent = spread_v / se_recent[:, None]
            out["vol_breach"] = {}
            for label, zz in (("full_scale", z_pair), ("block_scale", z_blk),
                              ("recent_scale", z_recent)):
                pos, _ = _trade(zz, spread_v, 2.0)
                # 真实残差绝对值小于 1 倍真波动时开仓 = 假越界
                true_e = eres[:, T_TR:] / sig[None, T_TR:]
                false = (np.abs(zz) > 2.0) & (np.abs(true_e) < 1.0)
                out["vol_breach"][label] = dict(
                    false_entry_rate=float(false.mean()),
                    trigger_rate=float((np.abs(zz) > 2.0).mean()),
                    low_vol_false=float(false[:, :60].mean()),
                    high_vol_false=float(false[:, 60:].mean()))

        if scen == "jump":
            out["break_scan"] = {}
            # x 与残差复用，只改真 beta 路径来算不同跳幅的理论目标估计误差
            for delta in (0.0, 0.1, 0.2, 0.35, 0.5):
                truth_d = 1.40 + delta
                # 用相同的估计量重算乘法近似：beta_hat_new = beta_hat + delta*w
                # w 为 post 段 x 在回归中的权重；这里直接重生成同一 x 的 y（共同随机数）
                bp = np.where(np.arange(T_TR) < 60, 1.40, 1.40 + delta)
                e0 = eres  # 独立残差：不同跳幅共用同一份扰动（共同随机数）
                yd = np.empty_like(y)
                yd[:, :T_TR] = bp[None, :] * x[:, :T_TR] + e0[:, :T_TR]
                yd[:, T_TR:] = (1.40 + delta) * x[:, T_TR:] + e0[:, T_TR:]
                cc = _ciences(x, yd, idx_blk, idx_iid, need_pair=False)
                cov_f, _, bias_f = _coverage(cc["bh"], cc["se_iid"], truth_d)
                cov_l, _, bias_l = _coverage(cc["bl"], cc["se_loc"], truth_d)
                out["break_scan"][str(delta)] = dict(
                    full_coverage=cov_f, local_coverage=cov_l,
                    full_bias=bias_f, local_bias=bias_l)
            out["window_scan"] = {}
            for w in (10, 20, 30, 40, 60, 80, 120):
                cc = _ciences(x, y, idx_blk, idx_iid, local_w=w, need_pair=False)
                cov, width, bias = _coverage(cc["bl"], cc["se_loc"], truth)
                out["window_scan"][str(w)] = dict(
                    coverage=cov, width=width, bias=bias,
                    mse=float(np.mean((cc["bl"] - truth) ** 2)),
                    bias_sq=bias ** 2,
                    var=float(np.var(cc["bl"])))
            # 交易后果：同一批测试路径，全窗 beta 与近窗 beta 对决
            se_e = np.sqrt((c["e"] ** 2).sum(axis=1) / (T_TR - 2))
            trades = {}
            for name, bh in (("full_window", c["bh"]), ("local_window", c["bl"])):
                spread = y[:, T_TR:] - bh[:, None] * x[:, T_TR:]
                zt = spread / se_e[:, None]
                true_e = y[:, T_TR:] - 1.75 * x[:, T_TR:]
                pos, pnl_book = _trade(zt, spread, 2.0)
                pnl_true = pos[:, :-1] * (true_e[:, 1:] - true_e[:, :-1])
                false = (np.abs(zt) > 2.0) & (np.abs(true_e) < 0.010)
                trades[name] = dict(
                    false_entry_rate=float(false.mean()),
                    daily_pnl=float(pnl_book.mean()),
                    pnl_true=float(pnl_true.mean()),
                    turnover=float(np.abs(np.diff(np.concatenate(
                        [np.zeros((N_PAIR, 1)), pos], axis=1))).mean()))
            out["trading"] = trades
    return out


def plot_all(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang HK", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, name), dpi=140)
        plt.close(fig)

    methods = ("iid", "pair_boot", "block_boot", "hac", "local_window")
    labels = ("iid SE", "配对自助", "块自助", "HAC", "近窗")
    scens = ("correct", "vol_regime", "jump")
    scn_lab = ("设定正确", "波动区制", "beta 跳变")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    w = 0.16
    for i, (m, lab) in enumerate(zip(methods, labels)):
        vals = [res[s][m]["coverage"] for s in scens]
        ax.bar(np.arange(3) + (i - 2) * w, vals, w, label=lab)
    ax.axhline(0.95, color="k", ls="--", lw=1)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(scn_lab)
    ax.set_ylabel("95% CI 覆盖率")
    ax.set_title("三种真实 DGP 下，同一个 95% 区间能覆盖多少真值")
    ax.legend(ncol=5, fontsize=8)
    save(fig, "fig1_coverage.png")

    fig, axs = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, key, title in ((axs[0], "width", "平均区间宽度"),
                           (axs[1], "absbias", "点估计绝对偏误")):
        for i, (m, lab) in enumerate(zip(methods, labels)):
            vals = [res[s][m]["width"] for s in scens] if key == "width" else \
                [abs(res[s][m]["bias"]) for s in scens]
            ax.bar(np.arange(3) + (i - 2) * w, vals, w, label=lab)
        ax.set_xticks(np.arange(3))
        ax.set_xticklabels(scn_lab)
        ax.set_title(title)
    axs[0].legend(ncol=5, fontsize=8)
    save(fig, "fig2_width_bias.png")

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    ax = axs[0]
    ks = sorted(res["block_scan"], key=int)
    ax.plot([int(k) for k in ks], [res["block_scan"][k]["coverage"] for k in ks],
            marker="o", color="#4c78a8", label="块自助覆盖率")
    ax.axhline(0.95, color="k", ls="--", lw=1, label="名义 95%")
    ax.set_xlabel("块长（天）")
    ax.set_ylabel("覆盖率")
    ax.set_title("块长扫描：自助区间并未随块长变好")
    ax.legend(fontsize=8)
    ax = axs[1]
    vb = res["vol_breach"]
    names = ("full_scale", "block_scale", "recent_scale")
    ax.bar(range(3), [vb[n]["false_entry_rate"] for n in names],
           color=["#e45756", "#f58518", "#54a24b"])
    ax.set_xticks(range(3))
    ax.set_xticklabels(("全程 SE", "块自助 SE", "近窗 SE"))
    ax.set_ylabel("假越界率")
    ax.set_title("波动切换：近窗尺度才压住假信号")
    save(fig, "fig3_block_length.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ks = sorted(res["window_scan"], key=int)
    ax.plot([int(k) for k in ks], [res["window_scan"][k]["coverage"] for k in ks],
            marker="o", color="#54a24b", label="近窗覆盖率（右轴）")
    ax2 = ax.twinx()
    ax2.plot([int(k) for k in ks], [res["window_scan"][k]["mse"] for k in ks],
             marker="s", color="#e45756", label="MSE（左轴→右轴）")
    ax.axhline(0.95, color="gray", ls="--", lw=1)
    ax.set_xlabel("近窗长度（天）")
    ax.set_ylabel("覆盖率")
    ax2.set_ylabel("MSE")
    ax.set_title("beta 跳变：窗口越短偏差越小、方差越大")
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")
    save(fig, "fig4_window_tradeoff.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    names = ("full_window", "local_window")
    vals = [res["trading"][n]["false_entry_rate"] for n in names]
    pnl = [res["trading"][n]["pnl_true"] for n in names]
    x = np.arange(2)
    ax.bar(x - 0.18, vals, 0.36, color="#f58518", label="假越界率")
    ax2 = ax.twinx()
    ax2.bar(x + 0.18, pnl, 0.36, color="#4c78a8", label="日均价差收益")
    ax.set_xticks(x)
    ax.set_xticklabels(("全窗 beta", "近窗 beta"))
    ax.set_ylabel("假越界率")
    ax2.set_ylabel("真实残差日均收益")
    ax.set_title("设定偏误的交易代价：错 beta 制造假信号")
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")
    save(fig, "fig5_trading.png")


def main():
    res = exp_main()
    plot_all(res)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
