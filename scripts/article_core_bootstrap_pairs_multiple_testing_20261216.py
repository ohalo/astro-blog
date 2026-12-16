"""配对交易 Bootstrap 多重检验：反复筛选如何把假阳性堆起来。

候选池里有少量真协整对、大量只是随机游走的伪对。每个筛选期用块自助给出
价差均值回归的 p 值，再用四种门槛（朴素/Bonferroni/BH/max-t）筛选；
跨多个筛选期累计至少被选中过一次的伪对比例，并按真实价差结算开仓收益。
结果写入 public/images/<slug>/results.json，stdout 打印同一份 JSON。
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "bootstrap-pairs-trading-multiple-testing"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261216
M = 100
M_TRUE = 10
T = 120
H = 60
B = 2000
BLK = 4
PHI_TRUE = 0.80
SIG = 0.02
ALPHA = 0.05
N_EP = 20


def _make_truth(rng):
    """固定的真假身份：资产池里 M_TRUE 对真协整，其余为随机游走。"""
    is_true = np.zeros(M, dtype=bool)
    is_true[:M_TRUE] = True
    rng.shuffle(is_true)
    return is_true


def _simulate_episode(rng, is_true):
    """生成一个筛选期：训练窗 T 天 + 测试窗 H 天的价差；真对 AR(1) 平稳。"""
    n = T + H
    eps = rng.normal(0, SIG, (M, n))
    s = np.empty((M, n))
    sd0 = SIG / np.sqrt(1 - PHI_TRUE ** 2)
    s[:, 0] = rng.normal(0, sd0, M)
    phi = np.where(is_true, PHI_TRUE, 1.0)
    for t in range(1, n):
        s[:, t] = phi * s[:, t - 1] + eps[:, t]
    return s


def _phi_hat(s):
    """带截距的 AR(1) 系数 OLS：s 为 (M, L)，返回 (M,)。"""
    x, y = s[:, :-1], s[:, 1:]
    xc = x - x.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)
    return (xc * yc).sum(axis=1) / (xc * xc).sum(axis=1)


def _block_index(rng, length):
    """块自助索引：长度 length，块长 BLK，取前 length 个。"""
    nb = int(np.ceil(length / BLK))
    starts = rng.integers(0, length, (nb,))
    off = np.arange(BLK)
    return ((starts[:, None] + off[None, :]) % length).reshape(-1)[:length]


def _bootstrap_pvalues(rng, s_train):
    """块自助在随机游走零下估 phi_hat 零分布，返回每对单侧 p 值与观测统计量。"""
    d = np.diff(s_train, axis=1)          # (M, T-1)
    L = d.shape[1]
    phi_obs = _phi_hat(s_train)
    phi_null = np.empty((M, B))
    for b in range(B):
        idx = _block_index(rng, L)
        db = d[:, idx]                     # (M, L)
        s0 = np.concatenate([np.zeros((M, 1)), np.cumsum(db, axis=1)], axis=1)
        phi_null[:, b] = _phi_hat(s0)
    eps = 1.0 / B
    p = ((phi_null <= phi_obs[:, None]).sum(axis=1) + 1) / (B + 1)
    return p, phi_null, phi_obs


def _bh_select(p, alpha=ALPHA):
    """BH-FDR：返回被选中布尔数组。"""
    m = len(p)
    order = np.argsort(p)
    ps = p[order]
    k = np.where(ps <= alpha * np.arange(1, m + 1) / m)[0]
    sel = np.zeros(m, dtype=bool)
    if len(k):
        sel = p <= ps[k[-1]]
    return sel


def _maxt_select(phi_null, phi_obs, alpha=ALPHA):
    """max-t 控制 FWER：每对先按自身自助零分布 studentize，
    每次 bootstrap 取所有对里最显著的统计量，用其 alpha 分位当统一门槛。"""
    mu = phi_null.mean(axis=1, keepdims=True)
    sd = phi_null.std(axis=1, keepdims=True) + 1e-12
    t_null = (phi_null - mu) / sd                 # (M, B)
    t_obs = (phi_obs[:, None] - mu) / sd          # (M, 1)
    min_t = t_null.min(axis=0)                    # (B,) 每次重抽里最显著的一对
    thr = float(np.quantile(min_t, alpha))
    return (t_obs[:, 0] < thr), thr


def _trade_pnl(z, spread):
    """价差 z 超 2 反向开仓，回内带 0.5 或满 10 天平；返回日均真实价差收益。"""
    n = z.shape[1]
    pos = np.zeros(z.shape)
    side = np.zeros(z.shape[0])
    hold = np.zeros(z.shape[0], dtype=int)
    for t in range(n):
        active = side != 0
        hold[active] += 1
        close = active & ((np.abs(z[:, t]) < 0.5) | (hold >= 10))
        side[close] = 0
        hold[close] = 0
        fresh = (side == 0) & (np.abs(z[:, t]) > 2.0)
        side[fresh] = np.where(z[fresh, t] > 0, -1.0, 1.0)
        hold[fresh] = 0
        pos[:, t] = side
    return (pos[:, :-1] * (spread[:, 1:] - spread[:, :-1])).mean(axis=1)


def exp_main():
    rng = np.random.default_rng(SEED)
    is_true = _make_truth(rng)
    m0 = int((~is_true).sum())
    methods = ("naive", "bonferroni", "bh", "maxt")
    acc = {m: dict(fp=[], tp=[], pnl_true=[], pnl_false=[]) for m in methods}
    ever_spur = {m: np.zeros(M, dtype=int) for m in methods}
    p_true_all, p_false_all = [], []
    maxt_thrs = []

    for ep in range(N_EP):
        s = _simulate_episode(rng, is_true)
        p, phi_null, phi_obs = _bootstrap_pvalues(rng, s[:, :T])
        p_true_all.extend(p[is_true].tolist())
        p_false_all.extend(p[~is_true].tolist())
        sel_maxt, thr = _maxt_select(phi_null, phi_obs, ALPHA)
        maxt_thrs.append(thr)

        sel = {
            "naive": p < ALPHA,
            "bonferroni": p < ALPHA / M,
            "bh": _bh_select(p),
            "maxt": sel_maxt,
        }
        scale = s[:, :T].std(axis=1, keepdims=True) + 1e-12
        pnl = _trade_pnl(s[:, T:] / scale, s[:, T:])
        for m in methods:
            sm = sel[m]
            acc[m]["fp"].append(int(np.sum(sm & ~is_true)))
            acc[m]["tp"].append(int(np.sum(sm & is_true)))
            acc[m]["pnl_true"].extend(pnl[sm & is_true].tolist())
            acc[m]["pnl_false"].extend(pnl[sm & ~is_true].tolist())
            ever_spur[m][~is_true] += sm[~is_true].astype(int)

    out = {"config": dict(M=M, M_TRUE=M_TRUE, M_FALSE=m0, T=T, H=H, B=B,
                          BLK=BLK, N_EP=N_EP, PHI_TRUE=PHI_TRUE, SIG=SIG,
                          ALPHA=ALPHA),
           "methods": {}, "cumulative": {}, "trade": {},
           "p_values": {}, "maxt_threshold_mean": float(np.mean(maxt_thrs))}
    for m in methods:
        fp = np.asarray(acc[m]["fp"], dtype=float)
        tp = np.asarray(acc[m]["tp"], dtype=float)
        fwer = float(np.mean(fp > 0))
        tot_fp, tot_tp = float(fp.sum()), float(tp.sum())
        out["methods"][m] = dict(
            mean_fp=float(fp.mean()), mean_tp=float(tp.mean()),
            fwer=fwer,
            fdr=tot_fp / max(1.0, tot_fp + tot_tp),
            power=float(np.mean(tp / M_TRUE)),
        )
        out["cumulative"][m] = dict(
            ever_selected=float(np.mean(ever_spur[m] > 0)),
            mean_episodes=float(ever_spur[m].sum() / m0),
        )
        pt, pf = acc[m]["pnl_true"], acc[m]["pnl_false"]
        out["trade"][m] = dict(
            true_mean=float(np.mean(pt)) if pt else 0.0,
            false_mean=float(np.mean(pf)) if pf else 0.0,
            n_true=len(pt), n_false=len(pf),
        )
    pf_arr, pt_arr = np.asarray(p_false_all), np.asarray(p_true_all)
    out["p_values"] = dict(
        false_frac_below_005=float(np.mean(pf_arr < 0.05)),
        true_frac_below_005=float(np.mean(pt_arr < 0.05)),
        n_false=len(pf_arr), n_true=len(pt_arr),
    )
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

    methods = ("naive", "bonferroni", "bh", "maxt")
    labels = ("朴素", "Bonferroni", "BH-FDR", "max-t")
    colors = ["#e45756", "#4c78a8", "#54a24b", "#f58518"]
    w = 0.35

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(np.arange(4) - w / 2, [res["methods"][m]["mean_fp"] for m in methods], w,
           color="#e45756", label="伪对入选数")
    ax.bar(np.arange(4) + w / 2, [res["methods"][m]["mean_tp"] for m in methods], w,
           color="#54a24b", label="真对入选数")
    ax.set_xticks(range(4)); ax.set_xticklabels(labels)
    ax.set_ylabel("每期平均入选对数")
    ax.set_title("单次筛选：门槛越严，假信号越少、真信号也越少")
    ax.legend()
    save(fig, "fig1_single_screen.png")

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axs[0]
    ax.bar(range(4), [res["methods"][m]["fwer"] for m in methods], color=colors)
    ax.axhline(0.05, color="k", ls="--", lw=1)
    ax.set_xticks(range(4)); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05); ax.set_ylabel("至少误选一对的概率")
    ax.set_title("FWER：只有校正法守住 5%")
    ax = axs[1]
    ax.bar(range(4), [res["methods"][m]["power"] for m in methods], color=colors)
    ax.set_xticks(range(4)); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05); ax.set_ylabel("真对检出比例")
    ax.set_title("功效：校正越严，越难捞出真机会")
    save(fig, "fig2_fwer_power.png")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ever = [res["cumulative"][m]["ever_selected"] for m in methods]
    ax.bar(range(4), ever, color=colors)
    ax.axhline(1 - (1 - 0.05) ** res["config"]["N_EP"], color="k", ls="--",
               lw=1, label="独立近似 1−0.95^期数")
    ax.set_xticks(range(4)); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05); ax.set_ylabel("至少被选中过一次的伪对比例")
    ax.set_title("反复筛选：伪对几乎被翻个遍")
    ax.legend()
    save(fig, "fig3_cumulative.png")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    tri = [res["trade"][m]["true_mean"] for m in methods]
    tfa = [res["trade"][m]["false_mean"] for m in methods]
    ax.bar(np.arange(4) - w / 2, tri, w, color="#54a24b", label="选中真对的收益")
    ax.bar(np.arange(4) + w / 2, tfa, w, color="#e45756", label="选中伪对的收益")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(4)); ax.set_xticklabels(labels)
    ax.set_ylabel("日均真实价差收益")
    ax.set_title("交易后果：伪对没有均值回归，开仓收益被稀释")
    ax.legend()
    save(fig, "fig4_trade.png")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    pv = res["p_values"]
    ax.bar([0, 1], [pv["false_frac_below_005"], pv["true_frac_below_005"]],
           color=["#e45756", "#54a24b"])
    ax.axhline(0.05, color="k", ls="--", lw=1)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["伪对", "真对"])
    ax.set_ylabel("p < 0.05 的比例")
    ax.set_title("p 值本身不是证据：门槛以下的伪对和真对一样多")
    save(fig, "fig5_pvalues.png")


def main():
    res = exp_main()
    plot_all(res)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
