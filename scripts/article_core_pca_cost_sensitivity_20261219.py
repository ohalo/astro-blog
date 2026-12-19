"""PCA 降噪协方差做资产配置的交易成本敏感性受控实验。

真值已知：N 资产由 K 个真因子驱动，因子载荷按列中心化（组合平均因子暴露严格为 0，
杜绝有限样本下的假性漂移），真协方差 Σ=LLᵀ+ΨI 全程已知，给任何权重打"真样本外
方差"分（不受抽样噪声污染）。比较四种滚动配置：
  - EW：等权；
  - Sample：样本协方差 GMV；
  - PCA：保留前 K 个样本特征方向、丢弃方向用平均残余方差补满（标准 PCA 去噪器）的 GMV；
  - Shrink：对角收缩协方差的 GMV（便宜对照，检验 PCA 是否不可替代）。
GMV 带满仓预算 1ᵀw=1 并投影到单纯形施加 w≥0（否则近奇异解爆到几万倍）。
滚动窗估权重、持有到下次调仓，按真收益结算，成本按换手比例扣、摊到每个持有日。
评价指标是风险厌恶投资者的确定性等价收益 CE = 段收益 − (γ/2)·段方差 − 每次调仓成本，
因为 GMV 优化的是风险、不是裸收益，只看收益会让高波动的等权假性占优。
多路径平均避免单条路径乱摆；结果写 public/images/<slug>/results.json。
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "pca-factor-portfolio-allocation-cost-sensitivity"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261219
N = 30
K_TRUE = 3
T = 720
T_WIN = 120
STEP = 20
N_PATH = 8
PSI = 0.5
LOAD_SCALE = 1.6
GAMMA = 1.0           # 风险厌恶系数（让收益/成本/风险项量级可比）
METHODS = ("EW", "Sample", "PCA", "Shrink")


def cov_from_load(L, psi):
    return L @ L.T + psi * np.eye(L.shape[0])


def gen_path(seed, t_win, step):
    rng = np.random.default_rng(seed)
    L = rng.normal(0, LOAD_SCALE / np.sqrt(K_TRUE), (N, K_TRUE))
    L = L - L.mean(axis=0, keepdims=True)     # 列中心化：组合平均因子暴露严格为 0
    R = np.empty((T, N))
    for t in range(T):
        L_t = L + 0.05 * rng.normal(0, 1, (N, K_TRUE))
        L_t = L_t - L_t.mean(axis=0, keepdims=True)
        f = rng.normal(0, 1, K_TRUE)
        R[t] = L_t @ f + rng.normal(0, np.sqrt(PSI), N)
    return R, cov_from_load(L, PSI)


def project_simplex(v):
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1
    j = np.nonzero(u > css / np.arange(1, len(v) + 1))[0][-1]
    theta = css[j] / (j + 1)
    return np.maximum(v - theta, 0.0)


def gmv_cov(S, delta=0.0):
    Sc = S + delta * np.trace(S) / len(S) * np.eye(len(S))
    try:
        w = np.linalg.solve(Sc, np.ones(len(Sc)))
    except np.linalg.LinAlgError:
        w = np.linalg.pinv(Sc) @ np.ones(len(Sc))
    d = w.sum()
    if abs(d) < 1e-12:
        return np.ones(len(w)) / len(w)
    return project_simplex(w / d)


def pca_denoise(S, k):
    vals, vecs = np.linalg.eigh(S)
    vals, vecs = vals[::-1], vecs[:, ::-1]
    kept = vecs[:, :k]
    residual = max(float(np.mean(vals[k:])), 1e-8)
    return kept @ np.diag(vals[:k]) @ kept.T + residual * np.eye(len(S))


def weights_for(method, R_win):
    S = np.cov(R_win, rowvar=False)
    if method == "EW":
        return np.ones(N) / N
    if method == "Sample":
        return gmv_cov(S)
    if method == "PCA":
        return gmv_cov(pca_denoise(S, K_TRUE))
    if method == "Shrink":
        return gmv_cov(S, delta=0.15)
    raise ValueError(method)


def run_path(seed, costs, t_win, step):
    R, Sig = gen_path(seed, t_win, step)
    seq = list(range(t_win, T, step))
    W = {m: np.empty((len(seq), N)) for m in METHODS}
    for i, t in enumerate(seq):
        win = R[t - t_win:t]
        for m in METHODS:
            W[m][i] = weights_for(m, win)
    out = {}
    for m in METHODS:
        Wm = W[m]
        port = np.array([R[t:min(t + step, T)] @ Wm[i] for i, t in enumerate(seq)])
        # port[i] 是长度 step 的日收益序列，最后一段可能不足 step
        seg_mean = np.array([p.mean() for p in port])
        seg_var = np.array([p.var() for p in port if len(p) > 1] + [np.nan])[:len(seq)]
        seg_var = np.where(np.isnan(seg_var), np.nanmean(seg_var), seg_var)
        # L1 换手里含买卖两侧；单边换手约一半。每次调仓按单边换手一次性扣成本，
        # 直接记在该调仓周期的净收益上——换手成本是真实付出的，不假装摊薄到持有期。
        turn = np.abs(np.diff(np.vstack([np.zeros(N), Wm]), axis=0)).sum(axis=1)[:len(seq)]
        one_way = 0.5 * turn
        true_var = float(np.mean([Wm[i] @ Sig @ Wm[i] for i in range(len(seq))]))
        by_cost = {}
        for c in costs:
            # 统一到"每段"口径：段收益 = 日收益 × 实际持有天数，段方差同理。
            # 每次调仓成本 = 单边换手 × 成本率，直接冲减该段，不摊薄。
            seg_ret = seg_mean * step
            seg_risk = 0.5 * GAMMA * seg_var * step
            drag = one_way * c * 1e-4
            ce = seg_ret - seg_risk - drag
            by_cost[str(c)] = dict(
                ce=float(ce.mean()),
                mean_ret=float(seg_ret.mean()),
                realized_var=float(seg_var.mean()),
            )
        out[m] = dict(by_cost=by_cost, turnover=float(turn.mean()), true_var=true_var)
    return out


def aggregate(paths, costs):
    summary = {}
    for m in METHODS:
        by_cost = {}
        for c in costs:
            ces = [p[m]["by_cost"][str(c)]["ce"] for p in paths]
            rets = [p[m]["by_cost"][str(c)]["mean_ret"] for p in paths]
            by_cost[str(c)] = dict(ce=float(np.mean(ces)), ce_sd=float(np.std(ces)),
                                   mean_ret=float(np.mean(rets)))
        summary[m] = dict(by_cost=by_cost,
                          turnover=float(np.mean([p[m]["turnover"] for p in paths])),
                          true_var=float(np.mean([p[m]["true_var"] for p in paths])))
    advantage = {}
    for base in ("Sample", "EW", "Shrink"):
        row = {}
        for c in costs:
            d = [p["PCA"]["by_cost"][str(c)]["ce"] - p[base]["by_cost"][str(c)]["ce"] for p in paths]
            row[str(c)] = dict(mean=float(np.mean(d)), sd=float(np.std(d)),
                               win_rate=float(np.mean(np.array(d) > 0)))
        advantage[base] = row
    be = {}
    for base in ("Sample", "EW", "Shrink"):
        vals = [advantage[base][str(c)]["mean"] for c in costs]
        cross = None
        if vals[0] <= 0:
            cross = 0.0
        else:
            for i in range(len(costs) - 1):
                if vals[i] > 0 >= vals[i + 1]:
                    cross = float(costs[i] + vals[i] / (vals[i] - vals[i + 1]) * (costs[i + 1] - costs[i]))
                    break
        be[base] = cross
    return summary, advantage, be


def batch():
    costs = [0, 20, 50, 100, 200, 400]
    paths = [run_path(SEED + 1000 * p, costs, T_WIN, STEP) for p in range(N_PATH)]
    summary, advantage, be = aggregate(paths, costs)

    # 调仓频率扫描：STEP 越小换手越高、成本越敏感
    step_scan = {}
    for sp in (5, 10, 20, 60):
        pp = [run_path(SEED + 1000 * p, costs, T_WIN, sp) for p in range(3)]
        s, a, _ = aggregate(pp, costs)
        step_scan[str(sp)] = dict(
            turnover={m: s[m]["turnover"] for m in METHODS},
            pca_minus_sample_ce={str(c): a["Sample"][str(c)]["mean"] for c in costs},
        )

    # 估计窗扫描：窗口越短权重越抖、换手越高
    win_scan = {}
    for tw in (60, 120, 240):
        pp = [run_path(SEED + 1000 * p, costs, tw, STEP) for p in range(3)]
        s, a, _ = aggregate(pp, costs)
        win_scan[str(tw)] = dict(
            turnover={m: s[m]["turnover"] for m in METHODS},
            true_var={m: s[m]["true_var"] for m in METHODS},
            pca_minus_sample_ce={str(c): a["Sample"][str(c)]["mean"] for c in costs},
        )

    return dict(
        summary=summary,
        advantage=advantage,
        breakeven_bp=be,
        step_scan=step_scan,
        win_scan=win_scan,
        meta=dict(N=N, K_TRUE=K_TRUE, T=T, T_WIN=T_WIN, STEP=STEP, N_PATH=N_PATH,
                  PSI=PSI, LOAD_SCALE=LOAD_SCALE, GAMMA=GAMMA, costs=costs, seed=SEED,
                  methods=list(METHODS)),
    )


def make_figures(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    colors = {"EW": "#888888", "Sample": "#b04a4a", "PCA": "#2f8f5b", "Shrink": "#3b6ea8"}
    costs = res["meta"]["costs"]

    fig, ax = plt.subplots(figsize=(9, 5))
    for m, c in colors.items():
        ax.plot(costs, [res["summary"][m]["by_cost"][str(x)]["ce"] * 1000 for x in costs],
                "o-", color=c, label=m)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("单边交易成本 (bp)")
    ax.set_ylabel("确定性等价收益 CE (‰/段)")
    ax.set_title("成本抬升时四种配置的 CE 怎么变")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_ce_vs_cost.png"), dpi=140); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    axes[0].bar(list(colors), [res["summary"][m]["turnover"] for m in METHODS],
                color=[colors[m] for m in METHODS])
    axes[0].set_ylabel("平均换手")
    axes[0].set_title("PCA 降噪让权重更稳、换手更低")
    axes[1].bar(list(colors), [res["summary"][m]["true_var"] for m in METHODS],
                color=[colors[m] for m in METHODS])
    axes[1].set_ylabel("真样本外方差")
    axes[1].set_title("真协方差打分（越低越好）")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_turnover_var.png"), dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for base, c in (("Sample", "#b04a4a"), ("EW", "#888888"), ("Shrink", "#3b6ea8")):
        ax.plot(costs, [res["advantage"][base][str(x)]["mean"] * 1000 for x in costs],
                "o-", color=c, label=f"PCA − {base}")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("单边交易成本 (bp)")
    ax.set_ylabel("CE 优势 (‰/段)")
    ax.set_title("成本上升，PCA 相对样本法的优势是扩大还是缩小")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_advantage.png"), dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    be = res["breakeven_bp"]
    keys = [k for k in be if be[k] is not None]
    ax.bar(keys, [be[k] for k in keys], color=["#b04a4a" if k == "Sample" else "#888888" if k == "EW" else "#3b6ea8" for k in keys])
    for i, k in enumerate(keys):
        ax.text(i, be[k], f"{be[k]:.0f} bp", ha="center", va="bottom")
    ax.set_ylabel("盈亏平衡成本 (bp)")
    ax.set_title("PCA 的 CE 优势能被多少成本吃掉")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_breakeven.png"), dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    steps = [5, 10, 20, 60]
    for c40 in costs:
        ax.plot(steps, [res["step_scan"][str(sp)]["pca_minus_sample_ce"][str(c40)] * 1000 for sp in steps],
                "o-", label=f"{c40}bp")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(steps, [str(s) for s in steps])
    ax.set_xlabel("调仓间隔（天，越左越频繁）")
    ax.set_ylabel("PCA − Sample CE 优势 (‰/段)")
    ax.set_title("调仓越频繁换手越高，成本越可能吃掉优势")
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_step_scan.png"), dpi=140); plt.close(fig)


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
