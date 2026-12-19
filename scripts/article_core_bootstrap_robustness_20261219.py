"""配对交易距离度量的稳健性受控实验：换个"尺子"，排序就变。

真值完全已知：60 对候选里前 30 对是真协整（价差 AR(1) 平稳、真的均值回归），
后 30 对是伪协整（两条独立随机游走、价差无回归）。两者残差的无条件波动被
刻意调到同一量级，让"单看价差宽窄"这把常用尺子失灵。
同一批价格上算五种距离/质量度量，比较：
  - 谁更会把真协整排在前面（precision@k）；
  - 度量之间的秩相关（换尺子排序变不变）；
  - block bootstrap 下 top-k 排序的稳定性；
  - 用各度量选出的配对按真残差结算的真实净收益（绝不拿拟合残差自我实现）。
所有方法吃同一份数据、同一套结算口径；结果写 public/images/<slug>/results.json。
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "bootstrap-pairs-trading-robustness"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261219
N = 60            # 候选对数（30 真 / 30 伪）
T = 240           # 天数
N_TRUE = 30
B = 199           # bootstrap 次数
BLOCK = 12        # block bootstrap 块长
K = 10            # top-k
COST_BP = 10.0    # 每单位换手成本（bp）


def adf_t(e):
    """简化 ADF：Δe_t = a + b*e_{t-1} + c*Δe_{t-1}，返回 b 的 t 值。越负越平稳。"""
    de = np.diff(e)          # 长度 T-1，索引 j 对应 e[j+1]-e[j]
    elag = e[:-1]            # e[j]，与 de[j] 对齐
    y = de[1:]
    X = np.column_stack([np.ones(len(y)), elag[1:], de[:-1]])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    n, k = X.shape
    s2 = resid @ resid / (n - k)
    cov = s2 * np.linalg.inv(X.T @ X)
    return float(coef[1] / np.sqrt(max(cov[1, 1], 1e-18)))


def hurst_rs(x):
    """R/S 估计 Hurst：<0.5 均值回归，≈0.5 随机游走。"""
    n = len(x)
    lags = [l for l in (8, 16, 32, 64, 128) if l < n // 2]
    taus, rs = [], []
    for lag in lags:
        chunks = n // lag
        if chunks < 2:
            continue
        resh = x[:chunks * lag].reshape(chunks, lag)
        dev = np.cumsum(resh - resh.mean(axis=1, keepdims=True), axis=1)
        R = dev.max(axis=1) - dev.min(axis=1)
        S = resh.std(axis=1)
        valid = S > 1e-12
        if valid.sum() < 2:
            continue
        rs.append(float((R[valid] / S[valid]).mean()))
        taus.append(lag)
    if len(taus) < 2:
        return 0.5
    return float(np.polyfit(np.log(taus), np.log(rs), 1)[0])


def ar1_halflife(e):
    x, y = e[:-1], e[1:]
    x, y = x - x.mean(), y - y.mean()
    phi = float((x @ y) / (x @ x))
    if phi <= 0 or phi >= 1:
        return 1e4
    return float(-np.log(2) / np.log(phi))


def generate(seed):
    rng = np.random.default_rng(seed)
    xs, ys, us, flags = [], [], [], []
    for i in range(N):
        x = 100.0 + np.cumsum(rng.normal(0, 0.15, T))
        beta = rng.uniform(0.6, 1.4)
        if i < N_TRUE:
            phi = float(rng.choice([0.70, 0.85, 0.95]))
            u = np.empty(T)
            u[0] = rng.normal(0, 0.5)
            innov = rng.normal(0, 0.5 * np.sqrt(1 - phi ** 2), T)
            for t in range(1, T):
                u[t] = phi * u[t - 1] + innov[t]
            flag = True
        else:
            u = np.cumsum(rng.normal(0, 0.09, T))    # 随机游走，无回归；步长调到与真协残差同量级
            flag = False
        y = beta * x + u + rng.normal(0, 0.02, T)
        xs.append(x); ys.append(y); us.append(u); flags.append(flag)
    return xs, ys, us, np.array(flags)


def measures(xs, ys):
    raw = {k: [] for k in ("resid_std", "abs_corr", "adf_t", "hurst", "half_life")}
    betas, errs = [], []
    for x, y in zip(xs, ys):
        xc, yc = x - x.mean(), y - y.mean()
        beta = float((xc @ yc) / (xc @ xc))
        e = y - (y.mean() + beta * (x - x.mean()))
        betas.append(beta); errs.append(e)
        raw["resid_std"].append(float(e.std()))
        raw["abs_corr"].append(float(abs(np.corrcoef(x, y)[0, 1])))
        raw["adf_t"].append(adf_t(e))
        raw["hurst"].append(hurst_rs(e))
        raw["half_life"].append(ar1_halflife(e))
    return raw, np.array(betas), errs


METRICS = ("resid_std", "abs_corr", "adf_t", "hurst", "half_life")


def to_score(raw):
    """统一成 score 越大越像真协整。"""
    return {
        "resid_std": -np.array(raw["resid_std"]),
        "abs_corr": np.array(raw["abs_corr"]),
        "adf_t": -np.array(raw["adf_t"]),
        "hurst": -np.array(raw["hurst"]),
        "half_life": -np.minimum(np.array(raw["half_life"]), 1e4),
    }


def rankdata(a):
    order = np.argsort(a, kind="stable")
    r = np.empty(len(a), float)
    r[order] = np.arange(len(a), dtype=float)
    return r


def spearman(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def precision_at_k(score, flags, k):
    order = np.argsort(-score)
    return float(flags[order[:k]].mean())


def settle(order, k, errs, us, cost_bp):
    """按候选顺序选 top-k 对做均值回归，信号用拟合残差、结算用真残差变动。"""
    total = 0.0
    for idx in order[:k]:
        e, u = errs[idx], us[idx]
        thr = 2.0 * e.std()
        pos = 0
        pnl = 0.0
        turn = 0.0
        for t in range(len(e) - 1):
            if e[t] > thr:
                target = -1
            elif e[t] < -thr:
                target = 1
            else:
                target = 0
            turn += abs(target - pos)
            pos = target
            pnl += pos * (u[t + 1] - u[t]) / 100.0
        pnl -= cost_bp * 1e-4 * turn
        total += pnl
    return float(total / k)


def batch():
    xs, ys, us, flags = generate(SEED)
    raw, betas, errs = measures(xs, ys)
    scores = to_score(raw)

    # exp1: precision@k
    ks = [5, 10, 15, 20]
    prec = {}
    for m in METRICS:
        prec[m] = {str(k): precision_at_k(scores[m], flags, k) for k in ks}

    # exp2: 度量间秩相关
    rho = {}
    for a in METRICS:
        rho[a] = {b: spearman(scores[a], scores[b]) for b in METRICS}

    # exp3: block bootstrap 下 adf 尺度的排序稳定性
    brng = np.random.default_rng(SEED + 7777)
    base = scores["adf_t"]
    order0 = np.argsort(-base)
    top0 = set(order0[:K].tolist())
    kept = {int(i): 0 for i in top0}
    rank_cors = []
    sd_across = []
    for b in range(B):
        sb = np.empty(N)
        for i, e in enumerate(errs):
            starts = brng.integers(0, T - BLOCK + 1, int(np.ceil(T / BLOCK)))
            eb = np.concatenate([e[s:s + BLOCK] for s in starts])[:T]
            sb[i] = -adf_t(eb)
        ob = np.argsort(-sb)
        topb = set(ob[:K].tolist())
        for i in top0:
            if i in topb:
                kept[int(i)] += 1
        rank_cors.append(spearman(base, sb))
        sd_across.append(float(sb.std()))
    stability = {str(i): kept[i] / B for i, _ in kept.items()}
    boot_summary = dict(
        mean_rank_corr=float(np.mean(rank_cors)),
        mean_topk_retained=float(np.mean(list(stability.values()))),
        mean_measure_sd=float(np.mean(sd_across)),
    )

    # exp4: 各度量选 top-k 的真实净收益（真残差结算）
    k_scan = [1, 3, 5, 10, 15, 20]
    trade = {}
    for m in METRICS:
        order = np.argsort(-scores[m])
        trade[m] = {str(k): settle(order, k, errs, us, COST_BP) for k in k_scan}

    # exp5: 真/伪对在最有用尺子(adf)上的分布分离度
    adf_true = np.array(raw["adf_t"])[flags]
    adf_false = np.array(raw["adf_t"])[~flags]
    separation = dict(
        adf_true=adf_true.tolist(),
        adf_false=adf_false.tolist(),
        true_mean=float(np.mean(adf_true)),
        false_mean=float(np.mean(adf_false)),
        true_sd=float(np.std(adf_true)),
        false_sd=float(np.std(adf_false)),
        corr_std_true=float(np.mean(np.array(raw["resid_std"])[flags])),
        corr_std_false=float(np.mean(np.array(raw["resid_std"])[~flags])),
    )

    return dict(
        precision=prec,
        rank_corr=rho,
        boot_stability=stability,
        boot_summary=boot_summary,
        trade=trade,
        separation=separation,
        meta=dict(N=N, T=T, N_TRUE=N_TRUE, B=B, BLOCK=BLOCK, K=K,
                  COST_BP=COST_BP, seed=SEED,
                  metrics=list(METRICS)),
    )


def make_figures(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    colors = {"resid_std": "#b04a4a", "abs_corr": "#c98a2b", "adf_t": "#2f8f5b",
              "hurst": "#3b6ea8", "half_life": "#7a5aa8"}

    # fig1: precision@k
    fig, ax = plt.subplots(figsize=(9, 5))
    ks = [5, 10, 15, 20]
    for m, c in colors.items():
        ax.plot(ks, [res["precision"][m][str(k)] for k in ks], "o-", color=c, label=m)
    ax.axhline(0.5, color="gray", ls=":", lw=1, label="随机 50%")
    ax.set_xlabel("top-k 候选数")
    ax.set_ylabel("真协整对占比")
    ax.set_title("只有平稳性类尺子能把真协整挑到前面")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_precision.png"), dpi=140); plt.close(fig)

    # fig2: 秩相关热力图
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    ms = list(METRICS)
    M = np.array([[res["rank_corr"][a][b] for b in ms] for a in ms])
    im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(ms)), ms, rotation=45, ha="right")
    ax.set_yticks(range(len(ms)), ms)
    for i in range(len(ms)):
        for j in range(len(ms)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("换一把尺子，候选排序还剩多少一致")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_rank_corr.png"), dpi=140); plt.close(fig)

    # fig3: bootstrap 排序稳定性
    fig, ax = plt.subplots(figsize=(9, 5))
    st = res["boot_stability"]
    ids = sorted(int(i) for i in st)
    vals = [st[str(i)] for i in ids]
    is_true = [i < res["meta"]["N_TRUE"] for i in ids]
    ax.bar(range(len(ids)), vals,
           color=["#2f8f5b" if t else "#b04a4a" for t in is_true])
    ax.axhline(0.5, color="gray", ls=":", lw=1)
    ax.set_xlabel("原始 top-10 里的候选对编号（绿=真协整 红=伪）")
    ax.set_ylabel("bootstrap 复制中仍留 top-10 的比例")
    ax.set_title("同一把尺子下重抽样其实很稳（约 80% 保留）")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_boot_stability.png"), dpi=140); plt.close(fig)

    # fig4: 真实净收益 vs k
    fig, ax = plt.subplots(figsize=(9, 5))
    kk = [1, 3, 5, 10, 15, 20]
    for m, c in colors.items():
        ax.plot(kk, [res["trade"][m][str(k)] * 100 for k in kk], "o-", color=c, label=m)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("选入的候选对数 k")
    ax.set_ylabel("按真残差结算的净收益 (%)")
    ax.set_title("挑得准才赚得到：平稳性尺子选出的组合真正回本")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_trade_pnl.png"), dpi=140); plt.close(fig)

    # fig5: 真伪对的 ADF 分布（并排直方图）
    fig, ax = plt.subplots(figsize=(9, 5))
    sep = res["separation"]
    bins = np.linspace(min(sep["true_mean"] - 4 * sep["true_sd"], sep["false_mean"] - 4 * sep["false_sd"]),
                       max(sep["true_mean"] + 4 * sep["true_sd"], sep["false_mean"] + 4 * sep["false_sd"]), 26)
    ax.hist(sep["adf_true"], bins=bins, alpha=0.65, color="#2f8f5b", label="真协整对")
    ax.hist(sep["adf_false"], bins=bins, alpha=0.65, color="#b04a4a", label="伪协整对")
    ax.axvline(sep["true_mean"], color="#2f8f5b", ls="--", lw=1.5)
    ax.axvline(sep["false_mean"], color="#b04a4a", ls="--", lw=1.5)
    ax.set_xlabel("ADF t 值（越负越平稳）")
    ax.set_ylabel("候选对数量")
    ax.set_title("真伪协整在平稳性上分开，在价差宽窄上几乎重合")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_separation.png"), dpi=140); plt.close(fig)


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
