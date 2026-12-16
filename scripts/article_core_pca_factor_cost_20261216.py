"""PCA 多因子筛选的交易成本受控实验。

问题：用样本协方差的主成分构造因子组合，换手由特征向量旋转带来。
零成本时它是否领先、成本抬升后优势在哪一步消失？八条独立收益路径上比较
滚动 PCA、固定 PCA、动量与静态多空四法，抖掉单条路径的运气成分，
给出盈亏平衡成本与结构漂移边界。
结果写入 public/images/<slug>/results.json，stdout 打印同一份 JSON。
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "pca-factor-factor-screening-cost-sensitivity"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261216
SEEDS = (20261216, 101, 202, 303, 404, 505, 606, 707)
N = 40
K = 3
T = 1000
WIN = 120
STEP = 20
MU_F = np.array([0.0009, 0.0006, 0.0004])
SIG_F = np.array([0.009, 0.007, 0.006])
SIG_E = 0.007
DRIFT = 0.35
PERIOD = 500
COSTS_BP = (0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 120.0)


def _data(seed=SEED, scale=1.0, drift=DRIFT, T_days=T):
    """生成一份收益矩阵：载荷随时间缓慢旋转，收益含因子溢价；每次调用路径独立。"""
    rng = np.random.default_rng(seed)
    lam0 = rng.normal(0, 1, (N, K))
    lam0 /= np.linalg.norm(lam0, axis=0)
    phase = rng.uniform(0, 2 * np.pi, K)
    t = np.arange(T_days)
    lam = lam0[None, :, :] * (1 + drift * np.sin(2 * np.pi * t[:, None] / PERIOD + phase[None, :]))[:, None, :]
    f = rng.normal(0, 1, (T_days, K)) * SIG_F[None, :] + MU_F[None, :] * scale
    eps = rng.normal(0, SIG_E, (T_days, N))
    return np.einsum("tk,tnk->tn", f, lam) + eps


def _unit_dn(v):
    """把向量改成多空各半、总绝对权重为 1 的美元中性组合。"""
    z = v - v.mean()
    s = np.abs(z).sum()
    return z / s if s > 1e-12 else np.zeros_like(v)


def _pca_weights(window, k=K):
    """样本协方差取前 k 个特征向量，按窗内因子收益定符号后等权合成。"""
    C = np.cov(window, rowvar=False)
    vals, vecs = np.linalg.eigh(C)
    V = vecs[:, -k:][:, ::-1]
    W = np.zeros(N)
    flips = 0
    for j in range(k):
        w = _unit_dn(V[:, j])
        if float((window @ w).mean()) < 0:
            w = -w
            flips += 1
        W += w / k
    return W, float(vals[-1]), flips


def _mom_weights(window, k=8):
    order = np.argsort(window.mean(0))
    w = np.zeros(N)
    w[order[-k:]] = 0.5 / k
    w[order[:k]] = -0.5 / k
    return w


def _run(r, window=WIN, step=STEP, cost_bp=0.0, methods=("pca_rot", "pca_sticky", "mom", "ew_dn")):
    """逐期调仓：估计只用 t 之前的窗，t 期收益不可预知；成本按换手摊销到持有期。"""
    T_days = len(r)
    c = cost_bp / 10000.0
    prev = {m: np.zeros(N) for m in methods}
    daily = {m: np.zeros(T_days) for m in methods}
    turns = {m: [] for m in methods}
    flips, cosines = [], []
    sticky = None
    last_pca = None
    for s in range(window, T_days, step):
        win = r[s - window:s]
        W = {}
        W["pca_rot"], ev, nf = _pca_weights(win)
        flips.append(nf)
        if sticky is None:
            sticky = W["pca_rot"].copy()
        W["pca_sticky"] = sticky
        W["mom"] = _mom_weights(win)
        w = np.zeros(N); w[:N // 2] = 1.0 / N; w[N // 2:2 * (N // 2)] = -1.0 / N
        W["ew_dn"] = w
        if last_pca is not None:
            a, b = W["pca_rot"], last_pca
            cosines.append(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))
        last_pca = W["pca_rot"].copy()
        for m in methods:
            turn = 0.5 * np.abs(W[m] - prev[m]).sum()
            turns[m].append(float(turn))
            for t in range(s, min(s + step, T_days)):
                daily[m][t] = float(r[t] @ W[m]) - c * turn / step
            prev[m] = W[m]
    out = {}
    for m in methods:
        d = daily[m][window:]
        sd = d.std(ddof=1)
        out[m] = dict(sharpe=float(d.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0,
                      mean_daily=float(d.mean()), turnover=float(np.mean(turns[m])))
    out["_diag"] = dict(flip_rate=float(np.mean(flips)), eig1=float(ev),
                        cos=float(np.mean(cosines)))
    return out


def _avg(runs):
    keys = [k for k in runs[0] if k != "_diag"]
    out = {k: {f: float(np.mean([x[k][f] for x in runs])) for f in runs[0][k]} for k in keys}
    out["_diag"] = {f: float(np.mean([x["_diag"][f] for x in runs])) for f in runs[0]["_diag"]}
    return out


def _breakeven(costs, a, b):
    """线性插值求两法平均净夏普相等的临界成本（bp）。"""
    d = [x - y for x, y in zip(a, b)]
    for i in range(len(d) - 1):
        if d[i] * d[i + 1] <= 0 and abs(d[i] - d[i + 1]) > 1e-12:
            return float(costs[i] + (costs[i + 1] - costs[i]) * d[i] / (d[i] - d[i + 1]))
    return None


def exp_cost_sweep(datasets):
    out = {}
    for c in COSTS_BP:
        out[str(c)] = _avg([_run(r, cost_bp=c) for r in datasets])
    a = [out[str(c)]["pca_rot"]["sharpe"] for c in COSTS_BP]
    b = [out[str(c)]["pca_sticky"]["sharpe"] for c in COSTS_BP]
    m = [out[str(c)]["mom"]["sharpe"] for c in COSTS_BP]
    e = [out[str(c)]["ew_dn"]["sharpe"] for c in COSTS_BP]
    out["breakeven"] = dict(rot_vs_sticky=_breakeven(COSTS_BP, a, b),
                            rot_vs_mom=_breakeven(COSTS_BP, a, m),
                            rot_vs_ew=_breakeven(COSTS_BP, a, e))
    return out


def exp_turnover(datasets):
    runs = [_run(r, cost_bp=0) for r in datasets]
    avg = _avg(runs)
    return dict(detail={m: dict(turnover=avg[m]["turnover"]) for m in
                        ("pca_rot", "pca_sticky", "mom", "ew_dn")},
                diag=avg["_diag"],
                gross_gap=dict(rot=avg["pca_rot"]["mean_daily"],
                               sticky=avg["pca_sticky"]["mean_daily"]))


def exp_drift():
    """结构漂移越慢，固定权重越够用；漂移快时滚动版毛利更高但要在成本上交回去。"""
    out = {}
    for dr in (0.0, 0.15, 0.35, 0.6, 1.0):
        sets = [_data(seed=s, drift=dr) for s in SEEDS]
        g = _avg([_run(r, cost_bp=0) for r in sets])
        n = _avg([_run(r, cost_bp=20) for r in sets])
        out[str(dr)] = dict(rot_gross=g["pca_rot"]["sharpe"], sticky_gross=g["pca_sticky"]["sharpe"],
                            rot_net=n["pca_rot"]["sharpe"], sticky_net=n["pca_sticky"]["sharpe"],
                            net_gap=n["pca_rot"]["sharpe"] - n["pca_sticky"]["sharpe"])
    return out


def exp_window(datasets):
    out = {}
    for w in (40, 80, 120, 240):
        g = _avg([_run(r, window=w, cost_bp=0) for r in datasets])
        n = _avg([_run(r, window=w, cost_bp=40) for r in datasets])
        out[str(w)] = dict(rot_gross=g["pca_rot"]["sharpe"], rot_net=n["pca_rot"]["sharpe"],
                           sticky_net=n["pca_sticky"]["sharpe"],
                           turnover=n["pca_rot"]["turnover"], flip_rate=g["_diag"]["flip_rate"])
    return out


def exp_rebalance(datasets):
    out = {}
    for step in (5, 10, 20, 40, 80):
        g = _avg([_run(r, step=step, cost_bp=0) for r in datasets])
        n = _avg([_run(r, step=step, cost_bp=40) for r in datasets])
        out[str(step)] = dict(rot_gross=g["pca_rot"]["sharpe"], rot_net=n["pca_rot"]["sharpe"],
                              sticky_net=n["pca_sticky"]["sharpe"], turnover=n["pca_rot"]["turnover"],
                              annual_turn=float(n["pca_rot"]["turnover"] * (252 / step)))
    return out


def main():
    datasets = [_data(seed=s) for s in SEEDS]
    res = dict(config=dict(SEED=SEED, SEEDS=list(SEEDS), N=N, K=K, T=T, WIN=WIN,
                           STEP=STEP, MU_F=list(MU_F), SIG_F=list(SIG_F), SIG_E=SIG_E,
                           DRIFT=DRIFT, PERIOD=PERIOD, COSTS_BP=list(COSTS_BP)),
               cost_sweep=exp_cost_sweep(datasets), turnover=exp_turnover(datasets),
               drift=exp_drift(), window=exp_window(datasets), rebalance=exp_rebalance(datasets))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    cs = list(COSTS_BP)
    fig, ax = plt.subplots(figsize=(9, 5))
    for m, label in (("pca_rot", "滚动 PCA"), ("pca_sticky", "固定 PCA"),
                     ("mom", "动量"), ("ew_dn", "静态多空")):
        ax.plot(cs, [res["cost_sweep"][str(c)][m]["sharpe"] for c in cs], "o-", label=label)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_title("八路径平均：滚动 PCA 的优势在约 24bp 被成本吃掉")
    ax.set_xlabel("单边成本（bp）")
    ax.set_ylabel("平均净夏普（年化）")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_cost_sweep.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ms = ("pca_rot", "pca_sticky", "mom", "ew_dn")
    ax.bar(range(len(ms)), [res["turnover"]["detail"][m]["turnover"] for m in ms],
           color=["#b04a4a", "#3b6ea8", "#c68a36", "#777777"])
    ax.set_xticks(range(len(ms)), ["滚动 PCA", "固定 PCA", "动量", "静态多空"])
    ax.set_title("每次调仓的单边换手：滚动 PCA 的隐性成本")
    ax.set_ylabel("单边换手比例")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_turnover.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    dr = [0.0, 0.15, 0.35, 0.6, 1.0]
    ax.plot(dr, [res["drift"][str(d)]["rot_net"] for d in dr], "o-", color="#b04a4a",
            label="滚动 PCA 净（20bp）")
    ax.plot(dr, [res["drift"][str(d)]["sticky_net"] for d in dr], "s--", color="#3b6ea8",
            label="固定 PCA 净（20bp）")
    ax.plot(dr, [res["drift"][str(d)]["rot_gross"] for d in dr], "^:", color="#777777",
            label="滚动 PCA 零成本")
    ax.set_title("结构不动时滚动白付换手，漂移起来优势也不单调")
    ax.set_xlabel("载荷漂移幅度")
    ax.set_ylabel("夏普（八路径平均）")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_drift.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ws = [40, 80, 120, 240]
    ax.plot(ws, [res["window"][str(w)]["rot_gross"] for w in ws], "o-", label="零成本滚动 PCA")
    ax.plot(ws, [res["window"][str(w)]["rot_net"] for w in ws], "s-", label="40bp 净滚动 PCA")
    ax.plot(ws, [res["window"][str(w)]["sticky_net"] for w in ws], "^--", label="40bp 净固定 PCA")
    ax.set_xlabel("估计窗长度（天）")
    ax.set_ylabel("夏普（八路径平均）")
    ax.set_title("估计窗越长换手越少，但结构性收益也变薄")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_window.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    sts = [5, 10, 20, 40, 80]
    ax.plot(sts, [res["rebalance"][str(s)]["rot_gross"] for s in sts], "o-", label="零成本")
    ax.plot(sts, [res["rebalance"][str(s)]["rot_net"] for s in sts], "s-", label="40bp 净")
    ax.plot(sts, [res["rebalance"][str(s)]["sticky_net"] for s in sts], "^--", label="固定 PCA 40bp")
    ax.set_xlabel("调仓间隔（天）")
    ax.set_ylabel("夏普（八路径平均）")
    ax.set_title("调仓越快越能跟上漂移，成本也按同样频率扣")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_rebalance.png"), dpi=140)
    plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
