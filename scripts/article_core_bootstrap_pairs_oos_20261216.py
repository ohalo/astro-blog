"""Bootstrap 配对交易的样本外受控实验。

问题：在训练窗内用 OLS + bootstrap 门槛挑出的配对交易，样本内看着很赚，
拿到没见过的测试窗还剩多少？真协整与伪协整分开记账，固定门槛/iid 自助/块自助
三法吃同一批价格路径，比较样本内外收益、越界率与成本敏感性。
结果写入 public/images/<slug>/results.json，stdout 打印同一份 JSON。
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "bootstrap-pairs-trading-out-of-sample"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261216
B = 399
BLOCK = 8
N_PAIRS = 240
T_TRAIN = 120
T_TEST = 120
PHI = 0.75
SIG_X = 1.0
SIG_U = 0.8
BETA_TRUE = 1.2
MAX_HOLD = 10
ENTRY = 1.0
EXIT = 0.2
STOP = 2.5
BASE_COST = 0.01          # 每次仓位翻边的成本，单位为残差标准差
COSTS = (0.0, 0.005, 0.01, 0.02, 0.04)


def _simulate(rng, n_pairs, t_train, t_test, phi=PHI):
    """生成 n_pairs 对路径：一半真协整、一半独立随机游走（伪协整）。"""
    t_all = t_train + t_test
    x = np.cumsum(rng.normal(0, SIG_X, (n_pairs, t_all)), axis=1)
    y = np.empty((n_pairs, t_all))
    kind = []
    for i in range(n_pairs):
        if i % 2 == 0:
            u = np.zeros(t_all)
            for t in range(1, t_all):
                u[t] = phi * u[t - 1] + rng.normal(0, SIG_U * np.sqrt(1 - phi ** 2))
            y[i] = BETA_TRUE * x[i] + u
            kind.append("true")
        else:
            y[i] = np.cumsum(rng.normal(0, SIG_X, t_all))
            kind.append("spurious")
    return x, y, kind


def _fit(x_tr, y_tr):
    """训练窗 OLS 斜率（无截距）与残差；全程不碰测试窗。"""
    beta = float(np.dot(x_tr, y_tr) / np.dot(x_tr, x_tr))
    resid = y_tr - beta * x_tr
    return beta, resid


def _thresholds(resid, rng):
    """三档门槛：固定 2 倍样本标准差、iid 自助 max|e|、块自助 max|e|（95 分位）。"""
    sd = float(resid.std())
    fixed = 2.0 * sd
    n = len(resid)
    iid_max = np.empty(B)
    blk_max = np.empty(B)
    nb = int(np.ceil(n / BLOCK))
    starts_iid = rng.integers(0, n, (B, n))
    starts_blk = rng.integers(0, n - BLOCK + 1, (nb,))
    idx_blk = (starts_blk[:, None] + np.arange(BLOCK)[None, :]) % n
    blks = resid[idx_blk].reshape(-1)[: n * nb]
    for b in range(B):
        iid_max[b] = np.max(np.abs(resid[starts_iid[b]]))
        draw = rng.choice(blks, size=n, replace=True)
        blk_max[b] = np.max(np.abs(draw))
    return dict(fixed=fixed, iid=float(np.percentile(iid_max, 95)),
                block=float(np.percentile(blk_max, 95))), sd


def _trade(spread, threshold, cost):
    """阈值策略：|z|>=1 开仓反向押均值回归，|z|<=0.2 或持仓 10 天或止损离场。"""
    z = spread / threshold
    n = len(z)
    pos = 0
    held = 0
    gross = 0.0
    net = 0.0
    turnover = 0.0
    entries = 0
    for t in range(1, n):
        prev = pos
        if pos == 0:
            if z[t - 1] >= ENTRY:
                pos = -1
                entries += 1
            elif z[t - 1] <= -ENTRY:
                pos = 1
                entries += 1
        else:
            held += 1
            if abs(z[t - 1]) <= EXIT or abs(z[t - 1]) >= STOP or held >= MAX_HOLD:
                pos = 0
                held = 0
        chg = pos - prev
        gross += prev * (spread[t] - spread[t - 1])
        turnover += abs(chg)
        net = gross - cost * turnover
    return dict(gross=float(gross), net=float(net), turnover=float(turnover),
                entries=int(entries), active=float(np.mean(np.arange(n) > 0)))


def _batch(n_pairs=N_PAIRS, t_train=T_TRAIN, t_test=T_TEST, phi=PHI, cost=BASE_COST):
    """所有方法吃同一批价格路径与同一张自助索引表。"""
    rng = np.random.default_rng(SEED + int(phi * 100) + t_train)
    x, y, kind = _simulate(rng, n_pairs, t_train, t_test, phi)
    rows = []
    for i in range(n_pairs):
        beta, resid = _fit(x[i, :t_train], y[i, :t_train])
        th, sd = _thresholds(resid, rng)
        tr_spread = y[i, :t_train] - beta * x[i, :t_train]
        te_spread = y[i, t_train:] - beta * x[i, t_train:]
        row = dict(kind=kind[i], beta_err=float(abs(beta - (BETA_TRUE if kind[i] == "true" else 0.0))),
                   sd=sd)
        for m, thv in th.items():
            row["is_" + m] = _trade(tr_spread, thv, cost)["net"]
            oos = _trade(te_spread, thv, cost)
            row["oos_" + m] = oos["net"]
            row["gross_" + m] = oos["gross"]
            row["entries_" + m] = oos["entries"]
            row["turn_" + m] = oos["turnover"]
        row["th_fixed"], row["th_iid"], row["th_block"] = th["fixed"], th["iid"], th["block"]
        rows.append(row)
    return rows


def _agg(rows, keys, kind=None):
    sel = [r for r in rows if kind is None or r["kind"] == kind]
    out = {}
    for k in keys:
        v = np.asarray([r[k] for r in sel], dtype=float)
        out[k] = dict(mean=float(v.mean()), median=float(np.median(v)),
                      t=float(v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))) if v.std(ddof=1) > 0 else 0.0,
                      positive=float(np.mean(v > 0)))
    return out


def exp_in_sample_vs_oos():
    rows = _batch()
    keys = ["is_fixed", "is_iid", "is_block", "oos_fixed", "oos_iid", "oos_block",
            "gross_fixed", "gross_iid", "gross_block"]
    return dict(true=_agg(rows, keys, "true"), spurious=_agg(rows, keys, "spurious"))


def exp_entry_rates():
    rows = _batch()
    out = {}
    for kind in ("true", "spurious"):
        sel = [r for r in rows if r["kind"] == kind]
        out[kind] = {}
        for m in ("fixed", "iid", "block"):
            ent = np.asarray([r["entries_" + m] for r in sel], dtype=float)
            turn = np.asarray([r["turn_" + m] for r in sel], dtype=float)
            th = np.asarray([r["th_" + m] for r in sel], dtype=float)
            out[kind][m] = dict(entries=float(ent.mean()), turnover=float(turn.mean()),
                                threshold=float(th.mean()))
    return out


def exp_cost_sweep():
    out = {}
    for c in COSTS:
        rows = _batch(cost=c)
        out[str(c)] = {}
        for kind in ("true", "spurious"):
            sel = [r for r in rows if r["kind"] == kind]
            out[str(c)][kind] = {}
            for m in ("fixed", "iid", "block"):
                v = np.asarray([r["oos_" + m] for r in sel])
                out[str(c)][kind][m] = dict(mean=float(v.mean()),
                                            t=float(v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))))
    return out


def exp_train_length():
    out = {}
    for T in (40, 80, 120, 240, 400):
        rows = _batch(t_train=T, t_test=120)
        sel = [r for r in rows if r["kind"] == "true"]
        e = {}
        for m in ("fixed", "block"):
            ins = np.asarray([r["is_" + m] for r in sel])
            oos = np.asarray([r["oos_" + m] for r in sel])
            gap = ins - oos
            e[m] = dict(in_sample=float(ins.mean()), oos=float(oos.mean()),
                        gap=float(gap.mean()),
                        gap_t=float(gap.mean() / (gap.std(ddof=1) / np.sqrt(len(gap)))))
        e["beta_err"] = float(np.mean([r["beta_err"] for r in sel]))
        out[str(T)] = e
    return out


def exp_persistence():
    out = {}
    for phi in (0.0, 0.3, 0.6, 0.85, 0.95):
        rows = _batch(phi=phi)
        sel = [r for r in rows if r["kind"] == "true"]
        d = {}
        for m in ("fixed", "iid", "block"):
            v = np.asarray([r["oos_" + m] for r in sel])
            d[m] = float(v.mean())
        out[str(phi)] = dict(block_minus_fixed=d["block"] - d["fixed"],
                             iid_minus_fixed=d["iid"] - d["fixed"],
                             block=d["block"], fixed=d["fixed"])
    return out


def main():
    res = dict(config=dict(SEED=SEED, B=B, BLOCK=BLOCK, N_PAIRS=N_PAIRS,
                           T_TRAIN=T_TRAIN, T_TEST=T_TEST, PHI=PHI, SIG_U=SIG_U,
                           BETA_TRUE=BETA_TRUE, MAX_HOLD=MAX_HOLD, BASE_COST=BASE_COST),
               in_sample_vs_oos=exp_in_sample_vs_oos(),
               entry_rates=exp_entry_rates(),
               cost_sweep=exp_cost_sweep(),
               train_length=exp_train_length(),
               persistence=exp_persistence())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    io = res["in_sample_vs_oos"]
    methods = ("fixed", "iid", "block")
    labels = {"fixed": "固定 2σ", "iid": "iid 自助", "block": "块自助"}
    x = np.arange(len(methods))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, kind, ttl in zip(axes, ("true", "spurious"), ("真协整对", "伪协整对")):
        ins = [io[kind]["is_" + m]["mean"] for m in methods]
        oos = [io[kind]["oos_" + m]["mean"] for m in methods]
        ax.bar(x - w / 2, ins, w, label="样本内", color="#b04a4a")
        ax.bar(x + w / 2, oos, w, label="样本外", color="#3b6ea8")
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_xticks(x, [labels[m] for m in methods])
        ax.set_title(ttl + "：样本内外累计净收益")
        ax.set_ylabel("净收益（残差 σ 单位）")
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_in_sample_vs_oos.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ent = res["entry_rates"]
    for kind, color in (("true", "#3b6ea8"), ("spurious", "#b04a4a")):
        ax.plot(x, [ent[kind][m]["entries"] for m in methods], "o-", color=color,
                label=("真协整" if kind == "true" else "伪协整") + "测试窗开仓次数")
    ax.set_xticks(x, [labels[m] for m in methods])
    ax.set_title("三档门槛的测试窗开仓次数")
    ax.set_ylabel("次 / 120 天")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_entry_rates.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    cs = list(COSTS)
    for m in methods:
        ax.plot(cs, [res["cost_sweep"][str(c)]["true"][m]["mean"] for c in cs],
                "o-", label=labels[m])
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_title("成本抬升后真协整对的样本外净收益（块长 8、B=399）")
    ax.set_xlabel("每次翻边成本（残差 σ 单位）")
    ax.set_ylabel("日均净收益")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_cost_sweep.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    Ts = [40, 80, 120, 240, 400]
    for m, color in (("fixed", "#b04a4a"), ("block", "#3b6ea8")):
        ax.plot(Ts, [res["train_length"][str(T)][m]["gap"] for T in Ts],
                "o-", color=color, label=labels[m] + " 样本内减样本外")
    ax2 = ax.twinx()
    ax2.plot(Ts, [res["train_length"][str(T)]["beta_err"] for T in Ts],
             "s--", color="#777777", label="beta 绝对误差")
    ax.set_xlabel("训练窗长度（天）")
    ax.set_ylabel("样本内外净收益差")
    ax2.set_ylabel("beta 绝对误差")
    ax.set_title("训练窗短时样本外反超，拉长后才出现样本内优势")
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_train_length.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    phis = [0.0, 0.3, 0.6, 0.85, 0.95]
    ax.plot(phis, [res["persistence"][str(p)]["block_minus_fixed"] for p in phis],
            "o-", color="#3b6ea8", label="块自助 − 固定门槛")
    ax.plot(phis, [res["persistence"][str(p)]["iid_minus_fixed"] for p in phis],
            "s--", color="#b04a4a", label="iid 自助 − 固定门槛")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("残差 AR(1) 持续度 phi")
    ax.set_ylabel("样本外累计净收益之差")
    ax.set_title("块自助门槛全程落后固定门槛，中等持续度时差距最大")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_persistence.png"), dpi=140)
    plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
