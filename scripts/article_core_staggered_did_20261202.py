# -*- coding: utf-8 -*-
"""交错采纳下 TWFE 双重差分的负权重：组权重分解、事件研究污染与 never-treated 修复。
自包含：模拟 DGP + TWFE / Goodman-Bacon 式权重 / Callaway-Sant'Anna 估计 + 5 张真实计算图与 results.json。
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20261202
N = 320
T = 12
SHARES = [80, 80, 80, 80]
SIGMA = 0.40
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "staggered-did-twfe-negative-weights")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COHORTS = (4, 7, 10)
SCENARIOS = {
    "homogeneous": (1.0, 1.0, 1.0),
    "increasing": (0.5, 1.0, 2.0),
    "decreasing": (2.0, 1.0, 0.5),
}


def cohorts_for(spacing):
    """三组处理时点围绕 T/2 对称散开，spacing 控制交错程度。"""
    return (6 - spacing, 6, 6 + spacing)


def make_cohorts(times):
    return np.repeat(np.array([0] + list(times)), SHARES)


def treatment_matrix(g, times):
    tt = np.arange(T)[None, :]
    gg = g[:, None]
    return ((gg > 0) & (tt >= gg)).astype(float)


def demean2(a):
    """双向去均值：个体均值 + 时间均值 - 总均值。"""
    return a - a.mean(axis=1, keepdims=True) - a.mean(axis=0, keepdims=True) + a.mean()


def twfe_group_weights(g, times):
    """TWFE 静态估计对每组真实效应的线性权重 lambda_g。

    y_it = alpha_i + gamma_t + tau_{G_i} D_it + eps 时
    E[beta_hat] = sum_g lambda_g tau_g，
    lambda_g = sum_{i in g,t} Dtilde_it D_it / sum Dtilde^2，且 sum_g lambda_g = 1。
    lambda_g < 0 就是负权重：该组的效应被反向计入。
    """
    d = treatment_matrix(g, times)
    dt = demean2(d)
    den = float(np.sum(dt * dt))
    lam = []
    for gc in times:
        mask = g == gc
        lam.append(float(np.sum(dt[mask] * d[mask]) / den))
    return lam, float(np.sum(lam))


def simulate_y(g, tau_values, times, rng, alpha=None, eps=None):
    tt = np.arange(T)
    if alpha is None:
        alpha = rng.normal(0.0, 0.3, N)
    if eps is None:
        eps = rng.normal(0.0, SIGMA, (N, T))
    gamma = 0.04 * tt + 0.05 * np.sin(tt / 2.0)
    y = alpha[:, None] + gamma[None, :] + eps
    for gc, tau in zip(times, tau_values):
        y[g == gc, gc:] += tau
    return y


def twfe_static(y, g, times):
    d = treatment_matrix(g, times)
    dt = demean2(d)
    yt = demean2(y)
    beta = float(np.sum(dt * yt) / np.sum(dt * dt))
    resid = yt - beta * dt
    dof = max(d.size - N - T - 1, 1)
    s2 = float(np.sum(resid ** 2) / dof)
    se = float(np.sqrt(s2 / np.sum(dt * dt)))
    return beta, se


def event_design(g, times, klo=-3, khi=3):
    """事件研究虚拟变量（省略 k=-1 基准期），极端期并入端点箱。"""
    cols = [k for k in range(klo, khi + 1) if k != -1]
    x = np.zeros((N, T, len(cols)))
    for i, gi in enumerate(g):
        if gi == 0:
            continue
        for t in range(T):
            k = t - int(gi)
            k = max(klo, min(khi, k))
            if k == -1:
                continue
            x[i, t, cols.index(k)] = 1.0
    return x, cols


def twfe_event(y, g, times):
    x, cols = event_design(g, times)
    xd = demean2(x)
    yd = demean2(y)
    beta = np.linalg.lstsq(xd.reshape(-1, xd.shape[2]), yd.ravel(), rcond=None)[0]
    fitted = xd.reshape(-1, len(cols)) @ beta
    resid = yd.ravel() - fitted
    dof = max(yd.size - len(cols) - N - T, 1)
    s2 = float(np.sum(resid ** 2) / dof)
    xtx_inv = np.linalg.inv(xd.reshape(-1, len(cols)).T @ xd.reshape(-1, len(cols)))
    se = np.sqrt(np.diag(xtx_inv) * s2)
    return dict(zip(cols, beta)), dict(zip(cols, se))


def cs_cells(y, g, times):
    """Callaway-Sant'Anna 组-期 ATT：用 never-treated 做对照，基线为 g-1 期。
    同时返回单位级影响函数，供解析标准误使用。
    """
    out = {}
    never = g == 0
    for gc in times:
        treated = g == gc
        for t in range(gc, T):
            dtr = y[treated, t] - y[treated, gc - 1]
            dco = y[never, t] - y[never, gc - 1]
            att = float(dtr.mean() - dco.mean())
            inf = np.zeros(N)
            # 单位级影响函数须按 N/n_g 缩放，否则标准误会系统性偏小
            inf[treated] = N / int(treated.sum()) * (dtr - dtr.mean())
            inf[never] = -N / int(never.sum()) * (dco - dco.mean())
            out[(gc, t)] = (att, inf)
    return out


def cs_aggregate(cells, key_filter=None):
    """按组均衡聚合：每个采纳组先对自身组-期单元取均值，再在组间等权平均。
    直接把全部 (g,t) 单元等权会让早采纳组（存续期长）被过度计权。"""
    keys = [k for k in cells if key_filter is None or key_filter(k)]
    by_group = {}
    for k in keys:
        by_group.setdefault(k[0], []).append(k)
    parts = []
    for gkeys in by_group.values():
        w = 1.0 / len(gkeys)
        att = float(np.sum([cells[k][0] * w for k in gkeys]))
        inf = np.sum([cells[k][1] * w for k in gkeys], axis=0)
        parts.append((att, inf))
    att = float(np.mean([p[0] for p in parts]))
    inf = np.mean([p[1] for p in parts], axis=0)
    se = float(np.std(inf, ddof=1) / np.sqrt(N))
    return att, se, len(keys)


def event_group_weights(g, times, klo=-3, khi=3):
    """事件研究系数对每个采纳组效应的线性权重：把 y 设成 1[t>=g] 后直接跑 TWFE 事件回归。
    负权重即某些组的真实效应被反向计入某个 k 的系数。"""
    weights = {}
    for gc in times:
        y = np.zeros((N, T))
        y[g == gc, gc:] = 1.0
        b, _ = twfe_event(y, g, times)
        weights[gc] = {k: float(v) for k, v in b.items()}
    return weights


def run_mc(scenarios, times, reps=400):
    """共同随机数：三种效应设定复用同一批个体固定效应与噪声。"""
    rng = np.random.default_rng(SEED)
    g = make_cohorts(times)
    truth_att = {}
    for name, taus in scenarios.items():
        truth_att[name] = float(np.mean(taus))  # 等组规模：按组等权 = 按单位等权
    res = {name: {"twfe": [], "twfe_se": [], "cs": [], "cs_se": []} for name in scenarios}
    for _ in range(reps):
        alpha = rng.normal(0.0, 0.3, N)
        eps = rng.normal(0.0, SIGMA, (N, T))
        for name, taus in scenarios.items():
            y = simulate_y(g, taus, times, rng, alpha=alpha, eps=eps)
            b, sb = twfe_static(y, g, times)
            c = cs_cells(y, g, times)
            a, sa, _ = cs_aggregate(c)
            res[name]["twfe"].append(b)
            res[name]["twfe_se"].append(sb)
            res[name]["cs"].append(a)
            res[name]["cs_se"].append(sa)
    summary = {}
    for name in scenarios:
        truth = truth_att[name]
        row = {"true_att": truth}
        for method in ("twfe", "cs"):
            vals = np.array(res[name][method])
            ses = np.array(res[name][method + "_se"])
            row[method] = {
                "mean": float(vals.mean()),
                "bias": float(vals.mean() - truth),
                "sd": float(vals.std(ddof=1)),
                "coverage": float(np.mean(np.abs(vals - truth) <= 1.96 * ses)),
                "mean_se": float(ses.mean()),
            }
        summary[name] = row
    return summary


def run_event(times, reps=400):
    """异质效应下的事件研究系数：TWFE 全样本 vs CS never-treated 对照。"""
    rng = np.random.default_rng(SEED + 1)
    g = make_cohorts(times)
    taus = SCENARIOS["increasing"]
    wg = event_group_weights(g, times)
    acc_t = {k: [] for k in range(-3, 4) if k != -1}
    acc_c = {k: [] for k in range(-3, 4) if k != -1}
    rej_t = {k: 0 for k in (-3, -2)}
    for _ in range(reps):
        y = simulate_y(g, taus, times, rng)
        bt, st = twfe_event(y, g, times)
        cells = cs_cells(y, g, times)
        for k in acc_t:
            acc_t[k].append(bt[k])
            if k in rej_t:
                rej_t[k] += int(abs(bt[k]) > 1.96 * st[k])
            if k >= 0:
                a, _, _ = cs_aggregate(cells, lambda key, k=k: key[1] - key[0] == k)
            else:
                # 事件前系数：用 g-1 作基线、t<g-1 的组期差分（同样的 never 对照逻辑）
                a = []
                never = g == 0
                for gc in times:
                    t = gc + k
                    if t < 1:
                        continue
                    tr = y[g == gc, t] - y[g == gc, gc - 1]
                    co = y[never, t] - y[never, gc - 1]
                    a.append(float(tr.mean() - co.mean()))
                a = float(np.mean(a)) if a else 0.0
            acc_c[k].append(a)
    out = {}
    for k in acc_t:
        pred = float(np.sum([wg[gc][k] * tau for gc, tau in zip(times, taus)]))
        mc_mean = float(np.mean(acc_t[k]))
        out[str(k)] = {
            "twfe": mc_mean,
            "cs": float(np.mean(acc_c[k])),
            "predicted_from_weights": pred,
            "weight_identity_residual": float(abs(mc_mean - pred)),
            "twfe_reject": float(rej_t[k] / reps) if k in rej_t else None,
        }
    return out, {str(gc): {str(k): v[k] for k in v} for gc, v in wg.items()}


def run_spacing_scan(reps=300):
    """交错程度 d 增大时，负权重与 TWFE 偏误如何变化。"""
    out = []
    rng = np.random.default_rng(SEED + 2)
    for d in (1, 2, 3, 4):
        times = cohorts_for(d)
        g = make_cohorts(times)
        lam, total = twfe_group_weights(g, times)
        pred = float(np.sum(np.array(lam) * np.array(SCENARIOS["increasing"])))
        truth = float(np.mean([0.5, 1.0, 2.0]))
        wg = event_group_weights(g, times)
        pred_lead = float(np.sum([wg[gc][-2] * tau for gc, tau in zip(times, SCENARIOS["increasing"])]))
        bs, cs, leads = [], [], []
        for _ in range(reps):
            alpha = rng.normal(0.0, 0.3, N)
            eps = rng.normal(0.0, SIGMA, (N, T))
            y = simulate_y(g, SCENARIOS["increasing"], times, rng, alpha=alpha, eps=eps)
            b, _ = twfe_static(y, g, times)
            a, _, _ = cs_aggregate(cs_cells(y, g, times))
            eb, _ = twfe_event(y, g, times)
            bs.append(b)
            cs.append(a)
            leads.append(eb[-2])
        out.append({
            "spacing": d,
            "times": list(times),
            "lambda": lam,
            "lambda_sum": total,
            "lambda_min": float(min(lam)),
            "predicted_twfe": pred,
            "twfe_bias": float(np.mean(bs) - truth),
            "cs_bias": float(np.mean(cs) - truth),
            "weight_on_late_at_lead2": wg[times[-1]][-2],
            "predicted_lead2": pred_lead,
            "twfe_lead2": float(np.mean(leads)),
        })
    return out


def main():
    times = cohorts_for(3)
    g = make_cohorts(times)
    lam, lam_sum = twfe_group_weights(g, times)

    # 权重恒等式数值校验：beta = sum(lambda_g * tau_g) 对一组固定噪声样本逐点成立
    rng = np.random.default_rng(SEED + 9)
    tau_values = SCENARIOS["increasing"]
    alpha = rng.normal(0.0, 0.3, N)
    eps = rng.normal(0.0, SIGMA, (N, T))
    y = simulate_y(g, tau_values, times, rng, alpha=alpha, eps=eps)
    beta_one, _ = twfe_static(y, g, times)
    # 把 tau 置零后的同一噪声样本给出纯噪声项，恒等式残差应为 0
    y0 = simulate_y(g, (0.0, 0.0, 0.0), times, rng, alpha=alpha, eps=eps)
    beta0, _ = twfe_static(y0, g, times)
    identity = {"beta_with_effect": beta_one,
                "predicted_from_lambda": float(np.sum(np.array(lam) * np.array(tau_values)) + beta0),
                "abs_residual": float(abs(beta_one - np.sum(np.array(lam) * np.array(tau_values)) - beta0))}

    mc = run_mc(SCENARIOS, times)
    event, event_weights = run_event(times)
    scan = run_spacing_scan()

    results = {
        "design": {"N": N, "T": T, "sigmas": SIGMA, "shares": SHARES,
                   "times": list(times), "seed": SEED},
        "group_weights": {"lambda": lam, "sum": lam_sum, "identity": identity},
        "monte_carlo": mc,
        "event_study": event,
        "event_group_weights": event_weights,
        "spacing_scan": scan,
    }

    # ---------- 图 1：处理采纳时间线 ----------
    fig, ax = plt.subplots(figsize=(9, 4.2))
    d = treatment_matrix(g, times)
    order = np.argsort(g, kind="stable")
    ax.imshow(d[order], aspect="auto", cmap="Blues", interpolation="nearest")
    boundaries = np.cumsum(SHARES[:-1])
    for b in boundaries:
        ax.axhline(b - 0.5, color="black", lw=0.8)
    ax.set_yticks([s + SHARES[i] / 2 for i, s in enumerate(np.cumsum([0] + SHARES[:-1]))])
    ax.set_yticklabels(["never"] + [f"g={x}" for x in times])
    ax.set_xlabel("calendar period t")
    ax.set_title("Staggered adoption: treatment matrix (80 units per cohort)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_adoption_timeline.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 2：事件研究系数对每组效应的权重（负权重在此出现） ----------
    fig, ax = plt.subplots(figsize=(9, 4.5))
    kshow = [-3, -2, 0, 3]
    wide = 0.2
    for j, gc in enumerate(times):
        vals = [event_weights[str(gc)][str(k)] for k in kshow]
        ax.bar(np.arange(len(kshow)) + (j - 1) * wide, vals, wide,
               label=f"g={gc}", color=["#2471a3", "#e67e22", "#7d3c98"][j])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(np.arange(len(kshow)))
    ax.set_xticklabels([f"k={k}" for k in kshow])
    ax.set_ylabel("weight on cohort effect")
    ax.set_title("Event-study weights: the late cohort enters leads with a negative sign")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_negative_weights.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 3：三种效应设定下的偏差 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    names = list(SCENARIOS)
    x = np.arange(len(names))
    w = 0.35
    for j, (method, label, color) in enumerate([("twfe", "TWFE", "#c0392b"),
                                                ("cs", "CS never-treated", "#1e8449")]):
        vals = [mc[n][method]["bias"] for n in names]
        errs = [1.96 * mc[n][method]["sd"] / np.sqrt(400) for n in names]
        ax.bar(x + (j - 0.5) * w, vals, w, label=label, color=color, yerr=errs, capsize=3)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Monte Carlo bias")
    ax.set_title("Bias by effect heterogeneity (400 replications, common random numbers)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_bias_scenarios.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 4：事件研究系数 ----------
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ks = sorted((int(k) for k in event), key=int)
    ax.plot(ks, [event[str(k)]["twfe"] for k in ks], "o-", color="#c0392b", label="TWFE")
    ax.plot(ks, [event[str(k)]["cs"] for k in ks], "s--", color="#1e8449", label="CS")
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(-0.5, color="grey", ls=":", lw=1)
    ax.set_xlabel("event time k (baseline k=-1 omitted)")
    ax.set_ylabel("average coefficient")
    ax.set_title("Event study under heterogeneous effects: TWFE leads are contaminated")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_event_study.png"), dpi=150)
    plt.close(fig)

    # ---------- 图 5：交错程度扫描 ----------
    fig, ax1 = plt.subplots(figsize=(9, 4.6))
    ds = [r["spacing"] for r in scan]
    ax1.plot(ds, [r["twfe_lead2"] for r in scan], "o-", color="#c0392b", label="TWFE lead k=-2")
    ax1.plot(ds, [r["predicted_lead2"] for r in scan], "o--", color="#e67e22", label="predicted from weights")
    ax1.axhline(0, color="black", lw=0.8)
    ax1.set_xlabel("cohort spacing d")
    ax1.set_ylabel("average lead coefficient (true = 0)")
    ax2 = ax1.twinx()
    ax2.plot(ds, [r["weight_on_late_at_lead2"] for r in scan], "^--",
             color="#7d3c98", label="late cohort weight at k=-2")
    ax2.set_ylabel("late cohort weight")
    ax1.set_title("Lead contamination is real but NOT monotone in cohort spacing")
    ax1.legend(loc="upper left")
    ax2.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_spacing_scan.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(results, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
