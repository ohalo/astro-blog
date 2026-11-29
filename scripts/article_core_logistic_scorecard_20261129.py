# -*- coding: utf-8 -*-
"""评分卡 logistic 概率漂移：AUC 不变只是排序没坏，校准与期望损失照样崩。
自包含实验：数据生成 + WOE/Platt/保序 + 漂移检验 + 5 张真实计算图 + results.json。
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.special import expit


def LogisticRegression_like(X, y, C=1.0):
    """极简 L2 logistic：牛顿法，无 sklearn 依赖。返回带 coef_ / predict_proba 的对象。"""
    class M:
        pass
    m = M()
    X = np.asarray(X, float)
    w = np.zeros(X.shape[1])
    for _ in range(80):
        eta = X @ w
        p = expit(eta)
        g = X.T @ (p - y)
        H = X.T @ (X * (p * (1 - p))[:, None]) + np.eye(X.shape[1]) / C
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    m.coef_ = w.reshape(1, -1)
    m.predict_proba = lambda Z: np.column_stack([1 - expit(np.asarray(Z, float) @ w),
                                                  expit(np.asarray(Z, float) @ w)])
    m.fit = lambda Z, yy: LogisticRegression_like(Z, yy, C)
    return m


def roc_auc_score(y, s):
    r = stats.rankdata(s)
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def brier_score_loss(y, p):
    return float(np.mean((np.asarray(y) - np.asarray(p)) ** 2))


def pava(y, w):
    """保序回归的 pool-adjacent-violators 算法。"""
    vals = []
    weights = []
    for yi, wi in zip(y, w):
        vals.append(float(yi)); weights.append(float(wi))
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2 = vals.pop(); w2 = weights.pop()
            v1 = vals.pop(); w1 = weights.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2))
            weights.append(w1 + w2)
    out = np.empty(len(y), dtype=float)
    k = 0
    for i in range(len(vals)):
        out[k:k + int(round(weights[i]))] = vals[i]
        k += int(round(weights[i]))
    return out


def isotonic_fit_predict(p_cal, y_cal, p_new):
    order = np.argsort(p_cal)
    fitted = pava(np.asarray(y_cal)[order], np.ones(len(y_cal)))
    return np.interp(p_new, np.asarray(p_cal)[order], fitted)

SEED = 20261129
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "logistic-scorecard-drift-calibration")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def make_data(rng, n, shift=0.0, prior=0.10, beta=(1.0, 0.8), noise=0.55):
    """x 为双因子信号；shift 只在先验上做平移，排序结构由 beta 决定、几乎不动。"""
    x = rng.normal(size=(n, 2))
    logit = np.log(prior / (1 - prior)) + x @ np.array(beta) * noise + shift
    p = 1 / (1 + np.exp(-logit))
    y = rng.binomial(1, p)
    return x, y, p


def fit_platt(p_cal, y_cal, p_new):
    """logit 上的一维 logistic 校准（Platt scaling）。"""
    eps = 1e-9
    z = np.log(np.clip(p_cal, eps, 1 - eps) / (1 - np.clip(p_cal, eps, 1 - eps)))
    X = np.column_stack([z, np.ones_like(z)])
    m = LogisticRegression_like(X, y_cal, C=1e8)
    znew = np.log(np.clip(p_new, eps, 1 - eps) / (1 - np.clip(p_new, eps, 1 - eps)))
    Xn = np.column_stack([znew, np.ones_like(znew)])
    return m.predict_proba(Xn)[:, 1], float(m.coef_[0, 0]), float(m.coef_[0, 1])


def fit_iso(p_cal, y_cal, p_new):
    return isotonic_fit_predict(p_cal, y_cal, p_new)


def ece(p, y, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    out = 0.0
    for b in range(bins):
        sel = idx == b
        if sel.sum():
            out += sel.mean() * abs(p[sel].mean() - y[sel].mean())
    return float(out)


def woe_encode(x_bin, y, x_new=None):
    """WOE = log(坏占比 / 好占比)，加 0.5 平滑；统计只从 y 所在训练集来。"""
    x_new = x_bin if x_new is None else x_new
    out = np.zeros_like(x_new, dtype=float)
    k = len(np.unique(x_bin))
    tot_bad = y.sum() + 0.5 * k
    tot_good = (1 - y).sum() + 0.5 * k
    mapping = {}
    for v in np.unique(x_bin):
        sel = x_bin == v
        bad = y[sel].sum() + 0.5
        good = (1 - y[sel]).sum() + 0.5
        mapping[v] = np.log((bad / tot_bad) / (good / tot_good))
    for v, val in mapping.items():
        out[x_new == v] = val
    return out


def main():
    rng = np.random.default_rng(SEED)
    res = {}
    n_cal, n_val = 2000, 1200
    xc, yc, _ = make_data(rng, n_cal, shift=0.0)
    xcal, ycal, _ = make_data(rng, n_cal // 2, shift=1.0)
    xv, yv, _ = make_data(rng, n_val)

    base = LogisticRegression_like(np.column_stack([xc, np.ones(len(xc))]), yc, C=1e6)
    p_cal = base.predict_proba(np.column_stack([xcal, np.ones(len(xcal))]))[:, 1]
    p_val = base.predict_proba(np.column_stack([xv, np.ones(len(xv))]))[:, 1]

    # exp1: 排序不变、校准随先验漂移而崩
    shifts = [0.0, 0.5, 1.0, 1.5]
    drift = []
    for s in shifts:
        _, ys, ps = make_data(rng, n_val, shift=s)
        pv = base.predict_proba(np.column_stack([_, np.ones(len(_))]))[:, 1]
        drift.append({
            "shift": s,
            "true_rate": float(ys.mean()),
            "pred_rate": float(pv.mean()),
            "auc": float(roc_auc_score(ys, pv)),
            "brier": float(brier_score_loss(ys, pv)),
            "ece": ece(pv, ys),
        })
    res["exp1_drift"] = drift
    res["exp1_auc_range"] = max(d["auc"] for d in drift) - min(d["auc"] for d in drift)
    res["exp1_pred_rate_ratio"] = drift[-1]["pred_rate"] / drift[0]["pred_rate"]
    res["exp1_brier_ratio"] = drift[-1]["brier"] / drift[0]["brier"]

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    ax[0].plot(shifts, [d["auc"] for d in drift], "o-", color="#2c7fb8")
    ax[0].set_title("AUC stays flat (ranking survives)")
    ax[0].set_xlabel("prior logit shift"); ax[0].set_ylim(0.6, 0.9)
    ax[1].plot(shifts, [d["pred_rate"] for d in drift], "o-", color="#c0392b", label="predicted")
    ax[1].plot(shifts, [d["true_rate"] for d in drift], "s--", color="#333", label="actual")
    ax[1].set_title("Calibration breaks"); ax[1].legend(fontsize=8)
    ax[2].plot(shifts, [d["brier"] for d in drift], "o-", color="#e67e22")
    ax[2].set_title("Brier score rises")
    for a in ax:
        a.set_xlabel("prior logit shift")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig01_drift.png"), dpi=130); plt.close()

    # exp2: 校准方法比较（共同随机数，同一批验证样本）
    xs, ys, _ = make_data(rng, n_val, shift=1.0)
    pv = base.predict_proba(np.column_stack([xs, np.ones(len(xs))]))[:, 1]
    platt, a, b = fit_platt(p_cal, ycal, pv)
    iso = fit_iso(p_cal, ycal, pv)
    methods = {
        "raw": pv,
        "platt": platt,
        "isotonic": iso,
    }
    cal_stats = {k: {"brier": float(brier_score_loss(ys, v)), "ece": ece(v, ys)}
                 for k, v in methods.items()}
    res["exp2_calibration"] = cal_stats
    res["exp2_platt_a"] = a; res["exp2_platt_b"] = b
    res["exp2_brier_gain_raw_to_platt"] = cal_stats["raw"]["brier"] - cal_stats["platt"]["brier"]
    res["exp2_brier_gain_raw_to_iso"] = cal_stats["raw"]["brier"] - cal_stats["isotonic"]["brier"]
    res["exp2_calibration_shift_note"] = "post-drift labeled cohort (+1.0 prior shift) used for recalibration"

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    names = ["raw", "platt", "isotonic"]
    xx = np.arange(3)
    ax.bar(xx, [cal_stats[k]["brier"] for k in names], color=["#c0392b", "#2c7fb8", "#27ae60"])
    for i, k in enumerate(names):
        ax.text(i, cal_stats[k]["brier"] + 0.0015, f'{cal_stats[k]["brier"]:.4f}', ha="center", fontsize=9)
    ax.set_xticks(xx); ax.set_xticklabels(names)
    ax.set_ylabel("Brier score"); ax.set_title("Platt and isotonic repair shifted probabilities")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig02_calibration.png"), dpi=130); plt.close()

    # exp3: 可靠性曲线（十分位），漂移前后
    bins = np.linspace(0, 1, 11)
    def reliability(p, y):
        centers, obs = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = (p >= lo) & (p < hi)
            if sel.sum() > 5:
                centers.append(p[sel].mean()); obs.append(y[sel].mean())
        return np.array(centers), np.array(obs)
    c0, o0 = reliability(p_val, yv)
    cs, os_ = reliability(pv, ys)
    cp, op = reliability(platt, ys)
    res["exp3_reliability"] = {
        "raw_clean_max_gap": float(np.max(np.abs(c0 - o0))),
        "raw_shift_max_gap": float(np.max(np.abs(cs - os_))),
        "platt_shift_max_gap": float(np.max(np.abs(cp - op))),
    }
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.plot([0, 1], [0, 1], "--", color="#999")
    ax.plot(c0, o0, "o-", color="#27ae60", label="clean (raw)")
    ax.plot(cs, os_, "s-", color="#c0392b", label="after shift (raw)")
    ax.plot(cp, op, "^--", color="#2c7fb8", label="after shift (Platt)")
    ax.set_xlabel("predicted PD"); ax.set_ylabel("observed default rate")
    ax.set_title("Reliability diagram: shift breaks raw, Platt restores")
    ax.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig03_reliability.png"), dpi=130); plt.close()

    # exp4: WOE 编码 vs 一次性独热/连续 logistic 在小样本下的稳定性
    woe_dims = []
    for rep in range(60):
        xr, yr, _ = make_data(rng, 500, prior=0.06)
        xtr, ytr = xr[:350], yr[:350]
        xte, yte = xr[350:], yr[350:]
        # 三档分箱，转 WOE
        wb = np.digitize(xtr, [-0.5, 0.5])
        wt = np.digitize(xte, [-0.5, 0.5])
        wtr = np.column_stack([woe_encode(wb[:, j], ytr) for j in range(2)])
        wte = np.column_stack([woe_encode(wb[:, j], ytr, wt[:, j]) for j in range(2)])
        m1 = LogisticRegression_like(np.column_stack([wtr, np.ones(len(wtr))]), ytr)
        m2 = LogisticRegression_like(np.column_stack([xtr, np.ones(len(xtr))]), ytr)
        woe_dims.append((roc_auc_score(yte, m1.predict_proba(np.column_stack([wte, np.ones(len(wte))]))[:, 1]),
                         roc_auc_score(yte, m2.predict_proba(np.column_stack([xte, np.ones(len(xte))]))[:, 1])))
    woe_dims = np.array(woe_dims)
    res["exp4_woe_mean_auc"] = float(woe_dims[:, 0].mean())
    res["exp4_raw_mean_auc"] = float(woe_dims[:, 1].mean())
    res["exp4_woe_win_rate"] = float(np.mean(woe_dims[:, 0] > woe_dims[:, 1]))
    res["exp4_woe_auc_sd"] = float(woe_dims[:, 0].std())
    res["exp4_raw_auc_sd"] = float(woe_dims[:, 1].std())
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.hist(woe_dims[:, 0] - woe_dims[:, 1], bins=20, color="#2c7fb8", edgecolor="white")
    ax.axvline(0, color="#333", ls="--")
    ax.set_xlabel("WOE AUC − raw AUC (same split)")
    ax.set_title("WOE encoding: small-sample stability, not magic")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig04_woe.png"), dpi=130); plt.close()

    # exp5: 切点漂移与利润：用真 PD 做期望收益，阈值从 0.12 抬到 0.30
    thresholds = [0.05, 0.08, 0.12, 0.18, 0.25]
    pnl = []
    for thr in thresholds:
        accept = pv < thr
        exp_profit = np.sum(accept * (0.35 * (1 - ys) - 0.20 * ys))  # 好客户贡献 0.35，坏客户损失 0.20
        pnl.append(float(exp_profit / max(accept.sum(), 1)))
        # accept 数量
    res["exp5_thresholds"] = thresholds
    res["exp5_profit_per_accept"] = pnl
    res["exp5_accept_counts"] = [int((pv < t).sum()) for t in thresholds]
    res["exp5_best_threshold"] = thresholds[int(np.argmax(pnl))]
    total_profit = [float(np.sum((pv < t) * (0.35 * (1 - ys) - 0.20 * ys))) for t in thresholds]
    res["exp5_total_profit"] = total_profit
    res["exp5_best_total_threshold"] = thresholds[int(np.argmax(total_profit))]
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    ax.plot(thresholds, pnl, "o-", color="#c0392b", label="profit / accepted")
    ax2 = ax.twinx()
    ax2.plot(thresholds, total_profit, "s--", color="#2c7fb8", label="total profit")
    ax2.set_ylabel("total profit", color="#2c7fb8")
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xlabel("PD cutoff"); ax.set_ylabel("expected profit per accepted loan")
    ax.set_title("Cutoff decides profit: per-loan vs portfolio total")
    ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig05_cutoff.png"), dpi=130); plt.close()

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(res, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
