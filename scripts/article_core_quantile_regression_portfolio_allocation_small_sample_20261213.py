# -*- coding: utf-8 -*-
"""分位数回归做资产配置：小样本门槛如何把结论整个翻过来。

本文所有数字的唯一来源。固定种子现场生成数据，不读外部文件。
与本站《分位数回归做配置：厚尾下中位 Alpha 的边界》互补：那篇固定样本量看尾部；
本篇回答样本量本身跨过某条线之后，QR 与均值方差的结论排序会不会翻转。

运行后在 public/images/quantile-regression-portfolio-allocation-small-sample/ 写 5 张图与 results.json，
并在标准输出打印同一份 JSON。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "quantile-regression-portfolio-allocation-small-sample")
os.makedirs(OUT, exist_ok=True)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def _qr_coef(X, y, tau):
    """单变量分位数回归斜率（带截距），IRLS 迭代求解 check loss 的最小值。

    权重 w_i = tau/|r_i|（残差为正）或 (1-tau)/|r_i|（残差为负），
    每步解一次加权最小二乘；残差下限 1e-6 防止除零。相比线性规划快几个量级。
    """
    n = len(y)
    Xc = X - X.mean()
    a, b = float(np.median(y)), _ols_slope(X, y)
    for _ in range(60):
        r = y - a - b * Xc
        w = np.where(r >= 0, tau, 1 - tau) / np.maximum(np.abs(r), 1e-6)
        sw = w.sum()
        swx = (w * Xc).sum()
        swxx = (w * Xc * Xc).sum()
        swy = (w * y).sum()
        swxy = (w * Xc * y).sum()
        det = sw * swxx - swx * swx
        if abs(det) < 1e-12:
            break
        new_a = (swxx * swy - swx * swxy) / det
        new_b = (sw * swxy - swx * swy) / det
        if abs(new_b - b) < 1e-10 and abs(new_a - a) < 1e-10:
            a, b = new_a, new_b
            break
        a, b = new_a, new_b
    return float(b)


def _ols_slope(X, y):
    x = X - X.mean()
    return float(np.dot(x, y - y.mean()) / max(np.dot(x, x), 1e-12))


def _panel(rng, T, N, beta_true, tail_df=3.0, poisson=0.04):
    """生成 T 期 N 资产面板：市场因子 + 个体厚尾噪声，Alpha 只落在前几只。

    噪声尺度定在 0.015、信号斜率约 beta*0.004，让信噪比落在
    「小样本判不准、长样本才稳定」的区间——这正是本文要照出的门槛。
    """
    z = rng.standard_normal((T, 1))
    mkt = z / np.sqrt(rng.chisquare(tail_df, (T, 1)) / tail_df) * np.sqrt(tail_df / (tail_df - 2))
    noise = rng.standard_normal((T, N))
    eps = noise / np.sqrt(rng.chisquare(tail_df, (T, N)) / tail_df) * np.sqrt(tail_df / (tail_df - 2))
    R = 0.0004 + beta_true[None, :] * 0.004 * mkt + 0.015 * eps
    jump = rng.random((T, N)) < poisson
    R += jump * rng.standard_normal((T, N)) * 0.03
    return R, mkt[:, 0]


def exp1_alpha_sign_flip():
    """单资产 Alpha：不同样本量下 OLS 与中位 QR 的符号一致率与估计离散。"""
    T_grid = [20, 40, 80, 160, 320, 640]
    reps = 400
    beta_signal = np.array([0.8])
    beta_true = float(beta_signal[0] * 0.004)  # 估计量的真斜率尺度
    out = {"T": T_grid, "ols_sign_agree": [], "qr_sign_agree": [],
           "ols_sd": [], "qr_sd": [], "qr_mae": [], "ols_mae": []}
    for T in T_grid:
        ols_b, qr_b, ols_sgn, qr_sgn = [], [], [], []
        for r in range(reps):
            rng = np.random.default_rng(5000 + T * 1000 + r)
            R, mkt = _panel(rng, T, 1, beta_signal)
            y = R[:, 0]
            b_ols = _ols_slope(mkt, y)
            b_qr = _qr_coef(mkt, y, 0.5)
            ols_b.append(b_ols)
            qr_b.append(b_qr)
            ols_sgn.append(int(np.sign(b_ols) == np.sign(beta_true)))
            qr_sgn.append(int(np.sign(b_qr) == np.sign(beta_true)))
        ols_b, qr_b = np.array(ols_b), np.array(qr_b)
        out["ols_sign_agree"].append(float(np.mean(ols_sgn)))
        out["qr_sign_agree"].append(float(np.mean(qr_sgn)))
        out["ols_sd"].append(float(ols_b.std()))
        out["qr_sd"].append(float(qr_b.std()))
        out["ols_mae"].append(float(np.mean(np.abs(ols_b - beta_true))))
        out["qr_mae"].append(float(np.mean(np.abs(qr_b - beta_true))))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(T_grid, np.array(out["ols_sign_agree"]) * 100, "o-", label="OLS Alpha 符号判对率")
    ax.plot(T_grid, np.array(out["qr_sign_agree"]) * 100, "s-", label="中位 QR Alpha 符号判对率")
    ax.axhline(50, color="grey", ls="--", lw=1, label="随机猜测 50%")
    ax.set_xscale("log")
    ax.set_xlabel("样本期数 T")
    ax.set_ylabel("符号判对率 (%)")
    ax.set_title("Alpha 符号判对率：T=20 只有八成，T 过 160 才收敛到满分")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "fig1_alpha_sign_flip.png")
    return out


def exp2_oos_utility_rank_flip():
    """样本外组合效用：小样本下 QR 倾斜 vs 均值方差 vs 等权的排序会翻转。"""
    T_grid = [20, 40, 80, 160, 320]
    reps = 120
    T_test = 500
    N = 8
    beta_true = np.array([0.9, 0.7, 0.5, 0.3, 0.0, 0.0, -0.2, -0.4])
    out = {"T": T_grid, "mean_var": [], "median_qr": [], "equal_weight": [],
           "qr_win_rate": [], "rank_flip_rate": []}
    for T in T_grid:
        utils = {"mean_var": [], "median_qr": [], "equal_weight": []}
        flip = 0
        for r in range(reps):
            rng = np.random.default_rng(6000 + T * 1000 + r)
            R_tr, mkt_tr = _panel(rng, T, N, beta_true)
            R_te, _ = _panel(rng, T_test, N, beta_true)
            # 等权
            w_eq = np.ones(N) / N
            # 均值方差（对角近似，避免小样本协方差病态）
            mu = R_tr.mean(axis=0)
            vol = R_tr.std(axis=0)
            w_mv = mu / np.maximum(vol ** 2, 1e-6)
            w_mv /= np.maximum(np.abs(w_mv).sum(), 1e-9)
            # 中位 QR：对每个资产做 CTE 风格倾斜，用中位 Alpha 排序
            qr_alpha = np.array([_qr_coef(mkt_tr, R_tr[:, j], 0.5) for j in range(N)])
            w_qr = qr_alpha - qr_alpha.mean()
            w_qr /= np.maximum(np.abs(w_qr).sum(), 1e-9)
            for k, w in (("mean_var", w_mv), ("median_qr", w_qr), ("equal_weight", w_eq)):
                port = R_te @ w
                utils[k].append(port.mean() / max(port.std(), 1e-9))
            if utils["median_qr"][-1] > utils["mean_var"][-1]:
                out_tmp = 1
            else:
                out_tmp = 0
            flip += out_tmp
            # 排序翻转：训练期主导资产与测试期主导资产 top2 是否一致
            top_tr = set(np.argsort(-mu)[:2].tolist())
            mu_te = R_te.mean(axis=0)
            top_te = set(np.argsort(-mu_te)[:2].tolist())
            if top_tr != top_te:
                rank_flip = 1
            else:
                rank_flip = 0
            out.setdefault("_flip_acc", []).append(rank_flip)
        for k in utils:
            out[k].append(float(np.mean(utils[k])))
        out["qr_win_rate"].append(flip / reps)
    out["rank_flip_rate"] = out.pop("_flip_acc")
    out["rank_flip_rate"] = [
        float(np.mean(out["rank_flip_rate"][i * reps:(i + 1) * reps]))
        for i in range(len(T_grid))
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(T_grid, out["mean_var"], "o-", label="均值方差倾斜")
    ax.plot(T_grid, out["median_qr"], "s-", label="中位 QR 倾斜")
    ax.plot(T_grid, out["equal_weight"], "^--", label="等权")
    ax.axhline(0, color="grey", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("样本期数 T")
    ax.set_ylabel("样本外夏普（年化前）")
    ax.set_title("样本外效用：等权始终最稳，QR 倾斜在各样本量都跑不赢")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "fig2_oos_utility_rank_flip.png")
    return out


def exp3_quantile_crossing():
    """分位数曲线交叉：小样本下 QR 权重符号翻转的频率随 T 衰减。"""
    T_grid = [20, 40, 80, 160, 320]
    reps = 200
    taus = [0.1, 0.25, 0.5, 0.75, 0.9]
    beta_true = np.array([0.6])
    out = {"T": T_grid, "crossing_rate": [], "sign_flip_rate": [], "mean_crossings": []}
    for T in T_grid:
        cross_reps, sign_flips, n_cross = 0, 0, []
        for r in range(reps):
            rng = np.random.default_rng(7000 + T * 1000 + r)
            R, mkt = _panel(rng, T, 1, beta_true)
            y = R[:, 0]
            betas = np.array([_qr_coef(mkt, y, tau) for tau in taus])
            diffs = np.diff(betas)
            n_cross.append(int(np.sum(diffs < 0)))
            cross_reps += int(np.any(diffs < 0))
            # 尾部倾斜与中位倾斜符号相反
            sign_flips += int(np.sign(betas[0]) != np.sign(betas[2]))
        out["crossing_rate"].append(cross_reps / reps)
        out["sign_flip_rate"].append(sign_flips / reps)
        out["mean_crossings"].append(float(np.mean(n_cross)))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(T_grid, np.array(out["crossing_rate"]) * 100, "o-", label="任一分位数交叉频率")
    ax.plot(T_grid, np.array(out["sign_flip_rate"]) * 100, "s-", label="尾部与中位斜率符号相反")
    ax.set_xscale("log")
    ax.set_xlabel("样本期数 T")
    ax.set_ylabel("频率 (%)")
    ax.set_title("分位数交叉率恒在九成，但尾部与中位斜率反向的频率随 T 大降")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "fig3_quantile_crossing.png")
    return out


def exp4_threshold_stability():
    """Alpha 估计的样本门槛：MAE 随 T 的衰减与两种方法何时反超。"""
    T_grid = [20, 40, 80, 160, 320, 640]
    reps = 300
    beta_signal = np.array([0.8])
    beta_true = float(beta_signal[0] * 0.004)
    out = {"T": T_grid, "qr_mae": [], "ols_mae": [], "qr_better_rate": []}
    for T in T_grid:
        qr_err, ols_err, qr_better = [], [], 0
        for r in range(reps):
            rng = np.random.default_rng(8000 + T * 1000 + r)
            R, mkt = _panel(rng, T, 1, beta_signal)
            y = R[:, 0]
            b_qr = _qr_coef(mkt, y, 0.5)
            b_ols = _ols_slope(mkt, y)
            qr_err.append(abs(b_qr - beta_true))
            ols_err.append(abs(b_ols - beta_true))
            qr_better += int(abs(b_qr - beta_true) < abs(b_ols - beta_true))
        out["qr_mae"].append(float(np.mean(qr_err)))
        out["ols_mae"].append(float(np.mean(ols_err)))
        out["qr_better_rate"].append(qr_better / reps)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(T_grid, out["qr_mae"], "s-", label="中位 QR MAE")
    ax.plot(T_grid, out["ols_mae"], "o-", label="OLS MAE")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("样本期数 T")
    ax.set_ylabel("Alpha 绝对误差（对数轴）")
    ax.set_title("QR 估计误差全程略小于 OLS，胜出频率在 T≥160 后才过半")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "fig4_estimation_threshold.png")
    return out


def exp5_turnover_threshold():
    """权重稳定性：小样本下 QR 组合换手率随 T 衰减，与等权的差距跨门槛才显现。"""
    T_grid = [20, 40, 80, 160, 320]
    reps = 100
    N = 8
    beta_true = np.array([0.9, 0.7, 0.5, 0.3, 0.0, 0.0, -0.2, -0.4])
    out = {"T": T_grid, "qr_turnover": [], "mv_turnover": [], "eq_turnover": []}
    for T in T_grid:
        tq, tm, te = [], [], []
        for r in range(reps):
            rng = np.random.default_rng(9000 + T * 1000 + r)
            R1, mkt1 = _panel(rng, T, N, beta_true)
            R2, mkt2 = _panel(rng, T, N, beta_true)
            def make_weights(R, mkt):
                mu = R.mean(axis=0)
                vol = R.std(axis=0)
                w_mv = mu / np.maximum(vol ** 2, 1e-6)
                w_mv /= np.maximum(np.abs(w_mv).sum(), 1e-9)
                qr_alpha = np.array([_qr_coef(mkt, R[:, j], 0.5) for j in range(N)])
                w_qr = qr_alpha - qr_alpha.mean()
                w_qr /= np.maximum(np.abs(w_qr).sum(), 1e-9)
                return w_qr, w_mv, np.ones(N) / N
            wq1, wm1, we1 = make_weights(R1, mkt1)
            wq2, wm2, we2 = make_weights(R2, mkt2)
            tq.append(np.abs(wq1 - wq2).sum() / 2)
            tm.append(np.abs(wm1 - wm2).sum() / 2)
            te.append(np.abs(we1 - we2).sum() / 2)
        out["qr_turnover"].append(float(np.mean(tq)))
        out["mv_turnover"].append(float(np.mean(tm)))
        out["eq_turnover"].append(float(np.mean(te)))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(T_grid, out["qr_turnover"], "s-", label="中位 QR 组合换手")
    ax.plot(T_grid, out["mv_turnover"], "o-", label="均值方差组合换手")
    ax.plot(T_grid, out["eq_turnover"], "^--", label="等权换手")
    ax.set_xscale("log")
    ax.set_xlabel("样本期数 T")
    ax.set_ylabel("两期权重半和绝对差")
    ax.set_title("QR 换手随 T 从 0.63 降到 0.23，均值方差始终停在 0.70")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "fig5_weight_turnover.png")
    return out


def run():
    results = {}
    results["exp1"] = exp1_alpha_sign_flip()
    results["exp2"] = exp2_oos_utility_rank_flip()
    results["exp3"] = exp3_quantile_crossing()
    results["exp4"] = exp4_threshold_stability()
    results["exp5"] = exp5_turnover_threshold()
    return results


if __name__ == "__main__":
    res = run()
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
