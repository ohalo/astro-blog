# -*- coding: utf-8 -*-
"""嵌套预测比较：Clark-West 修正把被估计噪声拖偏的 DM 统计量拉回正态。
自包含：numpy/scipy/matplotlib 即可运行；所有拒绝率与均值来自共同随机数蒙特卡洛。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from scipy.signal import lfilter
from scipy.stats import norm

SEED = 20261207
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public",
                   "images", "clark-west-nested-forecast-comparison")
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREEN, ORANGE, PURPLE = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1"
Z95 = 1.6448536269514722


def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        v = float(v)
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def hac_var(z, lags):
    """Bartlett 核长期方差，除以 n 后才是均值的方差。"""
    z = z - z.mean()
    n = len(z)
    v = z @ z / n
    for k in range(1, lags + 1):
        v += 2.0 * (1.0 - k / (lags + 1.0)) * (z[k:] @ z[:-k]) / n
    return max(v, 1e-12)


def one_path(beta, R, P, h, phi, rng):
    """滚动窗口：小模型历史均值，大模型 y=a+b*x_{t-1}（beta=0 时真嵌套）。"""
    T = R + P + h
    e = rng.standard_normal(T)
    x = lfilter([1.0], [1.0, -phi], rng.standard_normal(T))
    y = np.zeros(T)
    y[1:] = beta * x[:-1] + e[1:]

    idx = np.arange(R, R + P)
    csx = np.concatenate(([0.0], np.cumsum(x)))
    csy = np.concatenate(([0.0], np.cumsum(y)))
    csxx = np.concatenate(([0.0], np.cumsum(x * x)))
    csxy = np.concatenate(([0.0], np.cumsum(x * y)))
    sx = csx[idx] - csx[idx - R]
    sy = csy[idx] - csy[idx - R]
    sxx = csxx[idx] - csxx[idx - R]
    sxy = csxy[idx] - csxy[idx - R]
    xbar, ybar = sx / R, sy / R
    b = (sxy - R * xbar * ybar) / np.maximum(sxx - R * xbar ** 2, 1e-10)
    a = ybar - b * xbar

    f1 = np.full(P, ybar)                 # 受限模型：历史均值
    f2 = a + b * x[idx - 1]               # 完整模型：多估一个斜率
    yt = y[idx + h - 1]
    e1, e2 = yt - f1, yt - f2
    d = e1 ** 2 - e2 ** 2                 # 原始 Diebold-Mariano 损失差
    adj = (f1 - f2) ** 2                  # Clark-West 噪声修正项
    f = d + adj
    L = int(np.floor(4.0 * (P / 100.0) ** (2.0 / 9.0)))
    se_d = d.std(ddof=1) / np.sqrt(P)
    se_f = f.std(ddof=1) / np.sqrt(P)
    se_fhac = np.sqrt(hac_var(f, L) / P)
    dm = d.mean() / se_d
    cw = f.mean() / se_f
    cwh = f.mean() / se_fhac
    return dict(dm=dm, cw=cw, cwh=cwh,
                mean_d=d.mean(), mean_f=f.mean(), mean_adj=adj.mean(),
                mse1=(e1 ** 2).mean(), mse2=(e2 ** 2).mean(),
                mse2adj=(e2 ** 2).mean() - adj.mean(),
                r2os=1.0 - (e2 ** 2).mean() / (e1 ** 2).mean(),
                b_mean=b.mean(), f1=f1, f2=f2, yt=yt, d=d, f=f)


def batch(beta, R, P, h, nrep, phi=0.5, seed0=SEED):
    rows = [one_path(beta, R, P, h, phi, np.random.default_rng(seed0 + k)) for k in range(nrep)]
    g = lambda k: np.array([r[k] for r in rows])
    dms, cws, cwhs = g("dm"), g("cw"), g("cwh")
    return dict(
        R=R, P=P, h=h, beta=beta, nrep=nrep,
        dm_one=(dms > Z95).mean(), cw_one=(cws > Z95).mean(), cwh_one=(cwhs > Z95).mean(),
        dm_two=(np.abs(dms) > 1.959963984540054).mean(),
        cw_two=(np.abs(cws) > 1.959963984540054).mean(),
        mean_dm=dms.mean(), sd_dm=dms.std(ddof=1),
        mean_cw=cws.mean(), sd_cw=cws.std(ddof=1),
        mean_d=g("mean_d").mean(), mean_f=g("mean_f").mean(), mean_adj=g("mean_adj").mean(),
        mse1=g("mse1").mean(), mse2=g("mse2").mean(), mse2adj=g("mse2adj").mean(),
        r2os=g("r2os").mean(), b_mean=g("b_mean").mean(),
        dm_vals=dms.tolist(), cw_vals=cws.tolist(),
        example=rows[0],
    )


def main():
    # 基准：beta=0，R=100，P=200，一步预测
    base = batch(0.0, 100, 200, 1, 1600)
    # 窗口扫描：估计噪声越大，原始 DM 偏得越狠
    r_list = [40, 70, 100, 200, 400]
    rscan = [batch(0.0, R, 200, 1, 900) for R in r_list]
    # 功效扫描：真实预测力逐步增强
    beta_list = [0.0, 0.1, 0.2, 0.35, 0.5, 0.8]
    pscan = [batch(b, 100, 200, 1, 900) for b in beta_list]
    # 多步重叠预测：HAC 是否必要
    h_list = [1, 2, 4, 8]
    hscan = [batch(0.0, 100, 200, h, 900) for h in h_list]

    res = {
        "design": dict(seed=SEED, phi=0.5, sigma=1.0, R=100, P=200, h=1,
                       nrep_base=1600, nrep_scan=900, critical_one=Z95),
        "baseline": {k: v for k, v in base.items()
                     if k not in ("dm_vals", "cw_vals", "example")},
        "window_scan": [{k: v for k, v in r.items()
                         if k not in ("dm_vals", "cw_vals", "example")} for r in rscan],
        "power_scan": [{k: v for k, v in r.items()
                        if k not in ("dm_vals", "cw_vals", "example")} for r in pscan],
        "hstep_scan": [{k: v for k, v in r.items()
                        if k not in ("dm_vals", "cw_vals", "example")} for r in hscan],
    }
    # 图 4 需要统计量样本分布
    dm_vals, cw_vals = np.array(base["dm_vals"]), np.array(base["cw_vals"])
    bins = np.linspace(-4, 4, 61)
    res["dist"] = {
        "bins": ((bins[:-1] + bins[1:]) / 2).tolist(),
        "dm_hist": np.histogram(dm_vals, bins=bins, density=True)[0].tolist(),
        "cw_hist": np.histogram(cw_vals, bins=bins, density=True)[0].tolist(),
        "normal_pdf": norm.pdf((bins[:-1] + bins[1:]) / 2).tolist(),
        "dm_q05": float(np.quantile(dm_vals, 0.05)),
        "cw_q05": float(np.quantile(cw_vals, 0.05)),
    }
    # 图 1 需要一条样本路径的预测差与损失差
    ex = base["example"]
    res["case"] = {
        "mse1": float(np.mean((ex["yt"] - ex["f1"]) ** 2)),
        "mse2": float(np.mean((ex["yt"] - ex["f2"]) ** 2)),
        "adj": float(np.mean((ex["f1"] - ex["f2"]) ** 2)),
        "f2": ex["f2"].tolist(), "gap": (ex["f2"] - ex["f1"]).tolist(),
        "d": ex["d"].tolist(), "f": ex["f"].tolist(),
    }

    # 图 1：估计噪声如何抬高完整模型的 MSPE
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axes[0].hist(np.array(res["case"]["gap"]) ** 2, bins=40, color=ORANGE, alpha=0.8)
    axes[0].axvline(res["case"]["adj"], color=RED, ls="--", lw=2,
                    label=f"均值修正项 {res['case']['adj']:.4f}")
    axes[0].set_xlabel("(y2hat - y1hat)^2")
    axes[0].set_ylabel("频数")
    axes[0].set_title("beta=0 时的估计噪声：不等于零")
    axes[0].legend(fontsize=9)
    labels = ["小模型 MSPE", "大模型 MSPE", "修正后 MSPE"]
    vals = [res["case"]["mse1"], res["case"]["mse2"],
            res["case"]["mse2"] - res["case"]["adj"]]
    axes[1].bar(labels, vals, color=[BLUE, RED, GREEN], alpha=0.85)
    axes[1].set_ylabel("均方预测误差")
    axes[1].set_title("修正项恰好补回估计噪声")
    for a in axes:
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig01_estimation_noise.png"), dpi=140)
    plt.close(fig)

    # 图 2：窗口扫描的虚警率
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    Rs = [r["R"] for r in rscan]
    axes[0].plot(Rs, [r["dm_one"] for r in rscan], "o-", color=RED, label="原始 DM（单尾）")
    axes[0].plot(Rs, [r["dm_two"] for r in rscan], "s--", color=ORANGE, label="原始 DM（双尾）")
    axes[0].plot(Rs, [r["cw_one"] for r in rscan], "o-", color=BLUE, label="Clark-West（单尾）")
    axes[0].axhline(0.05, color="k", ls=":", label="5% 名义水平")
    axes[0].set_xlabel("滚动估计窗口 R")
    axes[0].set_ylabel("拒绝率")
    axes[0].set_title("beta=0：窗口越短，DM 越保守")
    axes[1].plot(Rs, [r["mean_d"] for r in rscan], "o-", color=RED, label="原始损失差均值")
    axes[1].plot(Rs, [r["mean_f"] for r in rscan], "o-", color=BLUE, label="修正后损失差均值")
    axes[1].axhline(0, color="k", ls="--", lw=1)
    axes[1].set_xlabel("滚动估计窗口 R")
    axes[1].set_ylabel("平均损失差")
    axes[1].set_title("修正项把负偏拉回零")
    for a in axes:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig02_size_window.png"), dpi=140)
    plt.close(fig)

    # 图 3：功效曲线
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    bs = [r["beta"] for r in pscan]
    ax.plot(bs, [r["dm_one"] for r in pscan], "o-", color=RED, label="原始 DM")
    ax.plot(bs, [r["cw_one"] for r in pscan], "o-", color=BLUE, label="Clark-West")
    ax.plot(bs, [r["cwh_one"] for r in pscan], "s--", color=GREEN, label="CW + HAC")
    ax.axhline(0.05, color="k", ls=":", label="5% 水平")
    ax.set_xlabel("真实斜率 beta")
    ax.set_ylabel("单尾拒绝率（功效）")
    ax.set_title("修正项不是白给的：beta>0 时功效更高")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_power_curve.png"), dpi=140)
    plt.close(fig)

    # 图 4：统计量分布
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    xs = np.array(res["dist"]["bins"])
    ax.plot(xs, res["dist"]["dm_hist"], color=RED, lw=2, label="原始 DM")
    ax.plot(xs, res["dist"]["cw_hist"], color=BLUE, lw=2, label="Clark-West")
    ax.plot(xs, res["dist"]["normal_pdf"], color="k", ls="--", label="标准正态")
    ax.axvline(Z95, color=GREEN, ls=":", label="5% 单尾临界值")
    ax.set_xlabel("统计量取值")
    ax.set_ylabel("密度")
    ax.set_title("嵌套零假设下 DM 整体左移，CW 回到正态附近")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_statistic_distribution.png"), dpi=140)
    plt.close(fig)

    # 图 5：多步重叠预测的 HAC
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    hs = [r["h"] for r in hscan]
    axes[0].plot(hs, [r["cw_one"] for r in hscan], "o-", color=RED, label="普通标准误")
    axes[0].plot(hs, [r["cwh_one"] for r in hscan], "o-", color=BLUE, label="HAC 标准误")
    axes[0].axhline(0.05, color="k", ls=":", label="5%")
    axes[0].set_xlabel("预测步长 h")
    axes[0].set_ylabel("CW 单尾拒绝率")
    axes[0].set_title("重叠预测：本设定下两种标准误都在 5% 附近")
    axes[1].plot(bs, [r["r2os"] for r in pscan], "o-", color=PURPLE, label="样本外 R²OS")
    axes[1].axhline(0, color="k", ls="--", lw=1)
    axes[1].set_xlabel("真实斜率 beta")
    axes[1].set_ylabel("样本外 R² (相对历史均值)")
    axes[1].set_title("R²OS 为正不等于检验显著")
    for a in axes:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_hac_and_r2os.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=2)
    print(json.dumps(clean(res), ensure_ascii=False))


if __name__ == "__main__":
    main()
