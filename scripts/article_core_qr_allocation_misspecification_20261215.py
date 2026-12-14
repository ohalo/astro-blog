# -*- coding: utf-8 -*-
"""分位数回归做资产配置：设定错一格结论就偏的受控实验。

本文所有数字的唯一来源。固定种子现场生成数据，不读任何外部文件。
与本站 QR 配置的样本量门槛 / 共同随机数 / 成本 / 厚尾四篇互补：
那四篇都固定「线性分位数模型 Q_τ(r)=a+b·f」是对的，只换估计口径；
本篇把真正的下尾腿做成非线性 γ·f²，问一个更靠前的问题——
分位数函数的形式设错（漏掉平方项），再叠加 tau 选错，结论会不会整个翻过来。

核心设计（真值已知）：
  * 8 资产，γ_i 从 0 到 −1.4 递增危险度；平时 alpha=0.15−γ_i，
    恰好让 E[r]=alpha+γ_i·E[f²] 对所有资产相同（均值上完全无法区分危险资产）；
  * 真实下尾风险 q_i=alpha_i+γ_i·F_REF²（F_REF=−2 的极端负因子场景）；
  * OLS 均值信号与真值排序 rho=−1.0（危险资产平时收益最高，被当成做多首选）；
  * 线性 QR 在 tau≤0.10 看得见下尾，但 tau=0.5 排序翻成负相关；
    二次 QR（含 f²）在所有 tau 都稳——这就是「函数形式设对，tau 就不再是要害」。

运行后在 public/images/quantile-regression-portfolio-allocation-misspecification/
写 5 张图与 results.json，并在标准输出打印同一份 JSON。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "quantile-regression-portfolio-allocation-misspecification")
os.makedirs(OUT, exist_ok=True)

N = 8
W = 120
T_TEST = 240
REPS = 60
SEED = 20261215
TAUS = [0.05, 0.10, 0.25, 0.50, 0.90]
GAMMAS = np.array([0.0, -0.2, -0.4, -0.6, -0.8, -1.0, -1.2, -1.4])
BASE_ALPHA = 0.15
F_REF = -2.0
BETA_F = 0.6
UNIT = 0.01
NOISE = 0.8
REBAL = 20
COST_BP = 5.0
ALPHA = BASE_ALPHA - GAMMAS          # 均值抵消：alpha+gamma*E[f²]=BASE_ALPHA 常数
DANGER = [6, 7]                      # 最危险的两个资产


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def _returns(seed, n, heavy=False, gammas=None):
    gm = GAMMAS if gammas is None else gammas
    al = BASE_ALPHA - gm
    rng = np.random.default_rng(seed)
    f = rng.standard_normal(n)
    if heavy:
        f = rng.standard_t(3.0, size=n) / np.sqrt(3.0)
    noise = rng.standard_normal((n, N)) * NOISE
    leg = gm[None, :] * (f ** 2)[:, None]
    r = (al[None, :] + BETA_F * f[:, None]) * UNIT + leg * UNIT + noise * UNIT
    return f, r


def _design(f, model):
    if model == "linear":
        return np.column_stack((np.ones(len(f)), f))
    if model == "quad":
        return np.column_stack((np.ones(len(f)), f, f ** 2))
    if model == "ols":
        return np.column_stack((np.ones(len(f)), f))
    raise ValueError(model)


def _irls_batch(X, Y, tau, iters=50):
    beta = np.linalg.lstsq(X, Y, rcond=None)[0].T
    p = X.shape[1]
    for _ in range(iters):
        r = Y.T - beta @ X.T
        w = np.where(r >= 0, tau, 1.0 - tau) / np.maximum(np.abs(r), 1e-10)
        A = np.einsum("kn,ni,nj->kij", w, X, X)
        b = np.einsum("kn,ni,nk->ki", w, X, Y)
        beta_new = np.linalg.solve(A + 1e-10 * np.eye(p), b[..., None])[..., 0]
        if np.max(np.abs(beta_new - beta)) < 1e-9:
            beta = beta_new
            break
        beta = beta_new
    return beta


def _true_signal(gammas=None):
    """真值：F_REF 极端负因子场景下的收益（收益单位）。"""
    gm = GAMMAS if gammas is None else gammas
    return ((BASE_ALPHA - gm) + gm * F_REF ** 2) * UNIT


def _signal(f, r, model, tau):
    X = _design(f, model)
    if model == "ols":
        # OLS 均值信号 = 截距 alpha_i（对因子中性，与 F_REF 无关）
        beta = np.linalg.lstsq(X, r, rcond=None)[0].T
        return beta[:, 0]
    beta = _irls_batch(X, r, tau)
    x_ref = _design(np.array([F_REF]), model)[0]
    return x_ref @ beta.T


def _weights(sig):
    s = sig - sig.mean()
    return s / (np.abs(s).sum() + 1e-12)


def _one_path(seed, tau, heavy=False, gammas=None):
    f, r = _returns(seed, W + T_TEST, heavy, gammas)
    true_sig = _true_signal(gammas)
    out = {}
    for model in ("linear", "quad", "ols"):
        w = np.zeros(N)
        pnl = np.zeros(T_TEST)
        sigs = []
        for t in range(0, T_TEST, REBAL):
            hist_f, hist_r = f[t:t + W], r[t:t + W]
            sig = _signal(hist_f, hist_r, model, tau)
            sigs.append(sig)
            w_new = _weights(sig)
            turn = float(np.abs(w_new - w).sum())
            w = w_new
            end = min(t + REBAL, T_TEST)
            pnl[t:end] = r[W + t:W + end] @ w
            pnl[t] -= turn * COST_BP * 1e-4
        rho = float(stats.spearmanr(np.mean(sigs, axis=0), true_sig).statistic)
        if np.isnan(rho):
            rho = 0.0
        sd = pnl.std(ddof=1)
        sharpe = float(pnl.mean() / sd * np.sqrt(252.0)) if sd > 0 else 0.0
        crash = f[W:W + T_TEST] < -1.2
        crash_pnl = float(pnl[crash].mean()) if crash.sum() > 0 else 0.0
        out[model] = {
            "rho": rho, "sharpe": sharpe, "crash_pnl": crash_pnl,
            "danger_w": float(np.mean(_weights(np.mean(sigs, axis=0))[DANGER])),
        }
    return out


def _agg(paths):
    out = {}
    for m in ("linear", "quad", "ols"):
        out[m] = {
            "rho": float(np.median([p[m]["rho"] for p in paths])),
            "sharpe": float(np.median([p[m]["sharpe"] for p in paths])),
            "crash_pnl": float(np.median([p[m]["crash_pnl"] for p in paths])),
            "danger_w": float(np.median([p[m]["danger_w"] for p in paths])),
        }
    return out


def _paths(base, *args, **kwargs):
    return [_one_path(base + i * 19, *args, **kwargs) for i in range(REPS)]


def _scaled_gammas(gmax):
    """按最大危险度缩放 gamma 向量（保持 0→gmax 的梯度）。"""
    return GAMMAS * (gmax / GAMMAS[-1]) if gmax != 0 else np.zeros(N)


def main():
    # exp1：tau 扫描（核心）——线性 vs 二次设定的排序相关与夏普
    e1 = []
    for tau in TAUS:
        pp = _paths(SEED + 100_000, tau)
        e1.append(dict(tau=tau, **_agg(pp)))

    # exp2：单次大样本信号诊断（无回测噪声，直接看排序 rho 与危险资产权重）
    e2 = []
    fbig, rbig = _returns(SEED + 200_000, 2000)
    true_sig = _true_signal()
    for tau in TAUS:
        rec = {"tau": tau}
        for m in ("linear", "quad", "ols"):
            sig = _signal(fbig[:W], rbig[:W], m, tau)
            rec[m] = {
                "rho": float(stats.spearmanr(sig, true_sig).statistic),
                "danger_w": float(_weights(sig)[DANGER].sum()),
                "sig_danger": [float(x) / UNIT for x in sig[DANGER]],
            }
        e2.append(rec)

    # exp3：OLS 基准（与 tau 无关，单列）——均值上危险资产被当最强
    fbig2, rbig2 = _returns(SEED + 200_000, 2000)
    ols_sig = _signal(fbig2[:W], rbig2[:W], "ols", 0.5)
    e3 = {
        "ols_rho": float(stats.spearmanr(ols_sig, true_sig).statistic),
        "ols_danger_w": float(_weights(ols_sig)[DANGER].sum()),
        "alpha": [float(x) for x in (BASE_ALPHA - GAMMAS)],
        "gamma": [float(x) for x in GAMMAS],
        "true_sig": [float(x) / UNIT for x in true_sig],
        "ols_sig": [float(x) / UNIT for x in ols_sig],
    }

    # exp4：危险度扫描（tau=0.10，二次 vs 线性）
    e4 = []
    for g in [0.0, -0.2, -0.4, -0.6, -0.8, -1.0]:
        gm = _scaled_gammas(g)
        pp = _paths(SEED + 300_000, 0.10, gammas=gm)
        agg = _agg(pp)
        e4.append(dict(gamma_max=g, **agg))

    # exp5：厚尾因子稳健性（tau=0.10）
    p5n = _paths(SEED + 400_000, 0.10, False)
    p5h = _paths(SEED + 400_000, 0.10, True)
    e5 = [dict(heavy=False, **_agg(p5n)), dict(heavy=True, **_agg(p5h))]

    labels = ["线性 QR", "二次 QR", "OLS 均值"]

    # 图1：核心——tau 扫描下两设定的排序相关（线性翻转，二次稳）
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    ax.plot(TAUS, [r["linear"]["rho"] for r in e1], marker="o", color="#c0392b", label="线性设定（漏 f²）")
    ax.plot(TAUS, [r["quad"]["rho"] for r in e1], marker="s", color="#2e8b57", label="二次设定（含 f²）")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("分位数 tau")
    ax.set_ylabel("与真下尾风险的 Spearman ρ")
    ax.set_title("函数形式设对，tau 怎么选都稳")
    ax.set_ylim(-1.1, 1.1)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save(fig, "fig1_tau_rho.png")

    # 图2：tau 扫描下极端负因子日收益（设定偏误的真实经济代价）
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    for m, lab, c in (("linear", "线性设定", "#c0392b"), ("quad", "二次设定", "#2e8b57"), ("ols", "OLS 均值", "#95a5a6")):
        ax.plot(TAUS, [r[m]["crash_pnl"] for r in e1], marker="o", label=lab, color=c)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("分位数 tau")
    ax.set_ylabel("极端负因子日平均收益")
    ax.set_title("tau 挪到中位数，线性设定从躲险变踩雷")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save(fig, "fig2_tau_sharpe.png")

    # 图3：OLS 均值陷阱——alpha 与真下尾风险的反向排序
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    x = np.arange(N)
    ax.plot(x, e3["alpha"], marker="o", color="#c0392b", label="平时 alpha（OLS 看得见的）")
    ax.plot(x, e3["true_sig"], marker="s", color="#2e8b57", label="真下尾收益（F_REF=−2）")
    ax.set_xlabel("资产（按危险度递增）")
    ax.set_ylabel("收益（收益单位去掉 %）")
    ax.set_title("均值上越诱人的资产，下尾越危险")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save(fig, "fig3_ols_trap.png")

    # 图4：大样本诊断——tau 扫描下危险资产权重
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    for m, lab, c in (("linear", "线性设定", "#c0392b"), ("quad", "二次设定", "#2e8b57"), ("ols", "OLS 均值", "#95a5a6")):
        ax.plot(TAUS, [r[m]["danger_w"] for r in e2], marker="o", label=lab, color=c)
    ax.axhline(sum(1 / N for _ in DANGER), color="k", ls="--", lw=1, label="等权基准 2/8")
    ax.set_xlabel("分位数 tau")
    ax.set_ylabel("两个最危险资产的合计权重")
    ax.set_title("错设定 + 错 tau → 把危险资产当核心持仓")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save(fig, "fig4_danger_weight.png")

    # 图5：危险度扫描 + 厚尾稳健
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    gm = [r["gamma_max"] for r in e4]
    axs[0].plot(gm, [r["linear"]["rho"] for r in e4], marker="o", color="#c0392b", label="线性")
    axs[0].plot(gm, [r["quad"]["rho"] for r in e4], marker="s", color="#2e8b57", label="二次")
    axs[0].axhline(0, color="k", lw=0.8)
    axs[0].set_title("危险度越强，设定差异越显形")
    axs[0].set_xlabel("最大危险度 γ")
    axs[0].grid(alpha=0.25)
    axs[0].legend(fontsize=8)
    names = ["正态 f", "t(3) 厚尾 f"]
    axs[1].bar(names, [e5[0]["quad"]["crash_pnl"], e5[1]["quad"]["crash_pnl"]], color="#2e8b57", label="二次设定")
    axs[1].bar(names, [e5[0]["linear"]["crash_pnl"], e5[1]["linear"]["crash_pnl"]], color="#c0392b", alpha=0.6, label="线性设定")
    axs[1].bar(names, [e5[0]["ols"]["crash_pnl"], e5[1]["ols"]["crash_pnl"]], color="#95a5a6", alpha=0.6, label="OLS 均值")
    axs[1].axhline(0, color="k", lw=1)
    axs[1].set_title("厚尾因子下极端日收益对比")
    axs[1].grid(alpha=0.25, axis="y")
    axs[1].legend(fontsize=7.5)
    _save(fig, "fig5_robustness.png")

    result = {
        "设计": {
            "N": N, "W": W, "T_test": T_TEST, "REPS": REPS, "tau": TAUS,
            "gammas": [float(x) for x in GAMMAS], "f_ref": F_REF, "beta_f": BETA_F,
            "unit": UNIT, "noise": NOISE, "rebal": REBAL, "cost_bp": COST_BP,
            "base_alpha": BASE_ALPHA, "danger": DANGER, "seed": SEED,
        },
        "exp1_tau_scan": e1,
        "exp2_signal_diag": e2,
        "exp3_ols_baseline": e3,
        "exp4_danger_scan": e4,
        "exp5_heavy": e5,
    }
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
