# -*- coding: utf-8 -*-
"""领先滞后如何污染协方差矩阵：同步相关看不见的延迟共动风险.

四资产 DGP：X 为领先者，Y1/Y2 分别滞后 X 的 2 期与 5 期因子，Z 独立。
共同因子 f 为 iid 标准正态，因此 Γ_0[Y1,Y2]=0（同步相关为零），
但 Γ_3[Y1,Y2]=ρ²（两条跟随腿在 3 期后同时到账）。

五种估计：
  sync  只用 Γ_0（等价于 H=1）；
  lag2  用 Γ_0 + s=1,2 的对称交叉项；
  full  用 Γ_0 + s=1..H-1 的 Bartlett 加权交叉项；
  oracle 用解析 C_H/H（已知 DGP 的基准）；
  eq    等权。

五个实验：协方差矩阵热图、H 扫描、θ2 扫描、异步观测概率 q 扫描、
样本长度 T 扫描。图与 results.json 写到 public/images/lead-lag-correlation-asynchronous-trading/。
"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "lead-lag-correlation-asynchronous-trading")
os.makedirs(OUT, exist_ok=True)

SEED = 20261212
RHO = 0.8
TH1, TH2 = 2, 5
SX, S1, S2 = 0.5, 0.8, 0.8
T_LONG = 200000
N_PATH = 300
BLUE, RED, GREEN, ORANGE, PURPLE, GRAY = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1", "#4a5568"


def gamma_true(th2=TH2, rho=RHO):
    """解析自协方差 Γ_s[i,j]=Cov(r_t^i, r_{t+s}^j)，s=0..max(th2, |th2-th1|)+2。"""
    S = th2 + 3
    g = np.zeros((S + 1, 4, 4))
    g[0] = np.diag([1.0 + SX**2, rho**2 + S1**2, rho**2 + S2**2, 1.0])
    g[TH1][0, 1] = rho
    g[th2][0, 2] = rho
    g[abs(th2 - TH1)][1, 2] = rho**2
    return g


def c_horizon(g, H):
    """累积 H 期收益的协方差除以 H，即每期口径的风险矩阵。"""
    C = g[0].astype(float).copy()
    for s in range(1, min(H, len(g))):
        w = 1.0 - s / H
        C += w * (g[s] + g[s].T)
    return C


def gmv(C):
    """无预期收益的最小方差权重，允许做空。"""
    ones = np.ones(C.shape[0])
    try:
        inv = np.linalg.solve(C, ones)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(C) @ ones
    d = ones @ inv
    if abs(d) < 1e-12:
        return np.full(4, 0.25)
    return inv / d


def simulate(T, seed, th1=TH1, th2=TH2, rho=RHO):
    """生成 (T,4) 收益矩阵：列顺序 X, Y1, Y2, Z。"""
    rng = np.random.default_rng(seed)
    f = rng.standard_normal(T + max(th1, th2) + 1)
    u = rng.standard_normal((T + max(th1, th2) + 1, 4)) * np.array([SX, S1, S2, 1.0])
    X = f[max(th1, th2):] + u[max(th1, th2):, 0]
    Y1 = rho * f[max(th1, th2) - th1:-th1] + u[max(th1, th2):, 1]
    Y2 = rho * f[max(th1, th2) - th2:-th2] + u[max(th1, th2):, 2]
    Z = u[max(th1, th2):, 3]
    return np.column_stack([X, Y1, Y2, Z])[:T]


def gamma_hat(r, maxlag):
    """样本自协方差 Γ_s = mean_t r_t r_{t+s}^T。"""
    T = r.shape[0]
    out = np.zeros((maxlag + 1, 4, 4))
    for s in range(maxlag + 1):
        out[s] = r[:T - s].T @ r[s:] / (T - s)
    return out


def cov_estimators(r, H):
    """返回 sync / lag2 / full 三种样本估计矩阵。"""
    g = gamma_hat(r, max(H - 1, TH2))
    sync = g[0].copy()
    lag2 = g[0].copy()
    for s in (1, 2):
        lag2 += (1.0 - s / H) * (g[s] + g[s].T)
    full = c_horizon(g, H)
    return sync, lag2, full


def risk_of(C, w):
    return float(w @ C @ w)


def exp1():
    """同步矩阵把两条跟随腿当成独立资产，Bartlett 加权后延迟共动浮出水面。"""
    g = gamma_true()
    cs, cf = c_horizon(g, 1), c_horizon(g, 20)
    ws, wf = gmv(cs), gmv(cf)
    r = simulate(4000, SEED)
    es, _, ef = cov_estimators(r, 20)
    return {
        "g0_y1y2": float(g[0][1, 2]),
        "g3_y1y2": float(g[3][1, 2]),
        "sync_corr_y1y2": float(g[0][1, 2] / math.sqrt(g[0][1, 1] * g[0][2, 2])),
        "lagfull_corr_y1y2": float(cf[1, 2] / math.sqrt(cf[1, 1] * cf[2, 2])),
        "sync_weights": [round(float(x), 6) for x in ws],
        "lagfull_weights": [round(float(x), 6) for x in wf],
        "sync_predicted_var": risk_of(cs, ws),
        "lagfull_predicted_var": risk_of(cf, ws),
        "sync_oracle_var": risk_of(cf, ws),
        "lagfull_oracle_var": risk_of(cf, wf),
        "est_corr_y1y2": float(ef[1, 2] / math.sqrt(ef[1, 1] * ef[2, 2])),
        "est_corr_sync": float(es[1, 2] / math.sqrt(es[1, 1] * es[2, 2])),
    }


def exp2():
    """风险窗口 H 扫描：H 跨过 θ2−θ1 后同步口径开始系统性低估风险。"""
    g = gamma_true()
    Hs = [1, 2, 3, 4, 5, 8, 12, 20, 40, 80]
    out = {"H": Hs, "sync": [], "lag2": [], "full": [], "eq": [], "oracle": [], "understate": []}
    r = simulate(8000, SEED + 1)
    eqw = np.full(4, 0.25)
    for H in Hs:
        C = c_horizon(g, H)
        es, e2, ef = cov_estimators(r, H)
        ws, w2, wf = gmv(es), gmv(e2), gmv(ef)
        wo = gmv(C)
        vs, v2, vf, ve = risk_of(C, ws), risk_of(C, w2), risk_of(C, wf), risk_of(C, eqw)
        out["sync"].append(round(vs, 8))
        out["lag2"].append(round(v2, 8))
        out["full"].append(round(vf, 8))
        out["eq"].append(round(ve, 8))
        out["oracle"].append(round(risk_of(C, wo), 8))
        out["understate"].append(round(vs / vf - 1.0, 6) if vf > 0 else 0.0)
    return out


def exp3():
    """跟随腿间距 Δθ 扫描：Δθ 越小同步口径的风险缺口越大。"""
    out = {"dtheta": [], "true_corr": [], "sync_corr": [], "risk_ratio": [], "minvar_ratio": []}
    for th2 in (3, 4, 5, 6, 8, 10):
        g = gamma_true(th2=th2)
        C20 = c_horizon(g, 20)
        C1 = c_horizon(g, 1)
        ws = gmv(C1)
        wf = gmv(C20)
        vs, vf = risk_of(C20, ws), risk_of(C20, wf)
        out["dtheta"].append(int(th2 - TH1))
        out["true_corr"].append(round(C20[1, 2] / math.sqrt(C20[1, 1] * C20[2, 2]), 6))
        out["sync_corr"].append(round(C1[1, 2] / math.sqrt(C1[1, 1] * C1[2, 2]), 6))
        out["risk_ratio"].append(round(vs / vf, 6))
        out["minvar_ratio"].append(round(vs / risk_of(C1, ws), 6))
    return out


def exp4():
    """异步观测：资产以概率 q 才更新，previous-tick 稀释了延迟交叉协方差。"""
    out = {"q": [], "g3_est": [], "g3_ratio": [], "risk_gap": [], "sync_corr_est": []}
    T = 40000
    g = gamma_true()
    C20 = c_horizon(g, 20)
    C1 = c_horizon(g, 1)
    latent = simulate(T, SEED + 2)
    rng = np.random.default_rng(SEED + 3)
    for q in (0.1, 0.2, 0.4, 0.6, 1.0):
        obs = np.empty_like(latent)
        last = np.zeros(4)
        for t in range(T):
            upd = rng.random(4) < q
            last[upd] = latent[t, upd]
            obs[t] = last
        gh = gamma_hat(obs, 19)
        est = gh[0].copy()
        for s in range(1, 20):
            est += (1.0 - s / 20.0) * (gh[s] + gh[s].T)
        w = gmv(est)
        gap = risk_of(C20, w) / risk_of(C20, gmv(C20)) - 1.0
        out["q"].append(q)
        out["g3_est"].append(round(float(gh[3][1, 2]), 6))
        out["g3_ratio"].append(round(float(gh[3][1, 2] / g[3][1, 2]), 6))
        out["risk_gap"].append(round(float(gap), 6))
        out["sync_corr_est"].append(round(float(gh[0][1, 2] / math.sqrt(gh[0][1, 1] * gh[0][2, 2])), 6))
    return out


def exp5():
    """样本长度 T：估计 Γ_3 的噪声需要多久才不毁掉 GMV 的优势。"""
    out = {"T": [], "g3_bias": [], "g3_rmse": [], "sync_risk": [], "full_risk": [], "win_rate": []}
    g = gamma_true()
    C20 = c_horizon(g, 20)
    wins = {T: 0 for T in (200, 500, 1000, 2000, 4000)}
    for T in wins:
        errs, vs_list, vf_list = [], [], []
        for i in range(N_PATH):
            r = simulate(T, SEED + 10000 + 7919 * i)
            es, _, ef = cov_estimators(r, 20)
            ws, wf = gmv(es), gmv(ef)
            errs.append(float(gamma_hat(r, 3)[3][1, 2]) - float(g[3][1, 2]))
            v_s, v_f = risk_of(C20, ws), risk_of(C20, wf)
            vs_list.append(v_s)
            vf_list.append(v_f)
            wins[T] += int(v_f < v_s)
        out["T"].append(T)
        out["g3_bias"].append(round(float(np.mean(errs)), 6))
        out["g3_rmse"].append(round(float(np.sqrt(np.mean(np.square(errs)))), 6))
        out["sync_risk"].append(round(float(np.mean(vs_list)), 8))
        out["full_risk"].append(round(float(np.mean(vf_list)), 8))
        out["win_rate"].append(round(wins[T] / N_PATH, 6))
    return out


def fig1(res):
    g = gamma_true()
    cs, cf = c_horizon(g, 1), c_horizon(g, 20)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
    labels = ["X", "Y1", "Y2", "Z"]
    for a, M, ttl in zip(ax, (cs, cf), ("同步口径 Γ0：Y1-Y2 相关为 0", "H=20 每期口径：Y1-Y2 相关 0.42")):
        im = a.imshow(M, cmap="RdBu_r", vmin=-1.1, vmax=1.1)
        a.set_xticks(range(4)); a.set_xticklabels(labels)
        a.set_yticks(range(4)); a.set_yticklabels(labels)
        for i in range(4):
            for j in range(4):
                a.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9)
        a.set_title(ttl, fontsize=10)
        fig.colorbar(im, ax=a, shrink=0.8)
    fig.suptitle("同一组资产，两个口径：延迟共动只在 H 期风险里出现", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    p = os.path.join(OUT, "fig1_cov_matrices.png")
    fig.savefig(p); plt.close(fig); return p


def fig2(res):
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    Hs = res["H"]
    for k, col in (("sync", RED), ("lag2", ORANGE), ("full", GREEN), ("eq", GRAY), ("oracle", PURPLE)):
        ax.plot(Hs, [100 * v for v in res[k]], marker="o", ms=4, label=k, color=col, lw=1.8)
    ax.set_xscale("log"); ax.set_xticks(Hs); ax.set_xticklabels([str(h) for h in Hs], fontsize=8)
    ax.set_xlabel("持有窗口 H（期，对数轴）")
    ax.set_ylabel("真实每期方差 ×100")
    ax.set_title("同步 GMV 的风险缺口在 H>Δθ 后才显现", fontsize=11)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "fig2_horizon_sweep.png")
    fig.savefig(p); plt.close(fig); return p


def fig3(res):
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    x = res["dtheta"]
    ax.plot(x, res["true_corr"], marker="o", color=GREEN, label="H=20 真实每期相关")
    ax.plot(x, res["sync_corr"], marker="s", color=RED, label="同步口径相关")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xlabel("两条跟随腿的滞后间距 Δθ")
    ax.set_ylabel("Y1-Y2 相关系数")
    ax.set_title("同步相关对滞后间距完全失明", fontsize=11)
    ax.legend(fontsize=8.5); ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "fig3_lag_gap.png")
    fig.savefig(p); plt.close(fig); return p


def fig4(res):
    fig, ax1 = plt.subplots(figsize=(7.4, 4.3))
    x = res["q"]
    ax1.plot(x, res["g3_ratio"], marker="o", color=BLUE, label="Γ3 估计/真值")
    ax1.set_xlabel("资产每期更新概率 q")
    ax1.set_ylabel("Γ3 估计比例", color=BLUE)
    ax1.tick_params(axis="y", labelcolor=BLUE)
    ax2 = ax1.twinx()
    ax2.plot(x, res["risk_gap"], marker="s", color=RED, label="H=20 风险超出 oracle")
    ax2.set_ylabel("风险超出比例", color=RED)
    ax2.tick_params(axis="y", labelcolor=RED)
    ax1.set_title("异步观测把延迟交叉协方差按 q² 量级稀释", fontsize=11)
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "fig4_asynchrony.png")
    fig.savefig(p); plt.close(fig); return p


def fig5(res):
    fig, ax1 = plt.subplots(figsize=(7.4, 4.3))
    x = res["T"]
    ax1.plot(x, res["g3_rmse"], marker="o", color=BLUE, label="Γ3 估计 RMSE")
    ax1.set_xscale("log"); ax1.set_xticks(x); ax1.set_xticklabels([str(t) for t in x], fontsize=8)
    ax1.set_xlabel("样本长度 T（对数轴）")
    ax1.set_ylabel("Γ3 估计 RMSE", color=BLUE)
    ax1.tick_params(axis="y", labelcolor=BLUE)
    ax2 = ax1.twinx()
    ax2.plot(x, res["win_rate"], marker="s", color=GREEN, label="full 跑赢 sync 的比例")
    ax2.set_ylabel("跑赢比例", color=GREEN)
    ax2.tick_params(axis="y", labelcolor=GREEN)
    ax1.set_title("样本长度决定延迟协方差能否被可靠估计", fontsize=11)
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "fig5_sample_length.png")
    fig.savefig(p); plt.close(fig); return p


def main():
    res = {}
    for e in (exp1(), exp2(), exp3(), exp4(), exp5()):
        res.update(e)
    figs = [fig1(res), fig2(res), fig3(res), fig4(res), fig5(res)]
    print("figs:", *figs, sep="\n  ")
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
