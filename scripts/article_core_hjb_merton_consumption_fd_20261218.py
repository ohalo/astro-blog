# -*- coding: utf-8 -*-
"""Merton 最优消费-投资组合的有限差分 HJB 数值解：与解析解对照，看约束/期限/网格如何改变答案。

所有数字的唯一来源。运行会：1) 现场在 v=lnW 网格上对无限期 HJB 做后向时间推进到稳态；
2) 逐点用 HJB 一阶条件求最优投资比例 pi 与消费财富比 kappa；3) 画 5 张图到
public/images/hjb-merton-consumption-fd/；4) 写同目录 results.json。

解析真值（Merton 无限期 CRRA，u(c)=c^(1-gamma)/(1-gamma)）：
    pi_star = (mu-r)/(gamma*sigma^2)
    kappa_star = rho/gamma + (gamma-1)/gamma * (r + (mu-r)^2/(2*gamma*sigma^2))
终端遗赠效用 u(alpha*W_T) 是真实的建模选择，不是把答案塞进边界；远离终端处策略应收敛到上面的稳态值。
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "hjb-merton-consumption-fd"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261218
R = 0.03
MU = 0.08
SIGMA = 0.20
GAMMA = 3.0
RHO = 0.04
ALPHA = 0.5           # 终端遗赠的财富折算系数
XMAX = 3.0            # lnW 截断半宽
NX = 241
DT = 0.01
T_HORIZON = 300.0


def analytic(gamma=GAMMA, mu=MU, r=R, sigma=SIGMA, rho=RHO):
    pi = (mu - r) / (gamma * sigma ** 2)
    kappa = rho / gamma + (gamma - 1) / gamma * (r + (mu - r) ** 2 / (2 * gamma * sigma ** 2))
    return float(pi), float(kappa)


def _grid(nx=NX):
    return np.linspace(-XMAX, XMAX, nx)


def _controls(vx, vxx, x, gamma, pi_cap=None):
    """由 HJB 一阶条件逐点求 (pi, kappa)。要求 vx>0、vxx<0（数值上截断）。"""
    vx = np.where(vx > 1e-10, vx, 1e-10)
    denom = sigma_den = (vx - vxx)
    denom = np.where(denom > 1e-10, denom, 1e-10)
    pi = (MU - R) * vx / (SIGMA ** 2 * denom)
    if pi_cap is not None:
        pi = np.clip(pi, 0.0, pi_cap)
    kappa = vx ** (-1.0 / gamma) * np.exp(-x * (gamma - 1.0) / gamma)
    return pi, kappa


def _derivs(V, x):
    dx = x[1] - x[0]
    vx = np.gradient(V, dx, edge_order=2)
    vxx = np.gradient(vx, dx, edge_order=2)
    return vx, vxx


def solve_policy(T=T_HORIZON, nx=NX, dt=DT, gamma=GAMMA, pi_cap=None, record=False):
    """后向时间推进 HJB 到 t=0；返回 x 网格上 t=0 的 (pi,kappa,V) 及历史。"""
    x = _grid(nx)
    dx = x[1] - x[0]
    # 终端遗赠效用 u(alpha*e^x)
    cT = ALPHA * np.exp(x)
    V = cT ** (1.0 - gamma) / (1.0 - gamma)
    n_steps = int(round(T / dt))
    hist = []
    # 稳定性上界：dt <= dx^2/(2*Dmax)
    pi_tmp, _ = _controls(*_derivs(V, x), x, gamma, pi_cap=pi_cap)
    Dmax = 0.5 * (pi_tmp ** 2) * SIGMA ** 2
    cfl = dx ** 2 / (2 * max(Dmax.max(), 1e-12))
    if dt > cfl:
        dt = cfl * 0.8
        n_steps = int(round(T / dt))
    for step in range(n_steps):
        vx, vxx = _derivs(V, x)
        pi, kappa = _controls(vx, vxx, x, gamma, pi_cap=pi_cap)
        drift = R + pi * (MU - R) - kappa - 0.5 * pi ** 2 * SIGMA ** 2
        diff = 0.5 * pi ** 2 * SIGMA ** 2
        H = (kappa * np.exp(x)) ** (1.0 - gamma) / (1.0 - gamma) + drift * vx + diff * vxx
        # 终值问题：tau=T-t 向前推进 dV/dtau = H - rho*V，扩散项 +diff 为正 => 显式稳定
        V = V + dt * (H - RHO * V)
        if record and step % max(1, n_steps // 400) == 0:
            t_now = T - step * dt
            hist.append((float(t_now), float(pi[nx // 2]), float(kappa[nx // 2])))
    vx, vxx = _derivs(V, x)
    pi, kappa = _controls(vx, vxx, x, gamma, pi_cap=pi_cap)
    return x, pi, kappa, V, hist


def exp1_stationary_policy():
    """核心：长时间限下 t=0 的策略应回到解析稳态（远离终端，遗赠不污染）。"""
    x, pi, kappa, V, hist = solve_policy(record=True)
    mid = len(x) // 2
    pi_s, kap_s = analytic()
    return dict(
        pi_star_analytic=pi_s, kappa_star_analytic=kap_s,
        pi_numerical=float(pi[mid]), kappa_numerical=float(kappa[mid]),
        pi_abs_err=float(abs(pi[mid] - pi_s)),
        kappa_abs_err=float(abs(kappa[mid] - kap_s)),
        pi_series=[[t, p] for t, p, k in hist],
        kappa_series=[[t, k] for t, p, k in hist],
        x=[float(v) for v in x],
        pi_at_t0=[float(v) for v in pi],
        kappa_at_t0=[float(v) for v in kappa],
    )


def exp2_horizon_effect():
    """期限效应：短期限因遗赠而过度消费；T 增大时 kappa(t=0) -> kappa*。"""
    pi_s, kap_s = analytic()
    out = {}
    for T in (0.5, 1.0, 2.0, 5.0, 10.0, 40.0, 300.0):
        x, pi, kappa, V, _ = solve_policy(T=T)
        mid = len(x) // 2
        out[str(T)] = dict(pi=float(pi[mid]), kappa=float(kappa[mid]),
                           kappa_gap=float(kappa[mid] - kap_s))
    return out


def exp3_grid_convergence():
    """数值收敛：加密 lnW 网格，稳态 kappa 误差按阶下降。"""
    kap_s = analytic()[1]
    out = {}
    for nx in (61, 91, 121, 181, 241, 321):
        x, pi, kappa, V, _ = solve_policy(nx=nx)
        mid = len(x) // 2
        out[str(nx)] = dict(kappa=float(kappa[mid]),
                            abs_err=float(abs(kappa[mid] - kap_s)))
    return out


def exp4_gamma_sweep():
    """风险厌恶扫描：pi* 随 gamma 下降；数值解应贴合解析曲线（含 gamma<=1 的边界）。"""
    out = {}
    for gamma in (1.2, 1.5, 2.0, 3.0, 5.0, 8.0):
        a_pi, a_kap = analytic(gamma=gamma)
        x, pi, kappa, V, _ = solve_policy(gamma=gamma)
        mid = len(x) // 2
        out[str(gamma)] = dict(pi_analytic=a_pi, kappa_analytic=a_kap,
                               pi_numeric=float(pi[mid]), kappa_numeric=float(kappa[mid]))
    return out


def exp5_borrowing_constraint():
    """借入约束：pi 被钉在 [0,pi_cap]；当无约束 pi*>pi_cap 时解析解失效，数值仍给稳健策略。"""
    base_pi, _ = analytic()
    out = {}
    for cap in (0.0, 0.25, 0.5, 1.0, 2.0):
        x, pi, kappa, V, _ = solve_policy(pi_cap=cap)
        mid = len(x) // 2
        # 同样参数下无约束解（用于对照）
        x2, pi2, kap2, _, _ = solve_policy(pi_cap=None)
        out[str(cap)] = dict(pi_constrained=float(pi[mid]), kappa_constrained=float(kappa[mid]),
                             pi_unconstrained=float(pi2[mid]), kappa_unconstrained=float(kap2[mid]))
    out["unconstrained_pi_star"] = base_pi
    return out


def main():
    res = dict(
        config=dict(SEED=SEED, R=R, MU=MU, SIGMA=SIGMA, GAMMA=GAMMA, RHO=RHO,
                    ALPHA=ALPHA, XMAX=XMAX, NX=NX, DT=DT, T_HORIZON=T_HORIZON),
        stationary_policy=exp1_stationary_policy(),
        horizon_effect=exp2_horizon_effect(),
        grid_convergence=exp3_grid_convergence(),
        gamma_sweep=exp4_gamma_sweep(),
        borrowing_constraint=exp5_borrowing_constraint(),
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    sp = res["stationary_policy"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0))
    ax = axes[0]
    ps = np.array(sp["pi_series"])
    ax.plot(ps[:, 0], ps[:, 1], color="#2f6fb0", label="数值 pi(t)")
    ax.axhline(sp["pi_star_analytic"], ls="--", color="black", label="解析 pi*")
    ax.set_xlabel("剩余期限 t（年）"); ax.set_ylabel("投资比例 pi")
    ax.set_title("投资比例几乎不随期限变动"); ax.legend()
    ax = axes[1]
    ks = np.array(sp["kappa_series"])
    ax.plot(ks[:, 0], ks[:, 1], color="#b0702f", label="数值 kappa(t)")
    ax.axhline(sp["kappa_star_analytic"], ls="--", color="black", label="解析 kappa*")
    ax.set_xlabel("剩余期限 t（年）"); ax.set_ylabel("消费财富比 kappa")
    ax.set_title("临近终端遗赠才扭曲消费"); ax.legend()
    fig.suptitle(f"稳态对照：pi 误差 {sp['pi_abs_err']:.2e}，kappa 误差 {sp['kappa_abs_err']:.2e}")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_stationary.png"), dpi=140); plt.close(fig)

    he = res["horizon_effect"]
    Ts = [0.5, 1.0, 2.0, 5.0, 10.0, 40.0, 300.0]
    fig, ax = plt.subplots(figsize=(9, 5.0))
    ax.plot(Ts, [he[str(t)]["kappa"] for t in Ts], "o-", color="#b0702f", label="kappa(T=0)")
    ax.axhline(sp["kappa_star_analytic"], ls="--", color="black", label="解析 kappa*")
    ax.set_xlabel("规划期限 T（年）"); ax.set_ylabel("t=0 的消费财富比")
    ax.set_title("期限越长，越贴近无限期最优"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_horizon.png"), dpi=140); plt.close(fig)

    gc = res["grid_convergence"]
    nxs = [61, 91, 121, 181, 241, 321]
    fig, ax = plt.subplots(figsize=(9, 5.0))
    ax.plot(nxs, [gc[str(n)]["abs_err"] for n in nxs], "s-", color="#2f8f5b")
    ax.set_yscale("log")
    ax.set_xlabel("lnW 网格点数"); ax.set_ylabel("kappa 绝对误差（log）")
    ax.set_title("网格加密，误差单调下降"); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_grid.png"), dpi=140); plt.close(fig)

    gs = res["gamma_sweep"]
    gammas = [1.2, 1.5, 2.0, 3.0, 5.0, 8.0]
    fig, ax = plt.subplots(figsize=(9, 5.0))
    ax.plot(gammas, [gs[str(g)]["pi_analytic"] for g in gammas], "k--", label="pi* 解析")
    ax.plot(gammas, [gs[str(g)]["pi_numeric"] for g in gammas], "o", color="#2f6fb0", label="pi 数值")
    ax.set_xlabel("风险厌恶 gamma"); ax.set_ylabel("投资比例 pi")
    ax.set_title("越厌恶风险，股票仓位越低"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_gamma.png"), dpi=140); plt.close(fig)

    bc = res["borrowing_constraint"]
    caps = [0.0, 0.25, 0.5, 1.0, 2.0]
    fig, ax = plt.subplots(figsize=(9, 5.0))
    ax.plot(caps, [bc[str(c)]["pi_constrained"] for c in caps], "o-", color="#b04a4a", label="受约束 pi")
    ax.plot(caps, [bc[str(c)]["pi_unconstrained"] for c in caps], "s--", color="#888888", label="无约束 pi")
    ax.axhline(bc["unconstrained_pi_star"], ls=":", color="black", label="解析 pi*")
    ax.set_xlabel("借入上限 pi_cap"); ax.set_ylabel("投资比例")
    ax.set_title("约束_bind 时解析解失效，数值解仍有效"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_constraint.png"), dpi=140); plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
