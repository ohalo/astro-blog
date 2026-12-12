# -*- coding: utf-8 -*-
"""波动率管理组合的杠杆漂移账本：α–波动相关 × 缩放指数 × 估计窗口 × 标定 × 成本.

自包含：numpy / matplotlib 即可运行。所有数字来自固定种子 20261212 的真实计算
（每个实验 M=2000 条共同随机数路径；同一 κ 世界的三个实验共用同一条路径池）。

DGP（月度，每段 N=480 个月；前 WARM=240 个月只用于估计器预热与标定）：
    h_t = 0.90 * h_{t-1} + N(0, 0.45^2),  sig_t = 0.045 * exp(h_t)     —— 随机波动率
    r_t = mu_t + sig_t * z_t,             z_t ~ N(0,1)
    mu_t = MU0 * (1 + kappa * (sig_t / S0 - 1)),  MU0 = 0.004, S0 = 0.045
  kappa=0  : α 与自身方差无关（Moreira–Muir 前提成立）；
  kappa=+1 : 高波动期 α 线性放大（前提违反，α∝σ）；
  kappa=-1 : 高波动期 α 衰减到 0（sig = 2*S0 处 α 恰好归零）。
缩放规则（对估计量 Vhat 与真值 V=sig^2 都适用；b = 缩放指数）：
    w_t = c / Vhat_t^(b/2)   b=2 即 VM（除方差），b=1 即 VT（除波动率），1.5/2.5 为中间档
标定 c（只用预热后的 240 个月）：
    "h" 锚定标定 = 1/mean(1/Vhat^(b/2))，使统计窗平均杠杆恰为 1；
    "m" MP 均值标定 = mean(Vhat^(b/2))（c/mean 版本，锚定上移）。
杠杆上限 cap：nocap 不截断；cap2.5=[0.3,2.5]；cap1.5=[0.3,1.5]。
方法名 = "<b>-<est>-<cal>-<cap>"，例如 "2-W240-h-nocap" = b2、TV(240)、锚定、不截断。
成本 = 单边 bp × |Δw|（对仓位变动计），逐期从收益里扣。

5 张图与 results.json 写到 OUT（public/images/volatility-managed-leverage-drift/）。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "volatility-managed-leverage-drift")
os.makedirs(OUT, exist_ok=True)

SEED = 20261212
MU0 = 0.004
S0 = 0.045
N = 480
WARM = 240
ANN = 12.0

BLUE, RED, GREEN, ORANGE, PURPLE, GRAY = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1", "#4a5568"


# ---------------------------------------------------------------- 数据生成
def gen_world(M, kappa, seed0=SEED):
    """M 条共同随机数路径：返回 (M,N) 的 sig 与 r 面板。h 流与 z 流由同一 rng 顺序生成。"""
    sig = np.empty((M, N))
    r = np.empty((M, N))
    for i in range(M):
        rng = np.random.default_rng(seed0 + 7919 * i)
        e = rng.normal(0.0, 0.45, N)
        h = np.empty(N)
        h[0] = e[0]
        for t in range(1, N):
            h[t] = 0.90 * h[t - 1] + e[t]
        s = S0 * np.exp(h)
        z = rng.normal(0.0, 1.0, N)
        mu = MU0 * (1.0 + kappa * (s / S0 - 1.0))
        sig[i] = s
        r[i] = mu + s * z
    return sig, r


# ---------------------------------------------------------------- 方差估计器
def roll_mean(x, w):
    """滚动窗口均值（左侧窗口含当前列；左端不足用可用长度）。输入 (M,n) 输出同形。"""
    m = max(1, w)
    c = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x, axis=1)], axis=1)
    idx = np.arange(1, x.shape[1] + 1)
    st = np.maximum(0, idx - m)
    rows = np.arange(x.shape[0])[:, None]
    tot = c[rows, idx[None, :]] - c[rows, st[None, :]]
    win = (idx - st)[None, :].astype(float)
    return tot / win


def gm(R, w=240, floor=1e-7):
    """GMM-AR(1)：对 (x_t, x_{t-1}) 做 W 点滚动 OLS，一步预测 xhat_t = a + b*(x_{t-1} - a)。

    b<=0、预测非正或 x_{t-1} 非正时回退 TV(240)——方差恒正，负斜率无定义。
    """
    x = R ** 2
    fb = roll_mean(x, 240)
    y = np.concatenate([x[:, :1], x[:, :-1]], axis=1)          # y_t = x_{t-1}（t=0 无前值，取 x_0 自身）
    my = roll_mean(y, w)
    mx = roll_mean(x, w)
    my2 = roll_mean(y * y, w)
    mxy = roll_mean(y * x, w)
    vy = np.maximum(my2 - my ** 2, 1e-18)
    b = (mxy - my * mx) / vy
    a = mx - b * my
    pred = a + b * (y - a)
    bad = (b <= 0.0) | (pred <= floor) | (y <= floor)
    return np.where(bad, fb, pred)


def estimator(r, est):
    """按名字取方差估计量 Vhat (M,N)。"W24"/"24"=TV(24)；"GM240"=GMM-AR(1)。"""
    if est.startswith("W"):
        return roll_mean(r ** 2, int(est[1:]))
    if est.isdigit():
        return roll_mean(r ** 2, int(est))
    if est == "GM240":
        return gm(r, 240)
    raise ValueError(est)


# ---------------------------------------------------------------- 杠杆构造
def lever(sig, r, kind):
    """"RAW" -> 恒 1；"<b>-<est>-<cal>-<cap>" -> w_t = c / Vhat_t^(b/2)，标定后截断。"""
    if kind == "RAW":
        return np.ones((sig.shape[0], N))
    bstr, est, cal, cap = kind.split("-")
    b = float(bstr)
    Vh = sig ** 2 if est == "true" else estimator(r, est)
    den = Vh ** (b / 2.0)
    den_w = den[:, WARM:]                                   # 标定只用统计窗（240 个月）
    if cal == "h":
        c = 1.0 / (1.0 / den_w).mean(axis=1, keepdims=True)
    elif cal == "m":
        c = den_w.mean(axis=1, keepdims=True)
    else:
        raise ValueError(kind)
    w = np.empty((sig.shape[0], N))
    w[:, WARM:] = c / den_w
    w[:, :WARM] = w[:, WARM:WARM + 1]                       # 预热期只为防 diff 越界，不进统计
    if cap == "cap2.5":
        w = np.clip(w, 0.3, 2.5)
    elif cap == "cap1.5":
        w = np.clip(w, 0.3, 1.5)
    return w


# ---------------------------------------------------------------- 统计
def stats(r, w, cost):
    """统计窗 t = WARM+1..N-1：r_t 用杠杆 w_{t-1}（因果），成本 = cost×|w_{t-1}-w_{t-2}|。"""
    r_ = r[:, WARM + 1:]
    wp = w[:, WARM:-1]
    wp2 = w[:, WARM - 1:-2]
    dw = np.abs(wp - wp2)
    rn = r_ * wp - cost * dw
    srn = rn.mean(axis=1) / rn.std(axis=1, ddof=0) * np.sqrt(ANN)
    eq = np.cumprod(1.0 + rn, axis=1)
    dd = (eq / np.maximum.accumulate(eq, axis=1) - 1.0).min(axis=1)
    to = dw.sum(axis=1) / ((N - WARM - 1) / ANN)            # 年化换手
    return {
        "sr": float(np.nanmean(srn)),
        "sr_sd": float(np.nanstd(srn, ddof=1)),
        "mdd": float(np.nanmean(dd)),
        "turn": float(np.nanmean(to)),
        "meanw": float(w[:, WARM + 1:].mean()),
        "frac25": float((w[:, WARM + 1:] > 2.5).mean()),
        "maxw": float(w[:, WARM + 1:].max()),
    }


def corr_vhat(r, sig, kind):
    """逐路径 corr(Vhat_t, sig_t^2) 在统计窗上的均值（估准度）。"""
    _b, est, _cal, _cap = kind.split("-")
    if est == "true":
        return None
    Vh = estimator(r, est)
    x = Vh[:, WARM + 1:]
    y = (sig ** 2)[:, WARM + 1:]
    x0 = x - x.mean(axis=1, keepdims=True)
    y0 = y - y.mean(axis=1, keepdims=True)
    num = (x0 * y0).sum(axis=1)
    den = np.sqrt((x0 ** 2).sum(axis=1) * (y0 ** 2).sum(axis=1)) + 1e-30
    return float(np.nanmean(num / den))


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


# ---------------------------------------------------------------- 实验
KAPPAS = (1.0, 0.0, -1.0)
KINDS1 = ["RAW", "2-W24-h-nocap", "2-W240-h-nocap", "2-GM240-h-nocap", "2-true-h-nocap"]
B_SWEEP = ["1", "1.5", "2", "2.5"]
EST_SWEEP = ["3", "6", "12", "24", "60", "120", "240", "GM240", "true"]
KINDS4 = ["2-W24-h-nocap", "2-W240-h-nocap", "2-GM240-h-nocap", "2-true-h-nocap"]
KINDS5 = ["RAW", "2-W240-h-nocap", "2-W240-h-cap2.5", "2-W240-h-cap1.5",
          "2-W240-m-nocap", "2-W240-m-cap2.5"]
COSTS = [0.0, 5e-5, 15e-5, 25e-5, 5e-4]


def exp1(M=2000):
    """实验1：α–波动相关的三个世界 κ ∈ {+1, 0, −1} × 方法族（b=2、锚定、不截断）。"""
    res = {}
    for kap in KAPPAS:
        sig, r = gen_world(M, kap)
        for k in KINDS1:
            w = lever(sig, r, k)
            st = stats(r, w, 0.0)
            st["sr5"] = stats(r, w, 5e-4)["sr"]
            if k != "RAW":
                st["corrV"] = corr_vhat(r, sig, k)
            res[f"kap{kap:+.0f}|{k}"] = st
    return res


def exp2(M=2000):
    """实验2：缩放指数 b ∈ {1, 1.5, 2, 2.5} × κ（W240、锚定、不截断）。"""
    res = {}
    for kap in KAPPAS:
        sig, r = gen_world(M, kap)
        for b in B_SWEEP:
            k = f"{b}-W240-h-nocap"
            w = lever(sig, r, k)
            res[f"kap{kap:+.0f}|b{b}"] = stats(r, w, 0.0)
    return res


def exp3(M=2000):
    """实验3：估计窗口 sweep {3..240} + GMM-AR(1) + 真值 V × κ（b=2、锚定、不截断）。"""
    res = {}
    for kap in KAPPAS:
        sig, r = gen_world(M, kap)
        for est in EST_SWEEP:
            k = f"2-{est}-h-nocap"
            w = lever(sig, r, k)
            st = stats(r, w, 0.0)
            if est != "true":
                st["corrV"] = corr_vhat(r, sig, k)
            res[f"kap{kap:+.0f}|{est}"] = st
    return res


def exp4(M=2000):
    """实验4：成本扫描 {0,5,15,25,50}bp × 方法（κ ∈ {0, +1}；b=2、锚定、不截断）。"""
    res = {}
    for kap in (0.0, 1.0):
        sig, r = gen_world(M, kap)
        for k in ["RAW"] + KINDS4:
            w = lever(sig, r, k)
            for c in COSTS:
                st = stats(r, w, c)
                res[f"kap{kap:+.0f}|{k}|{c:.0e}"] = st
    return res


def exp5(M=2000):
    """实验5：标定 × 杠杆上限（κ ∈ {+1, 0, −1}；b=2、W240；2.5bp 成本后）。"""
    res = {}
    for kap in KAPPAS:
        sig, r = gen_world(M, kap)
        for k in KINDS5:
            w = lever(sig, r, k)
            res[f"kap{kap:+.0f}|{k}"] = stats(r, w, 2.5e-4)
    return res


# ---------------------------------------------------------------- 图
def fig1(e1):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), dpi=115, sharey=True)
    names = ["买入持有", "VM·TV24", "VM·TV240", "VM·GMM", "VM·真值V"]
    for ax, kap, ttl in zip(axes, KAPPAS,
                            ["κ=+1（α∝σ，前提违反）", "κ=0（MM 前提成立）", "κ=−1（高波动期 α 衰减）"]):
        ys = [e1[f"kap{kap:+.0f}|{k}"]["sr"] for k in KINDS1]
        es = [1.96 * e1[f"kap{kap:+.0f}|{k}"]["sr_sd"] / np.sqrt(2000) for k in KINDS1]
        cs = [GRAY, BLUE, BLUE, BLUE, RED]
        ax.bar(range(5), ys, yerr=es, color=cs, capsize=3, width=0.6)
        raw = e1[f"kap{kap:+.0f}|RAW"]["sr"]
        ax.axhline(raw, color=RED, lw=1.0, ls="--", alpha=0.8)
        ax.set_title(ttl, fontsize=10)
        ax.set_xticks(range(5))
        ax.set_xticklabels(names, fontsize=8, rotation=18)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("成本前 Sharpe（2000 路径均值±95%CI）")
    fig.suptitle("α–波动相关的三个世界：同一个 1/σ̂² 缩放，结论方向不同", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = os.path.join(OUT, "fig1_kappa_worlds.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig2(e2):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=115)
    for ax, kap, ttl in zip(axes, (0.0, 1.0),
                            ["κ=0：指数抬高的代价", "κ=+1：α 被指数摊平"]):
        xs = [float(b) for b in B_SWEEP]
        srs = [e2[f"kap{kap:+.0f}|b{b}"]["sr"] for b in B_SWEEP]
        mws = [e2[f"kap{kap:+.0f}|b{b}"]["meanw"] for b in B_SWEEP]
        ax.plot(xs, srs, marker="o", color=BLUE, label="Sharpe（左轴）")
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("缩放指数 b（w ∝ 1/σ̂^b）")
        ax.set_ylabel("Sharpe（成本前）")
        ax2 = ax.twinx()
        ax2.plot(xs, mws, marker="s", ms=3, color=ORANGE, ls=":", lw=1, label="平均杠杆（右轴）")
        ax2.axhline(1.0, color=GRAY, lw=0.7, alpha=0.5)
        ax2.set_ylabel("平均杠杆（1=满仓）", color=ORANGE, fontsize=9)
        ax2.tick_params(labelsize=8, colors=ORANGE)
        ax.grid(alpha=0.3)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    fig.suptitle("缩放指数扫描：指数越大，低波动期加杠杆越猛", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    p = os.path.join(OUT, "fig2_b_sweep.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig3(e3):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=115)
    ests = [e for e in EST_SWEEP if e != "true"]
    xlab = ["3", "6", "12", "24", "60", "120", "240", "GMM\n(240)"]
    xs = np.arange(len(ests))
    for ax, kap, ttl in zip(axes, (0.0, 1.0),
                            ["κ=0 世界（α 与波动无关）", "κ=+1 世界（α∝σ）"]):
        srs = [e3[f"kap{kap:+.0f}|{e}"]["sr"] for e in ests]
        ax.plot(xs, srs, marker="o", color=BLUE, label="Sharpe（TV 族 3→240、GMM）")
        truth = e3[f"kap{kap:+.0f}|true"]["sr"]
        ax.axhline(truth, color=GRAY, ls="--", lw=1, alpha=0.7)
        ax.text(0.05, truth + 0.004, "真值 V（上帝视角）", fontsize=8, color=GRAY)
        ax.set_title(ttl, fontsize=10)
        ax.set_xticks(xs)
        ax.set_xticklabels(xlab, fontsize=8)
        ax.set_xlabel("方差估计窗口（月）")
        ax.set_ylabel("Sharpe（成本前）")
        ax2 = ax.twinx()
        cvs = [e3[f"kap{kap:+.0f}|{e}"]["corrV"] for e in ests]
        ax2.plot(xs, cvs, marker="s", ms=3, color=ORANGE, ls=":", lw=1, label="corr(V̂,σ²) 估准度")
        ax2.set_ylim(0.4, 1.02)
        ax2.set_ylabel("估计精度 corr(V̂,σ²)", color=ORANGE, fontsize=9)
        ax2.tick_params(labelsize=8, colors=ORANGE)
        ax.grid(alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=7)
    fig.suptitle("估计窗口扫描：更准 ≠ 更赚（右轴估准度单调，左轴 Sharpe 未必）", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    p = os.path.join(OUT, "fig3_window_sweep.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig4(e4):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=115, sharey=True)
    costs = np.array([c * 1e4 for c in COSTS])
    kinds = [("2-W24-h-nocap", "VM·TV24", BLUE, "o"),
             ("2-W240-h-nocap", "VM·TV240", GREEN, "s"),
             ("2-GM240-h-nocap", "VM·GMM", PURPLE, "^"),
             ("2-true-h-nocap", "VM·真值V", RED, "D")]
    for ax, kap in zip(axes, (0.0, 1.0)):
        raws = [e4[f"kap{kap:+.0f}|RAW|{c:.0e}"]["sr"] for c in COSTS]
        ax.plot(costs, raws, color=GRAY, lw=1, marker="x", ms=4, label="买入持有")
        for k, nm, col, mk in kinds:
            srs = [e4[f"kap{kap:+.0f}|{k}|{c:.0e}"]["sr"] for c in COSTS]
            ax.plot(costs, srs, color=col, marker=mk, ms=4, lw=1.2, label=nm)
        ax.axhline(0, color="k", lw=0.6, alpha=0.5)
        ax.set_title(f"κ={kap:+.0f} 世界" + ("（前提成立）" if kap == 0 else "（前提违反）"), fontsize=10)
        ax.set_xlabel("单边交易成本（bp/次仓位变动）")
        ax.set_xticks(costs)
    axes[0].set_ylabel("成本后 Sharpe（2000 路径均值）")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("成本扫描：换手越高的缩放版本被成本吃掉越多", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    p = os.path.join(OUT, "fig4_cost_sweep.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig5(e5):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8), dpi=115)
    names = ["买入持有", "锚定·未截", "锚定·[0.3,2.5]", "锚定·[0.3,1.5]",
             "MP标定·未截", "MP标定·[0.3,2.5]"]
    xsl = np.arange(len(KINDS5))
    for ax, kap, ttl in zip(axes, (0.0, 1.0), ["κ=0 世界", "κ=+1 世界"]):
        srs = [e5[f"kap{kap:+.0f}|{k}"]["sr"] for k in KINDS5]
        fr = [e5[f"kap{kap:+.0f}|{k}"]["frac25"] * 100 for k in KINDS5]
        ax.bar(xsl - 0.18, srs, width=0.34, color=BLUE, label="Sharpe（2.5bp 成本后）")
        ax.set_xticks(xsl)
        ax.set_xticklabels(names, fontsize=7.5, rotation=16)
        ax.set_ylabel("Sharpe")
        ax.set_title(ttl, fontsize=10)
        ax2 = ax.twinx()
        ax2.bar(xsl + 0.18, fr, width=0.34, color=ORANGE, alpha=0.65, label="w>2.5 时长占比%")
        ax2.set_ylim(0, max(8.0, 1.2 * max(fr)))
        ax2.set_ylabel("杠杆>2.5 时长占比（%）", color=ORANGE, fontsize=9)
        ax2.tick_params(labelsize=8, colors=ORANGE)
        ax.grid(alpha=0.3, axis="y")
    axes[0].legend(fontsize=7)
    fig.suptitle("标定与杠杆上限：MP 的 c=mean(V̂) 让组合常驻更高杠杆（2.5bp 成本后）", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    p = os.path.join(OUT, "fig5_calibration_cap.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def main():
    res = {}
    e1 = exp1()
    res.update(e1)
    e2 = exp2()
    res.update(e2)
    e3 = exp3()
    res.update(e3)
    e4 = exp4()
    res.update(e4)
    e5 = exp5()
    res.update(e5)
    f1 = fig1(e1)
    f2 = fig2(e2)
    f3 = fig3(e3)
    f4 = fig4(e4)
    f5 = fig5(e5)
    print("figs:", f1, f2, f3, f4, f5, sep="\n  ")
    res = clean(res)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
