"""结构突变下的协整检验：Engle-Granger 与 Gregory-Hansen sup-ADF 的受控对决。

真值完全已知：x 是随机游走，y = beta*x + delta*D(t>tau) + u，u 为平稳 AR(1)。
当 delta=0 时两序列协整但均衡关系发生未知时间的结构突变（level shift）；
比较标准 Engle-Granger ADF（忽略突变）与 Gregory-Hansen 式 sup-ADF（扫描突变点取最小）。
五个实验全部用同一类 DGP，临界值由独立零样本经验校准（不借用外部表），
结果写 public/images/<slug>/results.json，正文数字只从这里取。
"""
import os
import json
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "gregory-hansen-cointegration-structural-break"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261219

T = 240
BREAK = 0.5                     # 真突变位置（扫描时未知）
FRACS = np.linspace(0.15, 0.85, 29)   # 候选突变点
N_CAL = 700                     # 零假设校准样本
N_EVAL = 700                    # 独立零假设评估样本
N_ALT = 600                     # 每个备择的重复次数
RHO_U = 0.3                     # 平稳残差的 AR(1) 系数
BETA = 1.0
ALPHA = 0.05


def _standardize(a):
    """逐行标准化，避免随机游走量级把 X'X 弄病态；t 统计量与缩放无关。"""
    m = a.mean(axis=1, keepdims=True)
    s = a.std(axis=1, keepdims=True)
    s = np.where(s < 1e-12, 1.0, s)
    return (a - m) / s


def gen_data(rng, n, T, delta=0.0, slope=0.0, null=False):
    """生成 (x, y)；null=True 时 y 独立于 x 随机游走（无协整）。"""
    x = np.cumsum(rng.standard_normal((n, T)), axis=1)
    if null:
        y = np.cumsum(rng.standard_normal((n, T)), axis=1)
        return x, y
    eps = rng.standard_normal((n, T))
    u = np.empty((n, T))
    u[:, 0] = eps[:, 0] / np.sqrt(1.0 - RHO_U ** 2)
    for t in range(1, T):
        u[:, t] = RHO_U * u[:, t - 1] + eps[:, t]
    D = (np.arange(T)[None, :] >= int(BREAK * T)).astype(float)
    y = BETA * x + delta * D + slope * D * x + u
    return x, y


def _adf_t(x, y, extra=None):
    """残差 ADF 的 t 统计量（含一项增广，无截距），批量 (n,T) -> (n,)。

    extra 可以是 (n,T) 的单列，或 (n,T,k) 的多列，用于结构突变回归。
    """
    x = _standardize(x)
    y = _standardize(y)
    ones = np.ones((x.shape[0], x.shape[1], 1))
    cols = [ones, x[:, :, None]]
    if extra is not None:
        cols.append(extra if extra.ndim == 3 else extra[:, :, None])
    X = np.concatenate(cols, axis=2)
    k = X.shape[2]
    XtX = np.einsum("nti,ntj->nij", X, X)
    Xty = np.einsum("nti,nt->ni", X, y)
    ridge = 1e-8 * np.trace(XtX, axis1=1, axis2=2)[:, None, None] / k
    beta = np.linalg.solve(XtX + ridge * np.eye(k)[None, :, :], Xty[:, :, None])[:, :, 0]
    resid = y - np.einsum("nti,ni->nt", X, beta)
    dR = np.diff(resid, axis=1)
    Z = np.stack([resid[:, 1:-1], dR[:, :-1]], axis=2)
    dv = dR[:, 1:]
    ZtZ = np.einsum("nti,ntj->nij", Z, Z)
    Ztv = np.einsum("nti,nt->ni", Z, dv)
    ridge2 = 1e-8 * np.trace(ZtZ, axis1=1, axis2=2)[:, None, None] / 2
    M = ZtZ + ridge2 * np.eye(2)[None, :, :]
    coef = np.linalg.solve(M, Ztv[:, :, None])[:, :, 0]
    e2 = dv - np.einsum("nti,ni->nt", Z, coef)
    s2 = np.sum(e2 ** 2, axis=1) / (Z.shape[1] - 2)
    cov00 = s2 * np.linalg.inv(M)[:, 0, 0]
    return coef[:, 0] / np.sqrt(np.maximum(cov00, 1e-12))


def eg_stat(x, y):
    return _adf_t(x, y)


def sup_stat(x, y, model="level", get_loc=False):
    """扫描候选突变点，取最小 ADF 统计量（Gregory-Hansen 式 sup 统计量）。

    model='level'：截距突变（C 型）；'regime'：截距+斜率同时突变（D 型）。
    """
    n = x.shape[0]
    best = np.full(n, np.inf)
    loc = np.zeros(n, dtype=int)
    xs = _standardize(x)
    for f in FRACS:
        D = (np.arange(x.shape[1])[None, :] >= int(f * x.shape[1])).astype(float)
        D = np.broadcast_to(D, x.shape).copy()
        extra = D if model == "level" else np.stack([D, D * xs], axis=2)
        t = _adf_t(x, y, extra=extra)
        upd = t < best
        best = np.where(upd, t, best)
        loc = np.where(upd, np.full(n, int(round(f * 100))), loc)
    return (best, loc) if get_loc else best


def crit(vals, level=ALPHA):
    return float(np.quantile(vals, level))


def exp1_size():
    """校准临界值 + 独立零样本实测尺寸；展示误用标准临界值的尺寸膨胀。"""
    rng = np.random.default_rng(SEED)
    x0, y0 = gen_data(rng, N_CAL, T, null=True)
    cv_eg = crit(eg_stat(x0, y0))
    cv_sup = crit(sup_stat(x0, y0))
    x1, y1 = gen_data(rng, N_EVAL, T, null=True)
    eg = eg_stat(x1, y1)
    sp = sup_stat(x1, y1)
    return {
        "cv_eg": cv_eg,
        "cv_sup": cv_sup,
        "size_eg": float(np.mean(eg < cv_eg)),
        "size_sup_correct": float(np.mean(sp < cv_sup)),
        "size_sup_wrongcv": float(np.mean(sp < cv_eg)),
        "null_mean_eg": float(np.mean(eg)),
        "null_mean_sup": float(np.mean(sp)),
    }


def exp2_power():
    """截距突变幅度扫描：标准 ADF 与 sup-ADF 的功效（各自用校准临界值）。"""
    rng = np.random.default_rng(SEED + 1)
    x0, y0 = gen_data(rng, N_CAL, T, null=True)
    cv_eg = crit(eg_stat(x0, y0))
    cv_sup = crit(sup_stat(x0, y0))
    deltas = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    powers_eg, powers_sup = [], []
    for d in deltas:
        x, y = gen_data(rng, N_ALT, T, delta=d)
        powers_eg.append(float(np.mean(eg_stat(x, y) < cv_eg)))
        powers_sup.append(float(np.mean(sup_stat(x, y) < cv_sup)))
    return {"deltas": deltas, "power_eg": powers_eg, "power_sup": powers_sup}


def exp3_location():
    """突变点定位：argmin 的偏差随突变幅度的变化。"""
    rng = np.random.default_rng(SEED + 2)
    x0, y0 = gen_data(rng, N_CAL, T, null=True)
    cv_sup = crit(sup_stat(x0, y0))
    deltas = [1.0, 2.0, 4.0, 6.0]
    meds, p90s, detect = [], [], []
    for d in deltas:
        x, y = gen_data(rng, N_ALT, T, delta=d)
        stat, loc = sup_stat(x, y, get_loc=True)
        err = np.abs(loc / 100.0 - BREAK)
        detected = stat < cv_sup
        meds.append(float(np.median(err)))
        p90s.append(float(np.quantile(err, 0.9)))
        detect.append(float(np.mean(detected)))
    return {"deltas": deltas, "med_abs_err": meds, "p90_abs_err": p90s, "detect": detect}


def exp4_slope_break():
    """斜率突变：level-shift 模型错设 vs 带斜率突变的 regime 模型。"""
    rng = np.random.default_rng(SEED + 3)
    x0, y0 = gen_data(rng, N_CAL, T, null=True)
    cv_lvl = crit(sup_stat(x0, y0, model="level"))
    cv_reg = crit(sup_stat(x0, y0, model="regime"))
    slopes = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
    pw_lvl, pw_reg = [], []
    for g in slopes:
        x, y = gen_data(rng, N_ALT, T, delta=0.0, slope=g)
        pw_lvl.append(float(np.mean(sup_stat(x, y, model="level") < cv_lvl)))
        pw_reg.append(float(np.mean(sup_stat(x, y, model="regime") < cv_reg)))
    return {"slopes": slopes, "power_level_only": pw_lvl, "power_with_slope": pw_reg}


def exp5_sample_size():
    """样本量扫描：T 增大对两种检验功效的影响（固定 delta=5）。"""
    global T
    T_orig = T
    rng = np.random.default_rng(SEED + 4)
    Ts = [120, 240, 480, 960]
    pw_eg, pw_sup = [], []
    for TT in Ts:
        T = TT
        x0, y0 = gen_data(rng, N_CAL, T, null=True)
        cv_eg = crit(eg_stat(x0, y0))
        cv_sup = crit(sup_stat(x0, y0))
        x, y = gen_data(rng, N_ALT, T, delta=5.0)
        pw_eg.append(float(np.mean(eg_stat(x, y) < cv_eg)))
        pw_sup.append(float(np.mean(sup_stat(x, y) < cv_sup)))
    T = T_orig
    return {"Ts": Ts, "power_eg": pw_eg, "power_sup": pw_sup}


def make_figures(r):
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, name), dpi=140)
        plt.close(fig)

    s = r["size"]
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    labels = ["EG 用自身临界值", "sup 用自身临界值", "sup 误用 EG 临界值"]
    vals = [s["size_eg"], s["size_sup_correct"], s["size_sup_wrongcv"]]
    bars = ax.bar(labels, vals, color=["#2f8f5b", "#2f8f5b", "#b04a4a"])
    ax.axhline(ALPHA, color="black", ls=":", lw=1.4, label="名义 5%")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0, max(0.12, max(vals) * 1.2))
    ax.set_ylabel("零假设下拒绝率")
    ax.set_title("误用临界值让 sup 检验的尺寸从 5% 膨胀")
    ax.legend(fontsize=9)
    save(fig, "fig1_size.png")

    p = r["power"]
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ax.plot(p["deltas"], p["power_eg"], "o-", color="#b04a4a", label="Engle-Granger ADF")
    ax.plot(p["deltas"], p["power_sup"], "s-", color="#2f8f5b", label="Gregory-Hansen sup-ADF")
    ax.set_xlabel("截距突变幅度 delta")
    ax.set_ylabel("检验功效（5% 水平）")
    ax.set_title("突变越大，忽略突变的 ADF 越测不到协整")
    ax.legend(fontsize=9)
    save(fig, "fig2_power.png")

    loc = r["location"]
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ax.plot(loc["deltas"], loc["med_abs_err"], "o-", color="#2f8f5b", label="定位误差中位数")
    ax.plot(loc["deltas"], loc["p90_abs_err"], "s--", color="#b04a4a", label="90 分位误差")
    ax.set_xlabel("截距突变幅度 delta")
    ax.set_ylabel("突变位置绝对误差（比例）")
    ax.set_title("突变点能被大致定位，但误差不会归零")
    ax.legend(fontsize=9)
    save(fig, "fig3_location.png")

    sl = r["slope_break"]
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ax.plot(sl["slopes"], sl["power_level_only"], "o-", color="#b04a4a", label="只含截距突变的 sup")
    ax.plot(sl["slopes"], sl["power_with_slope"], "s-", color="#2f8f5b", label="含斜率突变的 sup")
    ax.set_xlabel("斜率突变幅度 gamma")
    ax.set_ylabel("检验功效（5% 水平）")
    ax.set_title("模型错设：截距突变模型抓不到斜率突变")
    ax.legend(fontsize=9)
    save(fig, "fig4_slope.png")

    sc = r["sample_size"]
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ax.plot(sc["Ts"], sc["power_eg"], "o-", color="#b04a4a", label="Engle-Granger ADF")
    ax.plot(sc["Ts"], sc["power_sup"], "s-", color="#2f8f5b", label="Gregory-Hansen sup-ADF")
    ax.set_xlabel("样本量 T")
    ax.set_ylabel("检验功效（delta=5）")
    ax.set_title("样本变长救不了设定错误的检验")
    ax.legend(fontsize=9)
    save(fig, "fig5_T_scan.png")


def main():
    res = {
        "size": exp1_size(),
        "power": exp2_power(),
        "location": exp3_location(),
        "slope_break": exp4_slope_break(),
        "sample_size": exp5_sample_size(),
    }
    make_figures(res)
    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)


if __name__ == "__main__":
    main()
