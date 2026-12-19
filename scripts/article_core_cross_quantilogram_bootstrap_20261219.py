"""交叉分位图（cross-quantilogram）测尾相依：受控实验 + block bootstrap 置信带。

三种真实已知的依赖结构：Gaussian copula（无尾相依）、Student-t copula（对称尾相依）、
Clayton copula（只有下尾相依）。交叉分位图用分位命中指示的相关衡量
"x 处于 a 分位以下时，y 在 h 期后处于 b 分位以下"的强度。
五个实验：尾相依系数核对、分位平面热图、滞后衰减与自助置信带、
显著性尺寸/功效、多重检验族错误率。结果写 public/images/<slug>/results.json。
"""
import os
import json
import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "cross-quantilogram-tail-dependence-bootstrap"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261219

N = 1200
B = 300
BLOCK = 20
LAGS = [0, 1, 2, 3, 5, 10]
QS = [0.05, 0.10, 0.50, 0.90, 0.95]
RHO = 0.6
NU = 4.0
THETA = 2.0


def gen_gaussian(rng, n, rho=RHO):
    z = rng.standard_normal((n, 2))
    L = np.linalg.cholesky(np.array([[1.0, rho], [rho, 1.0]]))
    e = z @ L.T
    return stats.norm.cdf(e)


def gen_independent(rng, n):
    return rng.random((n, 2))


def gen_student_t(rng, n):
    L = np.linalg.cholesky(np.array([[1.0, RHO], [RHO, 1.0]]))
    z = rng.standard_normal((n, 2)) @ L.T
    chi = rng.chisquare(NU, size=n) / NU
    x = z / np.sqrt(chi)[:, None]
    return stats.t.cdf(x, df=NU)


def gen_clayton(rng, n):
    g = rng.gamma(shape=1.0 / THETA, scale=1.0, size=n)
    e1 = rng.exponential(size=n)
    e2 = rng.exponential(size=n)
    u = (1.0 + e1 / g) ** (-1.0 / THETA)
    v = (1.0 + e2 / g) ** (-1.0 / THETA)
    return np.column_stack([u, v])


GENS = {
    "independent": gen_independent,
    "gaussian": gen_gaussian,
    "student_t": gen_student_t,
    "clayton": gen_clayton,
}


def cq_batch(u, v, qs=QS, lags=LAGS):
    """返回 (len(qs), len(qs), len(lags)) 的交叉分位图点估计。"""
    xh = [(u <= np.quantile(u, q)).astype(float) for q in qs]
    yh = [(v <= np.quantile(v, q)).astype(float) for q in qs]
    out = np.zeros((len(qs), len(qs), len(lags)))
    for i, xi in enumerate(xh):
        for j, yj in enumerate(yh):
            for k, h in enumerate(lags):
                xs = xi if h == 0 else xi[:-h]
                ys = yj if h == 0 else yj[h:]
                x = xs - xs.mean()
                y = ys - ys.mean()
                den = np.sqrt(float(x @ x) * float(y @ y))
                out[i, j, k] = float(x @ y) / den if den > 1e-12 else 0.0
    return out


def block_idx(rng, n, block, b):
    """块自助索引：保留块内相依，length n。"""
    num = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(b, num))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(b, -1)[:, :n]
    return idx


def cq_with_bands(u, v, qs=QS, lags=LAGS, b=B, block=BLOCK, rng=None):
    """点估计 + 以零为中心的 95% 自助带。

    块自助对两条序列成对重采样，保留相依结构；用重采样标准误构造
    ±1.96*se 的零假设带（而非围绕点估计的分位数带），据此判显著。
    """
    rng = rng if rng is not None else np.random.default_rng(SEED)
    point = cq_batch(u, v, qs, lags)
    idx = block_idx(rng, len(u), block, b)
    boots = np.empty((b, len(qs), len(qs), len(lags)))
    for i in range(b):
        boots[i] = cq_batch(u[idx[i]], v[idx[i]], qs, lags)
    se = boots.std(axis=0, ddof=1)
    return point, -1.96 * se, 1.96 * se


def theo_tail(name):
    if name == "gaussian":
        return 0.0, 0.0
    if name == "student_t":
        arg = np.sqrt((NU + 1.0) * (1.0 - RHO) / (1.0 + RHO))
        lam = 2.0 * stats.t.cdf(-arg, df=NU + 1.0)
        return float(lam), float(lam)
    return float(2.0 ** (-1.0 / THETA)), 0.0


def exp1_tail():
    """理论尾相依系数 vs 样本联合命中率。"""
    out = {}
    rng = np.random.default_rng(SEED)
    for name in ("gaussian", "student_t", "clayton"):
        u = GENS[name](rng, N)
        low = float(np.mean((u[:, 0] <= 0.05) & (u[:, 1] <= 0.05)))
        up = float(np.mean((u[:, 0] >= 0.95) & (u[:, 1] >= 0.95)))
        tl, tu = theo_tail(name)
        out[name] = {
            "emp_lower": low, "emp_upper": up,
            "theo_lower": tl, "theo_upper": tu,
            "n_lower_hits": int(np.sum((u[:, 0] <= 0.05) & (u[:, 1] <= 0.05))),
        }
    return out


def exp2_surface():
    """一阶交叉分位图平面：Clayton 减 Gaussian。"""
    rng = np.random.default_rng(SEED + 1)
    uc = GENS["clayton"](rng, N)
    ug = GENS["gaussian"](rng, N)
    a = cq_batch(uc[:, 0], uc[:, 1], lags=[0])[:, :, 0]
    b = cq_batch(ug[:, 0], ug[:, 1], lags=[0])[:, :, 0]
    return {"qs": QS, "clayton": a.tolist(), "gaussian": b.tolist(), "diff": (a - b).tolist()}


def exp3_lag():
    """下尾-下尾分位图的滞后衰减 + 自助置信带。"""
    out = {}
    rng = np.random.default_rng(SEED + 2)
    qs = [0.05, 0.50, 0.95]
    for name in ("clayton", "student_t", "gaussian"):
        u = GENS[name](rng, N)
        p, lo, hi = cq_with_bands(u[:, 0], u[:, 1], qs=qs, lags=LAGS, rng=rng)
        out[name] = {
            "point_low": p[0, 0, :].tolist(),
            "lo_low": lo[0, 0, :].tolist(),
            "hi_low": hi[0, 0, :].tolist(),
            "width_low": (hi[0, 0, :] - lo[0, 0, :]).tolist(),
        }
    return out


def exp4_size_power():
    """自助带判显著：零分布尺寸 + Clayton 下尾/上尾功效。"""
    out = {}
    rng = np.random.default_rng(SEED + 3)
    for name in ("independent", "gaussian", "student_t", "clayton"):
        u = GENS[name](rng, N)
        p, lo, hi = cq_with_bands(u[:, 0], u[:, 1], qs=QS, lags=[0], rng=rng)
        sig = (p[:, :, 0] > hi[:, :, 0]) | (p[:, :, 0] < lo[:, :, 0])
        lower = sig[:2, :2].mean()
        upper = sig[3:, 3:].mean()
        out[name] = {
            "all": float(sig.mean()),
            "lower": float(lower),
            "upper": float(upper),
            "n_sig": int(sig.sum()),
        }
    return out


def exp5_multiplicity():
    """零假设下扫多个分位对，族错误率随检验数上升。"""
    rng = np.random.default_rng(SEED + 4)
    n_small = 600
    qs = QS
    n_pairs = len(qs) ** 2
    b_small = 140
    reps = 110
    any_sig = np.zeros((reps, n_pairs), dtype=bool)
    pairs = [(i, j) for i in range(len(qs)) for j in range(len(qs))]
    for r in range(reps):
        u = gen_independent(rng, n_small)
        p, lo, hi = cq_with_bands(u[:, 0], u[:, 1], qs=qs, lags=[0], b=b_small, rng=rng)
        sig = (p[:, :, 0] > hi[:, :, 0]) | (p[:, :, 0] < lo[:, :, 0])
        any_sig[r] = [sig[i, j] for i, j in pairs]
    ks = [1, 4, 9, 16, 25]
    fw = [float(any_sig[:, :k].any(axis=1).mean()) for k in ks]
    return {"n_pairs": ks, "fwer": fw, "per_pair_sig": float(any_sig.mean())}


def make_figures(r):
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, name), dpi=140)
        plt.close(fig)

    t = r["tail"]
    names = ["gaussian", "student_t", "clayton"]
    labels = ["Gaussian", "Student-t", "Clayton"]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    x = np.arange(3)
    ax.bar(x - 0.18, [t[n]["theo_lower"] for n in names], 0.36, color="#2f8f5b", label="理论下尾系数")
    ax.bar(x + 0.18, [t[n]["emp_lower"] for n in names], 0.36, color="#b04a4a", label="样本下尾命中率")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("联合尾概率")
    ax.set_title("Gaussian 的理论下尾为零，t 与 Clayton 显著为正")
    ax.legend(fontsize=9)
    save(fig, "fig1_tail_coeff.png")

    s = r["surface"]
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    im = ax.imshow(s["diff"], cmap="RdBu_r", origin="lower", vmin=-0.5, vmax=0.5)
    ax.set_xticks(range(len(QS))); ax.set_xticklabels([f"{q:.2f}" for q in QS])
    ax.set_yticks(range(len(QS))); ax.set_yticklabels([f"{q:.2f}" for q in QS])
    ax.set_xlabel("y 分位 b"); ax.set_ylabel("x 分位 a")
    fig.colorbar(im, ax=ax, label="交叉分位图差值（Clayton−Gaussian）")
    ax.set_title("差异集中在左下：只有下尾相依")
    save(fig, "fig2_surface.png")

    lg = r["lag"]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    colors = {"clayton": "#b04a4a", "student_t": "#2f8f5b", "gaussian": "#3568a8"}
    for name in ("clayton", "student_t", "gaussian"):
        v = lg[name]
        ax.plot(LAGS, v["point_low"], "o-", color=colors[name], label=name)
        ax.fill_between(LAGS, v["lo_low"], v["hi_low"], color=colors[name], alpha=0.15)
    ax.axhline(0, color="black", ls=":", lw=1.2)
    ax.set_xlabel("滞后阶数 h"); ax.set_ylabel("交叉分位图（a=b=0.05）")
    ax.set_title("尾相依随滞后衰减，带是否含零决定显著与否")
    ax.legend(fontsize=9)
    save(fig, "fig3_lag.png")

    sp = r["size_power"]
    names4 = ["independent", "gaussian", "student_t", "clayton"]
    labels4 = ["独立", "Gaussian", "Student-t", "Clayton"]
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    x = np.arange(4)
    ax.bar(x - 0.18, [sp[n]["lower"] for n in names4], 0.36, color="#b04a4a", label="下尾-下尾")
    ax.bar(x + 0.18, [sp[n]["upper"] for n in names4], 0.36, color="#3568a8", label="上尾-上尾")
    ax.set_xticks(x); ax.set_xticklabels(labels4)
    ax.set_ylabel("显著比例")
    ax.set_title("自助带在 Gaussian 上守住尺寸，Clayton 只在下尾有力")
    ax.legend(fontsize=9)
    save(fig, "fig4_size_power.png")

    mu = r["multiplicity"]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.plot(mu["n_pairs"], mu["fwer"], "o-", color="#b04a4a", label="实测族错误率")
    ax.axhline(0.05, color="black", ls=":", lw=1.4, label="单个检验名义 5%")
    ax.set_xlabel("同时考察的分位对数量")
    ax.set_ylabel("至少一个显著的频率")
    ax.set_title("零假设下多扫几个分位对，假发现就叠加")
    ax.legend(fontsize=9)
    save(fig, "fig5_multiplicity.png")


def main():
    res = {
        "tail": exp1_tail(),
        "surface": exp2_surface(),
        "lag": exp3_lag(),
        "size_power": exp4_size_power(),
        "multiplicity": exp5_multiplicity(),
    }
    make_figures(res)
    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)


if __name__ == "__main__":
    main()
