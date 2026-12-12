# -*- coding: utf-8 -*-
"""子期一致性审计：四种「把样本切段看」的做法各错在哪里.

四种审计（每条 240 个月路径上逐路径判「时间形状可疑」）：
  t_full  全期 t < -1.645 判可疑（只看均值）；
  allpos  任一子期均值为负即判可疑（隐含子期符号独立假设）；
  minZ    子期 t 的最小值 < -1.645 判可疑（把单个 t 的临界点错位套到 min 上）；
  cbb     同 min-t，临界点由循环移动块自助法在去均值收益上现场校准
          （块长 L、每条路径 199 次重抽，取重抽 min-t 的 5% 下侧分位）。

两个基准世界（配对设计，同种子共同随机数）：flat 世界 mu≡0（测误报率）；
rev 世界 mu 从 +0.8%/月 线性漂到 -0.8%/月、全程均值恰为 0（测检出率）。
DGP：h_t = 0.90*h_{t-1} + N(0, sh^2)，sig_t = S0*exp(h_t)，r_t = mu_t +
sig_t*z_t (+左尾跳跃层)；每段 240 月、M=2000 条路径，每路径独立播种
seed0 + 7919*i。学生化尺度默认样本标准差，实验 3/4/5 换 1.349*MAD。

5 张图与 results.json 写到 OUT（public/images/subperiod-min-t-block-bootstrap/）。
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
OUT = os.path.join(ROOT, "public", "images", "subperiod-min-t-block-bootstrap")
os.makedirs(OUT, exist_ok=True)

SEED = 20261212
T = 240
MU0 = 0.008
S0 = 0.045
M0 = 2000
B0 = 199
CHUNK = 40
Z05 = -1.6448536269514722
BLONG = 1.3489795252789

BLUE, RED, GREEN, ORANGE, PURPLE, GRAY = "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1", "#4a5568"


# ---------------------------------------------------------------- 数据生成
def gen(M, phi, sh, rev=False, pij=0.0, seed0=SEED):
    """M 条路径的 (M,T) 收益面板。rev=True 时 mu 从 +MU0 线性漂到 -MU0（均值为 0）；
    pij>0 时按该概率给随机月份叠加 N(-0.008, 0.02^2) 的左尾跳跃冲击。"""
    r = np.empty((M, T))
    for i in range(M):
        rng = np.random.default_rng(seed0 + 7919 * i)
        e = rng.normal(0.0, sh, T)
        h = np.empty(T)
        h[0] = e[0]
        for t in range(1, T):
            h[t] = phi * h[t - 1] + e[t]
        s = S0 * np.exp(h)
        z = rng.normal(0.0, 1.0, T)
        mu = MU0 * (1.0 - 2.0 * np.arange(T) / (T - 1)) if rev else np.zeros(T)
        j = np.where(rng.random(T) < pij, rng.normal(-0.008, 0.02, T), 0.0) if pij > 0.0 else 0.0
        r[i] = mu + s * z + j
    return r


# ---------------------------------------------------------------- 统计量
def sub_stats(r, K, scale="std"):
    """把 (M,T) 面板等分 K 段，每段返回 (mean, t)。t = mean/尺度*sqrt(n)。

    scale="std" 用样本标准差；scale="mad" 用 1.349*MAD（高斯等价稳健尺度）。
    段数 K 须整除 T；t 的分母下限 1e-12 防零方差段除零。
    """
    n = T // K
    x = r[:, :n * K].reshape(-1, K, n)
    m = x.mean(axis=2)
    if scale == "std":
        s = x.std(axis=2, ddof=0)
    else:
        med = np.median(x, axis=2)
        s = BLONG * np.median(np.abs(x - med[:, :, None]), axis=2)
    return m, m / np.maximum(s, 1e-12) * math.sqrt(n)


def cbb_crit(r, K, L, B, scale="std", seed0=SEED):
    """逐路径 CBB 临界点：把该路径去均值收益在块长 L 上循环重抽（拼满 T 个月
    为一轮，共 B 轮），取重抽面板 min-t 的 5% 下侧分位。

    每 CHUNK 条路径共用一组重抽索引（种子按块号 +7919 递增）；L 必须整除 T，
    真值世界与重抽世界用同一把尺度尺（scale），错位才可比。
    """
    M = r.shape[0]
    nseg = T // L
    crit = np.empty(M)
    rc = r - r.mean(axis=1, keepdims=True)
    for s0 in range(0, M, CHUNK):
        blk = rc[s0:s0 + CHUNK]
        nr = blk.shape[0]
        rng = np.random.default_rng(seed0 + 7919 * (s0 // CHUNK + 1))
        start = rng.integers(0, T, size=(nr * B, nseg))
        idx = (start[:, :, None] + np.arange(L)[None, None, :]).reshape(nr * B, T) % T
        src = np.repeat(blk, B, axis=0)
        flat = np.take_along_axis(src, idx, axis=1)
        t = sub_stats(flat, K, scale=scale)[1].reshape(nr, B, K).min(axis=2)
        crit[s0:s0 + CHUNK] = np.quantile(t, 0.05, axis=1)
    return crit


def audit_rates(r, K, seed0=SEED):
    """四种审计在 (M,T) 面板上的「判可疑」比例（std 尺度，块长 20 校准）。"""
    mm, tk = sub_stats(r, K, "std")
    tf = sub_stats(r, 1, "std")[1][:, 0]
    mn = tk.min(axis=1)
    crit = cbb_crit(r, K, 20, B0, "std", seed0)
    return {
        "t_full": float((tf < Z05).mean()),
        "allpos": float((mm < 0).any(axis=1).mean()),
        "minZ": float((mn < Z05).mean()),
        "cbb": float((mn < crit).mean()),
    }


# ---------------------------------------------------------------- 实验
WORLDS = [
    ("hom", "flat", dict(phi=0.0, sh=S0)),
    ("hom", "rev", dict(phi=0.0, sh=S0, rev=True)),
    ("clu", "flat", dict(phi=0.9, sh=0.45)),
    ("clu", "rev", dict(phi=0.9, sh=0.45, rev=True)),
]


def exp1(M=M0):
    """实验1：4 个世界 × 4 种审计。flat（mu≡0）= 误报率，rev（均值零漂移）= 检出率。"""
    res = {}
    for kind, truth, cfg in WORLDS:
        r = gen(M, **cfg)
        for k, v in audit_rates(r, 4).items():
            res[f"{kind}|{truth}|{k}"] = v
    return res


K_SWEEP = [2, 3, 4, 6, 8, 12]


def exp2(M=M0):
    """实验2：子期数 K 扫描（flat 两个世界，误报率视角）。allpos 与 minZ 是错位
    校准（0.5^K 假设 / 正态临界点错位），cbb 的临界点应自动左移把误报钉回 5%。"""
    res = {}
    for kind, cfg in [("hom", dict(phi=0.0, sh=S0)),
                      ("clu", dict(phi=0.9, sh=0.45))]:
        r = gen(M, **cfg)
        for K in K_SWEEP:
            mm, tk = sub_stats(r, K, "std")
            mn = tk.min(axis=1)
            crit = cbb_crit(r, K, 20, B0, "std")
            res[f"{kind}|{K}"] = {
                "allpos": float((mm < 0).any(axis=1).mean()),
                "allpos_ind": float(1.0 - 0.5 ** K),
                "minZ": float((mn < Z05).mean()),
                "cbb": float((mn < crit).mean()),
                "c05_cbb": float(np.mean(crit)),
            }
    return res


def exp3(M=M0):
    """实验3：左尾跳跃污染（0/1/3% 概率）× 学生化尺度（std vs MAD），flat 世界。

    统计量 = min-t（K=4）；两种尺度的原始 min-t 不可比，故各配 CBB 临界点
    （同用该尺度的重抽校准，块长 20）；minZ 列给把 -1.645 直接套上的错位用法。"""
    res = {}
    for kind, pij in [("hom", 0.0), ("hom", 0.01), ("hom", 0.03),
                      ("clu", 0.0), ("clu", 0.01), ("clu", 0.03)]:
        phi, sh = (0.0, S0) if kind == "hom" else (0.9, 0.45)
        r = gen(M, phi, sh, pij=pij)
        key = f"{kind}|{pij:.0%}"
        for sc in ("std", "mad"):
            _, tk = sub_stats(r, 4, sc)
            mn = tk.min(axis=1)
            crit = cbb_crit(r, 4, 20, B0, sc)
            res[f"{key}|{sc}"] = {"minZ": float((mn < Z05).mean()),
                                  "cbb": float((mn < crit).mean())}
    return res


def exp4(M=M0):
    """实验4：块长扫描（flat 测误报、rev 测检出）。波动聚集把持久性铺在 6-7 个月的
    尺度上；块长过短把持久性切碎、过长把子间独立性夸大，两端都把校准推出 5% 邻域。"""
    res = {}
    for phi, rev, wk in [(0.0, False, "hom|flat"), (0.9, False, "clu|flat"), (0.9, True, "clu|rev")]:
        r = gen(M, phi, S0 if phi == 0.0 else 0.45, rev=rev)
        for L in (5, 10, 20, 40, 80):
            for sc in ("std", "mad"):
                _, tk = sub_stats(r, 4, sc)
                mn = tk.min(axis=1)
                crit = cbb_crit(r, 4, L, B0, sc)
                res[f"{wk}|L{L}|{sc}"] = {"flag": float((mn < crit).mean())}
    return res


def exp5(M=M0):
    """实验5：t_full 失明性的直接展示——同方差世界的 flat（噪声）与 rev（均值零
    漂移）上，t_full 与 min-t(MAD 学生化 + MAD-CBB 校准) 的判可疑比例对照。"""
    res = {}
    for truth, rev in [("flat", False), ("rev", True)]:
        r = gen(M, 0.0, S0, rev=rev)
        _, tk = sub_stats(r, 4, "mad")
        mn = tk.min(axis=1)
        crit = cbb_crit(r, 4, 20, B0, "mad")
        res[f"hom|{truth}|mint_cbb_mad"] = float((mn < crit).mean())
        res[f"hom|{truth}|t_full"] = float((sub_stats(r, 1, "std")[1][:, 0] < Z05).mean())
    return res


# ---------------------------------------------------------------- 图
def fig1(e1):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), dpi=115, sharey=True)
    names = ["全期t", "全子期同号", "min-t·正态位", "min-t·CBB校准"]
    keys = ["t_full", "allpos", "minZ", "cbb"]
    for ax, truth, ttl in zip(axes, ("flat", "rev"),
                              ("纯噪声世界（μ≡0，判可疑=误报）", "均值零漂移世界（μ:+0.8%→−0.8%/月，判可疑=检出）")):
        x = np.arange(4)
        ys1 = [e1[f"hom|{truth}|{k}"] * 100 for k in keys]
        ys2 = [e1[f"clu|{truth}|{k}"] * 100 for k in keys]
        ax.bar(x, ys1, width=0.62, color=BLUE, label="同方差世界")
        ax.bar(x + 0.62, ys2, width=0.62, color=GRAY, label="波动聚集世界")
        for xi, yv in zip(x, ys1):
            ax.text(xi, yv + 1.5, f"{yv:.1f}", ha="center", fontsize=7)
        for xi, yv in zip(x + 0.62, ys2):
            ax.text(xi, yv + 1.5, f"{yv:.1f}", ha="center", fontsize=7)
        ax.axhline(5, color=RED, lw=1, ls="--")
        ax.text(3.55, 12, "名义 5%", fontsize=8, color=RED, ha="right")
        ax.set_xticks(x + 0.31)
        ax.set_xticklabels(names, fontsize=8.5)
        ax.set_title(ttl, fontsize=9.5)
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("判可疑的比例（%）")
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("左=误报、右=检出：全期 t 失明，同号规则逢人即抓，正态位错位校准，CBB 校准两头兼顾",
                 fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    p = os.path.join(OUT, "fig1_four_audits.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig2(e2):
    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=115)
    Ks = K_SWEEP
    ax.plot(Ks, [e2[f"hom|{K}"]["allpos"] * 100 for K in Ks], marker="o", color=BLUE,
            label="全子期同号 判可疑（同方差）")
    ax.plot(Ks, [e2[f"clu|{K}"]["allpos"] * 100 for K in Ks], marker="o", color=GRAY,
            label="同上，但波动聚集世界")
    ax.plot(Ks, [e2[f"hom|{K}"]["allpos_ind"] * 100 for K in Ks], ls="--", color=BLUE, lw=0.9,
            label="1−0.5^K（符号独立的纸面假设）")
    ax2 = ax.twinx()
    ax2.plot(Ks, [e2[f"hom|{K}"]["minZ"] * 100 for K in Ks], marker="s", ms=3, color=ORANGE,
             label="min-t 套 −1.645（错位校准）")
    ax2.plot(Ks, [e2[f"hom|{K}"]["cbb"] * 100 for K in Ks], marker="^", ms=3, color=RED,
             label="min-t 套 CBB 临界点（自校准）")
    ax.set_xlabel("子期数 K（240 个月切 K 段）")
    ax.set_ylabel("「全子期同号」判可疑（%，左轴）")
    ax2.set_ylabel("min-t 判可疑（%，右轴）", color=GRAY)
    ax.set_ylim(0, 108)
    ax2.set_ylim(0, 108)
    ax.grid(alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
    fig.suptitle("纯噪声世界的误报率：符号独立假设与正态临界点一起失灵", fontsize=11.5)
    fig.tight_layout()
    p = os.path.join(OUT, "fig2_K_sweep.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig3(e2):
    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=115)
    Ks = K_SWEEP
    ax.plot(Ks, [e2[f"hom|{K}"]["c05_cbb"] for K in Ks], marker="o", color=PURPLE,
            label="min-t 的 5% 下侧分位（同方差实测）")
    ax.plot(Ks, [e2[f"clu|{K}"]["c05_cbb"] for K in Ks], marker="s", ms=3, color=GREEN,
            label="同上，但波动聚集世界")
    ax.axhline(Z05, color=GRAY, ls="--", lw=1)
    ax.text(2.1, Z05 + 0.12, "−1.645：套在单个 t 上的临界点，对 min-t 一律偏松",
            fontsize=8, color=GRAY)
    ax.set_xlabel("子期数 K")
    ax.set_ylabel("min-t 临界点（5% 下侧分位）")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower right")
    fig.suptitle("min-t 的 5% 临界点整体在 −1.645 左侧：K 越大偏得越远", fontsize=11.5)
    fig.tight_layout()
    p = os.path.join(OUT, "fig3_minT_crit.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig4(e3):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), dpi=115, sharey=True)
    pis = ("0%", "1%", "3%")
    for ax, kind, ttl in zip(axes, ("hom", "clu"), ("同方差世界", "波动聚集世界（φ=0.9）")):
        for sc, col, mk in (("std", BLUE, "o"), ("mad", ORANGE, "s")):
            zs = [e3[f"{kind}|{pi}|{sc}"]["minZ"] * 100 for pi in pis]
            ys = [e3[f"{kind}|{pi}|{sc}"]["cbb"] * 100 for pi in pis]
            ax.plot(np.arange(3) - 0.12, zs, marker=mk, ms=4, ls=":", lw=1, color=col,
                    label=f"{sc} 尺度 + 正态位 −1.645")
            ax.plot(np.arange(3) + 0.12, ys, marker=mk, ms=4, lw=1.4, color=col,
                    label=f"{sc} 尺度 + CBB 临界点")
        ax.set_xticks(np.arange(3))
        ax.set_xticklabels([f"{pi} 跳跃" for pi in pis], fontsize=8.5)
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("左尾跳跃出现概率（每月）")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("判可疑的比例（%，μ≡0 的纯噪声路径）")
    axes[0].legend(fontsize=7)
    fig.suptitle("错位校准处处偏松：同一把尺子，自校准把各类噪声都钉回 5% 邻域", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    p = os.path.join(OUT, "fig4_jump_contamination.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig5(e4):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), dpi=115, sharey=True)
    Ls = (5, 10, 20, 40, 80)
    for ax, world, ttl in zip(axes, ("clu|flat", "clu|rev"),
                              ("波动聚集·纯噪声（误报率）", "波动聚集·均值零漂移（检出率）")):
        for sc, col, mk in (("std", BLUE, "o"), ("mad", ORANGE, "s")):
            ys = [e4[f"{world}|L{L}|{sc}"]["flag"] * 100 for L in Ls]
            ax.plot(Ls, ys, marker=mk, ms=4, color=col, lw=1.3, label=f"{sc} 学生化 + CBB")
        ax.axhline(5, color=RED, lw=1, ls="--")
        ax.text(5.2, 6.0, "名义 5%", fontsize=8, color=RED)
        ax.set_xscale("log")
        ax.set_xticks(Ls)
        ax.set_xticklabels([str(L) for L in Ls], fontsize=8)
        ax.set_xlabel("CBB 块长 L（月，对数轴）")
        ax.set_title(ttl, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("判可疑的比例（%）")
    axes[0].legend(fontsize=7.5)
    fig.suptitle("块长不是摆设：校准随块长漂移，长块把噪声误报一路顶高", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    p = os.path.join(OUT, "fig5_block_length.png")
    fig.savefig(p)
    plt.close(fig)
    return p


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
