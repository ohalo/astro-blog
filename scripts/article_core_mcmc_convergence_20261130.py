# -*- coding: utf-8 -*-
"""MCMC 收敛诊断：R-hat 与 ESS 到底能保证什么。
自包含：随机游走 Metropolis + 经典/split/rank-normalized/folded R-hat + Geyer ESS
+ 四类实验（过度离散收敛、步长与 ESS、多峰卡住的 R-hat 盲点、链长与 MCSE）
+ 5 张真实计算图 + results.json。固定 seed，全部确定性。
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata, norm

SEED = 20261130
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "mcmc-convergence-rhat-ess")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


# ---------- 采样器 ----------
def rw_metropolis(logp, x0, step, n, rng):
    """一维随机游走 Metropolis，返回样本与接受率。"""
    x = float(x0)
    lp = logp(x)
    out = np.empty(n)
    acc = 0
    for i in range(n):
        y = x + step * rng.normal()
        lpy = logp(y)
        if np.log(rng.random()) < lpy - lp:
            x, lp = y, lpy
            acc += 1
        out[i] = x
    return out, acc / float(n)


def logp_normal(x):
    return -0.5 * x * x


def logp_bimodal(x):
    # 0.5*N(-5,1) + 0.5*N(5,1) 的 log 密度（忽略常数）
    a = -0.5 * (x + 5.0) ** 2
    b = -0.5 * (x - 5.0) ** 2
    m = max(a, b)
    return m + np.log(np.exp(a - m) + np.exp(b - m)) - np.log(2.0)


def logp_t3(x):
    # 自由度 3 的 Student-t log 密度（忽略常数）：-(nu+1)/2 * log(1+x^2/nu)
    return -2.0 * np.log(1.0 + x * x / 3.0)


# ---------- 诊断量 ----------
def split_chains(chains):
    m, n = chains.shape
    half = n // 2
    return np.vstack([chains[:, :half], chains[:, -half:]])


def rhat_basic(chains):
    chains = np.asarray(chains, float)
    m, n = chains.shape
    means = chains.mean(axis=1)
    W = chains.var(axis=1, ddof=1).mean()
    B = n * means.var(ddof=1)
    if W <= 1e-14:
        return float("inf")
    var_plus = (n - 1.0) / n * W + B / n
    return float(np.sqrt(var_plus / W))


def rank_normalize(x):
    r = rankdata(x)
    return norm.ppf((r - 0.375) / (len(x) + 0.25))


def rhat_rank(chains):
    sc = split_chains(chains)
    z = rank_normalize(sc.ravel()).reshape(sc.shape)
    return rhat_basic(z)


def rhat_folded(chains):
    sc = split_chains(chains)
    med = float(np.median(sc.ravel()))
    folded = np.abs(sc - med)
    z = rank_normalize(folded.ravel()).reshape(folded.shape)
    return rhat_basic(z)


def rhat_all(chains):
    classic = rhat_basic(chains)
    split = rhat_basic(split_chains(chains))
    rank = rhat_rank(chains)
    folded = rhat_folded(chains)
    return {"classic": classic, "split": split, "rank": rank,
            "folded": folded, "rhat": max(rank, folded)}


def iat_single(x):
    """Geyer initial-positive-monotone 自相关和的积分自相关时间。"""
    x = np.asarray(x, float)
    x = x - x.mean()
    n = len(x)
    nfft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(x, nfft)
    acov = np.fft.irfft(f * np.conj(f), nfft)[:n] / n
    if acov[0] <= 1e-14:
        return 1.0
    rho = acov / acov[0]
    # Geyer initial positive sequence：相邻偶数/奇数滞后成对求和，长度须对齐
    odd = rho[1:2 * ((n - 1) // 2):2]
    even = rho[2:2 * ((n - 1) // 2) + 1:2]
    pairs = odd + even
    pos = []
    for p in pairs:
        if p <= 0:
            break
        pos.append(p)
    if not pos:
        return 1.0
    mono = np.minimum.accumulate(np.asarray(pos))
    tau = -1.0 + 2.0 * float(mono.sum())
    return max(tau, 1.0)


def ess_of_chains(chains):
    """多链 ESS：合并自相关时间，按链长缩放。"""
    m, n = chains.shape
    taus = [iat_single(chains[k]) for k in range(m)]
    tau_bar = float(np.mean(taus))
    return float(m * n / tau_bar), tau_bar


def main():
    res = {}
    rng = np.random.default_rng(SEED)

    # ---- 实验1：过度离散初始化 → 收敛过程（trace + 各窗口 R-hat）----
    inits = rng.normal(0.0, 5.0, 4)
    chains1 = np.empty((4, 4000))
    acc1 = []
    for k in range(4):
        chains1[k], a = rw_metropolis(logp_normal, inits[k], 1.2, 4000,
                                      np.random.default_rng(SEED + 100 + k))
        acc1.append(a)
    windows = [100, 300, 800, 2000, 4000]
    rhat_curve = [rhat_all(chains1[:, :w])["rhat"] for w in windows]
    res["exp1"] = {
        "init": inits.tolist(),
        "accept_rate": float(np.mean(acc1)),
        "windows": windows,
        "rhat_curve": rhat_curve,
        "full": rhat_all(chains1),
        "ess_full": ess_of_chains(chains1)[0],
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for k in range(4):
        axes[0].plot(chains1[k], lw=0.6, alpha=0.8, label="chain %d" % (k + 1))
    axes[0].axhline(0.0, color="k", ls="--", lw=1)
    axes[0].set_xlabel("iteration"); axes[0].set_ylabel("x")
    axes[0].set_title("4 chains start far from the mode")
    axes[0].legend(fontsize=8)
    axes[1].plot(windows, rhat_curve, "o-")
    axes[1].axhline(1.01, color="r", ls="--", lw=1, label="1.01 threshold")
    axes[1].set_xscale("log"); axes[1].set_xlabel("iterations used")
    axes[1].set_ylabel("rank-normalized split R-hat")
    axes[1].set_title("R-hat falls as chains mix")
    axes[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig01_trace_rhat.png"), dpi=130); plt.close()

    # ---- 实验2：步长 → 接受率 → ESS（倒 U）----
    steps = [0.15, 0.4, 0.8, 1.5, 2.5, 4.0, 7.0, 12.0]
    acc_s, ess_s, iat_s = [], [], []
    for idx, st in enumerate(steps):
        ch = np.empty((3, 3000))
        ac = []
        for k in range(3):
            ch[k], a = rw_metropolis(logp_normal, 0.0, st, 3000,
                                     np.random.default_rng(SEED + 200 + 10 * idx + k))
            ac.append(a)
        e, tau = ess_of_chains(ch)
        acc_s.append(float(np.mean(ac)))
        ess_s.append(e)
        iat_s.append(tau)
    best = int(np.argmax(ess_s))
    res["exp2"] = {
        "steps": steps, "accept": acc_s, "ess": ess_s, "iat": iat_s,
        "best_step": steps[best], "best_ess": ess_s[best],
    }

    fig, ax1 = plt.subplots(figsize=(8.5, 4.4))
    ax1.plot(steps, acc_s, "o-", color="#1f77b4", label="acceptance rate")
    ax1.set_xlabel("proposal step size"); ax1.set_ylabel("acceptance rate", color="#1f77b4")
    ax2 = ax1.twinx()
    ax2.plot(steps, ess_s, "s--", color="#d62728", label="ESS")
    ax2.set_ylabel("ESS (of 9000 draws)", color="#d62728")
    ax1.axvline(steps[best], color="gray", ls=":")
    ax1.set_title("ESS peaks at an intermediate step size")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig02_step_ess.png"), dpi=130); plt.close()

    # ---- 实验3：多峰卡住 —— R-hat 绿灯但均值完全错 ----
    # 4 条链都从 +5 峰出发，步长小到跨不过中间的谷
    ch_green = np.empty((4, 6000))
    for k in range(4):
        ch_green[k], _ = rw_metropolis(logp_bimodal, 5.0, 0.30, 6000,
                                       np.random.default_rng(SEED + 300 + k))
    rg = rhat_all(ch_green)
    eg, _ = ess_of_chains(ch_green)
    mean_green = float(ch_green.mean())
    frac_left_green = float((ch_green < 0).mean())
    # 对照：从 -5/+5 混合出发 + 更大步长，能跨峰
    ch_mix = np.empty((4, 6000))
    for k in range(4):
        x0 = -5.0 if k % 2 == 0 else 5.0
        ch_mix[k], _ = rw_metropolis(logp_bimodal, x0, 1.6, 6000,
                                     np.random.default_rng(SEED + 320 + k))
    rm = rhat_all(ch_mix)
    mean_mix = float(ch_mix.mean())
    frac_left_mix = float((ch_mix < 0).mean())
    res["exp3"] = {
        "true_mean": 0.0,
        "stuck": {"rhat": rg, "ess": eg, "mean": mean_green,
                  "frac_left": frac_left_green, "bias": abs(mean_green)},
        "mixing": {"rhat": rm, "ess": ess_of_chains(ch_mix)[0], "mean": mean_mix,
                   "frac_left": frac_left_mix, "bias": abs(mean_mix)},
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].hist(ch_green.ravel(), bins=70, density=True, color="#d62728", alpha=0.75)
    axes[0].axvline(0.0, color="k", ls="--", label="true mean = 0")
    axes[0].axvline(mean_green, color="blue", lw=2, label="sample mean = %.2f" % mean_green)
    axes[0].set_title("All 4 chains trapped in +5 mode\nR-hat=%.3f (green)" % rg["rhat"])
    axes[0].legend(fontsize=8)
    axes[1].hist(ch_mix.ravel(), bins=70, density=True, color="#2ca02c", alpha=0.75)
    axes[1].axvline(0.0, color="k", ls="--", label="true mean = 0")
    axes[1].axvline(mean_mix, color="blue", lw=2, label="sample mean = %.2f" % mean_mix)
    axes[1].set_title("Chains cross both modes\nR-hat=%.3f" % rm["rhat"])
    axes[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig03_multimodal_trap.png"), dpi=130); plt.close()

    # ---- 实验4：非平稳方差链 —— 经典 R-hat 失灵，folded/rank 报警 ----
    # 链1-3 稳定 N(0,1)；链4 前半 N(0,1)、后半 N(0,2.5)（方差漂移）
    rng4 = np.random.default_rng(SEED + 400)
    ch_scale = np.empty((4, 4000))
    for k in range(3):
        ch_scale[k], _ = rw_metropolis(logp_normal, 0.0, 1.2, 4000,
                                       np.random.default_rng(SEED + 410 + k))
    half, _ = rw_metropolis(logp_normal, 0.0, 1.2, 2000, np.random.default_rng(SEED + 415))
    wide, _ = rw_metropolis(lambda x: -0.5 * x * x / (2.5 ** 2), 0.0, 3.0, 2000,
                            np.random.default_rng(SEED + 416))
    ch_scale[3] = np.concatenate([half, wide])
    r_scale = rhat_all(ch_scale)
    res["exp4"] = {"rhat": r_scale,
                   "chain4_sd_first": float(ch_scale[3, :2000].std()),
                   "chain4_sd_second": float(ch_scale[3, 2000:].std())}

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    labels = ["classic", "split", "rank", "folded"]
    vals = [r_scale[k] for k in labels]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    bars = ax.bar(labels, vals, color=colors, alpha=0.85)
    ax.axhline(1.01, color="k", ls="--", lw=1)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, "%.3f" % v, ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("R-hat"); ax.set_title("A chain with drifting scale: which diagnostic reacts?")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig04_scale_drift.png"), dpi=130); plt.close()

    # ---- 实验5：厚尾目标下，链长 → ESS / MCSE；尾部二值指示的 ESS 反转 ----
    lengths = [500, 1000, 2000, 4000, 8000]
    ess_v, mcse_v, tail_ess_v = [], [], []
    for L in lengths:
        ch = np.empty((4, L))
        for k in range(4):
            ch[k], _ = rw_metropolis(logp_t3, 0.0, 1.8, L,
                                     np.random.default_rng(SEED + 500 + 7 * L + k))
        e, tau = ess_of_chains(ch)
        sd = float(ch.std())
        ess_v.append(e)
        mcse_v.append(sd / np.sqrt(e))
        # 尾部指示：低于该样本 5% 分位（t3 尾部事件），ESS 通常显著低于整体
        thr = float(np.quantile(ch, 0.05))
        ind = (ch <= thr).astype(float)
        te, _ = ess_of_chains(ind)
        tail_ess_v.append(te)
    # MCSE 的标度律检验：MCSE ~ sd/sqrt(ESS)，故 mcse*sqrt(ess) 应≈常数 sd
    mcse_scaled = [m * np.sqrt(e) for m, e in zip(mcse_v, ess_v)]
    res["exp5"] = {
        "lengths": lengths, "ess": ess_v, "mcse": mcse_v, "tail_ess": tail_ess_v,
        "tail_ratio_last": tail_ess_v[-1] / ess_v[-1],
        "mcse_scaled": mcse_scaled,
        "mcse_scaled_spread": float(max(mcse_scaled) - min(mcse_scaled)),
    }

    fig, ax1 = plt.subplots(figsize=(8.5, 4.4))
    ax1.plot(lengths, ess_v, "o-", color="#1f77b4", label="bulk ESS")
    ax1.set_xlabel("draws per chain (x4 chains)"); ax1.set_ylabel("bulk ESS", color="#1f77b4")
    ax1.legend(loc="upper left", fontsize=8)
    ax2 = ax1.twinx()
    ax2.plot(lengths, tail_ess_v, "s--", color="#d62728", label="tail-flag ESS (x<q05)")
    ax2.set_ylabel("tail-flag ESS", color="#d62728")
    ax2.legend(loc="lower right", fontsize=8)
    ax1.set_title("Longer chains raise both; a rare tail flag mixes faster")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig05_chain_length.png"), dpi=130); plt.close()

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(res, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
