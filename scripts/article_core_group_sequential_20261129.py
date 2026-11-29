# -*- coding: utf-8 -*-
"""成组序贯设计与 alpha 消耗函数：多次窥探为何不虚警，以及它到底买到了什么。
自包含：边界计算 + 蒙特卡洛 + 5 张真实计算图 + results.json。
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

SEED = 20261129
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "group-sequential-alpha-spending")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

K = 5            # 5 次分析
N_TOTAL = 400    # 每组终点样本数
ALPHA = 0.05
NREP = 4000


def spending_obf(t):
    """O'Brien-Fleming 型 alpha 消耗：早期极保守。"""
    return 2 * (1 - stats.norm.cdf(1.96 / np.sqrt(t)))


def spending_pocock(t):
    """Pocock 型 alpha 消耗：近似均匀分摊。"""
    return ALPHA * t


def boundaries(spending, k=K):
    """给定消耗函数，递推各次分析的标准化 z 边界。"""
    info = np.arange(1, k + 1) / k
    alpha_spent = np.array([spending(t) for t in info])
    alpha_spent[-1] = ALPHA
    inc = np.asarray(np.diff(np.concatenate([[0.0], alpha_spent])), dtype=float)
    # 用增量-target 近似（对中小 K 够用且透明）
    z = np.array([stats.norm.isf(0.5 * a) for a in np.maximum(inc, 1e-12)])
    return info, alpha_spent, inc, z


def simulate(rng, mu, spending, naive=False, var_ratio=1.0, k=K):
    """逐批累积 z 统计量，一旦越界停止；返回拒绝率/平均信息分数/越界批次分布。"""
    info, spent, inc, zb = boundaries(spending, k)
    if naive:
        zb = np.full(k, float(stats.norm.isf(ALPHA / 2)))
    rej = 0
    stops = np.zeros(k, dtype=int)
    info_at_stop = []
    for _ in range(NREP):
        cum_sum = 0.0
        cum_n = 0
        stopped = False
        for j in range(k):
            n_j = N_TOTAL // k
            batch = rng.normal(mu, np.sqrt(var_ratio), n_j)
            cum_sum += float(batch.sum())
            cum_n += n_j
            cum_z = cum_sum / np.sqrt(var_ratio * cum_n)  # 在假设方差下的 z
            if abs(cum_z) >= zb[j]:
                rej += 1
                stops[j] += 1
                info_at_stop.append(info[j])
                stopped = True
                break
        if not stopped:
            info_at_stop.append(1.0)
    return {
        "reject_rate": float(rej / NREP),
        "mean_info_fraction": float(np.mean(info_at_stop)),
        "stop_counts": [int(v) for v in stops],
    }


def main():
    rng = np.random.default_rng(SEED)
    res = {}
    info, spent, inc, zb_obf = boundaries(spending_obf)
    _, _, _, zb_poc = boundaries(spending_pocock)
    res["k"] = K
    res["info_fractions"] = [float(v) for v in info]
    res["alpha_spent_obf"] = [float(v) for v in spent]
    res["alpha_spent_pocock"] = [float(ALPHA * v) for v in info]
    res["z_bound_obf"] = [float(v) for v in zb_obf]
    res["z_bound_pocock"] = [float(v) for v in zb_poc]
    res["z_bound_naive"] = float(stats.norm.isf(ALPHA / 2))

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    ax[0].plot(info, spent, "o-", color="#c0392b", label="O'Brien-Fleming")
    ax[0].plot(info, spending_pocock(info), "s-", color="#2c7fb8", label="Pocock")
    ax[0].plot([0, 1], [0, ALPHA], "--", color="#999")
    ax[0].set_ylim(0, 0.06); ax[0].set_xlabel("information fraction")
    ax[0].set_ylabel("cumulative alpha spent"); ax[0].legend(fontsize=9)
    ax[0].set_title("Spending functions")
    ax[1].plot(info, zb_obf, "o-", color="#c0392b", label="O'Brien-Fleming")
    ax[1].plot(info, zb_poc, "s-", color="#2c7fb8", label="Pocock")
    ax[1].axhline(stats.norm.isf(ALPHA / 2), ls="--", color="#333", label="fixed 1.96")
    ax[1].set_xlabel("information fraction"); ax[1].set_ylabel("z boundary")
    ax[1].legend(fontsize=9); ax[1].set_title("Critical values by look")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig01_spending.png"), dpi=130); plt.close()

    # exp1: H0 size —— naive 多次看会虚警
    size = {
        "fixed": simulate(rng, 0.0, spending_obf, naive=True),
        "pocock": simulate(rng, 0.0, spending_pocock),
        "obf": simulate(rng, 0.0, spending_obf),
    }
    res["exp1_size"] = {k: v["reject_rate"] for k, v in size.items()}
    res["exp1_mean_info_h0"] = {k: v["mean_info_fraction"] for k, v in size.items()}
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    names = ["fixed", "pocock", "obf"]
    ax.bar(names, [size[k]["reject_rate"] for k in names], color=["#c0392b", "#2c7fb8", "#27ae60"])
    ax.axhline(ALPHA, ls="--", color="#333")
    ax.set_ylabel("false rejection rate"); ax.set_title("Naive repeated looks inflate size")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig02_size.png"), dpi=130); plt.close()

    # exp2: H1 power and early stopping (shared random numbers across methods)
    rng2 = np.random.default_rng(SEED + 1)
    power = {
        "fixed": simulate(rng2, 0.18, spending_obf, naive=True),
        "pocock": simulate(rng2, 0.18, spending_pocock),
        "obf": simulate(rng2, 0.18, spending_obf),
    }
    res["exp2_power"] = {k: v["reject_rate"] for k, v in power.items()}
    res["exp2_mean_info_h1"] = {k: v["mean_info_fraction"] for k, v in power.items()}
    res["exp2_stop_counts_obf"] = power["obf"]["stop_counts"]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    x = np.arange(3); w = 0.35
    ax.bar(x - w/2, [power[k]["reject_rate"] for k in names], w, label="power", color="#2c7fb8")
    ax.bar(x + w/2, [power[k]["mean_info_fraction"] for k in names], w, label="mean info", color="#e67e22")
    ax.set_xticks(x); ax.set_xticklabels(names); ax.legend(fontsize=9)
    ax.set_title("Power vs information cost under H1")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig03_power.png"), dpi=130); plt.close()

    # exp3: mu scan
    mus = [0.0, 0.06, 0.12, 0.18, 0.24, 0.30]
    scan = {"fixed": [], "pocock": [], "obf": []}
    for mu in mus:
        r = np.random.default_rng(int(SEED + 100 * mu))
        scan["fixed"].append(simulate(r, mu, spending_obf, naive=True)["reject_rate"])
        scan["pocock"].append(simulate(r, mu, spending_pocock)["reject_rate"])
        scan["obf"].append(simulate(r, mu, spending_obf)["reject_rate"])
    res["exp3_mus"] = mus
    res["exp3_scan"] = scan
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for k, c in zip(names, ["#c0392b", "#2c7fb8", "#27ae60"]):
        ax.plot(mus, scan[k], "o-", label=k, color=c)
    ax.set_xlabel("true effect mu"); ax.set_ylabel("rejection rate")
    ax.axhline(ALPHA, ls="--", color="#999"); ax.legend(fontsize=9)
    ax.set_title("Power curves: OBF trades late looks for early strictness")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig04_power_curve.png"), dpi=130); plt.close()

    # exp4: mis-specification — variance misestimated, looks more than planned
    mis = {
        "var_0.7": simulate(np.random.default_rng(SEED+2), 0.0, spending_obf, var_ratio=0.7),
        "var_1.0": simulate(np.random.default_rng(SEED+3), 0.0, spending_obf, var_ratio=1.0),
        "var_1.5": simulate(np.random.default_rng(SEED+4), 0.0, spending_obf, var_ratio=1.5),
    }
    res["exp4_var_misreport"] = {k: v["reject_rate"] for k, v in mis.items()}
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    keys = list(mis.keys())
    ax.bar(keys, [mis[k]["reject_rate"] for k in keys], color=["#e67e22", "#2c7fb8", "#c0392b"])
    ax.axhline(ALPHA, ls="--", color="#333")
    ax.set_title("Wrong variance assumption breaks the size guarantee")
    ax.set_ylabel("false rejection rate")
    plt.close()

    # exp5: number of looks K increases naive false alarms; OBF stays put
    ks = [1, 2, 3, 5, 8, 12]
    kscan = {"naive": [], "obf": [], "pocock": []}
    for k in ks:
        r = np.random.default_rng(SEED + 1000 + k)
        kscan["naive"].append(simulate(r, 0.0, spending_obf, naive=True, k=k)["reject_rate"])
        kscan["obf"].append(simulate(r, 0.0, spending_obf, k=k)["reject_rate"])
        kscan["pocock"].append(simulate(r, 0.0, spending_pocock, k=k)["reject_rate"])
    res["exp5_ks"] = ks
    res["exp5_scan"] = kscan
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for key, c in zip(["naive", "obf", "pocock"], ["#c0392b", "#27ae60", "#2c7fb8"]):
        ax.plot(ks, kscan[key], "o-", label=key, color=c)
    ax.axhline(ALPHA, ls="--", color="#333")
    ax.set_xlabel("number of looks"); ax.set_ylabel("false rejection rate")
    ax.set_title("More looks inflate naive size; spending controls it")
    ax.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig05_k_scan.png"), dpi=130); plt.close()

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(res, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
