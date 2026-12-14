# -*- coding: utf-8 -*-
"""Bootstrap 重抽样做资产配置：小样本门槛的受控实验。

本文所有数字的唯一来源。固定种子现场生成数据，不读外部文件。
与本站《Bootstrap 筛选在小样本把结论翻过来》《分位数回归做配置，样本量才是那道门槛》
互补：那两篇分别问因子筛选的误报门槛与 QR 配置的样本门槛，本篇问的是
「对样本均值与协方差做重抽样平均」能否在 T 接近 N 时救回均值方差配置。

运行后在 public/images/bootstrap-portfolio-allocation-small-sample/ 写 5 张图与 results.json，
并在标准输出打印同一份 JSON。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "bootstrap-portfolio-allocation-small-sample")
os.makedirs(OUT, exist_ok=True)

N = 10                      # 资产数
REPS = 240                  # 蒙特卡洛重复
T_MAX, HOLD = 3200, 240      # 主样本最长训练窗 / 独立持有期
TS = [20, 30, 50, 80, 120, 200, 400, 800, 1600, 3200]
B = 200                     # Bootstrap 重抽样行数
BASE_SEED = 20261214
MU = np.linspace(0.0002, 0.0011, N)            # 真均值（日）
BETA_F = np.linspace(0.5, 1.5, N)              # 因子载荷
SIG2_F = 1.0e-4                                # 共同因子方差
SIG2_E = 0.5e-4 * (1.0 + 0.12 * np.arange(N))  # 特质方差
COV = SIG2_F * np.outer(BETA_F, BETA_F) + np.diag(SIG2_E)
ONES = np.ones(N)
ANN = np.sqrt(252.0)
def _tangency(mu, cov):
    a = np.linalg.solve(cov, mu)
    b = np.linalg.solve(cov, ONES)
    lam = (ONES @ a - 1.0) / (ONES @ b)
    return a - lam * b


def _proj_simplex(v):
    """逐行欧氏投影到 {w>=0, sum(w)=1}；避免小样本近奇异解出荒谬杠杆。"""
    x = np.asarray(v)
    srt = np.sort(x, axis=-1)[..., ::-1]
    cum = np.cumsum(srt, axis=-1)
    j = np.arange(1, x.shape[-1] + 1)
    cond = srt - (cum - 1.0) / j > 0
    rho = np.maximum(np.sum(cond, axis=-1), 1)
    theta = (np.take_along_axis(cum, (rho - 1)[..., None], axis=-1)[..., 0] - 1.0) / rho
    return np.maximum(x - theta[..., None], 0.0)


W_ORACLE = _proj_simplex(_tangency(MU, COV))


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def _mv(mu, cov):
    """带满仓预算约束的切线组合：w = Σ⁻¹(μ − λ1)，λ 使 1'w=1。"""
    c = cov.copy()
    c.flat[::N + 1] += 1e-12 * np.trace(c) / N
    a = np.linalg.solve(c, mu)
    b = np.linalg.solve(c, ONES)
    lam = (ONES @ a - 1.0) / (ONES @ b)
    return _proj_simplex(a - lam * b)


def _minvar(cov):
    """全局最小方差组合（和为 1），只做方差目标对照组。"""
    v = np.linalg.solve(cov, ONES)
    return _proj_simplex(v / np.sum(v))


def _resample_w(X, b=B, block=0, seed=0):
    """重抽样均值方差权重：iid 行自助或定长块自助，返回 (b,N) 权重。"""
    t = X.shape[0]
    rng = np.random.default_rng(seed)
    if block > 0:
        starts = rng.integers(0, t, size=(b, max(1, t // block)))
        idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(b, -1) % t
        idx = idx[:, :t]
    else:
        idx = rng.integers(0, t, size=(b, t))
    xb = X[idx]                                       # (b,t,N)
    mb = xb.mean(axis=1)
    xc = xb - mb[:, None, :]
    cb = np.einsum("btn,btm->bnm", xc, xc) / max(t - 1, 1)
    cb += np.eye(N)[None, :, :] * (1e-12 * np.trace(cb, axis1=1, axis2=2) / N)[:, None, None]
    aa = np.linalg.solve(cb, mb[:, :, None])[..., 0]
    bb = np.linalg.solve(cb, np.ones((b, N, 1)))[..., 0]
    lam = (np.sum(aa, axis=1) - 1.0) / np.sum(bb, axis=1)
    wb = _proj_simplex(aa - lam[:, None] * bb)
    return wb, mb


def _panel(seed, phi=0.0):
    """共同因子可带 AR(1) 记忆，特质噪声始终 iid。返回训练主样本与独立持有期。"""
    rng = np.random.default_rng(seed)
    n = T_MAX + HOLD
    if phi == 0.0:
        f = rng.standard_normal(n)
    else:
        f = np.empty(n)
        f[0] = rng.standard_normal()
        for k in range(1, n):
            f[k] = phi * f[k - 1] + np.sqrt(1 - phi * phi) * rng.standard_normal()
    z = rng.standard_normal((n, N))
    r = (np.sqrt(SIG2_F) * f)[:, None] * BETA_F[None, :] + np.sqrt(SIG2_E) * z + MU
    return r


def _sharpe(w, mu, cov):
    m = float(w @ mu)
    v = float(w @ cov @ w)
    return ANN * m / np.sqrt(max(v, 1e-18))


def _metrics(w, r, hold):
    return (_sharpe(w, MU, COV),
            float(np.mean(np.abs(w - W_ORACLE))),
            float(np.max(np.abs(w))),
            ANN * float(np.mean(r @ w)) / max(float(np.std(r @ w, ddof=1)), 1e-12),
            ANN * float(np.mean(hold @ w)) / max(float(np.std(hold @ w, ddof=1)), 1e-12))


def main():
    # 实验 1：T 扫描，所有方法吃同一条路径（嵌套训练窗），所有重复固定种子
    rows = {t: {m: [] for m in ("plug", "resamp", "shrink", "minvar", "ew")} for t in TS}
    wins = {t: {"r_p": 0, "r_e": 0, "p_e": 0} for t in TS}
    sr_test = {t: {m: [] for m in ("plug", "resamp", "ew")} for t in TS}
    for rep in range(REPS):
        panel = _panel(BASE_SEED + rep)
        hold = panel[T_MAX:]
        for t in TS:
            x = panel[:t]
            mu = x.mean(axis=0)
            xc = x - mu
            cov = xc.T @ xc / (t - 1)
            wp = _mv(mu, cov)
            wr = _resample_w(x, seed=990000 + rep * 101 + t)[0].mean(axis=0)
            d = np.sqrt(np.diag(cov))
            corr = cov / np.maximum(np.outer(d, d), 1e-18)
            np.fill_diagonal(corr, 1.0)
            target = np.outer(d, d) * 0.3 + np.eye(N) * 0.7 * np.diag(cov)
            ws = _mv(mu, 0.7 * cov + 0.3 * target)
            wm = _minvar(cov)
            we = ONES / N
            for name, w in (("plug", wp), ("resamp", wr), ("shrink", ws),
                            ("minvar", wm), ("ew", we)):
                rows[t][name].append(_metrics(w, x, hold))
            if _sharpe(wr, MU, COV) > _sharpe(wp, MU, COV):
                wins[t]["r_p"] += 1
            if _sharpe(wr, MU, COV) > _sharpe(we, MU, COV):
                wins[t]["r_e"] += 1
            if _sharpe(wp, MU, COV) > _sharpe(we, MU, COV):
                wins[t]["p_e"] += 1
            for name, w in (("plug", wp), ("resamp", wr), ("ew", we)):
                sr_test[t][name].append(_sharpe(w, MU, COV))

    exp1 = []
    for t in TS:
        row = {"T": t}
        for name in rows[t]:
            arr = np.array(rows[t][name])
            row[name] = {
                "true_sr_med": float(np.median(arr[:, 0])),
                "true_sr_mean": float(np.mean(arr[:, 0])),
                "true_sr_q10": float(np.quantile(arr[:, 0], 0.10)),
                "true_sr_q90": float(np.quantile(arr[:, 0], 0.90)),
                "hold_sr_med": float(np.median(arr[:, 4])),
                "err_med": float(np.median(arr[:, 1])),
                "maxw_med": float(np.median(arr[:, 2])),
                "maxw_gt1": float(np.mean(arr[:, 2] > 1.0)),
            }
        row["r_beats_p"] = wins[t]["r_p"] / REPS
        row["r_beats_e"] = wins[t]["r_e"] / REPS
        row["p_beats_e"] = wins[t]["p_e"] / REPS
        exp1.append(row)

    # 实验 2：B 的敏感性，在小样本与中等样本各做一次
    exp2 = []
    for t in (30, 200):
        panel = _panel(BASE_SEED + 777)
        x = panel[:t]
        for b in (10, 25, 50, 100, 200, 500):
            wr = _resample_w(x, b=b, seed=31337 + b)[0].mean(axis=0)
            m = _metrics(wr, x, panel[T_MAX:])
            exp2.append({"T": t, "B": b, "true_sr": m[0], "err": m[1], "maxw": m[2]})

    # 实验 3：信号强度 × 样本量，找重抽样相对 plug-in 与等权的翻盘线
    exp3 = []
    for scale in (0.25, 0.5, 1.0, 2.0):
        for t in (20, 40, 80, 200, 800, 3200):
            cnt = {"r_p": 0, "r_e": 0}
            med = {"r": [], "p": [], "e": []}
            for rep in range(90):
                panel = _panel(BASE_SEED + rep)
                x = panel[:t]
                mu = scale * MU
                mu0 = x.mean(axis=0) - MU + mu
                xc = x - x.mean(axis=0)
                cov = xc.T @ xc / (t - 1)
                wp = _mv(mu0, cov)
                wr = _resample_w(x - MU + mu, seed=990000 + rep * 101 + t)[0].mean(axis=0)
                we = ONES / N
                sr = {k: _sharpe(w, mu, COV) for k, w in (("r", wr), ("p", wp), ("e", we))}
                if sr["r"] > sr["p"]:
                    cnt["r_p"] += 1
                if sr["r"] > sr["e"]:
                    cnt["r_e"] += 1
                for k in med:
                    med[k].append(sr[k])
            exp3.append({"scale": scale, "T": t,
                         "r_beats_p": cnt["r_p"] / 90,
                         "r_beats_e": cnt["r_e"] / 90,
                         "sr_r": float(np.median(med["r"])),
                         "sr_p": float(np.median(med["p"])),
                         "sr_e": float(np.median(med["e"]))})

    # 实验 4：因子有 AR(1) 记忆时，iid 自助与块自助的对照
    exp4 = []
    for phi in (0.0, 0.5, 0.8):
        agg = {"iid": [], "block": []}
        for rep in range(90):
            panel = _panel(BASE_SEED + 9000 + rep, phi=phi)
            x = panel[:60]
            wi = _resample_w(x, b=100, seed=53000 + rep)[0].mean(axis=0)
            wb = _resample_w(x, b=100, block=10, seed=53000 + rep)[0].mean(axis=0)
            for k, w in (("iid", wi), ("block", wb)):
                agg[k].append((_sharpe(w, MU, COV), np.mean(np.abs(w - W_ORACLE))))
        for k in agg:
            a = np.array(agg[k])
            exp4.append({"phi": phi, "method": k,
                         "true_sr_med": float(np.median(a[:, 0])),
                         "err_med": float(np.median(a[:, 1]))})

    # 图 1：T 扫描的真实夏普中位数与四分位带
    fig, ax = plt.subplots(figsize=(8, 4.6))
    styles = {"plug": ("#c0392b", "o", "plug-in MV"), "resamp": ("#1f77b4", "s", "Bootstrap 重抽样"),
              "shrink": ("#2ca02c", "^", "协方差收缩"), "ew": ("#7f7f7f", "D", "等权")}
    for k, (c, mk, lab) in styles.items():
        y = [r[k]["true_sr_med"] for r in exp1]
        lo = [r[k]["true_sr_q10"] for r in exp1]
        hi = [r[k]["true_sr_q90"] for r in exp1]
        ax.plot(TS, y, marker=mk, color=c, label=lab, lw=1.8)
        ax.fill_between(TS, lo, hi, color=c, alpha=0.10)
    ax.set_xscale("log")
    ax.set_xticks(TS)
    ax.set_xticklabels([str(t) for t in TS])
    ax.axhline(exp1[-1]["ew"]["true_sr_med"], color="#7f7f7f", ls=":", lw=1)
    ax.set_xlabel("训练样本长度 T（资产数 N=10）")
    ax.set_ylabel("真实口径年化夏普（中位数，虚线为四分位区间）")
    ax.set_title("小样本里重抽样稳住权重，大样本里与 plug-in 并肩")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    _save(fig, "fig1_sharpe_vs_T.png")

    # 图 2：权重误差与极端权重比例
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for k, lab, c in (("plug", "plug-in", "#c0392b"), ("resamp", "重抽样", "#1f77b4"),
                      ("shrink", "收缩", "#2ca02c")):
        axs[0].plot(TS, [r[k]["err_med"] for r in exp1], marker="o", color=c, label=lab)
        axs[1].plot(TS, [r[k]["maxw_gt1"] for r in exp1], marker="o", color=c, label=lab)
    axs[0].set_title("到 oracle 权重的平均绝对距离")
    axs[1].set_title("最大单资产权重 >100% 的重复占比")
    for ax in axs:
        ax.set_xscale("log")
        ax.set_xticks(TS)
        ax.set_xticklabels([str(t) for t in TS])
        ax.set_xlabel("T")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)
    _save(fig, "fig2_weight_error.png")

    # 图 3：B 敏感性
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for t in (30, 200):
        sub = [e for e in exp2 if e["T"] == t]
        axs[0].plot([e["B"] for e in sub], [e["true_sr"] for e in sub], marker="o", label=f"T={t}")
        axs[1].plot([e["B"] for e in sub], [e["err"] for e in sub], marker="s", label=f"T={t}")
    axs[0].set_title("真实夏普 vs 重抽样行数 B")
    axs[1].set_title("权重误差 vs B")
    for ax in axs:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("B")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)
    _save(fig, "fig3_b_sensitivity.png")

    # 图 4：信号强度翻盘线
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for scale in (0.25, 0.5, 1.0, 2.0):
        sub = [e for e in exp3 if abs(e["scale"] - scale) < 1e-9]
        xs = [e["T"] for e in sub]
        axs[0].plot(xs, [e["r_beats_p"] for e in sub], marker="o", label=f"μ 倍数 {scale}")
        axs[1].plot(xs, [e["r_beats_e"] for e in sub], marker="o", label=f"μ 倍数 {scale}")
    axs[0].axhline(0.5, color="k", ls="--", lw=1)
    axs[1].axhline(0.5, color="k", ls="--", lw=1)
    axs[0].set_title("重抽样赢 plug-in 的频率")
    axs[1].set_title("重抽样赢等权的频率")
    for ax in axs:
        ax.set_xscale("log")
        ax.set_xticks([20, 40, 80, 200, 800, 3200])
        ax.set_xticklabels(["20", "40", "80", "200", "800", "3200"])
        ax.set_xlabel("T")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    _save(fig, "fig4_signal_regimes.png")

    # 图 5：时序相关下的 iid 自助 vs 块自助
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for k, lab, c in (("iid", "iid 行自助", "#c0392b"), ("block", "块自助 L=10", "#1f77b4")):
        sub = [e for e in exp4 if e["method"] == k]
        axs[0].plot([e["phi"] for e in sub], [e["true_sr_med"] for e in sub], marker="o", color=c, label=lab)
        axs[1].plot([e["phi"] for e in sub], [e["err_med"] for e in sub], marker="s", color=c, label=lab)
    axs[0].set_title("真实夏普中位数")
    axs[1].set_title("权重误差中位数")
    for ax in axs:
        ax.set_xlabel("共同因子 AR(1) φ")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)
    _save(fig, "fig5_serial_dependence.png")

    result = {
        "设计": {"N": N, "REPS": REPS, "B": B, "T_max": T_MAX, "hold": HOLD,
                 "oracle_w": [float(x) for x in W_ORACLE], "seed": BASE_SEED},
        "exp1_T_scan": exp1,
        "exp2_B_sensitivity": exp2,
        "exp3_signal_regimes": exp3,
        "exp4_serial_dependence": exp4,
    }
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
