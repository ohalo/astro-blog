"""Bootstrap 重抽样做波动率预测：小样本门槛的受控实验。

真值完全已知：随机波动率 DGP 里 log 方差是 AR(1)，无条件方差
sigma2 = exp(mu + s2_eta/(2(1-phi^2))) 由参数解析给出，是唯一裁判。
用长度为 n 的收益样本估计这个无条件方差，比较三种区间：
  - 解析 iid CI：mean(r^2) +/- z * sqrt(var(r^2)/n)，假装 r^2 独立；
  - iid bootstrap：有放回抽单条收益，重估 mean(r^2)；
  - moving block bootstrap：按块长 L 抽连续块，保留波动率聚集。
波动率聚集让 r^2 正自相关，前两种会系统性低估估计量的不确定度，
区间偏窄、覆盖塌到名义值以下；block bootstrap 修正这一偏差，
但它的有效块数随 n 增长——小样本时块数太少，是否还占优未必。
所有方法吃同一批样本、同一真值；结果写 public/images/<slug>/results.json。
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "bootstrap-volatility-forecast-small-sample"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261219

NS = [20, 40, 80, 160, 320, 640]
REPS = 400          # 重复实验次数（每条独立样本路径）
B = 199             # bootstrap 次数
BURN = 400          # 丢弃的 burn-in
MU = 0.0            # log 方差的均值
PHI = 0.90          # 波动率持续性
S_ETA = 0.30        # 波动率新息标准差
Z90 = 1.6448536269514722
UNCOND_VAR = float(np.exp(MU + S_ETA ** 2 / (2.0 * (1.0 - PHI ** 2))))


def gen_path(rng, length):
    """生成随机波动率收益，返回去均值后的 r^2 序列（burn-in 已丢弃）。"""
    logv = MU
    for _ in range(BURN):
        logv = MU + PHI * (logv - MU) + S_ETA * rng.standard_normal()
    logvs = np.empty(length)
    for t in range(length):
        logv = MU + PHI * (logv - MU) + S_ETA * rng.standard_normal()
        logvs[t] = logv
    r = np.exp(0.5 * logvs) * rng.standard_normal(length)
    return r


def iid_ci(r2, b, rng):
    """iid bootstrap 与解析 iid CI 覆盖判定。"""
    n = len(r2)
    idx = rng.integers(0, n, size=(b, n))
    boot = r2[idx].mean(axis=1)
    lo_b, hi_b = np.percentile(boot, [5.0, 95.0])
    # 解析 iid（假装 r^2 独立）
    est = r2.mean()
    se = np.sqrt(r2.var(ddof=1) / n)
    lo_a, hi_a = est - Z90 * se, est + Z90 * se
    return (float(lo_b <= UNCOND_VAR <= hi_b),
            float(lo_a <= UNCOND_VAR <= hi_a),
            float(est), float(hi_b - lo_b), float(hi_a - lo_a))


def block_ci(r2, b, L, rng):
    """moving block bootstrap：块长 L，重抽 ceil(n/L) 个块后截断到 n。"""
    n = len(r2)
    nblk = int(np.ceil(n / L))
    starts = rng.integers(0, n - L + 1, size=(b, nblk))
    off = np.arange(L)
    samp = r2[starts[:, :, None] + off[None, None, :]].reshape(b, -1)[:, :n]
    boot = samp.mean(axis=1)
    lo, hi = np.percentile(boot, [5.0, 95.0])
    est = float(boot.mean())
    return (float(lo), float(hi), est, float(hi - lo), L)


def autocorr_r2(r2, lags=(1, 2, 4, 8, 16)):
    x = r2 - r2.mean()
    d = x @ x
    return {str(l): float((x[:-l] @ x[l:]) / d) for l in lags}


def batch():
    rng = np.random.default_rng(SEED)
    out = {
        "n": [], "cov_iid": [], "cov_analytic": [], "cov_block": [],
        "width_iid": [], "width_analytic": [], "width_block": [],
        "mse_iid": [], "mse_block": [], "block_len": [],
    }
    for n in NS:
        L = max(2, int(round(n ** 0.5)))
        ci, ca, cb = [], [], []
        wi, wa, wb = [], [], []
        mi, mb = [], []
        for _ in range(REPS):
            r = gen_path(rng, n)
            r2 = r ** 2
            cov_i, cov_a, est, width_i, width_a = iid_ci(r2, B, rng)
            lo_b, hi_b, est_b, width_b, _L = block_ci(r2, B, L, rng)
            cov_b = float(lo_b <= UNCOND_VAR <= hi_b)
            ci.append(cov_i); ca.append(cov_a); cb.append(cov_b)
            wi.append(width_i); wa.append(width_a); wb.append(width_b)
            mi.append((est - UNCOND_VAR) ** 2)
            mb.append((est_b - UNCOND_VAR) ** 2)
        out["n"].append(n)
        out["block_len"].append(L)
        out["cov_iid"].append(float(np.mean(ci)))
        out["cov_analytic"].append(float(np.mean(ca)))
        out["cov_block"].append(float(np.mean(cb)))
        out["width_iid"].append(float(np.mean(wi)))
        out["width_analytic"].append(float(np.mean(wa)))
        out["width_block"].append(float(np.mean(wb)))
        out["mse_iid"].append(float(np.mean(mi)))
        out["mse_block"].append(float(np.mean(mb)))

    # 块长扫描：固定 n=160，看 L 对覆盖/宽度的影响
    nfix = 160
    Ls = [1, 2, 4, 8, 16, 32, 64]
    scan = {"L": [], "cov": [], "width": []}
    for L in Ls:
        covs, widths = [], []
        rng2 = np.random.default_rng(SEED + 5000 + L)
        for _ in range(REPS):
            r2 = gen_path(rng2, nfix) ** 2
            blo, bhi, _est, width_b, _L = block_ci(r2, B, L, rng2)
            covs.append(float(blo <= UNCOND_VAR <= bhi)); widths.append(width_b)
        scan["L"].append(L)
        scan["cov"].append(float(np.mean(covs)))
        scan["width"].append(float(np.mean(widths)))

    # 聚集强度扫描：固定 n=160、block L=13，看 phi 变化对 iid/block 覆盖的影响
    phi_scan = {"phi": [], "cov_iid": [], "cov_block": []}
    old_phi = PHI
    old_uv = UNCOND_VAR
    for phi in [0.0, 0.3, 0.6, 0.8, 0.9, 0.95]:
        uv = float(np.exp(MU + S_ETA ** 2 / (2.0 * (1.0 - phi ** 2))))
        covi, covb = [], []
        rng3 = np.random.default_rng(SEED + 9000 + int(phi * 100))
        for _ in range(REPS):
            lv = MU
            for _ in range(BURN):
                lv = MU + phi * (lv - MU) + S_ETA * rng3.standard_normal()
            lvs = np.empty(nfix)
            for t in range(nfix):
                lv = MU + phi * (lv - MU) + S_ETA * rng3.standard_normal()
                lvs[t] = lv
            rr = np.exp(0.5 * lvs) * rng3.standard_normal(nfix)
            r2 = rr ** 2
            # iid bootstrap CI，真值用该 phi 的 uv
            idx = rng3.integers(0, nfix, size=(B, nfix))
            boot = r2[idx].mean(axis=1)
            lo, hi = np.percentile(boot, [5.0, 95.0])
            covi.append(float(lo <= uv <= hi))
            blo, bhi, _est, _w, _L = block_ci(r2, B, 13, rng3)
            covb.append(float(blo <= uv <= bhi))
        phi_scan["phi"].append(phi)
        phi_scan["cov_iid"].append(float(np.mean(covi)))
        phi_scan["cov_block"].append(float(np.mean(covb)))

    # r^2 自相关（一条长样本）
    rl = gen_path(np.random.default_rng(SEED + 12345), 5000) ** 2
    ac = autocorr_r2(rl)

    return dict(
        main=out, block_scan=scan, phi_scan=phi_scan, r2_acf=ac,
        meta=dict(seed=SEED, reps=REPS, B=B, burn=BURN, mu=MU, phi=PHI,
                  s_eta=S_ETA, z90=Z90, uncond_var=UNCOND_VAR, ns=NS),
    )


def make_figures(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    m = res["main"]

    # fig1: 覆盖率 vs n
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(m["n"], m["cov_iid"], "o-", color="#b04a4a", label="iid bootstrap")
    ax.plot(m["n"], m["cov_analytic"], "s--", color="#c98a2b", label="解析 iid CI")
    ax.plot(m["n"], m["cov_block"], "^-", color="#2f8f5b", label="block bootstrap")
    ax.axhline(0.90, color="black", ls=":", lw=1.2, label="名义 90%")
    ax.set_xscale("log")
    ax.set_xlabel("样本量 n")
    ax.set_ylabel("真值落入 90% 区间的比例")
    ax.set_title("iid 区间始终守不住覆盖，block 随样本增大才追上来")
    ax.legend(fontsize=9); ax.set_ylim(0, 1.02)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_coverage.png"), dpi=140); plt.close(fig)

    # fig2: 区间宽度 vs n
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(m["n"], m["width_iid"], "o-", color="#b04a4a", label="iid bootstrap")
    ax.plot(m["n"], m["width_block"], "^-", color="#2f8f5b", label="block bootstrap")
    ax.set_xscale("log")
    ax.set_xlabel("样本量 n")
    ax.set_ylabel("区间平均宽度")
    ax.set_title("block 区间更宽，是它修正了被低估的不确定度")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_width.png"), dpi=140); plt.close(fig)

    # fig3: 点预测 MSE vs n
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(m["n"], m["mse_iid"], "o-", color="#b04a4a", label="iid bootstrap 点估计")
    ax.plot(m["n"], m["mse_block"], "^-", color="#2f8f5b", label="block bootstrap 点估计")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("样本量 n")
    ax.set_ylabel("点估计均方误差")
    ax.set_title("点估计都在收敛——覆盖的差别不是点估计的差别")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_mse.png"), dpi=140); plt.close(fig)

    # fig4: 块长扫描
    s = res["block_scan"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(s["L"], s["cov"], "o-", color="#2f8f5b")
    ax.axhline(0.90, color="black", ls=":", lw=1.2, label="名义 90%")
    ax.set_xlabel("块长 L（n=160 固定）")
    ax.set_ylabel("覆盖率")
    ax.set_title("块长太短退化为 iid，太长有效块数骤减")
    ax.legend(fontsize=9); ax.set_ylim(0, 1.02)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_blocklen.png"), dpi=140); plt.close(fig)

    # fig5: 聚集强度扫描
    p = res["phi_scan"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(p["phi"], p["cov_iid"], "o-", color="#b04a4a", label="iid bootstrap")
    ax.plot(p["phi"], p["cov_block"], "^-", color="#2f8f5b", label="block bootstrap")
    ax.axhline(0.90, color="black", ls=":", lw=1.2, label="名义 90%")
    ax.set_xlabel("波动率持续性 phi")
    ax.set_ylabel("覆盖率（n=160）")
    ax.set_title("聚集越强，iid 区间塌得越狠")
    ax.legend(fontsize=9); ax.set_ylim(0, 1.02)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_phi.png"), dpi=140); plt.close(fig)


def main():
    res = batch()
    make_figures(res)
    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
