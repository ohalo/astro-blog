---
title: "Bootstrap 做波动率预测，小样本把结论整个翻过来：iid 区间守不住覆盖，block 也要等样本够大"
description: "随机波动率真值已知的受控实验里，用收益样本估计无条件方差。iid bootstrap 的 90% 区间覆盖率在样本量 20 到 640 的全程都塌在 0.55 到 0.60，与样本量无关；block bootstrap 从 0.52 单调爬到 0.79，且小样本时反而略输 iid——有效块数太少。点估计均方误差两者几乎相同，覆盖的差距纯粹来自区间宽度。块长扫描呈倒 U，波动率持续性从 0 升到 0.95 时 iid 覆盖从 0.865 塌到 0.412。五张真实计算图与自包含代码。"
publishDate: '2026-12-19T12:10:00Z'
tags:
  - 量化
  - 波动率预测
  - Bootstrap
  - 小样本
  - 受控实验
language: zh
difficulty: advanced
image: "/images/bootstrap-volatility-forecast-small-sample/fig1_coverage.png"
---

## 一、结论先行

用 bootstrap 给波动率预测做区间，教科书说得很干脆：收益有波动率聚集，平方收益序列正相关，iid 重抽样会低估估计量的不确定度，所以要用 block bootstrap。这话对，但只在样本够大时才对。本文用一个真值完全已知的受控实验，把这句话的适用边界拆开看。

三条结论，第一条就反直觉：

- **iid 区间的覆盖率与样本量无关地塌掉。** 名义 90% 的区间，样本量从 20 一路增到 640，iid bootstrap 的实际覆盖始终在 0.55 到 0.60 之间，解析 iid 公式也只在 0.57 到 0.62。加大样本救不了它——因为问题不是估计量方差大，而是方差被系统性低估。
- **block bootstrap 会翻盘，但要等样本够大。** 它的覆盖率随样本量从 0.522 单调爬到 0.790。关键在于小样本时它并不占优：n=20 时 block 覆盖 0.522，反而低于 iid 的 0.547。有效块数太少，块内重叠把重抽样噪声又放大了回去。
- **这不是点估计的锅。** 两种方法的点估计均方误差几乎逐档相同（n=640 时 0.0341 对 0.0350）。覆盖率的巨大差别，全部来自区间宽度——block 区间更宽，才勉强贴近真实的不确定度。

一句话：**bootstrap 区间准不准，取决于它敢不敢承认数据里的依赖；而敢不敢承认，取决于你给它多少样本去看清这种依赖。**

## 二、实验为什么这样搭

真值必须已知，否则覆盖率无从谈起。这里用随机波动率模型：对数方差 $h_t=\log \sigma_t^2$ 是一阶自回归，$h_t=\mu+\phi(h_{t-1}-\mu)+\sigma_\eta\varepsilon_t$，收益 $r_t=\exp(h_t/2)z_t$。对数方差的边际分布是正态，于是无条件方差 $\sigma^2=\mathrm{E}[\exp(h_t)]=\exp(\mu+\sigma_\eta^2/(2(1-\phi^2)))$ 有解析真值，取 $\mu=0$、$\phi=0.90$、$\sigma_\eta=0.30$，真值约 1.267。

要估计的量就是这一个无条件方差。每条样本路径丢弃 400 天 burn-in，再截取长度 n 的收益序列。三种区间都吃同一条样本：

1. 解析 iid：用 $\mathrm{mean}(r^2)\pm 1.645\sqrt{\mathrm{var}(r^2)/n}$，假装平方收益彼此独立；
2. iid bootstrap：有放回抽单条收益 199 次，每次重估均值，取 5% 与 95% 分位数；
3. moving block bootstrap：按块长 $L=\sqrt n$ 抽连续块，保留波动率聚集。

每个设定重复 400 次独立路径，统计真值落入区间的比例。另有块长扫描、持续性扫描两组对照。

## 三、覆盖率：iid 守不住，block 慢慢追上来

![三种区间的覆盖率随样本量变化](/images/bootstrap-volatility-forecast-small-sample/fig1_coverage.png)

图一是全文的核心。iid bootstrap（红）与解析 iid（黄）两条线几乎水平，钉在 0.55 到 0.60 之间，无论样本量怎么翻。block bootstrap（绿）则从 n=20 的 0.522 一路爬到 n=640 的 0.790。

关键在小样本端：n=20 和 n=40 时，block 反而略低于 iid。这推翻了"block 永远更好"的想当然。原因是 block 的精度依赖有效块数 $n/L$，而 $L=\sqrt n$，所以有效块数其实是 $\sqrt n$：n=20 时只有约 4.5 个块，块与块之间高度重叠，bootstrap 分布本身抖动剧烈，区间位置飘忽，覆盖反而不如朴素的 iid。只有样本涨到几百，有效块数够多，block 才真正把依赖结构估出来。

值得注意的是，即便是 n=640，block 的 0.790 也还没摸到名义的 0.90。这说明 90% 的区间在这里 $\phi=0.90$ 的强聚集下仍是乐观的——波动率聚集让平方收益的方差估计收敛得比 iid 理论慢得多。

## 四、宽度：block 赢在敢把区间撑开

![三种区间的平均宽度随样本量变化](/images/bootstrap-volatility-forecast-small-sample/fig2_width.png)

图二解释了覆盖差别的来源。所有区间的宽度都随样本量收缩，但 block（绿）在每一档都比 iid（红）更宽：n=640 时 0.485 对 0.312，宽出约 55%。

这份多出来的宽度不是浪费，而是对低估不确定度的修正。平方收益序列的正自相关（滞后一阶约 0.154）意味着 n 个观测里根本没有 n 份独立信息，样本均值的真实标准误比 iid 公式给出的更大。iid bootstrap 把重复信息当成独立信息，区间自然偏窄，真值便频繁落在区间之外。block 通过连续抽样把这种冗余保留下来，区间因而更宽、更接近诚实。

## 五、点估计：两者几乎不分高下

![点估计均方误差随样本量变化](/images/bootstrap-volatility-forecast-small-sample/fig3_mse.png)

有人会怀疑，是不是 block 的点估计本身更准，才带来更高的覆盖。图三否掉了这个解释。两条均方误差曲线几乎重合：n=20 时 0.902 对 0.969，n=640 时 0.0341 对 0.0350，iid 甚至略小一点。两者都在按 $1/n$ 的速率收敛。

于是结论变得干净：**覆盖率的差别不是点估计的差别，而是区间构造的差别。** 两个方法给出的中心差不多，一个把区间撑得够宽，另一个不够宽。评估一个区间方法，只看点估计精度会完全错过这个要害。

## 六、块长的倒 U 与持续性的绞杀

![块长扫描：覆盖率对块长呈倒 U](/images/bootstrap-volatility-forecast-small-sample/fig4_blocklen.png)

固定 n=160，扫描块长 L。图四呈倒 U：L=1 时 block 退化为 iid，覆盖 0.575；L 增到 16 时升到 0.713 的峰值；L 再增到 64 时又跌回 0.527。块长太短抓不住依赖，太长则有效块数骤减（n=160、L=64 只剩 2.5 个块），两头都坏。中间那段才是对的尺度。

![持续性扫描：聚集越强 iid 塌得越狠](/images/bootstrap-volatility-forecast-small-sample/fig5_phi.png)

图五把持续性 $\phi$ 从 0 扫到 0.95。$\phi=0$ 时收益几乎独立，iid 覆盖 0.865，接近名义；$\phi$ 升到 0.95，iid 塌到 0.412，block 则守在 0.555。两条线一起下滑，但 iid 滑得更快。这印证了机制：聚集越强，独立假设越离谱，iid 区间越不可信。也提醒我们，波动率聚集本身是市场常态，iid bootstrap 在这类问题上的覆盖不足不是偶发事故，而是系统偏差。

## 七、边界与结语

必须诚实说明几点。第一，真值是无条件方差，是一个长期平均量；若预测目标是下一期条件波动率，最优预测还要用到最近的状态，本文的三种方法都没有用近期信息，结论不直接适用。第二，block bootstrap 的块长取 $\sqrt n$ 只是惯例，图四说明它并非最优，实务中应按数据的自相关长度来定。第三，覆盖率的估计基于 400 条路径，标准误约 0.02，图上的小差距要谨慎解读。第四，方差比真实的金融收益过程简单，加入杠杆效应与厚尾后，iid 的低估可能更严重。

主结论不依赖这些细节：**在波动率聚集下，iid bootstrap 的区间覆盖是系统性失守，样本量救不了；block bootstrap 能修复，但要等有效块数足够，小样本时它可能反而不如 iid。** 给波动率预测做区间，先问数据里有没有依赖，再问样本够不够看清它——顺序反了，区间就会给你虚假的安全感。

```python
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
```


## 参考文献

- Efron, B. (1979), Bootstrap Methods: Another Look at the Jackknife, *Annals of Statistics* 7(1).
- Künsch, H. R. (1989), The Jackknife and the Bootstrap for General Stationary Observations, *Annals of Statistics* 17(3).
- Politis, D. N. 与 Romano, J. P. (1994), The Stationary Bootstrap, *Journal of the American Statistical Association* 89(428).
- Andersen, T. G., Bollerslev, T. 与 Diebold, F. X. (1998), Answering the Skeptics: Yes, Standard Volatility Models Do Provide Accurate Forecasts, *International Economic Review* 39(4).
