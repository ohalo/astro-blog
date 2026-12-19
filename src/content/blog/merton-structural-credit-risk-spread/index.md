---
title: "Merton 信用利差的短端悖论：违约概率在半年内几乎是零，而股权波动率错两成能把 PD 抬升 382 个基点"
description: "V0=100、D=70、sigma_V=20%、r=5% 的受控实验：基准 PD=0.0266、利差 18.96bp，40 万路径 MC 对拍 z=-0.77、风险债相对误差 4e-5；期限结构短端塌陷，T=0.1 时利差 0bp、T=5 年升到 48.6bp、T=10 年又回落到 38.7bp，隐含 hazard 从 0.0167 升到 0.0451 再降到 0.0042 并非平坦；杠杆 D/V 从 0.6 到 0.9 利差 1.98 跳到 273.5bp；KMV 反推 V 的相对误差不到 0.3%，但 sigma_E 错 20% 时 PD 误差高达 382bp——资产价值恢复得准，违约概率照样错得离谱。"
publishDate: '2026-12-19T13:10:00Z'
tags:
  - 量化
  - 信用风险
  - 结构化模型
  - 信用利差
  - 受控实验
language: zh
difficulty: advanced
image: "/images/merton-structural-credit-risk-spread/fig1_term_structure.png"
---

## 一、结论先行

Merton (1974) 把公司股权看成资产价值上的欧式看涨、把风险债看成无风险债减去一份看跌，违约就是到期资产跌破债务面值。这个模型优雅，但拿它去解释真实的信用利差曲线会撞墙。本文用真值已知的受控实验，把撞在哪、为什么撞讲清楚。

三条结论：

- **模型自洽，解析与模拟对得上。** 基准参数下解析违约概率 PD=0.0266、利差 18.96bp；40 万条蒙特卡洛路径的 PD=0.0264，与解析值相差 z=−0.77 个标准误，风险债价值相对误差 4e−5。公式没错。
- **短端利差塌陷是结构性的，不是数值问题。** 期限 T 从 0.02 年到 10 年，利差依次是 0、0、0、0.13、3.64、18.96、39.76、47.27、48.58、38.7bp。违约需要资产在有限时间内跌破面值，时间越短概率指数趋零，利差自然趋零——这就是著名的短期限悖论，也是结构化模型最被人诟病的地方。
- **反推比正推脆弱得多。** KMV 式从股权价值与股权波动率反推资产，资产价值 V 的相对误差不到 0.3%，可一旦股权波动率 sigma_E 估错两成，违约概率误差高达 382bp，而基准 PD 本身才 266bp。**资产恢复得准，不等于违约概率算得准。**

## 二、模型与真值设定

设资产 V 服从风险中性 GBM，债务面值 D、到期 T。令 d1=(ln(V/D)+(r+σ²/2)T)/(σ√T)，d2=d1−σ√T。则股权 E=V·N(d1)−D·e^(−rT)·N(d2)，风险债 B=D·e^(−rT)·N(d2)+V·N(−d1)，风险中性违约概率 PD=N(−d2)，连续复利信用利差 s=−ln(B/D)/T−r。

真值取 V0=100、D=70、σ_V=20%、r=5%、T=1 年，算出 d1=2.13、d2=1.93，E=33.54、B=66.46、PD=0.0266、利差 18.96bp。无风险债是 70·e^(−0.05)=66.59，风险债比它低约 0.13，这就是违约风险在价格上的全部体现。所有后续扫描都固定这套真值，只动一个变量。

这里有个容易被忽略的口径细节：风险债 B 可以理解为无风险债 66.59 减去一份以资产为标的、行权价 D 的看跌期权。违约损失并不是资产归零，而是资产跌到 70 以下的那段缺口——即便违约，债权人通常仍能拿回部分面值，这正是结构化模型里回收率的来源。基准参数下风险债 66.46，相对无风险债只损失约 0.13，折算成年化利差才是 18.96bp。把违约当成全损、或把利差直接当成违约概率，都会把这个数量级关系彻底算错：2.66% 的 PD 对应不到 20bp 的利差，二者之间隔着回收率这道乘数。

## 三、解析对蒙特卡洛：公式是对的

![解析违约概率与蒙特卡洛对拍](/images/merton-structural-credit-risk-spread/fig4_pd_mc.png)

图四先把基线坐实。用同一个种子生成 40 万条到期资产路径，风险中性漂移取 r。模拟违约频率 0.0264 对解析 0.0266，标准误约 0.00025，z=−0.77，落在正常波动范围内；风险债的模拟均值与解析值相对误差只有 4e−5。这说明后面的所有“反常”都不是实现错误，而是模型本身的性质。别急着去代码里找 bug——问题在假设里。

## 四、期限结构：短端塌陷，长端还会回落

![信用利差的期限结构](/images/merton-structural-credit-risk-spread/fig1_term_structure.png)

图一是这篇最该记住的。利差在 T=0.02、0.05、0.1 年时都是 0bp，到 0.25 年才 0.13bp，0.5 年 3.64bp，1 年 18.96bp，2 年 39.76bp，3 年 47.27bp，5 年见顶 48.58bp，10 年反而回落到 38.7bp。

两个现象。第一，短端趋零：违约要求资产在 T 内从 100 跌到 70，时间越短这条路径的概率以指数速度消失，利差跟着塌。真实市场里一年期投资级债的利差远不是零，这就是结构化模型的先天缺陷。第二，长端非单调：很多人以为期限越长利差越大，这里 5 年之后反而下降，因为折现把远期的违约损失压得更狠。任何把 Merton 利差当成期限单调函数的直觉，都被这张图否证。

![从累计违约概率反推的隐含 hazard](/images/merton-structural-credit-risk-spread/fig3_hazard.png)

图三看隐含 hazard。用相邻期限的累计违约概率差分反推分段常数强度，0.5 年的是 0.0167，1 年升到 0.0451，2 年 0.0447，之后一路降到 10 年的 0.0042。整条曲线是拱形，远非简化模型假设的平坦常数。结构化模型天然给出随时间变化的违约强度，拿常数 hazard 去套它，等于先把要研究的东西假设掉了。

## 五、杠杆与波动率：利差对尾部参数极度敏感

![杠杆与资产波动率对利差的影响](/images/merton-structural-credit-risk-spread/fig2_sensitivity.png)

图二左 panel 扫杠杆 D/V：从 0.3 到 0.5，利差几乎为零；0.6 是 1.98bp，0.7 跳到 18.96bp，0.8 到 90.71bp，0.9 冲到 273.54bp。右 panel 扫资产波动率 σ_V：从 10% 的 0.01bp 一路升到 60% 的 1124.54bp。利差对这两个参数是指数级的敏感，尤其在接近资不抵债的区域。这解释了为什么信用利差在危机时跳升得那么猛——杠杆和波动率同时恶化，落在曲线最陡的那一段。

## 六、KMV 反推：准的是资产，不准的是违约

![KMV 反推对股权波动率误差的敏感性](/images/merton-structural-credit-risk-spread/fig5_kmv_sens.png)

实务里资产价值 V 和 σ_V 不可观测，KMV 类方法从可观测的股权价值 E 与股权波动率 σ_E 联立解出它们。图五给这个反推加扰动。真 σ_E 由伊藤引理算出约 0.5865，对它施加 −20% 到 +20% 的误差再反解：资产价值 V 的相对误差始终不到 0.3%，稳得惊人；可违约概率的误差从 −204.7bp 一路到 +382.5bp。

原因是 PD=N(−d2) 落在正态分布的尾部，d2 的微小偏移经过分位数映射会被放大成大基点的概率变化。反解 V 是个良态方程，反解尾部概率却是个病态问题。这给风控的启示很直接：用结构化模型做资产估值可以放心，用它报违约概率必须对 σ_E 的估计误差做敏感性区间，单点数字会严重误导。

把这几节连起来看，Merton 框架的性格就清楚了：正推自洽、对拍无瑕，但短端利差系统性偏低、长端还会回落，违约强度随时间起伏；杠杆和波动率稍有恶化，利差就指数级跳升；反推环节的资产估值稳健，尾部概率却脆弱。它不是一把能直接读出市场利差的尺子，而是一张需要知道适用边界的地图。实务中把它当作资本结构变化的方向指示器、再叠加简化模型去补短端，往往比单用任何一个都稳。实验代码自包含，改真值即可复跑。

```python
"""Merton 结构化信用风险：违约概率、信用利差与短期限悖论的受控实验。

Merton (1974) 把公司股权看成资产价值 V 上的欧式看涨、风险债看成无风险债减去
一份看跌：E = V N(d1) - D e^{-rT} N(d2)，风险债 B = D e^{-rT} N(d2) + V N(-d1)，
风险中性违约概率 PD = N(-d2)，信用利差 s = -ln(B/D)/T - r。

受控实验（真值 V0, sigma_V, D, r 已知，唯一裁判）：
  - 解析 PD / 利差与蒙特卡洛路径模拟对拍（共同随机数）；
  - 期限结构 s(T) 的短端行为：T→0 时 PD 指数趋零，利差也趋零（短期限悖论）；
  - 杠杆 D/V 与资产波动率 sigma_V 对利差的影响；
  - 隐含 hazard 的期限结构（从累计违约概率反推）是否平坦；
  - KMV 式反推：从可观测的股权价值 E 与股权波动率 sigma_E 解方程恢复 V 与 sigma_V，
    检验其对 sigma_E 估计误差的敏感性。
结果写 public/images/<slug>/results.json。
"""
import os
import json
import numpy as np
from scipy.stats import norm
from scipy.optimize import fsolve

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "merton-structural-credit-risk-spread"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)
SEED = 20261219

V0, SIG_V, R = 100.0, 0.20, 0.05
D0, T0 = 70.0, 1.0


def d12(V, D, sigma, T, r=R):
    d1 = (np.log(V / D) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def equity(V, D, sigma, T, r=R):
    d1, d2 = d12(V, D, sigma, T, r)
    return V * norm.cdf(d1) - D * np.exp(-r * T) * norm.cdf(d2)


def risky_debt(V, D, sigma, T, r=R):
    d1, d2 = d12(V, D, sigma, T, r)
    return D * np.exp(-r * T) * norm.cdf(d2) + V * norm.cdf(-d1)


def pd_merton(V, D, sigma, T, r=R):
    _, d2 = d12(V, D, sigma, T, r)
    return norm.cdf(-d2)


def spread(V, D, sigma, T, r=R):
    B = risky_debt(V, D, sigma, T, r)
    return -np.log(B / D) / T - r


def batch():
    res = {"meta": {"seed": SEED, "V0": V0, "SIG_V": SIG_V, "R": R, "D0": D0, "T0": T0}}

    # (1) 基准真值：解析 PD / 股权 / 风险债 / 利差
    d1, d2 = d12(V0, D0, SIG_V, T0)
    E0 = equity(V0, D0, SIG_V, T0)
    B0 = risky_debt(V0, D0, SIG_V, T0)
    PD0 = pd_merton(V0, D0, SIG_V, T0)
    S0spr = spread(V0, D0, SIG_V, T0)
    res["base"] = {"d1": float(d1), "d2": float(d2), "E": float(E0), "B": float(B0),
                   "PD": float(PD0), "spread_bp": float(S0spr * 1e4),
                   "rf_debt": float(D0 * np.exp(-R * T0)), "loss_given_default": float(B0)}

    # (2) 蒙特卡洛对拍：共同随机数，风险中性漂移 r
    rng = np.random.default_rng(SEED)
    N = 400000
    z = rng.standard_normal(N)
    VT = V0 * np.exp((R - 0.5 * SIG_V ** 2) * T0 + SIG_V * np.sqrt(T0) * z)
    default = VT < D0
    pd_mc = float(default.mean())
    se_mc = float(np.sqrt(pd_mc * (1 - pd_mc) / N))
    B_mc = float(np.exp(-R * T0) * np.minimum(VT, D0).mean())
    res["mc"] = {"N": N, "pd_mc": pd_mc, "pd_analytic": float(PD0),
                 "se": se_mc, "z_diff": float((pd_mc - PD0) / se_mc),
                 "B_mc": B_mc, "B_analytic": float(B0),
                 "B_relerr": float((B_mc - B0) / B0)}

    # (3) 期限结构 s(T)：短端趋零；并算累计违约概率与隐含 hazard
    Ts = np.array([0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0])
    spr = np.array([spread(V0, D0, SIG_V, float(t)) for t in Ts])
    pd_t = np.array([pd_merton(V0, D0, SIG_V, float(t)) for t in Ts])
    # 隐含 hazard（分段常数、由相邻累计 PD 差值）：h = -(1/dt) ln(1 - dPD)
    hazard = []
    for i in range(len(Ts)):
        if i == 0:
            h = -np.log(1 - pd_t[i]) / Ts[i]
        else:
            dp = pd_t[i] - pd_t[i - 1]
            dp = min(dp, 1 - 1e-12)
            h = -np.log(1 - dp) / (Ts[i] - Ts[i - 1])
        hazard.append(float(h))
    res["term"] = {"T": [float(t) for t in Ts],
                   "spread_bp": [float(x * 1e4) for x in spr],
                   "PD": [float(x) for x in pd_t], "hazard": hazard}

    # (4) 杠杆与资产波动率扫描（T=1）
    levs = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    spr_lev = np.array([spread(V0, V0 * L, SIG_V, T0) for L in levs])
    sigs = np.array([0.10, 0.15, 0.20, 0.30, 0.40, 0.60])
    spr_sig = np.array([spread(V0, D0, float(s), T0) for s in sigs])
    res["sens"] = {"lev": [float(x) for x in levs],
                   "spread_lev_bp": [float(x * 1e4) for x in spr_lev],
                   "sig": [float(x) for x in sigs],
                   "spread_sig_bp": [float(x * 1e4) for x in spr_sig]}

    # (5) KMV 反推：给定 E_obs（真 V0,sigma_V 算出）与 sigma_E，解 (V,sigma_V)
    sigma_E_true = (V0 / E0) * norm.cdf(d1) * SIG_V   # 由 Ito 引理的股权波动率

    def solve_kmv(sigE):
        def f(x):
            V, sV = x
            return [equity(V, D0, sV, T0) - E0,
                    (V / E0) * norm.cdf(d12(V, D0, sV, T0)[0]) * sV - sigE]
        sol = fsolve(f, [V0, SIG_V], full_output=False)
        return float(sol[0]), float(sol[1])

    sigE_offsets = [-0.20, -0.10, 0.0, 0.10, 0.20]
    kmv = {"sigE_offset": sigE_offsets, "sigma_E_true": float(sigma_E_true),
           "V_hat": [], "sigV_hat": [], "PD_hat": [], "V_err": [], "PD_err_bp": []}
    for off in sigE_offsets:
        Vh, sVh = solve_kmv(sigma_E_true * (1 + off))
        PDh = pd_merton(Vh, D0, sVh, T0)
        kmv["V_hat"].append(Vh)
        kmv["sigV_hat"].append(sVh)
        kmv["PD_hat"].append(float(PDh))
        kmv["V_err"].append(float((Vh - V0) / V0))
        kmv["PD_err_bp"].append(float((PDh - PD0) * 1e4))
    res["kmv"] = kmv
    return res


def make_figures(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    # fig1: 信用利差期限结构（短端趋零）
    t = res["term"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(t["T"], t["spread_bp"], "o-", color="#b04a4a")
    ax.set_xscale("log")
    ax.set_xlabel("到期期限 T（年，log）"); ax.set_ylabel("信用利差（bp）")
    ax.set_title("Merton 信用利差期限结构：短端趋零（短期限悖论）")
    ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_term_structure.png"), dpi=140); plt.close(fig)

    # fig2: 杠杆与波动率敏感性
    s = res["sens"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.0))
    a1.plot(s["lev"], s["spread_lev_bp"], "o-", color="#3b6ea8")
    a1.set_xlabel("杠杆 D/V"); a1.set_ylabel("利差（bp）"); a1.set_title("杠杆越高利差越宽")
    a1.grid(alpha=0.25)
    a2.plot(s["sig"], s["spread_sig_bp"], "s-", color="#c98a2b")
    a2.set_xlabel("资产波动率 sigma_V"); a2.set_ylabel("利差（bp）"); a2.set_title("波动越大利差越宽")
    a2.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_sensitivity.png"), dpi=140); plt.close(fig)

    # fig3: 隐含 hazard 期限结构（非平坦）
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(t["T"], t["hazard"], "^-", color="#2f8f5b")
    ax.set_xscale("log")
    ax.set_xlabel("期限 T（年，log）"); ax.set_ylabel("隐含 hazard（年化）")
    ax.set_title("从累计违约概率反推的分段 hazard：并非平坦常数")
    ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_hazard.png"), dpi=140); plt.close(fig)

    # fig4: 解析 PD 与 MC 对拍（用期限结构 PD 曲线 + 基准 MC 点）
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(t["T"], t["PD"], "o-", color="#3b6ea8", label="解析 PD(T)")
    mc = res["mc"]
    ax.errorbar([T0], [mc["pd_mc"]], yerr=[mc["se"]], fmt="r*", ms=14,
                capsize=4, label="蒙特卡洛（40 万路径）")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("期限 T（年，log）"); ax.set_ylabel("违约概率 PD（log）")
    ax.set_title(f"解析 PD 与 MC 对拍：z={mc['z_diff']:.2f}")
    ax.legend(fontsize=9); ax.grid(alpha=0.25, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_pd_mc.png"), dpi=140); plt.close(fig)

    # fig5: KMV 反推对 sigma_E 误差的敏感性
    k = res["kmv"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(k["sigE_offset"], k["V_err"], "o-", color="#b04a4a", label="资产价值 V 相对误差")
    ax2 = ax.twinx()
    ax2.plot(k["sigE_offset"], k["PD_err_bp"], "s--", color="#3b6ea8", label="PD 误差（bp）")
    ax.axvline(0, color="gray", ls=":", lw=1)
    ax.set_xlabel("股权波动率 sigma_E 的相对误差")
    ax.set_ylabel("V 相对误差", color="#b04a4a")
    ax2.set_ylabel("PD 误差（bp）", color="#3b6ea8")
    ax.set_title("KMV 反推对 sigma_E 估计误差敏感")
    ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_kmv_sens.png"), dpi=140); plt.close(fig)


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

- Merton, R. C. (1974), On the Pricing of Corporate Debt: The Risk Structure of Interest Rates, *Journal of Finance* 29(2).
- Crosbie, P. 与 Bohn, J. (2003), Modeling Default Risk, Moody's KMV 技术报告.
- Black, F. 与 Cox, J. C. (1976), Valuing Corporate Securities: Some Effects of Bond Indenture Provisions, *Journal of Finance* 31(2).
