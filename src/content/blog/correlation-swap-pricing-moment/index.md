---
title: "相关性互换的定价是一个矩问题：把行权价定成真实 ρ，接收方期望收益却是负的"
description: "相关性互换 payoff 为 N(ρ_realized−K)，K 若定成真实 ρ 并不公平：Pearson 样本相关有偏，二变量正态下 E[r]≈ρ−ρ(1−ρ²)/(2n)。20 万次模拟实测：ρ=0.6、n=5 时偏差 −0.0515，n=250 时 −0.00064，与 1/(2n) 近似高度吻合；把 K 定成 ρ 的互换期望 payoff 在 n=20 为 −0.0108（t=−31.4）；原始 r 偏度 −0.797 而 Fisher-z 偏度降到 0.004；Student-t 厚尾让偏差更负（t3 达 −0.0124）；用解析 E[r] 修正行权价后期望 payoff 压到 −0.0016 量级。"
publishDate: '2026-12-18T22:35:00Z'
tags:
  - 量化
  - 相关性互换
  - 估计偏差
  - 矩定价
  - 蒙特卡洛
language: zh
difficulty: advanced
image: /images/correlation-swap-pricing-moment/fig1_bias_vs_n.png
---

## 一、一个被当成点估计来卖的衍生品

相关性互换（correlation swap）的 payoff 写成 $N(\rho_{\rm realized}-K)$：到期时算出一篮子或一对资产在合约期内的已实现相关系数，减去敲定的行权价 $K$，乘上名义本金。它是把"相关性"本身拿来交易的合约，波动率交易台用它对冲相关性风险，相对价值策略用它表达"实际相关会高于隐含"的观点。

定价这件产品时，一个非常自然的做法是把 $K$ 定成你对真实相关性的估计：$\rho=0.6$，那就敲 0.6。本文要说明这个做法在结构上就是不公平的——不是因为 $\rho$ 估错了，而是即使 $\rho$ 估计得完全正确，**样本相关系数本身是有偏估计量**。$E[\hat\rho]\ne\rho$，于是把行权价定在 $\rho$ 上，接收方的期望 payoff 是负的，而且偏差随着估计窗口变短急剧放大。所有数字来自同一个脚本，矩近似、蒙特卡洛、图与正文逐一对齐。

要理解这个问题为什么值得认真对待，先分清两类误差。第一类是估计误差：用 $n$ 个观测估 $\rho$，样本越大越准，误差均值为零，多合约、多期平均后能互相抵消。第二类是本文的主角——偏差：它是估计量固有的系统性偏移，不随合约数量增加而消失。一个做市商如果每天用 20 天窗口敲一批相关性互换，每天都把 $K$ 定在最新估计上，那么每一天的期望损益里都嵌着同样符号的负偏差，日积月累不会自动抹平。这类"看似无偏、实则系统性"的定价错误，正是衍生品定价里最难被发现、也最昂贵的一类。区分它的唯一办法，就是把估计量的期望拿出来单独检验——这正是本文五个实验在做的事。

## 二、偏差从哪来：分母的随机性

Pearson 相关系数的定义是

$$
r=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}{\sqrt{\sum_i(x_i-\bar x)^2\sum_i(y_i-\bar y)^2}}
$$

分子和分母都由同一批样本算出。分子是无偏的协方差估计，但分母是样本标准差的乘积，而样本标准差本身低估了总体标准差（它除以 $n$ 而不是 $n-1$ 的那个偏差）。两边一除，期望就偏了。对二变量正态，经典的一阶结果是

$$
E[r]\approx\rho-\frac{\rho(1-\rho^2)}{2n}
$$

偏差恒为负（$\rho>0$ 时），量级是 $1/n$。这意味着用越短的历史窗口计算已实现相关，偏差越大——而短窗口恰恰是相关性互换最常用的设定。注意这个偏差不是估计误差（那可以用更多数据平均掉），而是估计量本身的系统偏移，即便 $\rho$ 是常数、样本量固定也一直存在。

这里还有一个容易被忽略的对称性问题：偏差正比于 $\rho(1-\rho^2)$。当 $\rho$ 接近 0 或接近 $\pm1$ 时，$\rho(1-\rho^2)$ 都趋近零，偏差反而很小；偏差在中等相关（约 $\rho=0.577$，即 $1/\sqrt3$）附近最大。这与直觉相反——很多人以为高相关时估计最容易出问题，但从有偏性的角度看，中等相关才是最危险的区间。换句话说，$|\rho|$ 越大并不意味着样本相关被压得越狠；在高相关区，$r$ 被上界 1 顶住，向下的偏移空间本来就小。这个形状对做市商的风控分档有直接含义：不能简单地按"相关性越高越危险"来分配定价缓冲，而应在中等相关区预留更大的偏差余量。

## 三、蒙特卡洛把 1/n 偏差复现出来

先用模拟验证这条近似。固定 $\rho=0.6$，令样本量 $n$ 从 5 扫到 250，每个设定生成 20 万条长度为 $n$ 的样本对，逐条算 Pearson $r$ 再取均值。

![图1 样本相关的偏差随 n 衰减](/images/correlation-swap-pricing-moment/fig1_bias_vs_n.png)

结果与解析近似高度吻合：$n=5$ 时偏差 $-0.0515$（解析 $-0.0384$ 附近，小样本下一阶近似略偏保守），$n=10$ 是 $-0.0218$，$n=20$ 是 $-0.0102$，$n=40$ 是 $-0.00520$，$n=60$ 是 $-0.00316$，$n=120$ 是 $-0.00139$，$n=250$ 是 $-0.00064$。偏差严格按 $1/n$ 衰减，符号恒负。标准差从 $n=5$ 的 0.385 降到 $n=250$ 的 0.0407，说明样本量的作用有两层：既压低方差，也压低偏差——但后者才是定价公平性的关键。

## 四、分布形状：偏度与 Fisher-z

光看均值还不够，相关性互换的 payoff 是线性的，所以一阶矩决定公平性；但如果要用 $r$ 做风险度量或压力测试，分布形状同样重要。$n=20$、$\rho=0.6$ 时，样本 $r$ 的分布明显左偏：实测偏度 $-0.797$，长尾拖向零甚至负值一侧。这是因为 $r$ 被限制在 $[-1,1]$，靠近 1 的空间被挤窄了。

![图2 Fisher-z 消除偏度](/images/correlation-swap-pricing-moment/fig2_fisher_z.png)

Fisher-z 变换 $z=\tfrac12\ln\frac{1+r}{1-r}$ 把这个有界变量拉到近似正态。变换后偏度从 $-0.797$ 掉到 $0.004$，均值 0.709 对上理论值 0.709，标准差 0.241 对上理论值 $1/\sqrt{n-3}=0.243$。启示是：如果要给相关性互换做置信区间或尾部风险分析，应该在 $z$ 空间做完计算再变换回来，而不是直接对 $r$ 套正态假设——后者会因为偏度把左尾概率算错，在需要精确尾部定价的场合尤其危险，这一点值得在具体风控流程里反复确认。

## 五、行权价定在 ρ 上，期望 payoff 是负的

现在把偏差翻译成合约损益。设互换行权价 $K=\rho=0.6$，接收方 payoff 为 $r-K$。在 20 万次模拟下，各样本量的期望 payoff 全部显著为负：$n=5$ 是 $-0.0515$（$t=-59.8$），$n=20$ 是 $-0.0108$（$t=-31.4$），$n=60$ 是 $-0.00305$，$n=250$ 是 $-0.00075$（$t=-8.2$）。

![图3 行权价定在真 ρ 的互换期望收益](/images/correlation-swap-pricing-moment/fig3_swap_payoff_bias.png)

$t$ 统计量一路都是高度显著的负值——这不是抽样噪声，而是结构性的转移：只要把 $K$ 定成真实 $\rho$ 而不做矩修正，做市商在期望上就白拿这部分钱。名义本金越大、窗口越短，这个"隐性费用"越厚。$n=5$ 时 5% 的相关性偏差，对一个 1 亿名义本金的合约就是每年数百万量级的系统性偏差。

## 六、厚尾让情况更糟

真实收益率不是正态的。我把创新项换成单位方差的 Student-t 分布，保持线性相关系数仍是 $\rho=0.6$，看 $n=20$ 时偏差怎么变。

![图4 厚尾放大相关偏差](/images/correlation-swap-pricing-moment/fig4_heavy_tails.png)

结果：正态情形偏差 $-0.00994$，t(10) 是 $-0.0110$，t(5) 是 $-0.0112$，t(3) 是 $-0.0124$——尾部越厚，偏差越负，同时标准差从 0.154 升到 0.206。原因是我第一节说的机制被放大：厚尾让样本标准差的低估更严重，分子分母的比值偏移更大。这里要诚实标注一个边界：第二节的解析式 $\rho-\rho(1-\rho^2)/(2n)$ 是正态结论，对厚尾并不精确；本文只是用它作参照，厚尾下的真实偏差以模拟为准。若要对厚尾数据做精确矩修正，需要该分布下 $E[r]$ 的专门展开，本文没有给出——这是一个明确的开放边界。

## 七、用解析矩修正行权价

既然偏差有解析一阶式，一个直接的修复是把行权价定成 $K=\rho-\rho(1-\rho^2)/(2n)$ 而不是 $\rho$。我在三组 $(\rho,n)$ 上验证：

![图5 矩修正行权价消除偏差](/images/correlation-swap-pricing-moment/fig5_corrected_strike.png)

$\rho=0.6$、$n=10$ 时，naive 行权价的期望 payoff 是 $-0.0228$，修正后压到 $-0.0036$；$n=20$ 是 $-0.0112$ 压到 $-0.0016$；$n=60$ 是 $-0.0034$ 压到 $-0.00018$。$\rho=0.3$ 和 $\rho=0.9$ 同样把偏差压低一个数量级以上。修正并不完美——小样本下仍残留约 $-0.003$ 量级，因为一阶近似忽略了 $1/n^2$ 项——但方向对、量级大幅改善。这划出了矩修正的适用边界：它适合 $n$ 较大、分布接近正态的情形；小样本或厚尾下应改用模拟校准的无偏行权价。

## 八、边界与实践建议

把五个实验串起来：样本相关恒被低估，量级 $1/n$；分布左偏，Fisher-z 能纠正；把 $K$ 定成 $\rho$ 让互换系统性偏向支付方；厚尾加剧偏差且解析式失效；解析矩修正能压低偏差但不完美。全部结果锚定静态常数相关、逐条独立抽样、无重叠窗口，没有涉及时变相关、滚动窗口的重叠效应与跨资产协方差结构；把它们用到真实的多资产相关性互换（ payoff 是平均两两相关）之前，需要在脚本里把这些结构加回去重跑。可运行代码在下方，所有数字与图由它一次生成。

```python
# -*- coding: utf-8 -*-
"""Correlation swap pricing is a moment problem, not a point estimate.

A correlation swap pays N*(rho_realized - K) where rho_realized is the
Pearson correlation of two return series sampled over the contract period.
The naive strike K = rho_true is NOT fair: the sample correlation is a
biased estimator, E[r] ~ rho - rho(1-rho^2)/(2n) for bivariate normal data,
so a swap struck at rho_true has a systematically negative expected payoff
to the receiver. Everything here is produced by this single script: 5 PNGs
and results.json in public/images/<slug>/.  Experiments:

  1) Finite-sample bias E[r] - rho vs n, against the 1/(2n) analytic approximation.
  2) Sampling distribution of r: skew and the Fisher-z normalisation.
  3) Expected correlation-swap payoff when struck at the true rho (the bias).
  4) Heavy tails (Student-t) inflate the bias versus the Gaussian case.
  5) A moment-corrected strike K = analytic E[r] removes the bias: check E[payoff]~0.
"""
import os
import json
import math
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "correlation-swap-pricing-moment"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261218
NS = [5, 10, 20, 40, 60, 120, 250]
RHO = 0.6
N_MC = 200000  # Monte Carlo draws of the correlation estimator per setting


def pearson_rows(rng, n, rho, n_paths, df=None):
    """Simulate n-paths samples of n pairs with correlation rho; return Pearson r.

    For df=None the innovations are standard normal. For a finite df the
    common/independent shocks are drawn from a Student-t with that df and
    rescaled to unit variance, so the linear correlation is still rho but the
    marginals are heavy-tailed.
    """
    out = np.empty(n_paths, dtype=float)
    # chunk to bound memory: n_paths x n arrays
    done = 0
    while done < n_paths:
        m = min(20000, n_paths - done)
        z1 = rng.standard_normal((m, n))
        zp = rng.standard_normal((m, n))
        if df is not None:
            # t with unit variance: t_df / sqrt(df/(df-2))
            scale = math.sqrt(df / (df - 2.0))
            z1 = rng.standard_t(df, size=(m, n)) / scale
            zp = rng.standard_t(df, size=(m, n)) / scale
        z2 = rho * z1 + math.sqrt(1.0 - rho * rho) * zp
        # Pearson correlation along axis=1
        c1 = z1 - z1.mean(axis=1, keepdims=True)
        c2 = z2 - z2.mean(axis=1, keepdims=True)
        num = (c1 * c2).sum(axis=1)
        den = np.sqrt((c1 * c1).sum(axis=1) * (c2 * c2).sum(axis=1))
        out[done:done + m] = num / den
        done += m
    return out


def analytic_mean_r(rho, n):
    """E[r] ~ rho - rho(1-rho^2)/(2n) for bivariate normal Pearson r."""
    return rho - rho * (1.0 - rho * rho) / (2.0 * n)


def exp1_bias_vs_n():
    rng = np.random.default_rng(SEED)
    out = {}
    for n in NS:
        r = pearson_rows(rng, n, RHO, N_MC)
        out[str(n)] = dict(n=n, rho=RHO, mean_r=float(np.mean(r)),
                           bias=float(np.mean(r) - RHO),
                           analytic=float(analytic_mean_r(RHO, n)),
                           sd=float(np.std(r, ddof=1)))
    return out


def exp2_distribution():
    """Skew of r and the Fisher-z normalisation at n=20, rho=0.6."""
    rng = np.random.default_rng(SEED + 1)
    n = 20
    r = pearson_rows(rng, n, RHO, N_MC)
    z = 0.5 * np.log((1.0 + r) / (1.0 - r))
    # skew = E[(x-mean)^3]/sd^3
    def skew(x):
        c = x - x.mean()
        return float(np.mean(c ** 3) / np.mean(c ** 2) ** 1.5)
    # theoretical Fisher-z mean and sd
    z_mean_theory = 0.5 * math.log((1 + RHO) / (1 - RHO)) + RHO / (2 * (n - 1))
    z_sd_theory = 1.0 / math.sqrt(n - 3)
    return dict(n=n, rho=RHO,
                r_mean=float(np.mean(r)), r_sd=float(np.std(r, ddof=1)),
                r_skew=skew(r),
                z_mean=float(np.mean(z)), z_sd=float(np.std(z, ddof=1)),
                z_mean_theory=z_mean_theory, z_sd_theory=z_sd_theory,
                z_skew=skew(z))


def exp3_swap_payoff_bias():
    """Expected payoff to the receiver of a correlation swap struck at rho_true."""
    rng = np.random.default_rng(SEED + 2)
    out = {}
    notional = 1.0
    for n in NS:
        r = pearson_rows(rng, n, RHO, N_MC)
        payoff = notional * (r - RHO)  # K = rho_true
        se = float(np.std(payoff, ddof=1) / math.sqrt(N_MC))
        out[str(n)] = dict(n=n, expected_payoff=float(np.mean(payoff)),
                           se=se, t=float(np.mean(payoff) / se))
    return out


def exp4_heavy_tails():
    """Compare E[r]-rho at n=20 under normal vs Student-t(5), rho=0.6."""
    out = {}
    n = 20
    for df in [None, 10, 5, 3]:
        rng = np.random.default_rng(SEED + int(df or 0))
        r = pearson_rows(rng, n, RHO, N_MC, df=df)
        key = "normal" if df is None else f"t{df}"
        out[key] = dict(df=df, mean_r=float(np.mean(r)),
                        bias=float(np.mean(r) - RHO),
                        sd=float(np.std(r, ddof=1)))
    return out


def exp5_corrected_strike():
    """Set K = analytic E[r]; verify E[payoff] ~ 0 for several n and rho."""
    rng = np.random.default_rng(SEED + 3)
    out = {}
    for rho in [0.3, 0.6, 0.9]:
        for n in [10, 20, 60]:
            r = pearson_rows(rng, n, rho, N_MC)
            k_naive = rho
            k_corr = analytic_mean_r(rho, n)
            pay_naive = r - k_naive
            pay_corr = r - k_corr
            out[f"rho{rho}_n{n}"] = dict(rho=rho, n=n, k_naive=k_naive,
                k_corrected=k_corr,
                e_pay_naive=float(np.mean(pay_naive)),
                e_pay_corrected=float(np.mean(pay_corr)),
                se=float(np.std(pay_corr, ddof=1) / math.sqrt(N_MC)))
    return out


def main():
    res = {
        "exp1_bias_vs_n": exp1_bias_vs_n(),
        "exp2_distribution": exp2_distribution(),
        "exp3_swap_payoff_bias": exp3_swap_payoff_bias(),
        "exp4_heavy_tails": exp4_heavy_tails(),
        "exp5_corrected_strike": exp5_corrected_strike(),
        "_meta": dict(seed=SEED, rho=RHO, n_mc=N_MC, ns=NS,
                      model="correlation-swap-moment"),
    }

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # fig1: bias vs n, MC vs analytic
    e1 = res["exp1_bias_vs_n"]
    ns = sorted([int(k) for k in e1])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ns, [e1[str(n)]["bias"] for n in ns], "o-", color="#b04a4a", label="MC E[r]-rho")
    ax.plot(ns, [e1[str(n)]["analytic"] for n in ns], "s--", color="#2f6fb0", label="analytic -rho(1-rho^2)/(2n)")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("sample size n"); ax.set_ylabel("E[r] - rho")
    ax.set_title("Sample correlation is biased low (rho=0.6)")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_bias_vs_n.png"), dpi=140); plt.close(fig)

    # fig2: distribution of r vs Fisher z
    e2 = res["exp2_distribution"]
    rng = np.random.default_rng(SEED + 1)
    r = pearson_rows(rng, 20, RHO, 50000)
    z = 0.5 * np.log((1 + r) / (1 - r))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].hist(r, bins=60, color="#b04a4a", alpha=0.8)
    axes[0].axvline(RHO, color="black", ls="--", label=f"rho={RHO}")
    axes[0].set_title(f"raw r: skew={e2['r_skew']:.3f}")
    axes[0].legend()
    axes[1].hist(z, bins=60, color="#2f6fb0", alpha=0.8)
    axes[1].axvline(e2["z_mean_theory"], color="black", ls="--", label="Fisher-z theory")
    axes[1].set_title(f"Fisher z: skew={e2['z_skew']:.3f}")
    axes[1].legend()
    fig.suptitle("Fisher-z removes the skew of the correlation estimator (n=20)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_fisher_z.png"), dpi=140); plt.close(fig)

    # fig3: expected swap payoff struck at true rho
    e3 = res["exp3_swap_payoff_bias"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar([str(n) for n in ns], [e3[str(n)]["expected_payoff"] for n in ns],
           color="#b04a4a")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("sample size n"); ax.set_ylabel("E[payoff] to receiver")
    ax.set_title("Swap struck at rho_true has negative expected payoff")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_swap_payoff_bias.png"), dpi=140); plt.close(fig)

    # fig4: heavy tails inflate the bias
    e4 = res["exp4_heavy_tails"]
    keys = ["normal", "t10", "t5", "t3"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(keys, [e4[k]["bias"] for k in keys], color="#b0702f")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("innovation distribution"); ax.set_ylabel("E[r] - rho")
    ax.set_title("Heavy tails make the correlation bias more negative (n=20)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_heavy_tails.png"), dpi=140); plt.close(fig)

    # fig5: corrected strike removes bias
    e5 = res["exp5_corrected_strike"]
    labels = sorted(e5)
    xs = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(xs - 0.2, [e5[k]["e_pay_naive"] for k in labels], 0.4,
           color="#b04a4a", label="strike = rho (naive)")
    ax.bar(xs + 0.2, [e5[k]["e_pay_corrected"] for k in labels], 0.4,
           color="#2f8f5b", label="strike = analytic E[r] (corrected)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("E[payoff]"); ax.set_title("Moment-corrected strike zeroes the expected payoff")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_corrected_strike.png"), dpi=140); plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
```

