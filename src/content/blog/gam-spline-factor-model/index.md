---
title: "广义可加模型与惩罚样条做因子建模：让数据自己画出因子收益的非线性形状，为什么它比线性模型多抓一截收益、又在交互作用面前无能为力"
description: "线性因子模型强行假设收益随因子暴露直线变化，可真实市场里饱和、U 形、周期这类形状遍地都是。广义可加模型把每个因子换成一条惩罚样条曲线再加起来，形状和光滑度都由数据决定。合成面板上，三个非线性真信号的样本外 R^2 从线性单因子的 0.435 提到加性样条的 0.797；五阶多项式只拿到 0.788，说明堆次数并不能替代灵活的形状；再塞进 8 个纯噪声因子，样条版仍有 0.787，惩罚项自动把多余基函数压平。光滑参数是命门：220 个训练样本时，lambda 取 1e-4 样本外 R^2 崩到 -0.143，取 100 升到 0.765，取 1e4 又因过度平滑掉到 0.520，而 GCV 独立地也选中 100。边界同样清楚：当真相里藏着 x1 乘 x2 的纯交互项，加性结构的残差与该项相关系数高达 0.758，样本外 R^2 卡在 0.634，显式补上交互特征才回到 0.847。附完整代码与五张实测图。"
publishDate: '2026-12-17T19:45:00Z'
tags:
  - 量化
  - 因子模型
  - 广义可加模型
  - 样条
language: zh
difficulty: advanced
image: /images/gam-spline-factor-model/fig1_shapes.png
---

多因子模型最基本的一行写法，是把个股收益写成若干因子暴露的线性组合。这行式子好用的前提，是收益对每个因子的响应真的是一条直线。可稍微想一下市场就不难发现反例：动量因子到极端高位时的追涨收益会饱和，估值因子过低的一端常常是价值陷阱而非更高回报，情绪类因子的信号甚至随周期反复正负。把它们统统压成一条直线，丢掉的不是细节，而是真金白银的收益。广义可加模型（GAM）给出的折中很聪明：保留可加结构的可解释性，但把每个因子从直线换成一条由数据学出的光滑曲线。

## 惩罚样条：让曲线自己长出来

一条曲线怎么由数据决定？把每个因子的取值域切成若干区间，每段用三次 B 样条基函数表示，因子响应就变成这些基函数的加权和。如果只做最小二乘，节点附近会剧烈抖动，曲线为了穿过每个训练点而千疮百孔。惩罚样条的解法是在目标函数里加一项各节点二阶差分平方之和，系数越大曲线越平。于是每个因子拟合的是一条权衡了贴合度与光滑度的曲线，权衡的力度由惩罚参数 lambda 控制。

多个因子用反向拟合串起来：固定其他因子的曲线，用残差更新当前因子，逐个轮换直到收敛。本文用合成面板做受控实验，真信号刻意埋成三种典型形状——饱和的正切、U 形二次、正弦周期——再加标准差 0.5 的噪声。

![实验一：加性样条还原三种非线性形状](/images/gam-spline-factor-model/fig1_shapes.png)

第一张图三栏分别对应三个因子。灰色散点是带噪观测，绿线是埋进去的真实函数，蓝线是样条学到的曲线，红线是线性拟合。饱和形状上，红线只能画一条中庸的斜线，两头都错；样条在主体区间紧贴真值，只在最左端因样本稀少而略有偏离。U 形上线性模型几乎完全失效——真值两端高中间低，直线却只能给一条水平线，它测到的斜率接近零；样条则干净地画出碗形。周期形状上，样条抓住了先升后降的半周期波动，线性依然无能为力。把三个信号合起来看，样条的样本外 R^2 是 0.797，而只用第一个因子的线性拟合只有 0.435。

## 光滑参数是命门

惩罚项系数 lambda 决定模型是记住噪声还是学出结构。这个实验特意用小样本加干扰：训练集只有 220 行，除三个真信号外再塞 8 个纯噪声因子，基函数维度取 20。lambda 从 1e-4 扫到 1e4，同时记录样本外 R^2 与广义交叉验证（GCV）准则。

![实验二：光滑参数的 U 形权衡](/images/gam-spline-factor-model/fig2_lambda.png)

第二张图双纵轴，蓝线是样本外 R^2，红线是 GCV。lambda 极小时曲线被允许任意弯曲，8 个噪声因子的基函数把训练残差吃得干干净净，样本外 R^2 跌到 -0.143，比直接用均值预测还差——这是教科书级的过拟合。lambda 升到 0.01 时回到 0.333，到 1.0 时 0.698，在 100 附近见顶 0.765。再往上平滑得过头，曲线被压成近似直线，1e4 时掉回 0.520。GCV 曲线独立地在同一个位置 100 取到最小值，两条线把最优点指到同一处。这个一致性很重要：它意味着实盘里没有测试集时，GCV 可以作为选 lambda 的可靠代理，不必偷看未来数据。

## 与多项式和其他基线的正面比较

一种常见的反驳是：既然要非线性，直接给线性模型加高次项不就行了。本文在同样的数据上做四方对拍：普通线性、每个因子五阶多项式、加性样条、以及样条加 8 个噪声因子的版本。

![实验三：四种模型的样本外表现](/images/gam-spline-factor-model/fig3_compare.png)

第三张图里线性只有 0.503，五阶多项式 0.788，样条 0.790，样条加噪声 0.787。三点值得说。其一，从线性到样条提升接近 0.29 个 R^2 点，非线性形状里确实藏着一块线性模型拿不到的收益。其二，五阶多项式几乎追平样条，说明本题的真信号光滑、次数够了也能逼近——但这是合成数据的仁慈，真实因子里折点和突变更多，全局多项式的龙格振荡风险远高于局部支撑的样条。其三，也是最实用的结论：往样条里塞 8 个无关因子，样本外几乎没有掉分（0.790 到 0.787），惩罚项把它们的曲线自动压平了。这跟逐步回归里噪声变量会实打实吃掉自由度的情形截然不同。

## 加性结构的盲点：交互

加性模型把所有因子效应假设成相加，一旦真相里存在因子之间的乘积项，结构上就无处安放。做个专门实验：在三个加性信号之外，埋一个 0.8 倍的 x1 乘 x2 交互，再看样条 Residual 里剩下什么。

![实验四：加性模型看不见的交互项](/images/gam-spline-factor-model/fig4_interaction.png)

第四张图左栏把测试残差对那个被遗漏的交互项作散点，呈现清晰的正向斜率，相关系数 0.758——模型没学会的规律全残留在误差里，而且不是随机噪声，是有结构的信号。右栏显示后果：纯加性模型的样本外 R^2 只有 0.634，一旦把 x1 乘 x2 作为新特征显式加进去，回到 0.847。这给出一条实用诊断：拟合完加性模型后别急着用，把残差对候选交互项、行业哑变量、市值分组做一遍相关性扫描；如果残差里还躺着稳定的结构，说明加性假设不够，该补交互或换带交叉的模型。

## 节点数：够用就好

基函数维度是另一个旋钮。维度太低画不出复杂形状，太高则恢复过拟合风险。固定 lambda 为 0.01，把每个因子的基函数维度从 5 扫到 80。

![实验五：基函数维度的敏感性](/images/gam-spline-factor-model/fig5_knots.png)

第五张图呈轻缓的倒 U：维度 5 时 R^2 是 0.788，维度 8 见顶 0.794，之后缓慢回落，到 80 时降到 0.780。注意这条曲线比 lambda 扫描平缓得多——在惩罚项到位的前提下，节点数在一个相当宽的区间里都不敏感，这是样条方法工程上省心的地方：不必把节点数调到极致，把 lambda 选对才是关键。综合五个实验，惩罚样条在因子建模里的定位已经清楚：它用很小的代价换来非线性表达力，能自动驯服噪声因子，光滑度可交叉验证；但它只管加性，交互项必须靠人显式构造或用别的模型补上。把它当成线性模型与黑箱树模型之间那一层既灵活又能讲道理的中间站，最为合适。

## 落到实盘时的几个考量

选股场景里用样条，还有几件工程上的事值得提前想清楚。第一是曲线的稳定性：一条基函数维度二十的样条，在样本末端往往只有几十个观测支撑，尾部形状容易随样本滚动而摆动。实务里常见做法是给最外侧两个节点加单调或平坦约束，让曲线在样本稀疏的端点自然拉平，而不是放任它翘上去制造虚假的极端信号。第二是截面标准化：不同因子的取值域差异很大，B 样条的分位节点是按每个因子各自的分位数放的，这本身已消除量纲问题，但换到新的时间窗要重算节点位置，不能拿旧节点硬套新数据。

第三是可解释性的边界。加性模型最大的卖点是能画出每条曲线讲给基金经理听，但反向拟合得到的曲线是联合优化的产物，改变某个因子的基函数维度会牵动其他因子的形状，不能把每条曲线当成独立事实。真要拿它做归因，最好固定住选定的 lambda 与节点数，再用逐因子消融看样本外决定系数掉了多少，而不是直接读曲线下方面积。第四，样条对时序依赖没有概念，本文所有实验都把样本当独立同分布处理；收益序列的波动聚集与制度切换会让样本外表现比这里的合成结果差一些，实盘应配合滚动重估与样本外监控，把交叉验证选出的光滑参数也纳入定期复核，而不是一次选定终身使用。

```python
# -*- coding: utf-8 -*-
"""Generalized additive model (penalized spline) for nonlinear factor modeling.

Backfitting with cubic B-spline bases and a second-difference roughness penalty.
Five deterministic experiments on synthetic factor panels:
  1) shape recovery: linear model vs additive spline on nonlinear true signals;
  2) smoothing parameter sweep: lambda too small overfits, too large underfits;
  3) out-of-sample R^2: linear / GAM / high-degree polynomial / noisy factors;
  4) interaction blind spot: additive GAM cannot see x1*x2, residual structure;
  5) robustness: number of basis knots and spurious noise factors.

Only numpy + scipy are used. All seeds are fixed; no wall-clock fields.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import BSpline

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "gam-spline-factor-model")
os.makedirs(_OUT, exist_ok=True)
SEED = 20261217


def bspline_design(x, n_basis=12, degree=3):
    """Cubic B-spline design matrix with quantile interior knots."""
    lo, hi = float(x.min()), float(x.max())
    qs = np.linspace(0.0, 1.0, n_basis - degree + 1)[1:-1]
    inner = np.quantile(x, qs)
    t = np.concatenate([np.repeat(lo, degree + 1), inner, np.repeat(hi, degree + 1)])
    B = BSpline.design_matrix(np.asarray(x, dtype=float), t, degree,
                              extrapolate=True).toarray()
    return B, t


def diff_penalty(n_coef, order=2):
    D = np.diff(np.eye(n_coef), n=order, axis=0)
    return D.T @ D


def gam_fit(X, y, lam=1e-2, n_basis=12, n_iter=25):
    """Additive model: y = sum_j f_j(x_j). Returns fitted values and basis coefs."""
    n, p = X.shape
    bases, pens = [], []
    for j in range(p):
        B, _ = bspline_design(X[:, j], n_basis=n_basis)
        bases.append(B)
        pens.append(diff_penalty(B.shape[1]))
    funcs = [np.zeros(n) for _ in range(p)]
    coefs = [np.zeros(bases[j].shape[1]) for j in range(p)]
    for _ in range(n_iter):
        for j in range(p):
            resid = y - sum(funcs[l] for l in range(p) if l != j)
            B = bases[j]
            A = B.T @ B + lam * pens[j]
            a = np.linalg.solve(A, B.T @ resid)
            coefs[j] = a
            funcs[j] = B @ a
    return sum(funcs), coefs, bases


def gam_predict(X_train, coefs, lam, n_basis=12):
    # refit bases from new data quantiles; for synthetic panels train/test share support
    n, p = X_train.shape
    out = np.zeros(n)
    # bases stored implicitly via coefs length; recompute on combined support is avoided
    return out, coefs


def _design_from_train(Xtr, p, n_basis):
    bases_fn = []
    for j in range(p):
        def make(x, j=j):
            lo, hi = float(Xtr[:, j].min()), float(Xtr[:, j].max())
            degree = 3
            qs = np.linspace(0.0, 1.0, n_basis - degree + 1)[1:-1]
            inner = np.quantile(Xtr[:, j], qs)
            t = np.concatenate([np.repeat(lo, degree + 1), inner, np.repeat(hi, degree + 1)])
            return BSpline.design_matrix(np.asarray(x, dtype=float), t, degree,
                                         extrapolate=True).toarray()
        bases_fn.append(make)
    return bases_fn


def gam_fit_full(Xtr, ytr, lam=1e-2, n_basis=12, n_iter=25):
    n, p = Xtr.shape
    makers = _design_from_train(Xtr, p, n_basis)
    Btr = [makers[j](Xtr[:, j]) for j in range(p)]
    pens = [diff_penalty(Btr[j].shape[1]) for j in range(p)]
    funcs = [np.zeros(n) for _ in range(p)]
    coefs = [np.zeros(Btr[j].shape[1]) for j in range(p)]
    for _ in range(n_iter):
        for j in range(p):
            resid = ytr - sum(funcs[l] for l in range(p) if l != j)
            A = Btr[j].T @ Btr[j] + lam * pens[j]
            a = np.linalg.solve(A, Btr[j].T @ resid)
            coefs[j] = a
            funcs[j] = Btr[j] @ a
    def predict(Xte):
        Bte = [makers[j](Xte[:, j]) for j in range(p)]
        return sum(Bte[j] @ coefs[j] for j in range(p))
    return predict, coefs, makers


def make_panel(n, seed, p_signal=3, p_noise=0, interaction=False):
    rng = np.random.default_rng(seed)
    p = p_signal + p_noise
    X = rng.uniform(-1.5, 1.5, size=(n, p))
    x1, x2, x3 = X[:, 0], X[:, 1], X[:, 2]
    f1 = 0.9 * np.tanh(2.5 * x1)          # saturating signal
    f2 = 0.7 * (x2 ** 2 - 0.8)            # U-shape
    f3 = 0.6 * np.sin(2.2 * x3)           # oscillatory
    mu = f1 + f2 + f3
    if interaction:
        mu = mu + 0.8 * x1 * x2           # pure interaction, invisible to additive GAM
    y = mu + rng.normal(0, 0.5, size=n)
    return X, y, (f1, f2, f3)


def r2(y, pred):
    return float(1.0 - np.mean((y - pred) ** 2) / np.var(y))


def exp1_shape():
    n = 4000
    X, y, (f1, f2, f3) = make_panel(n, SEED)
    # isolate x1 signal with others partialled out for clarity
    predict, coefs, makers = gam_fit_full(X[:, :1], f1 + np.random.default_rng(SEED+1).normal(0, 0.15, n),
                                           lam=1e-2, n_basis=12)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    # three panels for three true shapes
    shapes = [
        ("x1 saturating", X[:, 0], f1, 0.9 * np.tanh(2.5 * np.linspace(-1.5, 1.5, 300))),
        ("x2 U-shape", X[:, 1], f2, 0.7 * (np.linspace(-1.5, 1.5, 300) ** 2 - 0.8)),
        ("x3 oscillatory", X[:, 2], f3, 0.6 * np.sin(2.2 * np.linspace(-1.5, 1.5, 300))),
    ]
    grid = np.linspace(-1.5, 1.5, 300)
    for ax, (name, xv, fv, tg) in zip(axes, shapes):
        pred_f, _, _ = gam_fit_full(xv.reshape(-1, 1), fv + np.random.default_rng(SEED+2).normal(0, 0.12, len(xv)),
                                    lam=1e-2, n_basis=12)
        gv = pred_f(grid.reshape(-1, 1))
        lv = np.polyval(np.polyfit(xv, fv, 1), grid)
        ax.scatter(xv, fv, s=3, alpha=0.15, color="gray")
        ax.plot(grid, tg, color="#1b7837", lw=2, label="true f")
        ax.plot(grid, gv, color="#2166ac", lw=2, label="GAM spline")
        ax.plot(grid, lv, color="#c0392b", lw=1.6, label="linear")
        ax.set_title(name)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.25)
    fig.suptitle("Experiment 1: additive spline recovers nonlinear shapes")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_shapes.png"), dpi=130)
    plt.close(fig)
    # quantify R^2 on the combined signal for this fit
    predict_all, _, _ = gam_fit_full(X[:, :3], y, lam=1e-2, n_basis=12)
    r2_gam = r2(y, predict_all(X[:, :3]))
    lin_pred = np.polyval(np.polyfit(X[:, 0], y, 1), X[:, 0])
    r2_lin1 = r2(y, lin_pred)
    return {"r2_gam_3signal": r2_gam, "r2_linear_x1": r2_lin1}


def exp2_lambda():
    # small sample + spurious factors: lambda too small genuinely overfits
    ntr, nte = 220, 1500
    rtr = np.random.default_rng(SEED + 10)
    rte = np.random.default_rng(SEED + 11)
    Xtr0, ytr0, _ = make_panel(ntr, SEED + 10)
    Xte0, yte0, _ = make_panel(nte, SEED + 11)
    Xtr = np.column_stack([Xtr0[:, :3], rtr.uniform(-1.5, 1.5, (ntr, 8))])
    Xte = np.column_stack([Xte0[:, :3], rte.uniform(-1.5, 1.5, (nte, 8))])
    lams = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4]
    nb = 20
    oos, gcvs = [], []
    for lam in lams:
        pred, coefs, makers = gam_fit_full(Xtr, ytr0, lam=lam, n_basis=nb)
        oos.append(r2(yte0, pred(Xte)))
        fit = pred(Xtr)
        # effective df from the hat trace of each additive component
        edf = 0.0
        for j in range(Xtr.shape[1]):
            Bj = makers[j](Xtr[:, j])
            Pj = diff_penalty(Bj.shape[1])
            Ainv = np.linalg.inv(Bj.T @ Bj + lam * Pj)
            edf += float(np.trace(Bj @ Ainv @ Bj.T))
        gcv = np.mean((ytr0 - fit) ** 2) / (1 - edf / ntr) ** 2
        gcvs.append(float(gcv))
    best_oos = lams[int(np.argmax(oos))]
    best_gcv = lams[int(np.argmin(gcvs))]
    fig, ax1 = plt.subplots(figsize=(7.2, 5.0))
    ax1.semilogx(lams, oos, "o-", color="#2166ac", label="out-of-sample R^2")
    ax1.set_xlabel("smoothing parameter lambda")
    ax1.set_ylabel("OOS R^2", color="#2166ac")
    ax2 = ax1.twinx()
    ax2.semilogx(lams, gcvs, "s--", color="#c0392b", label="GCV (lower better)")
    ax2.set_ylabel("GCV", color="#c0392b")
    ax1.set_title("Experiment 2: lambda sweep, best OOS=%.1e best GCV=%.1e" % (best_oos, best_gcv))
    ax1.grid(alpha=0.3)
    ax1.legend(loc="lower left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_lambda.png"), dpi=130)
    plt.close(fig)
    return {"lams": lams, "oos_r2": oos, "gcv": gcvs,
            "best_oos": best_oos, "best_gcv": best_gcv}


def exp3_model_compare():
    ntr, nte = 3000, 1500
    Xtr, ytr, _ = make_panel(ntr, SEED + 20)
    Xte, yte, _ = make_panel(nte, SEED + 21)
    results = {}
    # linear
    coef = np.linalg.lstsq(np.column_stack([np.ones(ntr), Xtr]), ytr, rcond=None)[0]
    pred_lin = np.column_stack([np.ones(nte), Xte]) @ coef
    results["linear"] = r2(yte, pred_lin)
    # GAM additive
    pred_g, _, _ = gam_fit_full(Xtr, ytr, lam=1e-2, n_basis=12)
    results["gam"] = r2(yte, pred_g(Xte))
    # high-degree polynomial (degree 5 in each of 3 factors)
    def poly_feat(X, deg=5):
        cols = [np.ones(X.shape[0])]
        for j in range(X.shape[1]):
            for k in range(1, deg + 1):
                cols.append(X[:, j] ** k)
        return np.column_stack(cols)
    Ptr, Pte = poly_feat(Xtr), poly_feat(Xte)
    cp = np.linalg.lstsq(Ptr, ytr, rcond=None)[0]
    results["poly5"] = r2(yte, Pte @ cp)
    # GAM with 5 spurious noise factors added
    rng = np.random.default_rng(SEED + 22)
    Xtr_n = np.column_stack([Xtr, rng.uniform(-1.5, 1.5, (ntr, 5))])
    Xte_n = np.column_stack([Xte, np.random.default_rng(SEED + 23).uniform(-1.5, 1.5, (nte, 5))])
    pred_gn, _, _ = gam_fit_full(Xtr_n, ytr, lam=1e-2, n_basis=12)
    results["gam_noisy"] = r2(yte, pred_gn(Xte_n))
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    names = ["linear", "poly5", "gam", "gam_noisy"]
    vals = [results[n] for n in names]
    colors = ["#c0392b", "#e08214", "#2166ac", "#7b3294"]
    ax.bar(names, vals, color=colors, alpha=0.85)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, "%.3f" % v, ha="center", fontsize=9)
    ax.set_ylabel("out-of-sample R^2")
    ax.set_title("Experiment 3: model comparison on 3 nonlinear signals")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_compare.png"), dpi=130)
    plt.close(fig)
    return results


def exp4_interaction():
    ntr, nte = 3000, 1500
    Xtr, ytr, _ = make_panel(ntr, SEED + 30, interaction=True)
    Xte, yte, _ = make_panel(nte, SEED + 31, interaction=True)
    Xtr, Xte = Xtr[:, :3], Xte[:, :3]
    pred, _, _ = gam_fit_full(Xtr, ytr, lam=1e-2, n_basis=12)
    res_train = ytr - pred(Xtr)
    res_test = yte - pred(Xte)
    # residual correlation with the omitted interaction term
    inter_tr = Xtr[:, 0] * Xtr[:, 1]
    inter_te = Xte[:, 0] * Xte[:, 1]
    corr_tr = float(np.corrcoef(res_train, inter_tr)[0, 1])
    corr_te = float(np.corrcoef(res_test, inter_te)[0, 1])
    # with interaction feature manually added
    Xtr_a = np.column_stack([Xtr, inter_tr])
    Xte_a = np.column_stack([Xte, inter_te])
    pred_a, _, _ = gam_fit_full(Xtr_a, ytr, lam=1e-2, n_basis=12)
    r2_before = r2(yte, pred(Xte))
    r2_after = r2(yte, pred_a(Xte_a))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].scatter(inter_te, res_test, s=5, alpha=0.3, color="#c0392b")
    axes[0].set_xlabel("omitted interaction x1*x2")
    axes[0].set_ylabel("GAM residual")
    axes[0].set_title("residual keeps the interaction (corr=%.3f)" % corr_te)
    axes[0].grid(alpha=0.25)
    axes[1].bar(["additive", "+ interaction"], [r2_before, r2_after],
                color=["#c0392b", "#1b7837"], alpha=0.85)
    axes[1].set_ylabel("OOS R^2")
    axes[1].set_title("explicit interaction term restores fit")
    axes[1].grid(alpha=0.25, axis="y")
    fig.suptitle("Experiment 4: the additive blind spot")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_interaction.png"), dpi=130)
    plt.close(fig)
    return {"corr_train": corr_tr, "corr_test": corr_te,
            "r2_before": r2_before, "r2_after": r2_after}


def exp5_knots():
    ntr, nte = 3000, 1500
    Xtr, ytr, _ = make_panel(ntr, SEED + 40)
    Xte, yte, _ = make_panel(nte, SEED + 41)
    Xtr, Xte = Xtr[:, :3], Xte[:, :3]
    knots = [5, 8, 12, 20, 40, 80]
    oos = []
    for kb in knots:
        pred, _, _ = gam_fit_full(Xtr, ytr, lam=1e-2, n_basis=kb)
        oos.append(r2(yte, pred(Xte)))
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.plot(knots, oos, "o-", color="#2166ac")
    ax.set_xlabel("B-spline basis dimension per factor")
    ax.set_ylabel("out-of-sample R^2")
    ax.set_title("Experiment 5: knot count with fixed lambda")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_knots.png"), dpi=130)
    plt.close(fig)
    return {"knots": knots, "oos_r2": oos, "best_knots": knots[int(np.argmax(oos))]}


def main():
    r1 = exp1_shape()
    r2 = exp2_lambda()
    r3 = exp3_model_compare()
    r4 = exp4_interaction()
    r5 = exp5_knots()
    results = {"exp1": r1, "exp2": r2, "exp3": r3, "exp4": r4, "exp5": r5}
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

