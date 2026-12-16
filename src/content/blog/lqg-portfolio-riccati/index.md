---
title: "线性二次高斯控制与组合再平衡：用 Riccati 方程把预测信号、交易成本与风险厌恶一次性解成动态权重，为什么闭式解比滚动均值方差稳、信号衰减又会吃掉理论优势"
description: "把组合看成离散时间线性二次高斯控制问题：状态是上一期权重与当前预测信号，控制是本期权重，目标里同时含信号收益、风险厌恶与二次交易成本。折扣代数 Riccati 方程给出一次性闭式反馈，残差仅 2.59e-11。实测成本系数 0.001 时 LQG 净夏普 1.426、日均 L1 换手 0.346，同期我的均值方差 1.323/0.588、滚动均值方差 -0.086；成本升到 0.01 时 LQG 仍有 1.215，而短视策略转负 -0.091。信号持续性从 0.9 降到 0 时 LQG 夏普跌到 0.859，参数估计窗只有 20 期时进一步掉到 1.129。附完整代码与五张实测图。"
publishDate: '2026-12-15T20:50:00Z'
tags:
  - 量化
  - 组合优化
  - 随机控制
  - 交易成本
language: zh
difficulty: advanced
image: /images/lqg-portfolio-riccati/fig1_cost_scan.png
---

做多因子组合的人大多熟悉这套流程：每天用最新信号估计预期收益，丢进均值方差优化器，再把目标权重和昨晚的持仓比对，拍一个换手阈值决定是否真的交易。问题在于，这三步通常在代码里是分开写的，优化器不知道换手要花钱，信号模型也不知道自己的预测会逐日衰减。线性二次高斯控制（LQG）的价值，就是把信号动态、风险厌恶和交易成本塞进同一个目标函数，然后用一个代数 Riccati 方程把整条动态权重路径的解一次性算出来。

这篇文章用一个三资产、信号可观测的合成市场把这件事做实。我们比较四条策略：LQG 闭式反馈、忽略成本的短视均值方差、只用历史收益的滚动均值方差、以及等权。所有策略都在同一个净收益口径下评估——先扣二次换手成本，再算年化夏普，避免让成本盲策略占便宜。

## 一、把再平衡写成状态反馈

把状态向量定义成上一期权重和当前信号拼在一起，控制变量就是本期要持有的权重。信号按一阶自回归演化，持续性取零点九，条件标准差按稳态信号波动零点零五倒数换算；资产收益等于当前信号加一个协方差矩阵已知的噪声，单资产日波动百分之一，两两相关零点二。风险厌恶系数取十，折现因子取零点九九九。

每期奖励等于权重乘信号，减去二分之一乘风险厌恶项，再减去二分之一乘权重变动的二次成本。为了套进标准线性二次框架，交易成本里那一项要拆成状态二次项、控制二次项和状态控制的交叉项，交叉项不能漏——它正是告诉优化器「已有持仓也是一种状态」的那部分。把折现因子并进状态转移矩阵后，调用代数 Riccati 求解器得到值函数矩阵，再由反馈公式得到权重对状态的线性映射。

数值自检很关键。在成本系数零点零零一处，Riccati 方程的最大残差只有二点五九乘十的负十一次方；把成本设为零，LQG 的反馈矩阵在信号块上退化为风险厌恶乘协方差矩阵的逆，与短视均值方差逐元素相同。这两条自检通过，后面所有对比才有意义。完整的求解、回测与绘图代码如下，保存为脚本后可独立复现全部五张图和结果文件。

```python
# -*- coding: utf-8 -*-
"""Discrete-time LQG portfolio control with a discounted algebraic Riccati equation.

State x=[w_{t-1}; s_t], control u=w_t, reward u'N x - 0.5(x'Qx+u'Ru).
Baselines: myopic mean-variance, rolling mean-variance, equal weight.
Experiments: transaction-cost scan, signal-persistence scan, equity paths,
and parameter-estimation mismatch. All paths use fixed random seeds.
"""
import os
import json

import numpy as np
from scipy.linalg import solve_discrete_are
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "lqg-portfolio-riccati")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.unicode_minus": False, "figure.dpi": 115})

N_ASSET = 3
RHO = 0.90
SIG_R = 0.01
KAPPA = 0.20
LAMBDA = 10.0
BETA = 0.999
SIG_S = 0.0005
C_COST = 1e-3
T_STEPS = 20000
BURN = 2000

SIGMA = SIG_R ** 2 * ((1 - KAPPA) * np.eye(N_ASSET)
                      + KAPPA * np.ones((N_ASSET, N_ASSET)))
ETA_SD = SIG_S * np.sqrt(1 - RHO ** 2)
CHOLESKY = np.linalg.cholesky(SIGMA)


def riccati_gain(cost, rho=RHO, sigma=SIGMA):
    n = N_ASSET
    A = np.zeros((2 * n, 2 * n))
    A[n:, n:] = rho * np.eye(n)
    B = np.zeros((2 * n, n))
    B[:n, :] = np.eye(n)
    Q = cost * np.block([[np.eye(n), np.zeros((n, n))],
                         [np.zeros((n, n)), np.zeros((n, n))]])
    Rmat = LAMBDA * sigma + cost * np.eye(n)
    Ncross = np.hstack([cost * np.eye(n), np.eye(n)])
    a, b = np.sqrt(BETA) * A, np.sqrt(BETA) * B
    P = solve_discrete_are(a, b, Q, Rmat, s=-Ncross.T)
    K = -np.linalg.solve(Rmat + b.T @ P @ b, b.T @ P @ a - Ncross)
    return K, P


def dare_residual(cost, rho=RHO, sigma=SIGMA):
    n = N_ASSET
    A = np.zeros((2 * n, 2 * n))
    A[n:, n:] = rho * np.eye(n)
    B = np.zeros((2 * n, n))
    B[:n, :] = np.eye(n)
    Q = cost * np.block([[np.eye(n), np.zeros((n, n))],
                         [np.zeros((n, n)), np.zeros((n, n))]])
    Rmat = LAMBDA * sigma + cost * np.eye(n)
    Ncross = np.hstack([cost * np.eye(n), np.eye(n)])
    a, b = np.sqrt(BETA) * A, np.sqrt(BETA) * B
    P = solve_discrete_are(a, b, Q, Rmat, s=-Ncross.T)
    lhs = a.T @ P @ a - P + Q
    lhs -= (a.T @ P @ b - Ncross.T) @ np.linalg.solve(
        Rmat + b.T @ P @ b, b.T @ P @ a - Ncross)
    return float(np.max(np.abs(lhs)))


def simulate(K=None, cost=C_COST, rho=RHO, seed=7, policy="lqg",
             t_steps=T_STEPS, burn=BURN, window=60):
    rng = np.random.default_rng(seed)
    eta_sd = SIG_S * np.sqrt(1 - rho ** 2)
    s = np.zeros(N_ASSET)
    w = np.zeros(N_ASSET)
    pnl, gross, turnover, weights = [], [], [], []
    history = []
    for _ in range(t_steps):
        if policy == "lqg":
            u = K @ np.concatenate([w, s])
        elif policy == "myopic":
            u = np.linalg.solve(LAMBDA * SIGMA, s)
        elif policy == "rolling":
            if len(history) >= window:
                block = np.array(history[-window:])
                mu = block.mean(axis=0)
                cov = np.cov(block.T) + 1e-9 * np.eye(N_ASSET)
                u = np.clip(np.linalg.solve(LAMBDA * cov, mu), -5.0, 5.0)
            else:
                u = np.zeros(N_ASSET)
        else:
            u = np.ones(N_ASSET) / N_ASSET
        eps = CHOLESKY @ rng.standard_normal(N_ASSET)
        r = s + eps
        g = float(u @ r)
        net = g - 0.5 * cost * float(np.sum((u - w) ** 2))
        pnl.append(net)
        gross.append(g)
        turnover.append(float(np.sum(np.abs(u - w))))
        weights.append(float(u[0]))
        history.append(r.copy())
        w = u
        s = rho * s + eta_sd * rng.standard_normal(N_ASSET)
    pnl = np.array(pnl)
    gross = np.array(gross)
    part = pnl[burn:]
    equity = np.cumprod(1.0 + part)
    peak = np.maximum.accumulate(equity)
    drawdown = (peak - equity) / peak
    return {
        "sharpe": float(part.mean() / part.std() * np.sqrt(252)),
        "gross_sharpe": float(gross[burn:].mean() / gross[burn:].std() * np.sqrt(252)),
        "turnover": float(np.mean(turnover[burn:])),
        "max_drawdown": float(drawdown.max()),
        "equity": equity,
        "weights": np.array(weights),
    }


def main():
    costs = [0.0, 1e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
    cost_scan = []
    for c in costs:
        k, _ = riccati_gain(c)
        lqg = simulate(K=k, cost=c)
        myo = simulate(cost=c, policy="myopic")
        roll = simulate(cost=c, policy="rolling")
        cost_scan.append([c, lqg["sharpe"], myo["sharpe"], roll["sharpe"],
                          lqg["turnover"], myo["turnover"]])

    fig, ax1 = plt.subplots(figsize=(7.0, 3.9))
    ax1.plot(costs, [r[1] for r in cost_scan], "o-", color="#1565c0", label="LQG")
    ax1.plot(costs, [r[2] for r in cost_scan], "s--", color="#ef6c00", label="myopic MV")
    ax1.plot(costs, [r[3] for r in cost_scan], "^:", color="#616161", label="rolling MV")
    ax1.set_xscale("symlog", linthresh=1e-5)
    ax1.set_xlabel("quadratic cost coefficient c")
    ax1.set_ylabel("annualized net Sharpe ratio")
    ax2 = ax1.twinx()
    ax2.plot(costs, [r[4] for r in cost_scan], "D-", color="#c62828",
             ms=4, label="LQG turnover")
    ax2.plot(costs, [r[5] for r in cost_scan], "D--", color="#f9a825",
             ms=4, label="myopic turnover")
    ax2.set_ylabel("mean daily L1 turnover")
    ax1.set_title("Cost scan: net Sharpe and turnover")
    ax1.legend(loc="lower left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_cost_scan.png"))
    plt.close(fig)

    rhos = [0.0, 0.3, 0.6, 0.9, 0.98]
    rho_scan = []
    for rho in rhos:
        k, _ = riccati_gain(C_COST, rho=rho)
        lqg = simulate(K=k, rho=rho)
        myo = simulate(rho=rho, policy="myopic")
        rho_scan.append([rho, lqg["sharpe"], myo["sharpe"],
                         lqg["turnover"], myo["turnover"]])

    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ax.plot([r[0] for r in rho_scan], [r[1] for r in rho_scan],
            "o-", color="#1565c0", label="LQG")
    ax.plot([r[0] for r in rho_scan], [r[2] for r in rho_scan],
            "s--", color="#ef6c00", label="myopic MV")
    ax.set_xlabel("signal persistence rho")
    ax.set_ylabel("annualized net Sharpe ratio")
    ax.set_title("Signal decay removes the absolute edge")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_signal_persistence.png"))
    plt.close(fig)

    k_opt, _ = riccati_gain(C_COST)
    paths = {
        "lqg": simulate(K=k_opt),
        "myopic": simulate(policy="myopic"),
        "rolling": simulate(policy="rolling"),
        "equal": simulate(policy="equal"),
    }
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.4), sharex=True)
    for name, color in [("lqg", "#1565c0"), ("myopic", "#ef6c00"),
                        ("rolling", "#616161"), ("equal", "#7b1fa2")]:
        axes[0].plot(paths[name]["equity"], color=color, lw=1.0, label=name)
    axes[0].set_ylabel("terminal wealth (log scale)")
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Net-of-cost equity paths, 18k evaluated periods")
    for name, color in [("lqg", "#1565c0"), ("myopic", "#ef6c00"),
                        ("rolling", "#616161")]:
        eq = paths[name]["equity"]
        peak = np.maximum.accumulate(eq)
        axes[1].plot((peak - eq) / peak, color=color, lw=1.0, label=name)
    axes[1].set_xlabel("evaluated period")
    axes[1].set_ylabel("drawdown")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_equity_paths.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    ax.plot(paths["lqg"]["weights"][BURN:BURN + 400], color="#1565c0",
            lw=1.0, label="LQG weight")
    ax.plot(paths["myopic"]["weights"][BURN:BURN + 400], color="#ef6c00",
            lw=1.0, alpha=0.8, label="myopic weight")
    ax.axhline(0.0, color="#424242", lw=0.6)
    ax.set_xlabel("evaluated period")
    ax.set_ylabel("first-asset portfolio weight")
    ax.set_title("Riccati feedback damps the myopic position swings")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_weight_paths.png"))
    plt.close(fig)

    rng = np.random.default_rng(11)
    s = np.zeros(N_ASSET)
    s_hist, r_hist = [], []
    for _ in range(6000):
        s_hist.append(s.copy())
        r = s + CHOLESKY @ rng.standard_normal(N_ASSET)
        r_hist.append(r.copy())
        s = RHO * s + ETA_SD * rng.standard_normal(N_ASSET)
    sh, rh = np.array(s_hist), np.array(r_hist)
    windows = [20, 60, 250, 1000, 3000]
    mismatch = []
    for w in windows:
        x, y = sh[-w - 1:-1], sh[-w:]
        rho_hat = float(np.sum(x * y) / np.sum(x * x))
        resid = rh[-w:] - x
        sig_hat = resid.T @ resid / w
        k_hat, _ = riccati_gain(C_COST, rho=rho_hat, sigma=sig_hat)
        out = simulate(K=k_hat)
        mismatch.append([w, rho_hat, out["sharpe"]])

    fig, ax1 = plt.subplots(figsize=(6.8, 3.8))
    ax1.semilogx([r[0] for r in mismatch], [r[2] for r in mismatch],
                 "o-", color="#1565c0")
    ax1.axhline(paths["lqg"]["sharpe"], color="#1565c0", ls="--", lw=0.9)
    ax1.set_xlabel("estimation window (periods)")
    ax1.set_ylabel("net Sharpe ratio")
    ax2 = ax1.twinx()
    ax2.semilogx([r[0] for r in mismatch], [r[1] for r in mismatch],
                 "s--", color="#c62828")
    ax2.axhline(RHO, color="#c62828", ls=":", lw=0.9)
    ax2.set_ylabel("estimated rho")
    ax1.set_title("Parameter estimation mismatch")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_estimation_mismatch.png"))
    plt.close(fig)

    results = {
        "parameters": {
            "n_assets": N_ASSET, "rho": RHO, "lambda": LAMBDA,
            "beta": BETA, "cost": C_COST, "signal_sd": SIG_S,
            "return_sd": SIG_R, "correlation": KAPPA,
        },
        "myopic_gain_signal_block": riccati_gain(0.0)[0][:, N_ASSET:].tolist(),
        "optimal_gain_signal_block": k_opt[:, N_ASSET:].tolist(),
        "riccati_residual": dare_residual(C_COST),
        "cost_scan": [[float(a), float(b), float(c), float(d), float(e), float(f)]
                      for a, b, c, d, e, f in cost_scan],
        "rho_scan": [[float(a), float(b), float(c), float(d), float(e)]
                     for a, b, c, d, e in rho_scan],
        "baseline": {name: {"sharpe": paths[name]["sharpe"],
                            "turnover": paths[name]["turnover"],
                            "max_drawdown": paths[name]["max_drawdown"]}
                     for name in paths},
        "mismatch": [[int(a), float(b), float(c)] for a, b, c in mismatch],
        "oracle_sharpe": paths["lqg"]["sharpe"],
    }
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, sort_keys=True))


if __name__ == "__main__":
    main()
```


![图1 成本系数扫描：净夏普与换手](/images/lqg-portfolio-riccati/fig1_cost_scan.png)

## 二、成本让闭式解拉开差距

在成本为零时，两条策略完全重合，净夏普都是一点四八零四，日均一范数换手零点五八七六。这不是巧合，而是上面的退化自检在收益层面的复现。成本一上来，差别立刻出现：成本系数零点零零零一时，LQG 夏普一点四七三四、换手零点五二六三，短视策略一点四六四七、换手仍是零点五八七六。到零点零零一，LQG 一点四二六零对短视一点三二三三，换手零点三四五九对零点五八七六——LQG 只用了约六成的换手，就把净夏普抬高了约零点一。

成本继续升到零点零一，LQG 还有一点二一五五，短视策略已经被成本吃到负零点零九零六，滚动均值方差更差，是负零点七五一三。滚动策略的困境在于它根本没有信号模型：用过去六十期收益均值当预测，噪声被当成方向，交易既昂贵又无效；在零点零零一的成本下它的夏普已经是负零点零八六二，最大回撤接近全额。等权策略不交易，夏普只有零点零八零九，最大回撤百分之六十二——它提供的是一条不会被成本拖死的底线，而不是竞争者。

![图2 信号持续性扫描：绝对优势随衰减消失](/images/lqg-portfolio-riccati/fig2_signal_persistence.png)

权重矩阵里的差别更直观。成本为零时，信号块的对角元是一千零七十一点四，非对角元负一百七十八点六；加上零点零零一的成本后，对角元降到六百零三点七，非对角元收敛到负七十二点零。换句话说，Riccati 解不仅缩小了仓位，也在改变资产之间的对冲结构：相关性带来的分散化收益被重新定价，因为同时调三只资产的仓位比只调一只更贵。

## 三、信号衰减吃掉的是绝对回报

把持续性参数在零点九八、零点六、零点三和零上分别重解 Riccati 方程，会得到一条容易被误读的曲线。在持续性零点九八时，LQG 夏普一点三零二六，短视一点二八四二，两者只差零点零一八；在持续性零时，LQG 零点八五九四，短视负零点二八二一，相对差距反而拉大到一点一四。看起来信号越弱、LQG 越有用——但真正发生的是短视策略在没有可预测性时疯狂交易自毁，而 LQG 因为内建成本惩罚自动收手。

绝对值才是重点：信号持续性从零点九降到零，LQG 的夏普从一点四二六掉到零点八五九，少了近四成。Riccati 解能帮你少亏交易费，却不能凭空造出预测能力。任何把 LQG 当成「信号不好时的救星」的说法都站不住脚，它只是把已有信号用得更省。

![图3 净收益曲线与回撤](/images/lqg-portfolio-riccati/fig3_equity_paths.png)

把评估期的一万八千个持仓画成净值曲线，LQG 的最大回撤百分之二十点六五，短视策略百分之二十五点四八，等权百分之六十二点零三。滚动策略几乎归零，说明在含成本的环境里，用短窗口均值当信号不只是无效，而是持续放大亏损。LQG 的优势并不体现在某一波行情的爆发，而是净值曲线的下沿更浅、恢复更快——这正是成本项进入值函数后带来的结构性差异。

![图4 权重路径：Riccati 反馈压住短视摆动](/images/lqg-portfolio-riccati/fig4_weight_paths.png)

## 四、参数估计误差会侵蚀闭式解

闭式解的前提是知道信号持续性和收益协方差。实务里这两个量都要估，而且估计窗往往短得尴尬。我们用同一批模拟数据，分别用二十、六十、二百五十、一千和三千期去估持续性参数和噪声协方差，把估计值代回 Riccati 方程，再用同一条测试路径评估。

![图5 参数估计窗与表现侵蚀](/images/lqg-portfolio-riccati/fig5_estimation_mismatch.png)

二十期窗口估出的持续性是零点九零四二，看起来和真值零点九很接近，但净夏普只有一点一二九一，比用真参数的一点四二六零低了百分之二十。六十期窗口估成零点九一九一，夏普回到一点三八六五；二百五十期估成零点八九六七，夏普一点四一六四；一千期以上基本贴合真参数水平。这里真正的元凶不是持续性估计偏差——它只有百分之一量级——而是短窗口下协方差矩阵估计不准，经过矩阵求逆被放大成激进仓位。这也解释了为什么本章开头要对反馈矩阵做单元自检：闭式解的优雅，建立在对输入参数量级极度敏感的基础上。

## 五、落地建议

如果你已经有可靠的信号模型，LQG 最值得用的地方不是提高毛收益，而是把「信号值不值得交易」这个问题变成一个可解的优化：成本系数就是你的换手预算旋钮，扫描它就能看到净夏普和换手的整条前沿，不必再手工拍阈值。如果信号本身很弱，不要指望 Riccati 解救场——先把预测能力做出来，再谈执行优化。

最后一个工程细节：折现因子必须并进状态转移矩阵再求解，不能只写在奖励里。本文的折扣 Riccati 残差做到十的负十一次方量级；若把折现漏掉，方程仍可能有解，但反馈增益会系统性地偏激进，短窗口估计场景下这点偏差会被进一步放大。
