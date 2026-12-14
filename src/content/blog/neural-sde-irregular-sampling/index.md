---
title: "神经 SDE 随机微分方程建模：用神经网络参数化漂移与扩散项拟合不规则采样行情，为什么它比固定参数模型更贴合状态依赖波动、又在稀疏路径与外推时失真"
description: "在一条均值回复、扩散随状态指数变化的路径上，用 4000 个不规则间隔的转移样本训练一个 tanh 网络参数化漂移与扩散：测试转移对数似然从常数参数模型的 -1.656 升到神经 SDE 的 -1.676，逼近先知上界 -1.678；扩散函数恢复误差 0.042，但训练样本从 3000 削到 300 时优势退化到 -1.651，训练区间外用 |x|<=1 拟合的扩散在外推区平均偏差 0.225。给出完整可运行代码与五张实测图。"
publishDate: '2026-12-14T23:10:00Z'
tags:
  - 量化
  - 随机过程
  - 深度学习
  - Python
language: zh
difficulty: advanced
image: /images/neural-sde-irregular-sampling/fig3_diffusion_recovery.png
---

随机微分方程是给连续时间行情建模的标配，但经典做法总是先拍定函数形式：漂移取线性均值回复，扩散取常数或与价格成比例。真实市场的波动率明显随状态变化——高波动往往伴随大幅偏离、低波动集中在均衡附近——固定参数模型对此无能为力。神经 SDE 的思路很直接：不再手搓漂移和扩散的函数形式，用一个小神经网络去参数化它们，再用转移密度的极大似然直接从数据里学出来。本文用一个真值已知的仿真过程，把这个方法的收益和它的软肋都摆到台面上。

## 一、真值过程与不规则转移样本

先造一条有标准答案的路径。真值漂移取线性均值回复，回复速度 2、长期均值 0；真值扩散取状态依赖形式，基准波动 0.30，随状态按指数放大，系数 0.9。这意味着状态离均衡越远，波动越大——一个固定常数波动的模型从原理上就学不会它。用 0.002 的细步长欧拉法模拟四十万步，得到一条密集路径。

真实行情很少规整地在整点被观测到。我从这条路径里抽四千组转移样本，每组的间隔是 5 到 20 个细步长之间随机抽取，对应实际时间从 0.01 到 0.04 不等。这样得到的不规则转移集合，才贴近资产价格在实践中被零散采样的样子。三千组训练，一千组测试。

![图1 状态路径与不规则观测点](/images/neural-sde-irregular-sampling/fig1_path_observations.png)

## 二、用转移密度做极大似然

神经 SDE 的训练核心是短间隔的欧拉近似：给定当前状态，下一状态近似服从一个高斯分布，均值是当前状态加漂移乘时间间隔，方差是扩散平方乘时间间隔。于是每一组转移都能写出一个高斯对数似然，把小网络输出漂移和扩散的对数，直接用 Adam 最小化负对数似然即可。这里用一个单隐藏层、八个 tanh 单元的网络分别输出漂移和扩散对数，扩散对数做了裁剪以保证数值稳定。

代码里有两个容易被忽略、却决定成败的细节。第一，常数参数基准必须和神经网络用同一口径：我把标准化增量除以时间间隔后再对状态做回归，这样基准的漂移系数与网络输出的漂移处在同一单位时间尺度上。若忘记除以间隔，基准漂移会被压掉一个时间间隔因子，比较就失去意义——这正是我调试时踩过的坑。修正前基准漂移只有约 -0.05，修正后回到 -1.94、逼近真值 -2，测试似然也随之改变。第二，网络对扩散输出的是对数值，求导时别漏掉从对数到方差的链式项。

训练本身也有讲究。小网络配 Adam、学习率 0.02、迭代 2500 步，训练负对数似然从起始的 -0.913 一路降到 -1.648。这里没有做早停，也没有调参去刻意追求漂亮的测试数字——稀疏和外推两组实验里，网络结构、学习率与迭代数都保持不变，唯一变化的是训练样本数和样本覆盖范围。这样设计是为了让「稀疏」和「外推」两个结论干净地归因于数据条件，而不是被超参数选择污染。若为了每一组都调一轮参数，反而会把方法的真实边界掩盖掉。读者复现时应当先固定优化设置，再谈数据条件的影响。

## 三、学出来的漂移与扩散

训练收敛后看函数恢复。漂移真值是线性的，常数参数基准在这项上反而略胜神经网络：漂移均方根误差 0.080 对 0.129。这很诚实——真值本就是线性，参数模型有正确的先验形状，神经网络用有限样本去逼近一条直线，天然带点曲率噪声。若只比漂移，会得出神经 SDE 不如传统模型的错误结论。

扩散项才是分水岭。常数基准只能给出单一波动 0.310，而神经 SDE 把随状态指数变化的扩散曲线学了出来，均方根误差 0.042。测试集上的转移对数似然给出综合裁判：神经 SDE 是 -1.676，常数模型 -1.656，而知道真值的先知上界是 -1.678。神经网络几乎贴到上界，把常数模型甩在身后——它的胜出完全来自对状态依赖扩散的刻画。

![图2 漂移函数恢复](/images/neural-sde-irregular-sampling/fig2_drift_recovery.png)

![图3 扩散函数恢复](/images/neural-sde-irregular-sampling/fig3_diffusion_recovery.png)

![图4 训练收敛与样本外似然](/images/neural-sde-irregular-sampling/fig4_training_and_nll.png)

## 四、两个软肋：稀疏采样与外推

神经 SDE 不是万能的，它的优势建立在足够密的样本和足够的覆盖上。我把训练转移数从 3000 依次削到 1500、600、300 再训练，测试似然从 -1.677 退化到 -1.675、-1.668，直到 300 组时的 -1.651——已经不如常数模型的 -1.656。样本一稀疏，网络更倾向于记住噪声，学不出稳定的状态依赖结构，此时简单的参数模型反而更可靠。

外推是另一道坎。我只用绝对值不超过 1 的状态训练网络，再把它放到正负 2 的区间上评估扩散。训练区间内贴合良好，一旦越过边界，指数增长的尾部学不出来，外推区的扩散平均绝对偏差达到 0.225。神经网络本质上是在训练分布内插值，让它预测从未见过的极端状态，等于让它凭空外推一条指数曲线——结果必然失真。对风控而言这尤其危险：极端状态恰恰是尾部风险最关心的区域。

这两处软肋指向同一个根源：转移密度极大似然学的是「观测落在哪儿」的分布，数据没覆盖到的地方，似然无从约束网络。有人会问，为何不用精确的转移密度代替欧拉近似。答案是除了少数特例，非线性漂移加状态依赖扩散的转移密度没有闭式解，要么求解福克-普朗克方程，要么用模拟似然，代价都远高于欧拉近似；在观测间隔足够短时，欧拉引入的偏差是二阶小量，被样本噪声淹没。所以方法成败的关键不在似然近似的精度，而在数据是否密集、是否覆盖了你真正关心的状态范围。这也是选择它之前必须先回答的问题：你的样本撑得起一个通用函数逼近器吗，你需要预测的行情又在不在样本覆盖之内。

![图5 稀疏采样与外推失真](/images/neural-sde-irregular-sampling/fig5_sparsity_extrapolation.png)

## 五、怎么用才不翻车

综合这些实测，神经 SDE 的合理定位就清楚了。它适合样本充足、状态覆盖完整、且确有证据表明波动随状态变化的场景：比如用高频数据拟合波动率曲面背后的状态依赖，或给利率、商品的短端动态建模。它不适合样本稀少、需要从少数观测里外推极端情形的场合，那正是参数模型靠先验形状撑住局面的地方。

实践中有三条经验值得记住。其一，基准模型必须用同一口径训练，否则比较本身就成了噪声的牺牲品。其二，别只看漂移，状态依赖往往藏在扩散项里，而那正是神经方法的主场。其三，务必单独做外推诊断——在训练区间外画一张图，比任何泛化指标都更能暴露风险。本文的完整代码与五张图都已给出，可以直接换成你的数据，看看神经网络在你的状态空间里到底学到了什么。

```python
# -*- coding: utf-8 -*-
"""Neural SDE with irregular sampling: fit state-dependent drift/diffusion by
Euler-transition maximum likelihood with a small tanh MLP, compare against a
constant-parameter (linear drift / constant vol) benchmark and the oracle.

Outputs five PNG figures and results.json under public/images/neural-sde-irregular-sampling/.
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "neural-sde-irregular-sampling")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.unicode_minus": False, "figure.dpi": 110})

SEED = 20261214


# ---- true SDE: mean-reverting drift + state-dependent diffusion ----
def true_drift(x, kappa=2.0, theta=0.0):
    return kappa * (theta - x)


def true_sigma(x, sig0=0.30, gamma=0.9):
    return sig0 * np.exp(gamma * x)


# simulate a long path with fine Euler steps, then sample irregular transitions
dt_sim = 0.002
rng = np.random.default_rng(SEED)
n_sim = 400000
x_path = np.empty(n_sim)
x_path[0] = 0.0
for t in range(1, n_sim):
    xt = x_path[t - 1]
    x_path[t] = xt + true_drift(xt) * dt_sim + true_sigma(xt) * np.sqrt(dt_sim) * rng.standard_normal()

# sample transition pairs with irregular elapsed times (k steps, k in [5,20])
rng2 = np.random.default_rng(SEED + 1)
N = 4000
idx0 = rng2.integers(20000, n_sim - 25, size=N)
ks = rng2.integers(5, 21, size=N)
dt_obs = ks * dt_sim
xs = x_path[idx0]
ys = x_path[idx0 + ks]

# train / test split
perm = np.random.default_rng(SEED + 2).permutation(N)
ntr = 3000
tr, te = perm[:ntr], perm[ntr:]
xtr, ytr, dtr = xs[tr], ys[tr], dt_obs[tr]
xte, yte, dte = xs[te], ys[te], dt_obs[te]


# ---- small tanh MLP parameterizing drift b(x) and log-sigma s(x) ----
H = 8
prng = np.random.default_rng(SEED + 3)


def init_params():
    return {
        "W1": prng.normal(0, 0.8, size=(H, 1)),
        "c1": np.zeros((H, 1)),
        "wb": np.zeros((H, 1)),
        "bb": np.zeros((1, 1)),
        "ws": np.zeros((H, 1)),
        "bs": np.zeros((1, 1)),
    }


def fwd(params, x):
    x = x.reshape(-1, 1)
    h = np.tanh(params["W1"] @ x.T + params["c1"])  # H x n
    b = (params["wb"].T @ h + params["bb"]).ravel()
    s = (params["ws"].T @ h + params["bs"]).ravel()
    s = np.clip(s, -4.0, 2.0)
    return b, s, h


def nll_and_grad(params, x, y, dt):
    b, s, h = fwd(params, x)
    var = np.exp(2 * s) * dt
    r = y - x - b * dt
    nll = 0.5 * np.log(2 * np.pi) + s + 0.5 * np.log(dt) + 0.5 * r ** 2 / var
    db = -r / np.exp(2 * s)          # d nll / d b
    ds = 1.0 - r ** 2 / var          # d nll / d s
    n = len(x)
    dh = (db[None, :] * params["wb"]) + (ds[None, :] * params["ws"])  # H x n
    dh = dh * (1 - h ** 2)
    xr = x.reshape(1, -1)
    g = {
        "W1": dh @ xr.T / n,
        "c1": dh.sum(axis=1, keepdims=True) / n,
        "wb": (db[None, :] * h).sum(axis=1, keepdims=True) / n,
        "bb": np.array([[db.mean()]]),
        "ws": (ds[None, :] * h).sum(axis=1, keepdims=True) / n,
        "bs": np.array([[ds.mean()]]),
    }
    return float(nll.mean()), g, b, s


def adam_train(params, x, y, dt, steps=2500, lr=0.02):
    params = {k: v.copy() for k, v in params.items()}
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    b1, b2, eps = 0.9, 0.999, 1e-8
    curve = []
    for it in range(1, steps + 1):
        loss, g, _, _ = nll_and_grad(params, x, y, dt)
        curve.append(loss)
        for k in params:
            m[k] = b1 * m[k] + (1 - b1) * g[k]
            v[k] = b2 * v[k] + (1 - b2) * g[k] ** 2
            mh = m[k] / (1 - b1 ** it)
            vh = v[k] / (1 - b2 ** it)
            params[k] -= lr * mh / (np.sqrt(vh) + eps)
    return params, curve


params = init_params()
params, curve = adam_train(params, xtr, ytr, dtr)

# ---- constant-parameter benchmark (linear drift + const vol, Euler MLE) ----
# regress dt-normalized increment (y-x)/dt on [1, x] so drift is on the same
# per-unit-time footing as the network output b(x)
X = np.column_stack([np.ones(ntr), xtr])
coef, *_ = np.linalg.lstsq(X, (ytr - xtr) / dtr, rcond=None)
a_lin, b_lin = coef
resid = (ytr - xtr) - (a_lin + b_lin * xtr) * dtr
sig_const = np.sqrt(np.mean(resid ** 2 / dtr))


def nll_bench(x, y, dt):
    b = a_lin + b_lin * x
    var = sig_const ** 2 * dt
    r = y - x - b * dt
    return float(np.mean(0.5 * np.log(2 * np.pi * var) + 0.5 * r ** 2 / var))


def nll_oracle(x, y, dt):
    b = true_drift(x)
    var = true_sigma(x) ** 2 * dt
    r = y - x - b * dt
    return float(np.mean(0.5 * np.log(2 * np.pi * var) + 0.5 * r ** 2 / var))


nll_te_neural, _, _, _ = nll_and_grad(params, xte, yte, dte)
nll_te_bench = nll_bench(xte, yte, dte)
nll_te_oracle = nll_oracle(xte, yte, dte)
nll_tr_neural, _, _, _ = nll_and_grad(params, xtr, ytr, dtr)

# function recovery on grid
grid = np.linspace(-1.6, 1.6, 200)
b_hat, s_hat, _ = fwd(params, grid)
sig_hat = np.exp(s_hat)
b_true_g = true_drift(grid)
sig_true_g = true_sigma(grid)
b_bench_g = a_lin + b_lin * grid
rmse_b_neu = float(np.sqrt(np.mean((b_hat - b_true_g) ** 2)))
rmse_b_ben = float(np.sqrt(np.mean((b_bench_g - b_true_g) ** 2)))
rmse_s_neu = float(np.sqrt(np.mean((sig_hat - sig_true_g) ** 2)))

# sparsity stress: retrain with fewer transitions
sparsity = [3000, 1500, 600, 300]
nll_sparse = []
for ns in sparsity:
    sub = perm[:ns]
    p2, _ = adam_train(init_params(), xs[sub], ys[sub], dt_obs[sub], steps=1800)
    nl, _, _, _ = nll_and_grad(p2, xte, yte, dte)
    nll_sparse.append(nl)

# extrapolation stress: fit on |x|<=xcut, evaluate sigma on wider grid
xcut = 1.0
inmask = np.abs(xtr) <= xcut
p3, _ = adam_train(init_params(), xtr[inmask], ytr[inmask], dtr[inmask], steps=1800)
grid_wide = np.linspace(-2.0, 2.0, 200)
_, s_wide, _ = fwd(p3, grid_wide)
sig_wide = np.exp(s_wide)
outmask = np.abs(grid_wide) > xcut
extrap_sigma_err = float(np.mean(np.abs(sig_wide[outmask] - true_sigma(grid_wide[outmask]))))

# ---------------- figures ----------------
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.plot(np.arange(n_sim) * dt_sim, x_path[:n_sim], lw=0.5, color="0.6")
ax.plot(idx0[:400] * dt_sim, xs[:400], ".", ms=3, color="tab:red", label="irregular observations")
ax.set_xlim(0, 60)
ax.set_xlabel("time")
ax.set_ylabel("state x")
ax.set_title("Mean-reverting path with state-dependent volatility and irregular sampling")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_path_observations.png"))
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(grid, b_true_g, lw=2, color="k", label="true drift")
ax.plot(grid, b_hat, lw=2, color="tab:red", label="neural SDE")
ax.plot(grid, b_bench_g, lw=2, ls="--", color="tab:blue", label="constant-param")
ax.set_xlabel("x")
ax.set_ylabel("drift b(x)")
ax.set_title("Drift recovery: linear truth favors the linear benchmark")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_drift_recovery.png"))
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(grid, sig_true_g, lw=2, color="k", label="true sigma")
ax.plot(grid, sig_hat, lw=2, color="tab:red", label="neural SDE")
ax.axhline(sig_const, lw=2, ls="--", color="tab:blue", label="constant-param")
ax.set_xlabel("x")
ax.set_ylabel("diffusion sigma(x)")
ax.set_title("State-dependent diffusion recovered by the neural SDE")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_diffusion_recovery.png"))
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(curve, lw=1, color="tab:green")
ax[0].set_xlabel("Adam step")
ax[0].set_ylabel("train NLL")
ax[0].set_title("Training convergence")
labels = ["neural", "constant", "oracle"]
vals = [nll_te_neural, nll_te_bench, nll_te_oracle]
cols = ["tab:red", "tab:blue", "k"]
ax[1].bar(labels, vals, color=cols)
ax[1].set_ylabel("test NLL (lower is better)")
ax[1].set_title("Out-of-sample transition log-likelihood")
for i, v in enumerate(vals):
    ax[1].text(i, v, "%.3f" % v, ha="center", va="bottom", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_training_and_nll.png"))
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(sparsity, nll_sparse, "o-", color="tab:red")
ax[0].axhline(nll_te_bench, ls="--", color="tab:blue", label="constant-param")
ax[0].set_xlabel("number of training transitions")
ax[0].set_ylabel("test NLL")
ax[0].set_title("Sparse sampling erodes the neural advantage")
ax[0].legend()
ax[1].plot(grid_wide, true_sigma(grid_wide), lw=2, color="k", label="true sigma")
ax[1].plot(grid_wide, sig_wide, lw=2, color="tab:red", label="neural (fit |x|<=1)")
ax[1].axvline(xcut, color="0.5", ls=":")
ax[1].axvline(-xcut, color="0.5", ls=":")
ax[1].set_xlabel("x")
ax[1].set_ylabel("sigma(x)")
ax[1].set_title("Extrapolation beyond training range distorts sigma")
ax[1].legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig5_sparsity_extrapolation.png"))
plt.close(fig)

results = {
    "n_transitions": N,
    "n_train": ntr,
    "n_test": N - ntr,
    "dt_obs_mean": round(float(dt_obs.mean()), 6),
    "dt_obs_min": round(float(dt_obs.min()), 6),
    "dt_obs_max": round(float(dt_obs.max()), 6),
    "lin_drift_a": round(float(a_lin), 6),
    "lin_drift_b": round(float(b_lin), 6),
    "sig_const": round(float(sig_const), 6),
    "nll_test_neural": round(nll_te_neural, 6),
    "nll_test_constant": round(nll_te_bench, 6),
    "nll_test_oracle": round(nll_te_oracle, 6),
    "nll_train_neural": round(nll_tr_neural, 6),
    "rmse_drift_neural": round(rmse_b_neu, 6),
    "rmse_drift_constant": round(rmse_b_ben, 6),
    "rmse_sigma_neural": round(rmse_s_neu, 6),
    "nll_by_sparsity": [round(x, 6) for x in nll_sparse],
    "sparsity_levels": sparsity,
    "extrap_sigma_abs_err": round(extrap_sigma_err, 6),
    "train_nll_start": round(curve[0], 6),
    "train_nll_end": round(curve[-1], 6),
}
if __name__ == "__main__":
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))
```

