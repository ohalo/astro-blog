---
title: "似然写不出来就模拟：SMM 间接推断的三个假象——高阶矩能识别、模拟越长越准、矩越多越有效"
description: "用一个真值已知的跳跃收益模型实测模拟矩估计 SMM：120 次重复里 σ、跳跃概率 p、跳跃均值 μJ 的偏差分别只有 0.0063、-0.0030、0.0130，但 μJ 的标准差达到 0.1010；只匹配二阶矩时参数看着很精确（σ 标准差 0.0365），估出来却是 1.2147 而不是 1，典型的伪精确。模拟长度 200 时 p 的偏差冲到 0.1096，加到 5000 才收敛；把矩从 3 个加到 5 个反而让 σ 的标准差从 0.0280 升到 0.0358。SMM 的自由度是研究者给的，不是数据白送的。"
publishDate: '2026-12-01T01:20:00Z'
tags:
  - 量化
  - 计量经济学
  - 模拟矩估计
  - 跳跃扩散
  - Python
language: zh
difficulty: advanced
image: "/images/simulated-method-of-moments-indirect-inference/fig01_smm_estimates.png"
---

## 一、结论先行：模拟出来的矩，不会自动替你把参数认出来

很多收益模型的似然函数写不出来，或者写出来高得没法算。跳跃—扩散、随机波动率、带摩擦的订单流模型都属于这一类。模拟矩估计（Simulated Method of Moments，SMM）的承诺很诱人：只要能模拟，就能匹配几个矩来估参数。但如果矩选得不对、模拟长度不够、权重矩阵随手给，最后得到的只是一个看起来有小数点后四位的数字。

本文用一个真值完全已知的跳跃模型做实验室，把三件常被误信的事逐项拆开算：

- 三个矩全用上时，120 次重复的偏差确实很小：σ 为 **+0.0063**、p 为 **−0.0030**、μJ 为 **+0.0130**；但 μJ 的标准差达到 **0.1010**，RMSE 0.1014——它的不确定性比另外两个参数大一个数量级。
- 只匹配二阶矩时，σ 的标准差只有 **0.0365**，看上去很稳，估计均值却是 **1.2147**（真值 1），μJ 更是被压到 **2.0403**（真值 3）。少给矩不会让估计变准，只会让它更自信地错。
- 模拟路径长度 M=200 时跳跃概率 p 的偏差是 **+0.1096**，M=5000 时降到 **−0.0072**；但把矩从 3 个扩到 5 个后，σ 的标准差反而从 **0.0280** 升到 **0.0358**。

![三次参数的模拟分布](/images/simulated-method-of-moments-indirect-inference/fig01_smm_estimates.png)

一句话：SMM 的核心工作从来不是「跑模拟」，而是证明你选的矩真的能把参数逐个区分开。

## 二、实验室设定：真值写在代码里

模型刻意做得很简单，便于核对。每期收益

$$
r_t = \sigma z_t + B_t(\mu_J + \xi_t),\qquad z_t,\xi_t\sim N(0,1),\; B_t\sim \mathrm{Bernoulli}(p)
$$

真值取 $(\sigma,p,\mu_J)=(1.0,0.20,3.0)$。三个待匹配的矩是中心化后的二阶、三阶、四阶矩。直觉上，方差主要识别 σ，偏度把 p 和 μJ 一起带出来，峰度再提供一些区分度——这个直觉到底成不成立，要让数据说话。

代码全部自包含：固定随机种子生成观测样本、用同一条模拟随机流反复评估目标函数、Bootstrap 估矩协方差、并画出五张真实计算图。

```python
# -*- coding: utf-8 -*-
"""模拟矩估计 SMM：当似然难写时，用模拟矩做间接推断到底能走多远。
自包含：跳跃模型 DGP（真值已知）+ 模拟矩匹配 + 识别/矩选择/模拟噪声/权重矩阵 + 5 张真实计算图 + results.json。
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

SEED = 20261130
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "images", "simulated-method-of-moments-indirect-inference")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

TRUE = (1.0, 0.20, 3.0)   # sigma, jump prob, jump mean


def simulate(theta, z, b, jn):
    """theta=(sigma,p,muJ)，用固定随机数流生成收益：r = sigma*z + B*(muJ + jn)。"""
    sigma, p, mu_j = theta
    jump = (b < p).astype(float) * (mu_j + jn)
    return sigma * z + jump


def moments(r):
    """中心二阶、三阶、四阶矩。"""
    rc = r - r.mean()
    m2 = float(np.mean(rc ** 2))
    m3 = float(np.mean(rc ** 3))
    m4 = float(np.mean(rc ** 4))
    return np.array([m2, m3, m4])


def make_rng_stream(rng, m):
    return rng.normal(size=m), rng.random(m), rng.normal(size=m)


def smm_fit(data, w, m_sim, reps=1):
    """用固定随机数流匹配矩，返回参数估计。m_sim 越大模拟矩越稳。"""
    m_obs = moments(data)
    z, b, jn = make_rng_stream(np.random.default_rng(SEED + 777), m_sim)

    def obj(theta):
        if theta[0] <= 0 or theta[1] <= 0 or theta[1] >= 1:
            return 1e12
        g = m_obs - moments(simulate(theta, z, b, jn))
        return float(g @ w @ g)

    r = minimize(obj, x0=np.array([1.2, 0.3, 2.0]),
                 bounds=[(0.2, 3.0), (0.01, 0.7), (0.2, 8.0)],
                 method="Nelder-Mead", options={"maxiter": 800, "xatol": 1e-8, "fatol": 1e-10})
    return r.x


def smm_fit_fixed_stream(data, w, z, b, jn):
    """共用同一条模拟随机数流的版本（识别/权重实验用）。"""
    m_obs = moments(data)

    def obj(theta):
        if theta[0] <= 0 or theta[1] <= 0 or theta[1] >= 1:
            return 1e12
        g = m_obs - moments(simulate(theta, z, b, jn))
        return float(g @ w @ g)

    r = minimize(obj, x0=np.array([1.2, 0.3, 2.0]),
                 bounds=[(0.2, 3.0), (0.01, 0.7), (0.2, 8.0)],
                 method="Nelder-Mead", options={"maxiter": 800, "xatol": 1e-8, "fatol": 1e-10})
    return r.x


def diag_weights(data):
    """用观测样本一阶自举估计矩协方差，取对角元素的倒数做权重（两步对角 GMM）。"""
    rng = np.random.default_rng(SEED + 999)
    bs = np.array([moments(data[rng.integers(0, len(data), len(data))]) for _ in range(200)])
    sd = bs.std(axis=0, ddof=1)
    return np.diag(1.0 / np.maximum(sd ** 2, 1e-12))


def main():
    res = {}

    # 实验 1：SMM 主实验，重复 120 次，真值已知
    reps = 120
    n_obs = 3000
    ests = []
    rng = np.random.default_rng(SEED)
    z_s, b_s, jn_s = make_rng_stream(np.random.default_rng(SEED + 777), 40000)
    for r in range(reps):
        rr = np.random.default_rng(SEED + 1000 + r)
        data = simulate(TRUE, *make_rng_stream(rr, n_obs))
        w = diag_weights(data)
        est = smm_fit_fixed_stream(data, w, z_s, b_s, jn_s)
        ests.append(est)
    ests = np.array(ests)
    res["exp1_main"] = {
        "truth": list(TRUE),
        "mean": ests.mean(axis=0).tolist(),
        "bias": (ests.mean(axis=0) - np.array(TRUE)).tolist(),
        "sd": ests.std(axis=0, ddof=1).tolist(),
        "rmse": np.sqrt(np.mean((ests - np.array(TRUE)) ** 2, axis=0)).tolist(),
        "reps": reps,
    }

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8))
    names = ["sigma", "jump prob p", "jump mean muJ"]
    for i in range(3):
        ax[i].hist(ests[:, i], bins=25, color="#2c7fb8", alpha=0.8)
        ax[i].axvline(TRUE[i], color="#c0392b", lw=2, label="truth")
        ax[i].axvline(ests[:, i].mean(), color="#27ae60", lw=2, ls="--", label="mean")
        ax[i].set_title(names[i]); ax[i].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig01_smm_estimates.png"), dpi=130); plt.close()

    # 实验 2：识别强度——目标函数剖面（固定其它参数，扫一个参数）
    rng = np.random.default_rng(SEED + 42)
    data = simulate(TRUE, *make_rng_stream(rng, 5000))
    w = diag_weights(data)
    m_obs = moments(data)
    z_f, b_f, jn_f = make_rng_stream(np.random.default_rng(SEED + 777), 40000)
    m_sim_true = moments(simulate(TRUE, z_f, b_f, jn_f))

    def obj_profile(theta):
        g = m_obs - moments(simulate(theta, z_f, b_f, jn_f))
        return float(g @ w @ g)

    grid_sigma = np.linspace(0.5, 1.8, 40)
    prof_sigma = [obj_profile((s, TRUE[1], TRUE[2])) for s in grid_sigma]
    grid_p = np.linspace(0.05, 0.4, 40)
    prof_p = [obj_profile((TRUE[0], p, TRUE[2])) for p in grid_p]
    grid_mu = np.linspace(1.0, 6.0, 40)
    prof_mu = [obj_profile((TRUE[0], TRUE[1], m)) for m in grid_mu]
    res["exp2_profile"] = {
        "sigma_min": float(np.array(prof_sigma).min()),
        "p_min": float(np.array(prof_p).min()),
        "mu_min": float(np.array(prof_mu).min()),
        "sigma_at_min": float(grid_sigma[np.argmin(prof_sigma)]),
        "p_at_min": float(grid_p[np.argmin(prof_p)]),
        "mu_at_min": float(grid_mu[np.argmin(prof_mu)]),
    }

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8))
    for a, grid, prof, truth, lab in [
        (ax[0], grid_sigma, prof_sigma, TRUE[0], "sigma"),
        (ax[1], grid_p, prof_p, TRUE[1], "jump prob p"),
        (ax[2], grid_mu, prof_mu, TRUE[2], "jump mean muJ"),
    ]:
        a.plot(grid, prof, color="#2c7fb8")
        a.axvline(truth, color="#c0392b", ls="--", label="truth")
        a.set_xlabel(lab); a.set_ylabel("SMM objective"); a.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig02_identification_profile.png"), dpi=130); plt.close()

    # 实验 3：只匹配部分矩 → 识别不足
    def smm_subset(data, idx, w_sub, z, b, jn):
        mo = moments(data)[idx]

        def obj(theta):
            if theta[0] <= 0 or theta[1] <= 0 or theta[1] >= 1:
                return 1e12
            g = mo - moments(simulate(theta, z, b, jn))[idx]
            return float(g @ w_sub @ g)

        r = minimize(obj, x0=np.array([1.2, 0.3, 2.0]),
                     bounds=[(0.2, 3.0), (0.01, 0.7), (0.2, 8.0)],
                     method="Nelder-Mead", options={"maxiter": 800, "xatol": 1e-8, "fatol": 1e-10})
        return r.x

    n_rep_sub = 60
    subsets = {"m2_only": [0], "m2_m3": [0, 1], "m2_m3_m4": [0, 1, 2]}
    subset_res = {}
    for lab, idx in subsets.items():
        ee = []
        for r in range(n_rep_sub):
            rr = np.random.default_rng(SEED + 5000 + r)
            data = simulate(TRUE, *make_rng_stream(rr, n_obs))
            Wfull = diag_weights(data)
            Wsub = Wfull[np.ix_(idx, idx)]
            ee.append(smm_subset(data, idx, Wsub, z_s, b_s, jn_s))
        ee = np.array(ee)
        subset_res[lab] = {"mean": ee.mean(axis=0).tolist(),
                            "sd": ee.std(axis=0, ddof=1).tolist()}
    res["exp3_moment_choice"] = subset_res

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    xpos = np.arange(3)
    for i, lab in enumerate(subsets):
        ax.errorbar(xpos + (i - 1) * 0.25, subset_res[lab]["mean"],
                    yerr=np.array(subset_res[lab]["sd"]) / np.sqrt(n_rep_sub),
                    fmt="o-", capsize=3, label=lab)
    for i, t in enumerate(TRUE):
        ax.axhline(t, color=["#7f8c8d", "#c0392b", "#27ae60"][i], ls=":", lw=1)
    ax.set_xticks(xpos); ax.set_xticklabels(names)
    ax.set_title("Matching fewer moments leaves parameters unidentified")
    ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig03_moment_choice.png"), dpi=130); plt.close()

    # 实验 4：模拟矩长度 M 的影响
    m_list = [200, 1000, 5000, 20000]
    mscan = {}
    for m in m_list:
        zz, bb, jj = make_rng_stream(np.random.default_rng(SEED + 777), m)
        ee = []
        for r in range(50):
            rr = np.random.default_rng(SEED + 9000 + r)
            data = simulate(TRUE, *make_rng_stream(rr, n_obs))
            ee.append(smm_fit_fixed_stream(data, diag_weights(data), zz, bb, jj))
        ee = np.array(ee)
        mscan[str(m)] = {"sd": ee.std(axis=0, ddof=1).tolist(),
                          "bias": (ee.mean(axis=0) - np.array(TRUE)).tolist()}
    res["exp4_sim_length"] = mscan

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for i, lab in enumerate(names):
        ax.plot(m_list, [mscan[str(m)]["sd"][i] for m in m_list], "o-", label=lab)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("simulated moments length M")
    ax.set_ylabel("SD of SMM estimate")
    ax.set_title("More simulation reduces Monte Carlo noise in the moments")
    ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig04_sim_length.png"), dpi=130); plt.close()

    # 实验 5：权重矩阵——对角 vs 单位 vs 过度识别（加 5/6 阶矩）
    def moments_ext(r):
        rc = r - r.mean()
        return np.array([np.mean(rc ** 2), np.mean(rc ** 3), np.mean(rc ** 4),
                         np.mean(rc ** 5), np.mean(rc ** 6)])

    n_rep_w = 50
    wres = {}
    for lab, use_ext, weight in [("identity", False, "identity"),
                                  ("diag", False, "diag"),
                                  ("diag_ext5", True, "diag")]:
        ee = []
        for r in range(n_rep_w):
            rr = np.random.default_rng(SEED + 11000 + r)
            data = simulate(TRUE, *make_rng_stream(rr, n_obs))
            if use_ext:
                mo = moments_ext(data)
                rngb = np.random.default_rng(SEED + 999)
                bs = np.array([moments_ext(data[rngb.integers(0, len(data), len(data))])
                               for _ in range(200)])
                sd = bs.std(axis=0, ddof=1)
                W = np.diag(1.0 / np.maximum(sd ** 2, 1e-12))
                def obj(theta):
                    if theta[0] <= 0 or theta[1] <= 0 or theta[1] >= 1:
                        return 1e12
                    g = mo - moments_ext(simulate(theta, z_s, b_s, jn_s))
                    return float(g @ W @ g)
            else:
                mo = moments(data)
                W = diag_weights(data) if weight == "diag" else np.eye(3)
                def obj(theta):
                    if theta[0] <= 0 or theta[1] <= 0 or theta[1] >= 1:
                        return 1e12
                    g = mo - moments(simulate(theta, z_s, b_s, jn_s))
                    return float(g @ W @ g)
            r0 = minimize(obj, x0=np.array([1.2, 0.3, 2.0]),
                          bounds=[(0.2, 3.0), (0.01, 0.7), (0.2, 8.0)],
                          method="Nelder-Mead", options={"maxiter": 800, "xatol": 1e-8, "fatol": 1e-10})
            ee.append(r0.x)
        ee = np.array(ee)
        wres[lab] = {"sd": ee.std(axis=0, ddof=1).tolist(),
                      "bias": (ee.mean(axis=0) - np.array(TRUE)).tolist()}
    res["exp5_weights"] = wres

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    labs = list(wres.keys())
    for i, lab in enumerate(labs):
        ax.plot(np.arange(3) + (i - 1) * 0.25, wres[lab]["sd"], "o-", label=lab)
    ax.set_xticks(np.arange(3)); ax.set_xticklabels(names)
    ax.set_ylabel("SD of estimate"); ax.set_title("Moment weighting and over-identification")
    ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig05_weights.png"), dpi=130); plt.close()

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(res, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
```


## 三、主实验：偏差很小，不等于三个参数一样可靠

120 次重复、每次观测样本 3000 点、模拟随机流 40000 点。结果不是「一个点估计」，而是一整条分布：

- σ 均值 1.0063，标准差 0.0234，RMSE 0.0242；
- p 均值 0.1970，标准差 0.0154，RMSE 0.0156；
- μJ 均值 3.0130，标准差 **0.1010**，RMSE 0.1014。

这说明在这组设定下，跳跃概率反而比跳跃幅度更容易估。原因不难理解：p 的变化直接缩放三阶矩，而 μJ 同时进三阶和四阶矩，且高阶矩本身抽样噪声大。把三者写成「估计误差约 1%—3%」会掩盖真实结构——前两个的 3% 和 μJ 的 3% 完全不是一回事。实务里若要用 μJ 做仓位或尾部风险的输入，必须把它单独的抽样分布带进决策，不能沿用 σ 的精度直觉。

## 四、识别长什么样：剖面与少给矩的代价

![目标函数剖面](/images/simulated-method-of-moments-indirect-inference/fig02_identification_profile.png)

固定另外两个参数、只扫一个参数时，三个剖面的最低点分别落在 σ=1.0333、p=0.2115、μJ=3.0513，都靠近真值。但剖面图只能说明「最低点大致对」，不能替代标准误：目标函数的曲率、矩的抽样噪声、模拟噪声三者共同决定估计精度。把一张光滑的剖面图当成识别充分的证据，是 SMM 文章里最常见的偷懒。

更有说服力的是把矩一个一个拿掉：

![匹配不同矩集合的估计均值与标准误](/images/simulated-method-of-moments-indirect-inference/fig03_moment_choice.png)

- 只匹配二阶矩：σ 估到 **1.2147**、p 估到 **0.3054**、μJ 估到 **2.0403**。三个参数都在动，可用的矩条件却只有一条，解自然不唯一——优化器停在哪个点取决于初值和权重，误差棒再小也没有意义。
- 匹配二阶和三阶：σ=0.7418、p=0.2850、μJ=2.9624。偏度进来后 μJ 基本回位，σ 反而偏得更远（−0.2582），说明这两个矩仍不足以把 σ 和跳跃幅度分开。
- 三个矩齐上：σ=1.0082、p=0.1956、μJ=3.0265，三个都回到真值附近。

这里最值得记住的不是「矩越多越好」，而是**标准差小不等于识别成立**。只给二阶矩时 σ 的标准差 0.0365，比三矩版本的 0.0199 还大；但 μJ 的标准差只有 0.0283，比三矩版本的 0.1172 小得多——它小，是因为被死死钉在了初值附近，不是因为数据把它认准了。识别诊断必须看估计值是否随矩集合发生实质变化，而不能只看误差棒。

## 五、模拟多长才够：先消偏差，再谈降方差

![模拟长度对估计标准差的影响](/images/simulated-method-of-moments-indirect-inference/fig04_sim_length.png)

SMM 用有限条模拟路径近似矩的期望，M 太短时匹配的是「带噪声的模拟矩」，偏差会直接漏进参数：

- M=200：σ 偏差 −0.0493，p 偏差 **+0.1096**，μJ 偏差 −0.0874；
- M=1000：μJ 偏差 **−0.2003**，是四档里最差的一档；
- M=5000：σ −0.0121、p −0.0072、μJ +0.0082，三档里最接近真值；
- M=20000：σ +0.0150、p −0.0071、μJ +0.0485，并没有继续单调变好。

标准差总体随 M 下降（σ 从 0.0390 降到 0.0223，p 从 0.0199 降到 0.0125），但 μJ 在 0.08—0.11 之间晃，没有拿到「模拟越长越准」的免费午餐。有限样本下，μJ 的误差主要来自观测矩的抽样噪声，加长模拟只能消掉模拟那一半。这个分工要分清：M 控制蒙特卡洛误差，观测样本量 n 控制统计误差，后者不是靠多跑模拟能解决的。

## 六、权重与过度识别：多给矩也可能更差

![权重矩阵与过度识别的比较](/images/simulated-method-of-moments-indirect-inference/fig05_weights.png)

三种权重方案用同一批观测数据和同一条模拟流配对比较：

- 单位矩阵：σ/p/μJ 的标准差 0.0370/0.0390/0.1454；
- 两步对角权重（用 200 次 Bootstrap 估矩方差的倒数）：0.0280/0.0166/0.1069，三个参数全部收窄；
- 对角权重 + 追加五、六阶矩：0.0358/0.0220/0.1233，反而比只用三个矩差。

原因在矩的噪声结构：五、六阶矩的样本方差大得多，Bootstrap 估出来的权重又带着抽样误差，把它们塞进目标函数等于给高噪声矩过多话语权。过度识别本身不产生信息，只有当新增矩是**可信且能提供新区分度**时才有用。写论文或策略报告时，「我们用了更多矩」不能当作方法优势，得拿出效率提升的实测对照。

## 七、用在策略研究上的边界

SMM 适合似然难写但模拟容易的场景：跳跃强度、机制切换阈值、execution 摩擦下的价格冲击参数。用它之前先问三个问题：矩条件能否在直觉上把每个参数单独拨动？观测矩的协方差估计是否稳定？模拟噪声是否已经小到不主导目标函数？这三问的任一问答不上来，多跑几万条路径也只是在精确定位一个错误答案。

方法上还有一个容易忽略的细节：主实验与全部对照共用同一条模拟随机流（种子偏移 777），并把优化初值固定为 (1.2, 0.3, 2.0)。否则在不同矩集合、不同权重之间比较时，差异里会混进模拟噪声与初值路径的影响，无法判断是不是矩条件本身造成的。先让噪声同源，再谈方法优劣——这条纪律和策略回测里做共同随机数对照是同一个道理。

另外，本文的模型和矩都是低维、平滑的玩具设定。真实收益的厚尾、时变波动和微观结构噪声会让高阶矩极其不稳，届时不该照搬这里的三矩方案，而应改用更稳健的矩（如分位数、尾部概率）并做完整的敏感性分析。诚实的边界比漂亮的点估计更值钱。
