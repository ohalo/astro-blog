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
