# -*- coding: utf-8 -*-
"""Hawkes branching ratio 的临界现象、Ogata thinning 精确模拟与 MLE 有限样本偏差。

所有数字的唯一来源。运行会：1) 用 Ogata thinning 精确模拟指数核 Hawkes 事件流；
2) 展示稳态强度、簇规模随 eta 的临界行为；3) 对模拟数据做指数核 MLE，量化 eta 估计偏差；
4) 展示核误设（幂律真值被指数核拟合）如何污染 eta；5) 展示 thinning 接受率与效率。
5 张图画到 public/images/hawkes-branching-ratio-ogata/，统计写同目录 results.json。

理论锚点（指数核 h(t)=alpha*exp(-beta*t)，branching ratio eta=alpha/beta）：
  - 平稳条件 eta<1；稳态强度 E[lambda]=mu/(1-eta)
  - 单次冲击的期望后代总数 = eta/(1-eta)，含始祖的期望簇规模 = 1/(1-eta)
  - Ogata thinning：用逐段上界 lambda_bar 提案，接受概率 lambda(t)/lambda_bar
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "hawkes-branching-ratio-ogata"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261218
MU = 0.2          # 基线强度
BETA = 1.0        # 指数核衰减率
T_END = 400.0     # 单次模拟时长
N_REP = 40        # 重复次数（取均值降噪）


def simulate_ogata(mu, beta, eta, T, rng):
    """Ogata thinning 精确模拟指数核 Hawkes。返回事件时间数组。
    上界用每个事件后 lambda 的当前值（指数核单调衰减，故为段内上界）。"""
    alpha = eta * beta
    t = 0.0
    lam = mu                    # 当前强度（事件刚发生后）
    lam_bar = lam               # 当前段上界
    events = []
    while True:
        # 从指数(lam_bar)提案下一事件间隔
        w = rng.exponential(1.0 / lam_bar)
        t_cand = t + w
        if t_cand > T:
            break
        # 段内强度衰减到 t_cand（自上次事件以来）
        lam_cand = mu + (lam - mu) * np.exp(-beta * w)
        if rng.random() < lam_cand / lam_bar:
            # 接受：记录事件，强度跳升 alpha，更新上界
            events.append(t_cand)
            lam = lam_cand + alpha
            lam_bar = lam
            t = t_cand
        else:
            # 拒绝：推进时间，强度衰减，上界下调到当前强度
            t = t_cand
            lam = lam_cand
            lam_bar = lam
            # lam_bar 不能低于 mu
            lam_bar = max(lam_bar, mu)
    return np.array(events)


def exp1_intensity():
    """模拟稳态强度 vs 理论 mu/(1-eta)。"""
    out = {}
    for eta in (0.0, 0.3, 0.5, 0.7, 0.85):
        rng = np.random.default_rng(SEED + int(eta * 1000))
        rates = []
        for _ in range(N_REP):
            ev = simulate_ogata(MU, BETA, eta, T_END, rng)
            rates.append(len(ev) / T_END)
        rates = np.array(rates)
        theory = MU / (1.0 - eta)
        out[str(eta)] = dict(
            sim_mean=float(rates.mean()), sim_sd=float(rates.std(ddof=1)),
            theory=float(theory), rel_err=float((rates.mean() - theory) / theory),
        )
    return out


def exp2_cluster_explosion():
    """簇规模临界：模拟 progeny 分支过程，验证 E[簇规模]=1/(1-eta)，eta->1 爆炸。"""
    out = {}
    for eta in (0.3, 0.5, 0.7, 0.85, 0.92):
        rng = np.random.default_rng(SEED + 7000 + int(eta * 100))
        sizes = []
        for _ in range(4000):
            # Galton-Watson：每个个体后代数 ~ Poisson(eta)
            frontier = 1
            size = 0
            while frontier > 0:
                size += frontier
                frontier = rng.poisson(eta, size=frontier).sum()
                if size > 100000:
                    break
            sizes.append(size)
        sizes = np.array(sizes, dtype=float)
        theory = 1.0 / (1.0 - eta)
        out[str(eta)] = dict(
            sim_mean=float(sizes.mean()), theory=float(theory),
            p_ge_10=float((sizes >= 10).mean()),
            p_ge_100=float((sizes >= 100).mean()),
        )
    return out


def hawkes_loglike(params, ev, T, mu_fix=None):
    """指数核 Hawkes 条件对数似然的负值（用于最小化）。
    lam(t_i)=mu+sum_{j<i} alpha*exp(-beta*(t_i-t_j))；积分项 mu*T+sum alpha/beta*(1-exp(-beta*(T-t_i)))。
    params=(mu,alpha,beta)。"""
    if mu_fix is not None:
        mu = mu_fix
        alpha, beta = params
    else:
        mu, alpha, beta = params
    if mu <= 0 or alpha <= 0 or beta <= 0:
        return 1e12
    n = len(ev)
    if n == 0:
        return mu * T
    # 递推（正确）：lam_i = mu + (lam_{i-1}-mu)exp(-beta*dt)+alpha*S
    # 其中初始 lam(t_0)=mu（无历史事件），之后每时刻先衰减再加跳
    # 用 O(n^2) 直接累加避免递推始祖歧义
    # O(n) 正确递推：lam(t_0)=mu；lam(t_i)=mu+(lam(t_{i-1})-mu+alpha)*exp(-beta*dt) (i>=1)
    dt = np.diff(ev)
    lam = np.empty(n)
    lam[0] = mu
    for i in range(1, n):
        lam[i] = mu + (lam[i - 1] - mu + alpha) * np.exp(-beta * dt[i - 1])
    ll = np.log(np.maximum(lam, 1e-12)).sum()
    integral = mu * T + np.sum(alpha / beta * (1.0 - np.exp(-beta * (T - ev))))
    return -(ll - integral)


def fit_mle(ev, T, rng=None):
    from scipy.optimize import minimize
    best = None
    for mu0 in (0.1, 0.25):
        for eta0 in (0.3, 0.6, 0.85):
            x0 = np.array([mu0, eta0 * BETA, BETA])
            r = minimize(hawkes_loglike, x0, args=(ev, T), method="Nelder-Mead",
                         options=dict(maxiter=1500, xatol=1e-6, fatol=1e-6))
            if best is None or r.fun < best.fun:
                best = r
    mu_h, alpha_h, beta_h = best.x
    eta_h = alpha_h / beta_h
    return mu_h, alpha_h, beta_h, eta_h


def exp3_mle_bias():
    """MLE 估计 eta 的有限样本偏差：T 增大，偏差与方差下降。真 eta=0.6。"""
    eta_true = 0.6
    out = {}
    for T in (100.0, 300.0, 1000.0, 3000.0):
        rng = np.random.default_rng(SEED + 11000 + int(T))
        etahs = []
        reps = 12 if T <= 300 else 8
        for _ in range(reps):
            ev = simulate_ogata(MU, BETA, eta_true, T, rng)
            _mu, _a, _b, eh = fit_mle(ev, T, rng)
            etahs.append(eh)
        etahs = np.array(etahs)
        out[str(T)] = dict(
            eta_true=eta_true, mean=float(np.mean(etahs)),
            bias=float(np.mean(etahs) - eta_true),
            sd=float(np.std(etahs, ddof=1)) if len(etahs) > 1 else 0.0,
            n_events_avg=float(len(ev)), reps=reps,
        )
    return out


def simulate_power_kernel(mu, eta, T, rng, power=1.5, scale=1.0):
    """真值设为幂律衰减核 h(t)=c/(1+t)^power（非指数），用于核误设实验。
    用 Ogata thinning 的通用上界版本：上界取事件后强度，衰减用解析尾积分。"""
    # 归一化使分支比=eta：int_0^inf c/(1+t)^p dt = c/(p-1) = eta => c=eta*(p-1)
    c = eta * (power - 1.0)
    t = 0.0
    events = []
    lam = mu
    lam_bar = mu
    # 记忆所有历史事件用于精确强度（幂律无简单递推，直接求和）
    while True:
        w = rng.exponential(1.0 / lam_bar)
        t_cand = t + w
        if t_cand > T:
            break
        # 从上次事件 t 到 t_cand 的衰减：历史各事件贡献
        if events:
            dt_since = t_cand - np.asarray(events)
            hist = c * np.sum(1.0 / (scale + dt_since) ** power)
        else:
            hist = 0.0
        lam_cand = mu + hist
        if rng.random() < lam_cand / lam_bar:
            events.append(t_cand)
            lam = lam_cand + c   # 新事件瞬时贡献 c/(1+0)^p = c
            lam_bar = lam
            t = t_cand
        else:
            t = t_cand
            lam = lam_cand
            lam_bar = max(lam, mu)
    return np.array(events)


def exp4_kernel_misspec():
    """核误设：真值幂律核（eta 由积分定义），用指数核 MLE 拟合，eta 被系统性错估。"""
    out = {}
    eta_true = 0.5
    for power in (1.5, 2.0, 3.0):
        rng = np.random.default_rng(SEED + 13000 + int(power * 10))
        eh_list, n_list = [], []
        for _ in range(8):
            ev = simulate_power_kernel(MU, eta_true, 1500.0, rng, power=power)
            _mu, _a, _b, eh = fit_mle(ev, 1500.0, rng)
            eh_list.append(eh); n_list.append(len(ev))
        eh_list = np.array(eh_list)
        out[str(power)] = dict(
            eta_true=eta_true, eta_hat_mean=float(eh_list.mean()),
            eta_hat_sd=float(eh_list.std(ddof=1)),
            bias=float(eh_list.mean() - eta_true),
            n_events=float(np.mean(n_list)),
        )
    return out


def exp5_thinning_efficiency():
    """Ogata thinning 接受率与效率：eta 越大，上界越松，接受率越低。"""
    out = {}
    for eta in (0.0, 0.3, 0.5, 0.7, 0.85, 0.92):
        rng = np.random.default_rng(SEED + 15000 + int(eta * 100))
        acc = prop = 0
        T_local = 200.0
        # 复用模拟逻辑但统计提案/接受
        alpha = eta * BETA
        t = 0.0; lam = MU; lam_bar = MU
        while True:
            w = rng.exponential(1.0 / lam_bar)
            t_cand = t + w
            if t_cand > T_local:
                break
            prop += 1
            lam_cand = MU + (lam - MU) * np.exp(-BETA * w)
            if rng.random() < lam_cand / lam_bar:
                acc += 1
                lam = lam_cand + alpha; lam_bar = lam; t = t_cand
            else:
                t = t_cand; lam = lam_cand; lam_bar = max(lam, MU)
        out[str(eta)] = dict(
            proposals=prop, accepted=acc,
            accept_rate=float(acc / prop) if prop else 0.0,
            theory_intensity=float(MU / (1.0 - eta)),
        )
    return out


def main():
    res = dict(
        config=dict(SEED=SEED, MU=MU, BETA=BETA, T_END=T_END, N_REP=N_REP),
        intensity=exp1_intensity(),
        cluster_explosion=exp2_cluster_explosion(),
        mle_bias=exp3_mle_bias(),
        kernel_misspec=exp4_kernel_misspec(),
        thinning_efficiency=exp5_thinning_efficiency(),
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    it = res["intensity"]
    etas = [0.0, 0.3, 0.5, 0.7, 0.85]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(etas, [it[str(e)]["sim_mean"] for e in etas], "o-", color="#2f6fb0", label="Ogata 模拟")
    ax.plot(etas, [it[str(e)]["theory"] for e in etas], "s--", color="black", label="理论 μ/(1-η)")
    ax.set_xlabel("branching ratio η"); ax.set_ylabel("稳态事件强度")
    ax.set_title("自激把基线强度放大 1/(1-η) 倍"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_intensity.png"), dpi=140); plt.close(fig)

    ce = res["cluster_explosion"]
    es = [0.3, 0.5, 0.7, 0.85, 0.92]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0))
    ax = axes[0]
    ax.plot(es, [ce[str(e)]["sim_mean"] for e in es], "o-", color="#b04a4a", label="模拟簇规模")
    ax.plot(es, [ce[str(e)]["theory"] for e in es], "s--", color="black", label="理论 1/(1-η)")
    ax.set_xlabel("η"); ax.set_ylabel("E[簇规模]"); ax.set_title("η→1 簇规模爆炸"); ax.legend()
    ax = axes[1]
    ax.plot(es, [ce[str(e)]["p_ge_10"] for e in es], "o-", color="#2f8f5b", label="P(≥10)")
    ax.plot(es, [ce[str(e)]["p_ge_100"] for e in es], "s--", color="#b0702f", label="P(≥100)")
    ax.set_xlabel("η"); ax.set_ylabel("概率"); ax.set_title("大簇概率急升"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_cluster.png"), dpi=140); plt.close(fig)

    mb = res["mle_bias"]
    Ts = [100.0, 300.0, 1000.0, 3000.0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0))
    ax = axes[0]
    ax.plot(Ts, [mb[str(t)]["mean"] for t in Ts], "o-", color="#2f6fb0", label="η 估计均值")
    ax.axhline(0.6, ls="--", color="black", label="真值 0.6")
    ax.set_xlabel("样本时长 T"); ax.set_ylabel("η 估计"); ax.set_title("样本越长越接近真值"); ax.legend()
    ax = axes[1]
    ax.plot(Ts, [mb[str(t)]["bias"] for t in Ts], "o-", color="#b04a4a", label="偏差")
    ax.plot(Ts, [mb[str(t)]["sd"] for t in Ts], "s--", color="#888888", label="标准差")
    ax.axhline(0, ls=":", color="black")
    ax.set_xlabel("样本时长 T"); ax.set_ylabel("偏差 / 标准差"); ax.set_title("有限样本偏差随 T 收敛"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_mle_bias.png"), dpi=140); plt.close(fig)

    km = res["kernel_misspec"]
    powers = [1.5, 2.0, 3.0]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(powers, [km[str(p)]["eta_hat_mean"] for p in powers], "o-", color="#b04a4a", label="指数核误设 η̂")
    ax.axhline(0.5, ls="--", color="black", label="真 η=0.5")
    ax.set_xlabel("真实幂律核指数 p"); ax.set_ylabel("指数核 MLE 的 η̂")
    ax.set_title("核误设系统性错估 branching ratio"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_misspec.png"), dpi=140); plt.close(fig)

    te = res["thinning_efficiency"]
    es2 = [0.0, 0.3, 0.5, 0.7, 0.85, 0.92]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(es2, [te[str(e)]["accept_rate"] for e in es2], "o-", color="#2f8f5b")
    ax.set_xlabel("η"); ax.set_ylabel("提案接受率")
    ax.set_title("段内上界随 η 收紧，接受率不降反升")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_efficiency.png"), dpi=140); plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
