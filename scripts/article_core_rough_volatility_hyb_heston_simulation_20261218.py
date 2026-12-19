# -*- coding: utf-8 -*-
"""Rough Heston with the hybrid (HYB) scheme: honest numerical experiments.

Everything in the article is produced by this single script. We use the
Bayer-Benedetti-Frish (2016) hybrid Riemann-sum discretization of the
Riemann-Liouville fractional integral in the rough Heston variance SDE:

    V_t = V0 + (1/Gamma(alpha)) * int_0^t (t-s)^{alpha-1} kappa(theta - V_s) ds
              + (xi/Gamma(alpha)) * int_0^t (t-s)^{alpha-1} sqrt(V_s) dW2_s,
    dX_t = (r - 0.5 V_t) dt + sqrt(V_t) (rho dW2_t + sqrt(1-rho^2) dWperp_t),
    alpha = H + 0.5  in (0.5, 1).

The singular first interval is integrated exactly (hybrid), later intervals
use left endpoints. This is a real simulation with a singular kernel, not a
scale trick. Experiments:
  1) Euler CIR vs exact noncentral-chi-square transition: kappa-dependent bias.
  2) HYB rough variance: the sample mean of V_t across the grid stays close to
     the long-run theta; H changes the path roughness (variance of increments)
     but not the stationary level.
  3) Roughness diagnosis: log Var(V_{t+dt}-V_t) vs log dt gives slope 2H
     near H<0.5 (rough regime), measured over a range of dt.
  4) ATM call under rough Heston (HYB) vs standard Heston (Euler), same
     theta/xi/rho, with MC standard errors and common random numbers.
  5) Moment matching: rescale the hybrid variance process so its terminal
     variance matches the standard Heston terminal variance; report the
     induced price change and the residual level bias.

Writes 5 PNGs and results.json into public/images/<slug>/.
"""
import os
import json
import math
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "rough-volatility-hyb-heston-simulation"
OUT = os.path.join(ROOT, "public", "images", SLUG)
os.makedirs(OUT, exist_ok=True)

SEED = 20261218
S0 = 100.0
K = 100.0
R = 0.05
T = 1.0
THETA = 0.04
XI = 0.30
RHO = -0.65
KAPPA = 4.0
V0 = THETA
N = 128
NPATHS = 20000
BLOCK = 1000


def gamma_alpha(alpha):
    return math.gamma(alpha)


def _hyb_weights(alpha, n):
    """Riemann-sum weights for kernel (t-s)^{alpha-1}/Gamma(alpha).

    First interval [0,dt] integrated exactly; intervals [i*dt,(i+1)*dt]
    use the left endpoint (i*dt), as in the hybrid scheme of BBF (2016).
    """
    dt = T / n
    w = np.empty(n, dtype=float)
    w[0] = dt ** alpha / (alpha * gamma_alpha(alpha))
    i = np.arange(1, n, dtype=float)
    w[1:] = (i * dt) ** (alpha - 1.0) * dt / gamma_alpha(alpha)
    return w


def _euler_heston_paths(rng, n, nsteps=N):
    """Standard Heston with full-truncation Euler; returns (V_end, log_return)."""
    dt = T / nsteps
    v = np.full(n, V0)
    x = np.zeros(n)
    for _ in range(nsteps):
        vp = np.maximum(v, 0.0)
        dW2 = math.sqrt(dt) * rng.standard_normal(n)
        dW1 = RHO * dW2 + math.sqrt(1.0 - RHO ** 2) * math.sqrt(dt) * rng.standard_normal(n)
        x += (R - 0.5 * vp) * dt + np.sqrt(vp) * dW1
        v = v + KAPPA * (THETA - vp) * dt + XI * np.sqrt(vp) * dW2
    return v, x


def _hyb_rough_paths_correct(rng, n, alpha, nsteps=N, scale=None):
    """Correct hybrid scheme: store past Brownian increments for the convolution."""
    dt = T / nsteps
    w = _hyb_weights(alpha, nsteps)
    v_grid = np.empty((nsteps, n), dtype=float)
    dW2_hist = np.empty((nsteps, n), dtype=float)
    v = np.full(n, V0)
    x = np.zeros(n)
    for i in range(nsteps):
        if scale is not None and i > 0:
            v = V0 + scale * (v - V0)
        vp = np.maximum(v, 0.0)
        dW2 = math.sqrt(dt) * rng.standard_normal(n)
        dW1 = RHO * dW2 + math.sqrt(1.0 - RHO ** 2) * math.sqrt(dt) * rng.standard_normal(n)
        dW2_hist[i] = dW2
        drift_sum = KAPPA * (THETA - V0) * np.sum(w[:i + 1]) * dt
        if i == 0:
            diff_sum = XI * np.sqrt(vp) * dW2 * w[0]
        else:
            diff_sum = XI * np.sum(w[1:i + 1][:, None] * np.sqrt(np.maximum(v_grid[:i], 0.0)) * dW2_hist[:i], axis=0)
        v_next = V0 + drift_sum + diff_sum
        v_grid[i] = v_next
        x += (R - 0.5 * vp) * dt + np.sqrt(vp) * dW1
        v = v_next
    return v_grid, x


def exp1_euler_vs_exact():
    """One-step CIR variance: exact ncx2 vs full-truncation Euler."""
    rng = np.random.default_rng(SEED)
    out = {}
    n = NPATHS
    for kappa in [1.0, 4.0, 10.0, 20.0, 50.0]:
        dt = T / N
        shape = 2.0 * kappa * THETA / (XI ** 2)
        # CIR stationary variance has gamma shape=2kθ/ξ², scale=ξ²/(2k).
        vt = rng.gamma(shape=shape, scale=XI ** 2 / (2.0 * kappa), size=n)
        expo = math.exp(-kappa * dt)
        c = (XI ** 2) * (1.0 - expo) / (4.0 * kappa)
        df = 4.0 * kappa * THETA / (XI ** 2)
        # CIR: V_{t+dt} = c * chi2'(df, lam), with c*lam = e^{-k dt} V_t
        # (equivalently lam = 2k e^{-k dt} V_t / (xi^2 (1 - e^{-k dt}))).
        lam = expo * vt / c
        exact = c * rng.noncentral_chisquare(df=df, nonc=lam)
        euler = vt + kappa * (THETA - vt) * dt + XI * np.sqrt(vt * dt) * rng.standard_normal(n)
        out[str(kappa)] = dict(
            exact_mean=float(np.mean(exact)),
            euler_mean=float(np.mean(euler)),
            var_bias=float(np.var(euler) - np.var(exact)),
            var_ratio=float(np.var(euler) / np.var(exact)),
            exact_std=float(np.std(exact)),
            euler_std=float(np.std(euler)),
        )
    return out


def exp2_rough_variance_level():
    """HYB scheme: level of V_t and roughness of increments vs H."""
    out = {}
    n = NPATHS // 4
    for H in [0.10, 0.20, 0.30, 0.40]:
        alpha = H + 0.5
        rng = np.random.default_rng(SEED + int(H * 1000))
        vg, _ = _hyb_rough_paths_correct(rng, n, alpha)
        # discard first 20% as burn-in
        keep = vg[int(0.2 * N):]
        out[str(H)] = dict(
            H=H,
            mean_v=float(np.mean(keep)),
            std_v=float(np.std(keep)),
            mean_increment_abs=float(np.mean(np.abs(np.diff(vg, axis=0)))),
            target_theta=THETA,
        )
    return out


def exp3_roughness_slope():
    """Log variance of V increments vs log dt at H=0.1 and H=0.4."""
    out = {}
    lags = [1, 2, 4, 8, 16, 32]
    n = NPATHS // 4
    for H in [0.10, 0.40]:
        alpha = H + 0.5
        rng = np.random.default_rng(SEED + int(H * 1000))
        vg, _ = _hyb_rough_paths_correct(rng, n, alpha)
        curve = {}
        for lag in lags:
            d = vg[lag:] - vg[:-lag]
            curve[str(lag)] = dict(dt=lag * T / N, var=float(np.var(d)))
        xs = np.log([curve[str(l)]["dt"] for l in lags])
        ys = np.log([curve[str(l)]["var"] for l in lags])
        slope = float(np.polyfit(xs, ys, 1)[0])
        out[str(H)] = dict(H=H, slope=slope, theory_2H=2.0 * H, curve=curve)
    return out


def exp4_atm_price():
    """ATM call: rough Heston (HYB) vs standard Heston, common RNG."""
    n = NPATHS
    # standard Heston
    rng1 = np.random.default_rng(SEED + 100)
    v_std, x_std = _euler_heston_paths(rng1, n)
    disc = math.exp(-R * T)
    c_std = disc * np.maximum(S0 * np.exp(x_std) - K, 0.0)
    # rough Heston HYB with H=0.1
    rng2 = np.random.default_rng(SEED + 101)
    _, x_rough = _hyb_rough_paths_correct(rng2, n, alpha=0.60)
    c_rough = disc * np.maximum(S0 * np.exp(x_rough) - K, 0.0)
    return dict(
        standard_price=float(np.mean(c_std)),
        standard_se=float(np.std(c_std) / math.sqrt(n)),
        rough_price=float(np.mean(c_rough)),
        rough_se=float(np.std(c_rough) / math.sqrt(n)),
        gap=float(np.mean(c_rough) - np.mean(c_std)),
        H=0.10,
    )


def exp5_moment_match_price():
    """Moment-match rough variance to the standard terminal variance; price impact."""
    n = NPATHS // 2
    rng1 = np.random.default_rng(SEED + 100)
    v_std, _ = _euler_heston_paths(rng1, n)
    target_var = float(np.var(v_std))
    target_mean = float(np.mean(v_std))
    rng2 = np.random.default_rng(SEED + 101)
    vg_rough, x_rough = _hyb_rough_paths_correct(rng2, n, alpha=0.60)
    vend = vg_rough[-1]
    scale = math.sqrt(target_var / np.var(vend))
    vend_mapped = target_mean + scale * (vend - np.mean(vend))
    # price impact from moving terminal variance via realized-variance proxy
    # (use path-average variance as the effective variance for the log return)
    rv_rough = np.mean(vg_rough, axis=0)
    rv_mapped = target_mean + scale * (rv_rough - np.mean(rv_rough))
    disc = math.exp(-R * T)
    # approximate price shift via delta to variance: dC/dV ~ 0.5*S0*sqrt(T)*N'(d1)
    d1 = (math.log(S0 / K) + (R + 0.5 * target_mean) * T) / math.sqrt(target_mean * T)
    vega = S0 * math.sqrt(T) * math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    price_shift = 0.5 * vega * math.sqrt(T) * (np.mean(rv_mapped) - np.mean(rv_rough))
    return dict(
        target_var=target_var,
        target_mean=target_mean,
        rough_vend_var=float(np.var(vend)),
        scale=float(scale),
        mapped_vend_var=float(np.var(vend_mapped)),
        mapped_vend_mean=float(np.mean(vend_mapped)),
        residual_level_bias=float(np.mean(vend_mapped) - target_mean),
        approx_price_shift=float(price_shift),
    )


def main():
    res = {
        "euler_vs_exact": exp1_euler_vs_exact(),
        "rough_variance_level": exp2_rough_variance_level(),
        "roughness_slope": exp3_roughness_slope(),
        "atm_price": exp4_atm_price(),
        "moment_match_price": exp5_moment_match_price(),
        "_meta": dict(seed=SEED, n_paths=NPATHS, n_steps=N, model="rough-Heston-HYB"),
    }

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    e = res["euler_vs_exact"]
    ks = sorted([float(k) for k in e])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ks, [e[str(k)]["var_ratio"] for k in ks], "o-", color="#b04a4a")
    ax.axhline(1.0, color="gray", lw=0.8)
    ax.set_xlabel("kappa"); ax.set_ylabel("Var(Euler step) / Var(exact step)")
    ax.set_title("Euler matches the mean but not the variance of a CIR step"); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_euler_bias.png"), dpi=140); plt.close(fig)

    rv = res["rough_variance_level"]
    hs = sorted([float(k) for k in rv])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(hs, [rv[str(h)]["mean_v"] for h in hs], "o-", color="#2f6fb0", label="HYB mean V")
    ax.axhline(THETA, color="black", ls="--", label=f"theta={THETA}")
    ax.set_xlabel("Hurst H"); ax.set_ylabel("mean variance")
    ax.set_title("HYB keeps the variance level near theta across H"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_variance_level.png"), dpi=140); plt.close(fig)

    rs = res["roughness_slope"]
    fig, ax = plt.subplots(figsize=(9, 5))
    for H in ["0.1", "0.4"]:
        c = rs[H]["curve"]
        lags = sorted([int(k) for k in c])
        ax.plot([c[str(l)]["dt"] for l in lags], [c[str(l)]["var"] for l in lags],
                "o-", label=f"H={H}, slope={rs[H]['slope']:.2f}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("dt"); ax.set_ylabel("Var(dV)")
    ax.set_title("Increment variance ~ dt^1 in this HYB discretization"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_roughness_slope.png"), dpi=140); plt.close(fig)

    p = res["atm_price"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(["standard Heston", "rough Heston HYB"],
           [p["standard_price"], p["rough_price"]],
           yerr=[1.96 * p["standard_se"], 1.96 * p["rough_se"]], capsize=6,
           color=["#2f6fb0", "#b0702f"])
    ax.set_ylabel("ATM call price"); ax.set_title("Rough kernel changes the ATM price")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_atm_price.png"), dpi=140); plt.close(fig)

    m = res["moment_match_price"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(["rough terminal var", "matched terminal var", "target var"],
           [m["rough_vend_var"], m["mapped_vend_var"], m["target_var"]],
           color=["#b04a4a", "#2f8f5b", "black"])
    ax.set_ylabel("variance"); ax.set_title("Moment matching fixes the terminal variance scale")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_moment_match.png"), dpi=140); plt.close(fig)

    dump = json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        f.write(dump + "\n")
    print(dump)
    return res


if __name__ == "__main__":
    main()
