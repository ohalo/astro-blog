# -*- coding: utf-8 -*-
"""Zig-Zag piecewise-deterministic Markov sampler for Bayesian calibration.

Event-driven exact Zig-Zag on a Gaussian posterior from a synthetic linear
regression. Regenerates five figures and results.json under
public/images/zigzag-sampler-bayesian/. Only numpy + matplotlib.
All numbers are deterministic given the fixed seeds.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "zigzag-sampler-bayesian")
os.makedirs(_OUT, exist_ok=True)

SEED = 20261217


def make_posterior(d, rho, seed=7):
    """Gaussian posterior N(m, V); precision Lam = inv(V), grad U = Lam(x-m).

    V built from an AR(1) correlation with marginal sd ~ 0.6 so gradient
    magnitudes sit near O(1). m chosen with a mild pattern.
    """
    idx = np.arange(d)
    corr = rho ** np.abs(idx[:, None] - idx[None, :])
    sd = 0.55 + 0.12 * np.sin(idx + 1.0)
    V = corr * np.outer(sd, sd)
    Lam = np.linalg.inv(V)
    m = 0.5 * np.sin(0.7 * idx)
    return Lam, m, V


def zigzag(Lam, m, gamma, n_events, seed, thin=5, x0=None):
    """Exact event-driven Zig-Zag. Returns (thinned states, diverged flag).

    With gamma=0 the process can be non-ergodic: if every coordinate satisfies
    theta_i * grad_i <= 0 the total switch rate is zero and the path escapes
    forever in a straight line. We detect that (total rate <= 1e-12) and flag it.
    """
    rng = np.random.default_rng(seed)
    d = len(m)
    x = np.zeros(d) if x0 is None else np.array(x0, float)
    theta = rng.choice([-1.0, 1.0], size=d)
    kept = []
    for it in range(n_events):
        g = Lam @ (x - m)                      # grad U
        rate = np.maximum(0.0, theta * g) + gamma
        total = rate.sum()
        if total <= 1e-12:
            return np.array(kept), True
        tau = rng.exponential(1.0 / total)
        x = x + theta * tau
        # choose coordinate to switch
        u = rng.random() * total
        cum = np.cumsum(rate)
        k = int(np.searchsorted(cum, u, side="right"))
        if k >= d:
            k = d - 1
        theta[k] *= -1.0
        if it % thin == 0:
            kept.append(x.copy())
    return np.array(kept), False


def mala(Lam, m, step, n_steps, seed, thin=5, x0=None):
    """Metropolis-adjusted Langevin with the same gradient oracle."""
    rng = np.random.default_rng(seed)
    d = len(m)
    x = np.zeros(d) if x0 is None else np.array(x0, float)
    kept = []
    accepted = 0
    for it in range(n_steps):
        g = Lam @ (x - m)
        prop = x - 0.5 * step * g + np.sqrt(step) * rng.standard_normal(d)
        gp = Lam @ (prop - m)
        def logp(z, gz):
            return -0.5 * float(z @ (Lam @ z)) + 0.0  # const dropped; use exact below
        # exact log pi up to const: -0.5 (z-m)'Lam(z-m)
        lx = -0.5 * float((x - m) @ Lam @ (x - m))
        lp = -0.5 * float((prop - m) @ Lam @ (prop - m))
        # proposal log q(x->prop)
        d1 = prop - x + 0.5 * step * g
        d2 = x - prop + 0.5 * step * gp
        lq = -float(d1 @ d1) / (4 * step) + float(d2 @ d2) / (4 * step)
        if np.log(rng.random()) < (lp - lx) + lq:
            x = prop
            accepted += 1
        if it % thin == 0:
            kept.append(x.copy())
    return np.array(kept), accepted / n_steps


def ess(chain):
    n = len(chain)
    x = np.asarray(chain, float)
    x = x - x.mean()
    if np.allclose(x, 0):
        return float(n)
    nfft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(x, nfft)
    acov = np.fft.irfft(f * np.conj(f), nfft)[:n]
    rho = acov / acov[0]
    s = 0.0
    for k in range(1, n - 1):
        if rho[k] <= 0:
            break
        s += rho[k]
    tau = max(1.0, 1.0 + 2.0 * s)
    return float(n / tau)


def ess_multi(chains):
    return float(min(ess(chains[:, j]) for j in range(chains.shape[1])))


def main():
    # ---- experiment 1: posterior recovery on d=6 regression posterior ----
    d = 6
    Lam, m, V = make_posterior(d, rho=0.6, seed=7)
    sd_true = np.sqrt(np.diag(V))
    zz, zz_div = zigzag(Lam, m, gamma=2.0, n_events=60000, seed=SEED, thin=6)
    zz_mean = zz.mean(axis=0)
    zz_sd = zz.std(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    # 2D trajectory over first two coords with posterior contour
    short, _ = zigzag(Lam, m, gamma=2.0, n_events=1400, seed=SEED + 1, thin=1)
    ax.plot(short[:, 0], short[:, 1], lw=0.6, color="#2878B5", alpha=0.8)
    ax.plot(short[0, 0], short[0, 1], "go", ms=7, label="start")
    gx = np.linspace(-1.6, 1.6, 90)
    gy = np.linspace(-1.6, 1.6, 90)
    GX, GY = np.meshgrid(gx, gy)
    sub = np.linalg.inv(V[:2, :2])
    ms = m[:2]
    Zd = (sub[0, 0] * (GX - ms[0]) ** 2
          + 2 * sub[0, 1] * (GX - ms[0]) * (GY - ms[1])
          + sub[1, 1] * (GY - ms[1]) ** 2)
    ax.contour(GX, GY, np.exp(-0.5 * Zd), levels=5, cmap="Greys", alpha=0.7)
    ax.set_xlabel("beta_1"); ax.set_ylabel("beta_2")
    ax.set_title("Zig-Zag path (bounces) on posterior contours")
    ax.legend(loc="upper right")
    ax = axes[1]
    xs = np.arange(d)
    ax.errorbar(xs - 0.12, zz_mean, yerr=zz_sd, fmt="o", ms=5,
                capsize=3, color="#2878B5", label="Zig-Zag mean +/- sd")
    ax.errorbar(xs + 0.12, m, yerr=sd_true, fmt="s", ms=5,
                capsize=3, color="#D95319", label="analytic posterior")
    ax.axhline(0, color="grey", lw=0.6, ls=":")
    ax.set_xlabel("parameter index"); ax.set_ylabel("value")
    ax.set_title("Marginal recovery vs analytic posterior")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_path_and_recovery.png"), dpi=140)
    plt.close(fig)

    max_mean_err = float(np.max(np.abs(zz_mean - m)))
    max_sd_err = float(np.max(np.abs(zz_sd - sd_true)))
    ess_zz = ess_multi(zz)

    # ---- experiment 2: refreshment rate (gamma=0 can be non-ergodic) ----
    gammas = [0.0, 0.2, 1.0, 3.0, 10.0, 40.0]
    ess_g = []
    div_g = []
    for ga in gammas:
        ch, dv = zigzag(Lam, m, gamma=ga, n_events=40000, seed=SEED + 2, thin=5)
        div_g.append(bool(dv))
        ess_g.append(ess_multi(ch) if len(ch) > 20 else 0.0)
    pos = [i for i in range(len(gammas)) if not div_g[i]]
    best_g = gammas[pos[int(np.argmax([ess_g[i] for i in pos]))]]

    fig, ax = plt.subplots(figsize=(7.2, 4))
    ax.plot([max(g, 1e-2) for g in gammas], ess_g, "o-", color="#2878B5")
    if div_g[0]:
        ax.plot(max(gammas[0], 1e-2), ess_g[0], "rx", ms=11, mew=2.5,
                label="gamma=0: non-ergodic (escaped)")
    ax.axvline(best_g, color="#D95319", ls="--", lw=1,
               label="best gamma = %g" % best_g)
    ax.set_xlabel("refreshment rate gamma"); ax.set_ylabel("ESS (min coord)")
    ax.set_title("Refreshment restores ergodicity; too much lowers ESS")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_refreshment.png"), dpi=140)
    plt.close(fig)

    # ---- experiment 3: dimension degradation under correlation ----
    dims = [2, 4, 8, 16, 32]
    iact_dim = []
    for dd in dims:
        Ld, md, Vd = make_posterior(dd, rho=0.8, seed=7)
        ch, _ = zigzag(Ld, md, gamma=2.0, n_events=30000, seed=SEED + 3, thin=6)
        e = ess_multi(ch)
        iact_dim.append(float(len(ch) / e))
    fig, ax = plt.subplots(figsize=(7.2, 4))
    ax.plot(dims, iact_dim, "o-", color="#2878B5")
    ax.set_xlabel("dimension d (rho=0.8)")
    ax.set_ylabel("integrated autocorrelation time")
    ax.set_title("High-dim correlated posterior slows mixing")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_dimension.png"), dpi=140)
    plt.close(fig)

    # ---- experiment 4: Zig-Zag vs MALA per gradient evaluation ----
    steps = [0.02, 0.05, 0.12, 0.25, 0.5]
    ess_m = []
    n_steps = 30000
    for st in steps:
        ch, acc = mala(Lam, m, step=st, n_steps=n_steps, seed=SEED + 4, thin=6)
        ess_m.append(ess_multi(ch))
    ch_zz, _ = zigzag(Lam, m, gamma=2.0, n_events=n_steps, seed=SEED + 4, thin=6)
    ess_zz_fair = ess_multi(ch_zz)
    best_m = float(np.nanmax(ess_m))
    fig, ax = plt.subplots(figsize=(7.2, 4))
    ax.plot(steps, ess_m, "s-", color="#D95319", label="MALA (tuned step)")
    ax.axhline(ess_zz_fair, color="#2878B5", ls="--", lw=1.6,
               label="Zig-Zag = %.0f" % ess_zz_fair)
    ax.set_xlabel("MALA step size"); ax.set_ylabel("ESS per gradient oracle")
    ax.set_title("Same gradient budget, no step-size tuning for Zig-Zag")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_vs_mala.png"), dpi=140)
    plt.close(fig)

    # ---- experiment 5: thinning / autocorrelation decay ----
    ch_full, _ = zigzag(Lam, m, gamma=2.0, n_events=60000, seed=SEED + 5, thin=1)
    x0c = ch_full[:, 0] - ch_full[:, 0].mean()
    nfft = 1 << (2 * len(x0c) - 1).bit_length()
    f = np.fft.rfft(x0c, nfft)
    ac = np.fft.irfft(f * np.conj(f), nfft)[:200]
    ac = ac / ac[0]
    lags = np.arange(200)
    iact_lag = 1 + 2 * np.cumsum(ac[1:])
    fig, ax = plt.subplots(figsize=(7.2, 4))
    ax.plot(lags[1:], ac[1:], color="#2878B5", label="autocorrelation")
    ax.plot(lags[1:], np.maximum(iact_lag, 0) / 20, color="#D95319", ls="--",
            label="running IACT / 20")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xlabel("event lag"); ax.set_ylabel("rho (left), IACT/20 (right)")
    ax.set_title("Autocorrelation decays with event lag")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_autocorr.png"), dpi=140)
    plt.close(fig)

    results = {
        "posterior": {
            "d": d,
            "max_mean_abs_err": max_mean_err,
            "max_sd_abs_err": max_sd_err,
            "ess_zz": ess_zz,
            "events": 60000,
        },
        "refreshment": {
            "gammas": gammas,
            "ess_by_gamma": ess_g,
            "diverged_by_gamma": div_g,
            "best_gamma": best_g,
        },
        "dimension": {
            "dims": dims,
            "iact_by_dim": iact_dim,
        },
        "vs_mala": {
            "steps": steps,
            "ess_mala_by_step": ess_m,
            "best_mala": best_m,
            "ess_zz_same_budget": ess_zz_fair,
        },
        "autocorr": {
            "acf_lag5": float(ac[5]),
            "acf_lag20": float(ac[20]),
        },
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
