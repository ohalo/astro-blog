#!/usr/bin/env python3
"""Beta regression for LGD: bounded mean, macro-dependent dispersion,
out-of-range OLS predictions, calibration and stress tail probabilities."""
import json
import os

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logit
from scipy.stats import beta as beta_dist, chi2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 20261217
N_TRAIN, N_TEST = 1800, 900
B_TRUE = np.array([-0.70, 0.90, -0.35])
C0_TRUE, C1_TRUE = 2.40, -0.55
P0_TRUE, P1_TRUE = 0.08, 0.03
N_TRANS = 200
IMG = "public/images/beta-regression-lgd-recovery"


def simulate(rng, n, start_q):
    m = np.zeros(n)
    state = 0.0
    for i in range(n):
        if i % 60 == 0:
            state = 0.6 * state + 0.55 * rng.normal()
        m[i] = state
    z = rng.normal(size=n)
    X = np.column_stack([np.ones(n), m, z])
    eta = X @ B_TRUE
    mu = expit(eta)
    phi = np.exp(C0_TRUE + C1_TRUE * m)
    interior = beta_dist.rvs(mu * phi, (1.0 - mu) * phi, random_state=rng)
    u = rng.random(n)
    y = interior.copy()
    y[u < P0_TRUE] = 0.0
    y[u > 1.0 - P1_TRUE] = 1.0
    return X, m, z, y, mu, phi


def transform(y):
    return (y * (N_TRANS - 1) + 0.5) / N_TRANS


def beta_nll(par, X, yt, m, varying):
    a = X @ par[:3]
    mu = np.clip(expit(a), 1e-7, 1 - 1e-7)
    logphi = par[3] + (par[4] * m if varying else 0.0)
    phi = np.exp(np.clip(logphi, -4.0, 8.0))
    ll = (gammaln(phi) - gammaln(mu * phi) - gammaln((1.0 - mu) * phi)
          + (mu * phi - 1.0) * np.log(yt)
          + ((1.0 - mu) * phi - 1.0) * np.log(1.0 - yt))
    return -float(np.mean(ll))


def fit_beta(X, yt, m, varying):
    start = np.array([0.0, 0.0, 0.0, 2.40] + ([-0.50] if varying else []))
    res = minimize(beta_nll, start, args=(X, yt, m, varying),
                   method="L-BFGS-B", options={"maxiter": 4000, "ftol": 1e-12})
    assert res.success or res.nit < 4000, res.message
    return res.x


def intercept_of(par, m, z):
    return expit(par[0] + par[1] * m + par[2] * z)


def raw_mean(mu_interior, p0, p1):
    return (1.0 - p0 - p1) * mu_interior + p1


def draw_hist(m, y, mu_fit, phi_fit):
    calm, stress = m < -0.5, m > 0.5
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    bins = np.linspace(0, 1, 41)
    ax.hist(y[calm], bins=bins, density=True, alpha=0.55, label="calm: M < -0.5")
    ax.hist(y[stress], bins=bins, density=True, alpha=0.55, label="stress: M > 0.5")
    grid = np.linspace(0.002, 0.998, 400)
    for sel, color, label in [(calm, "#4C78A8", "beta fit, calm"),
                              (stress, "#E45756", "beta fit, stress")]:
        mm = m[sel].mean()
        mu = expit(mu_fit[0] + mu_fit[1] * mm)
        phi = np.exp(mu_fit[3] + mu_fit[4] * mm)
        ax.plot(grid, beta_dist.pdf(grid, mu * phi, (1 - mu) * phi),
                color=color, lw=2, label=f"{label}, mu={mu:.3f}, phi={phi:.2f}")
    ax.set_xlabel("LGD")
    ax.set_ylabel("density")
    ax.set_title("LGD distribution: calm vs stressed macro state")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{IMG}/fig1_lgd_distribution.png", dpi=130)
    plt.close(fig)


def draw_mean_curve(m_grid, mu_true, mu_beta, mu_ols, p0, p1):
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(m_grid, raw_mean(mu_true, p0, p1), "-k", lw=2, label="true raw mean")
    ax.plot(m_grid, raw_mean(mu_beta, p0, p1), "--", color="#4C78A8", lw=2,
            label="beta regression")
    ax.plot(m_grid, mu_ols, ":", color="#E45756", lw=2, label="OLS (unbounded)")
    ax.axhline(1.0, color="gray", ls="-.", lw=1, label="valid LGD upper bound")
    ax.set_xlabel("macro state M")
    ax.set_ylabel("expected LGD")
    ax.set_title("OLS leaves the valid band at calm states; the bigger miss is tail shape")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(f"{IMG}/fig2_mean_vs_macro.png", dpi=130)
    plt.close(fig)


def draw_dispersion(m, y, mu_true, phi_true, par_c, par_v):
    edges = np.quantile(m, np.linspace(0, 1, 9))
    centers, empirical = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (m >= a) & (m <= b) & (y > 0) & (y < 1)
        if sel.sum() > 20:
            centers.append(m[sel].mean())
            empirical.append(np.var(y[sel]))
    centers = np.array(centers)
    empirical = np.array(empirical)
    grid = np.linspace(centers.min(), centers.max(), 100)
    mu_g = expit(B_TRUE[0] + B_TRUE[1] * grid)
    true_var = mu_g * (1 - mu_g) / (1 + np.exp(C0_TRUE + C1_TRUE * grid))
    mu_c = expit(par_c[0] + par_c[1] * grid)
    var_c = mu_c * (1 - mu_c) / (1 + np.exp(par_c[3]))
    mu_v = expit(par_v[0] + par_v[1] * grid)
    phi_v = np.exp(par_v[3] + par_v[4] * grid)
    var_v = mu_v * (1 - mu_v) / (1 + phi_v)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(centers, empirical, "o", color="#333333", label="binned empirical variance")
    ax.plot(grid, true_var, "-k", lw=2, label="true variance")
    ax.plot(grid, var_c, "--", color="#F58518", lw=2, label="constant-precision fit")
    ax.plot(grid, var_v, "-", color="#4C78A8", lw=2, label="macro-precision fit")
    ax.set_xlabel("macro state M")
    ax.set_ylabel("variance of interior LGD")
    ax.set_title("Dispersion widens when macro state deteriorates")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(f"{IMG}/fig3_dispersion_vs_macro.png", dpi=130)
    plt.close(fig)


def draw_calibration(pred_b, pred_o, y, p0, p1):
    def binmeans(pred):
        edges = np.quantile(pred, np.linspace(0, 1, 11))
        px, py = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            sel = (pred >= a) & (pred <= b)
            if sel.sum() > 5:
                px.append(pred[sel].mean())
                py.append(y[sel].mean())
        return np.array(px), np.array(py)
    xb, yb = binmeans(pred_b)
    xo, yo = binmeans(pred_o)
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    ax.plot([0, 1], [0, 1], color="gray", ls="--", lw=1)
    ax.plot(xb, yb, "-o", color="#4C78A8", label="beta regression")
    ax.plot(xo, yo, "-s", color="#E45756", label="OLS")
    ax.set_xlabel("mean predicted raw LGD by decile")
    ax.set_ylabel("realized mean LGD by decile")
    ax.set_title("Test-set calibration: beta fits boundaries, OLS drifts")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(f"{IMG}/fig4_calibration_decile.png", dpi=130)
    plt.close(fig)


def draw_tail(m_grid, p0, p1, par_v, par_o, y_sd):
    mu_true = expit(B_TRUE[0] + B_TRUE[1] * m_grid)
    phi_true = np.exp(C0_TRUE + C1_TRUE * m_grid)
    tail_true = (1 - p0 - p1) * beta_dist.sf(0.8, mu_true * phi_true,
                                             (1 - mu_true) * phi_true) + p1
    mu_v = expit(par_v[0] + par_v[1] * m_grid)
    phi_v = np.exp(np.clip(par_v[3] + par_v[4] * m_grid, -4, 8))
    tail_b = (1 - p0 - p1) * beta_dist.sf(0.8, mu_v * phi_v, (1 - mu_v) * phi_v) + p1
    pred_o = par_o[0] + par_o[1] * m_grid
    from scipy.stats import norm
    tail_o = norm.sf((0.8 - pred_o) / y_sd)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(m_grid, tail_true, "-k", lw=2, label="true P(LGD > 0.8)")
    ax.plot(m_grid, tail_b, "--", color="#4C78A8", lw=2, label="beta regression")
    ax.plot(m_grid, tail_o, ":", color="#E45756", lw=2, label="OLS + residual normal")
    ax.set_xlabel("macro state M")
    ax.set_ylabel("probability LGD > 0.8")
    ax.set_title("Stress tail: shape matters as much as the mean")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(f"{IMG}/fig5_stress_tail.png", dpi=130)
    plt.close(fig)


def main():
    os.makedirs(IMG, exist_ok=True)
    rng = np.random.default_rng(SEED)
    Xtr, mtr, ztr, ytr, mutr, phitr = simulate(rng, N_TRAIN, 0)
    Xte, mte, zte, yte, mute, phite = simulate(rng, N_TEST, N_TRAIN // 60)
    p0 = float(np.mean(ytr == 0.0))
    p1 = float(np.mean(ytr == 1.0))
    interior_tr = (ytr > 0) & (ytr < 1)
    yt = transform(ytr[interior_tr])
    par_c = fit_beta(Xtr[interior_tr], yt, mtr[interior_tr], False)
    par_v = fit_beta(Xtr[interior_tr], yt, mtr[interior_tr], True)
    ll_c = -beta_nll(par_c, Xtr[interior_tr], yt, mtr[interior_tr], False)
    ll_v = -beta_nll(par_v, Xtr[interior_tr], yt, mtr[interior_tr], True)
    lr = float(2.0 * len(yt) * (ll_v - ll_c))
    lr_p = float(chi2.sf(lr, 1))

    par_o = np.linalg.lstsq(Xtr, ytr, rcond=None)[0]
    mu_b_te = intercept_of(par_v, mte, zte)
    pred_b = raw_mean(mu_b_te, p0, p1)
    pred_o = Xte @ par_o
    oos_oob = int(np.sum((pred_o < 0) | (pred_o > 1)))
    rmse_b = float(np.sqrt(np.mean((pred_b - yte) ** 2)))
    rmse_o = float(np.sqrt(np.mean((pred_o - yte) ** 2)))
    resid_sd = float(np.std(ytr - Xtr @ par_o))

    def calib_err(pred):
        edges = np.quantile(pred, np.linspace(0, 1, 11))
        diffs = []
        for a, b in zip(edges[:-1], edges[1:]):
            sel = (pred >= a) & (pred <= b)
            if sel.sum() > 5:
                diffs.append(abs(pred[sel].mean() - yte[sel].mean()))
        return float(np.max(diffs))
    cal_b, cal_o = calib_err(pred_b), calib_err(pred_o)

    mg = np.linspace(-2.0, 2.0, 120)
    Xg = np.column_stack([np.ones_like(mg), mg, np.zeros_like(mg)])
    mu_true_g = expit(Xg @ B_TRUE)
    mu_beta_g = expit(Xg @ par_v[:3])
    mu_ols_g = Xg @ par_o

    draw_hist(mtr, ytr, par_v, None)
    draw_mean_curve(mg, mu_true_g, mu_beta_g, mu_ols_g, p0, p1)
    draw_dispersion(mtr, ytr, mutr, phitr, par_c, par_v)
    draw_calibration(pred_b, pred_o, yte, p0, p1)
    draw_tail(mg, p0, p1, par_v, par_o, resid_sd)

    stress_m = 2.0
    true_mu_s = expit(B_TRUE[0] + B_TRUE[1] * stress_m)
    fit_mu_s = expit(par_v[0] + par_v[1] * stress_m)
    true_tail_s = (1 - p0 - p1) * beta_dist.sf(
        0.8, true_mu_s * np.exp(C0_TRUE + C1_TRUE * stress_m),
        (1 - true_mu_s) * np.exp(C0_TRUE + C1_TRUE * stress_m)) + p1
    fit_tail_s = (1 - p0 - p1) * beta_dist.sf(
        0.8, fit_mu_s * np.exp(par_v[3] + par_v[4] * stress_m),
        (1 - fit_mu_s) * np.exp(par_v[3] + par_v[4] * stress_m)) + p1
    from scipy.stats import norm
    ols_tail_s = norm.sf((0.8 - (par_o[0] + par_o[1] * stress_m)) / resid_sd)

    out = {
        "n_train": N_TRAIN,
        "n_test": N_TEST,
        "p0_empirical": round(p0, 6),
        "p1_empirical": round(p1, 6),
        "beta_coef": [round(float(v), 6) for v in par_v],
        "beta_coef_true": [round(float(v), 6) for v in B_TRUE],
        "precision_slope_true": C1_TRUE,
        "precision_slope_fit": round(float(par_v[4]), 6),
        "constant_precision_fit": round(float(np.exp(par_c[3])), 6),
        "precision_stress_fit": round(float(np.exp(par_v[3] + par_v[4] * 2.0)), 6),
        "ll_constant": round(float(ll_c), 6),
        "ll_varying": round(float(ll_v), 6),
        "lr_stat": round(lr, 6),
        "lr_pvalue": lr_p,
        "ols_coef": [round(float(v), 6) for v in par_o],
        "ols_oob_predictions": oos_oob,
        "rmse_beta": round(rmse_b, 6),
        "rmse_ols": round(rmse_o, 6),
        "calib_max_err_beta": round(cal_b, 6),
        "calib_max_err_ols": round(cal_o, 6),
        "stress_macro": stress_m,
        "stress_true_mean": round(float(raw_mean(true_mu_s, p0, p1)), 6),
        "stress_beta_mean": round(float(raw_mean(fit_mu_s, p0, p1)), 6),
        "stress_ols_mean": round(float(par_o[0] + par_o[1] * stress_m), 6),
        "stress_true_tail": round(float(true_tail_s), 6),
        "stress_beta_tail": round(float(fit_tail_s), 6),
        "stress_ols_tail": round(float(ols_tail_s), 6),
    }
    with open(f"{IMG}/results.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
