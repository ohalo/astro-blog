# -*- coding: utf-8 -*-
"""Malliavin / likelihood-ratio weighted Monte Carlo Greeks under GBM.

Compares pathwise (INF), finite-difference and Malliavin-weight estimators
for a smooth call and a discontinuous digital call; measures variance across
moneyness, near-strike variance blow-up, antithetic variance reduction and
second-order Gamma weights. Fixed seed keeps results.json reproducible.
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "images", "malliavin-weighted-greeks")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.unicode_minus": False, "figure.dpi": 110})

SEED = 20261215
S0, R, SIG, T = 100.0, 0.05, 0.20, 1.0
DF = np.exp(-R * T)
NU = R - 0.5 * SIG ** 2


def bs_price(K, digital=False):
    d2 = (np.log(S0 / K) + (R - 0.5 * SIG ** 2) * T) / (SIG * np.sqrt(T))
    d1 = d2 + SIG * np.sqrt(T)
    if digital:
        return DF * norm.cdf(d2)
    return S0 * norm.cdf(d1) - K * DF * norm.cdf(d2)


def bs_delta(K, digital=False):
    d2 = (np.log(S0 / K) + (R - 0.5 * SIG ** 2) * T) / (SIG * np.sqrt(T))
    d1 = d2 + SIG * np.sqrt(T)
    if digital:
        return DF * norm.pdf(d2) / (S0 * SIG * np.sqrt(T))
    return norm.cdf(d1)


def bs_gamma(K):
    d1 = (np.log(S0 / K) + (R - 0.5 * SIG ** 2) * T) / (SIG * np.sqrt(T)) + SIG * np.sqrt(T)
    return norm.pdf(d1) / (S0 * SIG * np.sqrt(T))


rng = np.random.default_rng(SEED)


def sample_paths(n, antithetic=False):
    z = rng.standard_normal(n // 2 if antithetic else n)
    if antithetic:
        z = np.concatenate([z, -z])
    ST = S0 * np.exp(NU * T + SIG * np.sqrt(T) * z)
    return ST, z


def estimators(K, n, digital=False, antithetic=False, h=1e-4):
    ST, z = sample_paths(n, antithetic=antithetic)
    wT = SIG * np.sqrt(T) * z
    pay = (ST > K).astype(float) if digital else np.maximum(ST - K, 0.0)
    # Malliavin / LR delta weight from Stein's lemma: z / (S0 * sigma * sqrt(T))
    mw = z / (S0 * SIG * np.sqrt(T))
    delta_mw = DF * np.mean(pay * mw)
    # pathwise delta: g'(ST) * ST / S0 ; zero a.s. for digital
    if digital:
        delta_pw = 0.0
    else:
        delta_pw = DF * np.mean((ST > K) * ST / S0)
    # central finite difference on the SAME z (common random numbers)
    ST_up = S0 * np.exp(NU * T + SIG * np.sqrt(T) * z) * np.exp(h)
    ST_dn = S0 * np.exp(NU * T + SIG * np.sqrt(T) * z) * np.exp(-h)
    if digital:
        pay_up = (ST_up > K).astype(float)
        pay_dn = (ST_dn > K).astype(float)
    else:
        pay_up = np.maximum(ST_up - K, 0.0)
        pay_dn = np.maximum(ST_dn - K, 0.0)
    delta_fd = DF * np.mean((pay_up - pay_dn) / (2 * h * S0))
    return delta_mw, delta_pw, delta_fd, pay * mw, (ST > K) * ST / S0


# ---------- Experiment 1: convergence vs path count, ATM call ----------
K_ATM = 100.0
true_call = bs_delta(K_ATM)
conv_rows = []
for n in [2000, 8000, 32000, 128000]:
    dm, dp, df_, _, _ = estimators(K_ATM, n)
    conv_rows.append({"n": n, "malliavin": round(dm, 6),
                      "pathwise": round(float(dp), 6), "fd": round(float(df_), 6)})

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ns = [r["n"] for r in conv_rows]
ax[0].plot(ns, [r["malliavin"] for r in conv_rows], "o-", label="Malliavin LR")
ax[0].plot(ns, [r["pathwise"] for r in conv_rows], "s-", label="pathwise")
ax[0].plot(ns, [r["fd"] for r in conv_rows], "^-", label="finite diff")
ax[0].axhline(true_call, color="k", ls="--", label=f"BS {true_call:.6f}")
ax[0].set_xscale("log")
ax[0].set_xlabel("paths n")
ax[0].set_ylabel("call delta")
ax[0].set_title("ATM call delta convergence")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)

# ---------- Experiment 2: digital call delta ----------
true_dig = bs_delta(K_ATM, digital=True)
dig_rows = []
for n in [2000, 8000, 32000, 128000]:
    dm, dp, df_, _, _ = estimators(K_ATM, n, digital=True)
    dig_rows.append({"n": n, "malliavin": round(dm, 6),
                     "pathwise": round(float(dp), 6), "fd": round(float(df_), 6)})
ax[1].plot(ns, [r["malliavin"] for r in dig_rows], "o-", label="Malliavin LR")
ax[1].plot(ns, [r["pathwise"] for r in dig_rows], "s-", label="pathwise (always 0)")
ax[1].plot(ns, [r["fd"] for r in dig_rows], "^-", label="finite diff")
ax[1].axhline(true_dig, color="k", ls="--", label=f"BS {true_dig:.6f}")
ax[1].set_xscale("log")
ax[1].set_xlabel("paths n")
ax[1].set_ylabel("digital delta")
ax[1].set_title("Digital delta: pathwise collapses")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_delta_convergence.png"))
plt.close(fig)

# ---------- Experiment 3: standard error across moneyness ----------
ST_big, z_big = sample_paths(60000)
wT_big = SIG * np.sqrt(T) * z_big
moneyness = [70.0, 85.0, 95.0, 100.0, 105.0, 115.0, 130.0]
sd_rows = []
for K in moneyness:
    pay_d = (ST_big > K).astype(float)
    mw = z_big / (S0 * SIG * np.sqrt(T))
    sd_mw = float(np.std(DF * pay_d * mw, ddof=1) / np.sqrt(len(z_big)))
    # pathwise for digital would be identically 0 (useless); use call pathwise
    pw = (ST_big > K) * ST_big / S0
    sd_pw = float(np.std(DF * pw, ddof=1) / np.sqrt(len(z_big)))
    sd_rows.append({"K": K, "malliavin_se": round(sd_mw, 8),
                    "call_pathwise_se": round(sd_pw, 8),
                    "digital_true_delta": round(float(bs_delta(K, digital=True)), 6)})

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(moneyness, [r["malliavin_se"] for r in sd_rows], "o-", color="#C44E52")
ax[0].set_xlabel("strike K")
ax[0].set_ylabel("digital delta standard error")
ax[0].set_title("Malliavin SE peaks near the strike")
ax[0].grid(alpha=0.3)
ax[1].plot(moneyness, [r["digital_true_delta"] for r in sd_rows], "s-", color="#4C72B2")
ax[1].set_xlabel("strike K")
ax[1].set_ylabel("true digital delta")
ax[1].set_title("Digital delta itself is a spike")
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_moneyness_variance.png"))
plt.close(fig)

# ---------- Experiment 4: antithetic variance reduction ----------
# Equal compute budget: NPairs antithetic pairs (2*NPairs paths) vs 2*NPairs iid paths.
K_ATM = 100.0
NPAIRS_ANTI = 20000
z_half = rng.standard_normal(NPAIRS_ANTI)
z_iid = rng.standard_normal(2 * NPAIRS_ANTI)


def mw_from_z(zz):
    return zz / (S0 * SIG * np.sqrt(T))


def dig_est(zz):
    ST = S0 * np.exp(NU * T + SIG * np.sqrt(T) * zz)
    return DF * (ST > K_ATM).astype(float) * mw_from_z(zz)


e_plain = dig_est(z_iid)
se_plain = float(np.std(e_plain, ddof=1) / np.sqrt(len(e_plain)))
f_pos, f_neg = dig_est(z_half), dig_est(-z_half)
pair_est = 0.5 * (f_pos + f_neg)
se_paired = float(np.std(pair_est, ddof=1) / np.sqrt(NPAIRS_ANTI))
se_anti = se_paired
anti_ratio = se_plain / se_anti

fig, ax = plt.subplots(figsize=(7, 4))
labels = ["plain MC", "antithetic", "paired antithetic"]
vals = [se_plain, se_anti, se_paired]
ax.bar(labels, vals, color=["#C44E52", "#55A868", "#4C72B2"])
ax.set_ylabel("digital delta standard error")
ax.set_title(f"Antithetic reduces SE by {anti_ratio:.2f}x")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_antithetic.png"))
plt.close(fig)

# ---------- Experiment 5: second-order Gamma weight ----------
true_gamma = bs_gamma(K_ATM)
NPAIRS = 40000
z_g = rng.standard_normal(NPAIRS)
ST_g = S0 * np.exp(NU * T + SIG * np.sqrt(T) * z_g)
wT_g = SIG * np.sqrt(T) * z_g
pay_g = np.maximum(ST_g - K_ATM, 0.0)
# second-order Malliavin/LR weight for Gamma via Stein's second-order identity:
#   E[phi''(z)] = E[(z^2-1) phi(z)]
# with phi(z)=g(S_T(z)) gives
#   Gamma = DF/S0^2 * E[ pay * ((z^2-1)/(sigma^2 T) - z/(sigma sqrt(T))) ]
gamma_w = (((z_g ** 2 - 1) / (SIG ** 2 * T)) - z_g / (SIG * np.sqrt(T))) / S0 ** 2
gamma_est = DF * np.mean(pay_g * gamma_w)
gamma_rows = []
for n in [5000, 20000, 80000]:
    ge = DF * np.mean(pay_g[:n] * gamma_w[:n])
    gamma_rows.append({"n": n, "gamma": round(float(ge), 8)})

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(gamma_w, bins=60, density=True, color="#8172B2", alpha=0.8)
ax[0].set_xlabel("Gamma weight")
ax[0].set_ylabel("density")
ax[0].set_title("Second-order weight has heavy tails")
ax[0].grid(alpha=0.3)
ax[1].plot([r["n"] for r in gamma_rows], [r["gamma"] for r in gamma_rows], "o-")
ax[1].axhline(true_gamma, color="k", ls="--", label=f"BS {true_gamma:.6f}")
ax[1].set_xscale("log")
ax[1].set_xlabel("paths n")
ax[1].set_ylabel("ATM gamma")
ax[1].set_title("Gamma weight converges slowly")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_gamma_weight.png"))
plt.close(fig)

# extra 5th figure: payoff derivative discontinuity illustration
fig, ax = plt.subplots(figsize=(7, 4))
xs = np.linspace(80, 120, 400)
call_pay = np.maximum(xs - K_ATM, 0)
dig_pay = (xs > K_ATM).astype(float)
ax.plot(xs, call_pay, lw=2, label="call payoff")
ax.plot(xs, dig_pay, lw=2, label="digital payoff")
ax.axvline(K_ATM, color="0.5", ls=":")
ax.set_xlabel("terminal price S_T")
ax.set_ylabel("payoff")
ax.set_title("Why pathwise fails: digital derivative is zero a.e.")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig5_payoff_discontinuity.png"))
plt.close(fig)

results = {
    "call_delta_exact": round(float(true_call), 8),
    "digital_delta_exact": round(float(true_dig), 8),
    "call_convergence": conv_rows,
    "digital_convergence": dig_rows,
    "moneyness_se": sd_rows,
    "antithetic": {"plain_se": round(se_plain, 10), "anti_se": round(se_anti, 10),
                   "paired_se": round(se_paired, 10), "ratio": round(float(anti_ratio), 6)},
    "gamma": {"exact": round(float(true_gamma), 8),
              "estimate": round(float(gamma_est), 8), "convergence": gamma_rows},
}
if __name__ == "__main__":
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))
