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
