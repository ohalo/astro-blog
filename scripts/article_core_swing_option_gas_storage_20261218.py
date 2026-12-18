# -*- coding: utf-8 -*-
"""Gas-storage swing option - five deterministic DP experiments.

Only numpy + scipy + matplotlib. All seeds fixed; results.json contains no
wall-clock fields. Every number written in the article comes from these runs.

  exp1: DP value vs greedy threshold vs perfect-foresight upper bound on the
        same 240 common-random-number price paths;
  exp2: in-sample threshold tuning overfits - train vs test greedy value;
  exp3: injection/withdrawal rate limit scan + optimal policy surface;
  exp4: perfect-foresight minus DP gap distribution + one sample path;
  exp5: model-risk sensitivity to mean reversion kappa and volatility sigma.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.hermite import hermgauss

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "swing-option-gas-storage-dp")
os.makedirs(_OUT, exist_ok=True)

CAP = 100.0          # storage capacity, MWh
X0 = 50.0            # initial and terminal-target inventory
HORIZON = 120        # contract days
DT = 1.0 / 365.0
RATE_INT = 0.05
KAPPA = 3.0
THETA = np.log(3.2)
SIGMA = 0.35
S0 = 3.0
ETA_IN = 0.98
ETA_OUT = 0.98
STORE_COST = 0.002   # per MWh per day
TERM_PEN = 0.30      # quadratic penalty on terminal inventory deviation
S_GRID = S0 * np.exp(np.linspace(-0.55, 0.70, 41))
X_GRID = np.linspace(0.0, CAP, 51)
NQ = 15
Z0, W0 = hermgauss(5)          # weight exp(-u^2): E[u^2] = 1/2
Z = np.sqrt(2.0) * Z0           # rescale to a standard normal shock
W = W0 / np.sqrt(np.pi)         # weights sum to 1


def cashflow(s, dq):
    """dq > 0 inject (pay s/eta_in), dq < 0 withdraw (receive s*eta_out)."""
    return np.where(dq > 0.0, -s * dq / ETA_IN, -s * dq * ETA_OUT)


def interp2(vnext, s_vals, x_vals):
    """Bilinear interpolation of vnext[S_GRID, X_GRID] -> (len(s), len(x))."""
    si = np.clip(np.searchsorted(S_GRID, s_vals) - 1, 0, len(S_GRID) - 2)
    ws = (s_vals - S_GRID[si]) / (S_GRID[si + 1] - S_GRID[si])
    xi = np.clip(np.searchsorted(X_GRID, x_vals) - 1, 0, len(X_GRID) - 2)
    wx = (x_vals - X_GRID[xi]) / (X_GRID[xi + 1] - X_GRID[xi])
    v00 = vnext[si[:, None], xi[None, :]]
    v01 = vnext[si[:, None], xi[None, :] + 1]
    v10 = vnext[si[:, None] + 1, xi[None, :]]
    v11 = vnext[si[:, None] + 1, xi[None, :] + 1]
    return ((1.0 - ws[:, None]) * ((1.0 - wx[None, :]) * v00 + wx[None, :] * v01)
            + ws[:, None] * ((1.0 - wx[None, :]) * v10 + wx[None, :] * v11))


def build_dp(rate, kappa=KAPPA, sigma=SIGMA):
    """Backward dynamic program on the (log-price, inventory) state grid."""
    q_grid = np.linspace(-rate, rate, NQ)
    log_s = np.log(S_GRID)
    drift = log_s + kappa * (THETA - log_s) * DT
    s_next = np.exp(drift[:, None] + sigma * np.sqrt(DT) * Z[None, :])
    # Clip the CONTROL to physical feasibility before charging cashflow;
    # clipping only the resulting inventory would pay for gas never moved.
    q_eff = np.clip(q_grid[None, :], -X_GRID[:, None], CAP - X_GRID[:, None])
    xn = X_GRID[:, None] + q_eff
    immediate = (cashflow(S_GRID[:, None, None], q_eff[None, :, :])
                 - STORE_COST * X_GRID[None, :, None] * DT)
    vnext = np.broadcast_to(-TERM_PEN * (X_GRID - X0) ** 2,
                            (len(S_GRID), len(X_GRID))).copy()
    values = [vnext.copy()]
    policies = np.zeros((HORIZON, len(S_GRID), len(X_GRID)))
    for t in range(HORIZON - 1, -1, -1):
        big = interp2(vnext, s_next.ravel(), xn.ravel()).reshape(
            len(S_GRID), len(Z), len(X_GRID), NQ)
        cont = np.einsum("ikjq,k->ijq", big, W)
        qval = immediate + np.exp(-RATE_INT * DT) * cont
        pick = np.argmax(qval, axis=2)
        vnext = np.take_along_axis(qval, pick[..., None], axis=2)[..., 0]
        policies[t] = np.take_along_axis(
            np.broadcast_to(q_eff, (len(S_GRID), len(X_GRID), NQ)),
            pick[..., None], axis=2)[..., 0]
        values.append(vnext.copy())
    return values, policies, q_grid


def simulate_paths(n, seed, kappa=KAPPA, sigma=SIGMA):
    rng = np.random.default_rng(seed)
    log_s = np.full(n, np.log(S0))
    paths = np.empty((n, HORIZON + 1))
    paths[:, 0] = S0
    for t in range(HORIZON):
        log_s += kappa * (THETA - log_s) * DT + sigma * np.sqrt(DT) * rng.standard_normal(n)
        paths[:, t + 1] = np.exp(log_s)
    return paths


def eval_policy(paths, values, policies, record=False):
    """Forward simulation of the DP policy; uses conditional expectation only."""
    n = paths.shape[0]
    x = np.full(n, X0)
    total = np.zeros(n)
    traj = np.empty((n, HORIZON + 1)) if record else None
    if record:
        traj[:, 0] = x
    disc = np.exp(-RATE_INT * DT * np.arange(HORIZON))
    for t in range(HORIZON):
        si = np.clip(np.searchsorted(S_GRID, paths[:, t]) - 1, 0, len(S_GRID) - 2)
        xi = np.clip(np.searchsorted(X_GRID, x) - 1, 0, len(X_GRID) - 2)
        ws = (paths[:, t] - S_GRID[si]) / (S_GRID[si + 1] - S_GRID[si])
        wx = (x - X_GRID[xi]) / (X_GRID[xi + 1] - X_GRID[xi])
        q = ((1 - ws) * ((1 - wx) * policies[t, si, xi] + wx * policies[t, si, xi + 1])
             + ws * ((1 - wx) * policies[t, si + 1, xi] + wx * policies[t, si + 1, xi + 1]))
        q = np.clip(q, -x, CAP - x)
        total += disc[t] * (cashflow(paths[:, t], q) - STORE_COST * x * DT)
        x = np.clip(x + q, 0.0, CAP)
        if record:
            traj[:, t + 1] = x
    total -= np.exp(-RATE_INT * HORIZON * DT) * TERM_PEN * (x - X0) ** 2
    return (total, traj) if record else total


def eval_greedy(paths, s_lo, s_hi, rate, ramp=0, record=False):
    """Myopic threshold rule; optional last-`ramp` days force inventory home."""
    n = paths.shape[0]
    x = np.full(n, X0)
    total = np.zeros(n)
    traj = np.empty((n, HORIZON + 1)) if record else None
    if record:
        traj[:, 0] = x
    disc = np.exp(-RATE_INT * DT * np.arange(HORIZON))
    for t in range(HORIZON):
        s = paths[:, t]
        q = np.where(s > s_hi, -rate, np.where(s < s_lo, rate, 0.0))
        if ramp and t >= HORIZON - ramp:
            q = np.clip(X0 - x, -rate, rate)
        q = np.clip(q, -x, CAP - x)
        total += disc[t] * (cashflow(s, q) - STORE_COST * x * DT)
        x = np.clip(x + q, 0.0, CAP)
        if record:
            traj[:, t + 1] = x
    total -= np.exp(-RATE_INT * HORIZON * DT) * TERM_PEN * (x - X0) ** 2
    return (total, traj, x) if record else total


def perfect_foresight(paths, rate):
    """Deterministic DP with the whole future price path known (upper bound)."""
    q_grid = np.linspace(-rate, rate, NQ)
    n = paths.shape[0]
    out = np.empty(n)
    for p in range(n):
        v = -TERM_PEN * (X_GRID - X0) ** 2
        for t in range(HORIZON - 1, -1, -1):
            q_eff = np.clip(q_grid[None, :], -X_GRID[:, None], CAP - X_GRID[:, None])
            xn = X_GRID[:, None] + q_eff
            vn = np.interp(xn.ravel(), X_GRID, v).reshape(xn.shape)
            qval = (cashflow(paths[p, t], q_eff)
                    - STORE_COST * X_GRID[:, None] * DT
                    + np.exp(-RATE_INT * DT) * vn)
            pick = np.argmax(qval, axis=1)
            v = np.take_along_axis(qval, pick[:, None], axis=1)[:, 0]
        out[p] = float(np.interp(X0, X_GRID, v))
    return out


def exp1_common_paths():
    values, policies, _ = build_dp(1.0)
    paths = simulate_paths(240, 20260101)
    dp = eval_policy(paths, values, policies)
    greedy = eval_greedy(paths, 2.75, 3.65, 1.0)
    pf = perfect_foresight(paths, 1.0)
    gap = pf - dp
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax[0].hist(dp, bins=36, alpha=0.72, color="#2166ac", label="dynamic program")
    ax[0].hist(greedy, bins=36, alpha=0.62, color="#b2182b", label="greedy thresholds")
    ax[0].axvline(pf.mean(), color="#1a1a1a", ls="--", lw=1.6, label="perfect foresight mean")
    ax[0].set_xlabel("discounted contract value"); ax[0].set_ylabel("paths")
    ax[0].legend(fontsize=8); ax[0].set_title("Value distribution, 240 common paths")
    labels = ["DP", "Greedy", "Perfect foresight"]
    means = [dp.mean(), greedy.mean(), pf.mean()]
    errs = [dp.std(ddof=1), greedy.std(ddof=1), pf.std(ddof=1)]
    ax[1].bar(labels, means, yerr=errs, capsize=5,
              color=["#2166ac", "#b2182b", "#7a5195"], alpha=0.85)
    ax[1].set_ylabel("mean value +/- 1 sd"); ax[1].grid(axis="y", alpha=0.3)
    ax[1].set_title("Policy comparison")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_policy_values.png"), dpi=130)
    plt.close(fig)
    return {"dp_mean": float(dp.mean()), "dp_sd": float(dp.std(ddof=1)),
            "greedy_mean": float(greedy.mean()), "greedy_sd": float(greedy.std(ddof=1)),
            "pf_mean": float(pf.mean()), "pf_sd": float(pf.std(ddof=1)),
            "dp_median": float(np.median(dp)),
            "pf_ge_dp_fraction": float(np.mean(gap >= -1e-9)),
            "mean_foresight_gap": float(gap.mean())}


def exp2_threshold_overfit():
    allp = simulate_paths(240, 20260202)
    train, test = allp[:120], allp[120:]
    values, policies, _ = build_dp(1.0)
    dp_test = eval_policy(test, values, policies)
    los = np.linspace(2.40, 3.05, 14)
    his = np.linspace(3.25, 4.05, 17)
    grid = np.empty((len(los), len(his)))
    for i, lo in enumerate(los):
        for j, hi in enumerate(his):
            grid[i, j] = eval_greedy(train, lo, hi, 1.0, ramp=40).mean()
    bi, bj = np.unravel_index(np.argmax(grid), grid.shape)
    best_lo, best_hi = float(los[bi]), float(his[bj])
    g_train = float(grid[bi, bj])
    g_test = float(eval_greedy(test, best_lo, best_hi, 1.0, ramp=40).mean())
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    im = ax[0].imshow(grid, origin="lower", aspect="auto", cmap="viridis",
                      extent=[his[0], his[-1], los[0], los[-1]])
    ax[0].scatter([best_hi], [best_lo], c="red", s=70, marker="*", label="train optimum")
    ax[0].set_xlabel("sell threshold"); ax[0].set_ylabel("buy threshold")
    ax[0].legend(fontsize=8); ax[0].set_title("In-sample mean value over threshold grid")
    fig.colorbar(im, ax=ax[0], fraction=0.046)
    ax[1].bar(["greedy train", "greedy test", "DP test"], [g_train, g_test, dp_test.mean()],
              color=["#7a5195", "#b2182b", "#2166ac"], alpha=0.85)
    ax[1].set_ylabel("mean contract value"); ax[1].grid(axis="y", alpha=0.3)
    ax[1].set_title("Tuned thresholds do not travel")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_threshold_overfit.png"), dpi=130)
    plt.close(fig)
    return {"best_buy": best_lo, "best_sell": best_hi,
            "greedy_train_mean": float(g_train), "greedy_test_mean": g_test,
            "dp_test_mean": float(dp_test.mean()),
            "optimism_amount": float(g_train - g_test),
            "optimism_pct": float((g_train - g_test) / g_test),
            "dp_gain_over_greedy_test": float(dp_test.mean() - g_test)}


def exp3_rate_scan():
    rates = [0.25, 0.50, 0.75, 1.00, 1.50, 2.00]
    paths = simulate_paths(160, 20260303)
    vals = []
    for rate in rates:
        values, policies, _ = build_dp(rate)
        vals.append(float(eval_policy(paths, values, policies).mean()))
    values, policies, _ = build_dp(1.0)
    si = 22  # s near S0 on the grid
    qmat = policies[30]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax[0].plot(rates, vals, "o-", color="#2166ac", lw=2)
    ax[0].set_xlabel("max injection / withdrawal rate (MWh/day)")
    ax[0].set_ylabel("mean DP value"); ax[0].grid(alpha=0.3)
    ax[0].set_title("Flexibility saturates in the rate limit")
    im = ax[1].imshow(qmat, origin="lower", aspect="auto", cmap="RdYlBu_r",
                      extent=[X_GRID[0], X_GRID[-1], S_GRID[0], S_GRID[-1]],
                      vmin=-1.0, vmax=1.0)
    ax[1].axhline(S0, color="k", ls=":", lw=1)
    ax[1].set_xlabel("inventory MWh"); ax[1].set_ylabel("gas price")
    ax[1].set_title("Day 30 optimal rate")
    fig.colorbar(im, ax=ax[1], fraction=0.046, label="MWh/day")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_rate_scan_policy.png"), dpi=130)
    plt.close(fig)
    return {"rates": rates, "mean_values": vals,
            "gain_first_segment": float(vals[1] - vals[0]),
            "gain_last_segment": float(vals[-1] - vals[-2]),
            "value_ratio_low_high": float(vals[-1] / vals[0])}


def exp4_foresight_gap():
    values, policies, _ = build_dp(1.0)
    paths = simulate_paths(240, 20260101)
    dp, traj = eval_policy(paths, values, policies, record=True)
    greedy, gre_traj, gre_end = eval_greedy(paths, 2.75, 3.65, 1.0, record=True)
    pf = perfect_foresight(paths, 1.0)
    gap = pf - dp
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax[0].hist(gap, bins=36, color="#7a5195", alpha=0.82)
    ax[0].axvline(gap.mean(), color="k", ls="--", lw=1.5, label="mean")
    ax[0].set_xlabel("perfect foresight minus DP value"); ax[0].set_ylabel("paths")
    ax[0].legend(fontsize=8); ax[0].set_title("The clairvoyant premium")
    days = np.arange(HORIZON + 1)
    ax[1].plot(days, paths[0], color="#b2182b", lw=1.3, label="gas price (right)")
    ax[1].set_xlabel("contract day"); ax[1].set_ylabel("price", color="#b2182b")
    ax2 = ax[1].twinx()
    ax2.plot(days, traj[0], color="#2166ac", lw=1.6, label="DP inventory")
    ax2.plot(days, gre_traj[0], color="#888888", lw=1.2, ls="--", label="greedy inventory")
    ax2.set_ylabel("inventory MWh", color="#2166ac"); ax2.set_ylim(0, CAP)
    ax2.legend(loc="lower left", fontsize=8); ax[1].set_title("One common sample path")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_foresight_gap.png"), dpi=130)
    plt.close(fig)
    return {"gap_min": float(gap.min()), "gap_mean": float(gap.mean()),
            "gap_median": float(np.median(gap)), "gap_p90": float(np.quantile(gap, 0.90)),
            "gap_max": float(gap.max()),
            "gap_gt_one_fraction": float(np.mean(gap > 1.0)),
            "greedy_terminal_dev_mean": float(np.mean(np.abs(gre_end - X0))),
            "dp_terminal_dev_mean": float(np.mean(np.abs(traj[:, -1] - X0)))}


def exp5_model_risk():
    sigmas = [0.15, 0.25, 0.35, 0.50, 0.70]
    kappas = [1.0, 2.0, 3.0, 5.0, 8.0]
    v_sig, g_sig = [], []
    for sg in sigmas:
        values, policies, _ = build_dp(1.0, sigma=sg)
        p = simulate_paths(120, 20260404, sigma=sg)
        v_sig.append(float(eval_policy(p, values, policies).mean()))
        g_sig.append(float(eval_greedy(p, 2.75, 3.65, 1.0).mean()))
    v_kap, g_kap = [], []
    for kp in kappas:
        values, policies, _ = build_dp(1.0, kappa=kp)
        p = simulate_paths(120, 20260505, kappa=kp)
        v_kap.append(float(eval_policy(p, values, policies).mean()))
        g_kap.append(float(eval_greedy(p, 2.75, 3.65, 1.0).mean()))
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax[0].plot(sigmas, v_sig, "o-", color="#2166ac", label="DP")
    ax[0].plot(sigmas, g_sig, "s--", color="#b2182b", label="greedy")
    ax[0].set_xlabel("volatility sigma"); ax[0].set_ylabel("mean value")
    ax[0].grid(alpha=0.3); ax[0].legend(fontsize=8)
    ax[0].set_title("More volatility, more optionality")
    ax[1].plot(kappas, v_kap, "o-", color="#2166ac", label="DP")
    ax[1].plot(kappas, g_kap, "s--", color="#b2182b", label="greedy")
    ax[1].set_xlabel("mean-reversion kappa"); ax[1].set_ylabel("mean value")
    ax[1].grid(alpha=0.3); ax[1].legend(fontsize=8)
    ax[1].set_title("Faster reversion, more cycles")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_model_sensitivity.png"), dpi=130)
    plt.close(fig)
    return {"sigmas": sigmas, "dp_by_sigma": v_sig, "greedy_by_sigma": g_sig,
            "kappas": kappas, "dp_by_kappa": v_kap, "greedy_by_kappa": g_kap,
            "sigma_value_ratio": float(v_sig[-1] / v_sig[0]),
            "kappa_value_ratio": float(v_kap[-1] / v_kap[0])}


def main():
    results = {"exp1": exp1_common_paths(), "exp2": exp2_threshold_overfit(),
               "exp3": exp3_rate_scan(), "exp4": exp4_foresight_gap(),
               "exp5": exp5_model_risk()}
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
