# -*- coding: utf-8 -*-
"""Alternating-direction implicit (ADI) solver for a two-asset Black-Scholes PDE.

Correlated log-prices are whitened by a Cholesky transform so the diffusion
matrix becomes the identity and the cross derivative disappears. Peaceman-
Rachford ADI then advances the solution with two tridiagonal solves per step.
The exchange option has a closed-form Margrabe price, which is used both as a
Dirichlet boundary condition and as the independent truth for error checks.
Only numpy + scipy + matplotlib are used; all seeds are fixed (no sampling).
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_banded
from scipy.stats import norm

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "public", "images", "adi-two-asset-option-pde")
os.makedirs(_OUT, exist_ok=True)

R = 0.05
Q1 = 0.0
Q2 = 0.0
SIG1 = 0.20
SIG2 = 0.30
RHO = 0.40
T = 1.0
S10 = 110.0
S20 = 100.0
THETA = 0.5


def margrabe(s1, s2, tau, rho=RHO):
    """Closed-form European exchange option max(S1-S2,0), zero dividends."""
    sig = np.sqrt(SIG1 ** 2 + SIG2 ** 2 - 2.0 * rho * SIG1 * SIG2)
    if tau <= 0 or sig <= 0:
        return np.maximum(s1 - s2, 0.0)
    d1 = (np.log(s1 / s2) + 0.5 * sig ** 2 * tau) / (sig * np.sqrt(tau))
    return s1 * norm.cdf(d1) - s2 * norm.cdf(d1 - sig * np.sqrt(tau))


def digital_exchange(s1, s2, tau, rho=RHO):
    """Cash-or-nothing exchange option: pays 1 if S1 > S2 at maturity."""
    sig = np.sqrt(SIG1 ** 2 + SIG2 ** 2 - 2.0 * rho * SIG1 * SIG2)
    if tau <= 0 or sig <= 0:
        return (s1 > s2).astype(float)
    # Risk-neutral drift difference is nu1 - nu2 = 0.5*(SIG2^2 - SIG1^2),
    # so the log-ratio mean is log(s1/s2) + 0.5*(SIG2^2-SIG1^2)*tau.
    d2 = (np.log(s1 / s2) + 0.5 * (SIG2 ** 2 - SIG1 ** 2) * tau) / (sig * np.sqrt(tau))
    return np.exp(-R * tau) * norm.cdf(d2)


def cholesky_coeffs(rho):
    """x = (ln S1 - ln S10, ln S2 - ln S20) = L z, L lower triangular."""
    l11 = SIG1
    l21 = rho * SIG2
    l22 = SIG2 * np.sqrt(1.0 - rho ** 2)
    nu1 = R - Q1 - 0.5 * SIG1 ** 2
    nu2 = R - Q2 - 0.5 * SIG2 ** 2
    b1 = nu1 / l11
    b2 = (nu2 - l21 * b1) / l22
    return l11, l21, l22, b1, b2


def tri_ab(sub, diag, sup, coef, n):
    """Banded form of I + coef * A for a constant-coefficient tridiagonal A."""
    ab = np.zeros((3, n))
    ab[0, 1:] = coef * sup
    ab[1, :] = 1.0 + coef * diag
    ab[2, :-1] = coef * sub
    return ab


def apply_operator(ab, v, axis):
    """Solve (I - theta*dt*A) x = v along one coordinate (implicit half step)."""
    if axis == 0:
        return solve_banded((1, 1), ab, v)
    return solve_banded((1, 1), ab, v.T).T


def multiply_operator(sub, diag, sup, coef, v, axis):
    """Explicitly form (I + coef*A) v; boundaries keep the identity row."""
    out = np.empty_like(v)
    if axis == 0:
        out[1:-1, :] = (coef * sub * v[:-2, :] + (1.0 + coef * diag) * v[1:-1, :]
                        + coef * sup * v[2:, :])
        out[0, :], out[-1, :] = v[0, :], v[-1, :]
    else:
        out[:, 1:-1] = (coef * sub * v[:, :-2] + (1.0 + coef * diag) * v[:, 1:-1]
                        + coef * sup * v[:, 2:])
        out[:, 0], out[:, -1] = v[:, 0], v[:, -1]
    return out


def operators(dz1, dz2, b1, b2):
    """Central-difference generator pieces A1, A2 (each includes -r/2)."""
    out = []
    for dz, b in ((dz1, b1), (dz2, b2)):
        sub = 0.5 / dz ** 2 - b / (2.0 * dz)
        diag = -1.0 / dz ** 2 - 0.5 * R
        sup = 0.5 / dz ** 2 + b / (2.0 * dz)
        out.append((sub, diag, sup))
    return out


def adi_price(n_nodes, n_steps, rho=RHO, s10=S10, s20=S20,
              payoff="exchange", half_width=6.0):
    """Peaceman-Rachford ADI on the whitened log-price rectangle."""
    l11, l21, l22, b1, b2 = cholesky_coeffs(rho)
    z1 = np.linspace(-half_width, half_width, n_nodes)
    z2 = np.linspace(-half_width, half_width, n_nodes)
    dz1 = z1[1] - z1[0]
    dz2 = z2[1] - z2[0]
    s1g = s10 * np.exp(l11 * z1)
    s2g = s20 * np.exp(l21 * z1[:, None] + l22 * z2[None, :])

    bc_fun = margrabe if payoff == "exchange" else digital_exchange
    payoff_now = bc_fun(s1g[:, None], s2g, 0.0, rho)

    (sub1, diag1, sup1), (sub2, diag2, sup2) = operators(dz1, dz2, b1, b2)
    dt = T / n_steps
    a1_minus = tri_ab(sub1, diag1, sup1, -THETA * dt, n_nodes)
    a2_minus = tri_ab(sub2, diag2, sup2, -THETA * dt, n_nodes)

    def set_bc(v, tau):
        bval = bc_fun(s1g[:, None], s2g, tau, rho)
        v[0, :] = bval[0, :]
        v[-1, :] = bval[-1, :]
        v[:, 0] = bval[:, 0]
        v[:, -1] = bval[:, -1]

    v = payoff_now.copy()
    set_bc(v, 0.0)
    for step in range(n_steps):
        # tau_end is the REMAINING maturity of the boundary option at the
        # new time slice: 0 at expiry and T at valuation date.
        tau_end = (step + 1.0) * dt
        rhs1 = multiply_operator(sub2, diag2, sup2, THETA * dt, v, axis=1)
        v_star = apply_operator(a1_minus, rhs1, axis=0)
        rhs2 = multiply_operator(sub1, diag1, sup1, THETA * dt, v_star, axis=0)
        v = apply_operator(a2_minus, rhs2, axis=1)
        set_bc(v, tau_end)

    mid = n_nodes // 2
    return {
        "v": v, "s1g": s1g, "s2g": s2g, "z1": z1, "z2": z2,
        "center": float(v[mid, mid]),
        "center_z1": float(z1[mid]), "center_z2": float(z2[mid]),
        "dz1": dz1, "dz2": dz2,
    }


def explicit_price(n_nodes, dt, rho=RHO, half_width=6.0):
    """Forward Euler with the same stencil; used only for the stability demo."""
    l11, l21, l22, b1, b2 = cholesky_coeffs(rho)
    z1 = np.linspace(-half_width, half_width, n_nodes)
    z2 = np.linspace(-half_width, half_width, n_nodes)
    dz1, dz2 = z1[1] - z1[0], z2[1] - z2[0]
    s1g = S10 * np.exp(l11 * z1)
    s2g = S20 * np.exp(l21 * z1[:, None] + l22 * z2[None, :])
    (sub1, diag1, sup1), (sub2, diag2, sup2) = operators(dz1, dz2, b1, b2)

    v = margrabe(s1g[:, None], s2g, 0.0, rho)
    n_steps = int(np.ceil(T / dt))
    peak = 0.0
    for step in range(n_steps):
        center = v[1:-1, 1:-1]
        lap1 = sub1 * v[:-2, 1:-1] + diag1 * center + sup1 * v[2:, 1:-1]
        lap2 = sub2 * v[1:-1, :-2] + diag2 * center + sup2 * v[1:-1, 2:]
        v[1:-1, 1:-1] = center + dt * (lap1 + lap2)
        tau = (step + 1) * dt
        bval = margrabe(s1g[:, None], s2g, tau, rho)
        v[0, :], v[-1, :] = bval[0, :], bval[-1, :]
        v[:, 0], v[:, -1] = bval[:, 0], bval[:, -1]
        peak = max(peak, float(np.max(np.abs(v))))
    mid = n_nodes // 2
    return float(v[mid, mid]), peak


def main():
    truth = float(margrabe(S10, S20, T))
    base = adi_price(101, 300)
    base_err = abs(base["center"] - truth)

    # Grid refinement at fixed time steps, time refinement at fixed grid.
    nodes = [41, 61, 81, 101, 151]
    grid_err = [abs(adi_price(n, 300)["center"] - truth) for n in nodes]
    steps = [10, 20, 40, 80, 160, 320]
    fine_ref = adi_price(101, 1280)["center"]
    # Compare against a fine-step reference on the same grid so that the
    # spatial error cancels and only the temporal error is measured.
    time_err = [abs(adi_price(101, m)["center"] - fine_ref) for m in steps]

    # Explicit scheme stability threshold versus unconditionally stable ADI.
    dts = [0.0005, 0.001, 0.002, 0.004, 0.008, 0.020]
    explicit_prices, explicit_peaks = [], []
    for dt in dts:
        p, peak = explicit_price(101, dt)
        explicit_prices.append(p)
        explicit_peaks.append(peak)
    adi_at_dt = [adi_price(101, max(2, int(round(T / d))))["center"] for d in dts]

    # Correlation scan for a smooth and a discontinuous payoff.
    rhos = [0.0, 0.2, 0.4, 0.6, 0.8]
    ex_adi = [adi_price(71, 240, rho=r)["center"] for r in rhos]
    ex_true = [float(margrabe(S10, S20, T, r)) for r in rhos]
    dg_adi = [adi_price(71, 240, rho=r, payoff="digital")["center"] for r in rhos]
    dg_true = [float(digital_exchange(S10, S20, T, r)) for r in rhos]

    # Exchange delta from the solved grid, compared with the analytic N(d1).
    s1_scan = [80.0, 90.0, 100.0, 110.0, 120.0, 130.0, 140.0]
    delta_adi, delta_true = [], []
    sig = np.sqrt(SIG1 ** 2 + SIG2 ** 2 - 2.0 * RHO * SIG1 * SIG2)
    bump = 0.5
    for s1 in s1_scan:
        # Bump S1 while holding S2 fixed: a grid derivative along z1 would
        # also move S2 because the whitening couples the two coordinates.
        p_up = adi_price(81, 220, s10=s1 + bump)["center"]
        p_dn = adi_price(81, 220, s10=s1 - bump)["center"]
        delta_adi.append((p_up - p_dn) / (2.0 * bump))
        d1 = (np.log(s1 / S20) + 0.5 * sig ** 2 * T) / (sig * np.sqrt(T))
        delta_true.append(float(norm.cdf(d1)))

    # ---- figures (English labels only; the font has no CJK glyphs) ----
    fig = plt.figure(figsize=(8.0, 5.6))
    ax = fig.add_subplot(111, projection="3d")
    sg = base["s1g"][::4]
    tg = base["s2g"][::4, ::4]
    ax.plot_surface(sg[:, None], tg, base["v"][::4, ::4], cmap="viridis",
                    linewidth=0, antialiased=True, alpha=0.92)
    ax.set_xlabel("S1")
    ax.set_ylabel("S2")
    ax.set_zlabel("Exchange value")
    ax.set_title("ADI solution on the whitened log-price grid")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_price_surface.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].loglog(nodes, grid_err, "o-", color="#c0392b")
    axes[0].set_xlabel("grid nodes per dimension")
    axes[0].set_ylabel("abs price error")
    axes[0].set_title("Grid refinement (300 steps)")
    axes[1].loglog(steps, time_err, "s-", color="#2980b9")
    axes[1].set_xlabel("time steps")
    axes[1].set_ylabel("abs price error")
    axes[1].set_title("Time refinement (101 nodes)")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_convergence.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].semilogy(dts, [abs(p - truth) for p in explicit_prices], "o-",
                     color="#c0392b", label="explicit Euler")
    axes[0].semilogy(dts, [abs(p - truth) for p in adi_at_dt], "s-",
                     color="#2980b9", label="Peaceman-Rachford ADI")
    axes[0].axvline(0.0036, ls="--", color="gray", label="h^2/4 limit")
    axes[0].set_xlabel("time step")
    axes[0].set_ylabel("abs price error")
    axes[0].set_title("Explicit stability limit vs ADI")
    axes[0].legend()
    axes[1].semilogy(dts, explicit_peaks, "o-", color="#c0392b")
    axes[1].set_xlabel("time step")
    axes[1].set_ylabel("peak |V| during roll-back")
    axes[1].set_title("Explicit scheme blow-up")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_explicit_instability.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(rhos, ex_true, "k-", label="Margrabe closed form")
    axes[0].plot(rhos, ex_adi, "o--", color="#c0392b", label="ADI")
    axes[0].set_xlabel("correlation rho")
    axes[0].set_ylabel("exchange price")
    axes[0].set_title("Smooth payoff: ADI vs analytic")
    axes[0].legend()
    axes[1].plot(rhos, dg_true, "k-", label="digital analytic")
    axes[1].plot(rhos, dg_adi, "s--", color="#8e44ad", label="ADI")
    axes[1].set_xlabel("correlation rho")
    axes[1].set_ylabel("digital price")
    axes[1].set_title("Discontinuous payoff: kink costs accuracy")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_correlation.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.plot(s1_scan, delta_true, "k-", label="analytic N(d1)")
    ax.plot(s1_scan, delta_adi, "o--", color="#2980b9", label="ADI grid derivative")
    ax.set_xlabel("S1")
    ax.set_ylabel("exchange delta w.r.t. S1")
    ax.set_title("Delta from the solved PDE grid")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_delta.png"), dpi=140)
    plt.close(fig)

    results = {
        "benchmark": {
            "s1": S10, "s2": S20, "rho": RHO, "maturity": T,
            "margrabe": truth, "adi": base["center"],
            "abs_err": base_err, "rel_err": base_err / truth,
        },
        "grid_refinement": {"nodes": nodes, "abs_err": grid_err},
        "time_refinement": {"steps": steps, "abs_err": time_err},
        "explicit_vs_adi": {
            "dts": dts, "explicit_price": explicit_prices,
            "explicit_peak": explicit_peaks, "adi_price": adi_at_dt,
            "adi_stable_max_peak": max(adi_at_dt),
        },
        "correlation": {
            "rhos": rhos, "exchange_adi": ex_adi, "exchange_true": ex_true,
            "digital_adi": dg_adi, "digital_true": dg_true,
            "exchange_max_abs_err": max(abs(a - b) for a, b in zip(ex_adi, ex_true)),
            "digital_max_abs_err": max(abs(a - b) for a, b in zip(dg_adi, dg_true)),
        },
        "delta": {
            "s1": s1_scan, "adi": delta_adi, "analytic": delta_true,
            "max_abs_err": max(abs(a - b) for a, b in zip(delta_adi, delta_true)),
        },
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
