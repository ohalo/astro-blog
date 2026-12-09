# -*- coding: utf-8 -*-
"""RFQ dealer-selection experiment: quote dispersion, price improvement and information leakage.

Single deterministic data source for the article. Running it regenerates five
figures and results.json under public/images/rfq-dealer-quote-dispersion/.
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
                    "public", "images", "rfq-dealer-quote-dispersion")
os.makedirs(_OUT, exist_ok=True)

SEED = 20261210
N_RFQ = 12000
MAX_N = 12
MID = 100.0
BASE_HALF = 0.18
TIGHT_SD = 0.035
EPS_SD = 0.09
P_INFORMED = 0.30
INFORMED_WIDEN = 0.035
DELTA = 0.030
NS = np.arange(1, MAX_N + 1)

rng = np.random.default_rng(SEED)
dealer_tight = rng.normal(0.0, TIGHT_SD, MAX_N)
eps = rng.normal(0.0, EPS_SD, (N_RFQ, MAX_N))
informed = rng.random((N_RFQ, MAX_N)) < P_INFORMED
quotes = BASE_HALF + dealer_tight[None, :] + eps + INFORMED_WIDEN * informed


def metrics(n, delta=DELTA, informed_mask=None, quote_mat=None):
    im = informed if informed_mask is None else informed_mask
    qm = quotes if quote_mat is None else quote_mat
    best = np.min(qm[:, :n], axis=1)
    n_inf = np.sum(im[:, :n], axis=1)
    return {
        "dealers": int(n),
        "best_ask": float(np.mean(best)),
        "best_premium": float(np.mean(best - BASE_HALF)),
        "quote_dispersion": float(np.mean(np.std(qm[:, :n], axis=1, ddof=0))),
        "informed_count": float(np.mean(n_inf)),
        "leakage": float(delta * np.mean(n_inf)),
        "total_cost": float(np.mean(best - BASE_HALF) + delta * np.mean(n_inf)),
    }


def curve(delta=DELTA, informed_mask=None, quote_mat=None):
    return [metrics(int(n), delta, informed_mask, quote_mat) for n in NS]


def argmin_curve(rows):
    return int(rows[int(np.argmin([r["total_cost"] for r in rows]))]["dealers"])


def exp1_dispersion():
    single = metrics(1)
    eight = metrics(8)
    sample_quotes = quotes[0, :8]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].bar(np.arange(1, 9), sample_quotes,
                color=["#3b6ea8" if not informed[0, j] else "#b03a3a" for j in range(8)])
    axes[0].axhline(0.0, color="0.3", lw=0.8)
    axes[0].set_xlabel("Dealer index")
    axes[0].set_ylabel("Ask minus mid")
    axes[0].set_title("Quotes in one RFQ (red = informed)")
    axes[0].grid(alpha=0.2, axis="y")
    axes[1].plot(NS, [r["quote_dispersion"] for r in curve()], "o-", color="#3b6ea8")
    axes[1].set_xlabel("Dealers queried")
    axes[1].set_ylabel("Cross-dealer quote SD")
    axes[1].set_title("Dispersion grows with the panel")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig1_quote_dispersion.png"), dpi=150)
    plt.close(fig)
    return {"single_dealer_ask": single["best_ask"],
            "eight_dealer_ask": eight["best_ask"],
            "dispersion_n1": single["quote_dispersion"],
            "dispersion_n8": eight["quote_dispersion"],
            "sample_quote_spread": float(np.max(sample_quotes) - np.min(sample_quotes))}


def exp2_price_improvement():
    rows = curve()
    best_n12 = rows[-1]["best_premium"]
    fractions = [(r["best_premium"] / best_n12) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(NS, [r["best_premium"] for r in rows], "o-", color="#3b6ea8")
    axes[0].axhline(0.0, color="0.3", lw=0.8)
    axes[0].set_xlabel("Dealers queried")
    axes[0].set_ylabel("Best quote premium over base")
    axes[0].set_title("Diminishing price improvement")
    axes[0].grid(alpha=0.2)
    axes[1].plot(NS, fractions, "s--", color="#b03a3a")
    axes[1].set_xlabel("Dealers queried")
    axes[1].set_ylabel("Share of full improvement")
    axes[1].set_title("Most of the gain arrives early")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig2_price_improvement.png"), dpi=150)
    plt.close(fig)
    return {"best_premium_n2": rows[1]["best_premium"],
            "best_premium_n4": rows[3]["best_premium"],
            "best_premium_n8": rows[7]["best_premium"],
            "best_premium_n12": best_n12,
            "share_n2": fractions[1], "share_n4": fractions[3], "share_n8": fractions[7],
            "ask_n1": rows[0]["best_ask"], "ask_n4": rows[3]["best_ask"]}


def exp3_leakage_tradeoff():
    deltas = {"low": 0.010, "medium": DELTA, "high": 0.060}
    all_rows = {k: curve(delta=v) for k, v in deltas.items()}
    opts = {k: argmin_curve(v) for k, v in all_rows.items()}
    costs = {k: [r["total_cost"] for r in v] for k, v in all_rows.items()}
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for k, c in costs.items():
        ax.plot(NS, c, "o-", label=f"leakage {deltas[k]:.3f}/informed dealer")
    for k, n in opts.items():
        ax.axvline(n, color="0.6", ls=":", lw=1.0)
    ax.set_xlabel("Dealers queried")
    ax.set_ylabel("Best premium plus leakage")
    ax.set_title("Total execution cost has an interior optimum")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig3_leakage_optimum.png"), dpi=150)
    plt.close(fig)
    return {"delta": deltas, "optimal_dealers": opts,
            "cost_at_optimum": {k: all_rows[k][opts[k] - 1]["total_cost"] for k in deltas},
            "cost_n1": {k: costs[k][0] for k in deltas},
            "cost_n12": {k: costs[k][-1] for k in deltas},
            "premium_n1": all_rows["medium"][0]["best_premium"],
            "leakage_n12": all_rows["medium"][-1]["leakage"]}


def exp4_dispersion_regimes():
    sigmas = {"tight": 0.03, "normal": EPS_SD, "wide": 0.15}
    rows, opts = {}, {}
    for k, s in sigmas.items():
        q = BASE_HALF + dealer_tight[None, :] + rng.normal(0.0, s, (N_RFQ, MAX_N)) \
            + INFORMED_WIDEN * informed
        rows[k] = curve(quote_mat=q)
        opts[k] = argmin_curve(rows[k])
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for k, r in rows.items():
        ax.plot(NS, [x["total_cost"] for x in r], "o-", label=f"quote SD {sigmas[k]:.2f}")
    ax.set_xlabel("Dealers queried")
    ax.set_ylabel("Total cost")
    ax.set_title("Wider quote dispersion justifies a larger panel")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig4_dispersion_regimes.png"), dpi=150)
    plt.close(fig)
    return {"sigma": sigmas, "optimal_dealers": opts,
            "gain_vs_n1": {k: rows[k][0]["total_cost"] - rows[k][opts[k] - 1]["total_cost"]
                           for k in sigmas},
            "premium_n6_normal": rows["normal"][5]["best_premium"]}


def exp5_client_urgency():
    probs = {"calm": 0.10, "normal": P_INFORMED, "urgent": 0.60}
    rows, opts = {}, {}
    for k, p in probs.items():
        im = rng.random((N_RFQ, MAX_N)) < p
        rows[k] = curve(informed_mask=im)
        opts[k] = argmin_curve(rows[k])
    post_noise = rng.normal(0.0, 0.008, N_RFQ)
    drift_n8 = float(np.mean(DELTA * np.sum(informed[:, :8], axis=1) + post_noise))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for k, r in rows.items():
        axes[0].plot(NS, [x["total_cost"] for x in r], "o-", label=f"p(informed)={probs[k]:.2f}")
    axes[0].set_xlabel("Dealers queried")
    axes[0].set_ylabel("Total cost")
    axes[0].set_title("Urgency shortens the optimal panel")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.2)
    axes[1].bar(["n=1", "n=4", "n=8", "n=12"],
                [DELTA * rows["normal"][i - 1]["informed_count"] for i in (1, 4, 8, 12)],
                color="#b03a3a")
    axes[1].set_ylabel("Expected post-trade mid drift")
    axes[1].set_title("Leakage grows almost linearly")
    axes[1].grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(_OUT, "fig5_urgency_posttrade.png"), dpi=150)
    plt.close(fig)
    return {"p_informed": probs, "optimal_dealers": opts,
            "leakage_n8_normal": rows["normal"][7]["leakage"],
            "premium_n8_normal": rows["normal"][7]["best_premium"],
            "posttrade_drift_n8": drift_n8,
            "informed_count_n8": rows["normal"][7]["informed_count"]}


def main():
    results = {
        "exp1_dispersion": exp1_dispersion(),
        "exp2_price_improvement": exp2_price_improvement(),
        "exp3_leakage_tradeoff": exp3_leakage_tradeoff(),
        "exp4_dispersion_regimes": exp4_dispersion_regimes(),
        "exp5_client_urgency": exp5_client_urgency(),
    }
    with open(os.path.join(_OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
