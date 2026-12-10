"""How well can the feedback exponent alpha be learned from choices?

The estimator is the grid likelihood in promo.estimate. We compare how fast it
learns under different ways of spending the early rounds:

  balanced     the paper's exploration: always pay for the arm with least reward
  round robin  pay for the arm with the fewest pulls
  pay best     pay for the best arm at every step (what the second phase does)
  watch        pay nothing and observe

on three instances: the paper's two-arm and three-arm settings and a ten-arm
instance with power-law head starts. For each we record, every 100 steps, the
error of the estimate, the width and coverage of its 95% interval, the Fisher
information accumulated, and how often the interval lies entirely above 1
("promotion can stick") or entirely at or below 1 ("it cannot").
"""

import time

import numpy as np
from common import plt, save_fig, save_json, series, style

from promo.model import Env, simulate
from promo.policies import ALnETC, NoIncentive, PayForever, WithAlphaEstimate

TRIALS = 500
STEPS = 3000
ALPHAS = [0.8, 1.0, 1.2, 1.5, 2.0]

INSTANCES = {
    "two arms (paper Fig. 2)": dict(mu=[0.3, 0.5], theta=[100, 1], G=1.5, b=1.5),
    "three arms (paper Fig. 4)": dict(mu=[0.2, 0.4, 0.6], theta=[10, 10, 1], G=1.2, b=1.2),
    "ten arms, power-law head starts": dict(mu=list(np.linspace(0.2, 0.6, 10)), theta=list(np.round(200 / np.arange(1, 11) ** 1.2) + 1), G=1.5, b=1.5),
}
SCHEMES = {
    # q is set so large that exploration never ends within STEPS
    "balanced": lambda: ALnETC(1e6, explore_by="reward"),
    "round robin": lambda: ALnETC(1e6, explore_by="pulls"),
    "pay best": lambda: PayForever(),
    "watch": lambda: NoIncentive(),
}


def summarize(trace, alpha):
    """Reduce a recorded trace to per-checkpoint summary statistics."""
    rows = []
    for rec in trace:
        est, lo, hi = rec["estimate"], rec["lo"], rec["hi"]
        rows.append(dict(
            t=rec["t"],
            bias=float(est.mean() - alpha),
            rmse=float(np.sqrt(((est - alpha) ** 2).mean())),
            width=float((hi - lo).mean()),
            coverage=float(((lo <= alpha) & (alpha <= hi)).mean()),
            information=float(rec["information"].mean()),
            says_sticky=float((lo > 1).mean()),
            says_not_sticky=float((hi <= 1).mean()),
        ))
    return rows


SHORT = {"two arms (paper Fig. 2)": "two arms", "three arms (paper Fig. 4)": "three arms", "ten arms, power-law head starts": "ten arms"}


def figures(results):
    """Estimator error by exploration scheme, and detection of alpha > 1."""
    style()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    for ax, iname in zip(axes, INSTANCES):
        for i, sname in enumerate(SCHEMES):
            rows = results[iname][sname]["1.5"]
            ax.plot([r["t"] for r in rows], [r["rmse"] for r in rows], label=sname, markevery=5, **series(i))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(SHORT[iname])
        ax.set_xlabel("choices observed")
    axes[0].set_ylabel(r"RMSE of the estimate (true $\alpha$ = 1.5)")
    axes[0].legend()
    fig.tight_layout()
    save_fig(fig, "03_estimator_rmse")

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    for ax, iname in zip(axes, INSTANCES):
        for i, alpha in enumerate(ALPHAS):
            rows = results[iname]["balanced"][str(alpha)]
            ax.plot([r["t"] for r in rows], [r["says_sticky"] for r in rows], label=rf"$\alpha$ = {alpha}", markevery=5, **series(i))
        ax.set_title(SHORT[iname])
        ax.set_xlabel("choices observed")
    axes[0].set_ylabel("P(95% interval lies above 1)")
    axes[0].legend()
    fig.tight_layout()
    save_fig(fig, "03_estimator_detection")


def main():
    """Run every instance, scheme, and alpha; save results and figures. `figs` redraws from saved results."""
    import json
    import sys

    from common import RESULTS

    if len(sys.argv) > 1 and sys.argv[1] == "figs":
        return figures(json.load(open(RESULTS / "03_estimator.json"))["results"])
    t0 = time.time()
    results = {}
    seed = 0
    for iname, kw in INSTANCES.items():
        results[iname] = {}
        for sname, make in SCHEMES.items():
            results[iname][sname] = {}
            for alpha in ALPHAS:
                seed += 1
                env = Env(alpha=alpha, **kw)
                out = simulate(env, WithAlphaEstimate(make(), record_every=100), STEPS, TRIALS, seed=seed)
                rows = summarize(out["policy_info"]["trace"], alpha)
                results[iname][sname][str(alpha)] = rows
                at = {r["t"]: r for r in rows}
                print(f"{iname[:10]:10s} {sname:11s} alpha={alpha}: rmse@300 {at[300]['rmse']:.3f} @1000 {at[1000]['rmse']:.3f} @3000 {at[3000]['rmse']:.3f} | "
                      f"info@1000 {at[1000]['information']:.1f} | cover@1000 {at[1000]['coverage']:.2f} | sticky@1000 {at[1000]['says_sticky']:.2f} not {at[1000]['says_not_sticky']:.2f}")
        print(iname, "done", round(time.time() - t0), "s")
    save_json("03_estimator", dict(trials=TRIALS, steps=STEPS, results=results))

    figures(results)
    print("total", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
