"""How payment grows with the number of arms.

Instances: m arms, the best with mean 0.6 and the rest uniform on
[0.15, 0.45]; head starts 500 / k**1.2 + 1 assigned at random, so the best
arm is usually far behind. Horizon 6000 m. For each m the script reports
success, regret, and payment, and splits the payment into what was spent
before one arm was chosen (exploration) and after (the push).
"""

import time

import numpy as np
from common import combined, plt, save_fig, save_json, series, style

from promo.model import Env
from promo.policies import LearnAndRace, OracleRace, UCBList

evaluate = __import__("04_policy").evaluate

SIZES = (5, 10, 20, 50)
PRICE = 0.1


def instance(m, rng):
    """Random m-arm instance; the best arm is the last one."""
    mu = np.append(rng.uniform(0.15, 0.45, m - 1), 0.6)
    theta = rng.permutation(np.round(500 / np.arange(1, m + 1) ** 1.2) + 1)
    return mu, theta


def main():
    """Run every size and save results and the figure."""
    t0 = time.time()
    rng = np.random.default_rng(2026)
    res = {}
    for i, m in enumerate(SIZES):
        mu, theta = instance(m, rng)
        env = Env(mu, theta, alpha=1.5, G=1.5, b=1.5)
        T = 6000 * m
        trials = 300 if m <= 10 else (200 if m == 20 else 100)
        le = 1 if m <= 5 else 5
        pol = {
            "UCB-List": lambda: UCBList(),
            "UCB-List + stock dominance": lambda: UCBList(dominance="stock"),
            "LearnAndRace": lambda: LearnAndRace(0.05, like_every=le),
            f"LearnAndRace priced {PRICE}": lambda: LearnAndRace(0.05, like_every=le, price=PRICE),
            f"OracleRace priced {PRICE}": lambda: OracleRace(0.05, price=PRICE),
            "OracleRace": lambda: OracleRace(0.05),
            "OracleRace + share": lambda: OracleRace(0.05, min_share=0.5),
        }
        res[str(m)] = dict(mu=mu, theta=theta, T=T, trials=trials, rows={})
        print(f"m={m}  T={T}  trials={trials}  best arm head start {theta[-1]:.0f}, largest {theta.max():.0f}", flush=True)
        for j, (pname, make) in enumerate(pol.items()):
            row = evaluate(env, make(), T, seed=80000 + 100 * i + j, trials=trials)
            res[str(m)]["rows"][pname] = row
            print(f"   {pname:28s} success {row['success']:.3f}  regret {row['regret']:7.0f}  payment {row['payment']:7.0f}  J@{PRICE} {combined(row, PRICE)[0]:7.0f} +- {combined(row, PRICE)[1]:.0f}  stop {row['stop_time']:7.0f}", flush=True)
    save_json("08_scaling", dict(price=PRICE, sizes=SIZES, results=res))

    style()
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6))
    names = list(res[str(SIZES[0])]["rows"])
    for k, pname in enumerate(names):
        rows = [res[str(m)]["rows"][pname] for m in SIZES]
        axes[0].plot(SIZES, [r["payment"] for r in rows], label=pname, **series(k))
        axes[1].plot(SIZES, [r["regret"] for r in rows], label=pname, **series(k))
        axes[2].plot(SIZES, [r["success"] for r in rows], label=pname, **series(k))
    for ax, yl in zip(axes, ("mean total payment", "mean regret", "P(best arm wins)")):
        ax.set_xscale("log")
        ax.set_xticks(SIZES, [str(s) for s in SIZES])
        ax.set_xlabel("number of arms")
        ax.set_ylabel(yl)
    axes[0].set_yscale("log")
    axes[1].set_yscale("log")
    axes[2].legend(fontsize=6.5)
    fig.tight_layout()
    save_fig(fig, "08_scaling")
    print("total", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
