"""Weak and strong feedback with ten arms: does the policy recognize the regime?

For alpha below, at, and above 1 on the ten-arm power-law instance, compare
no incentive, UCB-List, and LearnAndRace on payment, regret, the best arm's
share of the last tenth of pulls, and how often LearnAndRace declines to pay
because its interval for alpha lies at or below 1.
"""

import importlib
import time

import numpy as np
from common import save_json

from promo.model import Env
from promo.policies import LearnAndRace, NoIncentive, UCBList

evaluate = importlib.import_module("04_policy").evaluate


def main():
    """Run the regime sweep and save it."""
    t0 = time.time()
    mu = np.linspace(0.2, 0.6, 10)
    theta = np.round(200 / np.arange(1, 11) ** 1.2) + 1
    T, trials = 60000, 200
    out = {}
    for i, alpha in enumerate([0.6, 0.8, 1.0, 1.2, 1.5]):
        env = Env(mu, theta, alpha=alpha, G=1.5, b=1.5)
        out[str(alpha)] = {}
        for j, (name, make) in enumerate({"No incentive": NoIncentive, "UCB-List": UCBList, "LearnAndRace": lambda: LearnAndRace(0.05)}.items()):
            row = evaluate(env, make(), T, 700 + 10 * i + j, trials)
            out[str(alpha)][name] = row
            extra = f"  alpha_hat {row['alpha_hat']:.2f} [{row['alpha_lo']:.2f}, {row['alpha_hi']:.2f}] declined {row['declined']:.2f}" if "alpha_hat" in row else ""
            succ = f" success {row['success']:.2f}" if "success" in row else ""
            print(f"alpha={alpha} {name:13s} regret {row['regret']:7.0f} payment {row['payment']:7.0f} stop {row['stop_time']:6.0f} best share {row['best_share_last_tenth']:.2f}{succ}{extra}", flush=True)
    save_json("06_regimes", dict(T=T, trials=trials, mu=mu, theta=theta, results=out))
    print("total", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
