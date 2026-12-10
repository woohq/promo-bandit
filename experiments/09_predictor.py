"""How well the race model predicts the unpaid phase, from a given state.

Two predictions are checked against simulation, on states that payments
could leave behind:

  a  regret over the rest of the horizon (promo.theory.fluid_regret), on
     decided states, close races, three arms, and ten arms;
  b  the probability that the best arm wins (promo.theory.win_probability)
     with three and ten arms, where the formula takes the worst pairwise
     matchup and is therefore an upper bound.

A state is given as stocks x = S + theta, so each case is simulated as an
unpaid process whose head starts are those stocks.
"""

import time

import numpy as np
from common import mean_se, prop_se, save_json

from promo.model import Env, simulate
from promo.policies import NoIncentive
from promo.race import eventual_winner
from promo.theory import fluid_regret, win_probability

TRIALS = 1000
MU10 = np.linspace(0.2, 0.6, 10)
X10 = np.round(200 / np.arange(1, 11) ** 1.2) + 1


def ten(best_stock):
    """Ten-arm stocks with the best arm (last) raised to best_stock."""
    x = X10.copy()
    x[-1] = best_stock
    return x


def part_a():
    """Predicted against simulated regret."""
    two, three = [0.3, 0.5], [0.2, 0.4, 0.6]
    cases = [
        ("2 arms, decided", two, [249, 150], 1.5, 19200),
        ("2 arms, decided", two, [449, 300], 1.5, 19000),
        ("2 arms, decided, short", two, [449, 450], 1.5, 3000),
        ("2 arms, decided, long", two, [449, 300], 1.5, 100000),
        ("2 arms, decided, alpha 2", two, [250, 190], 2.0, 19000),
        ("2 arms, decided, alpha 1.2", two, [200, 60], 1.2, 19000),
        ("2 arms, close", two, [449, 180], 1.5, 19000),
        ("2 arms, close", two, [449, 170], 1.5, 19000),
        ("2 arms, close", two, [449, 162], 1.5, 19000),
        ("2 arms, close", two, [449, 150], 1.5, 19000),
        ("3 arms, decided", three, [300, 300, 250], 1.5, 18000),
        ("3 arms, close", three, [300, 300, 140], 1.5, 18000),
        ("10 arms, decided", MU10, ten(400), 1.5, 50000),
        ("10 arms, decided", MU10, ten(200), 1.5, 50000),
        ("10 arms, close", MU10, ten(100), 1.5, 50000),
    ]
    rows = []
    for i, (label, mu, x, alpha, T) in enumerate(cases):
        x = np.asarray(x, dtype=float)
        env = Env(mu, x, alpha=alpha, G=1.5, b=1.5)
        sim, se = mean_se(simulate(env, NoIncentive(), T, TRIALS, seed=9000 + i)["regret"])
        zero = np.zeros((1, env.m))
        pred = float(fluid_regret(zero, x, env.mu, alpha, T)[0])
        pwin = float(win_probability(zero, x, env.mu, alpha, env.best)[0])
        rows.append(dict(label=label, mu=mu, stocks=x, alpha=alpha, T=T, simulated=sim, simulated_se=se, predicted=pred, win_probability=pwin))
        print(f"a: {label:30s} stocks {str(np.round(x).astype(int).tolist()):42s} T {T:6d}  simulated {sim:7.0f} +- {se:3.0f}  predicted {pred:7.0f}  ({100 * (pred / sim - 1):+5.1f}%)  P(best wins) {pwin:.3f}", flush=True)
    return rows


def part_b():
    """Predicted against simulated probability that the best arm wins."""
    three = [0.2, 0.4, 0.6]
    cases = [("3 arms, one main rival", three, [50, 300, s], 1.5) for s in (120, 135, 150, 170)]
    cases += [("3 arms, two equal rivals", three, [300, 300, s], 1.5) for s in (120, 135, 150, 170)]
    cases += [("3 arms, two equal rivals, alpha 2", three, [300, 300, s], 2.0) for s in (185, 200, 215)]
    cases += [("10 arms", MU10, ten(s), 1.5) for s in (16, 20, 24, 30)]
    rows = []
    for i, (label, mu, x, alpha) in enumerate(cases):
        x = np.asarray(x, dtype=float)
        env = Env(mu, x, alpha=alpha, G=1.5, b=1.5)
        n = 4000
        winner = eventual_winner(env, np.zeros((n, env.m)), np.random.default_rng(9500 + i))
        sim = float((winner == env.best).mean())
        pred = float(win_probability(np.zeros((1, env.m)), x, env.mu, alpha, env.best)[0])
        rows.append(dict(label=label, mu=mu, stocks=x, alpha=alpha, simulated=sim, simulated_se=prop_se(sim, n), predicted=pred))
        print(f"b: {label:38s} best arm's stock {x[-1]:4.0f}  simulated {sim:.3f} +- {prop_se(sim, n):.3f}  predicted {pred:.3f}", flush=True)
    return rows


def main():
    """Run both parts and save the results."""
    t0 = time.time()
    a = part_a()
    b = part_b()
    save_json("09_predictor", dict(trials=TRIALS, a=a, b=b))
    print("total", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
