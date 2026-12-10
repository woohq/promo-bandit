"""Stress inputs: many arms, small quality gaps, the wrong feedback model, long horizons.

  a  ten arms with power-law head starts, the best arm the least known
  b  twenty arms, power-law head starts paired with quality at random
  c  two arms with a small quality gap
  d  feedback that is not a pure power law (the policy's model is wrong)
  e  the same hard two-arm instance at three horizons

Success is the probability that the best arm ends with the monopoly where
that is defined (power-law feedback, alpha > 1). For the misspecified cases it
is replaced by the best arm's share of the last tenth of pulls.
"""

import importlib
import time

import numpy as np
from common import save_json

from promo.model import Env
from promo.policies import ALnETC, LearnAndRace, OracleRace, UCBList

evaluate = importlib.import_module("04_policy").evaluate


def policy_set(q, like_every=1):
    """The policies run on every stress instance."""
    return {
        "ALnETC": lambda: ALnETC(q),
        "UCB-List": lambda: UCBList(),
        "UCB-List + stock dominance": lambda: UCBList(dominance="stock"),
        "LearnAndRace": lambda: LearnAndRace(0.05, like_every=like_every),
        "LearnAndRace + share": lambda: LearnAndRace(0.05, min_share=0.5, like_every=like_every),
        "OracleRace + share": lambda: OracleRace(0.05, min_share=0.5),
    }


def paper_q(mu):
    """The smallest q allowed by the paper's Theorem 3: 2 max_{a != best} mu_a / gap_min**2."""
    mu = np.sort(np.asarray(mu))
    return float(2 * mu[-2] / (mu[-1] - mu[-2]) ** 2)


def run(label, env, T, q, trials, seed, like_every=1):
    """Evaluate the policy set on one instance and print one line per policy."""
    print(f"{label}  (T={T}, q={q:.0f}, trials={trials})", flush=True)
    res = {}
    for j, (pname, make) in enumerate(policy_set(q, like_every).items()):
        row = evaluate(env, make(), T, seed + j, trials)
        res[pname] = row
        succ = f"success {row['success']:.3f}" if "success" in row else f"best share {row['best_share_last_tenth']:.2f}"
        extra = f"  alpha_hat {row['alpha_hat']:.2f} [{row['alpha_lo']:.2f}, {row['alpha_hi']:.2f}] declined {row['declined']:.2f}" if "alpha_hat" in row else ""
        print(f"   {pname:28s} {succ}  chose best {row.get('chose_best', float('nan')):.2f}  regret {row['regret']:8.0f}  payment {row['payment']:8.0f}  still paying {row['still_paying_at_T']:.2f}{extra}", flush=True)
    return res


def main():
    """Run every stress instance and save the results."""
    t0 = time.time()
    out = {}

    mu10 = np.linspace(0.2, 0.6, 10)
    theta10 = np.round(200 / np.arange(1, 11) ** 1.2) + 1  # best arm (last) has the smallest head start
    for alpha in (1.5, 2.0):
        env = Env(mu10, theta10, alpha=alpha, G=1.5, b=1.5)
        out[f"a_alpha{alpha}"] = run(f"a: ten arms, power-law head starts, alpha {alpha}", env, 60000, paper_q(mu10), 300, 100)
    print("a", round(time.time() - t0), "s", flush=True)

    rng = np.random.default_rng(2026)
    mu20 = np.append(rng.uniform(0.15, 0.45, 19), 0.6)
    theta20 = rng.permutation(np.round(500 / np.arange(1, 21) ** 1.2) + 1)
    env = Env(mu20, theta20, alpha=1.5, G=1.5, b=1.5)
    out["b"] = run("b: twenty arms, random pairing", env, 120000, paper_q(mu20), 200, 200, like_every=5)
    out["b_instance"] = dict(mu=mu20, theta=theta20)
    print("b", round(time.time() - t0), "s", flush=True)

    env = Env([0.45, 0.5], [100, 1], alpha=1.5, G=1.5, b=1.5)
    out["c"] = run("c: small gap (0.45 against 0.5), head start 100", env, 300000, paper_q([0.45, 0.5]), 200, 300, like_every=5)
    print("c", round(time.time() - t0), "s", flush=True)

    wrong = {
        "x^1.5 * ln(e + x)": lambda x: x**1.5 * np.log(np.e + x),
        "x^2 / (1 + x/500)": lambda x: x**2 / (1 + x / 500),
    }
    for k, (name, f) in enumerate(wrong.items()):
        env = Env([0.3, 0.5], [300, 1], alpha=1.5, G=1.5, b=1.5, feedback=f)
        out[f"d_{k}"] = run(f"d: feedback {name}, head start 300", env, 100000, 15, 300, 400 + 10 * k)
    print("d", round(time.time() - t0), "s", flush=True)

    for T in (5000, 20000, 100000, 1000000):
        env = Env([0.3, 0.5], [300, 1], alpha=1.5, G=1.5, b=1.5)
        trials = 1000 if T <= 100000 else 100
        out[f"e_T{T}"] = run(f"e: head start 300 at horizon {T}", env, T, 15, trials, 500 + T % 97)
    print("total", round(time.time() - t0), "s", flush=True)
    save_json("05_stress", out)


if __name__ == "__main__":
    main()
