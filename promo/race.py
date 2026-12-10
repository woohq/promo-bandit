"""Event-driven simulation of the unpaid phase.

After payments stop the only thing that changes preferences is a reward, so
the unpaid process can be advanced one *reward* at a time. From stocks x the
next reward goes to arm i with probability

    mu_i * F(x_i) / sum_j mu_j * F(x_j),

which is the jump chain of the exponential embedding in `promo.theory`. This
skips every unrewarded pull and lets us follow a trial until its outcome is
no longer in doubt, however long that takes in user steps.
"""

from __future__ import annotations

import numpy as np

from .model import Env, sample_arms
from .theory import win_probability


def eventual_winner(env: Env, S: np.ndarray, rng: np.random.Generator, certainty: float = 1e-9, max_rewards: int = 2_000_000) -> np.ndarray:
    """Follow the unpaid process from reward counts S until one arm is sure to win.

    A trial is declared decided when the normal-approximation win probability
    of its current leader (the arm with the smallest mean explosion time)
    exceeds 1 - certainty. Requires alpha > 1 and the default power-law
    feedback. Returns the winning arm per trial, shape (trials,); a trial that
    is still undecided after max_rewards rewards reports its current leader.

    S: reward counts when payments stopped, shape (trials, m). Not modified.
    """
    if env.alpha <= 1 or env.feedback is not None:
        raise ValueError("eventual_winner needs power-law feedback with alpha > 1")
    S = np.array(S, dtype=float)
    winner = np.full(S.shape[0], -1)
    live = np.arange(S.shape[0])
    step = 0
    while len(live) and step < max_rewards:
        if step % 64 == 0:
            x = S[live] + env.theta
            leader = (x ** (env.alpha - 1) * env.mu).argmax(axis=1)
            sure = win_probability(S[live], env.theta, env.mu, env.alpha, leader) > 1 - certainty
            winner[live[sure]] = leader[sure]
            live = live[~sure]
            if not len(live):
                break
        w = env.weights(S[live]) * env.mu
        arm = sample_arms(w / w.sum(axis=1, keepdims=True), rng)
        S[live, arm] += 1
        step += 1
    if len(live):
        x = S[live] + env.theta
        winner[live] = (x ** (env.alpha - 1) * env.mu).argmax(axis=1)
    return winner
