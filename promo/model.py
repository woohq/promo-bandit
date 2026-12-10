"""The incentivized bandit environment with self-reinforcing preferences.

Model of Zhou, Liu, Dong, Deng (ICML 2021). There are m arms (products). Arm a
pays a Bernoulli(mu[a]) reward. A user arriving at step t picks arm a with
probability

    lam[a] = F(S[a] + theta[a]) / sum_i F(S[i] + theta[i]),

where S[a] is the reward arm a has produced so far, theta[a] > 0 is its initial
bias (head start), and F is an increasing feedback function, by default
F(x) = x**alpha. We call x[a] = S[a] + theta[a] the *stock* of arm a.

The agent cannot pull arms. It can offer a payment on one arm, which changes the
choice probabilities to

    (lam[a] + G) / (1 + G)   for the paid arm,
    lam[i] / (1 + G)         for every other arm,

where G is the normalized incentive impact (the paper's G(b, t), a constant in
all of its experiments). Each paid step costs b.

Everything is vectorized over independent trials: state arrays have shape
(trials, m).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class Env:
    """Parameters of one bandit instance.

    mu:     mean reward of each arm, shape (m,).
    theta:  initial bias of each arm, shape (m,), all positive.
    alpha:  exponent of the default feedback function F(x) = x**alpha.
    G:      normalized incentive impact of a payment.
    b:      cost of one paid step.
    feedback: optional replacement for F, mapping stocks to positive weights.
              Used only to test what happens when the power law is wrong.
    """

    mu: np.ndarray
    theta: np.ndarray
    alpha: float = 1.5
    G: float = 1.5
    b: float = 1.5
    feedback: Callable[[np.ndarray], np.ndarray] | None = field(default=None, repr=False)

    def __post_init__(self):
        """Coerce inputs to float arrays and validate them."""
        self.mu = np.asarray(self.mu, dtype=float)
        self.theta = np.asarray(self.theta, dtype=float)
        if self.mu.shape != self.theta.shape or self.mu.ndim != 1:
            raise ValueError("mu and theta must be 1-D arrays of the same length")
        if np.any(self.theta <= 0) or np.any(self.mu <= 0) or np.any(self.mu > 1):
            raise ValueError("need theta > 0 and 0 < mu <= 1")

    @property
    def m(self) -> int:
        """Number of arms."""
        return len(self.mu)

    @property
    def best(self) -> int:
        """Index of the arm with the largest mean reward."""
        return int(np.argmax(self.mu))

    def weights(self, S: np.ndarray) -> np.ndarray:
        """Feedback weights F(S + theta) for reward counts S of shape (..., m)."""
        x = S + self.theta
        return x**self.alpha if self.feedback is None else self.feedback(x)

    def preferences(self, S: np.ndarray) -> np.ndarray:
        """Unpaid choice probabilities lam for reward counts S of shape (..., m)."""
        w = self.weights(S)
        return w / w.sum(axis=-1, keepdims=True)


def choice_probabilities(lam: np.ndarray, target: np.ndarray, pay: np.ndarray, G: float) -> np.ndarray:
    """Choice probabilities after an optional payment.

    lam:    unpaid probabilities, shape (trials, m).
    target: arm the agent would pay for in each trial, shape (trials,).
    pay:    whether a payment is offered in each trial, shape (trials,) bool.
    Returns an array of shape (trials, m) whose rows sum to one.
    """
    rows = np.arange(lam.shape[0])
    paid = lam / (1.0 + G)
    paid[rows, target] += G / (1.0 + G)
    return np.where(pay[:, None], paid, lam)


def sample_arms(p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw one arm per trial from the rows of p (inverse-CDF sampling)."""
    c = np.cumsum(p, axis=1)
    u = rng.random(p.shape[0]) * c[:, -1]
    return np.minimum((u[:, None] > c).sum(axis=1), p.shape[1] - 1)


def simulate(env: Env, policy, T: int, trials: int, seed: int = 0, checkpoints=None, policy_horizon: int | None = None) -> dict:
    """Run `trials` independent copies of the process for T steps under `policy`.

    The policy object follows the interface in `promo.policies.Policy`: it is
    reset with (env, T, trials), asked each step which arm to pay for and
    whether to pay, and told what happened.

    checkpoints: optional increasing list of step counts at which to record
        cumulative regret and payment (after that many steps).
    policy_horizon: the horizon the policy is told about, if different from the
        number of steps simulated. Used to stop a run early once payments have
        ended and hand the state to the event-driven race.

    Returns a dict with per-trial arrays:
        regret      cumulative pseudo-regret, sum over steps of mu* - mu[arm]
        payment     total payment
        paid_steps  number of paid steps
        stop_time   first step with no payment that is followed by no payment
                    (T if the policy paid until the end)
        regret_at_stop  regret accumulated before stop_time
        S, N        final reward and pull counts, shape (trials, m)
        S_stop      reward counts at stop_time, shape (trials, m)
        tail_pulls  pulls of each arm during the last 10% of steps
    plus `policy_info` (whatever the policy exposes) and, if requested,
    `checkpoint_regret` and `checkpoint_payment` of shape (len(checkpoints), trials).
    """
    rng = np.random.default_rng(seed)
    m, mu, best = env.m, env.mu, env.best
    rows = np.arange(trials)
    S = np.zeros((trials, m))
    N = np.zeros((trials, m))
    regret = np.zeros(trials)
    paid_steps = np.zeros(trials)
    last_paid = np.full(trials, -1)
    regret_trace_at_last_paid = np.zeros(trials)
    S_stop = np.zeros((trials, m))
    tail_pulls = np.zeros((trials, m))
    tail_start = T - max(T // 10, 1)
    cps = list(checkpoints) if checkpoints is not None else []
    cp_regret, cp_payment = [], []

    policy.reset(env, policy_horizon or T, trials)
    for t in range(T):
        target, pay = policy.act(t, S, N)
        lam = env.preferences(S)
        p = choice_probabilities(lam, target, pay, env.G)
        arm = sample_arms(p, rng)
        reward = rng.random(trials) < mu[arm]
        policy.observe(t, S, N, target, pay, arm, reward)

        N[rows, arm] += 1
        S[rows, arm] += reward
        regret += mu[best] - mu[arm]
        paid_steps += pay
        if pay.any():
            last_paid[pay] = t
            regret_trace_at_last_paid[pay] = regret[pay]
            S_stop[pay] = S[pay]
        if t >= tail_start:
            tail_pulls[rows, arm] += 1
        if cps and t + 1 == cps[len(cp_regret)]:
            cp_regret.append(regret.copy())
            cp_payment.append(paid_steps * env.b)
            if len(cp_regret) == len(cps):
                cps = []

    out = dict(
        regret=regret,
        payment=paid_steps * env.b,
        paid_steps=paid_steps,
        stop_time=last_paid + 1,
        regret_at_stop=regret_trace_at_last_paid,
        S=S,
        N=N,
        S_stop=S_stop,
        tail_pulls=tail_pulls,
        policy_info=policy.info(),
    )
    if cp_regret:
        out["checkpoint_regret"] = np.array(cp_regret)
        out["checkpoint_payment"] = np.array(cp_payment)
    return out
