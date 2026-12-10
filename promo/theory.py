"""Predictions for the unpaid process from the exponential embedding.

Once payments stop, the paper's Lemma 1 embeds the process in continuous time:
arm i waits an independent Exponential(mu_i * F(k + theta_i)) time for its
(k+1)-th reward. With F(x) = x**alpha and alpha > 1 the total time arm i needs
to collect infinitely many rewards, its *explosion time*, is finite, and the
arm with the smallest explosion time is the one that ends up with the monopoly.

For an arm with current stock x = S + theta the remaining explosion time is

    E_i = sum_{k >= 0} Exp(mu_i * (x + k)**alpha),

a sum of independent exponentials with

    mean      zeta(alpha, x) / mu_i
    variance  zeta(2 alpha, x) / mu_i**2

where zeta(s, x) = sum_{k >= 0} (x + k)**(-s) is the Hurwitz zeta function.
For large x, zeta(s, x) is close to x**(1 - s) / (s - 1), which gives the
rule of thumb used in the text: the better arm b beats a worse arm a when its
stock exceeds a fraction rho = (mu_a / mu_b)**(1 / (alpha - 1)) of a's stock.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr, zeta


def explosion_mean(x, mu, alpha):
    """Mean remaining explosion time of an arm with stock x and mean reward mu."""
    return zeta(alpha, x) / mu


def explosion_var(x, mu, alpha):
    """Variance of the remaining explosion time of an arm with stock x."""
    return zeta(2 * alpha, x) / mu**2


def catch_up_fraction(mu_worse, mu_better, alpha):
    """Fraction rho of the worse arm's stock the better arm must reach to be favored.

    Large-stock approximation: the better arm has the smaller mean explosion
    time once x_better > rho * x_worse, with rho = (mu_worse/mu_better)**(1/(alpha-1)).
    """
    return (np.asarray(mu_worse) / np.asarray(mu_better)) ** (1.0 / (alpha - 1.0))


def critical_reward_count(mu_better, mu_worse, theta_better, theta_worse, alpha):
    """Reward count n at which two arms with equal reward n are evenly matched.

    Solves mu_b * (n + theta_b)**(alpha-1) = mu_w * (n + theta_w)**(alpha-1), the
    large-stock condition for equal mean explosion times. If both arms hold n
    rewards when payments stop, the better arm is favored only for n above this.
    """
    r = (mu_better / mu_worse) ** (1.0 / (alpha - 1.0))
    return (theta_worse - r * theta_better) / (r - 1.0)


def win_probability(S, theta, mu, alpha, arm):
    """Probability that `arm` ends with the monopoly, from stocks S + theta.

    Normal approximation to each explosion time. With two arms this is
    Phi((M_other - M_arm) / sqrt(V_arm + V_other)). With more arms it returns
    the minimum over rivals of the pairwise win probability, which is an upper
    bound on the true probability and close to it when one rival is the main
    threat.

    S: reward counts, shape (..., m). arm: int or array of shape (...,).
    """
    S = np.asarray(S, dtype=float)
    x = S + theta
    M = explosion_mean(x, mu, alpha)
    V = explosion_var(x, mu, alpha)
    arm = np.broadcast_to(np.asarray(arm), S.shape[:-1])[..., None]
    Ma = np.take_along_axis(M, arm, axis=-1)
    Va = np.take_along_axis(V, arm, axis=-1)
    z = (M - Ma) / np.sqrt(V + Va)
    np.put_along_axis(z, arm, np.inf, axis=-1)
    return ndtr(z.min(axis=-1))


def win_probability_mc(S, theta, mu, alpha, arm, rng, draws=20000, head=400):
    """Monte Carlo estimate of the probability that `arm` wins, for one state.

    Draws each arm's explosion time as the exact sum of its next `head`
    exponential waits plus a normal approximation to the (tiny) remainder.
    S: reward counts of shape (m,). Returns a float.
    """
    S = np.asarray(S, dtype=float)
    mu = np.asarray(mu, dtype=float)
    x = S + np.asarray(theta, dtype=float)
    k = np.arange(head)
    rates = mu[:, None] * (x[:, None] + k[None, :]) ** alpha  # (m, head)
    waits = rng.exponential(1.0, size=(draws,) + rates.shape) / rates
    total = waits.sum(axis=2)
    tail_mean = explosion_mean(x + head, mu, alpha)
    tail_sd = np.sqrt(explosion_var(x + head, mu, alpha))
    total += tail_mean + tail_sd * rng.standard_normal((draws, len(x)))
    return float((total.argmin(axis=1) == arm).mean())


def fluid_regret(S, theta, mu, alpha, steps):
    """Predicted regret over the next `steps` unpaid steps, from stocks S + theta.

    In the embedding's clock tau the mean path of arm i solves
    dx_i/dtau = mu_i x_i**alpha, so x_i(tau) = (c_i (A_i - tau))**(-1/(alpha-1))
    with c_i = (alpha - 1) mu_i and A_i = x_i(0)**(1-alpha) / c_i the arm's
    (mean-path) explosion time. One real step is one pull, and arm i is pulled
    (x_i(tau) - x_i(0)) / mu_i times by tau, so real time is
    t(tau) = sum_i (x_i(tau) - x_i(0)) / mu_i. The function finds the tau at
    which t(tau) = steps, by bisection on the leading arm's stock, and returns
    sum_i pulls_i * (max mu - mu_i).

    This is the fluid limit: it ignores the chance that the arm with the
    larger mean explosion time wins, so it is meant for states where the race
    is already decided. Requires alpha > 1.

    S: (k, m). mu: (m,) or (k, m). alpha: scalar or (k,). steps: scalar or (k,).
    Returns shape (k,).
    """
    x0 = np.asarray(S, dtype=float) + theta
    k, m = x0.shape
    mu = np.broadcast_to(np.asarray(mu, dtype=float), (k, m))
    alpha = np.broadcast_to(np.asarray(alpha, dtype=float), (k,))[:, None]
    steps = np.broadcast_to(np.asarray(steps, dtype=float), (k,))[:, None]
    c = (alpha - 1.0) * mu
    A = x0 ** (1.0 - alpha) / c
    w = A.argmin(axis=1)[:, None]
    Aw = np.take_along_axis(A, w, axis=1)
    cw = np.take_along_axis(c, w, axis=1)
    xw0 = np.take_along_axis(x0, w, axis=1)
    muw = np.take_along_axis(mu, w, axis=1)

    def pulls(xw):
        """Pulls of every arm by the time the leading arm's stock is xw."""
        left = A - Aw + xw ** (1.0 - alpha) / cw  # A_i - tau
        return ((c * left) ** (-1.0 / (alpha - 1.0)) - x0) / mu

    lo = np.log(xw0)
    hi = np.log(xw0 + muw * steps + 1.0)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        over = pulls(np.exp(mid)).sum(axis=1, keepdims=True) > steps
        hi = np.where(over, mid, hi)
        lo = np.where(over, lo, mid)
    n = pulls(np.exp(0.5 * (lo + hi)))
    return (n * (mu.max(axis=1, keepdims=True) - mu)).sum(axis=1)


def paid_span(S, theta, mu, alpha, arm, G, span, sub: int = 25):
    """Mean path of a paid span: stocks after paying for `arm` for `span` steps, and the regret in it.

    While arm a is paid, it is chosen with probability (lam_a + G) / (1 + G)
    and every other arm with lam_i / (1 + G). The path is integrated with
    Euler steps of `sub` real steps. Shapes as in fluid_regret; arm: (k,);
    span: scalar or (k,). Returns (S_after, regret), shapes (k, m) and (k,).
    """
    S = np.array(S, dtype=float)
    k, m = S.shape
    rows = np.arange(k)
    mu = np.broadcast_to(np.asarray(mu, dtype=float), (k, m))
    alpha = np.broadcast_to(np.asarray(alpha, dtype=float), (k,))[:, None]
    left = np.broadcast_to(np.asarray(span, dtype=float), (k,)).copy()
    gap = mu.max(axis=1, keepdims=True) - mu
    regret = np.zeros(k)
    while (left > 0).any():
        h = np.minimum(left, sub)
        z = alpha * np.log(S + theta)
        lam = np.exp(z - z.max(axis=1, keepdims=True))
        p = lam / lam.sum(axis=1, keepdims=True) / (1.0 + G)
        p[rows, arm] += G / (1.0 + G)
        n = p * h[:, None]
        S += mu * n
        regret += (n * gap).sum(axis=1)
        left -= h
    return S, regret
