"""Estimating the feedback exponent alpha from the choices users make.

With F(x) = x**alpha, a user facing stocks x picks arm a with probability
lam_a(alpha) = x_a**alpha / sum_i x_i**alpha: a multinomial logit in the
single covariate log x with coefficient alpha. The platform sees the stocks
(it knows the initial biases and has counted the rewards) and sees each choice,
so alpha has an ordinary likelihood. A payment on a known arm with known
impact G only changes the choice probabilities to the mixture
(lam_a + G * 1[a paid]) / (1 + G), which is still a known function of alpha.

The estimator keeps the log-likelihood on a fixed grid of alpha values and
adds one term per observed choice. That makes it an online estimator with no
optimizer to tune, and the likelihood-ratio confidence interval can be read
straight off the grid.

How much one choice says about alpha is its Fisher information. Without
payment it equals the variance of log x under lam: choices are informative
only when the arms' stocks differ. `step_information` computes it so that
exploration schemes can be compared by the information they generate.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2

DEFAULT_GRID = np.round(np.arange(0.2, 4.0001, 0.025), 6)


def _logit_probs(logx: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Choice probabilities for every alpha on the grid.

    logx: log stocks, shape (trials, m). Returns shape (trials, len(grid), m).
    """
    z = grid[None, :, None] * logx[:, None, :]
    z -= z.max(axis=2, keepdims=True)
    w = np.exp(z)
    return w / w.sum(axis=2, keepdims=True)


class AlphaLikelihood:
    """Online grid likelihood for alpha, vectorized over trials."""

    def __init__(self, trials: int, G: float, grid: np.ndarray = DEFAULT_GRID, use_paid: bool = True):
        """G is the incentive impact; use_paid=False ignores paid steps (for when G is not trusted)."""
        self.grid = np.asarray(grid, dtype=float)
        self.G, self.use_paid = G, use_paid
        self.ll = np.zeros((trials, len(self.grid)))
        self.count = np.zeros(trials)
        self.rows = np.arange(trials)

    def update(self, stocks: np.ndarray, arm: np.ndarray, target: np.ndarray, pay: np.ndarray, mask: np.ndarray | None = None) -> None:
        """Add one observed choice per trial.

        stocks: S + theta before the choice, shape (trials, m).
        arm:    the arm the user chose. target, pay: the payment in force.
        mask:   optional bool array; trials where it is False are skipped.
        """
        use = np.ones(len(arm), dtype=bool) if mask is None else mask.copy()
        if not self.use_paid:
            use &= ~pay
        if not use.any():
            return
        idx = np.flatnonzero(use)
        lam = _logit_probs(np.log(stocks[idx]), self.grid)
        chosen = lam[np.arange(len(idx)), :, arm[idx]]
        paid = pay[idx][:, None]
        hit = (arm[idx] == target[idx])[:, None]
        p = np.where(paid, (chosen + self.G * hit) / (1 + self.G), chosen)
        self.ll[idx] += np.log(np.maximum(p, 1e-300))
        self.count[idx] += 1

    def estimate(self) -> np.ndarray:
        """Maximum-likelihood alpha per trial (grid argmax, refined by a parabola through its neighbors)."""
        k = self.ll.argmax(axis=1)
        est = self.grid[k].copy()
        inner = (k > 0) & (k < len(self.grid) - 1)
        r, ki = self.rows[inner], k[inner]
        l0, l1, l2 = self.ll[r, ki - 1], self.ll[r, ki], self.ll[r, ki + 1]
        denom = l0 - 2 * l1 + l2
        shift = np.where(denom < 0, 0.5 * (l0 - l2) / np.where(denom < 0, denom, -1.0), 0.0)
        est[inner] += np.clip(shift, -0.5, 0.5) * (self.grid[1] - self.grid[0])
        return est

    def interval(self, level: float = 0.95, anytime: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Likelihood-ratio confidence interval per trial.

        The interval is every grid alpha whose log-likelihood is within
        chi2(1, level) / 2 of the maximum. An end that runs off the grid is
        reported as the grid's end.

        anytime=True widens the allowance to ln(K / (1 - level)) for a grid of
        K points. The average over the grid of the likelihood ratios against
        the true alpha is a nonnegative martingale with mean one, so by
        Ville's inequality it ever exceeds 1 / (1 - level) with probability at
        most 1 - level; the largest ratio is at most K times that average.
        The resulting interval is therefore valid at every step at once (for a
        true alpha on the grid), which is what a rule that looks at the data
        repeatedly needs.
        """
        if anytime:
            drop = np.log(len(self.grid) / (1 - level))
        else:
            drop = 0.5 * chi2.ppf(level, 1)
        cut = self.ll.max(axis=1, keepdims=True) - drop
        ok = self.ll >= cut
        lo = self.grid[ok.argmax(axis=1)]
        hi = self.grid[len(self.grid) - 1 - ok[:, ::-1].argmax(axis=1)]
        return lo, hi


def step_information(stocks: np.ndarray, alpha: float, target: np.ndarray | None = None, pay: np.ndarray | None = None, G: float = 0.0) -> np.ndarray:
    """Fisher information about alpha carried by one choice, per trial.

    Unpaid: Var_lam(log x). Paid on `target` with impact G: the same quantity
    for the mixture probabilities p_a = (lam_a + G 1[a = target]) / (1 + G),
    namely sum_a (dp_a/dalpha)**2 / p_a with dp_a/dalpha =
    lam_a (log x_a - E_lam log x) / (1 + G).
    """
    logx = np.log(stocks)
    z = alpha * logx
    z -= z.max(axis=1, keepdims=True)
    lam = np.exp(z)
    lam /= lam.sum(axis=1, keepdims=True)
    centered = logx - (lam * logx).sum(axis=1, keepdims=True)
    if pay is None or not np.any(pay):
        return (lam * centered**2).sum(axis=1)
    rows = np.arange(len(stocks))
    p = lam / (1 + G)
    p[rows, target] += G / (1 + G)
    dp = lam * centered / (1 + G)
    paid_info = (dp**2 / p).sum(axis=1)
    return np.where(pay, paid_info, (lam * centered**2).sum(axis=1))
