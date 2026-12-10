"""Incentive policies, vectorized over trials.

A policy decides, at every step and for every trial, which arm it would pay
for and whether it pays. It sees only what the agent in the paper sees: the
reward counts S and pull counts N (and, for the policies that use them, the
initial biases theta and the incentive impact G, which a platform knows).

The paper's two policies leave several details open. Those are exposed as
constructor options so that the replication can test each reading:

    explore_by   which arm the exploration phase pays for
                 "reward": the arm with the least reward (the paper's text)
                 "pulls":  the arm with the fewest pulls
    dominance    when the second paid phase stops
                 "reward": chosen arm has at least half of all reward (paper)
                 "stock":  chosen arm has at least half of all stock S + theta
                 "preference": chosen arm's unpaid choice probability is >= 1/2
    exploit      False turns the second paid phase off (the paper's
                 "incentive only during exploration" baseline)
"""

from __future__ import annotations

import numpy as np

EXPLORE, EXPLOIT, FREE = 0, 1, 2


class Policy:
    """Interface every policy implements."""

    def reset(self, env, T: int, trials: int) -> None:
        """Prepare per-trial state for a fresh run of T steps."""
        self.env, self.T, self.trials = env, T, trials
        self.rows = np.arange(trials)

    def act(self, t: int, S: np.ndarray, N: np.ndarray):
        """Return (target, pay): the arm to pay for and whether to pay, per trial."""
        raise NotImplementedError

    def observe(self, t, S, N, target, pay, arm, reward) -> None:
        """Called after the user's choice, with the counts as they were before it."""

    def info(self) -> dict:
        """Per-trial diagnostics to attach to the simulation output."""
        return {}


class NoIncentive(Policy):
    """Never pays. Users follow their own preferences throughout."""

    def act(self, t, S, N):
        """Pay nobody."""
        return np.zeros(self.trials, dtype=int), np.zeros(self.trials, dtype=bool)


class PayForever(Policy):
    """Pays for one fixed arm at every step (by default the truly best arm).

    Not available to a real agent when the arm is the true best; it is the
    control that shows what unlimited payment buys.
    """

    def __init__(self, arm: int | None = None):
        """arm: the arm to pay for; None means the arm with the largest mean."""
        self.arm = arm

    def act(self, t, S, N):
        """Pay for the fixed arm in every trial."""
        a = self.env.best if self.arm is None else self.arm
        return np.full(self.trials, a), np.ones(self.trials, dtype=bool)


class _ThreePhase(Policy):
    """Shared machinery for the paper's explore / exploit / self-sustain policies."""

    def __init__(self, dominance: str = "reward", exploit: bool = True):
        """See the module docstring for the meaning of the options."""
        if dominance not in ("reward", "stock", "preference"):
            raise ValueError(dominance)
        self.dominance, self.exploit = dominance, exploit

    def reset(self, env, T, trials):
        """Start every trial in the exploration phase."""
        super().reset(env, T, trials)
        self.phase = np.full(trials, EXPLORE)
        self.ahat = np.zeros(trials, dtype=int)
        self.t_explore_end = np.full(trials, T)
        self.t_stop = np.full(trials, T)

    def _dominates(self, S: np.ndarray) -> np.ndarray:
        """Whether the chosen arm meets the configured dominance test, per trial."""
        if self.dominance == "reward":
            v = S
        elif self.dominance == "stock":
            v = S + self.env.theta
        else:
            v = self.env.weights(S)
        mine = v[self.rows, self.ahat]
        return mine >= v.sum(axis=1) - mine

    def _finish_exploration(self, t: int, done: np.ndarray, ahat: np.ndarray) -> None:
        """Move the trials in `done` out of exploration with chosen arms `ahat`."""
        self.ahat[done] = ahat[done]
        self.t_explore_end[done] = t
        self.phase[done] = EXPLOIT if self.exploit else FREE
        if not self.exploit:
            self.t_stop[done] = t

    def _advance_exploit(self, t: int, S: np.ndarray) -> None:
        """End the second paid phase in trials where dominance now holds."""
        stop = (self.phase == EXPLOIT) & self._dominates(S)
        self.phase[stop] = FREE
        self.t_stop[stop] = t

    def info(self):
        """Chosen arm and phase boundaries per trial."""
        return dict(ahat=self.ahat.copy(), t_explore_end=self.t_explore_end.copy(), t_stop=self.t_stop.copy())


class ALnETC(_ThreePhase):
    """At-Least-n Explore-Then-Commit (the paper's Policy 1).

    Exploration pays for the arm with the least reward until every arm has
    reward at least n = q ln T. The arm with the best sample mean is then paid
    for until it dominates, after which nothing is paid.
    """

    def __init__(self, q: float, explore_by: str = "reward", dominance: str = "reward", exploit: bool = True):
        """q is the paper's tuning parameter; the rest are described in the module docstring."""
        super().__init__(dominance, exploit)
        if explore_by not in ("reward", "pulls"):
            raise ValueError(explore_by)
        self.q, self.explore_by = q, explore_by

    def reset(self, env, T, trials):
        """Set the reward target n = q ln T."""
        super().reset(env, T, trials)
        self.n = self.q * np.log(T)

    def act(self, t, S, N):
        """Advance phases from the current counts, then choose the arm to pay for."""
        exploring = self.phase == EXPLORE
        done = exploring & (S.min(axis=1) >= self.n)
        if done.any():
            self._finish_exploration(t, done, (S / np.maximum(N, 1)).argmax(axis=1))
        self._advance_exploit(t, S)
        explore_target = (S if self.explore_by == "reward" else N).argmin(axis=1)
        target = np.where(self.phase == EXPLORE, explore_target, self.ahat)
        return target, self.phase != FREE


class UCBList(_ThreePhase):
    """UCB-List (the paper's Policy 2).

    After one pull of every arm, keep a candidate set U. Each step, drop every
    arm whose upper confidence bound is below another candidate's lower bound,
    with radius sqrt(ln T / (2 N_a)), then pay for the least-pulled candidate.
    When one candidate is left, pay for it until it dominates.
    """

    def reset(self, env, T, trials):
        """Start with every arm in the candidate set."""
        super().reset(env, T, trials)
        self.U = np.ones((trials, env.m), dtype=bool)
        self.logT = np.log(T)

    def act(self, t, S, N):
        """Eliminate arms, advance phases, and choose the arm to pay for."""
        exploring = self.phase == EXPLORE
        initialized = N.min(axis=1) >= 1
        active = exploring & initialized
        if active.any():
            Nn = np.maximum(N, 1)
            mean = S / Nn
            rad = np.sqrt(self.logT / (2 * Nn))
            lcb = np.where(self.U, mean - rad, -np.inf)
            # best lower bound among the *other* candidates, for each arm
            order = np.sort(lcb, axis=1)
            top, second = order[:, -1], order[:, -2]
            best_other = np.where(lcb == top[:, None], second[:, None], top[:, None])
            drop = self.U & (mean + rad <= best_other) & active[:, None]
            self.U &= ~drop
            done = active & (self.U.sum(axis=1) == 1)
            if done.any():
                self._finish_exploration(t, done, self.U.argmax(axis=1))
        self._advance_exploit(t, S)
        init_target = N.argmin(axis=1)
        list_target = np.where(self.U, N, np.inf).argmin(axis=1)
        explore_target = np.where(initialized, list_target, init_target)
        target = np.where(self.phase == EXPLORE, explore_target, self.ahat)
        return target, self.phase != FREE


class WithAlphaEstimate(Policy):
    """Wraps any policy and estimates alpha from the choices it observes.

    The wrapped policy's decisions are unchanged. Every `record_every` steps
    the current estimate and the accumulated Fisher information (evaluated at
    the true alpha, for diagnostics only) are stored so that accuracy can be
    plotted against time.
    """

    def __init__(self, inner: Policy, use_paid: bool = True, record_every: int | None = None, grid=None, until_stop_only: bool = False):
        """until_stop_only=True stops collecting once the inner policy stops paying."""
        from .estimate import DEFAULT_GRID

        self.inner, self.use_paid, self.record_every = inner, use_paid, record_every
        self.grid = DEFAULT_GRID if grid is None else grid
        self.until_stop_only = until_stop_only

    def reset(self, env, T, trials):
        """Reset the inner policy and start an empty likelihood."""
        from .estimate import AlphaLikelihood

        super().reset(env, T, trials)
        self.inner.reset(env, T, trials)
        self.like = AlphaLikelihood(trials, env.G, self.grid, self.use_paid)
        self.information = np.zeros(trials)
        self.trace = []

    def act(self, t, S, N):
        """Defer to the inner policy."""
        return self.inner.act(t, S, N)

    def observe(self, t, S, N, target, pay, arm, reward):
        """Add this step's choice to the likelihood."""
        from .estimate import step_information

        self.inner.observe(t, S, N, target, pay, arm, reward)
        stocks = S + self.env.theta
        mask = pay.copy() if self.until_stop_only else None
        self.like.update(stocks, arm, target, pay, mask)
        info = step_information(stocks, self.env.alpha, target, pay, self.env.G)
        counted = np.ones(self.trials, dtype=bool) if mask is None else mask
        if not self.use_paid:
            counted = counted & ~pay
        self.information += np.where(counted, info, 0.0)
        if self.record_every and (t + 1) % self.record_every == 0:
            lo, hi = self.like.interval()
            self.trace.append(dict(t=t + 1, estimate=self.like.estimate(), lo=lo, hi=hi, information=self.information.copy()))

    def info(self):
        """Inner diagnostics plus the final estimate, interval, and information."""
        lo, hi = self.like.interval()
        out = dict(self.inner.info())
        out.update(alpha_hat=self.like.estimate(), alpha_lo=lo, alpha_hi=hi, information=self.information.copy(), trace=self.trace)
        return out


PRICE_SPANS = (50, 200, 800)


def worth_paying_on(S, theta, mu, alpha, arm, G, b, price, steps_left):
    """Whether paying for `arm` a while longer lowers predicted regret + price * payment.

    Compares stopping now with paying for each span in PRICE_SPANS and then
    stopping, on the mean path (promo.theory.paid_span and fluid_regret).
    Several spans are tried because the saving from a short extension can be
    smaller than its cost while a longer one pays for itself. Shapes as in
    fluid_regret; steps_left is a scalar. Returns a bool array of shape (k,).
    """
    from .theory import fluid_regret, paid_span

    now = fluid_regret(S, theta, mu, alpha, steps_left)
    better = np.zeros(len(S), dtype=bool)
    for span in PRICE_SPANS:
        span = min(span, steps_left)
        if span <= 0:
            continue
        S2, r = paid_span(S, theta, mu, alpha, arm, G, span)
        cost = r + fluid_regret(S2, theta, mu, alpha, steps_left - span) + price * b * span
        better |= cost < now
    return better


class OracleRace(Policy):
    """Pays for the truly best arm until it is safe to stop, knowing mu and alpha.

    A control, not a usable policy: it shows the least payment that makes the
    best arm win with probability 1 - delta. If alpha <= 1 it never pays,
    because no finite promotion can then produce a monopoly.

    min_share additionally requires the best arm's unpaid choice probability
    to reach that level before stopping, which shortens the slow transient
    after payments end at the price of paying longer.

    price, if given, replaces that fixed level with a cost: once safe, the
    policy keeps paying while doing so lowers predicted
    regret + price * payment (see worth_paying_on).
    """

    def __init__(self, delta: float = 0.05, min_share: float = 0.0, price: float | None = None):
        """delta is the tolerated probability of losing the race."""
        self.delta, self.min_share, self.price = delta, min_share, price

    def reset(self, env, T, trials):
        """Start paying everywhere, unless promotion cannot stick."""
        super().reset(env, T, trials)
        self.paying = np.full(trials, env.alpha > 1 and env.feedback is None)
        self.t_stop = np.where(self.paying, T, 0)

    def act(self, t, S, N):
        """Stop paying in trials where the best arm is now safe."""
        from .theory import win_probability

        live = np.flatnonzero(self.paying)
        if len(live):
            env = self.env
            p = win_probability(S[live], env.theta, env.mu, env.alpha, env.best)
            share = env.preferences(S[live])[:, env.best]
            done = (p >= 1 - self.delta) & (share >= self.min_share)
            if self.price is not None and done.any() and t % 5 == 0:
                d = np.flatnonzero(done)
                arm = np.full(len(d), env.best)
                done[d] = ~worth_paying_on(S[live[d]], env.theta, env.mu, env.alpha, arm, env.G, env.b, self.price, self.T - t)
            elif self.price is not None:
                done[:] = False
            self.paying[live[done]] = False
            self.t_stop[live[done]] = t
        return np.full(self.trials, self.env.best), self.paying.copy()

    def info(self):
        """Stop times; the chosen arm is always the best arm."""
        return dict(ahat=np.full(self.trials, self.env.best), t_stop=self.t_stop.copy())


class LearnAndRace(UCBList):
    """Our policy: learn alpha while exploring, then stop by the race, not by reward counts.

    Exploration is UCB-List's elimination. Every choice observed while paying
    also feeds a likelihood for alpha (promo.estimate). Once one arm is left,
    the policy keeps paying for it until both hold:

      1. the arm wins the unpaid race with probability at least 1 - delta
         under pessimistic parameters: the chosen arm's mean at its lower
         confidence bound, every rival's at its upper bound, and the worst
         alpha in the 1 - delta likelihood interval;
      2. (optional) its estimated unpaid choice probability is at least
         min_share.

    If an interval for alpha that is valid at every step at once lies at or
    below 1, the policy stops paying, in either paid phase, and reports that
    feedback is too weak for a temporary promotion to produce a monopoly
    ("declined").

    The agent is assumed to know the initial biases theta and the incentive
    impact G, as a platform would. It does not know mu or alpha.
    """

    def __init__(self, delta: float = 0.05, min_share: float = 0.0, check_every: int = 5, use_paid: bool = True, dominance: str = "reward", like_every: int = 1, price: float | None = None):
        """delta sets every confidence level; check_every is how often the stop test runs.

        price, if given, adds a third condition: once the race is safe, keep
        paying while that lowers predicted regret + price * payment, with the
        prediction made at the estimated alpha and the sample means.

        like_every > 1 feeds only every like_every-th choice to the likelihood,
        which keeps many-arm runs fast and is still a valid likelihood.
        """
        super().__init__(dominance=dominance)
        self.delta, self.min_share, self.check_every, self.use_paid = delta, min_share, check_every, use_paid
        self.like_every, self.price = like_every, price

    def reset(self, env, T, trials):
        """Reset exploration state and start an empty likelihood for alpha."""
        from .estimate import AlphaLikelihood

        super().reset(env, T, trials)
        grid = np.round(np.arange(0.5, 3.5001, 0.05), 6)
        self.like = AlphaLikelihood(trials, env.G, grid, self.use_paid)
        self.declined = np.zeros(trials, dtype=bool)
        self.p_stop = np.full(trials, np.nan)
        self._N = None

    def act(self, t, S, N):
        """Decline where alpha is surely at most 1, then act as UCB-List does.

        The decline test runs in both paid phases, so a market with weak
        feedback is recognized during exploration, before most of the payment
        is spent.
        """
        self._N = N
        if t % self.check_every == 0 and t > 0:
            _, hi = self.like.interval(1 - self.delta, anytime=True)
            quit_now = (self.phase != FREE) & (hi <= 1.0)
            if quit_now.any():
                self.t_explore_end[quit_now & (self.phase == EXPLORE)] = t
                self.phase[quit_now] = FREE
                self.t_stop[quit_now] = t
                self.declined[quit_now] = True
        return super().act(t, S, N)

    def observe(self, t, S, N, target, pay, arm, reward):
        """Feed the choice to the alpha likelihood while this trial is still paying."""
        if t % self.like_every:
            return
        self.like.update(S + self.env.theta, arm, target, pay, mask=self.phase != FREE)

    def pessimistic_win_probability(self, S, N, ahat, lo, hi):
        """Lower estimate of the chance that arm `ahat` wins the unpaid race.

        S, N: counts for the trials being tested, shape (k, m). ahat: chosen
        arm per trial. lo, hi: ends of the alpha interval per trial.
        """
        from .theory import win_probability

        k, m = S.shape
        rows = np.arange(k)
        Nn = np.maximum(N, 1)
        mean = S / Nn
        rad = np.sqrt(np.log(2 * m / self.delta) / (2 * Nn))
        mu = np.clip(mean + rad, 0.01, 1.0)
        mu[rows, ahat] = np.clip(mean[rows, ahat] - rad[rows, ahat], 0.01, 1.0)
        p = np.ones(k)
        for frac in np.linspace(0.0, 1.0, 5):
            alpha = np.maximum(lo + frac * (hi - lo), 1.02)[:, None]
            p = np.minimum(p, win_probability(S, self.env.theta, mu, alpha, ahat))
        return p

    def _advance_exploit(self, t, S):
        """Replace the dominance test with the race test."""
        if t % self.check_every:
            return
        ex = np.flatnonzero(self.phase == EXPLOIT)
        if not len(ex):
            return
        lo, hi = self.like.interval(1 - self.delta)
        lo, hi = lo[ex], hi[ex]
        ahat = self.ahat[ex]
        p = self.pessimistic_win_probability(S[ex], self._N[ex], ahat, lo, hi)
        safe = p >= 1 - self.delta
        if self.min_share > 0:
            x = S[ex] + self.env.theta
            w = x ** self.like.estimate()[ex][:, None]
            safe &= w[np.arange(len(ex)), ahat] / w.sum(axis=1) >= self.min_share
        if self.price is not None and safe.any():
            d = np.flatnonzero(safe)
            Sd, Nd = S[ex[d]], np.maximum(self._N[ex[d]], 1)
            mu = np.clip(Sd / Nd, 0.01, 1.0)
            alpha = np.maximum(self.like.estimate()[ex[d]], 1.05)
            safe[d] = ~worth_paying_on(Sd, self.env.theta, mu, alpha, ahat[d], self.env.G, self.env.b, self.price, self.T - t)
        idx = ex[safe]
        self.phase[idx] = FREE
        self.t_stop[idx] = t
        self.p_stop[idx] = p[safe]

    def info(self):
        """UCB-List diagnostics plus the alpha estimate and whether the policy declined."""
        lo, hi = self.like.interval(1 - self.delta)
        out = super().info()
        out.update(alpha_hat=self.like.estimate(), alpha_lo=lo, alpha_hi=hi, declined=self.declined.copy(), p_stop=self.p_stop.copy())
        return out
