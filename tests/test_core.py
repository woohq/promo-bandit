"""Sanity and cross-check tests for the simulator, the theory, and the race."""

import numpy as np

from promo.model import Env, choice_probabilities, simulate
from promo.policies import ALnETC, NoIncentive, PayForever, UCBList
from promo.race import eventual_winner
from promo.theory import critical_reward_count, win_probability, win_probability_mc


def test_choice_probabilities_sum_to_one_and_favor_paid_arm():
    """Rows are distributions; a paid arm gets at least G / (1 + G)."""
    rng = np.random.default_rng(0)
    lam = rng.dirichlet(np.ones(4), size=50)
    target = rng.integers(0, 4, size=50)
    pay = rng.random(50) < 0.5
    p = choice_probabilities(lam, target, pay, G=1.5)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.all(p[pay, target[pay]] >= 1.5 / 2.5 - 1e-12)
    assert np.allclose(p[~pay], lam[~pay])


def test_bookkeeping():
    """Pull counts, payments, and regret are mutually consistent."""
    env = Env([0.3, 0.5, 0.4], [5, 1, 2], alpha=1.5, G=1.5, b=2.0)
    T = 400
    free = simulate(env, NoIncentive(), T, 200, seed=1)
    assert np.all(free["payment"] == 0) and np.all(free["stop_time"] == 0)
    paid = simulate(env, PayForever(), T, 200, seed=1)
    assert np.all(paid["payment"] == T * env.b) and np.all(paid["stop_time"] == T)
    for out in (free, paid):
        assert np.all(out["N"].sum(axis=1) == T)
        assert np.all(out["S"] <= out["N"])
        assert np.allclose(out["regret"], out["N"] @ (env.mu.max() - env.mu))
    # paying for the best arm must pull it more often than not paying
    assert paid["N"][:, env.best].mean() > free["N"][:, env.best].mean()


def test_alnetc_phases():
    """Exploration ends only once every arm has n rewards, and phases are ordered."""
    env = Env([0.3, 0.6], [10, 1], alpha=1.5, G=1.5, b=1.5)
    pol = ALnETC(q=10)
    out = simulate(env, pol, 3000, 300, seed=2)
    info = out["policy_info"]
    assert np.all(info["t_explore_end"] <= info["t_stop"])
    finished = info["t_stop"] < 3000
    assert finished.mean() > 0.95
    assert np.all(out["S_stop"][finished].min(axis=1) >= np.floor(pol.n))
    assert (info["ahat"][finished] == env.best).mean() > 0.95
    assert np.all(out["stop_time"][finished] == info["t_stop"][finished])


def test_ucb_list_identifies_best_arm():
    """UCB-List ends with one candidate, almost always the best arm."""
    env = Env([0.2, 0.4, 0.6], [10, 10, 1], alpha=1.5, G=1.2, b=1.2)
    out = simulate(env, UCBList(), 4000, 300, seed=3)
    info = out["policy_info"]
    finished = info["t_stop"] < 4000
    assert finished.mean() > 0.95
    assert (info["ahat"][finished] == env.best).mean() > 0.97


def test_win_probability_matches_monte_carlo():
    """The normal approximation tracks direct simulation of explosion times."""
    rng = np.random.default_rng(4)
    mu, theta, alpha = np.array([0.3, 0.5]), np.array([100.0, 1.0]), 1.5
    for S in ([40, 40], [55, 55], [70, 70], [149, 149]):
        approx = float(win_probability(np.array(S, float), theta, mu, alpha, 1))
        mc = win_probability_mc(S, theta, mu, alpha, 1, rng)
        assert abs(approx - mc) < 0.03, (S, approx, mc)


def test_critical_reward_count_is_the_even_point():
    """At the critical count the win probability is close to one half."""
    mu, theta, alpha = np.array([0.3, 0.5]), np.array([300.0, 1.0]), 1.5
    n = critical_reward_count(0.5, 0.3, 1.0, 300.0, alpha)
    p = float(win_probability(np.array([n, n]), theta, mu, alpha, 1))
    assert abs(p - 0.5) < 0.02


def test_race_agrees_with_step_simulation():
    """The event-driven race and the step-by-step process pick winners at the same rate.

    Starting the unpaid process from reward counts S0 is the same as starting
    a fresh process whose initial biases are theta + S0, so the step simulator
    needs no special entry point.
    """
    env = Env([0.3, 0.5], [30.0, 19.0], alpha=2.0, G=1.5, b=1.5)
    trials = 1500
    step = simulate(env, NoIncentive(), 12000, trials, seed=5)
    step_wins = (step["tail_pulls"].argmax(axis=1) == env.best).mean()
    race_wins = (eventual_winner(env, np.zeros((trials, 2)), np.random.default_rng(6)) == env.best).mean()
    predicted = float(win_probability(np.zeros(2), env.theta, env.mu, env.alpha, env.best))
    se = np.sqrt(0.25 / trials)
    assert 0.1 < race_wins < 0.9, "test state should be a close race"
    assert abs(step_wins - race_wins) < 5 * se, (step_wins, race_wins)
    assert abs(predicted - race_wins) < 0.06, (predicted, race_wins)


def test_alpha_estimator_recovers_alpha():
    """The grid likelihood recovers alpha, and its interval covers at about the nominal rate."""
    from promo.policies import WithAlphaEstimate

    theta = 200 / np.arange(1, 9) ** 1.2 + 1
    for alpha in (0.8, 1.5):
        env = Env(np.linspace(0.2, 0.6, 8), theta, alpha=alpha, G=1.5, b=1.5)
        out = simulate(env, WithAlphaEstimate(PayForever()), 600, 300, seed=7)
        info = out["policy_info"]
        assert abs(info["alpha_hat"].mean() - alpha) < 0.03
        covered = ((info["alpha_lo"] <= alpha) & (alpha <= info["alpha_hi"])).mean()
        assert 0.90 < covered <= 1.0, covered
        # the spread of the estimate should match the inverse Fisher information
        ratio = info["alpha_hat"].std() / np.sqrt(1 / info["information"]).mean()
        assert 0.8 < ratio < 1.25, ratio


def test_fluid_regret_matches_simulation():
    """The mean-path prediction of unpaid regret agrees with simulation once the race is decided."""
    from promo.policies import NoIncentive
    from promo.theory import fluid_regret

    x = np.array([249.0, 200.0])
    env = Env([0.3, 0.5], x, alpha=1.5, G=1.5, b=1.5)
    sim = simulate(env, NoIncentive(), 8000, 400, seed=3)["regret"].mean()
    pred = fluid_regret(np.zeros((1, 2)), x, env.mu, 1.5, 8000)[0]
    assert abs(pred - sim) < 0.04 * sim


def test_paid_span_matches_simulation():
    """The mean path of a paid span agrees with simulating the same payments."""
    from promo.policies import PayForever
    from promo.theory import paid_span

    theta = np.array([300.0, 50.0])
    env = Env([0.3, 0.5], theta, alpha=1.5, G=1.5, b=1.5)
    out = simulate(env, PayForever(), 400, 2000, seed=4)
    S, regret = paid_span(np.zeros((1, 2)), theta, env.mu, 1.5, np.array([1]), 1.5, 400)
    assert np.allclose(S[0], out["S"].mean(axis=0), rtol=0.05, atol=2.0)
    assert abs(regret[0] - out["regret"].mean()) < 0.05 * out["regret"].mean() + 1
