"""When the dominance stopping rule fails, and whether the race view predicts it.

For each instance we run the paper's policy until it stops paying, then follow
the unpaid process with the event-driven race until the eventual monopolist is
certain. "Success" means the truly best arm ends with the monopoly.

The prediction is the normal-approximation win probability of the best arm
(promo.theory.win_probability) evaluated at each trial's state when payments
stopped, averaged over trials. The predicted boundary is where two arms that
hold equal reward n = q ln T are evenly matched (critical_reward_count).

Parts:
  a  success against the head start theta of the worse arm, for several alpha
  b  success against q (so n), at a fixed head start
  c  success against the quality of the worse arm
  d  three arms, both policies
  e  where the regret comes from: before and after payments stop
  f  per-trial regret below, near, and above the threshold (logged, not drawn)
  g  the four readings of the ALnETC pseudocode at several head starts
  h  the event-driven winner against direct Monte Carlo of the explosion times
"""

import time

import numpy as np
from common import mean_se, plt, prop_se, save_fig, save_json, series, style

from promo.model import Env, simulate
from promo.policies import ALnETC, UCBList
from promo.race import eventual_winner
from promo.theory import critical_reward_count, win_probability, win_probability_mc

TRIALS = 1000
T_POLICY = 20000


def run_to_stop(env, policy, seed, steps=6000, policy_T=T_POLICY, trials=TRIALS):
    """Run a policy until payments stop, then decide each trial's eventual winner.

    Returns (success rate, its standard error, mean predicted win probability,
    fraction of trials that stopped paying within `steps`, mean payment).
    Trials still paying after `steps` are counted as failures.
    """
    out = simulate(env, policy, steps, trials, seed=seed, policy_horizon=policy_T)
    stopped = out["stop_time"] < steps
    rng = np.random.default_rng(seed + 10_000)
    winner = eventual_winner(env, out["S_stop"], rng)
    success = (winner == env.best) & stopped
    predicted = win_probability(out["S_stop"], env.theta, env.mu, env.alpha, env.best)
    rate = float(success.mean())
    return rate, prop_se(rate, trials), float(np.where(stopped, predicted, 0).mean()), float(stopped.mean()), float(out["payment"].mean())


def part_a():
    """Success against the worse arm's head start, one curve per alpha."""
    thetas = [10, 25, 50, 75, 100, 125, 150, 200, 250, 300, 350, 400, 500, 700, 1000]
    alphas = [1.25, 1.5, 2.0, 3.0]
    n = 15 * np.log(T_POLICY)
    res = {}
    for a in alphas:
        rows = []
        for i, th in enumerate(thetas):
            env = Env([0.3, 0.5], [th, 1], alpha=a, G=1.5, b=1.5)
            rate, se, pred, stopped, pay = run_to_stop(env, ALnETC(15), seed=1000 + i)
            rows.append(dict(theta=th, success=rate, se=se, predicted=pred, stopped=stopped, payment=pay))
        crit_theta = float(n * ((0.5 / 0.3) ** (1 / (a - 1)) - 1) + (0.5 / 0.3) ** (1 / (a - 1)))
        res[str(a)] = dict(rows=rows, critical_theta=crit_theta)
        print(f"a: alpha={a} critical theta ~ {crit_theta:.0f}: " + " ".join(f"{r['theta']}:{r['success']:.2f}/{r['predicted']:.2f}" for r in rows))
    return dict(n=n, by_alpha=res)


def part_b():
    """Success against q at head start 300, alpha 1.5."""
    env = Env([0.3, 0.5], [300, 1], alpha=1.5, G=1.5, b=1.5)
    crit_n = float(critical_reward_count(0.5, 0.3, 1, 300, 1.5))
    rows = []
    for i, q in enumerate([5, 10, 12, 14, 15, 16, 17, 18, 20, 25, 30, 40]):
        rate, se, pred, stopped, pay = run_to_stop(env, ALnETC(q), seed=2000 + i, steps=12000)
        rows.append(dict(q=q, n=q * np.log(T_POLICY), success=rate, se=se, predicted=pred, stopped=stopped, payment=pay))
    print(f"b: critical n ~ {crit_n:.0f}: " + " ".join(f"q{r['q']}(n={r['n']:.0f}):{r['success']:.2f}/{r['predicted']:.2f}" for r in rows))
    return dict(critical_n=crit_n, rows=rows)


def part_c():
    """Success against the worse arm's quality, at head starts 100 and 300, alpha 1.5."""
    res = {}
    for th in (100, 300):
        rows = []
        for i, mw in enumerate([0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45]):
            env = Env([mw, 0.5], [th, 1], alpha=1.5, G=1.5, b=1.5)
            # q = 15 is below the paper's condition for small gaps; use the paper's bound when it is larger
            q = max(15.0, 2 * mw / (0.5 - mw) ** 2)
            rate, se, pred, stopped, pay = run_to_stop(env, ALnETC(q), seed=3000 + i, steps=40000)
            rows.append(dict(mu_worse=mw, q=q, success=rate, se=se, predicted=pred, stopped=stopped, payment=pay,
                             critical_n=float(critical_reward_count(0.5, mw, 1, th, 1.5)), n=q * np.log(T_POLICY)))
        res[str(th)] = rows
        print(f"c: theta={th}: " + " ".join(f"mu{r['mu_worse']}(n={r['n']:.0f},crit={r['critical_n']:.0f}):{r['success']:.2f}/{r['predicted']:.2f}" for r in rows))
    return res


def part_d():
    """Three arms (the paper's Figure 4 instance) with the head starts scaled up."""
    res = {}
    for pname, make in (("ALnETC", lambda: ALnETC(20)), ("UCB-List", UCBList)):
        rows = []
        for i, k in enumerate([10, 25, 50, 100, 150, 200, 300, 400, 600]):
            env = Env([0.2, 0.4, 0.6], [k, k, 1], alpha=1.5, G=1.2, b=1.2)
            rate, se, pred, stopped, pay = run_to_stop(env, make(), seed=4000 + i, steps=8000, policy_T=4000)
            rows.append(dict(theta=k, success=rate, se=se, predicted=pred, stopped=stopped, payment=pay))
        res[pname] = rows
        print(f"d: {pname}: " + " ".join(f"{r['theta']}:{r['success']:.2f}/{r['predicted']:.2f}" for r in rows))
    return res


def part_e():
    """Regret before and after payments stop, in the paper's Figure 2 setting."""
    env = Env([0.3, 0.5], [100, 1], alpha=1.5, G=1.5, b=1.5)
    rows = []
    for i, T in enumerate([5000, 20000, 50000, 100000]):
        out = simulate(env, ALnETC(15), T, TRIALS, seed=5000 + i)
        total, tse = mean_se(out["regret"])
        before, bse = mean_se(out["regret_at_stop"])
        share = out["tail_pulls"][:, env.best] / out["tail_pulls"].sum(axis=1)
        rows.append(dict(T=T, regret=total, regret_se=tse, before_stop=before, before_se=bse, after_stop=total - before,
                         payment=float(out["payment"].mean()), stop_time=float(out["stop_time"].mean()),
                         best_share_last_tenth=float(share.mean())))
        print(f"e: T={T}: regret {total:.0f} = {before:.0f} before stop + {total - before:.0f} after; stop at {rows[-1]['stop_time']:.0f}; best-arm share of last tenth {share.mean():.2f}")
    return rows


def part_f():
    """Per-trial regret at T = 60000 for head starts below, near, and above the threshold."""
    res = {}
    for i, th in enumerate([100, 200, 225, 250, 300]):
        env = Env([0.3, 0.5], [th, 1], alpha=1.5, G=1.5, b=1.5)
        out = simulate(env, ALnETC(15), 60000, TRIALS, seed=6000 + i)
        res[str(th)] = dict(regret=out["regret"], mean=float(out["regret"].mean()), median=float(np.median(out["regret"])))
        print(f"f: theta={th}: mean regret {res[str(th)]['mean']:.0f}, median {res[str(th)]['median']:.0f}, 10th/90th pct {np.quantile(out['regret'], .1):.0f}/{np.quantile(out['regret'], .9):.0f}")
    return res


def part_g():
    """The four readings of ALnETC's pseudocode as the head start grows (two arms)."""
    readings = [(e, d) for d in ("reward", "stock") for e in ("reward", "pulls")]
    res = {}
    for i, th in enumerate([300, 450, 600, 1000]):
        env = Env([0.3, 0.5], [th, 1], alpha=1.5, G=1.5, b=1.5)
        row = {}
        for j, (e, d) in enumerate(readings):
            rate, se, pred, stopped, pay = run_to_stop(env, ALnETC(15, explore_by=e, dominance=d), seed=7000 + 10 * i + j, steps=T_POLICY)
            row[f"explore by {e}, dominance on {d}"] = dict(success=rate, se=se, predicted=pred, payment=pay)
        res[str(th)] = row
        print(f"g: theta={th}: " + "  ".join(f"[{k}] {v['success']:.3f}" for k, v in row.items()))
    return res


def part_h():
    """Check the winner against a direct Monte Carlo of explosion times at the stop states.

    eventual_winner ends a trial with the win-probability formula, so this
    check uses neither that formula nor the event-driven simulator.
    """
    env = Env([0.3, 0.5], [300, 1], alpha=1.5, G=1.5, b=1.5)
    res = {}
    for j, (pname, make) in enumerate((("ALnETC", lambda: ALnETC(15)), ("UCB-List", UCBList))):
        out = simulate(env, make(), T_POLICY, TRIALS, seed=7500 + j)
        winner = eventual_winner(env, out["S_stop"], np.random.default_rng(7600 + j))
        rng = np.random.default_rng(7700 + j)
        direct = np.mean([win_probability_mc(S, env.theta, env.mu, env.alpha, env.best, rng, draws=200, head=1000) for S in out["S_stop"]])
        res[pname] = dict(simulator=float((winner == env.best).mean()), direct=float(direct))
        print(f"h: {pname:9s} theta=300: event-driven simulator {res[pname]['simulator']:.3f}, direct Monte Carlo of explosion times {res[pname]['direct']:.3f}")
    return res


def figures(a, b, d, e, f):
    """Draw the figures for this experiment. The per-trial regrets in `f` are logged but not drawn."""
    style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax = axes[0]
    for i, (alpha, blk) in enumerate(a["by_alpha"].items()):
        rows = blk["rows"]
        st = series(i)
        ax.errorbar([r["theta"] for r in rows], [r["success"] for r in rows], yerr=[2 * r["se"] for r in rows], linestyle="none", marker=st["marker"], color=st["color"], capsize=2, label=rf"$\alpha$ = {alpha}")
        ax.plot([r["theta"] for r in rows], [r["predicted"] for r in rows], color=st["color"], linestyle=st["linestyle"], marker="none")
    ax.set_xscale("log")
    ax.set_xlabel(r"head start of the worse arm ($\theta_w$)")
    ax.set_ylabel("P(best arm wins the monopoly)")
    ax.set_title("ALnETC, q = 15, n = 149")
    handles, labels = ax.get_legend_handles_labels()
    ax = axes[1]
    rows = b["rows"]
    st = series(0)
    ax.errorbar([r["n"] for r in rows], [r["success"] for r in rows], yerr=[2 * r["se"] for r in rows], linestyle="none", marker=st["marker"], color=st["color"], capsize=2, label="simulation")
    ax.plot([r["n"] for r in rows], [r["predicted"] for r in rows], color=st["color"], marker="none", label="prediction")
    ax.axvline(b["critical_n"], color="#666666", linewidth=0.8, linestyle=":")
    ax.annotate("predicted threshold", (b["critical_n"], 0.5), xytext=(6, 0), textcoords="offset points", color="#666666", va="center")
    ax.set_xlabel("reward target n = q ln T")
    ax.set_title(r"head start 300, $\alpha$ = 1.5")
    ax.set_ylabel("P(best arm wins the monopoly)")
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.2), title="points: simulation (2 s.e. bars), lines: race prediction")
    fig.tight_layout()
    save_fig(fig, "02_failure_threshold")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax = axes[0]
    for i, (pname, rows) in enumerate(d.items()):
        st = series(i)
        ax.errorbar([r["theta"] for r in rows], [r["success"] for r in rows], yerr=[2 * r["se"] for r in rows], linestyle="none", marker=st["marker"], color=st["color"], capsize=2, label=pname)
        ax.plot([r["theta"] for r in rows], [r["predicted"] for r in rows], color=st["color"], linestyle=st["linestyle"], marker="none")
    ax.set_xscale("log")
    ax.set_xlabel("head start of the two worse arms")
    ax.set_ylabel("P(best arm wins)")
    ax.set_title("three arms")
    ax.legend()
    ax = axes[1]
    Ts = [str(r["T"] // 1000) + "k" for r in e]
    ax.bar(Ts, [r["before_stop"] for r in e], color=series(0)["color"], label="while paying", width=0.6)
    ax.bar(Ts, [r["after_stop"] for r in e], bottom=[r["before_stop"] for r in e], color=series(1)["color"], label="after payments stop", width=0.6, edgecolor="white", linewidth=1)
    ax.set_xlabel("horizon T")
    ax.set_ylabel("mean regret")
    ax.set_title("where regret accrues")
    ax.set_ylim(0, 1.3 * max(r["regret"] for r in e))
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save_fig(fig, "02_failure_detail")


def main():
    """Run every part and save results and figures. With the argument `figs`, redraw from saved results."""
    import json
    import sys

    from common import RESULTS

    if "figs" in sys.argv:
        r = json.loads((RESULTS / "02_failure.json").read_text())
        figures(r["a"], r["b"], r["d"], r["e"], r["f"])
        return
    t0 = time.time()
    a = part_a(); print("a", round(time.time() - t0), "s")
    b = part_b(); print("b", round(time.time() - t0), "s")
    c = part_c(); print("c", round(time.time() - t0), "s")
    d = part_d(); print("d", round(time.time() - t0), "s")
    e = part_e(); print("e", round(time.time() - t0), "s")
    f = part_f(); print("f", round(time.time() - t0), "s")
    g = part_g(); print("g", round(time.time() - t0), "s")
    h = part_h(); print("h", round(time.time() - t0), "s")
    save_json("02_failure", dict(trials=TRIALS, policy_horizon=T_POLICY, a=a, b=b, c=c, d=d, e=e, f=f, g=g, h=h))
    figures(a, b, d, e, f)
    print("total", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
