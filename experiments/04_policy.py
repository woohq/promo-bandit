"""The learning policy against the paper's policies, simple fixes, and an oracle.

Policies compared:
  ALnETC, UCB-List               the paper's policies (literal reading)
  UCB-List + stock dominance     a fix that needs theta but not alpha: stop
                                 when the chosen arm holds half of all stock
  UCB-List + preference dom.     stop when the arm's unpaid choice probability
                                 reaches one half (needs theta and alpha)
  LearnAndRace                   ours: learns alpha, stops by the race test
  LearnAndRace + share           ours, also requiring an estimated unpaid
                                 choice probability of one half
  OracleRace                     knows mu and alpha; pays the best arm from
                                 the first step and stops by the race test

Metrics, per instance: probability that the best arm ends with the monopoly
(payments followed to their end, then the event-driven race), regret at the
horizon, and total payment.

Parts:
  a  table over instances
  b  payment against success and against regret on one hard instance,
     sweeping each policy's knob
  c  alpha <= 1: what a promotion buys when there is no monopoly
"""

import time

import numpy as np
from common import mean_se, plt, prop_se, save_fig, save_json, series, style

from promo.model import Env, simulate
from promo.policies import ALnETC, LearnAndRace, NoIncentive, OracleRace, UCBList
from promo.race import eventual_winner

TRIALS = 1000


def evaluate(env, policy, T, seed, trials=TRIALS):
    """Run one policy on one instance and return its summary metrics."""
    out = simulate(env, policy, T, trials, seed=seed)
    info = out["policy_info"]
    row = {}
    row["regret"], row["regret_se"] = mean_se(out["regret"])
    row["payment"], row["payment_se"] = mean_se(out["payment"])
    # covariance of the two means, so that regret + price * payment has a standard error
    row["regret_payment_cov"] = float(np.cov(out["regret"], out["payment"])[0, 1] / trials)
    row["stop_time"] = float(out["stop_time"].mean())
    row["still_paying_at_T"] = float((out["stop_time"] >= T).mean())
    share = out["tail_pulls"][:, env.best] / out["tail_pulls"].sum(axis=1)
    row["best_share_last_tenth"] = float(share.mean())
    if env.alpha > 1 and env.feedback is None:
        winner = eventual_winner(env, out["S_stop"], np.random.default_rng(seed + 50_000))
        ok = (winner == env.best) & (out["stop_time"] < T)
        row["success"] = float(ok.mean())
        row["success_se"] = prop_se(row["success"], trials)
    if "ahat" in info:
        row["chose_best"] = float((info["ahat"] == env.best).mean())
    if "alpha_hat" in info:
        row["alpha_hat"] = float(info["alpha_hat"].mean())
        row["alpha_lo"] = float(info["alpha_lo"].mean())
        row["alpha_hi"] = float(info["alpha_hi"].mean())
        row["declined"] = float(info["declined"].mean())
    return row


def policies(q):
    """The comparison set, as name -> factory. q is ALnETC's parameter for the instance."""
    return {
        "ALnETC": lambda: ALnETC(q),
        "UCB-List": lambda: UCBList(),
        "UCB-List + stock dominance": lambda: UCBList(dominance="stock"),
        "UCB-List + preference dominance": lambda: UCBList(dominance="preference"),
        "LearnAndRace": lambda: LearnAndRace(0.05),
        "LearnAndRace + share": lambda: LearnAndRace(0.05, min_share=0.5),
        "OracleRace": lambda: OracleRace(0.05),
        "OracleRace + share": lambda: OracleRace(0.05, min_share=0.5),
    }


def part_a():
    """Table over instances."""
    two = dict(mu=[0.3, 0.5], G=1.5, b=1.5)
    three = dict(mu=[0.2, 0.4, 0.6], G=1.2, b=1.2)
    instances = {
        "2 arms, theta 100, alpha 1.5 (paper Fig. 2)": (Env(theta=[100, 1], alpha=1.5, **two), 15, 20000),
        "2 arms, theta 300, alpha 1.5": (Env(theta=[300, 1], alpha=1.5, **two), 15, 20000),
        "2 arms, theta 1000, alpha 1.5": (Env(theta=[1000, 1], alpha=1.5, **two), 15, 20000),
        "2 arms, theta 150, alpha 2": (Env(theta=[150, 1], alpha=2.0, **two), 15, 20000),
        "2 arms, theta 100, alpha 1.2": (Env(theta=[100, 1], alpha=1.2, **two), 15, 20000),
        "3 arms, theta 10, alpha 1.5 (paper Fig. 4)": (Env(theta=[10, 10, 1], alpha=1.5, **three), 20, 20000),
        "3 arms, theta 200, alpha 1.5": (Env(theta=[200, 200, 1], alpha=1.5, **three), 20, 20000),
    }
    res = {}
    for i, (iname, (env, q, T)) in enumerate(instances.items()):
        res[iname] = {}
        print(iname)
        for j, (pname, make) in enumerate(policies(q).items()):
            row = evaluate(env, make(), T, seed=100 * i + j)
            res[iname][pname] = row
            extra = f"  alpha_hat {row['alpha_hat']:.2f} [{row['alpha_lo']:.2f}, {row['alpha_hi']:.2f}]" if "alpha_hat" in row else ""
            print(f"   {pname:32s} success {row['success']:.3f}  regret {row['regret']:7.0f}  payment {row['payment']:7.0f}  stop {row['stop_time']:6.0f}{extra}")
    return res


def part_b():
    """Sweep each policy's knob on the theta = 300 two-arm instance."""
    env = Env([0.3, 0.5], [300, 1], alpha=1.5, G=1.5, b=1.5)
    T = 20000
    sweeps = {
        "ALnETC (q)": [(q, lambda q=q: ALnETC(q)) for q in (5, 10, 15, 20, 25, 30, 40, 60)],
        "UCB-List": [(None, lambda: UCBList())],
        "UCB-List + stock dominance": [(None, lambda: UCBList(dominance="stock"))],
        "LearnAndRace (delta)": [(d, lambda d=d: LearnAndRace(d)) for d in (0.5, 0.3, 0.1, 0.05, 0.01, 0.001)],
        "LearnAndRace + share (delta)": [(d, lambda d=d: LearnAndRace(d, min_share=0.5)) for d in (0.3, 0.05, 0.001)],
        "OracleRace (delta)": [(d, lambda d=d: OracleRace(d)) for d in (0.5, 0.3, 0.1, 0.05, 0.01, 0.001)],
        "OracleRace + share (delta)": [(d, lambda d=d: OracleRace(d, min_share=0.5)) for d in (0.05,)],
    }
    res = {}
    seed = 9000
    for name, pts in sweeps.items():
        res[name] = []
        for knob, make in pts:
            seed += 1
            row = evaluate(env, make(), T, seed)
            row["knob"] = knob
            res[name].append(row)
        print(f"b: {name}: " + " | ".join(f"{r['knob']}: pay {r['payment']:.0f} succ {r['success']:.2f} regret {r['regret']:.0f}" for r in res[name]))
    return res


def part_c():
    """alpha <= 1 on the two-arm instance: no monopoly, so what does paying buy?"""
    res = {}
    for i, alpha in enumerate([0.6, 0.8, 1.0]):
        env = Env([0.3, 0.5], [100, 1], alpha=alpha, G=1.5, b=1.5)
        res[str(alpha)] = {}
        for j, (pname, make) in enumerate({"No incentive": NoIncentive, "UCB-List": UCBList, "LearnAndRace": lambda: LearnAndRace(0.05)}.items()):
            rows = {}
            for T in (20000, 100000):
                rows[str(T)] = evaluate(env, make(), T, seed=20000 + 100 * i + 10 * j + (T > 20000), trials=400)
            res[str(alpha)][pname] = rows
            print(f"c: alpha={alpha} {pname:13s} " + " | ".join(f"T={T}: regret {r['regret']:.0f} pay {r['payment']:.0f} best-arm share of last tenth {r['best_share_last_tenth']:.2f}" for T, r in rows.items()))
    return res


def figures(b):
    """Payment against success and against regret for the sweeps in part b.

    If experiment 07 has been run, its priced policies on the same instance
    are added (one point per price).
    """
    import json

    from common import RESULTS

    style()
    curves = {k: v for k, v in b.items() if "share" not in k}
    priced = RESULTS / "07_priced.json"
    if priced.exists():
        inst = json.load(open(priced))["instances"]["2 arms, theta 300"]
        curves["LearnAndRace priced (price)"] = inst["LearnAndRace priced"]
        curves["OracleRace priced (price)"] = inst["OracleRace priced"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for i, (name, rows) in enumerate(curves.items()):
        rows = sorted(rows, key=lambda r: r["payment"])
        for ax, key in zip(axes, ("success", "regret")):
            ax.plot([r["payment"] for r in rows], [r[key] for r in rows], label=name, **series(i))
    axes[0].set_ylabel("P(best arm wins)")
    axes[1].set_ylabel("mean regret at T = 20000")
    for ax in axes:
        ax.set_xlabel("mean total payment")
        ax.set_xlim(0, 7000)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, ncol=4, loc="lower center", frameon=False)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save_fig(fig, "04_policy_frontier")


def main():
    """Run every part and save results and figures. `figs` redraws from saved results."""
    import json
    import sys

    from common import RESULTS

    if len(sys.argv) > 1 and sys.argv[1] == "figs":
        return figures(json.load(open(RESULTS / "04_policy.json"))["b"])
    t0 = time.time()
    a = part_a(); print("a", round(time.time() - t0), "s")
    b = part_b(); print("b", round(time.time() - t0), "s")
    c = part_c(); print("c", round(time.time() - t0), "s")
    save_json("04_policy", dict(trials=TRIALS, a=a, b=b, c=c))
    figures(b)
    print("total", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
