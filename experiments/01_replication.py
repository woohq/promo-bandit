"""Replication of the simulations in Zhou et al. (2021), Figures 2 to 7.

Each plotted point is a separate run with horizon T, because the policies use
T (through n = q ln T and the confidence radius). All settings follow the
paper's Section 5. The policies are implemented in the literal reading of the
paper's pseudocode; `reading_sensitivity` reports how much other readings of
the text move the Figure 2 numbers.

PAPER_READOFF holds values read by eye off the published plots at the largest
horizon. They are approximate and are there only to size the gap.
"""

import time

import numpy as np
from common import mean_se, plt, save_fig, save_json, series, style

from promo.model import Env, simulate
from promo.policies import ALnETC, NoIncentive, UCBList

TRIALS = 1000
PAPER_READOFF = {
    "fig2": {"T": 20000, "ALnETC": {"regret": 1050, "payment": 1950}, "Exploration only": {"regret": 3900, "payment": 1150}, "No incentive": {"regret": 4000, "payment": 0}},
    "fig4": {"T": 4000, "ALnETC": {"regret": 950, "payment": 2800}, "UCB-List": {"regret": 420, "payment": 1350}},
    "fig5": {"T": 4000, "ALnETC": {"regret": 680, "payment": 2800}, "UCB-List": {"regret": 230, "payment": 1350}},
    "fig6": {"T": 4000, "ALnETC": {"regret": 1100, "payment": 2900}, "UCB-List": {"regret": 600, "payment": 1400}},
    "fig7": {"T": 4000, "ALnETC": {"regret": 950, "payment": 4100}, "UCB-List": {"regret": 420, "payment": 1950}},
}


def sweep(env, make_policy, horizons, seed):
    """Run one policy at each horizon; return mean and standard error of regret and payment."""
    rows = []
    for i, T in enumerate(horizons):
        out = simulate(env, make_policy(), T, TRIALS, seed=seed + i)
        r, rse = mean_se(out["regret"])
        p, pse = mean_se(out["payment"])
        rows.append(dict(T=T, regret=r, regret_se=rse, payment=p, payment_se=pse))
    return rows


def panel(axes, curves, title):
    """Draw regret and payment against horizon for a set of named curves."""
    for j, key in enumerate(("regret", "payment")):
        ax = axes[j]
        for i, (name, rows) in enumerate(curves.items()):
            T = [r["T"] / 1000 for r in rows]
            ax.errorbar(T, [r[key] for r in rows], yerr=[2 * r[key + "_se"] for r in rows], label=name, capsize=2, **series(i))
        ax.set_xlabel("horizon T (thousands)")
        ax.set_ylabel("mean regret" if key == "regret" else "mean total payment")
        ax.set_title(f"{title}: {key}")
    axes[0].legend()


def main():
    """Run all replication sweeps and write results and figures."""
    style()
    t0 = time.time()
    results = {"trials": TRIALS, "paper_readoff": PAPER_READOFF}

    # Figure 2: ALnETC against the two baselines.
    env2 = Env([0.3, 0.5], [100, 1], alpha=1.5, G=1.5, b=1.5)
    h2 = [1000, 2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000]
    fig2 = {
        "No incentive": sweep(env2, NoIncentive, h2, 100),
        "Exploration only": sweep(env2, lambda: ALnETC(15, exploit=False), h2, 200),
        "ALnETC": sweep(env2, lambda: ALnETC(15), h2, 300),
    }
    results["fig2"] = fig2
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    panel(axes, fig2, "Fig. 2 setting")
    fig.tight_layout()
    save_fig(fig, "01_replication_fig2")
    print("fig2 done", round(time.time() - t0), "s")

    # Figure 3: conditions of the theorems violated.
    h3 = [2000, 5000, 10000, 15000, 20000]
    fig3 = {}
    for pname, make in (("ALnETC", lambda: ALnETC(15)), ("UCB-List", UCBList)):
        curves = {}
        for label, kw in (("alpha = 0.2", dict(alpha=0.2)), ("alpha = 1.0", dict(alpha=1.0)), ("G = 0.2", dict(G=0.2)), ("G = 0.5", dict(G=0.5)), ("control (alpha 1.5, G 1.5)", {})):
            env = Env([0.3, 0.5], [100, 1], **{**dict(alpha=1.5, G=1.5, b=1.5), **kw})
            curves[label] = sweep(env, make, h3, 400)
        fig3[pname] = curves
    results["fig3"] = fig3
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for ax, (pname, curves) in zip(axes, fig3.items()):
        for i, (label, rows) in enumerate(curves.items()):
            ax.errorbar([r["T"] / 1000 for r in rows], [r["regret"] for r in rows], yerr=[2 * r["regret_se"] for r in rows], label=label, capsize=2, **series(i))
        ax.set_title(f"Fig. 3 setting: {pname}")
        ax.set_xlabel("horizon T (thousands)")
    axes[0].set_ylabel("mean regret")
    axes[0].legend()
    fig.tight_layout()
    save_fig(fig, "01_replication_fig3")
    print("fig3 done", round(time.time() - t0), "s")

    # Figures 4 to 7: ALnETC against UCB-List on three arms.
    h4 = [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000]
    base = dict(mu=[0.2, 0.4, 0.6], theta=[10, 10, 1], alpha=1.5, G=1.2, b=1.2)
    settings = {
        "fig4": ("benchmark", {}),
        "fig5": ("alpha = 2", dict(alpha=2.0)),
        "fig6": ("theta = [50, 50, 1]", dict(theta=[50, 50, 1])),
        "fig7": ("b = 1.8", dict(G=1.8, b=1.8)),
    }
    fig, axes = plt.subplots(4, 2, figsize=(7.2, 9.6))
    for row, (key, (title, kw)) in enumerate(settings.items()):
        env = Env(**{**base, **kw})
        curves = {"ALnETC": sweep(env, lambda: ALnETC(20), h4, 500), "UCB-List": sweep(env, UCBList, h4, 600)}
        results[key] = curves
        panel(axes[row], curves, f"Fig. {key[3]} setting ({title})")
    fig.tight_layout()
    save_fig(fig, "01_replication_fig4to7")
    print("fig4-7 done", round(time.time() - t0), "s")

    # How much the open details of the pseudocode matter, on the Figure 2 setting.
    readings = []
    for explore_by in ("reward", "pulls"):
        for dominance in ("reward", "stock"):
            out = simulate(env2, ALnETC(15, explore_by=explore_by, dominance=dominance), 20000, TRIALS, seed=700)
            r, rse = mean_se(out["regret"])
            p, pse = mean_se(out["payment"])
            readings.append(dict(explore_by=explore_by, dominance=dominance, regret=r, regret_se=rse, payment=p, payment_se=pse,
                                 stop_time=float(out["stop_time"].mean()), S_stop=out["S_stop"].mean(axis=0)))
    results["reading_sensitivity"] = readings

    # Second protocol: one run per setting with the policy horizon fixed at 20000,
    # reading regret and payment off inside the run. The three-arm payment curves in
    # the paper match this protocol, not a separate run per plotted horizon.
    marks = [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 20000]
    fixed = {}
    for key, (title, kw) in settings.items():
        env = Env(**{**base, **kw})
        fixed[key] = {}
        for pname, make, sd in (("ALnETC", lambda: ALnETC(20), 800), ("UCB-List", UCBList, 900)):
            out = simulate(env, make(), 20000, TRIALS, seed=sd, checkpoints=marks)
            fixed[key][pname] = dict(t=marks, regret=out["checkpoint_regret"].mean(axis=1), payment=out["checkpoint_payment"].mean(axis=1))
    results["fixed_horizon_20000"] = fixed

    # Which dominance reading the paper ran: the Figure 6 setting (head starts of 50)
    # is the one three-arm figure where reward and stock dominance differ.
    env6 = Env(**{**base, **settings["fig6"][1]})
    dom = {}
    for k, d in enumerate(("reward", "stock")):
        for pname, make in (("ALnETC", lambda: ALnETC(20, dominance=d)), ("UCB-List", lambda: UCBList(dominance=d))):
            out = simulate(env6, make(), 20000, TRIALS, seed=950 + k)
            dom[f"{pname}, dominance on {d}"] = dict(regret=float(out["regret"].mean()), payment=float(out["payment"].mean()))
    results["fig6_dominance_reading"] = dom
    save_json("01_replication", results)

    print("\nFixed policy horizon 20000 (values inside one run) against the paper's plots:")
    for key in ("fig4", "fig5", "fig6", "fig7"):
        for name in ("ALnETC", "UCB-List"):
            f, ref = fixed[key][name], PAPER_READOFF[key][name]
            print(f"  {key} {name:9s} payment at t=4000 {f['payment'][-2]:6.0f} (paper ~{ref['payment']})   regret at t=4000 {f['regret'][-2]:5.0f}, at t=20000 {f['regret'][-1]:5.0f} (paper ~{ref['regret']})")

    print("\nLargest-horizon comparison with values read off the paper's plots (approximate):")
    for key in ("fig2", "fig4", "fig5", "fig6", "fig7"):
        for name, ref in PAPER_READOFF[key].items():
            if isinstance(ref, dict):
                mine = results[key][name][-1]
                print(f"  {key} {name:17s} regret {mine['regret']:7.0f} (paper ~{ref['regret']})   payment {mine['payment']:7.0f} (paper ~{ref['payment']})")
    print("\nReading sensitivity, Fig. 2 setting, T = 20000:")
    for r in readings:
        print(f"  explore by {r['explore_by']:6s} dominance on {r['dominance']:6s} regret {r['regret']:6.0f} +- {r['regret_se']:.0f}  payment {r['payment']:6.0f}  stop {r['stop_time']:.0f}  S at stop {np.round(r['S_stop'])}")
    print("\nDominance reading, Fig. 6 setting, one run with T = 20000 (paper: ALnETC ~1100 / ~2900, UCB-List ~600 / ~1400):")
    for k, v in dom.items():
        print(f"  {k:30s} regret {v['regret']:6.0f}  payment {v['payment']:6.0f}")
    print("total", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
