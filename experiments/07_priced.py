"""Stopping by price: one number for the trade-off between regret and payment.

A platform that values a unit of payment at `price` units of reward wants to
minimize   J = regret + price * payment.   The paper's policies and the
stock-dominance fix have no way to respond to the price. LearnAndRace with
`price` set keeps paying, once the race is safe, while its prediction of J
still falls (promo.policies.worth_paying_on). OracleRace with the same price
knows mu and alpha and pays the best arm from the first step: it shows what
is left to gain.

For every instance the script prints J at each price for the fixed policies
and, for the priced policies, J at the price they were given.
"""

import sys
import time

import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator
from common import combined, plt, save_fig, save_json, series, style

from promo.model import Env
from promo.policies import ALnETC, LearnAndRace, OracleRace, UCBList

evaluate = __import__("04_policy").evaluate

PRICES = (0.03, 0.1, 0.3, 1.0)
FIXED = ("ALnETC", "UCB-List", "UCB-List + stock dominance", "LearnAndRace", "LearnAndRace + share")


def instances():
    """name -> (env, q for ALnETC, horizon, trials, like_every)."""
    two = dict(mu=[0.3, 0.5], alpha=1.5, G=1.5, b=1.5)
    mu10 = np.linspace(0.2, 0.6, 10)
    theta10 = np.round(200 / np.arange(1, 11) ** 1.2) + 1
    return {
        "2 arms, theta 100": (Env(theta=[100, 1], **two), 15, 20000, 500, 1),
        "2 arms, theta 300": (Env(theta=[300, 1], **two), 15, 20000, 500, 1),
        "2 arms, theta 1000": (Env(theta=[1000, 1], **two), 15, 20000, 500, 1),
        "2 arms, theta 300, T 5000": (Env(theta=[300, 1], **two), 15, 5000, 500, 1),
        "2 arms, theta 300, T 100000": (Env(theta=[300, 1], **two), 15, 100000, 500, 1),
        "3 arms, theta 200": (Env([0.2, 0.4, 0.6], [200, 200, 1], alpha=1.5, G=1.2, b=1.2), 20, 20000, 500, 1),
        "10 arms": (Env(mu10, theta10, alpha=1.5, G=1.5, b=1.5), 20, 60000, 200, 2),
    }


def run():
    """Evaluate every policy on every instance."""
    res = {}
    for i, (iname, (env, q, T, trials, le)) in enumerate(instances().items()):
        fixed = {
            "ALnETC": lambda: ALnETC(q),
            "UCB-List": lambda: UCBList(),
            "UCB-List + stock dominance": lambda: UCBList(dominance="stock"),
            "LearnAndRace": lambda: LearnAndRace(0.05, like_every=le),
            "LearnAndRace + share": lambda: LearnAndRace(0.05, min_share=0.5, like_every=le),
        }
        res[iname] = {}
        print(f"{iname}  (T={T}, trials={trials})", flush=True)
        print("   " + " " * 30 + "".join(f"  J@{p:<9}" for p in PRICES) + "   success  regret  payment", flush=True)
        for j, (pname, make) in enumerate(fixed.items()):
            if iname == "10 arms" and pname == "ALnETC":
                continue  # q ln T rewards on every arm does not finish; see 05_stress
            row = evaluate(env, make(), T, seed=70000 + 100 * i + j, trials=trials)
            res[iname][pname] = row
            print(f"   {pname:30s}" + "".join("  {:6.0f}+-{:<3.0f}".format(*combined(row, p)) for p in PRICES) + f"   {row['success']:.3f}  {row['regret']:6.0f}  {row['payment']:7.0f}", flush=True)
        for kind, cls in (("LearnAndRace priced", LearnAndRace), ("OracleRace priced", OracleRace)):
            rows = []
            for j, p in enumerate(PRICES):
                kw = dict(like_every=le) if cls is LearnAndRace else {}
                row = evaluate(env, cls(0.05, price=p, **kw), T, seed=70050 + 100 * i + 10 * (cls is OracleRace) + j, trials=trials)
                row["price"] = p
                rows.append(row)
            res[iname][kind] = rows
            print(f"   {kind:30s}" + "".join("  {:6.0f}+-{:<3.0f}".format(*combined(r, r["price"])) for r in rows)
                  + "   " + " | ".join(f"succ {r['success']:.2f} reg {r['regret']:.0f} pay {r['payment']:.0f}" for r in rows), flush=True)
    return res


def figures(res):
    """J against price for each instance, one panel per instance."""
    style()
    names = list(res)
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 3.9))
    axes = axes.ravel()
    order = [n for n in FIXED if n != "LearnAndRace + share"] + ["LearnAndRace priced", "OracleRace priced"]
    for ax, iname in zip(axes, names):
        for k, pname in enumerate(order):
            r = res[iname].get(pname)
            if r is None:
                continue
            if isinstance(r, list):
                y = [x["regret"] + x["price"] * x["payment"] for x in r]
            else:
                y = [r["regret"] + p * r["payment"] for p in PRICES]
            ax.plot(PRICES, y, label=pname, **series(k))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(iname, fontsize=7)
        ax.tick_params(labelsize=6, which="both")
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xticks(PRICES, [str(p) for p in PRICES])
    for ax in axes[4:7]:
        ax.set_xlabel("price of a unit of payment")
    axes[0].set_ylabel("regret + price x payment")
    axes[4].set_ylabel("regret + price x payment")
    axes[7].axis("off")
    h, l = axes[0].get_legend_handles_labels()
    axes[7].legend(h, l, fontsize=6.5, loc="center", frameon=False)
    fig.tight_layout()
    save_fig(fig, "07_priced")


def main():
    """Run, or redraw from saved results with the argument `figs`."""
    import json
    from common import RESULTS

    if len(sys.argv) > 1 and sys.argv[1] == "figs":
        res = json.load(open(RESULTS / "07_priced.json"))["instances"]
    else:
        t0 = time.time()
        res = run()
        save_json("07_priced", dict(prices=PRICES, instances=res))
        print("total", round(time.time() - t0), "s")
    figures(res)


if __name__ == "__main__":
    main()
