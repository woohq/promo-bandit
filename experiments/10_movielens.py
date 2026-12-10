"""Head starts and qualities taken from real data (MovieLens 1M).

Every other experiment uses head starts chosen by hand. This one asks whether
real popularity and quality profiles fall where the dominance stopping rule
fails. An arm is a movie with at least 100 ratings:

  quality mu     fraction of its ratings that are 4 or 5 stars
  head start     1 + its number of 4 and 5 star ratings in the first half of
                 the data's timeline (accumulated reward, as in the model)

A pair is an incumbent (one of the 20 most-rated movies of a genre in the
first half) and a challenger from the same genre that is better and less
known. The feedback exponent is not observable here, so it is swept.

  a  census of every pair: where ALnETC stops (both rewards near n = q ln T,
     q the larger of 15 and the paper's Theorem 3 minimum) and what the race
     prediction says about that state
  b  simulation of a random sample of pairs at alpha = 1.5 for the published
     policies, the stock rule, and LearnAndRace

The data is downloaded to data/ on first use and is not part of the repository.
"""

import io
import time
import urllib.request
import zipfile
from collections import Counter
from multiprocessing import Pool

import numpy as np
from common import ROOT, save_json

from promo.model import Env
from promo.policies import ALnETC, LearnAndRace, UCBList
from promo.theory import win_probability

evaluate = __import__("04_policy").evaluate

URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
DATA = ROOT / "data" / "ml-1m"
T = 20000
G = B = 1.5
MIN_RATINGS = 100
TOP = 20
ALPHAS = (1.25, 1.5, 2.0)
SAMPLE = 120
TRIALS = 200


def load():
    """Return (ratings array of user, movie, stars, time; dict movie -> (title, genres))."""
    if not (DATA / "ratings.dat").exists():
        DATA.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL) as f:
            zipfile.ZipFile(io.BytesIO(f.read())).extractall(DATA.parent)
    ratings = np.array([line.split("::") for line in open(DATA / "ratings.dat")], dtype=np.int64)
    movies = {}
    for line in open(DATA / "movies.dat", encoding="latin-1"):
        i, title, genres = line.rstrip("\n").split("::")
        movies[int(i)] = (title, genres.split("|"))
    return ratings, movies


def build_pairs(ratings, movies):
    """All (incumbent, challenger) pairs as arrays mu_w, mu_c, theta_w, theta_c, plus their titles."""
    stars, when = ratings[:, 2], ratings[:, 3]
    early = when < np.quantile(when, 0.5)
    count = Counter(ratings[:, 1])
    count_early = Counter(ratings[early, 1])
    liked = Counter(ratings[stars >= 4, 1])
    liked_early = Counter(ratings[(stars >= 4) & early, 1])
    mu = {i: liked[i] / count[i] for i in count}
    theta = {i: liked_early[i] + 1.0 for i in count}
    pairs = {}
    for genre in sorted({g for _, gs in movies.values() for g in gs}):
        ids = sorted((i for i in count if genre in movies[i][1] and count[i] >= MIN_RATINGS), key=lambda i: (-count_early[i], i))
        for w in ids[:TOP]:
            for c in ids:
                if mu[c] > mu[w] and theta[c] < theta[w]:
                    pairs[(w, c)] = True
    keys = sorted(pairs)
    col = lambda d, k: np.array([d[p[k]] for p in keys])
    titles = [(movies[w][0], movies[c][0]) for w, c in keys]
    return col(mu, 0), col(mu, 1), col(theta, 0), col(theta, 1), titles


def alnetc_q(mu_w, mu_c):
    """The q used for ALnETC: the larger of 15 and the paper's Theorem 3 minimum."""
    return np.maximum(15.0, 2 * mu_w / (mu_c - mu_w) ** 2)


def census(mu_w, mu_c, th_w, th_c, alpha):
    """Classify every pair by where ALnETC stops and who the race prediction favors there."""
    n = alnetc_q(mu_w, mu_c) * np.log(T)
    # each arm needs n rewards, so exploration takes at least n / mu choices per arm
    cannot_finish = n / mu_w + n / mu_c > T
    win = np.array([
        win_probability(np.array([[k, k]]), np.array([a, b]), np.array([u, v]), alpha, 1)[0]
        for k, a, b, u, v in zip(n, th_w, th_c, mu_w, mu_c)
    ])
    return cannot_finish, win


def simulate_pair(args):
    """Run every policy on one pair; returns {policy: row}."""
    k, mu_w, mu_c, th_w, th_c = args
    env = Env(np.array([mu_w, mu_c]), np.array([th_w, th_c]), alpha=1.5, G=G, b=B)
    policies = {
        "ALnETC": lambda: ALnETC(float(alnetc_q(mu_w, mu_c))),
        "UCB-List": lambda: UCBList(),
        "UCB-List + stock dominance": lambda: UCBList(dominance="stock"),
        "LearnAndRace": lambda: LearnAndRace(0.05),
    }
    return k, {name: evaluate(env, make(), T, seed=100000 + 10 * k + j, trials=TRIALS) for j, (name, make) in enumerate(policies.items())}


def main():
    """Run the census and the sampled simulation and save both."""
    t0 = time.time()
    mu_w, mu_c, th_w, th_c, titles = build_pairs(*load())
    gap = mu_c - mu_w
    print(f"pairs {len(gap)}  median quality gap {np.median(gap):.3f}  median head start: incumbent {np.median(th_w):.0f}, challenger {np.median(th_c):.0f}")
    print(f"share of pairs with gap >= 0.1: {(gap >= 0.1).mean():.2f}")
    res = dict(T=T, G=G, pairs=len(gap), census={}, sample={})

    for alpha in ALPHAS:
        cannot, win = census(mu_w, mu_c, th_w, th_c, alpha)
        lose = ~cannot & (win < 0.5)
        big = gap >= 0.1
        flat = np.array([win_probability(np.array([[15 * np.log(T)] * 2]), np.array([a, b]), np.array([u, v]), alpha, 1)[0] for a, b, u, v in zip(th_w, th_c, mu_w, mu_c)])
        row = dict(cannot_finish=cannot.mean(), stops_and_loses=lose.mean(), stops_and_wins=(~cannot & (win >= 0.5)).mean(),
                   loses_given_big_gap=lose[big].mean(), mean_win_given_stops=win[~cannot].mean(), loses_with_q15=(flat < 0.5).mean())
        res["census"][str(alpha)] = row
        print(f"a: alpha {alpha}: cannot finish exploring {row['cannot_finish']:.3f}  stops, predicted to lose {row['stops_and_loses']:.3f}  "
              f"stops, predicted to win {row['stops_and_wins']:.3f}  | gap >= 0.1: predicted to lose {row['loses_given_big_gap']:.3f}  | q = 15 for every pair: predicted to lose {row['loses_with_q15']:.3f}", flush=True)
    print("a", round(time.time() - t0), "s", flush=True)

    rng = np.random.default_rng(2026)
    pick = np.sort(rng.choice(len(gap), SAMPLE, replace=False))
    cannot, win = census(mu_w, mu_c, th_w, th_c, 1.5)
    with Pool(8) as pool:
        out = dict(pool.map(simulate_pair, [(int(k), mu_w[k], mu_c[k], th_w[k], th_c[k]) for k in pick]))
    names = list(out[int(pick[0])])
    for name in names:
        rows = [out[int(k)][name] for k in pick]
        s = np.array([r["success"] for r in rows])
        summary = dict(mean_success=s.mean(), pairs_below_half=(s < 0.5).mean(), mean_regret=np.mean([r["regret"] for r in rows]),
                       mean_payment=np.mean([r["payment"] for r in rows]), still_paying_at_T=np.mean([r["still_paying_at_T"] for r in rows]))
        res["sample"][name] = summary
        print(f"b: {name:28s} mean success {summary['mean_success']:.3f}  pairs with success < 0.5: {summary['pairs_below_half']:.3f}  "
              f"regret {summary['mean_regret']:6.0f}  payment {summary['mean_payment']:6.0f}  still paying at T {summary['still_paying_at_T']:.3f}", flush=True)
    sim = np.array([out[int(k)]["ALnETC"]["success"] for k in pick])
    pred = np.where(cannot[pick], 0.0, win[pick])
    print(f"b: ALnETC, census against simulation on the {SAMPLE} sampled pairs: mean predicted {pred.mean():.3f}, mean simulated {sim.mean():.3f}, "
          f"same side of one half on {((pred < 0.5) == (sim < 0.5)).mean():.3f} of pairs, mean absolute difference {np.abs(pred - sim).mean():.3f}", flush=True)
    # pairs where every policy stops paying before T in most trials
    done = [k for k in pick if all(out[int(k)][name]["still_paying_at_T"] < 0.5 for name in names)]
    res["sample"]["finished_pairs"] = len(done)
    for name in names:
        rows = [out[int(k)][name] for k in done]
        s = np.array([r["success"] for r in rows])
        fin = dict(mean_success=s.mean(), pairs_below_half=int((s < 0.5).sum()), mean_regret=np.mean([r["regret"] for r in rows]), mean_payment=np.mean([r["payment"] for r in rows]))
        res["sample"][name]["finished"] = fin
        print(f"b: on the {len(done)} pairs where exploration finishes: {name:28s} mean success {fin['mean_success']:.3f}  pairs with success < 0.5: {fin['pairs_below_half']:2d}  "
              f"regret {fin['mean_regret']:6.0f}  payment {fin['mean_payment']:6.0f}", flush=True)
    worst = sorted(done, key=lambda k: out[int(k)]["ALnETC"]["success"] + out[int(k)]["UCB-List"]["success"])[:5]
    for k in worst:
        o = out[int(k)]
        print(f"b: example  {titles[k][1][:30]:30s} (mu {mu_c[k]:.2f}, head start {th_c[k]:.0f})  against  {titles[k][0][:30]:30s} (mu {mu_w[k]:.2f}, head start {th_w[k]:.0f}):  "
              + "  ".join(f"{name} {o[name]['success']:.2f}" for name in names), flush=True)
    res["sample"]["per_pair"] = {str(int(k)): dict(incumbent=titles[k][0], challenger=titles[k][1], mu=[mu_w[k], mu_c[k]], theta=[th_w[k], th_c[k]],
                                                   predicted=pred[list(pick).index(k)], rows=out[int(k)]) for k in pick}
    save_json("10_movielens", res)
    print("total", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
