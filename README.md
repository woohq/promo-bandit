# promo-bandit

Code for a CS 2242 final project on *Incentivized Bandit Learning with
Self-Reinforcing User Preferences* (Zhou, Liu, Dong, Deng, ICML 2021).

It contains an implementation of the paper's two policies, a study of when
their stopping rule fails at finite horizons, an estimator for the feedback
exponent, and a policy that learns the exponent and stops by a race test or,
given a price for payment, by predicted cost.

## Layout

    promo/model.py      the environment and the step-by-step simulator
    promo/policies.py   ALnETC, UCB-List, baselines, OracleRace, LearnAndRace
    promo/theory.py     explosion times, catch-up fraction, win probability,
                        mean-path prediction of regret
    promo/race.py       event-driven simulation of the unpaid phase
    promo/estimate.py   grid likelihood for the feedback exponent alpha
    experiments/        one script per group of results
    tests/              sanity and cross-check tests
    results/, figures/  outputs written by the experiment scripts
    paper/paper.tex     the report (build with `tectonic paper.tex` from paper/)

## Running

    uv sync
    uv run pytest
    uv run python experiments/01_replication.py   # paper Figures 2 to 7
    uv run python experiments/02_failure.py       # failure threshold
    uv run python experiments/03_estimator.py     # learning alpha
    uv run python experiments/04_policy.py        # policy comparison
    uv run python experiments/05_stress.py        # stress inputs
    uv run python experiments/06_regimes.py       # weak, linear, strong feedback
    uv run python experiments/07_priced.py        # stopping by price
    uv run python experiments/08_scaling.py       # 5 to 50 arms
    uv run python experiments/09_predictor.py     # predictions against simulation
    uv run python experiments/10_movielens.py     # real head starts and qualities
    ./run_all.sh                                  # everything (about two hours)

Scripts 02, 03, 04, and 07 accept the argument `figs` to redraw their figures
from saved results.

`10_movielens.py` downloads the MovieLens 1M dataset (about 6 MB, from
grouplens.org) into `data/` on first use. The dataset is not included here.

Every script fixes its seeds, writes `results/<name>.json` with its
parameters and standard errors, and writes its figures to `figures/`.

## Where the paper's numbers come from

| Paper item | Script |
|---|---|
| Table 1 and the two-arm replication (Section 3) | `01_replication.py` |
| The paper's Figure 4 curves read from its PDF (Section 3) | `paper_curves.py` |
| Figures 1 and 2, other readings of the pseudocode, direct Monte Carlo check (Sections 3 and 4.3) | `02_failure.py` |
| Win prediction beyond two arms (Section 4.2) | `09_predictor.py` |
| Table 2, real popularity profiles (Section 4.4) | `10_movielens.py` |
| Figure 3 (Section 5) | `03_estimator.py` |
| Table 3 (Section 6) | `04_policy.py` |
| Table 4, many arms (Section 7) | `08_scaling.py` |
| Weak and linear feedback, ten arms (Section 7) | `06_regimes.py` |
| Weak and linear feedback, two arms (Section 7) | `04_policy.py`, part c |
| Misspecified feedback (Section 7) | `05_stress.py` |

Each number in the paper appears in the matching `results/<name>.log`, except
the separate-run regrets at T of 2,000 and 3,000 in Section 3, which are in
`results/01_replication.json` and are printed by `paper_curves.py`, the
price thresholds in Section 6, which are computed from Table 3, and the
two-arm interval and decline rate under weak feedback in Section 7, which are
in `results/04_policy.json` (part c, `alpha_lo`, `alpha_hi`, `declined`). The
results also include work the paper does not report: stopping by a price on
payment (`07_priced.py`, the regret predictor in `09_predictor.py`, and the
priced rows of `08_scaling.py`), a third dominance rule ("preference"), the
paper's Figure 3 setting, per-trial regrets in `02_failure.py`, and additional
stress instances.

`paper_curves.py` is not part of `run_all.sh`. It needs PyMuPDF and downloads
the paper from arXiv: `uv run --with pymupdf python experiments/paper_curves.py`.
