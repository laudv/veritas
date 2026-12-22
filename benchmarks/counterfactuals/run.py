"""Counterfactual queries: an adversarial example that is also normal.

For each example x with label l (correctly classified), within the box
|x' - x|_inf < delta: is there an x' that the classifier predicts as the
other class and that an isolation forest finds at least as normal as x?
Two ensembles take part:

- f: the classifier for label 0, the classifier with negated leaf values
  for label 1, so that f(x') > 0 is the other class;
- L: the isolation forest's mean path length (a longer path is more
  normal; the anomaly score is -2^(-L / c), c the forest's normalization).

The query asks for f(x') > 0 and L(x') >= L_min, L_min = L(x) times
--normality-factor (default 1: x' at least as normal as x; e.g. 1.05: x'
clearly more normal than x, which turns more queries unsat). One Veritas
search answers it; --main-ensemble says which ensemble is the objective and
which one the derived feature (v1's DerivedFeature), constrained by the
prune box:

- classifier: max f(x'), states with a bound of at most 0 dropped, and
  L(x') >= L_min as the derived feature;
- iforest: max L(x'), states with a bound below L_min dropped, and
  f(x') > 0 as the derived feature. With best-first search, the first
  solution is the most normal counterfactual.

Both stop at their first solution, which is a counterfactual (sat); no
solution with no open states left is a proof that none exists within delta
(unsat). So the two encodings answer the same query, and compare.py flags
conflicting answers.

The isolation forest's constraint rarely decides a query: in a pilot (30
examples per dataset), almost every unsat query had no adversarial example
within delta at all, and a stricter threshold (the median path length of
the training data) only added queries that the root's bound already
decides (0 steps). With the classifier as the objective, the constraint
mostly makes the search for a solution longer.

A query runs until it is answered or the last checkpoint (--checkpoints,
default 1,10,60 s) passes (common.step_until_answer); the bound at each
checkpoint that passes before the answer is logged. The example of a sat
answer (the closest point of the solution box) is checked: "verified" says
whether the classifier predicts the other class and its path length is at
least L_min.

The models are those of benchmarks/models.py ($PINAC_SCRATCH/models): the
robustness experiment's XGBoost model and an isolation forest of 100 trees
per dataset. The examples are the first --num-examples rows of the model's
test set (from prada) that the model classifies correctly. delta is fixed
per dataset (DATASETS), chosen in a pilot for a mix of sat and unsat
queries with a tail of hard sat queries.

Run it against a version built by benchmarks/build_version.sh (v1 only):

    VERITAS_PKG=build/versions/v1/pkg python benchmarks/counterfactuals/run.py \\
        covtype --out results/v1-covtype.jsonl

Writes one JSON line per query (appended to --out). load_results reads
these files as a pandas DataFrame, without Veritas:

    sys.path.insert(0, "benchmarks/counterfactuals")
    import run
    df = run.load_results("results/*.jsonl")
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402  (benchmarks/common.py)
import models  # noqa: E402  (benchmarks/models.py)

# dataset: (classifier, isolation forest, delta)
DATASETS = {
    "covtype": ("covtype-xgb-80x8", "covtype-iforest-100", 0.03),
    "ijcnn1": ("ijcnn1-xgb-60x8", "ijcnn1-iforest-100", 0.04),
    "webspam": ("webspam-xgb-100x8", "webspam-iforest-100", 0.0024),
}
NUM_EXAMPLES = 100


def examples(at, name, n):
    """The first n test rows that the model classifies correctly: (X, y,
    rows), X as float64 (the float32 values of the data)."""
    X, y, rows = models.test_set(name)
    X = X.astype(np.float64)
    pred = (np.asarray(at.eval(X)).ravel() > 0).astype(int)
    keep = np.flatnonzero(pred == y)[:n]
    if len(keep) < n:
        raise RuntimeError(f"{name}: only {len(keep)} correctly classified test rows")
    return X[keep], y[keep], rows[keep]


def run_query(veritas, f, iforest, x, min_path_length, delta, checkpoints, args):
    """One search, until it answers or the last checkpoint passes. The time
    includes building the search. Returns (answer, time, search, bounds)."""
    strict = np.nextafter(0.0, 1.0)  # f(x') > 0: strictly the other class
    config = veritas.Config(getattr(veritas.HeuristicType, args.heuristic))
    config.focal_eps = args.focal_eps
    config.max_focal_size = args.max_focal_size
    config.max_memory = args.max_memory
    if args.expansion_tree_choice:
        config.expansion_tree_choice = getattr(veritas.ExpansionTreeChoice, args.expansion_tree_choice)
    config.stop_when_optimal = True
    config.stop_when_num_solutions_exceeds = 1  # num_solutions() >= 1
    box = [veritas.Interval(v - delta, v + delta) for v in x]
    if args.main_ensemble == "classifier":
        main, derived = f, iforest
        config.ignore_state_when_worse_than = strict
        box.append(veritas.Interval.from_lo(min_path_length))
    else:
        main, derived = iforest, f
        config.ignore_state_when_worse_than = min_path_length
        box.append(veritas.Interval.from_lo(strict))

    t0 = time.perf_counter()
    s = config.get_search(main, box, [veritas.DerivedFeature(derived, len(x))])
    answer, bounds = common.step_until_answer(s, t0, checkpoints)
    return answer, time.perf_counter() - t0, s, bounds


def load_results(paths):
    """One row per query (from a glob, or a list of globs): the run's
    settings, the example, delta, path_length_x (L(x)) and min_path_length
    (L_min), the answer (sat,
    unsat, oom, timeout), time, steps, memory, verified, margin and
    path_length (sat only), and the bound at each checkpoint that passed
    before the answer (bound_<s>)."""
    import pandas as pd

    rows = []
    for r in common.read_jsonl(paths):
        for cp, bound in r.pop("bounds").items():
            r[f"bound_{cp}"] = bound
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=list(DATASETS))
    parser.add_argument("--out", required=True, help="JSON lines output file (appended to)")
    parser.add_argument("--examples", default=None, help="range a:b of example indices (default: all)")
    parser.add_argument("--num-examples", type=int, default=NUM_EXAMPLES)
    parser.add_argument("--delta", type=float, default=None, help="default: the dataset's (DATASETS)")
    parser.add_argument(
        "--normality-factor",
        type=float,
        default=1.0,
        help="x' must be this many times as normal as x (its minimum mean path length: factor * L(x))",
    )
    parser.add_argument(
        "--main-ensemble", choices=["classifier", "iforest"], default="classifier", help="the objective (see above)"
    )
    parser.add_argument("--heuristic", default="MAX_INCREMENTAL_OUTPUT", choices=["MAX_OUTPUT", "MAX_INCREMENTAL_OUTPUT"])
    parser.add_argument("--expansion-tree-choice", default=None, help="e.g. GAP_TIMES_MEAN (default: Veritas')")
    parser.add_argument("--checkpoints", default="1,10,60", help="seconds; the last one is the timeout")
    parser.add_argument("--focal-eps", type=float, default=1.0, help="1.0: best-first")
    parser.add_argument("--max-focal-size", type=int, default=32)
    parser.add_argument("--max-memory", type=int, default=8 << 30, help="bytes per query (default 8 GiB)")
    parser.add_argument("--search-guard", type=float, default=1e-4)
    args = parser.parse_args()

    veritas = common.import_veritas()
    name, iforest_name, delta = DATASETS[args.dataset]
    if args.delta is not None:
        delta = args.delta
    args.delta = delta
    checkpoints = sorted(float(c) for c in args.checkpoints.split(","))
    at = models.load(name, veritas)
    iforest = models.load(iforest_name, veritas)
    negated = at.negate_leaf_values()
    X, y, rows = examples(at, name, args.num_examples)
    path_lengths = np.asarray(iforest.eval(X)).ravel()

    lo, hi = (0, len(X)) if args.examples is None else map(int, args.examples.split(":"))
    meta = {"dataset": args.dataset, "model": name, "iforest": iforest_name, **common.version_info(veritas)}
    meta |= {k: v for k, v in vars(args).items() if k not in ("out", "dataset", "examples")}
    with open(args.out, "a") as out:
        for i in range(lo, hi):
            x, label = X[i], int(y[i])
            min_path_length = args.normality_factor * float(path_lengths[i])
            f = at if label == 0 else negated
            answer, t, s, bounds = run_query(veritas, f, iforest, x, min_path_length, delta, checkpoints, args)
            row = {"example": i, "row": int(rows[i]), "label": label, "path_length_x": float(path_lengths[i])}
            row["min_path_length"] = min_path_length
            row |= {"answer": answer, "time": t, "steps": s.stats.num_steps, "memory": s.get_used_memory()}
            row["verified"] = None
            if answer == "sat":
                example = common.closest_example(s.get_solution(0).box(), x, args.search_guard)
                margin = float(np.asarray(at.eval(example.reshape(1, -1))).ravel()[0])
                length = float(np.asarray(iforest.eval(example.reshape(1, -1))).ravel()[0])
                flipped = (margin > 0) != (label == 1)
                row |= {"margin": margin, "path_length": length, "verified": flipped and length >= min_path_length}
            row |= {"bounds": bounds, **meta}
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"{args.dataset} {i} label {label}: {answer} in {s.stats.num_steps} steps {t:.3f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
