"""Targeted multiclass robustness queries at a fixed delta (AAAI 2024).

For each example x with label l (correctly classified), each target class
t != l and the box |x' - x|_inf < delta: is there an x' in the box that the
model predicts as t? The query does not decompose into pairs of classes
(Devos, Cascioli, Davis. Robustness Verification of Multi-Class Tree
Ensembles. AAAI 2024, Theorem 1). Two methods, each one Veritas search:

- multi: HeuristicType.MULTI_MAX_MAX_OUTPUT_DIFF on the ensemble with class
  t swapped to 0: max f_t - max_{c != t} f_c (v0.3.1 and v1).
- derived: max f_t (--heuristic, e.g. MAX_INCREMENTAL_OUTPUT); for every
  class c != t, the derived feature f_t - f_c is constrained to > 0 by the
  prune box (v1's DerivedFeature).

Both are exact: a solution is an x' predicted as t (sat); no solution with
no open states left is a proof that none exists (unsat). Both stop at
their first solution, and a solution beats every other class strictly: a
tie is no solution, because argmax may pick either class (random forests,
whose outputs are vote fractions, often tie). multi drops states with a
bound of at most 0 (its output is the margin of t over the other classes);
derived constrains each f_t - f_c to > 0 and puts no threshold on f_t,
which has no meaningful zero.

A query runs until it is answered or the last checkpoint (--checkpoints,
default 1,10,60 s) passes (common.step_until_answer: sat, unsat, oom or
timeout); the searches are deterministic in steps, so a query answered
after s seconds is also answered within every budget >= s. At each
checkpoint that passes before the answer, the search's bound is logged. The example of a sat answer (the closest point of the solution box)
is evaluated: "verified" says whether the model predicts it as t.

The models are the multiclass models of benchmarks/models.py
($PINAC_SCRATCH/models), the examples the first --num-examples rows of the
model's test set (from prada) that the model classifies correctly.

Only the API shared by Veritas v0.3.1 and v1 is used (derived: v1 only).
Run it against a version built by benchmarks/build_version.sh:

    VERITAS_PKG=build/versions/v1/pkg python benchmarks/multiclass/run.py \\
        pendigits-xgb-10x5 --method multi --out results/v1-pendigits.jsonl

Writes one JSON line per query (appended to --out). load_results reads
these files as a pandas DataFrame, without Veritas:

    sys.path.insert(0, "benchmarks/multiclass")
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

# dataset: delta, the paper's maximum perturbation (Table 1), on features
# normalized to [0, 1]
DELTAS = {
    "img": 0.10,
    "wine": 0.02,
    "bean": 0.05,
    "mnist": 0.04,
    "letter": 0.05,
    "pendigits": 0.12,
    "sensorless": 0.08,
}
MODELS = [m.name for m in models.MULTICLASS]
NUM_EXAMPLES = 100


def examples(at, name, n):
    """The first n test rows that the model classifies correctly: (X, y,
    rows), X as float64 (the float32 values of the data)."""
    X, y, rows = models.test_set(name)
    X = X.astype(np.float64)
    out = np.asarray(at.eval(X)).reshape(len(X), -1)
    keep = np.flatnonzero(out.argmax(axis=1) == y)[:n]
    if len(keep) < n:
        raise RuntimeError(f"{name}: only {len(keep)} correctly classified test rows")
    return X[keep], y[keep], rows[keep]


def run_query(veritas, at, heuristic, x, derived, checkpoints, args):
    """One search, until it answers or the last checkpoint passes. The time
    includes building the search, which prepares the heuristic and scores
    the root. Returns (answer, time, search, bounds at the checkpoints)."""
    config = veritas.Config(getattr(veritas.HeuristicType, heuristic))
    config.focal_eps = args.focal_eps
    config.max_focal_size = args.max_focal_size
    config.max_memory = args.max_memory
    strict = np.nextafter(0.0, 1.0)  # strictly better than 0: a bound of 0 can only tie
    if not derived:  # multi: the output is the margin of t
        config.ignore_state_when_worse_than = strict
    config.stop_when_optimal = True
    config.stop_when_num_solutions_exceeds = 1  # num_solutions() >= 1
    box = [veritas.Interval(v - args.delta, v + args.delta) for v in x]
    box += [veritas.Interval.from_lo(strict)] * len(derived)  # f_t - f_c > 0

    t0 = time.perf_counter()
    if derived:
        s = config.get_search(at, box, [veritas.DerivedFeature(e, f) for e, f in derived])
    else:
        s = config.get_search(at, box)
    answer, bounds = common.step_until_answer(s, t0, checkpoints)
    return answer, time.perf_counter() - t0, s, bounds


def load_results(paths):
    """One row per query (from a glob, or a list of globs): the run's
    settings, the example and target, the answer (sat, unsat, oom,
    timeout), time, steps, memory, verified (sat only), and the bound at
    each checkpoint that passed before the answer (bound_<s>)."""
    import pandas as pd

    rows = []
    for r in common.read_jsonl(paths):
        for cp, bound in r.pop("bounds").items():
            r[f"bound_{cp}"] = bound
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=MODELS, metavar="MODEL", help=f"one of {', '.join(MODELS)}")
    parser.add_argument("--method", choices=["multi", "derived"], required=True)
    parser.add_argument("--heuristic", default="MAX_INCREMENTAL_OUTPUT", help="derived: the heuristic of the search")
    parser.add_argument("--out", required=True, help="JSON lines output file (appended to)")
    parser.add_argument("--examples", default=None, help="range a:b of example indices (default: all)")
    parser.add_argument("--num-examples", type=int, default=NUM_EXAMPLES)
    parser.add_argument("--checkpoints", default="1,10,60", help="seconds; the last one is the timeout")
    parser.add_argument("--focal-eps", type=float, default=1.0, help="1.0: best-first")
    parser.add_argument("--max-focal-size", type=int, default=32)
    parser.add_argument("--max-memory", type=int, default=8 << 30, help="bytes per query (default 8 GiB)")
    parser.add_argument("--search-guard", type=float, default=1e-4)
    args = parser.parse_args()

    veritas = common.import_veritas()
    args.delta = DELTAS[models.MODELS[args.model].dataset]
    checkpoints = sorted(float(c) for c in args.checkpoints.split(","))
    at = models.load(args.model, veritas)
    X, y, rows = examples(at, args.model, args.num_examples)
    num_classes = at.num_leaf_values()

    swapped, contrasts, singles = {}, {}, {}

    def swap(c):  # the ensemble with class c as class 0 (swap_class is in place)
        if c not in swapped:
            swapped[c] = at.copy()
            swapped[c].swap_class(c)
        return swapped[c]

    def singleclass(c):  # f_c
        if c not in singles:
            singles[c] = at.make_singleclass(c)
        return singles[c]

    def contrast(a, b):  # f_a - f_b
        if (a, b) not in contrasts:
            contrasts[(a, b)] = at.contrast_classes(a, b)
        return contrasts[(a, b)]

    lo, hi = (0, len(X)) if args.examples is None else map(int, args.examples.split(":"))
    meta = {"model": args.model, "dataset": models.MODELS[args.model].dataset, **common.version_info(veritas)}
    meta |= {k: v for k, v in vars(args).items() if k not in ("out", "model", "examples")}
    with open(args.out, "a") as out:
        for i in range(lo, hi):
            x, label = X[i], int(y[i])
            for target in (c for c in range(num_classes) if c != label):
                # the transformed ensembles are built once per class (pair),
                # outside the timed part
                if args.method == "multi":
                    main_at, heuristic, derived = swap(target), "MULTI_MAX_MAX_OUTPUT_DIFF", []
                else:
                    others = [c for c in range(num_classes) if c != target]
                    derived = [(contrast(target, c), len(x) + k) for k, c in enumerate(others)]
                    main_at, heuristic = singleclass(target), args.heuristic
                answer, t, s, bounds = run_query(veritas, main_at, heuristic, x, derived, checkpoints, args)
                row = {"example": i, "row": int(rows[i]), "label": label, "target": target, "answer": answer}
                row |= {"time": t, "steps": s.stats.num_steps, "memory": s.get_used_memory(), "verified": None}
                if answer == "sat":
                    sol = s.get_solution(0)
                    example = common.closest_example(sol.box(), x, args.search_guard)
                    predicted = int(np.argmax(np.asarray(at.eval(example.reshape(1, -1))).ravel()))
                    row |= {"output": sol.output, "verified": predicted == target}
                row |= {"bounds": bounds, **meta}
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(f"{args.model} {i} {label}->{target}: {answer} {t:.3f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
