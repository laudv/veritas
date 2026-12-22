"""Optimization queries: the largest (or smallest) output of a regression
ensemble within a box, proven optimal.

For each example x and the box |x' - x|_inf < delta: max f(x') (--direction
max) or min f(x') (min), f a random forest or XGBoost regressor (its output
in AddTree units: a forest's sum of trees). The search runs, without a
threshold, until it proves its best solution optimal, runs out of memory,
or the last checkpoint passes (--checkpoints, default 1,10,60 s): the
answer is optimal, oom or timeout.

Besides the time to optimality, the result records how fast good solutions
appear (the anytime behaviour that focal search is for): "improvements",
the (time, output) pairs at which the best solution so far improved
(Solution.time, seconds since the search was created), and the bound at
each checkpoint that passed before the answer. compare.py derives from them
the time to the first solution and to a solution within a tolerance of the
best output any run found.

The models are the regression models of benchmarks/models.py
($PINAC_SCRATCH/models), the examples the first --num-examples rows of the
model's test set (from prada). delta is fixed per dataset (DELTAS).

Only the API shared by Veritas v0.3.1 and v1 is used (MAX_OUTPUT and
MIN_OUTPUT in both; the incremental heuristics in v1). Run it against a
version built by benchmarks/build_version.sh:

    VERITAS_PKG=build/versions/v1/pkg python benchmarks/optimization/run.py \\
        cpuact-xgb-200x6 --direction max --out results/v1-cpuact.jsonl

Writes one JSON line per query (appended to --out). load_results reads
these files as a pandas DataFrame, without Veritas:

    sys.path.insert(0, "benchmarks/optimization")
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

# dataset: delta, on features normalized to [0, 1]. Chosen in a pilot (10
# examples, MAX_INCREMENTAL_OUTPUT, best-first, 10 s) where the largest
# XGBoost model is at its transition: cpuact 0.005 (4 of 10 optimal, median
# 2.4 s), houses 0.02 (9 of 10, median 1.7 s). With the incremental
# heuristic the random forests are proven optimal in at most a few hundred
# steps at every delta tried (0.005-0.05).
DELTAS = {
    "cpuact": 0.005,
    "houses": 0.02,
}
MODELS = [m.name for m in models.REGRESSION]
NUM_EXAMPLES = 50
HEURISTICS = {
    ("max", "basic"): "MAX_OUTPUT",
    ("min", "basic"): "MIN_OUTPUT",
    ("max", "incremental"): "MAX_INCREMENTAL_OUTPUT",
    ("min", "incremental"): "MIN_INCREMENTAL_OUTPUT",
}


def improvements(search):
    """The (time, output) pairs at which the best solution so far improved,
    in time order. The solutions are sorted best first: walking them in that
    order, a solution is on the curve when it was found before every better
    one."""
    curve = []
    first = float("inf")
    for i in range(search.num_solutions()):
        sol = search.get_solution(i)
        if sol.time < first:
            first = sol.time
            curve.append((sol.time, sol.output))
    return curve[::-1]


def run_query(veritas, at, x, checkpoints, args):
    """One search, until it is optimal, out of memory, or the last
    checkpoint passes. The time includes building the search. Returns
    (answer, time, search, bounds at the checkpoints)."""
    config = veritas.Config(getattr(veritas.HeuristicType, HEURISTICS[(args.direction, args.heuristic)]))
    config.focal_eps = args.focal_eps
    config.max_focal_size = args.max_focal_size
    config.max_memory = args.max_memory
    config.stop_when_optimal = True
    box = [veritas.Interval(v - args.delta, v + args.delta) for v in x]

    t0 = time.perf_counter()
    s = config.get_search(at, box)
    bounds = {}
    for cp in checkpoints:
        remaining = cp - (time.perf_counter() - t0)
        reason = None
        if remaining > 0.0:
            try:
                reason = str(s.step_for(remaining, 100)).split(".")[-1]
            except RuntimeError as e:
                # an OUT_OF_MEMORY that step_for reported as OUT_OF_TIME
                # (see common.step_until_answer)
                if "OUT_OF_MEMORY" not in str(e):
                    raise
                reason = "OUT_OF_MEMORY"
        if s.is_optimal():
            return "optimal", time.perf_counter() - t0, s, bounds
        if reason == "OUT_OF_MEMORY":
            return "oom", time.perf_counter() - t0, s, bounds
        bounds[str(cp)] = s.current_bounds().best
    return "timeout", time.perf_counter() - t0, s, bounds


def load_results(paths):
    """One row per query (from a glob, or a list of globs): the run's
    settings, the example, the answer (optimal, oom, timeout), time, steps,
    memory, output (the best solution's; None without one), bound (the
    final bound), improvements (a list of (time, output)), and the bound at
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
    parser.add_argument("--direction", choices=["max", "min"], required=True)
    parser.add_argument("--heuristic", choices=["basic", "incremental"], default="basic")
    parser.add_argument("--out", required=True, help="JSON lines output file (appended to)")
    parser.add_argument("--examples", default=None, help="range a:b of example indices (default: all)")
    parser.add_argument("--num-examples", type=int, default=NUM_EXAMPLES)
    parser.add_argument("--delta", type=float, default=None, help="default: the dataset's (DELTAS)")
    parser.add_argument("--checkpoints", default="1,10,60", help="seconds; the last one is the timeout")
    parser.add_argument("--focal-eps", type=float, default=1.0, help="1.0: best-first")
    parser.add_argument("--max-focal-size", type=int, default=32)
    parser.add_argument("--max-memory", type=int, default=8 << 30, help="bytes per query (default 8 GiB)")
    args = parser.parse_args()

    veritas = common.import_veritas()
    dataset = models.MODELS[args.model].dataset
    if args.delta is None:
        args.delta = DELTAS[dataset]
    checkpoints = sorted(float(c) for c in args.checkpoints.split(","))
    at = models.load(args.model, veritas)
    X, _, rows = models.test_set(args.model)
    X = X[: args.num_examples].astype(np.float64)

    lo, hi = (0, len(X)) if args.examples is None else map(int, args.examples.split(":"))
    meta = {"model": args.model, "dataset": dataset, **common.version_info(veritas)}
    meta |= {k: v for k, v in vars(args).items() if k not in ("out", "model", "examples")}
    with open(args.out, "a") as out:
        for i in range(lo, hi):
            answer, t, s, bounds = run_query(veritas, at, X[i], checkpoints, args)
            n = s.num_solutions()
            row = {"example": i, "row": int(rows[i]), "answer": answer, "time": t, "steps": s.stats.num_steps}
            row |= {"memory": s.get_used_memory(), "solutions": n}
            row |= {"output": s.get_solution(0).output if n > 0 else None, "bound": s.current_bounds().best}
            row |= {"improvements": improvements(s), "bounds": bounds, **meta}
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"{args.model} {i} {args.direction}: {answer} in {s.stats.num_steps} steps {t:.3f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
