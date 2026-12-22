"""Robustness experiment of the Veritas paper (ICML 2021, section 4.1).

For each example, a binary search finds a lower bound on the l-inf distance
delta to the closest adversarial example. Each step asks Veritas for an upper
bound on the best adversarial output within distance delta, always as a
maximization:

- binary, label 0:  max T(x')                       s.t. |x' - x|_inf < delta
- binary, label 1:  max T'(x'), T' the ensemble with negated leaf values
- multiclass:       max T_target(x') - T_label(x'), for each target != label

A bound < 0 proves that no adversarial example exists within delta, so delta
becomes the new lower limit; otherwise delta becomes the upper limit, or the
distance of the adversarial example Veritas found, if smaller. The binary
search follows the code of Table 1 (src/python/veritas/robustness.py at
commit 8382789): 10 steps, a guard of 1e-4, delta doubled when the start
delta is robust. Each Veritas search drops states with a bound below 0 and
stops at its first solution, which is an adversarial example (with
best-first search, the first solution is the optimum). So the searches of
one binary search are a mix of sat (an adversarial example within delta)
and unsat (none) queries.

The binary search has a time budget per example and target (--max-time),
the remaining time split evenly over the remaining steps. A faster search
finishes more steps and gives a larger lower bound.

The models come from benchmarks/models.py ($PINAC_SCRATCH/models), the
examples from prada: the first --num-examples rows of the model's test set
that the model classifies correctly; the label is the true label, which is
also the predicted one.

Only the API shared by Veritas v0.3.1 and v1 is used, so the same script
measures both. Run it against a version built by build_version.sh:

    VERITAS_PKG=build/versions/v031/pkg python benchmarks/robustness/run.py \\
        mnist --out results/v031-mnist.jsonl

With VERITAS_PKG set, run.py imports veritas from that folder, also when an
editable install of Veritas is present; without it, the installed one.

Writes one JSON line per (example, target): the final bounds, the time, and
the log of the Veritas searches. load_results and load_searches read these
files as pandas DataFrames; they do not need Veritas:

    sys.path.insert(0, "benchmarks/robustness")
    import run
    df = run.load_results("results/budget-2/*.jsonl")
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

# dataset: (model, start delta of the binary search, number of examples).
# The start deltas are those of the paper (supplement, Table 1); mnist's
# pixels are in [0, 1] here instead of [0, 255].
DATASETS = {
    "covtype": ("covtype-xgb-80x8", 0.2, 500),
    "ijcnn1": ("ijcnn1-xgb-60x8", 0.1, 500),
    "webspam": ("webspam-xgb-100x8", 0.05, 500),
    "mnist2v6": ("mnist2v6-xgb-1000x4", 40 / 255, 500),
    "mnist": ("mnist-xgb-200x8", 40 / 255, 100),
    "fmnist": ("fmnist-xgb-200x8", 20 / 255, 100),
}


def examples(at, name, n):
    """The first n test rows that the model classifies correctly: (X, y,
    rows), X as float64 (the float32 values of the data)."""
    X, y, rows = models.test_set(name)
    X = X.astype(np.float64)
    out = np.asarray(at.eval(X)).reshape(len(X), -1)
    pred = out.argmax(axis=1) if out.shape[1] > 1 else (out[:, 0] > 0).astype(int)
    keep = np.flatnonzero(pred == y)[:n]
    if len(keep) < n:
        raise RuntimeError(f"{name}: only {len(keep)} correctly classified test rows")
    return X[keep], y[keep], rows[keep]


class Query:
    """One Veritas search: the best output of `at` within distance delta."""

    def __init__(self, veritas, at, args):
        self.veritas = veritas
        self.at = at
        self.args = args

    def __call__(self, x, delta, seconds):
        veritas, a = self.veritas, self.args
        box = [veritas.Interval(v - delta, v + delta) for v in x]
        config = veritas.Config(getattr(veritas.HeuristicType, a.heuristic))
        config.focal_eps = a.focal_eps
        config.max_focal_size = a.max_focal_size
        config.max_memory = a.max_memory
        config.ignore_state_when_worse_than = 0.0
        config.stop_when_optimal = True
        config.stop_when_num_solutions_exceeds = 1  # num_solutions() >= 1
        t0 = time.perf_counter()
        s = config.get_search(self.at, box)
        reason = str(s.step_for(max(seconds, 0.0), 100)).split(".")[-1]
        t = time.perf_counter() - t0
        info = {
            "delta": delta,
            "reason": reason,
            "time": t,
            "steps": s.stats.num_steps,
            "solutions": s.num_solutions(),
            "memory": s.get_used_memory(),
        }
        adversarial = None
        if s.num_solutions() > 0:
            # States with a bound below 0 are dropped, so a solution has
            # output >= 0: it is the box of an adversarial example.
            info["answer"] = "sat"
            bound = s.get_solution(0).output
            adversarial = common.closest_example(s.get_solution(0).box(), x, a.search_guard)
            info["adversarial_delta"] = float(np.max(np.abs(adversarial - x)))
        elif reason == "NO_MORE_OPEN":
            info["answer"] = "unsat"  # every state was worse than 0
            bound = -np.inf
        else:
            info["answer"] = {"OUT_OF_TIME": "timeout", "OUT_OF_MEMORY": "oom"}.get(reason, reason)
            bound = s.current_bounds().best
        info["bound"] = bound
        return bound, adversarial, info


def binary_search(query, x, start_delta, args):
    """Port of RobustnessSearch.search of 2021 (lower and upper limits on
    the distance to the closest adversarial example)."""
    guard = args.guard
    lower, upper = 0.0, start_delta + guard
    delta = upper
    log = []
    t0 = time.perf_counter()
    for i in range(args.num_steps):
        remaining = args.max_time - (time.perf_counter() - t0)
        seconds = remaining / (args.num_steps - i)
        if seconds <= 0.0:
            break
        bound, adversarial, info = query(x, delta, seconds)
        log.append(info)
        if bound >= 0.0:  # an adversarial example may exist within delta
            example_delta = delta if adversarial is None else info["adversarial_delta"] + guard
            upper = min(delta, example_delta)
            delta = upper - 0.5 * (upper - lower)
        elif delta == upper:  # robust at the start delta: double it
            lower = delta
            delta = upper = 2.0 * delta
        else:
            lower = delta
            delta = lower + 0.5 * (upper - lower)
    return {
        "lower": lower,
        "upper": upper,
        "time": time.perf_counter() - t0,
        "finished": all(q["answer"] in ("sat", "unsat") for q in log),
        "log": log,
    }


def load_results(paths):
    """One row per (example, target): the run's settings, the final bounds
    lower and upper, the time, finished (every search was sat or unsat), and
    the number of searches per answer (sat, unsat, timeout, oom)."""
    import pandas as pd

    rows = []
    for r in common.read_jsonl(paths):
        log = r.pop("log")
        for answer in ("sat", "unsat", "timeout", "oom"):
            r[answer] = sum(q["answer"] == answer for q in log)
        r["searches"] = len(log)
        rows.append(r)
    return pd.DataFrame(rows)


def load_searches(paths):
    """One row per Veritas search: the run's settings, the example and
    target, and the search's delta, answer (sat, unsat, timeout, oom), bound,
    time, steps and memory."""
    import pandas as pd

    rows = []
    for r in common.read_jsonl(paths):
        log = r.pop("log")
        for key in ("lower", "upper", "time", "finished"):
            r.pop(key)
        rows.extend({**r, "search": i, **q} for i, q in enumerate(log))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=list(DATASETS))
    parser.add_argument("--out", required=True, help="JSON lines output file (appended to)")
    parser.add_argument("--examples", default=None, help="range a:b of example indices (default: all)")
    parser.add_argument("--heuristic", default="MAX_OUTPUT", choices=["MAX_OUTPUT", "MAX_INCREMENTAL_OUTPUT"])
    parser.add_argument("--max-time", type=float, default=2.0, help="seconds per example and target (the paper: 2)")
    parser.add_argument("--num-steps", type=int, default=10, help="binary search steps")
    parser.add_argument("--focal-eps", type=float, default=0.8, help="1.0: best-first, the setting of Table 1")
    parser.add_argument("--max-focal-size", type=int, default=32)
    parser.add_argument("--max-memory", type=int, default=8 << 30, help="bytes (default 8 GiB; the paper: 1 GiB)")
    parser.add_argument("--guard", type=float, default=1e-4)
    parser.add_argument("--search-guard", type=float, default=1e-4)
    args = parser.parse_args()

    veritas = common.import_veritas()
    name, start_delta, num_examples = DATASETS[args.dataset]
    at = models.load(name, veritas)
    X, y, rows = examples(at, name, num_examples)
    num_classes = at.num_leaf_values() if at.num_leaf_values() > 1 else 2

    lo, hi = (0, len(X)) if args.examples is None else map(int, args.examples.split(":"))
    queries = {}  # per label (binary) or (label, target): the ensemble to maximize
    if num_classes == 2:
        queries = {0: Query(veritas, at, args), 1: Query(veritas, at.negate_leaf_values(), args)}
    meta = {"dataset": args.dataset, "model": name, **common.version_info(veritas)}
    meta |= {k: v for k, v in vars(args).items() if k not in ("out", "dataset", "examples")}
    with open(args.out, "a") as out:
        for i in range(lo, hi):
            label = int(y[i])
            targets = [None] if num_classes == 2 else [c for c in range(num_classes) if c != label]
            for target in targets:
                key = label if target is None else (label, target)
                if key not in queries:
                    queries[key] = Query(veritas, at.contrast_classes(target, label), args)
                result = binary_search(queries[key], X[i], start_delta, args)
                row = {"example": i, "row": int(rows[i]), "label": label, "target": target, **result, **meta}
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(
                    f"{args.dataset} {i} {label}->{target}: delta in [{result['lower']:.5g}, {result['upper']:.5g}]"
                    f" {result['time']:.2f}s",
                    file=sys.stderr,
                )


if __name__ == "__main__":
    main()
