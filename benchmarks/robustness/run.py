"""Robustness experiment of the Veritas paper (ICML 2021, section 4.1).

For each example, a binary search finds a lower bound on the l-inf distance
delta to the closest adversarial example. Each step asks Veritas for an upper
bound on the best adversarial output within distance delta:

- binary (label 0):  max T(x')                     s.t. |x' - x|_inf < delta
- binary (label 1):  max -T(x')                    (minimize T)
- multiclass:        max T_target(x') - T_label(x')  for each target != label

A bound < 0 proves that no adversarial example exists within delta, so delta
becomes the new lower limit; otherwise delta becomes the upper limit, or the
distance of the adversarial example Veritas found, if smaller. The binary
search follows the code of Table 1 (src/python/veritas/robustness.py at
commit 8382789): 10 steps, a guard of 1e-4, delta doubled when the start
delta is robust. Each Veritas search drops states with a bound below 0 and
stops at its first solution, which is an adversarial example (with
best-first search, the first solution is the optimum).

The binary search has a time budget per example and target (--max-time;
default the paper's 2 s, 6 s for f-mnist), the remaining time split evenly
over the remaining steps. A faster search finishes more steps and gives a
larger lower bound. Every search is logged with its delta, outcome, time,
steps and memory.

Query mode (--deltas-from): instead of a binary search, run the searches
at the deltas logged by an earlier run (the reference), each with
--query-timeout seconds, so that versions are timed on identical searches.
--which decisive takes, per example and target, the largest delta proven
robust and the smallest delta with an adversarial example found; --which
all takes every logged delta.

The examples (prepare_models.py) are correctly classified test rows; the
label is the true label, which is also the predicted one.

Only the API shared by Veritas v0.3.1 and v1 is used, so the same script
measures both. Run it against a version built by build_version.sh:

    VERITAS_PKG=build/versions/v031/pkg python benchmarks/robustness/run.py \\
        mnist --out build/robustness/results/v031-mnist.jsonl

With VERITAS_PKG set, run.py imports veritas from that folder, also when
an editable install of Veritas is present; without it, the installed one.

Writes one JSON line per (example, target): in binary search mode the final
bounds, the time, and the log of the searches; in query mode the searches.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODELS = os.path.join(ROOT, "build", "robustness", "models")


def import_veritas():
    pkg = os.environ.get("VERITAS_PKG")
    if pkg:
        # Drop the editable install's import hook, then import from pkg.
        sys.meta_path = [
            f
            for f in sys.meta_path
            if "_editable" not in type(f).__module__ and "_editable" not in getattr(f, "__module__", "")
        ]
        sys.path.insert(0, os.path.abspath(pkg))
    import veritas

    if pkg and not veritas.__file__.startswith(os.path.abspath(pkg)):
        raise RuntimeError(f"imported {veritas.__file__}, not {pkg}")
    return veritas


veritas = import_veritas()
sys.path.insert(0, os.path.dirname(__file__))
import datasets  # noqa: E402


def version_info():
    pkg = os.environ.get("VERITAS_PKG")
    rev = os.path.join(os.path.dirname(os.path.abspath(pkg)), "REVISION") if pkg else None
    return {
        "veritas": os.path.dirname(veritas.__file__),
        "revision": open(rev).read().strip() if rev and os.path.exists(rev) else "working tree",
    }


class Query:
    """One Veritas search: the best output of `at` within distance delta."""

    def __init__(self, at, args):
        self.at = at
        self.args = args

    def __call__(self, x, delta, seconds):
        a = self.args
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
        reason = s.step_for(max(seconds, 0.0), 100)
        t = time.perf_counter() - t0
        info = {
            "reason": str(reason).split(".")[-1],
            "time": t,
            "steps": s.stats.num_steps,
            "solutions": s.num_solutions(),
            "optimal": s.is_optimal(),
            "memory": s.get_used_memory(),
        }
        adversarial = None
        if s.num_solutions() > 0:
            # States with a bound below 0 are dropped, so a solution has
            # output >= 0: it is the box of an adversarial example.
            bound = s.get_solution(0).output
            adversarial = np.array(veritas.get_closest_example(s.get_solution(0), x, a.search_guard))
        elif s.num_solutions() == 0 and info["reason"] == "NO_MORE_OPEN":
            bound = -np.inf  # every state was worse than 0: no adversarial example
        else:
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
        info.update(delta=delta)
        if adversarial is not None:
            info["adversarial_delta"] = float(np.max(np.abs(adversarial - x)))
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
    finished = all(q["reason"] not in ("OUT_OF_TIME", "OUT_OF_MEMORY") for q in log)
    return {
        "mode": "binary_search",
        "lower": lower,
        "upper": upper,
        "delta": delta,
        "time": time.perf_counter() - t0,
        "finished": finished,
        "log": log,
    }


def reference_deltas(paths, dataset, which):
    """The deltas to search per (example, target), from the logs of the
    binary search runs in `paths` (globs)."""
    import glob

    deltas = {}
    for pattern in paths.split(","):
        files = sorted(glob.glob(pattern))
        if not files:
            raise FileNotFoundError(pattern)
        for path in files:
            with open(path) as f:
                for line in f:
                    r = json.loads(line)
                    if r["dataset"] != dataset or r.get("mode", "binary_search") != "binary_search":
                        continue
                    log = r["log"]
                    if which == "all":
                        ds = [q["delta"] for q in log]
                    else:
                        robust = [q["delta"] for q in log if q["bound"] < 0.0]
                        found = [q["delta"] for q in log if q["solutions"] > 0]
                        ds = ([max(robust)] if robust else []) + ([min(found)] if found else [])
                    deltas[(r["example"], r["target"])] = ds
    return deltas


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=list(datasets.SPECS))
    parser.add_argument("--out", required=True, help="JSON lines output file (appended to)")
    parser.add_argument("--examples", default=None, help="range a:b of example indices (default: all)")
    parser.add_argument("--heuristic", default="MAX_OUTPUT", help="MAX_OUTPUT (both versions), MAX_INCREMENTAL_OUTPUT (v1)")
    parser.add_argument("--max-time", type=float, default=None, help="seconds per example and target (default: the paper's)")
    parser.add_argument(
        "--deltas-from", default=None, help="query mode: result files (globs, comma-separated) of a reference run"
    )
    parser.add_argument("--which", choices=["decisive", "all"], default="decisive", help="query mode: which deltas")
    parser.add_argument("--query-timeout", type=float, default=60.0, help="query mode: seconds per Veritas search")
    parser.add_argument("--num-steps", type=int, default=10, help="binary search steps")
    parser.add_argument(
        "--focal-eps", type=float, default=0.8, help="0.8: focal search; 1.0: best-first, the setting of Table 1"
    )
    parser.add_argument("--max-focal-size", type=int, default=1000)
    parser.add_argument("--max-memory", type=int, default=8 << 30, help="bytes (default 8 GiB; the paper: 1 GiB)")
    parser.add_argument("--guard", type=float, default=1e-4)
    parser.add_argument("--search-guard", type=float, default=1e-4)
    args = parser.parse_args()

    spec = datasets.SPECS[args.dataset]
    if args.max_time is None:
        args.max_time = 6.0 if args.dataset == "f-mnist" else 2.0  # Table 1
    with open(os.path.join(MODELS, args.dataset + ".json")) as f:
        at = veritas.AddTree.from_json(f.read())
    data = np.load(os.path.join(MODELS, args.dataset + ".npz"))
    X, y, rows, outputs = data["X"], data["y"], data["rows"], data["outputs"]
    err = np.abs(np.asarray(at.eval(X)).reshape(outputs.shape) - outputs).max()
    if err > 1e-9:
        raise RuntimeError(f"model evaluates differently in this version: {err}")

    lo, hi = (0, len(X)) if args.examples is None else map(int, args.examples.split(":"))
    ref = None if args.deltas_from is None else reference_deltas(args.deltas_from, args.dataset, args.which)
    if spec.num_classes == 2:
        queries = {1: Query(at.negate_leaf_values(), args), 0: Query(at, args)}
    else:
        queries = {}
    meta = {"dataset": args.dataset, **version_info(), **{k: v for k, v in vars(args).items() if k != "out"}}
    with open(args.out, "a") as out:
        for i in range(lo, hi):
            label = int(y[i])
            targets = [None] if spec.num_classes == 2 else [c for c in range(spec.num_classes) if c != label]
            for target in targets:
                if target is None:
                    query = queries[label]
                else:
                    if (label, target) not in queries:
                        queries[(label, target)] = Query(at.contrast_classes(target, label), args)
                    query = queries[(label, target)]
                if ref is not None:
                    if (i, target) not in ref:
                        raise KeyError(f"no reference for example {i}, target {target}")
                    searches = []
                    for delta in ref[(i, target)]:
                        _, _, info = query(X[i], delta, args.query_timeout)
                        searches.append({**info, "delta": delta})
                    row = {"example": i, "row": int(rows[i]), "label": label, "target": target}
                    row |= {"mode": "queries", "log": searches, **meta}
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    continue
                result = binary_search(query, X[i], spec.start_delta, args)
                row = {"example": i, "row": int(rows[i]), "label": label, "target": target, **result, **meta}
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(
                    f"{args.dataset} {i} {label}->{target}: delta in [{result['lower']:.5g}, {result['upper']:.5g}] {result['time']:.2f}s",
                    file=sys.stderr,
                )


if __name__ == "__main__":
    main()
