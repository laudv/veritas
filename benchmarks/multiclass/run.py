"""Multiclass robustness queries at a fixed delta (AAAI 2024 benchmark).

For each example x with label l (correctly classified) and the box
|x' - x|_inf < delta of datasets.py:

- targeted (one row per target t != l): is there an x' predicted as t?
- untargeted (one row per example): is there an x' not predicted as l?

Methods:

- multi (targeted): one search, HeuristicType.MULTI_MAX_MAX_OUTPUT_DIFF on
  the ensemble with class t swapped to 0: max f_t - max_{c != t} f_c. A
  solution (output > 0) is an x' predicted as t: sat. No solution: unsat.
- minmax (untargeted, v0.3.1 only): one search, MULTI_MIN_MAX_OUTPUT_DIFF
  with l swapped to 0: min f_l - max_{c != l} f_c. A solution (< 0) is an
  adversarial example. v0.3.1's bound for this heuristic is wrong (fixed in
  c43dc1a, then removed in v1): its answers are checked, not trusted.
- contrast: the one-versus-other reduction, one binary search per other
  class c (--heuristic, e.g. MAX_OUTPUT or MAX_INCREMENTAL_OUTPUT):
  - untargeted: max f_c - f_l for every c != l. The reduction is exact: sat
    when one search finds a solution, unsat when all are unsat.
  - targeted: max f_t - f_c for every c != t. Unsat when one search is
    unsat (t never beats c); sat when a solution's example is predicted as
    t; inconclusive when every search found a solution but none of the
    examples is predicted as t (the paper's "inconclusive").
  The searches run round-robin in slices that double from 10 ms (up to
  0.5 s), the classes with the largest output at x first, until the answer
  is known; each search is built on its first slice, so the searches that
  are never needed cost nothing. Their memory limit is --max-memory
  divided by their number.
- derived (targeted, v1 only): one search with derived features (v1's
  DerivedFeature). The objective is max f_t - f_c1, c1 the class with the
  largest output at x after t (--heuristic, e.g. MAX_INCREMENTAL_OUTPUT);
  for every other class c != t, c1, the derived feature f_t - f_c is
  constrained to > 0 by the prune box. A solution is an x' with f_t > f_c
  for every c != c1 and f_t > f_c1: sat. No solution: unsat. Exact, like multi.

Every search drops states with a bound of at most 0 (at least 0 for minmax)
and stops at its first solution: a solution beats the other class strictly.
A tie (output 0) is no solution, because argmax may pick either class
(random forests, whose outputs are vote fractions, often tie).
A search that runs out of memory answers oom. Before the step_for fix in
v1, step_for could return OUT_OF_TIME after OUT_OF_MEMORY and raise on the
next call (v0.3.1 does): that exception also counts as oom.

A query runs until it is answered or the last checkpoint (--checkpoints,
default 1,10,60 s) passes; the queries are deterministic in steps, so a
query answered after s seconds is also answered within every budget >= s.
At each checkpoint that passes before the answer, the bounds of the open
searches are logged. Each sat answer's example (the closest point of the
solution box) is evaluated: "verified" says whether its predicted class is
the one the query asked for.

Only the API shared by Veritas v0.3.1 and v1 is used. Run it against a
version built by benchmarks/robustness/build_version.sh:

    VERITAS_PKG=build/versions/v1/pkg python benchmarks/multiclass/run.py \\
        pendigits-gbdt-paper --query targeted --method multi \\
        --out build/multiclass/results/v1-pendigits.jsonl

Writes one JSON line per query (appended to --out).
"""

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODELS = os.path.join(ROOT, "build", "multiclass", "models")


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


class Sub:
    """One Veritas search of a query; `cls` is the other class it is about."""

    def __init__(self, cls, at, heuristic, x, args, max_memory, model, derived=()):
        config = veritas.Config(getattr(veritas.HeuristicType, heuristic))
        config.focal_eps = args.focal_eps
        config.max_focal_size = args.max_focal_size
        config.max_memory = int(max_memory)
        # strictly better than 0: a state whose bound is 0 can only tie
        strict = np.nextafter(0.0, 1.0)
        config.ignore_state_when_worse_than = -strict if heuristic == "MULTI_MIN_MAX_OUTPUT_DIFF" else strict
        config.stop_when_optimal = True
        config.stop_when_num_solutions_exceeds = 1  # num_solutions() >= 1
        self.config, self.at = config, at
        self.box = [veritas.Interval(v - args.delta, v + args.delta) for v in x]
        # derived: (ensemble, feat_id) pairs, constrained to > 0 (a tie
        # f_t = f_c may predict c)
        self.derived = list(derived)
        self.box += [veritas.Interval.from_lo(np.nextafter(0.0, 1.0))] * len(self.derived)
        self.cls = cls
        self.x = x
        self.guard = args.search_guard
        self.search = None  # built by the first run (timed)
        self.status = None  # sat, unsat, oom
        self.time = 0.0
        self.example = None
        self.predicted = None  # the model's class for example
        self.model = model

    def run(self, seconds):
        t0 = time.perf_counter()
        if self.search is None:
            if self.derived:
                derived = [veritas.DerivedFeature(e, f) for e, f in self.derived]
                self.search = self.config.get_search(self.at, self.box, derived)
            else:
                self.search = self.config.get_search(self.at, self.box)
        try:
            reason = str(self.search.step_for(max(seconds, 0.0), 100)).split(".")[-1]
        except RuntimeError as e:
            # an OUT_OF_MEMORY that step_for reported as OUT_OF_TIME (see
            # the module doc)
            if "OUT_OF_MEMORY" not in str(e):
                raise
            reason = "OUT_OF_MEMORY"
        self.time += time.perf_counter() - t0
        s = self.search
        if s.num_solutions() > 0:
            self.status = "sat"
            self.example = closest_example(s.get_solution(0).box(), self.x, self.guard)
            self.predicted = predicted(self.model, self.example)
        elif reason == "OUT_OF_MEMORY":  # open may be incomplete
            self.status = "oom"
        elif s.num_open() == 0:
            self.status = "unsat"

    def info(self):
        s = self.search
        d = {"cls": self.cls, "status": self.status, "time": self.time}
        if s is None:
            return d | {"steps": 0, "memory": 0}
        d |= {"steps": s.stats.num_steps, "memory": s.get_used_memory()}
        if self.status is None:
            d["bound"] = s.current_bounds().best
        elif self.status == "sat":
            d["output"] = s.get_solution(0).output
        return d


def closest_example(box, x, eps):
    """x moved into the box, as veritas.get_closest_example, but the same
    for every version: derived features (ids >= len(x)) are skipped, and an
    interval narrower than eps gets its midpoint (get_closest_example's
    hi - eps would fall below lo)."""
    x = x.copy()
    for f, iv in box.items():
        if f >= len(x) or iv.lo <= x[f] < iv.hi:
            continue
        if x[f] < iv.lo:
            x[f] = iv.lo
        elif iv.hi - eps >= iv.lo:
            x[f] = iv.hi - eps
        else:
            x[f] = 0.5 * (iv.lo + iv.hi)
    return x


def predicted(at, x):
    return int(np.argmax(np.asarray(at.eval(x.reshape(1, -1))).ravel()))


class Query:
    """A query of one example: `decide` maps the searches to an answer."""

    def __init__(self, at, x, label, target, args):
        self.at, self.x, self.label, self.target, self.args = at, x, label, target, args

    def decide(self, subs):
        a = self.args
        if a.method in ("multi", "minmax", "derived"):
            return subs[0].status  # sat, unsat, oom, None
        statuses = [s.status for s in subs]
        if a.query == "untargeted":
            if "sat" in statuses:
                return "sat"
            if all(st == "unsat" for st in statuses):
                return "unsat"
        else:
            if "unsat" in statuses:
                return "unsat"
            if any(s.status == "sat" and s.predicted == self.target for s in subs):
                return "sat"
            if all(st == "sat" for st in statuses):
                return "inconclusive"
        if all(st is not None for st in statuses):
            return "oom"
        return None

    def verified(self, subs):
        """Is the example of a sat answer predicted as asked?"""
        for s in subs:
            if s.status == "sat":
                p = s.predicted
                if (p == self.target) if self.args.query == "targeted" else (p != self.label):
                    return True
        return False


def run_query(query, make_subs, checkpoints):
    """Run the searches of `make_subs()` until `query` has an answer. The
    time includes building each search (on its first slice), which prepares
    the heuristic and scores the root."""
    t0 = time.perf_counter()
    subs = make_subs()
    slice_ = 0.01
    logged = {}
    answer = query.decide(subs)
    while answer is None:
        for s in subs:
            if s.status is not None:
                continue
            elapsed = time.perf_counter() - t0
            for cp in checkpoints:
                if elapsed >= cp and cp not in logged:
                    logged[cp] = [x.info() for x in subs if x.status is None]
            if elapsed >= checkpoints[-1]:
                break
            nxt = min(cp for cp in checkpoints if cp > elapsed)
            s.run(min(slice_, nxt - elapsed))
            answer = query.decide(subs)
            if answer is not None:
                break
        if answer is None and time.perf_counter() - t0 >= checkpoints[-1]:
            for cp in checkpoints:
                logged.setdefault(cp, [x.info() for x in subs if x.status is None])
            answer = "timeout"
        slice_ = min(2 * slice_, 0.5)
    return answer, time.perf_counter() - t0, logged, subs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="<dataset>-<gbdt|gbdtmo|rf>-<paper|large>")
    parser.add_argument("--query", choices=["targeted", "untargeted"], required=True)
    parser.add_argument("--method", choices=["multi", "minmax", "contrast", "derived"], required=True)
    parser.add_argument("--heuristic", default="MAX_OUTPUT", help="contrast, derived: the heuristic of the searches")
    parser.add_argument("--out", required=True, help="JSON lines output file (appended to)")
    parser.add_argument("--examples", default=None, help="range a:b of example indices (default: all)")
    parser.add_argument("--checkpoints", default="1,10,60", help="seconds; the last one is the timeout")
    parser.add_argument("--focal-eps", type=float, default=0.8, help="0.8: focal search; 1.0: best-first")
    parser.add_argument("--max-focal-size", type=int, default=1000)
    parser.add_argument("--max-memory", type=int, default=8 << 30, help="bytes per query (default 8 GiB)")
    parser.add_argument("--search-guard", type=float, default=1e-4)
    args = parser.parse_args()

    dataset, kind, tier = datasets.parse_model(args.model)
    args.delta = datasets.SPECS[dataset].delta
    checkpoints = sorted(float(c) for c in args.checkpoints.split(","))
    if args.method in ("multi", "derived") and args.query != "targeted":
        parser.error(f"--method {args.method} answers targeted queries")
    if args.method == "minmax" and args.query != "untargeted":
        parser.error("--method minmax answers untargeted queries")

    with open(os.path.join(MODELS, args.model + ".json")) as f:
        at = veritas.AddTree.from_json(f.read())
    data = np.load(os.path.join(MODELS, args.model + ".npz"))
    X, y, rows, outputs = data["X"], data["y"], data["rows"], data["outputs"]
    err = np.abs(np.asarray(at.eval(X)).reshape(outputs.shape) - outputs).max()
    if err > 1e-9:
        raise RuntimeError(f"model evaluates differently in this version: {err}")
    num_classes = at.num_leaf_values()

    swapped, contrasts = {}, {}

    def swap(c):  # the ensemble with class c as class 0 (swap_class is in place)
        if c not in swapped:
            swapped[c] = at.copy()
            swapped[c].swap_class(c)
        return swapped[c]

    def contrast(a, b):  # f_a - f_b
        if (a, b) not in contrasts:
            contrasts[(a, b)] = at.contrast_classes(a, b)
        return contrasts[(a, b)]

    lo, hi = (0, len(X)) if args.examples is None else map(int, args.examples.split(":"))
    meta = {"model": args.model, "dataset": dataset, "kind": kind, "tier": tier}
    meta |= {**version_info(), **{k: v for k, v in vars(args).items() if k not in ("out", "model")}}
    with open(args.out, "a") as out:
        for i in range(lo, hi):
            x, label = X[i], int(y[i])
            targets = [c for c in range(num_classes) if c != label] if args.query == "targeted" else [None]
            for target in targets:
                # the transformed ensembles are built once per class (pair),
                # outside the timed part; the searches inside it
                if args.method == "multi":
                    jobs = [(None, swap(target), "MULTI_MAX_MAX_OUTPUT_DIFF", args.max_memory, ())]
                elif args.method == "minmax":
                    jobs = [(None, swap(label), "MULTI_MIN_MAX_OUTPUT_DIFF", args.max_memory, ())]
                elif args.method == "derived":
                    rivals = sorted((c for c in range(num_classes) if c != target), key=lambda c: -outputs[i, c])
                    d = len(x)
                    derived = [(contrast(target, c), d + k) for k, c in enumerate(rivals[1:])]
                    jobs = [(rivals[0], contrast(target, rivals[0]), args.heuristic, args.max_memory, derived)]
                else:
                    me = label if target is None else target
                    others = sorted((c for c in range(num_classes) if c != me), key=lambda c: -outputs[i, c])
                    mem = args.max_memory / len(others)
                    pair = (lambda c: (c, label)) if target is None else (lambda c: (target, c))
                    jobs = [(c, contrast(*pair(c)), args.heuristic, mem, ()) for c in others]

                def make_subs(jobs=jobs, x=x):
                    return [Sub(c, e, h, x, args, mem, at, dv) for c, e, h, mem, dv in jobs]

                query = Query(at, x, label, target, args)
                answer, t, logged, subs = run_query(query, make_subs, checkpoints)
                row = {"example": i, "row": int(rows[i]), "label": label, "target": target}
                infos = [s.info() for s in subs]
                row |= {"answer": answer, "time": t, "steps": sum(d["steps"] for d in infos)}
                row |= {"memory": max(d["memory"] for d in infos)}
                row |= {"verified": query.verified(subs) if answer == "sat" else None}
                row |= {"searches": infos, "checkpoints": logged, **meta}
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(f"{args.model} {i} {label}->{target}: {answer} {t:.3f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
