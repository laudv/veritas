"""Refactoring check: same search, same steps, and the time?

Run it before and after a refactoring that promises the same search. It
runs locally in minutes, on synthetic data (make_friedman1, no prada), with
the installed Veritas.

Runs a fixed set of searches (models x points x directions x settings),
each to optimality or a step cap, and writes one CSV row per search. The
deterministic columns (steps, solutions, output, status) must not change in
a refactoring that promises the same search; the time column shows its
cost. Each search is repeated --repeats times; `time` is the fastest run,
`time_max` the slowest, to show the run-to-run spread.

The *_cut settings set Config.ignore_state_when_worse_than to
`out - CUT_FRAC * (root - out)`, with `out` the output and `root` the root
bound of the "incremental" search of the same point and direction: a threshold
on the worse side of the optimum, so that states are ignored (with the
incremental heuristic mostly before they are scored, the early cutoff) and the
optimum is still found. `ignored` and `cut_off` are the
stats.num_states_ignored and stats.num_states_cut_off of the search.

With --compare, the new rows are checked against an earlier CSV: a
difference in a deterministic column is reported per row, and the time
ratio new/old is summarized per heuristic setting.

Usage:
    python benchmarks/refactor_check.py --out before.csv
    python benchmarks/refactor_check.py --out after.csv --compare before.csv
"""

import argparse
import csv
import time

import numpy as np
import veritas
from sklearn.datasets import make_friedman1
from sklearn.ensemble import RandomForestRegressor
from veritas import Config, DerivedFeature, HeuristicType, Interval
from xgboost import XGBRegressor

DETERMINISTIC = ["steps", "solutions", "output", "status"]

# name -> (heuristic per direction, focal_eps, partial_expansion, cut)
# The *_cut settings need "incremental" to run before them (see run_all).
SETTINGS = {
    "basic": ({"max": HeuristicType.MAX_OUTPUT, "min": HeuristicType.MIN_OUTPUT}, 1.0, False, False),
    "incremental": (
        {"max": HeuristicType.MAX_INCREMENTAL_OUTPUT, "min": HeuristicType.MIN_INCREMENTAL_OUTPUT},
        1.0,
        False,
        False,
    ),
    "incremental_partial": (
        {"max": HeuristicType.MAX_INCREMENTAL_OUTPUT, "min": HeuristicType.MIN_INCREMENTAL_OUTPUT},
        1.0,
        True,
        False,
    ),
    "incremental_focal": (
        {"max": HeuristicType.MAX_INCREMENTAL_OUTPUT, "min": HeuristicType.MIN_INCREMENTAL_OUTPUT},
        0.8,
        False,
        False,
    ),
    "basic_cut": ({"max": HeuristicType.MAX_OUTPUT, "min": HeuristicType.MIN_OUTPUT}, 1.0, False, True),
    "incremental_cut": (
        {"max": HeuristicType.MAX_INCREMENTAL_OUTPUT, "min": HeuristicType.MIN_INCREMENTAL_OUTPUT},
        1.0,
        False,
        True,
    ),
    "incremental_focal_cut": (
        {"max": HeuristicType.MAX_INCREMENTAL_OUTPUT, "min": HeuristicType.MIN_INCREMENTAL_OUTPUT},
        0.8,
        False,
        True,
    ),
}
CUT_FRAC = 0.1


def models():
    """Yield (name, main AddTree, derived-feature list, X of the inputs)."""
    X, y = make_friedman1(n_samples=2000, n_features=10, noise=1.0, random_state=0)
    for n in (100, 500):
        rf = RandomForestRegressor(n_estimators=n, max_depth=8, n_jobs=-1, random_state=0).fit(X, y)
        yield f"rf{n}", veritas.get_addtree(rf, silent=True), [], X
    xgb = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist", random_state=0).fit(X, y)
    yield "xgb200", veritas.get_addtree(xgb, silent=True), [], X

    # Derived feature e (id 10) approximates the friedman1 term
    # sin(pi x0 x1); the main model reads x and e.
    e_true = np.sin(np.pi * X[:, 0] * X[:, 1])
    E = XGBRegressor(n_estimators=20, max_depth=4, learning_rate=0.3, tree_method="hist", random_state=0).fit(X[:, :2], e_true)
    E_at = veritas.get_addtree(E, silent=True)
    Xe = np.column_stack([X, E.predict(X[:, :2])])
    M = XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, tree_method="hist", random_state=0).fit(Xe, y)
    yield "derived", veritas.get_addtree(M, silent=True), [DerivedFeature(E_at, 10)], X


def run_once(at, derived, box, h, eps, partial, threshold, max_steps):
    config = Config(h)
    config.focal_eps = eps
    config.partial_expansion = partial
    if threshold is not None:
        config.ignore_state_when_worse_than = threshold
    s = config.get_search(at, box, derived)
    root = s.current_bounds().top_of_open
    t0 = time.perf_counter()
    status = "opt"
    while not s.is_optimal():
        reason = s.steps(100)
        if reason in (veritas.StopReason.NO_MORE_OPEN, veritas.StopReason.OUT_OF_MEMORY):
            status = str(reason).split(".")[-1]
            break
        if s.stats.num_steps >= max_steps:
            status = "step_cap"
            break
    t = time.perf_counter() - t0
    out = s.get_solution(0).output if s.num_solutions() > 0 else float("nan")
    return dict(
        steps=s.stats.num_steps,
        solutions=s.num_solutions(),
        output=f"{out:.9g}",
        status=status,
        time=t,
        ignored=s.stats.num_states_ignored,
        cut_off=s.stats.num_states_cut_off,
        root=root,
        out=out,
    )


def run_all(args):
    rows = []
    rng = np.random.default_rng(1)
    for name, at, derived, X in models():
        points = X[rng.choice(len(X), args.points, replace=False)]
        for p, x in enumerate(points):
            box = [(i, Interval(v - args.radius, v + args.radius)) for i, v in enumerate(x)]
            for d in ("max", "min"):
                threshold = None
                for sname, (hs, eps, partial, cut) in SETTINGS.items():
                    if cut and threshold is None:
                        continue  # the incremental search found no solution
                    rs = [
                        run_once(at, derived, box, hs[d], eps, partial, threshold if cut else None, args.max_steps)
                        for _ in range(args.repeats)
                    ]
                    if sname == "incremental" and rs[0]["solutions"] > 0:
                        out, root = rs[0]["out"], rs[0]["root"]
                        threshold = out - CUT_FRAC * (root - out)
                    times = [r["time"] for r in rs]
                    row = dict(
                        model=name,
                        point=p,
                        dir=d,
                        setting=sname,
                        **{k: rs[0][k] for k in DETERMINISTIC},
                        time=f"{min(times):.4f}",
                        time_max=f"{max(times):.4f}",
                        ignored=rs[0]["ignored"],
                        cut_off=rs[0]["cut_off"],
                    )
                    if any(r[k] != rs[0][k] for r in rs for k in DETERMINISTIC):
                        row["status"] += "_NONDETERMINISTIC"
                    print(",".join(str(v) for v in row.values()), flush=True)
                    rows.append(row)
    return rows


def compare(rows, path):
    key = lambda r: (r["model"], str(r["point"]), r["dir"], r["setting"])
    with open(path) as f:
        old = {key(r): r for r in csv.DictReader(f)}
    ratios = {}
    totals = {}
    diffs = 0
    for r in rows:
        o = old.get(key(r))
        if o is None:
            print("new row:", key(r))
            continue
        for k in DETERMINISTIC:
            if str(r[k]) != o[k]:
                diffs += 1
                print(f"DIFF {key(r)} {k}: {o[k]} -> {r[k]}")
        ratios.setdefault(r["setting"], []).append(float(r["time"]) / max(float(o["time"]), 1e-9))
        tot = totals.setdefault(r["setting"], [0.0, 0.0])
        tot[0] += float(r["time"])
        tot[1] += float(o["time"])
    print(f"{diffs} differences in deterministic columns")
    print("time new/old per setting: total (sum of fastest runs), and the")
    print("median/min/max of the per-search ratios")
    for s, rs in ratios.items():
        new, old = totals[s]
        print(
            f"  {s:16s} total {new:7.3f}s / {old:7.3f}s = {new / old:.3f}"
            f"  median {np.median(rs):.3f}  min {min(rs):.3f}"
            f"  max {max(rs):.3f}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="CSV file to write")
    parser.add_argument("--compare", help="earlier CSV to compare with")
    parser.add_argument("--points", type=int, default=3)
    parser.add_argument("--radius", type=float, default=0.2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=20_000)
    args = parser.parse_args()

    rows = run_all(args)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    if args.compare:
        compare(rows, args.compare)


if __name__ == "__main__":
    main()
