"""Helpers shared by the benchmarks: importing the Veritas version under
test, recording which one it is, running a search to its answer, checking
solutions the same way for every version, and reading result files."""

import glob
import json
import os
import sys
import time


def import_veritas():
    """Import veritas from VERITAS_PKG (a folder made by build_version.sh),
    also when an editable install of Veritas is present; without
    VERITAS_PKG, the installed one."""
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


def version_info(veritas):
    """The folder veritas was imported from and its git revision (the
    REVISION file of build_version.sh), for the result files."""
    pkg = os.environ.get("VERITAS_PKG")
    rev = os.path.join(os.path.dirname(os.path.abspath(pkg)), "REVISION") if pkg else None
    return {
        "veritas": os.path.dirname(veritas.__file__),
        "revision": open(rev).read().strip() if rev and os.path.exists(rev) else "working tree",
    }


def step_until_answer(search, t0, checkpoints):
    """Step the search until it answers or the last checkpoint (seconds
    since t0, sorted) passes. Returns (answer, bounds): answer sat (a
    solution), unsat (no solution and no open states: with a pruning
    threshold or derived constraints, a proof that none exists), oom or
    timeout; bounds the search's bound at each checkpoint that passed before
    the answer, keyed by str(checkpoint). Before the step_for fix in v1,
    step_for could return OUT_OF_TIME after OUT_OF_MEMORY and raise on the
    next call (v0.3.1 does): that exception also counts as oom."""
    bounds = {}
    for cp in checkpoints:
        remaining = cp - (time.perf_counter() - t0)
        reason = None
        if remaining > 0.0:
            try:
                reason = str(search.step_for(remaining, 100)).split(".")[-1]
            except RuntimeError as e:
                if "OUT_OF_MEMORY" not in str(e):
                    raise
                reason = "OUT_OF_MEMORY"
        if search.num_solutions() > 0:
            return "sat", bounds
        if reason == "OUT_OF_MEMORY":  # open may be incomplete
            return "oom", bounds
        if search.num_open() == 0:
            return "unsat", bounds
        bounds[str(cp)] = search.current_bounds().best
    return "timeout", bounds


def closest_example(box, x, eps):
    """x moved into the box (a solution's box(): feature id -> Interval),
    as veritas.get_closest_example of v1. The benchmarks check the solutions
    of every version with this one, because v0.3.1's has two bugs: it
    raises on a derived feature in the box (ids >= len(x), skipped here),
    and for an interval narrower than eps it gives hi - eps, below lo (here:
    the midpoint)."""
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


def read_jsonl(paths):
    """The JSON lines of the files matching paths (a glob, or a list of
    globs), as a list of dicts."""
    rows = []
    for pattern in [paths] if isinstance(paths, str) else paths:
        files = sorted(glob.glob(pattern))
        if not files:
            raise FileNotFoundError(f"no result files match {pattern}")
        for path in files:
            with open(path) as f:
                rows.extend(json.loads(line) for line in f)
    return rows


ANSWERED = ("sat", "unsat")


def load_runs(specs, load_results, key):
    """The runs of NAME=GLOB[,GLOB...] specs, {name: load_results(globs)},
    restricted to the queries (key columns) present in every run."""
    runs = {}
    for spec in specs:
        name, paths = spec.split("=", 1)
        runs[name] = load_results(paths.split(","))
    common = None
    for results in runs.values():
        keys = results[key].drop_duplicates()
        common = keys if common is None else common.merge(keys)
    return {name: results.merge(common) for name, results in runs.items()}


def answers_table(runs, key, group):
    """A markdown table of runs of answer queries (sat, unsat, oom, timeout;
    run.py's of multiclass and counterfactuals), one row per value of the
    column group and run; the first run is the base. Columns: n; the number
    of sat, unsat, oom and timeout answers; per checkpoint, the share of
    queries answered (sat or unsat) within it; t_med, the median time of the
    answered queries; vs base, the base's time over this run's, summed over
    the queries both answered (> 1: faster); wrong, the queries whose answer
    contradicts another run's (sat vs unsat) or whose sat example failed
    its check (verified False)."""
    import numpy as np

    first = next(iter(runs.values()))
    checkpoints = sorted({float(c) for cps in first.checkpoints.unique() for c in cps.split(",")})
    # per query, the set of decisive answers (sat, unsat) over all runs
    decided = None
    for r in runs.values():
        a = r.set_index(key).answer
        sets = a.where(a.isin(ANSWERED)).map(lambda v: {v} if isinstance(v, str) else set())
        decided = sets if decided is None else decided.combine(sets, lambda x, y: x | y)
    base_name = next(iter(runs))
    base = runs[base_name].set_index(key)

    cps = " | ".join(f"<={c:g}s" for c in checkpoints)
    header = [
        f"| {group} | run | n | sat | unsat | oom | timeout | {cps} | t_med | vs {base_name} | wrong |",
        "|---|---|---|---|---|---|---|" + "---|" * len(checkpoints) + "---|---|---|",
    ]
    rows = []
    for name, results in runs.items():
        for g, r in results.groupby(group):
            r = r.set_index(key)
            n = r.answer.value_counts()
            ok = r[r.answer.isin(ANSWERED)]
            shares = " | ".join(f"{(ok.time <= c).sum() / len(r):.2f}" for c in checkpoints)
            t_med = np.median(ok.time) if len(ok) else float("nan")
            b = base.loc[r.index]
            both = r.answer.isin(ANSWERED) & b.answer.isin(ANSWERED)
            vs = b.time[both].sum() / r.time[both].sum() if both.any() else float("nan")
            contradicted = [ans in ANSWERED and bool(decided[k] - {ans}) for k, ans in r.answer.items()]
            wrong = int(np.sum(contradicted) + (r.verified == False).sum())  # noqa: E712 (None: not sat)
            rows.append(
                (
                    g,
                    f"| {g} | {name} | {len(r)} | {n.get('sat', 0)} | {n.get('unsat', 0)} | {n.get('oom', 0)} "
                    f"| {n.get('timeout', 0)} | {shares} | {t_med:.3f} | {vs:.2f} | {wrong} |",
                )
            )
    return header + [line for _, line in sorted(rows, key=lambda r: r[0])]
