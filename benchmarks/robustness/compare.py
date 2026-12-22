"""Compare robustness runs (outputs of run.py), per dataset.

    python benchmarks/robustness/compare.py \\
        v031='build/robustness/results/budget-2/v031-best-*.jsonl' \\
        v1inc='build/robustness/results/budget-2/v1inc-best-*.jsonl'

Each argument is NAME=GLOB[,GLOB...]. The (dataset, example, target) pairs
present in every run are compared; the first run is the base.

Binary searches, per dataset and run:

- lower:  mean certified lower bound on the distance to the closest
          adversarial example (higher is better)
- vs:     the mean lower bound relative to the base's
- better, worse: pairs whose lower bound is larger, smaller than the
          base's (relative difference > 1e-6)
- t:      mean time per pair
- fin:    pairs whose searches were all sat or unsat (none ran out of time
          or memory)

Veritas searches, per dataset and run: the number of sat, unsat, timeout
and oom searches, the mean time of a sat and of an unsat search, and the
search steps per second over all searches. The searches differ between
runs (each binary search picks its own deltas), so these are not paired.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run  # noqa: E402

KEY = ["dataset", "example", "target"]


def load(specs):
    """The runs {name: (results, searches)}, restricted to the pairs present
    in every run."""
    runs = {}
    for spec in specs:
        name, paths = spec.split("=", 1)
        globs = paths.split(",")
        runs[name] = (run.load_results(globs), run.load_searches(globs))
    common = None
    for results, _ in runs.values():
        keys = results[KEY].fillna(-1).drop_duplicates()
        common = keys if common is None else common.merge(keys)

    def keep(df):  # target -1 for binary datasets (None in the files)
        return df.assign(target=df.target.fillna(-1)).merge(common)

    return {name: (keep(results), keep(searches)) for name, (results, searches) in runs.items()}


def bounds_table(runs):
    base_name = next(iter(runs))
    base = runs[base_name][0].set_index(KEY).lower
    header = [
        f"| dataset | n | run | lower | vs {base_name} | better | worse | t | fin |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    rows = []
    for name, (results, _) in runs.items():
        for d, r in results.groupby("dataset"):
            r = r.set_index(KEY)
            b = base.loc[r.index]
            rel = (r.lower - b) / b.abs().clip(lower=1e-12)
            rows.append(
                (
                    d,
                    f"| {d} | {len(r)} | {name} | {r.lower.mean():.4g} | {100 * r.lower.mean() / b.mean():.1f}% "
                    f"| {(rel > 1e-6).sum()} | {(rel < -1e-6).sum()} | {r.time.mean():.3f} | {r.finished.sum()} |",
                )
            )
    return header + [line for _, line in sorted(rows, key=lambda r: r[0])]


def searches_table(runs):
    lines = [
        "| dataset | run | sat | unsat | timeout | oom | t_sat | t_unsat | steps/s |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    rows = []
    for name, (_, searches) in runs.items():
        for d, s in searches.groupby("dataset"):
            n = s.answer.value_counts()
            t = s.groupby("answer").time.mean()
            rows.append(
                (
                    d,
                    f"| {d} | {name} | {n.get('sat', 0)} | {n.get('unsat', 0)} | {n.get('timeout', 0)} "
                    f"| {n.get('oom', 0)} | {t.get('sat', float('nan')):.4f} | {t.get('unsat', float('nan')):.4f} "
                    f"| {s.steps.sum() / s.time.sum():.0f} |",
                )
            )
    return lines + [line for _, line in sorted(rows, key=lambda r: r[0])]


def main(specs):
    runs = load(specs)
    print("\n".join(bounds_table(runs)))
    print()
    print("\n".join(searches_table(runs)))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1:])
