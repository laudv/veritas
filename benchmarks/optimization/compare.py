"""Compare optimization runs (outputs of run.py), per model.

    R=build/optimization/results/max
    python benchmarks/optimization/compare.py v031="$R/v031-best-*.jsonl" \\
        v1inc="$R/v1inc-best-*.jsonl" v1inc-focal="$R/v1inc-focal-*.jsonl"

Each argument is NAME=GLOB[,GLOB...]; compare runs of one direction
(make_commands.py's max and min folders). The queries (model, example)
present in every run are compared; the first run is the base. The
reference output of a query is the best output of any run. Per model and
run:

- n: queries; optimal, oom, timeout: the answers within the last
  checkpoint;
- <=<s>s: the share of queries proven optimal within each checkpoint;
- t_opt: the median time of the queries proven optimal;
- vs base: the base's time over this run's, summed over the queries both
  proved optimal (> 1: faster than the base);
- t_first: the median time to the first solution;
- tol: the share of queries with a solution within --tol of the reference
  (relative to its absolute value), and t_tol the median time to the first
  such solution over those queries;
- wrong: queries proven optimal with an output that differs from the
  reference (another run found a better solution, or a different optimum).
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402  (benchmarks/common.py)
import run  # noqa: E402

KEY = ["model", "example"]


def first_within(improvements, target, sign):
    """The time of the first improvement at least as good as target (sign 1
    for max, -1 for min); inf if none."""
    for t, out in improvements:
        if sign * out >= sign * target:
            return t
    return float("inf")


def table(runs, tol):
    first = next(iter(runs.values()))
    directions = first.direction.unique()
    if len(directions) != 1:
        raise ValueError(f"runs of one direction only, got {list(directions)}")
    sign = 1.0 if directions[0] == "max" else -1.0
    checkpoints = sorted({float(c) for cps in first.checkpoints.unique() for c in cps.split(",")})

    # the reference output per query: the best of any run
    best = None
    for r in runs.values():
        out = r.set_index(KEY).output.astype(float) * sign
        best = out if best is None else np.fmax(best, out.reindex(best.index))
    reference = best * sign

    base_name = next(iter(runs))
    base = runs[base_name].set_index(KEY)
    cps = " | ".join(f"<={c:g}s" for c in checkpoints)
    header = [
        f"| model | run | n | optimal | oom | timeout | {cps} | t_opt | vs {base_name} | t_first | tol | t_tol | wrong |",
        "|---|---|---|---|---|---|" + "---|" * len(checkpoints) + "---|---|---|---|---|---|",
    ]
    rows = []
    for name, results in runs.items():
        for model, r in results.groupby("model"):
            r = r.set_index(KEY)
            n = r.answer.value_counts()
            opt = r[r.answer == "optimal"]
            shares = " | ".join(f"{(opt.time <= c).sum() / len(r):.2f}" for c in checkpoints)
            t_opt = np.median(opt.time) if len(opt) else float("nan")
            b = base.loc[r.index]
            both = (r.answer == "optimal") & (b.answer == "optimal")
            vs = b.time[both].sum() / r.time[both].sum() if both.any() else float("nan")
            t_first = np.median([imp[0][0] if imp else float("inf") for imp in r.improvements])
            ref = reference.loc[r.index]
            slack = tol * ref.abs()
            t_tol = np.array([first_within(imp, ref[k] - sign * slack[k], sign) for k, imp in r.improvements.items()])
            reached = np.isfinite(t_tol)
            t_tol_med = np.median(t_tol[reached]) if reached.any() else float("nan")
            gap = (ref.loc[opt.index] - opt.output.astype(float)).abs()
            wrong = int((gap > 1e-9 * np.maximum(1.0, ref.loc[opt.index].abs())).sum())
            rows.append(
                (
                    model,
                    f"| {model} | {name} | {len(r)} | {n.get('optimal', 0)} | {n.get('oom', 0)} "
                    f"| {n.get('timeout', 0)} | {shares} | {t_opt:.3f} | {vs:.2f} | {t_first:.4f} "
                    f"| {reached.mean():.2f} | {t_tol_med:.3f} | {wrong} |",
                )
            )
    return header + [line for _, line in sorted(rows, key=lambda r: r[0])]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="NAME=GLOB[,GLOB...]")
    parser.add_argument("--tol", type=float, default=0.01, help="relative tolerance for tol and t_tol")
    args = parser.parse_args()
    runs = common.load_runs(args.runs, run.load_results, KEY)
    print("\n".join(table(runs, args.tol)))


if __name__ == "__main__":
    main()
