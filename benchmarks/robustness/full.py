"""Summarize a full robustness run (make_commands.py's budget-<s> folders)
per dataset, over all budgets and configurations.

    python benchmarks/robustness/full.py [--results DIR] [--budgets 0.5,2,10,30]
        [--configs v031-best,...] [--base v031-best]

For the focal sweep:

    python benchmarks/robustness/full.py --results build/robustness/results/focal \\
        --budgets 0.5,2,10 --configs focal-sweep --base v1inc-best

Reads <results>/budget-<s>/<config>-*.jsonl. Per dataset, the pairs
(example, target) of every configuration and budget, and per budget and
configuration:

- lower: the mean certified lower bound on the distance to the closest
  adversarial example (higher is better);
- found: the share of pairs for which an adversarial example was found;
- gap: the median of (closest example - lower bound) / closest example,
  the closest example over every configuration and budget, over the pairs
  with an example. A gap that is the same for every configuration is the
  resolution of the binary search (its number of halving steps), not a
  limit of the search;
- the budget --base needs to match each configuration's mean lower bound
  at each budget: the smallest budget of the grid whose mean is at least
  as large, ">max" if none.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from make_commands import GROUPS  # noqa: E402


def load(results, budgets, configs):
    data = {}  # (budget, config, dataset, example, target) -> row
    for b in budgets:
        for c in configs:
            for f in glob.glob(os.path.join(results, f"budget-{b}", f"{c}-*.jsonl")):
                with open(f) as fh:
                    for line in fh:
                        r = json.loads(line)
                        data[(b, c, r["dataset"], r["example"], r["target"])] = r
    return data


def closest_example(row):
    deltas = [q["adversarial_delta"] for q in row["log"] if "adversarial_delta" in q]
    return min(deltas) if deltas else None


def summarize(data, budgets, configs, base):
    for d in sorted({k[2] for k in data}):
        keys = sorted({k[3:] for k in data if k[2] == d})
        keys = [k for k in keys if all((b, c, d) + k in data for b in budgets for c in configs)]
        if not keys:
            print(f"\n{d}: no pair in every configuration and budget")
            continue
        rows = {(b, c): [data[(b, c, d) + k] for k in keys] for b in budgets for c in configs}
        lower = {bc: np.mean([r["lower"] for r in rs]) for bc, rs in rows.items()}
        found = {bc: np.mean([closest_example(r) is not None for r in rs]) for bc, rs in rows.items()}
        closest = {}
        for i in range(len(keys)):
            ex = [a for rs in rows.values() if (a := closest_example(rs[i])) is not None]
            if ex:
                closest[i] = min(ex)
        gap = {bc: np.median([(closest[i] - rs[i]["lower"]) / closest[i] for i in closest]) for bc, rs in rows.items()}

        print(f"\n{d}  pairs={len(keys)}  with an example (any run)={len(closest)}")
        print(f"  {'':<15}" + "".join(f"{c:>15}" for c in configs))
        for name, table, fmt in (("lower", lower, ".5g"), ("found", found, ".2f"), ("gap", gap, ".3f")):
            for b in budgets:
                print(f"  {name:<6}{b:>6}s  " + "".join(f"{table[(b, c)]:>15{fmt}}" for c in configs))
        if base in configs:
            for c in configs:
                if c == base:
                    continue
                eq = []
                for b in budgets:
                    match = [bb for bb in budgets if lower[(bb, base)] >= lower[(b, c)]]
                    eq.append(f"{b}s->{match[0] + 's' if match else '>' + budgets[-1] + 's'}")
                print(f"  {base} budget to match {c}: " + ", ".join(eq))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="build/robustness/results")
    parser.add_argument("--budgets", default="0.5,2,10,30")
    parser.add_argument("--configs", default="main", help="names, or a group of make_commands.py: main, focal-sweep")
    parser.add_argument("--base", default="v031-best", help="the configuration of the budget-to-match lines")
    args = parser.parse_args()
    budgets = args.budgets.split(",")
    configs = [c for name in args.configs.split(",") for c in GROUPS.get(name, [name])]
    summarize(load(args.results, budgets, configs), budgets, configs, args.base)


if __name__ == "__main__":
    main()
