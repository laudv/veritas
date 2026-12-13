"""Compare robustness runs (outputs of run.py), Table 1 style.

    python benchmarks/robustness/compare.py v031=build/robustness/results/v031-*.jsonl \\
        v1=build/robustness/results/v1-*.jsonl

Each argument is NAME=FILE[,FILE...] (shell globs are expanded per name).
Rows are matched on (dataset, example, target); only rows present in every
run are compared. Per dataset and run:

- delta:   mean lower bound on the distance to the closest adversarial
           example (higher is better: both are certified lower bounds)
- vs:      the mean delta relative to the first run
- t, sd:   mean and standard deviation of the time per (example, target)
- steps/s: Veritas search steps per second, over all queries
- better/worse: number of (example, target) pairs whose lower bound is
           larger/smaller than the first run's (relative difference > 1e-6)
- fin:     number of pairs in which every Veritas search finished (no
           OUT_OF_TIME or OUT_OF_MEMORY)
- t_fin:   mean time over the pairs in which every search finished in
           every run

Query benchmark results (run.py --deltas-from) get their own table: per
dataset and run, the number of searches, how many did not finish, the
total time, and the speedup relative to the first run (over the searches
that finished in every run).
"""

import collections
import glob
import json
import sys

import numpy as np


def load(spec):
    name, files = spec.split("=", 1)
    rows = {}
    for pattern in files.split(","):
        paths = [p for p in sorted(glob.glob(pattern)) if p.endswith(".jsonl")]
        if not paths:
            raise FileNotFoundError(f"no .jsonl files match {pattern}")
        for path in paths:
            with open(path) as f:
                for line in f:
                    r = json.loads(line)
                    rows[(r["dataset"], r["example"], r["target"])] = r
    return name, rows


def queries_table(runs, keys):
    by_dataset = collections.defaultdict(list)
    for k in keys:
        by_dataset[k[0]].append(k)
    base_name = runs[0][0]
    print(f"| dataset | run | searches | unfinished | time | speedup vs {base_name} |")
    print("|---|---|---|---|---|---|")
    for d in sorted(by_dataset):
        ks = by_dataset[d]

        def done(q):
            return q["reason"] not in ("OUT_OF_TIME", "OUT_OF_MEMORY")

        # searches (key, index) that finished in every run
        common = [
            (k, i) for k in ks for i in range(len(runs[0][1][k]["log"])) if all(done(rows[k]["log"][i]) for _, rows in runs)
        ]
        base = sum(runs[0][1][k]["log"][i]["time"] for k, i in common)
        for name, rows in runs:
            qs = [q for k in ks for q in rows[k]["log"]]
            t = sum(rows[k]["log"][i]["time"] for k, i in common)
            print(
                f"| {d} | {name} | {len(qs)} | {sum(not done(q) for q in qs)} "
                f"| {sum(q['time'] for q in qs):.2f} | {base / t if t > 0 else float('nan'):.2f}x |"
            )


def main(specs):
    runs = [load(s) for s in specs]
    keys = set.intersection(*(set(rows) for _, rows in runs))
    if any(r.get("mode") == "queries" for _, rows in runs for r in rows.values()):
        queries_table(runs, keys)
        return
    by_dataset = collections.defaultdict(list)
    for k in keys:
        by_dataset[k[0]].append(k)

    base_name = runs[0][0]
    print(f"| dataset | n | run | delta | vs {base_name} | t | sd | steps/s | better | worse | fin | t_fin |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for d in sorted(by_dataset):
        ks = sorted(by_dataset[d], key=lambda k: (k[1], -1 if k[2] is None else k[2]))
        base = np.array([runs[0][1][k]["lower"] for k in ks])
        fin_all = [k for k in ks if all(rows[k].get("finished", False) for _, rows in runs)]
        for name, rows in runs:
            lower = np.array([rows[k]["lower"] for k in ks])
            times = np.array([rows[k]["time"] for k in ks])
            steps = sum(q["steps"] for k in ks for q in rows[k]["log"])
            qtime = sum(q["time"] for k in ks for q in rows[k]["log"])
            rel = (lower - base) / np.maximum(np.abs(base), 1e-12)
            fin = sum(rows[k].get("finished", False) for k in ks)
            t_fin = np.mean([rows[k]["time"] for k in fin_all]) if fin_all else float("nan")
            print(
                f"| {d} | {len(ks)} | {name} | {lower.mean():.4g} | {100 * lower.mean() / base.mean():.1f}% "
                f"| {times.mean():.3f} | {times.std():.3f} | {steps / qtime:.0f} "
                f"| {(rel > 1e-6).sum()} | {(rel < -1e-6).sum()} | {fin} | {t_fin:.3f} |"
            )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1:])
