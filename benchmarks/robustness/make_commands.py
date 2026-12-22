"""Write the run.py invocations of the robustness experiment, one per line,
for GNU parallel (or benchmarks/experiment.sh, which runs them).

    python benchmarks/robustness/make_commands.py > commands.txt
    parallel --jobs 16 --joblog joblog.txt --resume < commands.txt

Run the commands from the repository root. They need the versions, built
with benchmarks/build_version.sh (build/versions/<version>), and the models
in $PINAC_SCRATCH/models (benchmarks/models.py).

Each job is one (budget, configuration, dataset, chunk of examples) and
writes its own files:

    <results>/budget-<s>/<config>-<dataset>-<a>-<b>.jsonl
    <results>/budget-<s>/<config>-<dataset>-<a>-<b>.log

Read them with run.load_results or compare.py, e.g. with the glob
'<results>/budget-2/v1inc-best-*.jsonl'.

Budgets (--budgets, default 0.5,2,10,30): seconds per example and target
for the binary search. A configuration is a version (a folder in
build/versions), a heuristic, focal_eps and max_focal_size; see CONFIGS.
The default configurations are v0.3.1 and v1 with MAX_OUTPUT, and v1 with
MAX_INCREMENTAL_OUTPUT, each with best-first search (focal_eps 1, the
setting of Table 1) and focal search (focal_eps 0.8, max_focal_size 32).

Timing: jobs that run side by side share memory bandwidth and clock speed;
use at most one job per physical core, and compare configurations only
within one run of the commands file (the jobs are interleaved, so the
configurations of a dataset and chunk run under the same load).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run  # noqa: E402

# name: (version, heuristic, focal_eps, max_focal_size)
CONFIGS = {
    "v031-best": ("v031", "MAX_OUTPUT", 1.0, 32),
    "v031-focal": ("v031", "MAX_OUTPUT", 0.8, 32),
    "v1-best": ("v1", "MAX_OUTPUT", 1.0, 32),
    "v1-focal": ("v1", "MAX_OUTPUT", 0.8, 32),
    "v1inc-best": ("v1", "MAX_INCREMENTAL_OUTPUT", 1.0, 32),
    "v1inc-focal": ("v1", "MAX_INCREMENTAL_OUTPUT", 0.8, 32),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--budgets", default="0.5,2,10,30", help="seconds per example and target")
    parser.add_argument("--configs", default=",".join(CONFIGS), help=f"of {', '.join(CONFIGS)}")
    parser.add_argument("--datasets", default=",".join(run.DATASETS))
    parser.add_argument("--chunk", type=int, default=20, help="examples per job")
    parser.add_argument("--examples", type=int, default=None, help="only the first N examples per dataset (pilot)")
    parser.add_argument("--max-memory", type=float, default=8.0, help="GiB per search")
    parser.add_argument("--python", default="python")
    parser.add_argument("--results", default="build/robustness/results")
    args = parser.parse_args()

    configs = args.configs.split(",")
    for c in configs:
        if c not in CONFIGS:
            parser.error(f"unknown config {c}; one of {', '.join(CONFIGS)}")
    datasets = args.datasets.split(",")
    for d in datasets:
        if d not in run.DATASETS:
            parser.error(f"unknown dataset {d}; one of {', '.join(run.DATASETS)}")

    memory = int(args.max_memory * (1 << 30))
    for budget in args.budgets.split(","):
        outdir = f"{args.results}/budget-{budget}"
        for d in datasets:
            n = run.DATASETS[d][2]
            n = n if args.examples is None else min(n, args.examples)
            for a in range(0, n, args.chunk):
                b = min(n, a + args.chunk)
                for c in configs:  # interleaved: the configs of a chunk run side by side
                    version, heuristic, eps, size = CONFIGS[c]
                    out = f"{outdir}/{c}-{d}-{a}-{b}"
                    print(
                        f"mkdir -p {outdir} && rm -f {out}.jsonl && VERITAS_PKG=build/versions/{version}/pkg"
                        f" {args.python} benchmarks/robustness/run.py {d} --examples {a}:{b}"
                        f" --heuristic {heuristic} --focal-eps {eps:g} --max-focal-size {size}"
                        f" --max-time {budget} --max-memory {memory} --out {out}.jsonl 2> {out}.log"
                    )


if __name__ == "__main__":
    main()
