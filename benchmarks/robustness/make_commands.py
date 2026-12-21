"""Write the run.py invocations of the robustness experiment, one per line,
for GNU parallel (or any job runner).

    python benchmarks/robustness/make_commands.py > commands.txt
    parallel --jobs 16 --joblog joblog.txt --resume < commands.txt

Run the commands from the repository root. They need:
- the versions, built with build_version.sh (build/versions/v031, v1);
- build/robustness/models (from prepare_models.py; copy it over to run on
  another machine, which then needs neither prada nor the data);
- a Python with numpy and pandas.

Each job is one (budget, configuration, dataset, chunk of examples) and
writes its own file:

    build/robustness/results/budget-<s>/<config>-<dataset>-<a>-<b>.jsonl
    build/robustness/results/budget-<s>/<config>-<dataset>-<a>-<b>.log

so the results of all jobs are independent files; compare.py reads them
with a glob, e.g. v1-focal='build/robustness/results/budget-2/v1-focal-*'.

Budgets (--budgets, default 0.5,2,10,30): seconds per example and target
for the binary search, the same for every dataset. Configurations: v0.3.1
basic, v1 basic, v1 incremental, each with focal search (focal_eps 0.8) and
best-first search (focal_eps 1, the setting of Table 1). Memory limit
--max-memory per search (default 8 GiB; the paper used 1 GiB).

Focal sweep (--configs focal-sweep): v1 incremental with a wide focal band
and a small cap, v1inc-e<focal_eps>-s<max_focal_size> for focal_eps 0.2,
0.5 and max_focal_size 8, 16, 32, and v1inc-best as the reference. Run it
on the datasets that discriminate, into its own results folder, so that
its v1inc-best does not overwrite the main run's:

    python benchmarks/robustness/make_commands.py --configs focal-sweep \
        --budgets 0.5,2,10 --datasets mnist,f-mnist,mnist2v6,webspam \
        --results build/robustness/results/focal > commands-focal.txt

Query benchmark (--queries-ref CONFIG --queries-budget S): instead, time
every configuration on the searches logged by CONFIG at budget S (run.py
--deltas-from), each with --query-timeout seconds. Results go to
build/robustness/results/queries-<CONFIG>-<S>/.

Timing: jobs that run side by side share memory bandwidth and clock speed;
use at most one job per physical core, and compare configurations only
within one run of the commands file (the jobs are interleaved, so the
configurations of a dataset and chunk run under the same load).
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import datasets  # noqa: E402

# name: (version, heuristic, focal_eps, max_focal_size)
CONFIGS = {
    "v031-focal": ("v031", "MAX_OUTPUT", 0.8, 1000),
    "v1-focal": ("v1", "MAX_OUTPUT", 0.8, 1000),
    "v1inc-focal": ("v1", "MAX_INCREMENTAL_OUTPUT", 0.8, 1000),
    "v031-best": ("v031", "MAX_OUTPUT", 1.0, 1000),
    "v1-best": ("v1", "MAX_OUTPUT", 1.0, 1000),
    "v1inc-best": ("v1", "MAX_INCREMENTAL_OUTPUT", 1.0, 1000),
}
MAIN = list(CONFIGS)
FOCAL_SWEEP = ["v1inc-best"]
for eps in (0.2, 0.5):
    for size in (8, 16, 32):
        CONFIGS[f"v1inc-e{eps:g}-s{size}"] = ("v1", "MAX_INCREMENTAL_OUTPUT", eps, size)
        FOCAL_SWEEP.append(f"v1inc-e{eps:g}-s{size}")
# v1gm: the first version with ExpansionTreeChoice.GAP_TIMES_MEAN, compared with
# v1inc-best of the main run and v1inc-e0.2-s32 of the focal sweep.
# v031check-best repeats v031-best, to check that the machine is as fast as it
# was in the main run.
CONFIGS["v1incgm-best"] = ("v1gm", "MAX_INCREMENTAL_OUTPUT", 1.0, 1000)
CONFIGS["v1incgm-e0.2-s32"] = ("v1gm", "MAX_INCREMENTAL_OUTPUT", 0.2, 32)
CONFIGS["v031check-best"] = ("v031", "MAX_OUTPUT", 1.0, 1000)
GROUPS = {"main": MAIN, "focal-sweep": FOCAL_SWEEP}
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--budgets", default="0.5,2,10,30", help="seconds per example and target")
    parser.add_argument("--configs", default="main", help="names, or a group: main (default), focal-sweep")
    parser.add_argument("--datasets", default=",".join(datasets.SPECS))
    parser.add_argument("--chunk", type=int, default=20, help="examples per job")
    parser.add_argument("--examples", type=int, default=None, help="only the first N examples per dataset (pilot)")
    parser.add_argument("--max-memory", type=float, default=8.0, help="GiB per search")
    parser.add_argument("--queries-ref", default=None, help="query benchmark: the reference configuration")
    parser.add_argument("--queries-budget", default=None, help="query benchmark: the reference's budget")
    parser.add_argument("--which", default="decisive", help="query benchmark: decisive or all deltas")
    parser.add_argument("--query-timeout", type=float, default=60.0, help="query benchmark: seconds per search")
    parser.add_argument("--python", default="python")
    parser.add_argument("--results", default="build/robustness/results")
    args = parser.parse_args()

    configs = [c for name in args.configs.split(",") for c in GROUPS.get(name, [name])]
    for c in configs + ([args.queries_ref] if args.queries_ref else []):
        if c not in CONFIGS:
            parser.error(f"unknown config {c}; one of {', '.join(CONFIGS)}")
    if (args.queries_ref is None) != (args.queries_budget is None):
        parser.error("--queries-ref and --queries-budget go together")

    memory = int(args.max_memory * (1 << 30))
    if args.queries_ref is None:
        jobs = [(f"{args.results}/budget-{b}", f" --max-time {b}", "budget") for b in args.budgets.split(",")]
    else:
        ref = f"{args.results}/budget-{args.queries_budget}/{args.queries_ref}"
        outdir = f"{args.results}/queries-{args.queries_ref}-{args.queries_budget}"
        jobs = [(outdir, f" --which {args.which} --query-timeout {args.query_timeout:g}", ref)]
    for outdir, extra, ref in jobs:
        for d in args.datasets.split(","):
            n = len(np.load(os.path.join(ROOT, "build", "robustness", "models", d + ".npz"))["y"])
            n = n if args.examples is None else min(n, args.examples)
            for a in range(0, n, args.chunk):
                b = min(n, a + args.chunk)
                deltas = "" if ref == "budget" else f" --deltas-from '{ref}-{d}-*.jsonl'"
                for c in configs:  # interleaved: the configs of a chunk run side by side
                    version, heuristic, eps, size = CONFIGS[c]
                    out = f"{outdir}/{c}-{d}-{a}-{b}"
                    print(
                        f"mkdir -p {outdir} && rm -f {out}.jsonl && VERITAS_PKG=build/versions/{version}/pkg"
                        f" {args.python} benchmarks/robustness/run.py {d} --examples {a}:{b}"
                        f" --heuristic {heuristic} --focal-eps {eps:g} --max-focal-size {size}"
                        f" --max-memory {memory}{extra}{deltas}"
                        f" --out {out}.jsonl 2> {out}.log"
                    )


if __name__ == "__main__":
    main()
