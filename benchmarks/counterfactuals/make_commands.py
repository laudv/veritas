"""Write the run.py invocations of the counterfactual benchmark, one per
line, for GNU parallel (or benchmarks/experiment.sh, which runs them).

    python benchmarks/counterfactuals/make_commands.py > commands.txt
    parallel --jobs <physical cores> --joblog joblog.txt --resume < commands.txt

Run the commands from the repository root. They need the versions, built
with benchmarks/build_version.sh (build/versions/<version>), and the models
in $PINAC_SCRATCH/models (benchmarks/models.py).

Each job is one (normality factor, configuration, dataset, chunk of
examples) and writes its own files:

    <results>/normality-<factor>/<config>-<dataset>-<a>-<b>.jsonl
    <results>/normality-<factor>/<config>-<dataset>-<a>-<b>.log

Read them with run.load_results or compare.py, one factor at a time. The
jobs of a chunk are interleaved, so the configurations of a factor, dataset
and chunk run under the same load.

Normality factors (--normality-factors, default 1,1.01,1.025,1.05): run.py
--normality-factor, the minimum normality of a counterfactual relative to
x. As the factor grows, the queries go from mostly sat to mostly unsat, at
a different factor per dataset (in a pilot: webspam around 1.01-1.025,
covtype around 1.025-1.05, ijcnn1 at 1.05 or above), so the sweep covers
each dataset's transition. The classifier encoding proves unsat cheaply
and finds counterfactuals at a higher cost near the transition; the
isolation forest encoding the other way around.

A configuration is a version (a folder in build/versions), the main
ensemble (run.py --main-ensemble), a heuristic, focal_eps, max_focal_size
and the expansion tree choice (None: the version's default); see CONFIGS.
The default configurations are v1 with MAX_INCREMENTAL_OUTPUT, the
classifier or the isolation forest as the objective, each with best-first
search (focal_eps 1) and focal search (focal_eps 0.8, max_focal_size 32).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run  # noqa: E402

# name: (version, main ensemble, heuristic, focal_eps, max_focal_size, expansion_tree_choice)
CONFIGS = {
    "v1inc-clf-best": ("v1", "classifier", "MAX_INCREMENTAL_OUTPUT", 1.0, 32, None),
    "v1inc-clf-focal": ("v1", "classifier", "MAX_INCREMENTAL_OUTPUT", 0.8, 32, None),
    "v1inc-if-best": ("v1", "iforest", "MAX_INCREMENTAL_OUTPUT", 1.0, 32, None),
    "v1inc-if-focal": ("v1", "iforest", "MAX_INCREMENTAL_OUTPUT", 0.8, 32, None),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", default=",".join(CONFIGS), help=f"of {', '.join(CONFIGS)}")
    parser.add_argument("--datasets", default=",".join(run.DATASETS))
    parser.add_argument("--examples", default=f"0:{run.NUM_EXAMPLES}", help="range a:b of example indices")
    parser.add_argument("--chunk", type=int, default=10, help="examples per job")
    parser.add_argument("--checkpoints", default="1,10,60", help="seconds; the last one is the timeout")
    parser.add_argument("--max-memory", type=float, default=8.0, help="GiB per query")
    parser.add_argument("--normality-factors", default="1,1.01,1.025,1.05", help="run.py --normality-factor values")
    parser.add_argument("--python", default="python")
    parser.add_argument("--results", default="build/counterfactuals/results")
    args = parser.parse_args()

    configs = args.configs.split(",")
    for c in configs:
        if c not in CONFIGS:
            parser.error(f"unknown config {c}; one of {', '.join(CONFIGS)}")
    datasets = args.datasets.split(",")
    for d in datasets:
        if d not in run.DATASETS:
            parser.error(f"unknown dataset {d}; one of {', '.join(run.DATASETS)}")

    lo, hi = map(int, args.examples.split(":"))
    memory = int(args.max_memory * (1 << 30))
    for factor in (float(f) for f in args.normality_factors.split(",")):
        outdir = f"{args.results}/normality-{factor:g}"
        for d in datasets:
            for a in range(lo, hi, args.chunk):
                b = min(hi, a + args.chunk)
                for c in configs:  # interleaved: the configs of a chunk run side by side
                    version, main, heuristic, eps, size, choice = CONFIGS[c]
                    out = f"{outdir}/{c}-{d}-{a}-{b}"
                    etc = f" --expansion-tree-choice {choice}" if choice else ""
                    print(
                        f"mkdir -p {outdir} && rm -f {out}.jsonl && VERITAS_PKG=build/versions/{version}/pkg"
                        f" {args.python} benchmarks/counterfactuals/run.py {d} --main-ensemble {main}"
                        f" --examples {a}:{b} --heuristic {heuristic} --focal-eps {eps:g} --max-focal-size {size}{etc}"
                        f" --normality-factor {factor:g} --max-memory {memory} --checkpoints {args.checkpoints}"
                        f" --out {out}.jsonl 2> {out}.log"
                    )


if __name__ == "__main__":
    main()
