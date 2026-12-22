"""Write the run.py invocations of the optimization benchmark, one per line,
for GNU parallel (or benchmarks/experiment.sh, which runs them).

    python benchmarks/optimization/make_commands.py > commands.txt
    parallel --jobs <physical cores> --joblog joblog.txt --resume < commands.txt

Run the commands from the repository root. They need the versions, built
with benchmarks/build_version.sh (build/versions/<version>), and the models
in $PINAC_SCRATCH/models (benchmarks/models.py).

Each job is one (direction, configuration, model, chunk of examples) and
writes its own files:

    <results>/<direction>/<config>-<model>-<a>-<b>.jsonl
    <results>/<direction>/<config>-<model>-<a>-<b>.log

Read them with run.load_results or compare.py, one direction at a time. The
jobs of a chunk are interleaved, so the configurations of a direction,
model and chunk run under the same load.

A configuration is a version (a folder in build/versions), a heuristic
(basic: MAX/MIN_OUTPUT; incremental: MAX/MIN_INCREMENTAL_OUTPUT, v1 only),
focal_eps and max_focal_size; see CONFIGS: v0.3.1 and v1 basic and v1
incremental, each with best-first search (focal_eps 1) and focal search
(focal_eps 0.99, max_focal_size 32). The focal band is 1% of the best
bound, the tolerance of compare.py: the regression outputs are large
compared to their spread within a box (houses: a log price around 12), so
focal_eps 0.8, the default elsewhere, admits nearly every open state and
the bound barely comes down.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run  # noqa: E402

# name: (version, heuristic, focal_eps, max_focal_size)
CONFIGS = {
    "v031-best": ("v031", "basic", 1.0, 32),
    "v031-focal": ("v031", "basic", 0.99, 32),
    "v1-best": ("v1", "basic", 1.0, 32),
    "v1-focal": ("v1", "basic", 0.99, 32),
    "v1inc-best": ("v1", "incremental", 1.0, 32),
    "v1inc-focal": ("v1", "incremental", 0.99, 32),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", default=",".join(CONFIGS), help=f"of {', '.join(CONFIGS)}")
    parser.add_argument("--models", default=",".join(run.MODELS), help="model names, or datasets (all their models)")
    parser.add_argument("--directions", default="max,min")
    parser.add_argument("--examples", default=f"0:{run.NUM_EXAMPLES}", help="range a:b of example indices")
    parser.add_argument("--chunk", type=int, default=10, help="examples per job")
    parser.add_argument("--checkpoints", default="1,10,60", help="seconds; the last one is the timeout")
    parser.add_argument("--max-memory", type=float, default=8.0, help="GiB per query")
    parser.add_argument("--python", default="python")
    parser.add_argument("--results", default="build/optimization/results")
    args = parser.parse_args()

    configs = args.configs.split(",")
    for c in configs:
        if c not in CONFIGS:
            parser.error(f"unknown config {c}; one of {', '.join(CONFIGS)}")
    selected = []
    for m in args.models.split(","):
        names = [m] if m in run.MODELS else [n for n in run.MODELS if n.startswith(m + "-")]
        if not names:
            parser.error(f"unknown model or dataset {m}; models: {', '.join(run.MODELS)}")
        selected += names
    directions = args.directions.split(",")
    for d in directions:
        if d not in ("max", "min"):
            parser.error(f"unknown direction {d}; max or min")

    lo, hi = map(int, args.examples.split(":"))
    memory = int(args.max_memory * (1 << 30))
    for direction in directions:
        outdir = f"{args.results}/{direction}"
        for m in selected:
            for a in range(lo, hi, args.chunk):
                b = min(hi, a + args.chunk)
                for c in configs:  # interleaved: the configs of a chunk run side by side
                    version, heuristic, eps, size = CONFIGS[c]
                    out = f"{outdir}/{c}-{m}-{a}-{b}"
                    print(
                        f"mkdir -p {outdir} && rm -f {out}.jsonl && VERITAS_PKG=build/versions/{version}/pkg"
                        f" {args.python} benchmarks/optimization/run.py {m} --direction {direction}"
                        f" --heuristic {heuristic} --examples {a}:{b} --focal-eps {eps:g} --max-focal-size {size}"
                        f" --max-memory {memory} --checkpoints {args.checkpoints} --out {out}.jsonl 2> {out}.log"
                    )


if __name__ == "__main__":
    main()
