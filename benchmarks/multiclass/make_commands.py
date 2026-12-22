"""Write the run.py invocations of the multiclass benchmark, one per line,
for GNU parallel (or benchmarks/experiment.sh, which runs them).

    python benchmarks/multiclass/make_commands.py > commands.txt
    parallel --jobs <physical cores> --joblog joblog.txt --resume < commands.txt

Run the commands from the repository root. They need the versions, built
with benchmarks/build_version.sh (build/versions/<version>), and the models
in $PINAC_SCRATCH/models (benchmarks/models.py).

Each job is one (configuration, model, chunk of examples) and writes its own
files:

    <results>/<config>-<model>-<a>-<b>.jsonl
    <results>/<config>-<model>-<a>-<b>.log

Read them with run.load_results or compare.py. The jobs of a chunk are
interleaved, so the configurations of a model and chunk run under the same
load. --examples a:b selects the examples, so that a first run on a few
examples can be extended later (e.g. --examples 0:20, then --examples
20:100) without redoing the jobs already done.

A configuration is a version (a folder in build/versions), a method, a
heuristic (derived only), focal_eps and max_focal_size; see CONFIGS: multi
in v0.3.1 and v1, derived in v1 with MAX_INCREMENTAL_OUTPUT, each with
best-first search (focal_eps 1) and focal search (focal_eps 0.8,
max_focal_size 32).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run  # noqa: E402

# name: (version, method, heuristic, focal_eps, max_focal_size)
CONFIGS = {
    "v031-multi-best": ("v031", "multi", None, 1.0, 32),
    "v031-multi-focal": ("v031", "multi", None, 0.8, 32),
    "v1-multi-best": ("v1", "multi", None, 1.0, 32),
    "v1-multi-focal": ("v1", "multi", None, 0.8, 32),
    "v1inc-derived-best": ("v1", "derived", "MAX_INCREMENTAL_OUTPUT", 1.0, 32),
    "v1inc-derived-focal": ("v1", "derived", "MAX_INCREMENTAL_OUTPUT", 0.8, 32),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", default=",".join(CONFIGS), help=f"of {', '.join(CONFIGS)}")
    parser.add_argument("--models", default=",".join(run.MODELS), help="model names, or datasets (all their models)")
    parser.add_argument("--examples", default=f"0:{run.NUM_EXAMPLES}", help="range a:b of example indices")
    parser.add_argument("--chunk", type=int, default=10, help="examples per job")
    parser.add_argument("--checkpoints", default="1,10,60", help="seconds; the last one is the timeout")
    parser.add_argument("--max-memory", type=float, default=8.0, help="GiB per query")
    parser.add_argument("--python", default="python")
    parser.add_argument("--results", default="build/multiclass/results")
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

    lo, hi = map(int, args.examples.split(":"))
    memory = int(args.max_memory * (1 << 30))
    for m in selected:
        for a in range(lo, hi, args.chunk):
            b = min(hi, a + args.chunk)
            for c in configs:  # interleaved: the configs of a chunk run side by side
                version, method, heuristic, eps, size = CONFIGS[c]
                out = f"{args.results}/{c}-{m}-{a}-{b}"
                h = f" --heuristic {heuristic}" if heuristic else ""
                print(
                    f"mkdir -p {args.results} && rm -f {out}.jsonl && VERITAS_PKG=build/versions/{version}/pkg"
                    f" {args.python} benchmarks/multiclass/run.py {m} --method {method}{h} --examples {a}:{b}"
                    f" --focal-eps {eps:g} --max-focal-size {size} --max-memory {memory}"
                    f" --checkpoints {args.checkpoints} --out {out}.jsonl 2> {out}.log"
                )


if __name__ == "__main__":
    main()
