"""Write the run.py invocations of the multiclass benchmark, one per line,
for GNU parallel (or any job runner).

    python benchmarks/multiclass/make_commands.py > build/multiclass/commands.txt
    parallel --jobs <physical cores> --joblog build/multiclass/joblog.txt \\
        --resume < build/multiclass/commands.txt

Run the commands from the repository root. They need the versions built by
benchmarks/robustness/build_version.sh (build/versions/v031, v1), the models
in build/multiclass/models (prepare_models.py), and a Python with numpy.

Each job is one (configuration, model, chunk of examples) and writes its own
file:

    build/multiclass/results/<query>/<config>-<model>-<a>-<b>.jsonl (.log)

compare.py reads them with globs. The jobs of a chunk are interleaved, so
the configurations of a model and chunk run under the same load.

--examples a:b selects the examples, so that a first run on a few examples
can be extended later (e.g. --examples 0:20, then --examples 20:100) without
redoing the jobs already done.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import datasets  # noqa: E402

# name: (query, version, method, heuristic, focal_eps)
CONFIGS = {
    "v031-multi-focal": ("targeted", "v031", "multi", None, 0.8),
    "v031-multi-best": ("targeted", "v031", "multi", None, 1.0),
    "v1-multi-focal": ("targeted", "v1", "multi", None, 0.8),
    "v1-multi-best": ("targeted", "v1", "multi", None, 1.0),
    "v1inc-1vo-focal": ("targeted", "v1", "contrast", "MAX_INCREMENTAL_OUTPUT", 0.8),
    "v1inc-1vo-best": ("targeted", "v1", "contrast", "MAX_INCREMENTAL_OUTPUT", 1.0),
    "v1inc-derived-focal": ("targeted", "v1", "derived", "MAX_INCREMENTAL_OUTPUT", 0.8),
    "v1inc-derived-best": ("targeted", "v1", "derived", "MAX_INCREMENTAL_OUTPUT", 1.0),
    "u-v031-minmax": ("untargeted", "v031", "minmax", None, 0.8),
    "u-v031-1vo-focal": ("untargeted", "v031", "contrast", "MAX_OUTPUT", 0.8),
    "u-v031-1vo-best": ("untargeted", "v031", "contrast", "MAX_OUTPUT", 1.0),
    "u-v1-1vo-focal": ("untargeted", "v1", "contrast", "MAX_OUTPUT", 0.8),
    "u-v1-1vo-best": ("untargeted", "v1", "contrast", "MAX_OUTPUT", 1.0),
    "u-v1inc-1vo-focal": ("untargeted", "v1", "contrast", "MAX_INCREMENTAL_OUTPUT", 0.8),
    "u-v1inc-1vo-best": ("untargeted", "v1", "contrast", "MAX_INCREMENTAL_OUTPUT", 1.0),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", default=",".join(CONFIGS))
    parser.add_argument("--datasets", default=",".join(datasets.SPECS))
    parser.add_argument("--kinds", default=",".join(datasets.KINDS))
    parser.add_argument("--tiers", default=",".join(datasets.TIERS))
    parser.add_argument("--examples", default="0:100", help="range a:b of example indices")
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
    models = datasets.all_models(args.datasets.split(","), args.kinds.split(","), args.tiers.split(","))
    lo, hi = map(int, args.examples.split(":"))
    memory = int(args.max_memory * (1 << 30))
    for m in models:
        for a in range(lo, hi, args.chunk):
            b = min(hi, a + args.chunk)
            for c in configs:
                query, version, method, heuristic, eps = CONFIGS[c]
                outdir = f"{args.results}/{query}"
                out = f"{outdir}/{c}-{m}-{a}-{b}"
                h = f" --heuristic {heuristic}" if heuristic else ""
                print(
                    f"mkdir -p {outdir} && rm -f {out}.jsonl && VERITAS_PKG=build/versions/{version}/pkg"
                    f" {args.python} benchmarks/multiclass/run.py {m} --query {query} --method {method}{h}"
                    f" --examples {a}:{b} --focal-eps {eps:g} --max-memory {memory}"
                    f" --checkpoints {args.checkpoints} --out {out}.jsonl 2> {out}.log"
                )


if __name__ == "__main__":
    main()
