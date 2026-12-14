"""Summarize the results of the multiclass benchmark.

    python benchmarks/multiclass/compare.py [--results DIR] [--query targeted]
        [--models GLOB] [--base CONFIG] [--table2 MULTI,ONEVSOTHER]

Reads every <results>/<query>/*.jsonl (written by make_commands.py's jobs)
and prints, per model, one row per configuration:

- n: queries; sat / unsat / inconcl / oom / timeout: answers within the last
  checkpoint (60 s by default);
- <=1s, <=10s, <=60s: the share of queries answered (sat, unsat or
  inconclusive) within that budget;
- t_med: the median time of the answered queries;
- vs base: time of --base over time of this configuration, summed over the
  queries both answered (> 1: faster than the base);
- wrong: queries whose answer contradicts another configuration's (sat vs
  unsat), or whose sat example is not predicted as asked ("verified");
- (untargeted) the answers of u-v031-minmax are known to be unreliable
  (v0.3.1's MULTI_MIN_MAX bound); they count as wrong when contradicted.

--table2 A,B prints the paper's Table 2 categories for configuration A
(multiclass) against B (one-versus-other), on the queries both answered.
"""

import argparse
import collections
import fnmatch
import glob
import json
import os

import numpy as np

ANSWERED = ("sat", "unsat", "inconclusive")


def config_of(path, model):
    name = os.path.basename(path)
    return name[: name.index("-" + model + "-")]


def load(results, query, models_glob):
    rows = collections.defaultdict(dict)  # (model, config) -> {(example, target): row}
    files = sorted(glob.glob(os.path.join(results, query, "*.jsonl")))
    if not files:
        raise FileNotFoundError(os.path.join(results, query, "*.jsonl"))
    for path in files:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if models_glob and not fnmatch.fnmatch(r["model"], models_glob):
                    continue
                rows[(r["model"], config_of(path, r["model"]))][(r["example"], r["target"])] = r
    return rows


def summarize(rows, base, checkpoints):
    by_model = collections.defaultdict(dict)
    for (model, config), rs in rows.items():
        by_model[model][config] = rs
    for model in sorted(by_model):
        configs = by_model[model]
        # the consensus answer per query: sat or unsat from any configuration
        consensus = collections.defaultdict(set)
        for config, rs in configs.items():
            for k, r in rs.items():
                if r["answer"] in ("sat", "unsat") and not config.endswith("minmax"):
                    consensus[k].add(r["answer"])
        conflicts = sum(len(v) > 1 for v in consensus.values())
        cps = "".join(f" {'<=' + format(c, 'g') + 's':>6}" for c in checkpoints)
        print(f"\n{model}" + (f"  ({conflicts} queries with conflicting answers)" if conflicts else ""))
        print(
            f"  {'config':<20} {'n':>5} {'sat':>5} {'unsat':>5} {'incon':>5} {'oom':>4} {'tout':>5}{cps} {'t_med':>8} {'vs base':>8} {'wrong':>5}"
        )
        b = configs.get(base, {})
        for config in sorted(configs):
            rs = configs[config]
            n = len(rs)
            count = collections.Counter(r["answer"] for r in rs.values())
            answered = [r for r in rs.values() if r["answer"] in ANSWERED]
            shares = "".join(f" {sum(r['time'] <= c for r in answered) / n:>6.2f}" for c in checkpoints)
            t_med = np.median([r["time"] for r in answered]) if answered else float("nan")
            both = [k for k, r in rs.items() if r["answer"] in ANSWERED and b.get(k, {}).get("answer") in ANSWERED]
            vs = (sum(b[k]["time"] for k in both) / sum(rs[k]["time"] for k in both)) if both else float("nan")
            wrong = 0
            for k, r in rs.items():
                if r.get("verified") is False:
                    wrong += 1
                elif r["answer"] in ("sat", "unsat") and consensus.get(k, set()) - {r["answer"]}:
                    wrong += 1
            print(
                f"  {config:<20} {n:>5} {count['sat']:>5} {count['unsat']:>5} {count['inconclusive']:>5}"
                f" {count['oom']:>4} {count['timeout']:>5}{shares} {t_med:>8.3f} {vs:>8.2f} {wrong:>5}"
            )


def table2(rows, a, b):
    print(f"\nTable 2: {a} (multiclass) vs {b} (one-versus-other), queries both answered")
    print(f"  {'model':<24} {'n':>5} {'agree sat':>9} {'incon sat':>9} {'agree uns':>9} {'incon uns':>9} {'other':>6}")
    models = sorted({m for m, _ in rows})
    for model in models:
        ra, rb = rows.get((model, a), {}), rows.get((model, b), {})
        c = collections.Counter()
        for k, x in ra.items():
            y = rb.get(k)
            if y is None or x["answer"] not in ("sat", "unsat") or y["answer"] not in ANSWERED:
                continue
            if y["answer"] == "inconclusive":
                c["incon " + x["answer"]] += 1
            elif x["answer"] == y["answer"]:
                c["agree " + x["answer"]] += 1
            else:
                c["other"] += 1
        n = sum(c.values())
        if n:
            f = [c[k] / n for k in ("agree sat", "incon sat", "agree unsat", "incon unsat")]
            print(f"  {model:<24} {n:>5} " + " ".join(f"{v:>9.2f}" for v in f) + f" {c['other']:>6}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="build/multiclass/results")
    parser.add_argument("--query", choices=["targeted", "untargeted"], default="targeted")
    parser.add_argument("--models", default=None, help="glob over model names, e.g. '*-gbdt-large'")
    parser.add_argument("--base", default=None, help="default: v031-multi-best (targeted), u-v031-1vo-best")
    parser.add_argument("--checkpoints", default="1,10,60")
    parser.add_argument("--table2", default=None, help="MULTI,ONEVSOTHER configurations, e.g. v1-multi-best,v1inc-1vo-best")
    args = parser.parse_args()
    base = args.base or ("v031-multi-best" if args.query == "targeted" else "u-v031-1vo-best")
    rows = load(args.results, args.query, args.models)
    summarize(rows, base, [float(c) for c in args.checkpoints.split(",")])
    if args.table2:
        table2(rows, *args.table2.split(","))


if __name__ == "__main__":
    main()
