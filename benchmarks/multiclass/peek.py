"""Summarize the multiclass results per model kind and tier, on the queries
that every configuration answered without a tie.

    python benchmarks/multiclass/peek.py [--results DIR] [--query targeted]

compare.py prints one table per model; this prints one per <kind>-<tier>
(e.g. gbdt-large), over the queries of all datasets. A query is left out
when:

- a configuration has no row for it (e.g. its job crashed);
- a configuration answered it with a tie: a solution of output 0 (within
  1e-9), whose example argmax may predict as either class. Results of
  run.py before daecf83 can contain ties; run.py now requires a solution
  to be strictly better than 0, so its results have none.

Per configuration: the share of queries decided (sat or unsat) within
1, 10 and 60 s, and the share inconclusive, oom and timed out. "decided by
any config" is the share decided by at least one configuration (not
counting u-v031-minmax). Conflicts and wrong answers are counted as in
compare.py, on the queries kept.
"""

import argparse
import collections

import compare

DECIDED = ("sat", "unsat")


def is_tie(row):
    return any(s.get("status") == "sat" and abs(s["output"]) < 1e-9 for s in row["searches"])


def peek(rows, query):
    by_model = collections.defaultdict(dict)
    for (model, config), rs in rows.items():
        by_model[model][config] = rs
    configs = sorted({c for (_, c) in rows})
    groups = collections.defaultdict(lambda: collections.defaultdict(list))  # group -> config -> rows
    decided_any = collections.defaultdict(list)
    num_missing = num_ties = conflicts = 0
    wrong = collections.Counter()
    for model, cs in by_model.items():
        group = "-".join(model.split("-")[1:])
        keys = set.intersection(*[set(rs) for rs in cs.values()])
        num_missing += len(set.union(*[set(rs) for rs in cs.values()]) - keys)
        for k in keys:
            if any(is_tie(cs[c][k]) for c in cs):
                num_ties += 1
                continue
            dec = {cs[c][k]["answer"] for c in cs if cs[c][k]["answer"] in DECIDED and not c.endswith("minmax")}
            conflicts += len(dec) > 1
            for c in cs:
                r = cs[c][k]
                groups[group][c].append(r)
                if r.get("verified") is False or (r["answer"] in DECIDED and dec - {r["answer"]}):
                    wrong[c] += 1
            decided_any[group].append(bool(dec))
    print(
        f"{query}: left out {num_missing} queries missing in some configuration, {num_ties} with a tie;"
        f" {conflicts} conflicts; wrong: {dict(wrong) or 0}"
    )
    for group in sorted(groups):
        n = len(decided_any[group])
        print(f"\n{group}  n={n}  decided by any config: {sum(decided_any[group]) / n:.2f}")
        print(f"  {'config':<22}{'<=1s':>6}{'<=10s':>7}{'<=60s':>7}{'incon':>7}{'oom':>6}{'tout':>6}")
        for c in configs:
            rs = groups[group].get(c)
            if not rs:
                continue
            count = collections.Counter(r["answer"] for r in rs)
            shares = "".join(
                f"{sum(r['answer'] in DECIDED and r['time'] <= t for r in rs) / len(rs):>{w}.2f}"
                for t, w in ((1, 6), (10, 7), (60, 7))
            )
            rest = "".join(f"{count[a] / len(rs):>{w}.2f}" for a, w in (("inconclusive", 7), ("oom", 6), ("timeout", 6)))
            print(f"  {c:<22}{shares}{rest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="build/multiclass/results")
    parser.add_argument("--query", choices=["targeted", "untargeted"], default="targeted")
    parser.add_argument("--models", default=None, help="glob over model names, e.g. 'mnist-*'")
    args = parser.parse_args()
    peek(compare.load(args.results, args.query, args.models), args.query)


if __name__ == "__main__":
    main()
