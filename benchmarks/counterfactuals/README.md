# Counterfactual benchmark

Counterfactual queries with a derived feature: for an example x, is there an
x′ within |x′ − x|∞ < delta that the classifier predicts as the other class
and that an isolation forest finds at least as normal as x (a mean path
length L(x′) ≥ L(x))? The answer is sat (a counterfactual, checked on both
models), unsat (a proof that none exists), oom or timeout.

The query uses two ensembles in one Veritas search (v1's
`DerivedFeature`); `run.py --main-ensemble` says which one is the
objective:

- **classifier**: max f(x′) > 0 (f the classifier, oriented so that a
  positive output is the other class), with L(x′) ≥ L(x) as the derived
  feature;
- **iforest**: max L(x′) ≥ L(x), with f(x′) > 0 as the derived feature.
  With best-first search, the first solution is the most normal
  counterfactual.

Both encodings answer the same query; `compare.py` flags conflicting
answers. Unlike the contrasts of the multiclass benchmark, the isolation
forest's trees split on the inputs at thresholds of their own.

## Files

| File | Purpose |
|---|---|
| `run.py` | the queries of one dataset, for the Veritas in `VERITAS_PKG`; `load_results` reads its result files |
| `make_commands.py` | the `run.py` invocations for GNU parallel: configurations x datasets x chunks of examples |
| `compare.py` | per dataset and run: answers, the share answered within each checkpoint, time, and wrong answers |

Shared with the other benchmarks, in `benchmarks/`: `models.py` (the
models), `common.py`, `build_version.sh`, `experiment.sh` and `remote.sh`;
see the robustness benchmark's README.

## Models, examples and delta

Per dataset (covtype, ijcnn1, webspam): the robustness benchmark's XGBoost
model and an isolation forest of 100 trees, both from `benchmarks/models.py`.
The examples are the first 100 correctly classified test rows (from prada
at run time). delta is fixed per dataset (covtype 0.03, ijcnn1 0.04,
webspam 0.0024), chosen in a pilot of 30 examples for a mix of sat and
unsat queries and a tail of hard sat queries (up to about 100k steps on
webspam); covtype's queries are easy at every delta tried.

The isolation forest's constraint rarely decides a query. In the pilot,
almost every unsat query had no adversarial example within delta at all. A
stricter threshold, the median path length of the training data, only
added queries that the root's bound already decides, without a step. With
the classifier as the objective, the constraint mostly makes the search for
a solution longer. `--normality-factor` (default 1) requires x′ to be more
normal than x: its minimum mean path length becomes the factor times L(x).
Small factors such as 1.05 turn more queries unsat.

`make_commands.py` sweeps the factor (`--normality-factors`, default 1,
1.01, 1.025, 1.05), with the results of each factor in its own folder,
`normality-<factor>/`. In a pilot of 30 examples per dataset (best-first,
10 s), the queries go from mostly sat to mostly unsat at a different factor
per dataset:

| dataset | 1 | 1.01 | 1.025 | 1.05 |
|---|---|---|---|---|
| covtype | 27 / 3 | 27 / 3 | 20 / 10 | 4 / 26 |
| ijcnn1 | 21 / 9 | 21 / 9 | 19 / 11 | 12 / 17 |
| webspam | 20 / 10 | 16 / 14 | 7 / 21 | 0 / 30 |

(sat / unsat; the remaining queries timed out). The two encodings mirror
each other: the classifier encoding proves unsat in a few steps (median
0-8) and needs more steps for sat near the transition (webspam 1.025: a
median of 3.7k, 2 timeouts); the isolation forest encoding finds
counterfactuals in a few hundred steps at every factor, but its unsat
proofs take up to 545k steps (ijcnn1 1.05) or time out. Near the
transition, a few unsat queries per dataset need a real search (more than
10 steps) in both encodings: these are decided by the isolation forest.

## Running

```sh
export PINAC_SCRATCH=<fast local disk>
python benchmarks/models.py                  # once: the models
benchmarks/build_version.sh v1 HEAD
benchmarks/experiment.sh counterfactuals main
```

A smoke test, and a comparison:

```sh
benchmarks/experiment.sh counterfactuals smoke --jobs 2 -- --examples 0:4 --chunk 4 --checkpoints 1,5
R=$PINAC_SCRATCH/counterfactuals/results/normality-1.025
python benchmarks/counterfactuals/compare.py clf="$R/v1inc-clf-best-*.jsonl" iforest="$R/v1inc-if-best-*.jsonl"
```

Or in Python, one row per query:

```python
import sys

sys.path.insert(0, "benchmarks/counterfactuals")
import run

results = run.load_results("results/normality-1.025/v1inc-clf-best-*.jsonl")
```
