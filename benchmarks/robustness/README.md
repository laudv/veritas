# Robustness experiment of the Veritas paper

The robustness experiment of Devos, Meert, Davis, *Versatile Verification of
Tree Ensembles*, ICML 2021 (section 4.1, Table 1), used to compare Veritas
versions and search settings.

For each example, a binary search over delta finds a lower bound on the
l-inf distance to the closest adversarial example. Each step is a Veritas
search that either finds an adversarial example within delta (sat) or proves
that none exists (unsat), so the experiment measures both kinds of query.
The output per example is the certified lower bound and the time; see
`run.py`.

## Files

| File | Purpose |
|---|---|
| `run.py` | the experiment for one dataset, for the Veritas in `VERITAS_PKG`; `load_results` and `load_searches` read its result files |
| `make_commands.py` | the `run.py` invocations for GNU parallel: budgets x configurations x datasets x chunks of examples |
| `compare.py` | per dataset and run: lower bounds, time, and sat/unsat/timeout/oom searches |

Shared with the other benchmarks, in `benchmarks/`: `models.py` (the
models), `build_version.sh` (a git revision of Veritas in
`build/versions/NAME`), `experiment.sh` (run the commands on the remote
machine) and `remote.sh` (copy the repository there and the results back).

## Running

```sh
export PINAC_SCRATCH=<fast local disk>
python benchmarks/models.py                  # once: the models, in $PINAC_SCRATCH/models
benchmarks/build_version.sh v031 v0.3.1
benchmarks/build_version.sh v1 HEAD
benchmarks/experiment.sh robustness main     # all budgets, configurations and datasets
```

`experiment.sh` writes the commands of `make_commands.py`, runs them with
GNU parallel (one job per physical core) and writes the results to
`$PINAC_SCRATCH/robustness/results/budget-<s>/<config>-<dataset>-<a>-<b>.jsonl`;
with `PINAC_STORE` set, it copies them there when the jobs end. Options
after `--` go to `make_commands.py`, e.g. a smoke test before a remote run:

```sh
benchmarks/experiment.sh robustness smoke --jobs 2 -- \
    --budgets 1 --examples 4 --chunk 2 --configs v031-best,v1inc-best --datasets ijcnn1,mnist
```

The examples are taken from prada at run time, so the jobs need prada and
`PRADA_DATA_DIR`.

Compare runs of one budget:

```sh
R=$PINAC_SCRATCH/robustness/results/budget-2
python benchmarks/robustness/compare.py v031="$R/v031-best-*.jsonl" v1inc="$R/v1inc-best-*.jsonl"
```

Or load the results in Python:

```python
import sys

sys.path.insert(0, "benchmarks/robustness")
import run

results = run.load_results("results/budget-2/*.jsonl")  # one row per (example, target)
searches = run.load_searches("results/budget-2/*.jsonl")  # one row per Veritas search
```

For timing, run at most one job per physical core, and compare
configurations from the same run of a commands file: its jobs are
interleaved, so the configurations of a dataset and chunk of examples run
under the same load.

## Settings

- **Models** (`benchmarks/models.py`): XGBoost with the paper's sizes and
  learning rates (supplement, Table 1), trained from scratch on prada's
  data and split (75% train, 25% test), every feature min-max normalized
  to [0, 1]. Not the paper's own models.
- **Examples**: the first correctly classified test rows: 500 for the
  binary datasets, 100 for mnist and fmnist, each checked against the 9
  other classes.
- **Binary search**: as the code of Table 1: the paper's start delta per
  dataset (for mnist divided by 255, the pixels being in [0, 1]), 10 steps,
  guard 1e-4, delta doubled when the start delta is robust, the time budget
  split evenly over the remaining steps.
- **Budgets**: 0.5, 2, 10 and 30 s per example and target (the paper: 2 s,
  6 s for f-mnist). A faster version finishes more searches within a budget
  and ends with a tighter lower bound.
- **Configurations**: v0.3.1 MAX_OUTPUT, v1 MAX_OUTPUT and v1
  MAX_INCREMENTAL_OUTPUT, each with best-first (focal_eps 1, the setting
  of Table 1) and focal search (focal_eps 0.8, max_focal_size 32). Focal search reaches
  solutions (sat) sooner; proving unsat expands every state with a bound
  >= 0 in either order, and focal search lowers the bound more slowly.
- **Memory**: 8 GiB per search (the paper: 1 GiB).
- **higgs** is left out: the paper's UCI HIGGS (11M rows) is not in prada.
