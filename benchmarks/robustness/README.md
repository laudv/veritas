# Robustness experiment of the Veritas paper

Reproduces the robustness experiment of Devos, Meert, Davis, *Versatile
Verification of Tree Ensembles*, ICML 2021 (section 4.1, Table 1,
supplement C), to compare Veritas versions: v0.3.1 against the current
code. The MILP and MERGE baselines are not included.

The task: for each example, a lower bound on the l-inf distance to the
closest adversarial example, found by a binary search over delta in which
each step is a Veritas search (see `run.py`). The output per example is the
certified lower bound and the time.

## Files

| File | Purpose |
|---|---|
| `datasets.py` | the datasets and the paper's settings (supplement Table 1) |
| `convert_2021_models.py` | one-off: the paper's 2021 XGBoost models to JSON (needs xgboost 2.0.x) |
| `prepare_models.py` | models and examples as AddTree JSON, shared by all versions |
| `build_version.sh` | builds a git revision of Veritas into `build/versions/NAME` |
| `run.py` | the experiment for one dataset, for the Veritas in `VERITAS_PKG` |
| `make_commands.py` | the `run.py` invocations of the experiment or the query benchmark, for GNU parallel |
| `compare.py` | Table 1 style comparison of runs |
| `full.py` | summary of a full run per dataset: lower bounds, examples found and gaps over all budgets and configurations |
| `remote.sh` | rsync the repository to a remote machine (`--push`) and the results back (`--pull`) |
| `experiment.sh` | on the remote machine: generate and run the commands with results in `$PINAC_SCRATCH`, then copy them to `$PINAC_STORE` |

Everything is written below `build/` (not tracked).

## Running

Preparation, on a machine with prada and its data (PRADA_DATA_DIR):

```sh
# the paper's models (once; needs an environment with xgboost 2.0.x)
/tmp/xgb20/bin/python benchmarks/robustness/convert_2021_models.py
# models and examples -> build/robustness/models (current Veritas, xgboost 3)
python benchmarks/robustness/prepare_models.py
```

The experiment, on any machine with a checkout of the repository, a Python
with numpy and pandas, and a copy of `build/robustness/models`:

```sh
benchmarks/robustness/build_version.sh v031 v0.3.1
benchmarks/robustness/build_version.sh v1 HEAD
python benchmarks/robustness/make_commands.py > commands.txt
parallel --jobs 16 --joblog joblog.txt --resume < commands.txt
```

Each command writes its own result file,
`build/robustness/results/budget-<s>/<config>-<dataset>-<a>-<b>.jsonl` (and a
`.log`). The default commands file has 2640 jobs: 4 budgets x 6
configurations x 6 datasets x chunks of 20 examples. Copy
`build/robustness/results` back and compare per budget:

```sh
python benchmarks/robustness/compare.py \
    v031='build/robustness/results/budget-2/v031-focal-*' \
    v1='build/robustness/results/budget-2/v1-focal-*' \
    v1inc='build/robustness/results/budget-2/v1inc-focal-*'
```

`make_commands.py --help` lists the options: budgets, configurations,
datasets, examples per job, memory limit, a pilot with the first N
examples.

For timing, run at most one job per physical core: jobs side by side share
memory bandwidth and clock speed. Compare configurations from the same run
of a commands file; its jobs are interleaved, so the configurations of a
dataset and chunk of examples run under the same load.

## Remote machine

`remote.sh` reads the remote location from `PINAC` (`[user@]host:path`)
and stops if it is not set. The remote path is a clone of the GitHub
repository; `--push` copies the working tree over it, without `.git` and `lib/`:

```sh
ssh host git clone --recurse-submodules https://github.com/laudv/veritas.git path/to/veritas
export PINAC=user@host:path/to/veritas
benchmarks/robustness/remote.sh --push          # sources, scripts, models
ssh host                                        # then, in path/to/veritas:
    git fetch
    benchmarks/robustness/build_version.sh v031 v0.3.1
    benchmarks/robustness/build_version.sh v1 <commit>
    export PINAC_SCRATCH=<fast local disk> PINAC_STORE=<network drive>
    benchmarks/robustness/experiment.sh robustness main
benchmarks/robustness/remote.sh --pull          # results, job logs
```

`experiment.sh BENCHMARK NAME` (BENCHMARK is robustness or multiclass)
writes `commands-NAME.txt`, runs it with GNU parallel (one job per physical
core, `--jobs` to change), and has the jobs write their results to fast
storage, `$PINAC_SCRATCH/BENCHMARK/results` (`--results results/focal` for
another folder). When the jobs end, also if some failed, it copies
`$PINAC_SCRATCH/BENCHMARK/` (commands file, `joblog-NAME.txt`, results) to
`$PINAC_STORE/BENCHMARK/` on the network drive, without deleting anything.
If `PINAC_STORE` is not set, it says so and skips the copy: the results
stay in `$PINAC_SCRATCH`. It stops before running anything if
`PINAC_SCRATCH` is unset or a folder is not writable. Options after `--` go to `make_commands.py`; `--dry-run`
writes the commands file and stops. Running the same NAME again resumes
from its joblog. The focal sweep:

```sh
benchmarks/robustness/experiment.sh robustness focal --results results/focal \
    -- --configs focal-sweep --budgets 0.5,2,10 --datasets mnist,f-mnist,mnist2v6,webspam
```

`remote.sh --pull` fetches from `$PINAC_STORE` on the remote host, which is
laid out like `build/`; set `PINAC_STORE` locally to the same path.

`--dry-run` lists what would be copied. `build_version.sh` exports a commit
from the remote clone's history, so the commit to benchmark must be pushed
to GitHub and fetched there (`--push` warns when the local HEAD is on no
remote branch). The copied working tree does not affect the builds; the
benchmark scripts run from it as they are.

## Budgets and configurations

Each version runs the binary search independently, with a time budget per
example and target: 0.5, 2, 10 and 30 s (the paper used 2 s, and 6 s for
f-mnist). A faster version finishes more searches within a budget and ends
with a tighter lower bound; the budget at which one version reaches the
bound of another is a speedup measured in results.

Configurations: v0.3.1 basic (MAX_OUTPUT), v1 basic, v1 incremental
(MAX_INCREMENTAL_OUTPUT), each with focal search (focal_eps 0.8, the main
setting) and with best-first search (focal_eps 1, the setting of Table 1).
Every Veritas search drops states with a bound below 0 and stops at its
first solution: an adversarial example, whose distance lowers the upper
limit of the binary search. Focal search reaches such solutions sooner;
proving that no adversarial example exists within delta expands every
state with a bound >= 0, in either order. Memory: 8 GiB per search by
default (`--max-memory`; the paper used 1 GiB).

## Query benchmark

Every search of a binary search is logged with its delta (exact in JSON),
outcome, time, steps and memory. The query benchmark times every
configuration on the same searches, taken from the log of a reference run,
without a binary search:

```sh
python benchmarks/robustness/make_commands.py --queries-ref v031-best \
    --queries-budget 2 > queries.txt
parallel --jobs 16 --joblog queries-joblog.txt --resume < queries.txt
python benchmarks/robustness/compare.py \
    v031='build/robustness/results/queries-v031-best-2/v031-best-*' \
    v1inc='build/robustness/results/queries-v031-best-2/v1inc-best-*'
```

Per (example, target) it runs the decisive searches of the reference: the
largest delta proven robust and the smallest delta at which an adversarial
example was found (`--which all`: every logged delta), each with
`--query-timeout` seconds (default 60). compare.py reports the speedup over
the searches that finished in every configuration.

## Fidelity to the paper

The settings come from the paper, its supplement, and the code that produced
Table 1 (`tests/experiments/` at commit 8382789: `robustness_experiment2.py`,
`datasets.py`, `util.py`, `src/python/veritas/robustness.py`, `optimizer.py`,
and the notebook `robustness-all.ipynb`).

Same as the paper:

- **Models for covtype, ijcnn1, mnist, webspam**: the paper's own models
  (`tests/experiments/models/*.xgb`, untracked). With the data loaded by
  `datasets.py`, each reproduces its recorded test accuracy exactly
  (94.9365%, 98.9198%, 98.2571%, 99.3286%), which also checks the data, its
  normalization and the 2021 train/test split.
- **Binary search**: start delta per dataset, 10 steps, guard 1e-4, delta
  doubled when the start delta is robust, the time budget per example split
  evenly over the remaining steps, adversarial examples from Veritas'
  solutions lower the upper limit.
- **Best-first configurations**: Table 1 shows the 2021 `astar` mode
  (best-first, stop at the first solution; the ARA* runs were made but not
  used in the table). The paper's 1 GiB memory and 2 s budget are options
  (`--max-memory 1`, `--budgets 2`).

Different from the paper:

- **Examples**: the first correctly classified rows of the 2021 test split
  (n = 500; 100 examples x 9 target classes for mnist and f-mnist), rounded
  to float32. The 2021 code used the first rows of the whole dataset, mostly
  training rows, including misclassified ones.
- **Models for f-mnist and mnist2v6** are retrained with the 2021 recipe
  (hist, the 2021 seed, the paper's size and learning rate, the 2021 split)
  with xgboost 3.4 instead of 1.2.1: test accuracy 91.3% (paper 91.1%) and
  99.57% (paper 99.6%).
- **higgs** is left out: the paper's UCI HIGGS (11M rows) is not in
  PRADA_DATA_DIR.
- **Focal search**: the 2021 approximate mode was ARA* (an inflated
  heuristic); the versions compared here use focal search.
- **Hardware**: times are only comparable between runs on the same machine.

## Notes

- The 2021 pickles are converted to JSON by xgboost 2.0.3, which stamps
  the JSON with version 2.0.3 but keeps the old `size_leaf_vector = "0"`
  for scalar leaves. `veritas.get_addtree` reads leaf values from
  `split_conditions` for models of version < 2 or with
  `size_leaf_vector == 1`; for this mix it reads the unscaled
  `base_weights` (leaf values off by 1/eta). `prepare_models.py` sets
  `"0"` to `"1"` before converting, and checks every model against
  XGBoost's margins.
- The examples are rounded to float32: XGBoost compares float32 feature
  values with float32 thresholds, so a float64 value just below a threshold
  can go the other way in Veritas (seen on webspam).
