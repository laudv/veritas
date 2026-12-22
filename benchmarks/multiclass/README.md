# Multiclass robustness benchmark

Targeted robustness queries on multiclass tree ensembles, on the datasets
and model sizes of Devos, Cascioli, Davis. *Robustness Verification of
Multi-Class Tree Ensembles*. AAAI 2024, to compare Veritas versions and
search settings.

The query, per example x with label l and target class t ≠ l: is there an
example in the box |x′ − x|∞ < delta that the model predicts as t? The
answer is sat (an example, checked on the model), unsat (a proof that none
exists), oom or timeout. The query does not decompose into pairs of classes
(the paper's Theorem 1).

## Files

| File | Purpose |
|---|---|
| `run.py` | the queries of one model, method and configuration, for the Veritas in `VERITAS_PKG`; `load_results` reads its result files |
| `make_commands.py` | the `run.py` invocations for GNU parallel: configurations x models x chunks of examples |
| `compare.py` | per model and run: answers, the share answered within each checkpoint, time, and wrong answers |

Shared with the other benchmarks, in `benchmarks/`: `models.py` (the
models), `build_version.sh`, `experiment.sh` and `remote.sh`; see the
robustness benchmark's README.

## Methods and configurations

Each query is one Veritas search:

- **multi**: `MULTI_MAX_MAX_OUTPUT_DIFF` on the ensemble with class t
  swapped to 0: max f_t − max_{c≠t} f_c (v0.3.1 and v1);
- **derived**: max f_t with `MAX_INCREMENTAL_OUTPUT`, and the derived
  features f_t − f_c > 0 for every class c ≠ t (v1's `DerivedFeature`); a
  solution is predicted as t. No threshold on f_t, which has no meaningful
  zero.

| Configuration | Version | Method |
|---|---|---|
| `v031-multi-{best,focal}` | v0.3.1 | multi |
| `v1-multi-{best,focal}` | v1 | multi |
| `v1inc-derived-{best,focal}` | v1 | derived |

best: best-first search (focal_eps 1); focal: focal_eps 0.8,
max_focal_size 32. Each query runs until it is answered or 60 s pass. The
searches are deterministic in steps, so the time to the answer gives the
result for the budgets 1 s and 10 s as well.

## Models and examples

The 21 multiclass models of `benchmarks/models.py`: per dataset (img,
wine, bean, mnist, letter, pendigits, sensorless) the paper's sizes as

- **xgb**: XGBoost with one tree per class and round;
- **xgbmo**: XGBoost with `multi_strategy="multi_output_tree"`: one tree
  per round with a leaf value for every class;
- **rf**: a scikit-learn random forest.

The examples are the first 100 correctly classified test rows per model
(from prada at run time). delta is the paper's per dataset, on features
normalized to [0, 1].

Differences with the paper: one split (75% train, 25% test; the paper:
4-fold cross validation); img is prada's Img cut into 4 classes at the
quartiles of the pixel value; wine is prada's WineQuality (6 497 rows, 11
features, the quality 3-9 as 7 classes; the paper lists 32.5k rows and 12
features).

## Running

```sh
export PINAC_SCRATCH=<fast local disk>
python benchmarks/models.py                  # once: the models
benchmarks/build_version.sh v031 v0.3.1
benchmarks/build_version.sh v1 HEAD
benchmarks/experiment.sh multiclass main -- --examples 0:20
```

`--examples 0:20` runs the first 20 examples of every model; a later run
with `--examples 20:100` adds the rest. A smoke test:

```sh
benchmarks/experiment.sh multiclass smoke --jobs 2 -- \
    --models pendigits,img-xgb-10x6 --examples 0:3 --chunk 3 --checkpoints 1,5
```

Compare runs:

```sh
R=$PINAC_SCRATCH/multiclass/results
python benchmarks/multiclass/compare.py v031="$R/v031-multi-best-*.jsonl" \
    v1="$R/v1-multi-best-*.jsonl" derived="$R/v1inc-derived-best-*.jsonl"
```

Or in Python, one row per query:

```python
import sys

sys.path.insert(0, "benchmarks/multiclass")
import run

results = run.load_results("results/v1-multi-best-*.jsonl")
```
