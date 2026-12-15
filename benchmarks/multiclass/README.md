# Multiclass robustness benchmark

Measures multiclass verification in Veritas v0.3.1 and v1, on the
datasets of Devos, Cascioli, Davis. *Robustness Verification of
Multi-Class Tree Ensembles*. AAAI 2024 (`paper/devos24multiclass.pdf`).
It is not an exact reproduction of that paper; see datasets.py for the
differences.

## Files

| File | Purpose |
|---|---|
| `datasets.py` | the 7 datasets, delta, and the model sizes of both tiers |
| `prepare_models.py` | trains the 42 models, selects the examples, writes `build/multiclass/models` |
| `run.py` | runs the queries of one model, method and configuration |
| `make_commands.py` | writes the `run.py` commands for GNU parallel |
| `compare.py` | summarizes the results per model |
| `peek.py` | summarizes the results per model kind and tier, on the queries every configuration answered without a tie |

The versions are built with `benchmarks/robustness/build_version.sh`, and
`benchmarks/robustness/remote.sh` copies the models to a remote machine and
fetches both benchmarks' results.

## Models

7 datasets (img, wine, bean, mnist, letter, pendigits, sensorless) × three
kinds × two tiers. The kinds:

- **gbdt**: XGBoost with its default `one_output_per_tree`: one tree per
  class and round, whose leaves have a value for that class only;
- **gbdtmo**: XGBoost with `multi_strategy="multi_output_tree"`: one tree
  per round, whose leaves have a value for every class (as a random
  forest's);
- **rf**: scikit-learn random forests.

The tiers:

- **paper**: the sizes of the paper's Table 1, chosen there so that no
  query times out (gbdtmo: the paper's GBDT rounds, depth and learning
  rate);
- **large**: XGBoost's defaults (100 rounds, depth 6, learning rate 0.3)
  and random forests of 100 trees of depth 10. This tier is not
  larger in every case: the paper's wine GBDT (depth 14) and its mnist and
  wine forests (depth 14 and 15) have more leaves.

The examples are 100 correctly classified test rows per model. The
perturbation is the l-inf box of the paper's delta around the example, on
features normalized to [0, 1].

## Queries and configurations

**Targeted** (one query per example and target class t ≠ label): is there
an example in the box that the model predicts as t? This query does not
decompose into pairs of classes (the paper's Theorem 1).

| Configuration | Method |
|---|---|
| `v031-multi-{focal,best}` | MULTI_MAX_MAX_OUTPUT_DIFF in v0.3.1 |
| `v1-multi-{focal,best}` | MULTI_MAX_MAX_OUTPUT_DIFF in v1 |
| `v1inc-1vo-{focal,best}` | one-versus-other: C−1 searches max f_t − f_c with MAX_INCREMENTAL_OUTPUT; unsat, sat, or inconclusive |
| `v1inc-derived-{focal,best}` | one search max f_t − f_c1 with MAX_INCREMENTAL_OUTPUT, and the derived features f_t − f_c > 0 for the other classes (v1's DerivedFeature); exact |

**Untargeted** (one query per example): is there an example in the box
that the model does not predict as its label? This query decomposes
exactly: some class c beats the label somewhere in the box.

| Configuration | Method |
|---|---|
| `u-v031-minmax` | MULTI_MIN_MAX_OUTPUT_DIFF in v0.3.1, whose bound is wrong (fixed in c43dc1a, removed in v1); included to count its wrong answers |
| `u-{v031,v1}-1vo-{focal,best}` | C−1 searches max f_c − f_label with MAX_OUTPUT |
| `u-v1inc-1vo-{focal,best}` | the same with MAX_INCREMENTAL_OUTPUT |

focal: focal_eps 0.8; best: focal_eps 1 (best-first). Each query runs
until it is answered or 60 s pass. The queries are deterministic in steps,
so the time to the answer gives the result for the budgets 1 s and 10 s as
well. See run.py for the details.

## Running

Locally, once (needs prada and the data, xgboost, scikit-learn):

```sh
python benchmarks/multiclass/prepare_models.py
benchmarks/robustness/remote.sh --push
```

On the remote machine, with the versions built as for the robustness
benchmark:

```sh
python benchmarks/multiclass/make_commands.py --examples 0:20 > build/multiclass/commands.txt
parallel --jobs <physical cores> --joblog build/multiclass/joblog.txt --resume \
    < build/multiclass/commands.txt
```

`--examples 0:20` runs the first 20 examples of every model; a later
commands file with `--examples 20:100` adds the rest. Then, locally:

```sh
benchmarks/robustness/remote.sh --pull
python benchmarks/multiclass/compare.py --query targeted --table2 v1-multi-best,v1inc-1vo-best
python benchmarks/multiclass/compare.py --query untargeted
```
