"""Train the models of the multiclass benchmark and select the examples.

Run once with the current Veritas (the AddTree JSON it writes is read by
v0.3.1 and by v1):

    python benchmarks/multiclass/prepare_models.py [MODEL ...]

MODEL is <dataset>-<gbdt|gbdtmo|rf>-<paper|large> (default: all 42). For
each:
- the model: XGBoost (multi:softprob, hist; gbdtmo with multi_strategy
  multi_output_tree) or a scikit-learn random forest,
  trained on the 75% train split with the sizes of datasets.py;
- the examples: the first --num-examples test rows, in the order of a seeded
  permutation, that the model classifies correctly;
- the AddTree, converted with veritas.get_addtree and checked against the
  model (XGBoost margins, or the forest's probabilities times its number of
  trees, up to the converter's base score) on the examples.

Writes build/multiclass/models/<model>.json (AddTree JSON), <model>.npz (the
examples: X, y, their row in the dataset, and the AddTree outputs that run.py
uses as a check) and <model>.info.json.
"""

import argparse
import json
import os
import sys

import numpy as np
import veritas
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, os.path.dirname(__file__))
import datasets  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "build", "multiclass", "models")


def train(kind, params, X, y, num_classes):
    if kind in ("gbdt", "gbdtmo"):
        trees, depth, eta = params
        p = {
            "objective": "multi:softprob",
            "num_class": num_classes,
            "tree_method": "hist",
            "max_depth": depth,
            "learning_rate": eta,
            "seed": datasets.SEED,
            "nthread": os.cpu_count(),
        }
        if kind == "gbdtmo":
            p["multi_strategy"] = "multi_output_tree"
        return xgb.train(p, xgb.DMatrix(X, y), num_boost_round=trees)
    trees, depth = params
    rf = RandomForestClassifier(n_estimators=trees, max_depth=depth, random_state=datasets.SEED, n_jobs=-1)
    return rf.fit(X, y)


def raw_outputs(kind, model, X):
    """The model's output: margins, or summed probabilities. veritas'
    sklearn converter centers the leaf values (p - 0.5, base score -M/2),
    the same shift for every class."""
    if kind != "rf":
        return model.predict(xgb.DMatrix(X), output_margin=True)
    return model.predict_proba(X) * len(model.estimators_)


def prepare(name, num_examples, cache):
    dataset, kind, tier = datasets.parse_model(name)
    if dataset not in cache:
        cache.clear()
        cache[dataset] = datasets.load(dataset)
    X, y = cache[dataset]
    num_classes = int(y.max()) + 1
    Itrain, Itest = datasets.train_test_indices(len(X))
    params = datasets.model_params(dataset, kind, tier)
    model = train(kind, params, X[Itrain], y[Itrain], num_classes)

    out_test = raw_outputs(kind, model, X[Itest])
    pred = out_test.argmax(axis=1)
    acc = float(np.mean(pred == y[Itest]))
    order = np.random.RandomState(datasets.SEED + 1).permutation(len(Itest))
    keep = order[pred[order] == y[Itest][order]][:num_examples]
    if len(keep) < num_examples:
        raise RuntimeError(f"{name}: only {len(keep)} correctly classified test rows")
    Xe, ye, rows = X[Itest][keep].astype(np.float64), y[Itest][keep], Itest[keep]

    at = veritas.get_addtree(model, silent=True)
    if at.num_leaf_values() != num_classes:
        raise RuntimeError(f"{name}: AddTree has {at.num_leaf_values()} leaf values, not {num_classes}")
    outputs = np.asarray(at.eval(Xe)).reshape(len(Xe), num_classes)
    base = np.array([at.get_base_score(c) for c in range(num_classes)]) if kind == "rf" else 0.0
    err = float(np.abs(outputs - base - out_test[keep]).max())
    if err > 1e-4:
        raise RuntimeError(f"{name}: AddTree differs from the model by {err}")
    if np.any(outputs.argmax(axis=1) != ye):
        raise RuntimeError(f"{name}: AddTree misclassifies a selected example")

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        f.write(at.to_json())
    np.savez_compressed(os.path.join(OUT, name + ".npz"), X=Xe, y=ye, rows=rows, outputs=outputs)
    info = {
        "model": name,
        "params": params,
        "num_rows": len(X),
        "num_features": X.shape[1],
        "num_classes": num_classes,
        "delta": datasets.SPECS[dataset].delta,
        "num_trees": len(at),
        "num_leaves": int(sum(t.num_leaves() for t in at)),
        "test_accuracy": acc,
        "max_abs_diff_model": err,
        "trained_with": "scikit-learn" if kind == "rf" else f"xgboost {xgb.__version__}",
    }
    with open(os.path.join(OUT, name + ".info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*", default=datasets.all_models())
    parser.add_argument("--num-examples", type=int, default=100)
    args = parser.parse_args()
    cache = {}
    for name in args.models:
        prepare(name, args.num_examples, cache)
