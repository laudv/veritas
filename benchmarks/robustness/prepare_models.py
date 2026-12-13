"""Prepare the models and examples of the robustness experiment.

Run once with the current Veritas (the AddTree JSON it writes is read by
v0.3.1 and by v1):

    python benchmarks/robustness/prepare_models.py [DATASET ...]

For each dataset (default: all):
- the model: the paper's own model when build/robustness/xgb2021/<name>.json
  exists (see convert_2021_models.py), otherwise an XGBoost model trained
  with the 2021 recipe (hist, the 2021 seed, the paper's size and learning
  rate, 90% of the data with the 2021 split), kept in
  build/robustness/xgb_trained/<name>.json for later runs;
- the test accuracy on the 2021 split, checked against the 2021 metadata for
  the paper's models;
- the examples: the first `num_examples` rows of the 2021 test split (in
  split order) that the model classifies correctly, rounded to float32 (the
  values XGBoost compares with its float32 thresholds);
- the AddTree, converted with veritas.get_addtree and checked against
  XGBoost's margins on the examples.

Writes build/robustness/models/<name>.json (AddTree JSON) and <name>.npz
(the examples: X, y, their row in the dataset, and the AddTree outputs that
run.py uses as a check).
"""

import argparse
import json
import os
import sys

import numpy as np
import veritas
import xgboost as xgb

sys.path.insert(0, os.path.dirname(__file__))
import datasets  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
XGB2021 = os.path.join(ROOT, "build", "robustness", "xgb2021")
XGB_TRAINED = os.path.join(ROOT, "build", "robustness", "xgb_trained")
OUT = os.path.join(ROOT, "build", "robustness", "models")


def load_2021_model(name):
    path = os.path.join(XGB2021, name + ".json")
    if not os.path.exists(path):
        return None, None
    with open(path) as f:
        model = json.load(f)
    # Models from XGBoost < 2 store size_leaf_vector "0" for scalar leaves;
    # veritas' converter reads the unscaled base_weights unless it is "1".
    for tree in model["learner"]["gradient_booster"]["model"]["trees"]:
        if tree["tree_param"]["size_leaf_vector"] == "0":
            tree["tree_param"]["size_leaf_vector"] = "1"
    booster = xgb.Booster()
    booster.load_model(bytearray(json.dumps(model).encode()))
    with open(os.path.join(XGB2021, name + ".meta")) as f:
        meta = json.load(f)
    return booster, meta


def train(spec, X, y, Itrain):
    params = {
        "tree_method": "hist",
        "seed": spec.seed,
        "max_depth": spec.depth,
        "learning_rate": spec.eta,
        "nthread": os.cpu_count(),
        **spec.xgb_params,
    }
    if spec.num_classes == 2:
        params |= {"objective": "binary:logistic", "eval_metric": "error"}
    else:
        params |= {"objective": "multi:softmax", "num_class": spec.num_classes, "eval_metric": "merror"}
    dtrain = xgb.DMatrix(X.iloc[Itrain], y.iloc[Itrain])
    return xgb.train(params, dtrain, num_boost_round=spec.num_trees)


def accuracy(booster, X, y):
    p = booster.predict(xgb.DMatrix(X, feature_names=booster.feature_names), output_margin=True)
    pred = p.argmax(axis=1) if p.ndim == 2 else (p > 0)
    return float(np.mean(pred == y))


def prepare(name):
    spec = datasets.SPECS[name]
    X, y = datasets.load(name)
    Itrain, Itest = datasets.train_test_indices(len(X), seed=12419)

    booster, meta = load_2021_model(name)
    trained = os.path.join(XGB_TRAINED, name + ".json")
    if booster is not None:
        source = "paper (2021)"
    elif os.path.exists(trained):
        source = f"trained, loaded from {trained}"
        booster = xgb.Booster()
        booster.load_model(trained)
    else:
        source = f"trained with xgboost {xgb.__version__}"
        booster = train(spec, X, y, Itrain)
        os.makedirs(XGB_TRAINED, exist_ok=True)
        booster.save_model(trained)
    acc = accuracy(booster, X.iloc[Itest].values, y.iloc[Itest].values)
    if meta is not None and not np.isclose(acc, meta["metric"]):
        raise RuntimeError(f"{name}: accuracy {acc} differs from the 2021 model's {meta['metric']}: different data?")

    at = veritas.get_addtree(booster, silent=True)
    Xtest = X.iloc[Itest].values.astype(np.float32).astype(np.float64)
    ytest = y.iloc[Itest].values
    margins = booster.predict(xgb.DMatrix(Xtest, feature_names=booster.feature_names), output_margin=True)
    pred = margins.argmax(axis=1) if margins.ndim == 2 else (margins > 0)
    keep = np.flatnonzero(pred == ytest)[: spec.num_examples]
    if len(keep) < spec.num_examples:
        raise RuntimeError(f"{name}: only {len(keep)} correctly classified test rows")
    Xe, ye, rows = Xtest[keep], ytest[keep], Itest[keep]
    outputs = np.asarray(at.eval(Xe)).reshape(margins[keep].shape)
    err = float(np.abs(outputs - margins[keep]).max())
    if err > 1e-4:
        raise RuntimeError(f"{name}: AddTree differs from XGBoost by {err}")

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        f.write(at.to_json())
    np.savez_compressed(os.path.join(OUT, name + ".npz"), X=Xe, y=ye, rows=rows, outputs=outputs)
    info = {
        "dataset": name,
        "source": source,
        "num_rows": len(X),
        "num_features": X.shape[1],
        "num_trees": len(at),
        "test_accuracy": acc,
        "examples_skipped": int(keep[-1] + 1 - len(keep)),
        "max_abs_diff_xgboost": err,
    }
    with open(os.path.join(OUT, name + ".info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="*", default=list(datasets.SPECS))
    for name in parser.parse_args().datasets:
        prepare(name)
