"""The tree ensembles of the benchmarks: train them once, load them in each run.

    python benchmarks/models.py                # all models
    python benchmarks/models.py NAME [NAME ...]
    python benchmarks/models.py --list         # the model names

Trains each model from scratch and writes it to $PINAC_SCRATCH/models/:
NAME.json (the AddTree) and NAME.info.json (its settings, test accuracy,
library versions and the check below). A model whose files exist is skipped
(--force retrains it), so an interrupted run picks up where it stopped.

The models are trained one after another: XGBoost and scikit-learn each use
--threads cores (default: all). Do not run this script under GNU parallel.

The data comes from prada (PRADA_DATA_DIR). Every dataset is min-max
normalized to [0, 1] over all rows and rounded to float32 (the values XGBoost
and scikit-learn compare with their thresholds). The split is prada's own:
its seeded permutation, the first quarter as the test set. A benchmark gets
the same test set from `test_set`, without stored copies of the data.

After training, the AddTree is checked against the learner's own output on
the test set: XGBoost's margins, the random forest's summed probabilities, or
the isolation forest's score.

Models:
- robustness: the binary and multiclass XGBoost models of the robustness
  experiment (Devos, Meert, Davis. Versatile Verification of Tree Ensembles.
  ICML 2021, Table 1);
- multiclass: per dataset an XGBoost model with a tree per class per round
  (xgb), one with a leaf value per class (xgbmo, multi_output_tree), and a
  random forest (rf), of the sizes of Devos, Cascioli, Davis. Robustness
  Verification of Multi-Class Tree Ensembles. AAAI 2024, Table 1;
- isolation forests on the datasets of the counterfactual queries;
- regression: random forests and XGBoost regressors of two sizes on two
  regression datasets (the optimization benchmark).

A name is <dataset>-<learner>-<trees>x<depth> (rounds for XGBoost; for an
isolation forest the number of trees only).
"""

import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np

SEED = 5113
TEST_FRACTION = 0.25


@dataclasses.dataclass(frozen=True)
class Data:
    prada: str  # prada.get_dataset's name, e.g. "Mnist[2v6]"
    labels: str  # binary, multiclass, quartiles (of a regression target), or regression


DATASETS = {
    "covtype": Data("Covtype", "binary"),
    "ijcnn1": Data("Ijcnn1", "binary"),
    "webspam": Data("Webspam", "binary"),
    "mnist2v6": Data("Mnist[2v6]", "binary"),
    "mnist": Data("Mnist", "multiclass"),
    "fmnist": Data("FashionMnist", "multiclass"),
    "img": Data("Img", "quartiles"),
    "wine": Data("WineQuality", "multiclass"),  # the quality 3-9 as 7 classes
    "bean": Data("DryBean", "multiclass"),
    "letter": Data("LetterRecognition", "multiclass"),
    "pendigits": Data("PenDigits", "multiclass"),
    "sensorless": Data("SensorlessDriveDiagnosis", "multiclass"),
    "cpuact": Data("CpuAct", "regression"),
    "houses": Data("Houses", "regression"),  # California housing, the log median house value
}


@dataclasses.dataclass(frozen=True)
class Model:
    dataset: str
    learner: str  # xgb, xgbmo, rf or iforest
    trees: int
    depth: int = 0  # 0 for an isolation forest
    eta: float = 0.0  # XGBoost's learning rate
    xgb_params: tuple = ()  # further XGBoost parameters, as (key, value) pairs

    @property
    def name(self):
        size = f"{self.trees}" if self.learner == "iforest" else f"{self.trees}x{self.depth}"
        return f"{self.dataset}-{self.learner}-{size}"


ROBUSTNESS = [
    Model("covtype", "xgb", 80, 8, 1.0),
    Model("ijcnn1", "xgb", 60, 8, 0.25),
    Model("webspam", "xgb", 100, 8, 0.33),
    Model("mnist2v6", "xgb", 1000, 4, 0.25, (("subsample", 0.5), ("colsample_bytree", 0.8))),
    Model("mnist", "xgb", 200, 8, 0.33),
    Model("fmnist", "xgb", 200, 8, 0.33),
]

# AAAI 2024 Table 1: (rounds, depth, learning rate) and (trees, depth)
_MULTICLASS = {
    "img": ((10, 6, 0.5), (10, 5)),
    "wine": ((20, 14, 0.2), (40, 15)),
    "bean": ((20, 4, 0.5), (20, 10)),
    "mnist": ((20, 6, 0.8), (20, 14)),
    "letter": ((20, 5, 0.8), (30, 14)),
    "pendigits": ((10, 5, 0.8), (25, 12)),
    "sensorless": ((5, 5, 0.8), (10, 6)),
}
MULTICLASS = [
    m
    for d, ((rounds, depth, eta), (trees, rf_depth)) in _MULTICLASS.items()
    for m in (
        Model(d, "xgb", rounds, depth, eta),
        Model(d, "xgbmo", rounds, depth, eta),
        Model(d, "rf", trees, rf_depth),
    )
]

IFORESTS = [Model(d, "iforest", 100) for d in ("covtype", "ijcnn1", "webspam")]

REGRESSION = [
    m
    for d in ("cpuact", "houses")
    for m in (
        Model(d, "rf", 100, 8),
        Model(d, "rf", 500, 8),
        Model(d, "xgb", 200, 6, 0.1),
        Model(d, "xgb", 1000, 6, 0.1),
    )
]

MODELS = {m.name: m for m in ROBUSTNESS + MULTICLASS + IFORESTS + REGRESSION}


def models_dir():
    scratch = os.environ.get("PINAC_SCRATCH")
    if not scratch:
        raise RuntimeError("PINAC_SCRATCH is not set (the models are in $PINAC_SCRATCH/models)")
    return os.path.join(scratch, "models")


def load_dataset(dataset):
    """Return (X, y, perm): X a float32 array normalized to [0, 1] over all
    rows, y integer labels 0..C-1 (the target as float64 for a regression
    dataset), perm prada's seeded permutation of the rows. Needs prada."""
    import prada

    data = DATASETS[dataset]
    d = prada.get_dataset(data.prada, silent=True)
    d.load_dataset()
    X = np.asarray(d.X, dtype=np.float64)
    lo, hi = X.min(axis=0), X.max(axis=0)
    X = ((X - lo) / np.where(hi > lo, hi - lo, 1.0)).astype(np.float32)
    y = np.asarray(d.y)
    if data.labels == "regression":
        return X, y.astype(np.float64), np.asarray(d.perm)
    if data.labels == "quartiles":
        y = np.digitize(y, np.quantile(y, [0.25, 0.5, 0.75]))
    _, y = np.unique(y, return_inverse=True)
    return X, y.astype(np.int64), np.asarray(d.perm)


def split(perm):
    """prada's split: the first TEST_FRACTION of its permutation is the test
    set (Dataset.split with a fraction). Returns (train rows, test rows)."""
    m = int(np.round(TEST_FRACTION * len(perm)))
    return perm[m:], perm[:m]


def test_set(name):
    """The test set of model NAME: (X, y, rows), rows the row numbers in the
    dataset."""
    X, y, perm = load_dataset(MODELS[name].dataset)
    _, test = split(perm)
    return X[test], y[test], test


def load(name, veritas=None):
    """The AddTree of model NAME, read with the given veritas module (default:
    the imported one)."""
    if veritas is None:
        import veritas
    path = os.path.join(models_dir(), name + ".json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path}: prepare it with python benchmarks/models.py {name}")
    with open(path) as f:
        return veritas.AddTree.from_json(f.read())


def _train(model, X, y, num_classes, threads):
    """Train the learner (num_classes None: a regressor); return it and its
    output on X, in the AddTree's units, as a function."""
    if model.learner in ("xgb", "xgbmo"):
        import xgboost as xgb

        params = {
            "tree_method": "hist",
            "seed": SEED,
            "max_depth": model.depth,
            "learning_rate": model.eta,
            "nthread": threads,
            **dict(model.xgb_params),
        }
        if num_classes is None:
            params["objective"] = "reg:squarederror"
        elif num_classes == 2:
            params["objective"] = "binary:logistic"
        else:
            params |= {"objective": "multi:softprob", "num_class": num_classes}
        if model.learner == "xgbmo":
            params["multi_strategy"] = "multi_output_tree"
        booster = xgb.train(params, xgb.DMatrix(X, y), num_boost_round=model.trees)
        return booster, lambda Z: booster.predict(xgb.DMatrix(Z), output_margin=True)
    if model.learner == "rf" and num_classes is None:
        from sklearn.ensemble import RandomForestRegressor

        rf = RandomForestRegressor(n_estimators=model.trees, max_depth=model.depth, random_state=SEED, n_jobs=threads)
        rf.fit(X, y)
        # REGR_MEAN: the AddTree's output (eval, what a search maximizes) is
        # the sum of the trees, the forest's prediction their mean
        return rf, lambda Z: rf.predict(Z) * len(rf.estimators_)
    if model.learner == "rf":
        from sklearn.ensemble import RandomForestClassifier

        rf = RandomForestClassifier(n_estimators=model.trees, max_depth=model.depth, random_state=SEED, n_jobs=threads)
        rf.fit(X, y)
        # veritas' converter centers the leaf values (p - 0.5, base score
        # -M/2); a binary forest has the probability of class 1 only
        classes = slice(1, 2) if num_classes == 2 else slice(None)
        return rf, lambda Z: (rf.predict_proba(Z)[:, classes] - 0.5) * len(rf.estimators_)
    if model.learner == "iforest":
        from sklearn.ensemble import IsolationForest

        iforest = IsolationForest(n_estimators=model.trees, random_state=SEED, n_jobs=threads).fit(X)
        import veritas

        norm = veritas.isolation_forest_path_length_norm(iforest)
        # the AddTree gives the mean path length: score = -2^(-length / norm)
        return iforest, lambda Z: -np.log2(-iforest.score_samples(Z)) * norm
    raise ValueError(f"unknown learner {model.learner}")


def _library_versions(learner):
    import veritas

    versions = {"veritas": veritas.__version__, "numpy": np.__version__}
    if learner.startswith("xgb"):
        import xgboost

        versions["xgboost"] = xgboost.__version__
    else:
        import sklearn

        versions["scikit-learn"] = sklearn.__version__
    return versions


def prepare(name, threads, force=False):
    import veritas

    model = MODELS[name]
    out = models_dir()
    path, info_path = os.path.join(out, name + ".json"), os.path.join(out, name + ".info.json")
    if not force and os.path.exists(path) and os.path.exists(info_path):
        print(f"{name}: exists, skipped", flush=True)
        return

    X, y, perm = load_dataset(model.dataset)
    train, test = split(perm)
    regression = DATASETS[model.dataset].labels == "regression"
    num_classes = None if regression else int(y.max()) + 1
    start = time.time()
    learner, output = _train(model, X[train], y[train], num_classes, threads)
    train_time = time.time() - start

    at = veritas.get_addtree(learner, silent=True)
    Xtest = X[test].astype(np.float64)
    expected = np.asarray(output(Xtest), dtype=np.float64).reshape(len(test), -1)
    outputs = np.asarray(at.eval(Xtest)).reshape(expected.shape)
    err = float(np.abs(outputs - expected).max())
    # XGBoost computes in float32: its rounding grows with the output
    scale = max(1.0, float(np.abs(expected).max()))
    tolerance = (1e-9 if model.learner == "iforest" else 1e-4) * scale
    if err > tolerance:
        raise RuntimeError(f"{name}: AddTree differs from the learner by {err}")

    info = {
        "model": name,
        "settings": dataclasses.asdict(model),
        "prada": DATASETS[model.dataset].prada,
        "seed": SEED,
        "num_rows": len(X),
        "num_features": X.shape[1],
        "num_train": len(train),
        "num_test": len(test),
        "num_trees": len(at),
        "num_leaves": int(sum(t.num_leaves() for t in at)),
        "max_abs_diff_learner": err,
        "train_time": train_time,
        "threads": threads,
        "versions": _library_versions(model.learner),
    }
    if model.learner == "iforest":
        info["path_length_norm"] = veritas.isolation_forest_path_length_norm(learner)
    elif regression:
        prediction = expected[:, 0] / (model.trees if model.learner == "rf" else 1)
        residual = prediction - y[test]
        info["test_rmse"] = float(np.sqrt(np.mean(residual**2)))
        info["test_r2"] = float(1.0 - np.mean(residual**2) / np.var(y[test]))
    else:
        info["num_classes"] = num_classes
        pred = expected.argmax(axis=1) if num_classes > 2 else (expected[:, 0] > 0)
        info["test_accuracy"] = float(np.mean(pred == y[test]))

    # write next to the target and rename: a killed job leaves no model behind
    os.makedirs(out, exist_ok=True)
    for target, text in ((path, at.to_json()), (info_path, json.dumps(info, indent=2))):
        with open(target + ".tmp", "w") as f:
            f.write(text)
        os.replace(target + ".tmp", target)
    print(json.dumps(info), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*", help="model names (default: all, see --list)")
    parser.add_argument("--list", action="store_true", help="print the model names, one per line")
    parser.add_argument("--force", action="store_true", help="retrain models whose files exist")
    parser.add_argument("--threads", type=int, default=os.cpu_count(), help="cores per model (default: all)")
    args = parser.parse_args()
    if args.list:
        print("\n".join(MODELS))
        return
    unknown = [n for n in args.models if n not in MODELS]
    if unknown:
        sys.exit(f"unknown models: {' '.join(unknown)} (see --list)")
    for name in args.models or MODELS:
        prepare(name, args.threads, args.force)


if __name__ == "__main__":
    main()
