"""The datasets of the robustness experiment of the Veritas paper.

Devos, Meert, Davis. Versatile Verification of Tree Ensembles. ICML 2021,
section 4.1 and supplement C (Table 1). The data, label definitions,
normalization and XGBoost seeds follow the code that produced the paper's
Table 1 (tests/experiments/datasets.py and robustness_experiment2.py at
commit 8382789); the data files come from prada (PRADA_DATA_DIR). higgs is
left out: the paper's UCI HIGGS (11M rows) is not in PRADA_DATA_DIR.

Each `Spec` gives the paper's model size (num_trees, depth), learning rate
(eta, the result of the paper's learning-rate search), the start of the
binary search (start_delta), and the number of examples. The examples are
the first correctly classified rows of the 2021 test split (see
prepare_models.py). For the multiclass datasets each example is checked
against the 9 other classes, so the paper's n = 900 is 100 examples.
"""

import dataclasses
import os

import numpy as np
import pandas as pd


@dataclasses.dataclass(frozen=True)
class Spec:
    name: str
    num_trees: int
    depth: int
    eta: float
    start_delta: float
    num_examples: int
    num_classes: int  # 2: binary
    seed: int  # XGBoost seed of the 2021 code
    xgb_params: dict = dataclasses.field(default_factory=dict)


SPECS = {
    s.name: s
    for s in [
        Spec("covtype", 80, 8, 1.0, 0.2, 500, 2, 235),
        Spec("f-mnist", 200, 8, 0.33, 20, 100, 10, 132955),
        Spec("ijcnn1", 60, 8, 0.25, 0.1, 500, 2, 235),
        Spec("mnist", 200, 8, 0.33, 40, 100, 10, 53589),
        Spec("webspam", 100, 8, 0.33, 0.05, 500, 2, 732),
        Spec("mnist2v6", 1000, 4, 0.25, 40, 500, 2, 235, {"subsample": 0.5, "colsample_bytree": 0.8}),
    ]
}


def _minmax(X):
    from sklearn.preprocessing import MinMaxScaler

    return pd.DataFrame(MinMaxScaler().fit_transform(X.values), columns=X.columns)


def _h5(name):
    import prada

    return os.path.join(prada.DATA_DIR, name)


def load(name):
    """Return (X, y) as in 2021: X a DataFrame, y integer labels (0/1 for
    binary datasets, the digit or class for the multiclass ones). Needs prada
    (imported here, so that run.py can use SPECS without it)."""
    import prada

    if name == "covtype":
        # OpenML 1596 (all 581 012 rows), class 2 vs rest, min-max normalized.
        # prada's Covtype is the 423 680-row tabular-benchmark subset (44159).
        # The 2021 code cached the download in tests/data/covtype.h5.
        cached = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "data", "covtype.h5")
        if os.path.exists(cached):
            X = pd.read_hdf(cached, key="X")
            y = pd.read_hdf(cached, key="y")
        else:
            from sklearn.datasets import fetch_openml

            X, y = fetch_openml(data_id=1596, return_X_y=True, as_frame=True, parser="liac-arff")
            X = X.astype(np.float32)
        return _minmax(X), (y.astype(int) == 2).astype(int).reset_index(drop=True)
    if name in ("mnist", "f-mnist"):  # OpenML 554 / 40996, pixels 0-255
        d = prada.Mnist(silent=True) if name == "mnist" else prada.FashionMnist(silent=True)
        d.load_dataset()
        return d.X.reset_index(drop=True), d.y.astype(int).reset_index(drop=True)
    if name == "mnist2v6":  # digit 2 is the positive class, pixels 0-255
        X, y = load("mnist")
        mask = (y == 2) | (y == 6)
        return X[mask].reset_index(drop=True), (y[mask] == 2).astype(int).reset_index(drop=True)
    if name == "ijcnn1":
        # 2021: the LIBSVM training part only (49 990 rows), normalized on it
        X = pd.read_hdf(_h5("ijcnn1.h5"), "Xtrain")
        X.columns = [f"a{i}" for i in range(X.shape[1])]
        y = pd.read_hdf(_h5("ijcnn1.h5"), "ytrain")
        return _minmax(X), (y > 0).astype(int).reset_index(drop=True)
    if name == "webspam":
        X = pd.read_hdf(_h5("webspam_wc_normalized_unigram.h5"), "X")
        X.columns = [f"a{i}" for i in range(X.shape[1])]
        y = pd.read_hdf(_h5("webspam_wc_normalized_unigram.h5"), "y")
        return _minmax(X), (y > 0).astype(int).reset_index(drop=True)
    raise ValueError(f"unknown dataset {name}")


def train_test_indices(num_examples, seed=82394188):
    """The 2021 split (util.train_test_indices): 90% train, 10% test. The
    learning-rate search used seed 12419."""
    rng = np.random.RandomState(seed)
    indices = rng.permutation(num_examples)
    m = int(num_examples * 0.9)
    return indices[:m], indices[m:]
