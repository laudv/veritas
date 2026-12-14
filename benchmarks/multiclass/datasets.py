"""The datasets and models of the multiclass benchmark.

The datasets, the maximum perturbation delta and the "paper" model sizes are
those of Table 1 of Devos, Cascioli, Davis. Robustness Verification of
Multi-Class Tree Ensembles. AAAI 2024. The "large" tier uses XGBoost's
defaults (100 rounds, depth 6, learning rate 0.3) and, for the random
forests, 100 trees of depth 10 (scikit-learn's default depth is unbounded).

Three kinds of models: gbdt (XGBoost's default one_output_per_tree: C trees
per round, one per class), gbdtmo (XGBoost's multi_strategy
multi_output_tree: one tree per round with a leaf value for every class,
the paper's GBDT rounds, depth and learning rate) and rf (scikit-learn).

Differences with the paper:
- one split, 75% train and 25% test (the paper: 4-fold cross validation);
- img: prada's Img (a 100x100 image, 2 features) cut into 4 classes at the
  quartiles of the pixel value (as prada's to_multiclass); the paper's
  appendix with its definition is not in paper/;
- wine: prada's WineQuality, 6 497 rows and 11 features, the quality 3-9 as
  7 classes (the paper lists 32.5k rows and 12 features);
- every dataset is min-max normalized to [0, 1] over all rows, and rounded to
  float32 (the values XGBoost and scikit-learn compare with their
  thresholds), so that delta is a fraction of each feature's range.
"""

import dataclasses

import numpy as np


@dataclasses.dataclass(frozen=True)
class Spec:
    name: str
    prada: str  # prada class
    delta: float
    gbdt: tuple  # paper: (trees per class, depth, learning rate)
    rf: tuple  # paper: (trees, depth)


SPECS = {
    s.name: s
    for s in [
        Spec("img", "Img", 0.10, (10, 6, 0.5), (10, 5)),
        Spec("wine", "WineQuality", 0.02, (20, 14, 0.2), (40, 15)),
        Spec("bean", "DryBean", 0.05, (20, 4, 0.5), (20, 10)),
        Spec("mnist", "Mnist", 0.04, (10, 6, 0.8), (20, 14)),
        Spec("letter", "LetterRecognition", 0.05, (20, 5, 0.8), (30, 14)),
        Spec("pendigits", "PenDigits", 0.12, (10, 5, 0.8), (25, 12)),
        Spec("sensorless", "SensorlessDriveDiagnosis", 0.08, (5, 5, 0.8), (10, 6)),
    ]
}
KINDS = ("gbdt", "gbdtmo", "rf")
TIERS = ("paper", "large")
LARGE = {"gbdt": (100, 6, 0.3), "gbdtmo": (100, 6, 0.3), "rf": (100, 10)}
SEED = 5113


def model_name(dataset, kind, tier):
    return f"{dataset}-{kind}-{tier}"


def all_models(datasets=None, kinds=KINDS, tiers=TIERS):
    return [model_name(d, k, t) for d in (datasets or SPECS) for k in kinds for t in tiers]


def parse_model(name):
    dataset, kind, tier = name.rsplit("-", 2)
    if dataset not in SPECS or kind not in KINDS or tier not in TIERS:
        raise ValueError(f"unknown model {name}")
    return dataset, kind, tier


def model_params(dataset, kind, tier):
    spec = SPECS[dataset]
    if tier == "large":
        return LARGE[kind]
    return spec.rf if kind == "rf" else spec.gbdt


def load(name):
    """Return (X, y): X a float32 array normalized to [0, 1], y the classes
    0..C-1. Needs prada."""
    import prada

    spec = SPECS[name]
    d = getattr(prada, spec.prada)(silent=True)
    d.load_dataset()
    X = np.asarray(d.X, dtype=np.float64)
    yraw = np.asarray(d.y)
    if name == "img":  # prada's Regression.to_multiclass, without its class
        yraw = np.digitize(yraw, np.quantile(yraw, [0.25, 0.5, 0.75]))
    lo, hi = X.min(axis=0), X.max(axis=0)
    X = ((X - lo) / np.where(hi > lo, hi - lo, 1.0)).astype(np.float32)
    _, y = np.unique(yraw, return_inverse=True)
    return X, y.astype(np.int64)


def train_test_indices(num_examples, seed=SEED):
    """75% train, 25% test (one fold of the paper's 4-fold CV)."""
    indices = np.random.RandomState(seed).permutation(num_examples)
    m = int(num_examples * 0.75)
    return indices[:m], indices[m:]
