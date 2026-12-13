"""Convert the paper's 2021 XGBoost models to XGBoost JSON (one-off).

The models of Table 1 for covtype, ijcnn1, mnist and webspam are kept in
tests/experiments/models/*.xgb (untracked): pickled xgboost 1.2.1 Boosters.
Their binary format cannot be read by xgboost >= 3, so this script must run
in an environment with xgboost 2.0.x:

    python -m venv /tmp/xgb20 && /tmp/xgb20/bin/pip install xgboost==2.0.3
    /tmp/xgb20/bin/python benchmarks/robustness/convert_2021_models.py

It writes build/robustness/xgb2021/<name>.json, which prepare_models.py
reads. The *.meta files hold the learning rate and test accuracy of each
model; prepare_models.py checks the accuracy against the reloaded data.
"""

import os
import pickle
import shutil

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "tests", "experiments", "models")
DST = os.path.join(ROOT, "build", "robustness", "xgb2021")

MODELS = {
    "covtype": "CovtypeNormalized-80-8",
    "ijcnn1": "Ijcnn1-60-8",
    "mnist": "Mnist-200-8",
    "webspam": "Webspam-100-8",
}

if __name__ == "__main__":
    os.makedirs(DST, exist_ok=True)
    for name, f in MODELS.items():
        with open(os.path.join(SRC, f + ".xgb"), "rb") as fh:
            booster = pickle.load(fh)
        booster.save_model(os.path.join(DST, name + ".json"))
        shutil.copy(os.path.join(SRC, f + ".meta"), os.path.join(DST, name + ".meta"))
        print(f"{name}: {booster.num_boosted_rounds()} rounds -> {DST}/{name}.json")
