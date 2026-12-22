# Copyright 2026 DTAI Research Group - KU Leuven.
# License: Apache License 2.0
# Author: Laurens Devos, Alexander Schoeters
#
# This requires `xgboost` to be installed.

import json

import numpy as np

from . import (
    AddTree,
    AddTreeConverter,
    AddTreeType,
    FloatT,
    InapplicableAddTreeConverter,
)


class XGBAddTreeConverter(AddTreeConverter):
    def convert(self, model, silent, handle_missing=False):
        try:
            from xgboost import XGBModel
            from xgboost.core import Booster as XGBBooster
        except ModuleNotFoundError:
            raise InapplicableAddTreeConverter("xgb not installed")

        if isinstance(model, XGBModel):
            model = model.get_booster()

        if not isinstance(model, XGBBooster):
            raise InapplicableAddTreeConverter("not an xgb model")

        # param_dump = json.loads(model.save_config())["learner"]
        booster_json = get_booster_json(model)
        trees = booster_json["learner"]["gradient_booster"]["model"]["trees"]
        feature_names = booster_json["learner"]["feature_names"]
        if len(feature_names) == 0:
            feature_names = None
        objective = booster_json["learner"]["objective"]["name"]
        base_score_raw = booster_json["learner"]["learner_model_param"]["base_score"]
        try:
            base_score = float(base_score_raw)
        except ValueError:
            # newer XGBoost versions encode a per-output base_score as a
            # JSON-array-in-a-string, e.g. "[4.89E-1]" or "[-1.6e-2,1.5e-2]"
            base_score = np.array(json.loads(base_score_raw), dtype=np.float32)
        num_class = int(booster_json["learner"]["learner_model_param"]["num_class"])
        num_target = int(booster_json["learner"]["learner_model_param"]["num_target"])
        grad_boost_name = booster_json["learner"]["gradient_booster"]["name"]
        tree_info = booster_json["learner"]["gradient_booster"]["model"]["tree_info"]

        # print("OBJECTIVE", objective)
        # print("FEATURES", feature_names)
        # print("BASE_SCORE", base_score)
        # print("NUM_CLASS", num_class)
        # print("TREE_INFO", tree_info)

        # cpy = __import__('copy').deepcopy(booster_json)
        # cpy["learner"]["gradient_booster"]["model"]["trees"] = "The TREES"
        # __import__('pprint').pprint(cpy)

        if grad_boost_name != "gbtree":
            raise RuntimeError(f"Tree type {grad_boost_name} not supported")

        at_type = AddTreeType.REGR
        if "multi" in objective or "logistic" in objective:
            at_type = AddTreeType.CLF_SOFTMAX

        size_leaf_vector = int(trees[0]["tree_param"]["size_leaf_vector"])
        num_leaf_values = max(size_leaf_vector, num_class, num_target, 1)
        at = AddTree(num_leaf_values, at_type)

        # base_score is a scalar or a per-output array depending on the model
        # and XGBoost version; always use one value per leaf value from here on
        base_score = np.broadcast_to(np.asarray(base_score, dtype=np.float64), (num_leaf_values,))

        version = booster_json["version"][0]
        num_features = model.num_features()
        for tree_json, clazz in zip(trees, tree_info):
            convert_xgb_json_tree(
                at,
                tree_json,
                clazz,
                version,
                handle_missing=handle_missing,
                num_features=num_features,
            )

        single_rel_tol = 1e-5
        rel_tol = single_rel_tol * len(at)
        base_score_manual, base_score_diff_std = try_determine_base_score(model, at, feature_names)
        err = np.abs(base_score_manual - base_score)
        nonzero = ~np.isclose(base_score, 0.0)
        rel_err = np.divide(err, np.abs(base_score), out=np.full(num_leaf_values, np.nan), where=nonzero)

        if not silent:
            print()
            print("| XGBOOST's base_score")
            print(
                "|   base_score diff std     ",
                base_score_diff_std,
                "(!) NOT OK" if np.any(base_score_diff_std > 1e-5) else "OK",
            )
            print("|   base_score reported     ", base_score)
            print("|   versus manually detected", base_score_manual)
            print("|   abs err                 ", err)
            print("|   rel err                 ", rel_err, "(NaN where base_score is 0)" if not np.all(nonzero) else "")
        if not np.all(np.isclose(base_score_manual, base_score, rtol=rel_tol)):
            if not silent:
                msg = "(!) base_score NOT THE SAME"
            base_score = base_score_manual
        elif not silent:
            msg = "base_score OK"
        if not silent:
            print(f"|   {msg} with relative tolerance {rel_tol:g}")
            print()

        for k in range(num_leaf_values):
            at.set_base_score(k, base_score[k])

        return at

    def predict(self, model, X):
        from xgboost import DMatrix, XGBModel
        from xgboost.core import Booster as XGBBooster

        if isinstance(model, XGBModel):
            model = model.get_booster()
        if not isinstance(model, XGBBooster):
            raise InapplicableAddTreeConverter("not an xgb model")

        pred = model.predict(DMatrix(X), output_margin=True)
        return pred


def get_booster_json(booster):
    buf = booster.save_raw(raw_format="json")
    # XGBoost dumps floats as float32, so we also need to parse them as
    # float32s, even though Veritas uses float64
    # e.g.
    #   - the real float32 is 0.123452
    #   - the JSON (a string) contains 0.12345
    #   - the closest float32 is 0.123452
    #   - the closest float64 might be 0.123450001 (!! lower than 0.123452)
    booster_json = json.loads(buf, parse_float=np.float32)

    return booster_json


def convert_xgb_json_tree(at, tree_json, clazz, version, handle_missing=False, num_features=None):
    t = at.add_tree()
    slv = int(tree_json["tree_param"]["size_leaf_vector"])
    nlv = at.num_leaf_values()

    if len(tree_json["categories"]) > 0:
        raise RuntimeError("xgb categories not supported")
    if any(map(lambda v: v != 0, tree_json["split_type"])):
        raise RuntimeError("split_type not supported")

    lefts = tree_json["left_children"]
    rights = tree_json["right_children"]
    thresholds = tree_json["split_conditions"]
    feat_ids = tree_json["split_indices"]
    leafvals = tree_json["base_weights"]
    default_lefts = tree_json.get("default_left", [])

    # Scalar leaves: use split_conditions, which holds the leaf values scaled
    # by the learning rate. With tree_method="exact", base_weights holds the
    # unscaled weight (issue #17). Versions <2 also store leaf values there.
    # https://github.com/dmlc/xgboost/blob/4de866211d5bba706f6b94d1ba4a102fe885c1b9/demo/json-model/json_parser.py#L132
    # Vector leaves (size_leaf_vector > 1, multi_output_tree, hist only):
    # split_conditions has one entry per node, so it cannot hold the vectors.
    # Newer versions store them, scaled, in leaf_weights, one row per leaf; a
    # leaf's right_children entry is its row. XGBoost 3.5 no longer scales the
    # leaf entries of base_weights. Older versions have only base_weights,
    # scaled, one row per node.
    if version < 2 or slv == 1:
        leafvals = thresholds
    leaf_weights = tree_json.get("leaf_weights") if slv > 1 else None

    def set_leaf_vector(i, j):
        if leaf_weights is not None:
            row, values = rights[i], leaf_weights
        else:
            row, values = i, leafvals
        for k in range(nlv):
            t.set_leaf_value(j, k, values[row * nlv + k])

    if handle_missing:
        if num_features is None:
            raise ValueError("num_features is required when handle_missing=True")

        def build_subtree(i, j):
            left, right = lefts[i], rights[i]
            if left != -1 and right != -1:
                feat_id = feat_ids[i]
                thresh = thresholds[i]
                def_left = default_lefts[i]  # 1 if missing goes left, 0 if right

                missing_feat = feat_id + num_features
                t.split(j, missing_feat, 0.5)

                not_missing_node = t.left(j)
                t.split(not_missing_node, feat_id, thresh)

                build_subtree(left, t.left(not_missing_node))
                build_subtree(right, t.right(not_missing_node))

                missing_node = t.right(j)
                if def_left:
                    build_subtree(left, missing_node)
                else:
                    build_subtree(right, missing_node)
            else:
                if slv == 1:
                    t.set_leaf_value(j, clazz, leafvals[i])
                else:
                    set_leaf_vector(i, j)

        build_subtree(0, t.root())
    else:
        stack = [(0, t.root())]
        while len(stack) > 0:
            i, j = stack.pop()
            left, right = lefts[i], rights[i]

            # internal
            if left != -1 and right != -1:
                t.split(j, feat_ids[i], thresholds[i])
                stack.append((right, t.right(j)))
                stack.append((left, t.left(j)))
            elif slv == 1:
                t.set_leaf_value(j, clazz, leafvals[i])
            else:
                set_leaf_vector(i, j)


def try_determine_base_score(booster, at, feature_names, seed=472934901, n=1000):
    import xgboost as xgb

    num_features = booster.num_features()

    rng = np.random.default_rng(seed)
    x = rng.random((n, num_features), dtype=FloatT)

    # use the split values to generate a random dataset
    for k, vs in at.get_splits().items():
        if k < num_features:
            vmin, vmax = min(vs), max(vs)
            vdiff = vmax - vmin
            vmin -= 0.05 * vdiff
            vmax += 0.05 * vdiff
            x[:, k] = x[:, k] * (vmax - vmin) + vmin

    dmat = xgb.DMatrix(x, feature_names=feature_names)
    pred0 = booster.predict(dmat, output_margin=True)

    x_eval = x
    max_feat_id = at.get_maximum_feat_id()
    if x.shape[1] < max_feat_id + 1:
        x_eval = np.hstack([x, np.zeros((n, max_feat_id + 1 - x.shape[1]), dtype=FloatT)])
    pred1 = at.eval(x_eval)

    # XGBoost drops the output dimension for single-output models; keep one
    # column per leaf value so the base_score estimate is always a vector
    pred0 = pred0.reshape(pred1.shape)

    diff = (pred0 - pred1).astype(FloatT)

    # All the errors should be the same, otherwise it is not a mistake in the
    # base_score, but one in the structure of the trees! That is why we also report
    # the np.std.

    return np.mean(diff, axis=0), np.std(diff, axis=0)
