# \file sklearn.py
#
# This requires `scikit-learn` to be installed.
#
# Copyright 2026 DTAI Research Group - KU Leuven.
# License: Apache License 2.0
# Author: Laurens Devos, Alexander Schoeters

import numpy as np

from . import AddTree, AddTreeConverter, AddTreeType, InapplicableAddTreeConverter


class SklRfAddTreeConverter(AddTreeConverter):
    def convert(self, ensemble, silent, handle_missing=False):
        try:
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        except ModuleNotFoundError:
            raise InapplicableAddTreeConverter("no sklearn")

        num_leaf_values = 1

        # TODO add sklearn boosted trees, extra trees, isolation forest, ...

        if isinstance(ensemble, RandomForestRegressor):
            at_type = AddTreeType.REGR_MEAN

            num_leaf_values = ensemble.n_outputs_

            def extract_value_fun(v, i):
                return v[i][0]

            if not silent:
                print(f"SKLEARN: RF regressor with {num_leaf_values} target(s)")

        elif isinstance(ensemble, RandomForestClassifier):
            at_type = AddTreeType.CLF_MEAN
            num_leaf_values = ensemble.n_classes_ if ensemble.n_classes_ > 2 else 1
            if num_leaf_values > 2:

                def extract_value_fun(v, i):
                    return v[0][i] / sum(v[0])
            else:

                def extract_value_fun(v, i):
                    assert i == 0
                    return v[0][1] / sum(v[0])

            if not silent:
                print(f"SKLEARN: RF classifier with {num_leaf_values} classes")

        else:
            raise InapplicableAddTreeConverter(f"not sklearn rf: {type(ensemble)}")

        at = AddTree(num_leaf_values, at_type)
        num_features = ensemble.n_features_in_
        for tree in ensemble.estimators_:
            addtree_sklearn_tree(
                at,
                tree.tree_,
                extract_value_fun,
                handle_missing=handle_missing,
                num_features=num_features,
            )

        if at_type != AddTreeType.REGR_MEAN:
            for k in range(num_leaf_values):
                at.set_base_score(k, -len(at) / 2.0)

        return at


class SklGbdtAddTreeConverter(AddTreeConverter):
    def convert(self, ensemble, silent, handle_missing=False):
        try:
            from sklearn.ensemble import (
                GradientBoostingClassifier,
                GradientBoostingRegressor,
            )
        except ModuleNotFoundError:
            raise InapplicableAddTreeConverter("no sklearn")

        if isinstance(ensemble, GradientBoostingRegressor):
            at_type = AddTreeType.REGR
            num_leaf_values = 1
            base_scores = [ensemble.init_.constant_[0][k] for k in range(num_leaf_values)]

            def extract_value_fun(v, i):
                return v[i][0] * ensemble.learning_rate

            if not silent:
                print(f"SKLEARN: GDBT regressor with {num_leaf_values} target(s)")

        elif isinstance(ensemble, GradientBoostingClassifier):
            # __import__('pprint').pprint(ensemble.__dict__)
            test_instance = np.zeros((1, ensemble.n_features_in_))
            test_instance_pred = ensemble.init_.predict_proba(test_instance)
            size_pred = test_instance_pred.shape[1]

            if size_pred == 2:
                num_leaf_values = 1
                base_scores = ensemble._loss.link.link(test_instance_pred[:, 1]).ravel()
            else:
                num_leaf_values = size_pred
                base_scores = ensemble._loss.link.link(test_instance_pred).ravel()

            at_type = AddTreeType.CLF_SOFTMAX

            def extract_value_fun(v, i):
                return v[i][0] * ensemble.learning_rate

            if not silent:
                print(f"SKLEARN: GDBT regressor with {num_leaf_values} target(s)")

        else:
            raise InapplicableAddTreeConverter(f"not sklearn gbdt: {type(ensemble)}")

        at = AddTree(num_leaf_values, at_type)
        num_features = ensemble.n_features_in_
        for trees in ensemble.estimators_:
            for k, tree in enumerate(trees):
                # import sklearn.tree
                # print(sklearn.tree.export_text(tree))

                at_tmp = AddTree(1, at_type)
                addtree_sklearn_tree(
                    at_tmp,
                    tree.tree_,
                    extract_value_fun,
                    handle_missing=handle_missing,
                    num_features=num_features,
                )
                at.add_trees(at_tmp, k)

        for k, val in enumerate(base_scores):
            at.set_base_score(k, val)

        return at


class SklIsolationForestAddTreeConverter(AddTreeConverter):
    """A scikit-learn IsolationForest as an AddTree (type REGR, one leaf
    value) whose output is the mean path length E[h(x)] over the trees.
    scikit-learn's anomaly score is a decreasing function of it:

        score_samples(x) = -2 ** (-E[h(x)] / c(max_samples_))

    with c(n) the average path length of an unsuccessful search in a binary
    search tree of n nodes (`isolation_forest_path_length_norm`). A longer
    path is a more normal example, so "at least as normal as score s" is the
    constraint E[h(x)] >= -log2(-s) * c(max_samples_) on the AddTree's
    output (`isolation_forest_min_path_length`).

    The leaf value of a tree is its leaf's depth plus c(number of training
    rows in the leaf), as in scikit-learn, divided by the number of trees.
    """

    def convert(self, ensemble, silent, handle_missing=False):
        try:
            from sklearn.ensemble import IsolationForest
        except ModuleNotFoundError:
            raise InapplicableAddTreeConverter("no sklearn")
        if not isinstance(ensemble, IsolationForest):
            raise InapplicableAddTreeConverter(f"not sklearn isolation forest: {type(ensemble)}")
        if handle_missing:
            raise ValueError("handle_missing is not supported for IsolationForest")

        num_trees = len(ensemble.estimators_)
        num_features = ensemble.n_features_in_
        # scikit-learn indexes the features of a tree through
        # estimators_features_ only when max_features is below n_features_in_
        subsample = ensemble._max_features != num_features
        at = AddTree(1, AddTreeType.REGR)
        for estimator, features in zip(ensemble.estimators_, ensemble.estimators_features_):
            tree = estimator.tree_
            depths = tree.compute_node_depths()  # the root has depth 1
            lengths = depths - 1.0 + _average_path_length(tree.n_node_samples)
            t = at.add_tree()
            stack = [(0, t.root())]
            while stack:
                n, m = stack.pop()
                if tree.children_left[n] != tree.children_right[n]:
                    feat_id = int(tree.feature[n])
                    if subsample:
                        feat_id = int(features[feat_id])
                    split_value = np.nextafter(np.float64(tree.threshold[n]), np.float64(np.inf))  # <= splits
                    t.split(m, feat_id, split_value)
                    stack.append((tree.children_right[n], t.right(m)))
                    stack.append((tree.children_left[n], t.left(m)))
                else:
                    t.set_leaf_value(m, 0, lengths[n] / num_trees)

        if not silent:
            print(f"SKLEARN: isolation forest with {num_trees} trees on {num_features} features")
        return at


def _average_path_length(n):
    """c(n) of scikit-learn's IsolationForest, elementwise: 0 for n <= 1, 1
    for n = 2, else 2 (ln(n - 1) + Euler's gamma) - 2 (n - 1) / n."""
    n = np.asarray(n, dtype=np.float64)
    c = np.where(n == 2, 1.0, 0.0)
    big = n > 2
    c[big] = 2.0 * (np.log(n[big] - 1.0) + np.euler_gamma) - 2.0 * (n[big] - 1.0) / n[big]
    return c


def isolation_forest_path_length_norm(iforest):
    """c(max_samples_): the normalization of the mean path length in
    scikit-learn's anomaly score."""
    return float(_average_path_length([iforest.max_samples_])[0])


def isolation_forest_min_path_length(iforest, score):
    """The mean path length E[h(x)] (the output of the converted AddTree) at
    which `iforest.score_samples(x)` equals `score` (in [-1, 0)). Examples
    with a longer mean path length have a higher score: they are more
    normal."""
    return float(-np.log2(-score) * isolation_forest_path_length_norm(iforest))


class SklTreeAddTreeConverter(AddTreeConverter):
    def convert(self, ensemble, silent, handle_missing=False):
        try:
            from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
        except ModuleNotFoundError:
            raise InapplicableAddTreeConverter("no sklearn")

        if isinstance(ensemble, DecisionTreeClassifier):
            tree = ensemble
            at_type = AddTreeType.CLF_MEAN
            num_leaf_values = 1

            def extract_value_fun(v, i):
                assert i == 0
                return v[0][1] / sum(v[0])

            if not silent:
                print(f"SKLEARN: single tree classifier with {num_leaf_values} classes")

        elif isinstance(ensemble, DecisionTreeRegressor):
            tree = ensemble
            at_type = AddTreeType.REGR_MEAN
            num_leaf_values = 1

            def extract_value_fun(v, i):
                assert i == 0
                return v[i][0]

        else:
            raise InapplicableAddTreeConverter(f"not sklearn clf tree: {type(ensemble)}")

        at = AddTree(num_leaf_values, at_type)
        num_features = ensemble.n_features_in_
        addtree_sklearn_tree(
            at,
            tree,
            extract_value_fun,
            handle_missing=handle_missing,
            num_features=num_features,
        )
        if at_type == AddTreeType.CLF_MEAN:
            for k in range(num_leaf_values):
                at.set_base_score(k, -len(at) / 2.0)
        return at


def addtree_sklearn_tree(at, tree, extract_value_fun, handle_missing=False, num_features=None):
    import sklearn.tree as sktree

    if isinstance(tree, sktree.DecisionTreeClassifier) or isinstance(tree, sktree.DecisionTreeRegressor):
        tree = tree.tree_

    if not isinstance(tree, sktree._tree.Tree):
        raise InapplicableAddTreeConverter("not a sklearn Tree")

    t = at.add_tree()

    if handle_missing:
        if num_features is None:
            raise ValueError("num_features is required when handle_missing=True")

        def build_subtree(n, j):
            is_internal = tree.children_left[n] != tree.children_right[n]
            if is_internal:
                feat_id = tree.feature[n]
                thrs = tree.threshold[n]
                split_value = np.nextafter(np.float64(thrs), np.float64(np.inf))  # <= splits

                if hasattr(tree, "missing_go_to_left"):
                    def_left = bool(tree.missing_go_to_left[n])
                else:
                    def_left = True

                missing_feat = feat_id + num_features
                t.split(j, missing_feat, 0.5)

                not_missing_node = t.left(j)
                t.split(not_missing_node, feat_id, split_value)

                build_subtree(tree.children_left[n], t.left(not_missing_node))
                build_subtree(tree.children_right[n], t.right(not_missing_node))

                missing_node = t.right(j)
                if def_left:
                    build_subtree(tree.children_left[n], missing_node)
                else:
                    build_subtree(tree.children_right[n], missing_node)
            else:
                for i in range(at.num_leaf_values()):
                    leaf_value = extract_value_fun(tree.value[n], i)
                    t.set_leaf_value(j, i, leaf_value)

        build_subtree(0, t.root())
    else:
        stack = [(0, t.root())]
        while len(stack) != 0:
            n, m = stack.pop()
            is_internal = tree.children_left[n] != tree.children_right[n]

            if is_internal:
                feat_id = tree.feature[n]
                thrs = tree.threshold[n]
                split_value = np.nextafter(np.float64(thrs), np.float64(np.inf))  # <= splits
                t.split(m, feat_id, split_value)
                stack.append((tree.children_right[n], t.right(m)))
                stack.append((tree.children_left[n], t.left(m)))
            else:
                for i in range(at.num_leaf_values()):
                    leaf_value = extract_value_fun(tree.value[n], i)
                    t.set_leaf_value(m, i, leaf_value)
